# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
# Portions copyright (c) 2026 The llama.cpp authors (DeepSeek-V4.1 DSpark graph, MIT)
"""DeepSeek-V4.1-Flash DSpark auxiliary draft model.

Three single-pass mHC blocks (ratio-0 non-causal sliding-window latent
attention and MoE) with lagged pre-mix collapse and no hyper-connection head.
The target captures the hc-mean of each ``target_layer_ids`` layer input
(after any engram write), concatenates them after the collapsed output in the
packed hidden, and feeds ``main_norm(main_proj(captures))`` into each stage's
KV ring. A draft round runs ``[bonus, noise*(rows-1)]`` through the three
stages with read-only ring reads, collapses with the last FFN's pre-mix,
projects through the target LM head, and applies the rank-R Markov bigram
bias and confidence head.
"""

from __future__ import annotations

import functools
import math
import operator
import os
from dataclasses import dataclass
from typing import Any, List, Optional

import mlx.core as mx
import mlx.nn as nn

from gmlx.cache.kv_cache import BufferedRotatingKVCache, MTP_UNDO_WIDTH
from gmlx.envflags import env_bool
from gmlx.models.deepseek_v4.hyper_connection import hc_expand_m1
from gmlx.spec.dflash_drafter import (
    SparseQRow,
    _note_cut_draft,
    _second_choice,
    rows_over_floor,
)
from gmlx.spec.drafter_protocol import DraftStash, native_block_size
from gmlx.spec import topk as _spec_topk

from . import model as v41

# Extra rows kept past max_size in BufferedRotatingKVCache so ring compaction
# stays infrequent and speculative rounds can reuse the counted overlap path.
_RING_BUFFER_SLACK = 128
_MARKOV_ARGMAX_MAX_TGS = 640
_SHARP_CAND_MAX_K = 64
_DEFAULT_BATCH_ROW_BUDGET = 8


def _batch_row_budget() -> int:
    try:
        return max(2, int(os.environ.get("GMLX_DSPARK_BATCH_ROW_BUDGET", _DEFAULT_BATCH_ROW_BUDGET)))
    except ValueError:
        return _DEFAULT_BATCH_ROW_BUDGET


class _BatchRingCache:
    """Per-row BufferedRotatingKVCache bundle for one DSpark stage at B >= 1."""

    holds_row_caches = True

    def __init__(self, rows: List[BufferedRotatingKVCache]):
        self.rows = list(rows)

    @property
    def batch_size(self) -> int:
        return len(self.rows)

    @property
    def offset(self) -> mx.array:
        return mx.array([int(r.offset) for r in self.rows], dtype=mx.int32)

    @property
    def state(self):
        return [r.state for r in self.rows]

    def filter(self, keep: List[int]) -> None:
        self.rows = [self.rows[i] for i in keep]

    def extend(self, other_rows: List[BufferedRotatingKVCache]) -> None:
        self.rows.extend(other_rows)

# Fused Metal Markov rank-256 bfloat16 projection + logits add:
# 8 lanes/row, 4 rows/simdgroup, 8 simdgroups/TG = 32 rows/TG.
_MARKOV_ADD_SRC = """
    uint tid = thread_position_in_threadgroup.x;
    uint tg = threadgroup_position_in_grid.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    threadgroup float sm[256];
    sm[tid] = float(m[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = tg * 32u + sg * 4u + (lane >> 3);
    uint k_lane = lane & 7u;
    if (row >= uint(V)) return;
    const device uint4* wrow = (const device uint4*)(w2 + int64_t(row) * 256);
    float acc = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint g = k_lane + i * 8u;
        uint4 raw = wrow[g];
        bfloat4 lo = as_type<bfloat4>(raw.xy);
        bfloat4 hi = as_type<bfloat4>(raw.zw);
        uint k0 = g * 8u;
        float4 m0 = *(const threadgroup float4*)(sm + k0);
        float4 m1 = *(const threadgroup float4*)(sm + k0 + 4u);
        acc += dot(float4(lo), m0) + dot(float4(hi), m1);
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (k_lane == 0u) {
        out[row] = float(base_logits[row]) + acc;
    }
"""

# Two-stage fused Metal Markov rank-256 bfloat16 projection + logits add +
# greedy argmax with no [V] intermediate buffer written to DRAM.
_MARKOV_ARGMAX_P1_SRC = """
    uint tid = thread_position_in_threadgroup.x;
    uint tg = threadgroup_position_in_grid.x;
    uint n_tgs = threadgroups_per_grid.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    threadgroup float sm[256];
    sm[tid] = float(m[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k_lane = lane & 7u;
    uint r_in_tg = sg * 4u + (lane >> 3);
    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    for (uint row = tg * 32u + r_in_tg; row < uint(V); row += n_tgs * 32u) {
        const device uint4* wrow = (const device uint4*)(w2 + int64_t(row) * 256);
        float acc = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint g = k_lane + i * 8u;
            uint4 raw = wrow[g];
            bfloat4 lo = as_type<bfloat4>(raw.xy);
            bfloat4 hi = as_type<bfloat4>(raw.zw);
            uint k0 = g * 8u;
            float4 m0 = *(const threadgroup float4*)(sm + k0);
            float4 m1 = *(const threadgroup float4*)(sm + k0 + 4u);
            acc += dot(float4(lo), m0) + dot(float4(hi), m1);
        }
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (k_lane == 0u) {
            float v = float(base_logits[row]) + acc;
            if (v > best_v || (v == best_v && int(row) < best_i)) {
                best_v = v;
                best_i = int(row);
            }
        }
    }
    float ov = simd_shuffle_xor(best_v, 8);
    int oi = simd_shuffle_xor(best_i, 8);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
    }
    ov = simd_shuffle_xor(best_v, 16);
    oi = simd_shuffle_xor(best_i, 16);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
    }
    threadgroup float sv[8];
    threadgroup int si[8];
    if (lane == 0u) {
        sv[sg] = best_v;
        si[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float bv = lane < 8u ? sv[lane] : -INFINITY;
        int bi = lane < 8u ? si[lane] : 0x7fffffff;
        for (uint off = 4u; off >= 1u; off >>= 1) {
            float v2 = simd_shuffle_xor(bv, off);
            int i2 = simd_shuffle_xor(bi, off);
            if (v2 > bv || (v2 == bv && i2 < bi)) {
                bv = v2;
                bi = i2;
            }
        }
        if (lane == 0u) {
            part_v[tg] = bv;
            part_i[tg] = bi;
        }
    }
"""

_MARKOV_ARGMAX_P2_SRC = """
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (uint i = tid; i < uint(NT); i += 256u) {
        float v = part_v[i];
        int idx = part_i[i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    for (uint off = 16u; off >= 1u; off >>= 1) {
        float v2 = simd_shuffle_xor(bv, off);
        int i2 = simd_shuffle_xor(bi, off);
        if (v2 > bv || (v2 == bv && i2 < bi)) {
            bv = v2;
            bi = i2;
        }
    }
    threadgroup float sv[8];
    threadgroup int si[8];
    if (lane == 0u) {
        sv[sg] = bv;
        si[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = lane < 8u ? sv[lane] : -INFINITY;
        int idx = lane < 8u ? si[lane] : 0x7fffffff;
        for (uint off = 4u; off >= 1u; off >>= 1) {
            float v2 = simd_shuffle_xor(v, off);
            int i2 = simd_shuffle_xor(idx, off);
            if (v2 > v || (v2 == v && i2 < idx)) {
                v = v2;
                idx = i2;
            }
        }
        if (lane == 0u) {
            out_tok[0] = (idx == 0x7fffffff) ? 0 : idx;
        }
    }
"""

# Batched fused Markov rank-256 bfloat16 projection + logits add + argmax for
# B in 2..4 rows, reading w2 once from DRAM across all B rows.
_MARKOV_ARGMAX_B_P1_SRC = """
    uint tid = thread_position_in_threadgroup.x;
    uint tg = threadgroup_position_in_grid.x;
    uint n_tgs = threadgroups_per_grid.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    threadgroup float sm[BS][256];
    #pragma unroll
    for (uint b = 0u; b < uint(BS); ++b) {
        sm[b][tid] = float(m[b * 256u + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k_lane = lane & 7u;
    uint r_in_tg = sg * 4u + (lane >> 3);
    float best_v[BS];
    int best_i[BS];
    #pragma unroll
    for (uint b = 0u; b < uint(BS); ++b) {
        best_v[b] = -INFINITY;
        best_i[b] = 0x7fffffff;
    }
    for (uint row = tg * 32u + r_in_tg; row < uint(V); row += n_tgs * 32u) {
        const device uint4* wrow = (const device uint4*)(w2 + int64_t(row) * 256);
        float acc[BS];
        #pragma unroll
        for (uint b = 0u; b < uint(BS); ++b) {
            acc[b] = 0.0f;
        }
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint g = k_lane + i * 8u;
            uint4 raw = wrow[g];
            float4 lo = float4(as_type<bfloat4>(raw.xy));
            float4 hi = float4(as_type<bfloat4>(raw.zw));
            uint k0 = g * 8u;
            #pragma unroll
            for (uint b = 0u; b < uint(BS); ++b) {
                float4 m0 = *(const threadgroup float4*)(sm[b] + k0);
                float4 m1 = *(const threadgroup float4*)(sm[b] + k0 + 4u);
                acc[b] += dot(lo, m0) + dot(hi, m1);
            }
        }
        #pragma unroll
        for (uint b = 0u; b < uint(BS); ++b) {
            float a = acc[b];
            a += simd_shuffle_xor(a, 4);
            a += simd_shuffle_xor(a, 2);
            a += simd_shuffle_xor(a, 1);
            if (k_lane == 0u) {
                float v = float(base_logits[int64_t(b) * int64_t(V) + int64_t(row)]) + a;
                if (v > best_v[b] || (v == best_v[b] && int(row) < best_i[b])) {
                    best_v[b] = v;
                    best_i[b] = int(row);
                }
            }
        }
    }
    threadgroup float sv[8];
    threadgroup int si[8];
    #pragma unroll
    for (uint b = 0u; b < uint(BS); ++b) {
        float bv = best_v[b];
        int bi = best_i[b];
        float ov = simd_shuffle_xor(bv, 8);
        int oi = simd_shuffle_xor(bi, 8);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        ov = simd_shuffle_xor(bv, 16);
        oi = simd_shuffle_xor(bi, 16);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        if (lane == 0u) {
            sv[sg] = bv;
            si[sg] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float rv = lane < 8u ? sv[lane] : -INFINITY;
            int ri = lane < 8u ? si[lane] : 0x7fffffff;
            for (uint off = 4u; off >= 1u; off >>= 1) {
                float v2 = simd_shuffle_xor(rv, off);
                int i2 = simd_shuffle_xor(ri, off);
                if (v2 > rv || (v2 == rv && i2 < ri)) { rv = v2; ri = i2; }
            }
            if (lane == 0u) {
                part_v[b * n_tgs + tg] = rv;
                part_i[b * n_tgs + tg] = ri;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_MARKOV_ARGMAX_B_P2_SRC = """
    uint tid = thread_position_in_threadgroup.x;
    uint b = threadgroup_position_in_grid.y;
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    uint base = b * uint(NT);
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (uint i = tid; i < uint(NT); i += 256u) {
        float v = part_v[base + i];
        int idx = part_i[base + i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    for (uint off = 16u; off >= 1u; off >>= 1) {
        float v2 = simd_shuffle_xor(bv, off);
        int i2 = simd_shuffle_xor(bi, off);
        if (v2 > bv || (v2 == bv && i2 < bi)) {
            bv = v2;
            bi = i2;
        }
    }
    threadgroup float sv[8];
    threadgroup int si[8];
    if (lane == 0u) {
        sv[sg] = bv;
        si[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = lane < 8u ? sv[lane] : -INFINITY;
        int idx = lane < 8u ? si[lane] : 0x7fffffff;
        for (uint off = 4u; off >= 1u; off >>= 1) {
            float v2 = simd_shuffle_xor(v, off);
            int i2 = simd_shuffle_xor(idx, off);
            if (v2 > v || (v2 == v && i2 < idx)) {
                v = v2;
                idx = i2;
            }
        }
        if (lane == 0u) {
            out_tok[b] = (idx == 0x7fffffff) ? 0 : idx;
        }
    }
"""


# Two-stage exact fused Metal Markov rank-256 bfloat16 projection + logits add
# + full-vocab logsumexp + exact top-K (K <= 64) + fused top_p/min_p/temp draw.
# Stage 1 writes the [V] logits and per-TG online (max, sum) with no
# inner-loop barriers. Stage 2 uses the K-th largest TG max as an exact
# lower-bound filter with a 4-pass 8-bit radix-select fallback for tie or
# monotonic cases, then computes the sharpened proposal and draws one token
# in registers.
_MARKOV_TOPK_LSE_P1_SRC = """
    uint tid = thread_position_in_threadgroup.x;
    uint tg = threadgroup_position_in_grid.x;
    uint n_tgs = threadgroups_per_grid.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    threadgroup float sm[256];
    sm[tid] = float(m[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k_lane = lane & 7u;
    uint r_in_tg = sg * 4u + (lane >> 3);
    float tmax = -INFINITY;
    float tsum = 0.0f;
    for (uint row = tg * 32u + r_in_tg; row < uint(V); row += n_tgs * 32u) {
        const device uint4* wrow = (const device uint4*)(w2 + int64_t(row) * 256);
        float acc = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint g = k_lane + i * 8u;
            uint4 raw = wrow[g];
            bfloat4 lo = as_type<bfloat4>(raw.xy);
            bfloat4 hi = as_type<bfloat4>(raw.zw);
            uint k0 = g * 8u;
            float4 m0 = *(const threadgroup float4*)(sm + k0);
            float4 m1 = *(const threadgroup float4*)(sm + k0 + 4u);
            acc += dot(float4(lo), m0) + dot(float4(hi), m1);
        }
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (k_lane == 0u) {
            float v = float(base_logits[row]) + acc;
            if ((as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u) {
                v = -INFINITY;
            }
            tmp_logits[row] = v;
            if (v > tmax) {
                tsum = (tmax > -INFINITY ? tsum * metal::exp(tmax - v) : 0.0f) + 1.0f;
                tmax = v;
            } else if (v > -INFINITY) {
                tsum += metal::exp(v - tmax);
            }
        }
    }

    float om = simd_shuffle_xor(tmax, 8);
    float os = simd_shuffle_xor(tsum, 8);
    {
        float nm = metal::max(tmax, om);
        tsum = (nm > -INFINITY)
            ? ((tmax > -INFINITY ? tsum * metal::exp(tmax - nm) : 0.0f)
               + (om > -INFINITY ? os * metal::exp(om - nm) : 0.0f))
            : 0.0f;
        tmax = nm;
    }
    om = simd_shuffle_xor(tmax, 16);
    os = simd_shuffle_xor(tsum, 16);
    {
        float nm = metal::max(tmax, om);
        tsum = (nm > -INFINITY)
            ? ((tmax > -INFINITY ? tsum * metal::exp(tmax - nm) : 0.0f)
               + (om > -INFINITY ? os * metal::exp(om - nm) : 0.0f))
            : 0.0f;
        tmax = nm;
    }
    threadgroup float sg_m[8];
    threadgroup float sg_s[8];
    if (lane == 0u) {
        sg_m[sg] = tmax;
        sg_s[sg] = tsum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float bm = lane < 8u ? sg_m[lane] : -INFINITY;
        float bs = lane < 8u ? sg_s[lane] : 0.0f;
        for (uint off = 4u; off >= 1u; off >>= 1) {
            float m2 = simd_shuffle_xor(bm, off);
            float s2 = simd_shuffle_xor(bs, off);
            float nm = metal::max(bm, m2);
            bs = (nm > -INFINITY)
                ? ((bm > -INFINITY ? bs * metal::exp(bm - nm) : 0.0f)
                   + (m2 > -INFINITY ? s2 * metal::exp(m2 - nm) : 0.0f))
                : 0.0f;
            bm = nm;
        }
        if (lane == 0u) {
            part_m[tg] = bm;
            part_s[tg] = bs;
        }
    }
"""

_MARKOV_TOPK_LSE_P2_SRC = """
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5;

    // 1. Exact global logsumexp across all NT partial (part_m, part_s),
    // caching part_m in TG memory (NT <= 640).
    threadgroup float pm_sh[640];
    float bm = -INFINITY;
    float bs = 0.0f;
    for (uint i = tid; i < uint(NT); i += 256u) {
        float m2 = part_m[i];
        pm_sh[i] = m2;
        float s2 = part_s[i];
        float nm = metal::max(bm, m2);
        bs = (nm > -INFINITY)
            ? ((bm > -INFINITY ? bs * metal::exp(bm - nm) : 0.0f)
               + (m2 > -INFINITY ? s2 * metal::exp(m2 - nm) : 0.0f))
            : 0.0f;
        bm = nm;
    }
    for (uint off = 16u; off >= 1u; off >>= 1) {
        float m2 = simd_shuffle_xor(bm, off);
        float s2 = simd_shuffle_xor(bs, off);
        float nm = metal::max(bm, m2);
        bs = (nm > -INFINITY)
            ? ((bm > -INFINITY ? bs * metal::exp(bm - nm) : 0.0f)
               + (m2 > -INFINITY ? s2 * metal::exp(m2 - nm) : 0.0f))
            : 0.0f;
        bm = nm;
    }
    threadgroup float sg_m[8];
    threadgroup float sg_s[8];
    threadgroup float glse_sh;
    if (lane == 0u) {
        sg_m[sg] = bm;
        sg_s[sg] = bs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = lane < 8u ? sg_m[lane] : -INFINITY;
        float gs = lane < 8u ? sg_s[lane] : 0.0f;
        for (uint off = 4u; off >= 1u; off >>= 1) {
            float m2 = simd_shuffle_xor(gm, off);
            float s2 = simd_shuffle_xor(gs, off);
            float nm = metal::max(gm, m2);
            gs = (nm > -INFINITY)
                ? ((gm > -INFINITY ? gs * metal::exp(gm - nm) : 0.0f)
                   + (m2 > -INFINITY ? s2 * metal::exp(m2 - nm) : 0.0f))
                : 0.0f;
            gm = nm;
        }
        if (lane == 0u) {
            float lse_val = (gm > -INFINITY) ? (gm + metal::log(gs)) : -INFINITY;
            glse_sh = lse_val;
            out_lse[0] = lse_val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Exact lower bound tau = K-th largest value of pm_sh[0..NT-1] via
    // 4-pass 8-bit radix select (or -INFINITY if NT <= K).
    threadgroup atomic_uint hist[256];
    threadgroup uint sg_sum[8];
    threadgroup uint chosen_bucket;
    threadgroup uint next_rem;
    float tau = -INFINITY;
    if (uint(NT) > uint(K)) {
        uint prefix = 0u;
        uint mask = 0u;
        uint rem = uint(K);
        for (int pass = 0; pass < 4; ++pass) {
            uint shift = uint(24 - pass * 8);
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < uint(NT); i += 256u) {
                float fv = pm_sh[i];
                if ((as_type<uint>(fv) & 0x7fffffffu) > 0x7f800000u) {
                    fv = -INFINITY;
                }
                fv = (fv == 0.0f) ? 0.0f : fv;
                uint u = as_type<uint>(fv);
                uint key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                if ((key & mask) == prefix) {
                    atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint c = atomic_load_explicit(&hist[255u - tid], memory_order_relaxed);
            uint s_inc = simd_prefix_inclusive_sum(c);
            if (lane == 31u) sg_sum[sg] = s_inc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint v_sg = lane < 8u ? sg_sum[lane] : 0u;
                uint p_sg = simd_prefix_exclusive_sum(v_sg);
                if (lane < 8u) sg_sum[lane] = p_sg;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tot_inc = s_inc + sg_sum[sg];
            uint tot_exc = tot_inc - c;
            if (tot_exc < rem && rem <= tot_inc) {
                chosen_bucket = 255u - tid;
                next_rem = rem - tot_exc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint b = chosen_bucket;
            rem = next_rem;
            prefix |= (b << shift);
            mask |= (0xffu << shift);
        }
        uint u = (prefix & 0x80000000u) ? (prefix & 0x7fffffffu) : ~prefix;
        tau = as_type<float>(u);
    }

    // 3. Compact surviving TG indices (pm_sh[tg] >= tau) in ascending order.
    threadgroup uint surv_tg[640];
    threadgroup uint n_surv_sh;
    if (tid == 0u) n_surv_sh = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base_t = 0u; base_t < uint(NT); base_t += 256u) {
        uint t_idx = base_t + tid;
        uint ok = (t_idx < uint(NT) && pm_sh[t_idx] >= tau) ? 1u : 0u;
        uint s_inc = simd_prefix_inclusive_sum(ok);
        if (lane == 31u) sg_sum[sg] = s_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v_sg = lane < 8u ? sg_sum[lane] : 0u;
            uint p_sg = simd_prefix_exclusive_sum(v_sg);
            if (lane < 8u) sg_sum[lane] = p_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint base_out = n_surv_sh;
        uint pos = base_out + sg_sum[sg] + s_inc - ok;
        if (ok != 0u) surv_tg[pos] = t_idx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 255u) n_surv_sh = base_out + sg_sum[7] + s_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint n_surv = n_surv_sh;

    // 4. Scan surviving TGs (coalesced 32-lane loads from SLC) and collect
    // candidates >= tau into a 512-slot TG buffer.
    threadgroup float buf_v[512];
    threadgroup int buf_i[512];
    threadgroup int eq_i[512];
    threadgroup atomic_uint n_gt_a;
    threadgroup atomic_uint n_eq_a;
    if (tid == 0u) {
        atomic_store_explicit(&n_gt_a, 0u, memory_order_relaxed);
        atomic_store_explicit(&n_eq_a, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint stride = uint(NT) * 32u;
    for (uint iter_base = 0u; iter_base < uint(V); iter_base += stride) {
        for (uint s0 = 0u; s0 < n_surv; s0 += 8u) {
            uint s = s0 + sg;
            if (s < n_surv) {
                uint row = iter_base + surv_tg[s] * 32u + lane;
                if (row < uint(V)) {
                    float v = tmp_logits[row];
                    if (v > tau) {
                        uint pos = atomic_fetch_add_explicit(&n_gt_a, 1u, memory_order_relaxed);
                        if (pos < 512u) {
                            buf_v[pos] = v;
                            buf_i[pos] = int(row);
                        }
                    } else if (v == tau) {
                        uint pos = atomic_fetch_add_explicit(&n_eq_a, 1u, memory_order_relaxed);
                        if (pos < 512u) {
                            eq_i[pos] = int(row);
                        }
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_gt = atomic_load_explicit(&n_gt_a, memory_order_relaxed);
    uint n_eq = atomic_load_explicit(&n_eq_a, memory_order_relaxed);

    threadgroup float top_v[K];
    threadgroup int top_i[K];
    if (tid < uint(K)) {
        top_v[tid] = -INFINITY;
        top_i[tid] = int(tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n_gt <= 512u && (n_gt >= uint(K) || n_gt + n_eq <= 512u)) {
        uint M = n_gt;
        if (n_gt < uint(K)) {
            for (uint i = tid; i < n_eq; i += 256u) {
                buf_v[n_gt + i] = tau;
                buf_i[n_gt + i] = eq_i[i];
            }
            M = n_gt + n_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint idx = tid; idx < M; idx += 256u) {
            float mv = buf_v[idx];
            int mi = buf_i[idx];
            uint rank = 0u;
            for (uint j = 0u; j < M; ++j) {
                float ov = buf_v[j];
                int oi = buf_i[j];
                if (ov > mv || (ov == mv && oi < mi)) {
                    rank += 1u;
                }
            }
            if (rank < uint(K)) {
                top_v[rank] = mv;
                top_i[rank] = mi;
            }
        }
    } else {
        // Exact overflow path: 4-pass 8-bit radix select over surviving TGs
        // finds exact global K-th largest value vk, then collects all < K
        // strictly-greater items + smallest-index ties at vk.
        uint prefix = 0u;
        uint mask = 0u;
        uint rem = uint(K);
        for (int pass = 0; pass < 4; ++pass) {
            uint shift = uint(24 - pass * 8);
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint iter_base = 0u; iter_base < uint(V); iter_base += stride) {
                for (uint s0 = 0u; s0 < n_surv; s0 += 8u) {
                    uint s = s0 + sg;
                    if (s < n_surv) {
                        uint row = iter_base + surv_tg[s] * 32u + lane;
                        if (row < uint(V)) {
                            float fv = tmp_logits[row];
                            if ((as_type<uint>(fv) & 0x7fffffffu) > 0x7f800000u) {
                                fv = -INFINITY;
                            }
                            fv = (fv == 0.0f) ? 0.0f : fv;
                            uint u = as_type<uint>(fv);
                            uint key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                            if ((key & mask) == prefix) {
                                atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u, memory_order_relaxed);
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint c = atomic_load_explicit(&hist[255u - tid], memory_order_relaxed);
            uint s_inc = simd_prefix_inclusive_sum(c);
            if (lane == 31u) sg_sum[sg] = s_inc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint v_sg = lane < 8u ? sg_sum[lane] : 0u;
                uint p_sg = simd_prefix_exclusive_sum(v_sg);
                if (lane < 8u) sg_sum[lane] = p_sg;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tot_inc = s_inc + sg_sum[sg];
            uint tot_exc = tot_inc - c;
            if (tot_exc < rem && rem <= tot_inc) {
                chosen_bucket = 255u - tid;
                next_rem = rem - tot_exc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint b = chosen_bucket;
            rem = next_rem;
            prefix |= (b << shift);
            mask |= (0xffu << shift);
        }
        uint u = (prefix & 0x80000000u) ? (prefix & 0x7fffffffu) : ~prefix;
        float vk = as_type<float>(u);

        if (tid == 0u) atomic_store_explicit(&n_gt_a, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint iter_base = 0u; iter_base < uint(V); iter_base += stride) {
            for (uint s0 = 0u; s0 < n_surv; s0 += 8u) {
                uint s = s0 + sg;
                if (s < n_surv) {
                    uint row = iter_base + surv_tg[s] * 32u + lane;
                    if (row < uint(V)) {
                        float v = tmp_logits[row];
                        if (v > vk) {
                            uint pos = atomic_fetch_add_explicit(&n_gt_a, 1u, memory_order_relaxed);
                            if (pos < uint(K)) {
                                buf_v[pos] = v;
                                buf_i[pos] = int(row);
                            }
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_strict = atomic_load_explicit(&n_gt_a, memory_order_relaxed);
        if (tid < n_strict) {
            float mv = buf_v[tid];
            int mi = buf_i[tid];
            uint rank = 0u;
            for (uint j = 0u; j < n_strict; ++j) {
                float ov = buf_v[j];
                int oi = buf_i[j];
                if (ov > mv || (ov == mv && oi < mi)) rank += 1u;
            }
            top_v[rank] = mv;
            top_i[rank] = mi;
        }
        if (n_strict < uint(K)) {
            uint need = uint(K) - n_strict;
            threadgroup uint got_sh;
            if (tid == 0u) got_sh = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint iter_base = 0u; iter_base < uint(V); iter_base += stride) {
                for (uint s0 = 0u; s0 < n_surv; s0 += 8u) {
                    uint got_now = got_sh;
                    if (got_now >= need) break;
                    uint s = s0 + sg;
                    uint row = (s < n_surv) ? (iter_base + surv_tg[s] * 32u + lane) : uint(V);
                    uint hit = (row < uint(V) && tmp_logits[row] == vk) ? 1u : 0u;
                    uint s_inc = simd_prefix_inclusive_sum(hit);
                    if (lane == 31u) sg_sum[sg] = s_inc;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        uint v_sg = lane < 8u ? sg_sum[lane] : 0u;
                        uint p_sg = simd_prefix_exclusive_sum(v_sg);
                        if (lane < 8u) sg_sum[lane] = p_sg;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint off = sg_sum[sg] + s_inc - hit;
                    if (hit != 0u && got_now + off < need) {
                        top_v[n_strict + got_now + off] = vk;
                        top_i[n_strict + got_now + off] = int(row);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 255u) got_sh = got_now + sg_sum[7] + s_inc;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (got_sh >= need) break;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Fused sharpened top_p/min_p/temp softmax + inverse-CDF categorical draw.
    float glse = glse_sh;
    float temp = cfg[0];
    float top_p = cfg[1];
    float min_p = cfg[2];
    float u_draw = u_in[0];
    float lp0 = (top_v[0] > -INFINITY && glse > -INFINITY) ? (top_v[0] - glse) : -INFINITY;
    float min_thresh = (min_p > 0.0f) ? (lp0 + metal::log(min_p)) : -INFINITY;

    threadgroup float sg_pr[2];
    threadgroup float sg_qm[2];
    threadgroup float sg_qs[2];
    threadgroup float qc_sh[K];

    float my_lp = -INFINITY;
    float my_pr = 0.0f;
    if (tid < uint(K)) {
        float tv = top_v[tid];
        if (tv > -INFINITY && glse > -INFINITY) {
            my_lp = tv - glse;
            my_pr = metal::exp(my_lp);
        }
    }
    float pr_inc = simd_prefix_inclusive_sum(my_pr);
    if (sg < 2u && lane == 31u) sg_pr[sg] = pr_inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float cdf_exc = (pr_inc - my_pr) + ((sg == 1u) ? sg_pr[0] : 0.0f);

    bool keep = (tid < uint(K));
    if (top_p > 0.0f && top_p < 1.0f) {
        keep = keep && (cdf_exc < top_p);
    }
    if (min_p > 0.0f) {
        keep = keep && (my_lp >= min_thresh);
    }
    float scaled = (keep && my_lp > -INFINITY) ? (my_lp / temp) : -INFINITY;
    float sm_max = simd_max(scaled);
    if (sg < 2u && lane == 0u) sg_qm[sg] = sm_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = metal::max(sg_qm[0], (uint(K) > 32u) ? sg_qm[1] : -INFINITY);
    float ex = (scaled > -INFINITY && gmax > -INFINITY) ? metal::exp(scaled - gmax) : 0.0f;
    float ex_sum = simd_sum(ex);
    if (sg < 2u && lane == 0u) sg_qs[sg] = ex_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gsum = sg_qs[0] + ((uint(K) > 32u) ? sg_qs[1] : 0.0f);
    float qc = (tid < uint(K) && gsum > 0.0f) ? (ex / gsum) : 0.0f;
    if (tid < uint(K)) {
        qc_sh[tid] = qc;
        out_qc[tid] = qc;
        out_v[tid] = top_v[tid];
        out_i[tid] = top_i[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float acc_p = 0.0f;
        int picked = top_i[0];
        int last_nz = top_i[0];
        bool found = false;
        for (uint j = 0u; j < uint(K); ++j) {
            float p = qc_sh[j];
            if (p > 0.0f) {
                last_nz = top_i[j];
                acc_p += p;
                if (!found && acc_p > u_draw) {
                    picked = top_i[j];
                    found = true;
                }
            }
        }
        out_tok[0] = found ? picked : last_nz;
    }
"""

# Batched (2 <= BS <= 4) fused Markov rank-256 bfloat16 projection + logits add
# + per-row online LSE, streaming w2 once across all BS rows.
_MARKOV_TOPK_LSE_B_P1_SRC = """
    uint tid = thread_position_in_threadgroup.x;
    uint tg = threadgroup_position_in_grid.x;
    uint n_tgs = threadgroups_per_grid.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    threadgroup float sm[BS * 256];
    for (uint idx = tid; idx < uint(BS) * 256u; idx += 256u) {
        sm[idx] = float(m[idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k_lane = lane & 7u;
    uint r_in_tg = sg * 4u + (lane >> 3);
    float tmax[BS];
    float tsum[BS];
    #pragma unroll
    for (uint b = 0u; b < uint(BS); ++b) {
        tmax[b] = -INFINITY;
        tsum[b] = 0.0f;
    }
    for (uint row = tg * 32u + r_in_tg; row < uint(V); row += n_tgs * 32u) {
        const device uint4* wrow = (const device uint4*)(w2 + int64_t(row) * 256);
        float acc[BS];
        #pragma unroll
        for (uint b = 0u; b < uint(BS); ++b) acc[b] = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint g = k_lane + i * 8u;
            uint4 raw = wrow[g];
            float4 flo = float4(as_type<bfloat4>(raw.xy));
            float4 fhi = float4(as_type<bfloat4>(raw.zw));
            uint k0 = g * 8u;
            #pragma unroll
            for (uint b = 0u; b < uint(BS); ++b) {
                uint off = b * 256u + k0;
                float4 m0 = *(const threadgroup float4*)(sm + off);
                float4 m1 = *(const threadgroup float4*)(sm + off + 4u);
                acc[b] += dot(flo, m0) + dot(fhi, m1);
            }
        }
        #pragma unroll
        for (uint b = 0u; b < uint(BS); ++b) {
            float a = acc[b];
            a += simd_shuffle_xor(a, 4);
            a += simd_shuffle_xor(a, 2);
            a += simd_shuffle_xor(a, 1);
            if (k_lane == 0u) {
                int64_t pos = int64_t(b) * int64_t(V) + int64_t(row);
                float v = float(base_logits[pos]) + a;
                if ((as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u) {
                    v = -INFINITY;
                }
                tmp_logits[pos] = v;
                if (v > tmax[b]) {
                    tsum[b] = (tmax[b] > -INFINITY ? tsum[b] * metal::exp(tmax[b] - v) : 0.0f) + 1.0f;
                    tmax[b] = v;
                } else if (v > -INFINITY) {
                    tsum[b] += metal::exp(v - tmax[b]);
                }
            }
        }
    }

    threadgroup float sg_m[8];
    threadgroup float sg_s[8];
    #pragma unroll
    for (uint b = 0u; b < uint(BS); ++b) {
        float bm = tmax[b];
        float bs = tsum[b];
        float om = simd_shuffle_xor(bm, 8);
        float os = simd_shuffle_xor(bs, 8);
        {
            float nm = metal::max(bm, om);
            bs = (nm > -INFINITY)
                ? ((bm > -INFINITY ? bs * metal::exp(bm - nm) : 0.0f)
                   + (om > -INFINITY ? os * metal::exp(om - nm) : 0.0f))
                : 0.0f;
            bm = nm;
        }
        om = simd_shuffle_xor(bm, 16);
        os = simd_shuffle_xor(bs, 16);
        {
            float nm = metal::max(bm, om);
            bs = (nm > -INFINITY)
                ? ((bm > -INFINITY ? bs * metal::exp(bm - nm) : 0.0f)
                   + (om > -INFINITY ? os * metal::exp(om - nm) : 0.0f))
                : 0.0f;
            bm = nm;
        }
        if (lane == 0u) {
            sg_m[sg] = bm;
            sg_s[sg] = bs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gm = lane < 8u ? sg_m[lane] : -INFINITY;
            float gs = lane < 8u ? sg_s[lane] : 0.0f;
            for (uint off = 4u; off >= 1u; off >>= 1) {
                float m2 = simd_shuffle_xor(gm, off);
                float s2 = simd_shuffle_xor(gs, off);
                float nm = metal::max(gm, m2);
                gs = (nm > -INFINITY)
                    ? ((gm > -INFINITY ? gs * metal::exp(gm - nm) : 0.0f)
                       + (m2 > -INFINITY ? s2 * metal::exp(m2 - nm) : 0.0f))
                    : 0.0f;
                gm = nm;
            }
            if (lane == 0u) {
                part_m[b * n_tgs + tg] = gm;
                part_s[b * n_tgs + tg] = gs;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_MARKOV_TOPK_LSE_B_P2_SRC = """
    uint tid = thread_position_in_threadgroup.x;
    uint b_row = threadgroup_position_in_grid.y;
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    const device float* row_logits = tmp_logits + int64_t(b_row) * int64_t(V);
    const device float* row_pm = part_m + int64_t(b_row) * int64_t(NT);
    const device float* row_ps = part_s + int64_t(b_row) * int64_t(NT);

    threadgroup float pm_sh[640];
    float bm = -INFINITY;
    float bs = 0.0f;
    for (uint i = tid; i < uint(NT); i += 256u) {
        float m2 = row_pm[i];
        pm_sh[i] = m2;
        float s2 = row_ps[i];
        float nm = metal::max(bm, m2);
        bs = (nm > -INFINITY)
            ? ((bm > -INFINITY ? bs * metal::exp(bm - nm) : 0.0f)
               + (m2 > -INFINITY ? s2 * metal::exp(m2 - nm) : 0.0f))
            : 0.0f;
        bm = nm;
    }
    for (uint off = 16u; off >= 1u; off >>= 1) {
        float m2 = simd_shuffle_xor(bm, off);
        float s2 = simd_shuffle_xor(bs, off);
        float nm = metal::max(bm, m2);
        bs = (nm > -INFINITY)
            ? ((bm > -INFINITY ? bs * metal::exp(bm - nm) : 0.0f)
               + (m2 > -INFINITY ? s2 * metal::exp(m2 - nm) : 0.0f))
            : 0.0f;
        bm = nm;
    }
    threadgroup float sg_m[8];
    threadgroup float sg_s[8];
    threadgroup float glse_sh;
    if (lane == 0u) {
        sg_m[sg] = bm;
        sg_s[sg] = bs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = lane < 8u ? sg_m[lane] : -INFINITY;
        float gs = lane < 8u ? sg_s[lane] : 0.0f;
        for (uint off = 4u; off >= 1u; off >>= 1) {
            float m2 = simd_shuffle_xor(gm, off);
            float s2 = simd_shuffle_xor(gs, off);
            float nm = metal::max(gm, m2);
            gs = (nm > -INFINITY)
                ? ((gm > -INFINITY ? gs * metal::exp(gm - nm) : 0.0f)
                   + (m2 > -INFINITY ? s2 * metal::exp(m2 - nm) : 0.0f))
                : 0.0f;
            gm = nm;
        }
        if (lane == 0u) {
            float lse_val = (gm > -INFINITY) ? (gm + metal::log(gs)) : -INFINITY;
            glse_sh = lse_val;
            out_lse[b_row] = lse_val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup atomic_uint hist[256];
    threadgroup uint sg_sum[8];
    threadgroup uint chosen_bucket;
    threadgroup uint next_rem;
    float tau = -INFINITY;
    if (uint(NT) > uint(K)) {
        uint prefix = 0u;
        uint mask = 0u;
        uint rem = uint(K);
        for (int pass = 0; pass < 4; ++pass) {
            uint shift = uint(24 - pass * 8);
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < uint(NT); i += 256u) {
                float fv = pm_sh[i];
                if ((as_type<uint>(fv) & 0x7fffffffu) > 0x7f800000u) {
                    fv = -INFINITY;
                }
                fv = (fv == 0.0f) ? 0.0f : fv;
                uint u = as_type<uint>(fv);
                uint key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                if ((key & mask) == prefix) {
                    atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint c = atomic_load_explicit(&hist[255u - tid], memory_order_relaxed);
            uint s_inc = simd_prefix_inclusive_sum(c);
            if (lane == 31u) sg_sum[sg] = s_inc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint v_sg = lane < 8u ? sg_sum[lane] : 0u;
                uint p_sg = simd_prefix_exclusive_sum(v_sg);
                if (lane < 8u) sg_sum[lane] = p_sg;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tot_inc = s_inc + sg_sum[sg];
            uint tot_exc = tot_inc - c;
            if (tot_exc < rem && rem <= tot_inc) {
                chosen_bucket = 255u - tid;
                next_rem = rem - tot_exc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint b = chosen_bucket;
            rem = next_rem;
            prefix |= (b << shift);
            mask |= (0xffu << shift);
        }
        uint u = (prefix & 0x80000000u) ? (prefix & 0x7fffffffu) : ~prefix;
        tau = as_type<float>(u);
    }

    threadgroup uint surv_tg[640];
    threadgroup uint n_surv_sh;
    if (tid == 0u) n_surv_sh = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base_t = 0u; base_t < uint(NT); base_t += 256u) {
        uint t_idx = base_t + tid;
        uint ok = (t_idx < uint(NT) && pm_sh[t_idx] >= tau) ? 1u : 0u;
        uint s_inc = simd_prefix_inclusive_sum(ok);
        if (lane == 31u) sg_sum[sg] = s_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v_sg = lane < 8u ? sg_sum[lane] : 0u;
            uint p_sg = simd_prefix_exclusive_sum(v_sg);
            if (lane < 8u) sg_sum[lane] = p_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint base_out = n_surv_sh;
        uint pos = base_out + sg_sum[sg] + s_inc - ok;
        if (ok != 0u) surv_tg[pos] = t_idx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 255u) n_surv_sh = base_out + sg_sum[7] + s_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint n_surv = n_surv_sh;

    threadgroup float buf_v[512];
    threadgroup int buf_i[512];
    threadgroup int eq_i[512];
    threadgroup atomic_uint n_gt_a;
    threadgroup atomic_uint n_eq_a;
    if (tid == 0u) {
        atomic_store_explicit(&n_gt_a, 0u, memory_order_relaxed);
        atomic_store_explicit(&n_eq_a, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint stride = uint(NT) * 32u;
    for (uint iter_base = 0u; iter_base < uint(V); iter_base += stride) {
        for (uint s0 = 0u; s0 < n_surv; s0 += 8u) {
            uint s = s0 + sg;
            if (s < n_surv) {
                uint row = iter_base + surv_tg[s] * 32u + lane;
                if (row < uint(V)) {
                    float v = row_logits[row];
                    if (v > tau) {
                        uint pos = atomic_fetch_add_explicit(&n_gt_a, 1u, memory_order_relaxed);
                        if (pos < 512u) {
                            buf_v[pos] = v;
                            buf_i[pos] = int(row);
                        }
                    } else if (v == tau) {
                        uint pos = atomic_fetch_add_explicit(&n_eq_a, 1u, memory_order_relaxed);
                        if (pos < 512u) {
                            eq_i[pos] = int(row);
                        }
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_gt = atomic_load_explicit(&n_gt_a, memory_order_relaxed);
    uint n_eq = atomic_load_explicit(&n_eq_a, memory_order_relaxed);

    threadgroup float top_v[K];
    threadgroup int top_i[K];
    if (tid < uint(K)) {
        top_v[tid] = -INFINITY;
        top_i[tid] = int(tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n_gt <= 512u && (n_gt >= uint(K) || n_gt + n_eq <= 512u)) {
        uint M = n_gt;
        if (n_gt < uint(K)) {
            for (uint i = tid; i < n_eq; i += 256u) {
                buf_v[n_gt + i] = tau;
                buf_i[n_gt + i] = eq_i[i];
            }
            M = n_gt + n_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint idx = tid; idx < M; idx += 256u) {
            float mv = buf_v[idx];
            int mi = buf_i[idx];
            uint rank = 0u;
            for (uint j = 0u; j < M; ++j) {
                float ov = buf_v[j];
                int oi = buf_i[j];
                if (ov > mv || (ov == mv && oi < mi)) {
                    rank += 1u;
                }
            }
            if (rank < uint(K)) {
                top_v[rank] = mv;
                top_i[rank] = mi;
            }
        }
    } else {
        uint prefix = 0u;
        uint mask = 0u;
        uint rem = uint(K);
        for (int pass = 0; pass < 4; ++pass) {
            uint shift = uint(24 - pass * 8);
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint iter_base = 0u; iter_base < uint(V); iter_base += stride) {
                for (uint s0 = 0u; s0 < n_surv; s0 += 8u) {
                    uint s = s0 + sg;
                    if (s < n_surv) {
                        uint row = iter_base + surv_tg[s] * 32u + lane;
                        if (row < uint(V)) {
                            float fv = row_logits[row];
                            if ((as_type<uint>(fv) & 0x7fffffffu) > 0x7f800000u) {
                                fv = -INFINITY;
                            }
                            fv = (fv == 0.0f) ? 0.0f : fv;
                            uint u = as_type<uint>(fv);
                            uint key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                            if ((key & mask) == prefix) {
                                atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u, memory_order_relaxed);
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint c = atomic_load_explicit(&hist[255u - tid], memory_order_relaxed);
            uint s_inc = simd_prefix_inclusive_sum(c);
            if (lane == 31u) sg_sum[sg] = s_inc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint v_sg = lane < 8u ? sg_sum[lane] : 0u;
                uint p_sg = simd_prefix_exclusive_sum(v_sg);
                if (lane < 8u) sg_sum[lane] = p_sg;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tot_inc = s_inc + sg_sum[sg];
            uint tot_exc = tot_inc - c;
            if (tot_exc < rem && rem <= tot_inc) {
                chosen_bucket = 255u - tid;
                next_rem = rem - tot_exc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint b = chosen_bucket;
            rem = next_rem;
            prefix |= (b << shift);
            mask |= (0xffu << shift);
        }
        uint u = (prefix & 0x80000000u) ? (prefix & 0x7fffffffu) : ~prefix;
        float vk = as_type<float>(u);

        if (tid == 0u) atomic_store_explicit(&n_gt_a, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint iter_base = 0u; iter_base < uint(V); iter_base += stride) {
            for (uint s0 = 0u; s0 < n_surv; s0 += 8u) {
                uint s = s0 + sg;
                if (s < n_surv) {
                    uint row = iter_base + surv_tg[s] * 32u + lane;
                    if (row < uint(V)) {
                        float v = row_logits[row];
                        if (v > vk) {
                            uint pos = atomic_fetch_add_explicit(&n_gt_a, 1u, memory_order_relaxed);
                            if (pos < uint(K)) {
                                buf_v[pos] = v;
                                buf_i[pos] = int(row);
                            }
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_strict = atomic_load_explicit(&n_gt_a, memory_order_relaxed);
        if (tid < n_strict) {
            float mv = buf_v[tid];
            int mi = buf_i[tid];
            uint rank = 0u;
            for (uint j = 0u; j < n_strict; ++j) {
                float ov = buf_v[j];
                int oi = buf_i[j];
                if (ov > mv || (ov == mv && oi < mi)) rank += 1u;
            }
            top_v[rank] = mv;
            top_i[rank] = mi;
        }
        if (n_strict < uint(K)) {
            uint need = uint(K) - n_strict;
            threadgroup uint got_sh;
            if (tid == 0u) got_sh = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint iter_base = 0u; iter_base < uint(V); iter_base += stride) {
                for (uint s0 = 0u; s0 < n_surv; s0 += 8u) {
                    uint got_now = got_sh;
                    if (got_now >= need) break;
                    uint s = s0 + sg;
                    uint row = (s < n_surv) ? (iter_base + surv_tg[s] * 32u + lane) : uint(V);
                    uint hit = (row < uint(V) && row_logits[row] == vk) ? 1u : 0u;
                    uint s_inc = simd_prefix_inclusive_sum(hit);
                    if (lane == 31u) sg_sum[sg] = s_inc;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        uint v_sg = lane < 8u ? sg_sum[lane] : 0u;
                        uint p_sg = simd_prefix_exclusive_sum(v_sg);
                        if (lane < 8u) sg_sum[lane] = p_sg;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint off = sg_sum[sg] + s_inc - hit;
                    if (hit != 0u && got_now + off < need) {
                        top_v[n_strict + got_now + off] = vk;
                        top_i[n_strict + got_now + off] = int(row);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 255u) got_sh = got_now + sg_sum[7] + s_inc;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (got_sh >= need) break;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float glse = glse_sh;
    float temp = cfg[0];
    float top_p = cfg[1];
    float min_p = cfg[2];
    float u_draw = u_in[b_row];
    float lp0 = (top_v[0] > -INFINITY && glse > -INFINITY) ? (top_v[0] - glse) : -INFINITY;
    float min_thresh = (min_p > 0.0f) ? (lp0 + metal::log(min_p)) : -INFINITY;

    threadgroup float sg_pr[2];
    threadgroup float sg_qm[2];
    threadgroup float sg_qs[2];
    threadgroup float qc_sh[K];

    float my_lp = -INFINITY;
    float my_pr = 0.0f;
    if (tid < uint(K)) {
        float tv = top_v[tid];
        if (tv > -INFINITY && glse > -INFINITY) {
            my_lp = tv - glse;
            my_pr = metal::exp(my_lp);
        }
    }
    float pr_inc = simd_prefix_inclusive_sum(my_pr);
    if (sg < 2u && lane == 31u) sg_pr[sg] = pr_inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float cdf_exc = (pr_inc - my_pr) + ((sg == 1u) ? sg_pr[0] : 0.0f);

    bool keep = (tid < uint(K));
    if (top_p > 0.0f && top_p < 1.0f) {
        keep = keep && (cdf_exc < top_p);
    }
    if (min_p > 0.0f) {
        keep = keep && (my_lp >= min_thresh);
    }
    float scaled = (keep && my_lp > -INFINITY) ? (my_lp / temp) : -INFINITY;
    float sm_max = simd_max(scaled);
    if (sg < 2u && lane == 0u) sg_qm[sg] = sm_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = metal::max(sg_qm[0], (uint(K) > 32u) ? sg_qm[1] : -INFINITY);
    float ex = (scaled > -INFINITY && gmax > -INFINITY) ? metal::exp(scaled - gmax) : 0.0f;
    float ex_sum = simd_sum(ex);
    if (sg < 2u && lane == 0u) sg_qs[sg] = ex_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gsum = sg_qs[0] + ((uint(K) > 32u) ? sg_qs[1] : 0.0f);
    float qc = (tid < uint(K) && gsum > 0.0f) ? (ex / gsum) : 0.0f;
    uint out_base = b_row * uint(K);
    if (tid < uint(K)) {
        qc_sh[tid] = qc;
        out_qc[out_base + tid] = qc;
        out_v[out_base + tid] = top_v[tid];
        out_i[out_base + tid] = top_i[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float acc_p = 0.0f;
        int picked = top_i[0];
        int last_nz = top_i[0];
        bool found = false;
        for (uint j = 0u; j < uint(K); ++j) {
            float p = qc_sh[j];
            if (p > 0.0f) {
                last_nz = top_i[j];
                acc_p += p;
                if (!found && acc_p > u_draw) {
                    picked = top_i[j];
                    found = true;
                }
            }
        }
        out_tok[b_row] = found ? picked : last_nz;
    }
"""


@functools.cache
def _markov_add_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="ds41_dspark_markov_add_r256",
        input_names=["m", "w2", "base_logits"],
        output_names=["out"],
        source=_MARKOV_ADD_SRC,
        ensure_row_contiguous=True,
    )


@functools.cache
def _markov_argmax_p1_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="ds41_dspark_markov_argmax_p1_r256",
        input_names=["m", "w2", "base_logits"],
        output_names=["part_v", "part_i"],
        source=_MARKOV_ARGMAX_P1_SRC,
        ensure_row_contiguous=True,
    )


@functools.cache
def _markov_argmax_p2_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="ds41_dspark_markov_argmax_p2_r256",
        input_names=["part_v", "part_i"],
        output_names=["out_tok"],
        source=_MARKOV_ARGMAX_P2_SRC,
        ensure_row_contiguous=True,
    )


@functools.cache
def _markov_topk_lse_p1_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="ds41_dspark_markov_topk_draw_p1_r256",
        input_names=["m", "w2", "base_logits"],
        output_names=["tmp_logits", "part_m", "part_s"],
        source=_MARKOV_TOPK_LSE_P1_SRC,
        ensure_row_contiguous=True,
    )


@functools.cache
def _markov_topk_lse_p2_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="ds41_dspark_markov_topk_draw_p2_r256",
        input_names=["tmp_logits", "part_m", "part_s", "cfg", "u_in"],
        output_names=["out_tok", "out_qc", "out_i", "out_v", "out_lse"],
        source=_MARKOV_TOPK_LSE_P2_SRC,
        ensure_row_contiguous=True,
    )


def _fused_markov_ok(w2_mod, base_logits: mx.array, m: mx.array) -> bool:
    if (
        not env_bool("GMLX_DSPARK_FUSED_MARKOV", True)
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or type(w2_mod) is not nn.Linear
        or "bias" in w2_mod
    ):
        return False
    w = w2_mod.weight
    return (
        w.ndim == 2
        and w.dtype == mx.bfloat16
        and int(w.shape[1]) == 256
        and int(w.shape[0]) > 0
        and int(base_logits.shape[-1]) == int(w.shape[0])
        and int(m.shape[-1]) == 256
        and base_logits.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and m.dtype in (mx.bfloat16, mx.float16, mx.float32)
    )


def _fused_markov_add(w2_weight: mx.array, base_row: mx.array, m_vec: mx.array) -> mx.array:
    V = int(w2_weight.shape[0])
    n_tgs = (V + 31) // 32
    return _markov_add_kernel()(
        inputs=[m_vec, w2_weight, base_row],
        template=[("V", V)],
        grid=(n_tgs * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, V)],
        output_dtypes=[mx.float32],
    )[0]


@functools.cache
def _markov_argmax_b_p1_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="ds41_dspark_markov_argmax_b_p1_r256",
        input_names=["m", "w2", "base_logits"],
        output_names=["part_v", "part_i"],
        source=_MARKOV_ARGMAX_B_P1_SRC,
        ensure_row_contiguous=True,
    )


@functools.cache
def _markov_argmax_b_p2_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="ds41_dspark_markov_argmax_b_p2_r256",
        input_names=["part_v", "part_i"],
        output_names=["out_tok"],
        source=_MARKOV_ARGMAX_B_P2_SRC,
        ensure_row_contiguous=True,
    )


def _fused_markov_argmax_batch(
    w2_weight: mx.array, base_rows: mx.array, m_mat: mx.array
) -> mx.array:
    B = int(base_rows.shape[0])
    V = int(w2_weight.shape[0])
    if not (2 <= B <= 4 and V >= 1):
        raise ValueError(
            f"_fused_markov_argmax_batch requires 2 <= B <= 4 and V >= 1 (got B={B}, V={V})"
        )
    ntgs = min(_MARKOV_ARGMAX_MAX_TGS, (V + 31) // 32)
    pv, pi = _markov_argmax_b_p1_kernel()(
        inputs=[m_mat, w2_weight, base_rows],
        template=[("V", V), ("BS", B)],
        grid=(ntgs * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, ntgs), (B, ntgs)],
        output_dtypes=[mx.float32, mx.int32],
    )
    return _markov_argmax_b_p2_kernel()(
        inputs=[pv, pi],
        template=[("NT", ntgs)],
        grid=(256, B, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, 1)],
        output_dtypes=[mx.int32],
    )[0]


def _fused_markov_argmax(
    w2_weight: mx.array, base_row: mx.array, m_vec: mx.array
) -> mx.array:
    V = int(w2_weight.shape[0])
    if V < 1:
        raise ValueError(f"_fused_markov_argmax requires V >= 1 (got V={V})")
    ntgs = min(_MARKOV_ARGMAX_MAX_TGS, (V + 31) // 32)
    pv, pi = _markov_argmax_p1_kernel()(
        inputs=[m_vec, w2_weight, base_row],
        template=[("V", V)],
        grid=(ntgs * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(ntgs,), (ntgs,)],
        output_dtypes=[mx.float32, mx.int32],
    )
    return _markov_argmax_p2_kernel()(
        inputs=[pv, pi],
        template=[("NT", ntgs)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 1)],
        output_dtypes=[mx.int32],
    )[0]


@functools.cache
def _markov_topk_lse_b_p1_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="ds41_dspark_markov_topk_draw_b_p1_r256",
        input_names=["m", "w2", "base_logits"],
        output_names=["tmp_logits", "part_m", "part_s"],
        source=_MARKOV_TOPK_LSE_B_P1_SRC,
        ensure_row_contiguous=True,
    )


@functools.cache
def _markov_topk_lse_b_p2_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="ds41_dspark_markov_topk_draw_b_p2_r256",
        input_names=["tmp_logits", "part_m", "part_s", "cfg", "u_in"],
        output_names=["out_tok", "out_qc", "out_i", "out_v", "out_lse"],
        source=_MARKOV_TOPK_LSE_B_P2_SRC,
        ensure_row_contiguous=True,
    )


def _fused_markov_topk_draw_batch(
    w2_weight: mx.array,
    base_rows: mx.array,
    m_mat: mx.array,
    k: int,
    cfg: mx.array,
    u_in: mx.array,
):
    """Batched (2 <= B <= 4) fused Markov projection + exact top-K + LSE + draw.

    Returns ``(out_tok [B, 1], out_qc [B, k], out_i [B, k], out_v [B, k], out_lse [B, 1])``.
    Falls back to float32 MLX ops when Metal is unavailable or default device is CPU.
    """
    B = int(base_rows.shape[0])
    V = int(w2_weight.shape[0])
    if not (2 <= B <= 4 and 1 <= k <= _SHARP_CAND_MAX_K and V >= k):
        raise ValueError(
            f"_fused_markov_topk_draw_batch requires 2 <= B <= 4, "
            f"1 <= k <= {_SHARP_CAND_MAX_K}, V >= k (got B={B}, k={k}, V={V})"
        )
    if (
        mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or w2_weight.dtype != mx.bfloat16
        or w2_weight.ndim != 2
        or int(w2_weight.shape[1]) != 256
        or m_mat.shape != (B, 256)
        or _markov_topk_lse_b_p1_kernel() is None
    ):
        li = base_rows.astype(mx.float32) + (
            m_mat.astype(mx.float32) @ w2_weight.astype(mx.float32).T
        )
        li = mx.where(mx.isnan(li), mx.array(-float("inf"), mx.float32), li)
        lse = mx.logsumexp(li, axis=-1, keepdims=True)
        order = mx.argsort(-li, axis=-1)[:, :k]
        top_v = mx.take_along_axis(li, order, axis=-1)
        top_i = order.astype(mx.int32)
        lp = top_v - lse
        pr = mx.exp(lp)
        cdf_exc = mx.cumsum(pr, axis=-1) - pr
        temp = cfg[0]
        top_p = cfg[1]
        min_p = cfg[2]
        keep = mx.ones((B, k), dtype=mx.bool_)
        keep = mx.where((top_p > 0.0) & (top_p < 1.0), keep & (cdf_exc < top_p), keep)
        min_thresh = lp[:, :1] + mx.log(mx.maximum(min_p, mx.array(1e-38, mx.float32)))
        keep = mx.where(min_p > 0.0, keep & (lp >= min_thresh), keep)
        scaled = mx.where(
            keep & (lp > -float("inf")), lp / temp, mx.array(-float("inf"), mx.float32)
        )
        qc = mx.softmax(scaled, axis=-1)
        qc = mx.where(mx.isnan(qc), mx.zeros_like(qc), qc)
        cdf = mx.cumsum(qc, axis=-1)
        hit = (cdf > u_in.reshape(B, 1)) & (qc > 0.0)
        idx_k = mx.arange(k, dtype=mx.int32)[None]
        first_pos = mx.min(mx.where(hit, idx_k, mx.array(k, mx.int32)), axis=-1)
        last_nz = mx.max(mx.where(qc > 0.0, idx_k, mx.array(0, mx.int32)), axis=-1)
        pos = mx.where(first_pos < k, first_pos, last_nz)
        out_tok = mx.take_along_axis(top_i, pos[:, None], axis=-1)
        return out_tok, qc, top_i, top_v, lse

    ntgs = min(_MARKOV_ARGMAX_MAX_TGS, (V + 31) // 32)
    tmp_logits, pm, ps = _markov_topk_lse_b_p1_kernel()(
        inputs=[m_mat, w2_weight, base_rows],
        template=[("V", V), ("BS", B)],
        grid=(ntgs * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, V), (B, ntgs), (B, ntgs)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return _markov_topk_lse_b_p2_kernel()(
        inputs=[tmp_logits, pm, ps, cfg, u_in],
        template=[("V", V), ("NT", ntgs), ("K", k)],
        grid=(256, B, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, 1), (B, k), (B, k), (B, k), (B, 1)],
        output_dtypes=[mx.int32, mx.float32, mx.int32, mx.float32, mx.float32],
    )


def _fused_markov_topk_draw(
    w2_weight: mx.array,
    base_row: mx.array,
    m_vec: mx.array,
    k: int,
    cfg: mx.array,
    u_in: mx.array,
):
    """Fused Markov projection + exact top-K + full-vocab LSE + sharpened draw.

    Returns ``(out_tok [1, 1], out_qc [1, k], out_i [1, k], out_v [1, k], out_lse [1, 1])``.
    """
    V = int(w2_weight.shape[0])
    if not (1 <= k <= _SHARP_CAND_MAX_K and V >= k):
        raise ValueError(
            f"_fused_markov_topk_draw requires 1 <= k <= {_SHARP_CAND_MAX_K} "
            f"and V >= k (got k={k}, V={V})"
        )
    ntgs = min(_MARKOV_ARGMAX_MAX_TGS, (V + 31) // 32)
    tmp_logits, pm, ps = _markov_topk_lse_p1_kernel()(
        inputs=[m_vec, w2_weight, base_row],
        template=[("V", V)],
        grid=(ntgs * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(V,), (ntgs,), (ntgs,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return _markov_topk_lse_p2_kernel()(
        inputs=[tmp_logits, pm, ps, cfg, u_in],
        template=[("V", V), ("NT", ntgs), ("K", k)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 1), (1, k), (1, k), (1, k), (1, 1)],
        output_dtypes=[mx.int32, mx.float32, mx.int32, mx.float32, mx.float32],
    )


def _sharp_draw_sparse(
    row: mx.array, temp: float, top_k: int, top_p: float, min_p: float = 0.0
):
    """Draw one token from the sharpened proposal over ``row`` [1, V] and
    return a compact ``SparseQRow`` when top-k candidate selection applies,
    avoiding a full-vocab float32 scatter on every Markov step."""
    vocab = int(row.shape[-1])
    if not 0 < top_k <= _SHARP_CAND_MAX_K or vocab < _spec_topk.HIER_MIN_V:
        from gmlx.spec.speculative import _sharp_draw

        idx, q = _sharp_draw(row, temp, top_k, top_p, min_p)
        return idx, q[0]
    x = row.astype(mx.float32)
    lse = mx.logsumexp(x, axis=-1, keepdims=True)
    ids = _spec_topk.topk_ids(x, top_k)
    lp = mx.take_along_axis(x, ids, axis=-1) - lse
    order = mx.argsort(-lp, axis=-1)
    ids = mx.take_along_axis(ids, order, axis=-1)
    lp = mx.take_along_axis(lp, order, axis=-1)
    keep = mx.ones(lp.shape, dtype=mx.bool_)
    if 0.0 < top_p < 1.0:
        pr = mx.exp(lp)
        keep = (mx.cumsum(pr, axis=-1) - pr) < top_p
    if min_p > 0.0:
        keep = keep & (lp >= lp[:, :1] + math.log(min_p))
    qc = mx.softmax(mx.where(keep, lp, -float("inf")) / temp, axis=-1)
    at = mx.random.categorical(mx.log(qc), axis=-1)
    idx = mx.take_along_axis(ids, at[:, None], axis=-1)[:, 0]
    return idx, SparseQRow(qc[0], ids[0], vocab)


def _trim_stash(stash: Optional[DraftStash], n: int) -> None:
    if stash is None:
        return
    for rows in (stash.q, stash.pq, stash.top2):
        if rows is not None:
            del rows[n:]


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _scalar_i32(v) -> mx.array:
    if isinstance(v, mx.array):
        if v.size != 1:
            raise ValueError(f"expected scalar counted offset, got shape {v.shape}")
        return v.astype(mx.int32).reshape(())
    return mx.array(int(v), dtype=mx.int32)


def _same_lm_head(a, b) -> bool:
    if a is b:
        return True
    if a is None or b is None:
        return False
    sa = getattr(a, "__self__", None)
    sb = getattr(b, "__self__", None)
    return (
        sa is not None
        and sa is sb
        and getattr(a, "__func__", None) is getattr(b, "__func__", None)
    )


@dataclass
class DeepseekV41DSparkConfig:
    """Drafter config. ``text`` is a ``deepseek_v41.ModelArgs`` carrying the
    drafter's own expert count, top-k, and ratio-0 ``compress_ratios``."""

    text: Any
    n_stages: int = 3
    draft_len: int = 5
    noise_token_id: int = 128799
    target_layer_ids: tuple = (37, 38, 39)
    markov_rank: int = 256
    block_size: int = 6
    native_block_size: int | None = None
    sample_from_anchor: bool = True
    has_confidence_head: bool = True


class DSparkV41Attention(v41.DeepseekV41Attention):
    """Ratio-0 non-causal V4.1 attention for DSpark draft blocks."""

    def front_dspark(self, x, pos_offset, raw_q: bool = False) -> list:
        """Cache-independent projections and RoPE for DSpark draft stages."""
        B, L, _ = x.shape
        q_residual = kv = None
        qa_out = kv_out = None
        if self._qa_kv_fused is not None:
            fused_out = self._qa_kv_fused(x)
            if (
                self.q_norm.eps == self.kv_norm.eps
                and self.q_norm.weight is not None
                and self._qa_rows == self.q_norm.weight.shape[0]
            ):
                pair = v41._rope_kernels.qa_kv_norm_rope_qat(
                    fused_out,
                    self.q_norm.weight,
                    self.kv_norm.weight,
                    self.q_norm.eps,
                    self.rope,
                    pos_offset,
                    do_qat=False,
                    training=self.training,
                )
                if pair is not None:
                    q_residual, kv = pair
            if q_residual is None:
                qa_out, kv_out = (
                    fused_out[..., : self._qa_rows],
                    fused_out[..., self._qa_rows :],
                )
        if q_residual is None:
            q_residual = self.q_norm(self.wq_a(x) if qa_out is None else qa_out)

        q_raw = self.wq_b(q_residual).reshape(
            B, L, self.n_heads, self.head_dim
        )
        if raw_q:
            q = q_raw.transpose(0, 2, 1, 3)
        else:
            q = v41._rope_kernels.transpose_rope_q(
                q_raw, self.rope, pos_offset, self.training
            )
            if q is None:
                q = self.rope(q_raw.transpose(0, 2, 1, 3), pos_offset)

        if kv is None:
            kv = self.kv_norm(
                self.wkv(x) if kv_out is None else kv_out
            ).reshape(B, 1, L, self.head_dim)
            kv = self.rope(kv, pos_offset)
        return [q, kv]

    def middle_dspark(
        self,
        q,
        kv,
        cache,
        counted=None,
        dead_i32=None,
        *,
        pos_offset=None,
        raw_q: bool = False,
        want_grouped_out: bool = False,
    ):
        """Non-causal ring KV read and SDPA for one DSpark draft stage."""
        B, _, L, D = q.shape
        attn_mask = None
        if isinstance(cache, _BatchRingCache):
            rings: List[Optional[mx.array]] = []
            lens: List[int] = []
            for rc in cache.rows:
                win = int(rc.max_size) - 1
                if rc.keys is not None and rc._idx > 0:
                    lo = max(0, int(rc._idx) - win)
                    rk = rc.keys[..., lo : rc._idx, :]
                    rings.append(rk)
                    lens.append(int(rk.shape[2]))
                else:
                    rings.append(None)
                    lens.append(0)
            max_ring = max(lens) if lens else 0
            if max_ring > 0:
                padded: List[mx.array] = []
                pads: List[int] = []
                for rk, lr in zip(rings, lens):
                    pad = max_ring - lr
                    pads.append(pad)
                    if rk is None:
                        padded.append(mx.zeros((1, 1, max_ring, D), dtype=kv.dtype))
                    else:
                        if rk.dtype != kv.dtype:
                            rk = rk.astype(kv.dtype)
                        if pad > 0:
                            rk = mx.concatenate(
                                [mx.zeros((1, 1, pad, D), dtype=kv.dtype), rk],
                                axis=2,
                            )
                        padded.append(rk)
                ring_kv = mx.concatenate(padded, axis=0)
                kv_all = mx.concatenate([ring_kv, kv], axis=2)
                if any(p > 0 for p in pads):
                    cols = mx.arange(max_ring + L, dtype=mx.int32)[None]
                    pad_arr = mx.array(pads, dtype=mx.int32)[:, None]
                    attn_mask = (cols >= pad_arr).reshape(B, 1, 1, max_ring + L)
            else:
                kv_all = kv
        elif cache is not None and cache.keys is not None and cache._idx > 0:
            win = int(cache.max_size) - 1
            if counted is not None:
                dead, most = counted
                if dead_i32 is None:
                    dead_i32 = _scalar_i32(dead)
                idx = int(cache._idx)
                base = max(0, idx - int(most) - win)
                ring_kv = cache.keys[..., base:idx, :]
                kv_all = mx.concatenate([ring_kv, kv], axis=2)
                pos = mx.arange(base, idx, dtype=mx.int32)
                live_end = mx.array(idx, dtype=mx.int32) - dead_i32
                live_start = mx.maximum(mx.array(0, dtype=mx.int32), live_end - win)
                ring_ok = (pos >= live_start) & (pos < live_end)
                valid = mx.concatenate([ring_ok, mx.ones((L,), dtype=mx.bool_)], axis=0)
                attn_mask = valid.reshape(1, 1, 1, int(kv_all.shape[2]))
            elif isinstance(cache, BufferedRotatingKVCache):
                lo = max(0, int(cache._idx) - win)
                kv_all = mx.concatenate([cache.keys[..., lo : cache._idx, :], kv], axis=2)
            else:
                ordered = cache._temporal_order(cache.keys)
                if int(ordered.shape[2]) > win:
                    ordered = ordered[..., -win:, :]
                kv_all = mx.concatenate([ordered, kv], axis=2)
        else:
            kv_all = kv

        sinks = self._cached_sink(q.dtype)
        if not self.training and v41._nax_sparse_decode_ok(q):
            import mlx_kquant as kq

            ep, ei = v41._records._win_empty(B, L, D, q.dtype)
            wmask = (
                None
                if attn_mask is None
                else mx.broadcast_to(
                    attn_mask[:, 0], (B, L, int(kv_all.shape[2]))
                )
            )
            rkw = {}
            if raw_q and pos_offset is not None:
                gf = bool(
                    want_grouped_out
                    and B > 1
                    and hasattr(self.wo_a, "call_folded")
                )
                rkw = {
                    "rope_freqs": self.rope.tail_freqs(inverse=False),
                    "rope_offsets": v41._rope_kernels._offset_vec(
                        pos_offset, B, self.rope.freq_scale
                    ),
                    "rope_o_inv": bool(want_grouped_out),
                    "o_groups": self.o_groups if want_grouped_out else 0,
                    "o_group_first": gf,
                }
            out = kq.sdpa_sparse_decode(
                q, kv_all, ep, ei, self.scale, sinks=sinks, win_mask=wmask, **rkw
            )
            return (out, bool(raw_q and want_grouped_out)) if raw_q else out
        qf = self.rope(q, pos_offset) if (raw_q and pos_offset is not None) else q
        out = v41.scaled_dot_product_attention(
            qf,
            kv_all,
            kv_all,
            cache=None,
            scale=self.scale,
            mask=attn_mask,
            sinks=sinks,
        )
        return (out, False) if raw_q else out

    def __call__(self, x, mask, caches, offset, streams, n_prep=0, pub=None):
        del mask, offset, streams, n_prep, pub
        B, L, _ = x.shape
        if isinstance(caches, tuple):
            cache = caches[0]
            counted = caches[1] if len(caches) > 1 else None
        else:
            cache = caches
            counted = None

        if counted is not None:
            dead, _ = counted
            dead_i32 = _scalar_i32(dead)
            pos_offset: Any = mx.array(int(cache.offset), dtype=mx.int32) - dead_i32
        else:
            dead_i32 = None
            pos_offset = cache.offset if cache is not None else 0

        use_rope = L <= 16 and v41._records._sdpa_rope_ok_attn(self, B, L)
        q, kv = self.front_dspark(x, pos_offset, raw_q=use_rope)
        if use_rope:
            out, grouped = self.middle_dspark(
                q, kv, cache, counted, dead_i32,
                pos_offset=pos_offset, raw_q=True, want_grouped_out=True,
            )
            if grouped:
                gf = bool(B > 1 and hasattr(self.wo_a, "call_folded"))
                return self.epilogue_grouped(out, B, L, group_first=gf)
        else:
            out = self.middle_dspark(q, kv, cache, counted, dead_i32)
        return self._project(out, pos_offset, B, L)


class _DSparkV41Stage(nn.Module):
    """One V4.1 DSpark block (single-pass lagged mHC + non-causal attention +
    MoE) and its persistent main-row KV append."""

    def __init__(self, args, layer_idx: int):
        super().__init__()
        self.block = v41.DeepseekV41Block(args, layer_idx)
        self.block.attn = DSparkV41Attention(args, layer_idx)

    def append_main_rows(
        self, main_x: mx.array, cache, lengths: Optional[List[int]] = None
    ) -> None:
        """Project ``main_x`` rows through this stage's attn_norm into its KV ring."""
        attn = self.block.attn
        x_in = self.block.attn_norm(main_x)
        B, S, _ = x_in.shape
        offset = cache.offset
        kv = attn.kv_norm(attn.wkv(x_in)).reshape(B, 1, S, attn.head_dim)
        kv = attn.rope(kv, offset)
        if isinstance(cache, _BatchRingCache):
            for r, rc in enumerate(cache.rows):
                n = S if lengths is None else int(lengths[r])
                if n > 0:
                    rc.update_and_fetch(
                        kv[r : r + 1, :, :n, :], mx.zeros((1, 1, n, 0))
                    )
        else:
            cache.update_and_fetch(kv, mx.zeros((B, 1, S, 0)))


class DeepseekV41DSparkDrafter(nn.Module):
    """DeepSeek-V4.1 DSpark drafter following BatchDrafterProtocol."""

    supports_greedy_draft_argmax = True
    supports_q_stash = True
    supports_batch_stoch = True
    supports_deferred_row_cut = True
    supports_lazy_bonus = True
    prefer_requested_block_size = False
    cap_at_configured_depth = True
    uses_shared_kv = False
    supports_kv_sidecar = False
    requires_owned_engine = True
    keeps_rows_apart = True
    verify_marks = frozenset({1, 2, 4, 8, 16, 32})
    verify_ahead = 1

    def __init__(self, config: DeepseekV41DSparkConfig):
        super().__init__()
        self.config = config
        args = config.text
        n_stages = int(config.n_stages)
        self._native_block_size = (
            native_block_size(config) or int(config.block_size)
        )
        if not (
            2 <= int(config.block_size) <= MTP_UNDO_WIDTH
            and 2 <= self._native_block_size <= MTP_UNDO_WIDTH
        ):
            raise ValueError(
                f"DeepseekV41DSparkDrafter drafts verify blocks of 2 to "
                f"{MTP_UNDO_WIDTH}; got block_size={config.block_size}, "
                f"native_block_size={self._native_block_size}"
            )
        if max(int(config.block_size), self._native_block_size) > config.draft_len + 1:
            raise ValueError(
                f"block_size {config.block_size} / native_block_size "
                f"{self._native_block_size} exceeds draft_len + 1 "
                f"({config.draft_len + 1})"
            )
        self._draft_len = int(config.draft_len)
        self._noise_token_id = int(config.noise_token_id)
        self._sliding_window = int(args.sliding_window)
        # Ring holds sliding_window + 1 rows so block queries see all
        # sliding_window main rows (win = max_size - 1 = sliding_window).
        self._ring_max_size = self._sliding_window + 1
        self._hc_mult = int(args.hc_mult)
        self._hidden = int(args.hidden_size)
        self._n_targets = len(config.target_layer_ids)
        self._sample_from_anchor = bool(config.sample_from_anchor)
        self._has_confidence = bool(config.has_confidence_head)
        self.hidden_capture_limit = self._sliding_window

        self.stages = [_DSparkV41Stage(args, layer_idx=k) for k in range(n_stages)]
        self.main_proj = nn.Linear(
            self._hidden * self._n_targets, self._hidden, bias=False
        )
        self.main_norm = nn.RMSNorm(self._hidden, eps=args.rms_norm_eps)
        self.norm = nn.RMSNorm(self._hidden, eps=args.rms_norm_eps)
        self.markov_w1 = nn.Embedding(args.vocab_size, config.markov_rank)
        self.markov_w2 = nn.Linear(config.markov_rank, args.vocab_size, bias=False)
        if self._has_confidence:
            self.confidence_proj = nn.Linear(
                self._hidden + config.markov_rank, 1, bias=False
            )

        self._confidence_tau = _env_float("GMLX_DSPARK_CONF", 0.22)
        self._rows = max(
            2, min(int(_env_float("GMLX_DSPARK_ROWS", self._draft_len)), self._draft_len)
        )

        self._input_embed = None
        self._lm_head_fn = None
        self._cache: List[Any] = []
        object.__setattr__(self, "_pending_cut", None)
        object.__setattr__(self, "_stage_records", None)

        self.accept_lens: List[float] = []
        self.draft_lens: List[int] = []

    @staticmethod
    def _release_table(table: dict) -> None:
        try:
            import mlx_kquant as kq
        except ImportError:
            table.clear()
            return
        for segs in table.values():
            if not isinstance(segs, dict):
                continue
            for rec in segs.values():
                if isinstance(rec, tuple):
                    kq.fuse_release(rec[0])
            segs.clear()
        table.clear()

    def _release_stage_records(self) -> None:
        state = vars(self).get("_stage_records")
        if not state:
            return
        object.__setattr__(self, "_stage_records", None)
        self._release_table(state[1])

    def _run_stages_recorded(
        self,
        x: mx.array,
        counted,
        lm_slice: Optional[tuple[int, int]] = None,
    ):
        """Run the 3 DSpark stages + collapse + norm + lm_head with direct
        Metal replay across segments (or as one whole-drafter direct tape at
        B == 1 when rings are at full window), or return None."""
        from gmlx.models.kq_levers import (
            RecordTable,
            has_lora,
            record_graph,
            replay_graph,
        )
        from gmlx.stream.moe_experts import control_dicts, controls_on

        v41_rec = v41._records
        batched = self._is_batched()
        if (
            self.training
            or not v41_rec.enabled()
            or self._hc_mult != 4
            or mx.default_device() != mx.gpu
            or not mx.metal.is_available()
            or not self.stages
            or len(self._cache) != len(self.stages)
            or (batched and counted is not None)
        ):
            return None
        if vars(self).get("_kq_streaming"):
            self._release_stage_records()
            return None
        n_rows = int(x.shape[0]) * int(x.shape[1])
        blocks = [s.block for s in self.stages]
        if vars(self).get("_stage_records") is None and (
            v41_rec._layers_streamed_or_swapped(blocks, n_rows)
        ):
            return None
        if any(
            has_lora(b)
            or b.ffn.gate.hash
            or b.attn.sharding_group is not None
            or b.ffn.sharding_group is not None
            for b in blocks
        ):
            return None

        B, L = int(x.shape[0]), int(x.shape[1])
        h_probe = mx.broadcast_to(x[:, :, None, :], (B, L, 4, x.shape[2]))
        use_m1 = self.stages[0].block.attn_hc.m1_fused_ok(h_probe)
        use_wide = (
            not use_m1 and self.stages[0].block.attn_hc.wide_fused_ok(h_probe)
        )
        if not use_m1 and not use_wide:
            return None

        if batched:
            off_raw = self._cache[0].offset
            if not isinstance(off_raw, mx.array) or off_raw.shape != (B,):
                return None
            # Verify all stages share the same per-row offsets.
            off_list = [int(c.offset) for c in self._cache[0].rows]
            for sc in self._cache[1:]:
                if [int(c.offset) for c in sc.rows] != off_list:
                    return None
            pos_at = mx.contiguous(
                off_raw if off_raw.dtype == mx.int32 else off_raw.astype(mx.int32)
            )
            dead_i32 = None
            off0 = None
        else:
            off0 = int(self._cache[0].offset)
            if any(int(c.offset) != off0 for c in self._cache[1:]):
                return None
            if counted is not None:
                dead, _ = counted
                dead_i32 = _scalar_i32(dead)
                pos_at = mx.array(off0, dtype=mx.int32) - dead_i32
            else:
                dead_i32 = None
                pos_at = mx.array(off0, dtype=mx.int32)

        epoch = v41_rec._EPOCH[0]
        lm_head = self._lm_head_fn
        head_mod = (
            lm_head
            if isinstance(lm_head, nn.Module)
            else getattr(lm_head, "__self__", None)
        )
        heads = (
            (self.norm, head_mod)
            if isinstance(head_mod, nn.Module)
            else (self.norm,)
        )
        state = vars(self).get("_stage_records")
        blocks_t = tuple(blocks)
        if (
            state is None
            or state[0] != epoch
            or len(state[7]) != len(blocks_t)
            or not all(map(operator.is_, state[7], blocks_t))
            or not _same_lm_head(state[5], lm_head)
            or not v41_rec._same(state[2])
        ):
            if state is not None:
                self._release_table(state[1])
            dicts = [d for b in blocks for d in control_dicts(b.ffn)]
            leaves = v41_rec._leaves(blocks, heads)
            stream_entries = v41_rec._stream_entries(blocks)
            state = (
                epoch,
                RecordTable(self._release_table),
                leaves,
                dicts,
                set(),
                lm_head,
                stream_entries,
                blocks_t,
            )
            object.__setattr__(self, "_stage_records", state)
        _, table, _, dicts, checked, _, stream_entries, _ = state
        if v41_rec._stream_entries_blocked(stream_entries, n_rows):
            self._release_stage_records()
            return None
        if controls_on(dicts):
            return None

        seg_rope = all(v41_rec._sdpa_rope_ok(blk, B, L) for blk in blocks)
        key = (B, L, x.dtype, pos_at.ndim, use_m1, lm_slice, seg_rope)
        segs = table.get(key)
        if segs is None:
            # First call runs plain so lazy caches and probes settle.
            table[key] = False
            return None
        if segs is False:
            # Pre-populate any cached RoPE frequency constants before recording.
            freqs = []
            for b in blocks:
                attn = b.attn
                freqs.append(attn.rope._get_freqs(attn.head_dim, False))
                freqs.append(attn.rope._get_freqs(attn.head_dim, True))
                if hasattr(attn.rope, "tail_freqs"):
                    freqs.append(attn.rope.tail_freqs(inverse=False))
                    freqs.append(attn.rope.tail_freqs(inverse=True))
            p0_const = mx.contiguous(
                mx.broadcast_to(
                    mx.array([[[1.0, 0.0, 0.0, 0.0]]], dtype=mx.float32),
                    (B, L, 4),
                )
            )
            mx.eval(*freqs, p0_const)
            segs = table[key] = {"_p0": p0_const}

        p0_const = segs["_p0"]

        def _seg(name, ins: list, build):
            rec = segs.get(name)
            if isinstance(rec, tuple):
                if rec[0] not in checked and v41_rec.DIRECT_ONLY[0]:
                    import mlx_kquant as kq

                    st = kq.fused_direct_info(rec[0]).get("state")
                    if st == "replay":
                        checked.add(rec[0])
                    elif st == "refused":
                        kq.fuse_release(rec[0])
                        segs[name] = "built"
                        return build(*ins)
                return replay_graph(rec, ins)
            outs = build(*ins)
            if rec is None:
                made = record_graph(ins, outs, v41_rec.DIRECT_ONLY[0], v41_rec.LEVEL)
                segs[name] = made if made is not None else "built"
            return outs

        # Single-tape whole-drafter direct replay at B == 1 when every stage
        # ring is a full-window BufferedRotatingKVCache on NAX SDPA (eliminates
        # all 3 inter-stage Python/MLX breaks).
        if (
            not batched
            and use_m1
            and all(blk.attn.head_dim == 512 for blk in blocks)
            and L <= 16
            and x.dtype in v41._v4._SPARSE_KERNEL_DTYPES
            and v41._v4._sparse_kernel_ok()
            and v41._nax_sparse_decode_enabled()
            and all(
                isinstance(c, BufferedRotatingKVCache)
                and c.keys is not None
                and c.keys.dtype == x.dtype
                and int(getattr(c, "keep", 0) or 0) == 0
                and int(c.max_size) == int(self._cache[0].max_size)
                for c in self._cache
            )
        ):
            win = int(self._cache[0].max_size) - 1
            caps = tuple(int(c.keys.shape[2]) for c in self._cache)
            if counted is None and all(int(c._idx) >= win for c in self._cache):
                import mlx_kquant as kq

                ep, ei = v41_rec._win_empty(1, L, 512, x.dtype)
                arange_win = segs.get(("_ar", win))
                if arange_win is None:
                    arange_win = mx.arange(win, dtype=mx.int32)
                    mx.eval(arange_win)
                    segs[("_ar", win)] = arange_win
                lo_arrs = [
                    mx.array(int(c._idx) - win, dtype=mx.int32)
                    for c in self._cache
                ]
                w_ins = [
                    x,
                    p0_const,
                    pos_at,
                    *[c.keys for c in self._cache],
                    *lo_arrs,
                ]
                n_stg = len(blocks)
                use_sdpa_rope = all(
                    v41_rec._sdpa_rope_ok(blk, 1, L) for blk in blocks
                )
                sinks_l = [blk.attn._cached_sink(x.dtype) for blk in blocks]
                rfreqs_l = (
                    [blk.attn.rope.tail_freqs(inverse=False) for blk in blocks]
                    if use_sdpa_rope
                    else None
                )

                def _whole_dspark(*args):
                    x_in, p0_in, at_in = args[0], args[1], args[2]
                    k_bufs = args[3 : 3 + n_stg]
                    los = args[3 + n_stg : 3 + 2 * n_stg]
                    h_cur = mx.contiguous(
                        mx.broadcast_to(
                            x_in[:, :, None, :],
                            (x_in.shape[0], x_in.shape[1], 4, x_in.shape[2]),
                        )
                    )
                    b0_l = blocks[0]
                    mr, ssq = b0_l.attn_hc.front_m1(h_cur)
                    ax, apre_l, apost_l, acomb_l = b0_l.attn_hc.lag_collapse_m1(
                        h_cur, mr, ssq, b0_l.attn_norm.weight, p0_in
                    )
                    q_l, kv_l = b0_l.attn.front_dspark(
                        ax, at_in, raw_q=use_sdpa_rope
                    )
                    rk = mx.take(k_bufs[0], arange_win + los[0], axis=2)
                    kv_all = mx.concatenate([rk, kv_l], axis=2)
                    rkw0 = (
                        {
                            "rope_freqs": rfreqs_l[0],
                            "rope_offsets": v41._rope_kernels._offset_vec(
                                at_in, 1, b0_l.attn.rope.freq_scale
                            ),
                            "rope_o_inv": True,
                            "o_groups": b0_l.attn.o_groups,
                        }
                        if use_sdpa_rope
                        else {}
                    )
                    raw_l = kq.sdpa_sparse_decode(
                        q_l,
                        kv_all,
                        ep,
                        ei,
                        b0_l.attn.scale,
                        sinks=sinks_l[0],
                        **rkw0,
                    )
                    for si in range(1, n_stg):
                        pb = blocks[si - 1]
                        cb = blocks[si]
                        ax = (
                            pb.attn.epilogue_grouped(raw_l, 1, L)
                            if use_sdpa_rope
                            else pb.attn.epilogue(raw_l, at_in)
                        )
                        hm, y, fpr, fpo, fcb = v41_rec._run_ffn_step(
                            pb, ax, h_cur, apost_l, acomb_l, apre_l
                        )
                        h_cur, (xa, apre_l, apost_l, acomb_l) = (
                            cb.attn_hc.fused_lag_expand(
                                (y, hm, fpo, fcb), cb.attn_norm.weight, fpr
                            )
                        )
                        q_l, kv_l = cb.attn.front_dspark(
                            xa, at_in, raw_q=use_sdpa_rope
                        )
                        rk = mx.take(k_bufs[si], arange_win + los[si], axis=2)
                        kv_all = mx.concatenate([rk, kv_l], axis=2)
                        rkwi = (
                            {
                                "rope_freqs": rfreqs_l[si],
                                "rope_offsets": v41._rope_kernels._offset_vec(
                                    at_in, 1, cb.attn.rope.freq_scale
                                ),
                                "rope_o_inv": True,
                                "o_groups": cb.attn.o_groups,
                            }
                            if use_sdpa_rope
                            else {}
                        )
                        raw_l = kq.sdpa_sparse_decode(
                            q_l,
                            kv_all,
                            ep,
                            ei,
                            cb.attn.scale,
                            sinks=sinks_l[si],
                            **rkwi,
                        )
                    lb = blocks[-1]
                    ax = (
                        lb.attn.epilogue_grouped(raw_l, 1, L)
                        if use_sdpa_rope
                        else lb.attn.epilogue(raw_l, at_in)
                    )
                    hm, y, fpr, fpo, fcb = v41_rec._run_ffn_step(
                        lb, ax, h_cur, apost_l, acomb_l, apre_l
                    )
                    hl = hc_expand_m1(y, hm, fpo, fcb)
                    hc_res = v41_rec._hc_collapse_4(hl, fpr)
                    hid_in = (
                        hc_res
                        if lm_slice is None
                        else hc_res[:, lm_slice[0] : lm_slice[0] + lm_slice[1]]
                    )
                    return [hc_res, lm_head(self.norm(hid_in))]

                hc_out, logits = _seg(
                    ("whole_dspark", caps, use_sdpa_rope), w_ins, _whole_dspark
                )
                return hc_out, logits

        b0 = blocks[0]

        def front_0(x_in, p0_in, at_in):
            h0 = mx.contiguous(
                mx.broadcast_to(
                    x_in[:, :, None, :],
                    (x_in.shape[0], x_in.shape[1], 4, x_in.shape[2]),
                )
            )
            mr, ssq = (
                b0.attn_hc.front_m1(h0) if use_m1 else b0.attn_hc.front_wide(h0)
            )
            ax, apre, apost, acomb = b0.attn_hc.lag_collapse_m1(
                h0, mr, ssq, b0.attn_norm.weight, p0_in
            )
            q0, kv0 = b0.attn.front_dspark(ax, at_in, raw_q=seg_rope)
            return [h0, apre, apost, acomb, q0, kv0]

        h, apre, apost, acomb, q, kv = _seg(
            "front_0", [x, p0_const, pos_at], front_0
        )
        if seg_rope:
            raw, raw_grp = b0.attn.middle_dspark(
                q, kv, self._cache[0], counted, dead_i32,
                pos_offset=pos_at, raw_q=True, want_grouped_out=True,
            )
            raw_gf = bool(
                raw_grp and B > 1 and hasattr(b0.attn.wo_a, "call_folded")
            )
        else:
            raw = b0.attn.middle_dspark(q, kv, self._cache[0], counted, dead_i32)
            raw_grp, raw_gf = False, False

        for i in range(1, len(blocks)):
            prev_b = blocks[i - 1]
            cur_b = blocks[i]
            rg_in, rgf_in = raw_grp, raw_gf

            def boundary(
                raw_in,
                hp,
                pr,
                po,
                cb,
                at_in,
                p=prev_b,
                c=cur_b,
                _g=rg_in,
                _gf=rgf_in,
            ):
                ax = (
                    p.attn.epilogue_grouped(raw_in, B, L, group_first=_gf)
                    if _g
                    else p.attn.epilogue(raw_in, at_in)
                )
                if use_m1:
                    hm, y, fpr, fpo, fcb = v41_rec._run_ffn_step(
                        p, ax, hp, po, cb, pr
                    )
                else:
                    hm, (xf, fpr, fpo, fcb) = p.ffn_hc.fused_lag_expand_wide(
                        (ax, hp, po, cb), p.ffn_norm.weight, pr
                    )
                    y = p.ffn(xf, None, None)
                hn, (xa, npr, npo, ncb) = (
                    c.attn_hc.fused_lag_expand(
                        (y, hm, fpo, fcb), c.attn_norm.weight, fpr
                    )
                    if use_m1
                    else c.attn_hc.fused_lag_expand_wide(
                        (y, hm, fpo, fcb), c.attn_norm.weight, fpr
                    )
                )
                qi, kvi = c.attn.front_dspark(xa, at_in, raw_q=seg_rope)
                return [hn, npr, npo, ncb, qi, kvi]

            h, apre, apost, acomb, q, kv = _seg(
                ("boundary", i) if rg_in == seg_rope else ("boundary", i, rg_in),
                [raw, h, apre, apost, acomb, pos_at],
                boundary,
            )
            if seg_rope:
                raw, raw_grp = cur_b.attn.middle_dspark(
                    q, kv, self._cache[i], counted, dead_i32,
                    pos_offset=pos_at, raw_q=True, want_grouped_out=True,
                )
                raw_gf = bool(
                    raw_grp
                    and B > 1
                    and hasattr(cur_b.attn.wo_a, "call_folded")
                )
            else:
                raw = cur_b.attn.middle_dspark(
                    q, kv, self._cache[i], counted, dead_i32
                )
                raw_grp, raw_gf = False, False

        last_b = blocks[-1]
        rg_last, rgf_last = raw_grp, raw_gf

        def close_head(raw_in, hp, pr, po, cb, at_in, _g=rg_last, _gf=rgf_last):
            ax = (
                last_b.attn.epilogue_grouped(raw_in, B, L, group_first=_gf)
                if _g
                else last_b.attn.epilogue(raw_in, at_in)
            )
            if use_m1:
                hm, y, fpr, fpo, fcb = v41_rec._run_ffn_step(
                    last_b, ax, hp, po, cb, pr
                )
            else:
                hm, (xf, fpr, fpo, fcb) = last_b.ffn_hc.fused_lag_expand_wide(
                    (ax, hp, po, cb), last_b.ffn_norm.weight, pr
                )
                y = last_b.ffn(xf, None, None)
            hl = hc_expand_m1(y, hm, fpo, fcb)
            hc_out = v41_rec._hc_collapse_4(hl, fpr)
            hid_in = (
                hc_out
                if lm_slice is None
                else hc_out[:, lm_slice[0] : lm_slice[0] + lm_slice[1]]
            )
            hid_rows = self.norm(hid_in)
            logits = lm_head(hid_rows)
            return [hc_out, logits]

        hc_out, logits = _seg(
            "close_head" if rg_last == seg_rope else ("close_head", rg_last),
            [raw, h, apre, apost, acomb, pos_at],
            close_head,
        )
        return hc_out, logits

    @property
    def round_levers(self) -> frozenset:
        return frozenset({"draft_one_buffer", "verify_one_submit", "verify_stream"})

    @property
    def row_cut_pending(self) -> bool:
        return self._pending_cut is not None

    def pending_row_cut(self) -> int:
        keep, _, out = self._pending_cut
        return max(1, min(int(keep.item()), int(out.shape[1])))

    def pending_row_cut_array(self) -> mx.array:
        return self._pending_cut[0]

    def apply_row_cut(self, n: int) -> None:
        pend = self._pending_cut
        object.__setattr__(self, "_pending_cut", None)
        if pend is None:
            return
        _note_cut_draft(pend[1], pend[2], n)
        _trim_stash(pend[1], n)

    def discard_block(self) -> None:
        object.__setattr__(self, "_pending_cut", None)

    def bind(self, target_model) -> "DeepseekV41DSparkDrafter":
        inner = None
        if hasattr(target_model, "embed_tokens"):
            inner = target_model
        elif hasattr(target_model, "model") and hasattr(
            target_model.model, "embed_tokens"
        ):
            inner = target_model.model
        elif (
            hasattr(target_model, "language_model")
            and hasattr(target_model.language_model, "model")
            and hasattr(target_model.language_model.model, "embed_tokens")
        ):
            inner = target_model.language_model.model
        if inner is None:
            raise AttributeError(
                f"Cannot find embed_tokens in {type(target_model).__name__}"
            )
        from gmlx.load.modules import lora_base

        old_raw_lm = getattr(self, "_raw_lm_head_fn", None)
        self._input_embed = lora_base(inner.embed_tokens)
        lm = getattr(target_model, "language_model", target_model)
        lm_head = lora_base(
            getattr(target_model, "lm_head", None) or getattr(lm, "lm_head", None)
        )
        if lm_head is not None:
            resolved_lm = lm_head
        elif getattr(getattr(inner, "args", None), "tie_word_embeddings", False):
            resolved_lm = self._input_embed.as_linear
        else:
            raise AttributeError(
                f"Cannot find lm_head in {type(target_model).__name__}"
            )
        self._lm_head_fn = resolved_lm
        self._raw_lm_head_fn = resolved_lm
        if old_raw_lm is not None and not _same_lm_head(old_raw_lm, resolved_lm):
            self._release_stage_records()
        return self

    def _is_batched(self) -> bool:
        return bool(self._cache) and isinstance(self._cache[0], _BatchRingCache)

    def _ensure_batched_cache(self) -> None:
        if not self._cache:
            self._cache = [_BatchRingCache([]) for _ in self.stages]
        elif not isinstance(self._cache[0], _BatchRingCache):
            self._cache = [_BatchRingCache([c]) for c in self._cache]

    def batch_block_ceiling(self, block_size: int, rows: int) -> int:
        """Maximum verify block total per row for a batch of ``rows`` rows,
        keeping B * block within ``GMLX_DSPARK_BATCH_ROW_BUDGET``."""
        b = min(int(block_size), self._native_block_size)
        if int(rows) <= 1:
            return b
        return min(b, max(2, _batch_row_budget() // int(rows)))

    def make_cache(self) -> List[Any]:
        return [
            BufferedRotatingKVCache(
                max_size=self._ring_max_size, buffer_size=_RING_BUFFER_SLACK
            )
            for _ in self.stages
        ]

    def reset(self, target_model, left_padding: Optional[List[int]] = None) -> list:
        if left_padding is not None:
            if any(int(p) != 0 for p in left_padding):
                raise NotImplementedError(
                    "DeepseekV41DSparkDrafter keeps rows apart and takes no left padding"
                )
            batch_size = len(left_padding)
        else:
            batch_size = 1
        self.bind(target_model)
        self.accept_lens = []
        self.draft_lens = []
        object.__setattr__(self, "_pending_cut", None)
        if batch_size <= 1:
            self._cache = self.make_cache()
        else:
            self._cache = [
                _BatchRingCache([
                    BufferedRotatingKVCache(
                        max_size=self._ring_max_size,
                        buffer_size=_RING_BUFFER_SLACK,
                    )
                    for _ in range(batch_size)
                ])
                for _ in self.stages
            ]
        return self._cache

    def draft_eval_state(self) -> List[Any]:
        return [c.state for c in self._cache]

    def set_shared_kv(self, *args, **kwargs) -> None:
        return None

    def _captures(self, packed: mx.array) -> mx.array:
        """Trailing ``n_targets * hidden`` of the packed hidden -> (B, S, 3H)."""
        lead = self._hidden
        want = lead + self._n_targets * self._hidden
        if int(packed.shape[-1]) != want:
            raise ValueError(
                f"packed hidden width {packed.shape[-1]} != {want}; "
                "the target _dspark_capture wiring is missing"
            )
        return packed[..., lead:]

    def _append_rows(
        self,
        captures: mx.array,
        caches: Optional[List[Any]] = None,
        lengths: Optional[List[int]] = None,
    ) -> None:
        main_x = self.main_norm(self.main_proj(captures))
        target_caches = self._cache if caches is None else caches
        for stage, cache in zip(self.stages, target_caches):
            stage.append_main_rows(main_x, cache, lengths=lengths)

    def prefill_from_target_hidden(
        self,
        input_ids: mx.array,
        hidden: mx.array,
        bonus_token,
        sampler,
        token_dtype: mx.Dtype = mx.int32,
        greedy: bool = False,
        stash: Optional[DraftStash] = None,
    ) -> None:
        del input_ids, bonus_token, sampler, token_dtype, greedy, stash
        if int(hidden.shape[1]) == 0:
            return
        B = int(hidden.shape[0])
        if B > 1 and not self._is_batched():
            self._cache = [
                _BatchRingCache([
                    BufferedRotatingKVCache(
                        max_size=self._ring_max_size,
                        buffer_size=_RING_BUFFER_SLACK,
                    )
                    for _ in range(B)
                ])
                for _ in self.stages
            ]
        hid = hidden[:, -self._sliding_window:]
        self._append_rows(self._captures(hid))

    def accept_mark(self, rows: int):
        """Return an undo mark for appending ``rows`` into the rings if every
        ring fits without compacting or growing, else None."""
        if not self._cache or self._is_batched():
            return None
        n = int(rows)
        for c in self._cache:
            if (
                not isinstance(c, BufferedRotatingKVCache)
                or c.keys is None
                or c._planned_drop(n) != 0
                or c._idx + n > int(c.keys.shape[2])
            ):
                return None
        return [(c, n) for c in self._cache]

    def accept_undo(self, mark) -> None:
        for c, n in mark:
            if n and c.trim(n) != n:
                raise RuntimeError(
                    f"{type(c).__name__}.trim({n}) refused; drafter context inconsistent"
                )

    def accept_trim(self, mark, dead: int):
        out = []
        for c, n in mark:
            d = min(int(dead), n)
            if d and c.trim(d) != d:
                raise RuntimeError(
                    f"{type(c).__name__}.trim({d}) refused; drafter context inconsistent"
                )
            out.append((c, n - d))
        return out

    def note_bonus(self, new_tokens) -> bool:
        del new_tokens
        return True

    def counted_ok(self, block: int, most: int, ahead: int = 0) -> bool:
        """Whether ``draft_block(..., counted=(dead, most))`` can run behind an
        in-flight verify once ``ahead`` rows are appended to the rings."""
        if (
            not self._cache
            or self._is_batched()
            or not 2 <= int(block) <= self._native_block_size
        ):
            return False
        a = int(ahead)
        m = int(most)
        for c in self._cache:
            if (
                not isinstance(c, BufferedRotatingKVCache)
                or c.keys is None
                or c._planned_drop(a) != 0
                or c._idx + a > int(c.keys.shape[2])
                or c._idx + a < m + 1
            ):
                return False
        return True

    def _cut_floor(self, sampled_logs: bool) -> float:
        if sampled_logs or not self._has_confidence:
            return 0.0
        return float(self._confidence_tau)

    def _pick(self, logits: mx.array, sampler, greedy: bool) -> mx.array:
        return mx.argmax(logits, axis=-1) if greedy else sampler(logits)

    def draft_block(
        self,
        last_bonus,
        hidden: mx.array,
        cache,
        block_size: int,
        sampler,
        token_dtype: mx.Dtype = mx.int32,
        greedy: bool = False,
        stash: Optional[DraftStash] = None,
        defer_cut: bool = False,
        probe_next: bool = False,
        lazy_bonus: bool = False,
        counted=None,
    ) -> mx.array:
        del hidden, cache, probe_next
        object.__setattr__(self, "_pending_cut", None)
        if stash is not None:
            stash.cut = None
        if block_size > self._native_block_size:
            raise RuntimeError(
                f"DeepseekV41DSparkDrafter drafts at most "
                f"{self._native_block_size - 1} token(s)/round; got "
                f"block_size={block_size}"
            )
        if self._is_batched():
            return self._draft_block_batch(
                last_bonus, block_size, sampler, token_dtype, greedy, stash
            )
        rows = self._rows
        i_beg = 0 if self._sample_from_anchor else 1
        max_slots = rows - i_beg
        want = min(int(block_size) - 1, max_slots)
        if want <= 0:
            raise RuntimeError(f"draft_block: block_size={block_size} < 2")

        if isinstance(last_bonus, mx.array):
            bonus = last_bonus.reshape(1, -1)[:, :1].astype(mx.int32)
        else:
            bonus = mx.array([[int(last_bonus)]], dtype=mx.int32)
        ids = mx.concatenate(
            [
                bonus,
                mx.full((1, rows - 1), self._noise_token_id, mx.int32),
            ],
            axis=1,
        )

        x = self._input_embed(ids)
        fused = (
            v41._hc_fused_route()
            and x.dtype in (mx.float16, mx.bfloat16)
            and self.stages[0].block.attn_hc.m1_fused_ok(
                mx.broadcast_to(
                    x[:, :, None, :],
                    (x.shape[0], x.shape[1], self._hc_mult, x.shape[2]),
                )
            )
        )
        rec_pair = self._run_stages_recorded(x, counted) if fused else None
        if rec_pair is not None:
            hc_out, logits = rec_pair
        else:
            h = mx.contiguous(
                mx.broadcast_to(
                    x[:, :, None, :],
                    (x.shape[0], x.shape[1], self._hc_mult, x.shape[2]),
                )
            )
            pre_mix = mx.zeros(
                (h.shape[0], h.shape[1], self._hc_mult), dtype=mx.float32
            )
            pre_mix[:, :, 0] = 1.0
            carry = None
            streams = v41.SharedStreams()
            for stage, c in zip(self.stages, self._cache):
                caches = (c, counted, None)
                if fused:
                    h, pre_mix, carry = stage.block.fused_step(
                        h, pre_mix, carry, None, caches, c.offset, streams, ids
                    )
                else:
                    h, pre_mix = stage.block(
                        h, pre_mix, None, caches, c.offset, streams, ids
                    )
            if carry is not None:
                h = hc_expand_m1(*carry)

            hc_out = v41._hc_collapse(h, pre_mix)
            hid_rows = self.norm(hc_out)
            logits = self._lm_head_fn(hid_rows)

        stoch = not greedy and stash is not None and stash.q is not None
        need_logs = stash is not None and (
            stash.pq is not None or stash.top2 is not None
        )
        floor = self._cut_floor(not greedy and need_logs)
        if stoch:
            from gmlx.spec.speculative import _stoch_draft_cfg

            sharp_cfg = _stoch_draft_cfg(sampler)
        else:
            sharp_cfg = None

        prev = ids[:, :1]
        drafts: List[mx.array] = []
        conf_logits: List[mx.array] = []
        m_rows: List[mx.array] = []
        fused_m: Optional[bool] = None
        w2_weight = None
        vocab = int(logits.shape[-1])
        can_fused_topk = (
            stoch
            and sharp_cfg is not None
            and float(sharp_cfg[0]) > 0.0
            and (stash.pq is None)
            and 0 < int(sharp_cfg[1]) <= _SHARP_CAND_MAX_K
            and vocab >= _spec_topk.HIER_MIN_V
            and (stash.top2 is None or int(sharp_cfg[1]) >= 2)
        )
        batched_conf = (
            floor > 0.0
            and type(self.confidence_proj) is nn.Linear
            and "bias" not in self.confidence_proj
        )
        draw_cfg = u_draws = None
        if can_fused_topk:
            temp, _, top_p, min_p = sharp_cfg
            draw_cfg = mx.array([temp, top_p, min_p], dtype=mx.float32)
            u_draws = mx.random.uniform(shape=(want,), dtype=mx.float32)

        for step in range(want):
            pos = i_beg + step
            m = self.markov_w1(prev)[:, 0]
            if fused_m is None:
                fused_m = _fused_markov_ok(self.markov_w2, logits, m)
                w2_weight = self.markov_w2.weight if fused_m else None
            if floor > 0.0:
                if batched_conf:
                    m_rows.append(m)
                else:
                    feat = mx.concatenate(
                        [hc_out[:, pos].astype(mx.float32), m.astype(mx.float32)],
                        axis=-1,
                    )
                    conf_logits.append(self.confidence_proj(feat).reshape(1))

            if greedy and not need_logs and fused_m:
                tok = _fused_markov_argmax(w2_weight, logits[0, pos], m[0]).astype(
                    token_dtype
                )
                drafts.append(tok)
            elif can_fused_topk and fused_m:
                tok, qc, top_i, _, _ = _fused_markov_topk_draw(
                    w2_weight,
                    logits[0, pos],
                    m[0],
                    int(sharp_cfg[1]),
                    draw_cfg,
                    u_draws[step : step + 1],
                )
                tok = tok.astype(token_dtype)
                stash.q.append(SparseQRow(qc[0], top_i[0], vocab))
                if stash.top2 is not None:
                    stash.top2.append(top_i[0, 1])
                drafts.append(tok)
            else:
                if fused_m:
                    li = _fused_markov_add(w2_weight, logits[0, pos], m[0])
                else:
                    li = logits[:, pos].astype(mx.float32) + self.markov_w2(m).astype(
                        mx.float32
                    )
                if greedy:
                    tok = mx.argmax(li, axis=-1).astype(token_dtype)
                elif stoch:
                    tok, q_row = _sharp_draw_sparse(li, *sharp_cfg)
                    tok = tok.astype(token_dtype)
                    stash.q.append(q_row)
                else:
                    tok = self._pick(li, sampler, False).astype(token_dtype)
                if need_logs:
                    if stash.pq is not None:
                        stash.pq.append(li[0])
                    if stash.top2 is not None:
                        stash.top2.append(_second_choice(li)[0])
                drafts.append(tok[:, None] if tok.ndim == 1 else tok)
            prev = drafts[-1].astype(mx.int32)

        out = mx.concatenate(drafts, axis=1)
        if floor <= 0.0:
            if lazy_bonus:
                mx.async_eval(out)
            return out

        if batched_conf:
            cw = self.confidence_proj.weight.astype(mx.float32)
            conf_h = (
                hc_out[0, i_beg : i_beg + want].astype(mx.float32)
                @ cw[:, : self._hidden].T
            ).reshape(want)
            conf_m = (
                mx.concatenate(m_rows, axis=0).astype(mx.float32)
                @ cw[:, self._hidden :].T
            ).reshape(want)
            conf_vec = conf_h + conf_m
        else:
            conf_vec = mx.concatenate(conf_logits)
        lp = -mx.logaddexp(0.0, -conf_vec)
        keep = rows_over_floor(lp, floor)
        if defer_cut:
            mx.async_eval(out, keep)
            object.__setattr__(self, "_pending_cut", (keep, stash, out))
            return out
        mx.eval(out, keep)
        kept = max(1, min(int(keep.item()), want))
        _note_cut_draft(stash, out, kept)
        _trim_stash(stash, kept)
        return out[:, :kept]

    def _draft_block_batch(
        self,
        last_bonus,
        block_size: int,
        sampler,
        token_dtype: mx.Dtype,
        greedy: bool,
        stash: Optional[DraftStash],
    ) -> mx.array:
        B = self._cache[0].batch_size
        block_size = self.batch_block_ceiling(int(block_size), B)
        rows = self._rows
        i_beg = 0 if self._sample_from_anchor else 1
        max_slots = rows - i_beg
        want = min(int(block_size) - 1, max_slots)
        if want <= 0:
            raise RuntimeError(f"draft_block: block_size={block_size} < 2")

        if isinstance(last_bonus, mx.array):
            bonus = last_bonus.reshape(B, -1)[:, :1].astype(mx.int32)
        else:
            bonus = mx.full((B, 1), int(last_bonus), dtype=mx.int32)
        ids = mx.concatenate(
            [
                bonus,
                mx.full((B, rows - 1), self._noise_token_id, mx.int32),
            ],
            axis=1,
        )

        x = self._input_embed(ids)
        rec_pair = None
        if v41._hc_fused_route() and x.dtype in (mx.float16, mx.bfloat16):
            rec_pair = self._run_stages_recorded(
                x, None, lm_slice=(i_beg, want)
            )
        if rec_pair is not None:
            hc_out, logits = rec_pair
        else:
            h = mx.contiguous(
                mx.broadcast_to(
                    x[:, :, None, :],
                    (B, rows, self._hc_mult, x.shape[2]),
                )
            )
            pre_mix = mx.zeros((B, rows, self._hc_mult), dtype=mx.float32)
            pre_mix[:, :, 0] = 1.0
            fused = (
                v41._hc_fused_route()
                and x.dtype in (mx.float16, mx.bfloat16)
                and self.stages[0].block.attn_hc.m1_fused_ok(h)
            )
            wide_fused = (
                not fused
                and v41._hc_fused_route()
                and x.dtype in (mx.float16, mx.bfloat16)
                and self.stages[0].block.attn_hc.wide_fused_ok(h)
            )
            carry = None
            streams = v41.SharedStreams()
            for stage, c in zip(self.stages, self._cache):
                caches = (c, None, None)
                if fused:
                    h, pre_mix, carry = stage.block.fused_step(
                        h, pre_mix, carry, None, caches, c.offset, streams, ids, None
                    )
                elif wide_fused:
                    carry_box = [carry]
                    h, pre_mix = stage.block._wide_step(
                        h, pre_mix, None, caches, c.offset, streams, ids, None,
                        carry=carry_box,
                    )
                    carry = carry_box[0]
                else:
                    h, pre_mix = stage.block(
                        h, pre_mix, None, caches, c.offset, streams, ids, None
                    )
            if carry is not None:
                h = hc_expand_m1(*carry)

            hc_out = v41._hc_collapse(h, pre_mix)
            hid_rows = self.norm(hc_out[:, i_beg : i_beg + want])
            logits = self._lm_head_fn(hid_rows)

        floor = self._cut_floor(False) if want > 1 else 0.0
        stoch = not greedy and stash is not None and stash.q is not None
        sharp_cfg = None
        if stoch:
            from gmlx.spec.speculative import _stoch_draft_cfg

            sharp_cfg = _stoch_draft_cfg(sampler)
        elif not greedy and sampler is not None:
            t_s = getattr(sampler, "temperature", None)
            k_s = getattr(sampler, "top_k", 0)
            p_s = getattr(sampler, "top_p", 1.0)
            mp_s = getattr(sampler, "min_p", 0.0)
            sp_d = getattr(sampler, "gmlx_sampling_params", None)
            if t_s is None and isinstance(sp_d, dict):
                t_s = sp_d.get("temp")
                k_s = sp_d.get("top_k", 0)
                p_s = sp_d.get("top_p", 1.0)
                mp_s = sp_d.get("min_p", 0.0)
            if (
                isinstance(t_s, (int, float))
                and not isinstance(t_s, bool)
                and math.isfinite(t_s)
                and t_s > 0.0
            ):
                kk = (
                    int(k_s)
                    if isinstance(k_s, int)
                    and not isinstance(k_s, bool)
                    and 0 < k_s <= _SHARP_CAND_MAX_K
                    else _SHARP_CAND_MAX_K
                )
                pf = (
                    float(p_s)
                    if isinstance(p_s, (int, float))
                    and not isinstance(p_s, bool)
                    and math.isfinite(p_s)
                    and p_s > 0.0
                    else 1.0
                )
                mpf = (
                    float(mp_s)
                    if isinstance(mp_s, (int, float))
                    and not isinstance(mp_s, bool)
                    and math.isfinite(mp_s)
                    and mp_s >= 0.0
                    else 0.0
                )
                sharp_cfg = (float(t_s), kk, pf, mpf)

        vocab = int(logits.shape[-1])
        can_fused_topk = (
            sharp_cfg is not None
            and float(sharp_cfg[0]) > 0.0
            and 0 < int(sharp_cfg[1]) <= _SHARP_CAND_MAX_K
            and vocab >= _spec_topk.HIER_MIN_V
        )
        batched_conf = (
            floor > 0.0
            and type(self.confidence_proj) is nn.Linear
            and "bias" not in self.confidence_proj
        )
        draw_cfg = u_draws = None
        if can_fused_topk:
            temp, _, top_p, min_p = sharp_cfg
            draw_cfg = mx.array([temp, top_p, min_p], dtype=mx.float32)
            u_draws = mx.random.uniform(shape=(want, B), dtype=mx.float32)

        prev = ids[:, :1]
        drafts: List[mx.array] = []
        conf_steps: List[mx.array] = []
        m_steps: List[mx.array] = []
        fused_m: Optional[bool] = None
        w2_weight = None
        for step in range(want):
            pos = i_beg + step
            m = self.markov_w1(prev)[:, 0]
            if fused_m is None:
                fused_m = 2 <= B <= 4 and _fused_markov_ok(self.markov_w2, logits, m)
                w2_weight = self.markov_w2.weight if fused_m else None
            if floor > 0.0:
                if batched_conf:
                    m_steps.append(m[:, None, :])
                else:
                    feat = mx.concatenate(
                        [hc_out[:, pos].astype(mx.float32), m.astype(mx.float32)],
                        axis=-1,
                    )
                    conf_steps.append(self.confidence_proj(feat).reshape(B, 1))
            if greedy and fused_m:
                tok = _fused_markov_argmax_batch(
                    w2_weight, logits[:, step], m
                ).astype(token_dtype)
                drafts.append(tok)
            elif can_fused_topk and fused_m:
                tok, qc, top_i, _, _ = _fused_markov_topk_draw_batch(
                    w2_weight,
                    logits[:, step],
                    m,
                    int(sharp_cfg[1]),
                    draw_cfg,
                    u_draws[step],
                )
                tok = tok.astype(token_dtype)
                if stoch:
                    stash.q.append([
                        SparseQRow(qc[bi], top_i[bi], vocab) for bi in range(B)
                    ])
                drafts.append(tok)
            else:
                li = logits[:, step].astype(mx.float32) + self.markov_w2(m).astype(
                    mx.float32
                )
                if greedy:
                    tok = mx.argmax(li, axis=-1).astype(token_dtype)
                elif stoch:
                    row_toks = []
                    step_q = []
                    for bi in range(B):
                        t_bi, q_bi = _sharp_draw_sparse(li[bi : bi + 1], *sharp_cfg)
                        row_toks.append(t_bi.reshape(1, 1))
                        step_q.append(q_bi)
                    stash.q.append(step_q)
                    tok = mx.concatenate(row_toks, axis=0).astype(token_dtype)
                else:
                    tok = self._pick(li, sampler, False).astype(token_dtype)
                drafts.append(tok[:, None] if tok.ndim == 1 else tok)
            prev = drafts[-1].astype(mx.int32)

        out = mx.concatenate(drafts, axis=1)
        if floor <= 0.0:
            return out
        if batched_conf:
            cw = self.confidence_proj.weight.astype(mx.float32)
            conf_h = (
                hc_out[:, i_beg : i_beg + want].astype(mx.float32)
                @ cw[:, : self._hidden].T
            ).reshape(B, want)
            conf_m = (
                mx.concatenate(m_steps, axis=1).astype(mx.float32)
                @ cw[:, self._hidden :].T
            ).reshape(B, want)
            conf_mat = conf_h + conf_m
        else:
            conf_mat = mx.concatenate(conf_steps, axis=1)
        lp = mx.max(-mx.logaddexp(0.0, -conf_mat), axis=0)
        keep = rows_over_floor(lp, floor)
        mx.eval(out, keep)
        kept = max(1, min(int(keep.item()), want))
        if stash is not None:
            stash.cut = None
        _trim_stash(stash, kept)
        return out[:, :kept]

    def accept_verified_tokens(
        self,
        verify_hidden: mx.array,
        draft_tokens: mx.array,
        accepted: int,
        new_tokens: List[int],
        sampler,
        token_dtype: mx.Dtype = mx.int32,
        greedy: bool = False,
        stash: Optional[DraftStash] = None,
    ) -> None:
        del draft_tokens, new_tokens, sampler, token_dtype, greedy, stash
        rows = int(accepted) + 1
        self._append_rows(self._captures(verify_hidden[:, :rows]))

    def accept_verified_tokens_batch(
        self,
        verify_hidden: mx.array,
        draft_tokens: mx.array,
        accepted,
        new_tokens,
        sampler,
        token_dtype: mx.Dtype = mx.int32,
        greedy: bool = False,
        stash: Optional[DraftStash] = None,
    ) -> None:
        del draft_tokens, sampler, token_dtype, greedy, stash
        if not accepted:
            return
        if len(accepted) == 1:
            self.accept_verified_tokens(
                verify_hidden, None, int(accepted[0]), new_tokens[0],
                None, mx.int32, False, None,
            )
            return
        lengths = [int(a) + 1 for a in accepted]
        max_len = max(lengths)
        if max_len <= 0:
            return
        self._ensure_batched_cache()
        self._append_rows(
            self._captures(verify_hidden[:, :max_len]), lengths=lengths
        )

    def inject_rows(
        self,
        prompt_tokens,
        hidden: mx.array,
        first_tokens,
        sampler,
        token_dtype: mx.Dtype = mx.int32,
        greedy: bool = True,
        seed_kv=None,
    ) -> None:
        del prompt_tokens, first_tokens, sampler, token_dtype, greedy
        object.__setattr__(self, "_pending_cut", None)
        B_new = int(hidden.shape[0])
        if seed_kv is not None and B_new == 1:
            new_stage_caches = [_BatchRingCache([c]) for c in seed_kv]
        else:
            new_stage_caches = [
                _BatchRingCache([
                    BufferedRotatingKVCache(
                        max_size=self._ring_max_size,
                        buffer_size=_RING_BUFFER_SLACK,
                    )
                    for _ in range(B_new)
                ])
                for _ in self.stages
            ]
        if int(hidden.shape[1]) > 0:
            hid = hidden[:, -self._sliding_window:]
            self._append_rows(self._captures(hid), caches=new_stage_caches)
        self._ensure_batched_cache()
        for live, added in zip(self._cache, new_stage_caches):
            live.extend(added.rows)
        if self._cache and self._cache[0].batch_size == 1:
            self._cache = [bcache.rows[0] for bcache in self._cache]

    def filter_batch(self, keep) -> None:
        object.__setattr__(self, "_pending_cut", None)
        keep_list = (
            [int(i) for i in keep.tolist()]
            if isinstance(keep, mx.array)
            else [int(i) for i in keep]
        )
        if not self._is_batched():
            if keep_list == [0]:
                return
            if not keep_list:
                self._cache = [_BatchRingCache([]) for _ in self.stages]
                return
            self._ensure_batched_cache()
        for bcache in self._cache:
            bcache.filter(keep_list)
        if len(keep_list) == 1:
            self._cache = [bcache.rows[0] for bcache in self._cache]

    def row_context_open(
        self,
        input_ids,
        hidden: mx.array,
        bonus_token,
        kv=None,
        token_dtype: mx.Dtype = mx.int32,
    ) -> dict:
        del input_ids, bonus_token, token_dtype
        caches = list(kv) if kv is not None else self.make_cache()
        if hidden is not None and int(hidden.shape[1]) > 0:
            hid = hidden[:, -self._sliding_window:]
            self._append_rows(self._captures(hid), caches=caches)
        return {"cache": caches}

    def row_context_ingest(
        self, ctx: dict, verify_hidden: mx.array, new_tokens, accepted: int
    ) -> None:
        del new_tokens
        rows = int(accepted) + 1
        if rows > 0:
            self._append_rows(
                self._captures(verify_hidden[:, :rows]), caches=ctx["cache"]
            )

    def row_context_state(self, ctx: dict) -> List[Any]:
        return [c.state for c in ctx["cache"]]

    def row_context_adopt(
        self, ctx: dict, sampler, token_dtype: mx.Dtype = mx.int32,
        greedy: bool = False,
    ) -> None:
        del sampler, token_dtype, greedy
        object.__setattr__(self, "_pending_cut", None)
        self._cache = list(ctx["cache"])

    def row_context_extend(
        self, ctx: dict, sampler, token_dtype: mx.Dtype = mx.int32,
        greedy: bool = False,
    ) -> None:
        del sampler, token_dtype, greedy
        object.__setattr__(self, "_pending_cut", None)
        self._ensure_batched_cache()
        for live, rc in zip(self._cache, ctx["cache"]):
            live.extend([rc])
        if self._cache and self._cache[0].batch_size == 1:
            self._cache = [bcache.rows[0] for bcache in self._cache]
