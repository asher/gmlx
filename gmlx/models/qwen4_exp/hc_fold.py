"""The one-row stream mixer of q8_0 down and up rows with a float32
inject, on float32 streams, with the residual combine before it folded
into its front.

kq's ``hc_lowrank_mix`` runs this mixer in one of two forms, by the lanes
its epilogue resolver gives (``KQ_HC_EPI_LPR``; by default 8 on GPUs with
the tensor-op units, 0 elsewhere):

- 4, 8 or 16 lanes: the folded-norm front ``kq_hc_lowrank_front_fn`` (one
  row: two simdgroups a stream, four down rows a threadgroup) and the
  simdgroup epilogue ``kq_hc_lowrank_epilogue_mr`` in its folded form;
- 0 lanes: ``kq_hc_lowrank_norm``, ``kq_hc_lowrank_front`` and the
  one-lane ``kq_hc_lowrank_epilogue``. Their lo and inject are those of
  hc_jit's front, which folds the norm in with the norm kernel's bits, and
  the epilogue here rebuilds the norm's values from the streams.

The kernels below copy those forms (mlx-kquant
``metal/mlx/backend/metal/kernels/kq_hc_lowrank.h``) with the shapes as
constants, and give their bits. With a combine, the front reads
``h + out * inject`` in place of the streams, rounded as the compiled
combine rounds it, and writes those streams for the residual. Where kq
would run another form (a lever off its default, more than one row),
``hc_fold_mix`` returns None and the caller runs the combine and the kq
op. ``GMLX_Q4_HC_FOLD=0`` turns the fold off.

On GPUs with the tensor-op units, where kq's default is the fn front at
8 lanes, the fold runs a regrouped form of the same mixer instead
(``GMLX_Q4_HC_REGROUP=0`` keeps kq's): the same products, kq's groups of
8 and 4 and its roundings to the gain's dtype, with the float32 sums taken
in another order over more threadgroups. Its outputs differ from kq's
where a sum rounds otherwise; the combined streams and the 16-bit copy of
the row are exact. tests/models/test_qwen4exp_hc_fold_regroup.py bounds
its distance from a float64 run of the mixer by that of the widest of
kq's forms, and checks that it gives kq's bits where every float32 sum
is exact.

A mixer's ``plan`` checks its weights and reads the form once; ``run``
then checks the row and calls the plan's two kernels under mx.compile,
which replays them without writing their source again.
"""

from __future__ import annotations

import functools
import os
import re
from typing import NamedTuple

import mlx.core as mx

from ...eval_guard import guard
from . import hc_jit as _hj

# The kernels write their math out as kq's build compiles it:
# metal::precise::exp, rsqrt and divide, so their bits do not depend on
# the JIT's compile mode.

# The combine's value: h + out * inject, the product rounded on its own
# (the compiled combine's kernel).
_HDR = """#include <metal_simdgroup>
using namespace metal;
inline float gmlx_hcf_comb(float h, float o, float c) {
  const float q = o * c;
  return h + q;
}
"""

# The stream value at index {i} of row {r} (i = s * D + d): the streams,
# or the combine.
_LOAD_H = "h[(size_t)({r}) * K + ({i})]"
_LOAD_COMB = ("gmlx_hcf_comb(h[(size_t)({r}) * K + ({i})], "
              "float(cout[(size_t)({r}) * D + ({i}) % D]), "
              "cinj[({r}) * 4 + ({i}) / D])")

# kq_hc_lowrank_front_fn<H, RB = 1, NO = 4, SPS = 2> (kq_hc_lowrank.h): a
# threadgroup of 8 simdgroups, two on each stream, each on every other run
# of 256 inputs; NO down dots of h * gamma a threadgroup, the last
# threadgroup the 4 inject dots. Simdgroup 0 adds a stream's two shares in
# order, scales the stream's dots by its 1 / rms and adds the four streams
# in order. The inject threadgroup writes inv, and with a combine the
# combined streams.
_FN_FRONT_SRC = r"""
    const int lane = int(thread_index_in_simdgroup);
    const int sg = int(simdgroup_index_in_threadgroup);
    constexpr int SPS = 2;
    constexpr int NO = 4;
    constexpr int K = 4 * D;
    constexpr int ROWB = K / 32 * 34;
    const int s = sg / SPS;
    const int sp = sg % SPS;
    const int tgx = int(threadgroup_position_in_grid.x);
    const bool down = tgx < LRR / NO;
    const int out0 = tgx * NO;
    const device H* gs = gamma + s * D;
    float ssq = 0.0f;
    float result[NO];
    #pragma unroll
    for (int r = 0; r < NO; r++) result[r] = 0.0f;
    for (int kk = sp * 256 + lane * 8; kk < D; kk += 256 * SPS) {
        float g[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) g[i] = float(gs[kk + i]);
        float x[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const float hv = /*LOAD*/;
/*STORE*/
            ssq = metal::fma(hv, hv, ssq);
            x[i] = hv * g[i];
        }
        const int kg = s * D + kk;
        if (down) {
            const int blk = kg / 32;
            const int within = kg - blk * 32;
            #pragma unroll
            for (int r = 0; r < NO; r++) {
                const device uint8_t* ba = wd + (size_t)(out0 + r) * ROWB + blk * 34;
                const float dq = float(*(const device half*)ba);
                const device char* qp = (const device char*)(ba + 2) + within;
                float q[8];
                #pragma unroll
                for (int i = 0; i < 8; i++) q[i] = float(qp[i]);
                float partial = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; i++) partial = metal::fma(x[i], q[i], partial);
                result[r] = metal::fma(dq, partial, result[r]);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                const device float* wr = wi + (size_t)r * K + kg;
                float partial = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; i++) partial = metal::fma(x[i], wr[i], partial);
                result[r] += partial;
            }
        }
    }
    threadgroup float part[4 * SPS][NO];
    threadgroup float sq[4 * SPS];
    ssq = simd_sum(ssq);
    #pragma unroll
    for (int r = 0; r < NO; r++) result[r] = simd_sum(result[r]);
    if (lane == 0) {
        sq[sg] = ssq;
        #pragma unroll
        for (int r = 0; r < NO; r++) part[sg][r] = result[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0 || lane >= NO) return;
    const int r = lane;
    float tot = 0.0f;
    for (int t = 0; t < 4; t++) {
        float ss = sq[t * SPS];
        float pt = part[t * SPS][r];
        for (int u = 1; u < SPS; u++) {
            ss += sq[t * SPS + u];
            pt += part[t * SPS + u][r];
        }
        const float iv = metal::precise::rsqrt(metal::precise::divide(ss, float(D)) + eps[0]);
        tot = metal::fma(iv, pt, tot);
        if (!down && r == 0) inv[t] = iv;
    }
    if (down) {
        const float t = float(H(tot)) * 0.25f;
        const float sig = float(H(metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-t))));
        lo[out0 + r] = H(t * sig);
    } else {
        inj[r] = 2.0f * metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-(tot * 0.25f)));
    }
"""
_FN_STORE = "            if (!down) hn[s * D + kk + i] = hv;\n"

# hc_jit's front (kq_hc_lowrank_norm's sums, then kq_hc_lowrank_front's)
# reading the combine, the first threadgroup writing its streams.
_JIT_STORE = """\
            for (int j = 0; j < NJ; ++j) x[s][j] = /*LOADJ*/;
            if (tgx == 0) {
                #pragma unroll
                for (int j = 0; j < NJ; ++j)
                    hn[(size_t)r * K + s * D + 256 * j + tid] = x[s][j];
            }
"""


def _jit_front_src(comb: bool) -> str:
    load = _LOAD_COMB if comb else _LOAD_H
    src = _hj._FRONT_SRC
    old = "            for (int j = 0; j < NJ; ++j) x[s][j] = hr[s * D + 256 * j + tid];\n"
    new = _JIT_STORE.replace("/*LOADJ*/", load.format(r="r", i="s * D + 256 * j + tid"))
    if not comb:
        new = old
    assert src.count(old) == 1 and src.count("hr[kg + i]") == 2
    src = src.replace(old, new)
    return src.replace("hr[kg + i]", load.format(r="r", i="kg + i"))


# kq_hc_lowrank_epilogue_mr<float, H, L, RB = 1, FN = true>
# (kq_hc_lowrank.h): lane (d, q) of the L lanes of d takes chunks q,
# q + L, ... of four values of the four up rows of d, a sum of
# fma(scale, dot4, acc) with dot4 an fma chain; an xor butterfly joins
# the L lanes, and lane q = 0 gates the normalized values rebuilt from h,
# inv and gamma and takes the mean.
_MR_EPI_SRC = r"""
    const int lane = int(thread_index_in_simdgroup);
    const int sg = int(simdgroup_index_in_threadgroup);
    const int tid = int(thread_index_in_threadgroup);
    constexpr int DPS = 32 / L;
    constexpr int NCH = LRR / 4;
    constexpr int ROWB = LRR / 32 * 34;
    constexpr size_t SSTRIDE = (size_t)D * ROWB;
    const int q = lane % L;
    const int dd = lane / L;
    const int d = (int(threadgroup_position_in_grid.x) * 4 + sg) * DPS + dd;
    const device uint8_t* wrow = wu + (size_t)d * ROWB;
    threadgroup vec<H, 4> los[NCH];
    for (int i = tid; i < NCH; i += 128)
        los[i] = *(const device vec<H, 4>*)(lo + i * 4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = q; c < NCH; c += L) {
        float dsc[4];
        float4 wq[4];
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            const device uint8_t* ba = wrow + s * SSTRIDE + (c >> 3) * 34;
            dsc[s] = float(*(const device half*)ba);
            const packed_char4 w4 =
                *((const device packed_char4*)(ba + 2 + (c & 7) * 4));
            wq[s] = float4(float(w4.x), float(w4.y), float(w4.z), float(w4.w));
        }
        const float4 l = float4(los[c]);
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            const float dt = metal::fma(l.w, wq[s].w, metal::fma(
                l.z, wq[s].z, metal::fma(l.y, wq[s].y, l.x * wq[s].x)));
            acc[s] = metal::fma(dsc[s], dt, acc[s]);
        }
    }
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        #pragma unroll
        for (int o = 1; o < L; o *= 2)
            acc[s] += simd_shuffle_xor(acc[s], ushort(o));
    }
    if (q == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            const float g = float(H(
                metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-float(H(acc[s]))))));
            const float x = h[s * D + d] * inv[s] * float(gamma[s * D + d]);
            m = metal::fma(g, x, m);
        }
        mixed[d] = MT(m * 0.25f);
    }
"""

# kq_hc_lowrank_epilogue<float, H> (kq_hc_lowrank.h), one lane an output
# d: the four up rows of d block by block, four values a step summed as
# l0 * q0 + l1 * q1 + l2 * q2 + l3 * q3, times the block scale into the
# stream's accumulator; then the gates of xn = h * inv * gamma, the
# value kq_hc_lowrank_norm writes for float32 streams.
_LANE_EPI_SRC = r"""
    const int d = int(thread_position_in_grid.x);
    if (d >= D) return;
    constexpr int NBLK = LRR / 32;
    constexpr int ROWB = LRR / 32 * 34;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int it = 0; it < NBLK; it++) {
        const device H* lb = lo + it * 32;
        float dsc[4];
        const device uint8_t* ba[4];
        for (int s = 0; s < 4; s++) {
            ba[s] = wu + (size_t)(s * D + d) * ROWB + it * 34;
            dsc[s] = float(*(const device half*)ba[s]);
        }
        for (int j = 0; j < 8; j++) {
            const float l0 = float(lb[j * 4 + 0]);
            const float l1 = float(lb[j * 4 + 1]);
            const float l2 = float(lb[j * 4 + 2]);
            const float l3 = float(lb[j * 4 + 3]);
            for (int s = 0; s < 4; s++) {
                const packed_char4 qv =
                    *((const device packed_char4*)(ba[s] + 2 + j * 4));
                acc[s] = metal::fma(
                    dsc[s],
                    l0 * float(qv.x) + l1 * float(qv.y) + l2 * float(qv.z)
                        + l3 * float(qv.w),
                    acc[s]);
            }
        }
    }
    float m = 0.0f;
    for (int s = 0; s < 4; s++) {
        const float g = float(H(
            metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-float(H(acc[s]))))));
        const float x = h[s * D + d] * inv[s] * float(gamma[s * D + d]);
        m = metal::fma(g, x, m);
    }
    mixed[d] = MT(m * 0.25f);
"""

# The regrouped form ("reg"). Front: a threadgroup a stream and run of
# RPT down rows, and one a stream for the 4 inject rows; thread t takes
# the stream's inputs 8 t to 8 t + 7 (in turn by 2048 past D 2048), with
# kq's fma chain of 8 and fma(d, partial, acc); simd_sum, then the 8
# simdgroups in order. It writes each stream's dots [4, LR + 4] (the
# inject's last) and its sum of squares, and the inject threadgroups write
# the combined streams.
_REG_FRONT_SRC = r"""
    const int lane = int(thread_index_in_simdgroup);
    const int sg = int(simdgroup_index_in_threadgroup);
    const int t = sg * 32 + lane;
    constexpr int K = 4 * D;
    constexpr int ROWB = K / 32 * 34;
    constexpr int NG = LRR / RPT;
    constexpr int NRUN = D / 8;
    constexpr int PS = LRR + 4;
    const int g = int(threadgroup_position_in_grid.x);
    const int s = int(threadgroup_position_in_grid.y);
    const bool down = g < NG;
    const int r0 = g * RPT;
    const device H* gs = gamma + s * D;
    float ssq = 0.0f;
    float res[RPT];
    #pragma unroll
    for (int r = 0; r < RPT; r++) res[r] = 0.0f;
    for (int run = t; run < NRUN; run += 256) {
        const int kk = run * 8;
        const int kg = s * D + kk;
        float x[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const float hv = /*LOAD*/;
/*STORE*/
            ssq = metal::fma(hv, hv, ssq);
            x[i] = hv * float(gs[kk + i]);
        }
        if (down) {
            const int blk = kg / 32;
            const int within = kg - blk * 32;
            #pragma unroll
            for (int r = 0; r < RPT; r++) {
                const device uint8_t* ba = wd + (size_t)(r0 + r) * ROWB + blk * 34;
                const float dq = float(*(const device half*)ba);
                const device char* qp = (const device char*)(ba + 2) + within;
                float partial = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; i++) partial = metal::fma(x[i], float(qp[i]), partial);
                res[r] = metal::fma(dq, partial, res[r]);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                const device float* wr = wi + (size_t)r * K + kg;
                float partial = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; i++) partial = metal::fma(x[i], wr[i], partial);
                res[r] += partial;
            }
        }
    }
    threadgroup float part[8][RPT];
    threadgroup float sq[8];
    ssq = simd_sum(ssq);
    #pragma unroll
    for (int r = 0; r < RPT; r++) res[r] = simd_sum(res[r]);
    if (lane == 0) {
        sq[sg] = ssq;
        #pragma unroll
        for (int r = 0; r < RPT; r++) part[sg][r] = res[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < (down ? RPT : 4)) {
        float tot = part[0][t];
        for (int u = 1; u < 8; u++) tot += part[u][t];
        pt[s * PS + (down ? r0 + t : LRR + t)] = tot;
    }
    if (g == 0 && t == 0) {
        float ss = sq[0];
        for (int u = 1; u < 8; u++) ss += sq[u];
        sqo[s] = ss;
    }
"""

# Its epilogue: each threadgroup first rebuilds inv, lo and (threadgroup
# 0) the inject from the dots with kq's last steps (the four streams in
# order, the gain-dtype roundings); then a simdgroup an output d, lanes
# 8 s to 8 s + 7 taking stream s's q8_0 blocks in turn, kq's mr chunk of
# 4 (an fma chain, then fma(scale, dot4, acc)), an xor butterfly of the 8,
# and kq's gate and mean over the four streams in order at lane 0.
_REG_EPI_SRC = r"""
    const int lane = int(thread_index_in_simdgroup);
    const int sg = int(simdgroup_index_in_threadgroup);
    const int tid = sg * 32 + lane;
    constexpr int NB = LRR / 32;
    constexpr int ROWB = NB * 34;
    constexpr int PS = LRR + 4;
    const int q = lane % 8;
    const int s = lane / 8;
    const int d = int(threadgroup_position_in_grid.x) * ESG + sg;
    const device uint8_t* wrow = wu + (size_t)(s * D + d) * ROWB;
    float iv[4];
    #pragma unroll
    for (int u = 0; u < 4; u++)
        iv[u] = metal::precise::rsqrt(metal::precise::divide(sqo[u], float(D)) + eps[0]);
    threadgroup vec<H, 4> los4[LRR / 4];
    threadgroup H* los = (threadgroup H*)los4;
    for (int r = tid; r < LRR; r += 32 * ESG) {
        float tot = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; u++) tot = metal::fma(iv[u], pt[u * PS + r], tot);
        const float tt = float(H(tot)) * 0.25f;
        const float sig = float(H(metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-tt))));
        los[r] = H(tt * sig);
    }
    if (threadgroup_position_in_grid.x == 0 && tid < 4) {
        float tot = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; u++) tot = metal::fma(iv[u], pt[u * PS + LRR + tid], tot);
        inj[tid] = 2.0f * metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-(tot * 0.25f)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    for (int b = q; b < NB; b += 8) {
        const device uint8_t* ba = wrow + b * 34;
        const float dsc = float(*(const device half*)ba);
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            const packed_char4 w4 = *((const device packed_char4*)(ba + 2 + c * 4));
            const float4 wq = float4(float(w4.x), float(w4.y), float(w4.z), float(w4.w));
            const float4 l = float4(los4[b * 8 + c]);
            const float dt = metal::fma(l.w, wq.w, metal::fma(
                l.z, wq.z, metal::fma(l.y, wq.y, l.x * wq.x)));
            acc = metal::fma(dsc, dt, acc);
        }
    }
    #pragma unroll
    for (int o = 1; o < 8; o *= 2) acc += simd_shuffle_xor(acc, ushort(o));
    float gv = 0.0f;
    float xv = 0.0f;
    if (q == 0) {
        gv = float(H(metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-float(H(acc))))));
        xv = h[s * D + d] * iv[s] * float(gamma[s * D + d]);
    }
    float m = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; u++)
        m = metal::fma(simd_shuffle(gv, ushort(8 * u)), simd_shuffle(xv, ushort(8 * u)), m);
    if (lane == 0) {
        mixed[d] = MT(m * 0.25f);
    }
"""
_REG_EPI_HALF_SRC = _REG_EPI_SRC.replace(
    "    constexpr int ROWB = NB * 34;\n", ""
).replace(
    "    const device uint8_t* wrow = wu + (size_t)(s * D + d) * ROWB;\n",
    "    const device H* wrow = wu + (size_t)(s * D + d) * LRR;\n"
).replace(
    r"""    for (int b = q; b < NB; b += 8) {
        const device uint8_t* ba = wrow + b * 34;
        const float dsc = float(*(const device half*)ba);
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            const packed_char4 w4 = *((const device packed_char4*)(ba + 2 + c * 4));
            const float4 wq = float4(float(w4.x), float(w4.y), float(w4.z), float(w4.w));
            const float4 l = float4(los4[b * 8 + c]);
            const float dt = metal::fma(l.w, wq.w, metal::fma(
                l.z, wq.z, metal::fma(l.y, wq.y, l.x * wq.x)));
            acc = metal::fma(dsc, dt, acc);
        }
    }""",
    r"""    for (int b = q; b < NB; b += 8) {
        const device vec<H, 4>* wb = (const device vec<H, 4>*)(wrow + b * 32);
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            const float4 wq = float4(wb[c]);
            const float4 l = float4(los4[b * 8 + c]);
            acc = metal::fma(l.w, wq.w, metal::fma(
                l.z, wq.z, metal::fma(l.y, wq.y, metal::fma(l.x, wq.x, acc))));
        }
    }"""
)
_REG_STORE = "            if (!down) hn[s * D + kk + i] = hv;\n"
# The regrouped form's launch: down rows a front threadgroup, simdgroups
# an epilogue threadgroup (Z2 hc-lane probe, Apple M5 Ultra).
_REG = ("reg", 0)
_RPT = 4
_ESG = 16

# The epilogues' row, and with a copy that row once more in the gain's
# dtype, as a cast of the float32 row rounds it.
_WRITE = "mixed[d] = MT(m * 0.25f);\n"
_WRITE16 = "    mixed16[d] = H(MT(m * 0.25f));\n"

_HALF = (mx.float16, mx.bfloat16)
_LANES = (0, 4, 8, 16)
_INT = re.compile(r"\s*[+-]?[0-9]+")
_EPS: dict = {}


def _lever(name: str, unset: int, lowest: int) -> int:
    """kq_env_lever_from: an integer (or true, false, on, off, yes, no) of
    at least ``lowest``, else ``unset``."""
    e = os.environ.get(name)
    if not e:
        return unset
    v = e.lower()
    if v in ("false", "off", "no"):
        n = 0
    elif v in ("true", "on", "yes"):
        n = 1
    elif _INT.fullmatch(e):
        n = int(e)
    else:
        return unset
    return n if n >= lowest else unset


@functools.lru_cache(maxsize=1)
def _nax() -> bool:
    import mlx_kquant as kq
    fn = getattr(kq, "nax_available", None)
    return bool(fn()) if fn is not None else False


def kq_form():
    """(front, lanes) of kq's one-row mixer of q8_0 down and up on float32
    streams (kquant_hc_lowrank.cpp, KQuantHcLowrankMix::eval_gpu at one
    row): front "fn" for kq_hc_lowrank_front_fn, "jit" for the norm and
    front pair; lanes 0 for the one-lane epilogue, else the simdgroup
    epilogue's. None for a form not copied here."""
    unset = 8 if _nax() else 0
    lanes = _lever("KQ_HC_EPI_LPR", unset, 0)
    if lanes not in _LANES:
        lanes = unset
    if not lanes or _lever("KQ_HC_MIX_FN", 1, 0) < 1:
        return "jit", lanes
    sps = _lever("KQ_HC_FRONT_FN_SPS", 2, 1)
    mma = _lever("KQ_HC_EPI_MMA", 2, 0)
    if (_lever("KQ_HC_FRONT_MMA", 0, 0) != 0
            or _lever("KQ_HC_FRONT_FN_NO", 4, 1) >= 8
            or not 2 <= sps < 4 or 0 < mma <= 1):
        return None
    return "fn", lanes


@functools.lru_cache(maxsize=1)
def _kernels():
    from gmlx.envflags import env_bool
    if not env_bool("GMLX_Q4_HC_FOLD", True) or not mx.metal.is_available():
        return None

    def mk(name, ins, outs, src):
        return mx.fast.metal_kernel(name=name, input_names=ins,
                                    output_names=outs, source=src,
                                    header=_HDR)

    def front(kind, comb):
        if kind == "fn":
            load = _LOAD_COMB if comb else _LOAD_H
            src = _FN_FRONT_SRC.replace(
                "/*LOAD*/", load.format(r="0", i="s * D + kk + i"))
            src = src.replace("/*STORE*/\n", _FN_STORE if comb else "")
        else:
            src = _jit_front_src(comb)
        ins = ["h", "gamma", "wd", "wi", "eps"]
        if comb:
            ins += ["cout", "cinj"]
        outs = ["lo", "inj", "inv"] + (["hn"] if comb else [])
        return mk(f"gmlx_q4_hcf_{kind}_front" + ("_comb" if comb else ""),
                  ins, outs, src)

    def reg_front(comb):
        load = _LOAD_COMB if comb else _LOAD_H
        src = _REG_FRONT_SRC.replace(
            "/*LOAD*/", load.format(r="0", i="s * D + kk + i"))
        src = src.replace("/*STORE*/\n", _REG_STORE if comb else "")
        ins = ["h", "gamma", "wd", "wi"] + (["cout", "cinj"] if comb else [])
        outs = ["pt", "sqo"] + (["hn"] if comb else [])
        return mk("gmlx_q4_hcf_reg_front" + ("_comb" if comb else ""), ins,
                  outs, src)

    epi_ins = ["lo", "wu", "h", "inv", "gamma"]
    k = {(f, c): front(f, c) for f in ("fn", "jit") for c in (False, True)}
    for name, src in (("mr", _MR_EPI_SRC), ("lane", _LANE_EPI_SRC)):
        k[name] = mk(f"gmlx_q4_hcf_{name}_epi", epi_ins, ["mixed"], src)
        assert src.count(_WRITE) == 1
        k[name + "16"] = mk(f"gmlx_q4_hcf_{name}_epi16", epi_ins,
                            ["mixed", "mixed16"],
                            src.replace(_WRITE, _WRITE + _WRITE16))
    for c in (False, True):
        k[("reg", c)] = reg_front(c)
    reg_ins = ["pt", "sqo", "wu", "h", "gamma", "eps"]
    assert _REG_EPI_SRC.count(_WRITE) == 1
    k["reg"] = mk("gmlx_q4_hcf_reg_epi", reg_ins, ["mixed", "inj"],
                  _REG_EPI_SRC)
    k["reg16"] = mk("gmlx_q4_hcf_reg_epi16", reg_ins,
                    ["mixed", "inj", "mixed16"],
                    _REG_EPI_SRC.replace(_WRITE, _WRITE + _WRITE16))
    k["reg_half"] = mk("gmlx_q4_hcf_reg_epi_half", reg_ins, ["mixed", "inj"],
                       _REG_EPI_HALF_SRC)
    k["reg_half16"] = mk("gmlx_q4_hcf_reg_epi_half16", reg_ins,
                         ["mixed", "inj", "mixed16"],
                         _REG_EPI_HALF_SRC.replace(_WRITE, _WRITE + _WRITE16))
    return k


def _calls(kind: str, lanes: int, comb: bool, mt, both: bool, h, gamma, wd,
           wi, e, wu, *c):
    """The two kernel calls of a plan (front ``kind``, with the combine of
    ``c`` = (out, inject) when ``comb``; the epilogue of ``lanes``; the row
    in ``mt``, and with ``both`` its copy in the gain's dtype) on inputs it
    has checked: (mixed, inject), then the streams with a combine, then
    the copy with ``both``."""
    kern = _kernels()
    if kind in ("reg", "reg_half"):
        return _reg_calls(kern, kind == "reg_half", comb, mt, both, h, gamma,
                          wd, wi, e, wu, *c)
    D = h.shape[-1]
    LR = wd.shape[0]
    H = gamma.dtype
    hshape = h.shape
    ins = [h, gamma, wd, wi, e, *c]
    oshapes = [(1, LR), (*hshape[:-2], 4), (1, 4)]
    odtypes = [H, mx.float32, mx.float32]
    if comb:
        oshapes.append(hshape)
        odtypes.append(mx.float32)
    front = kern[(kind, comb)]
    if kind == "fn":
        outs = front(
            inputs=ins, template=[("D", D), ("LRR", LR), ("H", H)],
            grid=(32 * (LR // 4 + 1), 8, 1), threadgroup=(32, 8, 1),
            output_shapes=oshapes, output_dtypes=odtypes)
    else:
        outs = front(
            inputs=ins,
            template=[("D", D), ("LRR", LR), ("U", _hj._U), ("H", H)],
            grid=(256 * (LR // 8 + 1), 1, 1), threadgroup=(256, 1, 1),
            output_shapes=oshapes, output_dtypes=odtypes)
    lo, inj, inv = outs[0], outs[1], outs[2]
    hs = outs[3] if comb else h
    shape = (*hshape[:-2], D)
    oshapes = [shape, shape] if both else [shape]
    odtypes = [mt, H] if both else [mt]
    sfx = "16" if both else ""
    if lanes:
        m = kern["mr" + sfx](
            inputs=[lo, wu, hs, inv, gamma],
            template=[("D", D), ("LRR", LR), ("H", H), ("L", lanes),
                      ("MT", mt)],
            grid=(32 * (D * lanes // 128), 4, 1), threadgroup=(32, 4, 1),
            output_shapes=oshapes, output_dtypes=odtypes)
    else:
        m = kern["lane" + sfx](
            inputs=[lo, wu, hs, inv, gamma],
            template=[("D", D), ("LRR", LR), ("H", H), ("MT", mt)],
            grid=(D, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=oshapes, output_dtypes=odtypes)
    return (m[0], inj) + ((outs[3],) if comb else ()) + tuple(m[1:])


def _reg_calls(kern, wu_half, comb, mt, both, h, gamma, wd, wi, e, wu, *c):
    """_calls of the regrouped form."""
    D = h.shape[-1]
    LR = wd.shape[0]
    H = gamma.dtype
    hshape = h.shape
    f32 = mx.float32
    outs = kern[("reg", comb)](
        inputs=[h, gamma, wd, wi, *c],
        template=[("D", D), ("LRR", LR), ("H", H), ("RPT", _RPT)],
        grid=(32 * (LR // _RPT + 1), 8 * 4, 1), threadgroup=(32, 8, 1),
        output_shapes=[(4, LR + 4), (4,)] + ([hshape] if comb else []),
        output_dtypes=[f32, f32] + ([f32] if comb else []))
    hs = outs[2] if comb else h
    shape = (*hshape[:-2], D)
    ek = ("reg_half16" if both else "reg_half") if wu_half else (
        "reg16" if both else "reg")
    m = kern[ek](
        inputs=[outs[0], outs[1], wu, hs, gamma, e],
        template=[("D", D), ("LRR", LR), ("H", H), ("MT", mt),
                  ("ESG", _ESG)],
        grid=(32 * (D // _ESG), _ESG, 1), threadgroup=(32, _ESG, 1),
        output_shapes=[shape, (*hshape[:-2], 4)] + ([shape] if both else []),
        output_dtypes=[mt, f32] + ([H] if both else []))
    return (m[0], m[1]) + ((outs[2],) if comb else ()) + tuple(m[2:])


@functools.lru_cache(maxsize=None)
def _fold_fn(kind: str, lanes: int, comb: bool, mt, both: bool = False):
    """_calls compiled: a repeat call replays its two kernels, with no
    kernel source written for them again."""
    return mx.compile(functools.partial(_calls, kind, lanes, comb, mt, both))


# Whether the regrouped kernels launch for a mixer's shapes and dtypes.
_REG_OK: dict = {}


def _reg_launches(gamma, wd, wi, e, wu, mt, both: bool,
                  wu_half: bool = False) -> bool:
    """Whether the regrouped form's kernels run on this GPU for these
    weights' shapes and dtypes, tried once: its epilogue launches
    threadgroups of 32 * _ESG threads, and a pipeline compiled to a lower
    ceiling raises at eval. A mixer whose launch fails keeps kq's form."""
    D = gamma.size // 4
    key = (D, wd.shape[0], gamma.dtype, wu.dtype, mt, both)
    ok = _REG_OK.get(key)
    if ok is None:
        h = mx.zeros((4, D), dtype=mx.float32)
        c = (mx.zeros((D,), dtype=mt), mx.zeros((4,), dtype=mx.float32))
        rk = "reg_half" if wu_half else "reg"
        try:
            for comb, b16 in ((False, False), (True, False)) + (
                    ((True, True),) if both else ()):
                guard.eval(_calls(rk, 0, comb, mt, b16, h, gamma, wd, wi,
                                  e, wu, *(c if comb else ())),
                           site="hc-fold-probe", owner="scratch")
            ok = True
        except Exception:  # noqa: BLE001  (MLX raises at eval)
            ok = False
        _REG_OK[key] = ok
    return ok


class FoldPlan(NamedTuple):
    """What a mixer's fold reads, checked once (``plan``): the compiled
    calls with and without a combine, and with a combine and the 16-bit
    copy of a float32 row (None for a row in the gain's dtype), the width,
    the eps array and the weights."""
    comb: object
    plain: object
    comb16: object
    D: int
    e: mx.array
    gamma: mx.array
    wd: mx.array
    wi: mx.array
    wu: mx.array


def plan(gamma, wd, wi, wu, eps, mixed_dtype=None, form=None):
    """The FoldPlan of a mixer's weights (norm gain ``gamma``, q8_0 down
    ``wd`` and up ``wu``, float32 inject ``wi``) for ``form`` (a kq form,
    or the regrouped one; kq_form()'s, read now, when None), its row in
    ``mixed_dtype`` (the gain's) or
    float32, kq's form where the regrouped kernels do not launch on this
    GPU (_reg_launches); None where kq runs a form not copied here, the kernels do
    not take the weights, or the default device is not the GPU (a CPU
    call keeps the combine and kq's op)."""
    if _kernels() is None or mx.default_device().type != mx.DeviceType.gpu:
        return None
    K = gamma.size
    D = K // 4
    LR = wd.shape[0] if wd.ndim == 2 else 0
    H = gamma.dtype
    wu_q8 = wu.dtype == mx.uint8 and wu.shape == (K, LR // 32 * 34)
    wu_half = wu.dtype == H and wu.shape == (K, LR)
    if (K % 4 or D % 256 or not 256 <= D <= 4096
            or LR % 32 or not 32 <= LR <= 512 or H not in _HALF
            or wd.dtype != mx.uint8 or wd.shape != (LR, K // 32 * 34)
            or wi.dtype != mx.float32 or wi.shape != (4, K)
            or not (wu_q8 or wu_half)
            or (mixed_dtype is not None and mixed_dtype != H)):
        return None
    if form is None:
        form = kq_form()
        if form is None:
            return None
    kind, lanes = form
    if wu_half and kind != "reg":
        return None
    mt = mx.float32 if mixed_dtype is None else mixed_dtype
    e = _EPS.get(eps)
    if e is None:
        e = _EPS[eps] = mx.array([eps], dtype=mx.float32)
    if kind == "reg":
        if not _reg_launches(gamma, wd, wi, e, wu, mt, mixed_dtype is None,
                             wu_half=wu_half):
            if wu_half:
                return None
            form = kq_form()
            if form is None:
                return None
            kind, lanes = form
        elif wu_half:
            kind = "reg_half"
    return FoldPlan(
        _fold_fn(kind, lanes, True, mt), _fold_fn(kind, lanes, False, mt),
        _fold_fn(kind, lanes, True, mt, True) if mixed_dtype is None else None,
        D, e, gamma, wd, wi, wu)


_OUT = (mx.float16, mx.bfloat16, mx.float32)


def run(p: FoldPlan, h, out=None, inject=None, also16: bool = False):
    """The plan's mixer of one row of float32 streams ``h`` [..., 4, D]:
    (mixed, inject, streams, copy) of ``h + out * inject`` with ``out``,
    else with streams None. ``also16`` with a float32 row and a combine:
    copy is ``mixed.astype(gain dtype)`` from the same kernel, else None.
    None where the row is not one the kernels take."""
    sh = h.shape
    if (h.dtype != mx.float32 or len(sh) < 2 or sh[-1] != p.D
            or sh[-2] != 4 or h.size != 4 * p.D):
        return None
    if out is None:
        mixed, inj = p.plain(h, p.gamma, p.wd, p.wi, p.e, p.wu)
        return mixed, inj, None, None
    if (out.dtype not in _OUT or out.size != p.D
            or inject.dtype != mx.float32 or inject.size != 4):
        return None
    if also16 and p.comb16 is not None:
        return p.comb16(h, p.gamma, p.wd, p.wi, p.e, p.wu, out, inject)
    return (*p.comb(h, p.gamma, p.wd, p.wi, p.e, p.wu, out, inject), None)


def hc_fold_mix(h, gamma, wd, wi, wu, eps, mixed_dtype=None, comb=None,
                form=None, also16=False):
    """(mixed, inject, hn) of the mixer of one row of streams ``h``
    [..., 4, D], q8_0 down ``wd`` and up ``wu``, float32 inject ``wi``.
    With ``comb`` (out, inject): the mixer of ``h + out * inject``, and
    ``hn`` those streams; without, ``hn`` is None. ``also16``: the copy of
    run appended. ``form``: kq_form()'s, read now when None. None where kq
    runs a form not copied here or the kernels do not take the inputs:
    plan, then run."""
    p = plan(gamma, wd, wi, wu, eps, mixed_dtype, form)
    if p is None:
        return None
    r = run(p, h, *(comb or ()), also16=also16)
    return r if r is None or also16 else r[:3]


def fold_form():
    """The fold's form where its kernels are built (``GMLX_Q4_HC_FOLD``,
    Metal) and the default device is the GPU, else None: the regrouped
    form where kq's would be its default on a GPU with the tensor-op units
    and ``GMLX_Q4_HC_REGROUP`` is not off, else kq_form(). Read once, by
    the model's load (prepare_runtime)."""
    if mx.default_device().type != mx.DeviceType.gpu:
        return None
    return lever_form()


def lever_form():
    """fold_form's answer on the GPU, read from the levers as they stand
    without asking the default device: what a load off the GPU keeps for
    its first call on it."""
    if _kernels() is None:
        return None
    from gmlx.envflags import env_bool
    form = kq_form()
    if form == ("fn", 8) and _nax() and env_bool("GMLX_Q4_HC_REGROUP", True):
        return _REG
    return form
