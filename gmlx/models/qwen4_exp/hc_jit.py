"""The low-rank hyper-connection mixer of up to 16 rows as two Metal
kernels built for the mixer's shapes.

``hc_jit_mix`` gives the bits of kq's ``hc_lowrank_mix`` on float32
streams with a half norm gain, a q8_0 down, a float32 inject and a float
up: the front folds the norm in (the norm kernel's sums, then the q8_0
sums of kq's qmv, one down row a simdgroup) and the epilogue rebuilds the
normalized values from the streams. With the shapes as constants every
loop of a thread is unrolled, which is where the time of a small kernel
goes. ``GMLX_Q4_HC_JIT=0`` keeps the kq op.
"""

from __future__ import annotations

import functools

import mlx.core as mx

_HDR = "#include <metal_simdgroup>\nusing namespace metal;\n"

# The kernels write their math out as kq's build compiles it:
# metal::precise::exp, rsqrt and divide, so their bits do not depend on
# the JIT's compile mode.

# Thread t of a 256-thread group sums k = t, t + 256, ... of each stream
# (loads first), a simdgroup adds its lanes, and the 8 partials add in
# order: kq_hc_lowrank_norm's sum of squares. Down row out = 8 tg + sg:
# lane l takes inputs 256 i + 8 l to + 7, an fma chain of 8, then
# fma(d, partial, acc) in step order, U steps of loads issued ahead.
_FRONT_SRC = r"""
    const int lane = int(thread_index_in_simdgroup);
    const int sg = int(simdgroup_index_in_threadgroup);
    const int tid = int(thread_index_in_threadgroup);
    constexpr int K = 4 * D;
    constexpr int ROWB = K / 32 * 34;
    constexpr int NJ = D / 256;
    const int tgx = int(threadgroup_position_in_grid.x);
    const int r = int(threadgroup_position_in_grid.y);
    const device float* hr = h + (size_t)r * K;
    threadgroup float part[4][8];
    threadgroup float invs[4];
    {
        float x[4][NJ];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            #pragma unroll
            for (int j = 0; j < NJ; ++j) x[s][j] = hr[s * D + 256 * j + tid];
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float a = 0.0f;
            #pragma unroll
            for (int j = 0; j < NJ; ++j) a = metal::fma(x[s][j], x[s][j], a);
            const float t = simd_sum(a);
            if (lane == 0) part[s][sg] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4) {
        float ssq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) ssq += part[tid][i];
        const float v = metal::precise::rsqrt(metal::precise::divide(ssq, float(D)) + eps[0]);
        invs[tid] = v;
        if (tgx == 0) inv[r * 4 + tid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tgx < LRR / 8) {
        const int out = tgx * 8 + sg;
        const device uint8_t* wrow = wd + (size_t)out * ROWB;
        float result = 0.0f;
        for (int k0 = 0; k0 < K; k0 += 256 * U) {
            float xv[U][8];
            float dv[U];
            char qv[U][8];
            #pragma unroll
            for (int u = 0; u < U; ++u) {
                const int kg = k0 + 256 * u + lane * 8;
                const float iv = invs[kg / D];
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    xv[u][i] = float(hr[kg + i] * iv * float(gamma[kg + i]));
                const int blk = kg / 32;
                const int within = kg - blk * 32;
                const device uint8_t* b = wrow + blk * 34;
                dv[u] = float(*(const device half*)b);
                const device char* qp = (const device char*)(b + 2 + within);
                #pragma unroll
                for (int i = 0; i < 8; ++i) qv[u][i] = qp[i];
            }
            #pragma unroll
            for (int u = 0; u < U; ++u) {
                float partial = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    partial = metal::fma(xv[u][i], float(qv[u][i]), partial);
                result = metal::fma(dv[u], partial, result);
            }
        }
        const float sum = simd_sum(result);
        if (lane == 0) {
            const float t = float(H(sum)) * 0.25f;
            const float sig =
                float(H(metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-t))));
            lo[(size_t)r * LRR + out] = H(t * sig);
        }
    } else if (sg < 4) {
        const device float* wr = wi + (size_t)sg * K;
        float result = 0.0f;
        for (int k0 = 0; k0 < K; k0 += 256 * U) {
            float xv[U][8];
            float wv[U][8];
            #pragma unroll
            for (int u = 0; u < U; ++u) {
                const int kg = k0 + 256 * u + lane * 8;
                const float iv = invs[kg / D];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    xv[u][i] = float(hr[kg + i] * iv * float(gamma[kg + i]));
                    wv[u][i] = wr[kg + i];
                }
            }
            #pragma unroll
            for (int u = 0; u < U; ++u) {
                float partial = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    partial = metal::fma(xv[u][i], wv[u][i], partial);
                result += partial;
            }
        }
        const float sum = simd_sum(result);
        if (lane == 0)
            inj[r * 4 + sg] = 2.0f
                * metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-(sum * 0.25f)));
    }
"""

# kq_hc_epilogue_ext's sums on a float up: the 4 lanes of column d take
# chunks q, q + 4, ... of 16 values of the four stream rows, an xor tree
# joins them, and lane 0 gates the normalized values and takes the mean.
_EPI_SRC = r"""
    const int lane = int(thread_index_in_simdgroup);
    const int sg = int(simdgroup_index_in_threadgroup);
    const int tid = int(thread_index_in_threadgroup);
    constexpr int L = 4;
    constexpr int NCH = LRR / 16;
    constexpr int K = 4 * D;
    const int q = lane % L;
    const int dd = lane / L;
    const int d = (int(threadgroup_position_in_grid.x) * 4 + sg) * 8 + dd;
    const int r = int(threadgroup_position_in_grid.z);
    threadgroup vec<H, 4> los[LRR / 4];
    for (int i = tid; i < LRR / 4; i += 128)
        los[i] = *(const device vec<H, 4>*)(lo + (size_t)r * LRR + i * 4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = q; c < NCH; c += L) {
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            const device vec<WU, 4>* p = (const device vec<WU, 4>*)(
                wu + (size_t)(s * D + d) * LRR + c * 16);
            float4x4 lw;
            lw[0] = float4(p[0]);
            lw[1] = float4(p[1]);
            lw[2] = float4(p[2]);
            lw[3] = float4(p[3]);
            const threadgroup vec<H, 4>* lp = los + c * 4;
            acc[s] += 1.0f
                * (dot(lw[0], float4(lp[0])) + dot(lw[1], float4(lp[1]))
                   + dot(lw[2], float4(lp[2])) + dot(lw[3], float4(lp[3])));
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
            const float x = float(h[(size_t)r * K + s * D + d]
                                  * inv[r * 4 + s] * float(gamma[s * D + d]));
            m = metal::fma(g, x, m);
        }
        mixed[(size_t)r * D + d] = MT(m * 0.25f);
/*M16*/
    }
"""
# The float32 row once more in the gain's dtype, as a cast of it rounds.
_EPI_M16 = "        mixed16[(size_t)r * D + d] = H(MT(m * 0.25f));\n"

_HALF = (mx.float16, mx.bfloat16)
_U = 4
_EPS: dict = {}


@functools.lru_cache(maxsize=1)
def _kernels():
    from gmlx.envflags import env_bool, env_int
    # KQ_HC_MIX_FN=2 asks kq for its other fold, which has other bits.
    if (not env_bool("GMLX_Q4_HC_JIT", True)
            or env_int("KQ_HC_MIX_FN", 1) >= 2
            or not mx.metal.is_available()):
        return None
    front = mx.fast.metal_kernel(
        name="gmlx_q4_hc_front",
        input_names=["h", "gamma", "wd", "wi", "eps"],
        output_names=["lo", "inj", "inv"], source=_FRONT_SRC, header=_HDR)
    epi = mx.fast.metal_kernel(
        name="gmlx_q4_hc_epi",
        input_names=["lo", "wu", "h", "inv", "gamma"],
        output_names=["mixed"], source=_EPI_SRC.replace("/*M16*/\n", ""),
        header=_HDR)
    epi16 = mx.fast.metal_kernel(
        name="gmlx_q4_hc_epi16",
        input_names=["lo", "wu", "h", "inv", "gamma"],
        output_names=["mixed", "mixed16"],
        source=_EPI_SRC.replace("/*M16*/\n", _EPI_M16), header=_HDR)
    return front, epi, epi16


def hc_jit_mix(h, gamma, wd, wi, wu, eps, mixed_dtype=None, also16=False):
    """(mixed, inject) of the mixer for streams h [..., 4, D], or None
    when the kernels do not take these inputs (the caller then runs the
    kq op). ``also16`` with a float32 mixed: (mixed, inject, mixed16),
    the last ``mixed.astype(gamma.dtype)`` written by the same kernel."""
    kern = _kernels()
    if (kern is None or mx.default_device().type != mx.DeviceType.gpu
            or h.dtype != mx.float32 or h.ndim < 2 or h.shape[-2] != 4):
        return None
    D = h.shape[-1]
    K = 4 * D
    rows = h.size // K if D else 0
    LR = wd.shape[0] if wd.ndim == 2 else 0
    H = gamma.dtype
    if (not 1 <= rows <= 16 or D % 256 or not 256 <= D <= 4096
            or LR % 32 or not 32 <= LR <= 512
            or H not in _HALF or gamma.size != K
            or wd.dtype != mx.uint8 or wd.shape != (LR, K // 32 * 34)
            or wi.dtype != mx.float32 or wi.shape != (4, K)
            or wu.dtype not in _HALF or wu.shape != (K, LR)
            or (mixed_dtype is not None and mixed_dtype != H)):
        return None
    e = _EPS.get(eps)
    if e is None:
        e = _EPS[eps] = mx.array([eps], dtype=mx.float32)
    front, epi, epi16 = kern
    lo, inj, inv = front(
        inputs=[h, gamma, wd, wi, e],
        template=[("D", D), ("LRR", LR), ("U", _U), ("H", H)],
        grid=(256 * (LR // 8 + 1), rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows, LR), (*h.shape[:-2], 4), (rows, 4)],
        output_dtypes=[H, mx.float32, mx.float32])
    mt = mx.float32 if mixed_dtype is None else mixed_dtype
    both = also16 and mixed_dtype is None
    shape = (*h.shape[:-2], D)
    outs = (epi16 if both else epi)(
        inputs=[lo, wu, h, inv, gamma],
        template=[("D", D), ("LRR", LR), ("H", H), ("WU", wu.dtype),
                  ("MT", mt)],
        grid=(D, 4, rows), threadgroup=(32, 4, 1),
        output_shapes=[shape, shape] if both else [shape],
        output_dtypes=[mt, H] if both else [mt])
    if both:
        return outs[0], inj, outs[1]
    return outs[0], inj
