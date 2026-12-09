# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""The fused MoE router of one row as one kernel: kq's
moe_router_matmul_topk (its skinny matmul's MMA form for the logits, then
kq_moe_router_topk's softmax, top-k and scores), without the launch
between its two kernels and the logits array they pass.

Each logit takes kq_skinny_mma's traversal at one 8x8 fragment: a
threadgroup's 8 columns, eight simdgroups over K in whole 64-input steps,
8x8 MMAs into two accumulators in turn, the splits added in simdgroup
order. Each threadgroup stores its logits, counts itself on a counter
zeroed for the call, and the last one to finish runs the top-k kernel's
softmax, picks and scores on them, a row at a time. The math is written
as kq's build compiles it (metal::precise::exp and divide), so the
indices and scores are the op's bits.

It takes what kq runs in the MMA form: one row of float32, float16 or
bfloat16 with K a multiple of 8, and KQ_SKINNY_MMA as kq reads it or,
unset, a GPU with the tensor-op units; a float32 weight [E + 1, K], the
shared gate last, E at most 1024; top_k in [1, min(E, 16)]; softmax
scores. ``GMLX_ROUTER_ONE=0`` keeps the op. Both levers are read once.

The lane form (``router_topk_lane``) is the same kernel with the logits
summed in another order, on bfloat16 rows: the logits' low float32 bits
differ from kq's, so a near-tied expert can change. It takes 1 to 16
rows, each with the sums it has alone; past one row the logits and kq's
top-k are two kernels. A model opts in by passing ``lane_rows`` of its
router.
"""

from __future__ import annotations

import functools
import os

import mlx.core as mx

from gmlx.envflags import env_bool

# kq_skinny_mv.h's run loader and kq_moe_glu_kq.h's rank and threshold
# helpers.
_HDR = r"""
#define KQ_ROUTER_MAX_E 1024
#define KQ_ROUTER_MAX_R 16
#define KQ_ROUTER_LIST_R 4
#define KQ_ROUTER_BOUND_J 2
#define KQ_ROUTER_LIST_CAP 128

template <typename U>
struct KqRun8 {
  float4 lo;
  float4 hi;
  static METAL_FUNC KqRun8 load(const device U* p, bool inside) {
    using U4 = vec<U, 4>;
    if (!inside) {
      return {float4(0.0f), float4(0.0f)};
    }
    return {float4(*(const device U4*)p), float4(*(const device U4*)(p + 4))};
  }
  METAL_FUNC float operator[](int i) const thread {
    return i < 4 ? lo[i] : hi[i - 4];
  }
};

METAL_FUNC void kq_router_rank(
    const threadgroup float4* dv, const threadgroup uint4* di, const threadgroup float* dp,
    int n, int i, int R, uint tid, device uint32_t* indices,
    threadgroup float* win_v, threadgroup uint* win_i) {
  const float4 cv4 = float4(reinterpret_cast<const threadgroup float*>(dv)[i]);
  const uint ci = reinterpret_cast<const threadgroup uint*>(di)[i];
  const uint4 ci4 = uint4(ci);
  uint4 acc = uint4(0);
  const int nb = n / 4;
  for (int b = 0; b < nb; b++) {
    const uint4 gt = select(uint4(0), uint4(1), dv[b] > cv4);
    const uint4 eq = select(uint4(0), uint4(1), dv[b] == cv4);
    const uint4 lo = select(uint4(0), uint4(1), di[b] < ci4);
    acc += gt | (eq & lo);
  }
  if (n % 4) {
    const uint4 in =
        select(uint4(0), uint4(1), int4(4 * nb) + int4(0, 1, 2, 3) < int4(n));
    const uint4 gt = select(uint4(0), uint4(1), dv[nb] > cv4);
    const uint4 eq = select(uint4(0), uint4(1), dv[nb] == cv4);
    const uint4 lo = select(uint4(0), uint4(1), di[nb] < ci4);
    acc += in & (gt | (eq & lo));
  }
  const uint rank = acc.x + acc.y + acc.z + acc.w;
  if (rank < uint(R)) {
    indices[(int64_t)tid * R + rank] = ci;
    win_v[rank] = dp[i];
    win_i[rank] = ci;
  }
}

template <int NT>
METAL_FUNC float kq_router_jth(const thread float* v, int n, int J, uint lid) {
  float cur = 0.0f;
  int c = 0;
  for (int j = 0; j < J && c < J; j++) {
    float lm = -INFINITY;
    for (int k = 0, x = lid; x < n; k++, x += NT) {
      if (j == 0 || v[k] < cur) {
        lm = metal::max(lm, v[k]);
      }
    }
    cur = simd_max(lm);
    int m = 0;
    for (int k = 0, x = lid; x < n; k++, x += NT) {
      m += v[k] >= cur ? 1 : 0;
    }
    c = simd_sum(m);
  }
  return cur;
}
"""

# kq_skinny_mma<XT, float, F = 1>, then kq_moe_router_topk<float> with
# SHARED = 1, softmax scores, no per-expert scale or bias and scale 1.
_SRC = r"""
  constexpr int SPLITS = 8;
  constexpr int G = (N + 7) / 8;
  const uint lid = thread_position_in_threadgroup.x;
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  threadgroup float2 parts[SPLITS * 32];
  {
    const short qid = short(simd_lid / 4);
    const short fm = (qid & 4) + short((simd_lid / 2) % 4);
    const short fn = (qid & 2) * 2 + short(simd_lid % 2) * 2;
    const int runs = K / 8;
    const int steps = (K + 63) / 64;
    const int first = int(simd_gid) * steps / SPLITS;
    const int last = (int(simd_gid) + 1) * steps / SPLITS;
    const int col = int(threadgroup_position_in_grid.x) * 8 + fn;
    const device float* w0 = wr + (int64_t)min(col, N - 1) * K;
    const device float* w1 = wr + (int64_t)min(col + 1, N - 1) * K;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    KqRun8<float> nb0;
    KqRun8<float> nb1;
    {
      const int run = first * 8 + fm;
      nb0 = KqRun8<float>::load(w0 + run * 8, first < last && run < runs);
      nb1 = KqRun8<float>::load(w1 + run * 8, first < last && run < runs);
    }
    for (int step = first; step < last; ++step) {
      const KqRun8<float> b0 = nb0;
      const KqRun8<float> b1 = nb1;
      if (step + 1 < last) {
        const int run = (step + 1) * 8 + fm;
        nb0 = KqRun8<float>::load(w0 + run * 8, run < runs);
        nb1 = KqRun8<float>::load(w1 + run * 8, run < runs);
      }
      const int run = step * 8 + fn;
      const int row = fm;
      const device XT* xr = x + (int64_t)min(row, M - 1) * K + run * 8;
      const KqRun8<XT> a0 = KqRun8<XT>::load(xr, row < M && run < runs);
      const KqRun8<XT> a1 = KqRun8<XT>::load(xr + 8, row < M && run + 1 < runs);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        simdgroup_float8x8 a;
        simdgroup_float8x8 b;
        a.thread_elements()[0] = a0[j];
        a.thread_elements()[1] = a1[j];
        b.thread_elements()[0] = b0[j];
        b.thread_elements()[1] = b1[j];
        if (j % 2 == 0) {
          simdgroup_multiply_accumulate(acc0, a, b, acc0);
        } else {
          simdgroup_multiply_accumulate(acc1, a, b, acc1);
        }
      }
    }
    const float2 e0 = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
    const float2 e1 = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
    parts[simd_gid * 32 + simd_lid] = e0 + e1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0 && fm < M) {
      float2 total = float2(0.0f);
      for (int s = 0; s < SPLITS; ++s) {
        total += parts[s * 32 + simd_lid];
      }
      device atomic_float* lg = (device atomic_float*)logits + (int64_t)fm * N;
      if (col < N) atomic_store_explicit(lg + col, total.x, memory_order_relaxed);
      if (col + 1 < N) atomic_store_explicit(lg + col + 1, total.y, memory_order_relaxed);
    }
  }
  // The last threadgroup to finish has every logit.
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  threadgroup uint last_sh;
  threadgroup_barrier(mem_flags::mem_device);
  if (lid == 0) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    uint old = atomic_fetch_add_explicit((device atomic_uint*)cnt, 1u, memory_order_relaxed);
    last_sh = old == (uint)(G - 1) ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (last_sh == 0u) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

  constexpr int NT = 256;
  constexpr int NSG = NT / 32;
  constexpr int OWN = KQ_ROUTER_MAX_E / NT;
  constexpr int SHARED = 1;
  constexpr uint NEG_INF = 0xff800000u;
  constexpr uint NONE = 0xffffffffu;
  threadgroup float lrow[N];
  threadgroup float red_m[NSG];
  threadgroup float red_s[NSG];
  threadgroup float sg_t[NSG];
  threadgroup float4 mem_v4[KQ_ROUTER_MAX_E / 4];
  threadgroup uint4 mem_i4[KQ_ROUTER_MAX_E / 4];
  threadgroup float mem_p[KQ_ROUTER_MAX_E];
  threadgroup atomic_uint n_mem[2];
  threadgroup atomic_uint eqm[KQ_ROUTER_MAX_E / 32];
  threadgroup float win_v[KQ_ROUTER_MAX_R];
  threadgroup uint win_i[KQ_ROUTER_MAX_R];
  for (int tid = 0; tid < M; ++tid) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = lid; e < N; e += NT) {
      lrow[e] = atomic_load_explicit(
          (device atomic_float*)logits + (int64_t)tid * N + e, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float pl[OWN];
    {
      float m = -INFINITY;
      for (int e = lid; e < E; e += NT) {
        m = metal::max(m, float(lrow[e]));
      }
      m = simd_max(m);
      if (simd_lid == 0) {
        red_m[simd_gid] = m;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float gmax = red_m[0];
      for (int i = 1; i < NSG; i++) {
        gmax = metal::max(gmax, red_m[i]);
      }
      float s = 0;
      for (int k = 0, e = lid; e < E; k++, e += NT) {
        const float v = metal::precise::exp(float(lrow[e]) - gmax);
        pl[k] = v;
        s += v;
      }
      s = simd_sum(s);
      if (simd_lid == 0) {
        red_s[simd_gid] = s;
      }
    }
    float kv[OWN];
    for (int k = 0, e = lid; e < E; k++, e += NT) {
      float v = pl[k];
      const uint vb = as_type<uint>(v);
      const bool skip =
          ((vb & 0x7f800000u) == 0x7f800000u && (vb & 0x007fffffu) != 0u) ||
          vb == NEG_INF;
      kv[k] = skip ? as_type<float>(NEG_INF) : v;
    }
    threadgroup float* mem_v = reinterpret_cast<threadgroup float*>(mem_v4);
    threadgroup uint* mem_i = reinterpret_cast<threadgroup uint*>(mem_i4);
    if (R <= KQ_ROUTER_LIST_R) {
      uint taken = 0;
      for (int r = 0; r < R; r++) {
        float bv = -INFINITY;
        uint bi = NONE;
        uint fi = NONE;
        for (int k = 0, e = lid; e < E; k++, e += NT) {
          if ((taken >> k) & 1u) {
            continue;
          }
          const float v = kv[k];
          if (as_type<uint>(v) == NEG_INF) {
            fi = metal::min(fi, uint(e));
          } else if (bi == NONE || v > bv || (v == bv && uint(e) < bi)) {
            bv = v;
            bi = uint(e);
          }
        }
        const float sv = simd_max(bv);
        uint wi = simd_min((bi != NONE && bv == sv) ? bi : NONE);
        float wv = sv;
        if (wi == NONE) {
          wi = simd_min(fi);
          wv = as_type<float>(NEG_INF);
        }
        const int c = int(simd_gid) * R + r;
        if (wi == NONE) {
          if (simd_lid == 0) {
            mem_v[c] = wv;
            mem_i[c] = NONE;
            mem_p[c] = 0.0f;
          }
        } else if (wi % uint(NT) == lid) {
          const uint k = wi / uint(NT);
          taken |= 1u << k;
          mem_v[c] = wv;
          mem_i[c] = wi;
          mem_p[c] = pl[k];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const int NC = NSG * R;
      if (int(lid) < NC && mem_i[lid] != NONE) {
        kq_router_rank(mem_v4, mem_i4, mem_p, NC, lid, R, tid, indices, win_v, win_i);
      }
    } else {
      constexpr uint WORD = 32;
      const int S = metal::min(NSG, (E + int(WORD) - 1) / int(WORD));
      const int J = (R + S - 1) / S;
      if (lid < 2) {
        atomic_store_explicit(&n_mem[lid], 0u, memory_order_relaxed);
      }
      if (J <= KQ_ROUTER_BOUND_J && int(simd_gid) < S) {
        const float cur = kq_router_jth<NT>(kv, E, J, lid);
        if (simd_lid == 0) {
          sg_t[simd_gid] = cur;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float t = as_type<float>(NEG_INF);
      if (J <= KQ_ROUTER_BOUND_J) {
        t = sg_t[0];
        for (int i = 1; i < S; i++) {
          t = metal::min(t, sg_t[i]);
        }
      }
      uint mine = 0;
      for (int k = 0, e = lid; e < E; k++, e += NT) {
        mine += kv[k] > t ? 1u : 0u;
      }
      uint at = simd_sum(mine);
      if (simd_lid == 0 && at > 0) {
        at = atomic_fetch_add_explicit(&n_mem[0], at, memory_order_relaxed);
      }
      at = simd_broadcast_first(at) + simd_prefix_exclusive_sum(mine);
      for (int k = 0, e0 = int(lid - simd_lid); e0 < E; k++, e0 += NT) {
        const int e = e0 + int(simd_lid);
        const bool in = e < E;
        const uint w = uint(uint64_t(simd_ballot(in && kv[k] == t)));
        if (simd_lid == 0) {
          atomic_store_explicit(&eqm[e0 / int(WORD)], w, memory_order_relaxed);
        }
        if (in && kv[k] > t) {
          mem_v[at] = kv[k];
          mem_i[at] = uint(e);
          mem_p[at] = pl[k];
          at++;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      int g = int(atomic_load_explicit(&n_mem[0], memory_order_relaxed));
      if (g > KQ_ROUTER_LIST_CAP) {
        float rv[OWN];
        uint ri[OWN];
        float rp[OWN];
        for (int k = 0, i = lid; i < g; k++, i += NT) {
          rv[k] = mem_v[i];
          ri[k] = mem_i[i];
          rp[k] = mem_p[i];
        }
        const int S2 = metal::min(NSG, g / int(WORD));
        const int J2 = (R + S2 - 1) / S2;
        if (int(simd_gid) < S2) {
          const float cur = kq_router_jth<NT>(rv, g, J2, lid);
          if (simd_lid == 0) {
            sg_t[simd_gid] = cur;
          }
        }
        if (lid < KQ_ROUTER_MAX_E / WORD) {
          atomic_store_explicit(&eqm[lid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float t2 = sg_t[0];
        for (int i = 1; i < S2; i++) {
          t2 = metal::min(t2, sg_t[i]);
        }
        t = metal::max(t, t2);
        mine = 0;
        for (int k = 0, i = lid; i < g; k++, i += NT) {
          mine += rv[k] > t ? 1u : 0u;
        }
        at = simd_sum(mine);
        if (simd_lid == 0 && at > 0) {
          at = atomic_fetch_add_explicit(&n_mem[1], at, memory_order_relaxed);
        }
        at = simd_broadcast_first(at) + simd_prefix_exclusive_sum(mine);
        for (int k = 0, i = lid; i < g; k++, i += NT) {
          if (rv[k] > t) {
            mem_v[at] = rv[k];
            mem_i[at] = ri[k];
            mem_p[at] = rp[k];
            at++;
          }
        }
        for (int k = 0, e = lid; e < E; k++, e += NT) {
          if (kv[k] == t) {
            atomic_fetch_or_explicit(&eqm[uint(e) / WORD], 1u << (uint(e) % WORD),
                                     memory_order_relaxed);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        g = int(atomic_load_explicit(&n_mem[1], memory_order_relaxed));
      }
      for (int i = lid; i < g; i += NT) {
        kq_router_rank(mem_v4, mem_i4, mem_p, g, i, R, tid, indices, win_v, win_i);
      }
      if (g < R) {
        const uint wl = atomic_load_explicit(&eqm[simd_lid], memory_order_relaxed);
        const uint before = simd_prefix_exclusive_sum(uint(metal::popcount(wl)));
        for (int k = 0, e0 = int(lid - simd_lid); e0 < E; k++, e0 += NT) {
          const ushort wd = ushort(e0 / int(WORD));
          const uint w = simd_shuffle(wl, wd);
          const uint rank = uint(g) + simd_shuffle(before, wd) +
              metal::popcount(w & ((1u << simd_lid) - 1u));
          if (e0 + int(simd_lid) < E && ((w >> simd_lid) & 1u) && rank < uint(R)) {
            indices[(int64_t)tid * R + rank] = uint(e0) + simd_lid;
            win_v[rank] = pl[k];
            win_i[rank] = uint(e0) + simd_lid;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* srow = scores + (int64_t)tid * (R + SHARED);
    if (int(lid) < R) {
      float gsum = 0;
      for (int i = 0; i < NSG; i++) {
        gsum += red_s[i];
      }
      float ps = 0;
      for (int r = 0; r < R; r++) {
        ps += win_v[r];
      }
      const float denom = NORM ? ps : gsum;
      float sv = metal::precise::divide(win_v[lid], denom);
      srow[lid] = sv * 1.0f;
    } else if (SHARED && int(lid) == R) {
      srow[R] = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-float(lrow[E])));
    }
  }
"""

# The lane form's logits, in place of the MMA traversal: a simdgroup an
# expert of a row on bfloat16 rows, lane l over columns l * 4 + 128 * i in
# turn, each product added in float32, then a shuffle-down tree over the
# lanes. The products of half-float inputs are exact in float32, so the
# sum has one value whether or not the compiler contracts it. A row's
# logits take the same sums at any row count.
_LANE_MM = r"""
  {
    const int sg = int(threadgroup_position_in_grid.x) * 8 + int(simd_gid);
    if (sg < N * M) {
      const device WT* w = wr + (int64_t)(sg % N) * K;
      const device XT* xr = x + (int64_t)(sg / N) * K;
      float r = 0.0f;
      for (int i = 0; i < K / 128; ++i) {
        const int bn = int(simd_lid) * 4 + i * 128;
#pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          r += float(w[bn + tn]) * float(xr[bn + tn]);
        }
      }
      for (ushort sn = 16; sn >= 1; sn >>= 1) {
        r += simd_shuffle_down(r, sn);
      }
      if (simd_lid == 0) {
        atomic_store_explicit((device atomic_float*)logits + sg, r, memory_order_relaxed);
      }
    }
  }
"""
_G = "constexpr int G = (N + 7) / 8;"
_SRC_LANE = (_SRC[:_SRC.index("  threadgroup float2 parts")].replace(
                 _G, "constexpr int G = (N * M + 7) / 8;") + _LANE_MM
             + _SRC[_SRC.index("  // The last threadgroup to finish"):])
assert _G in _SRC


def _flag(name: str):
    """kq_env_flag: True or False for 0, 1, true, false, on, off, yes or
    no; None unset or otherwise."""
    e = os.environ.get(name, "")
    v = e.lower()
    if v in ("false", "off", "no"):
        return False
    if v in ("true", "on", "yes"):
        return True
    try:
        n = int(e)
    except ValueError:
        return None
    return bool(n) if n in (0, 1) else None


@functools.lru_cache(maxsize=1)
def _mma() -> bool:
    """Whether kq's skinny matmul takes its MMA form for K a multiple of 8
    (kq_skinny_mv_gpu): KQ_SKINNY_MMA, unset a GPU with the tensor-op
    units."""
    f = _flag("KQ_SKINNY_MMA")
    if f is not None:
        return f
    import mlx_kquant as kq

    fn = getattr(kq, "nax_available", None)
    return bool(fn()) if fn is not None else False


@functools.lru_cache(maxsize=1)
def _on() -> bool:
    return env_bool("GMLX_ROUTER_ONE", True) and mx.metal.is_available() and _mma()


def takes(xf: mx.array, rc: mx.array, top_k: int) -> bool:
    """Whether the kernel takes the router of ``xf`` [1, K] on ``rc``
    [E + 1, K] (see the module's note)."""
    if xf.ndim != 2 or rc.ndim != 2 or xf.shape[0] != 1:
        return False
    K, E = xf.shape[1], rc.shape[0] - 1
    return (K % 8 == 0 and rc.shape[1] == K and rc.dtype == mx.float32
            and xf.dtype in (mx.float16, mx.bfloat16, mx.float32)
            and 1 <= top_k <= min(E, 16) and E <= 1024 and _on())


@functools.lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="gmlx_moe_router_one", input_names=["x", "wr", "cnt"],
        output_names=["indices", "scores", "logits"], source=_SRC,
        header=_HDR)


def _call(M: int, N: int, K: int, R: int, norm: bool, dt, xf, rc):
    """The kernel's (indices, scores, logits), on a counter zeroed for the
    call: calls in flight at once must not share one. Eight words: a
    smaller input binds in constant memory, which the kernel cannot
    write."""
    return _kernel()(
        inputs=[xf, rc, mx.zeros((8,), dtype=mx.uint32)],
        template=[("XT", dt), ("M", M), ("N", N), ("K", K), ("E", N - 1),
                  ("R", R), ("NORM", int(norm))],
        grid=(256 * ((N + 7) // 8), 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(M, R), (M, R + 1), (M * N,)],
        output_dtypes=[mx.uint32, mx.float32, mx.float32])


@functools.lru_cache(maxsize=None)
def _compiled(M: int, N: int, K: int, R: int, norm: bool, dt):
    """_call of one shape compiled: a repeat call replays the kernel, with
    no source written for it again."""
    return mx.compile(functools.partial(_call, M, N, K, R, norm, dt))


def router_topk(xf: mx.array, rc: mx.array, top_k: int, norm: bool):
    """(indices [1, top_k] uint32, scores [1, top_k + 1] float32, the
    shared gate last) of a call ``takes`` admits."""
    out = _compiled(xf.shape[0], rc.shape[0], xf.shape[1], top_k,
                    bool(norm), xf.dtype)(xf, rc)
    return out[0], out[1]


# The most rows the lane form takes: the widths a fused block decodes and
# verifies at.
LANE_ROWS = 16


def lane_rows(rc: mx.array):
    """A bfloat16 copy of the float32 router rows ``rc`` [E + 1, K] for
    the lane form, or None where it does not run: rows that are not
    bfloat16 values, K not whole 128-input steps, E past 1024, or the
    kernel off (see ``takes``)."""
    if (rc.ndim != 2 or rc.dtype != mx.float32 or rc.shape[1] % 128
            or rc.shape[0] - 1 > 1024 or not _on()):
        return None
    w = rc.astype(mx.bfloat16)
    if not mx.array_equal(w.astype(mx.float32), rc).item():
        return None
    return w


def takes_lane(xf: mx.array, rc16: mx.array, top_k: int) -> bool:
    """Whether the lane form takes the router of ``xf`` [t, K] on
    ``rc16`` (lane_rows): 1 to ``LANE_ROWS`` rows of half floats."""
    if xf.ndim != 2 or not 1 <= xf.shape[0] <= LANE_ROWS or rc16.ndim != 2:
        return False
    K, E = xf.shape[1], rc16.shape[0] - 1
    return (K % 128 == 0 and rc16.shape[1] == K and rc16.dtype == mx.bfloat16
            and xf.dtype in (mx.float16, mx.bfloat16)
            and 1 <= top_k <= min(E, 16) and E <= 1024 and _on())


@functools.lru_cache(maxsize=1)
def _kernel_lane():
    return mx.fast.metal_kernel(
        name="gmlx_moe_router_lane", input_names=["x", "wr", "cnt"],
        output_names=["indices", "scores", "logits"], source=_SRC_LANE,
        header=_HDR)


# The lane logits alone, for more than one row: the one-kernel form runs
# its top-k a row at a time in one threadgroup, and from three rows kq's
# top-k kernel on these logits is faster, with the same picks and scores.
_SRC_LANE_LOGITS = r"""
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
""" + _LANE_MM.replace(
    "atomic_store_explicit((device atomic_float*)logits + sg, r, "
    "memory_order_relaxed);", "logits[sg] = r;")
assert "logits[sg] = r;" in _SRC_LANE_LOGITS


@functools.lru_cache(maxsize=1)
def _kernel_lane_logits():
    return mx.fast.metal_kernel(
        name="gmlx_moe_router_lane_logits", input_names=["x", "wr"],
        output_names=["logits"], source=_SRC_LANE_LOGITS)


def _call_lane(M: int, N: int, K: int, R: int, norm: bool, dt, xf, rc16):
    """The lane form's (indices, scores, logits) of M rows: one row in
    the one kernel, on a counter zeroed for the call (see ``_call``);
    more rows as the logits kernel, then kq's top-k."""
    if M > 1:
        import mlx_kquant as kq

        lg = _kernel_lane_logits()(
            inputs=[xf, rc16],
            template=[("XT", dt), ("WT", rc16.dtype), ("M", M), ("N", N),
                      ("K", K)],
            grid=(256 * ((N * M + 7) // 8), 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(M, N)], output_dtypes=[mx.float32])[0]
        inds, sc = kq.moe_router_topk(lg, R, norm)
        return inds, sc, lg.reshape(-1)
    return _kernel_lane()(
        inputs=[xf, rc16, mx.zeros((8,), dtype=mx.uint32)],
        template=[("XT", dt), ("WT", rc16.dtype), ("M", M), ("N", N), ("K", K),
                  ("E", N - 1), ("R", R), ("NORM", int(norm))],
        grid=(256 * ((N * M + 7) // 8), 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(M, R), (M, R + 1), (M * N,)],
        output_dtypes=[mx.uint32, mx.float32, mx.float32])


@functools.lru_cache(maxsize=None)
def _compiled_lane(M: int, N: int, K: int, R: int, norm: bool, dt):
    return mx.compile(functools.partial(_call_lane, M, N, K, R, norm, dt))


def router_topk_lane(xf: mx.array, rc16: mx.array, top_k: int, norm: bool):
    """router_topk on the lane form's logits: the same softmax, picks and
    scores, of logits whose float32 sums run in the lane order."""
    out = _compiled_lane(xf.shape[0], rc16.shape[0], xf.shape[1], top_k,
                         bool(norm), xf.dtype)(xf, rc16)
    return out[0], out[1]
