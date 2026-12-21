# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Best-first Tree-DFlash2 builder, cost-optimal prefix trimmer, and verify loop.

For targets exposing ``supports_tree_verify``, ``speculative_verify_tree``, and
``commit_tree_verify`` (NemoChonk), Tree-DFlash2 expands the DFlash2
``CandidateSelector`` lattice into a best-first branching tree of up to 15
drafted nodes inside a single ``<= 16``-row verify pass, trims the tree prefix
to maximize expected tokens per millisecond, and verifies losslessly:

- Greedy (``temp == 0``): walks the exact argmax child matching the target.
- Sampled (``temp > 0``): draws exact i.i.d. target samples per row (since the
  drafter tree is fixed before the target RNG draw, matching a drawn token to a
  child is 100% lossless and strictly dominates ``min(P, q)`` rejection).
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Callable, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import topk

# Measured Nano-95B MXFP4+PI8 distinct-token tree verify costs (ms) for total rows 1..16.
DEFAULT_VERIFY_COSTS = {
    1: 9.15,
    2: 11.08,
    3: 12.05,
    4: 13.03,
    5: 13.90,
    6: 14.77,
    7: 15.46,
    8: 16.15,
    9: 17.27,
    10: 18.38,
    11: 19.50,
    12: 20.61,
    13: 21.17,
    14: 21.72,
    15: 22.28,
    16: 22.83,
}
DEFAULT_DRAFT_MS = 2.75

_TREE_WALK_CB_SRC = """
    constexpr uint FMAX = 64u;
    threadgroup float ah[256];
    threadgroup float cscore[32];
    threadgroup float cprob[32];
    threadgroup float f_cp[FMAX];
    threadgroup uint f_tok[FMAX];
    threadgroup uint f_dep[FMAX];
    threadgroup uint f_used[FMAX];
    threadgroup int f_par[FMAX];
    threadgroup uint f_len, emitted, exp_tok, exp_slot, done_flag;
    threadgroup int exp_idx;
    threadgroup float exp_cp;

    uint t = thread_index_in_threadgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;

    const uint max_n = uint(par[0]);
    const uint root_b = uint(par[1]);
    const uint deep_b = uint(par[2]);
    const float min_prob = par[3];
    const float inv_t = par[4];
    const float softcap = par[5];
    const uint vocab = uint(par[6]);
    const uint anchor_tok = uint(anchor[0]);

    if (t == 0u) {
        exp_tok = anchor_tok;
        exp_idx = -1;
        exp_slot = 0u;
        exp_cp = 1.0f;
        f_len = 0u;
        emitted = 0u;
        done_flag = (max_n == 0u || L == 0u || exp_tok >= vocab) ? 1u : 0u;
    }
    if (t < FMAX) f_used[t] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0u; step < max_n; ++step) {
        if (done_flag != 0u) break;
        if (exp_slot < L && exp_tok < vocab) {
            for (uint d = t; d < R; d += TG) {
                ah[d] = float(pred_w[size_t(exp_tok) * R + d]) * float(hp[size_t(exp_slot) * R + d]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < K) {
                for (uint sg_c = sg; sg_c < K; sg_c += (TG / 32u)) {
                    uint cand = uint(cands[size_t(exp_slot) * K + sg_c]);
                    float acc = 0.0f;
                    if (cand < vocab) {
                        const device C* srow = succ_w + size_t(cand) * R;
                        for (uint d = lane; d < R; d += 32u) {
                            acc = fma(ah[d], float(srow[d]), acc);
                        }
                    }
                    float pair = simd_sum(acc);
                    if (lane == 0u) {
                        float s = -INFINITY;
                        if (cand < vocab) {
                            s = float(unary[size_t(exp_slot) * K + sg_c]) + pair;
                            if (softcap > 0.0f) {
                                float z = metal::clamp(s / softcap, -20.0f, 20.0f);
                                s = softcap * metal::precise::tanh(z);
                            }
                        }
                        cscore[sg_c] = isfinite(s) ? s : -INFINITY;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float my_s = (lane < K) ? cscore[lane] : -INFINITY;
                float best = simd_max(my_s);
                float p_num = (lane < K && isfinite(my_s) && isfinite(best))
                    ? metal::precise::exp((my_s - best) * inv_t)
                    : 0.0f;
                float p_den = simd_sum(p_num);
                if (lane < K) {
                    cprob[lane] = (p_den > 0.0f && isfinite(my_s)) ? (p_num / p_den) : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0u) {
                uint bcap = min((exp_idx < 0) ? root_b : deep_b, uint(K));
                uint picked = 0u;
                for (uint rk = 0u; rk < bcap; ++rk) {
                    float best_p = -1.0f;
                    uint best_c = K;
                    for (uint c = 0u; c < K; ++c) {
                        if ((picked & (1u << c)) != 0u) continue;
                        uint ct = uint(cands[size_t(exp_slot) * K + c]);
                        if (ct < vocab && cprob[c] > best_p) {
                            best_p = cprob[c];
                            best_c = c;
                        }
                    }
                    if (best_c >= K || best_p <= 0.0f) break;
                    picked |= (1u << best_c);
                    float cp = exp_cp * best_p;
                    if (cp < min_prob && !(emitted == 0u && f_len == 0u && rk == 0u)) break;
                    uint ins = FMAX;
                    for (uint j = 0u; j < f_len; ++j) {
                        if (f_used[j] == 0u) { ins = j; break; }
                    }
                    if (ins == FMAX && f_len < FMAX) ins = f_len++;
                    if (ins == FMAX) {
                        float worst_p = cp;
                        for (uint j = 0u; j < FMAX; ++j) {
                            if (f_used[j] != 0u && f_cp[j] < worst_p) {
                                worst_p = f_cp[j];
                                ins = j;
                            }
                        }
                    }
                    if (ins < FMAX) {
                        f_tok[ins] = uint(cands[size_t(exp_slot) * K + best_c]);
                        f_par[ins] = exp_idx;
                        f_dep[ins] = exp_slot;
                        f_cp[ins] = cp;
                        f_used[ins] = 1u;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t == 0u) {
            uint best_j = FMAX;
            float best_cp = -1.0f;
            uint best_dep = 99u;
            for (uint j = 0u; j < f_len; ++j) {
                if (f_used[j] == 0u) continue;
                float cp = f_cp[j];
                if (cp > best_cp || (cp == best_cp && f_dep[j] < best_dep)) {
                    best_cp = cp;
                    best_dep = f_dep[j];
                    best_j = j;
                }
            }
            if (best_j >= FMAX) {
                done_flag = 1u;
            } else {
                f_used[best_j] = 0u;
                uint m = emitted;
                out_toks[m] = int(f_tok[best_j]);
                out_pars[m] = f_par[best_j];
                out_probs[m] = f_cp[best_j];
                emitted = m + 1u;
                exp_tok = f_tok[best_j];
                exp_idx = int(m);
                exp_slot = f_dep[best_j] + 1u;
                exp_cp = f_cp[best_j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0u) {
        out_count[0] = int(emitted);
    }
"""

_TREE_WALK_SRC = """
    constexpr uint FMAX = 64u;
    threadgroup float ah[256];
    threadgroup float cscore[32];
    threadgroup float cprob[32];
    threadgroup float f_cp[FMAX];
    threadgroup uint f_tok[FMAX];
    threadgroup uint f_dep[FMAX];
    threadgroup uint f_used[FMAX];
    threadgroup int f_par[FMAX];
    threadgroup int f_col[FMAX];
    threadgroup uint f_len, emitted, exp_slot, done_flag;
    threadgroup int exp_idx, exp_col;
    threadgroup float exp_cp;

    uint t = thread_index_in_threadgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;

    const uint max_n = uint(par[0]);
    const uint root_b = uint(par[1]);
    const uint deep_b = uint(par[2]);
    const float min_prob = par[3];
    const float inv_t = par[4];
    const float softcap = par[5];

    if (t == 0u) {
        exp_idx = -1;
        exp_slot = 0u;
        exp_col = -1;
        exp_cp = 1.0f;
        f_len = 0u;
        emitted = 0u;
        done_flag = (max_n == 0u || L == 0u) ? 1u : 0u;
    }
    if (t < FMAX) f_used[t] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0u; step < max_n; ++step) {
        if (done_flag != 0u) break;
        if (exp_slot < L) {
            for (uint d = t; d < R; d += TG) {
                float pval = (exp_idx < 0)
                    ? float(pred0[d])
                    : float(preds[((size_t(exp_slot - 1u) * K) + size_t(exp_col)) * R + d]);
                ah[d] = pval * float(hp[size_t(exp_slot) * R + d]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < K) {
                for (uint sg_c = sg; sg_c < K; sg_c += (TG / 32u)) {
                    float acc = 0.0f;
                    const device T* srow = succ + (size_t(exp_slot) * K + sg_c) * R;
                    for (uint d = lane; d < R; d += 32u) {
                        acc = fma(ah[d], float(srow[d]), acc);
                    }
                    float pair = simd_sum(acc);
                    if (lane == 0u) {
                        float s = float(unary[size_t(exp_slot) * K + sg_c]) + pair;
                        if (softcap > 0.0f) {
                            float z = metal::clamp(s / softcap, -20.0f, 20.0f);
                            s = softcap * metal::precise::tanh(z);
                        }
                        cscore[sg_c] = isfinite(s) ? s : -INFINITY;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float my_s = (lane < K) ? cscore[lane] : -INFINITY;
                float best = simd_max(my_s);
                float p_num = (lane < K && isfinite(my_s) && isfinite(best))
                    ? metal::precise::exp((my_s - best) * inv_t)
                    : 0.0f;
                float p_den = simd_sum(p_num);
                if (lane < K) {
                    cprob[lane] = (p_den > 0.0f && isfinite(my_s)) ? (p_num / p_den) : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0u) {
                uint bcap = min((exp_idx < 0) ? root_b : deep_b, uint(K));
                uint picked = 0u;
                for (uint rk = 0u; rk < bcap; ++rk) {
                    float best_p = -1.0f;
                    uint best_c = K;
                    for (uint c = 0u; c < K; ++c) {
                        if ((picked & (1u << c)) != 0u) continue;
                        if (cprob[c] > best_p) {
                            best_p = cprob[c];
                            best_c = c;
                        }
                    }
                    if (best_c >= K || best_p <= 0.0f) break;
                    picked |= (1u << best_c);
                    float cp = exp_cp * best_p;
                    if (cp < min_prob && !(emitted == 0u && f_len == 0u && rk == 0u)) break;
                    uint ins = FMAX;
                    for (uint j = 0u; j < f_len; ++j) {
                        if (f_used[j] == 0u) { ins = j; break; }
                    }
                    if (ins == FMAX && f_len < FMAX) ins = f_len++;
                    if (ins == FMAX) {
                        float worst_p = cp;
                        for (uint j = 0u; j < FMAX; ++j) {
                            if (f_used[j] != 0u && f_cp[j] < worst_p) {
                                worst_p = f_cp[j];
                                ins = j;
                            }
                        }
                    }
                    if (ins < FMAX) {
                        f_tok[ins] = uint(cands[size_t(exp_slot) * K + best_c]);
                        f_par[ins] = exp_idx;
                        f_dep[ins] = exp_slot;
                        f_col[ins] = int(best_c);
                        f_cp[ins] = cp;
                        f_used[ins] = 1u;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t == 0u) {
            uint best_j = FMAX;
            float best_cp = -1.0f;
            uint best_dep = 99u;
            for (uint j = 0u; j < f_len; ++j) {
                if (f_used[j] == 0u) continue;
                float cp = f_cp[j];
                if (cp > best_cp || (cp == best_cp && f_dep[j] < best_dep)) {
                    best_cp = cp;
                    best_dep = f_dep[j];
                    best_j = j;
                }
            }
            if (best_j >= FMAX) {
                done_flag = 1u;
            } else {
                f_used[best_j] = 0u;
                uint m = emitted;
                out_toks[m] = int(f_tok[best_j]);
                out_pars[m] = f_par[best_j];
                out_probs[m] = f_cp[best_j];
                emitted = m + 1u;
                exp_idx = int(m);
                exp_slot = f_dep[best_j] + 1u;
                exp_col = f_col[best_j];
                exp_cp = f_cp[best_j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0u) {
        out_count[0] = int(emitted);
    }
"""


_TREE_WALK_CB_GPU_SRC = (
    _TREE_WALK_CB_SRC.replace(
        "    threadgroup uint f_len, emitted, exp_tok, exp_slot, done_flag;",
        "    threadgroup uint f_len, emitted, exp_tok, exp_slot, done_flag;\n"
        "    threadgroup int vt_tg[16];\n"
        "    threadgroup int vp_tg[16];",
    ).replace(
        "    if (t == 0u) {\n        out_count[0] = int(emitted);\n    }",
        "    if (t == 0u) {\n"
        "        const uint nt = max_n + 1u;\n"
        "        vt_tg[0] = int(anchor_tok);\n"
        "        vp_tg[0] = -1;\n"
        "        for (uint m = 0u; m < max_n; ++m) {\n"
        "            if (m < emitted) {\n"
        "                vt_tg[m + 1u] = out_toks[m];\n"
        "                vp_tg[m + 1u] = out_pars[m] + 1;\n"
        "            } else {\n"
        "                vt_tg[m + 1u] = int(anchor_tok);\n"
        "                vp_tg[m + 1u] = 0;\n"
        "            }\n"
        "        }\n"
        "        out_count[0] = int(emitted);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint nt_f = max_n + 1u;\n"
        "    if (t < nt_f) {\n"
        "        v_toks[t] = vt_tg[t];\n"
        "        v_pars[t] = vp_tg[t];\n"
        "    }\n"
        "    for (uint idx = t; idx < nt_f * nt_f; idx += TG) {\n"
        "        int r = int(idx / nt_f);\n"
        "        int c = int(idx % nt_f);\n"
        "        int cur = r;\n"
        "        bool hit = false;\n"
        "        for (uint hop = 0u; hop < nt_f && cur >= 0; ++hop) {\n"
        "            if (cur == c) { hit = true; break; }\n"
        "            cur = vp_tg[cur];\n"
        "        }\n"
        "        v_anc[idx] = hit;\n"
        "    }",
    )
)


@lru_cache(maxsize=1)
def _tree_walk_cb_gpu_kernel():
    return mx.fast.metal_kernel(
        name="dflash2_best_first_tree_walk_cb_gpu",
        input_names=["unary", "hp", "cands", "pred_w", "succ_w", "anchor", "par"],
        output_names=[
            "out_toks",
            "out_pars",
            "out_probs",
            "out_count",
            "v_toks",
            "v_pars",
            "v_anc",
        ],
        source=_TREE_WALK_CB_GPU_SRC,
    )


@lru_cache(maxsize=1)
def _tree_walk_cb_kernel():
    return mx.fast.metal_kernel(
        name="dflash2_best_first_tree_walk_cb",
        input_names=["unary", "hp", "cands", "pred_w", "succ_w", "anchor", "par"],
        output_names=["out_toks", "out_pars", "out_probs", "out_count"],
        source=_TREE_WALK_CB_SRC,
    )


@lru_cache(maxsize=1)
def _tree_walk_kernel():
    return mx.fast.metal_kernel(
        name="dflash2_best_first_tree_walk",
        input_names=["unary", "hp", "succ", "pred0", "preds", "cands", "anchor", "par"],
        output_names=["out_toks", "out_pars", "out_probs", "out_count"],
        source=_TREE_WALK_SRC,
    )


def tree_dflash2_enabled(target_model, drafter) -> bool:
    if os.environ.get("GMLX_DFLASH2_TREE", "1") == "0":
        return False
    if not getattr(target_model, "supports_tree_verify", False):
        return False
    if not hasattr(drafter, "candidate_selector"):
        return False
    if int(getattr(drafter.config, "block_size", 0)) < 4:
        return False
    return True


def _tree_walk_numpy(
    unary: mx.array,
    hp: mx.array,
    succ: mx.array,
    pred0: mx.array,
    preds: mx.array,
    cands: mx.array,
    max_nodes: int,
    root_branch: int,
    deep_branch: int,
    min_prob: float,
    inv_t: float,
    softcap: float,
) -> Tuple[List[int], List[int], List[float]]:
    u_np = np.array(unary.astype(mx.float32))
    hp_np = np.array(hp.astype(mx.float32))
    su_np = np.array(succ.astype(mx.float32))
    p0_np = np.array(pred0.astype(mx.float32))[0]
    pr_np = np.array(preds.astype(mx.float32))
    c_np = np.array(cands)
    L, K = c_np.shape
    max_n = min(int(max_nodes), L)
    frontier: list[tuple[float, int, int, int, int, int]] = []
    toks: List[int] = []
    pars: List[int] = []
    probs_out: List[float] = []

    def expand(exp_idx: int, exp_slot: int, exp_col: int, exp_cp: float, bcap: int) -> None:
        pvec = p0_np if exp_idx < 0 else pr_np[exp_slot - 1, exp_col]
        ah = pvec * hp_np[exp_slot]
        scores = u_np[exp_slot] + su_np[exp_slot] @ ah
        if softcap > 0.0:
            scores = softcap * np.tanh(scores / softcap)
        scores = np.where(np.isfinite(scores), scores, -np.inf)
        m = float(np.max(scores))
        if not math.isfinite(m):
            return
        ex = np.exp((scores - m) * inv_t)
        den = float(np.sum(ex))
        if den <= 0.0:
            return
        pr = ex / den
        order = np.argsort(-pr)[: min(bcap, K)]
        for rk, col in enumerate(order):
            cp = exp_cp * float(pr[col])
            if cp < min_prob and not (len(toks) == 0 and len(frontier) == 0 and rk == 0):
                break
            frontier.append((cp, -exp_slot, int(c_np[exp_slot, col]), exp_idx, exp_slot + 1, int(col)))

    expand(-1, 0, -1, 1.0, root_branch)
    while len(toks) < max_n and frontier:
        frontier.sort(key=lambda x: (x[0], x[1]), reverse=True)
        cp, neg_dep, tok, par, next_slot, col = frontier.pop(0)
        idx = len(toks)
        toks.append(tok)
        pars.append(par)
        probs_out.append(cp)
        if len(toks) < max_n and next_slot < L:
            expand(idx, next_slot, col, cp, deep_branch)
    return toks, pars, probs_out


def build_best_first_tree(
    selector,
    hidden: mx.array,
    logits: mx.array,
    anchor: mx.array,
    skip: Optional[tuple] = None,
    *,
    max_nodes: int = 15,
    root_branch: int = 8,
    deep_branch: int = 4,
    min_prob: float = 0.01,
    inv_t: float = 1.0,
) -> Tuple[List[int], List[int], List[float]]:
    """Build a best-first candidate tree of up to ``max_nodes`` drafted nodes.

    Returns ``(tokens, parents, cum_probs)`` where ``parents[m] == -1`` marks a
    child of the anchor token and ``0 <= parents[m] < m`` marks a child of an
    earlier drafted node.
    """
    k = int(selector.top_k)
    L = int(logits.shape[0])
    if logits.shape[-1] >= topk.HIER_MIN_V:
        cols = topk.topk_ids(logits, k)
    else:
        cols = mx.argpartition(logits, -k, axis=-1)[..., -k:]
    unary = mx.take_along_axis(logits, cols, axis=-1)
    cands = cols
    if skip is not None:
        lo, hi = skip
        cands = cols + (cols >= lo).astype(cols.dtype) * (hi - lo)
    cands = cands.astype(mx.int32)
    hp = selector.hidden_projection(hidden).astype(unary.dtype)
    rank = int(hp.shape[-1])
    anc_1 = anchor.reshape(1).astype(mx.int32)
    max_n = max(1, min(int(max_nodes), L, 15))
    softcap = float(getattr(selector, "score_cap", 0.0) or 0.0)

    pred_cb = selector.predecessor_codebook
    succ_cb = selector.successor_codebook
    direct_cb = (
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and 2 <= k <= 32
        and rank <= 256
        and unary.dtype in (mx.bfloat16, mx.float16)
        and type(pred_cb) is nn.Embedding
        and type(succ_cb) is nn.Embedding
        and pred_cb.weight.dtype == succ_cb.weight.dtype
        and pred_cb.weight.dtype in (mx.bfloat16, mx.float16)
        and pred_cb.weight.shape == succ_cb.weight.shape
        and pred_cb.weight.shape[0] <= (1 << 24)
        and pred_cb.weight.shape[1] == rank
    )
    if direct_cb:
        tg = 256
        vocab = int(pred_cb.weight.shape[0])
        par = mx.array(
            [
                float(max_n),
                float(root_branch),
                float(deep_branch),
                float(min_prob),
                float(inv_t),
                softcap,
                float(vocab),
            ],
            dtype=mx.float32,
        )
        kern = _tree_walk_cb_kernel()
        o_toks, o_pars, o_probs, o_cnt = kern(
            inputs=[
                mx.contiguous(unary),
                mx.contiguous(hp),
                mx.contiguous(cands),
                mx.contiguous(pred_cb.weight),
                mx.contiguous(succ_cb.weight),
                anc_1,
                par,
            ],
            template=[
                ("T", unary.dtype),
                ("C", pred_cb.weight.dtype),
                ("L", L),
                ("K", k),
                ("R", rank),
                ("TG", tg),
            ],
            grid=(tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(max_n,), (max_n,), (max_n,), (1,)],
            output_dtypes=[mx.int32, mx.int32, mx.float32, mx.int32],
        )
        mx.eval(o_toks, o_pars, o_probs, o_cnt)
        n = int(o_cnt[0].item())
        return o_toks.tolist()[:n], o_pars.tolist()[:n], o_probs.tolist()[:n]

    succ = succ_cb(cands).astype(unary.dtype)
    pred0 = pred_cb(anc_1).astype(unary.dtype)
    preds = (
        pred_cb(cands[:-1]).astype(unary.dtype)
        if L > 1
        else pred0.reshape(1, 1, rank)
    )

    use_gpu = (
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and 2 <= k <= 32
        and rank <= 256
        and unary.dtype in (mx.bfloat16, mx.float16)
    )
    if use_gpu:
        tg = 256
        par = mx.array(
            [float(max_n), float(root_branch), float(deep_branch), float(min_prob), float(inv_t), softcap],
            dtype=mx.float32,
        )
        kern = _tree_walk_kernel()
        o_toks, o_pars, o_probs, o_cnt = kern(
            inputs=[
                mx.contiguous(unary),
                mx.contiguous(hp),
                mx.contiguous(succ),
                mx.contiguous(pred0),
                mx.contiguous(preds),
                mx.contiguous(cands),
                anc_1,
                par,
            ],
            template=[("T", unary.dtype), ("L", L), ("K", k), ("R", rank), ("TG", tg)],
            grid=(tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(max_n,), (max_n,), (max_n,), (1,)],
            output_dtypes=[mx.int32, mx.int32, mx.float32, mx.int32],
        )
        mx.eval(o_toks, o_pars, o_probs, o_cnt)
        n = int(o_cnt[0].item())
        return o_toks.tolist()[:n], o_pars.tolist()[:n], o_probs.tolist()[:n]

    return _tree_walk_numpy(
        unary, hp, succ, pred0, preds, cands,
        max_n, root_branch, deep_branch, min_prob, inv_t, softcap,
    )


def optimal_prefix_len(
    cum_probs: List[float],
    *,
    verify_costs: dict[int, float] = DEFAULT_VERIFY_COSTS,
    draft_ms: float = DEFAULT_DRAFT_MS,
    cal: float = 1.0,
) -> int:
    """Choose prefix length ``k in 1..len(cum_probs)`` maximizing expected tok/ms."""
    if not cum_probs:
        return 0
    max_key = max(verify_costs)
    fallback_vc = verify_costs.get(16, verify_costs[max_key])
    vc2 = verify_costs.get(2, verify_costs.get(min(verify_costs), fallback_vc))
    best_k = 1
    best_rate = (1.0 + cal * cum_probs[0]) / (vc2 + draft_ms)
    e_sum = cum_probs[0]
    for k in range(2, len(cum_probs) + 1):
        e_sum += cum_probs[k - 1]
        vc = verify_costs.get(k + 1, fallback_vc)
        rate = (1.0 + cal * e_sum) / (vc + draft_ms)
        if rate > best_rate:
            best_rate = rate
            best_k = k
    return best_k


def walk_verified_tree(
    verify_toks: List[int],
    verify_pars: List[int],
    target_tokens: List[int],
) -> Tuple[List[int], List[int]]:
    """Walk accepted path starting at row 0; returns ``(path_indices, emitted_tokens)``."""
    children: dict[int, list[tuple[int, int]]] = {}
    for idx in range(1, len(verify_toks)):
        children.setdefault(verify_pars[idx], []).append((idx, verify_toks[idx]))
    cur = 0
    path = [0]
    emitted: List[int] = []
    while True:
        want = int(target_tokens[cur])
        emitted.append(want)
        nxt = None
        for c_idx, c_tok in children.get(cur, ()):
            if c_tok == want:
                nxt = c_idx
                break
        if nxt is None:
            break
        path.append(nxt)
        cur = nxt
    return path, emitted


def _ancestor_tokens(
    verify_toks: List[int],
    verify_pars: List[int],
    row: int,
    prefix: List[int],
) -> mx.array:
    chain: List[int] = []
    cur = int(row)
    while cur >= 0:
        chain.append(int(verify_toks[cur]))
        cur = int(verify_pars[cur])
    chain.reverse()
    return mx.array(prefix + chain, dtype=mx.int32)


def tree_dflash2_round(
    target_model,
    drafter,
    prompt_cache,
    anchor: int,
    *,
    sampler: Optional[Callable] = None,
    logits_processors: Optional[list] = None,
    prefix_tokens: Optional[List[int]] = None,
    temperature: float = 0.0,
    max_nodes: int = 15,
    root_branch: int = 8,
    deep_branch: int = 4,
    min_prob: float = 0.01,
    cal: float = 1.0,
    verify_costs: dict[int, float] = DEFAULT_VERIFY_COSTS,
    draft_ms: float = DEFAULT_DRAFT_MS,
    defer_commit: bool = False,
):
    """Run one lossless Tree-DFlash2 draft + verify + commit round.

    When ``defer_commit=False`` (default), commits immediately and returns
    ``(emitted_tokens, next_anchor)``. When ``defer_commit=True``, returns
    ``(emitted_tokens, next_anchor, commit_fn)`` where ``commit_fn(n_keep)``
    commits exactly the first ``n_keep`` yielded tokens so callers can handle
    ``max_tokens``, stop strings, or ``GeneratorExit`` without cache drift.
    """
    if hasattr(drafter, "note_bonus"):
        drafter.note_bonus(int(anchor))
    block_size = int(drafter.config.block_size)
    blk = drafter._block_tokens(anchor, block_size, mx.int32)
    dh = drafter._draft_hidden(blk)[:, 1:]
    d_logits, skip = drafter._draft_logits(dh)
    inv_t = (1.0 / max(temperature, 1e-6)) if temperature > 0.0 else 1.0
    zerosync = (
        os.environ.get("GMLX_DFLASH2_TREE_ZEROSYNC", "1") != "0"
        and bool(getattr(target_model, "supports_gpu_tree_verify", False))
        and not logits_processors
        and hasattr(drafter, "candidate_selector")
    )
    if zerosync:
        sel = drafter.candidate_selector
        k_s = int(sel.top_k)
        L_s = int(d_logits[0].shape[0])
        if d_logits[0].shape[-1] >= topk.HIER_MIN_V:
            cols = topk.topk_ids(d_logits[0], k_s)
        else:
            cols = mx.argpartition(d_logits[0], -k_s, axis=-1)[..., -k_s:]
        unary = mx.take_along_axis(d_logits[0], cols, axis=-1)
        cands = cols
        if skip is not None:
            lo, hi = skip
            cands = cols + (cols >= lo).astype(cols.dtype) * (hi - lo)
        cands = cands.astype(mx.int32)
        hp = sel.hidden_projection(dh[0]).astype(unary.dtype)
        rank = int(hp.shape[-1])
        pred_cb = sel.predecessor_codebook
        succ_cb = sel.successor_codebook
        direct_ok = (
            mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and 2 <= k_s <= 32
            and rank <= 256
            and unary.dtype in (mx.bfloat16, mx.float16)
            and type(pred_cb) is nn.Embedding
            and type(succ_cb) is nn.Embedding
            and pred_cb.weight.dtype == succ_cb.weight.dtype
            and pred_cb.weight.dtype in (mx.bfloat16, mx.float16)
            and pred_cb.weight.shape == succ_cb.weight.shape
            and pred_cb.weight.shape[0] <= (1 << 24)
            and pred_cb.weight.shape[1] == rank
        )
        if direct_ok:
            max_n = max(1, min(int(max_nodes), L_s, 15))
            nt = max_n + 1
            softcap = float(getattr(sel, "score_cap", 0.0) or 0.0)
            par = mx.array(
                [
                    float(max_n),
                    float(root_branch),
                    float(deep_branch),
                    float(min_prob),
                    float(inv_t),
                    softcap,
                    float(pred_cb.weight.shape[0]),
                ],
                dtype=mx.float32,
            )
            _, _, _, o_cnt, v_toks_arr, v_pars_arr, v_anc_arr = (
                _tree_walk_cb_gpu_kernel()(
                    inputs=[
                        mx.contiguous(unary),
                        mx.contiguous(hp),
                        mx.contiguous(cands),
                        mx.contiguous(pred_cb.weight),
                        mx.contiguous(succ_cb.weight),
                        blk[0, 0].reshape(1).astype(mx.int32),
                        par,
                    ],
                    template=[
                        ("T", unary.dtype),
                        ("C", pred_cb.weight.dtype),
                        ("L", L_s),
                        ("K", k_s),
                        ("R", rank),
                        ("TG", 256),
                    ],
                    grid=(256, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[
                        (max_n,),
                        (max_n,),
                        (max_n,),
                        (1,),
                        (1, nt),
                        (nt,),
                        (1, 1, nt, nt),
                    ],
                    output_dtypes=[
                        mx.int32,
                        mx.int32,
                        mx.float32,
                        mx.int32,
                        mx.int32,
                        mx.int32,
                        mx.bool_,
                    ],
                )
            )
            vh, sink = target_model.speculative_verify_tree(
                v_toks_arr, v_pars_arr, prompt_cache, tree_anc_mask=v_anc_arr
            )
            if temperature <= 0.0 or sampler is None:
                t_ids = target_model.speculative_argmax_from_hidden(vh)[0]
            else:
                t_lg = target_model.speculative_logits_from_hidden(vh)[0].astype(mx.float32)
                raw_ok = bool(getattr(sampler, "accepts_raw_logits", False))
                scores = (
                    t_lg
                    if raw_ok
                    else (t_lg - mx.logsumexp(t_lg, axis=-1, keepdims=True))
                )
                t_ids = sampler(scores).reshape(-1)
            mx.eval(t_ids, v_toks_arr, v_pars_arr, o_cnt)
            n = int(o_cnt[0].item())
            v_toks = v_toks_arr[0].tolist()[: n + 1]
            v_pars = v_pars_arr.tolist()[: n + 1]
            path, emitted = walk_verified_tree(v_toks, v_pars, t_ids.tolist()[: n + 1])

            def _commit_zs(n_keep: int) -> None:
                nk = max(0, min(int(n_keep), len(emitted)))
                if nk <= 0:
                    return
                keep_path = path[:nk]
                target_model.commit_tree_verify(sink, keep_path)
                path_h = mx.take(vh, mx.array(keep_path, dtype=mx.int32), axis=1)
                drafter.append_context(drafter._captures(path_h))
                if hasattr(drafter, "note_bonus"):
                    drafter.note_bonus(emitted[:nk])

            if defer_commit:
                return emitted, int(emitted[-1]), _commit_zs
            _commit_zs(len(emitted))
            return emitted, int(emitted[-1])

    t_toks, t_pars, t_probs = build_best_first_tree(
        drafter.candidate_selector,
        dh[0],
        d_logits[0],
        blk[0, 0],
        skip,
        max_nodes=max_nodes,
        root_branch=root_branch,
        deep_branch=deep_branch,
        min_prob=min_prob,
        inv_t=inv_t,
    )
    k = optimal_prefix_len(t_probs, verify_costs=verify_costs, draft_ms=draft_ms, cal=cal)
    if k <= 0:
        v_toks, v_pars = [int(anchor)], [-1]
    else:
        v_toks = [int(anchor)] + t_toks[:k]
        v_pars = [-1] + [p + 1 for p in t_pars[:k]]

    v_inp = mx.array([v_toks], dtype=mx.int32)
    vh, sink = target_model.speculative_verify_tree(v_inp, v_pars, prompt_cache)
    pref = list(prefix_tokens) if prefix_tokens is not None else []

    if temperature <= 0.0 or sampler is None:
        if logits_processors:
            t_lg = target_model.speculative_logits_from_hidden(vh)[0].astype(mx.float32)
            rows = []
            for r in range(len(v_toks)):
                lr = t_lg[r : r + 1]
                hist = _ancestor_tokens(v_toks, v_pars, r, pref)
                for proc in logits_processors:
                    lr = proc(hist, lr)
                rows.append(mx.argmax(lr, axis=-1).reshape(-1)[0])
            t_ids = mx.stack(rows, axis=0)
        else:
            t_ids = target_model.speculative_argmax_from_hidden(vh)[0]
    else:
        t_lg = target_model.speculative_logits_from_hidden(vh)[0].astype(mx.float32)
        raw_ok = bool(getattr(sampler, "accepts_raw_logits", False))
        if logits_processors:
            rows = []
            for r in range(len(v_toks)):
                lr = t_lg[r : r + 1]
                hist = _ancestor_tokens(v_toks, v_pars, r, pref)
                for proc in logits_processors:
                    lr = proc(hist, lr)
                if not raw_ok:
                    lr = lr - mx.logsumexp(lr, axis=-1, keepdims=True)
                rows.append(sampler(lr).reshape(-1)[0])
            t_ids = mx.stack(rows, axis=0)
        else:
            scores = t_lg if raw_ok else (t_lg - mx.logsumexp(t_lg, axis=-1, keepdims=True))
            t_ids = sampler(scores).reshape(-1)
    mx.eval(t_ids)
    path, emitted = walk_verified_tree(v_toks, v_pars, t_ids.tolist())

    def _commit(n_keep: int) -> None:
        nk = max(0, min(int(n_keep), len(emitted)))
        if nk <= 0:
            return
        keep_path = path[:nk]
        target_model.commit_tree_verify(sink, keep_path)
        path_h = mx.take(vh, mx.array(keep_path, dtype=mx.int32), axis=1)
        drafter.append_context(drafter._captures(path_h))
        if hasattr(drafter, "note_bonus"):
            drafter.note_bonus(emitted[:nk])

    if defer_commit:
        return emitted, int(emitted[-1]), _commit
    _commit(len(emitted))
    return emitted, int(emitted[-1])
