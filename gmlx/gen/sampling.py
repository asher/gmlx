"""Positioned batch sampler with top-k, top-p, and min-p filtering.

Kept outside ``gmlx.serve`` so in-process generation callers (such as RL
rollouts) can use per-row seeded sampling without importing FastAPI or the
server patch layer.
"""

from __future__ import annotations

from typing import Any

from gmlx.spec.topk import HIER_MIN_V, topk_ids

_TOPP_ONLY_CAP = 1024   # top_p-only nucleus is bounded to this many candidates
_MIN_KEEP = 1           # always keep the argmax so a row can never go all -inf
_HIER_MIN_V = HIER_MIN_V
_topk_ids = topk_ids


_TOPK_FILTER_SRC = r"""
    const int b = (int)threadgroup_position_in_grid.y;
    const int tid = (int)thread_position_in_threadgroup.x;
    const int lane = (int)thread_index_in_simdgroup;
    const int sg = (int)simdgroup_index_in_threadgroup;
    const device InT* lrow = logits + (size_t)b * V;
    const device InT* rmax = row_max + (size_t)b * NROWS;

    threadgroup float sg_val[8];
    threadgroup int sg_idx[8];
    threadgroup int top_rows[K];
    threadgroup float rm_sh[2048];
    for (int i = tid; i < NROWS; i += 256) rm_sh[i] = (float)rmax[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int r = 0; r < K; ++r) {
        float best_v = -INFINITY;
        int best_i = -1;
        for (int i = tid; i < NROWS; i += 256) {
            float v = rm_sh[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = simd_shuffle_down(best_v, (ushort)off);
            int oi = simd_shuffle_down(best_i, (ushort)off);
            if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                best_v = ov; best_i = oi;
            }
        }
        if (lane == 0) { sg_val[sg] = best_v; sg_idx[sg] = best_i; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float bv = -INFINITY; int bi = -1;
            for (int s = 0; s < 8; ++s) {
                if (sg_val[s] > bv || (sg_val[s] == bv && sg_idx[s] >= 0 && (bi < 0 || sg_idx[s] < bi))) {
                    bv = sg_val[s]; bi = sg_idx[s];
                }
            }
            top_rows[r] = bi;
            if (bi >= 0) rm_sh[bi] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_cand = K * 128;
    threadgroup float c_val[K * 128];
    for (int idx = tid; idx < n_cand; idx += 256) {
        int r = idx >> 7;
        int off = idx & 127;
        int tr = top_rows[r];
        int vid = tr * 128 + off;
        c_val[idx] = (tr >= 0 && vid < V) ? (float)lrow[vid] : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float top_v[K];
    threadgroup int top_id[K];
    for (int r = 0; r < K; ++r) {
        float best_v = -INFINITY;
        int best_i = -1;
        for (int idx = tid; idx < n_cand; idx += 256) {
            float v = c_val[idx];
            if (v > best_v) { best_v = v; best_i = idx; }
        }
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = simd_shuffle_down(best_v, (ushort)off);
            int oi = simd_shuffle_down(best_i, (ushort)off);
            if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                best_v = ov; best_i = oi;
            }
        }
        if (lane == 0) { sg_val[sg] = best_v; sg_idx[sg] = best_i; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float bv = -INFINITY; int bi = -1;
            for (int s = 0; s < 8; ++s) {
                if (sg_val[s] > bv || (sg_val[s] == bv && sg_idx[s] >= 0 && (bi < 0 || sg_idx[s] < bi))) {
                    bv = sg_val[s]; bi = sg_idx[s];
                }
            }
            if (bi >= 0) {
                top_v[r] = bv;
                top_id[r] = top_rows[bi >> 7] * 128 + (bi & 127);
                c_val[bi] = -INFINITY;
            } else {
                top_v[r] = -INFINITY;
                top_id[r] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        const float inv_t = par[0];
        const float top_p = par[1];
        const float min_p = par[2];
        const float vmax = (top_v[0] > -INFINITY) ? top_v[0] : 0.0f;
        float sum_e = 0.0f;
        float probs[K];
        for (int i = 0; i < K; ++i) {
            float e = (top_v[i] > -INFINITY) ? metal::fast::exp(top_v[i] - vmax) : 0.0f;
            probs[i] = e;
            sum_e += e;
        }
        const float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (int i = 0; i < K; ++i) probs[i] *= inv_s;
        const float p0 = probs[0];
        float cum = 0.0f;
        for (int i = 0; i < K; ++i) {
            bool keep = (i == 0);
            if (!keep) {
                bool ok_p = (top_p >= 1.0f) || (cum < top_p);
                bool ok_m = (min_p <= 0.0f) || (probs[i] >= p0 * min_p);
                keep = ok_p && ok_m;
            }
            cum += probs[i];
            masked[b * K + i] = keep ? (top_v[i] * inv_t) : -INFINITY;
            ids[b * K + i] = top_id[i];
        }
    }
"""

_TOPK_FILTER_KERN: Any = None
_MINP_SAMPLE_KERN: Any = None

_MINP_SAMPLE_HEADER = r"""
inline float gmlx_gumbel_hash(uint seed, uint idx) {
    uint z = seed ^ (idx * 0x9E3779B9u + 0x7F4A7C15u);
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    z = z ^ (z >> 16);
    float u = (float(z >> 9) + 0.5f) * (1.0f / 8388608.0f);
    return -metal::log(-metal::log(u));
}
"""

_MINP_SAMPLE_SRC = r"""
    const int b = (int)threadgroup_position_in_grid.y;
    const int tid = (int)thread_position_in_threadgroup.x;
    const int lane = (int)thread_index_in_simdgroup;
    const int sg = (int)simdgroup_index_in_threadgroup;
    const device InT* rmax = row_max + (size_t)b * NROWS;

    float lm = -INFINITY;
    for (int i = tid; i < NROWS; i += 256) {
        lm = metal::max(lm, float(rmax[i]));
    }
    lm = metal::simd_max(lm);
    threadgroup float sg_val[8];
    threadgroup int sg_idx[8];
    if (lane == 0) sg_val[sg] = lm;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vmax = sg_val[0];
    if (tid == 0) {
        for (int i = 1; i < 8; ++i) vmax = metal::max(vmax, sg_val[i]);
        sg_val[0] = vmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vmax = sg_val[0];

    const float inv_t = par[0];
    const float thresh = vmax + par[1];
    const uint seed = (uint)seeds[b];
    const device InT* lrow = logits + (size_t)b * V;
    const int v4 = V / 4;

    float best_s = -INFINITY;
    int best_i = 0;
    if (metal::isfinite(vmax)) {
        for (int q = tid; q < v4; q += 256) {
            metal::vec<InT, 4> x4 = *reinterpret_cast<const device metal::vec<InT, 4>*>(lrow + q * 4);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float xv = float(x4[c]);
                if (xv >= thresh) {
                    int idx = q * 4 + c;
                    float s = (xv - vmax) * inv_t + gmlx_gumbel_hash(seed, (uint)idx);
                    if (s > best_s) {
                        best_s = s;
                        best_i = idx;
                    }
                }
            }
        }
    }

    // Reduce (best_s, best_i) across simdgroup then across 8 simdgroups.
    for (uint off = 16; off > 0; off >>= 1) {
        float os = metal::simd_shuffle_down(best_s, off);
        int oi = metal::simd_shuffle_down(best_i, off);
        if (os > best_s || (os == best_s && oi < best_i)) {
            best_s = os;
            best_i = oi;
        }
    }
    if (lane == 0) {
        sg_val[sg] = best_s;
        sg_idx[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float bs = sg_val[0];
        int bi = sg_idx[0];
        for (int i = 1; i < 8; ++i) {
            float os = sg_val[i];
            int oi = sg_idx[i];
            if (os > bs || (os == bs && oi < bi)) {
                bs = os;
                bi = oi;
            }
        }
        out[b] = bi;
    }
"""


def _minp_sample_kernel() -> Any:
    global _MINP_SAMPLE_KERN
    if _MINP_SAMPLE_KERN is None:
        import mlx.core as mx
        if mx.metal.is_available():
            _MINP_SAMPLE_KERN = mx.fast.metal_kernel(
                name="gmlx_fast_sample_minp",
                input_names=["logits", "row_max", "par", "seeds"],
                output_names=["out"],
                source=_MINP_SAMPLE_SRC,
                header=_MINP_SAMPLE_HEADER,
                ensure_row_contiguous=True,
            )
        else:
            _MINP_SAMPLE_KERN = False
    return _MINP_SAMPLE_KERN or None


def _topk_filter_kernel() -> Any:
    global _TOPK_FILTER_KERN
    if _TOPK_FILTER_KERN is None:
        import mlx.core as mx
        if mx.metal.is_available():
            _TOPK_FILTER_KERN = mx.fast.metal_kernel(
                name="gmlx_fast_sample_topk_filter",
                input_names=["logits", "row_max", "par"],
                output_names=["masked", "ids"],
                source=_TOPK_FILTER_SRC,
            )
        else:
            _TOPK_FILTER_KERN = False
    return _TOPK_FILTER_KERN or None


class PositionedSampler:
    """top_k / min_p aware drop-in for mlx-vlm's _PositionedTargetSampler.

    Consumed purely by duck typing (``sample_target`` for ragged verification,
    ``__call__`` otherwise); exposes the same attributes plus top_k / min_p.

    Conventions match unpatched mlx_lm / mlx-vlm: ``top_p`` and ``min_p`` of 0
    mean disabled (no filter), not keep-only-the-argmax, so ``top_p: 0`` is a
    no-op. When only ``top_p`` is set (``top_k == 0``), the nucleus is bounded
    to ``_TOPP_ONLY_CAP`` (1024) candidates so the sort stays batched; on a very
    flat distribution the tail past rank 1024 is dropped.
    """

    accepts_raw_logits = True

    def __init__(self, *, temperature, top_p=1.0, top_k=0, min_p=0.0, seed=None):
        from gmlx._vendor.mlx_vlm.generate.dispatch import DEFAULT_SEED
        self.temperature = float(temperature)
        self.top_p = float(top_p or 1.0)
        self.top_k = int(top_k or 0)
        self.min_p = float(min_p or 0.0)
        self.seed = DEFAULT_SEED if seed is None else int(seed)
        # Per-request seeds (uid -> seed) and the row->uid context for the
        # draw in flight, published by gmlx.serve.row_sampling. A row with a
        # registered seed draws from its own key stream; every other row
        # keeps the stock derivation byte for byte.
        self._kq_row_seeds: dict = {}
        self._kq_rows = None

    def _row_keys(self, row_ids, positions):
        import mlx.core as mx
        from gmlx._vendor.mlx_vlm.generate.ar import _position_keys, _position_seed
        rows = self._kq_rows
        seeds = self._kq_row_seeds
        if not seeds or rows is None or len(rows) != len(row_ids):
            return _position_keys(self.seed, row_ids, positions)
        return mx.stack([
            mx.random.key(_position_seed(
                seeds.get(u, self.seed), row, pos))
            for u, row, pos in zip(rows, row_ids, positions)])

    @property
    def _has_filter(self):
        return self.top_k > 0 or self.top_p < 1.0 or self.min_p > 0.0

    def _filtered(self, logprobs):
        # logprobs [B, V] -> (masked [B, k] temp-scaled logits, part, order) where
        # part [B, k] holds the k survivors' vocab ids and order sorts them by prob
        # desc (or None when part is already sorted), so a sampled rank maps back
        # to a vocab id via _resolve. Bounds the sort to k instead of the full vocab.
        import mlx.core as mx
        b, v = logprobs.shape
        k = self.top_k if 0 < self.top_k < v else min(_TOPP_ONLY_CAP, v)
        n_rows = (v + 127) // 128
        if (1 <= k <= 32 and v >= _HIER_MIN_V and n_rows <= 2048
                and mx.default_device().type == mx.DeviceType.gpu
                and logprobs.dtype in (mx.bfloat16, mx.float16, mx.float32)):
            kern = _topk_filter_kernel()
            if kern is not None:
                from gmlx.spec.topk import row_max_128
                rm = row_max_128(logprobs)
                par_key = (self.temperature, self.top_p, self.min_p)
                cached = getattr(self, "_filter_par", None)
                if cached is None or cached[0] != par_key:
                    par = mx.array(
                        [1.0 / self.temperature, self.top_p, self.min_p],
                        dtype=mx.float32,
                    )
                    self._filter_par = (par_key, par)
                else:
                    par = cached[1]
                masked, ids = kern(
                    inputs=[logprobs, rm, par],
                    template=[("InT", logprobs.dtype), ("V", v),
                              ("NROWS", n_rows), ("K", k)],
                    grid=(256, b, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(b, k), (b, k)],
                    output_dtypes=[mx.float32, mx.int32],
                )
                return masked, ids, None
        if k <= 64 and v >= _HIER_MIN_V:
            part = _topk_ids(logprobs, k)                        # [B, k] ids
            cand = mx.take_along_axis(logprobs, part, axis=-1).astype(mx.float32)
        else:
            lp = logprobs.astype(mx.float32)
            part = mx.argpartition(-lp, kth=k - 1, axis=-1)[:, :k]  # [B, k] ids
            cand = mx.take_along_axis(lp, part, axis=-1)         # [B, k] raw logits
        probs = mx.softmax(cand, axis=-1)                       # over the survivors
        order = mx.argsort(-probs, axis=-1)                    # [B, k] desc by prob
        sp = mx.take_along_axis(probs, order, axis=-1)
        ranks = mx.arange(k)
        keep = ranks < _MIN_KEEP
        if self.top_p < 1.0:
            keep = keep | ((mx.cumsum(sp, axis=-1) - sp) < self.top_p)  # mass above
        else:
            keep = keep | mx.ones_like(ranks).astype(mx.bool_)
        if self.min_p > 0.0:
            keep = keep & ((sp >= sp[:, :1] * self.min_p) | (ranks < _MIN_KEEP))
        kept = mx.take_along_axis(cand, order, axis=-1)
        masked = mx.where(keep, kept * (1.0 / self.temperature),
                          mx.array(-float("inf"), dtype=mx.float32))
        return masked, part, order

    @staticmethod
    def _resolve(part, order, pos):
        import mlx.core as mx
        if order is None:
            return mx.take_along_axis(part, pos[:, None], axis=-1)[:, 0]
        chosen = mx.take_along_axis(order, pos[:, None], axis=-1)   # rank -> sorted
        return mx.take_along_axis(part, chosen, axis=-1)[:, 0]      # -> vocab id

    def __call__(self, logprobs, *, return_logprobs: bool = False) -> Any:
        # logprobs is [B, V] on the main path but [B, 1, V] from a drafter's
        # draft_block; flatten the leading dims for the 2-D filter, then restore
        # them so the returned ids keep the caller's shape (matches top_p_sampling).
        import mlx.core as mx
        lead = logprobs.shape[:-1]
        if 0 in lead:
            zeros = mx.zeros(lead, dtype=mx.int32)
            if return_logprobs:
                return zeros, mx.zeros(lead, dtype=mx.float32)
            return zeros
        if not self._has_filter:
            # f32: float16 logprobs would otherwise reach categorical unwidened
            scaled = logprobs.astype(mx.float32) * (1.0 / self.temperature)
            toks = mx.random.categorical(scaled, axis=-1)
            if not return_logprobs:
                return toks
            chosen = mx.take_along_axis(scaled, toks[..., None], axis=-1)[..., 0]
            return toks, chosen - mx.logsumexp(scaled, axis=-1)
        lp2 = logprobs.reshape(-1, logprobs.shape[-1])
        b, v = lp2.shape
        n_rows = (v + 127) // 128
        if (
            not return_logprobs
            and self.top_p >= 1.0
            and self.top_k == 0
            and 0.0 < self.min_p <= 1.0
            and 1e-37 <= self.temperature < float("inf")
            and b > 0
            and v >= _HIER_MIN_V
            and v % 4 == 0
            and n_rows <= 2048
            and mx.default_device().type == mx.DeviceType.gpu
            and lp2.dtype in (mx.bfloat16, mx.float16, mx.float32)
        ):
            kern = _minp_sample_kernel()
            if kern is not None:
                import math
                from gmlx.spec.topk import row_max_128

                rm = row_max_128(lp2)
                par_key = (self.temperature, self.min_p)
                cached = getattr(self, "_minp_par", None)
                if cached is None or cached[0] != par_key:
                    par = mx.array(
                        [1.0 / self.temperature, math.log(self.min_p)],
                        dtype=mx.float32,
                    )
                    self._minp_par = (par_key, par)
                else:
                    par = cached[1]
                seeds = mx.random.randint(0, 0x7FFFFFFF, (b,), dtype=mx.int32)
                tok = kern(
                    inputs=[lp2, rm, par, seeds],
                    template=[("InT", lp2.dtype), ("V", v), ("NROWS", n_rows)],
                    grid=(256, b, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(b,)],
                    output_dtypes=[mx.int32],
                )[0]
                return tok.reshape(lead)
        masked, part, order = self._filtered(lp2)
        pos = mx.random.categorical(masked, axis=-1)
        tok = self._resolve(part, order, pos)
        if not return_logprobs:
            return tok.reshape(lead)
        chosen = mx.take_along_axis(masked, pos[:, None], axis=-1)[:, 0]
        lps = (chosen - mx.logsumexp(masked, axis=-1)).reshape(lead)
        return tok.reshape(lead), lps

    def sample_target(
        self,
        logprobs,
        *,
        row_ids,
        positions,
        return_logprobs: bool = False,
    ) -> Any:
        import mlx.core as mx
        if logprobs.shape[0] != len(row_ids) or len(row_ids) != len(positions):
            raise ValueError("row_ids and positions must match logprobs batch size.")
        keys = self._row_keys(row_ids, positions)                   # [B, 2]

        def _cat(row, key):
            return mx.random.categorical(row, key=key)

        if not self._has_filter:
            scaled = logprobs.astype(mx.float32) * (1.0 / self.temperature)
            toks = mx.vmap(_cat, in_axes=(0, 0))(scaled, keys)
            if not return_logprobs:
                return toks
            chosen = mx.take_along_axis(scaled, toks[:, None], axis=-1)[:, 0]
            lps = chosen - mx.logsumexp(scaled, axis=-1)
            return toks, lps
        # only this tiny categorical-over-k is per-row keyed; the filter is batched.
        masked, part, order = self._filtered(logprobs)
        pos = mx.vmap(_cat, in_axes=(0, 0))(masked, keys)
        toks = self._resolve(part, order, pos)
        if not return_logprobs:
            return toks
        chosen = mx.take_along_axis(masked, pos[:, None], axis=-1)[:, 0]
        lps = chosen - mx.logsumexp(masked, axis=-1)
        return toks, lps


class RecordingPositionedSampler(PositionedSampler):
    """Unfiltered positioned sampler that records each draw's exact
    temperature-scaled log-probability keyed by ``(uid, position)``.

    Only ``sample_target`` records (when rows carry seeds and ``_kq_rows`` is
    published); inherited ``__call__`` does not record."""

    def __init__(self, *, temperature, top_p=1.0, top_k=0, min_p=0.0, seed=None):
        super().__init__(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            seed=seed,
        )
        if self._has_filter:
            raise ValueError(
                "RecordingPositionedSampler disallows top_p, top_k, and min_p truncation"
            )
        self.recorded_logprobs: dict[tuple[int, int], Any] = {}

    def sample_target(
        self,
        logprobs,
        *,
        row_ids,
        positions,
        return_logprobs: bool = False,
    ) -> Any:
        import mlx.core as mx

        if self._has_filter:
            raise ValueError(
                "RecordingPositionedSampler disallows top_p, top_k, and min_p truncation"
            )
        if logprobs.shape[0] != len(row_ids) or len(row_ids) != len(positions):
            raise ValueError("row_ids and positions must match logprobs batch size.")
        keys = self._row_keys(row_ids, positions)

        def _cat(row, key):
            return mx.random.categorical(row, key=key)

        scaled = logprobs.astype(mx.float32) * (1.0 / self.temperature)
        tokens = mx.vmap(_cat, in_axes=(0, 0))(scaled, keys)
        rows = self._kq_rows
        if rows is not None and len(rows) == len(positions):
            chosen = mx.take_along_axis(scaled, tokens[:, None], axis=-1)[:, 0]
            draw_lp = chosen - mx.logsumexp(scaled, axis=-1)
            mx.async_eval(draw_lp)
            for i, (u, pos) in enumerate(zip(rows, positions)):
                self.recorded_logprobs[(int(u), int(pos))] = draw_lp[i]
            return (tokens, draw_lp) if return_logprobs else tokens
        if return_logprobs:
            chosen = mx.take_along_axis(scaled, tokens[:, None], axis=-1)[:, 0]
            draw_lp = chosen - mx.logsumexp(scaled, axis=-1)
            return tokens, draw_lp
        return tokens
