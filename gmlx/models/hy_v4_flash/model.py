# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Model for Hy4-flash (GGUF arch ``hy_v4_flash``).

The runtime follows the llama.cpp reference (``src/models/hy-v4-flash.cpp``).
It keeps HY4-preview's gated absorbed MLA, per-head sinks and independent
hyper-connections (``gmlx.models.hy_v4``) and changes the rest:

  1. A hybrid stack over one MLA latent geometry. Sparse layers attend the
     whole context through a pooled lightning indexer; sliding-window
     layers attend the last ``sliding_window`` tokens. The two kinds have
     their own head count and rope base.
  2. A pooled indexer on the sparse layers. Keys are pooled ``index_kpool``
     to one, a query scores only the pools that end before its own group,
     keeps the top ``index_topk / index_kpool - 1`` of them and always
     attends its own group. Up to ``index_topk`` cached keys the selection
     is every key and attention is dense.
  3. Sandwich norms: an RMSNorm after the attention output projection and
     after the FFN.
  4. Routed experts that run at ``moe_latent_size`` between a down and an
     up projection. The router and the shared expert read the full width.
  5. Engram: an n-gram hash table lookup written into the residual streams
     of a few layers, gated by how well it matches them (deepseek_v41's
     mechanism with normed rows, a projection bias, a normed value and a
     per-stream offset).

The MTP block past the trunk is dropped here; the drafter loads it.
"""

import functools
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from gmlx._vendor.mlx_lm.models.base import BaseModelArgs
from gmlx._vendor.mlx_lm.models.mla import MultiLinear
from gmlx._vendor.mlx_lm.models.rope_utils import initialize_rope
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU

import gmlx.gen.prefill_decay as _prefill_decay
from gmlx.cache.kv_append import depends_keys, root_values
from gmlx.cache.kv_cache import (
    MTP_UNDO_WIDTH,
    ArraysCache,
    BatchKVCache,
    BatchRotatingKVCache,
    CacheList,
    RotatingKVCache,
)
from gmlx.cache.window_sdpa import _HD_OK, _MIN_ROWS, _kq_window_kernel
from gmlx.envflags import env_bool
from gmlx.models.deepseek_v4.cache import (
    DS4BatchPoolingCache,
    DS4PoolingCache,
)
from gmlx.models.deepseek_v4.hyper_connection import HyperHead
from gmlx.models.deepseek_v4.model import (
    LimitedSwiGLU,
    _expert_select,
)
from gmlx.models.deepseek_v4.model import (
    ensure_registered as _ds4_ensure_registered,
)
from gmlx.models.deepseek_v41.model import EngramTable
from gmlx.models.hy_v4_flash import positions as rope_positions
from gmlx.models.hy_v4_flash import engram_kernels
from gmlx.models.hy_v4_flash import norm_kernels
from gmlx.models.hy_v4_flash import records as _records
from gmlx.models.hy_v4_flash import row_kernels
from gmlx.models.hy_v4.model import (
    _STREAM_MIN_KEYS,
    _STREAM_Q,
    HyV4KVCache,
    HyV4MLP,
    IndependentHyperConnection,
    _tiled_absorbed_attention,
)

# The reference builds every engram norm with eps unset, which resolves to
# the fp32 machine epsilon, not the model's rms_norm_eps.
ENGRAM_EPS = 1.1920929e-07

# Queries per sparse decode call that take the per-query key gather: a
# decode step, or an MTP verify block.
_GATHER_MAX_L = 8
# Queries per call kq's decode-width pool score takes, its limit: a decode
# step or a speculative verify block. Longer calls take its chunk score,
# which pads the queries to 64.
_IDX_KQ_MAX_L = 8
# The pool keys are stored in fp16 whatever the model's 16-bit type: the
# kernel route emits its scores in the key type, and fp16 keeps 11 bits of
# a score where bf16 keeps 8.
_POOL_DTYPE = mx.float16
# Queries per gather in a sparse prefill: 256 queries hold 0.6 GB of
# gathered keys at a time.
_GATHER_TILE = 256

# Slot for the speculative round loop (gmlx.spec.verify_submit): called as
# hook(layer index, array) ahead of each layer of a verify forward and
# returns the array, which it may pass through a kq commit mark or submit.
_VERIFY_LAYER_HOOK = None
# The verify goes in one submission only where the drafter asks for it
# (DFly2), at the drafter's marks: the round loop's other drafters keep
# the stock caps.
_VERIFY_ON_REQUEST = True


def ensure_registered() -> None:
    """Register the deepseek_v4 companions this module borrows from."""
    _ds4_ensure_registered()


@functools.cache
def _kq_tail_kernel(name: str):
    """kq's sparse attention kernel ``name`` when the mlx_kquant build
    takes a score-only tail on its rows (the rope half beside the latent),
    else None."""
    try:
        import mlx_kquant as kq
    except ImportError:
        return None
    fn = getattr(kq, name, None)
    if fn is None or "score_tail" not in (fn.__doc__ or ""):
        return None
    return fn


@functools.cache
def _kq_router_ready() -> bool:
    """Whether the mlx_kquant build's moe_router_topk has its sigmoid arm."""
    try:
        import mlx_kquant as kq
    except ImportError:
        return False
    fn = getattr(kq, "moe_router_topk", None)
    return fn is not None and "sigmoid" in (fn.__doc__ or "")


def _kq_router_kernel():
    """kq.moe_router_topk when the mlx_kquant build has its sigmoid arm,
    else None. Read from the module at each call, so a wrapper installed
    after the first call still sees every pick."""
    if not _kq_router_ready():
        return None
    import mlx_kquant as kq

    return kq.moe_router_topk


@functools.cache
def _kq_indexer_kernels():
    """kq's decode-width pool score and its radix select when the
    mlx_kquant build takes 16 indexer heads and a 511-wide select, else
    None."""
    try:
        import mlx_kquant as kq
    except ImportError:
        return None
    score = getattr(kq, "dsa_indexer_score_decode", None)
    select = getattr(kq, "dsa_topk_indices", None)
    if (score is None or select is None
            or "16, 32, 64" not in (score.__doc__ or "")
            or "511" not in (select.__doc__ or "")):
        return None
    return score, select


@functools.cache
def _kq_indexer_chunk_kernel():
    """kq's pool score for a prefill chunk when the mlx_kquant build
    takes pooled keys (a ratio in its causal rule), else None."""
    try:
        import mlx_kquant as kq
    except ImportError:
        return None
    score = getattr(kq, "dsa_indexer_scores", None)
    if score is None or "causal_ratio" not in (score.__doc__ or ""):
        return None
    return score


@functools.cache
def _row_offsets(r: int) -> mx.array:
    """``arange(r)`` as int32, evaluated once: a constant of every decode
    step's row list."""
    out = mx.arange(r, dtype=mx.int32)
    mx.eval(out)
    return out


def _positions(offset: int, L: int, start: int, n: int, window: int,
               r: int, picks: bool):
    """``(win_mask, own)`` of a call of ``L`` > 1 rows on the sparse decode
    kernel from ``offset``: the mask [L, n] of the ``n`` cache rows from
    position ``start`` each row reads, and with ``picks`` the pool group
    of each row's own position [1, L, 1] (int32), built on the host. They
    depend on the call's offset, the rows it reads (``start``, ``n``) and
    the layer's window, pool size and picks alone, so the layers of a kind
    that read the same rows in a verify block share one pair
    (``_step_positions``)."""
    q_pos = offset + np.arange(L, dtype=np.int64)
    key_pos = start + np.arange(n, dtype=np.int64)
    mask = key_pos[None, :] <= q_pos[:, None]
    if window:
        mask &= key_pos[None, :] >= (q_pos - window + 1)[:, None]
    elif picks:
        mask &= key_pos[None, :] >= (q_pos // r * r)[:, None]
    own = None
    if picks:
        own = mx.array((q_pos // r).astype(np.int32).reshape(1, L, 1))
    return mx.array(mask), own


# Held only up to a layer's held_rows: past them a layer with no window
# and no picks masks every cache row, and 16 such pairs would pin
# [L, cache] masks, about 128 MB at 1M context.
_step_positions = functools.lru_cache(maxsize=16)(_positions)


# Pools a decode batch's pool buffer grows by (``DS4BatchPoolingCache``
# grow_step): a copy of the buffer each 64 pools of the longest row, about
# each 256 steps, and at most 63 hidden columns more to score.
_POOL_GROW = 64


@functools.lru_cache(maxsize=8)
def _batch_window_mask(lo: int, n: int, starts: tuple, ends: tuple) -> mx.array:
    """A decode batch's window mask [B, 1, n] over the cache columns from
    ``lo``: row b reads columns ``starts[b]`` to ``ends[b]``. Built on the
    host from the rows' ints; the layers of a step that read the same
    columns share it."""
    cols = lo + np.arange(n, dtype=np.int64)
    mask = ((cols[None] >= np.array(starts)[:, None])
            & (cols[None] <= np.array(ends)[:, None]))
    return mx.array(mask[:, None])


@functools.lru_cache(maxsize=8)
def _batch_ring_mask(size: int, window: int, written: int, idx: int,
                     rolled: bool, positions: tuple) -> mx.array:
    """``BatchRotatingKVCache.make_mask(1, window)[:, 0]`` of a decode
    step, [B, 1, n], built on the host from the ring's counters and the
    rows' positions before the append (``written`` its ``_offset``,
    ``idx`` its ``_idx``). Row b holds its last ``positions[b] + 1``
    tokens with this one; in time order the newest is the last column.
    A ring full or filled by this step takes ``size`` columns, rolled so
    the newest lands at its slot; one still filling takes ``written + 1``."""
    p = np.array(positions, dtype=np.int64)[:, None]
    if rolled:
        t = np.arange(size, dtype=np.int64)[None]
        mask = (t >= size - window) & (t >= size - 1 - p)
        mask = np.roll(mask, (idx if idx < size else 0) + 1, axis=-1)
    else:
        t = np.arange(written + 1, dtype=np.int64)[None]
        mask = (t >= written - window + 1) & (t >= written - p)
    return mx.array(mask[:, None])


@functools.lru_cache(maxsize=8)
def _pool_slots(first: tuple, r: int, n: int) -> mx.array:
    """The slots [B, n] (int32) of a decode batch's ``n`` new pooled keys
    a row: row b's first at ``first[b]``, then one each ``r``. Built on
    the host; the indexed layers of a step share it."""
    at = np.array(first, dtype=np.int32)[:, None] + r * np.arange(n, dtype=np.int32)
    return mx.array(at)


@functools.lru_cache(maxsize=8)
def _seen_mask(seen: tuple, n: int) -> mx.array:
    """[B, n]: the first ``seen[b]`` of ``n`` pools, those row b's query
    sees. Built on the host; the indexed layers of a step share it."""
    return mx.array(np.arange(n)[None] < np.array(seen)[:, None])


@functools.lru_cache(maxsize=8)
def _batch_groups(positions: tuple, binds: tuple, pads: tuple, r: int):
    """``(own, base)`` of a decode batch's picked rows: each row's pool
    group (int32 [B, 1, 1]), -1 for a row whose selection does not bind,
    and its first column (int32 [B]). Built on the host; the indexed
    layers of a step share them."""
    own = [p // r if b else -1 for p, b in zip(positions, binds)]
    return (mx.array(own, dtype=mx.int32).reshape(-1, 1, 1),
            mx.array(pads, dtype=mx.int32))


def _ring_mask(kv_cache, window: int, positions: tuple) -> mx.array:
    """The window mask of a rolling decode batch cache before the step's
    append: on the host where the ring decodes in place, else its own."""
    c = kv_cache
    rolled = c.rotated or c._idx >= c.max_size
    # In place: a ring full to its size, or one filling column by column.
    standard = (c.keys is not None and c._lengths is None
                and (c.keys.shape[2] == c.max_size if rolled
                     else c._offset == c._idx < c.max_size))
    if not standard:
        return c.make_mask(1, window_size=window, return_array=True)[:, 0]
    return _batch_ring_mask(c.max_size, window or c.max_size, c._offset,
                            c._idx, rolled, positions)


def _zero_values(B: int, L: int, dtype) -> mx.array:
    """What the value slot of a cache that stores keys alone takes: rows of
    zero width. ``root_values`` drops the write after each update."""
    return mx.zeros((B, 1, L, 0), dtype=dtype)


def _keep_writes(kv_cache, pool_cache) -> None:
    """Below the selection width no step reads the indexer's pool writes, so
    hang them on the keys the next step reads, before they chain to the
    step-block eval. A step that scored the pool hangs nothing: holding its
    buffers a step longer would make the next pool write copy the whole pool."""
    deps = []
    stored = getattr(pool_cache, "stored_arrays", None)
    if stored is None:
        # A decode batch's pools.
        stored = (pool_cache.pooled, pool_cache.buf_kv, pool_cache.buf_gate)
    for v in stored:
        if isinstance(v, (tuple, list)):
            deps.extend(v)
        elif v is not None:
            deps.append(v)
    if deps:
        depends_keys(kv_cache, deps)


@functools.cache
def _no_rows(B: int, L: int) -> mx.array:
    """An index list that names no row, for a decode step with no picked
    pools. Evaluated once."""
    out = mx.full((B, L, 1), -1, dtype=mx.int32)
    mx.eval(out)
    return out


def _head_keys(embed_q, latent: mx.array) -> mx.array:
    """Per-head keys ``latent @ W[h]`` [B, H, S, qk_nope_head_dim] of a
    head-shared ``latent`` [B, 1, S, kv_lora_rank]. A K-quant stack is
    dequantized for the call and multiplied by MLX's matmul, which runs
    on the tensor-op units where kq's untransposed gather does not.
    ``GMLX_HY4_KEYS_DENSE=0`` restores the gather."""
    if (getattr(embed_q, "mode", None) == "kquant"
            and latent.dtype == mx.bfloat16
            and env_bool("GMLX_HY4_KEYS_DENSE", True)):
        import mlx_kquant as kq
        w = kq.dequantize(embed_q["weight"], embed_q["scales"],
                          embed_q.kquant_type, latent.dtype)
        return latent @ w[None]
    return embed_q(latent, transpose=False)


@functools.partial(mx.compile, shapeless=True)
def _gated(out: mx.array, gate: mx.array) -> mx.array:
    # One dispatch for the sigmoid and the product.
    return out * mx.sigmoid(gate).astype(out.dtype)


class BatchWidthError(ValueError):
    """A call of several rows and several tokens a row: a decode batch
    takes one token a row (a batched verify is not built)."""


def batch_rows(kv_cache):
    """``(positions, pads)`` of a decode batch's rows, host ints read
    before the step's append: each row's position and the buffer column
    its position 0 sits at. None for a cache of one sequence.

    The batch caches add to their offset arrays in place, so a value read
    from them before the append moves after it, and reading the arrays
    would wait on the step before. The positions come from the host
    counters instead: the write index (or each row's end) of a full
    cache, the tokens written to a rolling one, less each row's left
    padding."""
    if getattr(kv_cache, "is_paged_batch", False) and hasattr(kv_cache, "rows"):
        positions = tuple(int(r.offset) for r in kv_cache.rows)
        pads = tuple(int(p) for p in kv_cache._pads)
        return positions, pads
    lp = getattr(kv_cache, "left_padding", None)
    if not isinstance(lp, mx.array):
        return None
    held = kv_cache.__dict__.get("_hy4_pads")
    if held is None or held[0] is not lp:
        held = (lp, tuple(int(p) for p in lp.tolist()))
        kv_cache.__dict__["_hy4_pads"] = held
    pads = held[1]
    if isinstance(kv_cache, BatchRotatingKVCache):
        # A rolling cache counts its ring, not the rows' positions: the
        # model stamps them from a full layer's (``stamp_rows``).
        at = kv_cache.__dict__.get("_hy4_at")
        if at is None:
            at = tuple(int(p) for p in kv_cache.offset.tolist())
        return at, pads
    ends = getattr(kv_cache, "_row_ends", None) or [kv_cache._idx] * len(pads)
    return tuple(e - p for e, p in zip(ends, pads)), pads


def stamp_rows(cache):
    """Hand a decode batch's row positions, read off the first full
    layer's host counters, to its rolling layers for this call. Returns
    them, None for a cache of one sequence."""
    latents = [split_cache(c)[0] for c in cache]
    full = next((c for c in latents
                 if c is not None
                 and not isinstance(c, BatchRotatingKVCache)
                 and not getattr(c, "is_paged_window", False)
                 and isinstance(getattr(c, "left_padding", None), mx.array)),
                None)
    at = batch_rows(full)[0] if full is not None else None
    for c in latents:
        if isinstance(c, BatchRotatingKVCache) or getattr(
            c, "is_paged_window", False
        ):
            c.__dict__["_hy4_at"] = at
    return at


def rope_rows(x: mx.array, positions: mx.array, base: float) -> mx.array:
    """``rope_at`` of ``x`` [B, N, D] at positions [B, N], or (t, h, w)
    [B, N, 3]: each row of a batch at its own."""
    d = x.shape[-1]
    freqs = mx.exp(
        -mx.arange(0, d // 2, dtype=mx.float32) * (np.log(base) / (d // 2)))
    at = positions.astype(mx.float32)
    if at.ndim == 3:
        ang = mx.take(at, rope_positions.pair_axes(d // 2), axis=-1) * freqs
    else:
        ang = at[..., None] * freqs
    cos, sin = mx.cos(ang), mx.sin(ang)
    xf = x.astype(mx.float32)
    x1, x2 = xf[..., 0::2], xf[..., 1::2]
    out = mx.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
    return out.flatten(-2).astype(x.dtype)


def _rows_alone(x: mx.array, weight_t: mx.array) -> mx.array:
    """``x.astype(float32) @ weight_t`` for a decode batch [B, 1, D], one
    row at a time: the float32 GEMV each row runs alone, in its order."""
    xf = x.astype(mx.float32)
    if x.shape[0] == 1:
        return xf @ weight_t
    return mx.concatenate([xf[b:b + 1] @ weight_t
                           for b in range(x.shape[0])], axis=0)


def _sparse_disabled() -> bool:
    """``GMLX_HY4_SPARSE_DISABLE=1`` makes every sparse layer attend its
    whole context. The indexer still runs and writes its cache, so the two
    paths differ in the selection alone. Read per call."""
    return os.environ.get("GMLX_HY4_SPARSE_DISABLE", "") not in ("", "0")


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    # One head count per trunk layer: sparse and sliding-window layers
    # differ.
    num_attention_heads: List[int]
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    n_routed_experts: int
    num_experts_per_tok: int
    n_shared_experts: int
    first_k_dense_replace: int
    rms_norm_eps: float
    hc_mult: int
    hc_eps: float
    hc_magnitude: float
    sliding_window: int
    # True on the sliding-window layers.
    sliding_window_pattern: List[bool]
    rope_theta: float = 10000000.0
    rope_theta_swa: float = 10000.0
    moe_latent_size: int = 0
    index_n_heads: int = 0
    index_head_dim: int = 0
    index_topk: int = 0
    index_kpool: int = 0
    index_select_tail: bool = True
    # True on the layers that own an indexer.
    index_types: List[bool] = field(default_factory=list)
    routed_scaling_factor: float = 1.0
    norm_topk_prob: bool = True
    scoring_func: str = "sigmoid"
    swiglu_limit: float = 0.0
    rope_scaling: Optional[Dict] = None
    rope_traditional: bool = True
    max_position_embeddings: int = 1048576
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    # The VL container's image slot ids, mirrored for gmlx.cache.apc_media.
    media_token_ids: List[int] = field(default_factory=list)
    num_nextn_predict_layers: int = 0
    # The draft block (block num_hidden_layers of the file) is a sparse
    # layer with an indexer of its own. 0 takes the trunk's sparse count.
    mtp_num_attention_heads: int = 0
    # Engram. Multipliers are [module][ngram]; primes and offsets are
    # [module][column], with the offsets rebased into the one shared table.
    engram_layer_ids: List[int] = field(default_factory=list)
    engram_max_ngram_size: int = 0
    engram_n_heads: int = 0
    engram_head_dim: int = 0
    engram_multipliers: List[int] = field(default_factory=list)
    engram_primes: List[int] = field(default_factory=list)
    engram_offsets: List[int] = field(default_factory=list)
    engram_pad_id: int = 0
    engram_token_map: Optional[List[int]] = None
    engram_table_rows: int = 0

    def __post_init__(self):
        if self.scoring_func != "sigmoid":
            raise ValueError(
                f"hy_v4_flash routes sigmoid-only; got {self.scoring_func!r}")
        n = self.num_hidden_layers
        if isinstance(self.num_attention_heads, int):
            self.num_attention_heads = [self.num_attention_heads] * n
        for name in ("num_attention_heads", "sliding_window_pattern"):
            if len(getattr(self, name)) < n:
                raise ValueError(
                    f"hy_v4_flash: {name} has {len(getattr(self, name))} "
                    f"entries for {n} layers")
        if self.index_topk:
            if len(self.index_types) < n:
                raise ValueError(
                    f"hy_v4_flash: index_types has {len(self.index_types)} "
                    f"entries for {n} layers")
            if not self.index_select_tail:
                raise ValueError(
                    "hy_v4_flash: an indexer that does not force the "
                    "query's own group is not supported")
            if self.index_kpool < 2 or self.index_topk % self.index_kpool:
                raise ValueError(
                    f"hy_v4_flash: index_topk {self.index_topk} must be a "
                    f"multiple of index_kpool {self.index_kpool}")
            for i in range(n):
                if self.index_types[i] and self.sliding_window_pattern[i]:
                    raise ValueError(
                        f"hy_v4_flash: layer {i} is a sliding-window layer "
                        "and cannot own an indexer")

    def is_swa(self, layer_idx: int) -> bool:
        return bool(self.sliding_window_pattern[layer_idx])

    def has_indexer(self, layer_idx: int) -> bool:
        return bool(self.index_topk and self.index_types[layer_idx])


# Rope at explicit positions


def rope_at(x: mx.array, positions: mx.array, base: float) -> mx.array:
    """Interleaved-pair rope of ``x`` [..., N, D] at ``positions`` [N].

    The same rotation ``nn.RoPE(traditional=True)`` applies at consecutive
    positions, for rows whose positions are not consecutive (a pooled key
    sits at its group's first position). ``positions`` [N, 3] is (t, h, w)
    per row, each rope pair reading its own axis (``positions.pair_axes``)."""
    d = x.shape[-1]
    freqs = mx.exp(
        -mx.arange(0, d // 2, dtype=mx.float32) * (np.log(base) / (d // 2)))
    at = positions.astype(mx.float32)
    if at.ndim == 2:
        ang = mx.take(at, rope_positions.pair_axes(d // 2), axis=1) * freqs
    else:
        ang = at[:, None] * freqs
    cos, sin = mx.cos(ang), mx.sin(ang)
    xf = x.astype(mx.float32)
    x1, x2 = xf[..., 0::2], xf[..., 1::2]
    out = mx.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
    return out.flatten(-2).astype(x.dtype)


# Engram


class EngramHash(nn.Module):
    """Token ids to n-gram table rows, one set of columns per engram layer.

    The hash runs in uint64, as the reference does: two multipliers times a
    mapped token id pass 2**63, and a signed modulo of the wrapped product
    lands in another bucket. A look-back slot before the start of the
    sequence, or on a token with no map entry, reads the pad id; only that
    slot is replaced. A token with no map entry of its own still hashes,
    from the pad id, and is reported dead so the engram write is masked.
    """

    DEAD = -1

    def __init__(self, config: ModelArgs):
        super().__init__()
        self.n_modules = len(config.engram_layer_ids)
        self.ngram = int(config.engram_max_ngram_size)
        self.context_len = self.ngram - 1
        n_h = int(config.engram_n_heads)
        self.n_cols = self.context_len * n_h
        if config.engram_token_map is None:
            raise ValueError(
                "hy_v4_flash: engram_token_map is missing from the config; "
                "the hash cannot be computed without it")
        self._token_map = mx.array(config.engram_token_map, dtype=mx.int64)
        self.pad_id = int(config.engram_token_map[config.engram_pad_id])
        self._multipliers = mx.array(
            np.asarray(config.engram_multipliers, dtype=np.uint64)
        ).reshape(self.n_modules, self.ngram)
        self._primes = mx.array(
            np.asarray(config.engram_primes, dtype=np.uint64)
        ).reshape(self.n_modules, self.context_len, n_h)
        self._offsets = mx.array(
            np.asarray(config.engram_offsets, dtype=np.int64)
        ).reshape(self.n_modules, self.n_cols)

    def __call__(self, input_ids, history):
        """``(row ids [B, L, modules, cols], live [B, L], new history)``.

        ``history`` holds the mapped ids of the last ``ngram - 1`` tokens,
        DEAD where a token had none."""
        B, L = input_ids.shape
        mapped = self._token_map[input_ids.astype(mx.int64)]
        if history is None or history.shape[0] != B:
            history = mx.full((B, self.context_len), self.pad_id,
                              dtype=mx.int64)
        full = mx.concatenate([history, mapped], axis=1)
        new_history = mx.contiguous(full[:, -self.context_len:])
        live = mapped != self.DEAD

        tokens = []
        for s in range(self.ngram):
            src = full[:, self.context_len - s: self.context_len - s + L]
            tokens.append(mx.where(src == self.DEAD, self.pad_id, src))
        tokens = mx.stack(tokens, axis=-1).astype(mx.uint64)

        products = tokens[:, :, None, :] * self._multipliers[None, None]
        rolling = products[..., 0]
        cols = []
        for i in range(1, self.ngram):
            rolling = mx.bitwise_xor(rolling, products[..., i])
            cols.append(rolling[..., None] % self._primes[:, i - 1])
        ids = mx.concatenate(cols, axis=-1).astype(mx.int64) + self._offsets
        return ids, live, new_history

    def history_after(self, history, input_ids):
        """The history ``input_ids`` leave behind ``history``, as a call
        over them stores it."""
        B = input_ids.shape[0]
        mapped = self._token_map[input_ids.astype(mx.int64)]
        if history is None or history.shape[0] != B:
            history = mx.full((B, self.context_len), self.pad_id,
                              dtype=mx.int64)
        full = mx.concatenate([history, mapped], axis=1)
        return mx.contiguous(full[:, -self.context_len:])


class Engram(nn.Module):
    """One n-gram lookup written into the residual streams."""

    def __init__(self, config: ModelArgs):
        super().__init__()
        d = config.hidden_size
        hc = config.hc_mult
        self.hidden_size = d
        self.hc_mult = hc
        self.n_cols = (config.engram_max_ngram_size - 1) * config.engram_n_heads
        self.head_dim = config.engram_head_dim
        # The stream keys and the one value come out of a single
        # projection; unlike deepseek_v41's it has a bias.
        self.wkv = nn.Linear(self.n_cols * self.head_dim, d * (hc + 1),
                             bias=False)
        self.kv_bias = mx.zeros((hc + 1, d), dtype=mx.float32)
        self.gate_weight = mx.ones((hc, d), dtype=mx.float32)
        self.lookup_norm = mx.ones((self.n_cols, self.head_dim),
                                   dtype=mx.float32)
        self.pre_gamma = mx.ones((d,), dtype=mx.float32)
        self.hc_scale = mx.zeros((hc, d), dtype=mx.float32)

    def __call__(self, h: mx.array, rows: mx.array,
                 live: mx.array) -> mx.array:
        """``h`` [B, L, hc, D], ``rows`` [B, L, cols, head_dim], ``live``
        [B, L] bool: False where the token takes no engram write."""
        B, L = rows.shape[0], rows.shape[1]
        # The kernels have no backward, so training takes the ops.
        fast = not self.training
        r = (engram_kernels.lookup(rows, self.lookup_norm, ENGRAM_EPS)
             if fast else None)
        if r is None:
            r = mx.fast.rms_norm(rows.astype(mx.float32), None, ENGRAM_EPS)
            r = (r * self.lookup_norm).reshape(B, L, -1).astype(rows.dtype)
        kv = self.wkv(r)
        out = engram_kernels.write(self, h, kv, live, ENGRAM_EPS) if fast else None
        return self._write(h, kv, live) if out is None else out

    def _write(self, h: mx.array, kv: mx.array, live: mx.array) -> mx.array:
        """The write to the streams from the projection ``kv``, op by op."""
        B, L = kv.shape[0], kv.shape[1]
        hc, d = self.hc_mult, self.hidden_size
        kv = kv.astype(mx.float32).reshape(B, L, hc + 1, d) + self.kv_bias
        key = kv[:, :, :hc]
        value = kv[:, :, hc]

        hf = h.astype(mx.float32)
        dot = (mx.fast.rms_norm(hf, None, ENGRAM_EPS)
               * mx.fast.rms_norm(key, None, ENGRAM_EPS)
               * self.gate_weight).sum(axis=-1) * (d ** -0.5)
        # Signed sqrt before the sigmoid; a zero dot keeps the positive
        # root, as copysign does.
        mag = mx.sqrt(mx.maximum(mx.abs(dot), 1e-6))
        gate = mx.sigmoid(mx.where(dot < 0, -mag, mag))

        signal = mx.fast.rms_norm(value, None, ENGRAM_EPS) * self.pre_gamma
        delta = signal[:, :, None, :] * (gate[..., None] + self.hc_scale)
        # The projection bias and the stream offset reach the value path
        # even when every row is masked, so the whole write is dropped.
        delta = mx.where(live[..., None, None], delta, 0.0)
        return (hf + delta).astype(h.dtype)


def _slot_rows(table, row_ids: mx.array) -> list:
    """The rows of each engram layer, [B, L, cols, head_dim], by slot. A
    file-backed table starts one read per slot here: the first engram
    layer waits for its own rows, and the rest come off the drive under
    the layers ahead of their readers."""
    by_slot = getattr(table, "rows_by_slot", None)
    rows = by_slot(row_ids) if by_slot is not None else None
    if rows is None:
        # A table in memory: one gather serves every engram layer.
        every = table(row_ids)
        rows = [every[:, :, slot] for slot in range(row_ids.shape[2])]
    return rows


# Pooled indexer


@mx.compile
def _pool_windows(values: mx.array, gates: mx.array, ape: mx.array) -> mx.array:
    # Per-channel softmax over the slot axis, then the weighted average of
    # the member values. fp32 like the reference.
    g = gates.astype(mx.float32) + ape
    probs = mx.softmax(g, axis=-2, precise=True)
    return (values.astype(mx.float32) * probs).sum(axis=-2)


class HyV4FlashIndexer(nn.Module):
    """Pooled lightning indexer: scores pools, selects whole pools.

    Each token stores a value and a gate, both projections of its normed
    key. A completed group of ``kpool`` tokens pools to one key: the
    gate-weighted average of the values, normed, with rope on the trailing
    ``qk_rope_head_dim`` at the group's first position. A query at
    position t scores the pools that end before its own group
    (``g < t // kpool``) and the caller adds the group itself.

    The store is not gated on the sparse path: below the selection width
    the scoring is skipped, but every token's value and gate must still
    land in the pool cache.
    """

    def __init__(self, args: ModelArgs, rope_theta: float):
        super().__init__()
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.rope_head_dim = args.qk_rope_head_dim
        self.nope_head_dim = self.head_dim - self.rope_head_dim
        self.index_topk = args.index_topk
        self.kpool = args.index_kpool
        # One slot of the budget is the query's own group.
        self.select_k = args.index_topk // args.index_kpool - 1
        self.rope_theta = rope_theta
        self.wq_b = nn.Linear(
            args.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.pool_value = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.pool_gate = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.ape = mx.zeros((self.kpool, self.head_dim), dtype=mx.float32)
        self.pool_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.weights_proj = nn.Linear(
            args.hidden_size, self.n_heads, bias=False)
        self._w_scale = (self.head_dim * self.n_heads) ** -0.5
        self._w_scaled = None
        self.rope = initialize_rope(
            dims=args.qk_rope_head_dim,
            base=rope_theta,
            traditional=args.rope_traditional,
            max_position_embeddings=args.max_position_embeddings,
            scaling_config=args.rope_scaling,
        )

    def _pool(self, values, gates, pool_cache, offset, pos=None):
        B, L, D = values.shape
        if pool_cache is None:
            usable = (L // self.kpool) * self.kpool
            ready_v, ready_g, base = values[:, :usable], gates[:, :usable], offset
        else:
            ready_v, ready_g, base = pool_cache.accumulate_windows(
                values, gates, offset)
        dtype = self.pool_dtype(values.dtype)
        if ready_v.size == 0:
            new_pooled = mx.zeros((B, 0, D), dtype=dtype)
        else:
            vw = mx.unflatten(ready_v, 1, (-1, self.kpool))
            gw = mx.unflatten(ready_g, 1, (-1, self.kpool))
            pooled = self.pool_norm(_pool_windows(vw, gw, self.ape))
            nope, pe = mx.split(pooled, [self.nope_head_dim], axis=-1)
            # A pooled key sits at its group's first slot.
            if pos is None:
                at = base + self.kpool * mx.arange(pooled.shape[1])
            else:
                at = pos.slots(int(base), self.kpool, pooled.shape[1])
            new_pooled = mx.concatenate(
                [nope, rope_at(pe, at, self.rope_theta)], axis=-1
            ).astype(dtype)
        if pool_cache is not None:
            return pool_cache.update_and_fetch(new_pooled)
        return new_pooled

    @staticmethod
    def pool_dtype(dtype):
        """The pool keys' type for values of ``dtype``, and so the type of
        the query built to score them: bf16 values pool in fp16."""
        return _POOL_DTYPE if dtype == mx.bfloat16 else dtype

    @property
    def kq_route(self) -> bool:
        """Whether the indexer's shape is the one kq's score and select
        take: 16 heads of 128, pooled keys and a 511-wide select."""
        return (self.n_heads == 16 and self.head_dim == 128
                and self.kpool > 1 and self.select_k == 511
                and "weight" in self.weights_proj)

    def _select_kq(self, q, x, pooled, offset: int, kernels):
        """The selection on kq's ``kernels`` (from ``_kq_kernels``) for a
        16-bit query: the pool rows scored where they lie and a radix
        select, in place of a fp32 score of every head against the whole
        pool and a sort per query. The head sum runs in fp32 with fp32
        head weights and the scores are stored in the pool's 16-bit type,
        so pools tied in 16 bits at the threshold are taken lowest index
        first where the ops path orders them in fp32."""
        B, H, L, D = q.shape
        score, select, chunk = kernels
        held = self._scaled_weights()
        if row_kernels.router_eligible(x, held[2], "GMLX_HY4_IDX_W_ROWS"):
            # The head weights of a call of 1 to 8 rows (a decode step, a
            # verify block, or a short prefill chunk) on the router's row
            # kernel, in fp32. MLX takes a fp32 matmul of 2 to 8 rows to
            # its tensor-op gemm, about 7x the time here and short of
            # fp32. A decode step takes the kernel too, so its weights
            # carry the bits its row of a decode batch carries
            # (select_rows): the one-row gemv sums in another order, and
            # a pool tied in 16 bits went another way.
            w = row_kernels.router_logits(x, held[2])
        else:
            w = x.astype(mx.float32) @ held[1]
        if chunk is not None:
            return self._select_chunk(chunk, select, q, w, pooled, offset)
        if L == 1:
            # The kernel scores every row it is given to one query: hand
            # it the pools that end before the query's group.
            keys, q_offset = pooled[:, :offset // self.kpool], 0
        else:
            # Row p is visible to query j when p < (offset + j) // kpool.
            keys, q_offset = pooled, offset - 1
        scores = score(q.astype(keys.dtype), keys, w, q_offset, self.kpool)
        # A view keeps every uint32 value's bits, as the astype to int32
        # does, without a copy.
        sel = select(scores, self.select_k)[:, 0]
        return mx.stop_gradient(sel.view(mx.int32))

    def _kq_kernels(self, L: int, pooled):
        """``(score, select, chunk)``: kq's kernels for a call of ``L``
        rows on ``pooled``, the chunk score None up to 8 rows; None where
        they do not apply."""
        kernels = _kq_indexer_kernels()
        chunk = None
        if L > _IDX_KQ_MAX_L:
            chunk = _kq_indexer_chunk_kernel()
        if (kernels is None or (L > _IDX_KQ_MAX_L and chunk is None)
                or pooled.dtype not in (mx.float16, mx.bfloat16)
                or mx.default_device().type != mx.DeviceType.gpu
                or not env_bool("GMLX_HY4_IDX_KQ", True)):
            return None
        return (*kernels, chunk)

    def _select_chunk(self, score, select, q, w, pooled, offset: int):
        """A prefill chunk's selection. The score kernel works in tiles of
        64 rows by 64 keys, so both pad: a padded key lies past the pools
        of every row and a padded row is dropped. A row that sees fewer
        pools than it picks is handed pools it cannot see, as on the ops
        path, held inside the pool rows."""
        L, P = q.shape[2], pooled.shape[1]
        keys = pooled[:, None]
        q = q.astype(keys.dtype)
        pad_n, pad_l = -P % 64, -L % 64
        if pad_n:
            keys = mx.pad(keys, [(0, 0), (0, 0), (0, pad_n), (0, 0)])
        if pad_l:
            q = mx.pad(q, [(0, 0), (0, 0), (0, pad_l), (0, 0)])
            w = mx.pad(w, [(0, 0), (0, pad_l), (0, 0)])
        # Row p is visible to query j when p < (offset + j) // kpool.
        scores = score(q, keys, w, causal=True, causal_q_offset=offset - 1,
                       causal_ratio=self.kpool)
        sel = select(scores, self.select_k)[:, 0, :L].astype(mx.int32)
        if pad_n:
            sel = mx.minimum(sel, P - 1)
        return mx.stop_gradient(sel)

    def store(self, x: mx.array):
        """``(values, gates)``: what the pool keeps of ``x``, projections
        of its normed key."""
        ik = self.k_norm(self.wk(x))
        return self.pool_value(ik), self.pool_gate(ik)

    def __call__(
        self,
        x: mx.array,
        qr: mx.array,
        pool_cache: Optional[DS4PoolingCache],
        offset: int,
        pos=None,
        stored=None,
    ) -> Optional[mx.array]:
        """Store this chunk's values and gates; return the selected pool
        ordinals ``[B, L, select_k]`` when the selection binds, else None.
        ``pos`` is the call's rope positions where they are not its slots
        (``positions.RopePositions``). ``stored`` is ``store(x)`` where
        the caller built it."""
        B, L, _ = x.shape
        values, gates = self.store(x) if stored is None else stored
        pooled = self._pool(values, gates, pool_cache, offset, pos)

        if offset + L <= self.index_topk:
            return None
        if pooled.shape[1] < self.select_k:
            return None

        q_lin = self.wq_b(qr)
        at = offset if pos is None else pos.start
        kernels = (self._kq_kernels(L, pooled)
                   if self.kq_route and q_lin.dtype in (mx.float16,
                                                        mx.bfloat16)
                   else None)
        on_kq = kernels is not None
        if (on_kq and at is not None and row_kernels.idx_q_eligible(
                q_lin, self.rope, self.n_heads, self.head_dim,
                pooled.dtype)):
            # The rope, the join and the cast to the pool's type the kq
            # score reads, in one dispatch with the ops' bits.
            q = row_kernels.idx_q(q_lin, self.rope, at, self.n_heads,
                                  pooled.dtype)
        else:
            q = q_lin.reshape(B, L, self.n_heads, self.head_dim)
            q = q.transpose(0, 2, 1, 3)
            nope, pe = mx.split(q, [self.nope_head_dim], axis=-1)
            if at is not None:
                pe = self.rope(pe, at)
            else:
                pe = rope_at(pe, pos.rows, self.rope_theta)
            q = mx.concatenate([nope, pe], axis=-1)

        if on_kq:
            return self._select_kq(q, x, pooled, offset, kernels)

        # fp32 head weights: they are sign-free, and a bf16 head gate moves
        # scores enough to flip near-tied pools.
        w = (x.astype(mx.float32) @ self.weights_proj.weight.T
             if "weight" in self.weights_proj
             else self.weights_proj(x.astype(mx.float32)))
        w = w * self._w_scale

        n_pool = pooled.shape[1]
        pool_idx = mx.arange(n_pool)
        pooled_t = pooled[:, None].swapaxes(-1, -2).astype(mx.float32)
        sel_parts = []
        for j0 in range(0, L, 512):
            j1 = min(j0 + 512, L)
            s = q[:, :, j0:j1].astype(mx.float32) @ pooled_t
            s = mx.maximum(s, 0)
            s = (s * w[:, j0:j1].swapaxes(-1, -2)[..., None]).sum(axis=1)
            q_pos = offset + mx.arange(j0, j1)
            visible = pool_idx < (q_pos // self.kpool)[:, None]
            s = mx.where(visible[None], s, mx.finfo(s.dtype).min)
            sel_parts.append(
                mx.argpartition(-s, kth=self.select_k - 1, axis=-1)[
                    ..., :self.select_k])
        sel = sel_parts[0] if len(sel_parts) == 1 else mx.concatenate(
            sel_parts, axis=1)
        return mx.stop_gradient(sel)

    def _scaled_weights(self):
        """``(weight, rows.T, rows)``: the head weights with the scale
        folded in, as float32, built once a weight load."""
        proj = self.weights_proj.weight
        held = self._w_scaled
        if held is None or held[0] is not proj:
            rows = proj.astype(mx.float32) * self._w_scale
            held = (proj, rows.T, rows)
            # Not a parameter: kept out of the module's own dict.
            object.__setattr__(self, "_w_scaled", held)
        return held

    def select_rows(self, x: mx.array, qr: mx.array, pool_cache,
                    positions: tuple, stored=None, pos=None):
        """``__call__`` for a decode batch, one token a row at the host
        slot ``positions``, on the batch's row-aligned pool cache:
        ``(selection, binds)``. Each row stores as alone and selects where
        it would alone (``binds``, a host bool a row); a row whose
        selection does not bind gets picks of -1. The selection is None
        where no row's binds. ``pos`` is the rows' rope positions
        (``positions.RowPositions``) where one is past an image."""
        B = x.shape[0]
        values, gates = self.store(x) if stored is None else stored
        rem = list(pool_cache.remainder)
        # The bases this returns are rebuilt below from the host positions.
        ready_v, ready_g, _ = pool_cache.accumulate_windows(values, gates, 0)
        dtype = self.pool_dtype(values.dtype)
        if ready_v.shape[1] == 0:
            new_pooled = mx.zeros((B, 0, values.shape[-1]), dtype=dtype)
        else:
            vw = mx.unflatten(ready_v, 1, (-1, self.kpool))
            gw = mx.unflatten(ready_g, 1, (-1, self.kpool))
            pooled = self.pool_norm(_pool_windows(vw, gw, self.ape))
            nope, pe = mx.split(pooled, [self.nope_head_dim], axis=-1)
            # A row's pooled key sits at its group's first slot: its
            # position less the tokens its window held before this one.
            # A row that pooled nothing takes no write from these.
            first = [p - r for p, r in zip(positions, rem)]
            if pos is None:
                at = _pool_slots(tuple(first), self.kpool, pooled.shape[1])
            else:
                at = pos.slots(first, self.kpool, pooled.shape[1])
            new_pooled = mx.concatenate(
                [nope, rope_rows(pe, at, self.rope_theta)], axis=-1
            ).astype(dtype)
        # The buffer grows a step of pools at a time, not by a copy of
        # every pool each time the longest row completes one; the kq score
        # reads it whole (``buffer``), the columns past a row's pools
        # hidden.
        pool_cache.grow_step = _POOL_GROW
        pooled = pool_cache.update_and_fetch(new_pooled)

        binds = [p + 1 > self.index_topk and n >= self.select_k
                 for p, n in zip(positions, pool_cache._pool_lengths)]
        if not any(binds):
            return None, binds
        # The pools that end before each row's own group.
        seen = [p // self.kpool for p in positions]
        n_seen = max(s for s, b in zip(seen, binds) if b)
        q_lin = self.wq_b(qr)
        q_at = tuple(positions if pos is None else pos.at)
        kernels = (self._kq_kernels(1, pooled)
                   if self.kq_route
                   and q_lin.dtype in (mx.float16, mx.bfloat16)
                   else None)
        if kernels is not None and row_kernels.idx_q_eligible(
                q_lin, self.rope, self.n_heads, self.head_dim, pooled.dtype):
            # The rope, the join and the cast to the pool's type in one
            # dispatch, each row at its own position, as its step alone.
            q = row_kernels.idx_q(
                q_lin, self.rope, row_kernels.batch_positions(q_at),
                self.n_heads, pooled.dtype, rows=True)
        else:
            q = q_lin.reshape(B, 1, self.n_heads, self.head_dim)
            q = q.transpose(0, 2, 1, 3)
            nope, pe = mx.split(q, [self.nope_head_dim], axis=-1)
            q = mx.concatenate([nope, self.rope(pe, mx.array(q_at))], axis=-1)
        if kernels is not None:
            score, select, _ = kernels
            # The head weights as each row's step alone takes them
            # (``_select_kq``): the row kernel under GMLX_HY4_IDX_W_ROWS,
            # else the float32 GEMV.
            held = self._scaled_weights()
            if row_kernels.batch_router_eligible(x, held[2],
                                                 "GMLX_HY4_IDX_W_ROWS"):
                w = row_kernels.router_logits(x, held[2])
            else:
                w = _rows_alone(x, held[1])
            # The whole pool buffer, not its first n_seen pools: kq steps a
            # batch's rows by P * D, so it copies a prefix slice whole on
            # every step. The pools past a row's own scores as hidden; a
            # row that binds sees more pools than it picks, so a hidden
            # pool is never picked.
            keys = getattr(pool_cache, "buffer", None)
            keys = pooled if keys is None else keys
            visible = _seen_mask(tuple(seen), keys.shape[1])
            scores = score(q.astype(keys.dtype), keys, w, 0, self.kpool)
            scores = mx.where(visible[:, None, None], scores,
                              mx.finfo(scores.dtype).min)
            sel = select(scores, self.select_k)[:, 0].view(mx.int32)
        else:
            # fp32 head weights, each row's float32 GEMV, as alone.
            w = (_rows_alone(x, self.weights_proj.weight.T)
                 if "weight" in self.weights_proj
                 else self.weights_proj(x.astype(mx.float32)))
            w = w * self._w_scale
            visible = _seen_mask(tuple(seen), n_seen)
            keys = pooled[:, None, :n_seen].swapaxes(-1, -2).astype(mx.float32)
            # Each row's scores on its own product, in the order its step
            # alone sums them.
            qf = q.astype(mx.float32)
            s = mx.maximum(mx.concatenate(
                [qf[b:b + 1] @ keys[b:b + 1] for b in range(B)], axis=0), 0)
            s = (s * w.swapaxes(-1, -2)[..., None]).sum(axis=1)
            s = mx.where(visible[:, None], s, mx.finfo(s.dtype).min)
            sel = mx.argpartition(-s, kth=self.select_k - 1, axis=-1)[
                ..., :self.select_k]
        sel = sel.astype(mx.int32)
        if not all(binds):
            sel = mx.where(mx.array(binds)[:, None, None], sel, -1)
        return mx.stop_gradient(sel), binds


# Attention


class HyV4FlashAttention(nn.Module):
    """Gated absorbed MLA with per-head sinks, in three forms: a sparse
    layer with a pooled indexer, a sliding-window layer, and a full layer
    with neither.

    The rope half never enters the SDPA call: its scores are passed as the
    float ``mask`` argument, and the bool visibility folds into them,
    because mx.fast SDPA deviates when a bool mask and a sinks term meet.

    With ``keep_sel`` set (the DFly2 drafter's bind), a call keeps its
    indexer's selection as ``last_sel``.
    """

    keep_sel = False
    _sinks_held = None
    reads_paged_kv = True

    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.num_heads = args.num_attention_heads[layer_idx]
        self.qk_nope_head_dim = args.qk_nope_head_dim
        self.qk_rope_head_dim = args.qk_rope_head_dim
        self.q_head_dim = args.qk_nope_head_dim + args.qk_rope_head_dim
        self.v_head_dim = args.v_head_dim
        self.kv_lora_rank = args.kv_lora_rank
        self.scale = self.q_head_dim**-0.5
        self.window = args.sliding_window if args.is_swa(layer_idx) else 0
        self.kpool = args.index_kpool
        # The widest mask a verify block reads where it is bounded: a
        # window, or the key budget a sparse layer reads whole before it
        # picks, plus the block. Past it (no window and no picks at long
        # context) a step's positions are [L, cache] and never held.
        self.held_rows = (max(args.sliding_window, args.index_topk)
                          + _GATHER_MAX_L)
        theta = args.rope_theta_swa if self.window else args.rope_theta
        self.rope_theta = theta

        hidden = args.hidden_size
        self.q_a_proj = nn.Linear(hidden, args.q_lora_rank, bias=False)
        self.q_a_layernorm = nn.RMSNorm(args.q_lora_rank, eps=args.rms_norm_eps)
        self.q_b_proj = nn.Linear(
            args.q_lora_rank, self.num_heads * self.q_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            hidden, args.kv_lora_rank + args.qk_rope_head_dim, bias=False)
        self.kv_a_layernorm = nn.RMSNorm(
            args.kv_lora_rank, eps=args.rms_norm_eps)
        self.embed_q = MultiLinear(
            self.qk_nope_head_dim, args.kv_lora_rank, self.num_heads)
        self.unembed_out = MultiLinear(
            args.kv_lora_rank, self.v_head_dim, self.num_heads)
        self.attn_gate = nn.Linear(
            hidden, self.num_heads * self.v_head_dim, bias=False)
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim, hidden, bias=False)
        self.post_norm = nn.RMSNorm(hidden, eps=args.rms_norm_eps)
        self.sinks = mx.zeros((self.num_heads,), dtype=mx.float32)

        self.indexer = (HyV4FlashIndexer(args, theta)
                        if args.has_indexer(layer_idx) else None)
        self.rope = initialize_rope(
            dims=args.qk_rope_head_dim,
            base=theta,
            traditional=args.rope_traditional,
            max_position_embeddings=args.max_position_embeddings,
            scaling_config=args.rope_scaling,
        )

    def _attend(self, q_nope, q_pe, latent, k_pe, mask):
        """Absorbed attention of ``q`` [B, H, L, .] over ``latent`` /
        ``k_pe`` [B, 1, S, .]. ``mask`` is bool with trailing axes [L, S]
        (True = attend) or None. Returns [B, H, L, v_head_dim]."""
        L, S = q_nope.shape[2], latent.shape[2]
        if L > 1 and (L > _STREAM_Q or S > _STREAM_MIN_KEYS):
            bmask = mask
            if bmask is not None and bmask.ndim == 3:
                bmask = bmask[:, None]
            out = _tiled_absorbed_attention(
                self.embed_q(q_nope), q_pe, latent, k_pe, bmask,
                self.scale, self.sinks)
            return self.unembed_out(out)

        pe_scores = (q_pe * self.scale) @ k_pe.swapaxes(-1, -2)
        if mask is not None:
            if mask.ndim == 3:
                mask = mask[:, None]
            pe_scores = mx.where(
                mask, pe_scores,
                mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype))
        sinks = self.sinks.astype(q_nope.dtype)
        if L == 1:
            out = mx.fast.scaled_dot_product_attention(
                self.embed_q(q_nope), latent, latent,
                scale=self.scale, mask=pe_scores, sinks=sinks)
            return self.unembed_out(out)
        k = self.embed_q(latent, transpose=False)
        v = self.unembed_out(latent)
        return mx.fast.scaled_dot_product_attention(
            q_nope, k, v, scale=self.scale, mask=pe_scores, sinks=sinks)

    def _window_prefill(self, q_nope, q_pe, latent, k_pe):
        """A sliding-window chunk on kq's window kernel, which reads only
        the key blocks inside each query block's window. The kernel takes
        per-head keys and values, so the latent is expanded for the window
        rows. None where the kernel does not apply."""
        B, H, L, _ = q_nope.shape
        kernel = _kq_window_kernel()
        if (kernel is None or L < _MIN_ROWS
                or self.q_head_dim not in _HD_OK
                or self.v_head_dim != self.q_head_dim
                or q_nope.dtype not in (mx.float16, mx.bfloat16)
                or mx.default_device().type != mx.DeviceType.gpu
                or not env_bool("GMLX_SWA_KQ", True)):
            return None
        S = latent.shape[2]
        q = mx.concatenate([q_nope, q_pe], axis=-1)
        k = mx.concatenate(
            [_head_keys(self.embed_q, latent),
             mx.broadcast_to(k_pe, (B, H, S, k_pe.shape[-1]))], axis=-1)
        v = self.unembed_out(latent)
        return kernel(q, k, v, self.scale, self.window, sinks=self.sinks)

    def _kq_ok(self, kernel, q_nope) -> bool:
        return (kernel is not None and self.kv_lora_rank == 512
                and self.qk_rope_head_dim == 64
                and q_nope.dtype in (mx.float16, mx.bfloat16)
                and mx.default_device().type == mx.DeviceType.gpu
                and env_bool("GMLX_HY4_SPARSE_KQ", True))

    def _picked_rows(self, sel, own, B: int, L: int):
        """Row list [B, L, select_k * kpool] of the picked pools that end
        before each query's group ``own`` [1, L, 1]; -1 for a pool the
        query cannot see."""
        r = self.kpool
        if row_kernels.picked_eligible(sel, own):
            return row_kernels.picked_rows(sel, own, r)
        pos = (sel[..., None] * r + mx.arange(r)).reshape(B, L, -1)
        seen = mx.broadcast_to(
            (sel < own)[..., None], sel.shape + (r,)).reshape(B, L, -1)
        return mx.where(seen, pos, -1)

    def _step_kq(self, q_nope, q_pe, kv, sel, offset: int, base: int = 0):
        """A decode step (a few queries) as one kq kernel call over the
        cache rows: the window rows read whole, the picked rows through an
        index list, the rope half as the score-only tail. Row 0 of ``kv``
        is position ``base``. None where the kernel does not apply."""
        kernel = _kq_tail_kernel("sdpa_sparse_decode")
        if not self._kq_ok(kernel, q_nope):
            return None
        q = mx.concatenate([self.embed_q(q_nope), q_pe], axis=-1)
        return self.unembed_out(self._step_raw(q, kv, sel, offset, base))

    def _step_raw(self, q, kv, sel, offset: int, base: int):
        """``_step_kq``'s kernel call for the query rows ``q`` [B, H, L,
        576]: the output at the latent width, before ``unembed_out``."""
        kernel = _kq_tail_kernel("sdpa_sparse_decode")
        B, H, L, _ = q.shape
        is_view = hasattr(kv, "materialize")
        r = self.kpool
        if is_view and sel is not None:
            pool_kernel = _kq_tail_kernel("sdpa_sparse_decode_pool")
            c = kv.cache
            if (
                not self.window
                and pool_kernel is not None
                and getattr(c, "is_paged", False)
                and not getattr(c, "is_paged_batch", False)
                and not getattr(c, "is_paged_window", False)
                and not getattr(c, "_dense_fallback", False)
                and c.lease.admitted
                and (streams_c := c.pool.layer_streams(c.layer_idx)) is not None
                and len(streams_c) >= 1
                and streams_c[0].dtype in (mx.float16, mx.bfloat16)
                and streams_c[0].dtype == q.dtype
            ):
                rows = int(c.offset)
                start = max(0, offset // r * r)
                lo = start
                win = (
                    c.pool.gather_lease_layer(
                        c.lease, c.layer_idx, lo, rows - lo, stream_indices=(0,)
                    )[0]
                    if rows > lo
                    else mx.zeros((B, 1, 0, int(q.shape[-1])), dtype=q.dtype)
                )
                win_mask = own = None
                if L > 1:
                    n = rows - lo
                    held = n <= self.held_rows
                    win_mask, own = (_step_positions if held else _positions)(
                        offset, L, start, n, self.window, r, True
                    )
                if L == 1:
                    idx = (sel[..., None] * r + _row_offsets(r)).reshape(B, 1, -1)
                else:
                    idx = self._picked_rows(sel, own, B, L)
                idx = idx.astype(mx.int32)
                ref, max_rows = c.pool.make_sdpa_pool_ref(
                    [c.lease], c.layer_idx, [rows], stream_indices=(0,)
                )
                return pool_kernel(
                    q,
                    win,
                    ref,
                    idx,
                    self.scale,
                    sinks=self._sinks_as(q.dtype),
                    win_mask=win_mask,
                    score_tail=64,
                    pool_stream_idx=0,
                    max_pool_rows=max_rows,
                )
        if is_view:
            kv = kv.materialize()
        rows = kv.shape[2]
        # Window rows every query may read, from the first query's bound.
        if self.window:
            start = max(0, offset + 1 - self.window)
        elif sel is not None:
            start = offset // r * r
        else:
            start = 0
        # A cache that rolls may hold less than the window after a restore.
        start = max(start, base)
        lo = start - base
        win = kv[:, :, lo:] if lo else kv
        win_mask = own = None
        if L > 1:
            n = rows - lo
            held = n <= self.held_rows
            win_mask, own = (_step_positions if held else _positions)(
                offset, L, start, n, self.window, r, sel is not None)
        if sel is not None:
            pool = kv[:, 0]
            if L == 1:
                # One query past the key budget sees more pools than it
                # picks, so every picked pool ends before its group.
                idx = (sel[..., None] * r + _row_offsets(r)).reshape(B, 1, -1)
            else:
                idx = self._picked_rows(sel, own, B, L)
            idx = idx.astype(mx.int32)
        else:
            pool = win[:, 0, :1]
            idx = _no_rows(B, L)
        return kernel(q, win, pool, idx, self.scale,
                      sinks=self._sinks_as(q.dtype), win_mask=win_mask,
                      score_tail=64)

    def _sinks_as(self, dtype) -> mx.array:
        """The sinks in ``dtype``, the type the kernel casts them to, cast
        once a weight load rather than once a call."""
        held = self._sinks_held
        if held is None or held[0] is not self.sinks or held[1].dtype != dtype:
            cast = self.sinks.astype(dtype)
            # Evaluated here, so no thread holds the cast as a lazy node.
            mx.eval(cast)
            held = (self.sinks, cast)
            # Not a parameter: kept out of the module's own dict.
            object.__setattr__(self, "_sinks_held", held)
        return held[1]

    def _sparse_prefill_kq(
        self, q_nope, q_pe, kv, sel, offset: int, kv_new: Optional[mx.array] = None
    ):
        """The chunk on kq's sparse prefill kernel, which reads each
        query's listed rows where they lie. None where it does not apply."""
        kernel = _kq_tail_kernel("sdpa_sparse_prefill")
        if not self._kq_ok(kernel, q_nope):
            return None
        B, H, L, _ = q_nope.shape
        r = self.kpool
        q = mx.concatenate([self.embed_q(q_nope), q_pe], axis=-1)
        q_pos = offset + mx.arange(L)
        own = (q_pos // r)[None, :, None]
        # Listed rows: the picked pools that end before the query's group,
        # then the group's rows before the query. The query's own row is
        # the kernel's band of one.
        tail = (own * r + mx.arange(r - 1))
        tail = mx.broadcast_to(tail, (B, L, r - 1))
        idx = mx.concatenate(
            [self._picked_rows(sel, own, B, L),
             mx.where(tail < q_pos[None, :, None], tail, -1)],
            axis=-1).astype(mx.int32)
        if hasattr(kv, "materialize"):
            pool_kernel = _kq_tail_kernel("sdpa_sparse_prefill_pool")
            c = kv.cache
            if (
                not self.window
                and pool_kernel is not None
                and kv_new is not None
                and getattr(c, "is_paged", False)
                and not getattr(c, "is_paged_batch", False)
                and not getattr(c, "_dense_fallback", False)
                and c.lease.admitted
                and (streams_c := c.pool.layer_streams(c.layer_idx)) is not None
                and len(streams_c) >= 1
                and streams_c[0].dtype in (mx.float16, mx.bfloat16)
                and streams_c[0].dtype == q.dtype
                and kv_new.dtype == streams_c[0].dtype
            ):
                ref, max_rows = c.pool.make_sdpa_pool_ref(
                    [c.lease], c.layer_idx, [int(c.offset)], stream_indices=(0,)
                )
                out = pool_kernel(
                    q,
                    kv_new,
                    ref,
                    idx,
                    self.scale,
                    1,
                    sinks=self._sinks_as(q.dtype),
                    score_tail=64,
                    pool_stream_idx=0,
                    max_pool_rows=max_rows,
                )
                return self.unembed_out(out)
            kv = kv.materialize()
        out = kernel(q, kv, kv[:, 0], idx, self.scale, 1,
                     sinks=self._sinks_as(q.dtype), score_tail=64)
        return self.unembed_out(out)

    def _sparse_prefill(self, q_nope, q_pe, latent, k_pe, sel, offset: int):
        """Sparse attention for a chunk: each query attends its selected
        pools and its own group up to itself. The keys are gathered a pool
        at a time, a tile of queries per step, so the work per query is
        the key budget whatever the depth."""
        B, H, L, _ = q_nope.shape
        S, R = latent.shape[2], latent.shape[3]
        r = self.kpool
        kv = mx.concatenate([latent[:, 0], k_pe[:, 0]], axis=-1)
        if S % r:
            kv = mx.pad(kv, [(0, 0), (0, -S % r), (0, 0)])
        W = kv.shape[-1]
        kv = kv.reshape(B, -1, r * W)
        q_abs = self.embed_q(q_nope)
        sinks = self.sinks.astype(q_nope.dtype)
        neg = mx.array(mx.finfo(q_pe.dtype).min, q_pe.dtype)
        rows = mx.arange(B)[:, None, None]
        within = mx.arange(r)
        outs = []
        for j0 in range(0, L, _GATHER_TILE):
            j1 = min(j0 + _GATHER_TILE, L)
            Q = j1 - j0
            q_pos = offset + mx.arange(j0, j1)
            own = (q_pos // r)[None, :, None]
            picked = sel[:, j0:j1]
            pools = mx.concatenate(
                [picked, mx.broadcast_to(own, (B, Q, 1))], axis=-1)
            if outs:
                # One tile's gathered keys at a time.
                pools = mx.depends([pools], [outs[-1]])[0]
            g = kv[rows, pools].reshape(B * Q, 1, -1, W)
            lat_g, pe_g = mx.split(g, [R], axis=-1)
            # A picked pool counts when it ends before the query's group;
            # the group itself counts up to the query.
            seen = mx.concatenate(
                [picked < own, mx.ones((B, Q, 1), dtype=mx.bool_)], axis=-1)
            pos = pools[..., None] * r + within
            keep = seen[..., None] & (pos <= q_pos[None, :, None, None])
            qn = q_abs[:, :, j0:j1].transpose(0, 2, 1, 3).reshape(
                B * Q, H, 1, R)
            qp = q_pe[:, :, j0:j1].transpose(0, 2, 1, 3).reshape(
                B * Q, H, 1, -1)
            pe_scores = (qp * self.scale) @ pe_g.swapaxes(-1, -2)
            pe_scores = mx.where(
                keep.reshape(B * Q, 1, 1, -1), pe_scores, neg)
            out = mx.fast.scaled_dot_product_attention(
                qn, lat_g, lat_g, scale=self.scale, mask=pe_scores,
                sinks=sinks)
            outs.append(out.reshape(B, Q, H, R).transpose(0, 2, 1, 3))
        out = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)
        return self.unembed_out(out)

    def _sparse_keys(self, sel, q_abs: int, B: int):
        """Key positions one query attends: its selected pools expanded
        ``kpool`` wide, then its own group up to itself. A pool the query
        cannot see (handed out when fewer than select_k are visible) is
        masked; its members lie in the group or after it."""
        r = self.kpool
        tail_start = q_abs // r * r
        tok = (sel[..., None] * r + mx.arange(r)).reshape(B, -1)
        keep = mx.broadcast_to(
            (sel < tail_start // r)[..., None], sel.shape + (r,)
        ).reshape(B, -1)
        tok = mx.where(keep, tok, 0)
        tail = mx.broadcast_to(
            mx.arange(tail_start, q_abs + 1)[None], (B, q_abs + 1 - tail_start))
        tok = mx.concatenate([tok, tail], axis=1)
        keep = mx.concatenate(
            [keep, mx.ones(tail.shape, dtype=mx.bool_)], axis=1)
        return tok, keep

    def _sparse_mask(self, sel_pools, offset: int, L: int, S: int):
        """Bool visibility [B, L, S]: causal and (own group or a member of
        a selected pool). A selected pool the query cannot see has only
        members in its group or after it, which the other terms cover."""
        B = sel_pools.shape[0]
        r = self.kpool
        q_pos = offset + mx.arange(L)[:, None]
        key_pos = mx.arange(S)
        causal = key_pos <= q_pos
        tail = key_pos >= q_pos // r * r
        tok = (sel_pools[..., None] * r + mx.arange(r)).reshape(B, L, -1)
        sel = mx.zeros((B, L, S), dtype=mx.bool_)
        sel = mx.put_along_axis(
            sel, mx.minimum(tok, S - 1), mx.array(True), axis=-1)
        return (causal & tail)[None] | (causal[None] & sel)

    def project(self, x: mx.array):
        """``(qr, q_flat, compressed)``: the query's low-rank row, its
        heads flat, and the key row before its norm and rope."""
        qr, compressed = norm_kernels.proj_norm_pair(
            self.q_a_proj, self.q_a_layernorm, self.kv_a_proj_with_mqa, x)
        return qr, self.q_b_proj(qr), compressed

    def _q_parts(self, q_flat: mx.array):
        B, L, _ = q_flat.shape
        q = q_flat.reshape(
            B, L, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
        return mx.split(q, [self.qk_nope_head_dim], axis=-1)

    def rows_ok(self, q_flat: mx.array, compressed: mx.array, at) -> bool:
        """Whether a call's key row and query rows go on the row kernels:
        a decode width on kq's sparse decode kernel, with the rope at
        plain positions from ``at`` (None for image slots)."""
        return (q_flat.shape[1] <= _GATHER_MAX_L and at is not None
                and self._kq_ok(_kq_tail_kernel("sdpa_sparse_decode"),
                                q_flat)
                and q_flat.dtype == compressed.dtype
                and row_kernels.eligible(
                    compressed, self.kv_a_layernorm, self.rope,
                    self.kv_lora_rank, self.qk_rope_head_dim))

    def rows(self, q_flat: mx.array, compressed: mx.array, at,
             each: bool = False):
        """``(kv, q_rows)``: the key rows [B, 1, L, 576] and the query rows
        [B, H, L, 576] on the row kernels, roped from ``at``, the first
        row's position or the rows' positions (int32 [L]), or with
        ``each`` each sequence's (a decode batch, int32 [B])."""
        q_nope, _ = self._q_parts(q_flat)
        kv = row_kernels.kv_row(
            compressed, self.kv_a_layernorm, self.rope, at, rows=each)
        q_rows = row_kernels.q_row(
            self.embed_q(q_nope).astype(q_flat.dtype), q_flat, self.rope, at,
            rows=each)
        return kv, q_rows

    def _store_rows(self, kv: mx.array, kv_cache):
        """Appends the call's key rows to the cache. Returns the rows the
        call reads and the position of the first: 0 for a cache that
        keeps every key, the window's first key for one that rolls. The
        cache's value slot holds nothing."""
        if kv_cache is None:
            return kv, 0
        if hasattr(kv_cache, "sync_pending_offset"):
            kv_cache.sync_pending_offset()
        B, _, L, _ = kv.shape
        prev_off = int(kv_cache.offset)
        kv, _ = kv_cache.update_and_fetch(kv, _zero_values(B, L, kv.dtype))
        root_values(kv_cache)
        if hasattr(kv, "materialize"):
            if getattr(kv_cache, "is_paged_window", False):
                vsp = int(kv_cache.valid_start_pos)
                ret_len = (
                    min(max(0, prev_off - vsp), int(kv_cache.max_size) - 1) + L
                )
                return kv, max(vsp, int(kv_cache.offset) - ret_len)
            return kv, 0
        return kv, kv_cache.offset - kv.shape[2]

    def _select(self, x, qr, kv_cache, pool_cache, offset: int, pos=None,
                stored=None):
        """The indexer's selection, None where it does not bind."""
        sel = None
        scored = False
        if self.indexer is not None:
            sel = self.indexer(x, qr, pool_cache, offset, pos, stored)
            # The indexer returns a selection only from a score of its pool,
            # and the score reads the pool only if the selection is kept or
            # used: GMLX_HY4_SPARSE_DISABLE drops it unread.
            scored = sel is not None and (self.keep_sel
                                          or not _sparse_disabled())
            if self.keep_sel:
                object.__setattr__(self, "last_sel", sel)
            if _sparse_disabled():
                sel = None
        if kv_cache is not None and pool_cache is not None and not scored:
            _keep_writes(kv_cache, pool_cache)
        return sel

    def middle(self, x, cache, qr, kv, q_rows, stored=None, pos=None):
        """The part of a call on the row kernels that reads the cache
        offset: the key rows' append, the indexer's pool and selection,
        and the sparse kernel, whose output at the latent width it returns
        for ``epilogue``. ``kv`` and ``q_rows`` are ``rows``'s, ``stored``
        the indexer's ``store`` where the caller built it."""
        kv_cache, pool_cache = split_cache(cache)
        if kv_cache is not None and hasattr(kv_cache, "sync_pending_offset"):
            kv_cache.sync_pending_offset()
        if pool_cache is not None and hasattr(pool_cache, "sync_pending_offset"):
            pool_cache.sync_pending_offset()
        offset = kv_cache.offset if kv_cache is not None else 0
        kv, base = self._store_rows(kv, kv_cache)
        sel = self._select(x, qr, kv_cache, pool_cache, offset, pos, stored)
        return self._step_raw(q_rows, kv, sel, offset, base)

    def _close(self, out: mx.array, x: mx.array) -> mx.array:
        B, L, _ = x.shape
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        out = _gated(out, self.attn_gate(x))
        return self.post_norm(self.o_proj(out))

    def epilogue(self, raw: mx.array, x: mx.array) -> mx.array:
        """The call's output from ``middle``'s."""
        return self._close(self.unembed_out(raw), x)

    def _batch_step(self, x, qr, q_flat, compressed, kv_cache, pool_cache,
                    rows, pos):
        """A decode step of a batch, one token a row, before ``_close``.
        ``rows`` is ``batch_rows(kv_cache)``. Each row reads what it reads
        alone: its window from its own first column, and the pools its
        indexer picks, shifted past its left padding. A row whose
        selection does not bind reads its window alone, as it does alone.
        ``pos`` is the rows' rope positions where one is past an image
        (``positions.RowPositions``)."""
        B, L, _ = x.shape
        if L != 1:
            raise BatchWidthError(
                f"hy_v4_flash: a batch of {B} rows takes one token a row, "
                f"not {L}")
        positions, pads = rows
        # The rope's positions, each row's walk past an image moved on.
        rope_at = tuple(positions if pos is None else pos.at)
        kernel = _kq_tail_kernel("sdpa_sparse_decode")
        kq = self._kq_ok(kernel, q_flat)
        kv = q_rows = q_nope = q_pe = None
        if self.rows_ok(q_flat, compressed, rope_at):
            # The key row and the query rows on the row kernels, each row
            # at its own position: the bits of the row's step alone.
            kv, q_rows = self.rows(q_flat, compressed,
                                   row_kernels.batch_positions(rope_at),
                                   each=True)
        if q_rows is None or not kq:
            # The query's halves apart, its rope half rotated by the ops,
            # for the ops' attention or the kernel's query built here.
            q_nope, q_pe = self._q_parts(q_flat)
            q_pe = self.rope(q_pe, mx.array(rope_at))
        if kv is None:
            compressed, k_pe = mx.split(
                compressed, [self.kv_lora_rank], axis=-1)
            k_pe = k_pe.reshape(B, 1, 1, self.qk_rope_head_dim)
            latent = mx.expand_dims(self.kv_a_layernorm(compressed), axis=1)
            k_pe = self.rope(k_pe, mx.array(rope_at))
            kv = mx.concatenate([latent, k_pe], axis=-1)
            if kv.dtype != q_nope.dtype:
                kv = kv.astype(q_nope.dtype)
        # A rolling cache's rows sit in ring order; its mask, built before
        # the append, marks each row's window in that order.
        ring = isinstance(kv_cache, BatchRotatingKVCache)
        ring_mask = (_ring_mask(kv_cache, self.window, positions)
                     if ring else None)
        kv, _ = kv_cache.update_and_fetch(kv, _zero_values(B, 1, kv.dtype))
        root_values(kv_cache)

        sel, binds = None, [False] * B
        if self.indexer is not None:
            sel, binds = self.indexer.select_rows(
                x, qr, pool_cache, positions, pos=pos)
            if self.keep_sel:
                object.__setattr__(self, "last_sel", sel)
            if _sparse_disabled():
                sel = None
            if sel is None:
                _keep_writes(kv_cache, pool_cache)

        is_paged_view = hasattr(kv, "materialize")
        if (
            is_paged_view
            and not self.window
            and kq
            and sel is not None
            and all(binds)
            and not ring
            and not getattr(kv_cache, "is_paged_window", False)
            and getattr(kv_cache, "is_paged_batch", False)
        ):
            pool_kernel = _kq_tail_kernel("sdpa_sparse_decode_pool")
            p_rows = kv_cache.rows
            streams_c = kv_cache.pool.layer_streams(kv_cache.layer_idx)
            q_cand = (
                q_rows
                if q_rows is not None
                else mx.concatenate([self.embed_q(q_nope), q_pe], axis=-1)
            )
            if (
                pool_kernel is not None
                and all(
                    not r._dense_fallback and r.lease.admitted for r in p_rows
                )
                and streams_c is not None
                and len(streams_c) >= 1
                and streams_c[0].dtype in (mx.float16, mx.bfloat16)
                and streams_c[0].dtype == q_cand.dtype
            ):
                r = self.kpool
                q = q_cand
                g_idx_rows = []
                w_mask_rows = []
                for p in positions:
                    g0 = (p // r) * r
                    row_ids = [g0 + j if g0 + j <= p else -1 for j in range(r)]
                    g_idx_rows.append(row_ids)
                    w_mask_rows.append([rid >= 0 for rid in row_ids])
                g_idx = mx.array(g_idx_rows, dtype=mx.int32)
                w_mask = mx.array(w_mask_rows, dtype=mx.bool_)[:, None, :]
                leases = [row_c.lease for row_c in p_rows]
                row_lens = [int(row_c.offset) for row_c in p_rows]
                (win,) = kv_cache.pool.gather_rows_layer(
                    leases, kv_cache.layer_idx, g_idx, row_lens, stream_indices=(0,)
                )
                idx = self._batch_picked(sel, positions, binds, (0,) * B)
                ref, max_rows = kv_cache.pool.make_sdpa_pool_ref(
                    leases, kv_cache.layer_idx, row_lens, stream_indices=(0,)
                )
                return self.unembed_out(
                    pool_kernel(
                        q,
                        win,
                        ref,
                        idx,
                        self.scale,
                        sinks=self._sinks_as(q.dtype),
                        win_mask=w_mask,
                        score_tail=64,
                        pool_stream_idx=0,
                        max_pool_rows=max_rows,
                    )
                )

        if is_paged_view:
            kv = kv.materialize()
        S = kv.shape[2]
        if getattr(kv_cache, "is_paged_window", False) and getattr(
            kv_cache, "is_paged_batch", False
        ):
            lo = 0
            sk_rp = (
                None
                if is_paged_view
                else getattr(kv_cache, "_skipped_right_pad", None)
            )
            w_starts = []
            w_ends = []
            for bi, row_c in enumerate(kv_cache.rows):
                rpad_b = (
                    int(sk_rp[bi])
                    if sk_rp is not None and bi < len(sk_rp)
                    else 0
                )
                end_b = max(0, S - rpad_b)
                m_b = min(int(row_c.size()), end_b)
                w_starts.append(end_b - m_b)
                w_ends.append(end_b - 1)
            win_mask = _batch_window_mask(
                0,
                S,
                tuple(w_starts),
                tuple(w_ends),
            )
            idx = None
        else:
            if ring:
                lo, win_mask = 0, ring_mask
            else:
                lo, win_mask = self._batch_window(positions, pads, sel, binds, S)
            idx = (self._batch_picked(sel, positions, binds, pads)
                   if sel is not None else None)
        win = kv[:, :, lo:] if lo else kv

        if kq:
            q = (q_rows if q_rows is not None
                 else mx.concatenate([self.embed_q(q_nope), q_pe], axis=-1))
            if sel is None:
                pool, idx = win[:, 0, :1], _no_rows(B, 1)
            else:
                pool = kv[:, 0]
            return self.unembed_out(kernel(
                q, win, pool, idx, self.scale, sinks=self._sinks_as(q.dtype),
                win_mask=win_mask, score_tail=64))

        # Ops: one mask over every cache row, the window's and the picked.
        mask = mx.pad(win_mask, [(0, 0), (0, 0), (lo, 0)]) if lo else win_mask
        if sel is not None:
            at_col = mx.where(idx < 0, S, idx)
            picked = mx.zeros((B, 1, S + 1), dtype=mx.bool_)
            picked = mx.put_along_axis(picked, at_col, mx.array(True), axis=-1)
            mask = mask | picked[..., :S]
        latent, k_pe = mx.split(kv, [self.kv_lora_rank], axis=-1)
        return self._attend(q_nope, q_pe, latent, k_pe, mask[:, None])

    def _batch_window(self, positions, pads, sel, binds, S: int):
        """``(lo, mask)``: the first cache column any row of a decode
        batch reads in the window, and each row's window from there
        [B, 1, S - lo]. A rolling layer's row reads its last ``window``
        keys; on a full layer, a row whose selection binds reads its own
        group, and one whose does not (picks of -1) its whole context, as
        alone. Each starts past its left padding."""
        r = self.kpool
        starts = []
        for b, p in enumerate(positions):
            if self.window:
                s = max(0, p + 1 - self.window)
            elif sel is not None:
                s = p // r * r if binds[b] else 0
            else:
                s = 0
            starts.append(s + pads[b])
        lo = min(starts)
        return lo, _batch_window_mask(
            lo, S - lo, tuple(starts),
            tuple(p + d for p, d in zip(positions, pads)))

    def _batch_picked(self, sel, positions, binds, pads) -> mx.array:
        """The cache columns [B, 1, select_k * kpool] of the pools each row
        of a decode batch picks, past its left padding; -1 for a pick of
        none."""
        r = self.kpool
        if row_kernels.picked_batch_eligible(sel):
            return row_kernels.picked_rows_batch(
                sel, *_batch_groups(positions, tuple(binds), pads, r), r)
        B = sel.shape[0]
        idx = sel[..., None] * r + _row_offsets(r)
        if any(pads):
            idx = idx + mx.array(pads)[:, None, None, None]
        idx = mx.where(sel[..., None] < 0, -1, idx)
        return idx.reshape(B, 1, -1).astype(mx.int32)

    def front(self, x: mx.array, offset: int):
        """``(qr, kv, q_rows)``: what a call of one sequence at cache
        offset ``offset`` builds before it reads the cache, as ``__call__``
        builds it, for ``__call__``'s ``front``. None where the call does
        not take the row kernels."""
        qr, q_flat, compressed = self.project(x)
        if not self.rows_ok(q_flat, compressed, offset):
            return None
        kv, q_rows = self.rows(q_flat, compressed, offset)
        return qr, kv, q_rows

    def __call__(self, x: mx.array, cache: Optional[Any] = None,
                 pos=None, front=None) -> mx.array:
        """``pos`` is the call's rope positions where they are not its
        slots (``positions.RopePositions``). Everything but the rope stays
        on slots. ``front`` is ``self.front``'s for this call, built
        ahead."""
        if front is not None:
            return self.epilogue(
                self.middle(x, cache, *front, pos=pos), x)
        B, L, _ = x.shape
        qr, q_flat, compressed = self.project(x)
        kv_cache, pool_cache = split_cache(cache)
        if kv_cache is not None and hasattr(kv_cache, "sync_pending_offset"):
            kv_cache.sync_pending_offset()
        if pool_cache is not None and hasattr(pool_cache, "sync_pending_offset"):
            pool_cache.sync_pending_offset()
        rows = batch_rows(kv_cache)
        if rows is not None:
            return self._close(
                self._batch_step(x, qr, q_flat, compressed, kv_cache,
                                 pool_cache, rows, pos), x)
        offset = kv_cache.offset if kv_cache is not None else 0
        # Where the rope starts: the slot, or the text position after an
        # image. None for rows that hold image slots.
        rope_at_0 = offset if pos is None else pos.start
        # One row per key, the latent then its rope half, so a kernel reads
        # both in place.
        if self.rows_ok(q_flat, compressed, rope_at_0):
            # A decode step: the key row and the query rows, a kernel each.
            kv, q_rows = self.rows(q_flat, compressed, rope_at_0)
            return self.epilogue(
                self.middle(x, cache, qr, kv, q_rows, pos=pos), x)

        q_nope, q_pe = self._q_parts(q_flat)
        compressed, k_pe = mx.split(compressed, [self.kv_lora_rank], axis=-1)
        k_pe = k_pe.reshape(
            B, L, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
        latent = mx.expand_dims(self.kv_a_layernorm(compressed), axis=1)
        if rope_at_0 is not None:
            q_pe = self.rope(q_pe, rope_at_0)
            k_pe = self.rope(k_pe, rope_at_0)
        else:
            q_pe = rope_at(q_pe, pos.rows, self.rope_theta)
            k_pe = rope_at(k_pe, pos.rows, self.rope_theta)
        kv = mx.concatenate([latent, k_pe], axis=-1)
        if kv.dtype != q_nope.dtype:
            # A float32 graph: kq's matmuls hand back 16-bit rows, so
            # the attention runs at their width.
            kv = kv.astype(q_nope.dtype)
        kv_new = kv
        kv, base = self._store_rows(kv, kv_cache)
        sel = self._select(x, qr, kv_cache, pool_cache, offset, pos)

        out = None
        if L <= _GATHER_MAX_L:
            out = self._step_kq(q_nope, q_pe, kv, sel, offset, base)
        elif sel is not None:
            out = self._sparse_prefill_kq(
                q_nope, q_pe, kv, sel, offset, kv_new=kv_new
            )
        if out is None:
            if hasattr(kv, "materialize"):
                kv = kv.materialize()
            S = kv.shape[2]
            latent, k_pe = mx.split(kv, [self.kv_lora_rank], axis=-1)
        if out is not None:
            pass
        elif self.window:
            # Sliding window: a query sees itself and the window - 1 keys
            # before it. One query over a rolled cache reads every row it
            # is handed, in whatever order the ring holds them.
            start = max(0, offset + 1 - self.window, base)
            lo = start - base
            if lo:
                latent, k_pe = latent[:, :, lo:], k_pe[:, :, lo:]
            out = self._window_prefill(q_nope, q_pe, latent, k_pe)
            if out is None:
                mask = None
                if L > 1:
                    q_pos = offset + mx.arange(L)[:, None]
                    key_pos = start + mx.arange(S - lo)
                    mask = ((key_pos <= q_pos)
                            & (key_pos > q_pos - self.window))
                    mask = mask[None, None]
                out = self._attend(q_nope, q_pe, latent, k_pe, mask)
        elif sel is not None and L <= _GATHER_MAX_L:
            # Sparse decode: gather each query's keys and attend those.
            outs = []
            for j in range(L):
                tok, keep = self._sparse_keys(sel[:, j], offset + j, B)
                lat_g = mx.take_along_axis(
                    latent[:, 0], tok[..., None], axis=1)[:, None]
                pe_g = mx.take_along_axis(
                    k_pe[:, 0], tok[..., None], axis=1)[:, None]
                outs.append(self._attend(
                    q_nope[:, :, j:j + 1], q_pe[:, :, j:j + 1], lat_g, pe_g,
                    keep[:, None, None, :]))
            out = outs[0] if L == 1 else mx.concatenate(outs, axis=2)
        elif sel is not None:
            out = self._sparse_prefill(q_nope, q_pe, latent, k_pe, sel, offset)
        else:
            mask = None
            if L > 1:
                q_pos = offset + mx.arange(L)[:, None]
                mask = (mx.arange(S) <= q_pos)[None, None]
            out = self._attend(q_nope, q_pe, latent, k_pe, mask)

        return self._close(out, x)


class HyV4FlashKVCache(HyV4KVCache):
    """The key rows of one layer, appended in place. A slice write copies
    the whole buffer whenever the step before still holds it, which is
    every step of a pipelined decode: a copy of the cache per layer per
    token, growing with depth. Rows at or past the offset are never
    handed out, which is what the in-place append needs
    (gmlx/cache/kv_append.py).

    A decode batch merges it into a ``BatchKVCache``, which the attention
    reads row by row (``HyV4FlashAttention._batch_step``)."""

    _kv_routed = True
    _kv_grid = True
    # A decode batch reads a BatchKVCache row by row, where Hy4's rows
    # join whole (BatchHyV4KVCache). A lift keeps the padded class, and a
    # full layer's list merges member by member.
    merge_entries = None
    row_batch_merge = False

    @classmethod
    def merge(cls, caches, prefix_lens=None):
        if prefix_lens is not None:
            return None
        return BatchKVCache.merge(caches)


def split_cache(cache):
    """``(latent_cache, pool_cache)`` for one layer's cache entry. A layer
    with an indexer holds a ``CacheList``; the first engram layer's list
    also ends with the token history, which is not returned here."""
    if cache is None:
        return None, None
    inner = getattr(cache, "caches", None)
    if inner is None:
        return cache, None
    pool = next((c for c in inner[1:]
                 if isinstance(c, (DS4PoolingCache, DS4BatchPoolingCache))),
                None)
    return inner[0], pool


# MoE


def _fused_pairs(args) -> int:
    """The (row, expert) pair count from which a call leaves the decode
    kernels for the sorted route. The decode kernels are faster up to the
    widest MTP verify, which at 16 experts a token passes the 64 pairs
    other models switch at."""
    return max(64, int(args.num_experts_per_tok) * MTP_UNDO_WIDTH + 1)


class HyV4FlashMoEGate(nn.Module):
    """Sigmoid router over the full-width input: the correction bias steers
    selection only, weights are the unbiased scores, renormalized then
    scaled."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.n_routed_experts = args.n_routed_experts
        self.routed_scaling_factor = args.routed_scaling_factor
        self.norm_topk_prob = args.norm_topk_prob
        self.weight = mx.zeros(
            (args.n_routed_experts, args.hidden_size), dtype=mx.float32)
        self.e_score_correction_bias = mx.zeros(
            (args.n_routed_experts,), dtype=mx.float32)
        self._fused_pairs = _fused_pairs(args)

    def __call__(self, x: mx.array):
        if not self.training and row_kernels.batch_router_eligible(
                x, self.weight):
            logits = row_kernels.router_logits(x, self.weight)
        else:
            logits = x.astype(mx.float32) @ self.weight.T
        t = logits.size // self.n_routed_experts
        kernel = _kq_router_kernel()
        # The kernel has no backward and no CPU form.
        if (kernel is not None and t * self.top_k < self._fused_pairs
                and not self.training
                and mx.default_device().type == mx.DeviceType.gpu
                and env_bool("GMLX_HY4_KQ_ROUTER", True)):
            # A decode step: score, pick, renormalize and scale in one
            # dispatch. Ties at the boundary go to the lower index here
            # and by argpartition order below; fp32 scores make them rare.
            inds, weights = kernel(
                logits.reshape(t, self.n_routed_experts),
                self.top_k,
                self.norm_topk_prob,
                shared_gate=False,
                bias=self.e_score_correction_bias,
                scoring="sigmoid",
                scale=self.routed_scaling_factor,
            )
            shp = logits.shape[:-1]
            return (inds.reshape(*shp, self.top_k),
                    weights.reshape(*shp, self.top_k))
        return _expert_select(
            logits,
            self.e_score_correction_bias,
            self.top_k,
            self.routed_scaling_factor,
            self.norm_topk_prob,
            "sigmoid",
        )


class HyV4FlashMoE(nn.Module):
    """Routed experts at the latent width, plus a full-width shared
    expert. Only the routed experts are clamped."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        latent = args.moe_latent_size or args.hidden_size
        self.gate = HyV4FlashMoEGate(args)
        if args.moe_latent_size:
            self.routed_down = nn.Linear(args.hidden_size, latent, bias=False)
            self.routed_up = nn.Linear(latent, args.hidden_size, bias=False)
        self.switch_mlp = SwitchGLU(
            latent,
            args.moe_intermediate_size,
            args.n_routed_experts,
            activation=LimitedSwiGLU(args.swiglu_limit),
        )
        self.shared_experts = HyV4MLP(
            args, args.moe_intermediate_size * args.n_shared_experts)
        # Read by the fused class the loader installs on the experts.
        self.switch_mlp._kq_fused_pairs = _fused_pairs(args)

    def __call__(self, x: mx.array) -> mx.array:
        y, shared = self.parts(x)
        return y + shared

    def parts(self, x: mx.array):
        """The routed experts' output and the shared expert's, unadded."""
        inds, scores = self.gate(x)
        xr = self.routed_down(x) if "routed_down" in self else x
        if getattr(self.switch_mlp, "_kq_mix_scores", False):
            y = self.switch_mlp(xr, inds, scores)
        else:
            y = self.switch_mlp(xr, inds)
            if y.ndim == scores.ndim + 1:
                y = (y * scores[..., None].astype(y.dtype)).sum(-2)
        if "routed_up" in self:
            y = self.routed_up(y)
        return y, self.shared_experts(x)


# The MoE block's own call as defined here: a call wrapped or replaced
# later, on the class or a subclass, is not this one and runs whole.
_MOE_CALL = HyV4FlashMoE.__call__


def ffn_out(mlp, norm, x: mx.array, resid=None) -> mx.array:
    """``[resid +] norm(mlp(x))``; a ``HyV4FlashMoE`` (its own call, not a
    swapped one) adds its routed and shared outputs in the norm's
    dispatch, with the ops' bits (``norm_kernels.add_norm``)."""
    if type(mlp).__call__ is _MOE_CALL:
        return norm_kernels.add_norm(norm, *mlp.parts(x), resid=resid)
    if resid is None:
        return norm(mlp(x))
    return norm_kernels.add_norm(norm, mlp(x), resid=resid)


# Trunk


class HyV4FlashDecoderLayer(nn.Module):
    """Two iHC cycles per block, each sublayer followed by its own norm."""

    _gmlx_checkpoint_refusal = (
        "the model forward calls layer.body directly with cross-layer pending "
        "state, bypassing layer.__call__"
    )

    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.self_attn = HyV4FlashAttention(args, layer_idx)
        self.mlp = (
            HyV4MLP(args) if layer_idx < args.first_k_dense_replace
            else HyV4FlashMoE(args))
        self.input_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps)
        self.ffn_post_norm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps)
        self.attn_hc = IndependentHyperConnection(args)
        self.ffn_hc = IndependentHyperConnection(args)
        self.engram = None
        self.engram_slot = None

    def __call__(self, h: mx.array, cache: Optional[Any] = None,
                 pos=None) -> mx.array:
        return self.close(self.body(h, None, cache, pos))

    def body(self, h: mx.array, pending, cache: Optional[Any] = None,
             pos=None, first=None):
        """The block up to its last expand, which it hands back unapplied
        as ``(y, streams, post)``. ``pending`` is the layer before's, and
        ``h`` is unused then: each expand runs in the dispatch of the
        collapse after it. ``first`` is ``(x, post, front)``, the mix and
        the attention's front of ``h`` built ahead (``head_start``)."""
        if first is not None:
            x, post, front = first
            return self.tail(
                self.self_attn(x, cache=cache, pos=pos, front=front), h, post)
        if pending is None:
            x, post = self.attn_hc.pre_norm(h, self.input_layernorm)
        else:
            h, x, post = self.attn_hc.expand_pre_norm(
                *pending, self.input_layernorm)
        return self.tail(self.self_attn(x, cache=cache, pos=pos), h, post)

    def tail(self, a: mx.array, h: mx.array, post: mx.array):
        """``body`` from the attention's output ``a``, with the streams
        and ``post`` of the attention's mix."""
        h, x, post = self.ffn_hc.expand_pre_norm(
            a, h, post, self.post_attention_layernorm)
        return ffn_out(self.mlp, self.ffn_post_norm, x), h, post

    def close(self, pending) -> mx.array:
        """The streams after a ``body``'s last expand."""
        return self.ffn_hc.expand(*pending)

    def close_head(self, pending, head, norm) -> mx.array:
        """``norm(head(self.close(pending)))``: the trunk's output, the
        head's mix in the close's dispatches where the kernels apply."""
        return self.ffn_hc.expand_head(*pending, head, norm)


class _HeadStart(NamedTuple):
    """A call's top and layer 0's front, built ahead (``head_start``)."""
    inputs: mx.array
    offset: int
    history: Any
    new_history: Any
    rows: Any
    live: Any
    h: mx.array
    first: tuple


class HyV4FlashModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [HyV4FlashDecoderLayer(args, i)
                       for i in range(args.num_hidden_layers)]
        self.hc_head = HyperHead(args)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.engram_hash = None
        self.engram_embed = None
        if args.engram_layer_ids:
            self.engram_hash = EngramHash(args)
            # One table holds every engram layer's buckets.
            self.engram_embed = EngramTable(
                args.engram_table_rows, args.engram_head_dim)
            for slot, layer_id in enumerate(args.engram_layer_ids):
                self.layers[layer_id].engram = Engram(args)
                self.layers[layer_id].engram_slot = slot
        # Called as tap(layer, cache entry, attention) after each layer:
        # the DFly2 drafter reads its paired layers' keys and selections.
        self.layer_tap = None

    def _history_slot(self, cache):
        """The engram token history, held on the first engram layer."""
        ids = self.args.engram_layer_ids
        if not ids or cache is None or cache[ids[0]] is None:
            return None
        inner = getattr(cache[ids[0]], "caches", None)
        if inner is None:
            return None
        member = inner[-1]
        return member if isinstance(member, ArraysCache) else None

    def plan_rows_ahead(self, next_ids: mx.array, n: int) -> None:
        """``next_ids`` [B, T] follow the ``n`` tokens of the next call.
        That call starts their table reads behind its own, so a prefill
        chunk finds the rows of its first engram layer read."""
        object.__setattr__(self, "_rows_plan", (int(n), next_ids))

    def rows_ahead(self, inputs: mx.array, history: mx.array):
        """The row ids of the planned call after this one, which runs
        ``inputs`` and leaves ``history``, or None. Takes the plan."""
        plan = self.__dict__.pop("_rows_plan", None)
        if plan is None:
            return None
        n, next_ids = plan
        if inputs.shape[1] != n or next_ids.shape[0] != inputs.shape[0]:
            return None
        return self.engram_hash(next_ids, history)[0]

    def _hold_rows_ahead(self, inputs: mx.array, history: mx.array) -> None:
        hold = getattr(self.engram_embed, "hold_ahead", None)
        if hold is None:
            self.__dict__.pop("_rows_plan", None)
            return
        ahead = self.rows_ahead(inputs, history)
        if ahead is not None:
            hold(ahead)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[List[Any]] = None,
        input_embeddings: Optional[mx.array] = None,
        slot_kinds: Optional[List[int]] = None,
    ) -> mx.array:
        """``slot_kinds`` is each row's kind where the call holds image
        slots (``positions``): TEXT, or an image kind on a row whose
        embedding is an image's. ``inputs`` holds the image pad token's
        id there. An image slot is rotated at its (t, h, w), takes no
        engram write, and is hashed as the pad token by the n-grams of
        the tokens after it, as the reference does."""
        heads = self.__dict__.pop("_head_starts", None)
        if (heads and cache is not None and input_embeddings is None
                and slot_kinds is None):
            head = next((x for x in heads if x.inputs is inputs), None)
            out = (self._take_head(head, cache) if head is not None
                   else None)
            if out is not None:
                return out
        have_cache = cache is not None
        if cache is None:
            cache = [None] * len(self.layers)

        slot = self._history_slot(cache)
        # A decode batch's row positions, None for one sequence.
        at = stamp_rows(cache) if have_cache else None
        pos = None
        image_pos = not env_bool("GMLX_HY4_IMAGE_POS_1D", False)
        if at is not None:
            if slot_kinds is not None:
                raise BatchWidthError(
                    "hy_v4_flash: a decode batch takes text rows")
            if inputs.shape[1] != 1:
                # Before the engram history and the rows' image walk move.
                raise BatchWidthError(
                    f"hy_v4_flash: a batch of {inputs.shape[0]} rows takes "
                    f"one token a row, not {inputs.shape[1]}")
            if image_pos:
                pos = rope_positions.plan_rows(
                    slot, at, max(int(self.args.index_kpool) - 1, 0))
        elif ((slot_kinds is not None or rope_positions.active(slot))
                and image_pos):
            kv_cache, _ = split_cache(cache[0])
            if have_cache and slot is None:
                raise ValueError(
                    "hy_v4_flash: image slots need the engram history "
                    "cache to carry their positions")
            pos = rope_positions.plan(
                slot, slot_kinds,
                kv_cache.offset if kv_cache is not None else 0,
                inputs.shape[1], max(int(self.args.index_kpool) - 1, 0))

        rows = live = None
        if self.engram_hash is not None:
            history = slot[0] if slot is not None else None
            row_ids, live, new_history = self.engram_hash(inputs, history)
            if slot_kinds is not None:
                live = live & mx.array(
                    [k == rope_positions.TEXT for k in slot_kinds])[None]
            if slot is not None:
                slot[0] = new_history
            # A file-backed table reads its rows off-thread from here on,
            # under the layers that run before their engram.
            pf = getattr(self.engram_embed, "prefetch", None)
            if pf is not None:
                pf(row_ids)
            if live is not None:
                rows = _slot_rows(self.engram_embed, row_ids)
            self._hold_rows_ahead(inputs, new_history)

        if input_embeddings is not None:
            h = input_embeddings
        else:
            h = self.embed_tokens(inputs)
        # hc_mult exact copies of the embedding.
        h = mx.contiguous(mx.broadcast_to(
            h[:, :, None, :],
            (h.shape[0], h.shape[1], self.args.hc_mult, h.shape[2])))

        from gmlx.tune.capture import capture_active

        if (pos is None and at is None and have_cache and _records.enabled()
                and not capture_active()):
            out = _records.run(self, h, cache, rows, live)
            if out is not None:
                return out
        return self.run_layers(h, cache, pos, rows, live)

    def _head_ok(self, cache, slot) -> bool:
        """Whether a call of text rows on ``cache`` takes the walk a head
        start resumes: one sequence, rope on its slots, records off, layer
        0 with no engram, the engram table in memory and no rows planned
        ahead."""
        table = self.engram_embed
        return not (
            self.training or _records.enabled()
            or self.layers[0].engram is not None
            or "_rows_plan" in self.__dict__
            or getattr(table, "prefetch", None) is not None
            or getattr(table, "rows_by_slot", None) is not None
            or any(isinstance(getattr(split_cache(c)[0], "left_padding",
                                      None), mx.array)
                   for c in cache if c is not None)
            or (rope_positions.active(slot)
                and not env_bool("GMLX_HY4_IMAGE_POS_1D", False)))

    def head_start(self, inputs: mx.array, cache) -> bool:
        """Builds the top of a call on ``inputs`` (text rows) and layer
        0's mix and attention front now, changing no state: the call on
        this ``inputs`` array takes them up while the cache and the engram
        history are as they were here, and resumes at layer 0's cache
        reads. Any call drops the head starts it does not take. False
        where the call would walk another way."""
        slot = self._history_slot(cache)
        kv0, _ = split_cache(cache[0])
        if kv0 is None or not self._head_ok(cache, slot):
            return False
        history = slot[0] if slot is not None else None
        rows = live = new_history = None
        if self.engram_hash is not None:
            row_ids, live, new_history = self.engram_hash(inputs, history)
            if live is not None:
                rows = _slot_rows(self.engram_embed, row_ids)
        h = self.embed_tokens(inputs)
        h = mx.contiguous(mx.broadcast_to(
            h[:, :, None, :],
            (h.shape[0], h.shape[1], self.args.hc_mult, h.shape[2])))
        layer = self.layers[0]
        x, post = layer.attn_hc.pre_norm(h, layer.input_layernorm)
        front = layer.self_attn.front(x, kv0.offset)
        if front is None:
            return False
        self.__dict__.setdefault("_head_starts", []).append(_HeadStart(
            inputs, kv0.offset, history, new_history, rows, live, h,
            (x, post, front)))
        return True

    def drop_head_starts(self) -> None:
        """Release the head starts no call took up: the request ended."""
        self.__dict__.pop("_head_starts", None)

    def _take_head(self, head, cache):
        """The call's output from ``head`` (``head_start``), or None where
        the cache or the engram history moved since, or the call would
        now walk another way."""
        slot = self._history_slot(cache)
        kv0, _ = split_cache(cache[0])
        if (kv0 is None or kv0.offset != head.offset
                or (slot[0] if slot is not None else None) is not head.history
                or not self._head_ok(cache, slot)
                or stamp_rows(cache) is not None):
            return None
        if slot is not None and self.engram_hash is not None:
            slot[0] = head.new_history
        return self.run_layers(head.h, cache, None, head.rows, head.live,
                               first=head.first)

    def run_layers(self, h, cache, pos, rows, live, start: int = 0,
                   pending=None, entered: bool = False,
                   first=None) -> mx.array:
        """The layers from ``start`` and the head's mix. ``pending`` is the
        layer before's unapplied expand, else ``h`` the streams; with
        ``entered``, layer ``start``'s hook and engram already ran on
        ``h``. ``first`` is layer ``start``'s mix and attention front of
        ``h``, built ahead; dropped where the hook hands back other
        streams."""
        from gmlx.tune.capture import active_recorder

        rec = active_recorder()
        prev = self.layers[start - 1] if pending is not None else None
        tap = self.layer_tap
        hook = _VERIFY_LAYER_HOOK
        for i in range(start, len(self.layers)):
            layer, layer_cache = self.layers[i], cache[i]
            fresh = not (entered and i == start)
            if fresh and hook is not None:
                # The layer reads the last one's pending output first.
                if pending is not None:
                    pending = (hook(i, pending[0]),) + tuple(pending[1:])
                else:
                    hooked = hook(i, h)
                    if hooked is not h:
                        first = None
                    h = hooked
            if fresh and layer.engram is not None and live is not None:
                if pending is not None:
                    h, pending = prev.close(pending), None
                h = layer.engram(h, rows[layer.engram_slot], live)
                first = None
            pending, prev = layer.body(
                h, pending, layer_cache, pos,
                first=first if i == start else None), layer
            if rec is not None:
                cap_idx = layer.__dict__.get("_gmlx_capture_idx")
                if cap_idx is not None:
                    rec.record(cap_idx, layer.close(pending))
            if tap is not None:
                tap(i, layer_cache, layer.self_attn)
        if pending is not None:
            return prev.close_head(pending, self.hc_head, self.norm)
        return self.norm(self.hc_head(h))


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = HyV4FlashModel(args)
        if args.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(
                args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[List[Any]] = None,
    ) -> mx.array:
        out = self.model(inputs, cache)
        if self.lm_head is None:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    @property
    def layers(self):
        return self.model.layers

    def table_rows_ahead(self, next_ids: mx.array, n: int) -> None:
        """The tokens of the prefill chunk after the next call's ``n``
        (``table_readahead.plan_rows_ahead``)."""
        if self.model.engram_hash is not None:
            self.model.plan_rows_ahead(next_ids, n)

    def make_cache(self):
        args = self.args
        first_engram = args.engram_layer_ids[:1]
        caches = []
        roll = env_bool("GMLX_HY4_SWA_ROLL", True)
        for idx in range(args.num_hidden_layers):
            # A sliding-window layer keeps its window alone, so a long
            # context costs it nothing past that.
            slots: List[Any] = [
                RotatingKVCache(max_size=args.sliding_window)
                if roll and args.is_swa(idx) else HyV4FlashKVCache()]
            if args.has_indexer(idx):
                # The score path reads the pool in full every step, so it
                # opts out of --kv-bits packing.
                pool = DS4PoolingCache(args.index_kpool, lookback=False)
                pool.quantizable = False
                slots.append(pool)
            if idx in first_engram:
                slots.append(ArraysCache(1))
            caches.append(slots[0] if len(slots) == 1 else CacheList(*slots))
        return caches

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        n = self.args.num_hidden_layers

        def _past_trunk(k: str) -> bool:
            if not k.startswith("model.layers."):
                return False
            idx = k.split(".", 3)[2]
            return idx.isdigit() and int(idx) >= n

        weights = {k: v for k, v in weights.items() if not _past_trunk(k)}
        if self.args.tie_word_embeddings:
            weights.pop("lm_head.weight", None)
        return weights

    @property
    def cast_predicate(self):
        def predicate(path: str):
            if ".attn_hc." in path or ".ffn_hc." in path:
                return False
            if path.startswith("model.hc_head."):
                return False
            if path.endswith("self_attn.sinks"):
                return False
            if "e_score_correction_bias" in path:
                return False
            if path.endswith("mlp.gate.weight"):
                return False
            if path.endswith(("indexer.weights_proj.weight", "indexer.ape")):
                return False
            if ".engram." in path and not path.endswith("wkv.weight"):
                return False
            return True

        return predicate

    @property
    def quant_predicate(self):
        def predicate(path, _):
            if path.endswith("indexer.weights_proj"):
                return False
            if path.endswith(("indexer.wq_b", "indexer.wk",
                              "indexer.pool_value", "indexer.pool_gate")):
                return {"group_size": 64, "bits": 8}
            return True

        return predicate


def _hy4f_score_profile_for_cfg(cfg):
    kpool = int(_prefill_decay._config_value(cfg, "index_kpool") or 0)
    heads = int(_prefill_decay._config_value(cfg, "index_n_heads") or 0)
    if kpool < 2 or heads < 1:
        return None
    if (_kq_indexer_kernels() is not None
            and _kq_indexer_chunk_kernel() is not None
            and env_bool("GMLX_HY4_IDX_KQ", True)
            and mx.default_device().type == mx.DeviceType.gpu):
        return _prefill_decay.ScoreTransientProfile(
            heads=1, bytes_per_elem=4, depth_divisor=kpool)
    return _prefill_decay.ScoreTransientProfile(
        heads=heads + 1, bytes_per_elem=4, depth_divisor=kpool, rows=512)


def _prefill_score_profile(model, prompt_cache):
    """What a prefill chunk's scores hold, for the chunk sizing in
    ``prefill_decay``. No layer scores a query against the whole depth: a
    window layer sees its window, a sparse layer the keys its indexer
    picked, and the indexer one row per pool of ``index_kpool`` tokens. On
    kq's chunk kernel the head sum runs inside, so a chunk holds one
    16-bit score per query and pool, priced as fp32 for the select beside
    it. The ops path scores 512 queries at a time against every head in
    fp32. A batched pool keeps the dense model."""
    for c in _prefill_decay._walk_caches(prompt_cache):
        if isinstance(c, DS4BatchPoolingCache):
            return None
    return _hy4f_score_profile_for_cfg(getattr(model, "config", model))


def _transient_declaration(config):
    prof = _hy4f_score_profile_for_cfg(config)
    if prof is None:
        return None
    return _prefill_decay.TransientDeclaration(profile=prof)


_prefill_decay.register_score_profile("hy_v4_flash", _prefill_score_profile)
_prefill_decay.register_transient_declaration(
    "hy_v4_flash", _transient_declaration)
