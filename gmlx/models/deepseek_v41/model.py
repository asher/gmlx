"""DeepSeek-V4.1-Flash.

The V4 skeleton with three changes, all derived from the reference
``inference/model.py`` and ``inference/engram.py``:

- Engram conditional memory on a few layers. A hash of the last
  ``max_ngram_size`` token ids picks 24 rows from a per-layer table; the
  rows become one key per residual stream plus a shared value, and a
  normalized stream-key dot product gates the value into the streams.
- The hyper-connection collapse lags one sublayer. Attention collapses
  with the previous FFN's pre-mix, the FFN with this attention's, and the
  final collapse uses the last layer's. There is no collapse head.
- CSA2 attention. Every layer keeps a sliding window; layers with a
  compress ratio also read a pooled-KV stream and a top-k selection that
  a few source layers produce and the layers after them reuse.

Everything else is imported from ``gmlx.models.deepseek_v4``: the
low-rank q/o projections, the sqrt-softplus MoE, the Sinkhorn mixing and
the pooled cache.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Dict, List, Optional

import mlx.core as mx
import mlx.nn as nn
from gmlx._vendor.mlx_lm.models.base import BaseModelArgs
from gmlx._vendor.mlx_lm.models.mla import MultiLinear
from gmlx._vendor.mlx_lm.models.pipeline import PipelineMixin

import gmlx.gen.prefill_decay as _prefill_decay
from gmlx.cache.attention import (
    create_attention_mask,
    scaled_dot_product_attention,
)
from gmlx.cache.kv_cache import create_causal_mask
from gmlx.envflags import env_auto_bool
from gmlx.models.deepseek_v4 import model as _v4
from gmlx.models.deepseek_v4 import rope_kernels as _rope_kernels
from gmlx.models.deepseek_v4.cache import (
    DS4BatchPoolingCache,
    DS4PoolingCache,
    dense_pool_keys,
    pool_arrays,
    pool_rows,
)
from gmlx.models.deepseek_v4.hyper_connection import (
    HyperConnection,
    _hc_split_sinkhorn_ops,
    hc_expand,
    hc_expand_m1,
    mix_matmul,
)
from gmlx.models.deepseek_v41 import engram_kernels as _engram_kernels
from gmlx.models.deepseek_v41 import ffn_in_kernel as _ffn_in
from gmlx.models.deepseek_v41 import records as _records
from gmlx.models.deepseek_v41.engram_codec import (
    decode_rows,
    parse_row_encoding,
    row_width,
)
from gmlx.models.deepseek_v41.engram_codec import tables as engram_tables

DeepseekV4RoPE = _v4.DeepseekV4RoPE
class DeepseekV41MoE(_v4.DeepseekV4MoE):
    """The V4 MoE, plus the level-2 decode profile marks."""

    def __init__(self, config, layer_idx: int):
        super().__init__(config, layer_idx)
        self._li = layer_idx

    def __call__(self, x, input_ids, image_mask=None):
        if not _subprof_on(x.shape[1]) or self.sharding_group is not None:
            return super().__call__(x, input_ids, image_mask)
        import time

        t0 = time.perf_counter()
        inds, scores = self.gate(x, input_ids, image_mask)
        t0 = _prof_mark("f.route", self._li, (inds, scores), t0)
        y = self._routed(x, inds, scores)
        t0 = _prof_mark("f.exp", self._li, y, t0)
        y = self._with_shared(x, y, scores)
        _prof_mark("f.shexp", self._li, y, t0)
        return y


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "deepseek_v41"
    vocab_size: int = 129280
    hidden_size: int = 5120
    moe_intermediate_size: int = 2304
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    num_key_value_heads: int = 1
    n_shared_experts: int = 1
    n_routed_experts: int = 384
    routed_scaling_factor: float = 1.5
    q_lora_rank: int = 1280
    qk_rope_head_dim: int = 64
    num_experts_per_tok: int = 6
    norm_topk_prob: bool = True
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-20
    rope_theta: float = 10000.0
    rope_scaling: Optional[Dict] = None
    # Resolved rope scaling (gmlx.load.rope_scaling), present only when it
    # changes the rope.
    gmlx_rope_scaling: Optional[Dict] = None
    attention_bias: bool = False
    head_dim: int = 512
    scoring_func: str = "sqrtsoftplus"
    compress_ratios: List[int] = field(default_factory=list)
    compress_rope_theta: float = 160000.0
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    num_hash_layers: int = 0
    swiglu_limit: float = 10.0
    sliding_window: int = 128
    o_groups: int = 8
    o_lora_rank: int = 1024
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    tie_word_embeddings: bool = False
    vision_router_bias: bool = False
    media_token_ids: List[int] = field(default_factory=list)
    # Shared-stream roles, derived at conversion from tensor presence.
    kv_source_layers: List[int] = field(default_factory=list)
    index_key_layers: List[int] = field(default_factory=list)
    index_source_layers: List[int] = field(default_factory=list)
    # Two-level candidate selection; only engages past
    # candidate_topk_blocks * candidate_block_size compressed positions.
    candidate_source_layer: int = -1
    candidate_topk_blocks: int = 0
    candidate_block_size: int = 0
    # Engram tables.
    engram_layer_ids: List[int] = field(default_factory=list)
    engram_table_rows: List[int] = field(default_factory=list)
    engram_max_ngram_size: int = 4
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_id: int = 2
    engram_multipliers: List[int] = field(default_factory=list)
    engram_primes: List[int] = field(default_factory=list)
    engram_offsets: List[int] = field(default_factory=list)
    engram_token_map: Optional[List[int]] = None
    # Row byte layout, when the conversion stores the tables as raw bytes
    # rather than a GGUF quant (see engram_codec).
    engram_row_encoding: Optional[str] = None
    # One table holds every engram layer's rows, in layer order, and the
    # offsets index it; engram_table_rows then has one entry.
    engram_shared_table: bool = False
    # The conversion stores q_weight * k_weight as one gate weight.
    engram_folded_gate: bool = False
    # intermediate_size is unused: every V4.1 layer is MoE.
    intermediate_size: int = 0

    def __post_init__(self):
        n = self.num_hidden_layers
        if not self.compress_ratios:
            self.compress_ratios = [0] * n
        self.compress_ratios = list(self.compress_ratios[:n])
        if len(self.compress_ratios) != n:
            raise ValueError(
                "`compress_ratios` must have one entry per hidden layer, got "
                f"{len(self.compress_ratios)} for {n} layers."
            )
        bad = [r for r in self.compress_ratios if r not in (0, 1, 2)]
        if bad:
            raise ValueError(f"Unsupported DeepSeek-V4.1 compress ratios: {bad}")
        if not set(self.kv_source_layers) <= set(self.index_source_layers):
            raise ValueError(
                "every kv-source layer must also be an index source: it owns "
                "the index keys the later layers read"
            )
        if self.engram_layer_ids:
            n_t = len(self.engram_layer_ids)
            cols = (self.engram_max_ngram_size - 1) * self.engram_n_heads
            if len(self.engram_primes) != n_t * cols:
                raise ValueError(
                    f"{len(self.engram_primes)} engram primes for {n_t} tables "
                    f"x {cols} buckets"
                )
            want = 1 if self.engram_shared_table else n_t
            if len(self.engram_table_rows) != want:
                raise ValueError(
                    f"engram_table_rows needs {want} row count(s), one per "
                    f"engram table, got {len(self.engram_table_rows)}"
                )


def _rms(x: mx.array, eps: float) -> mx.array:
    return mx.fast.rms_norm(x, None, eps)


# Engram memory.


class EngramHash(nn.Module):
    """Table row ids for the n-grams ending at each position.

    A position is hashed as ``max_ngram_size - 1`` n-grams, each split
    over ``n_heads`` heads; every (n-gram size, head) pair owns a disjoint
    prime-sized bucket range. Ids run through a compressed token map
    first, and a look-back that crosses the start of the sequence reads
    the pad id instead.
    """

    DEAD = -1

    def __init__(self, config: ModelArgs):
        super().__init__()
        self.n_tables = len(config.engram_layer_ids)
        self.max_ngram = config.engram_max_ngram_size
        self.context_len = self.max_ngram - 1
        n_h = config.engram_n_heads
        n_ng = self.context_len
        if config.engram_token_map is None:
            raise ValueError(
                "deepseek_v41: engram_token_map is missing from the config; "
                "the hash cannot be computed without it"
            )
        self._token_map = mx.array(config.engram_token_map, dtype=mx.int64)
        self.pad_id = int(config.engram_token_map[config.engram_pad_id])
        self._multipliers = mx.array(
            config.engram_multipliers, dtype=mx.int64
        ).reshape(self.n_tables, self.max_ngram)
        self._primes = mx.array(config.engram_primes, dtype=mx.int64).reshape(
            self.n_tables, n_ng, n_h
        )
        self._offsets = mx.array(config.engram_offsets, dtype=mx.int64).reshape(
            self.n_tables, n_ng * n_h
        )

    def __call__(
        self,
        input_ids,
        history,
        token_mask=None,
        *,
        left_pad_mask=None,
        valid_lengths=None,
    ):
        """Returns ``[B, L, n_tables, cols]`` row ids and the new history.

        ``token_mask`` is False on tokens that take no part in an n-gram
        (image spans); those are marked dead, and a look-back that reaches
        one reads the pad id from there on. ``left_pad_mask`` is True on
        leading left-padding columns in a batched prefill (filled with
        ``pad_id`` so real tokens and ``new_history`` match B=1). When
        ``valid_lengths`` is given (right-padded mixed prefill), each row's
        new history ends at its valid length instead of column L."""
        B, L = input_ids.shape
        compressed = self._token_map[input_ids.astype(mx.int64)]
        if token_mask is not None:
            compressed = mx.where(token_mask, compressed, self.DEAD)
        if left_pad_mask is not None:
            compressed = mx.where(left_pad_mask, self.pad_id, compressed)
        if history is None or history.shape[0] != B:
            history = mx.full((B, self.context_len), self.pad_id, dtype=mx.int64)
        full = mx.concatenate([history, compressed], axis=1)
        if not self.context_len:
            new_history = history
        elif valid_lengths is not None:
            pos = mx.clip(valid_lengths, 0, L)[:, None] + mx.arange(
                self.context_len
            )
            new_history = mx.take_along_axis(full, pos, axis=1)
        else:
            new_history = mx.contiguous(full[:, -self.context_len:])

        # Shift s reads the token s positions back. The pad-filled history
        # covers a look-back that crosses the start of the sequence; a dead
        # token blocks that shift and every longer one.
        blocked = mx.zeros((B, L), dtype=mx.bool_)
        tokens = []
        for s in range(self.max_ngram):
            src = full[:, self.context_len - s: self.context_len - s + L]
            blocked = mx.logical_or(blocked, src == self.DEAD)
            tokens.append(mx.where(blocked, self.pad_id, src))
        tokens = mx.stack(tokens, axis=-1)

        # XOR the multiplied ids one look-back at a time, so the running
        # value after step i hashes the (i+1)-gram; each lands in its own
        # prime-sized bucket range.
        products = tokens[:, :, None, :] * self._multipliers[None, None]
        rolling = products[..., 0]
        cols = []
        for i in range(1, self.max_ngram):
            rolling = mx.bitwise_xor(rolling, products[..., i])
            cols.append(rolling[..., None] % self._primes[:, i - 1])
        ids = mx.concatenate(cols, axis=-1) + self._offsets
        return ids, new_history

    def history_after(self, history, input_ids, token_mask=None):
        """New history after feeding ``input_ids`` onto ``history``, for
        speculative rollback."""
        B = input_ids.shape[0]
        if history is None or history.shape[0] != B:
            history = mx.full((B, self.context_len), self.pad_id, dtype=mx.int64)
        if self.context_len == 0 or input_ids.shape[1] == 0:
            return history
        compressed = self._token_map[input_ids.astype(mx.int64)]
        if token_mask is not None:
            compressed = mx.where(token_mask, compressed, self.DEAD)
        full = mx.concatenate([history, compressed], axis=1)
        return mx.contiguous(full[:, -self.context_len:])


class EngramTable(nn.Embedding):
    """Row gather over one n-gram table.

    A conversion that stores rows as a GGUF quant leaves this a plain
    gather, which the loader swaps for the kquant one. A conversion that
    stores raw bytes names its layout instead, so the gather returns
    ``row_bytes`` of uint8 and the codec turns them into ``head_dim``
    values (reference ``ds4_engram_read``, which rounds to bfloat16).
    """

    def __init__(self, rows: int, head_dim: int, encoding: Optional[str] = None):
        codec = parse_row_encoding(encoding)
        super().__init__(max(int(rows), 1), row_width(head_dim, encoding))
        self.head_dim = int(head_dim)
        self._codec = codec
        if codec is not None:
            values, scales = engram_tables()
            self._value_lut = mx.array(values)
            self._scale_lut = mx.array(scales)

    def decode_gathered(self, raw: mx.array) -> mx.array:
        if self._codec is None:
            return raw
        return decode_rows(raw, self._codec, self.head_dim,
                           self._value_lut, self._scale_lut).astype(mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        return self.decode_gathered(super().__call__(x))


class Engram(nn.Module):
    """One n-gram lookup written into the residual streams, gated by how
    well it matches them."""

    def __init__(self, config: ModelArgs, table_rows: Optional[int]):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.eps = config.rms_norm_eps
        self.clamp_value = 1e-6
        cols = (config.engram_max_ngram_size - 1) * config.engram_n_heads
        # No table of its own when the model holds one shared table.
        if table_rows is not None:
            self.embed = EngramTable(table_rows, config.engram_head_dim,
                                     config.engram_row_encoding)
        self.wkv = nn.Linear(
            cols * config.engram_head_dim,
            config.hidden_size * (config.hc_mult + 1),
            bias=False,
        )
        shape = (config.hc_mult, config.hidden_size)
        if config.engram_folded_gate:
            self.gate_weight = mx.ones(shape, dtype=mx.float32)
        else:
            self.q_weight = mx.ones(shape, dtype=mx.float32)
            self.k_weight = mx.ones(shape, dtype=mx.float32)

    def __call__(self, h: mx.array, row_ids: Optional[mx.array],
                 token_mask: Optional[mx.array] = None,
                 rows: Optional[mx.array] = None) -> mx.array:
        """``rows`` are the gathered table rows, when the caller gathered
        them from a shared table; else ``row_ids`` index this layer's own."""
        if rows is None:
            rows = self.embed(row_ids)
        B, L = rows.shape[0], rows.shape[1]
        kv = self.wkv(rows.reshape(B, L, -1))
        fused = _engram_kernels.write(self, h, kv, token_mask)
        if fused is not None:
            return fused
        split = self.hc_mult * self.hidden_size
        key = kv[..., :split].astype(mx.float32).reshape(
            B, L, self.hc_mult, self.hidden_size
        )
        value = kv[..., split:].astype(mx.float32)
        if "gate_weight" in self:
            weight = self.gate_weight.astype(mx.float32)
        else:
            weight = (self.q_weight.astype(mx.float32)
                      * self.k_weight.astype(mx.float32))

        hf = h.astype(mx.float32)
        rstd = mx.rsqrt(mx.mean(mx.square(hf), axis=-1) + self.eps) * mx.rsqrt(
            mx.mean(mx.square(key), axis=-1) + self.eps
        )
        dot = (hf * weight * key).sum(axis=-1) * rstd * (self.hidden_size ** -0.5)
        # signed sqrt before the sigmoid, matching the training kernel;
        # copysign, so a +0 dot keeps the positive root
        mag = mx.sqrt(mx.maximum(mx.abs(dot), self.clamp_value))
        gate = mx.sigmoid(mx.where(dot < 0, -mag, mag))
        if token_mask is not None:
            gate = mx.where(token_mask[..., None], gate, mx.zeros_like(gate))
        return (hf + gate[..., None] * value[:, :, None, :]).astype(h.dtype)



# Shared compressed and index streams.


class SharedStreams:
    """What a source layer hands to the layers after it.

    Built fresh for every forward. Layers run in order and every source
    writes before its readers read, so one slot each is enough.
    (reference SharedAttentionRuntime)
    """

    __slots__ = (
        "pooled", "pooled_prefill", "pool_cache", "index_k", "index_keys",
        "topk", "sparse_mask", "candidates", "ratio",
    )

    def __init__(self):
        self.pooled = None
        self.pooled_prefill = None
        self.pool_cache = None
        self.index_k = None
        # The keys the decode scorer reads: index_k, or the dense buffer
        # behind it (see dense_pool_keys).
        self.index_keys = None
        self.topk = None
        self.sparse_mask = None
        self.candidates = None
        self.ratio = 0


@partial(mx.compile, shapeless=True)
def _pool_group(kv: mx.array, gate: mx.array) -> mx.array:
    weights = mx.softmax(gate.astype(mx.float32), axis=-2).astype(kv.dtype)
    return (kv * weights).sum(axis=-2)


class Compressor(nn.Module):
    """Pools ``compress_ratio`` tokens into one KV latent, before RoPE.

    Ratio 1 is a plain projection with no gate. Above that a learned
    softmax weights the tokens in each group. The latent comes back
    unrotated because the index keys derive from that form.
    (reference Compressor.forward)
    """

    def __init__(self, config: ModelArgs, compress_ratio: int):
        super().__init__()
        self.compress_ratio = compress_ratio
        self.head_dim = config.head_dim
        self.wkv = nn.Linear(config.hidden_size, config.head_dim, bias=False)
        if compress_ratio > 1:
            self.wgate = nn.Linear(config.hidden_size, config.head_dim, bias=False)
        self._kv_gate_fused = None  # wkv + wgate rows, install_gemv_row_fusion
        self.norm = nn.RMSNorm(config.head_dim, eps=config.rms_norm_eps)

    def project(self, x: mx.array):
        """Input projections of the compressor, independent of cache state."""
        if self._kv_gate_fused is not None:
            return _v4._pair_split(self._kv_gate_fused, self.head_dim, x)
        kv = self.wkv(x)
        # Ratio 1 has no gate; kv stands in for it so the cache keeps
        # the window bookkeeping its trim path needs.
        gate = self.wgate(x) if self.compress_ratio > 1 else kv
        return kv, gate

    def from_projected(
        self,
        kv: mx.array,
        gate: mx.array,
        pool_cache: Optional[DS4PoolingCache],
        offset,
    ):
        B = kv.shape[0]
        if pool_cache is None:
            usable = (kv.shape[1] // self.compress_ratio) * self.compress_ratio
            ready_kv, ready_gate, pool_base = kv[:, :usable], gate[:, :usable], offset
        else:
            ready_kv, ready_gate, pool_base = pool_cache.accumulate_windows(
                kv, gate, offset
            )
        if ready_kv.shape[1] == 0:
            return mx.zeros((B, 0, self.head_dim), dtype=kv.dtype), pool_base
        if self.compress_ratio == 1:
            return self.norm(ready_kv), pool_base
        pooled = _pool_group(
            mx.unflatten(ready_kv, 1, (-1, self.compress_ratio)),
            mx.unflatten(ready_gate, 1, (-1, self.compress_ratio)),
        )
        return self.norm(pooled), pool_base

    def __call__(self, x: mx.array, pool_cache: Optional[DS4PoolingCache], offset):
        kv, gate = self.project(x)
        return self.from_projected(kv, gate, pool_cache, offset)


class Indexer(nn.Module):
    """Keeps the ``index_topk`` best compressed positions per query.

    An index-key owner also turns its layer's unrotated latent into the
    one shared key per compressed position that every later indexer
    scores against. (reference Indexer)
    """

    def __init__(self, config: ModelArgs, layer_idx: int, owns_k: bool):
        super().__init__()
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.index_topk = config.index_topk
        self.scale = self.head_dim ** -0.5
        self.owns_k = owns_k
        self.wq_b = nn.Linear(
            config.q_lora_rank, self.n_heads * self.head_dim, bias=False
        )
        self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)
        if owns_k:
            self.wk = nn.Linear(config.head_dim, self.head_dim, bias=False)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.is_candidate_source = layer_idx == config.candidate_source_layer
        self.uses_candidates = 0 <= config.candidate_source_layer < layer_idx
        self.candidate_topk_blocks = config.candidate_topk_blocks
        self.candidate_block_size = config.candidate_block_size

    def make_keys(self, latent: mx.array, pool_rope, pool_base) -> mx.array:
        """Index keys for freshly pooled latents, rotated on the tail.
        Returned fp16 for the indexer key pool (which stays fp16 unless
        GMLX_DS41_INDEXER_KV_Q8=1 packs it to 8-bit group-32)."""
        k = self.k_norm(self.wk(latent))
        k = pool_rope(k[:, None], offset=pool_base).squeeze(1)
        return _indexer_qat(k, self.training).astype(mx.float16)

    def front(self, x, q_residual, rope, offset):
        """Cache-independent indexer projections, RoPE and QAT."""
        B, L, _ = x.shape
        q_raw = self.wq_b(q_residual).reshape(B, L, self.n_heads, self.head_dim)
        q = _rope_kernels.transpose_rope_q(q_raw, rope, offset, self.training)
        if q is None:
            q = rope(q_raw.transpose(0, 2, 1, 3), offset)
        q = _indexer_qat(q, self.training)
        weights = _v4._skinny_linear(
            self.weights_proj, x, not self.training
        ) * (self.n_heads ** -0.5)
        return q, weights

    def select(self, q, weights, index_k, pmask, offset, streams):
        """Score precomputed queries against ``index_k`` and pick top-k."""
        B, _, L, _ = q.shape
        P = index_k.shape[1]
        k = min(self.index_topk, P)
        dense = streams.index_keys
        scorer = _indexer_kernel_scorer(
            q, index_k, weights, self.scale, k,
            offset if pmask is not None else None, streams.ratio,
            dense_keys=dense if dense is not index_k else None,
        )
        if scorer is None:
            q = q.astype(mx.float32)
            keys = index_k[:, None].swapaxes(-1, -2).astype(mx.float32)
            weights = weights.astype(mx.float32).swapaxes(-1, -2)[..., None]
            floor = mx.finfo(mx.float32).min
        else:
            floor = mx.finfo(mx.float16).min
        if isinstance(pmask, mx.array):
            pmask = _ArrayPoolMask(pmask)
        source = self.is_candidate_source and self.candidate_block_size > 0
        given = (
            streams.candidates
            if self.uses_candidates and not source
            else None
        )
        if given is not None and given.shape[1] != L:
            # Prefill tail: this layer runs fewer rows than the source.
            given = given[:, given.shape[1] - L:]
        # Decode and verify width: the source publishes its candidates as a
        # position list and the layers after it score and select only those
        # rows, so their cost stops growing with the context.
        max_q = _indexer_decode_max_q()
        listed = scorer is not None and L <= max_q and _indexer_cand_ok()
        if given is not None and given.dtype != mx.bool_ and not listed:
            given = _candidate_mask(given, P)
        # Query blocks: a full-length pass holds an [heads, L, P] score
        # per layer, square in the prompt for the ratio-1 layers.
        block = _v4._prefill_block()
        block = L if not 0 < block < L else block
        tops, cands = [], []
        for qs in range(0, L, block):
            qe = min(L, qs + block)
            cb = None
            if scorer is not None and given is not None and listed:
                cb = given[:, qs:qe]
                scores = scorer(qs, qe, cb)
            elif scorer is not None:
                scores = scorer(qs, qe)
            else:
                scores = q[:, :, qs:qe] @ keys
                scores = mx.maximum(scores, 0) * self.scale
                scores = (scores * weights[:, :, qs:qe]).sum(axis=1)
            if pmask is not None:
                pm = pmask.rows(qs, qe)
                if cb is not None:
                    pm = mx.take_along_axis(
                        mx.broadcast_to(pm, (B,) + pm.shape[1:]),
                        mx.maximum(cb, 0), axis=-1,
                    )
                scores = mx.where(pm, scores, floor)
            if source:
                select = _candidate_positions if listed else _select_candidate_blocks
                cands.append(
                    select(
                        scores, self.candidate_topk_blocks,
                        self.candidate_block_size, floor,
                    )
                )
            elif given is not None and cb is None:
                scores = mx.where(given[:, qs:qe], scores, floor)
            if scorer is not None:
                top = _indexer_kernel_topk(scores, k)
                if cb is not None:
                    top = mx.take_along_axis(cb, top, axis=-1)
                tops.append(top)
            else:
                tops.append(
                    mx.argpartition(-scores, kth=k - 1, axis=-1)[..., :k]
                )
            if L > max_q and not self.training:
                # Dispatch this block before the next is built. Left lazy,
                # every block's [m, P] scores, their contiguous copies and
                # masks stay allocated until the chunk evaluates, which at
                # 8192 x 384k is 14 GB against 2.7 GB with the blocks
                # retired in turn. The dispatch does not wait.
                mx.async_eval(tops[-1], *cands[-1:])
        if source:
            streams.candidates = (
                None if any(c is None for c in cands)
                else cands[0] if len(cands) == 1
                else mx.concatenate(cands, axis=1)
            )
        return tops[0] if len(tops) == 1 else mx.concatenate(tops, axis=1)

    def __call__(self, x, q_residual, rope, index_k, pmask, offset, streams):
        q, weights = self.front(x, q_residual, rope, offset)
        return self.select(q, weights, index_k, pmask, offset, streams)


class _PoolMask:
    """Pooled-row visibility for one sequence as a rule, not a tensor: query
    row j at absolute position offset + j sees pooled row i iff
    i < (offset + j + 1) // ratio, the DS4PoolingCache.make_mask predicate.
    The indexer asks for one query block at a time, so no [L, P] mask is
    ever held for a whole chunk."""

    def __init__(self, plen: int, L: int, offset: int, ratio: int):
        self.plen, self.L, self.offset, self.ratio = plen, L, offset, ratio

    def _bound(self, qs: int, qe: int) -> mx.array:
        return mx.arange(self.offset + 1 + qs, self.offset + 1 + qe) // self.ratio

    def rows(self, qs: int, qe: int) -> mx.array:
        """[1, qe - qs, P] bool for query rows qs..qe."""
        return (mx.arange(self.plen) < self._bound(qs, qe)[:, None])[None]

    def full(self) -> mx.array:
        """[L, P] bool, the make_mask form, for the dense small-pool path."""
        return self.rows(0, self.L)[0]

    def sparse(self, topk: mx.array) -> mx.array:
        """[B, L, k] bool: the mask gathered at the selected pooled rows."""
        return topk < self._bound(0, self.L)[None, :, None]


class _ArrayPoolMask:
    """The same interface over a materialized [B, L, P] mask, which is what a
    batched pooling cache produces (per-row pool lengths and offsets)."""

    def __init__(self, mask: mx.array):
        self.mask = mask[None] if mask.ndim == 2 else mask

    def rows(self, qs: int, qe: int) -> mx.array:
        return self.mask[:, qs:qe]

    def full(self) -> mx.array:
        return self.mask

    def sparse(self, topk: mx.array) -> mx.array:
        return mx.take_along_axis(self.mask, topk, axis=2)


def _pool_mask(src, plen: int, L: int, offset, ratio: int):
    """The pooled-row mask for this call: None when every pooled row is
    visible to every query, a rule for a single sequence, an array wrapper
    for a batched cache."""
    if src is None:
        if plen == 0 or L == 1 or not isinstance(offset, int):
            return None
        return _PoolMask(plen, L, offset, ratio)
    if isinstance(offset, int) and isinstance(src, DS4PoolingCache):
        if src._plen == 0 or L == 1:
            return None
        return _PoolMask(src._plen, L, offset, src.ratio)
    m = src.make_mask(L, offset)
    return None if m is None else _ArrayPoolMask(m)


def _indexer_kernel_scorer(q, index_k, weights, scale, k, offset=None, ratio=0,
                           dense_keys=None):
    """Prefill scores through the kq indexer GEMM, dsa_indexer_scores. The
    relu, scale and head sum run in the kernel, so no [heads, L, P] score
    is materialized. fp16 operands hold the FP4-grid q and k exactly, and
    the scale folds into the per-head weights. Keys pad once to the 64-row
    tile, a query block pads per call.

    ``offset``, the absolute position of query row 0, with the pool
    ``ratio`` arms the kernel's causal tile skip. The caller's mask hides
    pooled row n from query row m once n >= (offset + m + 1) // ratio, and
    (offset + qs + 1) // ratio - 1 + m never falls under that bound, so
    the tiles past it hold only hidden scores and skip. The mask still
    decides the exact set, so pass ``offset`` only under that mask.

    On tensor-op hardware the int8 arm, dsa_indexer_scores_q, runs on the
    packed FP4 codes, bit-identical to the fp16 GEMM on the same rows.
    Returns ``score(qs, qe) -> [B, qe - qs, P]`` float16, or None to keep
    the inline fp32 path: decode widths, other geometries, no Metal, or
    GMLX_DSA_INDEXER=0. ``dense_keys`` is the dense buffer whose first
    columns are ``index_k`` (see dense_pool_keys), read at decode widths."""
    B, H, L, D = q.shape
    P = index_k.shape[1]
    if k not in (512, 2048):
        return None  # the radix select takes only these widths
    if L <= _indexer_decode_max_q():
        return _indexer_decode_scorer(q, index_k, weights, scale, offset, ratio,
                                      dense_keys)
    if (
        H not in (32, 64)
        or D != 128
        or not mx.metal.is_available()
        or mx.default_device() != mx.Device(mx.gpu)
        or not _v4._dsa_probe("indexer")
    ):
        return None
    import mlx_kquant as kq

    causal = isinstance(offset, int) and isinstance(ratio, int) and ratio >= 1
    q16 = q.astype(mx.float16)
    w16 = (weights * scale).astype(mx.float16)
    keys = index_k.astype(mx.float16)[:, None]
    pad_n = (-P) % 64
    if pad_n:
        keys = mx.concatenate(
            [keys, mx.zeros((B, 1, pad_n, D), dtype=mx.float16)], axis=2
        )
    packed = None
    if _qat_enabled() and _v4._dsa_probe("indexer_q"):
        try:
            packed = (kq.dsa_indexer_qat_pack(q16), kq.dsa_indexer_qat_pack(keys))
        except Exception as exc:  # noqa: BLE001 - permanent fallback
            _v4._dsa_disable("indexer_q", exc)

    def score(qs, qe):
        m = qe - qs
        pad_l = (-m) % 64
        wb = w16[:, qs:qe]
        if pad_l:
            wb = mx.concatenate(
                [wb, mx.zeros((B, pad_l, H), dtype=mx.float16)], axis=1
            )
        flags = (
            dict(
                causal=True,
                skip_causal_future_store=True,
                causal_q_offset=(offset + qs + 1) // ratio - 1,
            )
            if causal
            else dict(causal=False)
        )
        if packed is not None:
            (qc, qsc), (kc, ksc) = packed
            qc, qsc = qc[:, :, qs:qe], qsc[:, :, qs:qe]
            if pad_l:
                qc = mx.concatenate(
                    [qc, mx.zeros((B, H, pad_l, D), dtype=qc.dtype)], axis=2
                )
                qsc = mx.concatenate(
                    [qsc, mx.zeros((B, H, pad_l, qsc.shape[-1]), dtype=qsc.dtype)],
                    axis=2,
                )
            s = kq.dsa_indexer_scores_q(qc, qsc, kc, ksc, wb, **flags)
        else:
            qb = q16[:, :, qs:qe]
            if pad_l:
                qb = mx.concatenate(
                    [qb, mx.zeros((B, H, pad_l, D), dtype=mx.float16)], axis=2
                )
            s = kq.dsa_indexer_scores(qb, keys, wb, **flags)
        return s[:, 0, :m, :P]

    return score


def _indexer_decode_scorer(q, index_k, weights, scale, offset, ratio,
                           dense_keys=None):
    """Decode-width scores through the fused kq kernel,
    dsa_indexer_score_decode. The relu, scale and head sum run in one
    dispatch and no [heads, L, P] score is materialized. The kernel hides
    pooled row n from query row m once n >= (offset + m + 1) // ratio,
    which is the caller's pool mask, and shows every row to a lone query,
    so a step of several rows needs ``offset``. Returns
    ``score(qs, qe) -> [B, qe - qs, P]`` float16, or None to keep the
    inline fp32 path: other geometries, no Metal, or
    GMLX_DS41_INDEXER_DECODE=0. A batch step at one query scores
    ``dense_keys``, the dense buffer behind ``index_k``, and slices the
    scores back: a lone query sees every row, so the first P scores are
    the ones ``index_k`` gives, without the kernel's copy of a slice."""
    B, H, L, D = q.shape
    if (
        H not in (4, 32, 64)
        or D != 128
        or (L > 1 and not isinstance(offset, int))
        or os.environ.get("GMLX_DS41_INDEXER_DECODE", "1") == "0"
        or not mx.metal.is_available()
        or mx.default_device() != mx.Device(mx.gpu)
        or not _v4._dsa_probe("indexer")
    ):
        return None
    import mlx_kquant as kq

    if not hasattr(kq, "dsa_indexer_score_decode"):
        return None
    q16 = q.astype(mx.float16)
    P = index_k.shape[1]
    if L == 1 and dense_keys is not None and dense_keys.shape[1] > P:
        index_k = dense_keys
    keys = index_k if index_k.dtype == mx.float16 else index_k.astype(mx.float16)
    w16 = (weights * scale).astype(mx.float16)
    base = offset if isinstance(offset, int) else 0
    r = ratio if isinstance(ratio, int) and ratio >= 1 else 1

    def score(qs, qe, cand=None):
        kw = {} if cand is None else {"cand": cand}
        s = kq.dsa_indexer_score_decode(
            q16[:, :, qs:qe], keys, w16[:, qs:qe], base + qs, r, **kw
        )
        s = s[:, 0]
        return s if cand is not None or s.shape[-1] == P else s[..., :P]

    return score


_INDEXER_CAND: Dict[str, Optional[bool]] = {"on": None}
_INDEXER_MAX_Q: Dict[str, Optional[int]] = {"q": None}
_NAX_SPARSE_DECODE: Dict[str, Optional[bool]] = {"ok": None}
_NAX_SPARSE_DECODE_WARNED: set[str] = set()
_BATCH_POOL_GROW = 128
# Verify submission hook (gmlx.spec.verify_submit): enabled only when a
# drafter requests verify_one_submit in its round_levers.
_VERIFY_LAYER_HOOK = None
_VERIFY_ON_REQUEST = True


def _choose_nax_sparse_decode(
    override: Optional[bool], nax_avail: bool
) -> bool:
    """Pure decision for routing window-only and small-pool decode steps
    through ``kq.sdpa_sparse_decode``: an explicit override wins over the
    NAX hardware probe."""
    if override is not None:
        return bool(override)
    return bool(nax_avail)


def _nax_sparse_decode_override() -> Optional[bool]:
    raw = os.environ.get("GMLX_DS41_NAX_SPARSE_DECODE")
    if not raw:
        return None
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    if val in ("", "auto"):
        return None
    if raw not in _NAX_SPARSE_DECODE_WARNED:
        _NAX_SPARSE_DECODE_WARNED.add(raw)
        import warnings

        warnings.warn(
            f"GMLX_DS41_NAX_SPARSE_DECODE={raw!r} is not 0, 1 or auto; using auto",
            stacklevel=3,
        )
    return None


def _nax_sparse_decode_enabled() -> bool:
    """Whether window-only and small-pool decode steps should use
    ``kq.sdpa_sparse_decode`` (honoring GMLX_DS41_NAX_SPARSE_DECODE=1/0)."""
    override = _nax_sparse_decode_override()
    if override is not None:
        return _choose_nax_sparse_decode(override, False)
    ok = _NAX_SPARSE_DECODE["ok"]
    if ok is None:
        ok = False
        try:
            import mlx_kquant as kq

            ok = bool(hasattr(kq, "nax_available") and kq.nax_available())
        except Exception:  # noqa: BLE001
            ok = False
        _NAX_SPARSE_DECODE["ok"] = ok
    return _choose_nax_sparse_decode(None, ok)


def _nax_sparse_decode_ok(q: mx.array) -> bool:
    """Whether small-pool and window-only decode layers should route through
    kq.sdpa_sparse_decode (head_dim == 512, L <= 16, fp16/bf16). Defaults to
    NAX GPUs; GMLX_DS41_NAX_SPARSE_DECODE=1/0 forces the route on or off."""
    if (
        q.shape[-1] != 512
        or q.shape[2] > 16
        or q.dtype not in _v4._SPARSE_KERNEL_DTYPES
        or not _v4._sparse_kernel_ok()
    ):
        return False
    return _nax_sparse_decode_enabled()


def _seal_ring_own(local_cache, out: mx.array) -> None:
    """Bind an unsealed rotating-cache update to its attention output so a
    subsequent whole-layer kv_append cannot overwrite a slot before ``out``
    reads it, even across unawaited forward calls."""
    from gmlx.cache.kv_append import seal_ring_own

    seal_ring_own(local_cache, out)


def _indexer_decode_max_q() -> int:
    """Return 8 when mlx-kquant exports the ql8 decode scorer, else 4."""
    q = _INDEXER_MAX_Q["q"]
    if q is None:
        q = 4
        try:
            import mlx_kquant as kq

            if hasattr(kq, "metallib_kernels"):
                if "kq_dsa_indexer_score_decode_h32_float16_t_ql8" in kq.metallib_kernels():
                    q = 8
        except Exception:  # noqa: BLE001
            q = 4
        _INDEXER_MAX_Q["q"] = q
    return q


def _indexer_cand_ok() -> bool:
    """Whether the kq decode scorer takes a candidate list and scores the
    listed rows exactly as it scores them in place; probed once
    (GMLX_DS41_INDEXER_CAND=0 keeps the masked full-width path)."""
    on = _INDEXER_CAND["on"]
    if on is None:
        on = False
        if os.environ.get("GMLX_DS41_INDEXER_CAND", "1") != "0":
            try:
                import mlx_kquant as kq

                keys = mx.random.split(mx.random.key(9), 3)
                P = 40
                q = mx.random.normal((1, 64, 1, 128), key=keys[0]).astype(mx.float16)
                k = mx.random.normal((1, P, 128), key=keys[1]).astype(mx.float16)
                w = mx.random.normal((1, 1, 64), key=keys[2]).astype(mx.float16)
                cand = mx.array([[[5, 0, 39, -1, 40, 7, 7, 12]]], mx.int32)
                got = kq.dsa_indexer_score_decode(q, k, w, 0, 1, cand=cand)
                full = kq.dsa_indexer_score_decode(q, k, w, 0, 1)
                want = mx.where(
                    (cand >= 0) & (cand < P),
                    mx.take_along_axis(full[:, 0], mx.maximum(cand, 0), axis=-1),
                    mx.finfo(mx.float16).min,
                )
                on = bool(mx.array_equal(got[:, 0], want).item())
            except Exception:  # noqa: BLE001 - any refusal keeps the mask path
                on = False
        _INDEXER_CAND["on"] = on
    return on


def _indexer_kernel_topk(scores, k):
    """Top-k over kernel scores [B, L, P] float16 through the kq radix
    arg-select: the same index set as argpartition, order unspecified."""
    import mlx_kquant as kq

    return mx.stop_gradient(
        kq.dsa_topk_indices(scores[:, None], k, bucketed=True)[:, 0])


def _select_candidate_blocks(scores, topk_blocks, block_size, floor):
    """Level one of the two-level top-k: keep the highest-scoring blocks
    per query, plus the block holding that query's newest position.

    ``scores`` already carries ``floor`` on every position the query
    cannot reach, so a block that scores ``floor`` is out of reach and is
    dropped even when the top-k has room for it. Returns None when every
    block fits, which leaves the caller's scores untouched.
    (reference select_candidate_blocks)
    """
    sel = _candidate_blocks(scores, topk_blocks, block_size, floor)
    if sel is None:
        return None
    idx, valid, width, n_blocks = sel
    keep = mx.put_along_axis(
        mx.zeros(idx.shape[:-1] + (n_blocks,), dtype=mx.bool_), idx, valid, axis=-1
    )
    return mx.repeat(keep, block_size, axis=-1)[..., :width]


def _candidate_positions(scores, topk_blocks, block_size, floor):
    """The kept blocks of _select_candidate_blocks as a position list,
    int32 [B, L, topk_blocks * block_size], -1 where a block is out of
    reach or a position runs past the end. None when every block fits."""
    sel = _candidate_blocks(scores, topk_blocks, block_size, floor)
    if sel is None:
        return None
    idx, valid, width, _ = sel
    pos = idx[..., None] * block_size + mx.arange(block_size)
    pos = mx.where(valid[..., None] & (pos < width), pos, -1)
    return mx.flatten(pos, -2).astype(mx.int32)


def _candidate_mask(positions, width):
    """A position list back as the bool [B, L, width] mask."""
    # Every write is True and the -1 entries land in a spare slot, so
    # duplicate indices cannot erase a kept position.
    keep = mx.zeros(positions.shape[:-1] + (width + 1,), dtype=mx.bool_)
    idx = mx.where(positions >= 0, positions, width)
    ones = mx.ones(idx.shape, dtype=mx.bool_)
    return mx.put_along_axis(keep, idx, ones, axis=-1)[..., :width]


def _candidate_blocks(scores, topk_blocks, block_size, floor):
    width = scores.shape[-1]
    pad = (-width) % block_size
    if pad:
        scores = mx.concatenate(
            [scores, mx.full(scores.shape[:-1] + (pad,), floor, dtype=scores.dtype)],
            axis=-1,
        )
    blocks = mx.unflatten(scores, -1, (-1, block_size)).max(axis=-1)
    n_blocks = blocks.shape[-1]
    if topk_blocks >= n_blocks:
        return None
    # The newest block is only part filled, so an older full block can
    # outscore it; pin it in.
    reach = (blocks > floor).astype(mx.int32).sum(axis=-1, keepdims=True)
    pin = mx.arange(n_blocks) == (reach - 1)
    blocks = mx.where(pin, mx.finfo(blocks.dtype).max, blocks)
    idx = mx.argpartition(-blocks, kth=topk_blocks - 1, axis=-1)[..., :topk_blocks]
    valid = mx.take_along_axis(blocks, idx, axis=-1) > floor
    return idx, valid, width, n_blocks


# QAT round-trips.
# V4.1 quantizes differently from V4: the window KV takes FP8 block-32 over
# the whole post-RoPE row with no F16 round, the compressed latent takes FP4
# in groups of 16 with an E4M3 scale, and the indexer takes FP4 block-32 with
# an E8M0 scale and no Hadamard.
# (reference kernel.py act_quant / fp4_act_quant and their call sites)
# In training each round-trip passes the gradient straight through
# (_v4._ste). The chains have a zero derivative and the kernels have no
# backward.


def _qat_enabled() -> bool:
    return os.environ.get("GMLX_DS41_QAT", "1") != "0"


# Fused QAT kernels (mlx-kquant dsa_kv_qat block 32 / dsa_indexer_qat
# without the Hadamard), bit-identical to the compiled chains below and one
# dispatch each in place of ~6. Probed once with a real eval so a kq without
# the arguments, or a CPU default device, leaves the chains in charge;
# GMLX_DS41_QAT_FUSED=0 keeps them off.
_QAT_FUSED: Dict[str, Optional[bool]] = {"kv": None, "indexer": None}


def _qat_fused(which: str) -> bool:
    on = _QAT_FUSED[which]
    if on is None:
        on = False
        if (
            os.environ.get("GMLX_DS41_QAT_FUSED", "1") != "0"
            and mx.metal.is_available()
            and mx.default_device() == mx.Device(mx.gpu)
        ):
            try:
                import mlx_kquant as kq

                x = mx.arange(128, dtype=mx.float32).reshape(1, 128)
                if which == "kv":
                    got = kq.dsa_kv_qat(x, 0, f16_round=False, block=32)
                    ref = _v4._fp8_e4m3_roundtrip(x, block=32)
                else:
                    got = kq.dsa_indexer_qat(x, hadamard=False)
                    ref = _v4._fp4_e2m1_roundtrip(x, block=32)
                on = bool(mx.array_equal(got, ref).item())
            except Exception:  # noqa: BLE001 - any failure means the chain
                on = False
        _QAT_FUSED[which] = on
    return on


def _kv_qat(kv: mx.array, training: bool = False) -> mx.array:
    if not _qat_enabled():
        return kv
    if training:
        return _v4._ste(kv, _kv_qat(kv))
    if kv.shape[-1] % 32 == 0 and _qat_fused("kv"):
        import mlx_kquant as kq

        return kq.dsa_kv_qat(kv, 0, f16_round=False, block=32)
    return _v4._fp8_e4m3_roundtrip(kv, block=32)


def _indexer_qat(x: mx.array, training: bool = False) -> mx.array:
    if not _qat_enabled():
        return x
    if training:
        return _v4._ste(x, _indexer_qat(x))
    if x.shape[-1] == 128 and _qat_fused("indexer"):
        import mlx_kquant as kq

        return kq.dsa_indexer_qat(x, hadamard=False)
    return _v4._fp4_e2m1_roundtrip(x, block=32)


@partial(mx.compile, shapeless=True)
def _latent_qat_core(v: mx.array) -> mx.array:
    # E4M3 scale, so no power-of-two rounding; the amax floor keeps an
    # all-zero group's scale nonzero.
    amax = mx.maximum(mx.max(mx.abs(v), axis=-1, keepdims=True), 6.0 * 2.0**-9)
    scale = _v4._e4m3_round(amax / 6.0)
    return _v4._e2m1_round(mx.clip(v / scale, -6.0, 6.0)) * scale


def _latent_qat(x: mx.array, training: bool = False) -> mx.array:
    if not _qat_enabled() or x.shape[-1] % 16:
        return x
    if training:
        return _v4._ste(x, _latent_qat(x))
    orig = x.dtype
    v = mx.unflatten(x.astype(mx.float32), -1, (-1, 16))
    return mx.flatten(_latent_qat_core(v), -2).astype(orig)


# Attention.


# Arch-default prefill chunk once the indexer profile is armed. A streamed
# V4.1 reads its whole routed expert set once per chunk, so it takes the
# loader's streaming step. An in-RAM model keeps V4's measured 4096.
# GMLX_DS41_PREFILL_STEP overrides in either direction, and an explicit
# PREFILL_STEP_SIZE (flag, config or env) wins over both.
_DS41_BASE_STEP: Optional[int] = 4096
_DS41_STREAM_BASE_STEP: Optional[int] = 8192


def _ds41_base_step(model) -> Optional[int]:
    env = os.environ.get("GMLX_DS41_PREFILL_STEP")
    if env:
        try:
            n = int(env)
        except ValueError:
            return None
        return n if n > 0 else None
    from gmlx.stream.expert_streaming import experts_streamed

    try:
        streamed = experts_streamed(model)
    except Exception:
        streamed = False
    return _DS41_STREAM_BASE_STEP if streamed else _DS41_BASE_STEP


# Score-transient profile for prefill_decay, on the V4 pattern. With the
# indexer GEMM and the sparse attention kernel armed, a single-sequence
# prefill never materializes the dense [heads, step, P] score, because the
# relu, scale and head sum run inside dsa_indexer_scores, and the indexer
# retires its query blocks in turn, so the live rows are a few blocks of
# fp16 scores with their copies and masks, not the chunk. Priced as four
# blocks of fp32, which is about 1.2x what a chunk at 384k measures.
# Layers past the candidate source carry compress ratio 1, so the widest
# pool is the full depth and the divisor stays 1.
# Quantized pools keep the profile, since prefill dequantizes pooled rows
# on read and the per-layer copy is step-independent. Disarms on either
# kernel off, a batched cache or a quantized local window, where the dense
# transient model is authoritative again.
_score_profile_composed = _prefill_decay.build_score_profile(
    profile=lambda: _prefill_decay.ScoreTransientProfile(
        heads=1, bytes_per_elem=4, depth_divisor=1,
        rows=4 * _v4._prefill_block()),
    kernels_armed=lambda: (_v4._dsa_probe("indexer")
                           and _v4._sparse_kernel_ok()),
    require_cache=DS4PoolingCache,
    disarm_cache=DS4BatchPoolingCache,
    allow_quantized_pools=True,
)


def _prefill_score_profile(model, prompt_cache):
    prof = _score_profile_composed(model, prompt_cache)
    if prof is None:
        return None
    return prof._replace(base_step=_ds41_base_step(model))


def _transient_declaration(config):
    if mx.default_device().type != mx.DeviceType.gpu:
        return None
    if not (_v4._dsa_probe("indexer") and _v4._sparse_kernel_ok()):
        return None
    return _prefill_decay.TransientDeclaration(
        profile=_prefill_decay.ScoreTransientProfile(
            heads=1, bytes_per_elem=4, depth_divisor=1,
            rows=4 * _v4._prefill_block(), base_step=_ds41_base_step(None)))


_prefill_decay.register_score_profile("deepseek_v41", _prefill_score_profile)
_prefill_decay.register_score_profile("deepseek_v41_vl", _prefill_score_profile)
_prefill_decay.register_transient_declaration(
    "deepseek_v41", _transient_declaration)
_prefill_decay.register_transient_declaration(
    "deepseek_v41_vl", _transient_declaration)


def _batch_left_padding(local_cache, B: int) -> Optional[mx.array]:
    """Per-row int32 left padding for an unrotated left-padded batch cache
    (``BatchRotatingKVCache`` or unwrapped ``PagedBatchWindowKVCache`` with no
    right-padding lengths active), else None."""
    if (
        local_cache is None
        or getattr(local_cache, "rotated", False)
        or getattr(local_cache, "_lengths", None) is not None
    ):
        return None
    if getattr(local_cache, "is_paged_window", False) and getattr(
        local_cache, "is_paged_batch", False
    ):
        if (
            getattr(local_cache, "_right_padding", None) is not None
            or getattr(local_cache, "_row_ends", None) is not None
            or int(getattr(local_cache, "_idx", 0))
            > int(getattr(local_cache, "max_size", 0))
            or any(
                int(r.size()) < int(r.offset)
                for r in getattr(local_cache, "rows", ())
            )
        ):
            return None
    lp = getattr(local_cache, "left_padding", None)
    if not isinstance(lp, mx.array) or lp.shape != (B,):
        return None
    return lp if lp.dtype == mx.int32 else lp.astype(mx.int32)


class DeepseekV41Attention(nn.Module):
    """Sliding-window latent attention, plus the shared compressed stream
    on layers whose compress ratio is non-zero.

    A non-zero ratio does not mean the layer compresses its own KV: only
    a kv-source layer does, and the layers after it read that pool and
    the top-k their index source published. (reference Attention)
    """

    reads_paged_kv = True

    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.compress_ratio = config.compress_ratios[layer_idx]
        self.is_kv_source = layer_idx in config.kv_source_layers
        self.is_index_source = layer_idx in config.index_source_layers
        self.hidden_size = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.index_head_dim = config.index_head_dim
        self.index_topk = config.index_topk
        self.o_groups = config.o_groups
        self.o_lora_rank = config.o_lora_rank
        self.scale = self.head_dim ** -0.5

        self.wq_a = nn.Linear(config.hidden_size, config.q_lora_rank, bias=False)
        self.q_norm = nn.RMSNorm(config.q_lora_rank, eps=config.rms_norm_eps)
        self.wq_b = nn.Linear(
            config.q_lora_rank, self.n_heads * self.head_dim, bias=False
        )
        self.wkv = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.kv_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        # wq_a + wkv rows in one projection (install_gemv_row_fusion).
        self._qa_kv_fused = None
        self._qa_rows = 0
        self.wo_a = MultiLinear(
            self.n_heads * self.head_dim // config.o_groups,
            config.o_lora_rank,
            config.o_groups,
        )
        self.wo_b = nn.Linear(
            config.o_groups * config.o_lora_rank,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.attn_sink = mx.zeros((self.n_heads,), dtype=mx.float32)

        # One frequency table per layer, shared by q, the window KV, the
        # latent and the indexer. A ratio-0 layer keeps the plain theta and
        # drops YaRN.
        theta = (config.compress_rope_theta if self.compress_ratio
                 else _v4.plain_rope_base(config))
        scaling = _v4.rope_scaling_for(config) if self.compress_ratio else None
        self.rope = DeepseekV4RoPE(
            config.qk_rope_head_dim, theta, scaling, config.max_position_embeddings
        )
        if self.is_kv_source:
            # A latent stands for the first token of its group, so group j
            # takes position j * ratio.
            self.pool_rope = DeepseekV4RoPE(
                config.qk_rope_head_dim, theta, scaling,
                config.max_position_embeddings, freq_scale=self.compress_ratio,
            )
            self.compressor = Compressor(config, self.compress_ratio)
        if self.is_index_source:
            self.indexer = Indexer(
                config, layer_idx, owns_k=layer_idx in config.index_key_layers
            )
        self.sharding_group = None

    def _publish_projected(
        self, ckv, cgate, pool_cache, idx_cache, offset, streams, L
    ):
        """Pool precomputed compressor projections and publish shared streams."""
        B = ckv.shape[0]
        if hasattr(pool_cache, "grow_step") and pool_cache.grow_step < _BATCH_POOL_GROW:
            pool_cache.grow_step = _BATCH_POOL_GROW
        if hasattr(idx_cache, "grow_step") and idx_cache.grow_step < _BATCH_POOL_GROW:
            idx_cache.grow_step = _BATCH_POOL_GROW
        latent, pool_base = self.compressor.from_projected(
            ckv, cgate, pool_cache, offset
        )
        streams.pool_cache = pool_cache
        streams.ratio = self.compress_ratio
        streams.topk = None
        streams.sparse_mask = None

        # The indexer needs the latent before RoPE, so the keys come first.
        if self.is_index_source and self.indexer.owns_k:
            if idx_cache is not None:
                # Zero-width windows: the key rows arrive already pooled, so
                # this call is only the bookkeeping trim() replays from.
                z = mx.zeros((B, L, 0), dtype=ckv.dtype)
                idx_cache.accumulate_windows(z, z, offset)
            keys = (
                self.indexer.make_keys(latent, self.pool_rope, pool_base)
                if latent.shape[1] > 0
                else mx.zeros((B, 0, self.index_head_dim), dtype=mx.float16)
            )
            streams.index_k = (
                idx_cache.update_and_fetch(keys) if idx_cache is not None else keys
            )
            streams.index_keys = dense_pool_keys(idx_cache, streams.index_k)

        if latent.shape[1] > 0:
            roped = self.pool_rope(latent[:, None], offset=pool_base).squeeze(1)
            latent = _latent_qat(roped, self.training)
        streams.pooled = (
            pool_cache.update_and_fetch(latent) if pool_cache is not None else latent
        )
        streams.pooled_prefill = None

    def _publish(self, x, pool_cache, idx_cache, offset, streams, L):
        """Compress this layer's KV and publish the latent pool and the
        index keys the layers after it read. (reference _compress_kv)"""
        ckv, cgate = self.compressor.project(x)
        self._publish_projected(
            ckv, cgate, pool_cache, idx_cache, offset, streams, L
        )

    def front(self, x, at, want_indexer: bool = True, raw_q: bool = False) -> list:
        """Cache-independent projections, RoPE and QAT for recorded replay."""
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
                pair = _rope_kernels.qa_kv_norm_rope_qat(
                    fused_out,
                    self.q_norm.weight,
                    self.kv_norm.weight,
                    self.q_norm.eps,
                    self.rope,
                    at,
                    do_qat=_qat_enabled(),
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
        q_raw = self.wq_b(q_residual).reshape(B, L, self.n_heads, self.head_dim)
        if raw_q:
            q = q_raw.transpose(0, 2, 1, 3)
        else:
            q = _rope_kernels.transpose_rope_q(q_raw, self.rope, at, self.training)
            if q is None:
                q = self.rope(q_raw.transpose(0, 2, 1, 3), at)
        if kv is None:
            kv = self.kv_norm(
                self.wkv(x) if kv_out is None else kv_out
            ).reshape(B, 1, L, self.head_dim)
            kv = self.rope(kv, at)
            kv = _kv_qat(kv, self.training)
        out = [q, kv]
        if self.is_index_source and want_indexer:
            idx_q, idx_w = self.indexer.front(x, q_residual, self.rope, at)
            out += [idx_q, idx_w]
        if self.is_kv_source:
            ckv, cgate = self.compressor.project(x)
            out.append(ckv)
            if self.compress_ratio > 1:
                out.append(cgate)
        return out

    def _cached_sink(self, dtype):
        sinks = self.attn_sink
        if self.training:
            return sinks if sinks.dtype == dtype else sinks.astype(dtype)
        cache = vars(self).get("_ds41_sink_cast")
        if cache is None or cache[0] is not sinks or cache[1] != dtype:
            snk = sinks if sinks.dtype == dtype else sinks.astype(dtype)
            mx.eval(snk)
            vars(self)["_ds41_sink_cast"] = (sinks, dtype, snk)
            return snk
        return cache[2]

    def middle(self, q, kv, extra, mask, caches, offset, streams,
               want_indexer: bool = True, raw_q: bool = False,
               want_grouped_out: bool = False):
        """Cache updates, shared stream publish, indexer select and attention
        core for recorded decode and verify steps.

        When ``raw_q`` is True, ``q`` has not had tail-RoPE applied yet; this
        method passes ``rope_freqs`` / ``rope_offsets`` into
        ``kq.sdpa_sparse_decode`` (and returns ``(out, grouped)`` where
        ``grouped`` is True iff ``want_grouped_out`` succeeded on the fused
        kernel, falling back cleanly to ``self.rope`` otherwise).
        """
        B, _, L, _ = q.shape
        local_cache, pool_cache, idx_cache = caches
        pos = 0
        idx_q = idx_w = None
        if self.is_index_source and want_indexer:
            idx_q, idx_w = extra[pos], extra[pos + 1]
            pos += 2
        if local_cache is not None:
            kv, _ = local_cache.update_and_fetch(kv, mx.zeros((B, 1, L, 0)))
        if self.is_kv_source:
            ckv = extra[pos]
            cgate = extra[pos + 1] if self.compress_ratio > 1 else ckv
            self._publish_projected(
                ckv, cgate, pool_cache, idx_cache, offset, streams, L
            )
        if mask is None and L > 1:
            mask = create_causal_mask(
                L, kv.shape[2] - L, window_size=self.config.sliding_window,
            )
        sinks = self._cached_sink(q.dtype)
        rope_kw = None
        if raw_q and _records._sdpa_rope_supported():
            gf = bool(
                want_grouped_out
                and B > 1
                and hasattr(self.wo_a, "call_folded")
            )
            rope_kw = {
                "rope_freqs": self.rope.tail_freqs(inverse=False),
                "rope_offsets": _rope_kernels._offset_vec(
                    offset, B, self.rope.freq_scale
                ),
                "rope_o_inv": bool(want_grouped_out),
                "o_groups": self.o_groups if want_grouped_out else 0,
                "o_group_first": gf,
            }

        def _ret(out, grouped: bool):
            _seal_ring_own(local_cache, out)
            return (out, grouped) if raw_q else out

        def _rope_q_fallback():
            return self.rope(q, offset) if raw_q else q

        block = _v4._prefill_block()
        arrays = isinstance(kv, mx.array) and isinstance(mask, mx.array)
        banded = 0 < block < L and arrays
        if not self.compress_ratio:
            if (
                rope_kw is not None
                and L < 16
                and not self.training
                and isinstance(kv, mx.array)
                and _nax_sparse_decode_ok(q)
            ):
                ep, ei = _records._win_empty(B, L, self.head_dim, q.dtype)
                out = _v4._sparse_kernel_attention(
                    q, kv, ep, ei, mask, None, self.scale, sinks,
                    rope_kw=rope_kw,
                )
                if out is not None:
                    return _ret(out, bool(want_grouped_out))
            out = self._window_attention(
                _rope_q_fallback(), kv, mask, local_cache, sinks, banded, block
            )
            return _ret(out, False)
        pooled = streams.pooled
        plen = 0 if pooled is None else pooled.shape[1]
        if plen == 0:
            if (
                rope_kw is not None
                and L < 16
                and not self.training
                and isinstance(kv, mx.array)
                and _nax_sparse_decode_ok(q)
            ):
                ep, ei = _records._win_empty(B, L, self.head_dim, q.dtype)
                out = _v4._sparse_kernel_attention(
                    q, kv, ep, ei, mask, None, self.scale, sinks,
                    rope_kw=rope_kw,
                )
                if out is not None:
                    return _ret(out, bool(want_grouped_out))
            out = self._window_attention(
                _rope_q_fallback(), kv, mask, local_cache, sinks, banded, block
            )
            return _ret(out, False)
        pmask = _pool_mask(streams.pool_cache, plen, L, offset, streams.ratio)
        if hasattr(kv, "materialize"):
            kv = kv.materialize()
        if plen <= self.index_topk:
            if not self.training and isinstance(kv, mx.array) and _nax_sparse_decode_ok(q):
                idx = mx.broadcast_to(
                    mx.arange(plen, dtype=mx.int32)[None, None],
                    (B, L, plen),
                )
                sparse_mask = None if pmask is None else pmask.sparse(idx)[:, None]
                out = _v4._sparse_kernel_attention(
                    q, kv, pooled, idx, mask, sparse_mask, self.scale, sinks,
                    rope_kw=rope_kw,
                )
                if out is not None:
                    return _ret(out, bool(raw_q and want_grouped_out))
            full_kv = mx.concatenate([kv, pool_rows(pooled)[:, None]], axis=2)
            out = scaled_dot_product_attention(
                _rope_q_fallback(), full_kv, full_kv, cache=local_cache,
                scale=self.scale,
                mask=_v4._extend_mask(
                    mask, None if pmask is None else pmask.full(),
                    full_kv.shape[2]),
                sinks=sinks,
            )
            return _ret(out, False)
        if self.is_index_source:
            streams.topk = self.indexer.select(
                idx_q, idx_w, streams.index_k, pmask, offset, streams,
            )
            streams.sparse_mask = (
                None if pmask is None else pmask.sparse(streams.topk)[:, None]
            )
        topk = streams.topk
        sparse_mask = streams.sparse_mask
        if sparse_mask is None and pmask is not None:
            sparse_mask = pmask.sparse(topk)[:, None]
            streams.sparse_mask = sparse_mask
        out = None
        if not self.training and _v4._sparse_kernel_ok():
            out = _v4._sparse_kernel_attention(
                q, kv, pooled, topk, mask, sparse_mask, self.scale, sinks,
                rope_kw=rope_kw,
            )
            if out is not None:
                return _ret(out, bool(raw_q and want_grouped_out))
        qf = _rope_q_fallback()
        rows = pool_rows(pooled)
        if (
            L <= 8
            and _v4._COMPILE_SPARSE
            and kv.shape[2] >= self.config.sliding_window
        ):
            gathered = _v4._sparse_topk_gather(rows, topk, L, self.head_dim)
            out = _v4._sparse_gathered_attention_c(
                qf, kv, gathered, mask, sparse_mask, self.scale, sinks
            )
        elif banded:
            out = _v4._sparse_pooled_attention_banded(
                qf, kv, rows, topk, mask, sparse_mask, self.scale,
                sinks, self.config.sliding_window, block,
            )
        else:
            out = _v4._sparse_pooled_attention(
                qf, kv, rows, topk, mask, sparse_mask, self.scale, sinks,
            )
        return _ret(out, False)

    def epilogue(self, out, at):
        """Inverse RoPE and output projections."""
        return self._project(out, at, out.shape[0], out.shape[2])

    def epilogue_grouped(self, grouped, B: int, L: int, *, group_first: bool = False):
        """Output projections from an already inverse-RoPE'd grouped attention
        tensor (``[B, o_groups, L, hpg * D]`` or ``[o_groups, B * L, hpg * D]``)."""
        if group_first:
            out = self.wo_a.call_folded(grouped)
            out = out.transpose(1, 0, 2).reshape(B, L, -1)
            return self.wo_b(out)
        out = self.wo_a(grouped)
        out = out.transpose(0, 2, 1, 3).flatten(-2)
        return self.wo_b(out)

    def publish(self, x, caches, offset, streams):
        """The shared streams from ``x`` alone (a prefill-tail layer with
        no query rows)."""
        _, pool_cache, idx_cache = caches
        self._publish(x, pool_cache, idx_cache, offset, streams, x.shape[1])

    def __call__(self, x, mask, caches, offset, streams, n_prep=0, pub=None):
        """Rows [0, n_prep) of ``x`` feed the window KV only; the rest are
        queries. ``pub`` = (rows, offset) publishes the shared streams from
        a wider span than ``x`` (prefill tail). None when there are no
        query rows."""
        B, L, _ = x.shape
        local_cache, pool_cache, idx_cache = caches
        prof = _subprof_on(L)
        if prof:
            import time

            t0 = time.perf_counter()

        n_full = L - n_prep
        q0 = offset + n_prep
        xq = x[:, n_prep:] if n_prep else x
        q_residual = kv = None
        qa_out = kv_out = None
        if n_full and not n_prep and self._qa_kv_fused is not None:
            # One dispatch for both projections. A prefill tail (n_prep)
            # projects q from fewer rows than kv, so it keeps two.
            fused_out = self._qa_kv_fused(x)
            if (
                self.q_norm.eps == self.kv_norm.eps
                and self.q_norm.weight is not None
                and self._qa_rows == self.q_norm.weight.shape[0]
            ):
                pair = _rope_kernels.qa_kv_norm_rope_qat(
                    fused_out,
                    self.q_norm.weight,
                    self.kv_norm.weight,
                    self.q_norm.eps,
                    self.rope,
                    offset,
                    do_qat=_qat_enabled(),
                    training=self.training,
                )
                if pair is not None:
                    q_residual, kv = pair
            if q_residual is None:
                qa_out, kv_out = (
                    fused_out[..., : self._qa_rows],
                    fused_out[..., self._qa_rows :],
                )
        use_sdpa_rope = (
            n_full > 0
            and n_full <= 16
            and not n_prep
            and _records._sdpa_rope_ok_attn(self, B, n_full)
        )
        if n_full:
            if q_residual is None:
                q_residual = self.q_norm(
                    self.wq_a(xq) if qa_out is None else qa_out)
            q_raw = self.wq_b(q_residual).reshape(
                B, n_full, self.n_heads, self.head_dim
            )
            if use_sdpa_rope:
                q = q_raw.transpose(0, 2, 1, 3)
            else:
                q = _rope_kernels.transpose_rope_q(
                    q_raw, self.rope, q0, self.training
                )
                if q is None:
                    q = self.rope(q_raw.transpose(0, 2, 1, 3), q0)
            if prof:
                t0 = _prof_mark("a.q", self.layer_idx, q, t0)

        if kv is None:
            kv = self.kv_norm(
                self.wkv(x) if kv_out is None else kv_out
            ).reshape(B, 1, L, self.head_dim)
            kv = self.rope(kv, offset)
            kv = _kv_qat(kv, self.training)
        if local_cache is not None:
            kv, _ = local_cache.update_and_fetch(kv, mx.zeros((B, 1, L, 0)))
        if prof:
            t0 = _prof_mark("a.kv", self.layer_idx, kv, t0)

        if self.is_kv_source:
            rows, base = pub if pub is not None else (x, offset)
            self._publish(rows, pool_cache, idx_cache, base, streams, rows.shape[1])
            if prof:
                t0 = _prof_mark(
                    "a.pub", self.layer_idx,
                    (pool_arrays(streams.pooled), streams.index_k), t0,
                )
        if n_full == 0:
            return None
        if n_prep or (mask is None and n_full > 1):
            mask = create_causal_mask(
                n_full, kv.shape[2] - n_full,
                window_size=self.config.sliding_window,
            )

        sinks = self._cached_sink(q.dtype)
        rope_kw = None
        rope_gf = False
        if use_sdpa_rope:
            rope_gf = bool(B > 1 and hasattr(self.wo_a, "call_folded"))
            rope_kw = {
                "rope_freqs": self.rope.tail_freqs(inverse=False),
                "rope_offsets": _rope_kernels._offset_vec(
                    q0, B, self.rope.freq_scale
                ),
                "rope_o_inv": True,
                "o_groups": self.o_groups,
                "o_group_first": rope_gf,
            }

        def _rope_q_fallback():
            return self.rope(q, q0) if use_sdpa_rope else q

        block = _v4._prefill_block()
        arrays = isinstance(kv, mx.array) and isinstance(mask, mx.array)
        banded = 0 < block < n_full and arrays
        out_grouped = False
        if not self.compress_ratio:
            out = None
            if (
                rope_kw is not None
                and n_full < 16
                and not self.training
                and isinstance(kv, mx.array)
                and _nax_sparse_decode_ok(q)
            ):
                ep, ei = _records._win_empty(B, n_full, self.head_dim, q.dtype)
                out = _v4._sparse_kernel_attention(
                    q, kv, ep, ei, mask, None, self.scale, sinks,
                    rope_kw=rope_kw,
                )
                if out is not None:
                    out_grouped = True
            if out is None:
                out = self._window_attention(
                    _rope_q_fallback(), kv, mask, local_cache, sinks, banded, block
                )
            _seal_ring_own(local_cache, out)
            if prof:
                t0 = _prof_mark("a.core", self.layer_idx, out, t0)
            out = (
                self.epilogue_grouped(out, B, n_full, group_first=rope_gf)
                if out_grouped
                else self._project(out, q0, B, n_full)
            )
            if prof:
                _prof_mark("a.out", self.layer_idx, out, t0)
            return out

        pooled = streams.pooled
        plen = 0 if pooled is None else pooled.shape[1]

        if plen == 0:
            out = None
            if (
                rope_kw is not None
                and n_full < 16
                and not self.training
                and isinstance(kv, mx.array)
                and _nax_sparse_decode_ok(q)
            ):
                ep, ei = _records._win_empty(B, n_full, self.head_dim, q.dtype)
                out = _v4._sparse_kernel_attention(
                    q, kv, ep, ei, mask, None, self.scale, sinks,
                    rope_kw=rope_kw,
                )
                if out is not None:
                    out_grouped = True
            if out is None:
                out = self._window_attention(
                    _rope_q_fallback(), kv, mask, local_cache, sinks, banded, block
                )
        else:
            if hasattr(kv, "materialize"):
                kv = kv.materialize()
            pmask = _pool_mask(streams.pool_cache, plen, n_full, q0, streams.ratio)
            if plen <= self.index_topk:
                # Every reachable position fits, so the gather would select
                # all of them; take the prefill kernel at wide prompts or a
                # masked dense pass otherwise.
                out = None
                if (
                    not self.training
                    and n_full >= 16
                    and _v4._sparse_kernel_ok()
                    and _v4._sparse_prefill_ok()
                ):
                    kpool = pooled
                    if (
                        hasattr(pooled, "codes")
                        and pooled.shape[0] * pooled.shape[1] * self.head_dim * 2
                        <= (256 << 20)
                    ):
                        if streams.pooled_prefill is None:
                            import mlx_kquant as kq

                            streams.pooled_prefill = kq.latent_fp4_unpack(
                                pooled.codes, pooled.scales, q.dtype
                            )
                        kpool = streams.pooled_prefill
                    idx = mx.broadcast_to(
                        mx.arange(plen, dtype=mx.int32)[None, None],
                        (B, n_full, plen),
                    )
                    sparse_mask = None if pmask is None else pmask.sparse(idx)[:, None]
                    out = _v4._sparse_kernel_prefill(
                        _rope_q_fallback(), kv, kpool, idx, mask, sparse_mask,
                        self.scale, sinks, self.config.sliding_window,
                        left_padding=_batch_left_padding(local_cache, B),
                    )
                elif (
                    not self.training
                    and isinstance(kv, mx.array)
                    and _nax_sparse_decode_ok(q)
                ):
                    idx = mx.broadcast_to(
                        mx.arange(plen, dtype=mx.int32)[None, None],
                        (B, n_full, plen),
                    )
                    sparse_mask = None if pmask is None else pmask.sparse(idx)[:, None]
                    out = _v4._sparse_kernel_attention(
                        q, kv, pooled, idx, mask, sparse_mask, self.scale, sinks,
                        rope_kw=rope_kw,
                    )
                    if out is not None and rope_kw is not None:
                        out_grouped = True
                if out is None:
                    full_kv = mx.concatenate([kv, pool_rows(pooled)[:, None]], axis=2)
                    out = scaled_dot_product_attention(
                        _rope_q_fallback(), full_kv, full_kv, cache=local_cache,
                        scale=self.scale,
                        mask=_v4._extend_mask(
                            mask, None if pmask is None else pmask.full(),
                            full_kv.shape[2]),
                        sinks=sinks,
                    )
            else:
                if self.is_index_source:
                    streams.topk = self.indexer(
                        xq, q_residual, self.rope, streams.index_k, pmask,
                        q0, streams,
                    )
                    streams.sparse_mask = None
                    if prof:
                        t0 = _prof_mark("a.idx", self.layer_idx, streams.topk, t0)
                topk = streams.topk
                if topk.shape[1] != n_full:
                    # Prefill tail: fewer rows than the index source ran.
                    topk = topk[:, topk.shape[1] - n_full:]
                sparse_mask = None
                if pmask is not None:
                    sparse_mask = pmask.sparse(topk)[:, None]
                out = None
                # The sparse kernels have no backward, so a training step
                # takes the chains.
                if not self.training and _v4._sparse_kernel_ok():
                    kpool = pooled
                    if (
                        n_full >= 64
                        and hasattr(pooled, "codes")
                        and pooled.shape[0] * pooled.shape[1] * self.head_dim * 2
                        <= (256 << 20)
                    ):
                        # Unpack the shared FP4 pool once per kv-source layer
                        # during prefill so all downstream layers run the
                        # higher-occupancy unpacked NAX tile kernel.
                        if streams.pooled_prefill is None:
                            import mlx_kquant as kq

                            streams.pooled_prefill = kq.latent_fp4_unpack(
                                pooled.codes, pooled.scales, q.dtype
                            )
                        kpool = streams.pooled_prefill
                    kblock = (
                        _v4._sparse_kernel_block() if arrays and n_full > 16 else 0
                    )
                    if 0 < kblock < n_full:
                        out = _v4._sparse_kernel_attention_banded(
                            _rope_q_fallback(), kv, kpool, topk, mask,
                            sparse_mask, self.scale, sinks,
                            self.config.sliding_window, kblock,
                            left_padding=_batch_left_padding(local_cache, B),
                        )
                    else:
                        out = _v4._sparse_kernel_attention(
                            q, kv, kpool, topk, mask, sparse_mask, self.scale,
                            sinks, rope_kw=rope_kw,
                        )
                        if out is not None and rope_kw is not None:
                            out_grouped = True
                if out is None:
                    # The chains read rows; a packed pool unpacks here.
                    qf = _rope_q_fallback()
                    rows = pool_rows(pooled)
                    if (
                        n_full <= 8
                        and _v4._COMPILE_SPARSE
                        and kv.shape[2] >= self.config.sliding_window
                    ):
                        # Decode on a full window: steady shapes, so the
                        # compiled core traces once. The gather stays eager
                        # (it alone sees the growing pool).
                        gathered = _v4._sparse_topk_gather(
                            rows, topk, n_full, self.head_dim
                        )
                        out = _v4._sparse_gathered_attention_c(
                            qf, kv, gathered, mask, sparse_mask, self.scale, sinks
                        )
                    elif banded:
                        out = _v4._sparse_pooled_attention_banded(
                            qf, kv, rows, topk, mask, sparse_mask, self.scale,
                            sinks, self.config.sliding_window, block,
                        )
                    else:
                        out = _v4._sparse_pooled_attention(
                            qf, kv, rows, topk, mask, sparse_mask, self.scale,
                            sinks,
                        )
        _seal_ring_own(local_cache, out)
        if prof:
            t0 = _prof_mark("a.core", self.layer_idx, out, t0)
        out = (
            self.epilogue_grouped(out, B, n_full, group_first=rope_gf)
            if out_grouped
            else self._project(out, q0, B, n_full)
        )
        if prof:
            _prof_mark("a.out", self.layer_idx, out, t0)
        return out

    def _window_attention(self, q, kv, mask, local_cache, sinks, banded, block):
        if (
            not self.training
            and isinstance(kv, mx.array)
            and q.shape[2] >= 16
            and _v4._sparse_kernel_ok()
            and _v4._sparse_prefill_ok()
        ):
            B, _, L, D = q.shape
            out = _v4._sparse_kernel_prefill(
                q, kv,
                mx.zeros((B, 1, D), dtype=q.dtype),
                mx.zeros((B, L, 0), dtype=mx.int32),
                mask, None, self.scale, sinks, self.config.sliding_window,
                left_padding=_batch_left_padding(local_cache, B),
            )
            if out is not None:
                return out
        if (
            not self.training
            and isinstance(kv, mx.array)
            and _nax_sparse_decode_ok(q)
        ):
            B, _, L, D = q.shape
            out = _v4._sparse_kernel_attention(
                q, kv,
                mx.zeros((B, 1, D), dtype=q.dtype),
                mx.zeros((B, L, 0), dtype=mx.int32),
                mask, None, self.scale, sinks,
            )
            if out is not None:
                return out
        if banded:
            return _v4._banded_window_attention(
                q, kv, mask, self.scale, sinks, self.config.sliding_window, block
            )
        return scaled_dot_product_attention(
            q, kv, kv, cache=local_cache, scale=self.scale, mask=mask,
            sinks=sinks,
        )

    def _project(self, out, offset, B, L):
        """De-rope, then the block-diagonal output projection: group g
        reads only its own heads."""
        if B > 1 and hasattr(self.wo_a, "call_folded"):
            grouped = _rope_kernels.inv_rope_group_transpose(
                out,
                self.rope,
                offset,
                self.o_groups,
                self.training,
                group_first=True,
            )
            if grouped is not None:
                out = self.wo_a.call_folded(grouped)
                out = out.transpose(1, 0, 2).reshape(B, L, -1)
                return self.wo_b(out)
        grouped = _rope_kernels.inv_rope_group_transpose(
            out, self.rope, offset, self.o_groups, self.training
        )
        if grouped is None:
            out = self.rope(out, offset, inverse=True)
            out = out.reshape(B, self.o_groups, -1, L, self.head_dim)
            grouped = out.transpose(0, 1, 3, 2, 4).flatten(-2)
        out = self.wo_a(grouped)
        out = out.transpose(0, 2, 1, 3).flatten(-2)
        return self.wo_b(out)


# Block and model.


def _hc_mixes(hc: HyperConnection, x: mx.array):
    """The pre / post / comb coefficients this sublayer hands to the next
    one. The same projection HyperConnection.__call__ runs, without the
    collapse: V4.1 collapses with the previous sublayer's pre.
    (reference Block.hc_mixes)"""
    y = x.astype(mx.float32)
    z = mx.fast.rms_norm(y.flatten(-2), None, hc.norm_eps)
    mixes = mix_matmul(z, hc.fn, hc.training)
    return _hc_split_sinkhorn_ops(
        mixes, hc.scale, hc.base, hc.hc_mult, hc.sinkhorn_iters, hc.hc_eps
    )


def _hc_collapse(x: mx.array, pre: mx.array) -> mx.array:
    return (pre[..., None] * x.astype(mx.float32)).sum(axis=2).astype(x.dtype)


def _hc_fused_route() -> bool:
    """GMLX_DS41_HC_FUSED=0 keeps the ops route at decode width."""
    return os.environ.get("GMLX_DS41_HC_FUSED", "1") != "0"


# GMLX_DECODE_LAYER_PROFILE=1: eval after each decode-layer component and
# print the per-component wall per token at exit. Attribution only: the
# extra syncs slow the run and split each layer into one command buffer
# per component (which is what makes a GPU trace of it readable).
_LAYER_PROFILE_LEVEL = int(os.environ.get("GMLX_DECODE_LAYER_PROFILE", "0") or 0)
_LAYER_PROFILE = _LAYER_PROFILE_LEVEL >= 1
# Level 2 also evals inside attention (q, kv, publish, indexer, core, out)
# and the MoE (route, experts, shared), one command buffer each in a trace.
_SUB_PROFILE = _LAYER_PROFILE_LEVEL >= 2
# GMLX_LAYER_PROFILE_PREFILL=1 also marks steps wider than one token (the
# prefill chunks, on the plain block route).
_PROFILE_WIDE = os.environ.get("GMLX_LAYER_PROFILE_PREFILL", "0") == "1"
_PROF: Dict[tuple, float] = {}
_PROF_CALLS = [0]


def _prof_on(width: int) -> bool:
    return _LAYER_PROFILE and (width == 1 or _PROFILE_WIDE)


def _subprof_on(width: int) -> bool:
    return _SUB_PROFILE and (width == 1 or _PROFILE_WIDE)


_PROF_LOG: list = []


def _prof_mark(key: str, li: int, arr, t0: float) -> float:
    import time

    mx.eval(arr)
    t1 = time.perf_counter()
    _PROF[(key, li)] = _PROF.get((key, li), 0.0) + (t1 - t0)
    if _SUB_PROFILE:
        # Wall-clock window of the mark, for aligning a GPU trace's command
        # buffers to the marks (GMLX_DECODE_LAYER_PROFILE_LOG=<path>).
        w1 = time.time()
        _PROF_LOG.append((key, li, w1 - (t1 - t0), w1))
    return t1


def _prof_dump() -> None:
    n = _PROF_CALLS[0]
    if not n:
        return
    keys = ("engram", "hc", "attn", "ffn")
    tot = {k: sum(v for (kk, _), v in _PROF.items() if kk == k) for k in keys}
    print(
        "[layerprof] per token ms: "
        + " | ".join(f"{k} {1e3 * tot[k] / n:.1f}" for k in keys)
        + f" | total {1e3 * sum(tot.values()) / n:.1f} over {n} tokens",
        flush=True,
    )
    for k in ("attn", "ffn", "engram"):
        rows = sorted((li, v) for (kk, li), v in _PROF.items() if kk == k)
        if rows:
            print(
                f"[layerprof] {k} by layer ms/token: "
                + " ".join(f"{li}:{1e3 * v / n:.2f}" for li, v in rows),
                flush=True,
            )
    path = os.environ.get("GMLX_DECODE_LAYER_PROFILE_LOG")
    if path and _PROF_LOG:
        with open(path, "w") as f:
            for key, li, w0, w1 in _PROF_LOG:
                f.write(f"{key} {li} {w0:.6f} {w1:.6f}\n")
    subs = sorted({kk for (kk, _) in _PROF if "." in kk})
    if subs:
        print(
            "[layerprof] sub per token ms: "
            + " | ".join(
                f"{k} {1e3 * sum(v for (kk, _), v in _PROF.items() if kk == k) / n:.1f}"
                for k in subs
            ),
            flush=True,
        )


if _LAYER_PROFILE:
    import atexit

    atexit.register(_prof_dump)


def _prefill_tail_on() -> bool:
    """GMLX_DS41_PREFILL_TAIL=0 runs every layer on every prompt row."""
    return os.environ.get("GMLX_DS41_PREFILL_TAIL", "1") != "0"


class DeepseekV41Block(nn.Module):
    """Attention and FFN between a collapse and an expand, with the
    collapse weights coming from the previous sublayer.
    (reference Block.forward)"""

    _gmlx_checkpoint_refusal = ("a source layer hands its pooled keys, index keys and top-k to later layers "
                                "through a shared object, which a per-layer recompute can neither "
                                "differentiate nor restore")

    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn = DeepseekV41Attention(config, layer_idx)
        self.ffn = DeepseekV41MoE(config, layer_idx)
        self.attn_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn_hc = HyperConnection(config)
        self.ffn_hc = HyperConnection(config)
        self.engram = None
        self.engram_slot = -1

    def __call__(self, h, pre_mix, mask, caches, offset, streams, input_ids,
                 image_mask=None):
        if (
            _hc_fused_route()
            and h.dtype in (mx.float16, mx.bfloat16)
            and self.attn_hc.wide_fused_ok(h)
        ):
            return self._wide_step(
                h, pre_mix, mask, caches, offset, streams, input_ids, image_mask
            )
        prof = _prof_on(h.shape[1])
        if prof:
            import time

            if self.layer_idx == 0:
                _PROF_CALLS[0] += 1
            t0 = time.perf_counter()
        residual = h
        attn_pre, attn_post, attn_comb = _hc_mixes(self.attn_hc, h)
        x = self.attn_norm(_hc_collapse(h, pre_mix))
        if prof:
            t0 = _prof_mark("hc", self.layer_idx, x, t0)
        x = self.attn(x, mask, caches, offset, streams)
        if prof:
            t0 = _prof_mark("attn", self.layer_idx, x, t0)
        h = hc_expand(x, residual, attn_post, attn_comb)

        residual = h
        ffn_pre, ffn_post, ffn_comb = _hc_mixes(self.ffn_hc, h)
        x = self.ffn_norm(_hc_collapse(h, attn_pre))
        if prof:
            t0 = _prof_mark("hc", self.layer_idx, x, t0)
        x = self.ffn(x, input_ids, image_mask)
        if prof:
            t0 = _prof_mark("ffn", self.layer_idx, x, t0)
        h = hc_expand(x, residual, ffn_post, ffn_comb)
        if prof:
            _prof_mark("hc", self.layer_idx, h, t0)
        return h, ffn_pre

    def _wide_step(self, h, pre_mix, mask, caches, offset, streams, input_ids,
                   image_mask, carry=None):
        """``__call__`` past the M=1 width: the GEMM front, then the lag
        collapse and the expand as one kernel each. When ``carry`` is a
        one-element list, the FFN expand rides into the next layer's front
        through ``carry[0]`` so the 4-stream residual is written once per
        sublayer."""
        prof = _prof_on(h.shape[1])
        if prof:
            import time

            if self.layer_idx == 0:
                _PROF_CALLS[0] += 1
            t0 = time.perf_counter()
        hc = self.attn_hc
        pending = carry[0] if carry is not None else None
        if pending is None:
            mixes_raw, ssq = hc.front_wide(h)
            x, attn_pre, attn_post, attn_comb = hc.lag_collapse_m1(
                h, mixes_raw, ssq, self.attn_norm.weight, pre_mix
            )
        else:
            h, (x, attn_pre, attn_post, attn_comb) = hc.fused_lag_expand_wide(
                pending, self.attn_norm.weight, pre_mix
            )
        if prof:
            t0 = _prof_mark("hc", self.layer_idx, x, t0)
        x = self.attn(x, mask, caches, offset, streams)
        if prof:
            t0 = _prof_mark("attn", self.layer_idx, x, t0)

        hc = self.ffn_hc
        h, (x, ffn_pre, ffn_post, ffn_comb) = hc.fused_lag_expand_wide(
            (x, h, attn_post, attn_comb), self.ffn_norm.weight, attn_pre
        )
        if prof:
            t0 = _prof_mark("hc", self.layer_idx, x, t0)
        x = self.ffn(x, input_ids, image_mask)
        if prof:
            _prof_mark("ffn", self.layer_idx, x, t0)
        next_carry = (x, h, ffn_post, ffn_comb)
        if carry is not None:
            carry[0] = next_carry
            return h, ffn_pre
        return hc_expand_m1(*next_carry), ffn_pre

    def _front(self, hc, norm, h, pre_in):
        """One sublayer's hyper-connection front on the route the row
        count picks: (x, pre, post, comb, fused). ``fused`` names the
        expand that pairs with these mixes."""
        if (
            _hc_fused_route()
            and h.dtype in (mx.float16, mx.bfloat16)
            and hc.wide_fused_ok(h)
        ):
            mixes_raw, ssq = hc.front_wide(h)
            x, pre, post, comb = hc.lag_collapse_m1(
                h, mixes_raw, ssq, norm.weight, pre_in
            )
            return x, pre, post, comb, True
        pre, post, comb = _hc_mixes(hc, h)
        return norm(_hc_collapse(h, pre_in)), pre, post, comb, False

    @staticmethod
    def _expand(x, residual, post, comb, fused):
        if fused:
            return hc_expand_m1(x, residual, post, comb)
        return hc_expand(x, residual, post, comb)

    def tail_step(self, h, pre_mix, caches, offset, streams, input_ids,
                  image_mask, n_pub, n_prep, publish, carry=None):
        """``__call__`` on a prefill tail. Rows [0, n_pub) of ``h`` only
        feed the shared streams (``publish``), the next ``n_prep`` rows
        only the window KV; the rest run in full. ``input_ids`` and
        ``image_mask`` cover the full rows. Returns 0 rows when there
        are none."""
        pending = carry[0] if carry is not None else None
        if pending is not None:
            carry[0] = None
            if (
                _hc_fused_route()
                and pending[1].dtype in (mx.float16, mx.bfloat16)
                and self.attn_hc.wide_fused_ok(pending[1])
            ):
                h, (x, attn_pre, attn_post, attn_comb) = (
                    self.attn_hc.fused_lag_expand_wide(
                        pending, self.attn_norm.weight, pre_mix
                    )
                )
                fused = True
            else:
                h = hc_expand_m1(*pending)
                x, attn_pre, attn_post, attn_comb, fused = self._front(
                    self.attn_hc, self.attn_norm, h, pre_mix
                )
        else:
            x, attn_pre, attn_post, attn_comb, fused = self._front(
                self.attn_hc, self.attn_norm, h, pre_mix
            )
        if x.shape[1] == n_pub:
            if publish:
                self.attn.publish(x, caches, offset, streams)
            return h[:, :0], attn_pre[:, :0]
        pub = (x, offset) if publish else None
        if n_pub:
            x = x[:, n_pub:]
        x = self.attn(x, None, caches, offset + n_pub, streams, n_prep, pub)
        if x is None:
            return h[:, :0], attn_pre[:, :0]
        a = n_pub + n_prep
        if a:
            h, attn_pre, attn_post, attn_comb = (
                h[:, a:], attn_pre[:, a:], attn_post[:, a:], attn_comb[:, a:]
            )
        if (
            fused
            and _hc_fused_route()
            and h.dtype in (mx.float16, mx.bfloat16)
            and self.ffn_hc.wide_fused_ok(h)
        ):
            h, (x, ffn_pre, ffn_post, ffn_comb) = (
                self.ffn_hc.fused_lag_expand_wide(
                    (x, h, attn_post, attn_comb), self.ffn_norm.weight, attn_pre
                )
            )
            ffn_fused = True
        else:
            h = self._expand(x, h, attn_post, attn_comb, fused)
            x, ffn_pre, ffn_post, ffn_comb, ffn_fused = self._front(
                self.ffn_hc, self.ffn_norm, h, attn_pre
            )
        x = self.ffn(x, input_ids, image_mask)
        if carry is not None and ffn_fused:
            carry[0] = (x, h, ffn_post, ffn_comb)
            return h, ffn_pre
        h = self._expand(x, h, ffn_post, ffn_comb, ffn_fused)
        return h, ffn_pre

    def fused_step(self, h, pre_mix, carry, mask, caches, offset, streams,
                   input_ids, image_mask=None):
        """``__call__`` on the fused M=1 route: two dispatches per
        hyper-connection cycle instead of the Sinkhorn's ~100 ops. The
        FFN expand is not applied here; it returns as ``carry`` for the
        next layer's front (or the model's final expand) to fold in.
        Returns (h, ffn_pre, carry) with h the post-attention stream."""
        prof = _LAYER_PROFILE and h.shape[1] == 1
        if prof:
            import time

            if self.layer_idx == 0:
                _PROF_CALLS[0] += 1
            t0 = time.perf_counter()
        hc = self.attn_hc
        if carry is None:
            mixes_raw, ssq = hc.front_m1(h)
            x, attn_pre, attn_post, attn_comb = hc.lag_collapse_m1(
                h, mixes_raw, ssq, self.attn_norm.weight, pre_mix)
        else:
            h, (x, attn_pre, attn_post, attn_comb) = hc.fused_lag_expand(
                carry, self.attn_norm.weight, pre_mix)
        if prof:
            t0 = _prof_mark("hc", self.layer_idx, x, t0)
        x = self.attn(x, mask, caches, offset, streams)
        if prof:
            t0 = _prof_mark("attn", self.layer_idx, x, t0)

        if not prof and _ffn_in.ffn_in_fused_ok(
            self, x, h, attn_post, attn_comb, attn_pre, image_mask=image_mask
        ):
            h, x_ffn, ffn_pre, ffn_post, ffn_comb, inds, scores = (
                _ffn_in.run_ffn_in_fused(
                    self, x, h, attn_post, attn_comb, attn_pre
                )
            )
            x = self.ffn._routed(x_ffn, inds, scores)
            x = self.ffn._with_shared(x_ffn, x, scores)
            return h, ffn_pre, (x, h, ffn_post, ffn_comb)

        hc = self.ffn_hc
        h, (x, ffn_pre, ffn_post, ffn_comb) = hc.fused_lag_expand(
            (x, h, attn_post, attn_comb), self.ffn_norm.weight, attn_pre)
        if prof:
            t0 = _prof_mark("hc", self.layer_idx, x, t0)
        x = self.ffn(x, input_ids, image_mask)
        if prof:
            _prof_mark("ffn", self.layer_idx, x, t0)
        return h, ffn_pre, (x, h, ffn_post, ffn_comb)


def _slot_rows(table, row_ids: mx.array):
    """Per-slot lazy reads for a file-backed shared table, or None when the
    table reads synchronously or lives in memory."""
    by_slot = getattr(table, "rows_by_slot", None)
    return by_slot(row_ids) if by_slot is not None else None


class DeepseekV41Model(PipelineMixin, nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.args = config
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            DeepseekV41Block(config, idx) for idx in range(config.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.engram_hash = None
        self.engram_embed = None
        if config.engram_layer_ids:
            if config.engram_token_map is not None:
                self.engram_hash = EngramHash(config)
            shared = config.engram_shared_table
            if shared:
                self.engram_embed = EngramTable(
                    config.engram_table_rows[0], config.engram_head_dim,
                    config.engram_row_encoding)
            for slot, layer_id in enumerate(config.engram_layer_ids):
                self.layers[layer_id].engram = Engram(
                    config, None if shared else config.engram_table_rows[slot]
                )
                self.layers[layer_id].engram_slot = slot

    def _split_cache(self, layer_idx: int, entry, cache_list_types):
        """(window, latent pool, index-key pool) for one layer. Only a
        kv-source layer owns pools; every other layer has only its
        window, and the pool members never move."""
        if entry is None:
            return None, None, None
        if not isinstance(entry, cache_list_types):
            return entry, None, None
        members = list(entry)
        if layer_idx in self.args.kv_source_layers:
            return members[0], members[1], members[2]
        return members[0], None, None

    def _tail_plan(self, entry, offset, L, B, fused, capture_layers=None):
        """(prompt end, first tail layer, window history, keep rows) when this
        chunk runs under an armed prompt end (``_gmlx_prefill_end`` on the
        first cache entry), else None. A chunk that reaches the end clears the
        arm. Layers past the last kv-source layer then run only the rows the
        layers after them can still reach: the last layer needs the trailing
        ``keep`` rows, and each layer before it one window more. Once a chunk
        has run the tail, those layers hold only that, so a later chunk runs
        the tail too, even one that starts in the last window or one narrow
        enough for the fused route, which it then leaves. Only the prompt's
        last row alone may leave it: every tail layer then holds the window
        that row reads. (ds4 decoder suffix) The mark of a run tail names the
        end and the column the next chunk of that prefill starts at, so a
        prefill left after a tail chunk passes nothing to the next one."""
        end = getattr(entry, "_gmlx_prefill_end", None)
        if end is None or B != 1:
            return None
        end = int(end)
        keep = max(1, int(getattr(entry, "_gmlx_prefill_keep", 1) or 1))
        start = offset
        if isinstance(start, mx.array):
            start = int(start.item()) if start.size == 1 else None
        ran = (start is not None
               and getattr(entry, "_gmlx_prefill_tail_ran", None) == (end, start))
        entry._gmlx_prefill_tail_ran = None
        if offset + L >= end:
            entry._gmlx_prefill_end = None
            entry._gmlx_prefill_keep = 1
        hist = (self.args.sliding_window or 0) - 1
        sources = self.args.kv_source_layers
        must = ran and (L > 1 or offset + L < end)
        if (
            (fused and not must) or B != 1 or hist <= 0 or not sources
            or offset + L > end
            or (end - keep - hist <= offset and not must)
            or not _prefill_tail_on()
        ):
            return None
        first = max(sources)
        if capture_layers is not None and any(i < first for i in capture_layers):
            return None
        if offset + L < end and start is not None:
            entry._gmlx_prefill_tail_ran = (end, start + L)
        return end, first, hist, keep

    def _limit_feeder_pass(self, tail, offset, L):
        """Tell the prefill feeder the last layer whose experts this pass
        uses, so it stages nothing for the layers the tail skips."""
        feeder = None
        for layer in self.layers:
            feeder = getattr(
                getattr(layer.ffn, "switch_mlp", None), "_kq_feeder", None
            )
            if feeder is not None:
                break
        if feeder is None or not hasattr(feeder, "limit_pass"):
            return
        last = None
        if tail is not None:
            end, first, hist, keep = tail
            n = len(self.layers)
            last = first - 1
            for idx in range(first, n):
                if end - keep - hist * (n - 1 - idx) < offset + L:
                    last = idx
        feeder.limit_pass(last)

    def _touch_window(self, local, B, dtype):
        """A never-written tail window cache gets an empty state (the
        generation loop evaluates every cache after a chunk). Its offset
        counts the rows it holds, as the rotating cache expects."""
        if local is None:
            return
        is_empty = (
            local.empty()
            if getattr(local, "is_paged", False)
            else getattr(local, "keys", None) is None
        )
        if is_empty:
            local.update_and_fetch(
                mx.zeros((B, 1, 0, self.args.head_dim), dtype=dtype),
                mx.zeros((B, 1, 0, 0)),
            )

    def _history_slot(self, cache, cache_list_types):
        """The engram token history, held on the first engram layer."""
        ids = self.args.engram_layer_ids
        if not ids or cache is None or cache[ids[0]] is None:
            return None
        entry = cache[ids[0]]
        if not isinstance(entry, cache_list_types):
            return None
        member = list(entry)[-1]
        return member if hasattr(member, "cache") else None

    def plan_rows_ahead(
        self,
        next_ids: mx.array,
        n: int,
        token_mask: Optional[mx.array] = None,
    ) -> None:
        """``next_ids`` [B, T] follow the ``n`` tokens of the next call.
        That call starts their table reads behind its own, so a prefill
        chunk finds the rows of its first engram layer read."""
        object.__setattr__(self, "_rows_plan", (int(n), next_ids, token_mask))

    def _hold_rows_ahead(
        self, inputs: mx.array, history: mx.array, has_left_pad: bool = False
    ) -> None:
        plan = self.__dict__.pop("_rows_plan", None)
        if plan is None or has_left_pad:
            return
        n, next_ids, token_mask = plan
        if inputs.shape[1] != n or next_ids.shape[0] != inputs.shape[0]:
            return
        if self.engram_embed is not None:
            hold = getattr(self.engram_embed, "hold_ahead", None)
            if hold is not None:
                hold(self.engram_hash(next_ids, history, token_mask)[0])
            return
        ahead_ids = None
        for layer in self.layers:
            embed = getattr(layer.engram, "embed", None)
            hold = getattr(embed, "hold_ahead", None)
            if hold is not None:
                if ahead_ids is None:
                    ahead_ids = self.engram_hash(next_ids, history, token_mask)[0]
                s = layer.engram_slot
                hold(ahead_ids[:, :, s:s + 1, :])

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
        input_embeddings: Optional[mx.array] = None,
        image_mask: Optional[mx.array] = None,
        capture_layers: Optional[tuple] = None,
    ):
        from gmlx.cache.kv_cache import CacheList

        if cache is None:
            cache = [None] * len(self.layers)
        mask_cache, _, _ = self._split_cache(0, cache[0], CacheList)
        offset = mask_cache.offset if mask_cache is not None else 0
        if isinstance(offset, mx.array):
            # The step's position for every layer. Batch caches rebind
            # their offset on update; the copy holds it even for a cache
            # that adds to the array in place.
            offset = mx.array(offset)

        # Image tokens take no part in an n-gram and get no engram write.
        hash_mask = None if image_mask is None else ~image_mask
        engram_mask = hash_mask
        if image_mask is not None:
            # Image ids sit past the vocab: clamp before every gather
            # (embedding, n-gram token map). The container supplies the
            # embeddings for those rows.
            inputs = mx.where(image_mask, mx.zeros_like(inputs), inputs)
        row_ids = new_history = None
        has_left_pad = False
        if self.engram_hash is not None:
            slot = self._history_slot(cache, CacheList)
            history = slot[0] if slot is not None else None
            left_pad_mask = None
            valid_lengths = None
            if slot is not None and not slot.mask_excludes_nothing(inputs.shape[1]):
                slot_mask = slot.make_mask(inputs.shape[1])
                if slot_mask is not None:
                    if slot.left_padding is not None:
                        left_pad_mask = ~slot_mask
                        has_left_pad = True
                    elif slot.lengths is not None:
                        valid_lengths = slot.lengths
                    engram_mask = (
                        slot_mask
                        if engram_mask is None
                        else (engram_mask & slot_mask)
                    )
            row_ids, new_history = self.engram_hash(
                inputs,
                history,
                hash_mask,
                left_pad_mask=left_pad_mask,
                valid_lengths=valid_lengths,
            )
            if slot is not None:
                slot[0] = new_history
                if slot._left_padding is not None or slot._lengths is not None:
                    slot.advance(inputs.shape[1])

        h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        h = mx.contiguous(
            mx.broadcast_to(
                h[:, :, None, :],
                (h.shape[0], h.shape[1], self.args.hc_mult, h.shape[2]),
            )
        )
        mask = create_attention_mask(
            h[:, :, 0, :], mask_cache,
            window_size=self.args.sliding_window, return_array=True,
        )

        shared_rows = None
        slot_rows = None
        layer_rows = {}
        if row_ids is not None:
            # File-backed tables read their rows off-thread from here on,
            # under the layers that run before each engram.
            if self.engram_embed is not None:
                pf = getattr(self.engram_embed, "prefetch", None)
                if pf is not None:
                    pf(row_ids)
                slot_rows = _slot_rows(self.engram_embed, row_ids)
            else:
                for layer in self.layers:
                    embed = getattr(layer.engram, "embed", None)
                    if embed is None:
                        continue
                    s = layer.engram_slot
                    pf = getattr(embed, "prefetch", None)
                    if pf is not None:
                        pf(row_ids[:, :, s, :])
                    got = _slot_rows(embed, row_ids[:, :, s:s + 1, :])
                    if got is not None:
                        layer_rows[layer.layer_idx] = got[0]
            if new_history is not None:
                self._hold_rows_ahead(inputs, new_history, has_left_pad=has_left_pad)
        streams = SharedStreams()
        pre_mix = mx.zeros(
            (h.shape[0], h.shape[1], self.args.hc_mult), dtype=mx.float32
        )
        pre_mix[:, :, 0] = 1.0
        fused = (
            _hc_fused_route()
            and h.dtype in (mx.float16, mx.bfloat16)
            and self.layers[0].attn_hc.m1_fused_ok(h)
        )
        carry = None
        prof = _LAYER_PROFILE and (
            (fused and h.shape[1] == 1) or (_PROFILE_WIDE and h.shape[1] > 1)
        )
        L = h.shape[1]
        tail = self._tail_plan(
            cache[0], offset, L, h.shape[0], fused, capture_layers=capture_layers
        )
        if tail is not None:
            fused = False
        wide_fused = (
            not fused
            and _hc_fused_route()
            and h.dtype in (mx.float16, mx.bfloat16)
            and self.layers[0].attn_hc.wide_fused_ok(h)
        )
        n_layers = len(self.layers)
        from gmlx.tune.capture import capture_active

        if capture_active():
            fused = False
            wide_fused = False
            tail = None
        self._limit_feeder_pass(tail, offset, L)
        cap_set = set(capture_layers) if capture_layers is not None else ()
        captures = {} if cap_set else None
        if (
            fused
            and tail is None
            and image_mask is None
            and not prof
            and not self.training
            and cache[0] is not None
            and _records.enabled()
        ):
            rec_out = _records.run(
                self, h, pre_mix, mask, cache, offset, row_ids, slot_rows,
                layer_rows, engram_mask, capture_layers,
            )
            if rec_out is not None:
                if _VERIFY_LAYER_HOOK is None:
                    _v4._materialize_cache_arrays(cache)
                return rec_out
        hook = _VERIFY_LAYER_HOOK
        for idx, layer in enumerate(self.layers):
            if hook is not None:
                if carry is not None:
                    carry = (hook(idx, carry[0]),) + carry[1:]
                else:
                    h = hook(idx, h)
            # Rows of h are the chunk's last h.shape[1] rows (prefill tail).
            r0 = L - h.shape[1]
            if layer.engram is not None and row_ids is not None and h.shape[1]:
                if prof:
                    import time

                    t0 = time.perf_counter()
                if carry is not None:
                    h, carry = hc_expand_m1(*carry), None
                rows = None
                if slot_rows is not None:
                    rows = slot_rows[layer.engram_slot][:, r0:]
                elif idx in layer_rows:
                    rows = layer_rows[idx][:, r0:]
                elif self.engram_embed is not None:
                    # One gather serves every engram layer.
                    if shared_rows is None:
                        shared_rows = self.engram_embed(row_ids)
                    rows = shared_rows[:, r0:, layer.engram_slot]
                h = layer.engram(
                    h, row_ids[:, r0:, layer.engram_slot, :],
                    engram_mask if engram_mask is None else engram_mask[:, r0:],
                    rows=rows,
                )
                if prof:
                    _prof_mark("engram", idx, h, t0)
            if idx in cap_set:
                if carry is not None:
                    h, carry = hc_expand_m1(*carry), None
                captures[idx] = (
                    h.mean(axis=2)
                    if h.shape[1]
                    else mx.zeros(
                        (h.shape[0], 0, self.args.hidden_size), dtype=h.dtype
                    )
                )
            caches = self._split_cache(idx, cache[idx], CacheList)
            if tail is not None and idx >= tail[1]:
                end, _, hist, keep = tail
                if h.shape[1]:
                    f = end - keep - hist * (n_layers - 1 - idx)
                    lo = min(L, max(0, f - hist - offset))
                    a = min(L, max(0, f - offset))
                    carry_box = [carry] if wide_fused else None
                    if carry_box is None and carry is not None:
                        h, carry = hc_expand_m1(*carry), None
                    h, pre_mix = layer.tail_step(
                        h, pre_mix, caches, offset + r0, streams,
                        inputs[:, a:],
                        image_mask if image_mask is None else image_mask[:, a:],
                        lo - r0, a - lo, idx in self.args.kv_source_layers,
                        carry=carry_box,
                    )
                    if carry_box is not None:
                        carry = carry_box[0]
                elif carry is not None:
                    h, carry = hc_expand_m1(*carry), None
                self._touch_window(caches[0], h.shape[0], h.dtype)
                continue
            if fused:
                h, pre_mix, carry = layer.fused_step(
                    h, pre_mix, carry, mask, caches, offset, streams,
                    inputs, image_mask,
                )
            elif wide_fused:
                carry_box = [carry]
                h, pre_mix = layer._wide_step(
                    h, pre_mix, mask, caches, offset, streams, inputs,
                    image_mask, carry=carry_box,
                )
                carry = carry_box[0]
            else:
                h, pre_mix = layer(
                    h, pre_mix, mask, caches, offset, streams, inputs,
                    image_mask,
                )
        if carry is not None:
            h = hc_expand_m1(*carry)
        if _VERIFY_LAYER_HOOK is None:
            _v4._materialize_cache_arrays(cache)
        out = self.norm(_hc_collapse(h, pre_mix))
        if capture_layers is not None:
            n_out = out.shape[1]
            return out, [
                captures[i][:, -n_out:] if n_out else captures[i][:, :0]
                for i in capture_layers
            ]
        return out


class Model(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.args = config
        self.model_type = config.model_type
        self.model = DeepseekV41Model(config)
        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def __call__(self, inputs: mx.array, cache=None, input_embeddings=None,
                 image_mask=None, **kwargs) -> mx.array:
        out = self.model(inputs, cache, input_embeddings=input_embeddings,
                         image_mask=image_mask)
        if out.shape[1] == 0:
            # A prefill-tail chunk with no row the last layer needs.
            return mx.zeros(
                (out.shape[0], 0, self.args.vocab_size), dtype=out.dtype
            )
        if self.args.tie_word_embeddings:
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
        from gmlx.cache.kv_cache import ArraysCache, CacheList, RotatingKVCache

        args = self.args
        first_engram = args.engram_layer_ids[:1]
        idx_q8 = env_auto_bool("GMLX_DS41_INDEXER_KV_Q8")
        caches = []
        for idx in range(args.num_hidden_layers):
            slots = [RotatingKVCache(max_size=args.sliding_window)]
            if idx in args.kv_source_layers:
                ratio = args.compress_ratios[idx]
                # The latent pool rests in the FP4 form the QAT lands its rows
                # on when the sparse kernels read it directly. The indexer key
                # pool stays fp16 by default (including under --kv-bits) so
                # decode does not dequantize every pooled row per step;
                # GMLX_DS41_INDEXER_KV_Q8=1 opts in to 8-bit group-32 storage.
                pool = DS4PoolingCache(ratio, batch_prefill=True)
                if _qat_enabled() and _v4._pool_fp4_ok():
                    pool.pack_fp4()
                idx_pool = DS4PoolingCache(ratio, batch_prefill=True)
                if idx_q8 is True:
                    idx_pool.fixed_quant = (32, 8)
                    idx_pool.quantize_storage(group_size=32, bits=8)
                else:
                    idx_pool.quantizable = False
                slots += [pool, idx_pool]
            if idx in first_engram:
                slots.append(ArraysCache(1))
            caches.append(slots[0] if len(slots) == 1 else CacheList(*slots))
        return caches

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        n_layers = self.args.num_hidden_layers
        out = {}
        for k, v in weights.items():
            if k.startswith("mtp.") or ".rotary_emb." in k:
                continue
            parts = k.split(".")
            if len(parts) >= 3 and parts[0] == "model" and parts[1] == "layers":
                if parts[2].isdigit() and int(parts[2]) >= n_layers:
                    continue
            out[k] = v

        # wo_a ships 2D; MultiLinear wants (groups, rank, in).
        for idx in range(n_layers):
            prefix = f"model.layers.{idx}.attn.wo_a"
            for key in (f"{prefix}.weight", f"{prefix}.scales", f"{prefix}.biases"):
                arr = out.get(key)
                if arr is not None and arr.ndim == 2:
                    out[key] = arr.reshape(self.args.o_groups, self.args.o_lora_rank, -1)
        return out

    @property
    def cast_predicate(self):
        # Kept in step with loader._FP32_KEEP_BY_MODEL_TYPE["deepseek_v41"].
        keep = (
            "_hc.", ".attn_sink", ".e_score_correction_bias",
            ".gate.weight", ".engram.q_weight", ".engram.k_weight",
            ".engram.gate_weight",
        )

        def predicate(path):
            return not any(k in path for k in keep)

        return predicate


def ensure_registered() -> None:
    """Register deepseek_v4's companions, which this model's caches use."""
    _v4.ensure_registered()
