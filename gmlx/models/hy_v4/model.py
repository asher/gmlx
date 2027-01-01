# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
# Portions copyright (c) 2026 Apple Inc. (mlx-lm deepseek_v32 skeleton, MIT)
"""Vendored mlx-lm-style model for HY4-preview (GGUF arch ``hyv4``).

mlx-lm has no hy_v4 class. The runtime follows the llama.cpp reference
(``src/models/hyv4.cpp``) and recombines mechanisms gmlx already runs:

  1. Absorbed MLA in the DeepSeek-V3.2 shape: q_a/q_b, a 512-wide latent
     plus a 64-wide rope half, and per-head ``embed_q``/``unembed_out``
     up-projections. The score scale is over the MLA head size
     (``256**-0.5``), not the latent width.
  2. Per-head learnable attention sinks. The sink logit joins the softmax
     normalizer, so a token can hold back attention mass from every key.
  3. A sigmoid output gate on the decompressed attention result, applied
     before ``o_proj``.
  4. A DSA lightning indexer on the layers marked "full", selecting the
     top ``index_topk`` keys. Rope covers the last ``qk_rope_head_dim``
     dims of the 128-wide indexer head, the reverse of mlx-lm's
     deepseek_v32. Layers marked "shared" reuse the most recent preceding
     full layer's selection and carry no indexer weights. Below
     ``index_topk`` cached keys the selection is the identity and
     attention is dense.
  5. iHC (independent hyper-connections): 4 parallel residual streams. One
     ``hc_fn`` per sublayer produces 4 ``pre`` gates that collapse the
     streams and 4 ``post`` gates that redistribute the sublayer output.
     There is no sinkhorn/comb term, which is the delta from DeepSeek-V4's
     hyper-connections; the final collapse is deepseek_v4's learned
     ``HyperHead``.
  6. Sigmoid MoE (256 experts top-8, selection-only correction bias,
     renormalized then scaled) with clamped SwiGLU on the routed experts
     only. The leading dense layer and the shared expert are unclamped.

The model has no MTP block: the converter drops the nextn layers. It
drafts with the DFly2 companion (:mod:`gmlx.models.hy_v4.dfly2`), which
reads five layers' cached keys and selections through ``layer_tap``.
"""

import functools
import math
import operator
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import mlx.core as mx
import mlx.nn as nn

from gmlx._vendor.mlx_lm.models.activations import swiglu
from gmlx._vendor.mlx_lm.models.base import BaseModelArgs
from gmlx._vendor.mlx_lm.models.mla import MultiLinear
from gmlx._vendor.mlx_lm.models.rope_utils import initialize_rope
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU

from gmlx.cache import refusals
from gmlx.envflags import env_bool, env_int
from gmlx.cache.attention import create_attention_mask
from gmlx.cache.kv_append import depends_keys, root_values
from gmlx.cache.kv_cache import ArraysCache, CacheList, KVCache, is_plain_kv_cache
from gmlx.cache.row_batch import RowBatchCache
from gmlx.models.deepseek_v4.hyper_connection import HyperHead
from gmlx.models.hy_v4_flash import positions as rope_positions
from gmlx.models.deepseek_v4.model import (
    LimitedSwiGLU,
    _expert_select,
)
from gmlx.models.deepseek_v4.model import (
    ensure_registered as _ds4_ensure_registered,
)
from gmlx.models.hy_v4 import idx_kernels, ihc_kernels
from gmlx.models.hy_v4_flash import row_kernels

# Router pairs (rows x experts) up to which a call takes kq's one-dispatch
# router: decode, and a DFly2 verify of 7 rows at 8 experts.
_ROUTER_KQ_PAIRS = 64

# Slot for the speculative round loop (gmlx.spec.verify_submit): called as
# hook(layer index, array) ahead of each layer of a verify forward and
# returns the array, which it may pass through a kq commit mark or submit.
_VERIFY_LAYER_HOOK = None
# The verify goes in one submission only where the drafter asks for it
# (DFly2), at the drafter's marks: the round loop's other drafters keep
# the stock caps.
_VERIFY_ON_REQUEST = True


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


def sparse_kq_ready(kv_lora_rank, rope_head_dim) -> bool:
    """Whether attention at these latent widths runs on kq's sparse decode
    kernel on this device, which holds no score tensor at any chunk."""
    return (_kq_tail_kernel("sdpa_sparse_decode") is not None
            and kv_lora_rank == 512 and rope_head_dim == 64
            and mx.default_device().type == mx.DeviceType.gpu
            and env_bool("GMLX_HY4_SPARSE_KQ", True))


# Queries per call of kq's sparse decode kernel (its limit). A longer prefill
# chunk runs in blocks of this many.
_KQ_BLOCK = 4096


@functools.cache
def _no_rows(B: int, L: int) -> mx.array:
    """An index list that names no row. Evaluated once."""
    out = mx.full((B, L, 1), -1, dtype=mx.int32)
    mx.eval(out)
    return out


@functools.cache
def _no_window(L: int) -> mx.array:
    """A window mask that drops the one window row, for a call whose keys
    all come through its index list. Evaluated once."""
    out = mx.zeros((L, 1), dtype=mx.bool_)
    mx.eval(out)
    return out


def _zero_values(B: int, L: int, dtype) -> mx.array:
    """What the value slot of a cache that stores keys alone takes: rows of
    zero width. ``root_values`` drops the write after each update."""
    return mx.zeros((B, 1, L, 0), dtype=dtype)


def _keep_writes(kv_cache, idx_cache) -> None:
    """Below the selection width no step reads the indexer's key write, so
    hang it on the keys of ``kv_cache``, which the next step reads, before
    it chains to the step-block eval."""
    if idx_cache is None:
        return
    if getattr(idx_cache, "is_paged", False):
        arrs = idx_cache.pool_eval_arrays()
        if arrs:
            depends_keys(kv_cache, arrs)
        return
    if idx_cache.keys is not None:
        depends_keys(kv_cache, [idx_cache.keys])


@functools.partial(mx.compile, shapeless=True)
def _output_gate_fused(out: mx.array, gate: mx.array) -> mx.array:
    return out * mx.sigmoid(gate).astype(out.dtype)


def _output_gate(out: mx.array, gate: mx.array) -> mx.array:
    """``out * sigmoid(gate)`` with the two ops' bits: one compiled kernel
    on the GPU, the ops on the CPU, where the compiled float16 sigmoid
    skips its rounding."""
    if mx.default_device() == mx.gpu:
        return _output_gate_fused(out, gate)
    return out * mx.sigmoid(gate).astype(out.dtype)


def split_rows(kv: mx.array, kv_lora_rank: int = 512):
    """``(latent, k_pe)`` views of joined key rows [B, 1, S, rank + rope],
    the layout ``HyV4KVCache`` holds."""
    return mx.split(kv, [kv_lora_rank], axis=-1)


def ensure_registered() -> None:
    """Register the deepseek_v4 companions this module borrows from."""
    _ds4_ensure_registered()


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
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
    index_n_heads: int = 0
    index_head_dim: int = 0
    index_topk: int = 0
    index_is_full: List[int] = field(default_factory=list)
    routed_scaling_factor: float = 1.0
    norm_topk_prob: bool = True
    scoring_func: str = "sigmoid"
    swiglu_limit: float = 0.0
    rope_theta: float = 10000.0
    rope_scaling: Optional[Dict] = None
    # Interleaved (consecutive-pair) rope, matching the deployed vLLM
    # (is_neox_style=False) and llama.cpp's LLAMA_ROPE_TYPE_NORM. Kept a
    # config key because transformers 5.15 switched hy_v4 to rotate_half;
    # the GGUF supports either, so the convention is a graph-side choice.
    rope_traditional: bool = True
    # The VL conversion's M-RoPE sections (t, h, w). Its rope rows are in
    # NeoX order, so the synth turns rope_traditional off with them.
    rope_sections: List[int] = field(default_factory=list)
    max_position_embeddings: int = 1048576
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    # The VL container's image slot ids, mirrored for gmlx.cache.apc_media.
    media_token_ids: List[int] = field(default_factory=list)

    def __post_init__(self):
        if self.scoring_func != "sigmoid":
            raise ValueError(
                f"hy_v4 routes sigmoid-only; got {self.scoring_func!r}")
        if self.index_topk and self.index_is_full and not self.index_is_full[0]:
            raise ValueError(
                "hy_v4 layer 0 must own an indexer; nothing precedes it "
                "to share a selection from")


class HyV4KVCache(KVCache):
    """MLA key rows that refuse ``--kv-bits``.

    Each key row is the latent then its rope half (``split_rows``), so
    kq's sparse attention reads the rows in place; the value slot has zero
    width. The rows append in place: a slice write copies the
    whole buffer whenever the step before still holds it, which is every
    step of a pipelined decode (gmlx/cache/kv_append.py).

    Quantized SDPA has no sinks argument, so mlx-lm's helper raises on any
    cache carrying ``bits`` while a sink term is present, and HY4 has
    per-head sinks on every layer. ``kv_quant_unsupported`` is the seam
    ``gmlx.gen.generation.kv_quantization_unsupported`` reads to drop the
    flag up front with a named reason instead of failing at the first
    quantized step (MSAKVCache precedent).
    """

    _kv_routed = True
    _kv_grid = True
    kv_quant_unsupported = True
    # Kept out of batching and the stock KV quant arms (gmlx.cache.refusals).
    to_batch = refusals.refuse_batch
    preserve_auxiliary_kv_state = True
    row_batch_merge = True
    extract = refusals.no_extract

    @classmethod
    def merge(cls, caches, prefix_lens=None):
        """A decode batch's lift calls ``merge(caches)``: the rows join a
        BatchHyV4KVCache as they are. The inherited KVCache merge built a
        padded BatchKVCache, and the indexer then picked its keys over the
        padded rows, so a joined row decoded other tokens than it does
        alone.

        mlx-vlm's prefix cache calls ``merge(entries, prefix_lens)`` on a
        class that defines merge itself. It gets None, as it did before
        this class defined one."""
        if prefix_lens is not None:
            return None
        return BatchHyV4KVCache.merge(caches)

    @classmethod
    def merge_entries(cls, entries):
        """A full layer's CacheList entries (the latent, the indexer keys
        and, on layer 0 of a vision cache, the position walk), merged
        whole by ``CacheList.merge``: each row keeps its indexer cache and
        its walk beside its latent."""
        return BatchHyV4KVCache.merge(entries)


class BatchHyV4KVCache(RowBatchCache):
    """A decode batch's cache on a Hy4 layer: one single-row entry per
    batch row, in batch order (gmlx.cache.row_batch). An entry is the
    row's HyV4KVCache, or its whole CacheList on a full layer. Each row
    runs the single-row attention, with its own key selection, positions
    and mask (HyV4Model.row_plans)."""


def positions_slot(cache):
    """The image-position walk of a VL cache: the last member of layer 0's
    entry (``vlm_model.LanguageModel.make_cache``). None for a text cache."""
    if not cache or cache[0] is None:
        return None
    inner = getattr(cache[0], "caches", None)
    if inner is None or len(inner) < 2:
        return None
    member = inner[-1]
    return member if isinstance(member, ArraysCache) else None


def one_row_cache(cache: list, template: list) -> list:
    """A decode batch's cache of one row as the caches of one sequence:
    each entry of ``template`` (the model's own ``make_cache``) holding
    that row, its keys past the row's left padding, its window unrolled,
    its pools and its token history and image walk as the row's own. A
    verify of several tokens a row runs on these, as after the row's own
    prefill, and a later join lifts them back into a batch through each
    class's ``merge``. An entry already of one sequence is kept."""
    return [_one_row_entry(c, t) for c, t in zip(cache, template)]


def _one_row_entry(entry, template):
    from gmlx.cache.kv_cache import BatchKVCache, BatchRotatingKVCache
    from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache

    if isinstance(entry, BatchHyV4KVCache):
        # Each row already is the row's own entry (gmlx.cache.row_batch).
        if len(entry.rows) != 1:
            raise ValueError(f"hy_v4: a batch of {len(entry.rows)} rows, "
                             "not one")
        return entry.rows[0]
    if getattr(entry, "is_paged_batch", False) and hasattr(entry, "row_cache"):
        if len(entry.rows) != 1:
            raise ValueError(f"hy_v4: a batch of {len(entry.rows)} rows, "
                             "not one")
        pending: list = []
        seen_ids: set[int] = set()
        for attr in ("_extra_deps", "_batch_deps"):
            dep_list = getattr(entry, attr, None)
            if dep_list:
                for a in dep_list:
                    if isinstance(a, mx.array) and id(a) not in seen_ids:
                        seen_ids.add(id(a))
                        pending.append(a)
                dep_list.clear()
        rc = entry.row_cache(0)
        if pending and callable(getattr(rc, "note_extra_deps", None)):
            rc.note_extra_deps(pending)
        return rc
    if getattr(entry, "is_paged", False):
        return entry
    inner = getattr(entry, "caches", None)
    if inner is not None:
        entry.caches = tuple(_one_row_entry(c, t)
                             for c, t in zip(inner, template.caches))
        return entry
    if isinstance(entry, ArraysCache):
        rows = {int(c.shape[0]) for c in entry.cache if c is not None}
        if rows - {1}:
            raise ValueError(f"hy_v4: {sorted(rows)} rows, not one")
        # The slots as they stand: extract slices each one, and an image
        # walk's slot is None before the first image.
        template.cache = list(entry.cache)
        return template
    if not isinstance(entry, (BatchKVCache, BatchRotatingKVCache,
                              DS4BatchPoolingCache)):
        return entry
    rows = (len(entry.remainder) if isinstance(entry, DS4BatchPoolingCache)
            else int(entry.left_padding.shape[0]))
    if rows != 1:
        raise ValueError(f"hy_v4: a batch of {rows} rows, not one")
    solo = entry.extract(0)
    if type(solo) is not type(template):
        # A full layer's BatchKVCache gives a KVCache: the model's own
        # class holds the rows, for its append and its refusals.
        if not (isinstance(template, KVCache) and is_plain_kv_cache(solo)):
            raise TypeError(f"hy_v4: a {type(solo).__name__} row for a "
                            f"{type(template).__name__} layer")
        template.keys, template.values = solo.keys, solo.values
        template.offset = solo.offset
        return template
    if hasattr(template, "quantizable"):
        solo.quantizable = template.quantizable
    return solo


def rope_at(x: mx.array, positions: mx.array, base: float,
            sections, traditional: bool, rope=None) -> mx.array:
    """Rope of ``x`` [..., N, D] at explicit ``positions``: [N], or [N, 3]
    (t, h, w) per row with each rope pair reading its own axis
    (``positions.pair_axes``, llama.cpp's IMROPE). ``traditional`` rotates
    consecutive pairs, else the NeoX halves, as ``mx.fast.rope`` does.
    A ``rope`` module with a table (``_freqs``, periods as ``mx.fast.rope``
    takes them) and an ``mscale`` lends both, so image rows share the
    scaled table of the text rows around them."""
    d = x.shape[-1]
    half = d // 2
    table = getattr(rope, "_freqs", None)
    if table is not None:
        freqs = 1.0 / table.astype(mx.float32)
    else:
        freqs = mx.exp(
            -mx.arange(0, half, dtype=mx.float32) * (math.log(base) / half))
    m = getattr(rope, "mscale", 1.0)
    if m != 1.0:
        x = x * m
    at = positions.astype(mx.float32)
    if at.ndim == 2:
        axes = rope_positions.pair_axes(half, tuple(sections))
        ang = mx.take(at, axes, axis=1) * freqs
    else:
        ang = at[:, None] * freqs
    cos, sin = mx.cos(ang), mx.sin(ang)
    xf = x.astype(mx.float32)
    if traditional:
        x1, x2 = xf[..., 0::2], xf[..., 1::2]
        out = mx.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos],
                       axis=-1).flatten(-2)
    else:
        x1, x2 = xf[..., :half], xf[..., half:]
        out = mx.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos],
                             axis=-1)
    return out.astype(x.dtype)


def _rope_pe(rope, args, x: mx.array, offset, pos) -> mx.array:
    """``x`` rotated at the cache offset, or at a call's image-aware
    positions (``positions.RopePositions``): consecutive from ``pos.start``
    for text, explicit rows where the call holds image slots."""
    if pos is None:
        return rope(x, offset)
    if pos.start is not None:
        return rope(x, pos.start)
    return rope_at(x, pos.rows, args.rope_theta,
                   args.rope_sections or rope_positions.ROPE_SECTIONS,
                   args.rope_traditional, rope)


def split_cache(cache):
    """``(latent_cache, indexer_cache)`` for one layer's cache entry.

    A full layer's entry is a ``CacheList`` of two; a shared layer owns no
    indexer and its entry is the latent cache alone. Carrying an unwritten
    second slot on the 57 shared layers is not free: ``CacheList.state``
    reads ``keys.shape`` on every entry, so an empty slot crashes the
    generation loop's ``mx.eval`` of the cache state. The VL walk
    (``positions_slot``) is never the indexer slot.
    """
    if cache is None:
        return None, None
    inner = getattr(cache, "caches", None)
    if inner is None:
        return cache, None
    second = inner[1] if len(inner) > 1 else None
    return inner[0], (None if isinstance(second, ArraysCache) else second)


class IndependentHyperConnection(nn.Module):
    """One iHC sublayer gate pair.

    ``pre`` collapses the ``hc_mult`` residual streams into the sublayer
    input; ``post`` scales the sublayer output back into each stream. Both
    come from one [2*hc, hc*hidden] mixing matrix over the weightless
    RMSNorm of the flattened streams. ``fn``/``base``/``scale`` are raw
    fp32 arrays, not Linear modules, so the loader's fp32 pins apply by
    name and nn.quantize never visits them.

    The reference runs the whole cycle in fp32: 78 layers x 2 sublayers of
    bf16 rounding on the residual streams compounds.
    """

    def __init__(self, args: ModelArgs):
        super().__init__()
        hc = args.hc_mult
        self.hc_mult = hc
        self.norm_eps = args.rms_norm_eps
        self.hc_eps = args.hc_eps
        self.magnitude = args.hc_magnitude
        self.fn = mx.zeros((2 * hc, hc * args.hidden_size), dtype=mx.float32)
        self.base = mx.zeros((2 * hc,), dtype=mx.float32)
        self.scale = mx.ones((2,), dtype=mx.float32)

    def _mixer(self):
        """The arrays the collapse kernels read as float32."""
        return self.fn, self.base, self.scale

    def _fn_transposed(self):
        # fn is frozen, so materialize the transpose the kernel reads once
        # instead of adding a transpose node per sublayer per step.
        fn_t = getattr(self, "_fn_t", None)
        if fn_t is None:
            fn_t = mx.contiguous(self.fn.T)
            mx.eval(fn_t)
            self._fn_t = fn_t
        return fn_t

    def pre(self, x: mx.array):
        """``x`` [B, L, hc, D] -> (collapsed [B, L, D], post [B, L, hc])."""
        hc = self.hc_mult
        y = x.astype(mx.float32)
        z = mx.fast.rms_norm(y.flatten(-2), None, self.norm_eps)
        mixes = z @ self.fn.T
        pre = mx.sigmoid(
            mixes[..., :hc] * self.scale[0] + self.base[:hc]) + self.hc_eps
        post = self.magnitude * mx.sigmoid(
            mixes[..., hc:] * self.scale[1] + self.base[hc:]) + self.hc_eps
        collapsed = (pre[..., None] * y).sum(axis=-2)
        return collapsed.astype(x.dtype), post

    def pre_norm(self, x: mx.array, norm: nn.RMSNorm):
        """``pre`` with the sublayer norm folded in, one dispatch when the
        fused kernel applies. The collapse feeds nothing but that norm.
        The kernels have no backward, so training takes the ops."""
        if not self.training and ihc_kernels.eligible(
                x, self.hc_mult, self._mixer()):
            return ihc_kernels.front_collapse(
                x, self._fn_transposed(), self.scale, self.base, norm.weight,
                self.hc_eps, self.norm_eps, self.magnitude)
        collapsed, post = self.pre(x)
        return norm(collapsed), post

    def expand_pre_norm(self, y: mx.array, residual: mx.array,
                        post: mx.array, norm: nn.RMSNorm):
        """The ``expand`` that closes the sublayer before, then this
        sublayer's ``pre_norm`` of the streams it leaves: (streams, normed
        collapse, post). One dispatch when the fused kernel applies, with
        the same bits as the two."""
        if (not self.training and y.dtype == residual.dtype
                and os.environ.get("GMLX_HY4_IHC_FUSE", "1") != "0"
                and ihc_kernels.eligible(
                    residual, self.hc_mult, self._mixer())):
            return ihc_kernels.expand_front_collapse(
                y, residual, post, self._fn_transposed(), self.scale,
                self.base, norm.weight, self.hc_eps, self.norm_eps,
                self.magnitude)
        h = self.expand(y, residual, post)
        x, post = self.pre_norm(h, norm)
        return h, x, post

    def expand(self, y: mx.array, residual: mx.array, post: mx.array):
        """``y`` [B, L, D] scaled by ``post`` into each residual stream."""
        # The kernel reads the streams in y's type.
        if (not self.training and y.dtype == residual.dtype
                and ihc_kernels.eligible(residual, self.hc_mult)):
            return ihc_kernels.expand(y, residual, post)
        out = (residual.astype(mx.float32)
               + post[..., None] * y.astype(mx.float32)[..., None, :])
        return out.astype(residual.dtype)

    def expand_head(self, y: mx.array, residual: mx.array, post: mx.array,
                    head: HyperHead, norm: nn.RMSNorm) -> mx.array:
        """``norm(head(self.expand(y, residual, post)))``: the trunk's last
        expand, then the head's mix of the streams and the final norm. The
        head's mix is a collapse with no post gate, so where the kernels
        apply it is ``expand_pre_norm``'s dispatches with the head's mix
        padded to 2*hc rows, and the norm folds into the collapse's
        rounding as there (not the ops' bits). GMLX_HY4_HEAD_KERNEL=0, or
        GMLX_HY4_IHC_FUSE=0 as for ``expand_pre_norm``, takes the ops."""
        w = norm.weight
        if (not self.training and not head.training
                and y.dtype == residual.dtype == w.dtype
                and head.hc_mult == self.hc_mult
                and head.norm_eps == norm.eps
                and env_bool("GMLX_HY4_HEAD_KERNEL", True)
                and os.environ.get("GMLX_HY4_IHC_FUSE", "1") != "0"
                and ihc_kernels.eligible(residual, head.hc_mult, (head.fn,))):
            fn_t, scale, base = _head_mix(head)
            return ihc_kernels.expand_front_collapse(
                y, residual, post, fn_t, scale, base, w, head.hc_eps,
                head.norm_eps, 1.0)[1]
        return norm(head(self.expand(y, residual, post)))


def _head_mix(head: HyperHead):
    """The head's mix as the iHC kernels read it: ``fn`` [hc, hc*D] with
    hc rows of zeros below, transposed, and ``scale`` and ``base`` padded
    to match. The padded post gates come out unread. Built once and kept
    while ``fn``, ``scale`` and ``base`` are the same arrays."""
    got = vars(head).get("_ihc_mix")
    if got is None or not all(map(operator.is_, got[0],
                                  (head.fn, head.scale, head.base))):
        hc = head.hc_mult
        fn_t = mx.contiguous(
            mx.concatenate([head.fn, mx.zeros_like(head.fn)]).T)
        scale = mx.concatenate([head.scale.reshape(-1)[:1].astype(
            mx.float32), mx.ones((1,), dtype=mx.float32)])
        base = mx.concatenate([head.base.astype(mx.float32),
                               mx.zeros((hc,), dtype=mx.float32)])
        mx.eval(fn_t, scale, base)
        got = ((head.fn, head.scale, head.base), fn_t, scale, base)
        object.__setattr__(head, "_ihc_mix", got)
    return got[1:]


# Rows up to which the indexer's float32 weights projection runs as one
# matrix-vector product a row, joined, as it does at one row: the same bits
# as one row at a time. MLX's matmul of a bf16 input by the float32 weight
# at 2 rows or more takes about 60 us a layer against about 18 at 2 rows
# this way (a speculative verify). GMLX_HY4_WPROJ_GEMV_ROWS=1 takes the
# matmul from 2 rows.
_WPROJ_GEMV_ROWS = env_int("GMLX_HY4_WPROJ_GEMV_ROWS", 8)


class HyV4Indexer(nn.Module):
    """DSA lightning indexer: per-token top-k key selection.

    Scores are ``relu(q . k)`` per head, weighted by a per-token head
    projection and summed; both reference scale factors fold into the head
    weights once, before the [B, H, L, S] score tensor exists. Rope covers
    the trailing ``qk_rope_head_dim`` of each 128-wide head.
    """

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.rope_head_dim = args.qk_rope_head_dim
        self.nope_head_dim = self.head_dim - self.rope_head_dim
        self.index_topk = args.index_topk
        self.wq_b = nn.Linear(
            args.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.hidden_size, self.head_dim, bias=False)
        # LayerNorm with weight and bias, at the model's rms eps: the
        # reference plumbs rms_norm_eps into this norm.
        self.k_norm = nn.LayerNorm(self.head_dim, eps=args.rms_norm_eps)
        self.weights_proj = nn.Linear(
            args.hidden_size, self.n_heads, bias=False)
        self.weight_scale = (self.head_dim * self.n_heads) ** -0.5
        self.args = args
        self.rope = initialize_rope(
            dims=args.qk_rope_head_dim,
            base=args.rope_theta,
            traditional=args.rope_traditional,
            max_position_embeddings=args.max_position_embeddings,
            scaling_config=args.rope_scaling,
        )

    def _rope_tail(self, x: mx.array, offset, pos=None) -> mx.array:
        nope, pe = mx.split(x, [self.nope_head_dim], axis=-1)
        return mx.concatenate(
            [nope, _rope_pe(self.rope, self.args, pe, offset, pos)], axis=-1)

    def __call__(
        self,
        x: mx.array,
        qr: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any] = None,
        pos=None,
    ) -> Optional[mx.array]:
        B, L, _ = x.shape
        q = self.wq_b(qr).reshape(
            B, L, self.n_heads, self.head_dim).swapaxes(1, 2)
        k = self.k_norm(self.wk(x)).reshape(B, 1, L, self.head_dim)

        offset = cache.offset if cache is not None else 0
        q = self._rope_tail(q, offset, pos)
        k = self._rope_tail(k, offset, pos)

        if cache is not None:
            k, _ = cache.update_and_fetch(k, _zero_values(B, L, k.dtype))
            root_values(cache)
        if k.shape[2] <= self.index_topk:
            return None

        if (1 < B * L <= _WPROJ_GEMV_ROWS
                and type(self.weights_proj) is nn.Linear):
            w = self.weights_proj.weight.T
            rows = x.reshape(B * L, -1)
            weights = mx.concatenate(
                [rows[r:r + 1] @ w for r in range(B * L)],
                axis=0).reshape(B, L, -1)
        else:
            weights = self.weights_proj(x)
        weights = weights * self.weight_scale
        sel = idx_kernels.select(
            q, k, weights, self.index_topk, offset, mask)
        if sel is not None:
            return sel

        if hasattr(k, "materialize"):
            k = k.materialize()
        scores = q @ k.swapaxes(-1, -2)
        scores = mx.maximum(scores, 0)
        scores = scores * weights.swapaxes(-1, -2)[..., None]
        scores = scores.sum(axis=1, keepdims=True)
        if mask is not None:
            scores = mx.where(mask, scores, -float("inf"))
        return mx.argpartition(scores, kth=-self.index_topk, axis=-1)[
            ..., -self.index_topk:]


# The fused attention kernel caps at head dim 128, so an L>1 MLA forward
# runs composite and materializes a [B, 64, L, S] score tensor, plus a
# second one for the float additive mask the rope half rides in on: ~17 GB
# at an 8192-token chunk against 8192 keys. Past the thresholds below,
# prefill switches to an exact online softmax over [_STREAM_Q x
# _STREAM_BLOCK] tiles. Seeding the running maximum with the sink term
# folds it in without an extra pass, and keeps a query row finite when the
# selection leaves it no visible key.
_STREAM_MIN_KEYS = 4096
_STREAM_BLOCK = 2048
_STREAM_Q = 512
_NEG = mx.array(-1e30, dtype=mx.float32)


def _sparse_disabled() -> bool:
    """``GMLX_HY4_SPARSE_DISABLE=1`` forces dense attention on every layer.

    The reference for the sparse path. A llama.cpp oracle past the top_k
    boundary is expensive here (the STQ1_0 patch has no Metal kernel, so
    the oracle is CPU-only and prefills at ~2.3 tok/s), so the key-selection
    chain is also validated against this model's own dense forward: the two
    must agree wherever the selection is the identity, and must both hold a
    mid-context fact where it is not. The indexer still runs and still
    writes its cache under this flag - only the selection is dropped.
    Read per call so a test can flip it without a module reload.
    """
    return os.environ.get("GMLX_HY4_SPARSE_DISABLE", "") not in ("", "0")


def _tiled_absorbed_attention(q_n, q_pe, latent, k_pe, mask, scale, sinks):
    """Absorbed MQA over the latent plus the rope half, streamed in tiles.

    ``q_n`` [B, H, L, R] (post embed_q), ``q_pe`` [B, H, L, P], ``latent``
    [B, 1, S, R], ``k_pe`` [B, 1, S, P], ``mask`` bool with trailing axes
    [.., L, S] (True = attend) or None, ``sinks`` [H]. Exact online softmax
    in fp32.

    ``mx.depends`` chains every tile on the previous tile's accumulators.
    Without that edge the scheduler sees the score tiles as independent and
    materializes all of them at once, which is worse than the composite
    path this replaces (the glm5_next finding).
    """
    B, H, L, _ = q_n.shape
    S = latent.shape[2]
    m0 = sinks.astype(mx.float32).reshape(1, H, 1, 1)
    outs = []
    prev = None
    for q0 in range(0, L, _STREAM_Q):
        q1 = min(q0 + _STREAM_Q, L)
        qn32 = (q_n[:, :, q0:q1] * scale).astype(mx.float32)
        qp32 = (q_pe[:, :, q0:q1] * scale).astype(mx.float32)
        # Seed the running maximum with the sink logit and its weight with
        # exp(sink - m) = 1: the sink is one more column of the softmax
        # that contributes no value, so it belongs in the normalizer from
        # the start rather than in a correction afterwards.
        m = m0
        lse = mx.ones_like(m0)
        acc = mx.zeros((1, 1, 1, 1), dtype=mx.float32)
        for s0 in range(0, S, _STREAM_BLOCK):
            s1 = min(s0 + _STREAM_BLOCK, S)
            kb = latent[:, :, s0:s1].astype(mx.float32)
            pb = k_pe[:, :, s0:s1].astype(mx.float32)
            if prev is not None:
                kb, pb = mx.depends([kb, pb], prev)
            s = (qn32 @ kb.swapaxes(-1, -2)) + (qp32 @ pb.swapaxes(-1, -2))
            if mask is not None:
                s = mx.where(mask[..., q0:q1, s0:s1], s, _NEG)
            m_new = mx.maximum(m, s.max(axis=-1, keepdims=True))
            p = mx.exp(s - m_new)
            corr = mx.exp(m - m_new)
            acc = acc * corr + p @ kb
            lse = lse * corr + p.sum(axis=-1, keepdims=True)
            m = m_new
            prev = [acc, lse]
        outs.append((acc / lse).astype(q_n.dtype))
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)


class HyV4Attention(nn.Module):
    """Gated absorbed MLA with per-head sinks and DSA key selection.

    Module names follow mlx-lm deepseek_v32 so the DEEPSEEK2-style remap
    rows and KQuantMultiLinear (``embed_q``/``unembed_out``) engage
    unchanged.

    The rope half never enters the SDPA call: its scores are computed
    separately and passed as the float ``mask`` argument, the same trick
    mlx-lm's deepseek_v32 uses. The top-k selection is naturally a bool
    mask, and folding it into those float scores is a requirement here,
    not an accident of the shape: mx.fast SDPA deviates measurably when a
    bool mask and a sinks term meet in the same call.
    """

    reads_paged_kv = True

    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.args = args
        self.num_heads = args.num_attention_heads
        self.qk_nope_head_dim = args.qk_nope_head_dim
        self.qk_rope_head_dim = args.qk_rope_head_dim
        self.q_head_dim = args.qk_nope_head_dim + args.qk_rope_head_dim
        self.v_head_dim = args.v_head_dim
        self.kv_lora_rank = args.kv_lora_rank
        # Over the MLA head size (256), never the 512-wide latent.
        self.scale = self.q_head_dim**-0.5

        hidden = args.hidden_size
        self.q_a_proj = nn.Linear(
            hidden, args.q_lora_rank, bias=args.attention_bias)
        self.q_a_layernorm = nn.RMSNorm(args.q_lora_rank, eps=args.rms_norm_eps)
        self.q_b_proj = nn.Linear(
            args.q_lora_rank, self.num_heads * self.q_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            hidden, args.kv_lora_rank + args.qk_rope_head_dim,
            bias=args.attention_bias)
        self.kv_a_layernorm = nn.RMSNorm(
            args.kv_lora_rank, eps=args.rms_norm_eps)
        self.embed_q = MultiLinear(
            self.qk_nope_head_dim, args.kv_lora_rank, self.num_heads)
        self.unembed_out = MultiLinear(
            args.kv_lora_rank, self.v_head_dim, self.num_heads)
        self.attn_gate = nn.Linear(
            hidden, self.num_heads * self.v_head_dim, bias=False)
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim, hidden, bias=args.attention_bias)

        # Per-head learnable sinks, fp32 (a raw array, not a module).
        self.sinks = mx.zeros((self.num_heads,), dtype=mx.float32)
        self._sinks_cast = None

        self.is_full = bool(
            args.index_topk
            and (not args.index_is_full or args.index_is_full[layer_idx]))
        self.indexer = HyV4Indexer(args) if self.is_full else None

        self.rope = initialize_rope(
            dims=args.qk_rope_head_dim,
            base=args.rope_theta,
            traditional=args.rope_traditional,
            max_position_embeddings=args.max_position_embeddings,
            scaling_config=args.rope_scaling,
        )

    def _kq_ok(self, kv: mx.array) -> bool:
        return (kv.dtype in (mx.float16, mx.bfloat16)
                and sparse_kq_ready(self.kv_lora_rank, self.qk_rope_head_dim))

    def _sinks_as(self, dtype):
        """The sinks in ``dtype``, cast once. The kernel casts them to the
        query dtype on every call it is handed another."""
        src = self.sinks
        held = self._sinks_cast
        if held is None or held[0] is not src or held[1].dtype != dtype:
            cast = src.astype(dtype)
            mx.eval(cast)
            held = self._sinks_cast = (src, cast)
        return held[1]

    def _step_kq(self, q_nope, q_pe, kv, top_k, mask, q=None):
        """Attention on kq's sparse decode kernel over the cache rows
        ``kv``, the queries a batch dimension: every row read whole while
        the cache is within the key budget, the picked rows through the
        index list past it, the rope half as the score-only tail. ``mask``
        is the call's bool [L, S] visibility, None for one query. ``q`` is
        the query rows when the caller has built them. A chunk longer than
        the kernel takes runs in blocks of queries."""
        B, _, L, _ = q_nope.shape
        kernel = _kq_tail_kernel("sdpa_sparse_decode")
        if q is None:
            q = mx.concatenate([self.embed_q(q_nope).astype(kv.dtype),
                                q_pe.astype(kv.dtype)], axis=-1)
        idx = None if top_k is None else top_k[:, 0]
        if idx is not None and idx.dtype not in (mx.int32, mx.uint32):
            idx = idx.astype(mx.int32)
        sinks = self._sinks_as(q.dtype)
        is_view = hasattr(kv, "materialize")
        pool_kernel = (
            _kq_tail_kernel("sdpa_sparse_decode_pool")
            if is_view and idx is not None
            else None
        )
        if is_view and pool_kernel is not None:
            c = kv.cache
            if (
                getattr(c, "is_paged", False)
                and not getattr(c, "is_paged_batch", False)
                and c.lease.admitted
                and (streams_c := c.pool.layer_streams(c.layer_idx)) is not None
                and len(streams_c) >= 1
                and streams_c[0].dtype in (mx.float16, mx.bfloat16)
                and streams_c[0].dtype == q.dtype
            ):
                kv_len = int(c.offset)
                ref, max_rows = c.pool.make_sdpa_pool_ref(
                    [c.lease], c.layer_idx, [kv_len], stream_indices=(0,)
                )
                empty_win = mx.zeros(
                    (B, 1, 0, int(kv.shape[-1])), dtype=q.dtype
                )
                outs = []
                for j0 in range(0, L, _KQ_BLOCK):
                    j1 = min(j0 + _KQ_BLOCK, L)
                    qb = q if j1 - j0 == L else q[:, :, j0:j1]
                    mb = None if mask is None else mask[j0:j1]
                    ib = idx if j1 - j0 == L else idx[:, j0:j1]
                    sel_mask = None
                    if mb is not None:
                        sel_mask = mx.take_along_axis(
                            mx.broadcast_to(mb, (B,) + mb.shape), ib, axis=-1
                        )
                    outs.append(
                        pool_kernel(
                            qb,
                            empty_win,
                            ref,
                            ib,
                            self.scale,
                            sinks=sinks,
                            win_mask=None,
                            sel_mask=sel_mask,
                            score_tail=64,
                            pool_stream_idx=0,
                            max_pool_rows=max_rows,
                        )
                    )
                out = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)
                return self.unembed_out(out)
        if is_view:
            kv = kv.materialize()
        outs = []
        for j0 in range(0, L, _KQ_BLOCK):
            j1 = min(j0 + _KQ_BLOCK, L)
            qb = q if j1 - j0 == L else q[:, :, j0:j1]
            mb = None if mask is None else mask[j0:j1]
            if idx is None:
                outs.append(kernel(
                    qb, kv, kv[:, 0, :1], _no_rows(B, j1 - j0), self.scale,
                    sinks=sinks, win_mask=mb, score_tail=64))
                continue
            ib = idx if j1 - j0 == L else idx[:, j0:j1]
            sel_mask = None
            if mb is not None:
                # A query with fewer visible keys than the budget picks
                # some it cannot see.
                sel_mask = mx.take_along_axis(
                    mx.broadcast_to(mb, (B,) + mb.shape), ib, axis=-1)
            outs.append(kernel(
                qb, kv[:, :, -1:], kv[:, 0], ib, self.scale,
                sinks=sinks, win_mask=_no_window(j1 - j0),
                sel_mask=sel_mask, score_tail=64))
        out = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)
        return self.unembed_out(out)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        top_k: Optional[mx.array] = None,
        pos=None,
    ):
        qr = self.q_a_layernorm(self.q_a_proj(x))
        q_flat = self.q_b_proj(qr)
        compressed = self.kv_a_proj_with_mqa(x)
        gate = self.attn_gate(x)
        if isinstance(cache, BatchHyV4KVCache):
            # The projections ran once for the batch. Each row attends on
            # its own entry, with its own mask, positions and selection:
            # ``mask``, ``pos`` and ``top_k`` are lists by row here
            # (HyV4Model.row_plans), and the selections go back as one.
            outs, picks = [], []
            for i, row in enumerate(cache.rows):
                s = slice(i, i + 1)
                out, pick = self._attend(
                    x[s], qr[s], q_flat[s], compressed[s], gate[s], mask[i],
                    row, None if top_k is None else top_k[i],
                    None if pos is None else pos[i])
                outs.append(out)
                picks.append(pick)
            return self.o_proj(mx.concatenate(outs, axis=0)), picks
        out, top_k = self._attend(x, qr, q_flat, compressed, gate, mask,
                                  cache, top_k, pos)
        return self.o_proj(out), top_k

    def _attend(self, x, qr, q_flat, compressed, gate, mask, cache, top_k,
                pos):
        """One cache entry's gated attention before the output projection:
        ``([B, L, H * v_head_dim], the key selection)``."""
        B, L, _ = x.shape
        q = q_flat.reshape(
            B, L, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
        q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)

        # A full layer's cache is a CacheList (latent, indexer keys); a
        # shared layer owns no indexer, so its cache is the latent alone.
        kv_cache, idx_cache = split_cache(cache)

        offset = kv_cache.offset if kv_cache is not None else 0
        # Where the rope starts: the slot, or the text position after an
        # image. None for rows that hold image slots.
        rope_at_0 = offset if pos is None else pos.start
        mask_ok = ((L == 1 and mask is None)
                   or (isinstance(mask, mx.array) and mask.ndim == 2))
        q_rows = None
        if (mask_ok and rope_at_0 is not None
                and q_flat.dtype == compressed.dtype
                and self._kq_ok(compressed)
                and row_kernels.eligible(
                    compressed, self.kv_a_layernorm, self.rope,
                    self.kv_lora_rank, self.qk_rope_head_dim)):
            # A decode step: the key row and the query rows, a kernel each.
            kv = row_kernels.kv_row(
                compressed, self.kv_a_layernorm, self.rope, rope_at_0)
            q_rows = row_kernels.q_row(
                self.embed_q(q_nope).astype(q_flat.dtype), q_flat,
                self.rope, rope_at_0)
        else:
            compressed, k_pe = mx.split(
                compressed, [self.kv_lora_rank], axis=-1)
            k_pe = k_pe.reshape(
                B, L, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
            latent = mx.expand_dims(self.kv_a_layernorm(compressed), axis=1)
            q_pe = _rope_pe(self.rope, self.args, q_pe, offset, pos)
            k_pe = _rope_pe(self.rope, self.args, k_pe, offset, pos)
            kv = mx.concatenate([latent, k_pe.astype(latent.dtype)], axis=-1)
        if kv_cache is not None:
            kv, _ = kv_cache.update_and_fetch(
                kv, _zero_values(B, L, kv.dtype))
            root_values(kv_cache)

        if self.indexer is not None:
            top_k = self.indexer(x, qr, mask, cache=idx_cache, pos=pos)
        if _sparse_disabled():
            # Drop the selection, but only after the indexer has written its
            # cache: skipping the call would leave the slot unwritten, and
            # CacheList.state reads keys.shape on every entry it holds. The
            # two paths then differ in the selection alone, which is the
            # whole point of the comparison.
            top_k = None

        if kv_cache is not None:
            _keep_writes(kv_cache, idx_cache)

        if mask_ok and self._kq_ok(kv):
            out = self._step_kq(q_nope, q_pe, kv, top_k, mask, q=q_rows)
            out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
            return _output_gate(out, gate), top_k

        if hasattr(kv, "materialize"):
            kv = kv.materialize()
        latent, k_pe = split_rows(kv, self.kv_lora_rank)
        if top_k is not None:
            if L == 1:
                idx = top_k[:, :, 0, :, None]
                latent = mx.take_along_axis(
                    latent,
                    mx.broadcast_to(idx, idx.shape[:-1] + (latent.shape[-1],)),
                    axis=2)
                k_pe = mx.take_along_axis(
                    k_pe,
                    mx.broadcast_to(idx, idx.shape[:-1] + (k_pe.shape[-1],)),
                    axis=2)
                if mask is not None:
                    mask = mx.take_along_axis(mask, top_k, axis=-1)
            else:
                shape = list(top_k.shape)
                shape[-1] = latent.shape[2]
                sparse = mx.zeros(shape, dtype=mx.bool_)
                sparse = mx.put_along_axis(
                    sparse, top_k, mx.array(True), axis=-1)
                mask = sparse if mask is None else (sparse & mask)

        S = latent.shape[2]
        if (L > 1 and not isinstance(mask, str)
                and (L > _STREAM_Q or S > _STREAM_MIN_KEYS)):
            # Deep prefill chunk: exact online softmax over score tiles.
            # The bool mask goes straight in - the tiled path runs its own
            # fp32 softmax, so there is no mx.fast call to keep a float
            # mask for. It needs a materialized mask, so a string ("causal")
            # one keeps the path below; HyV4Model always builds an array.
            bmask = mask
            if bmask is not None and bmask.ndim == 3:
                bmask = bmask[:, None]
            out = _tiled_absorbed_attention(
                self.embed_q(q_nope), q_pe, latent, k_pe, bmask,
                self.scale, self.sinks)
            out = self.unembed_out(out)
            out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
            return out * mx.sigmoid(gate).astype(out.dtype), top_k

        # The rope half rides in as the float additive mask, so the bool
        # selection mask folds into it here. That is a requirement, not an
        # accident of the shape: mx.fast SDPA deviates measurably when a
        # bool mask and a sinks term meet in the same call.
        pe_scores = (q_pe * self.scale) @ k_pe.swapaxes(-1, -2)
        if mask is not None:
            pe_scores = mx.where(
                mask, pe_scores,
                mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype))

        sinks = self.sinks.astype(q_nope.dtype)
        if L == 1:
            out = mx.fast.scaled_dot_product_attention(
                self.embed_q(q_nope), latent, latent,
                scale=self.scale, mask=pe_scores, sinks=sinks)
            out = self.unembed_out(out)
        else:
            k = self.embed_q(latent, transpose=False)
            v = self.unembed_out(latent)
            out = mx.fast.scaled_dot_product_attention(
                q_nope, k, v, scale=self.scale, mask=pe_scores, sinks=sinks)

        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return out * mx.sigmoid(gate).astype(out.dtype), top_k


class HyV4MLP(nn.Module):
    """Plain SwiGLU MLP: the leading dense layer and the shared expert.

    Only the routed experts are clamped; the converter leaves
    ``swiglu_clamp_shexp`` at its 0 default on purpose.
    """

    def __init__(self, args: ModelArgs, intermediate_size: Optional[int] = None):
        super().__init__()
        dim = args.hidden_size
        hidden = intermediate_size or args.intermediate_size
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class HyV4MoEGate(nn.Module):
    """Sigmoid router: the correction bias steers selection only, weights
    are the unbiased sigmoid scores, renormalized then scaled.

    A gate submodule returning ``(inds, weights)`` with an int ``top_k`` -
    the shape stream/moe_experts and stream/lookahead duck-type on.
    """

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.n_routed_experts = args.n_routed_experts
        self.routed_scaling_factor = args.routed_scaling_factor
        self.norm_topk_prob = args.norm_topk_prob
        # fp32 like the F32 wire tensors: sigmoid top-8-of-256 with a
        # correction bias is near-tie-heavy, and llama.cpp routes fp32.
        self.weight = mx.zeros(
            (args.n_routed_experts, args.hidden_size), dtype=mx.float32)
        self.e_score_correction_bias = mx.zeros(
            (args.n_routed_experts,), dtype=mx.float32)

    def __call__(self, x: mx.array):
        if not self.training and row_kernels.batch_router_eligible(
                x, self.weight):
            logits = row_kernels.router_logits(x, self.weight)
        else:
            logits = x.astype(mx.float32) @ self.weight.T
        t = logits.size // self.n_routed_experts
        kernel = _kq_router_kernel()
        if (kernel is not None and t * self.top_k <= _ROUTER_KQ_PAIRS
                and not self.training
                and mx.default_device().type == mx.DeviceType.gpu):
            # Decode and verify widths: score, pick, renormalize and scale
            # in one dispatch. Ties at the boundary go to the lower index
            # here and by argpartition order below; fp32 scores make them
            # rare.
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


def _fused_pairs(args) -> int:
    """The (row, expert) pair count from which a MoE call leaves the fused
    decode kernels: where mlx-kquant's segment GEMM takes a sorted call, at
    1.75 pairs an expert. Under it, the sorted route's per-row kernels read
    HY4's routed codecs slower than the decode kernels do."""
    return -(-7 * int(args.n_routed_experts) // 4)


class HyV4MoE(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.gate = HyV4MoEGate(args)
        self.switch_mlp = SwitchGLU(
            args.hidden_size,
            args.moe_intermediate_size,
            args.n_routed_experts,
            activation=LimitedSwiGLU(args.swiglu_limit),
        )
        # Read by the fused class the loader installs on the experts.
        self.switch_mlp._kq_fused_pairs = _fused_pairs(args)
        # Shared expert: unclamped, and unscaled (routed_scaling_factor is
        # already folded into the routed weights by the gate).
        self.shared_experts = HyV4MLP(
            args, args.moe_intermediate_size * args.n_shared_experts)

    def __call__(self, x: mx.array) -> mx.array:
        inds, scores = self.gate(x)
        if getattr(self.switch_mlp, "_kq_mix_scores", False):
            y = self.switch_mlp(x, inds, scores)
        else:
            y = self.switch_mlp(x, inds)
            if y.ndim == scores.ndim + 1:
                y = (y * scores[..., None].astype(y.dtype)).sum(-2)
        return y + self.shared_experts(x)


class HyV4DecoderLayer(nn.Module):
    """Two iHC cycles per block: collapse, sublayer, redistribute."""

    _gmlx_checkpoint_refusal = (
        "the model forward calls layer.body directly with cross-layer pending "
        "state, bypassing layer.__call__"
    )

    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.self_attn = HyV4Attention(args, layer_idx)
        self.mlp = (
            HyV4MLP(args) if layer_idx < args.first_k_dense_replace
            else HyV4MoE(args))
        self.input_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps)
        self.attn_hc = IndependentHyperConnection(args)
        self.ffn_hc = IndependentHyperConnection(args)

    def __call__(
        self,
        h: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        top_k: Optional[mx.array] = None,
        pos=None,
    ):
        pending, top_k = self.body(h, None, mask, cache, top_k, pos)
        return self.close(pending), top_k

    def body(self, h: mx.array, pending, mask=None, cache=None, top_k=None,
             pos=None):
        """The block up to its last expand, handed back unapplied as
        ``((y, streams, post), top_k)``. ``pending`` is the layer before's,
        and ``h`` is unused then: each expand runs in the dispatch of the
        collapse after it."""
        if pending is None:
            x, post = self.attn_hc.pre_norm(h, self.input_layernorm)
        else:
            h, x, post = self.attn_hc.expand_pre_norm(
                *pending, self.input_layernorm)
        x, top_k = self.self_attn(x, mask=mask, cache=cache, top_k=top_k,
                                  pos=pos)
        h, x, post = self.ffn_hc.expand_pre_norm(
            x, h, post, self.post_attention_layernorm)
        return (self.mlp(x), h, post), top_k

    def close(self, pending) -> mx.array:
        """The streams after a ``body``'s last expand."""
        return self.ffn_hc.expand(*pending)


class HyV4Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [HyV4DecoderLayer(args, i)
                       for i in range(args.num_hidden_layers)]
        self.hc_head = HyperHead(args)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        # Called as tap(layer, cache entry, top_k) after each layer: the
        # DFly2 drafter reads its paired layers' keys and selections.
        self.layer_tap = None

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[List[Any]] = None,
        input_embeddings: Optional[mx.array] = None,
        slot_kinds: Optional[List[int]] = None,
    ) -> mx.array:
        """``slot_kinds`` is each row's kind where the call holds image
        slots (``positions``): TEXT, or an image kind on a row whose
        embedding is an image's. Image slots rotate at their (t, h, w),
        and every row after an image at its moved-on position."""
        have_cache = cache is not None
        if input_embeddings is not None:
            h = input_embeddings
        else:
            h = self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)

        if isinstance(cache[0], BatchHyV4KVCache):
            mask, pos = self.row_plans(h, cache[0].rows, slot_kinds)
        else:
            mask, pos = self._plan(h, [cache[0]], slot_kinds, have_cache)

        # hc_mult exact copies of the embedding: no scaling, no one-hot.
        h = mx.contiguous(mx.broadcast_to(
            h[:, :, None, :],
            (h.shape[0], h.shape[1], self.args.hc_mult, h.shape[2])))

        from gmlx.tune.capture import active_recorder

        rec = active_recorder()
        # Each layer's last expand rides in the next layer's first collapse.
        top_k = pending = prev = None
        tap = self.layer_tap
        hook = _VERIFY_LAYER_HOOK
        for i, (layer, layer_cache) in enumerate(zip(self.layers, cache)):
            if hook is not None:
                # The layer reads the last one's pending output first.
                if pending is not None:
                    pending = (hook(i, pending[0]),) + tuple(pending[1:])
                else:
                    h = hook(i, h)
            pending, top_k = layer.body(h, pending, mask, layer_cache,
                                        top_k=top_k, pos=pos)
            if rec is not None:
                cap_idx = layer.__dict__.get("_gmlx_capture_idx")
                if cap_idx is not None:
                    rec.record(cap_idx, layer.close(pending))
            if tap is not None:
                tap(i, layer_cache, top_k)
            prev = layer
        if pending is not None:
            h = prev.close(pending)

        return self.norm(self.hc_head(h))

    @staticmethod
    def _plan(h, cache, slot_kinds, have_cache=True):
        """The causal mask and rope positions of a call on ``cache``, a
        list led by layer 0's entry. Planning the positions moves the
        walk on, so it runs once per call."""
        latent_cache, _ = split_cache(cache[0])
        mask = create_attention_mask(h, latent_cache, return_array=True)
        slot = positions_slot(cache)
        pos = None
        if slot_kinds is not None or rope_positions.active(slot):
            if have_cache and slot is None:
                raise ValueError(
                    "hy_v4: image slots need the vision model's cache to "
                    "carry their positions")
            pos = rope_positions.plan(
                slot, slot_kinds,
                latent_cache.offset if latent_cache is not None else 0,
                h.shape[1], 0)
        return mask, pos

    def row_plans(self, h, rows, slot_kinds=None):
        """Each batch row's mask and positions, from its own layer 0
        entry, as the call plans them for that row alone."""
        plans = [self._plan(h[i:i + 1], [row], slot_kinds)
                 for i, row in enumerate(rows)]
        return [m for m, _ in plans], [p for _, p in plans]


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = HyV4Model(args)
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

    def make_cache(self):
        # Full layers carry two streams: the latent + rope half, and the
        # indexer keys. Shared layers own no indexer, so they carry the
        # latent alone - an unwritten second slot is not inert, because
        # CacheList.state reads keys.shape on every entry it holds.
        # Per-layer cache shapes are the norm here (qwen4_exp mixes three).
        return [CacheList(HyV4KVCache(), KVCache())
                if layer.self_attn.indexer is not None else HyV4KVCache()
                for layer in self.model.layers]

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
            # iHC mixers and the final collapse head: the reference keeps
            # them fp32 and the streams accumulate over 78 layers.
            if ".attn_hc." in path or ".ffn_hc." in path:
                return False
            if path.startswith("model.hc_head."):
                return False
            # Per-head sinks and the routing pair are semantically fp32.
            if path.endswith("self_attn.sinks"):
                return False
            if "e_score_correction_bias" in path:
                return False
            if path.endswith("mlp.gate.weight"):
                return False
            # Indexer head weights: a sign-free fp32 GEMM decides near-tied
            # key rankings.
            if path.endswith("indexer.weights_proj.weight"):
                return False
            return True

        return predicate

    @property
    def quant_predicate(self):
        def predicate(path, _):
            # nn.quantize visits Linear/Embedding modules; the raw-array
            # leaves (sinks, hc fn/base/scale, gate.weight) are never seen.
            if path.endswith("indexer.weights_proj"):
                return False
            if path.endswith(("indexer.wq_b", "indexer.wk")):
                return {"group_size": 64, "bits": 8}
            return True

        return predicate
