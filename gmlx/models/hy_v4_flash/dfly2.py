# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Hy4-flash DFly2: the block drafter for Hy4-flash, in llama.cpp's
``dflash`` container with ``dflash.kind = dfly2`` (the B6 MoE drafter).

The round is the one of full Hy4's DFly2 (:mod:`gmlx.models.hy_v4.dfly2`):
no KV of its own and no prefill, one block of ``block_size`` (6) rows, the
anchor and five mask tokens from the anchor's position on, slot 0 adding
the MTP fusion of the anchor's embedding and the target's final hidden
before it. Slot ``k`` predicts the token at ``anchor + k``.

- Three layers, each a gated MLA with per-head sinks and a norm after
  its output projection, then a latent MoE (128 experts, top 3, a shared
  expert) behind a norm before and after, both on plain residuals. Each
  layer reads one target layer's cached keys (33, 37, 41) at the keys
  that layer's pooled indexer picked for the row before the anchor: its
  picked pools, then the group of that row up to it. Up to ``top_k``
  cached keys the context is every key before the anchor. The block rows
  are causal among themselves, as the recipe trains them.
- The final norm, then for each draft row in turn the hidden correction:
  ``h + swiglu([hn; en]) + attn([hn; en])`` with ``hn`` the row's normed
  hidden and ``en`` the normed embedding of the token before it (the
  anchor for slots 0 and 1, else the draft of the slot before). The
  attention is the attentive correction: an MLA read of the last draft
  layer's context and, in a softmax of its own, of the block's slots up
  to the row, added through a per-head tanh gate.

The rope rows of the file are in the interleaved order the target rotates.
Correctness never depends on the drafter: the verify forward emits the
target's tokens. B=1 only.
"""

from __future__ import annotations

import dataclasses
import weakref
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, List

import mlx.core as mx
import mlx.nn as nn

from . import draft_kernels
from . import model as hy
from . import norm_kernels
from . import positions as rope_positions
from gmlx._vendor.mlx_lm.models.mla import MultiLinear
from gmlx.cache.kv_cache import ArraysCache
from gmlx.models.hy_v4 import dfly2 as base

_NEG = -1e30
# Slots a block may hold: the size of the correction's per-slot tables.
MAX_BLOCK_SLOTS = 16


class _Tap:
    """A bound drafter's ``layer_tap`` on its target. It holds the drafter
    weakly: the target keeps no drafter it no longer drafts with."""

    __slots__ = ("drafter", "__weakref__")

    def __init__(self, drafter):
        self.drafter = weakref.ref(drafter)

    def __call__(self, i: int, entry, attn) -> None:
        drafter = self.drafter()
        if drafter is not None:
            drafter._tap(i, entry, attn)


def _unbind(inner_ref, tap: _Tap, attns) -> None:
    """A drafter let go, or bound to another target: its target's tap and
    kept selections go back as before the bind, unless another drafter
    bound the target since."""
    inner = inner_ref()
    if inner is None or inner.layer_tap is not tap:
        return
    inner.layer_tap = None
    for ref in attns:
        attn = ref()
        if attn is not None:
            attn.__dict__.pop("keep_sel", None)
            attn.__dict__.pop("last_sel", None)


@dataclass
class HyV4FlashDFly2Config:
    """``text`` is the target's ModelArgs. ``kv_layers`` / ``index_layers``
    name the target layer each draft layer reads keys / selections from;
    the correction reads the last one's. ``block_size`` is the block total
    a round drafts (bonus and drafts), ``native_block_size`` the trained
    block."""

    text: Any
    kv_layers: tuple
    index_layers: tuple
    mask_token_id: int
    num_heads: int = 32
    top_k: int = 2048
    n_routed_experts: int = 128
    num_experts_per_tok: int = 3
    moe_intermediate_size: int = 1536
    moe_latent_size: int = 1536
    n_shared_experts: int = 1
    routed_scaling_factor: float = 3.998
    swiglu_limit: float = 10.0
    correction_size: int = 3072
    native_block_size: int = 6
    block_size: int = 6
    causal: bool = True
    confidence_head: bool = False

    def attn_args(self):
        """The attention dimensions of a draft layer and the correction."""
        t = self.text
        return SimpleNamespace(
            num_attention_heads=int(self.num_heads),
            qk_nope_head_dim=int(t.qk_nope_head_dim),
            qk_rope_head_dim=int(t.qk_rope_head_dim),
            kv_lora_rank=int(t.kv_lora_rank),
            v_head_dim=int(t.v_head_dim),
            q_lora_rank=int(t.q_lora_rank),
            hidden_size=int(t.hidden_size),
            rms_norm_eps=float(t.rms_norm_eps))

    def moe_args(self):
        """The target's ModelArgs at the drafter's MoE shape."""
        return dataclasses.replace(
            self.text,
            n_routed_experts=int(self.n_routed_experts),
            num_experts_per_tok=int(self.num_experts_per_tok),
            moe_intermediate_size=int(self.moe_intermediate_size),
            moe_latent_size=int(self.moe_latent_size),
            n_shared_experts=int(self.n_shared_experts),
            routed_scaling_factor=float(self.routed_scaling_factor),
            swiglu_limit=float(self.swiglu_limit),
            norm_topk_prob=True)


class FlashDFly2Attention(base.DFly2Attention):
    """Full Hy4's DFly2 attention with Hy4-flash's norm after the output
    projection."""

    def __init__(self, args):
        super().__init__(args)
        self.post_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, x, ctx, rope, offset, causal):
        return self.post_norm(self.unnormed(x, ctx, rope, offset, causal))

    def unnormed(self, x, ctx, rope, offset, causal):
        """The output before ``post_norm``."""
        return super().__call__(x, ctx, rope, offset, causal)


class FlashDFly2Layer(nn.Module):
    """Attention and latent MoE, each with a norm before and after, on
    plain residuals (the trunk layer without hyper-connections)."""

    def __init__(self, attn_args, moe_args):
        super().__init__()
        eps = attn_args.rms_norm_eps
        hidden = attn_args.hidden_size
        self.self_attn = FlashDFly2Attention(attn_args)
        self.mlp = hy.HyV4FlashMoE(moe_args)
        self.input_layernorm = nn.RMSNorm(hidden, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(hidden, eps=eps)
        self.ffn_post_norm = nn.RMSNorm(hidden, eps=eps)

    def __call__(self, h, ctx, rope, offset, causal):
        # Each residual add, and the MoE's shared add, in its norm's
        # dispatch (norm_kernels.add_norm, the ops' bits).
        attn = self.self_attn
        a = attn.unnormed(self.input_layernorm(h), ctx, rope, offset, causal)
        h = norm_kernels.add_norm(attn.post_norm, a, resid=h)
        return hy.ffn_out(self.mlp, self.ffn_post_norm,
                          self.post_attention_layernorm(h), resid=h)


def _f32(x: mx.array) -> mx.array:
    return x if x.dtype == mx.float32 else x.astype(mx.float32)


def _read(qa, q_pe, lat, pe, scale, bias, sink):
    """The absorbed MLA scores in float32 of ``qa`` [1, H, n, R] against
    ``lat`` [1, 1, K, R] and ``q_pe`` against ``pe``, scaled and biased,
    their softmax with a per-head sink in the normalizer (the draft
    layers' weights chain, compiled on the GPU), applied to ``lat``:
    [1, H, n, R] float32."""
    lat = _f32(lat)
    w = base._weights(_f32(qa) @ lat.swapaxes(-1, -2),
                      _f32(q_pe) @ _f32(pe).swapaxes(-1, -2), bias,
                      _f32(sink).reshape(1, -1, 1, 1), scale)
    return w @ lat


class AttentiveCorrection(nn.Module):
    """The attention half of the hidden correction. One corrected row
    queries, from its ``[hn; en]``, the context of the last draft layer
    (the target's picked keys, with a sink) and the block's own slots up
    to itself (each keyed from its own ``[hn; en]``, with a sink and a bias
    by how far back the slot is). The block read is added through a gate
    ``tanh(w . [hn; en] + a[slot])`` per head, and the sum goes through the
    heads' value projection and the output projection."""

    def __init__(self, args, max_slots: int = MAX_BLOCK_SLOTS):
        super().__init__()
        hidden = args.hidden_size
        heads = args.num_attention_heads
        self.num_heads = heads
        self.nope = args.qk_nope_head_dim
        self.rope_dim = args.qk_rope_head_dim
        self.rank = args.kv_lora_rank
        self.scale = (self.nope + self.rope_dim) ** -0.5
        self.q_in = nn.Linear(2 * hidden, args.q_lora_rank, bias=False)
        self.q_a_layernorm = nn.RMSNorm(args.q_lora_rank, eps=args.rms_norm_eps)
        self.q_b_proj = nn.Linear(
            args.q_lora_rank, heads * (self.nope + self.rope_dim), bias=False)
        self.kv_in = nn.Linear(2 * hidden, self.rank + self.rope_dim,
                               bias=False)
        self.kv_a_layernorm = nn.RMSNorm(self.rank, eps=args.rms_norm_eps)
        self.embed_q = MultiLinear(self.nope, self.rank, heads)
        self.unembed_out = MultiLinear(self.rank, args.v_head_dim, heads)
        self.o_proj = nn.Linear(heads * args.v_head_dim, hidden, bias=False)
        self.sinks = mx.zeros((heads,), dtype=mx.float32)
        self.block_sinks = mx.zeros((heads,), dtype=mx.float32)
        self.block_rel_bias = mx.zeros((heads, max_slots), dtype=mx.float32)
        self.block_gate = nn.Linear(2 * hidden, heads, bias=False)
        self.block_gate_bias = mx.zeros((heads, max_slots), dtype=mx.float32)

    def block_key(self, inp: mx.array, rope, pos) -> mx.array:
        """The key row [1, 1, 1, rank + rope] of a slot from its
        ``[hn; en]`` [1, 1, 2H]: the normed latent and the rotated rope
        half, the layout the target's key rows have."""
        lat, pe = mx.split(self.kv_in(inp), [self.rank], axis=-1)
        lat = self.kv_a_layernorm(lat)[:, None]
        pe = rope(pe.reshape(1, 1, 1, self.rope_dim), pos)
        return mx.concatenate([lat, pe.astype(lat.dtype)], axis=-1)

    def __call__(self, inp: mx.array, ctx, keys: mx.array, rope, pos,
                 slot: int) -> mx.array:
        """The read of slot ``slot`` [1, 1, H] from its ``[hn; en]``.
        ``ctx`` is the last draft layer's (latent, k_pe, bias); ``keys``
        the block's key rows [1, 1, slot + 1, rank + rope], this slot's
        last."""
        q = self.q_b_proj(self.q_a_layernorm(self.q_in(inp)))
        q = q.reshape(1, 1, self.num_heads, -1).transpose(0, 2, 1, 3)
        q_nope, q_pe = mx.split(q, [self.nope], axis=-1)
        q_pe = rope(q_pe, pos)
        qa = self.embed_q(q_nope)

        c_lat, c_pe, c_bias = ctx
        read = _read(qa, q_pe, c_lat, c_pe, self.scale, c_bias, self.sinks)

        b_lat, b_pe = mx.split(keys, [self.rank], axis=-1)
        back = slot - mx.arange(slot + 1)
        gate = mx.tanh(self.block_gate(inp).astype(mx.float32)
                       + self.block_gate_bias[:, slot])
        read = read + _read(
            qa, q_pe, b_lat, b_pe, self.scale,
            self.block_rel_bias[:, back][None, :, None, :],
            self.block_sinks) * gate.reshape(1, -1, 1, 1)

        o = self.unembed_out(read.astype(inp.dtype))
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(1, 1, -1))


class FlashHiddenCorrection(base.HiddenCorrection):
    """Full Hy4's SwiGLU correction plus the attentive correction."""

    def __init__(self, args, intermediate: int):
        hidden, eps = args.hidden_size, args.rms_norm_eps
        super().__init__(hidden, intermediate, eps)
        self.attn = AttentiveCorrection(args)

    def ffn(self, inp: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(inp)) * self.up_proj(inp))


def _walk_slot(entry):
    """The image-position walk an engram layer's cache entry ends with."""
    inner = getattr(entry, "caches", None)
    if not inner:
        return None
    member = inner[-1]
    return member if isinstance(member, ArraysCache) else None


class HyV4FlashDFly2Drafter(base.HyV4DFly2Drafter):
    """The Hy4-flash DFly2 drafter under the BatchDrafterProtocol (owned
    engine). The round, the row cut and the stash follow full Hy4's; the
    layers, the context and the correction are Hy4-flash's."""

    # Full Hy4's levers, the one-submit verify among them. The doubling
    # marks up to this target's layer count.
    verify_marks = frozenset({1, 2, 4, 8, 16, 32})
    # That verify waits for the round's row cut (GMLX_SPEC_VERIFY_AHEAD 0).
    verify_ahead = 0

    @property
    def round_levers(self) -> frozenset:
        """Full Hy4's, less cut_predict: a verify after a cut round waits
        for the cut, where Hy4-flash rounds measured faster than built at
        the last cut's width."""
        return super().round_levers - {"cut_predict"}

    def __init__(self, config: HyV4FlashDFly2Config):
        nn.Module.__init__(self)
        self.config = config
        if len(config.kv_layers) != len(config.index_layers):
            raise ValueError("DFly2: one kv layer and one index layer per "
                             "draft layer")
        n = int(config.native_block_size)
        if not 2 <= n <= MAX_BLOCK_SLOTS:
            raise ValueError(f"DFly2: a block of {n} slots; the correction "
                             f"covers 2 to {MAX_BLOCK_SLOTS}")
        attn = config.attn_args()
        moe = config.moe_args()
        eps, hidden = attn.rms_norm_eps, attn.hidden_size
        self.layers = [FlashDFly2Layer(attn, moe) for _ in config.kv_layers]
        self.norm = nn.RMSNorm(hidden, eps=eps)
        self.fusion = base.MTPFusion(hidden, eps)
        self.correction = FlashHiddenCorrection(attn, config.correction_size)
        causal = (mx.triu(mx.full((n, n), _NEG, dtype=mx.float32), k=1)
                  if config.causal else mx.zeros((n, n), dtype=mx.float32))
        object.__setattr__(self, "_causal", causal)
        object.__setattr__(self, "_embed", None)
        object.__setattr__(self, "_rope", None)
        object.__setattr__(self, "_lm_head_fn", None)
        object.__setattr__(self, "_kpool", int(config.text.index_kpool))
        object.__setattr__(self, "_walk_layer", (
            int(config.text.engram_layer_ids[0])
            if config.text.engram_layer_ids else None))
        object.__setattr__(self, "_tapped", frozenset(config.kv_layers)
                           | frozenset(config.index_layers))
        # Target layer -> (cache entry ref, selection, cache offset after
        # the call) from the last target forward; the walk layer's entry
        # under "walk". Weak, so a finished request's cache is not kept.
        object.__setattr__(self, "_reads", {})
        # The last draft layer's context and the block's rope offset, for
        # the correction of the round's rows.
        object.__setattr__(self, "_round", None)
        object.__setattr__(self, "row_floor", 0.0)
        object.__setattr__(self, "conf_floor", 0.0)
        object.__setattr__(self, "_pending_cut", None)
        self.accept_lens: List[float] = []
        self.draft_lens: List[int] = []

    # --- binding ------------------------------------------------------------

    def bind(self, target_model) -> "HyV4FlashDFly2Drafter":
        from gmlx.load.modules import lora_base

        lm = getattr(target_model, "language_model", target_model)
        inner = getattr(lm, "model", None)
        if not isinstance(inner, hy.HyV4FlashModel):
            raise AttributeError(
                f"{type(target_model).__name__} is not a Hy4-flash model")
        n_layers = len(inner.layers)
        if max(self._tapped) >= n_layers:
            raise ValueError(
                f"DFly2 reads target layers {sorted(self._tapped)}; the "
                f"target has {n_layers}")
        for i in self.config.kv_layers:
            if inner.args.is_swa(i):
                raise ValueError(
                    f"DFly2 reads the keys of target layer {i}, a "
                    "sliding-window layer whose cache rolls")
        for i in self.config.index_layers:
            attn = inner.layers[i].self_attn
            if attn.indexer is None:
                raise ValueError(
                    f"DFly2 reads the selection of target layer {i}, which "
                    "has no indexer")
            object.__setattr__(attn, "keep_sel", True)
        object.__setattr__(self, "_embed", lora_base(inner.embed_tokens))
        head = getattr(lm, "lm_head", None)
        object.__setattr__(
            self, "_lm_head_fn",
            lora_base(head) if head is not None
            else inner.embed_tokens.as_linear)
        object.__setattr__(
            self, "_rope", inner.layers[self.config.kv_layers[0]].self_attn.rope)
        # A bind per request (the seed stream's) keeps the tap in place.
        prev = self.__dict__.get("_bound")
        if prev is not None:
            if prev[0]() is inner and inner.layer_tap is prev[1]:
                return self
            prev[2]()
        tap = _Tap(self)
        inner.layer_tap = tap
        # Weak, as the target: a drafter that outlives its target pins
        # none of its modules.
        attns = tuple(weakref.ref(inner.layers[i].self_attn)
                      for i in self.config.index_layers)
        done = weakref.finalize(self, _unbind, weakref.ref(inner), tap,
                                attns)
        done.atexit = False
        object.__setattr__(self, "_bound", (weakref.ref(inner), tap, done))
        return self

    def _tap(self, i: int, entry, attn) -> None:
        if entry is None:
            return
        if base._batch_entry(entry):
            # A decode batch's step, with the drafter armless: nothing to
            # read (full Hy4's tap).
            self._reads.clear()
            return
        if i == self._walk_layer:
            self._reads["walk"] = (weakref.ref(entry), None, None)
        if i in self._tapped:
            self._reads[i] = (weakref.ref(entry),
                              getattr(attn, "last_sel", None),
                              base._cache_offset(entry))

    # --- context ------------------------------------------------------------

    def _rope_delta(self) -> int:
        read = self._reads.get("walk")
        entry = read[0]() if read is not None else None
        if entry is None:
            return 0
        return rope_positions.text_delta(_walk_slot(entry))

    def _picked(self, layer: int, anchor: int):
        """The selection [select_k] the indexer of target layer ``layer``
        made for the row before the anchor, or None when it made none
        (every key is in budget) or that row is not in its last call."""
        read = self._reads.get(layer)
        if read is None or read[1] is None:
            return None
        _, sel, end = read
        rows = self._sel_rows(sel)
        row = anchor - 1 - (end - rows)
        if isinstance(row, mx.array):
            # A counted draft: counted_ok saw a row for every count.
            return mx.take(sel[0], row, axis=0).astype(mx.int32)
        if not 0 <= row < rows:
            return None
        return sel[0, row].astype(mx.int32)

    @staticmethod
    def _sel_rows(sel: mx.array) -> int:
        """Rows of the last call in a tapped selection [B, L, select_k]."""
        return int(sel.shape[1])

    def _keys(self, sel, anchor: int):
        """Key positions [top_k] and their keep mask for the row before
        the anchor: each picked pool's members, kept when the pool ends
        before that row's group, then the group's members up to the row.
        Without a selection, every key before the anchor in the last
        ``top_k``."""
        width = int(self.config.top_k)
        if sel is None:
            pos = base._last_keys(anchor, width)
            return pos, pos < anchor
        r = self._kpool
        q = anchor - 1
        group = q // r
        pos = (sel[:, None] * r + mx.arange(r, dtype=mx.int32)).reshape(-1)
        keep = mx.repeat(sel < group, r)
        tail = group * r + mx.arange(r, dtype=mx.int32)
        pos = mx.concatenate([pos, tail])
        keep = mx.concatenate([keep, tail <= q])
        return pos, keep

    def _context(self, layer: int, anchor: int):
        rank = int(self.config.text.kv_lora_rank)
        entry = self._entry(self.config.kv_layers[layer])
        sel = self._picked(self.config.index_layers[layer], anchor)
        kv_c = hy.split_cache(entry)[0]
        if sel is not None and not (
            getattr(kv_c, "is_paged", False)
            and not getattr(kv_c, "_dense_fallback", False)
            and not kv_c.lease.single_run
        ):
            keys = kv_c.keys
            if draft_kernels.context_eligible(keys, sel, rank):
                return draft_kernels.context(keys, sel, anchor, self._kpool,
                                             rank)
        pos, keep = self._keys(sel, anchor)
        keep = keep & (pos < anchor)
        lat, pe = base.target_rows(entry, mx.where(keep, pos, 0), rank)
        bias = mx.where(keep, 0.0, _NEG).astype(mx.float32)
        return lat, pe, bias

    # --- draft --------------------------------------------------------------

    def block_hidden(self, anchor_tok: mx.array, h_prev: mx.array,
                     ctxs: list, offset) -> mx.array:
        # Every corrected row reads the last layer's context in float32:
        # one cast a round, not two a row.
        lat, pe, bias = ctxs[-1]
        object.__setattr__(self, "_round", ((_f32(lat), _f32(pe), bias),
                                            offset))
        return super().block_hidden(anchor_tok, h_prev, ctxs, offset)

    def chain(self, h: mx.array, anchor_tok: mx.array, n: int, pick,
              confidence: bool = False, probe: bool = False):
        """Logits [n, vocab] of draft rows 1..n and the tokens [n] ``pick``
        draws from them, each row corrected on the token the row before
        drew. The block keys of the attentive correction grow a slot a
        row, slot 0 keyed on the anchor as slot 1 is."""
        if confidence:
            raise RuntimeError("Hy4-flash DFly2 has no confidence head")
        ctx, offset = self._round
        corr = self.correction
        hn = corr.hidden_norm(h)
        prev = corr.embed_norm(
            self._embed(anchor_tok.reshape(1, 1).astype(mx.int32)).astype(
                h.dtype))
        keys = [corr.attn.block_key(
            mx.concatenate([hn[:, :1], prev], axis=-1), self._rope, offset)]
        rows, toks = [], []
        for j in range(1, n + 1):
            inp = mx.concatenate([hn[:, j:j + 1], prev], axis=-1)
            keys.append(corr.attn.block_key(inp, self._rope, offset + j))
            c = (h[:, j:j + 1] + corr.ffn(inp)
                 + corr.attn(inp, ctx, mx.concatenate(keys, axis=2),
                             self._rope, offset + j, j))
            logits = self._lm_head_fn(c).reshape(1, -1).astype(mx.float32)
            tok = pick(logits).reshape(1)
            rows.append(logits[0])
            toks.append(tok)
            prev = corr.embed_norm(
                self._embed(tok.reshape(1, 1).astype(mx.int32)).astype(h.dtype))
        return mx.stack(rows), mx.concatenate(toks), None


# --- weights --------------------------------------------------------------

# llama.cpp's dflash names (dfly2 kind) onto the drafter's tree. Per layer
# (blk.{i}.<key> -> layers.{i}.<value>); ``attn_kv_b`` splits.
_BLK = {
    "attn_norm.weight": "input_layernorm.weight",
    "attn_q_a.weight": "self_attn.q_a_proj.weight",
    "attn_q_a_norm.weight": "self_attn.q_a_layernorm.weight",
    "attn_q_b.weight": "self_attn.q_b_proj.weight",
    "attn_kv_a_mqa.weight": "self_attn.kv_a_proj_with_mqa.weight",
    "attn_kv_a_norm.weight": "self_attn.kv_a_layernorm.weight",
    "attn_sinks.weight": "self_attn.sinks",
    "attn_gate.weight": "self_attn.attn_gate.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "post_attention_norm.weight": "self_attn.post_norm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn_combine_norm.weight": "ffn_post_norm.weight",
    "ffn_gate_inp.weight": "mlp.gate.weight",
    "exp_probs_b.bias": "mlp.gate.e_score_correction_bias",
    "ffn_gate_exps.weight": "mlp.switch_mlp.gate_proj.weight",
    "ffn_up_exps.weight": "mlp.switch_mlp.up_proj.weight",
    "ffn_down_exps.weight": "mlp.switch_mlp.down_proj.weight",
    "ffn_routed_down.weight": "mlp.routed_down.weight",
    "ffn_routed_up.weight": "mlp.routed_up.weight",
    "ffn_gate_shexp.weight": "mlp.shared_experts.gate_proj.weight",
    "ffn_up_shexp.weight": "mlp.shared_experts.up_proj.weight",
    "ffn_down_shexp.weight": "mlp.shared_experts.down_proj.weight",
}
# Drafter-level names; ``corr.attn_kv_b`` splits.
_ROOT = {
    "output_norm.weight": "norm.weight",
    "fusion.enorm.weight": "fusion.enorm.weight",
    "fusion.hnorm.weight": "fusion.hnorm.weight",
    "fusion.eh_proj.weight": "fusion.eh_proj.weight",
    "fusion.gate.weight": "fusion.gate",
    "corr.hidden_norm.weight": "correction.hidden_norm.weight",
    "corr.embed_norm.weight": "correction.embed_norm.weight",
    "corr.ffn_gate.weight": "correction.gate_proj.weight",
    "corr.ffn_up.weight": "correction.up_proj.weight",
    "corr.ffn_down.weight": "correction.down_proj.weight",
    "corr.attn_q_a.weight": "correction.attn.q_in.weight",
    "corr.attn_q_a_norm.weight": "correction.attn.q_a_layernorm.weight",
    "corr.attn_q_b.weight": "correction.attn.q_b_proj.weight",
    "corr.attn_kv.weight": "correction.attn.kv_in.weight",
    "corr.attn_kv_a_norm.weight": "correction.attn.kv_a_layernorm.weight",
    "corr.attn_output.weight": "correction.attn.o_proj.weight",
    "corr.attn_sinks.weight": "correction.attn.sinks",
    "corr.block_sinks.weight": "correction.attn.block_sinks",
    "corr.block_rel_bias.weight": "correction.attn.block_rel_bias",
    "corr.block_gate.weight": "correction.attn.block_gate.weight",
    "corr.block_gate_bias.weight": "correction.attn.block_gate_bias",
}
# Raw float32 leaves: sinks, the router and its bias, the correction's
# per-slot tables.
FP32_KEEP = ("self_attn.sinks", "mlp.gate.", "attn.sinks", "attn.block_")


def file_names(n_layers: int) -> dict:
    """Drafter parameter -> the dflash file's tensor, to name a missing
    one."""
    out = {}
    for i in range(n_layers):
        out.update({f"layers.{i}.{v}": f"blk.{i}.{k}" for k, v in _BLK.items()})
        for leaf in ("embed_q", "unembed_out"):
            out[f"layers.{i}.self_attn.{leaf}.weight"] = (
                f"blk.{i}.attn_kv_b.weight")
    out.update({v: k for k, v in _ROOT.items()})
    for leaf in ("embed_q", "unembed_out"):
        out[f"correction.attn.{leaf}.weight"] = "corr.attn_kv_b.weight"
    return out


def remap_flash_dfly2_arrays(arrays: dict, kquant_meta: dict, *, args,
                             n_layers: int, num_heads: int,
                             sources: dict | None = None):
    """Map a dfly2 ``dflash`` GGUF onto the drafter's tree. ``attn_kv_b``
    (quantized or not) is dequantized and split into ``embed_q`` /
    ``unembed_out``. The tensor set is closed: an unknown name fails the
    load. ``sources``, a dict, takes each placed parameter's file tensor
    (``base.check_weights``)."""
    from gmlx.load.vlm import dequantize_wire

    nope = int(args.qk_nope_head_dim)
    v_dim = int(args.v_head_dim)
    rank = int(args.kv_lora_rank)
    out: dict = {}
    meta: dict = {}

    def put(target: str, name: str):
        out[target] = arrays[name]
        if sources is not None:
            sources[target] = name
        codec = kquant_meta.get(name)
        if codec is not None:
            base_name = name[:-len(".weight")]
            out[target[:-len(".weight")] + ".scales"] = arrays[
                base_name + ".scales"]
            meta[target] = codec

    def split_kv_b(pre: str, name: str):
        w = arrays[name]
        codec = kquant_meta.get(name)
        if codec is not None:
            w = dequantize_wire(w, arrays[name[:-len(".weight")] + ".scales"],
                                codec, mx.bfloat16)
        out[pre + "embed_q.weight"], out[pre + "unembed_out.weight"] = (
            base.split_kv_b(w, name, num_heads, nope, v_dim, rank))

    for name in arrays:
        if name.endswith((".scales", ".biases")):
            continue
        if name.startswith("blk."):
            _, layer, leaf = name.split(".", 2)
            if not layer.isdigit() or int(layer) >= n_layers:
                raise RuntimeError(f"DFly2 remap: unexpected tensor {name!r}")
            if leaf == "attn_kv_b.weight":
                split_kv_b(f"layers.{layer}.self_attn.", name)
            elif leaf in _BLK:
                put(f"layers.{layer}.{_BLK[leaf]}", name)
            else:
                raise RuntimeError(f"DFly2 remap: unexpected tensor {name!r}")
        elif name == "corr.attn_kv_b.weight":
            split_kv_b("correction.attn.", name)
        elif name in _ROOT:
            put(_ROOT[name], name)
        else:
            raise RuntimeError(f"DFly2 remap: unexpected tensor {name!r}")
    for target in ("fusion.gate", "correction.attn.block_rel_bias",
                   "correction.attn.block_gate_bias"):
        if target in meta:
            raise RuntimeError(f"DFly2 remap: {target} is quantized")
    return out, meta
