# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Hy4 DFly2: the block drafter for full Hy4 (GGUF arch ``hy_v4_dfly2``).

DFly2 (AngelSpec, the DSpark drafter without its Markov head) has no KV
of its own and no prefill. A round drafts one block of ``block_size`` (7)
rows: the anchor (the last committed token, not yet in the target's
cache) and six copies of the mask token, at the anchor's position on.

- Slot 0 adds the MTP fusion of the anchor's embedding and the target's
  final hidden at the row before it:
  ``gate * eh_proj(concat[enorm(E(anchor)), hnorm(h)])``.
- Five dense layers, each a gated MLA with per-head sinks over the
  target's own cached keys at one paired layer (61, 65, 69, 73, 77) and
  the block's own rows. The context keys are the ones that layer's
  indexer picked for the row before the anchor (every key while the
  cache holds at most ``index_topk``), restricted to keys before the
  anchor. The block rows are causal among themselves.
- The final norm, then for each draft row in turn a residual SwiGLU
  correction over ``concat[hidden_norm(h_j), embed_norm(E(prev))]``,
  where ``prev`` is the token the row before drew, and the target's head.

A row cut keeps the leading drafts the drafter expects to hold, so the
verify skips rows it would most likely throw away; each verify row of
Hy4 routes its own experts. With ``conf_floor`` set, the cut keeps rows
while the product of the trained confidence head's chances, one per
corrected row, stays at or above it. Else ``row_floor`` cuts on the
product of the pick probabilities. The first draft always stays, and the
cut can be left to the engine (``defer_cut``).

The rope rows of the file are in the interleaved (HF) order. A target
whose rope runs NeoX halves (the VL conversion) gets the drafter's rows
permuted to its order at load (``remap_dfly2_arrays``), so both sides
rotate alike. The draft rows rotate with the target's own rope.

Correctness never depends on the drafter: the verify forward emits the
target's tokens. B=1 only.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Any, List, Optional

import mlx.core as mx
import mlx.nn as nn

from . import model as hy
from gmlx.models.hy_v4_flash import positions as rope_positions
from gmlx.spec.dflash_drafter import _note_cut_draft, draw_rows, rows_over_floor
from gmlx.spec.drafter_protocol import DraftStash

_NEG = -1e30


@dataclass
class HyV4DFly2Config:
    """``text`` is the target's ModelArgs. ``kv_layers`` / ``index_layers``
    name the target layer each draft layer reads keys / selections from.
    ``block_size`` is the block total a round drafts (bonus and drafts),
    ``native_block_size`` the trained block."""

    text: Any
    kv_layers: tuple
    index_layers: tuple
    mask_token_id: int
    top_k: int = 2048
    intermediate_size: int = 18432
    correction_size: int = 6144
    native_block_size: int = 7
    block_size: int = 7
    # The file carries the confidence head: one logit per corrected row.
    confidence_head: bool = True


def target_rows(entry, idx: mx.array, rank: int):
    """``(latent, k_pe)`` of rows ``idx`` [K] of one layer's cached keys,
    [1, 1, K, rank] and [1, 1, K, rope]. The drafter's one read of the
    target's cache layout."""
    cache, _ = hy.split_cache(entry)
    if (
        getattr(cache, "is_paged", False)
        and not getattr(cache, "is_paged_batch", False)
        and not getattr(cache, "_dense_fallback", False)
        and cache.lease.admitted
        and not cache.lease.single_run
        and hasattr(cache.pool, "gather_rows_layer")
    ):
        (rows,) = cache.pool.gather_rows_layer(
            [cache.lease],
            cache.layer_idx,
            idx,
            [int(cache.offset)],
            stream_indices=(0,),
        )
        return hy.split_rows(rows, rank)
    return hy.split_rows(mx.take(cache.keys, idx, axis=2), rank)


def _cache_offset(entry) -> int:
    cache, _ = hy.split_cache(entry)
    return int(cache.offset)


def _batch_entry(entry) -> bool:
    """Whether a layer's cache entry is a decode batch's: its offset is an
    array of one per row. The drafter speculates for one sequence, and a
    batch's steps run without it."""
    cache, _ = hy.split_cache(entry)
    return isinstance(getattr(cache, "offset", None), mx.array)


def _last_keys(anchor, width: int) -> mx.array:
    """Positions [width] of the last ``width`` keys before ``anchor`` (an
    int, or an int32 array a counted draft has not read), from 0 while
    there are fewer."""
    if isinstance(anchor, mx.array):
        return mx.maximum(anchor - width, 0) + mx.arange(width, dtype=mx.int32)
    start = max(0, anchor - width)
    return mx.arange(start, start + width, dtype=mx.int32)


def _weights_ops(qk, pp, bias, sink, scale):
    s = (qk + pp) * scale + bias
    total = mx.logaddexp(mx.logsumexp(s, axis=-1, keepdims=True), sink)
    return mx.exp(s - total)


_weights_fused = mx.compile(_weights_ops)


def _weights(qk, pp, bias, sink, scale: float) -> mx.array:
    """The attention weights of the float32 scores ``qk + pp``, scaled and
    biased, against the heads' sinks. On the GPU the chain is compiled:
    three dispatches for the ops' seven. Its sum with the sinks, fused
    with the weights, parts from the ops by up to 15 float32 ulps where a
    sink tops a row's scores; a draft's tokens can move; each still passes
    the target's verify. The ops elsewhere."""
    if mx.default_device() != mx.gpu:
        return _weights_ops(qk, pp, bias, sink, scale)
    return _weights_fused(qk, pp, bias, sink, scale)


class DFly2Attention(nn.Module):
    """Gated absorbed MLA with sinks over a context of target key rows
    plus the block's own rows. Names follow ``hy.HyV4Attention``."""

    def __init__(self, args):
        super().__init__()
        self.num_heads = args.num_attention_heads
        self.nope = args.qk_nope_head_dim
        self.rope_dim = args.qk_rope_head_dim
        self.rank = args.kv_lora_rank
        self.scale = (self.nope + self.rope_dim) ** -0.5
        hidden = args.hidden_size
        self.q_a_proj = nn.Linear(hidden, args.q_lora_rank, bias=False)
        self.q_a_layernorm = nn.RMSNorm(args.q_lora_rank, eps=args.rms_norm_eps)
        self.q_b_proj = nn.Linear(
            args.q_lora_rank, self.num_heads * (self.nope + self.rope_dim),
            bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            hidden, self.rank + self.rope_dim, bias=False)
        self.kv_a_layernorm = nn.RMSNorm(self.rank, eps=args.rms_norm_eps)
        self.embed_q = hy.MultiLinear(self.nope, self.rank, self.num_heads)
        self.unembed_out = hy.MultiLinear(
            self.rank, args.v_head_dim, self.num_heads)
        self.attn_gate = nn.Linear(
            hidden, self.num_heads * args.v_head_dim, bias=False)
        self.o_proj = nn.Linear(
            self.num_heads * args.v_head_dim, hidden, bias=False)
        self.sinks = mx.zeros((self.num_heads,), dtype=mx.float32)

    def __call__(self, x: mx.array, ctx, rope, offset, causal: mx.array):
        """``ctx`` is (latent [1, 1, K, R], k_pe [1, 1, K, P], bias [K]
        float32, 0 kept and -1e30 dropped); ``causal`` the block's [n, n]
        bias."""
        B, n, _ = x.shape
        qr = self.q_a_layernorm(self.q_a_proj(x))
        q = self.q_b_proj(qr).reshape(B, n, self.num_heads, -1)
        q_nope, q_pe = mx.split(q.transpose(0, 2, 1, 3), [self.nope], axis=-1)
        lat, pe = mx.split(self.kv_a_proj_with_mqa(x), [self.rank], axis=-1)
        lat = self.kv_a_layernorm(lat)[:, None]
        pe = pe.reshape(B, n, 1, self.rope_dim).transpose(0, 2, 1, 3)
        q_pe = rope(q_pe, offset)
        pe = rope(pe, offset)

        c_lat, c_pe, c_bias = ctx
        keys = mx.concatenate(
            [c_lat.astype(mx.float32), lat.astype(mx.float32)], axis=2)
        pes = mx.concatenate(
            [c_pe.astype(mx.float32), pe.astype(mx.float32)], axis=2)
        qa = self.embed_q(q_nope).astype(mx.float32)
        k = int(c_bias.shape[0])
        bias = mx.concatenate(
            [mx.broadcast_to(c_bias[None], (n, k)), causal], axis=1)
        sink = self.sinks.astype(mx.float32).reshape(1, -1, 1, 1)
        p = _weights(qa @ keys.swapaxes(-1, -2),
                     q_pe.astype(mx.float32) @ pes.swapaxes(-1, -2),
                     bias, sink, self.scale)
        o = (p @ keys).astype(x.dtype)
        o = self.unembed_out(o).transpose(0, 2, 1, 3).reshape(B, n, -1)
        return self.o_proj(hy._output_gate(o, self.attn_gate(x)))


class DFly2Layer(nn.Module):
    def __init__(self, args, intermediate_size: int):
        super().__init__()
        self.self_attn = DFly2Attention(args)
        self.mlp = hy.HyV4MLP(args, intermediate_size)
        self.input_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, h, ctx, rope, offset, causal):
        h = h + self.self_attn(self.input_layernorm(h), ctx, rope, offset,
                               causal)
        return h + self.mlp(self.post_attention_layernorm(h))


class MTPFusion(nn.Module):
    """``gate * eh_proj(concat[enorm(e), hnorm(h)])``, added to slot 0."""

    def __init__(self, hidden: int, eps: float):
        super().__init__()
        self.enorm = nn.RMSNorm(hidden, eps=eps)
        self.hnorm = nn.RMSNorm(hidden, eps=eps)
        self.eh_proj = nn.Linear(2 * hidden, hidden, bias=False)
        self.gate = mx.zeros((hidden,))

    def __call__(self, e: mx.array, h: mx.array) -> mx.array:
        f = self.eh_proj(mx.concatenate(
            [self.enorm(e), self.hnorm(h.astype(e.dtype))], axis=-1))
        return self.gate.astype(f.dtype) * f


class HiddenCorrection(nn.Module):
    """``h + down(silu(gate(c)) * up(c))``, ``c = concat[hidden_norm(h),
    embed_norm(e)]`` with ``e`` the previous token's embedding."""

    def __init__(self, hidden: int, intermediate: int, eps: float):
        super().__init__()
        self.hidden_norm = nn.RMSNorm(hidden, eps=eps)
        self.embed_norm = nn.RMSNorm(hidden, eps=eps)
        self.gate_proj = nn.Linear(2 * hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(2 * hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def __call__(self, h: mx.array, e: mx.array) -> mx.array:
        c = mx.concatenate(
            [self.hidden_norm(h), self.embed_norm(e.astype(h.dtype))], axis=-1)
        return h + self.down_proj(nn.silu(self.gate_proj(c)) * self.up_proj(c))


class HyV4DFly2Drafter(nn.Module):
    """The DFly2 drafter under the BatchDrafterProtocol (owned engine)."""

    supports_greedy_draft_argmax = True
    prefer_requested_block_size = False
    cap_at_configured_depth = True
    uses_shared_kv = False
    supports_kv_sidecar = False
    requires_owned_engine = True
    supports_q_stash = True
    stochastic_draft = True
    supports_deferred_row_cut = True
    kind_label = "dfly2"
    # The verify in one submission (verify_submit, which the Hy4 targets
    # take only where the drafter asks for it) has its command buffer
    # boundaries ahead of these target layers: the buffers double in
    # length, so the GPU starts on the first layer while the host encodes
    # the rest.
    verify_marks = frozenset({1, 2, 4, 8, 16, 32, 64})

    def __init__(self, config: HyV4DFly2Config):
        super().__init__()
        self.config = config
        args = config.text
        if len(config.kv_layers) != len(config.index_layers):
            raise ValueError("DFly2: one kv layer and one index layer per "
                             "draft layer")
        eps = args.rms_norm_eps
        hidden = args.hidden_size
        self.layers = [DFly2Layer(args, config.intermediate_size)
                       for _ in config.kv_layers]
        self.norm = nn.RMSNorm(hidden, eps=eps)
        self.fusion = MTPFusion(hidden, eps)
        self.correction = HiddenCorrection(hidden, config.correction_size, eps)
        if config.confidence_head:
            self.confidence = nn.Linear(hidden, 1, bias=True)
        n = int(config.native_block_size)
        causal = mx.triu(mx.full((n, n), _NEG, dtype=mx.float32), k=1)
        object.__setattr__(self, "_causal", causal)
        object.__setattr__(self, "_embed", None)
        object.__setattr__(self, "_rope", None)
        object.__setattr__(self, "_lm_head_fn", None)
        object.__setattr__(self, "_tapped", frozenset(config.kv_layers)
                           | frozenset(config.index_layers))
        # Target layer -> (cache entry ref, top_k, cache offset after the
        # call) from the last target forward; layer 0's entry carries the
        # walk. Weak, so a finished request's cache is not kept.
        object.__setattr__(self, "_reads", {})
        # 0 keeps every draft; the loader sets the target family's floors.
        # A confidence floor, with the head, takes the cut over the row
        # floor.
        object.__setattr__(self, "row_floor", 0.0)
        object.__setattr__(self, "conf_floor", 0.0)
        # (keep count, stash, block) of a defer_cut block, until applied.
        object.__setattr__(self, "_pending_cut", None)
        self.accept_lens: List[float] = []
        self.draft_lens: List[int] = []

    # --- binding ------------------------------------------------------------

    def bind(self, target_model) -> "HyV4DFly2Drafter":
        from gmlx.load.modules import lora_base

        lm = getattr(target_model, "language_model", target_model)
        inner = getattr(lm, "model", None)
        if not isinstance(inner, hy.HyV4Model):
            raise AttributeError(
                f"{type(target_model).__name__} is not a Hy4 model")
        n_layers = len(inner.layers)
        if max(self._tapped) >= n_layers:
            raise ValueError(
                f"DFly2 reads target layers {sorted(self._tapped)}; the "
                f"target has {n_layers}")
        object.__setattr__(self, "_embed", lora_base(inner.embed_tokens))
        head = getattr(lm, "lm_head", None)
        object.__setattr__(
            self, "_lm_head_fn",
            lora_base(head) if head is not None
            else inner.embed_tokens.as_linear)
        object.__setattr__(
            self, "_rope", inner.layers[self.config.kv_layers[0]].self_attn.rope)
        inner.layer_tap = self._tap
        return self

    def _tap(self, i: int, entry, top_k) -> None:
        if entry is None:
            return
        if _batch_entry(entry):
            # A decode batch's step, with the drafter armless: nothing to
            # read. The reads of the cache before it are dropped, so a
            # draft never reads a cache the batch left behind.
            self._reads.clear()
            return
        if i == 0:
            self._reads[0] = (weakref.ref(entry), None, None)
        if i in self._tapped:
            self._reads[i] = (weakref.ref(entry), top_k, _cache_offset(entry))

    def _entry(self, layer: int):
        read = self._reads.get(layer)
        entry = read[0]() if read is not None else None
        if entry is None:
            raise RuntimeError(
                "DFly2: no live target cache; bind() must run before the "
                "prefill")
        return entry

    def reset(self, target_model, left_padding: Optional[List[int]] = None):
        if left_padding is not None:
            raise NotImplementedError("HyV4DFly2Drafter is B=1 only")
        self.bind(target_model)
        self.accept_lens = []
        self.draft_lens = []
        return []

    def make_cache(self, left_padding: Optional[List[int]] = None) -> list:
        return []

    def set_shared_kv(self, *args, **kwargs) -> None:
        return None

    # --- context ------------------------------------------------------------

    def _rope_delta(self) -> int:
        """How far the text positions sit past the cache offset: nonzero
        after an image (the walk on layer 0's entry)."""
        read = self._reads.get(0)
        entry = read[0]() if read is not None else None
        if entry is None:
            return 0
        return rope_positions.text_delta(hy.positions_slot([entry]))

    def _context(self, layer: int, anchor: int):
        """The context of the draft layer that reads ``layer`` (keys and
        selection): ``(latent, k_pe, bias)`` over ``top_k`` rows."""
        rank = int(self.config.text.kv_lora_rank)
        width = int(self.config.top_k)
        entry = self._entry(self.config.kv_layers[layer])
        sel = None
        idx_read = self._reads.get(self.config.index_layers[layer])
        if idx_read is not None and idx_read[1] is not None:
            _, top_k, end = idx_read
            rows = self._sel_rows(top_k)
            row = anchor - 1 - (end - rows)
            if isinstance(row, mx.array):
                # A counted draft: counted_ok saw a row for every count.
                sel = mx.take(top_k[0, 0], row, axis=0).astype(mx.int32)
            elif 0 <= row < rows:
                sel = top_k[0, 0, row].astype(mx.int32)
        if sel is None:
            # Every key while the cache is within the budget (the
            # indexer's selection is the identity there), else the last
            # ``width`` keys.
            sel = _last_keys(anchor, width)
        keep = sel < anchor
        lat, pe = target_rows(entry, mx.where(keep, sel, 0), rank)
        bias = mx.where(keep, 0.0, _NEG).astype(mx.float32)
        return lat, pe, bias

    def _anchor(self) -> int:
        return _cache_offset(self._entry(self.config.kv_layers[0]))

    @staticmethod
    def _sel_rows(sel: mx.array) -> int:
        """Rows of the last call in a tapped selection [B, 1, L, k]."""
        return int(sel.shape[2])

    # --- draft --------------------------------------------------------------

    def block_hidden(self, anchor_tok: mx.array, h_prev: mx.array,
                     ctxs: list, offset) -> mx.array:
        """The final-normed rows [1, block, H] of one block."""
        n = int(self.config.native_block_size)
        ids = mx.concatenate(
            [anchor_tok.reshape(1, 1).astype(mx.int32),
             mx.full((1, n - 1), int(self.config.mask_token_id), mx.int32)],
            axis=1)
        e = self._embed(ids)
        x = mx.concatenate(
            [e[:, :1] + self.fusion(e[:, :1], h_prev.reshape(1, 1, -1)),
             e[:, 1:]], axis=1)
        for layer, ctx in zip(self.layers, ctxs):
            x = layer(x, ctx, self._rope, offset, self._causal)
        return self.norm(x)

    def chain(self, h: mx.array, anchor_tok: mx.array, n: int, pick,
              confidence: bool = False, probe: bool = False):
        """Logits [n, vocab] of draft rows 1..n, the tokens [n] ``pick``
        draws from them, each row corrected on the token the row before
        drew, and with ``confidence`` the head's logits [n] on the
        corrected rows (else None). ``probe`` adds the head's logit of row
        n + 1, corrected on the last pick, with no head pass for it."""
        prev = anchor_tok.reshape(1, 1).astype(mx.int32)
        rows, toks, confs = [], [], []
        for j in range(1, n + 1):
            c = self.correction(h[:, j:j + 1], self._embed(prev))
            if confidence:
                confs.append(
                    self.confidence(c).reshape(-1)[:1].astype(mx.float32))
            logits = self._lm_head_fn(c).reshape(1, -1).astype(mx.float32)
            tok = pick(logits).reshape(1)
            rows.append(logits[0])
            toks.append(tok)
            prev = tok.reshape(1, 1).astype(mx.int32)
        if confidence and probe and n + 1 < h.shape[1]:
            c = self.correction(h[:, n + 1:n + 2], self._embed(prev))
            confs.append(self.confidence(c).reshape(-1)[:1].astype(mx.float32))
        return (mx.stack(rows), mx.concatenate(toks),
                mx.concatenate(confs) if confidence else None)

    def _cut_floor(self, sampled_logs: bool) -> tuple:
        """``(floor, on the confidence head)`` of this round's row cut; a
        floor of 0 keeps every draft."""
        if sampled_logs:
            # The sampled walk behind the p/q and top-2 logs has no test of
            # a cut draft, so a cut there would bias the token at the cut.
            return 0.0, False
        conf = float(self.conf_floor or 0.0)
        if conf > 0 and "confidence" in self:
            return conf, True
        return float(self.row_floor or 0.0), False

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
        """One round: the block through the layers, then the corrected
        head over the first ``block_size - 1`` draft rows, cut at the
        confidence or row floor. ``defer_cut`` returns the whole block
        unevaluated and leaves the cut to the caller (``pending_row_cut``,
        ``apply_row_cut``). ``probe_next`` scores the row past the block on
        the confidence head, so a deferred cut's count reads one more when
        that row would have held too.

        The block never reads the bonus on the host. ``lazy_bonus`` marks
        a block drafted behind a verify still in flight, with
        ``last_bonus`` an array not yet read: the block is built whole and
        goes to the GPU in one submit at the end. ``counted`` is
        ``(dead, most)``:
        the target's caches still hold the last verify's ``most + 1`` rows,
        of which the last ``dead`` (an array not read here) are rejected
        and rolled back once the count is known (``counted_ok``). The
        anchor sits ``dead`` rows before the cache's end, and the context
        masks the rows past it: the block a draft after the rollback
        makes."""
        del cache
        object.__setattr__(self, "_pending_cut", None)
        if stash is not None:
            stash.cut = None
        n = int(block_size) - 1
        if not 1 <= n < int(self.config.native_block_size):
            raise RuntimeError(
                f"HyV4DFly2Drafter drafts 1..{self.config.native_block_size - 1}"
                f" tokens a round; got block_size={block_size}")
        if isinstance(last_bonus, mx.array):
            anchor_tok = last_bonus.reshape(-1)[:1].astype(mx.int32)
        else:
            anchor_tok = mx.array([int(last_bonus)], dtype=mx.int32)
        anchor = self._anchor()
        if counted is not None:
            dead = counted[0]
            anchor = anchor - (dead.astype(mx.int32)
                               if isinstance(dead, mx.array) else int(dead))
        ctxs = [self._context(i, anchor) for i in range(len(self.layers))]
        h = self.block_hidden(anchor_tok, hidden, ctxs,
                              anchor + self._rope_delta())
        if not lazy_bonus:
            # The block's hidden runs while the host builds the chain.
            # Behind a verify in flight (lazy_bonus: the counted round and
            # the assumed accept), a submit here would wait in MLX's hold
            # on in-flight command buffers until the verify drains, which
            # leaves the chain's build after it: that block is built whole
            # and goes in one submit at the end.
            mx.async_eval(h)
        vocab = int(self.config.text.vocab_size)
        floor, on_conf = self._cut_floor(
            not greedy and stash is not None
            and (stash.pq is not None or stash.top2 is not None))
        if greedy:
            rows, toks, conf = self.chain(
                h, anchor_tok, n, lambda r: mx.argmax(r, axis=-1), on_conf,
                probe_next)
            if stash is not None:
                draw_rows(rows, None, vocab=vocab, greedy=True,
                          sampler=sampler, stash=stash)
        else:
            def draw(row):
                return draw_rows(row, None, vocab=vocab, greedy=False,
                                 sampler=sampler, stash=stash)[0]

            rows, toks, conf = self.chain(h, anchor_tok, n, draw, on_conf,
                                          probe_next)
        out = toks[None].astype(token_dtype)
        if floor <= 0:
            if lazy_bonus:
                # The one submit: the block runs behind the verify, not
                # at the next round's.
                mx.async_eval(out)
            return out
        if on_conf:
            # Each row's chance to hold, as the head's log-sigmoid.
            lp = -mx.logaddexp(0.0, -conf)
        else:
            picked = mx.take_along_axis(
                rows, toks.astype(mx.int32)[:, None], axis=-1)[:, 0]
            lp = picked - mx.logsumexp(rows, axis=-1)
        keep = rows_over_floor(lp, floor)
        if defer_cut:
            mx.async_eval(out, keep)
            object.__setattr__(self, "_pending_cut", (keep, stash, out))
            return out
        mx.eval(out, keep)
        kept = max(1, min(int(keep.item()), n))
        _note_cut_draft(stash, out, kept)
        _trim_stash(stash, kept)
        return out[:, :kept]

    @property
    def row_cut_pending(self) -> bool:
        """Whether the last block left its row cut to the caller."""
        return self._pending_cut is not None

    @property
    def round_levers(self) -> frozenset:
        """Engine round levers this drafter turns on where their switch is
        unset. The draft is GPU bound, so the verify is built during it at
        the width the last cut kept (cut_predict, draft_one_buffer: same
        output). The verify goes in one submission at ``verify_marks``
        (verify_one_submit), and the block drafted behind it as one buffer
        (GMLX_SPEC_BEHIND_ONE_BUFFER). A verify the round submits at once
        goes to the GPU at each mark as it is built (verify_stream: Hy4
        and Hy4-flash rounds measured faster, same output). With the
        confidence cut, the verify also goes ahead of the cut at that
        width, and the drafter drafts only those rows and scores one more
        (ahead_draft)."""
        levers = {"cut_predict", "draft_one_buffer", "verify_one_submit",
                  "verify_stream"}
        if self.draft_rows_cost:
            levers.add("ahead_draft")
        return frozenset(levers)

    @property
    def draft_rows_cost(self) -> bool:
        """Whether a draft row costs its own chain step and a probed row
        past the block reads the cut: the cut on the confidence head."""
        return self._cut_floor(False)[1]

    def pending_row_cut(self) -> int:
        """Drafts the pending cut keeps. Waits for the draft."""
        keep, _, out = self._pending_cut
        return max(1, min(int(keep.item()), int(out.shape[1])))

    def pending_row_cut_array(self) -> mx.array:
        """The pending cut's keep count as drafted, not read."""
        return self._pending_cut[0]

    def apply_row_cut(self, n: int) -> None:
        """Close the pending cut at ``n`` drafts: the stash keeps the rows
        of the drafts the caller verifies."""
        pend = self._pending_cut
        object.__setattr__(self, "_pending_cut", None)
        if pend is None:
            return
        _note_cut_draft(pend[1], pend[2], n)
        _trim_stash(pend[1], n)

    def discard_block(self) -> None:
        object.__setattr__(self, "_pending_cut", None)

    # --- commit -------------------------------------------------------------
    # The drafter holds no context of its own: the target's caches are its
    # context, and the target's rollback is its trim. So the commit, its
    # undo and its trim have nothing to do, and the next block can be
    # drafted before the round's count is read (draft_block's counted).

    supports_lazy_bonus = True

    def accept_verified_tokens(self, *args, **kwargs) -> None:
        return None

    def accept_mark(self, rows: int):
        return ()

    def accept_undo(self, mark) -> None:
        return None

    def accept_trim(self, mark, dead: int):
        return mark

    def note_bonus(self, token) -> bool:
        return True

    def counted_ok(self, block: int, most: int, ahead: int = 0) -> bool:
        """Whether a ``draft_block(counted=(dead, most))`` of ``block`` rows
        can run before the rollback: the last call of every tapped
        selection is the verify of ``most + 1`` rows ending at the cache's
        end, so the row before any anchor the count leaves is in it."""
        del ahead
        if not 2 <= int(block) <= int(self.config.native_block_size):
            return False
        end = self._anchor()
        if end < int(most) + 1:
            return False
        for layer in self.config.index_layers:
            read = self._reads.get(layer)
            if read is None:
                return False
            if read[1] is not None and (
                    read[2] != end or self._sel_rows(read[1]) != int(most) + 1):
                return False
        return True


def _trim_stash(stash: Optional[DraftStash], n: int) -> None:
    """The engine pairs one stash row with each draft it verifies."""
    if stash is None:
        return
    for rows in (stash.q, stash.pq, stash.top2):
        if rows is not None:
            del rows[n:]


# --- weights --------------------------------------------------------------

_ATTN_PLAIN = ("q_a_proj", "q_a_layernorm", "kv_a_layernorm", "o_proj")
_LAYER_NORMS = ("input_layernorm.weight", "post_attention_layernorm.weight")
_TOP = {
    "final_norm": "norm",
    "mtp_fusion.enorm": "fusion.enorm",
    "mtp_fusion.hnorm": "fusion.hnorm",
    "mtp_fusion.eh_proj": "fusion.eh_proj",
    "hidden_correction.hidden_norm": "correction.hidden_norm",
    "hidden_correction.embed_norm": "correction.embed_norm",
    "hidden_correction.gate_proj": "correction.gate_proj",
    "hidden_correction.up_proj": "correction.up_proj",
    "hidden_correction.down_proj": "correction.down_proj",
    "confidence_head.proj": "confidence",
}


def check_weights(drafter, weights: dict, kquant_meta: dict, *, path: str,
                  shapes: Optional[dict] = None,
                  sources: Optional[dict] = None,
                  file_names: Optional[dict] = None) -> None:
    """Refuse a drafter file that does not fill the drafter: every
    parameter needs a tensor of its shape, and every tensor a parameter.
    A quantized tensor is wire bytes, so its rows are checked, and with
    the file's logical ``shapes`` (GGUF order) and ``sources`` (parameter
    -> file tensor, from the remap) its whole shape. ``file_names`` names
    a missing parameter's tensor in the file. Raises ValueError naming
    each tensor missing, misshapen or left over."""
    from mlx.utils import tree_flatten

    params = dict(tree_flatten(drafter.parameters()))
    names = file_names or {}
    # Two parameters can come from one file tensor (embed_q and
    # unembed_out from attn_kv_b): the tensor is named once.
    missing = list(dict.fromkeys(
        names.get(k, k) for k in sorted(params) if k not in weights))
    wrong = []
    for k in sorted(params):
        w = weights.get(k)
        if w is None:
            continue
        want = tuple(int(x) for x in params[k].shape)
        src = (sources or {}).get(k)
        if k in kquant_meta and shapes and src in shapes:
            got = tuple(int(x) for x in reversed(shapes[src]))
        elif k in kquant_meta:
            got = tuple(int(x) for x in w.shape[:-1]) + want[-1:]
        else:
            got = tuple(int(x) for x in w.shape)
        if got != want:
            wrong.append(f"{src or k} {list(got)} where the drafter takes "
                         f"{list(want)}")
    extra = sorted(k for k in weights if k not in params
                   and not k.endswith((".scales", ".biases")))
    parts = ([f"missing {', '.join(missing)}"] if missing else []) + (
        [f"misshapen {'; '.join(wrong)}"] if wrong else []) + (
        [f"not placed {', '.join(extra)}"] if extra else [])
    if parts:
        raise ValueError(f"{path}: the file does not fit the drafter: "
                         + "; ".join(parts))


def split_kv_b(w: mx.array, name: str, heads: int, nope: int, v_dim: int,
               rank: int) -> tuple:
    """``(embed_q, unembed_out)`` weights from a kv_b [heads * (nope +
    v_dim), rank]: per head the nope rows, then the value rows. A kv_b of
    another shape (MLA lengths that differ from the target's) fails with
    its shape."""
    if tuple(w.shape) != (heads * (nope + v_dim), rank):
        raise ValueError(
            f"DFly2 remap: {name} is {list(w.shape)}; the target's MLA takes "
            f"[{heads} heads x ({nope} key + {v_dim} value rows), {rank}]")
    w = w.reshape(heads, nope + v_dim, rank)
    return (mx.contiguous(w[:, :nope].swapaxes(1, 2)),
            mx.contiguous(w[:, nope:]))


def rope_rows_split(rope: int) -> mx.array:
    """The interleaved rope rows in NeoX order: the first of each pair,
    then the second."""
    return mx.concatenate([mx.arange(0, rope, 2), mx.arange(1, rope, 2)])


def remap_dfly2_arrays(arrays: dict, kquant_meta: dict, *, args,
                       n_layers: int, split_rope: bool,
                       sources: Optional[dict] = None):
    """Map a ``hy_v4_dfly2`` GGUF onto the drafter's tree. ``kv_b_proj``
    splits into ``embed_q`` / ``unembed_out``; with ``split_rope`` the rope
    rows of ``q_b_proj`` and ``kv_a_proj_with_mqa`` go to NeoX order. The
    tensor set is closed: an unknown name fails the load. ``sources``, a
    dict, takes each placed parameter's file tensor (``check_weights``)."""
    heads = int(args.num_attention_heads)
    nope = int(args.qk_nope_head_dim)
    rope = int(args.qk_rope_head_dim)
    v_dim = int(args.v_head_dim)
    rank = int(args.kv_lora_rank)
    perm = rope_rows_split(rope)
    out: dict = {}
    meta: dict = {}

    def put(target: str, name: str, arr):
        out[target] = arr
        if sources is not None:
            sources[target] = name
        codec = kquant_meta.get(name)
        if codec is not None:
            base = name[:-len(".weight")] if name.endswith(".weight") else name
            tbase = (target[:-len(".weight")] if target.endswith(".weight")
                     else target)
            out[tbase + ".scales"] = arrays[base + ".scales"]
            meta[target] = codec

    for name in ("q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj"):
        if any(k.endswith(f"self_attn.{name}.weight") for k in kquant_meta):
            raise RuntimeError(
                f"DFly2 remap: a quantized {name} cannot be rearranged")
    for name, arr in arrays.items():
        if name.endswith((".scales", ".biases")):
            continue
        if not name.startswith("model.dfly_layers."):
            raise RuntimeError(f"DFly2 remap: unexpected tensor {name!r}")
        rest = name[len("model.dfly_layers."):]
        if rest == "mtp_fusion.gate":
            put("fusion.gate", name, arr)
            continue
        mod, _, leaf = rest.rpartition(".")
        if mod in _TOP:
            put(f"{_TOP[mod]}.{leaf}", name, arr)
            continue
        layer, _, sub = rest.partition(".")
        if not layer.isdigit() or int(layer) >= n_layers:
            raise RuntimeError(f"DFly2 remap: unexpected tensor {name!r}")
        pre = f"layers.{layer}."
        if sub.startswith("mlp.") or sub in _LAYER_NORMS:
            put(pre + sub, name, arr)
            continue
        if not sub.startswith("self_attn."):
            raise RuntimeError(f"DFly2 remap: unexpected tensor {name!r}")
        attn = sub[len("self_attn."):]
        if attn.rpartition(".")[0] in _ATTN_PLAIN:
            put(pre + sub, name, arr)
        elif attn == "q_b_proj.weight":
            w = arr
            if split_rope:
                w = w.reshape(heads, nope + rope, -1)
                w = mx.concatenate([w[:, :nope], w[:, nope:][:, perm]], axis=1)
                w = w.reshape(heads * (nope + rope), -1)
            put(pre + sub, name, w)
        elif attn == "kv_a_proj_with_mqa.weight":
            w = arr
            if split_rope:
                w = mx.concatenate([w[:rank], w[rank:][perm]], axis=0)
            put(pre + sub, name, w)
        elif attn == "kv_b_proj.weight":
            (out[pre + "self_attn.embed_q.weight"],
             out[pre + "self_attn.unembed_out.weight"]) = split_kv_b(
                arr, name, heads, nope, v_dim, rank)
        elif attn == "linear_gate.weight":
            put(pre + "self_attn.attn_gate.weight", name, arr)
        elif attn == "learnable_sink_param":
            out[pre + "self_attn.sinks"] = arr.astype(mx.float32)
        else:
            raise RuntimeError(f"DFly2 remap: unexpected tensor {name!r}")
    return out, meta
