# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Qwen3.8-Flash-Next (qwen4exp) MTP: speculative target wrapper + drafter.

The MTP head reaches gmlx as a companion GGUF that the loader autodetects
beside the target, in one of two layouts. Arch ``qwen4exp-mtp`` (built by
the lab's ``extract-qwen4exp-mtp-gguf.py``) keeps the HF ``mtp.*`` tree.
The llama.cpp ``mtp-*.gguf`` sidecar keeps arch ``qwen4exp`` and stores
the head as block ``num_hidden_layers`` with ``nextn.*`` extras, its two
input projections joined into one ``eh_proj`` (see
:data:`QWEN4EXP_NEXTN_MAP`). Reference forward (ollama
``x/models/qwen4_exp`` mtpDraft.Forward):

    e = fc_embedding(pre_fc_norm_embedding(embed(next_token)))      [B,S,D]
    x = fc_hidden(pre_fc_norm_hidden(h_4d)) + e[:, :, None, :]       [B,S,4,D]

The sidecar computes the same x as eh_proj over the per-stream concat
[pre_fc_norm_embedding(e), pre_fc_norm_hidden(h_4d)], embedding half first
(llama.cpp ``src/models/qwen4exp.cpp`` graph_mtp).
    x = layer(x)             # HC + QSA attention + HC + MoE, one layer
    logits = lm_head(hyper_connection_mixer(x))

``h_4d`` is the target's PRE-mixer four-stream hidden ``[B,S,4,D]``; the
rollout feeds the head's own pre-mixer output as the next hidden.
``pre_fc_norm_hidden`` carries one ``[4 * D]`` gamma; per-stream statistics
(grouped) beat the flat reading 6/6 prompts on acceptance (62.8->69.8 pct
class deltas), so grouped is the default; ``GMLX_Q4_MTP_GROUPED_HNORM=0``
restores the flat reading for A/B.

Design mirrors ``deepseek_v4_mtp``: ``Qwen4ExpSpecLM`` subclasses the
vendored ``Model`` so the text remap loads onto it unchanged and adds the
``speculative_*`` hooks; its verify forward records a rollback sink
(``qwen4_exp_model.rollback_verify_sink``) so the GDN scan / conv states and
the PLE history / conv states rewind to the accepted prefix on rejection.
``Qwen4ExpMTPDrafter`` reuses ``QwenMTPDrafter``'s draft algorithm (full
prompt teacher-forced into the head's own KV, seed precomputed at accept)
on the four-stream hidden. A batch keeps one QSA cache a row
(``BatchQSAKVCache``) in the target and in the head, so the rollback and
the head's accept trim each row by its own count.

Correctness is drafter-independent: the verify walk emits the target's own
greedy/sampled tokens, so the drafter sets acceptance (speed), never output.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
from typing import Any, List, Optional

import mlx.core as mx
import mlx.nn as nn

from . import model as q4
from . import verify_bound as _vb
from gmlx.cache.attention import create_attention_mask
from gmlx.envflags import env_bool, env_int
from gmlx.spec.mtp_drafter import QwenMTPDrafter

MTP_ARCH = "qwen4exp-mtp"

# Draft length policy. The round's draft count follows the seed's argmax
# probability, which the engine evaluates with the seed itself, so the
# read waits on nothing and the rollouts stay lazy like a fixed block's.
# GMLX_Q4_MTP_LADDER lists "conf:drafts" steps, highest first; the first
# step whose conf the seed reaches gives the draft count. Measured on
# Flash-Next UD-IQ4_XS, a seed picked at 0.95 or above is accepted 95 to
# 98 percent of the time and one picked under 0.5 about 25 to 55 percent.
# The long steps pay only when the head is on a run: unless the previous
# round accepted every draft, the count is capped at GMLX_Q4_MTP_STREAK_CAP
# (0 lifts the cap). An empty ladder drafts the fixed block.
DRAFT_LADDER_DEFAULT = "0.9:5,0.5:3,0:1"
# By the target file's tokenizer pre-type: Qwen4 drafts up to three on high
# seed confidence, two at mid confidence, and one otherwise.
DRAFT_LADDER_BY_PRE = {q4.QWEN4_PRE: "0.9:3,0.5:2,0:1"}
STREAK_CAP_DEFAULT = 3
BLOCK_LADDER = 6
BLOCK_FIXED = 4


def draft_ladder(pre: str = "") -> tuple:
    """((conf, drafts), ...) highest conf first; () for the fixed block.
    ``pre`` is the target's tokenizer pre-type, which picks the default."""
    default = DRAFT_LADDER_BY_PRE.get(pre, DRAFT_LADDER_DEFAULT)
    spec = os.environ.get("GMLX_Q4_MTP_LADDER", default).strip()
    if not spec or spec == "0":
        return ()
    try:
        return _parse_ladder(spec)
    except ValueError:  # a malformed value keeps the default, like env_int
        return _parse_ladder(default)


def _parse_ladder(spec: str) -> tuple:
    steps = []
    for part in spec.split(","):
        conf, drafts = part.split(":")
        steps.append((float(conf), max(1, int(drafts))))
    return tuple(sorted(steps, reverse=True))


def draft_streak_cap() -> int:
    return max(0, env_int("GMLX_Q4_MTP_STREAK_CAP", STREAK_CAP_DEFAULT))


def default_block_size(pre: str = "") -> int:
    """The block total (drafts + bonus) the drafter requests by default."""
    ladder = draft_ladder(pre)
    if not ladder:
        return BLOCK_FIXED
    return max(BLOCK_FIXED, 1 + max(d for _, d in ladder))

# The llama.cpp sidecar's nextn.* extras on the drafter tree. Its block
# tensors ride the text remap (parse_gguf_name) like a native head's.
QWEN4EXP_NEXTN_MAP = {
    "eh_proj": "eh_proj.weight",
    "enorm": "pre_fc_norm_embedding.weight",
    "hnorm": "pre_fc_norm_hidden.weight",
    "hc_head_norm": "hyper_connection_mixer.norm.weight",
    "hc_head_down": "hyper_connection_mixer.down.weight",
    "hc_head_up": "hyper_connection_mixer.up.weight",
}

# The companion projections whose llama.cpp counterparts take a weight scale:
# the eh_proj halves, attention, and the routed and shared experts.
_COMPANION_SCALED = re.compile(
    r"^(fc_embedding|fc_hidden|layers\.\d+\.self_attn\.[qkvo]_proj"
    r"|layers\.\d+\.mlp\.(switch_mlp|shared_expert)\.(gate|up|down)_proj)$")


@dataclass
class Qwen4ExpMTPConfig:
    """``text`` is the target's ModelArgs; ``block_size`` the block total
    (drafts + bonus) the engine requests by default. ``fused_eh_proj``
    builds the llama.cpp sidecar's single ``eh_proj`` in place of
    ``fc_embedding`` and ``fc_hidden``."""

    text: Any
    block_size: int = 4
    compress_ratio: int = 4
    fused_eh_proj: bool = False


@dataclass
class _SpecOutput:
    """Duck-typed output for the owned engine's ``return_hidden`` calls."""

    logits: mx.array
    hidden_states: List[mx.array]
    shared_kv_states: dict = field(default_factory=dict)
    gdn_states: Optional[list] = None


class Qwen4ExpSpecHooks:
    """The ``speculative_*`` hooks the owned MTP engine probes on the
    target's ``language_model``, shared by the text ``Qwen4ExpSpecLM`` and
    the VLM wrapper's ``LanguageModel`` (vlm_model.py) so ``--mmproj`` and
    MTP compose on one model. Contract: the carrier exposes ``self.model``
    (a ``Qwen4ExpModel``) and ``self._head``."""

    # Set by the DFlash drafter loader. While set, every engine-facing
    # hidden is ``[out | cap ...]``: the mixed final hidden, then the
    # captured tap of each layer's output (next layer's hc_attn mix, or
    # hc_head on the last layer, on Qwen4; stream mean on Qwen3.8-Flash-Next;
    # GMLX_Q4_CAP_ATTN_MIX overrides). Unset, it is the four
    # pre-mixer streams the native head reads.
    _dflash_capture: Optional[tuple] = None
    # rollback_speculative_cache may run again on one verify with a shorter
    # prefix and the width the first call kept: the trims add up and the
    # recurrent leaves are set from the sink.
    speculative_rollback_repeatable = True
    @property
    def spec_copy_rows(self) -> Optional[int]:
        """On Qwen4 a verify past 8 rows steps to slower kernels, at 9 rows
        and again at 17, which cost a long context copy more than it adds.
        Not measured on Qwen3.8-Flash-Next, which keeps the default."""
        return 8 if q4.is_qwen4(self.model.args) else None

    @property
    def ragged_spec_rollback(self) -> bool:
        """The rollback trims each row of a batch to its own accept count:
        only QSA caches trim rows apart, so a target with a plain attention
        layer keeps its batch at one accept count."""
        return bool(getattr(self.model, "_all_qsa", True))

    @property
    def requires_uniform_batch_acceptance(self) -> bool:
        return not self.ragged_spec_rollback
    # A speculative prefill's last chunk runs the prompt's last token too
    # (mtp_prefill, GMLX_SPEC_LAST_IN_CHUNK unset).
    prefill_last_in_chunk = True
    # A plain step called with return_hidden returns in hidden_states[0]
    # the capture a verify returns (_spec_forward both): a parked batch
    # keeps it to re-arm its drafter (speculative ParkRing).
    plain_step_capture = True

    def set_dflash_capture(self, layer_ids) -> None:
        # nn.Module.__setattr__ would put the tuple in the parameter dict.
        object.__setattr__(self, "_dflash_capture",
                           tuple(int(i) for i in layer_ids) or None)

    def _spec_forward(self, inputs, cache, **kwargs):
        """``(out, hidden)``: the mixed final hidden and the engine-facing
        one."""
        ids = self._dflash_capture
        if ids is None:
            return self.model(inputs, cache, return_streams=True, **kwargs)
        caps: list = []
        out, _ = self.model(inputs, cache, return_streams=True,
                            capture=(ids, caps), **kwargs)
        if len(caps) != len(ids):
            raise RuntimeError(
                f"dflash capture collected {len(caps)} of {len(ids)} layers")
        # The lead keeps out's dtype, so the head reads the bits plain
        # decode reads.
        return out, mx.concatenate(
            [out, *(c.astype(out.dtype) for c in caps)], axis=-1)

    def chunked_prefill_policy(self, **kwargs):
        # Either drafter reads the retained per-chunk hiddens, so chunked
        # prefill is always safe for this target.
        return True

    def _spec_verify_positions(self, verify_input: mx.array, prompt_cache,
                               rope_deltas=None):
        # Verify-forward position seam. None keeps the scalar-offset fast
        # rope (text targets); the VLM wrapper overrides with its resolved
        # mrope block so verify after an image turn matches plain decode.
        return None

    def speculative_logits_from_hidden(self, hidden: mx.array) -> mx.array:
        """(B,S,4,D) pre-mixer streams -> (B,S,V); the packed hidden's
        lead while the DFlash capture is armed."""
        if self._dflash_capture is not None:
            # The quantized head reads its input buffer directly, so the
            # strided lead is made contiguous first.
            return self._head(mx.contiguous(
                hidden[..., : int(self.model.args.hidden_size)]))
        return self._head(self.model.hc_head(hidden))

    def speculative_argmax_from_hidden(self, hidden: mx.array) -> mx.array:
        return mx.argmax(self.speculative_logits_from_hidden(hidden), axis=-1)

    def reuse_verify_rows(self, prompt_cache) -> None:
        """Tell the model that the next verify on ``prompt_cache`` runs a
        leading part of the block its last verify ran, from the same cache
        state (a deferred row cut that missed, after the cache restore).
        The PLE layers then take the table rows that verify read in place
        of a second read. One verify only."""
        for layer, c in zip(self.model.layers, prompt_cache):
            if "ple" in layer:
                object.__setattr__(layer.ple, "_take_rows", id(c))

    def hold_verify_rows(self, on: bool) -> None:
        """While on, a verify built on this model does not submit its
        table rows as its PLE layers are built: they are read when the
        verify itself is submitted. For a verify built ahead that may be
        dropped unevaluated. Same bits."""
        for layer in self.model.layers:
            if "ple" in layer:
                object.__setattr__(layer.ple, "_hold_rows", bool(on))

    def keep_built_verify_rows(self, on: bool) -> None:
        """While on, the PLE layers keep the table rows of every verify
        built on this model, not only the last one's, until it is turned
        on again: then they let those go. For verifies built ahead, of
        which the caller takes one up in a later step: a drop of a held
        table between the two evaluates the rows of each, which would
        otherwise keep the dropped map in memory."""
        for layer in self.model.layers:
            if "ple" in layer:
                if on:
                    object.__setattr__(layer.ple, "_built_rows", ())
                object.__setattr__(layer.ple, "_keep_built", bool(on))

    def speculative_verify_hidden(self, verify_input: mx.array, prompt_cache,
                                  rope_deltas=None):
        """The single verify forward (qL = drafts + 1). Returns the hidden
        plus the rollback sink in the ``gdn_states`` slot. ``rope_deltas`` is
        the rounds loop's per-row mrope delta."""
        sink: list = []
        # GMLX_SPEC_VERIFY_BOUND: the records of the forward run as they
        # are reached, on command buffers of a kq session.
        vb = (_vb.begin(int(verify_input.shape[0]))
              if _vb.on() and self._verify_records() else None)
        try:
            _, hidden = self._spec_forward(
                verify_input, prompt_cache, gdn_sink=sink,
                position_ids=self._spec_verify_positions(
                    verify_input, prompt_cache, rope_deltas))
        finally:
            if vb is not None:
                _vb.end(vb)
        return hidden, {}, sink

    def _verify_records(self) -> bool:
        """Whether a verify of this model makes records a bound session can
        take. Not with its experts streamed (the weights swapped around each
        layer call turn the recorded verify off for the process), nor with
        a LoRA on every layer (a layer with one runs plain): a session there
        binds nothing and submits the verify's input on its own."""
        if not q4._verify_fused():
            return False
        seen = getattr(self, "_vb_records", None)
        if seen is None or seen[0] != q4._VERIFY_EPOCH:
            # An adapter install bumps the epoch.
            seen = (q4._VERIFY_EPOCH, not all(
                q4._layer_has_lora(layer) for layer in self.model.layers))
            object.__setattr__(self, "_vb_records", seen)
        return seen[1]

    @property
    def speculative_round_check(self):
        """Called by the round loop after its host read of a verify: raises
        the error of a failed command buffer of the verify's kq session
        (verify_bound). None with the lever off or a kq without bound
        sessions."""
        return _vb.check if _vb.on() else None

    def rollback_speculative_cache(
        self, prompt_cache, gdn_states, accepted, block_size: int
    ) -> None:
        """Rewind every layer cache to the accepted prefix of the verify
        block: trim the KV leaves, rewind the recurrent leaves from the
        verify sink. Two-phase on the KV leaves (all trimmable before any
        mutation) since the attention mask derives from one layer's offset.
        ``accepted`` is an int for every row or one count per row."""
        if isinstance(accepted, mx.array):
            accepted = accepted.reshape(-1).tolist()
        acc = ([int(accepted)] if isinstance(accepted, int)
               else [int(a) for a in accepted])
        if len(set(acc)) > 1:
            self._rollback_rows(prompt_cache, gdn_states, acc, block_size)
            return
        accepted = acc[0]
        rejected = int(block_size) - accepted - 1
        if rejected <= 0:
            return
        kv = [c for c in prompt_cache if c is not None and c.is_trimmable()]
        for c in kv:
            if c.trim(rejected) != rejected:
                raise RuntimeError(
                    f"qwen4exp MTP rollback: {type(c).__name__}.trim({rejected}) "
                    "refused; cache state is now inconsistent"
                )
        if gdn_states:
            q4.rollback_verify_sink(gdn_states, accepted + 1)

    def _rollback_rows(self, prompt_cache, gdn_states, acc, block_size):
        """The rollback of a batch whose rows kept different prefixes."""
        rejected = [int(block_size) - a - 1 for a in acc]
        kv = [c for c in prompt_cache if c is not None and c.is_trimmable()]
        for c in kv:
            if not callable(getattr(c, "trim_rows", None)):
                raise RuntimeError(
                    f"qwen4exp MTP rollback: {type(c).__name__} cannot trim "
                    "rows by different counts")
        for c in kv:
            if c.trim_rows(rejected) != rejected:
                raise RuntimeError(
                    f"qwen4exp MTP rollback: {type(c).__name__}.trim_rows("
                    f"{rejected}) refused; cache state is now inconsistent")
        if gdn_states:
            q4.rollback_verify_sink(gdn_states, [a + 1 for a in acc])


class Qwen4ExpSpecLM(Qwen4ExpSpecHooks, q4.Model):
    """Vendored qwen4exp ``Model`` + the shared spec hooks."""

    supports_logits_to_keep = True

    def _head(self, out: mx.array) -> mx.array:
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
        inputs_embeds: Optional[mx.array] = None,
        n_to_process: Optional[int] = None,
        return_hidden: bool = False,
        return_shared_kv: bool = False,
        **kwargs,
    ):
        # mlx-vlm's chunked prefill calls language_model(inputs=ids, ...) by
        # keyword; shared_kv is never used (the drafter owns its KV).
        # skip_logits leaves out the head; speculative_logits_from_hidden
        # projects the returned streams.
        skip_logits = kwargs.pop("skip_logits", False)
        keep = kwargs.pop("logits_to_keep", None)
        del n_to_process, kwargs
        keep_last = int(keep) if keep and int(keep) > 0 else None
        if not (return_hidden or return_shared_kv):
            from gmlx._vendor.mlx_vlm.models.base import LanguageModelOutput

            out = self.model(inputs, cache, input_embeddings=inputs_embeds,
                             keep_last=keep_last)
            return LanguageModelOutput(
                logits=None if skip_logits else self._head(out))
        out, hidden = self._spec_forward(
            inputs, cache, input_embeddings=inputs_embeds)
        head_in = out[:, -keep_last:] if keep_last is not None else out
        logits = None if skip_logits else self._head(head_in)
        return _SpecOutput(logits=logits, hidden_states=[hidden])



def _verify_row_budget() -> int:
    """The most rows a batched verify takes, drafts and bonus tokens of
    every row together: GMLX_Q4_MTP_VERIFY_ROWS, default 16. On Qwen4 a
    verify past 16 rows costs nearly twice one of 16 (8 rows of 3 tokens
    against 8 rows of 2), so a wider batch drafts fewer tokens a row."""
    return max(2, env_int("GMLX_Q4_MTP_VERIFY_ROWS", 16))

def batch_block_ceiling(block_size: int, rows: int, ladder: tuple) -> int:
    """The most tokens a row, drafts and bonus, a round of ``rows`` rows
    emits with blocks of ``block_size`` (draft_block): the row budget's
    block and, where every confidence takes a ladder step, the ladder's
    most drafts. The streak cap only lowers it."""
    if rows > 1:
        block_size = min(block_size, max(2, _verify_row_budget() // rows))
    n = block_size - 1
    if ladder and min(c for c, _ in ladder) <= 0:
        n = min(n, max(d for _, d in ladder))
    return 1 + max(1, n)


class Qwen4ExpMTPDrafter(QwenMTPDrafter):
    """Single MTP head on the four-stream hidden; full-prompt KV
    (teacher-forced at prefill), seed precomputed at accept."""

    supports_greedy_draft_argmax = True
    prefer_requested_block_size = True
    cap_at_configured_depth = False
    uses_shared_kv = False
    supports_kv_sidecar = False
    # The 4D hidden and the sink rollback are owned-engine contracts.
    requires_owned_engine = True
    # Each row of a batch on a cache of its own: a row keeps its head
    # context when a batch forms around it or it joins one.
    keeps_rows_apart = True

    def __init__(self, config: Qwen4ExpMTPConfig):
        nn.Module.__init__(self)
        self.config = config
        args = config.text
        self._native_block_size = int(config.block_size)
        eps = args.rms_norm_eps
        D, hc = args.hidden_size, args.hc_count
        self._hc = hc
        self._eps = eps
        # One full-attention layer at index 0 of its own args: QSA at the
        # configured ratio, no PLE, same rope base as the trunk.
        head_args = replace(
            args,
            num_hidden_layers=1,
            layer_types=["full_attention"],
            compress_ratios=[int(config.compress_ratio)],
            ple_layer_ids=[],
            # A dense head has the width of the block past the trunk.
            intermediate_size=(
                [args.mtp_intermediate_size or args.ffn_width(-1)]
                if args.num_experts == 0 else args.intermediate_size),
        )
        if config.fused_eh_proj:
            self.eh_proj = nn.Linear(2 * D, D, bias=False)
        else:
            self.fc_embedding = nn.Linear(D, D, bias=False)
            self.fc_hidden = nn.Linear(D, D, bias=False)
        self.pre_fc_norm_embedding = nn.RMSNorm(D, eps=eps)
        self.pre_fc_norm_hidden = nn.RMSNorm(hc * D, eps=eps)
        self.layers = [q4.DecoderLayer(head_args, 0)]
        self.hyper_connection_mixer = q4.HyperConnection(
            D, hc, args.hc_lowrank, eps, inject=False)
        self._grouped_hnorm = env_bool("GMLX_Q4_MTP_GROUPED_HNORM", True)
        # Full-prompt seeding by default (the head attends through QSA over
        # its whole KV); GMLX_Q4_MTP_SEED_WINDOW=n keeps only the trailing
        # n prompt hiddens (20 KB/token at D=2560).
        window = env_int("GMLX_Q4_MTP_SEED_WINDOW", 0)
        self.hidden_capture_limit = window if window > 0 else None
        self._postnorm_feed = False

        self._input_embed = None
        self._input_embed_scale = 1.0
        self._lm_head_fn = None
        self._rope_delta_source = None
        self._cache: list = []
        self._seed_token = None
        self._seed_hidden = None
        self._seed_conf = None
        self._ladder = draft_ladder(
            getattr(config.text, "tokenizer_pre", "") or "")
        self._streak_cap = draft_streak_cap()
        self._last_round: tuple = ()
        self._round_appended = 0
        # An accept ahead not yet taken by its accept (accept_ahead), and
        # whether the seed it left was read from arrays already evaluated.
        self._ahead = None
        self._seed_ready = False
        self.accept_lens: list = []
        self.draft_lens: list = []

    # --- lifecycle ---------------------------------------------------------

    def bind(self, target_model) -> "Qwen4ExpMTPDrafter":
        super().bind(target_model)
        # A/B seam (GMLX_Q4_MTP_MROPE_DRAFT=1): draft at the target's
        # resolved mrope offset instead of the head's flat cache offset on
        # image conversations. The head is a separate model; which positions
        # it was trained against is an upstream question, so both arms stay
        # runnable and acceptance decides. Default flat (today's behavior).
        self._rope_delta_source = None
        if env_bool("GMLX_Q4_MTP_MROPE_DRAFT", False):
            lm = getattr(target_model, "language_model", target_model)
            if hasattr(lm, "_rope_deltas"):
                self._rope_delta_source = lambda: lm._rope_deltas
        return self

    def prepare_runtime(self) -> int:
        """Arm the head's decode routes; returns the projections swapped.
        The head's arithmetic sets only its proposals, which the target
        verifies, so its mixers write bfloat16 rows for every reader
        (``_mixed_row_readers_cast``) and its float projections read a
        float32 row without a float32 copy of their weights.
        ``GMLX_Q4_MTP_NARROW=0`` keeps float32 rows."""
        import weakref

        if env_bool("GMLX_Q4_MTP_NARROW", True):
            for layer in self.layers:
                layer._rows_narrow = True
                layer.hc_attn.__dict__["_hcmix_owner"] = (
                    weakref.ref(layer), "attn")
                layer.hc_ffn.__dict__["_hcmix_owner"] = (
                    weakref.ref(layer), "ffn")
        q4.arm_fold(self)
        return q4._f32_row_linears(self, owners=(type(self),))

    def make_cache(self, left_padding: Optional[List[int]] = None) -> List[Any]:
        """One QSA cache for one row; for a batch, a BatchQSAKVCache of one
        cache a row. Rows carry no padding."""
        ratio = int(self.config.compress_ratio)
        if left_padding is None or len(left_padding) == 1:
            if left_padding is not None and int(left_padding[0]) != 0:
                raise NotImplementedError(
                    "Qwen4ExpMTPDrafter rows carry no left padding")
            return [q4.QSAKVCache(ratio)]
        if any(int(p) for p in left_padding):
            raise NotImplementedError(
                "Qwen4ExpMTPDrafter rows carry no left padding")
        return [q4.BatchQSAKVCache([q4.QSAKVCache(ratio)
                                    for _ in left_padding])]

    def _batch_cache(self) -> "q4.BatchQSAKVCache":
        """The live head cache as a batch of rows: a one-row cache becomes
        the first row of one, with no copy, when a second row joins."""
        c = self._cache[0]
        if not isinstance(c, q4.BatchQSAKVCache):
            c = q4.BatchQSAKVCache([c])
            self._cache = [c]
        return c

    # --- forward primitives -------------------------------------------------

    def _hidden_norm(self, hidden: mx.array) -> mx.array:
        B, S, hc, D = hidden.shape
        if self._grouped_hnorm:
            return q4._grouped_rms_norm(
                hidden, self.pre_fc_norm_hidden.weight, self._eps)
        return self.pre_fc_norm_hidden(
            hidden.reshape(B, S, hc * D)).reshape(B, S, hc, D)

    def _forward(self, tokens: mx.array, hidden: mx.array,
                 cache: Optional[List[Any]] = None) -> mx.array:
        """One head forward over (next_token, target pre-mixer streams)
        pairs; returns the head's PRE-mixer streams ``[B,S,4,D]``. cache
        overrides the head's own list (seed streaming), never swaps it."""
        tokens = tokens.astype(mx.int32)
        if hidden.ndim != 4:
            raise ValueError(
                f"Qwen4ExpMTPDrafter expects the 4-stream hidden [B,S,hc,D], "
                f"got shape {tuple(hidden.shape)}")
        e = self.pre_fc_norm_embedding(
            self._input_embed(tokens) * self._input_embed_scale)
        h = self._hidden_norm(hidden)
        if "eh_proj" in self:
            e = mx.broadcast_to(e[:, :, None, :], h.shape)
            x = self.eh_proj(mx.concatenate([e, h], axis=-1))
        else:
            x = self.fc_hidden(h) + self.fc_embedding(e)[:, :, None, :]
        c = (self._cache if cache is None else cache)[0]
        mask = create_attention_mask(x[:, :, 0, :], c)
        pos = self._draft_positions(tokens, c)
        if (not self.training and pos is None
                and x.shape[0] * x.shape[1] <= 16
                and type(c) in (q4.QSAKVCache, q4.BatchQSAKVCache)
                and "indexer" in self.layers[0].self_attn
                and q4._verify_fused_qsa()):
            fused = q4._fused_qsa_verify(self.layers[0], x, c, mask, None)
            if fused is not None:
                return fused
        return self.layers[0](x, tokens, mask=mask, cache=c, positions=pos)

    # --- draft length policy ----------------------------------------------

    @staticmethod
    def _conf(logits: mx.array) -> mx.array:
        """The argmax probability of each row, [B]."""
        f = logits.astype(mx.float32)
        return mx.exp(f.max(axis=-1) - mx.logsumexp(f, axis=-1)).reshape(-1)

    def _head_vocab_size(self) -> Optional[int]:
        head = self._lm_head_fn
        obj = getattr(head, "__self__", None)
        mod = obj if (obj is not None and getattr(head, "__name__", "") == "as_linear") else head
        w = getattr(mod, "weight", None)
        if w is not None and getattr(w, "ndim", 0) == 2:
            return int(w.shape[0])
        return None

    def _init_occ(self, cache_obj, tokens) -> None:
        if not env_bool("GMLX_Q4_MTP_HEAD_SUBSET", True):
            return
        from gmlx.spec.dflash_drafter import _HEAD_BLOCK
        vocab = self._head_vocab_size()
        if not vocab or vocab < 2 * _HEAD_BLOCK:
            return
        import numpy as np
        occ = np.zeros((vocab + _HEAD_BLOCK - 1) // _HEAD_BLOCK, dtype=bool)
        cache_obj._mtp_occ = occ
        cache_obj._mtp_skip = None
        if tokens is not None:
            self._note_occ(cache_obj, tokens)

    @staticmethod
    def _note_occ(cache_obj, tokens) -> None:
        occ = getattr(cache_obj, "_mtp_occ", None)
        if occ is None or tokens is None:
            return
        import numpy as np
        from gmlx.spec.dflash_drafter import _HEAD_BLOCK
        if isinstance(tokens, mx.array):
            tokens = np.array(tokens)
        blk = np.asarray(tokens, dtype=np.int64).reshape(-1) // _HEAD_BLOCK
        blk = blk[(blk >= 0) & (blk < occ.shape[0])]
        if blk.size == 0:
            return
        skip = getattr(cache_obj, "_mtp_skip", None)
        if skip and bool(((blk * _HEAD_BLOCK >= skip[0])
                          & (blk * _HEAD_BLOCK < skip[1])).any()):
            cache_obj._mtp_skip = None
        occ[blk] = True

    def _head_skip(self) -> Optional[tuple]:
        if not env_bool("GMLX_Q4_MTP_HEAD_SUBSET", True) or not self._cache:
            return None
        vocab = self._head_vocab_size()
        if not vocab:
            return None
        from gmlx.spec.dflash_drafter import _HEAD_BLOCK, _longest_free_run
        if vocab < 2 * _HEAD_BLOCK:
            return None
        c = self._cache[0]
        if isinstance(c, q4.BatchQSAKVCache):
            rows = c.rows
            if not rows:
                return None
            occs = [getattr(r, "_mtp_occ", None) for r in rows]
            if any(o is None for o in occs):
                return None
            union = occs[0].copy()
            for o in occs[1:]:
                union |= o
            skip = _longest_free_run(union, vocab)
            return skip if (skip and skip[1] - skip[0] < vocab) else None
        occ = getattr(c, "_mtp_occ", None)
        if occ is None:
            return None
        skip = getattr(c, "_mtp_skip", None)
        if skip is None:
            got = _longest_free_run(occ, vocab)
            skip = got if (got and got[1] - got[0] < vocab) else ()
            c._mtp_skip = skip
        return skip or None

    @staticmethod
    def _can_skip_head(sampler, greedy: bool) -> bool:
        return bool(
            greedy or sampler is None
            or getattr(sampler, "accepts_raw_logits", False)
        )

    def _logits_with_skip(self, h: mx.array, skip: Optional[tuple]):
        if skip is not None:
            from gmlx.spec.dflash_drafter import head_rows
            lg = head_rows(self._lm_head_fn, self.hyper_connection_mixer(h), *skip)
            if lg is not None:
                return lg, skip
        return self._logits(h), None

    @staticmethod
    def _remap_skip(tok: mx.array, skip: Optional[tuple]) -> mx.array:
        if skip is None:
            return tok
        lo, hi = skip
        return tok + (tok >= lo).astype(tok.dtype) * (hi - lo)

    def reset(self, target_model, left_padding=None):
        self._seed_conf = None
        self._last_round = ()
        self._ahead = None
        self._seed_ready = False
        return super().reset(target_model, left_padding)

    def _set_seed(self, h_prenorm: mx.array, sampler, greedy: bool) -> None:
        skip = self._head_skip() if self._can_skip_head(sampler, greedy) else None
        logits, skip = self._logits_with_skip(h_prenorm, skip)
        self._seed_token = self._remap_skip(
            self._pick(logits, sampler, greedy), skip)
        self._seed_hidden = self._next_hidden(h_prenorm)
        rows = int(h_prenorm.shape[0])
        need_conf = bool(self._ladder) and (
            rows <= 1 or rows * 2 < _verify_row_budget())
        self._seed_conf = self._conf(logits) if need_conf else None
        self._seed_ready = False

    def draft_eval_state(self) -> list:
        # The seed's confidence shares the seed's graph, so the engine's
        # async eval of the seed covers it and the ladder read waits on
        # nothing more. A one-row cache gives its arrays as they are: the
        # state would fold its tail every round, and the fold waits for
        # the GPU.
        if self._seed_ready:
            return []
        if not self._one_row_caches():
            state = super().draft_eval_state()
        else:
            state = [self._seed_token, self._seed_hidden]
            for c in self._cache:
                state.extend(c.lazy_arrays())
        if self._seed_conf is not None:
            state.append(self._seed_conf)
        return state

    # --- accept ahead --------------------------------------------------------

    def _one_row_caches(self) -> bool:
        return all(type(c) is q4.QSAKVCache for c in self._cache)

    def accept_ahead(self, emit: mx.array, verify_hidden: mx.array,
                     draft_tokens: mx.array, sampler,
                     token_dtype: mx.Dtype = mx.int32,
                     greedy: bool = False) -> None:
        """The accept forward of a B=1 round over every row of its verify,
        submitted behind the verify. ``emit`` holds the token the round
        emits at each row if the walk ends there, not yet read. The head is
        causal, so its row k is the accept forward of a round that accepts
        k drafts: accept_verified_tokens keeps the rows through k and takes
        the seed from row k. The head's logits go out with it, and a greedy
        round's picks and confidences, which the accept then reads with no
        step of the GPU's."""
        if self._ahead is not None:
            return
        rows = int(draft_tokens.shape[1]) + 1
        if (verify_hidden.ndim != 4 or verify_hidden.shape[0] != 1
                or verify_hidden.shape[1] != rows or emit.size != rows
                or not self._one_row_caches()):
            return
        if self._round_appended > 0:
            for cache in self._cache:
                cache.trim(self._round_appended)
            self._round_appended = 0
        h = self._forward(emit.reshape(1, rows).astype(token_dtype),
                          verify_hidden)
        skip = (self._head_skip()
                if self._can_skip_head(sampler, greedy) else None)
        logits, skip = self._logits_with_skip(h, skip)
        tok = conf = None
        if greedy:
            tok = self._remap_skip(mx.argmax(logits, axis=-1), skip)
            conf = self._conf(logits) if self._ladder else None
            out = [h, tok] + ([] if conf is None else [conf])
            logits = None
        else:
            out = [h, logits]
        for cache in self._cache:
            out.extend(cache.lazy_arrays())
        self._ahead = (verify_hidden, draft_tokens, emit, rows, h, logits,
                       tok, conf, skip)
        mx.async_eval(*out)

    def accept_ahead_drop(self) -> None:
        """Take back an accept ahead that no accept followed."""
        ahead, self._ahead = self._ahead, None
        if ahead is not None:
            for cache in self._cache:
                cache.trim(ahead[3])

    def _accept_from_ahead(self, ahead, verify_hidden, accepted: int,
                           new_tokens, sampler, token_dtype,
                           greedy: bool) -> bool:
        """Keep the rows of an accept ahead this accept asks for; False,
        with all of its rows taken back, when it ran other rows."""
        key, drafts, emit, rows, h, logits, tok, conf, skip = ahead
        k = int(accepted)
        hit = key is verify_hidden and bool(new_tokens)
        if hit:
            # Both were read by the walk.
            sent, drf = emit.tolist(), drafts.tolist()[0]
            hit = drf[:k] == sent[:k] and int(new_tokens[-1]) == sent[k]
        for cache in self._cache:
            cache.trim(rows - k - 1 if hit else rows)
        if not hit:
            return False
        self._seed_hidden = self._next_hidden(h[:, k:k + 1])
        if tok is not None:
            # Evaluated behind the forward: the reads wait for it alone,
            # and the seed is arrays made here, as a pick leaves them.
            self._seed_token = mx.array([[tok.tolist()[0][k]]],
                                        dtype=tok.dtype)
            self._seed_conf = (None if conf is None else mx.array(
                [conf.tolist()[k]], dtype=conf.dtype))
            self._seed_ready = True
        else:
            row = logits[:, k:k + 1]
            self._seed_token = self._remap_skip(
                self._pick(row, sampler, greedy), skip)
            self._seed_conf = self._conf(row) if self._ladder else None
        return True

    def accept_verified_tokens(self, verify_hidden, draft_tokens, accepted,
                               new_tokens, sampler, token_dtype=mx.int32,
                               greedy=False):
        if self._cache and new_tokens:
            self._note_occ(self._cache[0], new_tokens)
        self._last_round = (int(draft_tokens.shape[1]), int(accepted))
        ahead, self._ahead = self._ahead, None
        if ahead is not None and self._accept_from_ahead(
                ahead, verify_hidden, accepted, new_tokens, sampler,
                token_dtype, greedy):
            return None
        return super().accept_verified_tokens(
            verify_hidden, draft_tokens, accepted, new_tokens, sampler,
            token_dtype, greedy)

    def _draft_count(self, conf: Optional[mx.array], block_size: int) -> int:
        """Drafts this round, seed included, at most block_size - 1. A
        batch drafts one length for every row, from the rows' mean
        confidence. One row's is read as it is: a mean is a step of the
        GPU's."""
        n = block_size - 1
        if self._ladder and conf is not None:
            c = float((conf if conf.size == 1 else conf.mean()).item())
            for step_conf, drafts in self._ladder:
                if c >= step_conf:
                    n = min(n, drafts)
                    break
        if self._streak_cap and self._last_round:
            drafted, accepted = self._last_round
            if accepted < drafted:
                n = min(n, self._streak_cap)
        return max(1, n)

    def batch_block_ceiling(self, block_size: int, rows: int) -> int:
        """The most tokens a row a batched round of ``rows`` rows emits
        (batch_block_ceiling), which bounds the batch park's width."""
        return batch_block_ceiling(block_size, rows, self._ladder)

    def draft_block(self, last_bonus, hidden: mx.array, cache, block_size: int,
                    sampler, token_dtype: mx.Dtype = mx.int32,
                    greedy: bool = False) -> mx.array:
        """The seed, then the rollouts the policy allows, all left lazy for
        the engine's async eval. A batch drafts no more than keeps its
        verify within the row budget (_verify_row_budget), and at least
        one token a row."""
        self.accept_ahead_drop()
        ready, self._seed_ready = self._seed_ready, False
        rows = (int(self._seed_token.shape[0])
                if self._seed_token is not None else 1)
        if rows > 1:
            block_size = min(block_size,
                             max(2, _verify_row_budget() // rows))
        if not self._ladder or self._seed_token is None \
                or self._seed_hidden is None:
            return super().draft_block(last_bonus, hidden, cache, block_size,
                                       sampler, token_dtype, greedy)
        del cache
        tok = self._seed_token.astype(token_dtype)
        h_prev = self._seed_hidden
        conf = self._seed_conf
        self._seed_token = None
        self._seed_hidden = None
        self._seed_conf = None
        self._round_appended = 0
        if not ready and block_size > 2:
            # Wait for the seed (see QwenMTPDrafter.draft_block); the seed's
            # confidence was evaluated with it. When block_size <= 2 (n == 1)
            # we return tok directly without syncing on host.
            mx.eval(tok, h_prev)
        n = 1 if block_size <= 2 else self._draft_count(conf, block_size)
        tokens = [tok]
        if n > 1:
            skip = (self._head_skip()
                    if self._can_skip_head(sampler, greedy) else None)
            while len(tokens) < n:
                h = self._forward(tok, h_prev)
                self._round_appended += 1
                lg, skip = self._logits_with_skip(h, skip)
                tok = self._remap_skip(self._pick(lg, sampler, greedy), skip)
                h_prev = self._next_hidden(h)
                tokens.append(tok)
        return tok if len(tokens) == 1 else mx.concatenate(tokens, axis=1)

    # --- batched rows ------------------------------------------------------

    def _seed_rows(self, input_ids, hidden, bonus_token, sampler, token_dtype,
                   greedy, seed_kv=None):
        """Seed each row on a cache of its own; returns the row caches and
        the seeds, in row order. ``seed_kv`` is a one-row batch's streamed
        head KV, which the capture continues."""
        B = int(hidden.shape[0])
        if isinstance(bonus_token, int):
            bonus = mx.full((B,), bonus_token, dtype=token_dtype)
        else:
            bonus = bonus_token.reshape(-1).astype(token_dtype)
        live = self._cache
        seed = (self._seed_token, self._seed_hidden, self._seed_conf)
        rows, toks, hids, confs = [], [], [], []
        try:
            for r in range(B):
                self._cache = (list(seed_kv) if seed_kv and B == 1 else
                               [q4.QSAKVCache(int(self.config.compress_ratio))])
                self._init_occ(self._cache[0], input_ids[r:r + 1])
                self._note_occ(self._cache[0], bonus[r:r + 1])
                self._seed_token = self._seed_hidden = self._seed_conf = None
                QwenMTPDrafter.prefill_from_target_hidden(
                    self, input_ids[r:r + 1], hidden[r:r + 1], bonus[r:r + 1],
                    sampler, token_dtype, greedy)
                if self._seed_token is None:
                    raise ValueError("qwen4exp MTP: a batch row has no "
                                     "captured hidden to seed from")
                rows.append(self._cache[0])
                toks.append(self._seed_token)
                hids.append(self._seed_hidden)
                confs.append(self._seed_conf)
        finally:
            self._cache = live
            self._seed_token, self._seed_hidden, self._seed_conf = seed
        conf = (mx.concatenate(confs) if all(c is not None for c in confs)
                else None)
        return rows, mx.concatenate(toks), mx.concatenate(hids), conf

    def _seed_hidden_in(self, hidden: mx.array) -> mx.array:
        """A batch row's seed hidden in the 16-bit dtype of the target's
        rows. A prompt seeds the head off its prefill's bf16 rows; a park
        re-arm, or a parked row's context, seeds it off the float32 rows
        plain decode steps captured, and the row's head KV would keep
        float32 from then on, where a batched accept past 8 rows runs bf16
        streams and the row widens the batch's attention to float32 again.
        One row alone keeps the dtype it was captured in. With narrow rows
        off the head keeps float32."""
        if (hidden.dtype != mx.float32
                or not getattr(self.layers[0], "_rows_narrow", False)):
            return hidden
        dt = self._input_embed(mx.zeros((1, 1), dtype=mx.int32)).dtype
        return hidden.astype(dt) if dt in (mx.bfloat16, mx.float16) else hidden

    def prefill_from_target_hidden(self, input_ids, hidden, bonus_token,
                                   sampler, token_dtype=mx.int32,
                                   greedy=False) -> None:
        """One row as the base seeds it; a batch row by row, each on its own
        cache, joined into the live batch cache."""
        if int(hidden.shape[0]) == 1:
            if self._cache:
                self._init_occ(self._cache[0], input_ids)
                self._note_occ(self._cache[0], bonus_token)
            return super().prefill_from_target_hidden(
                input_ids, hidden, bonus_token, sampler, token_dtype, greedy)
        hidden = self._seed_hidden_in(hidden)
        rows, tok, hid, conf = self._seed_rows(
            input_ids, hidden, bonus_token, sampler, token_dtype, greedy)
        self._cache = [q4.BatchQSAKVCache(rows)]
        self._seed_token, self._seed_hidden, self._seed_conf = tok, hid, conf
        self._round_appended = 0

    def inject_rows(self, prompt_tokens, hidden, first_tokens, sampler,
                    token_dtype=mx.int32, greedy=True, seed_kv=None) -> None:
        """Seed new rows on caches of their own and append them to the live
        batch. ``seed_kv``: one row's streamed head KV (_seed_rows)."""
        self._seed_ready = False
        hidden = self._seed_hidden_in(hidden)
        live = self._batch_cache()
        rows, tok, hid, conf = self._seed_rows(
            prompt_tokens, hidden, first_tokens, sampler, token_dtype, greedy,
            seed_kv)
        for c in rows:
            live.extend(c)
        if self._seed_token is None or self._seed_hidden is None:
            self._seed_token, self._seed_hidden, self._seed_conf = tok, hid, conf
            return
        self._seed_token = mx.concatenate([self._seed_token, tok])
        self._seed_hidden = mx.concatenate([self._seed_hidden, hid])
        self._seed_conf = (mx.concatenate([self._seed_conf, conf])
                           if self._seed_conf is not None and conf is not None
                           else None)

    def filter_batch(self, keep) -> None:
        if not isinstance(keep, mx.array):
            keep = mx.array(keep, dtype=mx.int32)
        self._batch_cache()
        super().filter_batch(keep)
        if self._seed_conf is not None:
            self._seed_conf = self._seed_conf[keep]

    def row_context_open(self, input_ids, hidden, bonus_token, kv=None,
                         token_dtype=mx.int32) -> dict:
        """The base's, off the hidden a batch row seeds from
        (_seed_hidden_in): the context joins the live batch."""
        ctx = super().row_context_open(input_ids, self._seed_hidden_in(hidden),
                                       bonus_token, kv, token_dtype)
        if ctx.get("cache"):
            self._init_occ(ctx["cache"][0], input_ids)
            self._note_occ(ctx["cache"][0], bonus_token)
        return ctx

    def row_context_ingest(self, ctx: dict, verify_hidden, new_tokens,
                           accepted) -> None:
        """The base's, off the hidden a batch row seeds from."""
        if ctx.get("cache") and new_tokens:
            self._note_occ(ctx["cache"][0], new_tokens)
        super().row_context_ingest(ctx, self._seed_hidden_in(verify_hidden),
                                   new_tokens, accepted)

    def row_context_extend(self, ctx: dict, sampler, token_dtype=mx.int32,
                           greedy: bool = False) -> None:
        self._batch_cache()
        super().row_context_extend(ctx, sampler, token_dtype, greedy)
        self._seed_conf = None
        self._seed_ready = False

    def accept_verified_tokens_batch(self, verify_hidden, draft_tokens,
                                     accepted, new_tokens, sampler,
                                     token_dtype=mx.int32,
                                     greedy=False) -> None:
        """Each row's accepted drafts and its new token, teacher-forced with
        the verify's hidden in one forward over the longest row; each row
        then trims what it did not keep."""
        if len(accepted) <= 1:
            self.accept_verified_tokens(
                verify_hidden, draft_tokens, int(accepted[0]), new_tokens[0],
                sampler, token_dtype, greedy)
            return
        acc = [int(a) for a in accepted]
        self._last_round = (int(draft_tokens.shape[1]), max(acc))
        c = self._batch_cache()
        for r, toks_r in enumerate(new_tokens):
            if toks_r and r < len(c.rows):
                self._note_occ(c.rows[r], toks_r)
        if self._round_appended > 0:
            c.trim(self._round_appended)
        self._round_appended = 0
        lengths = [a + (1 if new_tokens[r] else 0) for r, a in enumerate(acc)]
        L = max(lengths)
        if L == 0:
            return
        B = len(acc)
        drafts = draft_tokens.astype(token_dtype)
        if drafts.shape[1] < L:
            drafts = mx.concatenate(
                [drafts, mx.zeros((B, L - drafts.shape[1]), dtype=token_dtype)],
                axis=1)
        drafts = drafts[:, :L]
        bonus = mx.array([int(t[-1]) if t else 0 for t in new_tokens],
                         dtype=token_dtype)
        col = mx.arange(L, dtype=mx.int32)[None]
        tokens = mx.where(col == mx.array(acc, dtype=mx.int32)[:, None],
                          bonus[:, None], drafts)
        h = self._forward(tokens, verify_hidden[:, :L])
        c.trim_rows([L - n for n in lengths])
        last = mx.array([max(n - 1, 0) for n in lengths], dtype=mx.int32)
        idx = mx.broadcast_to(last.reshape(B, 1, *([1] * (h.ndim - 2))),
                              (B, 1, *h.shape[2:]))
        self._set_seed(mx.take_along_axis(h, idx, axis=1), sampler, greedy)

    def _draft_positions(self, tokens: mx.array, cache):
        """None (flat cache-offset rope, the default arm) unless the mrope
        A/B arm is bound and the target resolved a rope delta this request."""
        if self._rope_delta_source is None:
            return None
        delta = self._rope_delta_source()
        if delta is None:
            return None
        B, S = tokens.shape
        if delta.size != B:
            return None
        offset = cache.offset
        if isinstance(offset, mx.array):
            offset = offset.reshape(-1, 1)
        pos = offset + delta.astype(mx.int32).reshape(B, 1) \
            + mx.arange(S, dtype=mx.int32)[None]
        return mx.broadcast_to(pos[None], (3, B, S))

    def _logits(self, h: mx.array) -> mx.array:
        return self._lm_head_fn(self.hyper_connection_mixer(h))

    def _next_hidden(self, h: mx.array) -> mx.array:
        # The mixer replaces the final norm; the rollout feeds the
        # pre-mixer streams exactly like the target seed.
        return h

    def sanitize(self, weights: dict) -> dict:
        return {
            (k[len("mtp."):] if k.startswith("mtp.") else k): v
            for k, v in weights.items()
        }


def remap_qwen4exp_mtp_arrays(arrays: dict, kquant_meta: dict):
    """Companion-GGUF names are the drafter tree under ``mtp.``; strip the
    prefix and thread the kquant codecs (``.scales`` placeholders included)
    the way the text remap does. Returns ``(weights, kquant_meta, stats)``."""
    weights: dict = {}
    codecs: dict = {}
    stats = {"mapped": 0, "kquant": 0, "skipped": 0}
    for name, arr in arrays.items():
        if name.endswith(".scales") or name.endswith(".biases"):
            continue
        if not name.startswith("mtp."):
            stats["skipped"] += 1
            continue
        hf = name[len("mtp."):]
        if hf.endswith(".input_scale"):
            stats["skipped"] += 1
            continue
        if hf.endswith(".scale"):
            # A weight scale goes to the projection it scales, on the
            # projections llama.cpp scales.
            if _COMPANION_SCALED.match(hf[: -len(".scale")]) is None:
                stats["skipped"] += 1
            else:
                weights[hf[: -len("scale")] + "out_scale"] = arr.reshape(-1)
                stats["mapped"] += 1
            continue
        weights[hf] = arr
        stats["mapped"] += 1
        codec = kquant_meta.get(name)
        if codec is not None:
            base = hf[:-len(".weight")] if hf.endswith(".weight") else hf
            src = name[:-len(".weight")] if name.endswith(".weight") else name
            weights[base + ".scales"] = arrays.get(
                src + ".scales", mx.zeros((1,), dtype=mx.uint8))
            codecs[hf] = codec
            stats["kquant"] += 1
    return weights, codecs, stats
