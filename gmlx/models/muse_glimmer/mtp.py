# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Muse Glimmer speculative target: the ``speculative_*`` hooks plus the
packed-hidden capture the DFlash drafter reads.

The drafter (``muse_glimmer_dflash``) consumes the target's residual stream at
five layers. llama.cpp exposes those as ``t_layer_inp[il]`` - the residual
*entering* layer ``il`` - for ``il`` in the GGUF's ``dflash.target_layers``
([2, 14, 26, 38, 50]); the converter writes those one higher than the HF
``target_layer_ids`` because HF records layer *outputs*. Entering layer 14 is
leaving layer 13, so the capture set here is the GGUF list minus one, taken as
layer outputs (:func:`MuseGlimmerModel.__call__`'s ``capture_layers``).

Capture rides the DeepSeek-V4 packed-hidden seam rather than mlx-vlm's
``capture_layer_ids``/``hidden_states`` route: every engine-facing hidden is
widened to ``[trunk | cap_1 | cap_13 | ... ]`` so the existing slicing and
capture-trim seams work untouched and no engine change is needed. The drafter
unpacks the trailing ``n_targets*hidden``; the logits hooks slice the lead.

Rollback needs no undo log here. The sliding layers hold ``keep=0``
``RotatingKVCache`` leaves, which ``_buffer_mtp_target_cache`` swaps for
``BufferedRotatingKVCache`` before the decode loop - that cache keeps
rollback slack past the window edge, so ``is_trimmable()`` holds however deep
the context runs (a rotated stock ring would refuse, since the evicted slot is
gone).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

import mlx.core as mx

from . import model as mg


@dataclass
class _SpecOutput:
    """Duck-typed output for the owned engine's ``return_hidden`` calls."""

    logits: mx.array
    hidden_states: List[mx.array]
    shared_kv_states: dict = field(default_factory=dict)
    gdn_states: Optional[list] = None


class SpecHooks:
    """The ``speculative_*`` hook set, shared by the text MTP target and the
    VLM ``language_model`` so ``--mmproj`` and ``--speculative`` compose.

    Requires ``self.model`` (a :class:`MuseGlimmerModel`) and a logits tail;
    both hosts carry the model's ``args`` on ``self.model.args``.
    """

    ragged_spec_rollback = True
    requires_uniform_batch_acceptance = False
    speculative_rollback_repeatable = True
    prefill_last_in_chunk = True
    plain_step_capture = True

    @property
    def row_ends_rollback(self) -> bool:
        """Arm O(1) BatchKVCache row-end rollback when kq.sdpa_fa_verify
        supports batched GQA chunks on GPU."""
        return (
            mg._muse_kq_on()
            and mg._on_gpu()
            and mg._kq_sdpa_fa_verify_chunks() is not None
        )

    # Set by the drafter loader: the trunk layer ids whose outputs the drafter
    # consumes. While set, every engine-facing hidden is packed.
    _dflash_capture: Optional[tuple] = None

    def set_dflash_capture(self, layer_ids) -> None:
        """Arm packed-hidden capture on the given trunk layer outputs.

        Assigned around ``nn.Module.__setattr__``, which routes tuples into
        the parameter dict - where this class default would shadow the entry
        on read, and tree walks would meet non-array leaves."""
        object.__setattr__(self, "_dflash_capture", tuple(layer_ids))

    def _spec_logits(self, h: mx.array) -> mx.array:
        args = self.model.args
        out = (self.model.embed_tokens.as_linear(h) if args.tie_word_embeddings
               else self.lm_head(h))
        return mg.scale_and_softcap(
            out, args.output_multiplier, args.final_logit_softcapping)

    def _dflash_pack(self, h: mx.array, captures) -> mx.array:
        return mx.concatenate([h, *captures], axis=-1)

    def _dflash_trunk(self, hidden: mx.array) -> mx.array:
        if self._dflash_capture is None:
            return hidden
        # The trunk lead is a strided view of the packed hidden, and the logit
        # tail is a quantized matmul, whose kernel reads the buffer directly.
        # Slicing lazily hands it the packed strides and it reads the wrong
        # rows, so materialize before the head sees it.
        return mx.contiguous(hidden[..., : self.model.args.hidden_size])

    def chunked_prefill_policy(self, **kwargs):
        # Stock mlx-vlm disables chunked prefill whenever a drafter is
        # attached. The DFlash drafter is window-limited
        # (hidden_capture_limit trailing positions), so last-chunk capture
        # suffices and chunking stays safe.
        return True

    def speculative_logits_from_hidden(self, hidden: mx.array) -> mx.array:
        return self._spec_logits(self._dflash_trunk(hidden))

    def speculative_argmax_from_hidden(self, hidden: mx.array) -> mx.array:
        return mx.argmax(self.speculative_logits_from_hidden(hidden), axis=-1)

    def speculative_verify_hidden(self, verify_input: mx.array, prompt_cache):
        """The single verify forward (qL = drafts + 1): trunk only, no head -
        the walk computes logits/argmax from the returned hidden."""
        from gmlx.cache.kv_cache import (
            BatchRotatingKVCache,
            MTP_UNDO_WIDTH,
            RotatingKVCache,
            set_undo_armed,
        )

        need_undo = bool(prompt_cache) and any(
            type(c) in (BatchRotatingKVCache, RotatingKVCache)
            or getattr(c, "_dense_fallback", False)
            or any(
                getattr(r, "_dense_fallback", False)
                for r in getattr(c, "rows", ())
            )
            for c in prompt_cache
        )
        if need_undo:
            set_undo_armed(
                True, max_width=max(MTP_UNDO_WIDTH, int(verify_input.shape[1]))
            )
        try:
            if self._dflash_capture is not None:
                h, caps = self.model(
                    verify_input, prompt_cache, capture_layers=self._dflash_capture)
                return self._dflash_pack(h, caps), {}
            return self.model(verify_input, prompt_cache), {}
        finally:
            if need_undo:
                set_undo_armed(False)

    def speculative_round_check(self):
        from gmlx.models.qwen4_exp import verify_bound as _vb

        _vb.check()

    def rollback_speculative_cache(
        self, prompt_cache, gdn_states, accepted, block_size: int
    ) -> None:
        """Trim the rejected verify tail from every layer cache, two-phase:
        verify all are trimmable before mutating any (the shared attention
        mask is built from one layer's offset, so a partial rollback would
        desync layers and corrupt decode). Supports both B=1 (int) and
        ragged B>1 (sequence of per-row accept counts)."""
        del gdn_states
        if isinstance(accepted, mx.array):
            accepted = accepted.reshape(-1).tolist()
        if isinstance(accepted, (list, tuple)):
            acc_list = [int(a) for a in accepted]
        else:
            acc_list = [int(accepted)]

        if len(acc_list) == 1:
            rejected = int(block_size) - acc_list[0] - 1
            if rejected <= 0:
                return
            refused = []
            for c in prompt_cache:
                can = getattr(c, "_can_trim", None)
                ok = can(rejected) if callable(can) else c.is_trimmable()
                if not ok:
                    refused.append(type(c).__name__)
            if refused:
                raise RuntimeError(
                    f"Muse Glimmer MTP rollback: untrimmable cache leaves "
                    f"{refused} (rejected={rejected}); the sliding leaves must be "
                    f"BufferedRotatingKVCache by now"
                )
            for c in prompt_cache:
                if c.trim(rejected) != rejected:
                    raise RuntimeError(
                        f"Muse Glimmer MTP rollback: {type(c).__name__}.trim"
                        f"({rejected}) refused after is_trimmable() - cache state "
                        f"is now inconsistent"
                    )
                # Keep linear-cache ownership intact across verify rollbacks so
                # subsequent verify steps continue appending in place.
                own = getattr(c, "_kv_own", None)
                if (
                    own is not None
                    and own[0] == id(c)
                    and own[1] is getattr(c, "keys", None)
                    and own[2] is getattr(c, "values", None)
                ):
                    c._kv_hw = c._idx if hasattr(c, "_idx") else c.offset
            return

        rejected_rows = [int(block_size) - a - 1 for a in acc_list]
        if all(r <= 0 for r in rejected_rows):
            return
        refused = []
        for c in prompt_cache:
            if callable(getattr(c, "trim_rows", None)):
                if not c._can_trim_rows(rejected_rows):
                    refused.append(type(c).__name__)
            elif not c.is_trimmable():
                refused.append(type(c).__name__)
        if refused:
            raise RuntimeError(
                f"Muse Glimmer batched MTP rollback: untrimmable cache leaves "
                f"{refused} (rejected={rejected_rows})"
            )

        min_rej = min(rejected_rows)
        extra = [r - min_rej for r in rejected_rows]
        has_extra = any(e > 0 for e in extra)
        for c in prompt_cache:
            if callable(getattr(c, "trim_rows", None)):
                if c.trim_rows(rejected_rows) != rejected_rows:
                    raise RuntimeError(
                        f"Muse Glimmer batched MTP rollback: "
                        f"{type(c).__name__}.trim_rows({rejected_rows}) refused "
                        f"after _can_trim_rows() - cache state is now inconsistent"
                    )
                continue
            if min_rej > 0 and c.trim(min_rej) != min_rej:
                raise RuntimeError(
                    f"Muse Glimmer batched MTP rollback: {type(c).__name__}.trim"
                    f"({min_rej}) refused - cache state is now inconsistent"
                )
            if has_extra:
                c.prepare(right_padding=extra)
                c.finalize()
            else:
                own = getattr(c, "_kv_own", None)
                if (
                    own is not None
                    and own[0] == id(c)
                    and own[1] is getattr(c, "keys", None)
                    and own[2] is getattr(c, "values", None)
                ):
                    c._kv_hw = c._idx


class MuseGlimmerSpecLM(SpecHooks, mg.Model):
    """Vendored Muse Glimmer ``Model`` + the speculative hooks, in the shape
    the owned MTP engine drives (``model.language_model``)."""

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
        # keyword. shared_kv is never used (the drafter owns its KV).
        del n_to_process, kwargs
        want_hidden = return_hidden or return_shared_kv
        if want_hidden and self._dflash_capture is not None:
            h, caps = self.model(
                inputs, cache, capture_layers=self._dflash_capture,
                inputs_embeds=inputs_embeds)
            return _SpecOutput(logits=self._spec_logits(h),
                               hidden_states=[self._dflash_pack(h, caps)])
        h = self.model(inputs, cache, inputs_embeds=inputs_embeds)
        logits = self._spec_logits(h)
        if not want_hidden:
            from gmlx._vendor.mlx_vlm.models.base import LanguageModelOutput

            return LanguageModelOutput(logits=logits)
        return _SpecOutput(logits=logits, hidden_states=[h])
