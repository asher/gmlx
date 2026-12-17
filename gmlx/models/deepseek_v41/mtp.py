# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""DeepSeek-V4.1-Flash speculative target hooks for DSpark drafting.

Exposes the owned speculative engine hooks on both the text target
(``DeepseekV41SpecLM``) and the VLM language model
(``gmlx.models.deepseek_v41.vlm_model.LanguageModel``).

When ``_dspark_capture`` is set, engine-facing hiddens pack the final normed
hidden followed by each captured layer input's hc-mean along the last axis.
Rejected drafts rewind sliding-window and pooling caches through their undo
logs and rebuild the engram n-gram token history from the pre-verify state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

import mlx.core as mx

from gmlx.cache.kv_append import root_values
from gmlx.cache.kv_cache import (
    MTP_UNDO_WIDTH,
    ArraysCache,
    CacheList,
    set_undo_armed,
)

from . import model as v41


@dataclass
class _SpecOutput:
    """Duck-typed output for the owned engine's ``return_hidden`` calls."""

    logits: mx.array
    hidden_states: List[mx.array]
    shared_kv_states: dict = field(default_factory=dict)
    gdn_states: Optional[list] = None


def _trim_leaves(prompt_cache: List[Any]) -> List[Any]:
    """Cache leaves that trim on rollback (all leaves except ArraysCache)."""
    leaves: List[Any] = []
    for entry in prompt_cache:
        for leaf in getattr(entry, "caches", None) or (entry,):
            if leaf is not None and not isinstance(leaf, ArraysCache):
                leaves.append(leaf)
    return leaves


class DeepseekV41SpecHooks:
    """Speculative hooks mixed into ``DeepseekV41SpecLM`` and the VLM
    ``LanguageModel``."""

    spec_rollback_width = MTP_UNDO_WIDTH
    speculative_rollback_repeatable = True
    ragged_spec_rollback = True
    requires_uniform_batch_acceptance = False

    def _init_spec_hooks(self) -> None:
        self._dspark_capture: Optional[tuple] = None

    def _head(self, out: mx.array) -> mx.array:
        if out.shape[1] == 0:
            return mx.zeros(
                (out.shape[0], 0, self.model.args.vocab_size), dtype=out.dtype
            )
        if getattr(self.model.args, "tie_word_embeddings", False):
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    def _dspark_pack(self, out: mx.array, caps: List[mx.array]) -> mx.array:
        return mx.concatenate([out, *caps], axis=-1)

    def _dspark_unpack_out(self, hidden: mx.array) -> mx.array:
        return hidden[..., : self.model.args.hidden_size]

    def chunked_prefill_policy(self, **kwargs):
        return True

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
        inputs_embeds: Optional[mx.array] = None,
        n_to_process: Optional[int] = None,
        return_hidden: bool = False,
        return_shared_kv: bool = False,
        mask: Optional[mx.array] = None,
        **kwargs,
    ):
        skip_logits = kwargs.pop("skip_logits", False)
        del n_to_process, mask, kwargs
        image_mask = None
        if inputs_embeds is not None:
            vocab = int(self.model.args.vocab_size)
            media = inputs >= vocab
            if bool(mx.any(media)):
                image_mask = media
        want_hidden = return_hidden or return_shared_kv
        if want_hidden and self._dspark_capture is not None:
            out, caps = self.model(
                inputs,
                cache,
                input_embeddings=inputs_embeds,
                image_mask=image_mask,
                capture_layers=self._dspark_capture,
            )
            logits = None if skip_logits else self._head(out)
            return _SpecOutput(
                logits=logits,
                hidden_states=[self._dspark_pack(out, caps)],
            )
        out = self.model(
            inputs,
            cache,
            input_embeddings=inputs_embeds,
            image_mask=image_mask,
        )
        logits = None if skip_logits else self._head(out)
        if not want_hidden:
            from gmlx._vendor.mlx_vlm.models.base import LanguageModelOutput

            return LanguageModelOutput(logits=logits)
        return _SpecOutput(logits=logits, hidden_states=[out])

    def speculative_logits_from_hidden(self, hidden: mx.array) -> mx.array:
        if self._dspark_capture is not None:
            hidden = self._dspark_unpack_out(hidden)
        return self._head(hidden)

    def speculative_argmax_from_hidden(self, hidden: mx.array) -> mx.array:
        return mx.argmax(self.speculative_logits_from_hidden(hidden), axis=-1)

    def speculative_verify_hidden(self, verify_input: mx.array, prompt_cache):
        slot = self.model._history_slot(prompt_cache, CacheList)
        sink = [(slot[0] if slot is not None else None, verify_input)]
        set_undo_armed(True)
        try:
            if self._dspark_capture is not None:
                out, caps = self.model(
                    verify_input,
                    prompt_cache,
                    capture_layers=self._dspark_capture,
                )
                return self._dspark_pack(out, caps), {}, sink
            out = self.model(verify_input, prompt_cache)
        finally:
            set_undo_armed(False)
        return out, {}, sink

    def one_row_cache(self, prompt_cache: list) -> None:
        from gmlx.models.hy_v4.model import one_row_cache

        prompt_cache[:] = one_row_cache(prompt_cache, self.make_cache())

    def rollback_speculative_cache(
        self, prompt_cache, gdn_states, accepted, block_size: int
    ) -> None:
        if isinstance(accepted, mx.array):
            acc = [int(x) for x in accepted.reshape(-1).tolist()]
        elif isinstance(accepted, (list, tuple)):
            acc = [int(x) for x in accepted]
        else:
            acc = [int(accepted)]
        rejected = [int(block_size) - a - 1 for a in acc]
        if all(r <= 0 for r in rejected):
            return
        leaves = _trim_leaves(prompt_cache)
        if len(acc) == 1:
            rej0 = rejected[0]
            refused = [
                type(leaf).__name__
                for leaf in leaves
                if not (
                    leaf._can_trim(rej0)
                    if hasattr(leaf, "_can_trim")
                    else leaf.is_trimmable()
                )
            ]
            if refused:
                raise RuntimeError(
                    f"deepseek_v41 MTP rollback: untrimmable cache leaves "
                    f"{refused} (rejected={rej0}); undo log missing or consumed"
                )
            from gmlx.cache.kv_cache import RotatingKVCache, _sliding_notrim

            for leaf in leaves:
                if leaf.trim(rej0) != rej0:
                    raise RuntimeError(
                        f"deepseek_v41 MTP rollback: {type(leaf).__name__}.trim"
                        f"({rej0}) refused after is_trimmable(); cache state "
                        "is inconsistent"
                    )
                if (
                    type(leaf) is RotatingKVCache
                    and leaf.keep == 0
                    and leaf.keys is not None
                    and (leaf.values is None or leaf.values.shape[3] == 0)
                    and leaf.keys.shape[2] > leaf.max_size
                    and leaf._idx == leaf.keys.shape[2]
                    and not _sliding_notrim()
                ):
                    from gmlx.cache.kv_append import release_ring

                    leaf.keys = mx.contiguous(leaf.keys[..., -leaf.max_size :, :])
                    leaf._idx = leaf.max_size
                    release_ring(leaf)
                    if leaf.values is not None:
                        leaf.values = mx.zeros(
                            (leaf.values.shape[0], leaf.values.shape[1], leaf.max_size, 0),
                            dtype=leaf.values.dtype,
                        )
                if hasattr(leaf, "values"):
                    root_values(leaf)
        else:
            refused = [
                type(leaf).__name__
                for leaf in leaves
                if not (
                    hasattr(leaf, "_can_trim_rows")
                    and callable(getattr(leaf, "trim_rows", None))
                    and leaf._can_trim_rows(rejected)
                )
            ]
            if refused:
                raise RuntimeError(
                    f"deepseek_v41 batched MTP rollback: untrimmable cache leaves "
                    f"{refused} (rejected={rejected}); undo log missing or consumed"
                )
            for leaf in leaves:
                if leaf.trim_rows(rejected) != rejected:
                    raise RuntimeError(
                        f"deepseek_v41 batched MTP rollback: "
                        f"{type(leaf).__name__}.trim_rows({rejected}) refused "
                        "after _can_trim_rows(); cache state is inconsistent"
                    )
                if hasattr(leaf, "values"):
                    root_values(leaf)
        slot = self.model._history_slot(prompt_cache, CacheList)
        if slot is not None and gdn_states and self.model.engram_hash is not None:
            history, tokens = gdn_states[0]
            if len(acc) == 1:
                slot[0] = self.model.engram_hash.history_after(
                    history, tokens[:, : acc[0] + 1]
                )
            else:
                parts = []
                for i, a_i in enumerate(acc):
                    hi = None if history is None else history[i : i + 1]
                    parts.append(
                        self.model.engram_hash.history_after(
                            hi, tokens[i : i + 1, : a_i + 1]
                        )
                    )
                slot[0] = mx.concatenate(parts, axis=0)


class DeepseekV41SpecLM(DeepseekV41SpecHooks, v41.Model):
    """DeepSeek-V4.1 text model carrying the speculative hooks."""

    def __init__(self, config):
        super().__init__(config)
        self._init_spec_hooks()
