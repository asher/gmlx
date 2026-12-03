# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Hy4 as a speculative target: the hooks the owned MTP engine probes.

Hy4 has no draft block of its own; the DFly2 companion
(:mod:`gmlx.models.hy_v4.dfly2`) drafts for it. The verify is the plain
forward over the block, and a rejected tail is rewound by trimming every
layer's key rows and indexer keys. The image position walk is left as it
stands: a block of text rows does not move it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

import mlx.core as mx

from . import model as hy
from gmlx.cache.kv_cache import ArraysCache


@dataclass
class _SpecOutput:
    """What the owned engine reads from a ``return_hidden`` call."""

    logits: Optional[mx.array]
    hidden_states: List[mx.array]
    shared_kv_states: dict = field(default_factory=dict)
    gdn_states: Optional[list] = None


def _trim_leaves(prompt_cache: List[Any]) -> List[Any]:
    """Every layer's key rows and indexer keys; not the image walk."""
    leaves: List[Any] = []
    for entry in prompt_cache:
        for leaf in getattr(entry, "caches", None) or (entry,):
            if leaf is not None and not isinstance(leaf, ArraysCache):
                leaves.append(leaf)
    return leaves


class HyV4SpecHooks:
    """The ``speculative_*`` hooks on a Hy4 language model. The hidden the
    engine carries is the trunk's output after its final norm, the row the
    head reads and DFly2's fusion takes."""

    # rollback_speculative_cache may run again on one verify with a shorter
    # prefix and the width the first call kept: every leaf trims by offset,
    # so the trims add up.
    speculative_rollback_repeatable = True

    def _head(self, out: mx.array) -> mx.array:
        if self.lm_head is None:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    def chunked_prefill_policy(self, **kwargs):
        # The drafter reads the cache and the last chunk's selections only.
        return True

    def speculative_logits_from_hidden(self, hidden: mx.array) -> mx.array:
        return self._head(hidden)

    def speculative_argmax_from_hidden(self, hidden: mx.array) -> mx.array:
        return mx.argmax(self._head(hidden), axis=-1)

    def speculative_verify_hidden(self, verify_input: mx.array, prompt_cache):
        return self.model(verify_input, prompt_cache), {}, None

    def one_row_cache(self, prompt_cache: list) -> None:
        """Re-lay a decode batch of one row as the caches of one sequence,
        in place (``model.one_row_cache``): the engine calls this before
        it arms a drafter on a batch drained to one row, whose verify
        reads several tokens and whose drafter reads the target's keys by
        position."""
        prompt_cache[:] = hy.one_row_cache(prompt_cache, self.make_cache())

    def rollback_speculative_cache(
        self, prompt_cache, gdn_states, accepted, block_size: int
    ) -> None:
        """Rewind every layer to the accepted prefix of the verify block.
        Every leaf is checked before any is trimmed, so a refusal leaves the
        layers together."""
        del gdn_states
        if isinstance(accepted, mx.array):
            accepted = int(accepted.reshape(-1)[0].item())
        rejected = int(block_size) - int(accepted) - 1
        if rejected <= 0:
            return
        leaves = _trim_leaves(prompt_cache)
        refused = [type(leaf).__name__ for leaf in leaves
                   if not leaf.is_trimmable()]
        if refused:
            raise RuntimeError(
                f"hy_v4 MTP rollback: untrimmable cache leaves {refused}")
        for leaf in leaves:
            if leaf.trim(rejected) != rejected:
                raise RuntimeError(
                    f"hy_v4 MTP rollback: {type(leaf).__name__}.trim"
                    f"({rejected}) fell short; the layers are now apart")


class HyV4SpecLM(HyV4SpecHooks, hy.Model):
    """The Hy4 ``Model`` with the speculative hooks, for the text-only
    target."""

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
        skip_logits = kwargs.pop("skip_logits", False)
        del n_to_process, kwargs
        out = self.model(inputs, cache, input_embeddings=inputs_embeds)
        logits = None if skip_logits else self._head(out)
        if not (return_hidden or return_shared_kv):
            from gmlx._vendor.mlx_vlm.models.base import LanguageModelOutput

            return LanguageModelOutput(logits=logits)
        return _SpecOutput(logits=logits, hidden_states=[out])
