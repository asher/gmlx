# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""NemoChonk MTP speculative target hooks and native-head drafter.

NemoChonk GGUFs store the built-in MTP block at ``blk.{num_hidden_layers}``
(block 40 on Nano): four ``nextn.*`` projections and norms plus one Sparse MQA
and Shortcut Latent MoE decoder layer on a single-stream residual.

Reference runtime: llama.cpp ``src/models/nemochonk.cpp`` ``build_mtp``:

    e = rms_norm(tok_embd(tokens), enorm)
    h = rms_norm(h_trunk, hnorm)
    x = eh_proj(concat(e, h))
    res = x + sparse_mqa(attn_norm(x))
    routed = rms_norm(x, ffn_pre_exp_norm)
    shared = rms_norm(res, ffn_norm)
    cur = res + shortcut_moe(shared, routed)
    h_out = rms_norm(cur, shared_head_norm)
    logits = lm_head(h_out)

``h_trunk`` is the trunk output after stream collapse and ``output_norm``, so
the target hooks pass ``NemochonkModel``'s output directly to ``lm_head`` and
to the drafter without applying ``output_norm`` a second time. Multi-step
rollouts chain ``h_out`` (post-``shared_head_norm``) into the next draft step.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, List, Optional

import mlx.core as mx
import mlx.nn as nn

from gmlx.cache.attention import create_attention_mask
from gmlx.cache.kv_cache import ArraysCache
from gmlx.envflags import env_bool, env_int
from gmlx.spec.drafter_protocol import native_block_size
from gmlx.spec.mtp_drafter import QwenMTPDrafter

from . import model as nc
from .cache import NemochonkAttnCache

# Block total (draft tokens + 1 bonus token). 4 drafts 3 tokens per round,
# keeping the verify batch within the <= 8 fused GDP and Lightning indexer path.
BLOCK_DEFAULT = 4
BLOCK_MAX = 8


def default_block_size() -> int:
    raw = env_int("GMLX_NEMOCHONK_MTP_BLOCK", BLOCK_DEFAULT)
    return max(2, min(BLOCK_MAX, int(raw)))


@dataclass
class NemochonkMTPConfig:
    """Drafter configuration wrapping the target ``ModelArgs``."""

    text_config: nc.ModelArgs
    block_size: int = field(default_factory=default_block_size)
    native_block_size: int = BLOCK_MAX


@dataclass
class _SpecOutput:
    """Return value expected by the owned MTP engine when ``return_hidden=True``."""

    logits: Optional[mx.array]
    hidden_states: List[mx.array]
    shared_kv_states: dict = field(default_factory=dict)
    gdn_states: Optional[list] = None


def rollback_verify_sink(sink: list, keep: int) -> None:
    """Rewind GDP ``ArraysCache`` entries after a verify pass to ``keep`` tokens."""
    for entry in sink:
        cache = entry["cache"]
        states = entry.get("states")
        if states is not None and 0 <= keep < len(states):
            cache[0], cache[1] = states[keep]
            continue
        cache[0], cache[1] = entry["pre"]
        if keep <= 0:
            continue
        mask = entry["mask"]
        if isinstance(mask, mx.array):
            mask = mask[:, :keep]
        entry["layer"](entry["inputs"][:, :keep], mask=mask, cache=cache)


def _attn_leaves(prompt_cache: List[Any], sink_ids: set[int]) -> List[Any]:
    leaves: List[Any] = []
    for entry in prompt_cache:
        if entry is None or id(entry) in sink_ids or isinstance(entry, ArraysCache):
            continue
        leaves.append(entry)
    return leaves


class NemochonkSpecHooks:
    """Speculative target hooks shared by ``NemochonkSpecLM`` and ``vlm_model.LanguageModel``."""

    spec_rollback_width = BLOCK_MAX
    speculative_rollback_repeatable = True

    def _head(self, out: mx.array) -> mx.array:
        if getattr(self, "lm_head", None) is None or self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    def chunked_prefill_policy(self, **kwargs) -> bool:
        return True

    def speculative_logits_from_hidden(self, hidden: mx.array) -> mx.array:
        return self._head(hidden)

    def speculative_argmax_from_hidden(self, hidden: mx.array) -> mx.array:
        return mx.argmax(self._head(hidden), axis=-1)

    def speculative_verify_hidden(self, verify_input: mx.array, prompt_cache):
        sink: list = []
        hidden = self.model(
            verify_input, cache=prompt_cache, ssm_verify_sink=sink
        )
        return hidden, {}, sink

    def rollback_speculative_cache(
        self, prompt_cache, gdn_states, accepted, block_size: int
    ) -> None:
        if isinstance(accepted, mx.array):
            accepted = int(accepted.reshape(-1)[0].item())
        accepted = int(accepted)
        rejected = int(block_size) - accepted - 1
        if rejected <= 0:
            return
        sink = gdn_states or []
        sink_ids = {id(e["cache"]) for e in sink}
        leaves = _attn_leaves(prompt_cache, sink_ids)
        refused = [
            type(leaf).__name__ for leaf in leaves if not leaf.is_trimmable()
        ]
        if refused:
            raise RuntimeError(
                f"nemochonk MTP rollback expected trimmable attention caches, "
                f"found {refused} (rejected={rejected}); pass --no-mtp if a "
                "non-trimmable cache wrapper is active"
            )
        for leaf in leaves:
            trimmed = leaf.trim(rejected)
            if trimmed != rejected:
                raise RuntimeError(
                    f"nemochonk MTP rollback expected {type(leaf).__name__}.trim"
                    f"({rejected}) to trim {rejected} rows, got {trimmed}; "
                    "cache offsets are out of sync"
                )
        if sink:
            rollback_verify_sink(sink, accepted + 1)


class NemochonkSpecLM(NemochonkSpecHooks, nc.Model):
    """Text-only NemoChonk ``Model`` with MTP speculative decoding hooks."""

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
        out = self.model(
            inputs, cache=cache, input_embeddings=inputs_embeds
        )
        logits = None if skip_logits else self._head(out)
        if not (return_hidden or return_shared_kv):
            from gmlx._vendor.mlx_vlm.models.base import LanguageModelOutput

            return LanguageModelOutput(logits=logits)
        return _SpecOutput(logits=logits, hidden_states=[out])


def _mtp_layer_args(args: nc.ModelArgs) -> nc.ModelArgs:
    """Extend ``args`` by one Sparse MQA + Shortcut MoE slot for the MTP block."""
    n = int(args.num_hidden_layers)
    kv_list = [nc._at_layer(args.num_key_value_heads, i) for i in range(n)]
    ff_list = [nc._at_layer(args.intermediate_size, i) for i in range(n)]
    moe_list = [nc._at_layer(args.moe_intermediate_size, i) for i in range(n)]

    mtp_kv = int(args.mtp_num_key_value_heads or 1)
    mtp_ff = int(args.mtp_intermediate_size or 0)
    mtp_moe = int(args.mtp_moe_intermediate_size or 0)
    if mtp_moe <= 0 and mtp_ff <= 0:
        nonzero_moe = [v for v in moe_list if v > 0]
        mtp_moe = nonzero_moe[-1] if nonzero_moe else 4096

    return replace(
        args,
        num_hidden_layers=n + 1,
        num_key_value_heads=kv_list + [mtp_kv],
        intermediate_size=ff_list + [mtp_ff],
        moe_intermediate_size=moe_list + [mtp_moe],
    )


class NemochonkMTPLayer(nn.Module):
    """Single-stream Sparse MQA + Shortcut Latent MoE block for NemoChonk MTP."""

    def __init__(self, args: nc.ModelArgs):
        super().__init__()
        layer_args = _mtp_layer_args(args)
        mtp_idx = int(args.num_hidden_layers)
        dim = args.hidden_size
        eps = args.rms_norm_eps

        self.input_layernorm = nn.RMSNorm(dim, eps=eps)
        self.self_attn = nc.NemochonkSparseMQA(layer_args)
        self.post_attention_layernorm = nn.RMSNorm(dim, eps=eps)

        self.has_moe = layer_args.moe_ffn_dim(mtp_idx) > 0
        self.has_pre_exp_norm = bool(args.mtp_has_pre_exp_norm) and self.has_moe
        if self.has_pre_exp_norm:
            self.pre_exp_norm = nn.RMSNorm(dim, eps=eps)
        if self.has_moe:
            self.mlp = nc.NemochonkMoE(layer_args, mtp_idx)
        else:
            self.mlp = nc.NemochonkDenseMLP(
                dim, layer_args.dense_ffn_dim(mtp_idx), args.relu_clamp
            )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        res = x + self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        shared = self.post_attention_layernorm(res)
        if self.has_moe:
            routed = self.pre_exp_norm(x) if self.has_pre_exp_norm else shared
            return res + self.mlp(shared, routed)
        return res + self.mlp(shared)


class NemochonkMTPDrafter(QwenMTPDrafter):
    """Native-head MTP drafter using NemoChonk's Sparse MQA + Shortcut MoE head."""

    prefer_requested_block_size = False
    cap_at_configured_depth = True
    supports_kv_sidecar = False
    requires_owned_engine = True

    def __init__(self, config: NemochonkMTPConfig):
        nn.Module.__init__(self)
        if not 2 <= int(config.block_size) <= BLOCK_MAX:
            raise ValueError(
                f"NemochonkMTPDrafter expected block_size in [2, {BLOCK_MAX}], "
                f"found {config.block_size}; set GMLX_NEMOCHONK_MTP_BLOCK within range"
            )
        self.config = config
        self._native_block_size = (
            native_block_size(config) or int(config.block_size)
        )
        args = config.text_config
        dim = args.hidden_size
        eps = args.rms_norm_eps

        self.fc = nn.Linear(2 * dim, dim, bias=False)
        self.pre_fc_norm_embedding = nn.RMSNorm(dim, eps=eps)
        self.pre_fc_norm_hidden = nn.RMSNorm(dim, eps=eps)
        self.layers = [NemochonkMTPLayer(args)]
        self.norm = nn.RMSNorm(dim, eps=eps)

        self._postnorm_feed = env_bool("GMLX_MTP_POSTNORM_FEED", True)

        self._input_embed = None
        self._input_embed_scale: float = 1.0
        self._lm_head_fn = None

        self._cache: List[Any] = []
        self._seed_token: Optional[mx.array] = None
        self._seed_hidden: Optional[mx.array] = None
        self._round_appended = 0

        self.accept_lens: List[float] = []
        self.draft_lens: List[int] = []

    def make_cache(self, left_padding: Optional[List[int]] = None) -> List[Any]:
        if left_padding is not None:
            raise NotImplementedError(
                "NemochonkMTPDrafter expected B=1 decoding, found batched "
                "left_padding; MoE targets cap speculative width at 1"
            )
        return [NemochonkAttnCache() for _ in self.layers]

    def inject_rows(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "NemochonkMTPDrafter supports B=1 speculative decoding only"
        )

    def _forward(
        self,
        tokens: mx.array,
        hidden: mx.array,
        cache: Optional[List[Any]] = None,
    ) -> mx.array:
        embed = self._input_embed(tokens.astype(mx.int32))
        if self._input_embed_scale != 1.0:
            embed = embed * self._input_embed_scale
        h = mx.concatenate(
            [self.pre_fc_norm_embedding(embed), self.pre_fc_norm_hidden(hidden)],
            axis=-1,
        )
        h = self.fc(h)
        caches = self._cache if cache is None else cache
        c = caches[0] if caches else None
        mask = create_attention_mask(h, c)
        return self.layers[0](h, mask=mask, cache=c)


_NEMOCHONK_MTP_MAP = {
    "nextn.eh_proj": "fc.weight",
    "nextn.enorm": "pre_fc_norm_embedding.weight",
    "nextn.hnorm": "pre_fc_norm_hidden.weight",
    "nextn.shared_head_norm": "norm.weight",
    "attn_norm": "layers.0.input_layernorm.weight",
    "attn_q": "layers.0.self_attn.q_proj.weight",
    "attn_k": "layers.0.self_attn.k_proj.weight",
    "attn_v": "layers.0.self_attn.v_proj.weight",
    "attn_output": "layers.0.self_attn.o_proj.weight",
    "indexer.q_norm": "layers.0.self_attn.indexer.q_norm.weight",
    "indexer.k_norm": "layers.0.self_attn.indexer.k_norm.weight",
    "indexer.attn_q_b": "layers.0.self_attn.indexer.wq_b.weight",
    "indexer.attn_k": "layers.0.self_attn.indexer.wk.weight",
    "indexer.wq_b": "layers.0.self_attn.indexer.wq_b.weight",
    "indexer.wk": "layers.0.self_attn.indexer.wk.weight",
    "indexer.proj": "layers.0.self_attn.indexer.weights_proj.weight",
    "ffn_norm": "layers.0.post_attention_layernorm.weight",
    "ffn_pre_exp_norm": "layers.0.pre_exp_norm.weight",
    "ffn_gate_inp": "layers.0.mlp.gate.weight",
    "ffn_latent_down": "layers.0.mlp.latent_down.weight",
    "ffn_latent_up": "layers.0.mlp.latent_up.weight",
    "ffn_routed_norm": "layers.0.mlp.routed_norm.weight",
    "ffn_up_exps": "layers.0.mlp.switch_mlp.fc1.weight",
    "ffn_down_exps": "layers.0.mlp.switch_mlp.fc2.weight",
    "ffn_up_shexp": "layers.0.mlp.shared_experts.up_proj.weight",
    "ffn_down_shexp": "layers.0.mlp.shared_experts.down_proj.weight",
    "ffn_up": "layers.0.mlp.up_proj.weight",
    "ffn_down": "layers.0.mlp.down_proj.weight",
}

_NEMOCHONK_MTP_RAW = {
    "indexer.q_norm.bias": "layers.0.self_attn.indexer.q_norm.bias",
    "indexer.k_norm.bias": "layers.0.self_attn.indexer.k_norm.bias",
    "exp_probs_b.bias": "layers.0.mlp.gate.e_score_correction_bias",
}

_NEMOCHONK_MTP_SHARED = (
    "token_embd.weight",
    "output.weight",
    "output_norm.weight",
    "hc_head_read.weight",
)


def remap_nemochonk_mtp_arrays(
    arrays: dict,
    kquant_meta: dict,
    *,
    first_mtp_block: int,
):
    """Remap ``blk.{first_mtp_block}.*`` tensors onto ``NemochonkMTPDrafter``.

    NemoChonk converts Q and K directly from Mistral format without Llama RoPE
    permutation, so all weights pass through unchanged. Unknown tensors in the
    MTP block raise a ``RuntimeError`` so converter changes fail loud at load.
    """
    from gmlx.load.remap import is_weight_scale

    def _strip_weight(name: str) -> str:
        return name[: -len(".weight")] if name.endswith(".weight") else name

    hf_weights: dict[str, mx.array] = {}
    hf_kquant_meta: dict[str, str] = {}
    stats = {"mapped": 0, "skipped": 0}
    prefix = f"blk.{int(first_mtp_block)}."

    for name, arr in arrays.items():
        if name.endswith(".scales") or name.endswith(".biases"):
            continue
        if not name.startswith(prefix):
            if name in _NEMOCHONK_MTP_SHARED:
                stats["skipped"] += 1
            continue
        rest = name[len(prefix) :]
        if rest.endswith(".input_scale"):
            stats["skipped"] += 1
            continue
        if rest.endswith(".scale"):
            if not is_weight_scale(name):
                stats["skipped"] += 1
                continue
            target = _NEMOCHONK_MTP_MAP.get(rest[: -len(".scale")])
            if target is None:
                raise RuntimeError(
                    f"nemochonk MTP remap found unknown scale tensor {name!r} "
                    f"in block {first_mtp_block}; update _NEMOCHONK_MTP_MAP"
                )
            hf_weights[_strip_weight(target) + ".out_scale"] = arr.reshape(-1)
            stats["mapped"] += 1
            continue
        raw_target = _NEMOCHONK_MTP_RAW.get(rest)
        if raw_target is not None:
            hf_weights[raw_target] = arr
            stats["mapped"] += 1
            continue
        base = _strip_weight(rest)
        target = _NEMOCHONK_MTP_MAP.get(base)
        if target is None:
            raise RuntimeError(
                f"nemochonk MTP remap found unknown tensor {name!r} in block "
                f"{first_mtp_block}; update _NEMOCHONK_MTP_MAP"
            )
        hf_weights[target] = arr
        codec = kquant_meta.get(name)
        if codec is not None:
            scales_key = _strip_weight(name) + ".scales"
            if scales_key not in arrays:
                raise RuntimeError(
                    f"nemochonk MTP remap expected {scales_key!r} alongside "
                    f"quantized tensor {name!r}, found missing scales entry"
                )
            hf_weights[_strip_weight(target) + ".scales"] = arrays[scales_key]
            hf_kquant_meta[target] = codec
        stats["mapped"] += 1

    return hf_weights, hf_kquant_meta, stats
