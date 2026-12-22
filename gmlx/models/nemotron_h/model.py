# SPDX-License-Identifier: MIT
# Portions copyright (c) 2025 Apple Inc. (mlx-lm nemotron_h, MIT)
# Copyright (c) 2026 Asher Feldman
"""Model for NVIDIA Nemotron-H (GGUF arch ``nemotron_h_moe``): Nano, Super,
Lightning and Bolt.

Absorbed from mlx-lm's ``nemotron_h``. The reference runtime is llama.cpp
``src/models/nemotron-h.cpp`` (trunk graph) and ``src/llama-graph.cpp``
``build_moe_ffn``. Changes from mlx-lm:

- The MoE sizes may vary per layer: ``n_routed_experts``,
  ``moe_intermediate_size`` and ``num_experts_per_tok`` each take a scalar
  or a list indexed by layer (Bolt, Puzzle).
- The router runs in fp32, as llama.cpp's F32 ``ffn_gate_inp`` matmul does.
- The routing weights are renormalized over a sum clamped at
  6.103515625e-5, whatever the top-k, and scaled only when the scale is
  neither 0 nor 1.

Block kinds: ``M`` Mamba-2, ``*`` attention (no RoPE), ``E`` MoE, ``-``
dense MLP. Every block is ``x + mixer(rms_norm(x))``.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn

from gmlx._vendor.mlx_lm.models.activations import swiglu
from gmlx._vendor.mlx_lm.models.base import BaseModelArgs
from gmlx._vendor.mlx_lm.models.ssm import ssm_attn, ssm_update
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchMLP
from gmlx.cache.attention import (
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from gmlx.cache.kv_cache import ArraysCache, KVCache
from gmlx.models.f32_router import router_logits

# llama.cpp build_moe_ffn clamps the weight sum here before dividing.
_WEIGHT_SUM_FLOOR = 6.103515625e-5

PerLayer = Union[int, List[int], None]


def per_layer(value: PerLayer, layer_idx: Optional[int]):
    """``value`` at ``layer_idx`` when it is a list, else ``value``. An index
    past the list (an appended MTP block) or None takes the largest entry."""
    if not isinstance(value, (list, tuple)):
        return value
    if layer_idx is not None and 0 <= layer_idx < len(value):
        return value[layer_idx]
    return max(value) if value else None


@dataclass()
class ModelArgs(BaseModelArgs):
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    max_position_embeddings: int
    num_attention_heads: int
    num_key_value_heads: int
    attention_bias: bool
    mamba_num_heads: int
    mamba_head_dim: int
    mamba_proj_bias: bool
    ssm_state_size: int
    conv_kernel: int
    n_groups: int
    mlp_bias: bool
    layer_norm_epsilon: float
    use_bias: bool
    use_conv_bias: bool
    hybrid_override_pattern: Optional[List[str]] = None
    layers_block_type: Optional[List[str]] = None
    head_dim: Optional[int] = None
    moe_intermediate_size: PerLayer = None
    moe_shared_expert_intermediate_size: Optional[int] = None
    moe_latent_size: Optional[int] = None
    n_group: Optional[int] = None
    n_routed_experts: PerLayer = None
    n_shared_experts: Optional[int] = None
    topk_group: Optional[int] = None
    num_experts_per_tok: PerLayer = None
    norm_topk_prob: Optional[bool] = None
    routed_scaling_factor: Optional[float] = None
    time_step_limit: Optional[Tuple[float, float]] = None
    time_step_min: Optional[float] = None
    time_step_max: Optional[float] = None

    # Map from layers_block_type names to single-char pattern codes
    _block_type_to_char = {"mamba": "M", "attention": "*", "moe": "E", "mlp": "-"}

    def __post_init__(self):
        if self.time_step_limit is None:
            self.time_step_limit = (0.0, float("inf"))

        # Normalize to hybrid_override_pattern (single-char list)
        if self.hybrid_override_pattern is None and self.layers_block_type is not None:
            self.hybrid_override_pattern = [
                self._block_type_to_char[t] for t in self.layers_block_type
            ]
        if self.hybrid_override_pattern is not None:
            self.num_hidden_layers = len(self.hybrid_override_pattern)


class MambaRMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float, group_size: int):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones(hidden_size)
        self.group_size = group_size

    def __call__(self, x: mx.array, gate: mx.array = None) -> mx.array:
        if gate is not None:
            x = swiglu(gate, x)
        x = mx.unflatten(x, axis=-1, shape=(-1, self.group_size))
        x = mx.fast.rms_norm(x, weight=None, eps=self.eps)
        return self.weight * x.flatten(-2)


# A prefill chunk at least this wide evaluates each Mamba layer as it
# finishes. Decode and speculative verify rounds stay one lazy graph.
PREFILL_EVAL_ROWS = 64


class NemotronHMamba2Mixer(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_heads = args.mamba_num_heads
        self.hidden_size = args.hidden_size
        self.ssm_state_size = args.ssm_state_size
        self.conv_kernel_size = args.conv_kernel
        self.intermediate_size = args.mamba_num_heads * args.mamba_head_dim
        self.n_groups = args.n_groups
        self.head_dim = args.mamba_head_dim
        self.time_step_limit = args.time_step_limit
        self.heads_per_group = self.num_heads // self.n_groups

        self.conv_dim = self.intermediate_size + 2 * self.n_groups * self.ssm_state_size

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=args.conv_kernel,
            padding=0,
            groups=self.conv_dim,
            bias=args.use_conv_bias,
        )

        projection_size = self.intermediate_size + self.conv_dim + self.num_heads
        self.in_proj = nn.Linear(
            self.hidden_size, projection_size, bias=args.mamba_proj_bias
        )

        self.dt_bias = mx.ones(self.num_heads)
        self.A_log = mx.log(mx.arange(1, self.num_heads + 1, dtype=mx.float32))
        self.D = mx.ones(self.num_heads)

        group_size = self.intermediate_size // self.n_groups
        self.norm = MambaRMSNormGated(
            self.intermediate_size,
            eps=args.layer_norm_epsilon,
            group_size=group_size,
        )
        self.out_proj = nn.Linear(
            self.intermediate_size, self.hidden_size, bias=args.mamba_proj_bias
        )

    def _conv(
        self,
        conv_input: mx.array,
        cache: Optional[ArraysCache],
        mask: Optional[mx.array],
        record: Optional[dict] = None,
    ) -> mx.array:
        if mask is not None:
            conv_input = mx.where(mask[..., None], conv_input, 0)

        if cache is not None:
            if cache[0] is None:
                conv_state = mx.zeros(
                    (conv_input.shape[0], self.conv_kernel_size - 1, self.conv_dim),
                    dtype=conv_input.dtype,
                )
            else:
                conv_state = cache[0]
            padded_input = mx.concatenate([conv_state, conv_input], axis=1)
            n_keep = self.conv_kernel_size - 1
            if cache.lengths is not None:
                t = padded_input.shape[1]
                ends = mx.clip(cache.lengths, 0, t - n_keep)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(padded_input, positions, axis=1)
            else:
                cache[0] = padded_input[:, -n_keep:, :]
                if record is not None:
                    record["conv_window"] = padded_input
        else:
            padded_input = mx.pad(
                conv_input, [(0, 0), (self.conv_kernel_size - 1, 0), (0, 0)]
            )

        conv_output = self.conv1d(padded_input)
        return nn.silu(conv_output)

    def _ssm(
        self,
        hidden_states: mx.array,
        B: mx.array,
        C: mx.array,
        dt: mx.array,
        cache: Optional[ArraysCache],
        mask: Optional[mx.array],
    ) -> mx.array:
        batch_size, seq_len, _ = hidden_states.shape

        hidden_states = hidden_states.reshape(
            batch_size, seq_len, self.num_heads, self.head_dim
        )
        B = B.reshape(batch_size, seq_len, self.n_groups, self.ssm_state_size)
        C = C.reshape(batch_size, seq_len, self.n_groups, self.ssm_state_size)
        state = cache[1] if cache else None
        # A right-padded batch ends each row's state at its length.
        lengths = cache.lengths if cache else None

        y, state = ssm_update(
            hidden_states,
            self.A_log,
            B,
            C,
            self.D.astype(hidden_states.dtype),
            dt,
            self.dt_bias,
            state,
            self.time_step_limit,
            mask,
            lengths,
        )
        if cache:
            cache[1] = state

        return y.reshape(batch_size, seq_len, self.intermediate_size)

    def __call__(
        self,
        hidden_states: mx.array,
        mask: Optional[mx.array],
        cache: Optional[ArraysCache] = None,
        record: Optional[dict] = None,
    ) -> mx.array:
        """``record`` (a dict) receives the conv window and the SSM inputs
        :meth:`replay_prefix` needs to rewind ``cache``."""
        projected = self.in_proj(hidden_states)

        gate, conv_input, dt = mx.split(
            projected,
            [self.intermediate_size, self.intermediate_size + self.conv_dim],
            axis=-1,
        )
        conv_output = self._conv(conv_input, cache, mask, record)
        hidden_states_ssm, B, C = mx.split(
            conv_output,
            [
                self.intermediate_size,
                self.intermediate_size + self.n_groups * self.ssm_state_size,
            ],
            axis=-1,
        )
        if record is not None and "conv_window" in record:
            record["ssm_inputs"] = (hidden_states_ssm, B, C, dt)
        y = self._ssm(hidden_states_ssm, B, C, dt, cache, mask)
        if cache:
            cache.advance(y.shape[1])
        y = self.norm(y, gate)
        out = self.out_proj(y)
        if cache is not None and hidden_states.shape[1] >= PREFILL_EVAL_ROWS:
            # Left lazy, a chunk's cache update keeps this layer's scan
            # scratch alive until the whole chunk is evaluated. The copy
            # keeps the conv tail from pinning the chunk's conv input.
            cache[0] = cache[0] * 1
            mx.eval(out, [c for c in (cache[0], cache[1]) if c is not None])
        return out

    def replay_prefix(self, record: dict, n: int, cache: ArraysCache,
                      mask: Optional[mx.array]) -> None:
        """Set ``cache``, holding the state before a recorded call, to the
        state after the call's first ``n`` positions. Only the scan runs."""
        n_keep = self.conv_kernel_size - 1
        cache[0] = mx.contiguous(record["conv_window"][:, n:n + n_keep])
        x, B, C, dt = (a[:, :n] for a in record["ssm_inputs"])
        if isinstance(mask, mx.array):
            mask = mask[:, :n]
        self._ssm(x, B, C, dt, cache, mask)


class NemotronHAttention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.num_heads = args.num_attention_heads
        self.head_dim = (
            args.head_dim
            if args.head_dim is not None
            else (args.hidden_size // args.num_attention_heads)
        )
        self.num_key_value_heads = args.num_key_value_heads
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=args.attention_bias
        )
        self.k_proj = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=args.attention_bias,
        )
        self.v_proj = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=args.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=args.attention_bias
        )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[KVCache] = None,
    ) -> mx.array:
        B, L, D = x.shape

        queries = self.q_proj(x).reshape(B, L, self.num_heads, -1).transpose(0, 2, 1, 3)
        keys = (
            self.k_proj(x)
            .reshape(B, L, self.num_key_value_heads, -1)
            .transpose(0, 2, 1, 3)
        )
        values = (
            self.v_proj(x)
            .reshape(B, L, self.num_key_value_heads, -1)
            .transpose(0, 2, 1, 3)
        )

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        output = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output)


class NemotronHMLP(nn.Module):
    def __init__(self, args: ModelArgs, intermediate_size=None):
        super().__init__()
        intermediate_size = intermediate_size or args.intermediate_size

        self.up_proj = nn.Linear(
            args.hidden_size, intermediate_size, bias=args.mlp_bias
        )
        self.down_proj = nn.Linear(
            intermediate_size, args.hidden_size, bias=args.mlp_bias
        )

    def __call__(self, x):
        return self.down_proj(nn.relu2(self.up_proj(x)))


@mx.compile
def group_expert_select(
    gates,
    e_score_correction_bias,
    top_k,
    n_group,
    topk_group,
    routed_scaling_factor,
    norm_topk_prob,
):

    orig_scores = scores = mx.sigmoid(gates.astype(mx.float32))
    scores = scores + e_score_correction_bias
    if n_group > 1:
        scores = mx.unflatten(scores, axis=-1, shape=(n_group, -1))
        group_scores = mx.topk(scores, 2, axis=-1).sum(axis=-1, keepdims=True)
        k = n_group - topk_group
        group_idx = mx.argpartition(group_scores, kth=k - 1, axis=-2)[..., :k, :]
        scores = mx.put_along_axis(
            scores, mx.stop_gradient(group_idx), mx.array(0.0), axis=-2
        )
        scores = mx.flatten(scores, -2, -1)

    k = top_k
    inds = mx.argpartition(-scores, kth=k - 1, axis=-1)[..., :k]
    scores = mx.take_along_axis(orig_scores, inds, axis=-1)
    if norm_topk_prob:
        denominator = scores.sum(axis=-1, keepdims=True)
        scores = scores / mx.maximum(denominator, _WEIGHT_SUM_FLOOR)
    if routed_scaling_factor not in (0.0, 1.0):
        scores = scores * routed_scaling_factor

    return inds, scores


class MoEGate(nn.Module):
    def __init__(self, config: ModelArgs, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.top_k = int(per_layer(config.num_experts_per_tok, layer_idx))
        self.norm_topk_prob = bool(config.norm_topk_prob)
        self.n_routed_experts = int(per_layer(config.n_routed_experts, layer_idx))
        self.routed_scaling_factor = float(config.routed_scaling_factor or 1.0)
        self.n_group = config.n_group or 1
        self.topk_group = config.topk_group or 1
        # fp32 like the F32 wire router; llama.cpp routes in fp32.
        self.weight = mx.zeros(
            (self.n_routed_experts, config.hidden_size), dtype=mx.float32)
        self.e_score_correction_bias = mx.zeros(
            (self.n_routed_experts,), dtype=mx.float32)

    def __call__(self, x):
        return group_expert_select(
            router_logits(x, self.weight, self.training),
            self.e_score_correction_bias,
            self.top_k,
            self.n_group,
            self.topk_group,
            self.routed_scaling_factor,
            self.norm_topk_prob,
        )


class NemotronHMoE(nn.Module):
    def __init__(self, config: ModelArgs, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.num_experts_per_tok = int(
            per_layer(config.num_experts_per_tok, layer_idx))
        self.moe_latent_size = config.moe_latent_size

        # When latent projection is used, experts operate on the latent dim
        expert_input_dim = (
            config.moe_latent_size
            if config.moe_latent_size is not None
            else config.hidden_size
        )
        self.switch_mlp = SwitchMLP(
            expert_input_dim,
            int(per_layer(config.moe_intermediate_size, layer_idx)),
            int(per_layer(config.n_routed_experts, layer_idx)),
            activation=nn.ReLU2(),
        )

        self.gate = MoEGate(config, layer_idx)
        if config.n_shared_experts is not None:
            intermediate_size = config.moe_shared_expert_intermediate_size
            self.shared_experts = NemotronHMLP(
                config, intermediate_size=intermediate_size
            )

        # Latent projection layers for dimensionality reduction before/after experts
        if config.moe_latent_size is not None:
            self.fc1_latent_proj = nn.Linear(
                config.hidden_size, config.moe_latent_size, bias=config.mlp_bias
            )
            self.fc2_latent_proj = nn.Linear(
                config.moe_latent_size, config.hidden_size, bias=config.mlp_bias
            )

    def __call__(self, x):
        residuals = x
        inds, scores = self.gate(x)

        if self.moe_latent_size is not None:
            x = self.fc1_latent_proj(x)

        y = self.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2).astype(y.dtype)

        if self.moe_latent_size is not None:
            y = self.fc2_latent_proj(y)

        if self.config.n_shared_experts is not None:
            y = y + self.shared_experts(residuals)

        return y


class NemotronHBlock(nn.Module):
    def __init__(self, args: ModelArgs, block_type: str,
                 layer_idx: Optional[int] = None):
        super().__init__()
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.layer_norm_epsilon)

        self.block_type = block_type

        if self.block_type == "M":
            self.mixer = NemotronHMamba2Mixer(args)
        elif self.block_type == "*":
            self.mixer = NemotronHAttention(args)
        elif self.block_type == "-":
            self.mixer = NemotronHMLP(args)
        elif self.block_type == "E":
            self.mixer = NemotronHMoE(args, layer_idx)

    def __call__(
        self,
        x,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        record: Optional[dict] = None,
    ):
        hidden_states = self.norm(x)
        if self.block_type == "M":
            hidden_states = self.mixer(hidden_states, mask=mask, cache=cache,
                                       record=record)
        elif self.block_type == "*":
            hidden_states = self.mixer(hidden_states, mask=mask, cache=cache)
        else:
            hidden_states = self.mixer(hidden_states)

        return x + hidden_states


class NemotronHModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.embeddings = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            NemotronHBlock(args, block_type, i)
            for i, block_type in enumerate(args.hybrid_override_pattern)
        ]
        self.norm_f = nn.RMSNorm(args.hidden_size, eps=args.layer_norm_epsilon)
        self.fa_idx = 0
        self.ssm_idx = 0
        for b in args.hybrid_override_pattern:
            if b == "*":
                break
            elif b == "M":
                self.fa_idx += 1
        for b in args.hybrid_override_pattern:
            if b == "*":
                self.ssm_idx += 1
            elif b == "M":
                break

    def __call__(
        self,
        inputs,
        cache: Optional[Any] = None,
        input_embeddings: Optional[mx.array] = None,
    ):
        hidden_states = (self.embeddings(inputs) if input_embeddings is None
                         else input_embeddings)

        if cache is None:
            cache = [None] * len(self.layers)
        attn_mask = create_attention_mask(hidden_states, cache[self.fa_idx])
        ssm_mask = create_ssm_mask(hidden_states, cache[self.ssm_idx])

        cache_counter = 0
        for layer in self.layers:
            if layer.block_type == "M" or layer.block_type == "*":
                c = cache[cache_counter]
                cache_counter += 1
            else:
                c = None

            if layer.block_type == "*":
                mask = attn_mask
            else:
                mask = ssm_mask
            hidden_states = layer(hidden_states, mask=mask, cache=c)

        return self.norm_f(hidden_states)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.backbone = NemotronHModel(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self.model_type = args.model_type

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
    ):
        out = self.backbone(inputs, cache=cache)
        return self.lm_head(out)

    @property
    def layers(self):
        return self.backbone.layers

    def make_cache(self):
        caches = []
        for layer in self.layers:
            if layer.block_type == "M":
                caches.append(ArraysCache(size=2))
            elif layer.block_type == "*":
                caches.append(KVCache())
        return caches

    def sanitize(self, weights):
        return weights

    @property
    def cast_predicate(self):
        def predicate(k):
            return not any(s in k for s in _FP32_PARAMS)

        return predicate


# Kept fp32 by the loader (loader._FP32_KEEP_BY_MODEL_TYPE["nemotron_h"]).
_FP32_PARAMS = (".mixer.gate.weight", ".e_score_correction_bias", ".A_log")


# Prefill bytes per chunk row with the per-layer eval. A Mamba layer's scan
# holds about six fp32 buffers per head as wide as the scan chunk and six as
# wide as the head; the MoE and the residual stream add the rest, priced by
# the hidden size. Measured peaks fit under it: 0.74 MiB a row on the
# 30B-A4B (64 heads, hidden 2688) and 1.17 MiB on Bolt-74B (128 heads, hidden
# 4096), both at head dim 64 and state 128. Wider chunks cost less a row.
SCAN_CHUNK = inspect.signature(ssm_attn).parameters["step"].default
SCAN_BUFFERS = 6
REST_BYTES_PER_HIDDEN = 0.29 * 2**20 / 2688


def _row_bytes(cfg) -> float:
    def get(name):
        v = cfg.get(name) if isinstance(cfg, dict) else getattr(cfg, name, None)
        return int(v or 0)

    scan = 4 * SCAN_BUFFERS * (SCAN_CHUNK + get("mamba_head_dim"))
    return get("mamba_num_heads") * scan + REST_BYTES_PER_HIDDEN * get("hidden_size")


def _transient_declaration(config):
    dim = prefill_decay_val(config, "head_dim")
    if not dim:
        hidden = prefill_decay_val(config, "hidden_size")
        heads = prefill_decay_val(config, "num_attention_heads")
        if hidden and heads:
            dim = int(hidden) // int(heads)
    from gmlx.gen.prefill_decay import TransientDeclaration

    return TransientDeclaration(int(dim)) if dim else None


def prefill_decay_val(config, name: str):
    from gmlx.gen.prefill_decay import _config_value

    return _config_value(config, name)


def _register_prefill_costs() -> None:
    from gmlx.gen import prefill_decay

    prefill_decay.register_row_cost("nemotron_h", _row_bytes)
    # Prefill attention is stock SDPA with a causal or array mask.
    for mt in ("nemotron_h", "nemotron_h_transcribe"):
        prefill_decay.register_score_profile(
            mt, prefill_decay.fused_attention_profile)
        prefill_decay.register_transient_declaration(
            mt, _transient_declaration)


_register_prefill_costs()
