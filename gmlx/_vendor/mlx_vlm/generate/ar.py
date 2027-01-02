from __future__ import annotations

import contextlib
import functools
import logging
import os
import sys
import time
import warnings
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np  # gmlx: compact deepstack rows
from tqdm import tqdm

from .. import apc as _apc
from ..kv_quant import from_legacy as kv_quant_from_legacy
from ..models import cache
from ..prompt_utils import apply_chat_template
from ..sample_utils import (
    apply_top_k,
    make_logits_processors,
    make_sampler,
    top_p_sampling,
)
from ..speculative.utils import (
    SpeculativePrefill,
    make_speculative_prompt_cache,
    run_speculative_rounds,
    run_speculative_server_rounds,
    speculative_hidden_state,
    speculative_prefill_kwargs,
)
from ..turboquant import BatchTurboQuantKVCache, turboquant_enabled
from ..utils import group_images_by_shape, prepare_inputs, should_add_special_tokens
from .common import (
    DEFAULT_COMPLETION_BATCH_SIZE,
    DEFAULT_KV_GROUP_SIZE,
    DEFAULT_KV_QUANT_SCHEME,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MIN_P,
    DEFAULT_PREFILL_BATCH_SIZE,
    DEFAULT_PREFILL_STEP_SIZE,
    DEFAULT_QUANTIZED_KV_START,
    DEFAULT_REPETITION_CONTEXT_SIZE,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    _chunked_prefill_enabled,
    _default_prefill_step_size_for_offload,
    generation_stream,
    maybe_quantize_kv_cache,
    wired_limit,
)
from .types import GenerateKwargs, ProcessorLike, Unpack

# gmlx: a join and a finish evaluate each layer's cache as it changes.
from gmlx.cache.kv_append import eval_cache as _eval_cache
# gmlx: the batch constructor builds one row of these layers as they are.
from gmlx.cache.refusals import keeps_own_rows as _keeps_own_rows
# gmlx: raw f32 logprobs and a bounded top-k for the batch engine.
from gmlx.gen.logprobs import raw_logprobs, top_logprobs
from gmlx.serve.tick_guard import is_allocator_refusal as _is_allocator_refusal
from gmlx.serve.tick_guard import (
    is_command_buffer_failure as _is_command_buffer_failure,
)
from gmlx.serve.tick_guard import mark_broken as _mark_broken
from gmlx.serve.tick_guard import mark_prefill_broken as _mark_prefill_broken
from gmlx.serve.tick_guard import salvage as _salvage
from gmlx.serve import speech_rows as _speech_rows
# gmlx: short-lived rows on the checkpoint tier skip the prompt cache and
# prefill in groups.
from gmlx.serve import short_rows as _short_rows
# gmlx: GMLX_SPEC_KEEP_BUFFERS reads as gmlx.spec.speculative reads it.
from gmlx.envflags import env_bool as _env_bool
from gmlx.loaded_modules import loaded as _loaded_module
# gmlx: a streamed lookup table's rows for the chunk are read into the page
# cache beside its forward.
from gmlx.stream.table_readahead import plan_rows_ahead as _plan_rows_ahead
from gmlx.stream.table_readahead import read_ahead as _table_read_ahead
from gmlx.stream.table_hold import pass_submitted as _pass_submitted

logger = logging.getLogger("gmlx._vendor.mlx_vlm.generate")

DEFAULT_TOP_N_SIGMA = 0.0
DEFAULT_CACHE_EVAL_INTERVAL = 50


def _get_batch_cache_eval_interval() -> int:
    raw = os.environ.get("MLX_VLM_BATCH_CACHE_EVAL_INTERVAL")
    if raw is None:
        return DEFAULT_CACHE_EVAL_INTERVAL
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("Ignoring invalid MLX_VLM_BATCH_CACHE_EVAL_INTERVAL=%r", raw)
        return DEFAULT_CACHE_EVAL_INTERVAL


def _position_seed(seed: int, row_id: int, position: int) -> int:
    x = (int(seed) ^ 0x9E3779B9) & 0xFFFFFFFF
    x = (x + (int(row_id) + 1) * 0x85EBCA6B) & 0xFFFFFFFF
    x = (x ^ ((int(position) + 1) * 0xC2B2AE35)) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    return int(x & 0xFFFFFFFF)


def _position_keys(seed: int, row_ids: List[int], positions: List[int]) -> mx.array:
    return mx.stack(
        [
            mx.random.key(_position_seed(seed, row, pos))
            for row, pos in zip(row_ids, positions)
        ]
    )


class _PositionedTargetSampler:
    """Sampler with stateless target draws keyed by generated-token position."""

    def __init__(
        self,
        *,
        temperature: float,
        top_p: float,
        top_k: int = 0,
        seed: int,
    ):
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.seed = int(seed)

    def _apply_top_k(self, logprobs: mx.array) -> mx.array:
        return apply_top_k(logprobs, self.top_k) if self.top_k > 0 else logprobs

    def __call__(self, logprobs: mx.array) -> mx.array:
        logprobs = self._apply_top_k(logprobs)
        if self.top_p > 0 and self.top_p < 1.0:
            return top_p_sampling(logprobs, self.top_p, self.temperature)
        return mx.random.categorical(logprobs * (1 / self.temperature))

    def sample_target(
        self,
        logprobs: mx.array,
        *,
        row_ids: List[int],
        positions: List[int],
    ) -> mx.array:
        if logprobs.shape[0] != len(row_ids) or len(row_ids) != len(positions):
            raise ValueError("row_ids and positions must match logprobs batch size.")
        logprobs = self._apply_top_k(logprobs)
        keys = _position_keys(self.seed, row_ids, positions)
        if self.top_p > 0 and self.top_p < 1.0:
            return mx.vmap(self._sample_top_p_one, in_axes=(0, 0))(logprobs, keys)
        return mx.vmap(self._sample_one, in_axes=(0, 0))(logprobs, keys)

    def sample_proposal(
        self,
        logprobs: mx.array,
        *,
        row_ids: List[int],
        positions: List[int],
    ) -> mx.array:
        keys = _position_keys(self.seed ^ 0x0DFA5202, row_ids, positions)
        return mx.vmap(self._sample_one, in_axes=(0, 0))(logprobs, keys)

    def _sample_one(self, logprobs: mx.array, key: mx.array) -> mx.array:
        return mx.random.categorical(logprobs * (1 / self.temperature), key=key)

    def _sample_top_p_one(self, logprobs: mx.array, key: mx.array) -> mx.array:
        if logprobs.dtype == mx.bfloat16:
            logprobs = logprobs.astype(mx.float32)
        probs = mx.softmax(logprobs / self.temperature, axis=-1)
        sorted_indices = mx.argsort(probs, axis=-1)
        sorted_probs = mx.take_along_axis(probs, sorted_indices, axis=-1)
        cumulative_probs = mx.cumsum(sorted_probs, axis=-1)
        top_probs = mx.where(
            cumulative_probs > 1 - self.top_p,
            sorted_probs,
            mx.zeros_like(sorted_probs),
        )
        sampled_pos = mx.random.categorical(mx.log(top_probs), key=key)
        return mx.take_along_axis(sorted_indices, sampled_pos[..., None], axis=-1)[0]


def _generate_module_override(name: str, fallback):
    generate_module = sys.modules.get("gmlx._vendor.mlx_vlm.generate")
    return getattr(generate_module, name, fallback) if generate_module else fallback


def normalize_resize_shape(values):
    if values is None:
        return None
    if not (
        not isinstance(values, (str, bytes))
        and len(values) in (1, 2)
        and all(type(value) is int for value in values)
    ):
        raise ValueError("resize_shape must contain 1 or 2 integers")
    return (values[0], values[0]) if len(values) == 1 else tuple(values)


def _request_step(model, prompt_cache, input_ids, inputs_embeds,
                  max_tokens, step: int) -> int:
    """gmlx: ``step`` cut to the request step of this prompt, its embedded
    rows and its output budget (``prefill_decay.run_request_step``). Rows
    a model builds a chunk at a time hold nothing between chunks."""
    from gmlx.gen import prefill_decay as pd

    if not pd.row_bytes(model):
        return step
    rows = int(inputs_embeds.shape[1])
    held_rows = rows if isinstance(inputs_embeds, mx.array) else 0
    return pd.run_request_step(
        model, prompt_cache, rows, max_tokens, step,
        audio_tokens=pd.audio_tokens_in(model, input_ids),
        embedded_rows=held_rows)


def generate_step(
    input_ids: mx.array,
    model: nn.Module,
    pixel_values,
    mask,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    repetition_penalty: Optional[float] = None,
    repetition_context_size: Optional[int] = DEFAULT_REPETITION_CONTEXT_SIZE,
    presence_penalty: Optional[float] = None,
    presence_context_size: Optional[int] = None,  # gmlx: whole output
    frequency_penalty: Optional[float] = None,
    frequency_context_size: Optional[int] = None,  # gmlx: whole output
    top_p: float = DEFAULT_TOP_P,
    min_p: float = DEFAULT_MIN_P,
    top_k: int = DEFAULT_TOP_K,
    top_n_sigma: float = DEFAULT_TOP_N_SIGMA,
    p_less: bool = False,
    typical_p: float = 1.0,
    logit_bias: Optional[Dict[int, float]] = None,
    prompt_cache: Optional[List[Any]] = None,
    max_kv_size: Optional[int] = None,
    kv_bits: Optional[float] = None,
    kv_key_bits: Optional[float] = None,
    kv_value_bits: Optional[float] = None,
    kv_key_scheme: Optional[str] = None,
    kv_value_scheme: Optional[str] = None,
    kv_group_size: int = DEFAULT_KV_GROUP_SIZE,
    kv_quant_scheme: str = DEFAULT_KV_QUANT_SCHEME,
    quantized_kv_start: int = DEFAULT_QUANTIZED_KV_START,
    sampler: Optional[Callable[[mx.array], mx.array]] = None,
    logits_processors: Optional[List[Callable[[mx.array, mx.array], mx.array]]] = None,
    prefill_step_size: Optional[int] = DEFAULT_PREFILL_STEP_SIZE,
    draft_model: Optional[nn.Module] = None,
    draft_kind: str = "dflash",
    draft_block_size: Optional[int] = None,
    prompt_cache_checkpoint: Optional[Callable[[int, List[Any]], None]] = None,
    prompt_cache_checkpoint_len: Optional[int] = None,
    prompt_cache_checkpoint_lengths: Optional[List[int]] = None,
    seed: Optional[int] = None,
    verbose: bool = False,
    **kwargs,
) -> Generator[Tuple[mx.array, mx.array], None, None]:
    # gmlx: the docstring gives the generated-token rule of the context sizes.
    """
    A generator producing token ids based on the given prompt from the model.

    Args:
        input_ids (mx.array): The input prompt token ids.
        model (nn.Module): The model to use for generation.
        pixel_values: The pixel values for vision models (optional).
        mask: The attention mask (optional).
        max_tokens (int): Maximum number of tokens to generate.
        temperature (float): The temperature for sampling, if 0 the argmax is used.
        repetition_penalty (float, optional): The penalty factor for repeating
          tokens.
        repetition_context_size (int, optional): The number of tokens to
          consider for repetition penalty.
        presence_penalty (float, optional): Additive penalty for tokens that
          already appeared in recent generated context.
        presence_context_size (int, optional): The number of last generated
          tokens to consider for presence penalty, or None for all of them.
        frequency_penalty (float, optional): Additive penalty scaled by token
          frequency in recent generated context.
        frequency_context_size (int, optional): The number of last generated
          tokens to consider for frequency penalty, or None for all of them.
        top_p (float, optional): Nucleus sampling, higher means model considers
          more less likely words.
        min_p (float, optional): Minimum probability threshold relative to the
          highest-probability token.
        top_k (int, optional): Restrict sampling to the top-k tokens.
        logit_bias (dictionary, optional): Additive logit bias.
        prompt_cache (list, optional): Pre-existing KV cache for the prompt.
        max_kv_size (int, optional): Maximum KV cache size.
        kv_bits (float, optional): Number of bits for KV cache quantization.
        kv_group_size (int): Group size for uniform KV cache quantization.
        kv_quant_scheme (str): KV cache quantization backend.
        quantized_kv_start (int): Start index for quantized KV cache.
        sampler (Callable[mx.array, mx.array], optional): A sampler for sampling a
          token from a vector of log probabilities.
        logits_processors (List[Callable[[mx.array, mx.array], mx.array]], optional):
          A list of functions that take tokens and logits and return the processed
          logits.
        prefill_step_size (int): Number of tokens to process per prefill step.
          Chunked prefill processes prompts in smaller chunks to reduce peak
          memory usage.
        draft_model (nn.Module, optional): A drafter for speculative decoding.
          When set, the decode loop is replaced by the drafter's speculative
          loop (e.g. DFlash block-diffusion). VLM prefill with image/audio
          is supported via the same ``get_input_embeddings`` path the normal
          decoder uses; decode itself is text-only. ``temperature`` and
          ``sampler`` are respected; ``logprobs`` is always ``None`` on the
          speculative path.
        draft_block_size (int, optional): Override the drafter's configured
          block size.

    Yields:
        Generator[Tuple[mx.array, mx.array], None, None]: A generator producing
          one token and a vector of log probabilities.
    """

    quantize_cache_fn = functools.partial(
        _generate_module_override("maybe_quantize_kv_cache", maybe_quantize_kv_cache),
        quantized_kv_start=quantized_kv_start,
        kv_group_size=kv_group_size,
        kv_bits=kv_bits,
        kv_quant_scheme=kv_quant_scheme,
        kv_key_bits=kv_key_bits,
        kv_value_bits=kv_value_bits,
        kv_key_scheme=kv_key_scheme,
        kv_value_scheme=kv_value_scheme,
    )

    sampler_is_greedy = sampler is None and temperature == 0
    if sampler is None:
        if (
            seed is not None
            and temperature > 0
            and min_p == DEFAULT_MIN_P
            and top_n_sigma == DEFAULT_TOP_N_SIGMA
            and not p_less
            and typical_p == 1.0
        ):
            sampler = _PositionedTargetSampler(
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
            )
        else:
            sampler = _generate_module_override("make_sampler", make_sampler)(
                temp=temperature,
                top_p=top_p,
                min_p=min_p,
                top_k=top_k,
                top_n_sigma=top_n_sigma,
                p_less=p_less,
                typical_p=typical_p,
            )

    processors = _generate_module_override(
        "make_logits_processors", make_logits_processors
    )(
        logit_bias,
        repetition_penalty,
        repetition_context_size,
        presence_penalty,
        presence_context_size,
        frequency_penalty,
        frequency_context_size,
    )
    if logits_processors is not None:
        processors.extend(logits_processors)

    y = input_ids
    tokens = mx.array([], dtype=input_ids.dtype)
    target_sample_position = 0

    thinking_budget_criteria = kwargs.pop("thinking_budget_criteria", None)

    # Create the KV cache for generation
    if prompt_cache is None:
        prompt_cache = cache.make_prompt_cache(
            model.language_model,
            max_kv_size=max_kv_size,
        )

    # Speculative decoding setup
    last_outputs = None
    speculative_prefill = SpeculativePrefill(draft_kind, draft_model)
    speculative_prefill_capture_kwargs = {}
    if draft_model is not None:
        from ..speculative.drafters import validate_drafter_compatibility

        validate_drafter_compatibility(model, draft_model, draft_kind)
        speculative_prefill_capture_kwargs = speculative_prefill_kwargs(
            draft_kind, draft_model
        )
        # Reset stale mRoPE state from any previous generation.
        lm = model.language_model if hasattr(model, "language_model") else model
        if hasattr(lm, "_position_ids"):
            lm._position_ids = None
        if hasattr(lm, "_rope_deltas"):
            lm._rope_deltas = None

    def _step(y, inputs_embeds=None):
        nonlocal tokens, kwargs, last_outputs, target_sample_position

        step_kwargs = {
            **kwargs,
            **speculative_prefill_capture_kwargs,
            "logits_to_keep": 1,
        }

        with mx.stream(generation_stream):
            if "decoder_input_ids" in step_kwargs:
                outputs = model.language_model(
                    cache=prompt_cache,
                    **step_kwargs,
                )
            else:
                outputs = model.language_model(
                    y,
                    inputs_embeds=inputs_embeds,
                    cache=prompt_cache,
                    **step_kwargs,
                )

            last_outputs = outputs
            logits = outputs.logits[:, -1, :]

            if len(processors) > 0 and len(y) > 0:
                tokens = mx.concat([tokens, y.flatten()])

                for processor in processors:
                    logits = processor(tokens, logits)

            quantize_cache_fn(prompt_cache)

            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            y = _sample_with_positions(
                sampler,
                logprobs,
                row_ids=[0] * logprobs.shape[0],
                positions=list(
                    range(
                        target_sample_position,
                        target_sample_position + logprobs.shape[0],
                    )
                ),
            )
            target_sample_position += logprobs.shape[0]

            if outputs.cross_attention_states is not None:
                kwargs = {"cross_attention_states": outputs.cross_attention_states}
            elif outputs.encoder_outputs is not None:
                kwargs = {"encoder_outputs": outputs.encoder_outputs}
            else:
                kwargs = {}

            return y, logprobs.squeeze(0) if logprobs.shape[0] == 1 else logprobs

    with mx.stream(generation_stream):
        # APC may supply position metadata computed from the complete prompt
        # before trimming to an uncached suffix. Embedding helpers see only the
        # suffix and may return local positions, so explicit caller metadata
        # must take precedence over their derived values.
        explicit_prompt_metadata = {
            key: kwargs[key]
            for key in ("position_ids", "rope_deltas")
            if kwargs.get(key) is not None
        }
        # Get input embeddings (handles both multimodal and text-only)
        # gmlx: a model that builds its prompt rows per chunk returns them
        # lazily; the loop below slices them as it slices an array.
        lazy_rows = (
            {"prompt_rows": True}
            if getattr(model, "builds_prompt_rows", False)
            else {}
        )
        embedding_output = model.get_input_embeddings(
            input_ids, pixel_values, mask=mask, **kwargs, **lazy_rows
        )

        inputs_embeds = embedding_output.inputs_embeds

        kwargs.update(
            {
                k: v
                for k, v in embedding_output.to_dict().items()
                if k != "inputs_embeds" and v is not None
            }
        )
        kwargs.update(explicit_prompt_metadata)
        policy_kwargs = kwargs
        if speculative_prefill_capture_kwargs:
            policy_kwargs = {**kwargs, **speculative_prefill_capture_kwargs}
        prefill_step_size = _default_prefill_step_size_for_offload(
            model, prefill_step_size, draft_model, DEFAULT_PREFILL_STEP_SIZE
        )
        if prefill_step_size is not None and not _chunked_prefill_enabled(
            model,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            prompt_cache=prompt_cache,
            draft_model=draft_model,
            draft_kind=draft_kind,
            prefill_kwargs=policy_kwargs,
        ):
            prefill_step_size = None
        # gmlx: the request step, for an arch that prices its chunk rows.
        if prefill_step_size is not None:
            prefill_step_size = _request_step(
                model, prompt_cache, input_ids, inputs_embeds,
                max_tokens, prefill_step_size)
        checkpoint_lengths = set(prompt_cache_checkpoint_lengths or [])
        if prompt_cache_checkpoint_len is not None:
            checkpoint_lengths.add(int(prompt_cache_checkpoint_len))
        checkpoint_lengths = sorted(
            int(n)
            for n in checkpoint_lengths
            if prompt_cache_checkpoint is not None and 0 < n < inputs_embeds.shape[1]
        )
        # Chunk whenever there is more than one prompt token left to process.
        # The chunk loop discards its output, so the [B, N, vocab] logits are
        # never evaluated; the unchunked path feeds the whole prompt to _step,
        # which reads logits[:, -1, :] and so materializes every row. Gating on
        # prefill_step_size made short prompts peak higher than long ones.
        should_chunk = (
            prefill_step_size is not None and inputs_embeds.shape[1] > 1
        ) or bool(checkpoint_lengths)
        if prefill_step_size is not None and should_chunk:
            # Chunked prefill with embeddings
            total_tokens = inputs_embeds.shape[1]
            processed_tokens = 0
            with tqdm(
                total=total_tokens, desc="Prefill", unit="tok", disable=not verbose
            ) as pbar:
                while inputs_embeds.shape[1] > 1:
                    n_to_process = min(prefill_step_size, inputs_embeds.shape[1] - 1)
                    if (
                        checkpoint_lengths
                        and processed_tokens + n_to_process > checkpoint_lengths[0]
                    ):
                        n_to_process = checkpoint_lengths[0] - processed_tokens
                    chunk_kwargs = {
                        **kwargs,
                        **speculative_prefill.kwargs,
                        "logits_to_keep": 1,
                    }
                    # gmlx: a table read from its file starts the next
                    # chunk's rows behind this chunk's.
                    _plan_rows_ahead(
                        model, input_ids, n_to_process, prefill_step_size)
                    chunk_output = model.language_model(
                        inputs=input_ids[:, :n_to_process],
                        inputs_embeds=inputs_embeds[:, :n_to_process],
                        cache=prompt_cache,
                        n_to_process=n_to_process,
                        **chunk_kwargs,
                    )
                    speculative_prefill.append(chunk_output)
                    del chunk_output
                    quantize_cache_fn(prompt_cache)
                    # gmlx: use lazy_arrays() when present so paged caches
                    # do not materialize dense copies per prefill chunk.
                    mx.eval([
                        c.lazy_arrays()
                        if callable(getattr(c, "lazy_arrays", None))
                        else c.state
                        for c in prompt_cache
                    ])
                    # gmlx: the chunk's reads of a held table have run, so
                    # the checkpoint store's room making may drop it.
                    _pass_submitted()
                    processed_tokens += n_to_process
                    if checkpoint_lengths and processed_tokens == checkpoint_lengths[0]:
                        prompt_cache_checkpoint(processed_tokens, prompt_cache)
                        checkpoint_lengths.pop(0)
                    inputs_embeds = inputs_embeds[:, n_to_process:]
                    input_ids = input_ids[:, n_to_process:]
                    mx.clear_cache()
                    pbar.update(n_to_process)

            input_ids = input_ids[:, -1:]

        if lazy_rows:
            inputs_embeds = inputs_embeds[:, : inputs_embeds.shape[1]]
        y, logprobs = _step(input_ids, inputs_embeds=inputs_embeds)

    mx.async_eval(y, logprobs)

    # Speculative decoding
    if draft_model is not None:
        last_outputs = speculative_prefill.finish(last_outputs)
        yield from run_speculative_rounds(
            model,
            draft_model,
            prompt_cache,
            input_ids,
            y,
            logprobs,
            last_outputs,
            draft_kind=draft_kind,
            max_tokens=max_tokens,
            sampler=sampler,
            draft_block_size=draft_block_size,
            sampler_is_greedy=sampler_is_greedy,
        )
        return

    # gmlx: a prompt that already spent the thinking budget starts the
    # forced close on the first token. logprobs keeps the model's values.
    first_forced = getattr(thinking_budget_criteria, "first_forced_token_id", None)
    forced_id = first_forced() if first_forced is not None else None
    if forced_id is not None:
        y = mx.array([forced_id], dtype=y.dtype)

    n = 0
    while True:
        if n != max_tokens:
            next_y, next_logprobs = _step(y[None])
            mx.async_eval(next_y, next_logprobs)
        if n == 0:
            mx.eval(y)
        if n == max_tokens:
            break

        if (n + 1) % DEFAULT_CACHE_EVAL_INTERVAL == 0:
            # gmlx: use lazy_arrays() when present so paged caches do not
            # materialize dense copies on periodic decode eval.
            mx.eval([
                c.lazy_arrays()
                if callable(getattr(c, "lazy_arrays", None))
                else c.state
                for c in prompt_cache
            ])

        yield y.item(), logprobs
        if n % 256 == 0:
            mx.clear_cache()

        if thinking_budget_criteria is not None:
            forced_token_id = thinking_budget_criteria.pop_forced_token_id()
            if forced_token_id is not None:
                next_y = mx.array([forced_token_id], dtype=next_y.dtype)
        y, logprobs = next_y, next_logprobs
        n += 1


@dataclass
class BatchGenerationResult:
    """
    Result of batch generation with optional image size tracking.

    Attributes:
        texts: Generated text for each sample
        tokens: Last generated token for each sample
        logprobs: Log probabilities for each sample
        prompt_tokens: Number of prompt tokens per sample
        generation_tokens: Number of generated tokens per sample
        total_tokens: Total tokens (prompt + generation) per sample
        prompt_tps: Prompt tokens per second per sample
        generation_tps: Generation tokens per second per sample
        peak_memory: Peak memory usage in GB
        image_sizes: Original (height, width) for each image (for tracking)
    """

    texts: List[str]
    tokens: List[Optional[int]]
    logprobs: List[Optional[List[float]]]
    prompt_tokens: List[int]
    generation_tokens: List[int]
    total_tokens: List[int]
    prompt_tps: List[float]
    generation_tps: List[float]
    peak_memory: float = 0.0
    image_sizes: Optional[List[Tuple[int, int]]] = None


def _left_pad_prompts(prompts, max_length=None):
    if max_length is None:
        max_length = max(len(p) for p in prompts)

    return mx.array([[0] * (max_length - len(p)) + p for p in prompts])


def _right_pad_prompts(prompts, max_length=None):
    if max_length is None:
        max_length = max(len(p) for p in prompts)

    return mx.array([list(p) + [0] * (max_length - len(p)) for p in prompts])


_SEQUENCE_ALIGNED_PROMPT_KWARGS = {
    "attention_mask",
    "decoder_inputs_embeds",
    "deepstack_visual_embeds",
    "visual_pos_masks",
    "per_layer_inputs",
    "full_text_row_masked_out_mask",
    "position_ids",
    "pos_hw",
    "mm_token_type_ids",
    "token_type_ids",
}

APC_PRIVATE_PROMPT_KEYS = (
    "_apc_tenant",
    "_apc_image_hash",
    "_apc_semantic_hash",
)


def _is_mrope_position_ids_prompt_kwarg(key: str, v: mx.array) -> bool:
    return key == "position_ids" and v.ndim == 3 and v.shape[0] == 3


def _prompt_kwarg_batch_size(key: str, v: mx.array) -> int:
    if _is_mrope_position_ids_prompt_kwarg(key, v):
        return v.shape[1]
    return v.shape[0] if v.ndim > 0 else 0


def _prompt_kwarg_row(key: str, v: mx.array, row_idx: int, batch_size: int) -> mx.array:
    if _is_mrope_position_ids_prompt_kwarg(key, v):
        if v.shape[1] == batch_size:
            return v[:, row_idx : row_idx + 1, :]
        return v[:, :1, :]
    if v.shape[0] == batch_size:
        return v[row_idx : row_idx + 1]
    return v[:1]


def _split_prompt_kwargs_per_row(prompt_kwargs: dict, batch_size: int) -> List[dict]:
    """Normalize batched prompt kwargs into one dict per batch row.

    ``model.get_input_embeddings()`` commonly returns batch-sized tensors
    (notably ``inputs_embeds``). ``BatchGenerator.insert()`` stores prompt
    kwargs per sequence, so passing the same batched dict for every row causes
    the prompt builder to concatenate those batched tensors ``batch_size``
    times, effectively squaring the batch dimension.
    """
    if batch_size <= 1:
        return [prompt_kwargs or {}]

    rows = [{} for _ in range(batch_size)]
    for k, v in (prompt_kwargs or {}).items():
        if isinstance(v, mx.array) and _prompt_kwarg_batch_size(k, v) >= 1:
            for i in range(batch_size):
                rows[i][k] = _prompt_kwarg_row(k, v, i, batch_size)
        else:
            for row in rows:
                row[k] = v
    return rows


def _unpad_batch_prompts(
    prompts: Union[mx.array, List[List[int]]],
    attention_mask: Optional[mx.array],
    prompt_kwargs: List[dict],
) -> Tuple[List[List[int]], List[dict]]:
    """Convert a masked dense batch to the generator's ragged row format.

    ``BatchGenerator`` owns prompt padding and derives cache offsets from the
    row lengths it receives. Remove processor padding, together with the
    corresponding columns of every sequence-aligned prompt tensor, before the
    rows are added to its queue.
    """
    if attention_mask is None:
        if isinstance(prompts, mx.array):
            if prompts.ndim != 2:
                raise ValueError("Batched prompts must be a 2D array")
            return prompts.tolist(), prompt_kwargs
        return prompts, prompt_kwargs

    if not isinstance(attention_mask, mx.array) or attention_mask.ndim != 2:
        raise ValueError("attention_mask must be a 2D MLX array")

    if isinstance(prompts, mx.array):
        if prompts.ndim != 2 or attention_mask.shape != prompts.shape:
            raise ValueError("attention_mask must have the same 2D shape as prompts")
        batch_size, sequence_length = prompts.shape
        # Materialize the tokenizer outputs together. Both are converted to
        # Python metadata below, so one explicit boundary avoids row-by-row
        # GPU syncs.
        mx.eval(prompts, attention_mask)
        input_rows = prompts.tolist()
    else:
        batch_size, sequence_length = attention_mask.shape
        if len(prompts) != batch_size or any(
            len(row) != sequence_length for row in prompts
        ):
            raise ValueError("attention_mask must have the same 2D shape as prompts")
        mx.eval(attention_mask)
        input_rows = [list(row) for row in prompts]

    if len(prompt_kwargs) != batch_size:
        raise ValueError("prompt_kwargs must contain one dictionary per prompt")

    mask_rows = attention_mask.tolist()

    unpadded_prompts: List[List[int]] = []
    for row_idx, (ids, row_mask, kwargs) in enumerate(
        zip(input_rows, mask_rows, prompt_kwargs)
    ):
        start = next((i for i, value in enumerate(row_mask) if bool(value)), None)
        if start is None:
            raise ValueError(f"attention_mask row {row_idx} contains no prompt tokens")
        stop = sequence_length - next(
            (i for i, value in enumerate(reversed(row_mask)) if bool(value)), 0
        )
        if any(not bool(value) for value in row_mask[start:stop]):
            raise ValueError("attention_mask must contain one contiguous prompt span")

        unpadded_prompts.append(ids[start:stop])
        if start == 0 and stop == sequence_length:
            continue

        for key, value in list(kwargs.items()):
            if not isinstance(value, mx.array):
                continue
            if key == "inputs_embeds":
                sequence_aligned = value.ndim >= 2 and value.shape[1] == sequence_length
            else:
                sequence_aligned = _is_sequence_aligned_prompt_kwarg(
                    key, value, sequence_length
                )
            if sequence_aligned:
                kwargs[key] = _slice_sequence_aligned_prompt_kwarg(
                    key, value, start=start, stop=stop
                )

    return unpadded_prompts, prompt_kwargs


def _is_sequence_aligned_prompt_kwarg(
    key: str, v: mx.array, sequence_length: int
) -> bool:
    if key not in _SEQUENCE_ALIGNED_PROMPT_KWARGS:
        return False
    if _is_mrope_position_ids_prompt_kwarg(key, v):
        return v.shape[2] == sequence_length
    return v.ndim >= 2 and v.shape[1] == sequence_length


def _pad_sequence_aligned_prompt_kwarg(
    key: str, v: mx.array, target_length: int, *, left: bool
) -> mx.array:
    sequence_axis = 2 if _is_mrope_position_ids_prompt_kwarg(key, v) else 1
    pad = target_length - v.shape[sequence_axis]
    if pad <= 0:
        return v
    pad_shape = tuple(
        pad if axis == sequence_axis else size for axis, size in enumerate(v.shape)
    )
    pad_v = mx.zeros(pad_shape, dtype=v.dtype)
    parts = [pad_v, v] if left else [v, pad_v]
    return mx.concatenate(parts, axis=sequence_axis)


def _slice_sequence_aligned_prompt_kwarg(
    key: str, v: mx.array, start: Optional[int] = None, stop: Optional[int] = None
) -> mx.array:
    sequence_axis = 2 if _is_mrope_position_ids_prompt_kwarg(key, v) else 1
    slices = [slice(None)] * v.ndim
    slices[sequence_axis] = slice(start, stop)
    return v[tuple(slices)]


def _mrope_position_ids_row(v: mx.array) -> mx.array:
    if _is_mrope_position_ids_prompt_kwarg("position_ids", v):
        return v
    if v.ndim == 2:
        return mx.broadcast_to(v[None, :, :], (3, v.shape[0], v.shape[1]))
    return v


def _concat_prompt_kwarg_rows(key: str, rows: List[mx.array]) -> mx.array:
    if key == "position_ids" and any(
        _is_mrope_position_ids_prompt_kwarg(key, row) for row in rows
    ):
        return mx.concatenate([_mrope_position_ids_row(row) for row in rows], axis=1)
    return mx.concatenate(rows, axis=0)


def _built_rows(embeds) -> mx.array:
    """gmlx: ``embeds`` as an array: rows a model builds a chunk at a time
    (``PromptRows``) are built whole."""
    if isinstance(embeds, mx.array):
        return embeds
    return embeds[:, : embeds.shape[1]]


# gmlx: Qwen3-VL hands its deepstack features compact, one [N, D] array per
# layer for the N visual tokens visual_pos_masks marks, a row's tokens in
# column order and the rows in batch order. The decoder adds a row's next
# features at the marked columns of each forward, so the features must hold
# exactly the visual tokens of the columns it runs. A prompt batch sliced the
# mask per chunk and per prefix and left the features whole, and took the
# first row's features for every row: a chunk after an earlier image read
# that image's features, and a second image row read the first row's.
def _compact_deepstack(prompt_kwargs: Optional[dict]):
    """gmlx: ``(features, visual_pos_masks)`` when the kwargs hold compact
    deepstack features, else None."""
    if not prompt_kwargs:
        return None
    feats = prompt_kwargs.get("deepstack_visual_embeds")
    masks = prompt_kwargs.get("visual_pos_masks")
    if (
        not isinstance(feats, (list, tuple))
        or not feats
        or not isinstance(masks, mx.array)
        or masks.ndim != 2
    ):
        return None
    return feats, masks


def _take_compact_deepstack(feats, indices):
    if indices.size == 0:
        return None
    rows = mx.array(indices.astype(np.uint32))
    return [layer[rows] for layer in feats]


def _split_compact_deepstack(feats, masks: mx.array, n: int):
    """gmlx: the compact features of each row's first ``n`` columns and of
    the rest, each None when it holds no visual token."""
    marked = np.array(masks).astype(bool)
    total = marked.sum(axis=1)
    if int(total.sum()) != int(feats[0].shape[0]):
        raise ValueError(
            f"deepstack features hold {feats[0].shape[0]} visual tokens and "
            f"visual_pos_masks marks {int(total.sum())}"
        )
    head = marked[:, :n].sum(axis=1)
    starts = np.cumsum(total) - total
    head_idx = np.concatenate([np.arange(s, s + h) for s, h in zip(starts, head)])
    rest_idx = np.concatenate(
        [np.arange(s + h, s + t) for s, h, t in zip(starts, head, total)]
    )
    return (
        _take_compact_deepstack(feats, head_idx),
        _take_compact_deepstack(feats, rest_idx),
    )


def _set_compact_deepstack(prompt_kwargs: dict, feats) -> None:
    if feats is None:
        prompt_kwargs.pop("deepstack_visual_embeds", None)
    else:
        prompt_kwargs["deepstack_visual_embeds"] = feats


def _compact_deepstack_window(prompt_kwargs: dict, n: int) -> None:
    """gmlx: keep in ``prompt_kwargs`` only the compact features of the
    first ``n`` columns. Call before the mask is sliced."""
    compact = _compact_deepstack(prompt_kwargs)
    if compact is not None:
        _set_compact_deepstack(prompt_kwargs, _split_compact_deepstack(*compact, n)[0])


def _drop_compact_deepstack_columns(prompt_kwargs: dict, n: int) -> None:
    """gmlx: drop from ``prompt_kwargs`` the compact features of the first
    ``n`` columns. Call before the mask is sliced."""
    compact = _compact_deepstack(prompt_kwargs)
    if compact is not None:
        _set_compact_deepstack(prompt_kwargs, _split_compact_deepstack(*compact, n)[1])


def _merge_compact_deepstack(
    prompt_kwargs_list: List[Optional[dict]],
    lengths: List[int],
    width: int,
    *,
    left: bool,
    starts: Optional[List[int]] = None,
) -> Optional[dict]:
    """gmlx: the batch's ``visual_pos_masks`` and compact features when any
    row holds compact features, else None. Row ``i`` starts at column
    ``starts[i]`` of its prompt (a prefix cache holds the rest), and is
    padded to ``width`` on the left or the right. A row with no image has
    no mask; its mask marks nothing."""
    rows = [_compact_deepstack(kw) for kw in prompt_kwargs_list]
    if all(row is None for row in rows):
        return None
    starts = starts or [0] * len(rows)
    masks, parts = [], []
    for row, length, start in zip(rows, lengths, starts):
        if row is None:
            mask = mx.zeros((1, length - start), dtype=mx.bool_)
        else:
            feats, mask = row
            if start:
                feats = _split_compact_deepstack(feats, mask, start)[1]
                mask = mask[:, start:]
            if feats is not None:
                parts.append(feats)
        pad = width - mask.shape[1]
        if pad > 0:
            zeros = mx.zeros((1, pad), dtype=mask.dtype)
            mask = mx.concatenate([zeros, mask] if left else [mask, zeros], axis=1)
        masks.append(mask)
    feats = None
    if parts:
        feats = [
            mx.concatenate([part[layer] for part in parts], axis=0)
            for layer in range(len(parts[0]))
        ]
    return {
        "visual_pos_masks": mx.concatenate(masks, axis=0),
        "deepstack_visual_embeds": feats,
    }


def _apply_compact_deepstack(merged_kwargs: dict, compact: Optional[dict]) -> None:
    if compact is None:
        return
    merged_kwargs["visual_pos_masks"] = compact["visual_pos_masks"]
    _set_compact_deepstack(merged_kwargs, compact["deepstack_visual_embeds"])


def _merge_prefill_prompt_kwargs(
    prompt_kwargs_list: List[Optional[dict]],
    input_ids: List[List[int]],
) -> Tuple[mx.array, dict]:
    """Batch per-row prompt kwargs for a left-padded prefill forward."""
    lengths = [len(ids) for ids in input_ids]
    max_length = max(lengths)

    row_embeds: List[mx.array] = []
    embed_dtype = None
    embed_dim = None
    for kw, length in zip(prompt_kwargs_list, lengths):
        if not kw or kw.get("inputs_embeds") is None:
            raise ValueError("inputs_embeds is required")
        embeds = kw["inputs_embeds"]  # [1, length, D]
        # gmlx: one row's unbuilt rows pass through; a batch builds them.
        if len(prompt_kwargs_list) > 1:
            embeds = _built_rows(embeds)
        embed_dtype = embeds.dtype
        embed_dim = embeds.shape[-1]
        if length < max_length:
            pad = mx.zeros(
                (embeds.shape[0], max_length - length, embed_dim),
                dtype=embed_dtype,
            )
            embeds = mx.concatenate([pad, embeds], axis=1)
        row_embeds.append(embeds)
    inputs_embeds = (
        row_embeds[0] if len(row_embeds) == 1 else mx.concatenate(row_embeds, axis=0)
    )

    merged_kwargs: dict = {}
    per_row_keys: dict = {}
    batch_size = len(prompt_kwargs_list)
    for i, (kw, length) in enumerate(zip(prompt_kwargs_list, lengths)):
        if not kw:
            continue
        for k, v in kw.items():
            if k == "inputs_embeds" or k in APC_PRIVATE_PROMPT_KEYS:
                continue
            if isinstance(v, mx.array) and _prompt_kwarg_batch_size(k, v) >= 1:
                row_v = _prompt_kwarg_row(k, v, i, batch_size)
                if _is_sequence_aligned_prompt_kwarg(k, row_v, length):
                    row_v = _pad_sequence_aligned_prompt_kwarg(
                        k, row_v, max_length, left=True
                    )
                per_row_keys.setdefault(k, []).append(row_v)
            elif k not in merged_kwargs:
                merged_kwargs[k] = v
    for k, vs in per_row_keys.items():
        merged_kwargs[k] = _concat_prompt_kwarg_rows(k, vs)
    # gmlx: every row's deepstack features, in row order.
    _apply_compact_deepstack(
        merged_kwargs,
        _merge_compact_deepstack(prompt_kwargs_list, lengths, max_length, left=True),
    )

    return inputs_embeds, merged_kwargs


def _is_batch_cache_entry(entry) -> bool:
    """Return whether a cache entry already owns a batch dimension."""
    if isinstance(entry, cache.CacheList):
        return all(_is_batch_cache_entry(child) for child in entry.caches)
    return callable(getattr(entry, "filter", None)) and callable(
        getattr(entry, "extend", None)
    )


# gmlx: helper for no-copy batch cache evaluation.
def _collect_no_copy_eval(entry, out: list) -> bool:
    """Collect arrays to batch-evaluate for cache types whose extend/filter do
    not create temporary whole-layer copies (pooled ArraysCache and row-list
    BatchQSAKVCache). Returns True if handled."""
    if getattr(entry, "is_pooled", False):
        out.extend(entry.pool_eval_arrays())
        return True
    if getattr(entry, "holds_row_caches", False):
        # gmlx: through the rows' members too (a Hy4 row is a CacheList).
        from gmlx.cache.kv_append import cache_arrays

        out.extend(cache_arrays(entry))
        return True
    return False


def _extend_cache(cache_a, cache_b):
    """Extend cache_a with cache_b along the batch dimension."""
    if not cache_a:
        return cache_b
    if not cache_b:
        return cache_a
    extended = []
    # gmlx: pooled ArraysCache and row-list BatchQSAKVCache do not allocate
    # temporary whole-layer copies, so evaluate all of them in one batch.
    pooled_eval = []
    # gmlx: track replaced single-row or consumed source caches for release.
    replaced = []
    # gmlx: when dense rows join a live paged stack, ingest only the incoming
    # dense rows into the pool so the live paged batch avoids copying every row
    # to dense (falls back to to_dense_batch on OOM or mismatch).
    ingested_b = None
    from gmlx.cache.paged_kv import (  # gmlx: recursive CacheList and paged batch join
        _entry_has_active_paged,
        _reconcile_paged_extend_pair,
        ingest_dense_stack_for_paged_batch,
    )

    if any(
        _entry_has_active_paged(ca) and not _entry_has_active_paged(cb)
        for ca, cb in zip(cache_a, cache_b)
    ):
        ingested_b = ingest_dense_stack_for_paged_batch(list(cache_a), list(cache_b))
    src_b = ingested_b if ingested_b is not None else cache_b
    # gmlx: snapshot pre-extend cache_a identities so partial-failure unwind
    # never leaves already-batched cache_a half-mutated or skips releasing
    # transferred leases.
    orig_a_ids: set[int] = set()
    cache._collect_cache_ids(cache_a, orig_a_ids)
    orig_a_leaves: set[int] = set()  # gmlx: includes non-releasable leaves
    _leaf_stack = list(cache_a)
    while _leaf_stack:
        _c = _leaf_stack.pop()
        _subs = getattr(_c, "caches", None)
        if isinstance(_subs, (list, tuple)):
            _leaf_stack.extend(_subs)
        else:
            orig_a_leaves.add(id(_c))
    mutated_a: list = []

    def _is_unallocated_arrays_cache(c_obj):
        arrs = getattr(c_obj, "cache", None)
        return (
            isinstance(arrs, list)
            and getattr(c_obj, "_slots", None) is None
            and all(x is None for x in arrs)
            and getattr(c_obj, "_lengths", None) is None
        )

    def _leaf_batch_width(c_obj):
        rows_c = getattr(c_obj, "rows", None)
        if isinstance(rows_c, (list, tuple)):
            return len(rows_c)
        leases_c = getattr(c_obj, "leases", None)
        if isinstance(leases_c, (list, tuple)):
            return len(leases_c)
        ends_c = getattr(c_obj, "ends", None)
        if isinstance(ends_c, (list, tuple)):
            return len(ends_c)
        if _is_unallocated_arrays_cache(c_obj):
            return None
        bs_c = getattr(c_obj, "batch_size", None)
        if isinstance(bs_c, int):
            return bs_c
        return None

    def _record_mutated_targets(c_obj):
        # gmlx: iterative traversal avoids a self-referential closure cycle
        # that keeps mutated_a and extended BatchKVCaches alive until gc.
        stack = [c_obj]
        while stack:
            cur = stack.pop()
            caches_c = getattr(cur, "caches", None)
            if isinstance(caches_c, (list, tuple)):
                stack.extend(reversed(caches_c))
                continue
            if id(cur) not in orig_a_leaves:  # gmlx: record only original cache_a leaves
                continue
            is_unalloc = _is_unallocated_arrays_cache(cur)
            mutated_a.append(
                (
                    cur,
                    _leaf_batch_width(cur),
                    is_unalloc,
                    cur.left_padding if is_unalloc else None,
                )
            )

    def _collect_added_objs(c_obj, prev_b, out):
        rows_m = getattr(c_obj, "rows", None)
        if isinstance(rows_m, (list, tuple)):
            out.extend(rows_m[prev_b:])
        leases_m = getattr(c_obj, "leases", None)
        if isinstance(leases_m, (list, tuple)):
            out.extend(leases_m[prev_b:])

    from gmlx.cache.family_registry import promote_single_to_batch  # gmlx: unified batch promotion

    try:
        for ca, cb, cb_orig in zip(cache_a, src_b, cache_b):
            ca_orig = ca
            cb_in = cb
            if not _is_batch_cache_entry(ca):
                ca = promote_single_to_batch(ca)
            if not _is_batch_cache_entry(cb):
                cb = promote_single_to_batch(cb)
            for entry in (ca, cb):
                if not callable(getattr(entry, "extend", None)):
                    raise ValueError(f"{type(entry)} does not yet support batching")
            # gmlx: reconcile paged/dense and supports_paged_view=False batch
            # pairs recursively across CacheList wrappers before extend().
            ca, cb, _dem = _reconcile_paged_extend_pair(ca, cb)
            for _d in _dem:
                if _d is not ca and _d is not cb:
                    replaced.append(_d)
            extended.append(ca)
            _record_mutated_targets(ca)  # gmlx: covers rebuilt CacheList children
            ca.extend(cb)
            if not _collect_no_copy_eval(ca, pooled_eval):
                # gmlx: one layer's joined copy at a time, not every layer's at the
                # next step.
                _eval_cache(ca)
            if ca_orig is not ca:
                replaced.append(ca_orig)
            if cb_orig is not ca:
                replaced.append(cb_orig)
            if cb_in is not cb_orig and cb_in is not cb and cb_in is not ca:
                replaced.append(cb_in)
            if cb is not cb_orig and cb is not ca:
                replaced.append(cb)
        if pooled_eval:
            # gmlx: route eval inside try/except through eval_guard.
            from gmlx.eval_guard import guard

            guard.eval(pooled_eval, site="extend-cache-pooled", owner="owned")
    except BaseException:
        for ca_m, prev_b, was_unalloc_arr, orig_lp in mutated_a:
            if was_unalloc_arr:
                if (
                    not _is_unallocated_arrays_cache(ca_m)
                    or getattr(ca_m, "_left_padding", None) is not orig_lp
                    or getattr(ca_m, "_left_padding_advance", 0) != 0
                ):
                    ca_m.state = [None] * len(ca_m.cache)
                    ca_m.left_padding = orig_lp
                    ca_m.lengths = None
                continue
            cur_b = _leaf_batch_width(ca_m)
            if prev_b is not None and cur_b is not None and cur_b > prev_b:
                added_objs = []
                _collect_added_objs(ca_m, prev_b, added_objs)
                filt = getattr(ca_m, "filter", None)
                if callable(filt):
                    try:
                        filt(mx.array(list(range(prev_b)), dtype=mx.int32))
                    except Exception:
                        pass
                if added_objs:
                    cache.release_prompt_cache(added_objs, _seen=set(orig_a_ids))
        if extended:
            cache.release_prompt_cache(extended, _seen=set(orig_a_ids))
        if ingested_b is not None:
            cache.release_prompt_cache(ingested_b, _seen=set(orig_a_ids))
        if replaced:  # gmlx: release promoted/demoted intermediates on failure
            cache.release_prompt_cache(replaced, _seen=set(orig_a_ids))  # gmlx:
        raise
    finally:
        mutated_a.clear()
    if replaced:
        cache.release_prompt_cache(replaced, exclude=extended)
    return extended


def _apc_hits_dropped(manager, picks) -> None:
    """Count, and log at INFO, the APC hits of a prompt batch whose caches
    did not merge into batch caches: the rows prefill cold instead."""
    warm = [p for p in picks if p is not None]
    if not warm:
        return
    tokens = sum(int(p.get("prefix_len") or 0) for p in warm)
    stats = getattr(manager, "stats", None)
    if stats is not None:
        with manager.lock:
            stats.hits_dropped = getattr(stats, "hits_dropped", 0) + len(warm)
            stats.hit_tokens_dropped = (
                getattr(stats, "hit_tokens_dropped", 0) + tokens)
    kinds = sorted({type(c).__name__ for p in warm
                    for c in (p.get("warm_cache") or ())})
    logger.info(
        "APC hit dropped: %d warm row(s) of %d, %d tokens: the caches (%s) "
        "do not merge into a batch, so the rows prefill cold",
        len(warm), len(picks), tokens, ", ".join(kinds) or "blocks")


def _make_cache(
    model,
    left_padding,
    kv_bits=None,
    kv_key_bits=None,
    kv_value_bits=None,
    kv_key_scheme=None,
    kv_value_scheme=None,
    kv_group_size=64,
    kv_quant_scheme=DEFAULT_KV_QUANT_SCHEME,
    quantized_kv_start=0,
    prefill_length=0,
    kv_pool=None,
):
    """
    Convert a list of regular caches into their corresponding
    batch-aware caches.

    When *kv_bits* is set, a quantized batch cache is used instead of
    ``BatchKVCache`` so that KV states are quantized on-the-fly during
    generation, reducing memory usage for long sequences.

    *kv_quant_scheme* selects the quantization backend:
    - ``"uniform"`` → ``BatchQuantizedKVCache`` (``mx.quantize``)
    - ``"turboquant"`` or fractional *kv_bits* → ``BatchTurboQuantKVCache``

    Model-specific ``to_batch()`` conversions preserve auxiliary cache state.
    Quantized continuous batching with these caches raises
    ``NotImplementedError``.
    """
    _batch_policy = kv_quant_from_legacy(
        kv_bits,
        kv_quant_scheme,
        kv_group_size,
        kv_key_bits,
        kv_value_bits,
        kv_key_scheme,
        kv_value_scheme,
    )
    if _batch_policy is not None and not _batch_policy.is_homogeneous:
        raise NotImplementedError(
            "mixed key/value KV quantization schemes are not supported on the "
            "batch path yet; run with a single --kv-quant-scheme or disable "
            "continuous batching"
        )

    use_turbo = kv_bits is not None and turboquant_enabled(kv_bits, kv_quant_scheme)

    defer_turbo = (
        use_turbo and quantized_kv_start > 0 and prefill_length < quantized_kv_start
    )

    def _make_quant_cache(lp):
        if use_turbo:
            if defer_turbo:
                return cache.BatchKVCache(lp)
            return BatchTurboQuantKVCache(
                lp, bits=kv_bits, key_bits=kv_key_bits, value_bits=kv_value_bits
            )
        return cache.BatchQuantizedKVCache(
            lp, group_size=kv_group_size, bits=int(kv_bits)
        )

    one_row = len(left_padding) == 1 and not int(left_padding[0])

    def to_batch_cache(c, quantize=True):
        # Caches that ship their own batch-conversion (e.g. MiniMax M3 sparse
        # index-key side cache) know how to build the correct batch cache.
        from gmlx.cache.paged_base import copy_template_flags  # gmlx: preserve layer flags

        def _build():
            if hasattr(c, "to_batch"):
                if kv_bits is not None and quantize:
                    raise NotImplementedError(
                        f"{type(c).__name__} does not support quantized continuous "
                        "batching with model-specific cache state; "
                        "disable KV quantization for continuous batching"
                    )
                return c.to_batch(left_padding)
            if isinstance(c, cache.KVCache):
                if kv_bits is not None and quantize:
                    return _make_quant_cache(left_padding)
                return cache.BatchKVCache(left_padding)
            elif isinstance(c, cache.ChunkedKVCache):
                if kv_bits is not None and quantize:
                    return _make_quant_cache(left_padding)
                return cache.BatchKVCache(left_padding)
            elif isinstance(c, cache.SimpleKVCache):
                if kv_bits is not None and quantize:
                    return _make_quant_cache(left_padding)
                return cache.BatchKVCache(left_padding)
            elif isinstance(c, cache.ArraysCache):
                c.left_padding = mx.array(left_padding)
                return c
            elif isinstance(c, cache.PoolingCache):
                return cache.BatchPoolingCache(c.ratio, left_padding)
            elif isinstance(c, cache.RotatingKVCache):
                if c.keep > 0:
                    raise ValueError("RotatingKVCache with keep tokens is not supported.")
                return cache.BatchRotatingKVCache(c.max_size, left_padding)
            # gmlx: members take the layer's flag, so a list the KV policy holds
            # fp16 (a member opts out) builds no quantized member. One row of a
            # list whose member keeps its own rows stays whole, as the single-row
            # path builds it: a member built alone would split the layer's rows.
            elif isinstance(c, (cache.CacheList, tuple)):
                subs = c.caches if isinstance(c, cache.CacheList) else c
                if one_row and any(_keeps_own_rows(m) for m in subs):
                    return c
                return cache.CacheList(*(to_batch_cache(m, quantize) for m in subs))
            else:
                raise ValueError(f"{type(c)} does not yet support batching")

        out_b = _build()
        if out_b is not c:
            copy_template_flags(out_b, c)
        return out_b

    if hasattr(model, "make_cache"):
        model_cache = model.make_cache()
        # gmlx: a kv_policy_exempt side cache neither quantizes nor counts.
        quantize = cache.kv_policy_flags(model_cache)
        out_caches = [
            to_batch_cache(c, quantize=q)
            for c, q in zip(model_cache, quantize)
        ]
    else:
        if kv_bits is not None:
            n = len(model.layers)
            out_caches = [
                (
                    _make_quant_cache(left_padding)
                    if cache.should_quantize_kv_layer(i, n)
                    else cache.BatchKVCache(left_padding)
                )
                for i in range(n)
            ]
        else:
            out_caches = [cache.BatchKVCache(left_padding) for _ in model.layers]
    # gmlx: wrap empty top-level BatchKVCache / BatchQuantizedKVCache /
    # BatchRotatingKVCache layers into paged batch caches when a PagePool is
    # active (fp16 or uniform affine quant; kvarn wraps in kvarn_serve after
    # kvarn_convert_batch_stack).
    if (
        kv_pool is not None
        and not use_turbo
        and kv_key_bits is None
        and kv_value_bits is None
        and kv_quant_scheme != "kvarn"
    ):
        wrap_batch = getattr(kv_pool, "wrap_batch_prompt_cache", None)
        if callable(wrap_batch):
            try:
                wrapped = wrap_batch(out_caches, left_padding, model=model)
            except TypeError:
                wrapped = wrap_batch(out_caches, left_padding)
            if isinstance(wrapped, list):
                out_caches = wrapped
    return out_caches


@dataclass
class BatchStats:
    """
    An data object to hold generation stats.

    Args:
        prompt_tokens (int): The number of prompt tokens processed.
        prompt_tps (float): The prompt processing tokens-per-second.
        prompt_time (float): The time in seconds spent in prompt processing.
        generation_tokens (int): The number of generated tokens.
        generation_tps (float): The tokens-per-second for generation.
        generation_time (float): The time in seconds spent in generation .
        peak_memory (float): The peak memory used so far in GB.
    """

    prompt_tokens: int = 0
    prompt_tps: float = 0
    prompt_time: float = 0
    generation_tokens: int = 0
    generation_tps: float = 0
    generation_time: float = 0
    peak_memory: float = 0


@dataclass
class BatchResponse:
    """
    An data object to hold a batch generation response.

    Args:
        texts: (List[str]): The generated text for each prompt.
        stats (BatchStats): Statistics about the generation.
        image_sizes: (Optional[List[Tuple[int, int]]]): Original (height, width)
            for each image. Useful for tracking which images produced which responses
            and for debugging padding/batching behavior.
    """

    texts: List[str]
    stats: BatchStats
    image_sizes: Optional[List[Tuple[int, int]]] = None


@dataclass
class PromptProgress:
    """Per-request prompt processing metrics for continuous batching."""

    uid: int
    prompt_tokens: int
    prompt_tps: float = 0.0
    prompt_time: float = 0.0
    cached_tokens: int = 0


def _sample_with_positions(
    sampler: Callable[[mx.array], mx.array],
    logprobs: mx.array,
    *,
    row_ids: Optional[List[int]] = None,
    positions: Optional[List[int]] = None,
    return_logprobs: bool = False,  # gmlx
):
    sample_target = getattr(sampler, "sample_target", None)
    if callable(sample_target) and row_ids is not None and positions is not None:
        if return_logprobs:
            return sample_target(
                logprobs, row_ids=row_ids, positions=positions, return_logprobs=True
            )
        return sample_target(logprobs, row_ids=row_ids, positions=positions)
    if return_logprobs:
        return sampler(logprobs, return_logprobs=True)
    return sampler(logprobs)


# gmlx: per-row sampler and logprob settings (gmlx.serve.row_sampling). A
# batch built without the generator's store (the CLI, tests) reads its own
# sampler and flags as every row's settings.
def _fallback_row(batch):
    from gmlx.serve.row_sampling import GREEDY_KEY, RowSettings

    sampler = getattr(batch, "sampler", None)
    greedy = bool(getattr(batch, "greedy_sampling", False)) or sampler is None
    return RowSettings(
        sampler=None if greedy else sampler,
        logprobs=bool(getattr(batch, "compute_logprobs", False)),
        top_k=int(getattr(batch, "top_logprobs_k", 0) or 0),
        key=GREEDY_KEY if greedy else ("batch",),
    )


def _row_store(batch):
    store = getattr(batch, "_row_settings", None)
    default = getattr(batch, "_default_row", None) or _fallback_row(batch)
    return ({} if store is None else store), default


def _rows_for(batch, uids):
    store, default = _row_store(batch)
    return [store.get(u, default) for u in uids]


def _logprobs_cap(batch) -> int:
    cap = getattr(batch, "logprobs_cap", None)
    if cap is None:
        cap = getattr(batch, "top_logprobs_k", 0)
    return int(cap or 0)


def _row_sampler(batch):
    from gmlx.serve.row_sampling import RowSampler

    store, default = _row_store(batch)
    return RowSampler(store, default)


def _concat_padded(a, b, n_a: int, n_b: int):
    """Concatenate two per-row arrays, standing zero rows in for a side
    that has none. None when neither side has one."""
    if a is None and b is None:
        return None
    ref = a if a is not None else b
    if a is None:
        a = mx.zeros((n_a,) + tuple(ref.shape[1:]), dtype=ref.dtype)
    if b is None:
        b = mx.zeros((n_b,) + tuple(ref.shape[1:]), dtype=ref.dtype)
    return mx.concatenate([a, b])


def _bind_rows(batch, rows):
    """Attach the generator's row store to a batch it built."""
    if rows is not None:
        batch._row_settings, batch._default_row, batch.logprobs_cap = rows
    return batch


class GenerationBatch:
    """
    Batched token generator with double-buffered pipelining.

    Manages the generation phase after prompt processing, with KV caches,
    sampling, and stop detection for multiple sequences. Uses async_eval
    to overlap GPU computation with CPU processing (decode-ahead pattern).
    """

    @dataclass
    class Response:
        uid: int
        token: int
        token_logprob: Optional[float]
        finish_reason: Optional[str]
        top_logprobs: Optional[List[Tuple[int, float]]] = None
        # gmlx: a speaking row's slot (gmlx.serve.speech_rows.Slot).
        speech: Any = None
        # gmlx: exact log-prob under the active sampling distribution.
        sampled_logprob: Optional[float] = None

    def __init__(
        self,
        model: nn.Module,
        uids: List[int],
        inputs: mx.array,
        prompt_cache: List[Any],
        sampler: Callable[[mx.array], mx.array],
        stop_criteria,
        max_tokens: List[int],
        top_logprobs_k: int = 0,
        greedy_sampling: bool = False,
        token_context: Optional[List[List[int]]] = None,
        logits_processors: Optional[
            List[Optional[List[Callable[[mx.array, mx.array], mx.array]]]]
        ] = None,
        thinking_budget_criteria: Optional[List[Any]] = None,
        row_settings: Optional[dict] = None,
        default_row: Any = None,
        logprobs_cap: Optional[int] = None,
    ):
        self.model = model
        self._language_model = getattr(model, "language_model", model)
        self.uids = uids
        self.prompt_cache = prompt_cache
        self.sampler = sampler
        # gmlx: the generator's per-row settings, by reference.
        self._row_settings = row_settings
        self._default_row = default_row
        self.logprobs_cap = logprobs_cap
        self.stop_criteria = stop_criteria
        self.max_tokens = max_tokens
        self._num_tokens = [0] * len(uids)
        self.compute_logprobs = True
        self.top_logprobs_k = top_logprobs_k
        self.greedy_sampling = greedy_sampling
        self.logits_processors = logits_processors or []
        self.thinking_budget_criteria = thinking_budget_criteria or []
        self.token_context = [list(ctx) for ctx in (token_context or [])]
        self._ensure_token_context()

        self._current_tokens = None
        self._current_lps = None
        self._current_sampled_lps = None  # gmlx
        self._next_tokens = inputs
        self._next_lps = None
        self._next_sampled_lps = None  # gmlx
        self._next_top_idx = None
        self._next_top_lp = None
        self._next_raw = None
        # gmlx: state for emitting token 1 at prefill end before step 1 runs.
        self._kq_emit_only = False
        self._kq_pending_inputs = None
        self._kq_forced_next = None

        # Per-sequence MRoPE delta
        self._rope_deltas = None

    def __len__(self):
        return len(self.uids)

    def cache_states(self):
        # gmlx: check is_pooled / lazy_arrays before hasattr(c, "state") so
        # paged caches never trigger @property def state materializations.
        out = []
        for c in self.prompt_cache:
            if getattr(c, "is_pooled", False) and callable(
                getattr(c, "pool_eval_arrays", None)
            ):
                out.append(c.pool_eval_arrays())
            elif callable(getattr(c, "lazy_arrays", None)):
                out.append(c.lazy_arrays())
            elif hasattr(type(c), "state") or "state" in getattr(c, "__dict__", ()):
                out.append(c.state)
        return out

    def _ensure_logits_processor_slots(self, *, force: bool = False):
        if not (force or (self.logits_processors and any(self.logits_processors))):
            return
        if len(self.logits_processors) < len(self.uids):
            missing = len(self.uids) - len(self.logits_processors)
            self.logits_processors.extend([None] * missing)
        elif len(self.logits_processors) > len(self.uids):
            self.logits_processors = self.logits_processors[: len(self.uids)]

    def _ensure_token_context(self, *, force: bool = False):
        if not (force or (self.logits_processors and any(self.logits_processors))):
            if not self.logits_processors:
                self.token_context = []
            return
        if len(self.token_context) < len(self.uids):
            missing = len(self.uids) - len(self.token_context)
            self.token_context.extend([[] for _ in range(missing)])
        elif len(self.token_context) > len(self.uids):
            self.token_context = self.token_context[: len(self.uids)]

    def _fused_greedy_step(self, inputs: mx.array, fwd_kwargs: dict, rows=None):
        # gmlx: only when every row is greedy and none wants logprobs or sampled logprobs.
        rows = _rows_for(self, self.uids) if rows is None else rows
        if any(
            r.sampler is not None or r.logprobs or r.top_k > 0 or r.sampled_logprobs
            for r in rows
        ):
            return None

        fused_greedy_decode = getattr(self._language_model, "fused_greedy_decode", None)
        if not callable(fused_greedy_decode):
            return None

        decode_kwargs = dict(fwd_kwargs)
        if self.logits_processors and any(self.logits_processors):
            supports_processors = getattr(
                self._language_model, "supports_fused_greedy_logits_processors", None
            )
            if not callable(supports_processors) or not supports_processors(
                self.logits_processors
            ):
                return None
            decode_kwargs["logits_processors"] = self.logits_processors
        sampled = fused_greedy_decode(
            inputs[:, None],
            cache=self.prompt_cache,
            **decode_kwargs,
        )
        if sampled is None:
            return None
        if sampled.ndim == 2 and sampled.shape[1] == 1:
            sampled = sampled[:, 0]
        return sampled

    def _run_forward(self, inputs, *, pos_offset: int = 1, forced=None):
        """gmlx: build one decode forward from ``inputs`` and apply any
        deferred forced replacements (from an early token-1 emit)."""
        fwd_kwargs = {}
        if self._rope_deltas is not None:
            fwd_kwargs["rope_deltas"] = self._rope_deltas

        # gmlx: per-row settings; logprobs are f32 of the raw logits.
        rows = _rows_for(self, self.uids)
        wants_lp = any(r.logprobs for r in rows)
        wants_slp = any(r.sampled_logprobs for r in rows)
        k = _logprobs_cap(self) if any(r.top_k > 0 for r in rows) else 0

        # gmlx: from the forward through building the sampled outputs, a
        # failure leaves the KV and grammar holding ``inputs``; mark broken
        # so a retry rebuilds instead of reusing partial state.
        try:
            # gmlx: a speaking row needs the hidden state, which the fused
            # step does not give.
            sampled = (
                None
                if _speech_rows.rows_of(self)
                else self._fused_greedy_step(inputs, fwd_kwargs, rows)
            )
            raw = None
            next_slps = None
            if sampled is None:
                sampled, raw = self._forward_and_sample(
                    inputs,
                    fwd_kwargs,
                    wants_lp,
                    k,
                    pos_offset=pos_offset,
                    wants_slp=wants_slp,
                )
                next_slps = getattr(self, "_kq_sampled_lps", None)
                self._kq_sampled_lps = None
                fused = False
            else:
                fused = True
            # gmlx: lazy penalty states recorded by _forward_and_sample.
            lazy_proc_states = getattr(self, "_kq_lazy_proc_states", ())
            lazy_proc_quiet = getattr(self, "_kq_lazy_proc_quiet", None)
            self._kq_lazy_proc_states = ()
            self._kq_lazy_proc_quiet = None

            if forced and any(t is not None for t in forced):
                force_mask = mx.array(
                    [t is not None for t in forced], dtype=mx.bool_
                )
                replacements = mx.array(
                    [t if t is not None else 0 for t in forced],
                    dtype=sampled.dtype,
                )
                sampled = mx.where(force_mask, replacements, sampled)

            if fused:
                return sampled, None, None, None, None, None, [sampled], None, True

            eval_targets = [sampled]
            if lazy_proc_states:
                # gmlx: keep lazy penalty counts bounded in graph depth.
                eval_targets.extend(lazy_proc_states)
            if wants_lp:
                next_lps = raw[mx.arange(sampled.shape[0]), sampled]
                eval_targets.append(next_lps)
                next_raw = (
                    raw
                    if any(c is not None for c in self.thinking_budget_criteria)
                    else None
                )
            else:
                next_lps = None
                next_raw = None

            if wants_slp and next_slps is not None:
                eval_targets.append(next_slps)

            if k > 0:
                top_idx, top_lp = top_logprobs(raw, k)
                eval_targets.extend([top_idx, top_lp])
            else:
                top_idx = None
                top_lp = None
        except BaseException as e:
            _mark_broken(e, self.uids)
            raise

        return (
            sampled,
            next_lps,
            next_slps,
            top_idx,
            top_lp,
            next_raw,
            eval_targets,
            lazy_proc_quiet,
            False,
        )

    def _prime_pending(self) -> None:
        """gmlx: run the deferred token-1 forward so ``_next_tokens`` holds
        token 2 again before emitting or extending."""
        pending_inputs = self._kq_pending_inputs
        forced = getattr(self, "_kq_forced_next", None)
        self._kq_pending_inputs = None
        self._kq_forced_next = None
        (
            sampled,
            next_lps,
            next_slps,
            top_idx,
            top_lp,
            _next_raw,
            eval_targets,
            lazy_proc_quiet,
            _fused,
        ) = self._run_forward(pending_inputs, pos_offset=0, forced=forced)
        if lazy_proc_quiet is not None:
            # gmlx: token 1 is already materialized; mirror it into
            # token_context before async_eval so a refusal leaves state aligned.
            try:
                self._ensure_token_context()
                for i, token in enumerate(pending_inputs.tolist()):
                    if i not in lazy_proc_quiet:
                        self.token_context[i].append(token)
            except BaseException as e:
                _mark_broken(e, self.uids)
                raise
        self._next_tokens = sampled
        self._next_lps = next_lps
        self._next_sampled_lps = next_slps
        self._next_top_idx = top_idx
        self._next_top_lp = top_lp
        self._next_raw = None
        mx.async_eval(*eval_targets)

    def _step(self):
        """Perform one generation step with double buffering."""
        # gmlx: a step that failed after its sample owes the token it was
        # about to return. Before S1, so the new sample stays next.
        owed = getattr(self, "_kq_owed", None)
        if owed is not None:
            pending = [
                a
                for a in (
                    self._next_tokens,
                    self._next_lps,
                    getattr(self, "_next_sampled_lps", None),
                    self._next_top_idx,
                    self._next_top_lp,
                )
                if a is not None
            ]
            # gmlx: a step that skipped its forward has none.
            if pending:
                mx.async_eval(*pending)
            out = self._emit(*owed)
            self._kq_owed = None
            # gmlx: mirror lazy penalty tokens if the previous _emit failed.
            owed_quiet = getattr(self, "_kq_owed_lazy_quiet", None)
            self._kq_owed_lazy_quiet = None
            if owed_quiet is not None:
                self._ensure_token_context()
                for i, token in enumerate(out[0]):
                    if i not in owed_quiet:
                        self.token_context[i].append(token)
            return out
        # gmlx: if token 1 was emitted at prefill end, run its deferred
        # forward now to produce token 2 before checking _ends_on_this_emit.
        if getattr(self, "_kq_pending_inputs", None) is not None:
            self._prime_pending()
        self._current_tokens = self._next_tokens
        self._current_lps = self._next_lps
        self._current_sampled_lps = getattr(self, "_next_sampled_lps", None)
        inputs = self._current_tokens

        # gmlx: every row ends on this emit, so no row needs a next token.
        if self._ends_on_this_emit():
            prev_top_idx = self._next_top_idx
            prev_top_lp = self._next_top_lp
            self._next_tokens = None
            self._next_lps = None
            self._next_sampled_lps = None
            self._next_top_idx = None
            self._next_top_lp = None
            self._next_raw = None
            self._kq_owed = (
                inputs,
                self._current_lps,
                prev_top_idx,
                prev_top_lp,
                self._current_sampled_lps,
            )
            self._kq_owed_lazy_quiet = None
            # gmlx: run a deferred prompt clear before _emit() syncs so a
            # 2-token reply overlaps the clear with its in-flight final step.
            from gmlx.gen import deferred_clear as _deferred_clear

            _deferred_clear.run()
            out = self._emit(
                inputs,
                self._current_lps,
                prev_top_idx,
                prev_top_lp,
                self._current_sampled_lps,
            )
            self._kq_owed = None
            # gmlx: settle completed bound-decode buffers before final emit.
            _vb_mod = _loaded_module("gmlx.models.qwen4_exp.verify_bound")
            if _vb_mod is not None:
                try:
                    _vb_mod.check()
                except BaseException as e:
                    _mark_broken(e, self.uids)
                    raise
            return out

        # gmlx: send token 1 from the prefill tick without waiting for step 1;
        # the next tick runs _prime_pending() on ``inputs`` to produce token 2.
        if getattr(self, "_kq_emit_only", False):
            prev_top_idx = self._next_top_idx
            prev_top_lp = self._next_top_lp
            self._next_tokens = None
            self._next_lps = None
            self._next_sampled_lps = None
            self._next_top_idx = None
            self._next_top_lp = None
            self._next_raw = None
            self._kq_pending_inputs = inputs
            self._kq_forced_next = None
            self._kq_owed = (
                inputs,
                self._current_lps,
                prev_top_idx,
                prev_top_lp,
                self._current_sampled_lps,
            )
            self._kq_owed_lazy_quiet = None
            out = self._emit(
                inputs,
                self._current_lps,
                prev_top_idx,
                prev_top_lp,
                self._current_sampled_lps,
            )
            self._kq_owed = None
            return out

        prev_top_idx = self._next_top_idx
        prev_top_lp = self._next_top_lp
        (
            sampled,
            next_lps,
            next_slps,
            top_idx,
            top_lp,
            next_raw,
            eval_targets,
            lazy_proc_quiet,
            fused,
        ) = self._run_forward(inputs, pos_offset=1)
        if fused:
            self._next_tokens = sampled
            self._next_lps = None
            self._next_sampled_lps = None
            self._next_top_idx = None
            self._next_top_lp = None
            self._next_raw = None
            self._kq_owed = (inputs, None, None, None, None)
            self._kq_owed_lazy_quiet = None
            mx.async_eval(self._next_tokens)
            # gmlx: free any deferred prompt scratch while the GPU runs this step.
            from gmlx.gen import deferred_clear as _deferred_clear

            _deferred_clear.run()
            out = self._emit(inputs, None, None, None, None)
            self._kq_owed = None
            # gmlx: non-blockingly reap completed bound-decode buffers and surface Metal errors.
            _vb_mod = _loaded_module("gmlx.models.qwen4_exp.verify_bound")
            if _vb_mod is not None:
                try:
                    _vb_mod.poll()
                except BaseException as e:
                    _mark_broken(e, self.uids)
                    raise
            return out

        self._next_tokens = sampled
        self._next_lps = next_lps
        self._next_sampled_lps = next_slps
        self._next_top_idx = top_idx
        self._next_top_lp = top_lp
        self._next_raw = next_raw

        # gmlx: the new sample is in place. A failure from here on owes
        # ``inputs``, which the next call returns without a forward.
        self._kq_owed = (
            inputs,
            self._current_lps,
            prev_top_idx,
            prev_top_lp,
            self._current_sampled_lps,
        )
        self._kq_owed_lazy_quiet = lazy_proc_quiet
        mx.async_eval(*eval_targets)
        # gmlx: free any deferred prompt scratch while the GPU runs this step.
        from gmlx.gen import deferred_clear as _deferred_clear

        _deferred_clear.run()
        out = self._emit(
            inputs,
            self._current_lps,
            prev_top_idx,
            prev_top_lp,
            self._current_sampled_lps,
        )
        self._kq_owed = None
        self._kq_owed_lazy_quiet = None
        # gmlx: non-blockingly reap completed bound-decode buffers and surface Metal errors.
        _vb_mod = _loaded_module("gmlx.models.qwen4_exp.verify_bound")
        if _vb_mod is not None:
            try:
                _vb_mod.poll()
            except BaseException as e:
                _mark_broken(e, self.uids)
                raise
        if lazy_proc_quiet is not None:
            # gmlx: mirror the emitted tokens into token_context after the
            # overlapped GPU sync so later non-lazy rows see exact history.
            self._ensure_token_context()
            for i, token in enumerate(out[0]):
                if i not in lazy_proc_quiet:
                    self.token_context[i].append(token)
        return out

    def _ends_on_this_emit(self) -> bool:
        # gmlx: host counters, so no sync. A speaking row ends on its reply
        # state, not on its count.
        return all(
            n + 1 >= m for n, m in zip(self._num_tokens, self.max_tokens)
        ) and not _speech_rows.rows_of(self)

    def _forward_and_sample(
        self,
        inputs,
        fwd_kwargs,
        wants_lp,
        k,
        pos_offset: int = 1,
        wants_slp: bool = False,  # gmlx
    ):
        # gmlx: a batch that holds a speaking row runs the text model for
        # its hidden state and gives each row its own mask. Any other
        # batch takes the stock forward.
        speaking = _speech_rows.rows_of(self)
        hidden = None
        quiet = ()
        if speaking:
            logits, hidden, quiet = _speech_rows.forward(
                self, inputs, fwd_kwargs, speaking
            )
        else:
            output = self._language_model(
                inputs[:, None], cache=self.prompt_cache, **fwd_kwargs
            )
            logits = output.logits if hasattr(output, "logits") else output
            logits = logits[:, -1, :]
        raw = raw_logprobs(logits) if (wants_lp or k) else None

        lazy_proc_states: list = []
        lazy_proc_quiet = None
        if self.logits_processors and any(self.logits_processors):
            # gmlx: when every active processor supports lazy GPU updates
            # (OutputPenalty with unbounded context), skip the pre-eval
            # inputs.tolist() sync so async_eval keeps CPU/GPU overlap intact.
            all_lazy = all(
                callable(getattr(p, "can_step_array", None)) and p.can_step_array()
                for procs in self.logits_processors
                for p in (procs or ())
            )
            if all_lazy:
                processed_logits = []
                for i in range(logits.shape[0]):
                    sample_logits = logits[i : i + 1]
                    processors = self.logits_processors[i] or []
                    if processors:
                        tok_i = inputs[i : i + 1]
                        for processor in processors:
                            if i in quiet:
                                sample_logits = processor.apply_only(sample_logits)
                            else:
                                sample_logits, st = processor.step_array(
                                    tok_i, sample_logits
                                )
                                lazy_proc_states.append(st)
                    processed_logits.append(sample_logits)
                logits = mx.concatenate(processed_logits, axis=0)
                lazy_proc_quiet = quiet
            else:
                last_tokens = inputs.tolist()
                self._ensure_token_context()
                for i, token in enumerate(last_tokens):
                    # gmlx: a speaking row's processors read its text slots
                    # only, not its marker or its frames.
                    if i not in quiet:
                        self.token_context[i].append(token)

                processed_logits = []
                for i in range(logits.shape[0]):
                    sample_logits = logits[i : i + 1]
                    processors = self.logits_processors[i] or []
                    for processor in processors:
                        if hasattr(processor, "process_last_token"):
                            sample_logits = processor.process_last_token(
                                last_tokens[i], sample_logits
                            )
                        else:
                            sample_logits = processor(
                                mx.array(self.token_context[i]), sample_logits
                            )
                    processed_logits.append(sample_logits)
                logits = mx.concatenate(processed_logits, axis=0)

        row_sampler = _row_sampler(self)
        sampled_lps = None
        with row_sampler.bind(self.uids):
            # gmlx: shift-invariant samplers take raw logits directly and skip
            # the full-vocab logsumexp pass.
            lp_in = (
                logits
                if getattr(row_sampler, "accepts_raw_logits", False)
                else logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            )
            if wants_slp:
                sampled, sampled_lps = row_sampler.sample_target(
                    lp_in,
                    row_ids=[0] * len(self.uids),
                    positions=[n + pos_offset for n in self._num_tokens],
                    return_logprobs=True,
                )
            else:
                sampled = row_sampler.sample_target(
                    lp_in,
                    row_ids=[0] * len(self.uids),
                    positions=[n + pos_offset for n in self._num_tokens],
                )
        if speaking:
            # gmlx: a frame for the rows whose next slot is one.
            sampled = _speech_rows.sample_frames(self, sampled, hidden, speaking)
        # gmlx: expose lazy penalty state and sampled logprobs to _run_forward.
        self._kq_lazy_proc_states = tuple(lazy_proc_states)
        self._kq_lazy_proc_quiet = lazy_proc_quiet
        self._kq_sampled_lps = sampled_lps
        return sampled, raw

    def _emit(
        self, inputs, current_lps, prev_top_idx, prev_top_lp, current_slps=None
    ):
        to_eval = [inputs]
        if current_lps is not None:
            to_eval.append(current_lps)
            if prev_top_idx is not None:
                to_eval.extend([prev_top_idx, prev_top_lp])
        if current_slps is not None:
            to_eval.append(current_slps)
        mx.eval(*to_eval)
        lp_list = current_lps.tolist() if current_lps is not None else None
        top_idx_list = (
            prev_top_idx.tolist()
            if current_lps is not None and prev_top_idx is not None
            else None
        )
        top_lp_list = (
            prev_top_lp.tolist()
            if current_lps is not None and prev_top_lp is not None
            else None
        )
        slp_list = current_slps.tolist() if current_slps is not None else None
        return inputs.tolist(), lp_list, top_idx_list, top_lp_list, slp_list

    def _eval_pending_state(self):
        """Materialize lazy decode outputs before mutating batch-owned state."""
        targets = []
        stack = [
            self._current_tokens,
            self._current_lps,
            getattr(self, "_current_sampled_lps", None),
            self._next_tokens,
            self._next_lps,
            getattr(self, "_next_sampled_lps", None),
            self._next_top_idx,
            self._next_top_lp,
            getattr(self, "_next_raw", None),
            self._rope_deltas,
            getattr(self, "_kq_owed", None),
            getattr(self, "_kq_pending_inputs", None),
        ]
        for c in self.prompt_cache:
            # gmlx: avoid gather copies on pooled ArraysCache and full-base
            # folds on single-row QSAKVCache during extend/filter evals.
            if getattr(c, "is_pooled", False):
                stack.append(c.pool_eval_arrays())
                continue
            lazy_fn = getattr(c, "lazy_arrays", None)
            if callable(lazy_fn):
                stack.append(lazy_fn())
                continue
            try:
                stack.append(c.state)
            except (AttributeError, TypeError):
                pass

        # Recursing through a local closure would retain targets in a cycle.
        while stack:
            value = stack.pop()
            if isinstance(value, mx.array):
                targets.append(value)
            elif isinstance(value, (list, tuple)):
                stack.extend(value)

        if targets:
            mx.eval(*targets)

    def extend(self, other: "GenerationBatch"):
        """Extend this batch with another generation batch."""
        # gmlx: admission runs only after a decode step that returned.
        assert getattr(self, "_kq_owed", None) is None
        # gmlx: release other.prompt_cache if any pre-merge eval or extend fails.
        self_was_empty = len(self.uids) == 0
        try:
            # gmlx: if this batch emitted token 1 without submitting step 1,
            # prime token 2 before concatenating with a newcomer's _next_tokens.
            # Publish lora rows and flip cb_phase to decode, since extend runs
            # outside the _step wrappers (after prefill_arm or direct extend).
            if getattr(self, "_kq_pending_inputs", None) is not None and len(other.uids) > 0:
                _cb = sys.modules.get("gmlx.serve.cb_phase")
                if _cb is not None and callable(getattr(_cb, "flip", None)):
                    _cb.flip("decode", getattr(self, "model", None))
                _lr = sys.modules.get("gmlx.lora_rows")
                if _lr is not None and callable(getattr(_lr, "published", None)):
                    with _lr.published(getattr(self, "uids", [])):
                        self._prime_pending()
                else:
                    self._prime_pending()
            if not self_was_empty and len(other.uids) > 0:
                self._eval_pending_state()
                other._eval_pending_state()

            self_has_processors = self.logits_processors and any(self.logits_processors)
            other_has_processors = other.logits_processors and any(other.logits_processors)
            if self_has_processors or other_has_processors:
                self._ensure_logits_processor_slots(force=bool(other_has_processors))
                other._ensure_logits_processor_slots(force=bool(self_has_processors))
                self._ensure_token_context(force=bool(other_has_processors))
                other._ensure_token_context(force=bool(self_has_processors))
            else:
                self.token_context = []
                other.token_context = []
                self.logits_processors = []
                other.logits_processors = []

            # gmlx: from here a failure leaves the batch half extended.
            self._kq_extending = True
            self.uids.extend(other.uids)
            self.prompt_cache = _extend_cache(self.prompt_cache, other.prompt_cache)
        except BaseException:
            if other.prompt_cache is not self.prompt_cache:
                cache.release_prompt_cache(other.prompt_cache)
            raise
        if not self_was_empty:
            other.prompt_cache = []
        self.max_tokens.extend(other.max_tokens)
        self._num_tokens.extend(other._num_tokens)
        self.token_context.extend(other.token_context)
        self.logits_processors.extend(other.logits_processors)
        self.thinking_budget_criteria.extend(other.thinking_budget_criteria)
        self._ensure_logits_processor_slots()
        self._ensure_token_context()

        # gmlx: a side without logprobs or top-k pads zero rows, so every
        # per-row array stays aligned with uids (rows that did not ask
        # drop the padding in next()).
        n_self = 0 if self._next_tokens is None else int(self._next_tokens.shape[0])
        n_other = (
            0 if other._next_tokens is None else int(other._next_tokens.shape[0])
        )
        if self._current_tokens is None:
            self._current_tokens = other._current_tokens
            self._current_lps = other._current_lps
            self._current_sampled_lps = getattr(other, "_current_sampled_lps", None)
        elif other._current_tokens is not None:
            self._current_lps = _concat_padded(
                self._current_lps,
                other._current_lps,
                int(self._current_tokens.shape[0]),
                int(other._current_tokens.shape[0]),
            )
            self._current_sampled_lps = _concat_padded(
                getattr(self, "_current_sampled_lps", None),
                getattr(other, "_current_sampled_lps", None),
                int(self._current_tokens.shape[0]),
                int(other._current_tokens.shape[0]),
            )
            self._current_tokens = mx.concatenate(
                [self._current_tokens, other._current_tokens]
            )

        if self._next_tokens is None:
            self._next_tokens = other._next_tokens
            self._next_lps = other._next_lps
            self._next_sampled_lps = getattr(other, "_next_sampled_lps", None)
            self._next_top_idx = other._next_top_idx
            self._next_top_lp = other._next_top_lp
        elif other._next_tokens is not None:
            self._next_tokens = mx.concatenate([self._next_tokens, other._next_tokens])
            self._next_lps = _concat_padded(
                self._next_lps, other._next_lps, n_self, n_other
            )
            self._next_sampled_lps = _concat_padded(
                getattr(self, "_next_sampled_lps", None),
                getattr(other, "_next_sampled_lps", None),
                n_self,
                n_other,
            )
            if (
                self._next_top_idx is not None
                and other._next_top_idx is not None
                and self._next_top_idx.shape[-1] != other._next_top_idx.shape[-1]
            ):
                self._next_top_idx = None
                self._next_top_lp = None
            else:
                self._next_top_idx = _concat_padded(
                    self._next_top_idx, other._next_top_idx, n_self, n_other
                )
                self._next_top_lp = _concat_padded(
                    self._next_top_lp, other._next_top_lp, n_self, n_other
                )

        if self_was_empty:
            self._rope_deltas = other._rope_deltas
        elif (self._rope_deltas is None) != (other._rope_deltas is None):
            raise RuntimeError(
                "extend() mixes MRoPE and non-MRoPE batches; both sides must "
                "carry rope_deltas or neither side may."
            )
        elif self._rope_deltas is not None:
            self._rope_deltas = mx.concatenate([self._rope_deltas, other._rope_deltas])
        self._kq_extending = False

    def _kq_eval_filtered(self):
        # gmlx: the layers a failed filter left unevaluated, one at a time.
        if getattr(self, "_kq_filter_lazy", False):
            for c in self.prompt_cache:
                _eval_cache(c)
            self._kq_filter_lazy = False

    def filter(self, keep: List[int]):
        """Filter the batch to keep only the specified indices."""
        # gmlx: a failed eval is the filter's last. The rest runs
        # unevaluated, so the batch is filtered whole when it is raised.
        failed = None
        if len(keep) < len(self.uids):
            try:
                self._kq_eval_filtered()
                self._eval_pending_state()
            except BaseException as e:
                failed = e
        if failed is not None and _is_command_buffer_failure(failed):
            # gmlx: nothing the batch holds is valid; the caller drops it,
            # so the failure goes out before a refusal below can hide it.
            # The local goes, so the raised traceback is no cycle that
            # keeps the batch alive.
            try:
                raise failed
            finally:
                failed = None
        # gmlx: the kept indices are allocated before the batch changes, so
        # a refusal here leaves every row in it.
        keep_arr = mx.array(keep, mx.int32) if keep else None

        self.uids = [self.uids[idx] for idx in keep]
        self.max_tokens = [self.max_tokens[idx] for idx in keep]
        self._num_tokens = [self._num_tokens[idx] for idx in keep]
        if self.token_context:
            self.token_context = [self.token_context[idx] for idx in keep]
        if self.logits_processors:
            self.logits_processors = [self.logits_processors[idx] for idx in keep]
        if self.thinking_budget_criteria:
            self.thinking_budget_criteria = [
                self.thinking_budget_criteria[idx] for idx in keep
            ]

        if not keep:
            self._kq_owed = None
            self._kq_owed_lazy_quiet = None  # gmlx: clear pending lazy mirror
            self._kq_pending_inputs = None  # gmlx: clear deferred token-1 input
            self._kq_forced_next = None
            # gmlx: release any paged leases before clearing prompt_cache.
            cache.release_prompt_cache(self.prompt_cache)
            self.prompt_cache.clear()
            self._current_tokens = None
            self._current_lps = None
            self._current_sampled_lps = None
            self._next_tokens = None
            self._next_lps = None
            self._next_sampled_lps = None
            self._next_top_idx = None
            self._next_top_lp = None
            self._next_raw = None
            self._rope_deltas = None
            self.token_context = []
            self.logits_processors = []
            self.thinking_budget_criteria = []
            self._kq_filter_lazy = False
            # gmlx: settle any deferred prompt clear when the batch drains.
            from gmlx.gen import deferred_clear as _deferred_clear

            _deferred_clear.run()
        else:
            # gmlx: pooled ArraysCache filters slots in-place without copying
            # GDN state, so batch-eval any small metadata arrays once after the
            # loop instead of syncing 30 times per filter.
            pooled_eval = []
            for c in self.prompt_cache:
                try:
                    c.filter(keep_arr)
                except BaseException as e:
                    # gmlx: a layer's own filter stopped, so the layers
                    # disagree and no filter can finish the batch. The
                    # guard drops it whole and rebuilds every row.
                    self._kq_torn = True
                    _mark_broken(e, self.uids)
                    failed = None
                    raise
                if failed is None:
                    if not _collect_no_copy_eval(c, pooled_eval):
                        # gmlx: one layer's kept rows at a time, not every
                        # layer's at the next step.
                        try:
                            _eval_cache(c)
                        except BaseException as e:
                            failed = e
            if failed is None and pooled_eval:
                # gmlx: route guarded eval through eval_guard so any failure drains safely.
                from gmlx.eval_guard import guard as _eval_guard

                try:
                    _eval_guard.eval(
                        *pooled_eval, site="batch-filter-pool", owner="owned"
                    )
                except BaseException as e:
                    failed = e
            if self._next_tokens is not None:
                self._next_tokens = self._next_tokens[keep_arr]
            if self._next_lps is not None:
                self._next_lps = self._next_lps[keep_arr]
            if getattr(self, "_next_sampled_lps", None) is not None:
                self._next_sampled_lps = self._next_sampled_lps[keep_arr]
            if self._next_top_idx is not None:
                self._next_top_idx = self._next_top_idx[keep_arr]
                self._next_top_lp = self._next_top_lp[keep_arr]
            if self._rope_deltas is not None:
                self._rope_deltas = self._rope_deltas[keep_arr]
            owed = getattr(self, "_kq_owed", None)
            if owed is not None:
                self._kq_owed = tuple(
                    a[keep_arr] if a is not None else None for a in owed
                )
            # gmlx: keep pending lazy penalty quiet indices aligned with keep.
            owed_quiet = getattr(self, "_kq_owed_lazy_quiet", None)
            if owed_quiet is not None:
                self._kq_owed_lazy_quiet = {
                    new_i for new_i, old_i in enumerate(keep) if old_i in owed_quiet
                }
            # gmlx: align deferred token-1 inputs and forced ids with keep.
            pending_in = getattr(self, "_kq_pending_inputs", None)
            if pending_in is not None:
                self._kq_pending_inputs = pending_in[keep_arr]
            forced_next = getattr(self, "_kq_forced_next", None)
            if forced_next is not None:
                self._kq_forced_next = [forced_next[i] for i in keep]
            if failed is not None:
                self._kq_filter_lazy = True
        if failed is not None:
            # gmlx: raised from a filtered batch. The next filter or step
            # evaluates the layers left.
            failed._kq_filtered = True
            try:
                raise failed
            finally:
                failed = None

    def next(self) -> List[Response]:
        """Generate the next batch of tokens."""
        # gmlx: rows that finished on a tick whose filter failed. By uid: a
        # remove() since then can have moved them.
        drop = getattr(self, "_kq_pending_drop", None)
        if drop:
            self._kq_pending_drop = None
            keep = [i for i, uid in enumerate(self.uids) if uid not in drop]
            if len(keep) < len(self.uids):
                self.filter(keep)
        self._kq_eval_filtered()
        if not self.uids:
            return []

        # gmlx: the rows' settings as of the tokens this step emits.
        rows = _rows_for(self, self.uids)
        tokens, lp_list, top_idx_list, top_lp_list, slp_list = self._step()
        # gmlx: the step submitted its forward, so the retirement store of
        # a row that leaves the batch may drop a held table.
        _pass_submitted()

        keep = []
        responses = []
        forced_next_tokens = [None] * len(self.uids)
        for i in range(len(self.uids)):
            finish_reason = None
            self._num_tokens[i] += 1
            tok = tokens[i]
            if (
                i < len(self.thinking_budget_criteria)
                and self.thinking_budget_criteria[i] is not None
            ):
                criteria = self.thinking_budget_criteria[i]
                criteria(tok)
                forced_next_tokens[i] = criteria.pop_forced_token_id()

            # gmlx: a speaking row ends when its reply state says so. A
            # token of the stop set can steer a spoken reply.
            speech = _speech_rows.record_of(rows[i])
            if speech is not None and speech.closed:
                speech = None
            slot = None
            if speech is not None:
                finish_reason = _speech_rows.finish_reason(
                    speech, self._num_tokens[i], self.max_tokens[i]
                )
                slot = _speech_rows.emit(speech, finish_reason)
            elif self.stop_criteria(tok):
                finish_reason = "stop"
            elif self._num_tokens[i] >= self.max_tokens[i]:
                finish_reason = "length"

            if finish_reason is None:
                keep.append(i)

            top_lp = None
            if top_idx_list is not None and rows[i].top_k > 0:
                n_top = rows[i].top_k
                top_lp = list(zip(top_idx_list[i][:n_top], top_lp_list[i][:n_top]))

            responses.append(
                self.Response(
                    uid=self.uids[i],
                    token=tok,
                    token_logprob=(
                        lp_list[i]
                        if lp_list is not None and rows[i].logprobs
                        else None
                    ),
                    finish_reason=finish_reason,
                    top_logprobs=top_lp,
                    speech=slot,
                    sampled_logprob=(
                        slp_list[i]
                        if slp_list is not None and rows[i].sampled_logprobs
                        else None
                    ),
                )
            )

        # gmlx: the responses are built. A failure from here on sends them
        # with the error, and the finished rows leave on the next call.
        if len(keep) < len(self.uids):
            kept = set(keep)
            self._kq_pending_drop = {
                uid for i, uid in enumerate(self.uids) if i not in kept
            }
        try:
            self._force_next_tokens(forced_next_tokens)
            if len(keep) < len(self.uids):
                self.filter(keep)
        except BaseException as e:
            _salvage(e, responses)
            raise
        self._kq_pending_drop = None
        return responses

    def _force_next_tokens(self, forced_next_tokens) -> None:
        if self._next_tokens is None:
            # gmlx: when token 1 was emitted before step 1, carry any forced
            # token-2 ids into _prime_pending() on the next tick.
            if (
                getattr(self, "_kq_pending_inputs", None) is not None
                and any(token is not None for token in forced_next_tokens)
            ):
                self._kq_forced_next = list(forced_next_tokens)
            self._next_raw = None
            return
        has_forced_next_tokens = any(token is not None for token in forced_next_tokens)
        if has_forced_next_tokens:
            force_mask = mx.array(
                [token is not None for token in forced_next_tokens], dtype=mx.bool_
            )
            replacements = mx.array(
                [token if token is not None else 0 for token in forced_next_tokens],
                dtype=self._next_tokens.dtype,
            )
            self._next_tokens = mx.where(force_mask, replacements, self._next_tokens)
            # gmlx: a forced token reports its own raw logprob; the top-k
            # already describes the distribution at that position.
            raw = getattr(self, "_next_raw", None)
            if raw is not None and self._next_lps is not None:
                forced_lps = raw[mx.arange(replacements.shape[0]), replacements]
                self._next_lps = mx.where(force_mask, forced_lps, self._next_lps)
        self._next_raw = None

        if has_forced_next_tokens:
            mx.async_eval(self._next_tokens)
            if self._next_lps is not None:
                mx.async_eval(self._next_lps)

    @classmethod
    def empty(
        cls,
        model,
        sampler,
        stop_criteria,
        compute_logprobs=True,
        top_logprobs_k=0,
        greedy_sampling: bool = False,
    ):
        """Create an empty generation batch."""
        batch = cls.__new__(cls)
        batch.model = model
        batch._language_model = getattr(model, "language_model", model)
        batch.uids = []
        batch.prompt_cache = []
        batch.sampler = sampler
        batch.stop_criteria = stop_criteria
        batch.max_tokens = []
        batch._num_tokens = []
        batch.compute_logprobs = compute_logprobs
        batch.top_logprobs_k = top_logprobs_k
        batch.greedy_sampling = greedy_sampling
        batch.token_context = []
        batch.logits_processors = []
        batch.thinking_budget_criteria = []
        batch._current_tokens = None
        batch._current_lps = None
        batch._current_sampled_lps = None  # gmlx
        batch._next_tokens = None
        batch._next_lps = None
        batch._next_sampled_lps = None  # gmlx
        batch._next_top_idx = None
        batch._next_top_lp = None
        batch._next_raw = None
        batch._kq_emit_only = False
        batch._kq_pending_inputs = None
        batch._kq_forced_next = None
        batch._rope_deltas = None
        batch._row_settings = None
        batch._default_row = None
        batch.logprobs_cap = None
        return batch


class SpeculativeGenerationBatch:
    """GenerationBatch-compatible wrapper for server-side speculative decode."""

    is_speculative = True
    Response = GenerationBatch.Response

    def __init__(
        self,
        model: nn.Module,
        draft_model: nn.Module,
        draft_kind: str,
        uids: List[int],
        first_tokens: mx.array,
        prompt_cache: List[Any],
        sampler: Callable[[mx.array], mx.array],
        stop_criteria,
        max_tokens: List[int],
        hidden: mx.array,
        shared_kv_states: Optional[dict],
        prompt_tokens: mx.array,
        *,
        draft_block_size: Optional[int] = None,
        token_dtype: mx.Dtype = mx.int32,
        greedy_sampling: bool = False,
    ):
        self.model = model
        self.draft_model = draft_model
        self.draft_kind = draft_kind
        self.uids = list(uids)
        self._all_uids = list(uids)
        self.first_tokens = first_tokens
        self.prompt_cache = prompt_cache
        self.sampler = sampler
        self.stop_criteria = stop_criteria
        self.max_tokens = list(max_tokens)
        self.hidden = hidden
        self.shared_kv_states = shared_kv_states
        self.prompt_tokens = prompt_tokens
        self.draft_block_size = draft_block_size
        self.token_dtype = token_dtype
        self.greedy_sampling = greedy_sampling
        self._num_tokens = [0] * len(uids)
        self._finished = [False] * len(uids)
        self._sent_first = False
        self._rounds_iter = None
        # gmlx: per-row settings and the first token's logprobs, set by
        # PromptProcessingBatch.generate.
        self._row_settings = None
        self._default_row = None
        self.logprobs_cap = None
        self._first_lps = None
        self._first_top_idx = None
        self._first_top_lp = None

    def __len__(self):
        return sum(not done for done in self._finished)

    # gmlx: a row's logprob fields from a LogprobEntry, per its settings.
    def _logprob_fields(self, uid, entry):
        rs = _rows_for(self, [uid])[0]
        if not rs.logprobs or entry is None:
            return None, None
        lp, ids, vals = entry
        top = None
        if rs.top_k > 0 and ids is not None and vals is not None:
            top = list(zip(ids[: rs.top_k], vals[: rs.top_k]))
        return float(lp), top

    def _first_entries(self) -> list:
        """The first token's LogprobEntry per row, or None per row."""
        n = int(self.first_tokens.shape[0]) if self.first_tokens is not None else 0
        lps = getattr(self, "_first_lps", None)
        if lps is None:
            return [None] * n
        idx = getattr(self, "_first_top_idx", None)
        val = getattr(self, "_first_top_lp", None)
        mx.eval(*[a for a in (lps, idx, val) if a is not None])
        lp_l = lps.tolist()
        idx_l = idx.tolist() if idx is not None else None
        val_l = val.tolist() if val is not None else None
        return [
            (
                lp_l[r],
                idx_l[r] if idx_l is not None else None,
                val_l[r] if val_l is not None else None,
            )
            for r in range(len(lp_l))
        ]

    def _refresh_uids(self):
        self.uids = [
            uid for uid, done in zip(self._all_uids, self._finished) if not done
        ]

    def extend(self, other: "SpeculativeGenerationBatch"):
        if len(self) == 0:
            # gmlx: release any cache held by the finished batch before overwrite.
            if other is not self:
                rel = getattr(self, "_kq_release_heavy_state", None)
                if callable(rel):
                    rel()
                else:
                    cache.release_prompt_cache(getattr(self, "prompt_cache", None))
            self.__dict__.update(other.__dict__)
            return
        raise RuntimeError("Cannot extend an active speculative generation batch.")

    def filter(self, keep: List[int]):
        keep_uids = {self.uids[idx] for idx in keep}
        for i, uid in enumerate(self._all_uids):
            if uid not in keep_uids:
                self._finished[i] = True
        self._refresh_uids()
        # gmlx: when all rows are dropped before rounds start, release caches.
        if (
            not keep
            and getattr(self, "_rounds_iter", None) is None
            and not any(
                getattr(c, "_kq_deferred_retire", False)
                for c in (getattr(self, "prompt_cache", None) or ())
            )
        ):
            cache.release_prompt_cache(getattr(self, "prompt_cache", None))
            self.prompt_cache = []

    def cache_states(self):
        # gmlx: check is_pooled / lazy_arrays before hasattr(c, "state") so
        # paged caches never trigger @property def state materializations.
        out = []
        for c in self.prompt_cache:
            if getattr(c, "is_pooled", False) and callable(
                getattr(c, "pool_eval_arrays", None)
            ):
                out.append(c.pool_eval_arrays())
            elif callable(getattr(c, "lazy_arrays", None)):
                out.append(c.lazy_arrays())
            elif hasattr(type(c), "state") or "state" in getattr(c, "__dict__", ()):
                out.append(c.state)
        return out

    def _finish_reason(self, row: int, token: int) -> Optional[str]:
        if self.stop_criteria(token):
            return "stop"
        if self._num_tokens[row] >= self.max_tokens[row]:
            return "length"
        return None

    def _append_token_responses(
        self,
        responses: List[GenerationBatch.Response],
        tok_list: List[Optional[int]],
        meta: Optional[dict] = None,
    ) -> None:
        # gmlx: the rounds put one LogprobEntry or None per row in
        # meta["logprobs"]; a missing entry is None, never 0.0.
        entries = meta.get("logprobs") if isinstance(meta, dict) else None
        for row, token in enumerate(tok_list):
            if token is None or self._finished[row]:
                continue
            token = int(token)
            self._num_tokens[row] += 1
            finish_reason = self._finish_reason(row, token)
            if finish_reason is not None:
                self._finished[row] = True
            entry = (
                entries[row] if entries is not None and row < len(entries) else None
            )
            lp, top = self._logprob_fields(self._all_uids[row], entry)
            responses.append(
                self.Response(
                    uid=self._all_uids[row],
                    token=token,
                    token_logprob=lp,
                    finish_reason=finish_reason,
                    top_logprobs=top,
                )
            )

    def _start_rounds(self):
        if self._rounds_iter is not None:
            return

        def stop_check(seq_idx, token_id):
            return (
                self._finished[seq_idx]
                or self.stop_criteria(token_id)
                or self._num_tokens[seq_idx] >= self.max_tokens[seq_idx]
            )

        self._rounds_iter = run_speculative_server_rounds(
            self.model,
            self.draft_model,
            self.prompt_cache,
            self.hidden,
            draft_kind=self.draft_kind,
            first_bonus=self.first_tokens,
            max_tokens=max(self.max_tokens) if self.max_tokens else 0,
            sampler=self.sampler,
            draft_block_size=self.draft_block_size,
            token_dtype=self.token_dtype,
            stop_check=stop_check,
            greedy_sampling=self.greedy_sampling,
            shared_kv_states=self.shared_kv_states,
            eos_token_ids=None,
            prompt_tokens=self.prompt_tokens,
            row_ids=[0] * len(self._all_uids),
            # gmlx: the rows' mrope deltas from their own prefill. The owned
            # rounds loop carries them per row and passes them on every
            # target forward, so another request's prefill cannot reach it.
            rope_deltas=getattr(self, "_rope_deltas", None),
            # gmlx: per-row sampler and logprob settings.
            row_settings=_row_store(self)[0],
            default_row=_row_store(self)[1],
            logprobs_cap=_logprobs_cap(self),
            row_uids=list(self._all_uids),
        )

    def next(self) -> List[GenerationBatch.Response]:
        if len(self) == 0:
            return []

        responses: List[GenerationBatch.Response] = []
        if not self._sent_first:
            # gmlx: marked sent once the responses are built, so a failed
            # eval sends the first tokens on the next call.
            mx.eval(self.first_tokens)
            entries = self._first_entries()
            for row, token in enumerate(self.first_tokens.tolist()):
                if self._finished[row]:
                    continue
                token = int(token)
                self._num_tokens[row] += 1
                finish_reason = self._finish_reason(row, token)
                if finish_reason is not None:
                    self._finished[row] = True
                lp, top = self._logprob_fields(self._all_uids[row], entries[row])
                responses.append(
                    self.Response(
                        uid=self._all_uids[row],
                        token=token,
                        token_logprob=lp,
                        finish_reason=finish_reason,
                        top_logprobs=top,
                    )
                )
            self._sent_first = True
            self._first_lps = self._first_top_idx = self._first_top_lp = None
            self._refresh_uids()
            return responses

        self._start_rounds()
        try:
            return self._next_round(responses)
        except BaseException as e:
            # gmlx: the round's tokens so far go out with the error.
            _salvage(e, responses)
            self._refresh_uids()
            raise

    def _advance(self):
        try:
            return next(self._rounds_iter)
        except StopIteration:
            if getattr(self, "_kq_rounds_dead", False):
                logger.error(
                    "rounds generator ended after a failed round; rows %s end "
                    "with length",
                    self.uids,
                )
            raise
        except Exception as e:
            # gmlx: the failed round took the generator with it, and its
            # queued injections, whose rows are in _all_uids. Every
            # unfinished row is rebuilt.
            _mark_broken(
                e,
                [u for u, done in zip(self._all_uids, self._finished) if not done],
            )
            self._kq_rounds_dead = True
            injections = getattr(self.model, "_generator_injections", None)
            if injections:
                for inj in injections:
                    if isinstance(inj, dict):
                        cache.release_prompt_cache(inj.get("prompt_cache"))
                injections.clear()
            raise

    def _next_round(self, responses) -> List[GenerationBatch.Response]:
        try:
            tok_list, round_meta = self._advance()
        except StopIteration:
            for row, done in enumerate(self._finished):
                if not done:
                    self._finished[row] = True
                    responses.append(
                        self.Response(
                            uid=self._all_uids[row],
                            token=None,
                            token_logprob=None,
                            finish_reason="length",
                        )
                    )
            self._refresh_uids()
            return responses

        self._append_token_responses(responses, tok_list, round_meta)
        while isinstance(round_meta, dict) and int(
            round_meta.get("round_pos", 0)
        ) + 1 < int(round_meta.get("round_len", 1)):
            try:
                tok_list, round_meta = self._advance()
            except StopIteration:
                break
            self._append_token_responses(responses, tok_list, round_meta)

        self._refresh_uids()
        return responses


# gmlx: a model whose forward honors logits_to_keep says so with
# supports_logits_to_keep on its language model. Its final prefill forward
# then projects only the kept columns, however many columns it runs.
def _keeps_last_logits(model) -> bool:
    language_model = getattr(model, "language_model", model)
    return bool(getattr(language_model, "supports_logits_to_keep", False))


def _pool_allows_prompt_lens(
    kv_pool, prompt_lens, max_tokens_list=None
) -> bool:
    # gmlx: route prompts that exceed a non-window PagePool's static table
    # limit (including the first decode step when generating > 1 token) onto
    # dense caches up front.
    if kv_pool is None or not prompt_lens:
        return True
    from gmlx.cache.page_pool import iter_pools

    for p in iter_pools(kv_pool):
        if getattr(p, "pool_kind", "dense") == "window":
            continue
        max_rows = int(getattr(p, "max_pages_per_row", 0) or 0) * int(
            getattr(p, "page_size", 0) or 0
        )
        if max_rows <= 0:
            continue
        for i, ln in enumerate(prompt_lens):
            mt = (
                max_tokens_list[i]
                if max_tokens_list is not None and i < len(max_tokens_list)
                else None
            )
            need = int(ln) + (1 if (mt is None or int(mt) > 1) else 0)
            if need > max_rows:
                return False
    return True


def _has_paged_cache_entry(caches) -> bool:
    # gmlx: recursive check for paged caches inside lists, CacheList, and
    # holds_row_caches containers.
    if caches is None:
        return False
    if isinstance(caches, (list, tuple)):
        return any(_has_paged_cache_entry(c) for c in caches)
    if getattr(caches, "is_paged", False) or getattr(
        caches, "is_paged_batch", False
    ):
        return True
    subs = getattr(caches, "caches", None)
    if isinstance(subs, (list, tuple)):
        return any(_has_paged_cache_entry(s) for s in subs)
    if getattr(caches, "holds_row_caches", False):
        rows = getattr(caches, "rows", None)
        if isinstance(rows, (list, tuple)):
            return any(_has_paged_cache_entry(r) for r in rows)
    return False


def _detach_paged_cache_entry(c):
    # gmlx: recursively detach paged caches (single-row, batch, nested
    # CacheList, or holds_row_caches containers) into real dense caches.
    if getattr(c, "is_paged_batch", False):
        return c.to_dense_batch()
    if getattr(c, "is_paged", False):
        sync = getattr(c, "sync_pending_offset", None)
        if callable(sync):
            sync()
        return c._detached_dense_copy()
    subs = getattr(c, "caches", None)
    if isinstance(subs, (list, tuple)) and _has_paged_cache_entry(subs):
        from gmlx.cache.kv_cache import _copy_policy_flags

        out = cache.CacheList(*(_detach_paged_cache_entry(s) for s in subs))
        _copy_policy_flags(out, c)
        stamp = getattr(c, "_gmlx_cascade", None)
        if stamp is not None:
            out._gmlx_cascade = stamp
        return out
    if getattr(c, "holds_row_caches", False):
        rows = getattr(c, "rows", None)
        if isinstance(rows, (list, tuple)) and _has_paged_cache_entry(rows):
            from gmlx.cache.kv_cache import _copy_policy_flags

            new_rows = [_detach_paged_cache_entry(r) for r in rows]
            lpad = getattr(c, "_prefill_left_pad", None)
            if lpad is not None:
                out = type(c)(new_rows, prefill_left_pad=list(lpad))
            else:
                out = type(c)(new_rows)
            _copy_policy_flags(out, c)
            stamp = getattr(c, "_gmlx_cascade", None)
            if stamp is not None:
                out._gmlx_cascade = stamp
            return out
    return c


def _mark_force_dense(caches) -> None:
    # gmlx: stamp dense-only caches recursively so later joins do not re-ingest
    # over-length or dense-replayed rows into a paged batch.
    if caches is None:
        return
    if isinstance(caches, (list, tuple)):
        for c in caches:
            _mark_force_dense(c)
        return
    try:
        setattr(caches, "_kq_force_dense", True)
    except (AttributeError, TypeError):
        pass
    subs = getattr(caches, "caches", None)
    if isinstance(subs, (list, tuple)):
        for s in subs:
            _mark_force_dense(s)
    if getattr(caches, "holds_row_caches", False):
        rows = getattr(caches, "rows", None)
        if isinstance(rows, (list, tuple)):
            for r in rows:
                _mark_force_dense(r)


class PromptProcessingBatch:
    """
    Handles VLM prompt processing with inputs_embeds and chunked prefill.

    Processes prompt tokens incrementally (one chunk per step) to allow
    interleaving with generation for continuous batching. Transitions to
    a GenerationBatch when prompt processing is complete.
    """

    def __init__(
        self,
        model: nn.Module,
        uids: List[int],
        input_ids: List[List[int]],
        max_tokens: List[int],
        inputs_embeds: mx.array,
        prompt_kwargs: dict,
        logits_processors: Optional[
            List[Optional[List[Callable[[mx.array, mx.array], mx.array]]]]
        ] = None,
        thinking_budget_criteria: Optional[List[Any]] = None,
        prefill_step_size: Optional[int] = DEFAULT_PREFILL_STEP_SIZE,
        kv_bits=None,
        kv_key_bits=None,
        kv_value_bits=None,
        kv_key_scheme=None,
        kv_value_scheme=None,
        kv_group_size: int = DEFAULT_KV_GROUP_SIZE,
        kv_quant_scheme: str = DEFAULT_KV_QUANT_SCHEME,
        quantized_kv_start: int = 0,
        warm_cache: Optional[List[Any]] = None,
        apc_meta: Optional[List[dict]] = None,
        apc_manager: Optional["_apc.APCManager"] = None,
        apc_coordinator: Optional["_apc.APCCoordinator"] = None,
        right_pad_per_row: Optional[List[int]] = None,
        suffix_lens: Optional[List[int]] = None,
        apc_mode: Optional[str] = None,
        draft_model: Optional[nn.Module] = None,
        draft_kind: Optional[str] = None,
        draft_block_size: Optional[int] = None,
        greedy_sampling: bool = False,
        kv_pool: Optional[Any] = None,  # gmlx: explicit page pool seam
        force_dense: bool = False,  # gmlx: force dense caches for over-length/replay
    ):
        self.model = model
        self.uids = uids
        self._prompt_uids = list(uids)
        self.max_tokens = max_tokens
        self.prefill_step_size = prefill_step_size
        self._speculative_prefill = SpeculativePrefill(draft_kind, draft_model)
        self.draft_model = draft_model
        self.draft_kind = draft_kind
        self.draft_block_size = draft_block_size
        self.greedy_sampling = greedy_sampling
        self._kv_pool = None  # gmlx: populated from active_kv_pool below
        self._kq_force_dense = bool(force_dense)  # gmlx: dense-only flag

        lengths = [len(ids) for ids in input_ids]
        max_length = max(lengths)
        # ``input_ids`` here are the per-row prefill inputs — for warm-start
        # rows this is the suffix, for cold rows the full prompt. When
        # ``right_pad_per_row`` is set the rows are right-padded (used in
        # mixed warm/cold prefill so suffix RoPE positions align). Otherwise
        # we left-pad as before.
        self._right_pad_per_row = right_pad_per_row
        self._suffix_lens = suffix_lens or lengths
        self._left_padding_per_row: List[int]

        if right_pad_per_row is not None:
            # Right-pad each row to max_length (so the last `pad[i]` cells are
            # right-pad and need to be rolled into left-pad by finalize()).
            left_padding = [0] * len(input_ids)
            self._input_ids = _right_pad_prompts(input_ids, max_length=max_length)
        else:
            left_padding = [max_length - l for l in lengths]
            self._input_ids = _left_pad_prompts(input_ids, max_length=max_length)
        self._left_padding_per_row = list(left_padding)
        self._total_prompt_tokens = sum(lengths)
        self._processed_prompt_columns = 0
        self._finished_prompt_logits: dict[int, mx.array] = {}

        self.logits_processors = logits_processors or []
        self.thinking_budget_criteria = thinking_budget_criteria or []
        self._token_context = (
            [list(ids) for ids in input_ids]
            if self.logits_processors and any(self.logits_processors)
            else []
        )
        self._inputs_embeds = inputs_embeds
        self._prompt_kwargs = prompt_kwargs or {}
        self._prompt_length_aware_keys: List[str] = []
        if self._prompt_kwargs and self._inputs_embeds is not None:
            prompt_batch = self._inputs_embeds.shape[0]
            prompt_len = self._inputs_embeds.shape[1]
            for k, v in self._prompt_kwargs.items():
                if (
                    isinstance(v, mx.array)
                    and _prompt_kwarg_batch_size(k, v) == prompt_batch
                    and _is_sequence_aligned_prompt_kwarg(k, v, prompt_len)
                ):
                    self._prompt_length_aware_keys.append(k)

        # APC metadata used for post-prefill block harvest (per-row).
        self._apc_meta = apc_meta or []
        # gmlx: the whole prompts of a batch that starts from no cache and
        # has no prompt-cache metadata: what the table read-ahead plans
        # from on a server with the prompt cache off.
        self._cold_prompt_ids = (
            list(input_ids) if warm_cache is None and not apc_meta else None
        )
        self._apc_manager = apc_manager
        self._apc_coordinator = apc_coordinator
        self._apc_mode = apc_mode
        self._apc_harvest_enabled = True
        self._prompt_time_s = 0.0
        self._prompt_tokens_per_row: List[int] = []
        self._cached_tokens_per_row: List[int] = []
        for idx, suffix_len in enumerate(lengths):
            full_input_ids = None
            prefix_len = 0
            if idx < len(self._apc_meta) and self._apc_meta[idx] is not None:
                full_input_ids = self._apc_meta[idx].get("full_input_ids")
                prefix_len = int(self._apc_meta[idx].get("prefix_len") or 0)
            self._prompt_tokens_per_row.append(
                len(full_input_ids) if full_input_ids is not None else suffix_len
            )
            self._cached_tokens_per_row.append(prefix_len)

        # gmlx: paging applies to fp16, uniform affine (non-turbo), and kvarn
        # when no non-MTP speculative drafter is active (eagle3/dflash do not
        # commit paged leases). For B=1 kvarn, kvarn_serve wraps after
        # conversion so dense_pool never prematurely wraps kvarn layers.
        use_turbo_ppb = kv_bits is not None and turboquant_enabled(
            kv_bits, kv_quant_scheme
        )
        active_kv_pool = (
            kv_pool
            if kv_pool is not None
            and not force_dense
            and _pool_allows_prompt_lens(
                kv_pool, self._prompt_tokens_per_row, max_tokens
            )
            and not use_turbo_ppb
            and kv_key_bits is None
            and kv_value_bits is None
            and (draft_model is None or draft_kind is None or draft_kind == "mtp")
            else None
        )
        # gmlx: store gated pool so downstream init hooks respect over-length
        # and dense-only decisions.
        self._kv_pool = active_kv_pool
        self._kq_force_dense = bool(
            force_dense or (kv_pool is not None and active_kv_pool is None)
        )
        if warm_cache is not None:
            self.prompt_cache = warm_cache
        elif draft_model is not None and draft_kind is not None:
            self.prompt_cache = make_speculative_prompt_cache(
                model,
                draft_kind=draft_kind,
                batch_size=len(input_ids),
                left_padding=left_padding,
                kv_pool=active_kv_pool,
                make_cache=lambda lm, lp: _make_cache(
                    lm,
                    lp,
                    kv_bits=kv_bits,
                    kv_key_bits=kv_key_bits,
                    kv_value_bits=kv_value_bits,
                    kv_key_scheme=kv_key_scheme,
                    kv_value_scheme=kv_value_scheme,
                    kv_group_size=kv_group_size,
                    kv_quant_scheme=kv_quant_scheme,
                    quantized_kv_start=quantized_kv_start,
                    prefill_length=max_length,
                    kv_pool=(
                        None
                        if (kv_bits is not None or kv_quant_scheme == "kvarn")
                        else active_kv_pool
                    ),  # gmlx: spec kv quant wraps after make_cache decides
                ),
            )
        elif (
            len(input_ids) == 1
            and right_pad_per_row is None
            and (
                (
                    kv_bits is None
                    and (
                        hasattr(model, "make_cache")
                        or (active_kv_pool is not None and kv_quant_scheme != "kvarn")
                    )
                )
                or (
                    kv_bits is not None
                    and active_kv_pool is not None
                    and quantized_kv_start == 0
                    and isinstance(
                        getattr(active_kv_pool, "kv_quant_config", None), dict
                    )
                    and active_kv_pool.kv_quant_config.get("scheme") == "uniform"
                    and int(active_kv_pool.kv_quant_config.get("bits", 0))
                    == int(kv_bits)
                    and int(active_kv_pool.kv_quant_config.get("group_size", 64))
                    == int(kv_group_size)
                )
            )
        ):
            # gmlx: lone cold uniform-quant requests with a matching paged pool
            # also build single-row PagedQuantizedKVCache layers (matching lone
            # warm hits and zero-copy exact/ckpt/block harvest); fall back to
            # _make_cache if the model stack contains nested CacheList entries.
            # Never wrap plain fp16 rows onto a uniform-quant, kvarn, or
            # held-fp16-only pool (forward window_pool only if present).
            lone_kv_pool = active_kv_pool
            if kv_quant_scheme == "kvarn":
                lone_kv_pool = None
            elif kv_bits is None and active_kv_pool is not None:
                _pq_lone = getattr(active_kv_pool, "kv_quant_config", None)
                if (
                    (
                        isinstance(_pq_lone, dict)
                        and _pq_lone.get("scheme") == "uniform"
                    )
                    or getattr(active_kv_pool, "pool_kind", "dense") == "kvarn"
                    or getattr(active_kv_pool, "kvarn_pool", None) is not None
                    or getattr(active_kv_pool, "_kvarn_held_fp16_only", False)
                ):
                    lone_kv_pool = getattr(active_kv_pool, "window_pool", None)
            built_lone = cache.make_prompt_cache(
                model,
                kv_pool=lone_kv_pool,
            )
            if kv_bits is not None and any(
                isinstance(c, (cache.CacheList, tuple))
                or hasattr(c, "to_batch")
                for c in built_lone
            ):
                cache.release_prompt_cache(built_lone)
                self.prompt_cache = _make_cache(
                    model,
                    left_padding,
                    kv_bits=kv_bits,
                    kv_key_bits=kv_key_bits,
                    kv_value_bits=kv_value_bits,
                    kv_key_scheme=kv_key_scheme,
                    kv_value_scheme=kv_value_scheme,
                    kv_group_size=kv_group_size,
                    kv_quant_scheme=kv_quant_scheme,
                    quantized_kv_start=quantized_kv_start,
                    prefill_length=max_length,
                    kv_pool=active_kv_pool,
                )
            else:
                self.prompt_cache = built_lone
        else:
            self.prompt_cache = _make_cache(
                model,
                left_padding,
                kv_bits=kv_bits,
                kv_key_bits=kv_key_bits,
                kv_value_bits=kv_value_bits,
                kv_key_scheme=kv_key_scheme,
                kv_value_scheme=kv_value_scheme,
                kv_group_size=kv_group_size,
                kv_quant_scheme=kv_quant_scheme,
                quantized_kv_start=quantized_kv_start,
                prefill_length=max_length,
                kv_pool=active_kv_pool,
            )
        # gmlx: release self.prompt_cache if any post-build init step raises.
        try:
            if self._kq_force_dense:  # gmlx: detach any paged warm_cache and stamp dense-only
                if _has_paged_cache_entry(self.prompt_cache):
                    old_pc = self.prompt_cache
                    dense_pc: List[Any] = [
                        _detach_paged_cache_entry(c) for c in old_pc
                    ]
                    cache.release_prompt_cache(old_pc, exclude=dense_pc)
                    self.prompt_cache = dense_pc
                _mark_force_dense(self.prompt_cache)
            self._stamp_paged_hint(self.prompt_cache)

            # Declare per-row right-padding on each cache so finalize() can roll
            # it into left-padding once the prefill forward pass is complete.
            if right_pad_per_row is not None and any(right_pad_per_row):
                for c in self.prompt_cache:
                    prepare = getattr(c, "prepare", None)
                    if not callable(prepare):
                        self._apc_harvest_enabled = False
                        self._release_apc_meta_blocks()
                        raise RuntimeError(
                            "APC mixed prefill requires a prompt cache with prepare()"
                        )
                    prepare(
                        right_padding=right_pad_per_row,
                        lengths=self._suffix_lens,
                    )

            self.prefill_step_size = _default_prefill_step_size_for_offload(
                self.model,
                self.prefill_step_size,
                draft_model,
                DEFAULT_PREFILL_STEP_SIZE,
            )
            if self.prefill_step_size is not None:
                policy_kwargs = dict(self._prompt_kwargs)
                if draft_model is not None and draft_kind is not None:
                    policy_kwargs.update(
                        speculative_prefill_kwargs(draft_kind, draft_model)
                    )
                if not _chunked_prefill_enabled(
                    self.model,
                    input_ids=self._input_ids,
                    inputs_embeds=self._inputs_embeds,
                    prompt_cache=self.prompt_cache,
                    draft_model=draft_model,
                    draft_kind=draft_kind,
                    prefill_kwargs=policy_kwargs,
                ):
                    self.prefill_step_size = None

            if self._apc_coordinator is not None:
                self._apc_coordinator.prepare_prefill(
                    self._prompt_tokens_per_row,
                    prefix_lengths=self._cached_tokens_per_row,
                    prefill_step_size=self.prefill_step_size,
                )
        except BaseException:
            # gmlx: release both paged caches and pinned prefix blocks on init failure.
            self._release_apc_meta_blocks()
            cache.release_prompt_cache(self.prompt_cache)
            self.prompt_cache = []
            raise

    def __len__(self):
        return len(self.uids)

    # gmlx: replace prompt_cache, releasing any displaced paged leases and
    # stamping the batch's (prompt_tokens, max_tokens) hint onto any
    # unadmitted paged lease in new_caches.
    def set_prompt_cache(self, new_caches: List[Any]) -> None:
        if getattr(self, "_kq_force_dense", False) and new_caches:
            if _has_paged_cache_entry(new_caches):
                old_new = new_caches
                try:
                    new_caches = [
                        _detach_paged_cache_entry(c) for c in old_new
                    ]
                except BaseException:
                    cache.release_prompt_cache(old_new)
                    raise
                cache.release_prompt_cache(old_new, exclude=new_caches)
            _mark_force_dense(new_caches)
        old = getattr(self, "prompt_cache", None)
        if old is not None and old is not new_caches:
            cache.release_prompt_cache(old, exclude=new_caches)
        self.prompt_cache = new_caches
        self._stamp_paged_hint(new_caches)

    def _stamp_paged_hint(self, caches: Any) -> None:
        if not caches:
            return
        per_row = getattr(self, "_prompt_tokens_per_row", None)
        prompt_tokens = int(
            per_row[0] if per_row else getattr(self, "_total_prompt_tokens", 0)
        )
        max_toks = getattr(self, "max_tokens", None)
        max_tokens = int(max_toks[0]) if max_toks else 0
        # gmlx: walk nested CacheList and row-batch containers so MLA stacks
        # (deepseek_v32, glm_moe_dsa, glm5_next, hy_v4) also stamp their hints.
        stack = list(caches)
        while stack:
            c = stack.pop()
            if c is None:
                continue
            stamp = getattr(c, "set_admission_hint", None)
            if callable(stamp):
                stamp(prompt_tokens, max_tokens)
            subs = getattr(c, "caches", None)
            if isinstance(subs, (list, tuple)):
                stack.extend(subs)
            elif getattr(c, "holds_row_caches", False):
                rows = getattr(c, "rows", None)
                if isinstance(rows, (list, tuple)):
                    stack.extend(rows)

    @staticmethod
    def _detach_meta_apc_blocks(meta: dict) -> list:
        # gmlx: detach per-row blocks before release/commit so non-list
        # iterables or partial failures never leave stale blocks behind.
        raw_blks = meta.get("apc_blocks")
        if not raw_blks:
            meta["apc_blocks"] = []
            return []
        blks = list(raw_blks)
        if isinstance(raw_blks, list):
            raw_blks.clear()
        meta["apc_blocks"] = []
        return blks

    def _release_apc_meta_blocks(self):
        if self._apc_manager is None:
            return
        for meta in self._apc_meta:
            if meta is not None:
                blks = self._detach_meta_apc_blocks(meta)
                if blks:
                    self._apc_manager.release(blks)

    def _apc_uses_checkpoints(self) -> bool:
        coordinator = getattr(self, "_apc_coordinator", None)
        if coordinator is not None:
            return coordinator.is_checkpoint
        return self._apc_mode == "exact"

    def needs_processing(self):
        """True if prompt needs chunked processing before generate()."""
        if self._inputs_embeds is None or self.prefill_step_size is None:
            return self._next_apc_checkpoint_column() is not None
        if self._next_apc_checkpoint_column() is not None:
            return True
        # gmlx: when the model keeps only the last logits, generate() runs the
        # last chunk and the last column in one forward, as mlx-vlm 0.6.15
        # did, so the first token costs no extra forward. A speculative
        # batch, whose prefill hands the drafter one column, and a model that
        # projects every column keep the last column alone.
        if self.draft_model is None and _keeps_last_logits(self.model):
            return self._inputs_embeds.shape[1] > self.prefill_step_size
        # See the note in stream_generate: prompts at or below prefill_step_size
        # would otherwise skip chunking and materialize the full logits tensor.
        return self._inputs_embeds.shape[1] > 1

    def _apc_checkpoint_column_for_meta(
        self, batch_idx: int, meta: dict
    ) -> Optional[int]:
        checkpoint_len = self._apc_pending_checkpoint(meta)
        if (
            not self._apc_uses_checkpoints()
            or checkpoint_len <= 0
            or meta.get("checkpoint_done")
        ):
            return None
        prefix_len = int(meta.get("prefix_len", 0) or 0)
        if checkpoint_len <= prefix_len:
            meta["checkpoint_done"] = True
            return None
        if self._right_pad_per_row is not None:
            suffix_checkpoint = checkpoint_len - prefix_len
            if suffix_checkpoint >= self._suffix_lens[batch_idx]:
                return None
            return suffix_checkpoint
        return self._left_padding_per_row[batch_idx] + checkpoint_len - prefix_len

    def _apc_pending_checkpoint(self, meta: dict) -> int:
        lengths = meta.get("checkpoint_lengths")
        if lengths is None:
            return int(meta.get("checkpoint_len") or 0)
        processed = max(
            int(meta.get("prefix_len") or 0),
            int(meta.get("checkpoint_stored") or 0),
        )
        return next((n for n in lengths if n > processed), 0)

    def _next_apc_checkpoint_column(self) -> Optional[int]:
        if (
            self._apc_manager is None
            or not self._apc_uses_checkpoints()
            or not self._apc_meta
            or self._inputs_embeds is None
        ):
            return None
        start = self._processed_prompt_columns
        end = start + self._inputs_embeds.shape[1]
        next_col: Optional[int] = None
        for batch_idx, meta in enumerate(self._apc_meta):
            if meta is None:
                continue
            col = self._apc_checkpoint_column_for_meta(batch_idx, meta)
            if col is None or col <= start or col >= end:
                continue
            next_col = col if next_col is None else min(next_col, col)
        return next_col

    def _row_real_tokens_processed(self, batch_idx: int) -> int:
        meta = self._apc_meta[batch_idx]
        prefix_len = int(meta.get("prefix_len", 0) or 0)
        if self._right_pad_per_row is not None:
            suffix_done = min(
                self._suffix_lens[batch_idx],
                max(0, self._processed_prompt_columns),
            )
            return prefix_len + suffix_done
        real_done = (
            self._processed_prompt_columns - self._left_padding_per_row[batch_idx]
        )
        return prefix_len + min(self._suffix_lens[batch_idx], max(0, real_done))

    def _apc_prompt_cache_for_store(self, batch_idx: int) -> Optional[List[Any]]:
        # gmlx: return uncloned row views so store_exact_cache / anchor store
        # clones each remote segment once instead of twice.
        return _apc.snapshot_prompt_cache_row(
            self.prompt_cache, batch_idx, clone=False
        )

    def _store_apc_exact_checkpoints(self) -> None:
        if self._apc_manager is None or not self._apc_uses_checkpoints():
            return
        for batch_idx, meta in enumerate(self._apc_meta):
            if meta is None or meta.get("checkpoint_done"):
                continue
            checkpoint_len = self._apc_pending_checkpoint(meta)
            if checkpoint_len <= 0:
                continue
            if self._row_real_tokens_processed(batch_idx) != checkpoint_len:
                continue
            coordinator = getattr(self, "_apc_coordinator", None)
            # gmlx: checkpointing is best-effort. A declined remote store or
            # cache miss skips the checkpoint without failing the live prefill.
            try:
                if coordinator is not None:
                    stored = coordinator.store_checkpoint(
                        meta["full_input_ids"][:checkpoint_len],
                        self.prompt_cache,
                        batch_idx=batch_idx,
                        extra_hash=meta.get("extra_hash", 0),
                    )
                else:
                    prompt_cache = self._apc_prompt_cache_for_store(batch_idx)
                    if prompt_cache is None:
                        continue
                    stored = self._apc_manager.store_exact_cache(
                        meta["full_input_ids"][:checkpoint_len],
                        prompt_cache,
                        extra_hash=meta.get("extra_hash", 0),
                    )
            except Exception as e:
                from gmlx.cluster.cache import _DECLINED, _GONE
                from gmlx.cluster.errors import ClusterCacheMiss, ClusterRemoteError

                if isinstance(e, ClusterCacheMiss) or (
                    isinstance(e, ClusterRemoteError)
                    and (e.status in _GONE or e.status in _DECLINED)
                ):
                    logger.info("APC: skipping remote checkpoint store (%s)", e)
                    stored = False
                else:
                    raise
            meta["checkpoint_stored"] = checkpoint_len
            meta["checkpoint_saved"] = meta.get("checkpoint_saved", False) or stored
            meta["checkpoint_done"] = (
                not self._apc_pending_checkpoint(meta)
                if "checkpoint_lengths" in meta
                else True
            )

    def _prompt_kwargs_for_step(self, n: Optional[int] = None) -> dict:
        if n is None or not self._prompt_length_aware_keys:
            return self._prompt_kwargs
        out = dict(self._prompt_kwargs)
        # gmlx: the deepstack features of these columns, with their mask.
        if "visual_pos_masks" in self._prompt_length_aware_keys:
            _compact_deepstack_window(out, n)
        for k in self._prompt_length_aware_keys:
            out[k] = _slice_sequence_aligned_prompt_kwarg(k, out[k], stop=n)
        return out

    def prompt_step(self) -> int:
        """Process one chunk of the prompt. Returns tokens processed."""
        if not self.needs_processing():
            return 0

        step = self.prefill_step_size or self._inputs_embeds.shape[1]
        n = min(step, self._inputs_embeds.shape[1] - 1)
        # Finish shorter right-padded rows at a chunk boundary so we can keep
        # their last real token's logits before subsequent chunks consume pad.
        # Some models only return the final column's logits during prefill.
        finished_rows = []
        if self._right_pad_per_row is not None:
            start = self._processed_prompt_columns
            pending_ends = [length for length in self._suffix_lens if length > start]
            if pending_ends:
                n = min(n, min(pending_ends) - start)
        checkpoint_col = self._next_apc_checkpoint_column()
        if checkpoint_col is not None:
            n = min(n, checkpoint_col - self._processed_prompt_columns)
        if n <= 0:
            return 0
        # gmlx: queue the table rows the chunk reads before its forward.
        _table_read_ahead(self, n)
        prompt_kwargs = {
            **self._prompt_kwargs_for_step(n),
            **self._speculative_prefill.kwargs,
        }
        output = self.model(
            self._input_ids[:, :n],
            cache=self.prompt_cache,
            inputs_embeds=self._inputs_embeds[:, :n],
            n_to_process=n,
            **prompt_kwargs,
        )
        self._speculative_prefill.append(output)
        if self._right_pad_per_row is not None:
            end = self._processed_prompt_columns + n
            finished_rows = [
                i for i, length in enumerate(self._suffix_lens) if length == end
            ]
            logits = output.logits if hasattr(output, "logits") else output
            for i in finished_rows:
                self._finished_prompt_logits[i] = mx.contiguous(mx.array(logits[i, -1]))
        # gmlx: use lazy_arrays() when present so evaluating a QSAKVCache
        # after a prefill chunk does not fold the tail into the whole base.
        eval_targets = [
            c.lazy_arrays() if callable(getattr(c, "lazy_arrays", None)) else c.state
            for c in self.prompt_cache
        ]
        eval_targets.extend(self._finished_prompt_logits[i] for i in finished_rows)
        mx.async_eval(eval_targets)
        # gmlx: free the prior chunk's scratch while the GPU runs this chunk.
        from gmlx.gen import deferred_clear as _deferred_clear

        _deferred_clear.run()
        # gmlx: the chunk's reads of a held table are submitted with the
        # cache states, so the checkpoint store's room making may drop it.
        _pass_submitted()
        self._processed_prompt_columns += n
        if self._apc_coordinator is not None:
            self._apc_coordinator.observe_cache(
                self.prompt_cache,
                max(self._cached_tokens_per_row) + self._processed_prompt_columns,
                batch_size=len(self.uids),
            )
        self._store_apc_exact_checkpoints()
        self._inputs_embeds = self._inputs_embeds[:, n:]
        self._input_ids = self._input_ids[:, n:]
        if "visual_pos_masks" in self._prompt_length_aware_keys:
            _drop_compact_deepstack_columns(self._prompt_kwargs, n)
        for k in self._prompt_length_aware_keys:
            self._prompt_kwargs[k] = _slice_sequence_aligned_prompt_kwarg(
                k, self._prompt_kwargs[k], start=n
            )
        # gmlx: defer chunk clear past generate()/token 1 when headroom holds.
        if not _env_bool("GMLX_SPEC_KEEP_BUFFERS", False):
            _deferred_clear.at_chunk_end()
        return n

    def record_prompt_time(self, elapsed_s: float) -> None:
        self._prompt_time_s += max(0.0, float(elapsed_s))

    def prompt_progress(self) -> List[PromptProgress]:
        if self._prompt_time_s <= 0:
            return []
        return [
            PromptProgress(
                uid=uid,
                prompt_tokens=prompt_tokens,
                prompt_tps=prompt_tokens / self._prompt_time_s,
                prompt_time=self._prompt_time_s,
                cached_tokens=cached_tokens,
            )
            for uid, prompt_tokens, cached_tokens in zip(
                self._prompt_uids,
                self._prompt_tokens_per_row,
                self._cached_tokens_per_row,
            )
        ]

    def generate(
        self,
        sampler,
        stop_criteria,
        compute_logprobs=True,
        top_logprobs_k=0,
        rows=None,
    ) -> GenerationBatch:
        """Process final tokens and transition to GenerationBatch.

        ``rows`` is the generator's (row settings, default row, top-k cap);
        without it every row takes ``sampler`` and the logprob flags."""
        # gmlx: per-row settings for the first token and the batch it builds.
        self.sampler = sampler
        self.compute_logprobs = compute_logprobs
        self.top_logprobs_k = top_logprobs_k
        _bind_rows(self, rows)
        row_list = _rows_for(self, self.uids)
        wants_lp = any(r.logprobs for r in row_list)
        topk = _logprobs_cap(self) if any(r.top_k > 0 for r in row_list) else 0
        call_kwargs = dict(self._prompt_kwargs)
        if self.draft_model is not None and self.draft_kind is not None:
            call_kwargs.update(
                speculative_prefill_kwargs(self.draft_kind, self.draft_model)
            )

        call_kwargs["logits_to_keep"] = 1 + max(
            (
                padding
                for i, padding in enumerate(self._right_pad_per_row or [])
                if i not in self._finished_prompt_logits
            ),
            default=0,
        )

        # gmlx: the last chunk ran this column, or the prefix cache held
        # the prompt whole with these logits (mtp_prefill).
        output = vars(self).pop("_kq_last_out", None)
        if output is None:
            output = self.model(
                self._input_ids,
                cache=self.prompt_cache,
                inputs_embeds=(None if self._inputs_embeds is None
                               else _built_rows(self._inputs_embeds)),
                **call_kwargs,
            )
        output = self._speculative_prefill.finish(output)
        logits = output.logits if hasattr(output, "logits") else output
        if self._right_pad_per_row is not None and any(self._right_pad_per_row):
            # Short rows may have finished in an earlier prefill chunk. Their
            # real-token logits no longer occur in this final padded chunk.
            logits = mx.stack(
                [
                    (
                        self._finished_prompt_logits[i]
                        if i in self._finished_prompt_logits
                        else logits[i, logits.shape[1] - 1 - padding]
                    )
                    for i, padding in enumerate(self._right_pad_per_row)
                ]
            )
            self._finished_prompt_logits.clear()
        else:
            logits = logits[:, -1, :]
        raw = raw_logprobs(logits) if (wants_lp or topk) else None
        if self.logits_processors and any(self.logits_processors):
            processed_logits = []
            for i in range(logits.shape[0]):
                sample_logits = logits[i : i + 1]
                processors = self.logits_processors[i] or []
                for processor in processors:
                    sample_logits = processor(
                        mx.array(self._token_context[i]), sample_logits
                    )
                processed_logits.append(sample_logits)
            logits = mx.concatenate(processed_logits, axis=0)

        row_sampler = _row_sampler(self)
        wants_slp = any(r.sampled_logprobs for r in row_list)
        first_slps = None
        with row_sampler.bind(self.uids):
            # gmlx: pass raw logits to shift-invariant samplers; thread sampled logprobs.
            lp_in = (
                logits
                if getattr(row_sampler, "accepts_raw_logits", False)
                else logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            )
            if wants_slp:
                first_tokens, first_slps = row_sampler.sample_target(
                    lp_in,
                    row_ids=[0] * len(self.uids),
                    positions=[0] * len(self.uids),
                    return_logprobs=True,
                )
            else:
                first_tokens = row_sampler.sample_target(
                    lp_in,
                    row_ids=[0] * len(self.uids),
                    positions=[0] * len(self.uids),
                )
        speculative = self.draft_model is not None and self.draft_kind is not None
        # gmlx: a row whose prompt already spent its thinking budget starts
        # the forced close on its first token, as the decode step forces.
        forced_first = [None] * len(self.uids)
        for i, criteria in enumerate(self.thinking_budget_criteria[: len(self.uids)]):
            ask = getattr(criteria, "first_forced_token_id", None)
            if ask is not None:
                forced_first[i] = ask(speculative)
        # gmlx: a speaking row's mode marker is its first token. The prompt
        # ends before it, so the prefix cache keys the prompt alone.
        for i, row in enumerate(_rows_for(self, self.uids)):
            speech = _speech_rows.record_of(row)
            if speech is not None and not speech.closed:
                forced_first[i] = speech.marker
        if any(token is not None for token in forced_first):
            force_mask = mx.array(
                [token is not None for token in forced_first], dtype=mx.bool_
            )
            replacements = mx.array(
                [token if token is not None else 0 for token in forced_first],
                dtype=first_tokens.dtype,
            )
            first_tokens = mx.where(force_mask, replacements, first_tokens)
        first_lps = top_idx = top_lp = None
        if wants_lp:
            first_lps = raw[mx.arange(first_tokens.shape[0]), first_tokens]
        if topk > 0:
            top_idx, top_lp = top_logprobs(raw, topk)

        if first_slps is not None:
            mx.async_eval(first_tokens, first_slps)
        else:
            mx.async_eval(first_tokens)

        # Roll any right-padding into left-padding so the cache decoded by
        # GenerationBatch sees a canonical layout.
        if self._right_pad_per_row is not None and any(self._right_pad_per_row):
            for c in self.prompt_cache:
                finalize = getattr(c, "finalize", None)
                if not callable(finalize):
                    self._apc_harvest_enabled = False
                    self._release_apc_meta_blocks()
                    raise RuntimeError(
                        "APC mixed prefill requires a prompt cache with finalize()"
                    )
                finalize()
            # gmlx: authorize in-place overwrite past finalized right-pad trim.
            from gmlx.cache.paged_kv import commit_prompt_cache

            commit_prompt_cache(self.prompt_cache)
        if logger.isEnabledFor(logging.DEBUG) and os.environ.get("APC_DEBUG"):
            c0 = self.prompt_cache[0] if self.prompt_cache else None
            if c0 is not None:
                off = getattr(c0, "offset", None)
                lp = getattr(c0, "left_padding", None)
                logger.warning(
                    "post-prefill cache[0]: _idx=%s offset=%s left_padding=%s right_pad_per_row=%s suffix_lens=%s",
                    getattr(c0, "_idx", None),
                    off.tolist() if hasattr(off, "tolist") else off,
                    lp.tolist() if hasattr(lp, "tolist") else lp,
                    self._right_pad_per_row,
                    self._suffix_lens,
                )

        if speculative:
            gen_batch = SpeculativeGenerationBatch(
                model=self.model,
                draft_model=self.draft_model,
                draft_kind=self.draft_kind,
                uids=list(self.uids),
                first_tokens=first_tokens,
                prompt_cache=self.prompt_cache,
                sampler=sampler,
                stop_criteria=stop_criteria,
                max_tokens=list(self.max_tokens),
                hidden=speculative_hidden_state(self.draft_kind, output),
                shared_kv_states=(
                    output.shared_kv_states if self.draft_kind == "mtp" else None
                ),
                prompt_tokens=self._input_ids,
                draft_block_size=self.draft_block_size,
                token_dtype=self._input_ids.dtype,
                greedy_sampling=self.greedy_sampling,
            )
            gen_batch.compute_logprobs = compute_logprobs
            gen_batch.top_logprobs_k = top_logprobs_k
            # gmlx: the first token's logprobs go out with it.
            gen_batch._first_lps = first_lps
            gen_batch._first_top_idx = top_idx
            gen_batch._first_top_lp = top_lp
        else:
            gen_batch = GenerationBatch(
                model=self.model,
                uids=list(self.uids),
                inputs=first_tokens,
                prompt_cache=self.prompt_cache,
                sampler=sampler,
                stop_criteria=stop_criteria,
                max_tokens=list(self.max_tokens),
                top_logprobs_k=top_logprobs_k,
                greedy_sampling=self.greedy_sampling,
                token_context=[list(ctx) for ctx in self._token_context],
                logits_processors=list(self.logits_processors),
                thinking_budget_criteria=list(self.thinking_budget_criteria),
            )
            gen_batch.compute_logprobs = compute_logprobs
            gen_batch._next_lps = first_lps
            gen_batch._next_sampled_lps = first_slps  # gmlx
            gen_batch._next_top_idx = top_idx
            gen_batch._next_top_lp = top_lp
        _bind_rows(gen_batch, rows)

        language_model = getattr(self.model, "language_model", self.model)
        rope_deltas = self._capture_rope_deltas_from_prompt_kwargs(
            call_kwargs, language_model, len(gen_batch.uids)
        )
        if rope_deltas is not None:
            gen_batch._rope_deltas = rope_deltas

        # Final prefill produces the first generated token and mutates the
        # prompt cache. Materialize that boundary before the decode loop so
        # the first decode step does not inherit the full lazy prefill graph.
        cache_states = []
        for c in self.prompt_cache:
            # gmlx: use lazy_arrays() when present so evaluating a QSAKVCache
            # before decode does not fold a 1-token tail into the full base.
            lazy_fn = getattr(c, "lazy_arrays", None)
            if callable(lazy_fn):
                cache_states.append(lazy_fn())
                continue
            try:
                cache_states.append(c.state)
            except (AttributeError, TypeError):
                pass
        eval_targets = [first_tokens]
        if cache_states:
            eval_targets.append(cache_states)
        eval_targets.extend(
            a for a in (first_lps, first_slps, top_idx, top_lp) if a is not None
        )
        if rope_deltas is not None:
            eval_targets.append(rope_deltas)
        # gmlx: the drafter's hidden is the forward's too, which reads a
        # held table: evaluated here with the rest, not in the first round.
        if speculative and gen_batch.hidden is not None:
            eval_targets.append(gen_batch.hidden)
        mx.eval(*eval_targets)
        # gmlx: every read of a held table this forward built has run, so
        # the prompt cache stores below and after may drop it.
        _pass_submitted()

        # APC: harvest the post-prefill K/V into hashed blocks. Done after the
        # final prefill forward but before the cache references are released
        # so the block tensors snapshot the prompt prefix.
        if (
            self._apc_manager is not None
            and self._apc_meta
            and self._apc_harvest_enabled
        ):
            try:
                for batch_idx, meta in enumerate(self._apc_meta):
                    if meta is None:
                        continue
                    is_ckpt_skip = self._apc_uses_checkpoints() and (
                        meta.get("checkpoint_saved") or meta.get("prefix_len", 0) > 0
                    )
                    if is_ckpt_skip:
                        # A third, full-prompt copy would evict the intermediate
                        # checkpoint from the default two-entry LRU. The guard
                        # checkpoint also serves conversation extensions.
                        blks = self._detach_meta_apc_blocks(meta)
                        self._apc_manager.release(blks)
                        continue
                    full_ids = meta["full_input_ids"]
                    extra_h = meta.get("extra_hash", 0)
                    pref_len = meta.get("prefix_len", 0)
                    # gmlx: detach per-row blocks only after reading metadata so
                    # a KeyError leaves them for _release_apc_meta_blocks().
                    blks = self._detach_meta_apc_blocks(meta)
                    coordinator = getattr(self, "_apc_coordinator", None)
                    if coordinator is not None:
                        coordinator.commit(
                            self.prompt_cache,
                            full_ids,
                            batch_idx=batch_idx,
                            extra_hash=extra_h,
                            skip_first_n_tokens=pref_len,
                            blocks_in_use=blks,
                        )
                    elif self._apc_mode == "exact":
                        try:
                            prompt_cache = self._apc_prompt_cache_for_store(batch_idx)
                            if prompt_cache is not None:
                                self._apc_manager.store_exact_cache(
                                    full_ids,
                                    prompt_cache,
                                    extra_hash=extra_h,
                                )
                        finally:
                            self._apc_manager.release(blks)
                    else:
                        _apc.commit_prefix_blocks(
                            self._apc_manager,
                            self.prompt_cache,
                            full_ids,
                            batch_idx=batch_idx,
                            extra_hash=extra_h,
                            skip_first_n_tokens=pref_len,
                            blocks_in_use=blks,
                        )
            except Exception as e:
                logger.warning("APC harvest failed during batched prefill: %s", e)
                # gmlx: best effort, release any remaining unconsumed prefix blocks.
                self._release_apc_meta_blocks()

        self.uids = []
        self.prompt_cache = []
        self._token_context = []
        self.logits_processors = []
        self._apc_meta = []
        return gen_batch

    @property
    def total_prompt_tokens(self):
        return self._total_prompt_tokens

    @staticmethod
    def _capture_rope_deltas(language_model, B: int):
        if not hasattr(language_model, "_rope_deltas"):
            return None
        rope_deltas = language_model._rope_deltas
        if rope_deltas is None:
            return mx.zeros((B, 1), dtype=mx.int32)
        return PromptProcessingBatch._normalize_rope_deltas(rope_deltas, B)

    @staticmethod
    def _capture_rope_deltas_from_prompt_kwargs(
        prompt_kwargs: dict, language_model, B: int
    ):
        rope_deltas = (prompt_kwargs or {}).get("rope_deltas")
        if isinstance(rope_deltas, mx.array):
            return PromptProcessingBatch._normalize_rope_deltas(rope_deltas, B)
        return PromptProcessingBatch._capture_rope_deltas(language_model, B)

    @staticmethod
    def _normalize_rope_deltas(rope_deltas: mx.array, B: int):
        if rope_deltas.ndim == 0:
            rope_deltas = rope_deltas.reshape(1, 1)
        elif rope_deltas.ndim == 1:
            rope_deltas = rope_deltas[:, None]
        # Falcon OCR emits a singleton meant to broadcast across rows.
        if rope_deltas.shape[0] == 1 and B > 1:
            rope_deltas = mx.broadcast_to(rope_deltas, (B, 1))
        if rope_deltas.shape[0] != B:
            if rope_deltas.shape[0] > B:
                rope_deltas = rope_deltas[:B]
            else:
                pad = B - rope_deltas.shape[0]
                rope_deltas = mx.concatenate(
                    [
                        rope_deltas,
                        mx.broadcast_to(rope_deltas[-1:], (pad, rope_deltas.shape[1])),
                    ],
                    axis=0,
                )
        return rope_deltas


def _kq_clear_after_prompt(
    alone: bool, *, settled_mark: Optional[int] = None
) -> None:
    """gmlx: the cache clear at the end of the step that ran a prompt
    batch's generate(). A batch ``alone`` starts its own rounds: arm a
    deferred clear (under headroom guards) so the next GPU submit frees
    the prompt scratch after token one is out (gmlx.gen.deferred_clear).
    Any other batch clears here unless ``settled_mark`` shows the first
    emit already cleared it."""
    from gmlx.gen import deferred_clear as _deferred_clear

    if alone:
        _deferred_clear.at_chunk_end()
        return
    if settled_mark is not None and _deferred_clear.clears() != settled_mark:
        return
    mx.clear_cache()
    _deferred_clear.settled()


class BatchGenerator:
    """
    Continuous batching with separate prompt processing and generation phases.

    next() returns (prompt_responses, generation_responses) where:
    - prompt_responses contains completed prompt-batch timing stats
    - generation_responses is a list of GenerationBatch.Response objects
    """

    def __init__(
        self,
        model,
        processor,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        stop_tokens: Optional[set] = None,
        sampler: Optional[Callable[[mx.array], mx.array]] = None,
        completion_batch_size: int = DEFAULT_COMPLETION_BATCH_SIZE,
        prefill_batch_size: int = DEFAULT_PREFILL_BATCH_SIZE,
        prefill_step_size: Optional[int] = DEFAULT_PREFILL_STEP_SIZE,
        prompt_cache=None,
        kv_bits=None,
        kv_key_bits=None,
        kv_value_bits=None,
        kv_key_scheme=None,
        kv_value_scheme=None,
        kv_group_size: int = DEFAULT_KV_GROUP_SIZE,
        kv_quant_scheme: str = DEFAULT_KV_QUANT_SCHEME,
        quantized_kv_start: int = DEFAULT_QUANTIZED_KV_START,
        compute_logprobs: bool = True,
        top_logprobs_k: int = 0,
        logits_processors: Optional[
            List[Callable[[mx.array, mx.array], mx.array]]
        ] = None,
        stream=None,
        apc_manager: Optional["_apc.APCManager"] = None,
        draft_model: Optional[nn.Module] = None,
        draft_kind: Optional[str] = None,
        draft_block_size: Optional[int] = None,
        greedy_sampling: bool = False,
        logprobs_cap: Optional[int] = None,
        default_row: Optional[Any] = None,
        kv_pool: Optional[Any] = None,  # gmlx: explicit page pool seam
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.processor = processor
        self.kv_pool = kv_pool  # gmlx: passed to PromptProcessingBatch
        self.kv_bits = kv_bits
        self.kv_key_bits = kv_key_bits
        self.kv_value_bits = kv_value_bits
        self.kv_key_scheme = kv_key_scheme
        self.kv_value_scheme = kv_value_scheme
        self.kv_group_size = kv_group_size
        self.kv_quant_scheme = kv_quant_scheme
        self.quantized_kv_start = quantized_kv_start
        self.compute_logprobs = compute_logprobs
        self.top_logprobs_k = top_logprobs_k
        self.logits_processors = logits_processors or []
        self.draft_model = draft_model
        self.draft_kind = draft_kind
        self.draft_block_size = draft_block_size
        self.greedy_sampling = greedy_sampling or sampler is None
        # gmlx: speculative rows take logprobs from the verify logits, so a
        # drafter keeps them on. The constructor's sampler and flags are the
        # default row unless default_row is given; each insert brings its
        # rows' own.
        self.logprobs_cap = int(top_logprobs_k if logprobs_cap is None else logprobs_cap)
        self._row_settings: Dict[int, Any] = {}
        self.apc = (
            _apc.APCCoordinator(apc_manager, model) if apc_manager is not None else None
        )
        if self.apc is not None and not self.apc.enabled:
            self.apc = None
            apc_manager = None
        # Compatibility attribute for callers/tests that still inspect it.
        self.apc_mode = self.apc.legacy_mode if self.apc is not None else None
        self.apc_manager = apc_manager
        self.tokenizer = (
            processor.tokenizer if hasattr(processor, "tokenizer") else processor
        )
        self.sampler = sampler or (lambda x: mx.argmax(x, axis=-1))
        self._default_row = default_row or _fallback_row(self)
        self.uid_count = 0
        self.prefill_step_size = prefill_step_size
        self.prefill_batch_size = prefill_batch_size
        self.completion_batch_size = completion_batch_size

        self._stream = stream or generation_stream

        self.tokenizer.stopping_criteria.add_eos_token_ids(stop_tokens)

        self._generation_batch = _bind_rows(
            GenerationBatch.empty(
                self.model,
                self.sampler,
                self.tokenizer.stopping_criteria,
                compute_logprobs=self.compute_logprobs,
                top_logprobs_k=self.top_logprobs_k,
                greedy_sampling=self.greedy_sampling,
            ),
            self._rows(),
        )
        self._prompt_batch: Optional[PromptProcessingBatch] = None
        self._unprocessed_sequences = []

        self._prompt_tokens_counter = 0
        self._prompt_time_counter = 0
        self._gen_tokens_counter = 0
        self._steps_counter = 0
        self._cache_eval_interval = _get_batch_cache_eval_interval()

        self._wire_stack = contextlib.ExitStack()
        self._wire_stack.enter_context(wired_limit(model, [self._stream]))

    # ---------------- APC integration helpers ----------------
    # Keys that are APC-only metadata; stripped from ``prompt_kwargs`` before
    # the merged kwargs are passed to the language model forward.
    _APC_PRIVATE_KEYS = APC_PRIVATE_PROMPT_KEYS

    def _apc_extra_hash(self, prompt_kwargs: dict) -> int:
        """Salt for the APC hash chain."""
        if self.apc_manager is None:
            return 0
        if prompt_kwargs is None:
            prompt_kwargs = {}
        precomputed = prompt_kwargs.get("_apc_semantic_hash")
        if precomputed is not None:
            return int(precomputed)
        img = prompt_kwargs.get("_apc_image_hash")
        if img is None:
            pixel_values = prompt_kwargs.get("pixel_values")
            img = _apc.hash_image_payload(pixel_values=pixel_values, image_ref=None)
        tenant = prompt_kwargs.get("_apc_tenant")
        return _apc.semantic_extra_hash(
            tenant=tenant,
            image_hash=img,
            media={
                "audio": prompt_kwargs.get("input_features"),
                "video": prompt_kwargs.get("pixel_values_videos"),
                "embeddings": prompt_kwargs.get("inputs_embeds"),
                "masks": prompt_kwargs.get("attention_mask"),
            },
            model=getattr(self, "model", None),
            processor=getattr(self, "processor", None),
        )

    def _apc_media_token_ids(self) -> set[int]:
        config = getattr(self.model, "config", None)
        if config is None:
            return set()
        return _apc.multimodal_token_ids_from_config(config)

    def _apc_safe_prefix_lookup_min(self, ids_list: List[int]) -> int:
        safe_min = _apc.media_safe_prefix_min(ids_list, self._apc_media_token_ids())
        return max(0, safe_min - 1)

    def _apc_suffix_is_text_only(self, ids_list: List[int], prefix_len: int) -> bool:
        return _apc.prefix_leaves_text_only_suffix(
            ids_list,
            prefix_len,
            self._apc_media_token_ids(),
        )

    def _apc_prefix_has_media_tokens(
        self, ids_list: List[int], prefix_len: int
    ) -> bool:
        return _apc.prefix_contains_media_tokens(
            ids_list,
            prefix_len,
            self._apc_media_token_ids(),
        )

    def _apc_exact_checkpoint_len(self, ids_list: List[int]) -> int:
        coordinator = getattr(self, "apc", None)
        if coordinator is not None:
            return coordinator.checkpoint_len(ids_list, self._apc_media_token_ids())
        if self.apc_manager is None or getattr(self, "apc_mode", "block") != "exact":
            return 0
        return _apc.adjust_prefix_to_text_suffix_boundary(
            ids_list,
            len(ids_list) - self.apc_manager.exact_cache_guard_tokens,
            self._apc_media_token_ids(),
            max_prefix_tokens=len(ids_list) - 1,
        )

    def _apc_exact_checkpoint_lengths(self, ids_list: List[int]) -> List[int]:
        coordinator = getattr(self, "apc", None)
        if coordinator is not None:
            return coordinator.checkpoint_lengths(ids_list, self._apc_media_token_ids())
        boundary = self._apc_exact_checkpoint_len(ids_list)
        return [boundary] if boundary > 0 else []

    def _apc_pick_for(self, sequence) -> Optional[dict]:
        """Look up an APC prefix for ``sequence``. Returns dict with matched
        blocks + suffix metadata when there is a usable hit, else None.
        """
        if self.apc_manager is None:
            return None
        uid, ids_list, max_toks, prompt_kwargs, lps, criteria = sequence
        if not ids_list or len(ids_list) < 2:
            return None
        # gmlx: a short-lived row on the checkpoint tier makes no lookup.
        if _short_rows.is_short_lived(self, sequence):
            return None
        coordinator = getattr(self, "apc", None)
        lookup_kwargs = {
            "extra_hash": self._apc_extra_hash(prompt_kwargs or {}),
            "safe_lookup_min": self._apc_safe_prefix_lookup_min(ids_list),
            "suffix_is_text_only": lambda pl: self._apc_suffix_is_text_only(
                ids_list, pl
            ),
            "prefix_has_media": lambda pl: self._apc_prefix_has_media_tokens(
                ids_list, pl
            ),
        }
        if coordinator is not None:
            return coordinator.lookup(ids_list, **lookup_kwargs)
        return _apc.apc_lookup_plan(
            self.apc_manager,
            ids_list,
            apc_mode=getattr(self, "apc_mode", "block"),
            **lookup_kwargs,
        )

    def _kq_lone_warm_cache(self, picks) -> Optional[List[Any]]:
        """The single-row caches of a lone exact hit, for its suffix
        prefill, where the prompt batch would give a lone fresh request the
        model's own caches (one row, no drafter, and either no KV quant or a
        matching uniform paged pool); else None. The lookup handed out a
        clone, so the batch owns it."""
        if len(picks) != 1 or picks[0] is None:
            return None
        if getattr(self, "draft_model", None) is not None:
            return None
        kv_pool = getattr(self, "kv_pool", None)
        qcfg_lone = None
        if self.kv_bits is not None:
            # gmlx: allow lone paged uniform-quant warm restore when pool matches.
            pq = getattr(kv_pool, "kv_quant_config", None) if kv_pool is not None else None
            if (
                not isinstance(pq, dict)
                or pq.get("scheme") != "uniform"
                or turboquant_enabled(self.kv_bits, getattr(self, "kv_quant_scheme", DEFAULT_KV_QUANT_SCHEME))
                or int(pq.get("bits", 0)) != int(self.kv_bits)
                or int(pq.get("group_size", 64)) != int(getattr(self, "kv_group_size", 64))
            ):
                return None
            qcfg_lone = {
                "bits": int(self.kv_bits),
                "group_size": int(getattr(self, "kv_group_size", 64)),
            }
        # gmlx: lone block-tier warm hit on a paged pool restores directly as
        # PagedKVCache / PagedQuantizedKVCache (zero copy until first touch).
        will_batch = bool(getattr(self._generation_batch, "uids", None)) or (
            len(getattr(self, "unprocessed_prompts", None) or ()) > len(picks)
        )
        matched_blocks = picks[0].get("matched_blocks")
        if matched_blocks:
            handles = [b.kv_handle() for b in matched_blocks]
            if (
                kv_pool is not None
                and handles
                and all(
                    getattr(h, "is_paged", False)
                    and h.pool is kv_pool
                    and h.layer_indices == handles[0].layer_indices
                    for h in handles
                )
            ):
                wc = _apc.make_warm_kv_cache(
                    matched_blocks,
                    kv_quant_config=qcfg_lone,
                    kv_pool=kv_pool,
                )
                if wc is not None and will_batch:
                    for c in wc:
                        lease = getattr(c, "lease", None)
                        if lease is not None:
                            lease.set_hit_route("batch")
                return wc
            return None
        warm = picks[0].get("warm_cache")
        if (warm is None
                or (not hasattr(self.model, "make_cache") and kv_pool is None)
                or _apc._prompt_cache_is_batch_shaped(warm)):
            return None
        if self.kv_bits is not None and not any(
            getattr(c, "is_paged_quant", False) for c in warm
        ):
            # gmlx: dense QuantizedKVCache warm hits (e.g. disk fallback) stay on
            # the batch-cache path rather than entering the lone-row fast path.
            return None
        if will_batch:
            for c in warm:
                lease = getattr(c, "lease", None)
                if lease is not None:
                    lease.set_hit_route("batch")
        return list(warm)

    def _kq_batch_warm_cache(
        self, picks, prefix_lens: List[int]
    ) -> Optional[List[Any]]:
        """Build a multi-row paged warm batch cache directly from per-row
        paged block/exact hits (setting hit_route='batch' so shared prefix
        pages map zero-copy) when kv_pool and paged batch ops are active."""
        kv_pool = getattr(self, "kv_pool", None)
        scheme = getattr(self, "kv_quant_scheme", DEFAULT_KV_QUANT_SCHEME)
        if (
            kv_pool is None
            or not getattr(kv_pool, "supports_paged_view", True)
            or len(picks) <= 1
            or (
                getattr(self, "draft_model", None) is not None
                and getattr(self, "draft_kind", None) not in (None, "mtp")
            )
            or getattr(self, "kv_key_bits", None) is not None
            or getattr(self, "kv_value_bits", None) is not None
            or scheme == "kvarn"
        ):
            return None
        qcfg_batch = None
        pq = getattr(kv_pool, "kv_quant_config", None)
        is_uniform_pool = isinstance(pq, dict) and pq.get("scheme") == "uniform"
        if (
            getattr(kv_pool, "pool_kind", "dense") == "kvarn"
            or getattr(kv_pool, "kvarn_pool", None) is not None
            or getattr(kv_pool, "_kvarn_held_fp16_only", False)
        ):
            return None
        if self.kv_bits is not None:
            # gmlx: multi-row uniform-quant warm batch only when drafter is off
            # (B > 1 MTP stays fp16) and dense_pool matches (bits, group_size).
            if (
                getattr(self, "draft_model", None) is not None
                or turboquant_enabled(self.kv_bits, scheme)
                or not is_uniform_pool
                or int(pq.get("bits", 0)) != int(self.kv_bits)
                or int(pq.get("group_size", 64))
                != int(getattr(self, "kv_group_size", 64))
            ):
                return None
            qcfg_batch = {
                "bits": int(self.kv_bits),
                "group_size": int(getattr(self, "kv_group_size", 64)),
            }
        elif is_uniform_pool:
            # gmlx: never wrap fp16 rows onto a uniform-quantized kv_pool.
            return None
        from gmlx.cache.paged_kv import kq_has_paged_batch_ops

        if not kq_has_paged_batch_ops(getattr(kv_pool, "_kq", None)):
            return None

        row_stacks: List[List[Any]] = []
        created: List[List[Any]] = []
        merged_layers: Optional[List[Any]] = None
        try:
            for p, pl in zip(picks, prefix_lens):
                if p is None or int(pl) <= 0:
                    cold = cache.make_prompt_cache(self.model, kv_pool=kv_pool)
                    for c in cold:
                        lease = getattr(c, "lease", None)
                        if lease is not None:
                            lease.set_hit_route("batch")
                    created.append(cold)
                    row_stacks.append(cold)
                    continue
                matched_blocks = p.get("matched_blocks")
                if matched_blocks:
                    handles = [b.kv_handle() for b in matched_blocks]
                    if (
                        handles
                        and all(
                            getattr(h, "is_paged", False)
                            and h.pool is kv_pool
                            and h.layer_indices == handles[0].layer_indices
                            for h in handles
                        )
                    ):
                        wc = _apc.make_warm_kv_cache(
                            matched_blocks,
                            kv_quant_config=qcfg_batch,
                            kv_pool=kv_pool,
                        )
                        if wc is None:
                            return None
                        for c in wc:
                            lease = getattr(c, "lease", None)
                            if lease is not None:
                                lease.set_hit_route("batch")
                        created.append(wc)
                        row_stacks.append(wc)
                        continue
                    return None
                warm = p.get("warm_cache")
                if warm is None or _apc._prompt_cache_is_batch_shaped(warm):
                    return None
                for c in warm:
                    lease = getattr(c, "lease", None)
                    if lease is not None:
                        lease.set_hit_route("batch")
                row_stacks.append(list(warm))

            if not row_stacks or not row_stacks[0]:
                return None
            n_layers = len(row_stacks[0])
            if any(len(s) != n_layers for s in row_stacks):
                return None
            if not any(
                getattr(c, "is_paged", False)
                for s in row_stacks
                for c in s
            ):
                return None
            out: List[Any] = []
            for li in range(n_layers):
                col = [s[li] for s in row_stacks]
                if all(getattr(c, "is_paged", False) for c in col):
                    merged = col[0].prefix_cache_merge(col, prefix_lens)
                else:
                    merged = _apc._merge_exact_cache_entries(col, prefix_lens)
                if merged is None:
                    return None
                out.append(merged)
            merged_layers = out
            return merged_layers
        except Exception:
            return None
        finally:
            for c_list in created:
                cache.release_prompt_cache(c_list, exclude=merged_layers)

    def _kq_owned_ladder_restores(self, sequences: List[tuple]) -> bool:
        """Whether the owned MTP ladder looks this one request up instead:
        a model whose layer caches refuse batching (Hy4) merges no hit into
        batch caches here, and the ladder restores it on the cold batch's
        single-stream caches. A lookup here would report it dropped."""
        from gmlx.cache.refusals import prefills_one_row
        from gmlx.spec.engine import _FULL_PREFILL_FLAG

        return (len(sequences) == 1
                and self.draft_kind == "mtp"
                and self.draft_model is not None
                and getattr(PromptProcessingBatch, _FULL_PREFILL_FLAG, False)
                and (prefills_one_row(self.model)
                     or getattr(self, "_kq_ckpt_tier", False)))

    def _build_mixed_prompt_batch(
        self, sequences: List[tuple]
    ) -> Optional["PromptProcessingBatch"]:
        """Build a multi-row PromptProcessingBatch admitting ``sequences``.

        Each row is independently looked up in APC. Warm rows have their
        suffixes prefilled against pre-populated K/V; cold rows prefill from
        scratch in the same batch. Right-padding aligns RoPE positions
        across rows with different prefix/suffix lengths.

        Returns ``None`` if APC is disabled (in which case the caller should
        use the cold-only path).
        """
        if self.apc_manager is None:
            return None
        if self._kq_owned_ladder_restores(sequences):
            return None

        # gmlx: a lookup sees every queued disk write, and a restore inside
        # it sizes its room from this admission's rows, not the last one's.
        # The prompt batch makes room once the rows are known.
        manager = self.apc_manager
        coordinator = getattr(self, "apc", None)
        if coordinator is not None and coordinator.enabled:
            manager._prefill_reserve_bytes = manager.memory_plan.prepare(
                [len(s[1]) for s in sequences],
                chunk_size=self.prefill_step_size,
            )
        if manager.disk is not None:
            manager.disk.flush()
        # gmlx: release unconsumed paged warm caches and pinned prefix blocks
        # if _apc_pick_for or mixed-batch construction raises before
        # PromptProcessingBatch owns them.
        picks: List[Optional[dict]] = []
        warm_cache = None
        batch_built = False
        picks_warm_released = False
        try:
            for s in sequences:
                picks.append(self._apc_pick_for(s))
            any_warm = any(p is not None for p in picks)
            if not any_warm:
                batch_built = True
                return None  # caller falls back to cold-only path
            uids = [s[0] for s in sequences]
            full_ids = [list(s[1]) for s in sequences]
            max_tokens_list = [s[2] for s in sequences]
            prompt_kwargs_list = [s[3] for s in sequences]
            logits_processors = [s[4] for s in sequences]
            thinking_budget_criteria = [s[5] for s in sequences]

            # Per-row prefix length and suffix tokens
            prefix_lens = [p["prefix_len"] if p else 0 for p in picks]
            suffix_ids_list = [
                full_ids[i][prefix_lens[i] :] for i in range(len(sequences))
            ]
            suffix_lens = [len(s) for s in suffix_ids_list]

            max_suffix_len = max(suffix_lens)
            right_pad_per_row = [max_suffix_len - s for s in suffix_lens]

            # Source inputs_embeds: every row's prompt_kwargs holds the full-prompt
            # embeddings. Slice to suffix per-row, right-pad to max_suffix_len, stack.
            suffix_embeds_per_row: List[mx.array] = []
            for i, kw in enumerate(prompt_kwargs_list):
                if kw is None or kw.get("inputs_embeds") is None:
                    raise ValueError(
                        "APC mixed prefill requires precomputed inputs_embeds"
                    )
                full = kw["inputs_embeds"]  # [1, full_len, D]
                # gmlx: unbuilt rows (PromptRows) move past the prefix; a batch
                # of several builds them.
                suff = full[:, prefix_lens[i] :]
                if len(prompt_kwargs_list) > 1:
                    suff = _built_rows(suff)
                pad = right_pad_per_row[i]
                if pad > 0:
                    pad_emb = mx.zeros(
                        (suff.shape[0], pad, suff.shape[-1]), dtype=suff.dtype
                    )
                    suff = mx.concatenate([suff, pad_emb], axis=1)
                suffix_embeds_per_row.append(suff)
            inputs_embeds = (
                suffix_embeds_per_row[0]
                if len(suffix_embeds_per_row) == 1
                else mx.concatenate(suffix_embeds_per_row, axis=0)
            )

            # Merge prompt-side kwargs (excluding inputs_embeds, which we've just
            # rebuilt). Per-batch tensors get concatenated across rows; scalars
            # take the first row's value (matches the existing cold-only path).
            # APC-private keys (e.g. tenant salt) are dropped — they're consumed
            # in _apc_extra_hash, never forwarded to the model.
            merged_kwargs: dict = {}
            per_row_keys: dict = {}
            batch_size = len(prompt_kwargs_list)
            for i, kw in enumerate(prompt_kwargs_list):
                if not kw:
                    continue
                full_len = len(full_ids[i])
                prefix_len = prefix_lens[i]
                right_pad = right_pad_per_row[i]
                for k, v in kw.items():
                    if k == "inputs_embeds" or k in self._APC_PRIVATE_KEYS:
                        continue
                    if isinstance(v, mx.array) and _prompt_kwarg_batch_size(k, v) >= 1:
                        row_v = _prompt_kwarg_row(k, v, i, batch_size)
                        if _is_sequence_aligned_prompt_kwarg(k, row_v, full_len):
                            row_v = _slice_sequence_aligned_prompt_kwarg(
                                k, row_v, start=prefix_len
                            )
                            row_v = _pad_sequence_aligned_prompt_kwarg(
                                k,
                                row_v,
                                max_suffix_len,
                                left=False,
                            )
                        per_row_keys.setdefault(k, []).append(row_v)
                    elif k not in merged_kwargs:
                        merged_kwargs[k] = v
            for k, vs in per_row_keys.items():
                merged_kwargs[k] = _concat_prompt_kwarg_rows(k, vs)
            # gmlx: every row's deepstack features past its prefix, in row order.
            _apply_compact_deepstack(
                merged_kwargs,
                _merge_compact_deepstack(
                    prompt_kwargs_list,
                    [len(ids) for ids in full_ids],
                    max_suffix_len,
                    left=False,
                    starts=prefix_lens,
                ),
            )

            apc_mode = getattr(self, "apc_mode", "block")
            # bits + group_size + scheme so warm restore matches live _make_cache
            # backend (uniform BatchQuantized vs BatchTurboQuant).
            _quant_policy = kv_quant_from_legacy(
                self.kv_bits,
                self.kv_quant_scheme,
                self.kv_group_size,
                getattr(self, "kv_key_bits", None),
                getattr(self, "kv_value_bits", None),
                getattr(self, "kv_key_scheme", None),
                getattr(self, "kv_value_scheme", None),
            )
            _quant_cfg = (
                _quant_policy.to_config() if _quant_policy is not None else None
            )
            coordinator = getattr(self, "apc", None)
            lone = self._kq_lone_warm_cache(picks)
            batch_paged_warm = (
                self._kq_batch_warm_cache(picks, prefix_lens)
                if lone is None
                else None
            )
            if lone is not None:
                # gmlx: a lone warm request prefills its suffix on the hit's own
                # single-row clone, as a lone fresh request prefills on the
                # model's caches: no batch cache to build, and a cache class
                # that does not merge keeps its hit.
                warm_cache = lone
                if coordinator is not None:
                    coordinator.prepare_prefill(
                        [len(ids) for ids in full_ids],
                        prefill_step_size=self.prefill_step_size,
                        prefix_lengths=prefix_lens,
                    )
            elif batch_paged_warm is not None:
                # gmlx: multi-row paged warm batch merges per-row paged hits
                # directly into paged batch caches with zero-copy shared prefixes.
                warm_cache = batch_paged_warm
                if coordinator is not None:
                    coordinator.prepare_prefill(
                        [len(ids) for ids in full_ids],
                        prefill_step_size=self.prefill_step_size,
                        prefix_lengths=prefix_lens,
                    )
            elif coordinator is not None:
                warm_cache, _ = coordinator.merge_rows(
                    picks,
                    prefix_lens,
                    lengths=[len(ids) for ids in full_ids],
                    prefill_step_size=self.prefill_step_size,
                    kv_quant_config=_quant_cfg,
                )
            elif apc_mode == "exact":
                row_caches = [
                    p["warm_cache"] if p is not None else self.model.make_cache()
                    for p in picks
                ]
                warm_cache, _ = _apc.make_warm_batch_exact_cache_multi(
                    row_caches,
                    prefix_lens,
                    kv_quant_config=_quant_cfg,
                )
            else:
                num_layers = (
                    len(self.model.make_cache())
                    if hasattr(self.model, "make_cache")
                    else len(self.model.layers)
                )
                warm_cache, _ = _apc.make_warm_batch_kv_cache_multi(
                    picks,
                    num_layers=num_layers,
                    kv_quant_config=_quant_cfg,
                )
            if warm_cache is None:
                # gmlx: release any unmerged warm caches and pinned prefix blocks
                # before falling back cold.
                for p in picks:
                    if p is not None:
                        if p.get("warm_cache") is not None:
                            cache.release_prompt_cache(p["warm_cache"])
                        blks = p.get("matched_blocks")
                        if blks:
                            manager.release(blks)
                            blks.clear()
                batch_built = True
                # gmlx: the rows' caches do not merge into a batch, so the hits
                # are dropped and every row prefills cold. Count and say so.
                _apc_hits_dropped(manager, picks)
                return None
            if lone is None:
                # gmlx: release per-row warm caches copied into the merged batch.
                for p in picks:
                    if p is not None:
                        pw = p.get("warm_cache")
                        if pw is not None and pw is not warm_cache:
                            cache.release_prompt_cache(pw, exclude=warm_cache)
                picks_warm_released = True
            # gmlx: detach paged warm caches to real dense caches when using a
            # non-MTP speculative drafter, a dense-only replayed uid, or a
            # prompt exceeding the pool's static row table limit.
            _dense_only_w = getattr(self, "_kq_dense_only_uids", None)
            _warm_force_dense = bool(
                _dense_only_w and any(u in _dense_only_w for u in uids)
            ) or not _pool_allows_prompt_lens(
                getattr(self, "kv_pool", None),
                [len(ids) for ids in full_ids],
                max_tokens_list,
            )
            _non_mtp_spec = (
                getattr(self, "draft_model", None) is not None
                and getattr(self, "draft_kind", None) not in (None, "mtp")
            )
            if (_warm_force_dense or _non_mtp_spec) and _has_paged_cache_entry(
                warm_cache
            ):
                old_warm = warm_cache
                dense_warm: List[Any] = [
                    _detach_paged_cache_entry(c) for c in old_warm
                ]
                cache.release_prompt_cache(old_warm, exclude=dense_warm)
                if lone is not None:
                    picks_warm_released = True
                warm_cache = dense_warm

            apc_meta = [
                {
                    "full_input_ids": full_ids[i],
                    "prefix_len": prefix_lens[i],
                    "extra_hash": (
                        picks[i]["extra_hash"]
                        if picks[i]
                        else self._apc_extra_hash(prompt_kwargs_list[i] or {})
                    ),
                    "apc_blocks": (
                        picks[i].get("matched_blocks", []) if picks[i] else []
                    ),
                    "checkpoint_len": self._apc_exact_checkpoint_len(full_ids[i]),
                    "checkpoint_lengths": self._apc_exact_checkpoint_lengths(
                        full_ids[i]
                    ),
                }
                for i in range(len(sequences))
            ]

            prompt_batch_cls = _generate_module_override(
                "PromptProcessingBatch", PromptProcessingBatch
            )
            pb_out = prompt_batch_cls(
                model=self.model,
                uids=uids,
                input_ids=suffix_ids_list,
                max_tokens=max_tokens_list,
                inputs_embeds=inputs_embeds,
                prompt_kwargs=merged_kwargs,
                logits_processors=logits_processors,
                thinking_budget_criteria=thinking_budget_criteria,
                prefill_step_size=self.prefill_step_size,
                kv_bits=self.kv_bits,
                kv_key_bits=getattr(self, "kv_key_bits", None),
                kv_value_bits=getattr(self, "kv_value_bits", None),
                kv_key_scheme=getattr(self, "kv_key_scheme", None),
                kv_value_scheme=getattr(self, "kv_value_scheme", None),
                kv_group_size=self.kv_group_size,
                kv_quant_scheme=self.kv_quant_scheme,
                quantized_kv_start=getattr(
                    self, "quantized_kv_start", DEFAULT_QUANTIZED_KV_START
                ),
                warm_cache=warm_cache,
                apc_meta=apc_meta,
                apc_manager=self.apc_manager,
                apc_coordinator=getattr(self, "apc", None),
                right_pad_per_row=right_pad_per_row,
                suffix_lens=suffix_lens,
                apc_mode=apc_mode,
                draft_model=getattr(self, "draft_model", None),
                draft_kind=getattr(self, "draft_kind", None),
                draft_block_size=getattr(self, "draft_block_size", None),
                greedy_sampling=getattr(self, "greedy_sampling", False),
                kv_pool=(
                    None
                    if _warm_force_dense
                    else getattr(self, "kv_pool", None)
                ),  # gmlx: explicit pool seam
                force_dense=bool(_warm_force_dense),  # gmlx: keep forced-dense rows dense
            )
            batch_built = True
            return pb_out
        except BaseException:
            if not batch_built:
                if warm_cache is not None:
                    cache.release_prompt_cache(warm_cache)
                for p in picks:
                    if p is not None:
                        if not picks_warm_released:
                            pw = p.get("warm_cache")
                            if pw is not None and pw is not warm_cache:
                                cache.release_prompt_cache(pw)
                        blks = p.get("matched_blocks")
                        if blks:
                            manager.release(blks)
                            blks.clear()
            raise

    def _build_apc_meta_for_cold(
        self,
        input_ids_list: List[List[int]],
        prompt_kwargs_list: List[Optional[dict]],
    ) -> Optional[List[Optional[dict]]]:
        """Build per-row harvest metadata for a cold-prefill batch so the
        produced K/V are added to APC after prefill.
        """
        if self.apc_manager is None:
            return None
        meta: List[Optional[dict]] = []
        for ids_list, kw in zip(input_ids_list, prompt_kwargs_list):
            extra_hash = self._apc_extra_hash(kw or {})
            meta.append(
                {
                    "full_input_ids": list(ids_list),
                    "prefix_len": 0,
                    "extra_hash": extra_hash,
                    "apc_blocks": [],
                    "checkpoint_len": self._apc_exact_checkpoint_len(list(ids_list)),
                    "checkpoint_lengths": self._apc_exact_checkpoint_lengths(
                        list(ids_list)
                    ),
                }
            )
        return meta

    @property
    def stream(self):
        return self._stream

    # gmlx: release any queued injection caches attached to a spec decode batch.
    @staticmethod
    def _release_generation_batch(gb) -> None:
        if gb is None:
            return
        pending = getattr(gb, "_pending_injections", None)
        if pending:
            for other in pending:
                cache.release_prompt_cache(getattr(other, "prompt_cache", None))
            gb._pending_injections = []
        injections = getattr(
            getattr(gb, "model", None), "_generator_injections", None
        )
        if injections:
            for inj in injections:
                if isinstance(inj, dict):
                    cache.release_prompt_cache(inj.get("prompt_cache"))
            injections.clear()
        rel = getattr(gb, "_kq_release_heavy_state", None)
        if callable(rel):
            rel()
        else:
            cache.release_prompt_cache(getattr(gb, "prompt_cache", None))

    def close(self):
        # gmlx: release any active prompt/decode caches and pinned prefix blocks.
        pb = getattr(self, "_prompt_batch", None)
        if pb is not None:
            rel_blks = getattr(pb, "_release_apc_meta_blocks", None)
            if callable(rel_blks):
                rel_blks()
            cache.release_prompt_cache(getattr(pb, "prompt_cache", None))
            pb.prompt_cache = []
            self._prompt_batch = None
        self._release_generation_batch(getattr(self, "_generation_batch", None))
        ws = getattr(self, "_wire_stack", None)
        if ws is not None:
            ws.close()
            self._wire_stack = None
        # gmlx: flush a deferred prompt clear on close so teardown or errors
        # do not leak a pending clear into the next generator or engine.
        _dc = _loaded_module("gmlx.gen.deferred_clear")
        _dc_pending = getattr(_dc, "pending", None) if _dc is not None else None
        _dc_run = getattr(_dc, "run", None) if _dc is not None else None
        if callable(_dc_pending) and callable(_dc_run) and _dc_pending():
            _dc_run()

    def __del__(self):
        # gmlx: at interpreter exit the modules close() calls are torn down.
        if sys is None or sys.is_finalizing():
            return
        self.close()

    def insert(
        self,
        prompts,
        max_tokens: Union[List[int], int, None] = None,
        prompt_kwargs: Optional[List[dict]] = None,
        logits_processors: Optional[
            List[Optional[List[Callable[[mx.array, mx.array], mx.array]]]]
        ] = None,
        thinking_budget_criteria: Optional[List[Any]] = None,
        attention_mask: Optional[mx.array] = None,
        row_settings: Optional[List[Any]] = None,
    ):
        """Queue prompts, consuming tokenizer padding metadata when provided.

        A dense ``prompts`` array may include tokenizer padding when accompanied
        by a same-shaped ``attention_mask``. The padded columns are removed from
        tokens and sequence-aligned prompt tensors before anything is queued.

        ``row_settings`` holds one ``gmlx.serve.row_sampling.RowSettings`` per
        prompt; a row without one takes the generator's default row.
        """
        uids = []

        if max_tokens is None or isinstance(max_tokens, int):
            max_tokens = [max_tokens or self.max_tokens] * len(prompts)

        if prompt_kwargs is None:
            prompt_kwargs = [{} for _ in range(len(prompts))]
        prompts, prompt_kwargs = _unpad_batch_prompts(
            prompts, attention_mask, prompt_kwargs
        )
        if logits_processors is None:
            logits_processors = [self.logits_processors] * len(prompts)
        elif len(logits_processors) != len(prompts):
            raise ValueError("Insufficient number of logits_processors provided")
        if thinking_budget_criteria is None:
            thinking_budget_criteria = [None] * len(prompts)
        elif len(thinking_budget_criteria) != len(prompts):
            raise ValueError("Insufficient number of thinking_budget_criteria provided")
        if row_settings is not None and len(row_settings) != len(prompts):
            raise ValueError("Insufficient number of row_settings provided")

        # gmlx: past the bound, forget uids that are not live.
        from gmlx.serve.row_sampling import prune, register_seed

        store = getattr(self, "_row_settings", None)
        if store is None:
            store = self._row_settings = {}
        prune(store, self, getattr(self, "_retired_rows", None))
        for i, (p, m, kw, lp, tc) in enumerate(zip(
            prompts,
            max_tokens,
            prompt_kwargs,
            logits_processors,
            thinking_budget_criteria,
        )):
            uid = self.uid_count
            if row_settings is not None and row_settings[i] is not None:
                rs = row_settings[i]
                store[uid] = rs
                register_seed(rs.sampler, uid, rs.seed)
            self._unprocessed_sequences.append((uid, p, m, kw, lp, tc))
            uids.append(uid)
            self.uid_count += 1
        # gmlx: pending stays in arrival order, so no prompt waits behind
        # a stream of shorter ones and a requeued row keeps the head.
        return uids

    def remove(self, uid) -> bool:
        """Remove a sequence from the batch by uid."""
        out = self._kq_remove(uid)
        # gmlx: a speaking row never requeues, so its record closes here.
        # A removal that raised can leave the row decoding, and a closed
        # record would decode it as text.
        _speech_rows.close_row(self, uid)
        return out

    def _kq_remove(self, uid) -> bool:
        with mx.stream(self._stream):
            # Waiting in the queue.
            for i, (seq_uid, _, _, _, _, _) in enumerate(self._unprocessed_sequences):
                if seq_uid == uid:
                    self._unprocessed_sequences.pop(i)
                    return True

            # Being prefilled
            if self._prompt_batch is not None and uid in self._prompt_batch.uids:
                if len(self._prompt_batch.uids) == 1:
                    # gmlx: give back the prefix blocks and paged leases the prefill holds.
                    self._prompt_batch._apc_harvest_enabled = False
                    self._prompt_batch._release_apc_meta_blocks()
                    self._prompt_batch.uids = []
                    cache.release_prompt_cache(self._prompt_batch.prompt_cache)
                    self._prompt_batch.prompt_cache = []
                    self._prompt_batch = None
                    mx.clear_cache()
                    return True

            # Already decoding.
            if uid in self._generation_batch.uids:
                idx = self._generation_batch.uids.index(uid)
                keep = [i for i in range(len(self._generation_batch.uids)) if i != idx]
                try:
                    self._generation_batch.filter(keep)
                except RuntimeError as e:
                    # gmlx: an allocator refusal after the row left. The
                    # next step evaluates what it could not.
                    if not (
                        getattr(e, "_kq_filtered", False)
                        and _is_allocator_refusal(e)
                    ):
                        raise
                    logger.warning(
                        "remove: the allocator refused an eval of the rows "
                        "left by uid %s; the next step evaluates them: %s",
                        uid,
                        str(e).splitlines()[0][:200],
                    )
                    mx.clear_cache()
                return True

            return False

    @property
    def unprocessed_prompts(self):
        """Backward-compatible alias for server flush logic."""
        return self._unprocessed_sequences

    @property
    def has_pending_prompts(self):
        """True if there are prompts waiting or being processed."""
        return len(self._unprocessed_sequences) > 0 or self._prompt_batch is not None

    @property
    def has_work(self):
        """True if there is any remaining work."""
        # gmlx: include rows parked in tick_guard's paused queue so the
        # worker loop keeps ticking to resume them when room returns.
        tg_st = getattr(self, "_kq_tick_guard", None)
        return (
            len(self._generation_batch) > 0
            or self._prompt_batch is not None
            or len(self._unprocessed_sequences) > 0
            or bool(tg_st is not None and getattr(tg_st, "paused", None))
        )

    def stats(self):
        """Return accumulated batch statistics."""
        stats = BatchStats()
        stats.prompt_tokens = self._prompt_tokens_counter
        stats.prompt_time = self._prompt_time_counter
        stats.prompt_tps = (
            self._prompt_tokens_counter / self._prompt_time_counter
            if self._prompt_time_counter > 0
            else 0
        )
        stats.generation_tokens = self._gen_tokens_counter
        stats.peak_memory = mx.get_peak_memory() / 1e9
        return stats

    @staticmethod
    def _record_prompt_batch_time(prompt_batch, elapsed_s: float) -> None:
        recorder = getattr(prompt_batch, "record_prompt_time", None)
        if callable(recorder):
            recorder(elapsed_s)

    @staticmethod
    def _prompt_batch_progress(prompt_batch) -> List[PromptProgress]:
        progress = getattr(prompt_batch, "prompt_progress", None)
        if callable(progress):
            return progress()
        return []

    def _kq_empty_generation_batch(self) -> None:
        """Replace the decode batch with an empty one, without evaluating or
        filtering it."""
        # gmlx: release any paged leases held by the replaced decode batch.
        self._release_generation_batch(getattr(self, "_generation_batch", None))
        self._generation_batch = _bind_rows(
            GenerationBatch.empty(
                self.model,
                self.sampler,
                self.tokenizer.stopping_criteria,
                compute_logprobs=self.compute_logprobs,
                top_logprobs_k=self.top_logprobs_k,
                greedy_sampling=self.greedy_sampling,
            ),
            self._rows(),
        )

    def _extend_generation_batch(self, gen_batch) -> None:
        if len(self._generation_batch) == 0:
            # gmlx: release any cache left on the empty decode batch.
            old = self._generation_batch
            if old is not gen_batch:
                cache.release_prompt_cache(getattr(old, "prompt_cache", None))
            self._generation_batch = gen_batch
        else:
            self._generation_batch.extend(gen_batch)
        self._kq_joining = None

    def _kq_alone(self) -> bool:
        """gmlx: the batch just prefilled starts its own rounds: none is
        decoding and no request waits for its prefill. A waiting request
        prefills next, and a first token sent ahead of that prefill would
        wait it out before the second token."""
        return len(self._generation_batch) == 0 and not self._unprocessed_sequences

    def _kq_first_now(self, alone) -> list:
        """gmlx: a batch that starts its own rounds sends its first tokens
        from the step that prefilled it, not from the next one. Speculative
        batches honor ``GMLX_SPEC_FIRST_IN_PREFILL_STEP`` (0 turns it off);
        plain batches emit token 1 without waiting for decode step 1."""
        gb = self._generation_batch
        if not alone or len(gb) == 0:
            return []
        # Not is_speculative: continuous batch admission turns it off.
        if isinstance(gb, SpeculativeGenerationBatch):
            if os.environ.get("GMLX_SPEC_FIRST_IN_PREFILL_STEP", "1") == "0":
                return []
            self._kq_admit = self._kq_joining = None
            return gb.next()
        if type(gb) is not GenerationBatch or _speech_rows.rows_of(gb):
            return []
        # The batch has joined: a failure from here is a decode step's.
        self._kq_admit = self._kq_joining = None
        gb._kq_emit_only = True
        try:
            resps = gb.next()
        finally:
            gb._kq_emit_only = False
        self._gen_tokens_counter += len(resps)
        return resps

    def _next(self, **kwargs):
        generation_responses = []

        # Decode-first: always emit a generation step before touching prefill.
        yield_after_decode = any(
            getattr(processor, "requires_immediate_decode_yield", False)
            for processors in getattr(self._generation_batch, "logits_processors", [])
            for processor in processors or []
        )
        decoded = len(self._generation_batch) > 0
        if decoded:
            generation_responses = self._generation_batch.next()
        try:
            return self._next_after_decode(
                decoded, yield_after_decode, generation_responses
            )
        except BaseException as e:
            # gmlx: the decode step's responses ride a failure later in the
            # tick, so a contained error still delivers them.
            _salvage(e, generation_responses)
            raise

    def _next_after_decode(self, decoded, yield_after_decode, generation_responses):
        prompt_responses = []
        if decoded:
            self._gen_tokens_counter += len(generation_responses)
            self._steps_counter += 1
            if (
                self._cache_eval_interval > 0
                and self._steps_counter % self._cache_eval_interval == 0
            ):
                # gmlx: the step just queued writes these states, so mx.eval
                # would wait for it and leave the GPU idle while the next
                # step is built. async_eval bounds the graph the same way.
                cache_states = getattr(self._generation_batch, "cache_states", None)
                if callable(cache_states):
                    mx.async_eval(cache_states())
                else:
                    # gmlx: avoid gather copies on pooled/paged caches.
                    mx.async_eval(
                        [
                            c.pool_eval_arrays()
                            if getattr(c, "is_pooled", False)
                            else (
                                c.lazy_arrays()
                                if callable(getattr(c, "lazy_arrays", None))
                                else c.state
                            )
                            for c in self._generation_batch.prompt_cache
                        ]
                    )
                mx.clear_cache()
            if yield_after_decode:
                return prompt_responses, generation_responses

        if (
            getattr(self._generation_batch, "is_speculative", False)
            and len(self._generation_batch) > 0
        ):
            return prompt_responses, generation_responses

        if len(self._generation_batch) >= self.completion_batch_size:
            return prompt_responses, generation_responses

        if self._prompt_batch is not None or self._unprocessed_sequences:
            # gmlx: a release clear held for the step's end
            # (GMLX_SPEC_CLEAR_IN_FLIGHT) runs before a prefill allocates.
            from gmlx.gen import deferred_clear as _deferred_clear

            _deferred_clear.run_step_end()

        try:
            return self._prefill_arm(prompt_responses, generation_responses)
        except BaseException as e:
            self._mark_prefill_arm(e)
            raise
        finally:
            self._kq_admit = self._kq_joining = None

    def _mark_prefill_arm(self, e) -> None:
        """gmlx: a prefill arm that failed has moved state a retry cannot
        reuse: a prompt batch's cache, rows taken from the queue, or a new
        decode batch on its way in. Mark those rows for a rebuild."""
        joining = getattr(self, "_kq_joining", None)
        admit = getattr(self, "_kq_admit", None)
        if joining is not None:
            _mark_prefill_broken(e, joining)
            gb = self._generation_batch
            if getattr(gb, "_kq_extending", False):
                _mark_broken(e, [u for u in gb.uids if u not in joining])
        elif self._prompt_batch is not None:
            _mark_prefill_broken(e, list(self._prompt_batch.uids))
        elif admit is not None:
            _mark_prefill_broken(e, admit[0], apc_meta=admit[1])

    def _joining(self, gen_batch) -> None:
        self._kq_joining = list(getattr(gen_batch, "_all_uids", gen_batch.uids))

    def _prefill_arm(self, prompt_responses, generation_responses):
        if self._prompt_batch is not None:
            if self._prompt_batch.needs_processing():
                tic = time.perf_counter()
                self._prompt_batch.prompt_step()
                elapsed = time.perf_counter() - tic
                self._prompt_time_counter += elapsed
                self._record_prompt_batch_time(self._prompt_batch, elapsed)
                return prompt_responses, generation_responses

            tic = time.perf_counter()
            gen_batch = self._prompt_batch.generate(
                self.sampler,
                self.tokenizer.stopping_criteria,
                compute_logprobs=self.compute_logprobs,
                top_logprobs_k=self.top_logprobs_k,
                rows=self._rows(),
            )
            self._joining(gen_batch)
            elapsed = time.perf_counter() - tic
            self._prompt_time_counter += elapsed
            self._record_prompt_batch_time(self._prompt_batch, elapsed)
            prompt_responses = self._prompt_batch_progress(self._prompt_batch)
            alone = self._kq_alone()
            self._extend_generation_batch(gen_batch)
            self._prompt_batch = None
            from gmlx.gen import deferred_clear as _deferred_clear

            clear_mark = _deferred_clear.clears()
            generation_responses = [*generation_responses, *self._kq_first_now(alone)]
            if not _env_bool("GMLX_SPEC_KEEP_BUFFERS", False):
                _kq_clear_after_prompt(
                    alone and len(self._generation_batch) > 0,
                    settled_mark=clear_mark,
                )
            return prompt_responses, generation_responses

        num_active = len(self._generation_batch)
        num_to_add = self.completion_batch_size - num_active
        # gmlx: admit whenever at least one decode slot is free, capping the
        # prompt batch at num_to_add instead of starving until
        # prefill_batch_size slots open.
        if self._unprocessed_sequences and num_to_add > 0:
            # Take up to min(prefill_batch_size, num_to_add) pending sequences.
            # If APC is on and at least one of them has a prefix hit, build a
            # mixed warm/cold PromptProcessingBatch with right-padded suffixes
            # so warm and cold rows prefill in a single forward pass.
            # gmlx: on the checkpoint tier, a group of short-lived rows.
            _short_rows.admit_group(self)
            n = min(
                _short_rows.admit_width(self),
                num_to_add,
                len(self._unprocessed_sequences),
            )
            sequences = self._unprocessed_sequences[:n]
            if logger.isEnabledFor(logging.DEBUG) and os.environ.get("APC_DEBUG"):
                logger.warning(
                    "APC admit n=%d (pending=%d)",
                    n,
                    len(self._unprocessed_sequences),
                )
            mixed = self._build_mixed_prompt_batch(sequences)
            if mixed is not None:
                self._unprocessed_sequences = self._unprocessed_sequences[n:]
                self._prompt_batch = mixed
                self._prompt_tokens_counter += self._prompt_batch.total_prompt_tokens
                if self._prompt_batch.needs_processing():
                    tic = time.perf_counter()
                    nstep = self._prompt_batch.prompt_step()
                    elapsed = time.perf_counter() - tic
                    self._prompt_time_counter += elapsed
                    self._record_prompt_batch_time(self._prompt_batch, elapsed)
                else:
                    tic = time.perf_counter()
                    gen_batch = self._prompt_batch.generate(
                        self.sampler,
                        self.tokenizer.stopping_criteria,
                        compute_logprobs=self.compute_logprobs,
                        top_logprobs_k=self.top_logprobs_k,
                        rows=self._rows(),
                    )
                    self._joining(gen_batch)
                    elapsed = time.perf_counter() - tic
                    self._prompt_time_counter += elapsed
                    self._record_prompt_batch_time(self._prompt_batch, elapsed)
                    prompt_responses = self._prompt_batch_progress(self._prompt_batch)
                    alone = self._kq_alone()
                    self._extend_generation_batch(gen_batch)
                    self._prompt_batch = None
                    from gmlx.gen import deferred_clear as _deferred_clear

                    clear_mark = _deferred_clear.clears()
                    generation_responses = [
                        *generation_responses, *self._kq_first_now(alone)]
                    if not _env_bool("GMLX_SPEC_KEEP_BUFFERS", False):
                        _kq_clear_after_prompt(
                            alone and len(self._generation_batch) > 0,
                            settled_mark=clear_mark,
                        )
                return prompt_responses, generation_responses

            self._unprocessed_sequences = self._unprocessed_sequences[n:]

            uids = [s[0] for s in sequences]
            self._kq_admit = (uids, None)
            input_ids = [s[1] for s in sequences]
            max_tokens_list = [s[2] for s in sequences]
            prompt_kwargs_list = [s[3] for s in sequences]
            logits_processors = [s[4] for s in sequences]
            thinking_budget_criteria = [s[5] for s in sequences]

            inputs_embeds, merged_kwargs = _merge_prefill_prompt_kwargs(
                prompt_kwargs_list, input_ids
            )

            # APC: also harvest cold-prefill prefixes so future requests hit.
            apc_meta = self._build_apc_meta_for_cold(input_ids, prompt_kwargs_list)
            _short_rows.mark_short_meta(self, sequences, apc_meta)
            self._kq_admit = (uids, apc_meta)

            prompt_batch_cls = _generate_module_override(
                "PromptProcessingBatch", PromptProcessingBatch
            )
            _dense_only_c = getattr(self, "_kq_dense_only_uids", None)
            _cold_force_dense = bool(
                _dense_only_c and any(u in _dense_only_c for u in uids)
            ) or not _pool_allows_prompt_lens(
                getattr(self, "kv_pool", None),
                [len(ids) for ids in input_ids],
                max_tokens_list,
            )
            self._prompt_batch = prompt_batch_cls(
                model=self.model,
                uids=uids,
                input_ids=input_ids,
                max_tokens=max_tokens_list,
                inputs_embeds=inputs_embeds,
                prompt_kwargs=merged_kwargs,
                logits_processors=logits_processors,
                thinking_budget_criteria=thinking_budget_criteria,
                prefill_step_size=self.prefill_step_size,
                kv_bits=self.kv_bits,
                kv_key_bits=getattr(self, "kv_key_bits", None),
                kv_value_bits=getattr(self, "kv_value_bits", None),
                kv_key_scheme=getattr(self, "kv_key_scheme", None),
                kv_value_scheme=getattr(self, "kv_value_scheme", None),
                kv_group_size=self.kv_group_size,
                kv_quant_scheme=self.kv_quant_scheme,
                quantized_kv_start=getattr(
                    self, "quantized_kv_start", DEFAULT_QUANTIZED_KV_START
                ),
                apc_meta=apc_meta,
                apc_manager=self.apc_manager,
                apc_coordinator=getattr(self, "apc", None),
                apc_mode=self.apc_mode,
                draft_model=getattr(self, "draft_model", None),
                draft_kind=getattr(self, "draft_kind", None),
                draft_block_size=getattr(self, "draft_block_size", None),
                greedy_sampling=getattr(self, "greedy_sampling", False),
                kv_pool=(
                    None
                    if _cold_force_dense
                    else getattr(self, "kv_pool", None)
                ),  # gmlx: explicit pool seam
                force_dense=bool(_cold_force_dense),  # gmlx: keep forced-dense rows dense
            )
            # gmlx: tag concurrent or joining prefill rows (including ckpt/L1
            # restores installed inside PromptProcessingBatch.__init__) for
            # zero-copy shared-prefix mapping before first admit_lease.
            if (
                (
                    num_active > 0
                    or bool(self._unprocessed_sequences)
                    or len(uids) > 1
                )
                and getattr(self._prompt_batch, "prompt_cache", None)
            ):
                for _c in self._prompt_batch.prompt_cache:
                    _lease = getattr(_c, "lease", None)
                    if _lease is not None:
                        _lease.set_hit_route("batch")
                    else:
                        for _r in getattr(_c, "rows", ()) or ():
                            _rl = getattr(_r, "lease", None)
                            if _rl is not None:
                                _rl.set_hit_route("batch")
            self._prompt_tokens_counter += self._prompt_batch.total_prompt_tokens

            if self._prompt_batch.needs_processing():
                tic = time.perf_counter()
                n = self._prompt_batch.prompt_step()
                elapsed = time.perf_counter() - tic
                self._prompt_time_counter += elapsed
                self._record_prompt_batch_time(self._prompt_batch, elapsed)
            else:
                tic = time.perf_counter()
                gen_batch = self._prompt_batch.generate(
                    self.sampler,
                    self.tokenizer.stopping_criteria,
                    compute_logprobs=self.compute_logprobs,
                    top_logprobs_k=self.top_logprobs_k,
                    rows=self._rows(),
                )
                self._joining(gen_batch)
                elapsed = time.perf_counter() - tic
                self._prompt_time_counter += elapsed
                self._record_prompt_batch_time(self._prompt_batch, elapsed)
                prompt_responses = self._prompt_batch_progress(self._prompt_batch)
                alone = self._kq_alone()
                self._extend_generation_batch(gen_batch)
                self._prompt_batch = None
                from gmlx.gen import deferred_clear as _deferred_clear

                clear_mark = _deferred_clear.clears()
                generation_responses = [
                    *generation_responses, *self._kq_first_now(alone)]
                if not _env_bool("GMLX_SPEC_KEEP_BUFFERS", False):
                    _kq_clear_after_prompt(
                        alone and len(self._generation_batch) > 0,
                        settled_mark=clear_mark,
                    )

            return prompt_responses, generation_responses

        return prompt_responses, generation_responses

    def next(self, **kwargs):
        with mx.stream(self._stream):
            prompt_responses, generation_responses = self._next(**kwargs)
        # gmlx: a uid's settings go with the response that finishes it.
        for r in generation_responses:
            if r.finish_reason is not None:
                self._retire_row(r.uid)
        return prompt_responses, generation_responses

    # gmlx: the generator's per-row store (gmlx.serve.row_sampling).
    def _rows(self):
        return (
            getattr(self, "_row_settings", None),
            getattr(self, "_default_row", None),
            getattr(self, "logprobs_cap", None),
        )

    def _retire_row(self, uid) -> None:
        store = getattr(self, "_row_settings", None)
        if store is not None:
            # gmlx: a spoken reply's record closes with its row.
            _speech_rows.close_row(self, uid)
            store.pop(uid, None)
        # gmlx: a finished row still physical in a round reads as retired,
        # not as a uid that never had settings.
        retired = getattr(self, "_retired_rows", None)
        if retired is None:
            retired = self._retired_rows = set()
        retired.add(uid)


def batch_generate(
    model: nn.Module,
    processor: ProcessorLike,
    images: Union[str, List[str], None] = None,
    audios: Union[str, List[str], None] = None,
    prompts: Optional[List[str]] = None,
    max_tokens: Union[int, List[int]] = 128,
    verbose: bool = False,
    group_by_shape: bool = True,
    track_image_sizes: bool = True,
    videos: Union[str, List[str], None] = None,
    **kwargs: Unpack[GenerateKwargs],
) -> BatchResponse:
    """
    Generate responses for the given batch of prompts with variable-sized images.

    This function implements the transformers-style approach to batching:
    1. Group images with the same shape for efficient batch processing
    2. Process each group as a batch (no padding waste within groups)
    3. Track original image sizes for proper attention masking
    4. Restore results to original batch order

    Key insight: Instead of padding all images to the same spatial dimensions
    (which wastes computation and may hurt accuracy), we group same-sized
    images together so there's zero padding within each group.

    Args:
       model (nn.Module): The language model.
       processor (PreTrainedTokenizer): The tokenizer/processor.
       images (Union[str, List[str]]): Images (paths, URLs, or PIL images).
       audios (Union[str, List[str]]): Audio files.
       videos (Union[str, List[str]]): Video files.
       prompts (List[str]): The input prompts.
       max_tokens (Union[int, List[int]]): Maximum number of output tokens. This
          can be per prompt if a list is provided.
       verbose (bool): If ``True``, print tokens and timing information.
       group_by_shape (bool): If ``True``, group same-shaped images for efficient
          batch processing.
       track_image_sizes (bool): If ``True``, track and return original image sizes.
       kwargs: The remaining options get passed to :obj:`BatchGenerator`.
          See :obj:`BatchGenerator` for more details.

    Returns:
        BatchResponse with generated texts, statistics, and optionally image_sizes.
    """
    from PIL import Image

    from ..utils import process_image

    processor.detokenizer.reset()
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    if audios is not None or videos is not None:
        images = [images] if isinstance(images, str) else images
        audios = [audios] if isinstance(audios, str) else audios
        videos = [videos] if isinstance(videos, str) else videos
        for name, media in (("images", images), ("audios", audios), ("videos", videos)):
            if media is not None and len(media) > len(prompts):
                raise ValueError(
                    f"Received {len(media)} {name} for {len(prompts)} prompts"
                )
        if (
            audios is not None
            and len(audios) > 1
            and not getattr(processor, "supports_multiple_audio", False)
        ):
            raise ValueError(
                f"{type(processor).__name__} does not support batched audio inputs"
            )
        texts, stats = _generate_batch(
            model,
            processor,
            prompts,
            images=images,
            audios=audios,
            videos=videos,
            max_tokens=max_tokens,
            verbose=verbose,
            **kwargs,
        )
        return BatchResponse(texts, stats)

    # Handle single image case
    if isinstance(images, str):
        images = [images]

    # Handle no images case
    if images is None:
        texts, stats = _generate_batch(
            model, processor, prompts, None, max_tokens, verbose, **kwargs
        )
        return BatchResponse(texts, stats)

    # Load and preprocess images
    image_processor = (
        processor.image_processor if hasattr(processor, "image_processor") else None
    )

    processed_images = []
    image_sizes_original = []
    for img in images:
        if isinstance(img, str):
            pil_img = process_image(img, None, image_processor)
        elif isinstance(img, Image.Image):
            pil_img = img
        else:
            pil_img = img
        processed_images.append(pil_img)
        # Track original size
        if hasattr(pil_img, "height"):
            image_sizes_original.append((pil_img.height, pil_img.width))
        else:
            image_sizes_original.append((0, 0))

    # Group images by shape for efficient processing (no padding within groups)
    if group_by_shape and len(processed_images) > 1:
        grouped_images, grouped_indices = group_images_by_shape(processed_images)

        if verbose:
            print(f"[batch_generate] Found {len(grouped_images)} unique image shapes")
    else:
        # Single image or grouping disabled - treat as one group
        shape = (
            (processed_images[0].height, processed_images[0].width)
            if processed_images
            else (0, 0)
        )
        grouped_images = {shape: processed_images}
        grouped_indices = {shape: list(range(len(processed_images)))}

    # Process each shape group
    all_texts = [None] * len(prompts)
    all_image_sizes = [None] * len(prompts)
    total_stats = BatchStats()

    for shape, indices in grouped_indices.items():
        # Get images and prompts for this shape group
        group_images = [processed_images[i] for i in indices]
        group_prompts = [prompts[i] for i in indices]
        group_sizes = [image_sizes_original[i] for i in indices]

        # Handle per-sample max_tokens
        if isinstance(max_tokens, list):
            group_max_tokens = [max_tokens[i] for i in indices]
        else:
            group_max_tokens = max_tokens

        group_kwargs = dict(kwargs)
        logits_processors = group_kwargs.get("logits_processors")
        if logits_processors is not None and isinstance(logits_processors, list):
            if not logits_processors or all(callable(p) for p in logits_processors):
                group_kwargs["logits_processors"] = logits_processors
            else:
                group_kwargs["logits_processors"] = [
                    logits_processors[i] for i in indices
                ]

        # Process the entire group at once (same shape = no padding needed)
        chunk_texts, chunk_stats = _generate_batch(
            model,
            processor,
            group_prompts,
            group_images,
            group_max_tokens,
            **group_kwargs,
        )

        # Store results in original order
        for j, orig_idx in enumerate(indices):
            all_texts[orig_idx] = chunk_texts[j]
            all_image_sizes[orig_idx] = group_sizes[j]

        # Accumulate stats
        total_stats.prompt_tokens += chunk_stats.prompt_tokens
        total_stats.prompt_time += chunk_stats.prompt_time
        total_stats.generation_tokens += chunk_stats.generation_tokens
        total_stats.generation_time += chunk_stats.generation_time

    text_only_indices = list(range(len(processed_images), len(prompts)))
    if text_only_indices:
        group_prompts = [prompts[i] for i in text_only_indices]
        if isinstance(max_tokens, list):
            group_max_tokens = [max_tokens[i] for i in text_only_indices]
        else:
            group_max_tokens = max_tokens

        group_kwargs = dict(kwargs)
        logits_processors = group_kwargs.get("logits_processors")
        if logits_processors is not None and isinstance(logits_processors, list):
            if not logits_processors or all(callable(p) for p in logits_processors):
                group_kwargs["logits_processors"] = logits_processors
            else:
                group_kwargs["logits_processors"] = [
                    logits_processors[i] for i in text_only_indices
                ]

        chunk_texts, chunk_stats = _generate_batch(
            model,
            processor,
            group_prompts,
            None,
            group_max_tokens,
            **group_kwargs,
        )

        for j, orig_idx in enumerate(text_only_indices):
            all_texts[orig_idx] = chunk_texts[j]

        total_stats.prompt_tokens += chunk_stats.prompt_tokens
        total_stats.prompt_time += chunk_stats.prompt_time
        total_stats.generation_tokens += chunk_stats.generation_tokens
        total_stats.generation_time += chunk_stats.generation_time

    mx.clear_cache()

    # Compute final stats
    if total_stats.prompt_time > 0:
        total_stats.prompt_tps = total_stats.prompt_tokens / total_stats.prompt_time
    if total_stats.generation_time > 0:
        total_stats.generation_tps = (
            total_stats.generation_tokens / total_stats.generation_time
        )
    total_stats.peak_memory = mx.get_peak_memory() / 1e9

    if verbose:
        print(f"[batch_generate] Finished processing {len(prompts)} samples")
        print(
            f"[batch_generate] Prompt: {total_stats.prompt_tokens} tokens, {total_stats.prompt_tps:.3f} tokens-per-sec"
        )
        print(
            f"[batch_generate] Generation: {total_stats.generation_tokens} tokens, "
            f"{total_stats.generation_tps:.3f} tokens-per-sec"
        )
        print(f"[batch_generate] Peak memory: {total_stats.peak_memory:.3f} GB")

    response = BatchResponse(all_texts, total_stats)
    if track_image_sizes:
        response.image_sizes = all_image_sizes
    return response


def _clone_or_share_logits_processor(processor):
    if hasattr(processor, "clone"):
        return processor.clone()
    warnings.warn(
        "Sharing logits processor across batch entries because it does not "
        "implement clone(). Stateful logits processors should implement clone() "
        "to avoid shared state across sequences.",
        RuntimeWarning,
        stacklevel=2,
    )
    return processor


def _generate_batch(
    model,
    processor,
    prompts: List[str],
    images: List = None,
    max_tokens: Union[int, List[int]] = 100,
    verbose: bool = False,
    audios: List = None,
    videos: List = None,
    **kwargs,
) -> Tuple[List[str], BatchStats]:

    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    batch_size = len(prompts)
    logits_processors = kwargs.pop("logits_processors", None)

    video_sampling_kwargs = {
        name: kwargs.pop(name)
        for name in ("fps", "nframes", "min_frames", "max_frames", "frame_factor")
        if name in kwargs
    }
    fps = video_sampling_kwargs.setdefault("fps", 1)

    num_images_list = [
        1 if i < (len(images) if images is not None else 0) else 0
        for i in range(len(prompts))
    ]
    formatted_prompts = [
        apply_chat_template(
            processor,
            model.config,
            prompt,
            num_images=num_images_list[i],
            num_audios=1 if audios is not None and i < len(audios) else 0,
            video=videos[i] if videos is not None and i < len(videos) else None,
            fps=(
                fps[i]
                if isinstance(fps, (list, tuple))
                and i < min(len(videos or []), len(fps))
                else 1 if isinstance(fps, (list, tuple)) else fps
            ),
        )
        for i, prompt in enumerate(prompts)
    ]

    add_special_tokens = should_add_special_tokens(model.config.model_type, processor)

    resize_shape = normalize_resize_shape(kwargs.pop("resize_shape", None))
    image_token_index = getattr(model.config, "image_token_index", None)

    inputs = prepare_inputs(
        processor,
        images=images,
        audio=audios,
        videos=videos,
        prompts=formatted_prompts,
        image_token_index=image_token_index,
        resize_shape=resize_shape,
        add_special_tokens=add_special_tokens,
        **video_sampling_kwargs,
        pad_to_uniform_size=False,  # Since images are pre-grouped by shape, they're already uniform size
    )
    input_ids = inputs.get("input_ids", None)
    pixel_values = inputs.get("pixel_values", None)
    mask = inputs.get("attention_mask", None)

    data_kwargs = {
        k: v
        for k, v in inputs.items()
        if k not in ["input_ids", "pixel_values", "attention_mask"]
    }

    embedding_output = model.get_input_embeddings(
        input_ids, pixel_values, mask=mask, **data_kwargs
    )

    gen_kwargs = {
        **data_kwargs,
        **{k: v for k, v in embedding_output.to_dict().items() if v is not None},
    }

    kwargs["prefill_step_size"] = _default_prefill_step_size_for_offload(
        model,
        kwargs.get("prefill_step_size", DEFAULT_PREFILL_STEP_SIZE),
        kwargs.get("draft_model"),
        DEFAULT_PREFILL_STEP_SIZE,
    )
    if kwargs.get("prefill_step_size", DEFAULT_PREFILL_STEP_SIZE) is not None:
        policy_kwargs = dict(gen_kwargs)
        draft_model = kwargs.get("draft_model")
        draft_kind = kwargs.get("draft_kind")
        if draft_model is not None and draft_kind is not None:
            policy_kwargs.update(speculative_prefill_kwargs(draft_kind, draft_model))
        if not _chunked_prefill_enabled(
            model,
            input_ids=input_ids,
            inputs_embeds=embedding_output.inputs_embeds,
            draft_model=draft_model,
            draft_kind=draft_kind,
            prefill_kwargs=policy_kwargs,
        ):
            kwargs.pop("prefill_step_size", None)
            kwargs["prefill_step_size"] = None

    # Use batch_size for prefill and completion to ensure consistent processing
    gen = BatchGenerator(
        model.language_model,
        processor,
        prefill_batch_size=batch_size,
        completion_batch_size=batch_size,
        compute_logprobs=False,
        **kwargs,
    )

    if logits_processors and all(
        callable(processor) for processor in logits_processors
    ):
        logits_processors = [
            [_clone_or_share_logits_processor(p) for p in logits_processors]
            for _ in range(batch_size)
        ]

    prompt_kwargs = _split_prompt_kwargs_per_row(gen_kwargs, batch_size)
    uids = gen.insert(
        input_ids,
        max_tokens,
        prompt_kwargs=prompt_kwargs,
        logits_processors=logits_processors,
        attention_mask=mask,
    )
    results = {uid: [] for uid in uids}

    tic = time.perf_counter()
    while gen.has_work:
        _, generation_responses = gen.next()
        for r in generation_responses:
            if r.finish_reason != "stop":
                results[r.uid].append(r.token)
    total_time = time.perf_counter() - tic

    gen.close()

    detokenizer = processor.detokenizer
    texts = []
    for uid in uids:
        detokenizer.reset()
        for t in results[uid]:
            detokenizer.add_token(t)
        detokenizer.finalize()
        texts.append(detokenizer.text)

    stats = gen.stats()
    stats.generation_time = total_time - stats.prompt_time
    if stats.generation_time > 0:
        stats.generation_tps = stats.generation_tokens / stats.generation_time
    return texts, stats
