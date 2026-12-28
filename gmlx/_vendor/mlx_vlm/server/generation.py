import asyncio  # gmlx: event-loop wakeup bridge for _AsyncBridgeQueue
import gc
import logging
import os
import sys
import time
import weakref  # gmlx: scope pause checks to owning BatchGenerator
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, field
from queue import Empty as QueueEmpty
from queue import Queue
from threading import Event, Lock, Thread
from typing import TYPE_CHECKING, Any, Callable, Generator, List, Optional, Tuple

import mlx.core as mx
from fastapi import HTTPException

from .. import apc as _apc
from .._stream_cleanup import clear_mlx_streams
from ..generate import (  # noqa: F401 - compatibility re-exported by server.__init__
    DEFAULT_KV_GROUP_SIZE,
    DEFAULT_KV_QUANT_SCHEME,
    DEFAULT_MAX_TOKENS,
    DEFAULT_PREFILL_STEP_SIZE,
    DEFAULT_QUANTIZED_KV_START,
    DEFAULT_REPETITION_CONTEXT_SIZE,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    DEFAULT_THINKING_END_TOKEN,
    DEFAULT_THINKING_START_TOKEN,
    DEFAULT_TOP_P,
    BatchGenerator,
    _make_cache,
)
from ..generate.diffusion import (
    is_diffusion_model,
    stream_diffusion_generate_from_kwargs,
)
from ..sample_utils import (
    apply_top_k,
    make_logits_processors,
    make_sampler,
    top_p_sampling,
)
from ..speculative.utils import speculative_stats_since, speculative_stats_snapshot
from ..structured import ThinkingAwareLogitsProcessor
from ..tokenizer_utils import _ServerTokenStreamer, make_streaming_detokenizer
from ..utils import ThinkingBudgetCriteria, load, prepare_inputs, resolve_eos_token_ids
from .runtime import runtime
from gmlx.envflags import env_float
from gmlx.stream.table_hold import pass_submitted as _pass_submitted

if TYPE_CHECKING:
    from gmlx.gen.thinking_budget import ThinkMarkers

logger = logging.getLogger("gmlx._vendor.mlx_vlm.server")

# gmlx: how long the worker waits after a step that queued a request's
# first token, so the client gets it before more Python runs (0: off).
_FIRST_YIELD_S = max(0.0, env_float("GMLX_SERVE_FIRST_YIELD_US", 200.0)) / 1e6

DEFAULT_SPECULATIVE_BATCH_COALESCE_MS = 5.0
DEFAULT_LOG_PROGRESS_INTERVAL = 10
DEFAULT_ENABLE_THINKING = False
METRICS_HISTORY_LIMIT = 100
METRICS_RECENT_LIMIT = 32


class PromptTooLongError(ValueError):
    """Raised when a request exceeds the configured server context budget."""


def _get_draft_block_size_from_env():
    draft_block_size_str = os.environ.get("MLX_VLM_DRAFT_BLOCK_SIZE")
    return int(draft_block_size_str) if draft_block_size_str else None


def _notify_queues(queues, *items):
    for queue in queues:
        for item in items:
            try:
                queue.put(item)
            except Exception:
                break


def _drop_tracebacks(exc):
    """gmlx: detach the frames of ``exc`` and of the exceptions it chains."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        exc.__traceback__ = None
        exc = exc.__cause__ or exc.__context__


def get_prefill_step_size():
    return int(os.environ.get("PREFILL_STEP_SIZE", DEFAULT_PREFILL_STEP_SIZE))


def get_max_num_seqs():
    """Max sequences allowed in the running batch at once (None = unbounded)."""
    raw = os.environ.get("MLX_VLM_MAX_NUM_SEQS", "")
    if not raw:
        return None
    try:
        n = int(raw)
    except ValueError:
        return None
    return n if n > 0 else None


def get_server_max_tokens():
    return int(os.environ.get("MLX_VLM_MAX_TOKENS", DEFAULT_MAX_TOKENS))


def get_token_queue_timeout():
    return runtime.config.token_queue_timeout


def get_speculative_batch_coalesce_s():
    raw = os.environ.get(
        "MLX_VLM_SPEC_BATCH_COALESCE_MS", str(DEFAULT_SPECULATIVE_BATCH_COALESCE_MS)
    )
    try:
        return max(0.0, float(raw)) / 1000.0
    except ValueError:
        return DEFAULT_SPECULATIVE_BATCH_COALESCE_MS / 1000.0


def get_log_progress_interval():
    """Number of decoded tokens between INFO progress messages (0 disables)."""
    raw = os.environ.get(
        "MLX_VLM_LOG_PROGRESS_INTERVAL", str(DEFAULT_LOG_PROGRESS_INTERVAL)
    )
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(
            "Invalid MLX_VLM_LOG_PROGRESS_INTERVAL=%r; falling back to %d.",
            raw,
            DEFAULT_LOG_PROGRESS_INTERVAL,
        )
        return DEFAULT_LOG_PROGRESS_INTERVAL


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
    """Server sampler with stateless target draws for ragged verification."""

    def __init__(
        self,
        *,
        temperature: float,
        top_p: float,
        top_k: int = 0,
        seed: Optional[int],
    ):
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.seed = DEFAULT_SEED if seed is None else int(seed)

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


def get_server_enable_thinking():
    raw = os.environ.get("MLX_VLM_ENABLE_THINKING")
    if raw is None:
        return DEFAULT_ENABLE_THINKING
    return raw.lower() in ("1", "true", "yes", "on")


def get_server_thinking_budget():
    raw = os.environ.get("MLX_VLM_THINKING_BUDGET")
    return None if raw is None else int(raw)


def get_server_thinking_start_token():
    return os.environ.get("MLX_VLM_THINKING_START_TOKEN")


def get_server_thinking_end_token():
    return os.environ.get("MLX_VLM_THINKING_END_TOKEN")


def get_expert_cache_gb():
    raw = os.environ.get("EXPERT_CACHE_GB", "")
    if raw == "":
        return None
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid EXPERT_CACHE_GB=%r; ignoring.", raw)
        return None


def get_quantized_kv_bits():
    # gmlx: treat empty string as unset (split_env masks ambient KV_BITS with "").
    kv_bits = float(os.environ.get("KV_BITS") or 0)
    return kv_bits or None


def get_quantized_kv_split_bits():
    def _read(name):
        raw = os.environ.get(name)
        return float(raw) if raw else None

    return _read("KV_KEY_BITS"), _read("KV_VALUE_BITS")


def get_kv_split_schemes():
    return os.environ.get("KV_KEY_SCHEME"), os.environ.get("KV_VALUE_SCHEME")


def get_kv_group_size():
    return int(os.environ.get("KV_GROUP_SIZE", DEFAULT_KV_GROUP_SIZE))


def get_kv_quant_scheme():
    # gmlx: treat empty string as unset (split_env masks ambient KV_QUANT_SCHEME with "").
    return os.environ.get("KV_QUANT_SCHEME") or DEFAULT_KV_QUANT_SCHEME


def get_max_kv_size(model: str):
    # gmlx: treat empty string as unset (split_env masks ambient MAX_KV_SIZE with "").
    max_kv_tokens = int(os.environ.get("MAX_KV_SIZE") or 0)
    if max_kv_tokens == 0:
        return None
    if get_quantized_kv_bits() is not None:
        logger.warning("Model %s uses QuantizedKVCache; MAX_KV_SIZE is ignored.", model)
        return None
    return max_kv_tokens


def get_configured_context_limit():
    if runtime.config.max_kv_size is not None:
        return runtime.config.max_kv_size or None
    # gmlx: treat empty string as unset (split_env masks ambient MAX_KV_SIZE with "").
    max_kv_tokens = int(os.environ.get("MAX_KV_SIZE") or 0)
    return max_kv_tokens or None


def _count_prompt_tokens(raw_inputs: dict) -> int:
    input_ids = raw_inputs["input_ids"]
    return input_ids.size if hasattr(input_ids, "size") else len(input_ids)


def _check_configured_context_budget(prompt_tokens: int, max_tokens: int):
    context_limit = get_configured_context_limit()
    requested_tokens = prompt_tokens + max(0, int(max_tokens or 0))
    if context_limit is not None and requested_tokens > context_limit:
        raise PromptTooLongError(
            "Request needs "
            f"{requested_tokens} context tokens "
            f"({prompt_tokens} prompt + {max_tokens} max generation), "
            f"but MAX_KV_SIZE is {context_limit}."
        )


def get_quantized_kv_start():
    return int(os.environ.get("QUANTIZED_KV_START", DEFAULT_QUANTIZED_KV_START))


def get_top_logprobs_k():
    """Max per-token top_logprobs honored by the server (0 = disabled).

    Set via TOP_LOGPROBS_K env var. gmlx: 20 by default, vLLM's
    max_logprobs default, and capped at TOP_LOGPROBS_CEILING, 100. When 0,
    requests with top_logprobs>0 still succeed but the top_logprobs list
    stays empty.
    """
    from gmlx.gen.logprobs import TOP_LOGPROBS_CEILING, TOP_LOGPROBS_DEFAULT

    k = int(os.environ.get("TOP_LOGPROBS_K", TOP_LOGPROBS_DEFAULT))
    return max(0, min(k, TOP_LOGPROBS_CEILING))


def _token_window_rate(token_times: List[float], window: int) -> Optional[float]:
    if len(token_times) < 2:
        return None
    subset = token_times[-window:]
    if len(subset) < 2:
        return None
    elapsed = subset[-1] - subset[0]
    if elapsed <= 0:
        return None
    return (len(subset) - 1) / elapsed


def _token_window_rate_first(token_times: List[float], window: int) -> Optional[float]:
    if len(token_times) < 2:
        return None
    subset = token_times[:window]
    if len(subset) < 2:
        return None
    elapsed = subset[-1] - subset[0]
    if elapsed <= 0:
        return None
    return (len(subset) - 1) / elapsed


class ServerMetricsStore:
    """Rolling request metrics and lifetime counters for the server."""

    def __init__(self, history_limit: int = METRICS_HISTORY_LIMIT):
        self.history_limit = history_limit
        self.reset()

    def reset(self):
        self.started_at = time.time()
        self._lock = Lock()
        self._latest: Optional[dict] = None
        self._recent = deque(maxlen=self.history_limit)
        self._requests_started = 0
        self._requests_completed = 0
        self._requests_failed = 0
        self._streaming_requests = 0
        self._in_flight = 0
        self._prompt_tokens_total = 0
        self._completion_tokens_total = 0
        self._generated_tokens_total = 0
        self._request_time_total_s = 0.0
        self._decode_time_total_s = 0.0
        self._last_request_at: Optional[float] = None
        self._last_error: Optional[dict] = None

    def begin_request(self, *, endpoint: str, model: str, stream: bool):
        with self._lock:
            self._requests_started += 1
            self._in_flight += 1
            if stream:
                self._streaming_requests += 1
            in_flight = self._in_flight
        logger.info(
            "Request started: endpoint=%s model=%s stream=%s in_flight=%d",
            endpoint,
            model,
            stream,
            in_flight,
        )

    def record_success(self, envelope: dict):
        payload = dict(envelope)
        with self._lock:
            self._requests_completed += 1
            self._in_flight = max(0, self._in_flight - 1)
            self._latest = payload
            self._recent.append(payload)
            self._last_request_at = payload.get("timestamp_unix")
            self._prompt_tokens_total += int(payload.get("prompt_tokens") or 0)
            self._completion_tokens_total += int(payload.get("completion_tokens") or 0)
            self._generated_tokens_total += int(payload.get("generated_tokens") or 0)
            self._request_time_total_s += float(payload.get("request_elapsed_s") or 0.0)
            self._decode_time_total_s += float(payload.get("decode_elapsed_s") or 0.0)
            in_flight = self._in_flight
        logger.info(
            "Request completed: endpoint=%s model=%s stream=%s backend=%s "
            "prompt_tokens=%d generated_tokens=%d elapsed=%.3fs "
            "prefill=%.1f tok/s decode=%.1f tok/s finish_reason=%s in_flight=%d",
            payload.get("endpoint"),
            payload.get("model"),
            payload.get("stream"),
            payload.get("backend"),
            int(payload.get("prompt_tokens") or 0),
            int(payload.get("generated_tokens") or 0),
            float(payload.get("request_elapsed_s") or 0.0),
            float(payload.get("prefill_tok_s") or 0.0),
            float(payload.get("decode_tok_s") or 0.0),
            payload.get("finish_reason"),
            in_flight,
        )

    def record_failure(self, *, endpoint: str, model: str, stream: bool, error: str):
        with self._lock:
            self._requests_failed += 1
            self._in_flight = max(0, self._in_flight - 1)
            self._last_request_at = time.time()
            self._last_error = {
                "timestamp_unix": self._last_request_at,
                "endpoint": endpoint,
                "model": model,
                "stream": bool(stream),
                "error": error,
            }
            in_flight = self._in_flight
        logger.warning(
            "Request failed: endpoint=%s model=%s stream=%s error=%s in_flight=%d",
            endpoint,
            model,
            stream,
            error,
            in_flight,
        )

    def snapshot(self) -> dict:
        with self._lock:
            latest = dict(self._latest) if self._latest is not None else None
            recent = [dict(item) for item in list(self._recent)[-METRICS_RECENT_LIMIT:]]
            requests_completed = self._requests_completed
            avg_request_time = (
                self._request_time_total_s / requests_completed
                if requests_completed > 0
                else 0.0
            )
            avg_request_tok_s = (
                self._completion_tokens_total / self._request_time_total_s
                if self._request_time_total_s > 0
                else 0.0
            )
            avg_decode_tok_s = (
                self._generated_tokens_total / self._decode_time_total_s
                if self._decode_time_total_s > 0
                else 0.0
            )
            last_error = (
                dict(self._last_error) if self._last_error is not None else None
            )
            last_request_at = self._last_request_at
            return {
                "latest": latest,
                "recent": recent,
                "summary": {
                    "uptime_s": max(0.0, time.time() - self.started_at),
                    "requests_started": self._requests_started,
                    "requests_completed": requests_completed,
                    "requests_failed": self._requests_failed,
                    "streaming_requests": self._streaming_requests,
                    "in_flight": self._in_flight,
                    "prompt_tokens_total": self._prompt_tokens_total,
                    "completion_tokens_total": self._completion_tokens_total,
                    "generated_tokens_total": self._generated_tokens_total,
                    "avg_request_time_s": avg_request_time,
                    "avg_request_tok_s": avg_request_tok_s,
                    "avg_decode_tok_s": avg_decode_tok_s,
                    "last_request_at": last_request_at,
                    "last_error": last_error,
                },
            }


def _prompt_eval_time_from_tps(
    prompt_tokens: int, prompt_tps: Optional[float]
) -> Optional[float]:
    if prompt_tokens <= 0 or prompt_tps is None or prompt_tps <= 0:
        return None
    return prompt_tokens / prompt_tps


def _decode_elapsed_from_metrics(
    token_times: List[float],
    generated_tokens: int,
    generation_tps: Optional[float],
) -> Optional[float]:
    if len(token_times) >= 2:
        elapsed = token_times[-1] - token_times[0]
        if elapsed > 0:
            return elapsed
    if generated_tokens > 0 and generation_tps is not None and generation_tps > 0:
        return generated_tokens / generation_tps
    return None


def _build_metrics_envelope(
    *,
    endpoint: str,
    model: str,
    stream: bool,
    backend: str,
    prompt_tokens: int,
    completion_tokens: int,
    generated_tokens: int,
    request_elapsed_s: float,
    request_started_s: float,
    token_times: Optional[List[float]] = None,
    prompt_tps: Optional[float] = None,
    generation_tps: Optional[float] = None,
    peak_memory_gb: Optional[float] = None,
    finish_reason: Optional[str] = None,
    image_count: int = 0,
    audio_count: int = 0,
    structured_output: bool = False,
    thinking_enabled: bool = False,
    tool_parser: Optional[str] = None,
    tool_calls: bool = False,
) -> dict:
    token_times = token_times or []
    ttft_s = max(0.0, token_times[0] - request_started_s) if token_times else None
    decode_elapsed_s = _decode_elapsed_from_metrics(
        token_times, generated_tokens, generation_tps
    )
    decode_tok_s = None
    if generation_tps is not None and generation_tps > 0:
        decode_tok_s = generation_tps
    elif decode_elapsed_s is not None and decode_elapsed_s > 0 and generated_tokens > 0:
        decode_tok_s = generated_tokens / decode_elapsed_s
    prompt_eval_time_s = _prompt_eval_time_from_tps(prompt_tokens, prompt_tps)
    request_tok_s = (
        completion_tokens / request_elapsed_s if request_elapsed_s > 0 else 0.0
    )
    return {
        "timestamp_unix": time.time(),
        "endpoint": endpoint,
        "model": model,
        "stream": bool(stream),
        "backend": backend,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "generated_tokens": int(generated_tokens),
        "reasoning_tokens": max(0, int(generated_tokens) - int(completion_tokens)),
        "total_tokens": int(prompt_tokens) + int(completion_tokens),
        "prompt_eval_time_s": prompt_eval_time_s,
        "prefill_tok_s": prompt_tps,
        "ttft_s": ttft_s,
        "decode_elapsed_s": decode_elapsed_s,
        "request_elapsed_s": request_elapsed_s,
        "request_tok_s": request_tok_s,
        "decode_tok_s": decode_tok_s,
        "sliding_decode_tok_s_first_32": _token_window_rate_first(token_times, 32),
        "sliding_decode_tok_s_first_64": _token_window_rate_first(token_times, 64),
        "sliding_decode_tok_s_last_32": _token_window_rate(token_times, 32),
        "sliding_decode_tok_s_last_64": _token_window_rate(token_times, 64),
        "peak_memory_gb": peak_memory_gb,
        "finish_reason": finish_reason,
        "image_count": int(image_count),
        "audio_count": int(audio_count),
        "structured_output": bool(structured_output),
        "thinking_enabled": bool(thinking_enabled),
        "tool_parser": tool_parser,
        "tool_calls": bool(tool_calls),
        "apc_enabled": runtime.apc_manager is not None,
    }


def load_model_resources(model_path: str, adapter_path: Optional[str]):
    """
    Loads model, processor, and config based on paths.
    Handles potential loading errors.
    """
    try:
        logger.info("Loading model: %s", model_path)
        if adapter_path:
            logger.info("Loading adapter: %s", adapter_path)
        # Use the load function from utils.py which handles path resolution and loading
        trust_remote_code = (
            os.environ.get("MLX_TRUST_REMOTE_CODE", "false").lower() == "true"
        )
        model, processor = load(
            model_path,
            adapter_path,
            trust_remote_code=trust_remote_code,
            expert_cache_gb=get_expert_cache_gb(),
            max_kv_size=get_configured_context_limit(),
        )
        config = model.config
        logger.info("Model and processor loaded successfully.")
        return model, processor, config
    except Exception as e:
        logger.exception("Error loading model %s: %s", model_path, e)
        raise HTTPException(status_code=400, detail=f"Failed to load model: {e}")


# =============================================================================
# ResponseGenerator - Concurrent Request Handling with Threaded Batching
# =============================================================================


@dataclass
class GenerationArguments:
    """Arguments for a generation request."""

    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    top_k: int = 0
    min_p: float = 0.0
    top_n_sigma: float = 0.0
    p_less: bool = False
    typical_p: float = 1.0
    seed: Optional[int] = None
    logprobs: bool = False
    top_logprobs: int = 0  # gmlx: the request's alternatives per token
    return_sampled_logprobs: bool = False  # gmlx: exact active-sampler logprobs
    repetition_penalty: Optional[float] = None
    repetition_context_size: Optional[int] = DEFAULT_REPETITION_CONTEXT_SIZE
    presence_penalty: Optional[float] = None
    presence_context_size: Optional[int] = None  # gmlx: whole output
    frequency_penalty: Optional[float] = None
    frequency_context_size: Optional[int] = None  # gmlx: whole output
    max_denoising_steps: Optional[int] = None
    block_length: Optional[int] = None
    num_to_transfer: Optional[int] = None
    max_transfer_per_step: Optional[int] = None
    editing_threshold: Optional[float] = None
    max_post_steps: Optional[int] = None
    stability_steps: Optional[int] = None
    diffusion_full_canvas: Optional[bool] = None
    diffusion_min_canvas_length: Optional[int] = None
    diffusion_max_canvas_length: Optional[int] = None
    diffusion_sampler: Optional[str] = None
    threshold: Optional[float] = None
    min_threshold: Optional[float] = None
    logit_bias: Optional[dict] = None
    enable_thinking: bool = DEFAULT_ENABLE_THINKING
    reasoning: Optional[bool] = None
    reasoning_effort: Optional[str] = None
    thinking_budget: Optional[int] = None
    # gmlx: forced ahead of the end marker when the budget runs out.
    thinking_budget_message: Optional[str] = None
    thinking_start_token: Optional[str] = None
    thinking_end_token: Optional[str] = None
    skip_special_tokens: bool = True
    logits_processors: Optional[List[Callable[[mx.array, mx.array], mx.array]]] = None
    # Per-tenant salt for APC. When set, it's mixed into ``extra_hash`` so
    # cached blocks from one tenant can't be reused (or detected via timing)
    # by another. None = no salt = single-tenant behaviour.
    tenant_id: Optional[str] = None

    def diffusion_kwargs(self) -> dict:
        """Diffusion-only generation kwargs explicitly supplied by a request."""
        kw = {}
        for key in (
            "max_denoising_steps",
            "block_length",
            "num_to_transfer",
            "max_transfer_per_step",
            "editing_threshold",
            "max_post_steps",
            "stability_steps",
            "diffusion_full_canvas",
            "diffusion_min_canvas_length",
            "diffusion_max_canvas_length",
            "diffusion_sampler",
            "threshold",
            "min_threshold",
        ):
            value = getattr(self, key)
            if value is not None:
                kw[key] = value
        return kw

    def to_generate_kwargs(self) -> dict:
        """Convert to kwargs dict for generate()/stream_generate()."""
        kw = {
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "top_n_sigma": self.top_n_sigma,
            "p_less": self.p_less,
            "typical_p": self.typical_p,
            "enable_thinking": self.enable_thinking,
        }
        if self.seed is not None:
            kw["seed"] = self.seed
        if self.repetition_penalty is not None:
            kw["repetition_penalty"] = self.repetition_penalty
        if self.repetition_context_size is not None:
            kw["repetition_context_size"] = self.repetition_context_size
        if self.presence_penalty is not None:
            kw["presence_penalty"] = self.presence_penalty
        if self.presence_context_size is not None:
            kw["presence_context_size"] = self.presence_context_size
        if self.frequency_penalty is not None:
            kw["frequency_penalty"] = self.frequency_penalty
        if self.frequency_context_size is not None:
            kw["frequency_context_size"] = self.frequency_context_size
        if self.logit_bias is not None:
            kw["logit_bias"] = self.logit_bias
        if self.thinking_budget is not None:
            kw["thinking_budget"] = self.thinking_budget
        if self.thinking_start_token is not None:
            kw["thinking_start_token"] = self.thinking_start_token
        if self.thinking_end_token is not None:
            kw["thinking_end_token"] = self.thinking_end_token
        if self.logits_processors is not None:
            kw["logits_processors"] = self.logits_processors
        if self.tenant_id is not None:
            kw["apc_tenant"] = self.tenant_id
        kw.update(self.diffusion_kwargs())
        return kw

    def to_template_kwargs(self) -> dict:
        """Convert to kwargs for apply_chat_template()."""
        kw = {"enable_thinking": self.enable_thinking}
        if self.reasoning is not None:
            kw["reasoning"] = self.reasoning
        if self.reasoning_effort is not None:
            kw["reasoning_effort"] = self.reasoning_effort
            # Muse Glimmer's chat template reads the reasoning_strength alias.
            kw["reasoning_strength"] = self.reasoning_effort
        if self.thinking_budget is not None:
            kw["thinking_budget"] = self.thinking_budget
        if self.thinking_start_token is not None:
            kw["thinking_start_token"] = self.thinking_start_token
        if self.thinking_end_token is not None:
            kw["thinking_end_token"] = self.thinking_end_token
        return kw


@dataclass
class GenerationContext:
    """Context returned when a request is queued."""

    uid: int
    prompt_tokens: int
    # gmlx: the ids the worker inserted (chat ``return_token_ids``).
    prompt_ids: Optional[List[int]] = None


@dataclass
class QueuedGenerationRequest:
    """Preprocessed generation request waiting for the GPU worker."""

    rqueue: Queue
    raw_inputs: dict
    prompt_tokens: int
    args: GenerationArguments
    thinking_budget_criteria: Optional[ThinkingBudgetCriteria] = None
    images: Optional[List] = None
    videos: Optional[List] = None
    audio: Optional[List] = None
    apc_semantic_hash: Optional[int] = None
    request_id: Optional[str] = None
    queued_at: float = field(default_factory=time.perf_counter)


@dataclass
class GenerationMetrics:
    """Runtime metrics collected while consuming generation output."""

    token_times: List[float] = field(default_factory=list)
    peak_memory: float = 0.0
    cached_tokens: int = 0
    prompt_tps: Optional[float] = None
    generation_tps: Optional[float] = None
    last_chunk_at: Optional[float] = None
    last_chunk_rate: Optional[float] = None
    generated_tokens: int = 0
    first_chunk_tokens: int = 0
    draft_kind: Optional[str] = None
    draft_rounds: Optional[int] = None
    draft_n_accepted: Optional[int] = None
    draft_n: Optional[int] = None

    def record_chunk(self, chunk) -> Optional[float]:
        now = getattr(chunk, "emitted_at", None) or time.perf_counter()
        token_count = getattr(chunk, "token_count", None)
        if token_count is None:
            generation_tokens = getattr(chunk, "generation_tokens", None)
            token_count = (
                max(0, int(generation_tokens) - self.generated_tokens)
                if generation_tokens is not None
                else 1
            )
        emitted_tokens = max(0, int(token_count or 0))
        self.last_chunk_rate = None
        if emitted_tokens > 0:
            if not self.token_times:
                self.first_chunk_tokens = emitted_tokens
            self.generated_tokens += emitted_tokens
            if self.last_chunk_at is not None and now > self.last_chunk_at:
                self.last_chunk_rate = emitted_tokens / (now - self.last_chunk_at)
            self.last_chunk_at = now
            self.token_times.append(now)
        self.record_result(chunk)
        return self.last_chunk_rate

    @property
    def rate(self) -> Optional[float]:
        if len(self.token_times) < 2:
            return None
        elapsed = self.token_times[-1] - self.token_times[0]
        measured_tokens = self.generated_tokens - self.first_chunk_tokens
        return measured_tokens / elapsed if elapsed > 0 else None

    def record_result(self, result) -> None:
        self.peak_memory = max(
            self.peak_memory, float(getattr(result, "peak_memory", 0.0) or 0.0)
        )
        prompt_tps = getattr(result, "prompt_tps", None)
        if prompt_tps is not None:
            self.prompt_tps = prompt_tps
        generation_tps = getattr(result, "generation_tps", None)
        if generation_tps is not None:
            self.generation_tps = generation_tps
        cached_tokens = getattr(result, "cached_tokens", None)
        if cached_tokens is not None:
            self.cached_tokens = max(self.cached_tokens, int(cached_tokens))
        draft_kind = getattr(result, "draft_kind", None)
        if draft_kind is not None:
            self.draft_kind = draft_kind
        draft_rounds = getattr(result, "draft_rounds", None)
        if draft_rounds is not None:
            self.draft_rounds = int(draft_rounds)
        draft_n_accepted = getattr(result, "draft_n_accepted", None)
        if draft_n_accepted is not None:
            self.draft_n_accepted = int(draft_n_accepted)
        draft_n = getattr(result, "draft_n", None)
        if draft_n is not None:
            self.draft_n = int(draft_n)


@dataclass
class StreamingToken:
    """A single token response during streaming generation.

    Diffusion models stream block-by-block: one StreamingToken per denoised
    block, with ``token_count`` carrying the number of tokens in the block.
    """

    text: str
    token: int
    logprobs: Optional[float]  # gmlx: None when the row wants no logprobs
    finish_reason: Optional[str]
    peak_memory: float = 0.0
    prompt_tps: Optional[float] = None
    generation_tps: Optional[float] = None
    draft_kind: Optional[str] = None
    draft_rounds: Optional[int] = None
    draft_n_accepted: Optional[int] = None
    draft_n: Optional[int] = None
    top_logprobs: Optional[List[Tuple[int, float]]] = None
    cached_tokens: int = 0
    token_count: int = 1
    emitted_at: Optional[float] = None
    # gmlx: a spoken reply's slot. ``speech_kind`` is marker, text, frame
    # or end, and ``audio`` holds the float32 samples the slot adds.
    speech_kind: Optional[str] = None
    audio: Optional[Any] = None
    sampled_logprob: Optional[float] = None  # gmlx: exact sampled log-prob


class _DiffusionBlockEmitter:
    """Incrementally group diffusion results into block streaming tokens."""

    def __init__(self):
        self.block_text: List[str] = []
        self.last_token = 0
        self.emitted_tokens = 0

    def feed(self, result) -> "Generator[StreamingToken, None, None]":
        if result.is_draft:
            return
        if result.text:
            self.block_text.append(result.text)
        if result.token is not None:
            self.last_token = int(result.token)
        if not result.diffusion_block_complete and not result.finish_reason:
            return
        if result.finish_reason or self.block_text:
            token_count = max(result.generation_tokens - self.emitted_tokens, 0)
            self.emitted_tokens = result.generation_tokens
            yield StreamingToken(
                text="".join(self.block_text),
                token=self.last_token,
                logprobs=None,
                finish_reason=result.finish_reason,
                peak_memory=result.peak_memory,
                prompt_tps=result.prompt_tps,
                generation_tps=result.generation_tps,
                cached_tokens=result.cached_tokens,
                token_count=token_count,
            )
            self.block_text = []


def _diffusion_block_chunks(results) -> "Generator[StreamingToken, None, None]":
    """Group diffusion engine results into block-by-block streaming tokens.

    The diffusion engine emits a canvas's tokens right after that canvas
    finishes denoising, followed by a block-boundary marker. Each completed
    block becomes one StreamingToken; the final token carries the finish
    reason (plus any text flushed by detokenizer finalization).
    """
    emitter = _DiffusionBlockEmitter()
    for result in results:
        for chunk in emitter.feed(result):
            yield chunk
            if chunk.finish_reason:
                return


class _AsyncBridgeQueue(Queue):
    """gmlx: stdlib Queue that wakes an asyncio consumer via
    call_soon_threadsafe without per-token asyncio.to_thread bounces."""

    def __init__(self):
        super().__init__()
        self._async_lock = Lock()
        self._loop = None
        self._event = None

    def bind_loop(self, loop):
        with self._async_lock:
            self._loop = loop
            self._event = asyncio.Event()
            if not self.empty():
                self._event.set()
            return self._event

    def put(self, item, block=True, timeout=None):
        super().put(item, block=block, timeout=timeout)
        with self._async_lock:
            loop = self._loop
            event = self._event
        if loop is not None and event is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:
                pass


class _TokenIterator:
    """Closeable iterator over queued tokens for one generation request.

    close() cancels unfinished requests and is safe while another thread is
    blocked in __next__ waiting for the next token.
    """

    def __init__(self, rqueue, uid, cancel_fn, queue_timeout, *, gen_ref=None):
        self._rqueue = rqueue
        self._uid = uid
        self._cancel_fn = cancel_fn
        self._queue_timeout = queue_timeout
        self._gen_ref = gen_ref  # gmlx: weakref to owning BatchGenerator
        self._ended = False
        self._closed = False
        self._lock = Lock()

    def __iter__(self):
        return self

    # gmlx: shared item unwrap and timeout helpers for __next__ and anext.
    def _unwrap_item(self, item):
        if item is None:
            self._ended = True
            return None
        if isinstance(item, Exception):
            self._ended = True
            # gmlx: the local goes, so the raised traceback is no cycle.
            try:
                raise item
            finally:
                item = None
        if getattr(item, "finish_reason", None):
            self._ended = True
        return item

    def _timeout_error(self) -> RuntimeError:
        self.close()
        label = (
            "without a timeout"
            if self._queue_timeout is None
            else f"for {self._queue_timeout:g}s"
        )
        return RuntimeError(
            "Timed out waiting "
            f"{label} for the next generated token. "
            "Increase MLX_VLM_TOKEN_QUEUE_TIMEOUT for long "
            "prefills, or reduce the prompt size."
        )

    def __next__(self):
        if self._ended:
            raise StopIteration
        # gmlx: paused time does not count toward the token queue timeout;
        # re-check closed/ended and get_nowait() first so a row resumed right
        # as the timeout fires is never falsely timed out.
        while True:
            try:
                item = self._rqueue.get(timeout=self._queue_timeout)
                break
            except QueueEmpty as exc:
                if self._ended or self._closed:
                    raise StopIteration from None
                try:
                    item = self._rqueue.get_nowait()
                    break
                except QueueEmpty:
                    pass
                tg = sys.modules.get("gmlx.serve.tick_guard")
                if tg is not None:
                    if self._gen_ref is not None:
                        _gen = self._gen_ref()
                        if _gen is not None and tg.is_paused(self._uid, gen=_gen):
                            continue
                    elif tg.is_paused(self._uid):
                        continue
                # Consumer is stalled or upstream is wedged — treat as cancel.
                raise self._timeout_error() from exc
        try:
            out = self._unwrap_item(item)
        finally:
            item = None
        if out is None:
            raise StopIteration
        return out

    async def anext(self):
        """gmlx: await the next token on the event loop without spawning a
        per-token threadpool call when backed by _AsyncBridgeQueue."""
        if self._ended or self._closed:
            return None
        q = self._rqueue
        if not isinstance(q, _AsyncBridgeQueue):
            def _sync():
                try:
                    return next(self)
                except StopIteration:
                    return None

            return await asyncio.to_thread(_sync)
        loop = asyncio.get_running_loop()
        event = q._event
        if event is None or q._loop is not loop:
            event = q.bind_loop(loop)
        while True:
            try:
                item = q.get_nowait()
                break
            except QueueEmpty:
                event.clear()
                try:
                    item = q.get_nowait()
                    break
                except QueueEmpty:
                    pass
                try:
                    await asyncio.wait_for(event.wait(), timeout=self._queue_timeout)
                except asyncio.TimeoutError as exc:
                    # gmlx: re-check closed/ended and queue before timeout,
                    # and keep waiting while this request is paused for memory.
                    if self._ended or self._closed:
                        return None
                    try:
                        item = q.get_nowait()
                        break
                    except QueueEmpty:
                        pass
                    tg = sys.modules.get("gmlx.serve.tick_guard")
                    if tg is not None:
                        if self._gen_ref is not None:
                            _gen = self._gen_ref()
                            if _gen is not None and tg.is_paused(self._uid, gen=_gen):
                                continue
                        elif tg.is_paused(self._uid):
                            continue
                    raise self._timeout_error() from exc
        try:
            return self._unwrap_item(item)
        finally:
            item = None

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if not self._ended:
            self._cancel_fn(self._uid)

    def __del__(self):
        # Mirror generator semantics: implicit close on GC.
        try:
            self.close()
        except Exception:
            pass


class ResponseGenerator:
    """
    Continuous batching for concurrent requests via a single GPU thread.

    A dedicated thread owns all GPU work (BatchGenerator). FastAPI async
    handlers submit requests to a queue and read tokens back from
    per-request queues. Multiple requests are batched together for
    higher throughput — same pattern as mlx-lm's server.
    """

    def __init__(
        self,
        model_path: str,
        adapter_path: Optional[str] = None,
        vision_cache=None,
        kv_bits=None,
        kv_key_bits=None,
        kv_value_bits=None,
        kv_key_scheme=None,
        kv_value_scheme=None,
        kv_group_size=DEFAULT_KV_GROUP_SIZE,
        kv_quant_scheme=DEFAULT_KV_QUANT_SCHEME,
        quantized_kv_start=DEFAULT_QUANTIZED_KV_START,
        top_logprobs_k=0,
        apc_manager: Optional["_apc.APCManager"] = None,
        draft_model_path: Optional[str] = None,
        draft_kind: Optional[str] = None,
        prefill_step_size: Optional[int] = None,
    ):
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.model = None
        self.processor = None
        self.config = None
        self.stop_tokens = set()
        self.vision_cache = vision_cache
        self.draft_model_path = draft_model_path
        self.draft_kind_override = draft_kind
        self.draft_model = None
        self.kv_bits = kv_bits
        self.kv_key_bits = kv_key_bits
        self.kv_value_bits = kv_value_bits
        self.kv_key_scheme = kv_key_scheme
        self.kv_value_scheme = kv_value_scheme
        self.kv_group_size = kv_group_size
        self.kv_quant_scheme = kv_quant_scheme
        self.quantized_kv_start = quantized_kv_start
        self.top_logprobs_k = top_logprobs_k
        self.apc_manager = apc_manager
        self._prefill_step_pinned = (
            prefill_step_size is not None or "PREFILL_STEP_SIZE" in os.environ
        )
        self.prefill_step_size = (
            get_prefill_step_size()
            if prefill_step_size is None
            else int(prefill_step_size)
        )
        self.apc_mode = None
        self.tokenizer = None
        self.requests: Queue = Queue()
        self._stop = False
        self._ready = Event()
        self._load_error: Optional[Exception] = None
        self._cancelled: set = set()
        self._cancel_lock = Lock()
        # gmlx: cancelled uids ``remove`` refused, and the next engine uid.
        self._kq_unremoved: set = set()
        self._kq_next_uid = 0
        self._tokenizer_lock = Lock()
        # gmlx: requests inside generate() that are not queued yet.
        self._kq_arriving = 0
        self._kq_arriving_lock = Lock()
        self._thread = Thread(target=self._run, daemon=True,
                              name=f"gmlx-generation {model_path}")
        self._thread.start()
        # gmlx: the worker ends before the interpreter finalizes, or MLX's
        # per-thread compile cache crashes the exit (gmlx.serve.exit_join).
        # Its shutdown in _run then runs at every exit that runs atexit
        # (Ctrl-C, and gmlx serve stop's SIGTERM; not a SIGKILL), not only
        # on unload: the held prompt cache stores (block copies into the APC
        # pool) and the APC close, which with a disk tier drains the disk
        # writer's queue, so blocks queued for disk are written before the
        # exit, and without one does nothing. A worker still busy when the
        # join times out is left behind, and the exit can cut those short.
        from gmlx.serve.exit_join import stop_at_exit

        stop_at_exit(self.stop_and_join, self.loading)

    def _effective_prefill_step_size(self) -> int:
        prefill_step_size = getattr(self, "prefill_step_size", None)
        return (
            get_prefill_step_size()
            if prefill_step_size is None
            else int(prefill_step_size)
        )

    def loading(self) -> bool:
        """gmlx: whether the worker is still loading its model."""
        return self._thread.is_alive() and not self._ready.is_set()

    def stop_and_join(self, timeout: float = 10.0) -> bool:
        """Stop the worker and join its thread for up to ``timeout`` s.
        gmlx: returns whether the thread has ended."""
        self._stop = True
        self.requests.put(None)
        from gmlx.serve.exit_join import exiting

        if exiting() and self.loading():
            logger.warning("%s still loading its model at exit; exiting "
                           "without it.", self._thread.name)
            return False
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            # gmlx: at exit the process does not wait for the worker.
            logger.warning(
                "%s not joined after %g s at exit; exiting without it, so "
                "its prompt cache stores and APC disk writes may not "
                "finish." if exiting() else
                "%s still draining in-flight requests after %g s; "
                "letting it finish in the background.",
                self._thread.name,
                timeout,
            )
            return False
        return True

    def wait_until_ready(self, timeout: Optional[float] = None):
        if not self._ready.wait(timeout):
            raise RuntimeError("Timed out waiting for generation thread to load model.")
        if self._load_error is not None:
            raise self._load_error
        return self.model, self.processor, self.config

    def _cancel(self, uid):
        with self._cancel_lock:
            self._cancelled.add(uid)

    def _drain_cancellations(self) -> set:
        with self._cancel_lock:
            pending, self._cancelled = self._cancelled, set()
            return pending

    def _drop_cancelled(self, batch_gen, active: dict):
        """gmlx: drop abandoned requests, and their tick-guard ledger
        entries. A row ``remove`` cannot take out yet (it shares a prompt
        batch, or the allocator refused its removal through every retry)
        is retried each call until it is gone. Returns the engine to keep,
        or None when only abandoned rows were left in it."""
        from gmlx.serve import tick_guard
        from gmlx.serve.row_sampling import live_uids

        unremoved = getattr(self, "_kq_unremoved", None)
        if unremoved is None:
            unremoved = self._kq_unremoved = set()
        cancelled = self._drain_cancellations()
        if batch_gen is None:
            return None
        if unremoved:
            live = live_uids(batch_gen)
            for uid in list(unremoved):
                if uid not in live or tick_guard.remove_row(batch_gen, uid):
                    unremoved.discard(uid)
        for uid in cancelled:
            if uid not in active:
                continue
            # A refusal inside the removal requeues the rows beside it.
            removed = tick_guard.remove_row(batch_gen, uid)
            tick_guard.forget(batch_gen, uid)
            info = active.pop(uid)
            logger.info(
                "Generation cancelled: request=%s generated_tokens=%d",
                info.get("request_id", uid),
                int(info.get("generated_tokens", 0) or 0),
            )
            try:
                info["rqueue"].put(None)
            except Exception:
                pass
            if not removed:
                unremoved.add(uid)
        if not active and unremoved:
            # No request reads the prefill those rows share, and an idle
            # loop never steps it to its end.
            tick_guard.drop_prompt_batch(batch_gen)
            batch_gen.close()
            return None
        return batch_gen

    def _new_batch_gen(self, args, stream):
        """gmlx: build the engine. Its uids continue the previous
        engine's, so a late cancel names no new request."""
        from gmlx.serve.row_sampling import RowSettings

        batch_gen = BatchGenerator(
            self.model.language_model,
            self.processor,
            stop_tokens=self.stop_tokens,
            sampler=self._make_sampler(args),
            kv_bits=self.kv_bits,
            kv_key_bits=getattr(self, "kv_key_bits", None),
            kv_value_bits=getattr(self, "kv_value_bits", None),
            kv_key_scheme=getattr(self, "kv_key_scheme", None),
            kv_value_scheme=getattr(self, "kv_value_scheme", None),
            kv_group_size=self.kv_group_size,
            kv_quant_scheme=self.kv_quant_scheme,
            quantized_kv_start=self.quantized_kv_start,
            compute_logprobs=bool(args.logprobs),
            top_logprobs_k=self.top_logprobs_k if args.logprobs else 0,
            # gmlx: the server cap, whatever the first request.
            # A row whose settings are gone reads the greedy
            # default, not the first request's.
            logprobs_cap=self.top_logprobs_k or 0,
            default_row=RowSettings(),
            stream=stream,
            apc_manager=self.apc_manager,
            draft_model=self.draft_model,
            draft_kind=self.draft_kind,
            draft_block_size=_get_draft_block_size_from_env(),
            greedy_sampling=args.temperature == 0,
            prefill_step_size=self._effective_prefill_step_size(),
            kv_pool=getattr(self, "kv_pool", None),  # gmlx: explicit pool seam
        )
        # gmlx: a requeued row replays its delivered tokens,
        # embedded here as the prompt was.
        batch_gen._kq_embed_text = self._embed_text
        batch_gen.uid_count = getattr(self, "_kq_next_uid", 0)
        # The old engine's uids name no row here.
        self._kq_unremoved = set()
        return batch_gen

    def _initialize_model(self):
        model, processor, config = load_model_resources(
            self.model_path, self.adapter_path
        )

        stop_tokens = set(
            resolve_eos_token_ids(
                getattr(config, "eos_token_id", None),
                getattr(processor, "tokenizer", processor),
            )
        )
        stop_tokens.update(getattr(processor, "additional_eos_token_ids", ()))

        draft_model = None
        draft_kind = self.draft_kind_override or os.environ.get("MLX_VLM_DRAFT_KIND")
        draft_model_path = self.draft_model_path or os.environ.get(
            "MLX_VLM_DRAFT_MODEL"
        )
        if draft_model_path:
            from ..speculative.drafters import (
                load_drafter,
                validate_drafter_compatibility,
            )

            logger.info(
                "Loading speculative drafter (%s): %s",
                draft_kind or "auto",
                draft_model_path,
            )
            draft_model, resolved_kind = load_drafter(draft_model_path, kind=draft_kind)
            if draft_kind is None:
                logger.info("Auto-detected speculative draft kind: %s", resolved_kind)
            elif resolved_kind != draft_kind:
                logger.warning(
                    "Drafter requires draft kind %s; using it instead of %s.",
                    resolved_kind,
                    draft_kind,
                )
            draft_kind = resolved_kind
            try:
                validate_drafter_compatibility(model, draft_model, draft_kind)
            except ValueError as e:
                logger.warning(
                    "Speculative drafter is incompatible with the target model; "
                    "falling back to autoregressive generation: %s",
                    e,
                )
                draft_model = None
                draft_kind = None
            else:
                logger.info("Drafter ready; speculative decoding enabled.")

        self.model = model
        self.processor = processor
        self.config = config
        self.stop_tokens = stop_tokens
        self.draft_model = draft_model
        self.draft_kind = draft_kind
        self.tokenizer = (
            processor.tokenizer if hasattr(processor, "tokenizer") else processor
        )
        self.apc_mode = None
        if self.apc_manager is not None:
            language_model = getattr(model, "language_model", model)
            self.apc_mode = _apc.model_apc_mode(language_model)
        self._adopt_streamed_prefill_step(model)

    def _adopt_streamed_prefill_step(self, model) -> None:
        """A model that streams its experts reads every expert once per
        prefill chunk, so it takes the wider streamed chunk unless a
        step was set."""
        if getattr(self, "_prefill_step_pinned", True):
            return
        from gmlx.stream.expert_streaming import (
            _resolve_prefill_step,
            experts_streamed,
        )

        language_model = getattr(model, "language_model", model)
        if not experts_streamed(model):
            return
        step, defaulted = _resolve_prefill_step(language_model, None)
        if defaulted and step:
            self.prefill_step_size = int(step)
            # A default an arch profile's step replaces, as it replaces
            # the stock one (gmlx.gen.prefill_decay).
            for m in {id(model): model, id(language_model): language_model
                      }.values():
                setattr(m, "_gmlx_adopted_prefill_step", int(step))
            logger.info(
                "streamed model: prefill chunk defaults to %d tokens "
                "(prefill_step_size sets it)", step)

    def _kq_note_arriving(self, n: int) -> None:
        lock = getattr(self, "_kq_arriving_lock", None)
        if lock is None:
            return
        with lock:
            self._kq_arriving += n

    def _kq_prepare_request(self, prompt, images, audio, args, videos):
        """gmlx: generate()'s caller-side work, up to the request it queues."""
        args = args or GenerationArguments(max_tokens=get_server_max_tokens())
        if self.draft_model is not None and args.logits_processors is not None:
            raise ValueError(
                "Structured response_format is not supported with speculative decoding."
            )
        if self.draft_model is not None and args.thinking_budget is not None:
            raise ValueError(
                "thinking_budget is not supported with speculative decoding in the server."
            )
        # gmlx: use async-capable queue for zero-to_thread SSE streaming.
        rqueue: Queue = _AsyncBridgeQueue()
        request_started_at = time.perf_counter()

        # CPU preprocessing and thinking-token resolution share tokenizer state.
        # Keep both on the caller side and serialize them so the GPU worker never
        # races request threads through the mutable fast-tokenizer backend.
        tokenizer_lock = getattr(self, "_tokenizer_lock", None)
        with tokenizer_lock if tokenizer_lock is not None else nullcontext():
            raw_inputs = self._preprocess_request(prompt, images, audio, videos)
            thinking_budget_criteria = self._make_thinking_budget_criteria(
                args, raw_inputs.get("input_ids")
            )
        prompt_tokens = _count_prompt_tokens(raw_inputs)
        _check_configured_context_budget(prompt_tokens, args.max_tokens)

        apc_semantic_hash = None
        if getattr(self, "apc_mode", None) is not None:
            pixel_values = raw_inputs.get("pixel_values")
            image_hash = 0
            if pixel_values is not None:
                image_hash = _apc.hash_image_payload(pixel_values=pixel_values)
            elif images is not None:
                image_hash = _apc.hash_image_payload(image_ref=images)
            apc_semantic_hash = _apc.semantic_extra_hash(
                tenant=getattr(args, "tenant_id", None),
                image_hash=image_hash,
                media={
                    # Encoded clips key by their digests (gmlx native audio).
                    "audio": raw_inputs.get("audio_digests")
                    or raw_inputs.get("input_features"),
                    "video": raw_inputs.get("pixel_values_videos"),
                },
                model=getattr(self.model, "language_model", self.model),
                processor=self.processor,
            )

        request_id = f"{id(rqueue):x}"
        queued_request = QueuedGenerationRequest(
            rqueue=rqueue,
            raw_inputs=raw_inputs,
            prompt_tokens=prompt_tokens,
            args=args,
            thinking_budget_criteria=thinking_budget_criteria,
            images=images,
            videos=videos,
            audio=audio,
            apc_semantic_hash=apc_semantic_hash,
            request_id=request_id,
            queued_at=request_started_at,
        )
        logger.info(
            "Generation queued: request=%s prompt_tokens=%d max_tokens=%d "
            "images=%d audio=%d videos=%d",
            request_id,
            prompt_tokens,
            args.max_tokens,
            len(images or []),
            len(audio or []),
            len(videos or []),
        )
        return queued_request

    def generate(
        self,
        prompt: str,
        images: Optional[List] = None,
        audio: Optional[List] = None,
        args: Optional[GenerationArguments] = None,
        videos: Optional[List] = None,
    ) -> Tuple[GenerationContext, "_TokenIterator"]:
        self.wait_until_ready()
        # gmlx: counted as arriving until it is queued, so an idle worker
        # runs no held store while one is being prepared.
        # Through the class: a stand-in for self runs the same body.
        ResponseGenerator._kq_note_arriving(self, 1)
        try:
            queued_request = ResponseGenerator._kq_prepare_request(
                self, prompt, images, audio, args, videos)
            rqueue = queued_request.rqueue
            self.requests.put(queued_request)
        finally:
            ResponseGenerator._kq_note_arriving(self, -1)

        # Block until the GPU thread sends back the context
        ctx = rqueue.get()
        if isinstance(ctx, Exception):
            # gmlx: the local goes, so the raised traceback is no cycle.
            try:
                raise ctx
            finally:
                ctx = None

        return ctx, _TokenIterator(
            rqueue,
            ctx.uid,
            self._cancel,
            get_token_queue_timeout(),
            gen_ref=getattr(self, "_kq_batch_gen_ref", None),  # gmlx:
        )

    def _cpu_preprocess(self, prompt, images=None, audio=None, videos=None) -> dict:
        """CPU-only: tokenize text, load/resize images. Thread-safe.

        gmlx: a list of token ids is the prompt as sent; no tokenizer runs."""
        # gmlx: a token-id prompt (/v1/completions) reaches the engine as is.
        if isinstance(prompt, list) and not images and not audio and not videos:
            ids = mx.array([[int(t) for t in prompt]], dtype=mx.int32)
            return {"input_ids": ids, "attention_mask": mx.ones(ids.shape, dtype=mx.int32)}
        add_special_tokens = (
            getattr(self.processor, "chat_template", None) is None
            if self.model.config.model_type
            in ["gemma3", "gemma3n", "gemma4", "gemma4_unified"]
            else True
        )
        image_token_index = getattr(self.model.config, "image_token_index", None)
        return prepare_inputs(
            self.processor,
            images=images,
            audio=audio,
            videos=videos,
            prompts=prompt,
            image_token_index=image_token_index,
            add_special_tokens=add_special_tokens,
        )

    def _preprocess_request(self, prompt, images=None, audio=None, videos=None) -> dict:
        if videos is None:
            return self._cpu_preprocess(prompt, images, audio)
        return self._cpu_preprocess(prompt, images, audio, videos)

    # -- internals --

    @staticmethod
    def _request_log_id(request: QueuedGenerationRequest) -> str:
        if request.request_id is None:
            request.request_id = f"{id(request.rqueue):x}"
        return request.request_id

    def _log_prefill_started(
        self, request: QueuedGenerationRequest, *, backend: str
    ) -> dict:
        request_id = self._request_log_id(request)
        now = time.perf_counter()
        logger.info(
            "Prefill started: request=%s backend=%s prompt_tokens=%d "
            "images=%d audio=%d videos=%d",
            request_id,
            backend,
            request.prompt_tokens,
            len(request.images or []),
            len(request.audio or []),
            len(request.videos or []),
        )
        return {
            "request_id": request_id,
            "queued_at": request.queued_at,
            "prefill_started_at": now,
            "prefill_processed": -1,
            "generated_tokens": 0,
            "decode_started_at": None,
            "last_token_at": None,
        }

    def _log_prefill_progress(self, batch_gen, active: dict) -> None:
        """Report each chunked-prefill step without changing generation output."""
        prompt_batch = getattr(batch_gen, "_prompt_batch", None)
        if prompt_batch is None:
            return
        processed_columns = int(
            getattr(prompt_batch, "_processed_prompt_columns", 0) or 0
        )
        remaining = getattr(prompt_batch, "_inputs_embeds", None)
        remaining_columns = (
            int(remaining.shape[1]) if getattr(remaining, "ndim", 0) >= 2 else 0
        )
        total_columns = processed_columns + remaining_columns
        uids = list(getattr(prompt_batch, "uids", []))
        suffix_lengths = list(getattr(prompt_batch, "_suffix_lens", []))
        cached_tokens = list(getattr(prompt_batch, "_cached_tokens_per_row", []))
        left_padding = list(getattr(prompt_batch, "_left_padding_per_row", []))
        right_padding = getattr(prompt_batch, "_right_pad_per_row", None)

        for index, uid in enumerate(uids):
            info = active.get(uid)
            if info is None:
                continue
            suffix_len = (
                int(suffix_lengths[index])
                if index < len(suffix_lengths)
                else total_columns
            )
            cached = int(cached_tokens[index]) if index < len(cached_tokens) else 0
            if right_padding is not None:
                suffix_processed = min(suffix_len, processed_columns)
            else:
                pad = int(left_padding[index]) if index < len(left_padding) else 0
                suffix_processed = min(suffix_len, max(0, processed_columns - pad))
            processed = cached + suffix_processed
            total = cached + suffix_len
            if processed <= int(info.get("prefill_processed", -1)):
                continue
            info["prefill_processed"] = processed
            percent = 100.0 * processed / total if total > 0 else 100.0
            logger.info(
                "Prefill progress: request=%s tokens=%d/%d (%.1f%%)",
                info.get("request_id", uid),
                processed,
                total,
                percent,
            )

    @staticmethod
    def _log_prefill_completed(uid, info: dict, prompt_response) -> None:
        prompt_tokens = int(getattr(prompt_response, "prompt_tokens", 0) or 0)
        cached_tokens = int(getattr(prompt_response, "cached_tokens", 0) or 0)
        prompt_tps = float(getattr(prompt_response, "prompt_tps", 0.0) or 0.0)
        prompt_time = float(getattr(prompt_response, "prompt_time", 0.0) or 0.0)
        if prompt_time <= 0 and prompt_tps > 0:
            prompt_time = prompt_tokens / prompt_tps
        info["prefill_processed"] = prompt_tokens
        logger.info(
            "Prefill completed: request=%s prompt_tokens=%d cached_tokens=%d "
            "elapsed=%.3fs rate=%.1f tok/s",
            info.get("request_id", uid),
            prompt_tokens,
            cached_tokens,
            prompt_time,
            prompt_tps,
        )

    @staticmethod
    def _log_decode_progress(
        uid,
        info: dict,
        *,
        token: int,
        text: str,
        finish_reason: Optional[str],
        token_count: int = 1,
    ) -> float:
        now = time.perf_counter()
        previous_tokens = int(info.get("generated_tokens", 0) or 0)
        emitted_tokens = max(0, int(token_count or 0))
        generated_tokens = previous_tokens + emitted_tokens
        info["generated_tokens"] = generated_tokens
        request_id = info.get("request_id", uid)

        # gmlx: the progress rate is taken since the previous progress line,
        # not over the newest chunk. Speculative rounds deliver several
        # tokens at once and then wait a whole verify, so the chunk rate
        # swings between thousands of tok/s and a fraction of the real rate.
        if emitted_tokens > 0:
            info["last_token_at"] = now

        decode_started_at = info.get("decode_started_at")
        if decode_started_at is None:
            decode_started_at = now
            info["decode_started_at"] = now
            queued_at = float(info.get("queued_at", now) or now)
            logger.info(
                "Decode started: request=%s time_to_first_token=%.3fs",
                request_id,
                max(0.0, now - queued_at),
            )

        elapsed = max(0.0, now - decode_started_at)
        first_chunk_tokens = int(info.get("decode_first_chunk_tokens", 0) or 0)
        if first_chunk_tokens == 0:
            first_chunk_tokens = emitted_tokens
            info["decode_first_chunk_tokens"] = emitted_tokens
        measured_tokens = max(0, generated_tokens - first_chunk_tokens)
        rate = measured_tokens / elapsed if elapsed > 0 else 0.0
        # gmlx: the window opens at the first chunk, then at each progress line.
        mark_tokens, mark_at = info.get("progress_mark") or (
            first_chunk_tokens,
            decode_started_at,
        )
        window = now - mark_at
        window_tokens = generated_tokens - mark_tokens
        progress_rate_text = (
            f"{window_tokens / window:.1f} tok/s"
            if window > 0 and window_tokens > 0
            else "n/a"
        )
        interval = get_log_progress_interval()
        crossed_interval = interval > 0 and (
            generated_tokens // interval > previous_tokens // interval
        )
        if crossed_interval:  # gmlx: the next window starts at this line
            info["progress_mark"] = (generated_tokens, now)
        debug_enabled = logger.isEnabledFor(logging.DEBUG)
        if debug_enabled:
            logger.debug(
                "Decode progress: request=%s generated_tokens=%d elapsed=%.3fs "
                "rate=%s token_number=%d token_id=%s text=%r",
                request_id,
                generated_tokens,
                elapsed,
                progress_rate_text,
                generated_tokens,
                token,
                text,
            )

        if finish_reason is not None:
            logger.info(
                "Decode completed: request=%s generated_tokens=%d elapsed=%.3fs "
                "rate=%.1f tok/s finish_reason=%s",
                request_id,
                generated_tokens,
                elapsed,
                rate,
                finish_reason,
            )
        elif crossed_interval and not debug_enabled:
            logger.info(
                "Decode progress: request=%s generated_tokens=%d elapsed=%.3fs "
                "rate=%s",
                request_id,
                generated_tokens,
                elapsed,
                progress_rate_text,
            )
        return now

    def _make_sampler(self, args: GenerationArguments) -> Optional[Callable]:
        if args.temperature == 0:
            return None
        if args.top_n_sigma > 0:
            return make_sampler(
                temp=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                top_n_sigma=args.top_n_sigma,
            )
        if args.p_less:
            return make_sampler(
                temp=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                p_less=True,
            )
        if args.typical_p < 1.0:
            return make_sampler(
                temp=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                typical_p=args.typical_p,
            )
        return _PositionedTargetSampler(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=args.seed,
        )

    # gmlx: one request's row settings for BatchGenerator.insert. The
    # sampler is built without the seed, which rides in the settings and is
    # registered on this instance for the row's uid.
    def _row_settings(self, args: GenerationArguments):
        import copy

        from gmlx.serve.row_sampling import RowSettings, sampler_key, takes_row_seeds

        seed = getattr(args, "seed", None)
        seedless = copy.copy(args)
        seedless.seed = None
        sampler = self._make_sampler(seedless)
        key = sampler_key(args)
        if sampler is None:
            seed = None
        elif seed is not None and not takes_row_seeds(sampler):
            # A sampler without per-row keys keeps the seed as its base.
            sampler = self._make_sampler(args)
            key = key + (("seed", int(seed)),)
            seed = None
        cap = int(self.top_logprobs_k or 0)
        logprobs = bool(getattr(args, "logprobs", False))
        sampled_logprobs = bool(getattr(args, "return_sampled_logprobs", False))
        top_k = min(int(getattr(args, "top_logprobs", 0) or 0), cap) if logprobs else 0
        # gmlx: the row's adapter scales, salted from the adapters this
        # copy loaded. A missing identity raises into the insert's except.
        lora = getattr(args, "_kq_lora", None)
        if lora is not None:
            from gmlx.serve.lora_request import salted

            lora = salted(lora, getattr(self.model, "gmlx_adapter_identities", None))
        return RowSettings(
            sampler=sampler,
            seed=None if seed is None else int(seed),
            logprobs=logprobs,
            sampled_logprobs=sampled_logprobs,
            top_k=max(0, top_k),
            key=key,
            lora=lora,
            # gmlx: the client capped the reply short (gmlx.serve.short_rows).
            short_lived=bool(getattr(args, "_kq_short_lived", False)),
        )

    def _speech_settings(self, settings, spec, prompt_ids, args):
        """gmlx: ``settings`` with the record of a spoken reply. Raises
        ValueError for a model that does not speak and for an engine that
        speculates, which holds no speaking row."""
        import dataclasses

        from gmlx.serve import speech_rows

        if self.draft_model is not None:
            raise ValueError(
                "speech output does not run on a model served with a drafter"
            )
        record = speech_rows.open_row(
            self.model,
            prompt_ids[-1],
            spec,
            getattr(args, "seed", None),
            end_of_turn=self.stop_tokens,
        )
        return dataclasses.replace(settings, speech=record)

    def _make_logits_processors(
        self, args: GenerationArguments, input_ids: Optional[mx.array] = None
    ) -> List[Callable[[mx.array, mx.array], mx.array]]:
        processors = make_logits_processors(
            args.logit_bias,
            args.repetition_penalty,
            args.repetition_context_size,
            args.presence_penalty,
            args.presence_context_size,
            args.frequency_penalty,
            args.frequency_context_size,
        )
        if args.logits_processors is not None:
            from gmlx.gen.thinking_budget import (
                BARE,
                MAYBE,
                answer_gate_kind,
                has_answer_header,
                prompt_tail_ids,
                request_think_markers,
            )

            request_processors = args.logits_processors
            # gmlx: the gate reads the request's resolved think markers and
            # the prompt state, not args.enable_thinking, which is True on
            # every request that does not turn thinking off at the top
            # level. A model that never writes </think> otherwise never gets
            # its grammar. The budget hook resolved the markers under the
            # tokenizer lock; this takes that value.
            markers = request_think_markers(
                args,
                getattr(self, "processor", None) or self.tokenizer,
                input_ids,
                self.tokenizer,
            ).on_vocab(self.tokenizer)
            if markers.partial:
                # One configured marker: the gate as before, with <think>
                # filling the missing side.
                already_closed = (
                    input_ids is not None
                    and self._prompt_thinking_already_closed(args, input_ids)
                )
                wrap = has_answer_header(args.thinking_start_token) or (
                    args.enable_thinking and not already_closed
                )
                if wrap:
                    request_processors = self._wrap_processors_until_thinking_done(
                        args, request_processors, prompt_tail_ids(input_ids)
                    )
            else:
                start_seq, end_seq = markers.seqs(self.tokenizer)
                cont = getattr(args, "_kq_continue", None)
                kind = answer_gate_kind(
                    markers,
                    start_seq,
                    end_seq,
                    thinking_off=bool(getattr(args, "_kq_thinking_explicit", False))
                    and not args.enable_thinking,
                    continues_content=getattr(cont, "mode", None) == "content",
                )
                if kind != BARE:
                    request_processors = self._wrap_processors_until_thinking_done(
                        args,
                        request_processors,
                        prompt_tail_ids(input_ids),
                        markers=markers,
                        maybe_seq=start_seq if kind == MAYBE else None,
                    )
            processors.extend(request_processors)
        return processors

    def _thinking_token_ids(self, args: GenerationArguments) -> Tuple[int, int]:
        tokenizer = self.tokenizer
        thinking_start_token = args.thinking_start_token or DEFAULT_THINKING_START_TOKEN
        thinking_end_token = args.thinking_end_token or DEFAULT_THINKING_END_TOKEN
        thinking_start_token_id = tokenizer.encode(
            thinking_start_token, add_special_tokens=False
        )[-1]
        thinking_end_token_id = tokenizer.encode(
            thinking_end_token, add_special_tokens=False
        )[-1]
        return thinking_start_token_id, thinking_end_token_id

    def _prompt_has_open_thinking(
        self, args: GenerationArguments, input_ids: mx.array
    ) -> bool:
        if not args.enable_thinking:
            return False
        thinking_start_token_id, thinking_end_token_id = self._thinking_token_ids(args)
        tokens = input_ids.flatten().tolist()
        try:
            last_start = len(tokens) - 1 - tokens[::-1].index(thinking_start_token_id)
        except ValueError:
            return False
        try:
            last_end = len(tokens) - 1 - tokens[::-1].index(thinking_end_token_id)
        except ValueError:
            last_end = -1
        return last_start > last_end

    def _prompt_thinking_already_closed(
        self, args: GenerationArguments, input_ids: mx.array
    ) -> bool:
        if not args.enable_thinking:
            return False
        thinking_start_token_id, thinking_end_token_id = self._thinking_token_ids(args)
        tokens = input_ids.flatten().tolist()
        try:
            last_start = len(tokens) - 1 - tokens[::-1].index(thinking_start_token_id)
        except ValueError:
            return False
        try:
            last_end = len(tokens) - 1 - tokens[::-1].index(thinking_end_token_id)
        except ValueError:
            return False
        return last_end > last_start

    def _wrap_processors_until_thinking_done(
        self,
        args: GenerationArguments,
        processors: List[Callable[[mx.array, mx.array], mx.array]],
        prompt_ids: Optional[List[int]] = None,
        markers: Optional["ThinkMarkers"] = None,
        maybe_seq: Optional[Tuple[int, ...]] = None,
    ) -> List[Callable[[mx.array, mx.array], mx.array]]:
        # gmlx: ``markers`` (resolved think markers) replace the args pair;
        # ``maybe_seq`` is the start marker a reply may open first.
        pair = markers.pair if markers is not None else None
        if pair is not None:
            thinking_start_token, thinking_end_token = pair
        else:
            thinking_start_token = (
                args.thinking_start_token or DEFAULT_THINKING_START_TOKEN
            )
            thinking_end_token = args.thinking_end_token or DEFAULT_THINKING_END_TOKEN
        return [
            ThinkingAwareLogitsProcessor(
                processor=processor,
                tokenizer=self.tokenizer,
                thinking_start_token=thinking_start_token,
                thinking_end_token=thinking_end_token,
                enable_thinking=True,
                prompt_ids=prompt_ids,
                maybe_seq=maybe_seq,
            )
            for processor in processors
        ]

    def _make_thinking_budget_criteria(
        self, args: GenerationArguments, input_ids: mx.array
    ) -> Optional[ThinkingBudgetCriteria]:
        if args.thinking_budget is None:
            return None
        tokenizer = self.tokenizer
        thinking_start_token = args.thinking_start_token or DEFAULT_THINKING_START_TOKEN
        thinking_end_token = args.thinking_end_token or DEFAULT_THINKING_END_TOKEN
        prompt_preopens_thinking = self._prompt_has_open_thinking(args, input_ids)
        return ThinkingBudgetCriteria(
            tokenizer=tokenizer,
            thinking_budget=args.thinking_budget,
            thinking_end_token=thinking_end_token,
            thinking_start_token=thinking_start_token,
            enable_thinking=args.enable_thinking,
            prompt_preopens_thinking=prompt_preopens_thinking,
        )

    def _embed_text(self, ids, row_settings=None) -> dict:
        """gmlx: text embedding fields of ``ids`` under the row's adapter
        scales, for a requeued row's delivered tokens."""
        from gmlx.serve.replay_prompt import embed_text

        return embed_text(self.model, ids, row_settings)

    def _gpu_embed(
        self,
        raw_inputs: dict,
        images=None,
        apc_semantic_hash: Optional[int] = None,
        *,
        row_settings=None,
    ) -> Tuple[mx.array, dict]:
        """GPU-only: run vision encoder if needed. Must run on GPU thread.

        gmlx: ``row_settings`` is the row's ``RowSettings``; its adapter
        scales are published for the embedding call, so a token embedding
        adapter adds its delta at the row's strengths."""
        from gmlx import lora_rows

        input_ids = raw_inputs.get("input_ids")
        pixel_values = raw_inputs.get("pixel_values")
        mask = raw_inputs.get("attention_mask")
        data_kwargs = {
            k: v
            for k, v in raw_inputs.items()
            if k not in ["input_ids", "pixel_values", "attention_mask"]
        }
        # Pass vision cache for image feature caching
        if (
            pixel_values is not None
            and self.vision_cache is not None
            and images is not None
        ):
            data_kwargs["vision_cache"] = self.vision_cache
            data_kwargs["_image_key"] = images

        # gmlx: a model that builds a prompt's rows a chunk at a time hands
        # one request's rows over unbuilt (PromptRows).
        if (getattr(self.model, "builds_prompt_rows", False)
                and getattr(input_ids, "shape", (0,))[0] == 1):
            data_kwargs["prompt_rows"] = True
        # Always call get_input_embeddings — BatchGenerator requires inputs_embeds
        with lora_rows.tuple_scope(lora_rows.row_tuple(row_settings), rows=1):
            embed = self.model.get_input_embeddings(
                input_ids, pixel_values, mask=mask, **data_kwargs
            )
        # Remove cache kwargs before passing to BatchGenerator
        data_kwargs.pop("vision_cache", None)
        data_kwargs.pop("_image_key", None)
        data_kwargs.pop("prompt_rows", None)
        gen_kwargs = {
            **data_kwargs,
            **{k: v for k, v in embed.to_dict().items() if v is not None},
        }
        if apc_semantic_hash is not None:
            gen_kwargs["_apc_semantic_hash"] = apc_semantic_hash
        return input_ids, gen_kwargs

    def _collect_pending_requests(
        self,
        *,
        active: bool,
        capacity: Optional[int] = None,
        idle_timeout: float = 0.1,
        coalesce_s: float = 0.0,
    ):
        """Collect the first queued request, then drain immediately available peers.

        When ``capacity`` is set, admit at most ``capacity`` new requests and leave
        the rest queued (backpressure), so the running batch never exceeds
        ``--max-num-seqs`` concurrent sequences.
        """
        pending = []
        should_stop = False

        def append_item(item):
            nonlocal should_stop
            if item is None:
                if self._stop and not pending:
                    should_stop = True
                return
            pending.append(item)

        def _has_room():
            return capacity is None or len(pending) < capacity

        try:
            if active:
                if _has_room():
                    append_item(self.requests.get_nowait())
            else:
                append_item(self.requests.get(timeout=idle_timeout))
        except QueueEmpty:
            pass

        if pending and coalesce_s > 0:
            time.sleep(coalesce_s)

        while not should_stop and _has_room():
            try:
                append_item(self.requests.get_nowait())
            except QueueEmpty:
                break

        return pending, should_stop

    def _run(self):
        try:
            self._run_impl()
        finally:
            try:
                spec = sys.modules.get("gmlx.spec.speculative")
                if spec is not None and spec.has_held_stores():
                    spec.run_held_stores("shutdown")
            except Exception:
                logger.exception("Error running held stores after generation worker shutdown")
            try:
                # The worker can outlive stop_and_join's timeout. Retire its
                # disk writer only after its final request/store has finished.
                manager = getattr(self, "apc_manager", None)
                if manager is not None:
                    manager.close()
            except Exception:
                logger.exception("Error closing APC after generation worker shutdown")
            try:
                # gmlx: drain and close paged KV pools on the engine thread
                # before thread-local streams and command-buffer caps clear.
                kv_pool = getattr(self, "kv_pool", None)
                if kv_pool is not None:
                    from gmlx.cache.page_pool import iter_pools

                    for _p in iter_pools(kv_pool):
                        _close_fn = getattr(_p, "close", None)
                        if callable(_close_fn):
                            try:
                                _close_fn()
                            except Exception:
                                logger.exception("Error closing paged KV pool")
            finally:
                # gmlx: the thread's own command buffer caps go with it.
                from gmlx.serve.cb_phase import clear_thread

                clear_thread()
                # gmlx: no boundary drops this worker's held tables now.
                from gmlx.stream.table_hold import worker_exited

                worker_exited()
                clear_mlx_streams()

    def _run_impl(self):
        """Single GPU thread: owns BatchGenerator, runs tight next() loop."""
        try:
            self._initialize_model()
        except Exception as e:
            self._load_error = e
            self._ready.set()
            logger.exception("Error loading model in generation thread: %s", e)
            return

        # gmlx: the load registered its own exit hooks (a stream's feeder
        # and prefetcher closes); stopping this worker comes before them.
        from gmlx.serve.exit_join import run_first

        run_first()
        from gmlx.stream.table_hold import at_step_boundary, row_record

        # uid -> {rqueue, tokens, gen_kwargs}
        active: dict = {}

        # gmlx: a reclaim that asks for a table this worker's load holds
        # ends the worker's wait for a request with this. A worker with
        # requests reaches its next boundary without it, and the None
        # would stay queued behind a full batch.
        def wake():
            if not active:
                self.requests.put(None)

        def waiting():
            return not self.requests.empty()

        # Diffusion models cannot run through the AR batch generator.
        diffusion = is_diffusion_model(self.model)
        if not diffusion:
            # gmlx: the pool prices the tables this load holds as room
            # once the model is ready, so a reclaim can drop them from
            # then on.
            at_step_boundary(wake)
        self._ready.set()

        if diffusion:
            self._run_diffusion()
            return

        generation_stream = mx.default_stream(mx.default_device())

        batch_gen = None
        max_num_seqs = get_max_num_seqs()
        # gmlx: an engine with no request in flight is in no decode phase,
        # so another engine's prefill goes back to its own caps.
        from gmlx.serve.cb_phase import idle as cb_idle

        while not (self._stop and not active and self.requests.empty()):
            new_items = []
            try:
                # Poll the request queue — non-blocking when generating, short
                # blocking wait when idle so we don't spin.
                active_batch = bool(active)
                if not active_batch:
                    cb_idle()
                coalesce_s = (
                    get_speculative_batch_coalesce_s()
                    if not active_batch and self.draft_model is not None
                    else 0.0
                )
                capacity = (
                    None if max_num_seqs is None else max(0, max_num_seqs - len(active))
                )
                # gmlx: a held prompt cache store (gmlx.spec.speculative)
                # waits out a short idle grace, for a request on its way.
                # Each worker runs only the stores it held.
                spec = sys.modules.get("gmlx.spec.speculative")
                held = spec is not None and spec.has_held_stores()
                new_items, should_stop = self._collect_pending_requests(
                    active=active_batch,
                    capacity=capacity,
                    coalesce_s=coalesce_s,
                    idle_timeout=spec.held_store_grace_s() if held else 0.1,
                )
                # gmlx: tables this worker's load holds in memory, which a
                # reclaim asked for, are dropped here, between two steps,
                # before a held store keeps the load that asked waiting.
                at_step_boundary(wake)
                # gmlx: flush deferred off-thread paged KV pool evictions while
                # idle so another loaded model can reclaim this model's extents.
                # Routine off-thread release queues drain without GPU syncs.
                kv_pool = getattr(self, "kv_pool", None)
                if kv_pool is not None:
                    from gmlx.cache.page_pool import iter_pools

                    for _p in iter_pools(kv_pool):
                        if callable(
                            getattr(_p, "has_pending_evict", None)
                        ) and _p.has_pending_evict():
                            _p.flush_pending_evict()
                        elif callable(
                            getattr(_p, "has_pending_releases", None)
                        ) and _p.has_pending_releases():
                            _p.drain_releases()
                if (held and not new_items and not active
                        and getattr(self, "_kq_arriving", 0) <= 0):
                    spec.run_held_stores("idle")
                # An idle worker reads the rows a dropped table served
                # into the row cache.
                at_step_boundary(wake, not active and not new_items, waiting)
                if should_stop and not active:
                    break

                # Drop abandoned requests before doing more work.
                batch_gen = self._drop_cancelled(batch_gen, active)

                if new_items and batch_gen is not None and not active:
                    if not batch_gen.has_work:
                        batch_gen.close()
                        batch_gen = None
                        self._kq_batch_gen_ref = None  # gmlx:

                for request in new_items:
                    rqueue = request.rqueue
                    raw_inputs = request.raw_inputs
                    prompt_tokens = request.prompt_tokens
                    args = request.args
                    images = request.images
                    log_state = self._log_prefill_started(
                        request, backend="continuous_batching"
                    )
                    if batch_gen is None:
                        batch_gen = self._new_batch_gen(args, generation_stream)
                        self._kq_batch_gen_ref = weakref.ref(batch_gen)  # gmlx:

                    # gmlx: one RowSettings per request, read by the prompt
                    # embedding and handed to the insert.
                    try:
                        settings = self._row_settings(args)
                    except Exception as e:
                        rqueue.put(e)
                        continue

                    # Vision encoder runs on the GPU thread; text tokenization
                    # already happened on the caller thread.
                    # gmlx: only a media request makes room here, before its
                    # encoder allocates. The prompt batch makes room for text.
                    coordinator = getattr(batch_gen, "apc", None)
                    if coordinator is not None and (
                        request.images or request.videos or request.audio
                    ):
                        coordinator.prepare_prefill(
                            prompt_tokens,
                            prefill_step_size=self._effective_prefill_step_size(),
                        )
                    # gmlx: a missed adapter publish fails its own request.
                    from gmlx import lora_rows

                    try:
                        input_ids, gen_kwargs = self._gpu_embed(
                            raw_inputs,
                            images,
                            apc_semantic_hash=request.apc_semantic_hash,
                            row_settings=settings,
                        )
                    except lora_rows.LoraRowsError as e:
                        rqueue.put(e)
                        continue
                    has_embeds = bool(gen_kwargs.get("inputs_embeds") is not None)
                    # Preserve tenant isolation for manually queued requests
                    # that predate server-side semantic hash computation.
                    if request.apc_semantic_hash is None and getattr(
                        args, "tenant_id", None
                    ):
                        gen_kwargs["_apc_tenant"] = args.tenant_id

                    # Drain pending text-only prompts before inserting an
                    # embed-bearing request — multi-row PromptProcessingBatch
                    # admission expects all rows to carry inputs_embeds (the
                    # mixed APC path concatenates them per-row).
                    if has_embeds and any(
                        not (s[3] and s[3].get("inputs_embeds") is not None)
                        for s in batch_gen.unprocessed_prompts
                    ):
                        self._flush(batch_gen, active)

                    try:
                        thinking_budget_criteria = request.thinking_budget_criteria
                        prompt_ids = input_ids.squeeze(0).tolist()
                        # gmlx: a spoken reply's record rides the row's
                        # settings. Its mode marker is forced as the first
                        # token and belongs to the prompt, so the budget
                        # gets one more.
                        max_tokens = args.max_tokens
                        speech_spec = getattr(args, "_kq_speech", None)
                        if speech_spec is not None:
                            settings = self._speech_settings(
                                settings, speech_spec, prompt_ids, args
                            )
                            if max_tokens is not None:
                                max_tokens = max_tokens + 1
                        # gmlx: a held store this prompt can use lands
                        # before its lookup.
                        spec = sys.modules.get("gmlx.spec.speculative")
                        if spec is not None and spec.has_held_stores():
                            spec.run_held_stores_for(prompt_ids)
                        (uid,) = batch_gen.insert(
                            [prompt_ids],
                            max_tokens=max_tokens,
                            prompt_kwargs=[gen_kwargs],
                            logits_processors=[
                                self._make_logits_processors(args, input_ids)
                            ],
                            thinking_budget_criteria=[thinking_budget_criteria],
                            # gmlx: the request's own sampler and logprobs.
                            row_settings=[settings],
                        )
                    except Exception as e:
                        rqueue.put(e)
                        continue
                    # gmlx: the next engine numbers on from here.
                    self._kq_next_uid = batch_gen.uid_count

                    rqueue.put(
                        GenerationContext(
                            uid=uid, prompt_tokens=prompt_tokens, prompt_ids=prompt_ids
                        )
                    )
                    # gmlx: the tokens of a request a held table serves
                    # (table_hold.row_record), or None.
                    rows = row_record(prompt_ids)
                    prompt_ids = None
                    active[uid] = {
                        "rqueue": rqueue,
                        "streamer": _ServerTokenStreamer(
                            self.tokenizer,
                            make_streaming_detokenizer(self.processor),
                        ),
                        "gen_kwargs": gen_kwargs if has_embeds else None,
                        "prompt_tps": None,
                        "cached_tokens": 0,
                        "spec_snapshot": (
                            speculative_stats_snapshot(self.draft_model)
                            if self.draft_model is not None
                            else None
                        ),
                        "kq_rows": rows,
                        **log_state,
                    }

                # gmlx: the loop variables would keep the last request's
                # inputs (images, audio rows) alive until the next request.
                request = raw_inputs = images = input_ids = gen_kwargs = None
                settings = None

                if not active or batch_gen is None:
                    continue

                self._step(batch_gen, active)

            except Exception as e:
                logger.exception("Error in generation thread")
                # gmlx: every waiting request gets this exception. Its frames
                # hold the failed batch, so they go before it is shared.
                _drop_tracebacks(e)
                error_queues = {
                    id(info["rqueue"]): info["rqueue"] for info in active.values()
                }
                error_queues.update(
                    {id(request.rqueue): request.rqueue for request in new_items}
                )
                _notify_queues(error_queues.values(), e, None)
                active.clear()
                # gmlx: release active prompt and decode caches on batch failure.
                if batch_gen is not None and callable(
                    getattr(batch_gen, "close", None)
                ):
                    try:
                        batch_gen.close()
                    except Exception:
                        logger.debug(
                            "batch_gen close failed during error cleanup",
                            exc_info=True,
                        )
                batch_gen = None
                gc.collect()
                mx.clear_cache()

        if batch_gen is not None and callable(getattr(batch_gen, "close", None)):
            batch_gen.close()

    def _run_diffusion(self):
        """GPU thread loop for diffusion models.

        Diffusion generation runs one request at a time (batch size 1).
        Output streams back block-by-block: one queue item per denoised
        block, plus a final item carrying the finish reason. Non-streaming
        endpoints aggregate the same items into a single response.
        """
        uid_counter = 0
        cancelled: set = set()
        while not self._stop:
            try:
                new_items, should_stop = self._collect_pending_requests(active=False)
                if should_stop:
                    break
                cancelled |= self._drain_cancellations()
                for request in new_items:
                    rqueue = request.rqueue
                    raw_inputs = request.raw_inputs
                    prompt_tokens = request.prompt_tokens
                    args = request.args
                    log_state = self._log_prefill_started(request, backend="diffusion")
                    uid_counter += 1
                    uid = uid_counter
                    rqueue.put(GenerationContext(uid=uid, prompt_tokens=prompt_tokens))
                    try:
                        self._generate_diffusion(
                            uid,
                            rqueue,
                            raw_inputs,
                            args,
                            cancelled,
                            log_state,
                            apc_semantic_hash=request.apc_semantic_hash,
                        )
                        rqueue.put(None)
                    except Exception as e:
                        logger.exception("Error in diffusion generation")
                        try:
                            rqueue.put(e)
                            rqueue.put(None)
                        except Exception:
                            pass
                    mx.clear_cache()
            except Exception:
                logger.exception("Error in diffusion generation thread")
                gc.collect()
                mx.clear_cache()

    def _generate_diffusion(
        self,
        uid,
        rqueue,
        raw_inputs,
        args,
        cancelled,
        log_state=None,
        apc_semantic_hash=None,
    ):
        log_state = log_state or {"request_id": uid, "generated_tokens": 0}
        input_ids = raw_inputs.get("input_ids")
        if input_ids is not None and input_ids.ndim == 1:
            input_ids = input_ids[None]
        tokenizer = self.tokenizer
        if hasattr(tokenizer, "stopping_criteria"):
            tokenizer.stopping_criteria.reset(self.config.eos_token_id)
        skip_special_token_ids = (
            set(getattr(tokenizer, "all_special_ids", None) or [])
            if args.skip_special_tokens
            else set()
        )

        stream_kwargs = {
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "mm_token_type_ids": raw_inputs.get("mm_token_type_ids"),
        }
        prefill_step_size = self._effective_prefill_step_size()
        if prefill_step_size > 0:
            stream_kwargs["prefill_step_size"] = prefill_step_size
        if args.seed is not None:
            stream_kwargs["seed"] = args.seed
        if args.logits_processors is not None:
            stream_kwargs["logits_processors"] = args.logits_processors
        stream_kwargs.update(args.diffusion_kwargs())
        if self.apc_manager is not None and self.apc_mode is not None:
            stream_kwargs["_apc_manager"] = self.apc_manager
            stream_kwargs["_apc_semantic_hash"] = int(apc_semantic_hash or 0)

        emitter = _DiffusionBlockEmitter()
        prefill_logged = False

        def on_result(result):
            nonlocal prefill_logged
            if not prefill_logged and getattr(result, "prompt_tps", None) is not None:
                prompt_tps = float(result.prompt_tps or 0.0)
                prompt_tokens = int(getattr(result, "prompt_tokens", 0) or 0)
                logger.info(
                    "Prefill completed: request=%s prompt_tokens=%d cached_tokens=%d "
                    "elapsed=%.3fs rate=%.1f tok/s",
                    log_state.get("request_id", uid),
                    prompt_tokens,
                    int(getattr(result, "cached_tokens", 0) or 0),
                    prompt_tokens / prompt_tps if prompt_tps > 0 else 0.0,
                    prompt_tps,
                )
                prefill_logged = True
            for chunk in emitter.feed(result):
                chunk.emitted_at = self._log_decode_progress(
                    uid,
                    log_state,
                    token=chunk.token,
                    text=chunk.text,
                    finish_reason=chunk.finish_reason,
                    token_count=chunk.token_count,
                )
                rqueue.put(chunk)
                if chunk.finish_reason:
                    return False
            cancelled.update(self._drain_cancellations())
            if uid in cancelled:
                cancelled.discard(uid)
                return False
            return True

        results = stream_diffusion_generate_from_kwargs(
            self.model,
            self.processor,
            tokenizer,
            input_ids,
            raw_inputs.get("pixel_values"),
            raw_inputs.get("attention_mask"),
            skip_special_token_ids,
            stream_kwargs,
            skip_special_tokens=args.skip_special_tokens,
            on_result=on_result,
        )
        try:
            for _ in results:
                pass
        finally:
            results.close()

    def _step(self, batch_gen, active, gen_kwargs=None):
        """One batch generation step: prefill + decode."""
        # gmlx: numbered for the held store rule below.
        step = getattr(self, "_kq_step_no", 0) + 1
        self._kq_step_no = step
        spec = sys.modules.get("gmlx.spec.speculative")
        if spec is not None:
            spec.begin_step()
        try:
            # gmlx: through the class, so a caller that passes a stand-in
            # for self (the engine thread tests do) runs the same body.
            # Mark concurrent engine steps in memory.peaks so another model's
            # prefill chunk discards any overlapping process-wide peak.
            peaks = sys.modules.get("gmlx.memory.peaks")
            if peaks is not None:
                _scope_owner = (
                    getattr(batch_gen, "model", None)
                    or getattr(self, "model", None)
                    or self
                )
                with peaks.gpu_work_scope(_scope_owner, "serve_step"):
                    ResponseGenerator._step_body(self, batch_gen, active, gen_kwargs)
            else:
                ResponseGenerator._step_body(self, batch_gen, active, gen_kwargs)
        finally:
            # gmlx: work the step left for after its responses, and a
            # request's close and prompt cache store deferred past its last
            # token (GMLX_SPEC_RETIRE_AFTER_FINAL), run here, once the
            # step's responses are queued and before the worker takes
            # anything else.
            spec = sys.modules.get("gmlx.spec.speculative")
            # A first token this step queued goes out to its client before
            # the worker runs more Python (GMLX_SERVE_FIRST_YIELD_US).
            yielded = bool(_FIRST_YIELD_S) and any(
                info.get("kq_first_step") == step for info in active.values()
            )
            if yielded:
                time.sleep(_FIRST_YIELD_S)
            if spec is not None:
                spec.run_step_end(yielded)
            # A held store runs a step after every row's first token, so
            # the first token goes out before it.
            if (spec is not None and spec.has_held_stores() and active
                    and all(info.get("kq_first_step", step) < step
                            for info in active.values())):
                spec.run_held_stores("decode")

    def _step_body(self, batch_gen, active, gen_kwargs=None):
        kwargs = gen_kwargs or {}
        prompt_responses, responses = batch_gen.next(**kwargs)
        # gmlx: every pass the step built is evaluated or submitted (a
        # speculative round syncs its verify, and the rows of the verifies
        # built ahead are kept where a drop evaluates them), so the stores
        # its end runs may drop a held table, as between two steps.
        _pass_submitted()
        self._log_prefill_progress(batch_gen, active)
        for prompt_response in prompt_responses:
            if prompt_response.uid in active:
                info = active[prompt_response.uid]
                info["prompt_tps"] = prompt_response.prompt_tps
                info["cached_tokens"] = getattr(prompt_response, "cached_tokens", 0)
                self._log_prefill_completed(prompt_response.uid, info, prompt_response)
        if not responses:
            return

        for r in responses:
            if r.uid not in active:
                continue

            info = active[r.uid]
            rqueue = info["rqueue"]

            tok = r.token
            token_count = 0 if tok is None else 1
            # gmlx: a spoken reply's marker, frames and steering tokens
            # write no text. A finish still flushes the text held back.
            speech = getattr(r, "speech", None)
            if tok is None:
                text = info["streamer"].finalize()
                tok = 0
            elif speech is not None and speech.quiet:
                tok = tok.item() if hasattr(tok, "item") else tok
                text = (
                    ""
                    if r.finish_reason is None
                    else self._stream_text(info, tok, "stop")
                )
            elif hasattr(tok, "item"):
                tok = tok.item()
                text = self._stream_text(info, tok, r.finish_reason)
            else:
                text = self._stream_text(info, tok, r.finish_reason)

            lp = r.token_logprob
            rows = info.get("kq_rows")
            if rows is not None and token_count:
                rows.append(tok)

            emitted_at = self._log_decode_progress(
                r.uid,
                info,
                token=tok,
                text=text,
                finish_reason=r.finish_reason,
                token_count=token_count,
            )

            draft_rounds = draft_accepted = draft_total = None
            request_draft_kind = None
            if r.finish_reason is not None and info.get("spec_snapshot") is not None:
                draft_rounds, draft_accepted, draft_total = speculative_stats_since(
                    self.draft_model, info["spec_snapshot"]
                )
                if draft_rounds is not None:
                    request_draft_kind = self.draft_kind

            rqueue.put(
                StreamingToken(
                    text=text,
                    token=tok,
                    logprobs=lp,
                    finish_reason=r.finish_reason,
                    peak_memory=mx.get_peak_memory() / 1e9 if r.finish_reason else 0,
                    prompt_tps=info.get("prompt_tps"),
                    draft_kind=request_draft_kind,
                    draft_rounds=draft_rounds,
                    draft_n_accepted=draft_accepted,
                    draft_n=draft_total,
                    top_logprobs=getattr(r, "top_logprobs", None),
                    cached_tokens=info.get("cached_tokens", 0),
                    token_count=token_count,
                    emitted_at=emitted_at,
                    speech_kind=None if speech is None else speech.kind,
                    audio=None if speech is None else speech.audio,
                    sampled_logprob=getattr(r, "sampled_logprob", None),  # gmlx
                )
            )
            # gmlx: the step of the row's first token (_step).
            if token_count and "kq_first_step" not in info:
                info["kq_first_step"] = getattr(self, "_kq_step_no", 0)

            if r.finish_reason is not None:
                rqueue.put(None)
                del active[r.uid]
                if rows is not None:
                    from gmlx.stream.table_hold import row_record_done

                    row_record_done(rows)

    def _stream_text(self, info: dict, token: int, finish_reason: Optional[str]) -> str:
        """Convert one generated token into a streaming text segment."""
        return info["streamer"].advance(token, finish_reason)

    def _flush(self, batch_gen, active):
        """Drain all pending text-only prompts before inserting an image request."""
        # gmlx: a step boundary after each step, as the worker loop has
        # between its steps: the tables a reclaim asked for drop there, and
        # the next step's governor tick, which may wait for another
        # model's prompt cache lock, waits between two passes.
        from gmlx.stream.table_hold import at_step_boundary

        while batch_gen.has_pending_prompts:
            self._step(batch_gen, active)
            at_step_boundary()

    def validate_context_budget(
        self,
        prompt: str,
        images: Optional[List] = None,
        audio: Optional[List] = None,
        args: Optional[GenerationArguments] = None,
        videos: Optional[List] = None,
    ):
        """Validate request size before opening a streaming response."""
        if get_configured_context_limit() is None:
            return
        self.wait_until_ready()
        args = args or GenerationArguments(max_tokens=get_server_max_tokens())
        raw_inputs = self._preprocess_request(prompt, images, audio, videos)
        _check_configured_context_budget(
            _count_prompt_tokens(raw_inputs), args.max_tokens
        )
