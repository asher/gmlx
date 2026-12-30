"""API-contract patches on the generation routes: a per-request warning
for parameters the server accepts but never reads (the request schemas are
``extra="allow"``, so unknown fields ride along silently), and server-side
enforcement of ``tool_choice: "none"`` (drop the tools before the chat
template ever sees them). ``required``/named tool_choice can't be enforced
without per-template grammars, so a request that asked for a forced call and
got none back logs one warning instead. Context-overflow errors use the
wording agent clients match to compact and retry, and the context limit
follows the requested model's ``max_kv_size``."""

from __future__ import annotations

import functools
import importlib
import logging
import os

import gmlx.serve.bridge_vlm as serving
from gmlx.gen.logprobs import TOP_LOGPROBS_CEILING, TOP_LOGPROBS_DEFAULT
from gmlx.systemone.extensions import GMLX_EXTENSIONS
from gmlx.systemone.schema import JEV_EXTENSIONS
from gmlx.upstream.patching import link, under, wrapped_with

from ._common import _CHAT_PATHS, _error_content, _wrap_post_routes

_log = logging.getLogger(__name__)

_API_CONTRACT_FLAG = "_kq_gguf_api_contract"

_RESPONSES_PATHS = ("/responses", "/v1/responses")
_MESSAGES_PATHS = ("/messages", "/v1/messages")
_COUNT_TOKENS_PATHS = ("/messages/count_tokens", "/v1/messages/count_tokens")
_INPUT_TOKENS_PATHS = ("/responses/input_tokens", "/v1/responses/input_tokens")


# Consumed-parameter sets, one per dialect. "Consumed" means some code path
# actually reads the field off the request: the stock handler, the
# shape-agnostic ``_build_gen_args`` (getattr-based, so it reads these off any
# request object), or a gmlx server patch. A set-but-unlisted field draws the
# one-line warning below. The docs/api.md "Parameter support" table
# is derived from these sets, and tests/serve/test_api_contract.py cross-checks
# both (and fails when an upstream schema grows a field not classified here),
# so update table, test, and set together.

# mlx_vlm.server.app._build_gen_args + _extract_response_format_schema:
# every field read there via getattr/_request_field_or_default.
_GEN_ARGS_CONSUMED = frozenset({
    "max_tokens", "max_output_tokens", "temperature", "top_p", "top_k",
    "min_p", "top_n_sigma", "p_less", "typical_p",
    "seed", "logprobs", "top_logprobs", "repetition_penalty",
    "repetition_context_size", "presence_penalty", "presence_context_size",
    "frequency_penalty", "frequency_context_size", "logit_bias",
    "enable_thinking", "thinking_budget", "thinking_start_token",
    "thinking_end_token", "response_format", "text",
    # standard reasoning control (mapped onto enable_thinking upstream)
    "reasoning", "reasoning_effort",
    # masked-diffusion knobs (read for every request shape)
    "max_denoising_steps", "block_length", "num_to_transfer",
    "max_transfer_per_step", "editing_threshold", "max_post_steps",
    "stability_steps", "diffusion_full_canvas",
    "diffusion_min_canvas_length", "diffusion_max_canvas_length",
    "diffusion_sampler", "threshold", "min_threshold",
})

# gmlx server patches (stop resolver, profile capture, template kwargs,
# XTC, the thinking-budget fields) read these off every generation request.
_GMLX_CONSUMED = frozenset({
    "profile", "chat_template_kwargs", "xtc_probability", "xtc_threshold",
    # z.ai / GLM API spelling of the thinking switch: {"type": "enabled"|"disabled"}
    "thinking",
    # Per-request adapter and control-vector strengths (lora_request.py): the
    # gmlx spellings, by path or file name, and llama-server's lora by index.
    "adapters", "lora", "control_vectors",
    # the budget message, and llama-server's names for the two budget fields
    "thinking_budget_message", "reasoning_budget_tokens",
    "reasoning_budget_message",
    # tokenizer-agnostic bias rules, DRY repetition penalty, and thinking steering
    "bias_rules", "text_bias",
    "dry_multiplier", "dry_base", "dry_allowed_length",
    "dry_penalty_last_n", "dry_sequence_breakers",
    "thinking_loop_damping", "thinking_soft_budget",
})

# /v1/chat/completions (openai.py chat_completions_endpoint + the gmlx stop
# filter). ``tool_choice`` is consumed here: "none" is enforced below, other
# values are documented as template-dependent. ``timings_per_token`` is the
# per-chunk stream-timings switch (install_stream_timings). ``tool_parser``
# is the parser override each of the three stock handlers passes to
# ``_infer_tool_parser_from_processor``.
CHAT_CONSUMED = _GEN_ARGS_CONSUMED | _GMLX_CONSUMED | frozenset({
    "model", "messages", "stream", "stream_options", "adapter_path",
    "resize_shape", "tools", "tool_choice", "tool_parser",
    "stop", "timings_per_token", "return_tokens_as_token_ids", "return_token_ids",
    "n", "return_sampled_logprobs",
    # OpenAI's chat spelling of the output cap (sampling.py alias transform)
    "max_completion_tokens",
    # Word timestamps on a model that hears audio (word_timestamps.py).
    "mm_processor_kwargs", "timestamp_granularities",
    # Assistant prefill (prefill.py).
    "continue_final_message", "add_generation_prompt",
    # Audio output on a model that speaks (speech_chat.py).
    "modalities", "audio",
})

# /v1/responses (openai.py responses_endpoint). No ``stop`` here: the gmlx
# stop filter wraps only the chat routes, so a Responses ``stop`` is unread.
# ``logprobs`` and ``top_logprobs`` are excluded: _build_gen_args reads them,
# but the Responses shape never returns logprobs, so setting them changes
# nothing observable.
_LOGPROB_FIELDS = frozenset({"logprobs", "top_logprobs"})
RESPONSES_CONSUMED = (_GEN_ARGS_CONSUMED - _LOGPROB_FIELDS) | _GMLX_CONSUMED \
    | frozenset({
        "model", "input", "instructions", "previous_response_id", "tools",
        "tool_choice", "tool_parser", "store", "stream", "adapter_path",
    })

# /v1/messages (anthropic.py). ``output_config`` is consumed (its
# ``json_schema`` format maps onto ``response_format``); ``metadata`` is
# declared on the schema but never read, so it warns. ``logprobs`` excluded
# for the same reason as on /v1/responses.
ANTHROPIC_CONSUMED = (_GEN_ARGS_CONSUMED - _LOGPROB_FIELDS) | _GMLX_CONSUMED \
    | frozenset({
        "model", "messages", "system", "stream", "stop_sequences", "tools",
        "tool_choice", "tool_parser", "thinking", "output_config",
        "adapter_path",
    })

# /v1/completions (gmlx's own route, server_patches/completions.py).
# ``logprobs`` is the completions integer, read by the route; the chat
# ``top_logprobs`` is unread there, so it warns.
COMPLETIONS_CONSUMED = (
    (_GEN_ARGS_CONSUMED - _LOGPROB_FIELDS) | _GMLX_CONSUMED | frozenset({
        "model", "prompt", "stream", "stream_options", "stop",
        "echo", "suffix", "n", "best_of", "logprobs",
        "return_tokens_as_token_ids", "return_token_ids",
        "return_sampled_logprobs", "add_special_tokens",
    })
)


SYSTEMONE_CONSUMED = frozenset({
    "model", "state", "questions", "seed", "images", "profile",
    "adapters", "lora", "control_vectors",
}) | frozenset(JEV_EXTENSIONS) | frozenset(GMLX_EXTENSIONS)


# The image routes (patches/images.py). The gmlx extensions follow the
# OpenAI fields; ``image[]`` is how openai-python names several uploads.
IMAGES_GENERATIONS_CONSUMED = frozenset({
    "prompt", "model", "n", "size", "quality", "background",
    "output_format", "output_compression", "response_format", "stream",
    "partial_images", "negative_prompt", "steps", "seed", "guidance",
    "sampler", "scheduler", "adapters", "prompt_upsampling", "int8",
    "sigmas",
})
IMAGES_EDITS_CONSUMED = IMAGES_GENERATIONS_CONSUMED | frozenset({
    "image", "image[]", "images", "mask", "strength",
})
IMAGES_VARIATIONS_CONSUMED = IMAGES_GENERATIONS_CONSUMED | frozenset({
    "image", "strength",
})


def warn_ignored_fields(path: str, ignored) -> None:
    """One warning line naming the set-but-unread request fields."""
    ignored = sorted(str(f) for f in ignored)
    if not ignored:
        return
    _log.warning(
        "%s: ignoring unsupported parameter(s): %s "
        "(see the parameter support table in docs/api.md)",
        path, ", ".join(ignored))


def _is_tool_choice_none(tc) -> bool:
    """True for OpenAI ``"none"`` and Anthropic ``{"type": "none"}`` (dict or
    pydantic-shaped)."""
    if tc == "none":
        return True
    if isinstance(tc, dict):
        return tc.get("type") == "none"
    return getattr(tc, "type", None) == "none"


def _tool_choice_wants_calls(tc) -> bool:
    """True when the request demanded a tool call: OpenAI ``"required"`` /
    ``{"type": "function", ...}``, Anthropic ``{"type": "any"}`` /
    ``{"type": "tool", ...}``."""
    if tc == "required":
        return True
    t = tc.get("type") if isinstance(tc, dict) else getattr(tc, "type", None)
    return t in ("function", "tool", "any", "required")


def _result_tool_calls(result):
    """Whether a non-streaming response carries tool calls: True / False, or
    None when undeterminable (streams get their own watcher below; error
    bodies and unknown shapes stay None)."""
    choices = getattr(result, "choices", None)
    if choices:                                       # ChatResponse
        for choice in choices:
            if getattr(choice, "finish_reason", None) == "tool_calls":
                return True
            if getattr(getattr(choice, "message", None), "tool_calls", None):
                return True
        return False
    if getattr(result, "stop_reason", None) is not None:   # Anthropic message
        if result.stop_reason == "tool_use":
            return True
        blocks = getattr(result, "content", None) or []
        return any(isinstance(b, dict) and b.get("type") == "tool_use"
                   for b in blocks)
    output = getattr(result, "output", None)          # Responses API
    if isinstance(output, list):
        return any(getattr(item, "type", None) == "function_call"
                   or (isinstance(item, dict)
                       and item.get("type") == "function_call")
                   for item in output)
    return None


def _warn_unfulfilled(path: str) -> None:
    _log.warning(
        "%s: tool_choice requested a forced tool call but none was "
        "parsed from the output; required/named tool_choice is only "
        "honored when the model's chat template implements it "
        "(see docs/api.md)", path)


# Tool-call presence markers in the three dialects' stream chunks: chat SSE
# deltas carry "tool_calls", Anthropic content_block_start events "tool_use",
# Responses API events "function_call". A substring scan (not JSON parsing)
# keeps the watcher off the latency path; the failure mode is fail-quiet - a
# marker appearing in generated text suppresses a warning, never adds one.
_STREAM_TOOL_MARKERS = ('"tool_calls"', '"tool_use"', '"function_call"')


def _watch_stream_for_tool_calls(path: str, result) -> None:
    """Forced tool_choice on a streaming response: pass the SSE chunks
    through unchanged and warn at clean end-of-stream when no tool-call
    marker ever appeared. An early close (client disconnect) skips the
    warning - the stream never finished, so absence proves nothing."""
    body = result.body_iterator

    async def watched():
        seen = False
        async for chunk in body:
            if not seen:
                text = (chunk.decode("utf-8", "ignore")
                        if isinstance(chunk, (bytes, bytearray)) else
                        str(chunk))
                seen = any(m in text for m in _STREAM_TOOL_MARKERS)
            yield chunk
        if not seen:
            _warn_unfulfilled(path)

    result.body_iterator = watched()


def _maybe_warn_unfulfilled_tool_choice(path: str, tc, result) -> None:
    if tc is None or not _tool_choice_wants_calls(tc):
        return
    got = _result_tool_calls(result)
    if got is False:
        _warn_unfulfilled(path)
    elif got is None and hasattr(result, "body_iterator"):
        _watch_stream_for_tool_calls(path, result)


def _maybe_warn_top_logprobs(path: str, request) -> None:
    """Warn when a request asks for more logprob alternatives than the
    server-side ``TOP_LOGPROBS_K`` cap allows (default 20): the response
    silently carries empty/truncated alternatives otherwise."""
    want = getattr(request, "top_logprobs", None)
    if not want:
        return
    try:
        cap = int(os.environ.get("TOP_LOGPROBS_K", TOP_LOGPROBS_DEFAULT) or 0)
    except ValueError:
        cap = 0
    # Mirror the engine's effective cap (get_top_logprobs_k clamps to 100):
    # comparing against the raw env value would stay silent for a request in
    # (100, TOP_LOGPROBS_K] that the server still truncates.
    cap = max(0, min(cap, TOP_LOGPROBS_CEILING))
    if want > cap:
        _log.warning(
            "%s: top_logprobs=%d exceeds the server cap %d (TOP_LOGPROBS_K, "
            "hard-capped at %d by the engine), so alternatives beyond the "
            "cap are omitted (see docs/api.md)",
            path, want, cap, TOP_LOGPROBS_CEILING)


def _http_request_of(values):
    return next((o for o in values
                 if hasattr(o, "receive") and hasattr(o, "json")), None)


def _refuse_lone_surrogate(request) -> None:
    """The 400 of a chat request with a lone surrogate escape in any string
    of its body, which the template, the tokenizer or the answer's JSON
    would fail on with a 500."""
    from fastapi import HTTPException

    from ._common import body_surrogate, surrogate_message

    body = (request.model_dump(exclude_none=True)
            if hasattr(request, "model_dump") else None)
    field = body_surrogate(body)
    if field is not None:
        raise HTTPException(status_code=400, detail={"error": {
            "type": "invalid_request_error",
            "message": surrogate_message(field), "param": field}})


def _make_chat_endpoint(original):
    """Wrapper for the parsed-body chat routes: warn on unread fields off
    ``model_fields_set`` (extras included) and drop ``tools`` when
    ``tool_choice`` is "none" - the handler then never flips
    ``skip_special_tokens`` and the template renders without a tool block."""
    async def endpoint(*args, **kwargs):
        values = list(args) + list(kwargs.values())
        request = next(
            (o for o in values if hasattr(o, "model_fields_set")), None)
        http = _http_request_of(values)
        path = str(http.url.path) if http is not None else _CHAT_PATHS[-1]
        tc = getattr(request, "tool_choice", None) if request is not None \
            else None
        if request is not None:
            _refuse_lone_surrogate(request)
            warn_ignored_fields(
                path, set(request.model_fields_set) - CHAT_CONSUMED)
            _maybe_warn_top_logprobs(path, request)
            if _is_tool_choice_none(tc) and getattr(request, "tools", None):
                request.tools = None
        result = await original(*args, **kwargs)
        _maybe_warn_unfulfilled_tool_choice(path, tc, result)
        return result
    return endpoint


def _warn_image_tool(path: str, body: dict) -> None:
    """One warning line when a request carries the Responses
    ``image_generation`` tool, which the server does not run: the tool
    list drops it and the model never sees it."""
    tools = body.get("tools")
    if isinstance(tools, list) and any(
            isinstance(t, dict) and t.get("type") == "image_generation"
            for t in tools):
        _log.warning("%s: the image_generation tool is not supported and is "
                     "dropped; call /v1/images/generations instead", path)


def _surrogate_answer(body, anthropic: bool):
    """The 400 of a raw-``Request`` route's parsed body with a lone
    surrogate escape in any string, in the route's own error shape, or
    None."""
    from fastapi.responses import JSONResponse

    from ._common import body_surrogate, surrogate_message

    field = body_surrogate(body)
    if field is None:
        return None
    message = surrogate_message(field)
    if anthropic:
        return JSONResponse(status_code=400, content={"type": "error", "error": {
            "type": "invalid_request_error", "message": message}})
    return JSONResponse(status_code=400, content={"error": {
        "type": "invalid_request_error", "message": message, "param": field,
        "code": None}})


def _make_raw_endpoint(consumed, fallback_path, anthropic: bool = False):
    """Wrapper factory for the raw-``Request`` routes (responses/anthropic):
    the handler parses the JSON body itself, so warn/enforce on the cached
    body dict (starlette caches ``_json``; the handler's own ``json()`` call
    returns the same mutated object). A lone surrogate escape in any string
    of the body is a 400, in the Messages shape with ``anthropic``."""
    def make(original):
        async def endpoint(*args, **kwargs):
            values = list(args) + list(kwargs.values())
            http = _http_request_of(values)
            path = str(http.url.path) if http is not None else fallback_path
            tc = None
            if http is not None:
                try:
                    body = await http.json()
                except Exception:
                    body = None
                refused = _surrogate_answer(body, anthropic)
                if refused is not None:
                    return refused
                if isinstance(body, dict):
                    tc = body.get("tool_choice")
                    warn_ignored_fields(path, set(body) - consumed)
                    _warn_image_tool(path, body)
                    if _is_tool_choice_none(tc):
                        body.pop("tools", None)
                        body.pop("tool_choice", None)
            result = await original(*args, **kwargs)
            _maybe_warn_unfulfilled_tool_choice(path, tc, result)
            return result
        return endpoint
    return make


def _make_count_endpoint(anthropic: bool = False):
    """Wrapper factory for the token counting routes of Responses and
    Messages, which tokenize the prompt as their generation routes do: a
    lone surrogate escape in any string of the body is the same 400."""
    def make(original):
        async def endpoint(*args, **kwargs):
            http = _http_request_of(list(args) + list(kwargs.values()))
            if http is not None:
                try:
                    body = await http.json()
                except Exception:
                    body = None
                refused = _surrogate_answer(body, anthropic)
                if refused is not None:
                    return refused
            return await original(*args, **kwargs)
        return endpoint
    return make


def install_api_contract() -> None:
    """Wrap the three generation dialects with the unread-parameter warning
    and ``tool_choice: "none"`` enforcement. Idempotent per route."""
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    _wrap_post_routes(app, _CHAT_PATHS, _API_CONTRACT_FLAG,
                      _make_chat_endpoint)
    _wrap_post_routes(app, _RESPONSES_PATHS, _API_CONTRACT_FLAG,
                      _make_raw_endpoint(RESPONSES_CONSUMED,
                                         _RESPONSES_PATHS[-1]))
    _wrap_post_routes(app, _MESSAGES_PATHS, _API_CONTRACT_FLAG,
                      _make_raw_endpoint(ANTHROPIC_CONSUMED,
                                         _MESSAGES_PATHS[-1], anthropic=True))
    _wrap_post_routes(app, _INPUT_TOKENS_PATHS, _API_CONTRACT_FLAG,
                      _make_count_endpoint())
    _wrap_post_routes(app, _COUNT_TOKENS_PATHS, _API_CONTRACT_FLAG,
                      _make_count_endpoint(anthropic=True))


# Context overflow wording
# Agent clients compact the conversation and retry when an error names a
# context overflow in words they know: Anthropic's "prompt is too long" or
# OpenAI's "exceeds the context window". mlx-vlm's text matches neither, so
# the client stops at the error.
def _check_context_budget(prompt_tokens: int, max_tokens: int):
    from .sampling import UNTIL_EOS

    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    limit = gen.get_configured_context_limit()
    # The until-EOS default takes whatever room is left, so only the prompt
    # must fit.
    max_gen = 0 if max_tokens == UNTIL_EOS else max(0, int(max_tokens or 0))
    needed = prompt_tokens + max_gen
    if limit is not None and needed > limit:
        raise gen.PromptTooLongError(
            f"prompt is too long: {needed} tokens > {limit} maximum. The "
            f"request needs {prompt_tokens} prompt + {max_gen} max generation "
            f"tokens, which exceeds the context window (max_kv_size).")


# Per-model context limit
# mlx-vlm reads the limit from its runtime config or the MAX_KV_SIZE
# environment variable. gmlx sets a model's load keys in the environment
# only while the model loads, so the request check reads a per-model
# max_kv_size from the request's resolved model.
_CONTEXT_LIMIT_FLAG = "_kq_gguf_model_context_limit"


def _spec_context_limit(spec, process_limit):
    value = (getattr(spec, "load", None) or {}).get("max_kv_size")
    if value is not None:
        return int(value) or None
    return process_limit()


def model_context_limit(spec) -> int | None:
    """The context limit for a resolved model: its ``max_kv_size`` load
    key, else the process-wide limit. None when neither is set. A value
    of 0 turns the limit off for that model."""
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    process_limit = under(gen.get_configured_context_limit,
                          _CONTEXT_LIMIT_FLAG)
    return _spec_context_limit(spec, process_limit)


def _make_context_limit(original):
    @functools.wraps(original)
    def get_configured_context_limit():
        return _spec_context_limit(serving.get_active_spec(), original)
    get_configured_context_limit.__dict__[_CONTEXT_LIMIT_FLAG] = True
    return get_configured_context_limit


# mlx-vlm's /v1/messages handler runs the streaming preflight outside the
# try that maps an overflow to 400. Its catch-all prints a traceback for any
# Exception and answers 500, and a client retries instead of compacting.
# The preflight raises the overflow as a BaseException, which passes the
# catch-all, and the endpoint wrapper answers 400. Install both together.
_OVERFLOW_ROUTE_FLAG = "_kq_gguf_messages_overflow"


class _StreamOverflow(BaseException):
    """A streaming ``/v1/messages`` overflow, carrying the 400 text."""


def _make_overflow_preflight(original):
    async def preflight(*args, **kwargs):
        try:
            return await original(*args, **kwargs)
        except Exception as e:
            detail = getattr(e, "detail", None)
            if getattr(e, "status_code", None) == 400 \
                    and isinstance(detail, str):
                raise _StreamOverflow(detail) from None
            raise
    return link(preflight, original, _OVERFLOW_ROUTE_FLAG)


class _CarriedHTTPError(BaseException):
    """An HTTP error from the model lookup of the Messages routes, such as
    the 404 for an unknown model. Their catch-all would answer it as a 500,
    so it passes the catch-all as a ``BaseException``, and the route wrapper
    raises it again for the app's handler, which answers in the route's
    shape."""

    def __init__(self, exc):
        super().__init__(exc)
        self.exc = exc


def _make_carried_lookup(original):
    from fastapi import HTTPException

    def get_cached_model(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except HTTPException as e:
            raise _CarriedHTTPError(e) from None
    return link(get_cached_model, original, _OVERFLOW_ROUTE_FLAG)


def _make_messages_overflow_endpoint(original):
    async def endpoint(*args, **kwargs):
        try:
            return await original(*args, **kwargs)
        except _StreamOverflow as e:
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=400, content=_error_content(
                _MESSAGES_PATHS[-1], 400, "invalid_request_error",
                str(e)))
        except _CarriedHTTPError as e:
            raise e.exc from None
    return endpoint


def install_context_overflow_wording() -> None:
    """Replace mlx-vlm's configured-context check with one that raises the
    same error in wording clients recognize, take the limit from the
    requested model, and answer a streaming ``/v1/messages`` overflow with
    400. The Messages routes also answer an unknown model with the 404 the
    other routes give, not a 500. Idempotent."""
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    pkg = importlib.import_module("gmlx._vendor.mlx_vlm.server")
    # Callers look the names up at call time. The package re-exports them.
    gen._check_configured_context_budget = _check_context_budget
    pkg._check_configured_context_budget = _check_context_budget
    limit = gen.get_configured_context_limit
    if not wrapped_with(limit, _CONTEXT_LIMIT_FLAG):
        limit = _make_context_limit(limit)
        gen.get_configured_context_limit = limit
        pkg.get_configured_context_limit = limit
    anthropic = importlib.import_module("gmlx._vendor.mlx_vlm.server.anthropic")
    hook = anthropic._preflight_stream_context_budget
    if hook is not None and not wrapped_with(hook, _OVERFLOW_ROUTE_FLAG):
        anthropic._preflight_stream_context_budget = \
            _make_overflow_preflight(hook)
    lookup = anthropic.get_cached_model
    if lookup is not None and not wrapped_with(lookup, _OVERFLOW_ROUTE_FLAG):
        anthropic.get_cached_model = _make_carried_lookup(lookup)
    _wrap_post_routes(app, _MESSAGES_PATHS + _COUNT_TOKENS_PATHS, _OVERFLOW_ROUTE_FLAG,
                      _make_messages_overflow_endpoint)
