"""``POST /v1/systemone``: structured decisions in the Jev decision API's
request and answer shapes.

The route parses the body, picks the model, checks the request against
the context and memory budgets, and runs the decision as a job on the
model's engine thread (``engine_jobs``). A DiffusionGemma model reads its
answer slots in one job. Any other text model answers with the letter
readout, as a step job between batch steps. The decision logic and the
reads live in ``gmlx.systemone``."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import logging
import threading
import time
import uuid
from typing import TYPE_CHECKING, Optional

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, Response

import gmlx.serve.bridge_vlm as serving
from gmlx import lora_rows
from gmlx.serve import job_route
from gmlx.serve.job_route import request_lora as _request_lora
from gmlx.serve.job_route import salted as _salted
from gmlx.systemone import ar_reader, d1, letters, model_template
from gmlx.systemone import (
    Limits,
    SchemaError,
    TemplateResolver,
    decide,
    jev_response,
    log_labels,
    system_text,
)
from gmlx.systemone.backends import ParsedRequest
from gmlx.systemone.decide import chunk_groups
from gmlx.systemone.schema import schedule

from ._common import _error_content, _remove_routes
from .api_contract import SYSTEMONE_CONSUMED, warn_ignored_fields

if TYPE_CHECKING:
    from gmlx.systemone.engine import StructuredReader

SYSTEMONE_PATHS = ("/systemone", "/v1/systemone")
PREWARM_PATHS = ("/prewarm", "/v1/prewarm")
_ENDPOINT = "/v1/systemone"
_PREWARM = "/v1/prewarm"
_RUNTIME_ATTR = "_kq_systemone_runtime"
_LETTERS_ATTR = "_kq_systemone_letters"
_D1_ATTR = "_kq_systemone_d1"
# The top-level fields a d1 decision reads.
_D1_FIELDS = frozenset({"model", "profile", "state", "questions", "images",
                        "files"})
_NO_IMAGES = "images are not supported: the served model is text-only"
# The Retry-After of a 503 when another d1 decision holds the turn.
_BUSY_RETRY_S = 10

_log = logging.getLogger(__name__)
_runtime_lock = threading.Lock()


def _error(status: int, err_type: str, message: str, **extra) -> JSONResponse:
    return JSONResponse(status_code=status, content=_error_content(
        _ENDPOINT, status, err_type, message, **extra))


def _tokens(rg, state_text: str = ""):
    from gmlx.systemone.engine import ChatTokens

    return ChatTokens(rg.processor, state_text,
                      lock=rg._tokenizer_lock)


class _ModelRuntime:
    """Per-model state kept on the model's ResponseGenerator: the template
    resolver, the reader (built on the engine thread by the first job) and
    the served canvas."""

    def __init__(self, rg, canvas: int):
        self.canvas_len = min(int(canvas), int(rg.model.config.canvas_length))
        self.prefill_step_size = int(rg._effective_prefill_step_size())
        self.resolver = TemplateResolver(_tokens(rg).enc, self.canvas_len)
        self.reader: Optional[StructuredReader] = None


def _runtime_for(rg, canvas: int) -> _ModelRuntime:
    """The model's runtime for a canvas setting, built once per pair."""
    with _runtime_lock:
        by_canvas = getattr(rg, _RUNTIME_ATTR, None)
        if by_canvas is None:
            by_canvas = {}
            setattr(rg, _RUNTIME_ATTR, by_canvas)
        rt = by_canvas.get(int(canvas))
        if rt is None:
            rt = by_canvas[int(canvas)] = _ModelRuntime(rg, canvas)
    return rt


class _LetterRuntime:
    """Per-model letter state kept on the model's ResponseGenerator: the
    letter ids, the model's own decision template format when it ships one
    (``fmt``), and the reader, built on the engine thread by the first
    job."""

    def __init__(self, rg):
        got = model_template.setup(rg.processor, rg.model, lock=rg._tokenizer_lock)
        self.fmt = got[0] if got is not None else None
        if got is not None:
            self.letter_ids = got[1].letter_ids(self.fmt.labels)
        else:
            self.letter_ids = ar_reader.LetterTokens(
                rg.processor, lock=rg._tokenizer_lock).letter_ids()
        self.reader: Optional[ar_reader.LetterReader] = None

    def tokens(self, rg):
        cls = (model_template.TemplateTokens if self.fmt is not None
               else ar_reader.LetterTokens)
        return cls(rg.processor, lock=rg._tokenizer_lock)

    def style(self, spec, resolved):
        """The template format, else the letter style for the model."""
        if self.fmt is not None:
            return self.fmt
        return letters.option_style(getattr(spec, "path", None), resolved)


def _letters_for(rg) -> _LetterRuntime:
    with _runtime_lock:
        rt = getattr(rg, _LETTERS_ATTR, None)
        if rt is None:
            rt = _LetterRuntime(rg)
            setattr(rg, _LETTERS_ATTR, rt)
    return rt


def _letter_setup(rg, state: str, resolved: str):
    """The model's letter runtime and the request's tokens, with the state
    prefix rendered once. A model whose tokenizer cannot render or letter
    the prompt is a 400."""
    try:
        lrt = _letters_for(rg)
        tokens = lrt.tokens(rg)
        tokens.render(letters.as_format(lrt.style(None, resolved)).prefix_text(state))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=(
            f"model {resolved!r} cannot answer letter reads: {e}")) from e
    return lrt, tokens


def _letter_reader(lrt: _LetterRuntime, engine_rg) -> ar_reader.LetterReader:
    """The model's reader, built on the engine thread by the first job."""
    if lrt.reader is None:
        lrt.reader = ar_reader.LetterReader(engine_rg.model, lrt.letter_ids)
    return lrt.reader


def _prefixes(engine_rg, reader, lora_salt: int, tenant: str | None = None):
    """Where the engine keeps decision prefixes: its APC manager, or none."""
    from gmlx.systemone.prefixes import ApcPrefixes, Prefixes, prefix_salt

    manager = getattr(engine_rg, "apc_manager", None)
    if manager is None:
        return Prefixes()
    return ApcPrefixes(manager, prefix_salt(lora_salt, tenant), reader.make_cache)


def _tenant(http_request: Request) -> str | None:
    """The APC tenant of a request, read as the chat routes read it. A
    launch session socket sets it, so a session's prefixes stay its own."""
    return importlib.import_module("gmlx._vendor.mlx_vlm.server.app")._read_tenant_id(http_request)


def _settings(installed):
    """``server.systemone`` from the live config, so a reload applies it,
    else the settings the route was installed with."""
    live = serving.server_config()
    return getattr(live, "systemone", None) or installed


def _pick_model(field, profile, cfg) -> str:
    """The model string to load. A name the resolver knows wins. An absent
    or unknown name falls back to ``server.systemone.model``, then to the
    server's default model. A name the client sent that nothing resolves
    keeps its own 404."""
    if serving.server_config() is None:
        return str(field or "")
    raw = str(field or "").strip()
    not_found = None
    if raw:
        try:
            serving.resolve_request_model(raw, profile_field=profile)
            return raw
        except serving.ModelNotFound as e:
            not_found = e
    if cfg.model:
        return cfg.model
    try:
        serving.resolve_request_model(None, profile_field=profile)
    except serving.NoModelSpecified:
        if not_found is not None:
            raise not_found from None
        raise
    return ""


def _carried_canvases(schema, resolver) -> int:
    """How many reads' answer lines the last prompt of a decision can carry,
    each at most one canvas. A later stage carries every chunk of every
    earlier stage, and a chunk read in sequence also carries the chunks
    before it in its own stage."""
    qs = [q for q in schema["questions"]
          if not schema.get("ask") or q["id"] in schema["ask"]]
    chunks = [len(chunk_groups(schema, level, resolver)) for level in schedule(qs)]
    if schema["sequential"]:
        return sum(chunks) - 1
    return sum(chunks[:-1])


def _admit(rg, rt, tokens, schema) -> int:
    """Check the largest prompt the decision can build against the memory
    and context budgets. Returns its token count."""
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    from gmlx.memory.policy import preflight_prompt_memory

    resolver = rt.resolver
    # With think "auto", the second run's thought is the largest prompt.
    think = int(schema["think"] or (schema.get("think_auto") or {}).get("budget", 0))
    bound_text = tokens.render(system_text(schema, chunked=True), think > 0)
    bound_ids = tokens.encode_prompt(bound_text)
    growth = (think + len(resolver.thought_open) + len(resolver.thought_close)
              + len(resolver.scaffold)
              + _carried_canvases(schema, resolver) * rt.canvas_len)
    preflight_prompt_memory(
        rg, bound_text,
        args=gen.GenerationArguments(max_tokens=growth + rt.canvas_len))
    gen._check_configured_context_budget(len(bound_ids) + growth, rt.canvas_len)
    return len(bound_ids)


def _admit_letters(rg, tokens, texts: list[str], extra: int) -> int:
    """Tokenize ``texts`` and check the longest against the memory and
    context budgets, with ``extra`` tokens of room past it. Returns its
    token count."""
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    from gmlx.memory.policy import preflight_prompt_memory

    longest = max(texts, key=lambda t: len(tokens.ids(t)))
    n = len(tokens.ids(longest))
    preflight_prompt_memory(rg, tokens.render(longest),
                            args=gen.GenerationArguments(max_tokens=extra))
    gen._check_configured_context_budget(n, 1)
    return n


def _resolve_engine(field, profile, cfg, runtime, decisions=False):
    """Load the model a request names and return ``(rg, hold, spec,
    model_str)``. The caller releases ``hold``. ``decisions`` lets the
    load take a d1 decision model."""
    return job_route.resolve_engine(
        lambda: _pick_model(field, profile, cfg), profile, runtime,
        decisions=decisions)


def _d1_target(field, profile, cfg) -> bool:
    """Whether the request names a d1 decision model, read from its header
    with no load. A name that does not resolve takes the usual path, and
    gets its usual error."""
    from gmlx.load.discovery import header_meta

    try:
        raw = _pick_model(field, profile, cfg)
        path, _ = serving.resolve_request_model(raw or None, profile_field=profile)
    except Exception:  # noqa: BLE001 - the usual path reports it
        return False
    return isinstance(path, str) and bool((header_meta(path) or {}).get("decision"))


def _d1_for(rg) -> d1.D1Format:
    """The model's d1 format, built once and kept on its ResponseGenerator."""
    with _runtime_lock:
        fmt = getattr(rg, _D1_ATTR, None)
        if fmt is None:
            fmt = d1.setup(rg.processor, lock=rg._tokenizer_lock)
            if fmt is None:
                raise HTTPException(status_code=400, detail=(
                    "this decision model names no d1 decision type in its GGUF"))
            setattr(rg, _D1_ATTR, fmt)
    return fmt


def _d1_passes(rg, fmt, questions, body):
    """``(passes, media, max_rows)``: each question's pass, the request's
    decoded media or None, and the row cap of its batches from the memory
    preflight."""
    from gmlx.load.decision import DECISION_STATE_CAP
    from gmlx.serve import d1_media
    from gmlx.memory.policy import preflight_decision

    media = None
    d1.check_spoken(fmt, questions)
    if d1.body_media(body):
        if d1_media.media_model(rg.model) is None:
            raise d1.D1RequestError(
                "media need the model's projector: serve it with its mmproj file")
        media = d1_media.prepare(body, rg.processor)
        passes = d1_media.build_passes(fmt, questions, media, DECISION_STATE_CAP)
    else:
        passes = d1.build_passes(fmt, questions, body.get("state"), DECISION_STATE_CAP)
    peak, held = d1_media.media_bytes(media, d1.text_of(rg.model).args.hidden_size)
    max_rows = preflight_decision(rg, [len(p.ids) for p in passes],
                                  media_peak=peak, media_held=held)
    return passes, media, max_rows


def _record_failure(runtime, model, error: str) -> None:
    try:
        runtime.metrics.record_failure(endpoint=_ENDPOINT, model=model,
                                       stream=False, error=error)
    except Exception:  # noqa: BLE001 - metrics must not fail the request
        _log.debug("failure-metrics record raised", exc_info=True)


def make_systemone_endpoint(installed):
    async def systemone_endpoint(http_request: Request):
        request_start = time.perf_counter()
        cfg = _settings(installed)
        limits = Limits(max_questions=cfg.max_questions,
                        max_samples=cfg.max_samples)
        runtime = importlib.import_module("gmlx._vendor.mlx_vlm.server.runtime").runtime
        shown = {"model": ""}
        runtime.metrics.begin_request(endpoint=_ENDPOINT, model="", stream=False)

        def fail(status: int, err_type: str, message: str) -> JSONResponse:
            _record_failure(runtime, shown["model"], message)
            return _error(status, err_type, message)

        ctype = http_request.headers.get("content-type", "").lower()
        if ctype.startswith("multipart/form-data"):
            return fail(400, "invalid_request_error", _NO_IMAGES)
        try:
            body = json.loads(await http_request.body())
        except Exception as e:  # noqa: BLE001 - any parse failure is a 400
            return fail(400, "invalid_request_error", f"invalid body: {e}")
        if not isinstance(body, dict):
            return fail(400, "invalid_request_error",
                        "invalid body: expected a JSON object")
        requested = body.get("model")
        shown["model"] = requested if isinstance(requested, str) else ""
        profile = body.get("profile") if isinstance(body.get("profile"), str) else None
        is_d1 = _d1_target(body.get("model"), profile, cfg)
        d1_questions: list = []
        if is_d1:
            if body.get("adapters") or body.get("lora") or body.get("control_vectors"):
                return fail(400, "invalid_request_error",
                            "a d1 decision runs no adapters or control vectors")
            try:
                d1_questions = d1.parse_questions(
                    body, omni=True, max_questions=limits.max_questions)
            except d1.D1RequestError as e:
                return fail(400, "invalid_request_error", str(e))
            warn_ignored_fields(_ENDPOINT, set(body) - _D1_FIELDS)
            unread, parsed = set(), None
        else:
            if body.get("images"):
                return fail(400, "invalid_request_error", _NO_IMAGES)
            unread = set(body) - SYSTEMONE_CONSUMED
            parsed = ParsedRequest(body, limits, cfg.request_defaults())
            if parsed.error is not None:
                warn_ignored_fields(_ENDPOINT, unread)
                return fail(422, "validation_error", str(parsed.error))
        tenant = _tenant(http_request)

        stop = threading.Event()
        request_id = f"so-{uuid.uuid4().hex[:12]}"

        def _backend(kind: str):
            assert parsed is not None
            try:
                got = parsed.get(kind)
            except SchemaError:
                warn_ignored_fields(_ENDPOINT, unread)
                raise
            warn_ignored_fields(_ENDPOINT, unread | parsed.ignored(kind))
            return got

        def _diffusion_job(rg):
            from gmlx.systemone.engine import BoundReader, StructuredReader, engine_scope

            schema, state, seed = _backend("diffusion")
            rt = _runtime_for(rg, cfg.canvas)
            tokens = _tokens(rg, state)
            admitted = _admit(rg, rt, tokens, schema)

            def job(engine_rg, should_stop):
                with engine_scope(engine_rg.model, seed):
                    tok = engine_rg.tokenizer
                    criteria = getattr(tok, "stopping_criteria", None)
                    if criteria is not None:
                        criteria.reset(engine_rg.config.eos_token_id)
                    if rt.reader is None:
                        rt.reader = StructuredReader(
                            engine_rg.model,
                            prefill_step_size=rt.prefill_step_size)
                    engine = BoundReader(
                        rt.reader, processor=engine_rg.processor,
                        backend=tok, should_stop=should_stop)
                    return decide(
                        schema, state, engine=engine, resolver=rt.resolver,
                        chat_ids=tokens.chat_ids, seed=seed,
                        constrained=cfg.constrained,
                        canvas_len=rt.canvas_len, decode=tokens.decode,
                        should_stop=should_stop)

            return schema, job, admitted

        def _letters_job(rg, spec, resolved, lora):
            schema, state = _backend("letters")
            if letters.has_image(body.get("state")):
                raise HTTPException(status_code=400, detail=_NO_IMAGES)
            lrt, tokens = _letter_setup(rg, state, resolved)
            style = lrt.style(spec, resolved)
            ar_reader.split_point(tokens, state, style)
            texts = (letters.pass_texts(schema, state, style)
                     + letters.winner_bounds(schema, state, style))
            admitted = _admit_letters(rg, tokens, texts, ar_reader.TAIL_TOKENS)
            lora = _salted(lora, rg)

            def job(engine_rg, should_stop):
                reader = _letter_reader(lrt, engine_rg)
                return ar_reader.decide_letters(
                    reader, tokens, schema, state,
                    prefixes=_prefixes(engine_rg, reader, lora.salt, tenant),
                    should_stop=should_stop, rows_scope=lora_rows.rows_scope(lora.scales, modes=lora.modes),
                    style=style)

            return schema, job, admitted

        def _d1_run(rg, resolved):
            from gmlx.serve.engine_jobs import run_on_engine

            gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
            fmt = _d1_for(rg)
            try:
                passes, media, max_rows = _d1_passes(rg, fmt, d1_questions, body)
            except d1.D1RequestError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e

            def job(engine_rg, should_stop):
                from gmlx.serve import d1_media

                vlm = d1_media.media_model(engine_rg.model)
                with_media = media is not None and vlm is not None
                return d1.decide_d1(
                    d1.text_of(engine_rg.model), fmt, passes,
                    has_media=bool(media and media.items),
                    max_rows=max_rows, should_stop=should_stop,
                    embed=d1_media.embedder(vlm) if with_media else None,
                    encode=d1_media.encoder(vlm) if with_media else None)

            return run_on_engine(
                rg, job, request_id=request_id,
                prompt_tokens=sum(len(p.ids) for p in passes), stop=stop,
                timeout_s=gen.get_token_queue_timeout(), stepwise=True)

        def _run():
            from gmlx.gen.diffusion import is_diffusion_model
            from gmlx.serve.engine_jobs import run_on_engine

            gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
            rg, hold, spec, model_str = _resolve_engine(
                body.get("model"), profile, cfg, runtime, decisions=is_d1)
            try:
                resolved = spec.id if spec is not None else (model_str or shown["model"])
                shown["model"] = resolved
                if is_d1:
                    return "d1", None, resolved, _d1_run(rg, resolved), 0
                lora = _request_lora(spec, body)
                if is_diffusion_model(getattr(rg, "model", None)):
                    schema, job, admitted = _diffusion_job(rg)
                    result, completion_tokens = run_on_engine(
                        rg, job, request_id=request_id, prompt_tokens=admitted,
                        stop=stop, timeout_s=gen.get_token_queue_timeout())
                    return "diffusion", schema, resolved, result, completion_tokens
                schema, job, admitted = _letters_job(rg, spec, resolved, lora)
                result = run_on_engine(
                    rg, job, request_id=request_id, prompt_tokens=admitted,
                    stop=stop, timeout_s=gen.get_token_queue_timeout(),
                    stepwise=True)
                return "letters", schema, resolved, result, 0
            finally:
                if hold is not None:
                    hold.release()

        watcher = asyncio.create_task(job_route.watch_disconnect(http_request, stop))
        try:
            if is_d1:
                gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
                # One d1 decision at a time: the turn comes before the model
                # resolves, so the preflight sees no other decision's buffers.
                async with job_route.decision_turn(
                        watcher, gen.get_token_queue_timeout()):
                    backend, schema, resolved, result, completion_tokens = (
                        await asyncio.to_thread(_run))
            else:
                backend, schema, resolved, result, completion_tokens = (
                    await asyncio.to_thread(_run))
        except job_route.TurnBusy:
            busy = fail(503, "decision_busy",
                        "another decision is running on this server; retry later")
            busy.headers["Retry-After"] = str(_BUSY_RETRY_S)
            return busy
        except SchemaError as e:
            return fail(422, "validation_error", str(e))
        except HTTPException as e:
            _record_failure(runtime, shown["model"], str(e.detail))
            raise
        except Exception as e:  # noqa: BLE001 - mapped to a status below
            from gmlx.serve.engine_jobs import JobCancelled, JobTimeout

            gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
            if isinstance(e, JobCancelled):
                _record_failure(runtime, shown["model"], "client disconnected")
                return Response(status_code=499)
            if isinstance(e, JobTimeout):
                return fail(504, "timeout", str(e))
            if isinstance(e, gen.PromptTooLongError):
                return fail(400, "invalid_request_error", str(e))
            _log.exception("systemone: decision failed")
            _record_failure(runtime, shown["model"], str(e))
            return _error(500, "server_error",
                          f"decision failed ({type(e).__name__}); see the server log")
        finally:
            stop.set()
            watcher.cancel()

        try:
            if backend == "d1":
                content = d1.response(result, resolved)
            else:
                content = jev_response(schema, result, completion_tokens, resolved)
        except Exception as e:  # noqa: BLE001 - a 500 like any engine failure
            _log.exception("systemone: response assembly failed")
            _record_failure(runtime, resolved, str(e))
            return _error(500, "server_error",
                          f"decision failed ({type(e).__name__}); see the server log")
        diagnostics = result["diagnostics"]
        input_tokens = content["usage"]["input_tokens"]
        if backend == "d1":
            _log.info("systemone: d1 questions=%d forwards=%d %.0fms",
                      len(result["answers"]), diagnostics["forwards"],
                      diagnostics["timing"]["total_ms"])
        else:
            auto = diagnostics.get("think_auto") or {}
            _log.info("systemone: %s reads=%d %.0fms%s", log_labels(result["answers"]),
                      diagnostics["timing"]["reads"], diagnostics["timing"]["total_ms"],
                      " thought=auto" if auto.get("thought") else "")
        gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
        try:
            runtime.metrics.record_success(gen._build_metrics_envelope(
                endpoint=_ENDPOINT, model=resolved, stream=False,
                backend=backend, prompt_tokens=input_tokens,
                completion_tokens=int(completion_tokens),
                generated_tokens=int(completion_tokens),
                request_elapsed_s=time.perf_counter() - request_start,
                request_started_s=request_start))
        except Exception:  # noqa: BLE001 - metrics must not fail the request
            _log.debug("success-metrics record raised", exc_info=True)
        return JSONResponse(content=content)

    # The request wrappers copy this signature onto endpoints defined in
    # other modules, where the deferred annotation would not resolve.
    systemone_endpoint.__signature__ = inspect.Signature([inspect.Parameter(
        "http_request", inspect.Parameter.POSITIONAL_OR_KEYWORD,
        annotation=Request)])
    return systemone_endpoint


def make_prewarm_endpoint(installed):
    async def prewarm_endpoint(http_request: Request):
        started = time.perf_counter()
        cfg = _settings(installed)
        runtime = importlib.import_module("gmlx._vendor.mlx_vlm.server.runtime").runtime

        def fail(status: int, err_type: str, message: str) -> JSONResponse:
            return JSONResponse(status_code=status, content=_error_content(
                _PREWARM, status, err_type, message))

        try:
            body = json.loads(await http_request.body())
        except Exception as e:  # noqa: BLE001 - any parse failure is a 400
            return fail(400, "invalid_request_error", f"invalid body: {e}")
        if not isinstance(body, dict):
            return fail(400, "invalid_request_error",
                        "invalid body: expected a JSON object")
        try:
            state = letters.state_text(body)
        except SchemaError as e:
            return fail(422, "validation_error", str(e))
        if body.get("images") or letters.has_image(body.get("state")):
            return fail(400, "invalid_request_error", _NO_IMAGES)
        profile = body.get("profile") if isinstance(body.get("profile"), str) else None
        tenant = _tenant(http_request)
        stop = threading.Event()

        def _run():
            from gmlx.gen.diffusion import is_diffusion_model
            from gmlx.serve.engine_jobs import run_on_engine

            gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
            rg, hold, spec, model_str = _resolve_engine(
                body.get("model"), profile, cfg, runtime)
            try:
                resolved = spec.id if spec is not None else model_str
                lora = _request_lora(spec, body)
                if is_diffusion_model(getattr(rg, "model", None)):
                    raise HTTPException(status_code=400, detail=(
                        f"model {resolved!r} reads decisions without a kept "
                        "prefix; prewarm applies to the letter readout"))
                lrt, tokens = _letter_setup(rg, state, resolved)
                style = lrt.style(spec, resolved)
                ids, _split = ar_reader.split_point(tokens, state, style)
                _admit_letters(rg, tokens,
                               [letters.as_format(style).prefix_text(state)], 1)
                lora = _salted(lora, rg)

                def job(engine_rg, should_stop):
                    reader = _letter_reader(lrt, engine_rg)
                    return ar_reader.prewarm(
                        reader, tokens, state,
                        prefixes=_prefixes(engine_rg, reader, lora.salt, tenant),
                        rows_scope=lora_rows.rows_scope(lora.scales, modes=lora.modes), style=style)

                prefix = run_on_engine(
                    rg, job, request_id=f"pw-{uuid.uuid4().hex[:12]}",
                    prompt_tokens=len(ids), stop=stop,
                    timeout_s=gen.get_token_queue_timeout(), stepwise=True)
                return resolved, prefix
            finally:
                if hold is not None:
                    hold.release()

        watcher = asyncio.create_task(job_route.watch_disconnect(http_request, stop))
        try:
            resolved, prefix = await asyncio.to_thread(_run)
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001 - mapped to a status below
            from gmlx.serve.engine_jobs import JobCancelled, JobTimeout

            gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
            if isinstance(e, JobCancelled):
                return Response(status_code=499)
            if isinstance(e, JobTimeout):
                return fail(504, "timeout", str(e))
            if isinstance(e, gen.PromptTooLongError):
                return fail(400, "invalid_request_error", str(e))
            _log.exception("systemone: prewarm failed")
            return fail(500, "server_error",
                        f"prewarm failed ({type(e).__name__}); see the server log")
        finally:
            stop.set()
            watcher.cancel()
        _log.info("systemone: prewarm prefix=%d %s %.0fms", prefix["tokens"],
                  "reused" if prefix["reused"]
                  else "stored" if prefix["stored"] else f"not kept ({prefix['tier']})",
                  (time.perf_counter() - started) * 1e3)
        return JSONResponse(content={
            "model": resolved,
            "ok": bool(prefix["reused"] or prefix["stored"]),
            "prompt_tokens": prefix["tokens"],
            "prefix": {k: prefix[k] for k in ("reused", "stored", "tier")},
        })

    prewarm_endpoint.__signature__ = inspect.Signature([inspect.Parameter(
        "http_request", inspect.Parameter.POSITIONAL_OR_KEYWORD,
        annotation=Request)])
    return prewarm_endpoint


def install_systemone_route(cfg) -> None:
    """Register ``POST /v1/systemone`` and ``POST /v1/prewarm`` (and the
    paths without ``/v1``). Install before the load-offload,
    profile-capture and queue-cap wrappers so they wrap them."""
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    _remove_routes(app, *SYSTEMONE_PATHS, *PREWARM_PATHS)
    for paths, endpoint in ((SYSTEMONE_PATHS, make_systemone_endpoint(cfg)),
                            (PREWARM_PATHS, make_prewarm_endpoint(cfg))):
        for path in paths:
            app.add_api_route(path, endpoint, methods=["POST"],
                              include_in_schema=False)
