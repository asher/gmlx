#!/usr/bin/env python3
"""Wire contract over the REAL mlx-vlm routes with generation stubbed.

Both wire bugs that shipped (timings:null breaking Open WebUI; top_k/min_p
silently unhonored) lived in the seam between gmlx's patches and the stock
mlx-vlm protocol handlers - a seam no other test crosses (they call patched
functions directly or stub the whole handler). This module mounts the GENUINE
chat/completions/messages/responses handlers, applies install_server_patches
exactly as `gmlx serve` does, and stubs only the generation seam the routes
already abstract over: ``runtime.response_generator`` (the continuous-batching
engine every handler drives) plus the model loader / chat-template / structured
-processor bindings the handlers resolve late through the ``mlx_vlm.server``
package (``_server_package_attr``). Requests flow through FastAPI TestClient,
so real pydantic parsing, serialization, and SSE framing are exercised.
CPU-only; no model load."""
from __future__ import annotations

import importlib
import json
import re
import time
from pathlib import Path

import pytest

pytest.importorskip("gmlx._vendor.mlx_vlm")

from fastapi.testclient import TestClient  # noqa: E402

import gmlx.serve.bridge_vlm as serving  # noqa: E402
import gmlx.serve.patches as sp  # noqa: E402
from gmlx.serve.patches import _common as sp_common  # noqa: E402
from gmlx.serve.patches import hardening as sp_hardening  # noqa: E402
from gmlx.serve.patches import media_gate  # noqa: E402
from gmlx.config import build_config  # noqa: E402
from gmlx.serve.residency import _http_from_resolver_error  # noqa: E402

_APP = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
_PKG = importlib.import_module("gmlx._vendor.mlx_vlm.server")
_GEN = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
_SCHEMAS = importlib.import_module("gmlx._vendor.mlx_vlm.server.schemas")
_UTILS = importlib.import_module("gmlx._vendor.mlx_vlm.utils")
_RUNTIME = importlib.import_module("gmlx._vendor.mlx_vlm.server.runtime").runtime

MODEL_ID = "stub"
MIX_ID = "stub-mix"   # the same file, with two adapters
MODEL_PATH = "/abs/wire-stub.gguf"  # absolute path: resolver skips the stat
DEFAULT_TEXT = "Hello world."


# -- generation-seam fakes -----------------------------------------------------

class _WireTokenizer:
    # both gemma4 markers so the REAL parser inference picks a tool module
    chat_template = "wire template <|tool_call> ... <tool_call|>"
    eos_token_id = 2

    def encode(self, text, add_special_tokens=True):
        return [1]

    def decode(self, ids):
        return "x"


class _WireProcessor:
    tokenizer = _WireTokenizer()


class _WireConfig:
    model_type = "stub"

    class text_config:
        max_position_embeddings = 8192


class _FakeResponseGenerator:
    """Duck-typed stand-in for mlx-vlm's ResponseGenerator: the one seam every
    protocol handler drives. Yields real StreamingToken objects."""

    def __init__(self):
        self.tokenizer = _WireTokenizer()
        self.reset()

    def reset(self):
        self.calls = []
        self.script = None          # list[(text, finish_reason)] override
        self.prompt_tokens = 7
        self.prefill_delay_s = 0.0  # models prefill: first next() blocks
        self.iter_closed = False
        self.overflow_on = ()       # seams that run the context check
        self.raise_on_generate = None  # an engine error generate raises
        self.token_script = None    # list[StreamingToken kwargs] override

    def _tokens(self):
        return self.script or [("Hello", None), (" world", None), (".", "stop")]

    def _check_budget(self, seam, args):
        if seam in self.overflow_on:
            _GEN._check_configured_context_budget(self.prompt_tokens,
                                                  args.max_tokens)

    def validate_context_budget(self, prompt, images, audio, args):
        self._check_budget("validate", args)

    def _preprocess_request(self, prompt, images=None, audio=None, videos=None):
        return {"input_ids": [self.tokenizer.encode(prompt)]}

    def generate(self, prompt=None, images=None, audio=None, args=None):
        self.calls.append({"prompt": prompt, "args": args})
        self._check_budget("generate", args)
        if self.raise_on_generate is not None:
            raise self.raise_on_generate
        ctx = _GEN.GenerationContext(
            uid=1, prompt_tokens=self.prompt_tokens,
            prompt_ids=list(range(1, self.prompt_tokens + 1)))

        def _iter():
            try:
                if self.prefill_delay_s:
                    # runs under asyncio.to_thread, so the event loop stays
                    # free to emit keepalives while this blocks
                    time.sleep(self.prefill_delay_s)
                if self.token_script is not None:
                    for kw in self.token_script:
                        yield _GEN.StreamingToken(prompt_tps=250.0, **kw)
                    return
                for i, (text, fin) in enumerate(self._tokens()):
                    yield _GEN.StreamingToken(
                        text=text, token=100 + i, logprobs=-0.1,
                        finish_reason=fin, prompt_tps=250.0)
            finally:
                self.iter_closed = True

        return ctx, _iter()


def _fake_get_cached_model(model_path, adapter_path=None, *, model_kind="auto"):
    # Same resolution step as residency's pooled_get_cached_model: friendly id
    # (maybe id@profile) -> spec, bound for the gen-args seam. Load stubbed.
    load_path = model_path
    if serving.server_config() is not None:
        try:
            load_path, spec = serving.resolve_request_model(
                str(model_path), profile_field=serving.get_request_profile())
        except (serving.ModelNotFound, serving.ModelFileMissing,
                serving.UnknownProfile, serving.NoModelSpecified) as e:
            raise _http_from_resolver_error(e) from e
        serving.set_active_spec(spec)
    entry = {"model_path": load_path, "processor": _PROCESSOR,
             "config": _CONFIG}
    mc = _RUNTIME.model_cache
    if hasattr(mc, "ensure_kind"):  # ModelCacheRegistry
        mc.ensure_kind().update(entry)
    else:  # the fixture's plain dict, before stock converts it on first read
        mc.update(entry)
    return object(), _PROCESSOR, _CONFIG


def _fake_apply_chat_template(processor, config, messages, **kwargs):
    return "user: " + json.dumps(messages, default=str)


def _fake_json_schema_processor(tokenizer, schema):
    def _noop(tokens, logits):
        return logits
    return _noop


_PROCESSOR = _WireProcessor()
_CONFIG = _WireConfig()


# -- fixture: real routes + full patch set over the fakes ----------------------

@pytest.fixture(scope="module")
def wire_app(module_engine_seams, tmp_path_factory):
    # module_engine_seams restores the engine classes after this teardown,
    # ResponseGenerator._make_logits_processors among them.
    fastapi_app = _APP.app
    apc = importlib.import_module("gmlx._vendor.mlx_vlm.apc")
    openai_mod = importlib.import_module("gmlx._vendor.mlx_vlm.server.openai")
    anthropic_mod = importlib.import_module("gmlx._vendor.mlx_vlm.server.anthropic")
    deps = getattr(_APP, "_protocol_deps", None)
    saved = {
        "build_gen_args": _APP._build_gen_args,
        "snapshot": _APP._server_runtime_snapshot,
        "get_model_path": _UTILS.get_model_path,
        "routes": sp_common._snapshot_routes(fastapi_app),
        "handlers": dict(fastapi_app.exception_handlers),
        "middleware": list(fastapi_app.user_middleware),
        "mw_kwargs": [(m, dict(getattr(m, "kwargs", {}) or {}))
                      for m in fastapi_app.user_middleware],
        "deps_bga": getattr(deps, "build_gen_args", None),
        "deps_act": getattr(deps, "apply_chat_template", None),
        "openai_bga": getattr(openai_mod, "_build_gen_args", None),
        "anthropic_bga": getattr(anthropic_mod, "_build_gen_args", None),
        "openai_act": getattr(openai_mod, "apply_chat_template", None),
        "anthropic_act": getattr(anthropic_mod, "apply_chat_template", None),
        "to_template_kwargs": _GEN.GenerationArguments.to_template_kwargs,
        "gen_budget": _GEN._check_configured_context_budget,
        "pkg_budget": _PKG._check_configured_context_budget,
        "anthropic_preflight": anthropic_mod._preflight_stream_context_budget,
        "make_sampler": _GEN.ResponseGenerator._make_sampler,
        "generate_diffusion": _GEN.ResponseGenerator._generate_diffusion,
        "cpu_preprocess": _GEN.ResponseGenerator._cpu_preprocess,
        "make_tb_criteria": _GEN.ResponseGenerator._make_thinking_budget_criteria,
        "metrics_success": _GEN.ServerMetricsStore.record_success,
        "metrics_failure": _GEN.ServerMetricsStore.record_failure,
        "tss_init": importlib.import_module(
            "gmlx._vendor.mlx_vlm.server.responses_state").ThinkingStreamState.__init__,
        "stream_chunk_dump": _SCHEMAS.ChatStreamChunk.model_dump_json,
        "apc_harvest": apc.harvest_blocks_from_batch_cache,
        "apc_lone_flag": getattr(apc, "_kq_lone_harvest", False),
        "pkg_gcm": _PKG.get_cached_model,
        "app_gcm": _APP.get_cached_model,
        "pkg_act": _PKG.apply_chat_template,
        "pkg_jsp": _PKG.build_json_schema_logits_processor,
        "rt_rg": _RUNTIME.response_generator,
        "rt_mc": _RUNTIME.model_cache,
        "rt_metrics": _RUNTIME.metrics,
        "pool": getattr(_PKG, "_kq_residency_pool", None),
        "openai_gen_image": openai_mod.generate_image,
        "openai_edit_image": openai_mod.edit_image,
        "openai_guarded": getattr(openai_mod, "_kq_media_guarded", False),
        "model_defaults": {
            name: getattr(_SCHEMAS, name).model_fields["model"].default
            for name in ("VLMRequest", "GenerationRequest", "ChatRequest",
                         "AnthropicRequest", "OpenAIRequest")},
    }

    serving.clear_resolved_models()
    adapters = tmp_path_factory.mktemp("adapters")
    for name in ("a.gguf", "b.gguf"):
        (adapters / name).write_bytes(b"GGUF")
    cfg = build_config({
        "server": {"host": "127.0.0.1", "port": 8080,
                   "stt": "mlx-community/whisper-large-v3-turbo"},
        "profiles": {"fast": {"sampling": {"temperature": 0.15}}},
        "models": {MODEL_ID: {"path": MODEL_PATH},
                   MIX_ID: {"path": MODEL_PATH, "adapters": [
                       {"path": str(adapters / "a.gguf"), "strength": 0},
                       str(adapters / "b.gguf")]}},
    })
    serving.register_resolved_models(cfg)
    sp.install_server_patches(cfg, reload_fn=None)   # exactly the serve path

    gen = _FakeResponseGenerator()
    _RUNTIME.response_generator = gen
    _RUNTIME.model_cache = {"model_path": MODEL_PATH, "processor": _PROCESSOR,
                            "config": _CONFIG}
    _RUNTIME.metrics = _GEN.ServerMetricsStore()
    for target in (_PKG, _APP):
        target.get_cached_model = _fake_get_cached_model
    _PKG.apply_chat_template = _fake_apply_chat_template
    _PKG.build_json_schema_logits_processor = _fake_json_schema_processor

    # base_url must be loopback: the installed host guard 403s "testserver"
    client = TestClient(fastapi_app, base_url="http://127.0.0.1")

    class _Wire:
        pass

    w = _Wire()
    w.client = client
    w.gen = gen
    yield w

    for target in (_PKG, _APP):
        target.get_cached_model = saved["pkg_gcm"] if target is _PKG \
            else saved["app_gcm"]
    _PKG.apply_chat_template = saved["pkg_act"]
    _PKG.build_json_schema_logits_processor = saved["pkg_jsp"]
    _RUNTIME.response_generator = saved["rt_rg"]
    _RUNTIME.model_cache = saved["rt_mc"]
    _RUNTIME.metrics = saved["rt_metrics"]
    _APP._build_gen_args = saved["build_gen_args"]
    _APP._server_runtime_snapshot = saved["snapshot"]
    _UTILS.get_model_path = saved["get_model_path"]
    _GEN.GenerationArguments.to_template_kwargs = saved["to_template_kwargs"]
    _GEN._check_configured_context_budget = saved["gen_budget"]
    _PKG._check_configured_context_budget = saved["pkg_budget"]
    anthropic_mod._preflight_stream_context_budget = \
        saved["anthropic_preflight"]
    _GEN.ResponseGenerator._make_sampler = saved["make_sampler"]
    _GEN.ResponseGenerator._generate_diffusion = saved["generate_diffusion"]
    _GEN.ResponseGenerator._cpu_preprocess = saved["cpu_preprocess"]
    _GEN.ResponseGenerator._make_thinking_budget_criteria = \
        saved["make_tb_criteria"]
    _GEN.ServerMetricsStore.record_success = saved["metrics_success"]
    _GEN.ServerMetricsStore.record_failure = saved["metrics_failure"]
    importlib.import_module(
        "gmlx._vendor.mlx_vlm.server.responses_state").ThinkingStreamState.__init__ = \
        saved["tss_init"]
    _SCHEMAS.ChatStreamChunk.model_dump_json = saved["stream_chunk_dump"]
    apc.harvest_blocks_from_batch_cache = saved["apc_harvest"]
    apc._kq_lone_harvest = saved["apc_lone_flag"]
    if deps is not None:
        if saved["deps_bga"] is not None:
            deps.build_gen_args = saved["deps_bga"]
        if saved["deps_act"] is not None:
            deps.apply_chat_template = saved["deps_act"]
    openai_mod._build_gen_args = saved["openai_bga"]
    anthropic_mod._build_gen_args = saved["anthropic_bga"]
    openai_mod.apply_chat_template = saved["openai_act"]
    anthropic_mod.apply_chat_template = saved["anthropic_act"]
    openai_mod.generate_image = saved["openai_gen_image"]
    openai_mod.edit_image = saved["openai_edit_image"]
    openai_mod._kq_media_guarded = saved["openai_guarded"]
    for name, default in saved["model_defaults"].items():
        cls = getattr(_SCHEMAS, name)
        cls.model_fields["model"].default = default
        cls.model_rebuild(force=True)
    sp_common._restore_routes(fastapi_app, saved["routes"])
    fastapi_app.exception_handlers.clear()
    fastapi_app.exception_handlers.update(saved["handlers"])
    fastapi_app.user_middleware[:] = saved["middleware"]
    for m, kw in saved["mw_kwargs"]:
        if getattr(m, "kwargs", None) is not None:
            m.kwargs.clear()
            m.kwargs.update(kw)
    fastapi_app.middleware_stack = None
    from gmlx.serve import media_sinks
    from gmlx.serve.patches import routes as sp_routes
    media_sinks.uninstall()
    for flag in (sp_hardening._AUTH_FLAG, sp_hardening._HOST_GUARD_FLAG, sp_hardening._JSON_CT_FLAG,
                 media_gate._FLAG, sp_routes._UNCONFIGURED_FLAG):
        if hasattr(fastapi_app.state, flag):
            delattr(fastapi_app.state, flag)
    if saved["pool"] is None:
        if hasattr(_PKG, "_kq_residency_pool"):
            delattr(_PKG, "_kq_residency_pool")
    else:
        _PKG._kq_residency_pool = saved["pool"]
    serving.clear_resolved_models()


@pytest.fixture()
def wire(wire_app):
    wire_app.gen.reset()
    _RUNTIME.metrics.reset()
    yield wire_app
    if hasattr(_PKG, "_kq_residency_pool"):
        delattr(_PKG, "_kq_residency_pool")


# -- helpers -------------------------------------------------------------------

def _chat_body(**kw):
    body = {"model": MODEL_ID,
            "messages": [{"role": "user", "content": "hi"}]}
    body.update(kw)
    return body


def _sse_data_lines(text):
    return [ln[len("data: "):] for ln in text.splitlines()
            if ln.startswith("data: ")]


def _sse_event_names(text):
    return [ln[len("event: "):] for ln in text.splitlines()
            if ln.startswith("event: ")]


def _assert_no_nulls(obj, path="$"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert v is not None, f"null value at {path}.{k}"
            _assert_no_nulls(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nulls(v, f"{path}[{i}]")


# 1. streaming chunks are byte-vanilla (the Open WebUI timings:null regression;
#    contract: server_patches.install_vanilla_stream_chunks, held through the
#    REAL streaming route, not just the schema method)
def test_stream_chunks_have_no_null_fields(wire):
    r = wire.client.post("/v1/chat/completions",
                         json=_chat_body(stream=True))
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    lines = _sse_data_lines(r.text)
    assert lines, "no SSE data lines"
    assert lines[-1] == "[DONE]"                    # terminal marker
    for payload in lines[:-1]:
        _assert_no_nulls(json.loads(payload))       # no timings:null etc.
    said = ""
    for payload in lines[:-1]:
        for ch in json.loads(payload).get("choices", []):
            said += ch.get("delta", {}).get("content", "") or ""
    assert said == DEFAULT_TEXT
    fin = [json.loads(p) for p in lines[:-1]
           if any(c.get("finish_reason") for c in json.loads(p)["choices"])]
    assert fin and fin[-1]["choices"][0]["finish_reason"] == "stop"


# 2. non-stream chat wire shape (stock ChatResponse through FastAPI encoding)
def test_chat_nonstream_wire_shape(wire):
    r = wire.client.post("/v1/chat/completions", json=_chat_body())
    assert r.status_code == 200, r.text
    body = r.json()
    # pin the stock top-level key set (timings is mlx-vlm's llama.cpp-style extra)
    assert set(body) == {"id", "object", "created", "model", "choices",
                         "usage", "timings"}
    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-")
    assert isinstance(body["created"], int)
    assert body["model"] == MODEL_ID
    choice = body["choices"][0]
    assert choice["message"]["content"] == DEFAULT_TEXT
    assert choice["finish_reason"] == "stop"
    usage = body["usage"]
    assert usage["prompt_tokens"] == 7
    assert usage["completion_tokens"] == 3
    assert usage["total_tokens"] == 10
    assert all(isinstance(usage[k], int) for k in
               ("prompt_tokens", "completion_tokens", "total_tokens"))
    # the exclude_none patch is stream-only by design (server_patches/chat_behavior.py,
    # install_vanilla_stream_chunks docstring: "The non-streaming ChatResponse
    # is a different class and is untouched"), so the non-stream body still
    # carries stock null-valued optionals - pin that, and require the value
    # subtrees clients consume to be null-free.
    assert choice["logprobs"] is None
    assert choice["message"]["reasoning"] is None
    _assert_no_nulls(usage, "$.usage")
    _assert_no_nulls(body["timings"], "$.timings")


def test_chat_returns_token_ids_when_asked(wire):
    r = wire.client.post("/v1/chat/completions", json=_chat_body(
        return_token_ids=True, logprobs=True))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["prompt_token_ids"] == [1, 2, 3, 4, 5, 6, 7]
    choice = body["choices"][0]
    assert choice["token_ids"] == [100, 101, 102]
    assert len(choice["logprobs"]["content"]) == len(choice["token_ids"])


def test_chat_token_ids_stream_with_the_prompt_ids_first(wire):
    r = wire.client.post("/v1/chat/completions", json=_chat_body(
        stream=True, return_token_ids=True))
    assert r.status_code == 200, r.text
    chunks = [json.loads(p) for p in _sse_data_lines(r.text)[:-1]]
    for chunk in chunks:
        _assert_no_nulls(chunk)
    assert chunks[0]["prompt_token_ids"] == [1, 2, 3, 4, 5, 6, 7]
    assert all("prompt_token_ids" not in c for c in chunks[1:])
    ids = [t for c in chunks for ch in c["choices"] for t in ch.get("token_ids", [])]
    assert ids == [100, 101, 102]


def test_a_diffusion_model_refuses_return_token_ids(wire, monkeypatch):
    diffusion = importlib.import_module("gmlx._vendor.mlx_vlm.generate.diffusion")
    monkeypatch.setattr(diffusion, "is_diffusion_model", lambda model: True)
    r = wire.client.post("/v1/chat/completions", json=_chat_body(
        return_token_ids=True))
    assert r.status_code == 400
    assert "return_token_ids" in r.text and not wire.gen.calls


def test_tokenize_messages_gives_the_chat_routes_ids(wire):
    body = _chat_body(messages=[
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"}])
    r = wire.client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text
    prompt = wire.gen.calls[-1]["prompt"]
    chat_ids = list(wire.gen._preprocess_request(prompt)["input_ids"][0])
    r = wire.client.post("/tokenize", json={**body, "return_token_strs": True})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["tokens"] == chat_ids
    assert out["count"] == len(chat_ids)
    assert "max_model_len" in out
    assert len(out["token_strs"]) == len(chat_ids)


def test_tokenize_refuses_media_and_bad_bodies(wire):
    import base64
    import io

    from PIL import Image

    png = io.BytesIO()
    Image.new("RGB", (2, 2)).save(png, format="PNG")
    image = {"type": "image_url", "image_url": {
        "url": "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()}}
    for body, fragment in (
            ({"messages": [{"role": "user", "content": [image]}]}, "text messages only"),
            ({"prompt": "a", "messages": [{"role": "user", "content": "a"}]}, "one of"),
            ({}, "one of"),
            ({"prompt": ["a"]}, "non-empty string"),
            ({"prompt": "a", "add_special_tokens": "no"}, "true or false")):
        r = wire.client.post("/v1/tokenize", json={"model": MODEL_ID, **body})
        assert r.status_code == 400, (body, r.text)
        assert fragment in r.text


# 3. Anthropic surface (docs/internals/serving-architecture.md - ANTHROPIC_BASE_URL
#    / Claude Code target /v1/messages)
def test_messages_wire_shape(wire):
    r = wire.client.post("/v1/messages", json={
        "model": MODEL_ID, "max_tokens": 32,
        "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["type"] == "message"
    assert body["role"] == "assistant"
    assert body["content"][0]["type"] == "text"
    assert body["content"][0]["text"] == DEFAULT_TEXT
    assert body["stop_reason"] == "end_turn"
    assert body["usage"]["output_tokens"] == 3


def test_messages_stop_sequences_honored(wire):
    wire.gen.script = [("alpha ", None), ("STOP", None), (" beta", "stop")]
    r = wire.client.post("/v1/messages", json={
        "model": MODEL_ID, "max_tokens": 32, "stop_sequences": ["STOP"],
        "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["content"][0]["text"] == "alpha"
    assert body["stop_reason"] == "stop_sequence"
    assert body["stop_sequence"] == "STOP"


def test_messages_streaming_event_types(wire):
    r = wire.client.post("/v1/messages", json={
        "model": MODEL_ID, "max_tokens": 32, "stream": True,
        "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200, r.text
    names = _sse_event_names(r.text)
    assert "message_start" in names
    assert "content_block_delta" in names
    assert names[-1] == "message_stop"
    deltas = [json.loads(p) for p in _sse_data_lines(r.text)
              if json.loads(p).get("type") == "content_block_delta"]
    said = "".join(d["delta"].get("text", "") for d in deltas
                   if d["delta"].get("type") == "text_delta")
    assert said == DEFAULT_TEXT


# 4. /v1/completions - the gmlx-installed text route (string or token-id
#    prompts, n=1), driving the same engine seam without a chat template.
def test_completions_route_shape(wire):
    r = wire.client.post("/v1/completions", json={
        "model": MODEL_ID, "prompt": "hi", "max_tokens": 8})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["object"] == "text_completion"
    assert body["id"].startswith("cmpl-")
    assert body["choices"][0]["text"] == DEFAULT_TEXT
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"]["prompt_tokens"] == 7
    assert body["usage"]["completion_tokens"] == 3
    # the raw prompt reached the engine as its ids - no chat template applied
    assert wire.gen.calls[-1]["prompt"] == [1]


def test_completions_stream_shape(wire):
    r = wire.client.post("/v1/completions", json={
        "model": MODEL_ID, "prompt": "hi", "stream": True})
    assert r.status_code == 200, r.text
    lines = _sse_data_lines(r.text)
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(p) for p in lines[:-1]]
    assert all(c["object"] == "text_completion" for c in chunks)
    text = "".join(c["choices"][0]["text"] for c in chunks if c["choices"])
    assert text == DEFAULT_TEXT
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_completions_rejects_out_of_scope(wire):
    r = wire.client.post("/v1/completions", json={
        "model": MODEL_ID, "prompt": ["a", 1]})
    assert r.status_code == 400
    r = wire.client.post("/v1/completions", json={
        "model": MODEL_ID, "prompt": "hi", "n": 2, "stream": True})
    assert r.status_code == 400
    r = wire.client.post("/v1/completions", json={
        "model": MODEL_ID, "prompt": "hi", "n": 2})
    assert r.status_code == 200, r.text
    assert len(r.json()["choices"]) == 2


# 4a. thinking-budget fields (sampling): llama-server's names reach the
#     engine, and a bad field is a 400 in each route's error body.
_BUDGET_ROUTES = {
    "chat": ("/v1/chat/completions", lambda **kw: _chat_body(**kw)),
    "responses": ("/v1/responses",
                  lambda **kw: {"model": MODEL_ID, "input": "hi", **kw}),
    "messages": ("/v1/messages", lambda **kw: {
        "model": MODEL_ID, "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}], **kw}),
    "completions": ("/v1/completions",
                    lambda **kw: {"model": MODEL_ID, "prompt": "hi", **kw}),
}


@pytest.mark.parametrize("route", sorted(_BUDGET_ROUTES))
def test_llama_server_budget_names_reach_the_engine(wire, route):
    path, body = _BUDGET_ROUTES[route]
    r = wire.client.post(path, json=body(reasoning_budget_tokens=32,
                                         reasoning_budget_message="Go."))
    assert r.status_code == 200, r.text
    args = wire.gen.calls[-1]["args"]
    assert (args.thinking_budget, args.thinking_budget_message) == (32, "Go.")


def _error_message(r):
    body = r.json()
    return body["error"]["message"]


@pytest.mark.parametrize("route", sorted(_BUDGET_ROUTES))
@pytest.mark.parametrize("fields,message", [
    ({"thinking_budget": 8, "reasoning_budget_tokens": 8},
     "Set thinking_budget or reasoning_budget_tokens, not both."),
    ({"thinking_budget_message": "a", "reasoning_budget_message": "b"},
     "Set thinking_budget_message or reasoning_budget_message, not both."),
    ({"reasoning_budget_tokens": "5"},
     "reasoning_budget_tokens must be an integer of -1 or more."),
    ({"thinking_budget": -2},
     "thinking_budget must be an integer of -1 or more."),
    ({"reasoning_budget_message": 7},
     "reasoning_budget_message must be a string."),
])
def test_budget_field_errors_are_400(wire, route, fields, message):
    path, body = _BUDGET_ROUTES[route]
    r = wire.client.post(path, json=body(**fields))
    assert r.status_code == 400, r.text
    assert _error_message(r) == message
    if route == "messages":
        assert r.json()["type"] == "error"
    assert not wire.gen.calls


def test_messages_budget_tokens_conflict_names_its_field(wire):
    path, body = _BUDGET_ROUTES["messages"]
    r = wire.client.post(path, json=body(
        thinking={"type": "enabled", "budget_tokens": 64},
        reasoning_budget_tokens=32))
    assert r.status_code == 400, r.text
    assert _error_message(r) == (
        "Set thinking.budget_tokens or reasoning_budget_tokens, not both.")


@pytest.mark.parametrize("route", sorted(_BUDGET_ROUTES))
@pytest.mark.parametrize("stream", [False, True])
def test_a_budget_on_a_stock_drafter_is_400_before_the_reply(
        wire, monkeypatch, route, stream):
    monkeypatch.setattr(wire.gen, "draft_model", object(), raising=False)
    monkeypatch.setattr(wire.gen, "draft_kind", "eagle3", raising=False)
    path, body = _BUDGET_ROUTES[route]
    r = wire.client.post(path, json=body(reasoning_budget_tokens=16,
                                         stream=stream))
    assert r.status_code == 400, r.text
    assert _error_message(r) == (
        "This model cannot run a thinking budget while it speculates with "
        "draft kind 'eagle3'. Remove reasoning_budget_tokens, or serve the "
        "model without the drafter.")
    assert not wire.gen.calls


def test_a_count_with_a_budget_on_a_stock_drafter_still_counts(
        wire, monkeypatch):
    monkeypatch.setattr(wire.gen, "draft_model", object(), raising=False)
    monkeypatch.setattr(wire.gen, "draft_kind", "eagle3", raising=False)
    monkeypatch.setattr(
        wire.gen, "_cpu_preprocess",
        lambda prompt, images, audio: {"input_ids": [[1, 2, 3]]}, raising=False)
    r = wire.client.post("/v1/messages/count_tokens", json={
        "model": MODEL_ID, "messages": [{"role": "user", "content": "hi"}],
        "reasoning_budget_tokens": 16})
    assert r.status_code == 200, r.text
    assert "input_tokens" in r.json()


# 4b. tool_choice "none" enforcement (api_contract): tools are dropped before
#     the handler, so the tools-present skip_special_tokens flip never fires.
def test_chat_tool_choice_none_drops_tools_end_to_end(wire):
    body = _chat_body(tools=[{"type": "function", "function": {
        "name": "t", "parameters": {"type": "object"}}}])
    r = wire.client.post("/v1/chat/completions",
                         json={**body, "tool_choice": "none"})
    assert r.status_code == 200, r.text
    assert wire.gen.calls[-1]["args"].skip_special_tokens is True
    # without tool_choice none the tools reach the handler and flip it
    r = wire.client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text
    assert wire.gen.calls[-1]["args"].skip_special_tokens is False


def test_anthropic_tool_choice_none_drops_tools_end_to_end(wire):
    body = {"model": MODEL_ID, "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "t", "input_schema": {"type": "object"}}]}
    r = wire.client.post("/v1/messages",
                         json={**body, "tool_choice": {"type": "none"}})
    assert r.status_code == 200, r.text
    assert wire.gen.calls[-1]["args"].skip_special_tokens is True
    r = wire.client.post("/v1/messages", json=body)
    assert r.status_code == 200, r.text
    assert wire.gen.calls[-1]["args"].skip_special_tokens is False


# 4c. developer messages (chat_behavior.install_role_normalization): mlx-vlm
#     merges system and developer messages into one leading system message.
#     On the chat route developer messages stay in place, and the template
#     decides their role; the Responses route keeps the stock merge.
def _rendered_messages(wire):
    return [(m["role"], m["content"]) for m in
            json.loads(wire.gen.calls[-1]["prompt"][len("user: "):])]


def test_chat_developer_messages_stay_in_place(wire, monkeypatch):
    msgs = [{"role": "system", "content": "S"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo"},
            {"role": "developer", "content": "D"},
            {"role": "system", "content": "S2"},
            {"role": "user", "content": "go"}]
    r = wire.client.post("/v1/chat/completions", json=_chat_body(messages=msgs))
    assert r.status_code == 200, r.text
    # the stub template never mentions the role: system, in place
    assert _rendered_messages(wire) == [
        ("system", "S\n\nS2"), ("user", "hi"), ("assistant", "yo"),
        ("system", "D"), ("user", "go")]

    monkeypatch.setattr(_WireTokenizer, "chat_template",
                        _WireTokenizer.chat_template + " developer")
    r = wire.client.post("/v1/chat/completions", json=_chat_body(messages=msgs))
    assert r.status_code == 200, r.text
    assert _rendered_messages(wire)[3] == ("developer", "D")

    r = wire.client.post("/v1/responses", json={
        "model": MODEL_ID, "instructions": "I",
        "input": [{"role": "developer", "content": "D"},
                  {"role": "user", "content": "hi"}]})
    assert r.status_code == 200, r.text
    assert _rendered_messages(wire) == [("system", "I\n\nD"), ("user", "hi")]


# 4d. the retirement render capture (apc.install_retire_render_capture)
#     records each request's tool_parser override beside its render.
def test_retire_capture_records_the_tool_parser_override(wire):
    import gmlx.cache.retire_key as rk

    tools = [{"type": "function", "function": {
        "name": "t", "parameters": {"type": "object"}}}]

    def _captured():
        with rk._LOCK:
            return rk._TEXT_MEMO[wire.gen.calls[-1]["prompt"]]

    r = wire.client.post("/v1/chat/completions", json=_chat_body(
        tools=tools, tool_parser="json_tools"))
    assert r.status_code == 200, r.text
    assert _captured()["tool_parser"] == "json_tools"
    r = wire.client.post("/v1/chat/completions", json=_chat_body(tools=tools))
    assert r.status_code == 200, r.text
    assert _captured()["tool_parser"] is None
    r = wire.client.post("/v1/messages", json={
        "model": MODEL_ID, "max_tokens": 8, "tool_parser": "json_tools",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"name": "t", "input_schema": {"type": "object"}}]})
    assert r.status_code == 200, r.text
    assert _captured()["tool_parser"] == "json_tools"


# 5. /v1/responses (README / getting-started promise the Responses API)
def test_responses_route_shape(wire):
    r = wire.client.post("/v1/responses",
                         json={"model": MODEL_ID, "input": "hi"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["object"] == "response"
    assert body["status"] == "completed"
    assert body["output_text"] == DEFAULT_TEXT
    msg = next(o for o in body["output"] if o.get("type") == "message")
    assert msg["content"][0]["text"] == DEFAULT_TEXT
    assert body["usage"]["input_tokens"] == 7
    assert body["usage"]["output_tokens"] == 3


# 6. stream_options.include_usage on the stock streaming path
def test_stream_options_include_usage_on_stock_path(wire):
    r = wire.client.post("/v1/chat/completions", json=_chat_body(
        stream=True, stream_options={"include_usage": True}))
    assert r.status_code == 200, r.text
    lines = _sse_data_lines(r.text)
    assert lines[-1] == "[DONE]"
    usage_chunks = [json.loads(p) for p in lines[:-1]
                    if "usage" in json.loads(p)]
    assert len(usage_chunks) == 1
    chunk = usage_chunks[0]
    assert chunk["choices"] == []
    assert chunk["usage"]["prompt_tokens"] == 7
    assert chunk["usage"]["completion_tokens"] == 3
    _assert_no_nulls(chunk)


# 6b. SSE keepalive (server_patches.install_sse_keepalive): comments flow while
#     the engine is silent (deep-prefill model: first next() blocks), the data
#     payloads are untouched, and 0 disables. Interval is read per request from
#     GMLX_SSE_KEEPALIVE_S, so monkeypatch.setenv works under the
#     module-scoped fixture.
def _keepalive_offsets(text):
    ka = text.find(": keepalive")
    data = text.find("data: ")
    return ka, data


def test_stream_keepalive_before_first_token(wire, monkeypatch):
    monkeypatch.setenv("GMLX_SSE_KEEPALIVE_S", "0.05")
    wire.gen.prefill_delay_s = 0.3
    r = wire.client.post("/v1/chat/completions", json=_chat_body(stream=True))
    assert r.status_code == 200, r.text
    ka, data = _keepalive_offsets(r.text)
    assert ka != -1, "no keepalive comment emitted during slow prefill"
    assert ka < data, "keepalive did not precede the first data chunk"
    lines = _sse_data_lines(r.text)
    assert lines[-1] == "[DONE]"
    said = "".join(
        json.loads(p)["choices"][0]["delta"].get("content") or ""
        for p in lines[:-1] if json.loads(p).get("choices"))
    assert said == DEFAULT_TEXT


def test_stream_no_keepalive_when_fast(wire, monkeypatch):
    monkeypatch.setenv("GMLX_SSE_KEEPALIVE_S", "5")
    r = wire.client.post("/v1/chat/completions", json=_chat_body(stream=True))
    assert r.status_code == 200, r.text
    assert ": keepalive" not in r.text


def test_keepalive_zero_disables(wire, monkeypatch):
    monkeypatch.setenv("GMLX_SSE_KEEPALIVE_S", "0")
    wire.gen.prefill_delay_s = 0.3
    r = wire.client.post("/v1/chat/completions", json=_chat_body(stream=True))
    assert r.status_code == 200, r.text
    assert ": keepalive" not in r.text
    assert _sse_data_lines(r.text)[-1] == "[DONE]"


def test_keepalive_on_responses_route(wire, monkeypatch):
    monkeypatch.setenv("GMLX_SSE_KEEPALIVE_S", "0.05")
    wire.gen.prefill_delay_s = 0.3
    r = wire.client.post("/v1/responses", json={
        "model": MODEL_ID, "input": "hi", "stream": True})
    assert r.status_code == 200, r.text
    # the route yields response.created immediately; the silent window is
    # between it and the first output delta
    ka = r.text.find(": keepalive")
    delta = r.text.find("response.output_text.delta")
    assert ka != -1, "no keepalive comment emitted during slow prefill"
    assert delta != -1 and ka < delta


def test_keepalive_on_messages_route(wire, monkeypatch):
    monkeypatch.setenv("GMLX_SSE_KEEPALIVE_S", "0.05")
    wire.gen.prefill_delay_s = 0.3
    r = wire.client.post("/v1/messages", json={
        "model": MODEL_ID, "max_tokens": 32, "stream": True,
        "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200, r.text
    ka, data = _keepalive_offsets(r.text)
    assert ka != -1 and ka < data
    names = _sse_event_names(r.text)
    assert "message_start" in names and names[-1] == "message_stop"


def test_stream_content_identical_with_keepalive(wire, monkeypatch):
    r_plain = wire.client.post("/v1/chat/completions",
                               json=_chat_body(stream=True))
    monkeypatch.setenv("GMLX_SSE_KEEPALIVE_S", "0.05")
    wire.gen.prefill_delay_s = 0.3
    r_ka = wire.client.post("/v1/chat/completions",
                            json=_chat_body(stream=True))
    assert r_plain.status_code == r_ka.status_code == 200

    def _deltas(text):
        return [json.loads(p)["choices"][0]["delta"]
                for p in _sse_data_lines(text)[:-1]
                if json.loads(p).get("choices")]

    assert _deltas(r_plain.text) == _deltas(r_ka.text)


# 7. tool-call extraction (docs/internals/serving-architecture.md "Tool calls are
#    extracted"; docs/api.md, tool calling). The parser is inferred from
#    the processor chat template (gemma4 markers here), and the REAL
#    process_tool_calls parses the generated markup.
def test_chat_tool_calls_shape(wire):
    wire.gen.script = [
        ('<|tool_call>call:get_time{tz:<|"|>UTC<|"|>}<tool_call|>', "stop")]
    tools = [{"type": "function", "function": {
        "name": "get_time",
        "parameters": {"type": "object",
                       "properties": {"tz": {"type": "string"}}}}}]
    r = wire.client.post("/v1/chat/completions",
                         json=_chat_body(tools=tools))
    assert r.status_code == 200, r.text
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    calls = choice["message"]["tool_calls"]
    assert len(calls) == 1
    call = calls[0]
    assert call["type"] == "function"
    assert call["id"]
    assert call["function"]["name"] == "get_time"
    assert json.loads(call["function"]["arguments"]) == {"tz": "UTC"}


# 7b. Muse Spark's commentary recipient. llama.cpp's muse-spark parser reads
#     a to=commentary message as content and to=self as reasoning, and an
#     ATEM call after the aside is a tool call. The prompt stops at
#     "<|start|>assistant", so the model writes its own first recipient.
_SPARK_PROMPT = ("<|begin_of_text|><|start|>system<|message|>Be brief.<|eot|>"
                 "<|start|>user<|message|>hi<|eot|><|start|>assistant")
_SPARK_REPLY = [
    (" to=self<|message|>Think", None), ("ing.<|eom|><|start|>assistant", None),
    (" to=commentary<|message|>Working", None), (" on it.<|eom|>", None),
    ("<|start|>assistant to=user<|message|>Hello!", "stop")]
_SPARK_CALL_REPLY = [
    (" to=self<|message|>Need the weather.<|eom|>", None),
    ("<|start|>assistant to=commentary<|message|>Let me ", None),
    ("look that up.<|eom|><|start|>assistant to=get_weather<|message|>", None),
    ("<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n", None),
    ('<atem:parameter name="city">Paris</atem:parameter>\n', None),
    ("</atem:invoke>\n</atem:function_calls>", "stop")]
_WEATHER = [{"type": "function", "function": {
    "name": "get_weather",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string"}}}}}]


@pytest.fixture()
def spark(wire, monkeypatch):
    import gmlx.models.muse_glimmer.tools as atem_tools

    atem_tools.ensure_registered()
    template = (Path(__file__).parents[1] / "fixtures"
                / "muse_spark_template.jinja").read_text()
    monkeypatch.setattr(_WireTokenizer, "chat_template", template)
    monkeypatch.setattr(_PKG, "apply_chat_template",
                        lambda *a, **k: _SPARK_PROMPT)
    return wire


def _stream_parts(text):
    content, reasoning, calls, finish = "", "", [], None
    for payload in _sse_data_lines(text)[:-1]:
        for ch in json.loads(payload).get("choices", []):
            delta = ch.get("delta", {})
            content += delta.get("content") or ""
            reasoning += delta.get("reasoning") or ""
            calls += delta.get("tool_calls") or []
            finish = ch.get("finish_reason") or finish
    return content, reasoning, calls, finish


def test_spark_commentary_is_content_non_stream(spark):
    spark.gen.script = _SPARK_REPLY
    r = spark.client.post("/v1/chat/completions", json=_chat_body())
    assert r.status_code == 200, r.text
    msg = r.json()["choices"][0]["message"]
    assert msg["content"] == "Working on it.Hello!"
    assert msg["reasoning"] == "Thinking."


def test_spark_commentary_is_content_stream(spark):
    spark.gen.script = _SPARK_REPLY
    r = spark.client.post("/v1/chat/completions",
                          json=_chat_body(stream=True))
    assert r.status_code == 200, r.text
    content, reasoning, calls, finish = _stream_parts(r.text)
    assert content == "Working on it.Hello!"
    assert reasoning == "Thinking."
    assert not calls and finish == "stop"


def test_spark_commentary_then_tool_call_non_stream(spark):
    spark.gen.script = _SPARK_CALL_REPLY
    r = spark.client.post("/v1/chat/completions",
                          json=_chat_body(tools=_WEATHER))
    assert r.status_code == 200, r.text
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    msg = choice["message"]
    assert msg["content"] == "Let me look that up."
    assert msg["reasoning"] == "Need the weather."
    [call] = msg["tool_calls"]
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}


def test_spark_commentary_then_tool_call_stream(spark):
    spark.gen.script = _SPARK_CALL_REPLY
    r = spark.client.post("/v1/chat/completions",
                          json=_chat_body(stream=True, tools=_WEATHER))
    assert r.status_code == 200, r.text
    content, reasoning, calls, finish = _stream_parts(r.text)
    assert content == "Let me look that up."
    assert reasoning == "Need the weather."
    assert finish == "tool_calls"
    [call] = calls
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}


# 7c. Beam: harmony channels, and each tool call is its own message with
#     the recipient in the header and XML parameters. The prompt stops at
#     "<|start|>assistant", so a call can open the reply.
_BEAM_PROMPT = ("<|start|>system<|message|>Be brief.<|end|>"
                "<|start|>user<|message|>hi<|end|><|start|>assistant")
_BEAM_HEAD = ("<|start|>assistant to={}<|channel|>analysis "
              "<|constrain|>xml<|message|>")
_BEAM_REPLY = [
    ("<|channel|>analysis<|message|>Think", None),
    ("ing.<|end|><|start|>assistant", None),
    ("<|channel|>final<|message|>Hello!", "stop")]
_BEAM_CALL_REPLY = [
    ("<|channel|>analysis<|message|>Need the weather.<|end|>", None),
    (_BEAM_HEAD.format("get_weather"), None),
    ('<rfl:parameter name="city">\nParis\n</rfl:parameter><|end|>', None),
    (_BEAM_HEAD.format("get_weather"), None),
    ('<rfl:parameter name="city">\nRome\n</rfl:parameter>', "stop")]
_BEAM_OFFSET0_REPLY = [
    (" to=get_weather<|channel|>analysis <|constrain|>xml<|message|>", None),
    ('<rfl:parameter name="city">\nParis\n</rfl:parameter>', "stop")]


@pytest.fixture()
def beam(wire, monkeypatch):
    import gmlx.models.beam.tools as beam_tools

    beam_tools.ensure_registered()
    template = (Path(__file__).parents[1] / "fixtures"
                / "beam_template.jinja").read_text()
    monkeypatch.setattr(_WireTokenizer, "chat_template", template)
    monkeypatch.setattr(_PKG, "apply_chat_template",
                        lambda *a, **k: _BEAM_PROMPT)
    return wire


def test_beam_reasoning_and_answer_non_stream(beam):
    beam.gen.script = _BEAM_REPLY
    r = beam.client.post("/v1/chat/completions", json=_chat_body())
    assert r.status_code == 200, r.text
    msg = r.json()["choices"][0]["message"]
    assert msg["content"] == "Hello!"
    assert msg["reasoning"] == "Thinking."


def test_beam_reasoning_and_answer_stream(beam):
    beam.gen.script = _BEAM_REPLY
    r = beam.client.post("/v1/chat/completions",
                         json=_chat_body(stream=True))
    assert r.status_code == 200, r.text
    content, reasoning, calls, finish = _stream_parts(r.text)
    assert content == "Hello!"
    assert reasoning == "Thinking."
    assert not calls and finish == "stop"


def _cities(calls):
    assert {c["function"]["name"] for c in calls} == {"get_weather"}
    return [json.loads(c["function"]["arguments"])["city"] for c in calls]


@pytest.mark.parametrize("reply, cities", [
    (_BEAM_CALL_REPLY, ["Paris", "Rome"]), (_BEAM_OFFSET0_REPLY, ["Paris"])])
def test_beam_tool_calls_non_stream(beam, reply, cities):
    beam.gen.script = reply
    r = beam.client.post("/v1/chat/completions",
                         json=_chat_body(tools=_WEATHER))
    assert r.status_code == 200, r.text
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    msg = choice["message"]
    assert not msg["content"]
    assert _cities(msg["tool_calls"]) == cities
    if reply is _BEAM_CALL_REPLY:
        assert msg["reasoning"] == "Need the weather."


@pytest.mark.parametrize("reply, cities", [
    (_BEAM_CALL_REPLY, ["Paris", "Rome"]), (_BEAM_OFFSET0_REPLY, ["Paris"])])
def test_beam_tool_calls_stream(beam, reply, cities):
    beam.gen.script = reply
    r = beam.client.post("/v1/chat/completions",
                         json=_chat_body(stream=True, tools=_WEATHER))
    assert r.status_code == 200, r.text
    content, reasoning, calls, finish = _stream_parts(r.text)
    assert content == ""
    assert finish == "tool_calls"
    assert _cities(calls) == cities
    if reply is _BEAM_CALL_REPLY:
        assert reasoning == "Need the weather."


# 7d. Flint: <think> reasoning and GLM-style tool calls with one
#     <arg_key>/<arg_value> pair per argument. The prompt stops at a bare
#     "<|assistant|>", so the model opens <think> itself.
_FLINT_PROMPT = "<|system|>Be brief.<|user|>hi<|assistant|>"
_FLINT_REPLY = [("<think>Think", None), ("ing.</think>", None),
                ("Hello!", "stop")]
_FLINT_CALL_REPLY = [
    ("<think>Need the weather.</think>", None),
    ("<tool_call>get_weather<arg_key>city</arg_key>", None),
    ("<arg_value>Paris</arg_value></tool_call>", "stop")]
_FLINT_NOARG_REPLY = [("<think>Clock.</think>", None),
                      ("<tool_call>get_time</tool_call>", "stop")]
_CLOCK = [{"type": "function", "function": {
    "name": "get_time", "parameters": {"type": "object", "properties": {}}}}]


@pytest.fixture()
def flint(wire, monkeypatch):
    template = (Path(__file__).parents[1] / "fixtures"
                / "flint_template.jinja").read_text()
    monkeypatch.setattr(_WireTokenizer, "chat_template", template)
    monkeypatch.setattr(_PKG, "apply_chat_template",
                        lambda *a, **k: _FLINT_PROMPT)
    return wire


def test_flint_reasoning_and_answer_non_stream(flint):
    flint.gen.script = _FLINT_REPLY
    r = flint.client.post("/v1/chat/completions", json=_chat_body())
    assert r.status_code == 200, r.text
    msg = r.json()["choices"][0]["message"]
    assert msg["content"] == "Hello!"
    assert msg["reasoning"] == "Thinking."


def test_flint_reasoning_and_answer_stream(flint):
    flint.gen.script = _FLINT_REPLY
    r = flint.client.post("/v1/chat/completions",
                          json=_chat_body(stream=True))
    assert r.status_code == 200, r.text
    content, reasoning, calls, finish = _stream_parts(r.text)
    assert content == "Hello!"
    assert reasoning == "Thinking."
    assert not calls and finish == "stop"


@pytest.mark.parametrize("stream", [False, True])
def test_flint_tool_call(flint, stream):
    flint.gen.script = _FLINT_CALL_REPLY
    r = flint.client.post("/v1/chat/completions",
                          json=_chat_body(stream=stream, tools=_WEATHER))
    assert r.status_code == 200, r.text
    if stream:
        content, reasoning, calls, finish = _stream_parts(r.text)
    else:
        choice = r.json()["choices"][0]
        msg, finish = choice["message"], choice["finish_reason"]
        content, reasoning, calls = (msg["content"], msg["reasoning"],
                                     msg["tool_calls"])
    assert not content
    assert reasoning == "Need the weather."
    assert finish == "tool_calls"
    [call] = calls
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}


@pytest.mark.parametrize("stream", [False, True])
def test_flint_tool_call_without_arguments(flint, stream):
    flint.gen.script = _FLINT_NOARG_REPLY
    r = flint.client.post("/v1/chat/completions",
                          json=_chat_body(stream=stream, tools=_CLOCK))
    assert r.status_code == 200, r.text
    if stream:
        _, _, calls, finish = _stream_parts(r.text)
    else:
        choice = r.json()["choices"][0]
        calls, finish = choice["message"]["tool_calls"], choice["finish_reason"]
    assert finish == "tool_calls"
    [call] = calls
    assert call["function"]["name"] == "get_time"
    assert json.loads(call["function"]["arguments"] or "{}") == {}


# 7e. Ripple: <think> reasoning on its own lines and JSON tool calls in
#     <tool_call> tags, one per line. The prompt stops at a bare
#     "<|im_start|>assistant\n", so the model opens <think> itself.
_RIPPLE_PROMPT = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
_RIPPLE_REPLY = [("<think>\nThink", None), ("ing.\n</think>\n", None),
                 ("Hello!", "stop")]
_RIPPLE_CALL_REPLY = [
    ("<think>\nNeed the weather.\n</think>\n\n", None),
    ("<tool_call>\n{\"name\": \"get_weather\", ", None),
    ("\"arguments\": {\"city\": \"Paris\"}}\n</tool_call>", "stop")]


@pytest.fixture()
def ripple(wire, monkeypatch):
    template = (Path(__file__).parents[1] / "fixtures"
                / "ricursive_template.jinja").read_text()
    monkeypatch.setattr(_WireTokenizer, "chat_template", template)
    monkeypatch.setattr(_PKG, "apply_chat_template",
                        lambda *a, **k: _RIPPLE_PROMPT)
    return wire


@pytest.mark.parametrize("stream", [False, True])
def test_ripple_reasoning_and_answer(ripple, stream):
    ripple.gen.script = _RIPPLE_REPLY
    r = ripple.client.post("/v1/chat/completions",
                           json=_chat_body(stream=stream))
    assert r.status_code == 200, r.text
    if stream:
        content, reasoning, calls, finish = _stream_parts(r.text)
        assert not calls and finish == "stop"
    else:
        msg = r.json()["choices"][0]["message"]
        content, reasoning = msg["content"], msg["reasoning"]
    assert content.strip() == "Hello!"
    assert reasoning.strip() == "Thinking."


@pytest.mark.parametrize("stream", [False, True])
def test_ripple_tool_call(ripple, stream):
    ripple.gen.script = _RIPPLE_CALL_REPLY
    r = ripple.client.post("/v1/chat/completions",
                           json=_chat_body(stream=stream, tools=_WEATHER))
    assert r.status_code == 200, r.text
    if stream:
        content, reasoning, calls, finish = _stream_parts(r.text)
    else:
        choice = r.json()["choices"][0]
        msg, finish = choice["message"], choice["finish_reason"]
        content, reasoning, calls = (msg["content"], msg["reasoning"],
                                     msg["tool_calls"])
    assert not (content or "").strip()
    assert reasoning.strip() == "Need the weather."
    assert finish == "tool_calls"
    [call] = calls
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}


_ANTHROPIC_WEATHER = [{"name": "get_weather", "input_schema": {
    "type": "object", "properties": {"city": {"type": "string"}}}}]


def _messages_body(**kw):
    body = {"model": MODEL_ID, "max_tokens": 64, "tools": _ANTHROPIC_WEATHER,
            "messages": [{"role": "user", "content": "weather?"}]}
    body.update(kw)
    return body


def test_beam_tool_calls_on_messages_non_stream(beam):
    beam.gen.script = _BEAM_CALL_REPLY
    r = beam.client.post("/v1/messages", json=_messages_body())
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["stop_reason"] == "tool_use"
    uses = [b for b in body["content"] if b["type"] == "tool_use"]
    assert [u["input"]["city"] for u in uses] == ["Paris", "Rome"]
    texts = [b["text"] for b in body["content"] if b["type"] == "text"]
    assert not any(t.strip() for t in texts)


def test_beam_tool_calls_on_messages_stream(beam):
    beam.gen.script = _BEAM_CALL_REPLY
    r = beam.client.post("/v1/messages", json=_messages_body(stream=True))
    assert r.status_code == 200, r.text
    starts, text, thinking = [], "", ""
    for payload in _sse_data_lines(r.text):
        ev = json.loads(payload)
        if ev.get("type") == "content_block_start":
            starts.append(ev["content_block"])
        delta = ev.get("delta") or {}
        text += delta.get("text") or ""
        thinking += delta.get("thinking") or ""
    names = [b["name"] for b in starts if b["type"] == "tool_use"]
    assert names == ["get_weather", "get_weather"]
    assert text.strip() == ""
    assert thinking == "Need the weather."
    assert '"stop_reason":"tool_use"' in r.text.replace(" ", "")


def test_beam_tool_calls_on_responses(beam):
    beam.gen.script = _BEAM_CALL_REPLY
    r = beam.client.post("/v1/responses", json={
        "model": MODEL_ID, "input": "weather?", "tools": [{
            "type": "function", "name": "get_weather",
            "parameters": _WEATHER[0]["function"]["parameters"]}]})
    assert r.status_code == 200, r.text
    calls = [o for o in r.json()["output"] if o.get("type") == "function_call"]
    assert [json.loads(c["arguments"])["city"] for c in calls] == [
        "Paris", "Rome"]


# 8. response_format (docs/api.md, structured output). json_schema -> 200.
#    DOC MISMATCH: docs/api.md says `"json_object"` "is rejected
#    with `Unsupported response_format type`", but mlx-vlm now maps it to a
#    permissive object schema (mlx_vlm/server/app.py:250-251,
#    _extract_response_format_schema: `("json_object", "object") ->
#    {"type": "object"}`) - it is ACCEPTED and grammar-constrained. Only an
#    unknown type gets the documented 400.
def test_response_format_wire(wire):
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    r = wire.client.post("/v1/chat/completions", json=_chat_body(
        response_format={"type": "json_schema",
                         "json_schema": {"schema": schema}}))
    assert r.status_code == 200, r.text
    assert wire.gen.calls[-1]["args"].logits_processors  # constraint attached

    r = wire.client.post("/v1/chat/completions", json=_chat_body(
        response_format={"type": "json_object"}))
    assert r.status_code == 200, r.text                  # accepted (see above)
    assert wire.gen.calls[-1]["args"].logits_processors

    r = wire.client.post("/v1/chat/completions", json=_chat_body(
        response_format={"type": "grammar"}))
    assert r.status_code == 400, r.text                  # not 5xx, not ignored
    assert "Unsupported response_format type" in r.text

    # json_schema without a schema field: clean 400, never a 500
    r = wire.client.post("/v1/chat/completions", json=_chat_body(
        response_format={"type": "json_schema", "json_schema": {}}))
    assert r.status_code == 400, r.text


# 9. unknown OpenAI SDK params ride the extra="allow" schemas - never a 422
def test_unknown_openai_params_tolerated(wire):
    r = wire.client.post("/v1/chat/completions", json=_chat_body(
        n=1, logprobs=False, top_logprobs=0, user="u1",
        parallel_tool_calls=True, service_tier="auto"))
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"] == DEFAULT_TEXT


# 9b. context overflow errors carry wording agent clients match, so they
#     compact the conversation and retry instead of stopping. The patterns
#     are copied from @earendil-works/pi-ai dist/utils/overflow.js.
_CLIENT_OVERFLOW_PATTERNS = (
    re.compile(r"prompt is too long", re.I),
    re.compile(r"exceeds the context window", re.I),
)


def _assert_overflow_text(msg):
    assert all(p.search(msg) for p in _CLIENT_OVERFLOW_PATTERNS), msg
    assert "110 tokens > 100 maximum" in msg
    assert "90 prompt + 20 max generation" in msg


@pytest.fixture()
def overflow(wire, monkeypatch):
    monkeypatch.setattr(_GEN, "get_configured_context_limit", lambda: 100)
    wire.gen.prompt_tokens = 90
    return wire


def test_overflow_chat_400_matches_client_patterns(overflow):
    overflow.gen.overflow_on = ("generate",)
    r = overflow.client.post("/v1/chat/completions",
                             json=_chat_body(max_tokens=20))
    assert r.status_code == 400, r.text
    _assert_overflow_text(r.json()["error"]["message"])


def test_overflow_chat_stream_400_before_sse(overflow):
    overflow.gen.overflow_on = ("validate",)
    r = overflow.client.post("/v1/chat/completions",
                             json=_chat_body(max_tokens=20, stream=True))
    assert r.status_code == 400, r.text
    _assert_overflow_text(r.json()["error"]["message"])


def test_overflow_chat_stream_error_event(overflow):
    overflow.gen.overflow_on = ("generate",)
    r = overflow.client.post("/v1/chat/completions",
                             json=_chat_body(max_tokens=20, stream=True))
    assert r.status_code == 200, r.text
    errors = [json.loads(p)["error"] for p in _sse_data_lines(r.text)
              if p != "[DONE]" and "error" in json.loads(p)]
    assert len(errors) == 1
    _assert_overflow_text(errors[0])


def test_overflow_messages_400_matches_client_patterns(overflow):
    overflow.gen.overflow_on = ("generate",)
    r = overflow.client.post("/v1/messages", json={
        "model": MODEL_ID, "max_tokens": 20,
        "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 400, r.text
    _assert_overflow_text(r.json()["error"]["message"])


def test_overflow_messages_stream_400_before_sse(overflow, capfd):
    # Stock mlx-vlm answers this one 500 and prints a traceback, because
    # the preflight runs outside the 400 mapping.
    overflow.gen.overflow_on = ("validate",)
    capfd.readouterr()
    r = overflow.client.post("/v1/messages", json={
        "model": MODEL_ID, "max_tokens": 20, "stream": True,
        "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 400, r.text
    body = r.json()
    assert body["type"] == "error"
    assert body["error"]["type"] == "invalid_request_error"
    _assert_overflow_text(body["error"]["message"])
    assert "Traceback" not in capfd.readouterr().err


def test_messages_stream_other_500_untouched(overflow, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("engine down")
    monkeypatch.setattr(overflow.gen, "validate_context_budget", boom)
    r = overflow.client.post("/v1/messages", json={
        "model": MODEL_ID, "max_tokens": 20, "stream": True,
        "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 500, r.text


def test_overflow_completions_400_matches_client_patterns(overflow):
    overflow.gen.overflow_on = ("generate",)
    r = overflow.client.post("/v1/completions", json={
        "model": MODEL_ID, "prompt": "hi", "max_tokens": 20})
    assert r.status_code == 400, r.text
    _assert_overflow_text(r.json()["error"]["message"])


# 10. /v1/metrics: resident_models[] enrichment (docs/api.md, metrics) +
#     per-request timing fields in the envelope after a completed request
def test_metrics_resident_models_and_timings(wire):
    class _FakePool:
        def stats(self):
            return {"resident": [{"model_path": MODEL_PATH, "pinned": True,
                                  "busy": 0, "footprint_bytes": 123,
                                  "idle_s": 4.56, "ttl_s": 900}]}

    _PKG._kq_residency_pool = _FakePool()
    r = wire.client.post("/v1/chat/completions", json=_chat_body())
    assert r.status_code == 200, r.text

    m = wire.client.get("/v1/metrics")
    assert m.status_code == 200, m.text
    payload = m.json()
    entry = payload["server"]["resident_models"][0]
    assert entry["ids"] == [MODEL_ID, MIX_ID]   # one copy: same file, adapter union
    assert entry["pinned"] is True
    assert entry["idle_s"] == 4.6                    # rounded to 0.1
    assert entry["ttl_s"] == 900
    assert entry["footprint_bytes"] == 123
    latest = payload["latest"]
    assert latest["endpoint"] == "/chat/completions"
    assert latest["ttft_s"] is not None and latest["ttft_s"] >= 0.0
    assert latest["prefill_tok_s"] == 250.0
    assert latest["decode_tok_s"] is not None and latest["decode_tok_s"] > 0
    assert latest["prompt_tokens"] == 7
    assert latest["generated_tokens"] == 3
    assert payload["summary"]["requests_completed"] >= 1


# 11. /v1/models over HTTP (the installed override, not _models_payload direct)
def test_models_endpoint_over_http(wire):
    r = wire.client.get("/v1/models")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["object"] == "list"
    by_id = {m["id"]: m for m in body["data"]}
    stub = by_id[MODEL_ID]
    for key in ("resident", "pinned", "speculative", "vlm", "profile",
                "default", "owned_by"):
        assert key in stub
    whisper = by_id["whisper-1"]                     # configured stt service
    assert whisper["stt"] is True


# 12. @profile sampling reaches generation over the wire (api.md
#     `id@profile` addressing + install_gen_args_profile_injection)
def test_profile_sampling_reaches_generation_over_wire(wire):
    r = wire.client.post("/v1/chat/completions",
                         json=_chat_body(model=f"{MODEL_ID}@fast"))
    assert r.status_code == 200, r.text
    assert wire.gen.calls[-1]["args"].temperature == 0.15
    # explicit client value beats the profile
    r = wire.client.post("/v1/chat/completions", json=_chat_body(
        model=f"{MODEL_ID}@fast", temperature=0.9))
    assert r.status_code == 200, r.text
    assert wire.gen.calls[-1]["args"].temperature == 0.9
    # unknown profile is a clean 400, matching the production seam
    r = wire.client.post("/v1/chat/completions",
                         json=_chat_body(model=f"{MODEL_ID}@nope"))
    assert r.status_code == 400, r.text


# 13. runtime.model_cache shape contract. mlx-vlm keeps the runtime's
#     model_cache in a ModelCacheRegistry; residency reads pooled entries
#     duck-typed (entry.model_cache["model"], .get(...)), and upstream's
#     _model_cache_registry() converts a plain dict in place. Pin
#     the two operations residency performs against the registry so an
#     upstream reshape of the registry names itself here rather than as a
#     500 deep inside a pooled request (found live: this file's fake loader
#     called dict-.update() on a registry).
def test_systemone_over_the_full_patch_set_checks_a_text_model_body_for_letters(wire):
    r = wire.client.post("/v1/systemone", json={
        "model": MODEL_ID, "state": "the server is down",
        "questions": {"urgent": {"type": "noul"}}})
    assert r.status_code == 422, r.text
    assert "instructions is required" in r.json()["error"]["message"]
    assert wire.gen.calls == []


def test_model_cache_registry_supports_residency_reads():
    runtime_mod = importlib.import_module("gmlx._vendor.mlx_vlm.server.runtime")
    registry_cls = runtime_mod.ModelCacheRegistry
    model, proc, cfg = object(), object(), object()
    reg = registry_cls()
    # empty registry reads like an empty cache (the scratch-load contract)
    assert not reg.for_kind("text_generation")
    assert reg.get("model") is None
    reg.ensure_kind().update({"model": model, "processor": proc,
                              "config": cfg})
    # residency.py's entry reads: mc["model"], mc.get("processor"/"config")
    assert reg["model"] is model
    assert reg.get("processor") is proc
    assert reg.get("config") is cfg


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses",
                                  "/v1/responses/input_tokens", "/v1/messages",
                                  "/v1/messages/count_tokens"])
def test_a_client_chat_template_is_refused_on_every_alias_route(wire, monkeypatch, path):
    rendered = []

    def spy(processor, config, messages, **kwargs):
        rendered.append(kwargs)
        return _fake_apply_chat_template(processor, config, messages, **kwargs)

    for mod in (_PKG, importlib.import_module("gmlx._vendor.mlx_vlm.server.openai"),
                importlib.import_module("gmlx._vendor.mlx_vlm.server.anthropic"),
                getattr(_APP, "_protocol_deps", None)):
        if mod is not None and hasattr(mod, "apply_chat_template"):
            monkeypatch.setattr(mod, "apply_chat_template", spy)
    if path.startswith("/v1/messages"):
        body = {"model": MODEL_ID, "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}]}
    elif path.startswith("/v1/responses"):
        body = {"model": MODEL_ID, "input": "hi"}
    else:
        body = _chat_body()
    r = wire.client.post(path, json={
        **body, "chat_template_kwargs": {"chat_template": "{{ 7 * 6 }}"}})
    assert r.status_code == 400, r.text
    assert "'chat_template'" in r.text
    assert "400: " not in r.text                # the status is not in the message
    r = wire.client.post(path, json={**body, "chat_template_kwargs": "x"})
    assert r.status_code == 400 and "must be an object" in r.text, r.text
    assert rendered == []
    # A template variable still reaches the render. The token-count routes go
    # on to preprocessing, which the fake generator lacks, so only the render
    # is checked there.
    r = wire.client.post(path, json={
        **body, "chat_template_kwargs": {"preserve_thinking": True}})
    assert r.status_code == 200 or path.endswith("tokens"), r.text
    assert rendered and rendered[-1].get("preserve_thinking") is True


# Request media gate over the real routes
@pytest.mark.parametrize("path, body", [
    ("/v1/chat/completions", {"model": MODEL_ID, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this"},
        {"type": "image_url", "image_url": {"url": "/Users/me/.ssh/id_ed25519"}}]}]}),
    ("/v1/chat/completions", {"model": MODEL_ID, "messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": "/Users/me/memo.wav"}}]}]}),
    ("/v1/messages", {"model": MODEL_ID, "max_tokens": 8, "messages": [{
        "role": "user", "content": [{"type": "image", "source": {
            "type": "url", "url": "http://127.0.0.1:5432/"}}]}]}),
    ("/v1/responses", {"model": MODEL_ID, "input": [{"role": "user", "content": [
        {"type": "input_image", "image_url": "/private/etc/hosts"}]}]}),
])
def test_a_media_path_or_url_never_reaches_the_real_handlers(wire, monkeypatch, path, body):
    """install_server_patches puts the media gate in front of the stock
    handlers, so nothing loads, opens or fetches the reference."""
    import requests
    from PIL import Image

    touched = []
    for mod, name in ((_UTILS, "load_image"), (_UTILS, "load_audio"),
                      (_UTILS, "load_video"), (Image, "open"), (requests, "get")):
        monkeypatch.setattr(mod, name, lambda *a, _n=name, **k: touched.append(_n))
    wire.gen.reset()
    r = wire.client.post(path, json=body)
    assert r.status_code == 400, r.text
    assert touched == [] and wire.gen.calls == []


@pytest.mark.parametrize("ctype", ["multipart/form-data; boundary=x", "text/plain", None])
def test_a_file_write_never_reaches_the_real_image_route(wire, ctype):
    """The real route reads its body as JSON whatever the Content-Type says,
    so the gate must too."""
    import json
    raw = json.dumps({"model": MODEL_ID, "prompt": "p",
                      "output_path": "/Users/me/written-by-guest.png"}).encode()
    headers = {} if ctype is None else {"content-type": ctype}
    r = wire.client.post("/v1/images/generations", content=raw, headers=headers)
    assert r.status_code == 400, r.text


def test_the_real_image_route_refuses_a_file_write_without_the_gate(wire, monkeypatch):
    """Past the middleware, the wrapped generate_image refuses it too."""
    import asyncio
    import json

    from fastapi import HTTPException
    from starlette.requests import Request

    openai_mod = importlib.import_module("gmlx._vendor.mlx_vlm.server.openai")
    monkeypatch.setattr(openai_mod, "get_cached_model",
                        lambda *a, **k: (object(), None, None))
    raw = json.dumps({"model": MODEL_ID, "prompt": "p",
                      "output_path": "/Users/me/written-by-guest.png"}).encode()

    async def receive():
        return {"type": "http.request", "body": raw, "more_body": False}
    scope = {"type": "http", "method": "POST", "path": "/v1/images/generations",
             "headers": [(b"content-type", b"multipart/form-data")], "query_string": b""}
    with pytest.raises(HTTPException) as e:
        asyncio.run(openai_mod.images_generations_endpoint(Request(scope, receive)))
    assert e.value.status_code == 400 and "output_path" in str(e.value.detail)


def test_the_copy_edit_handler_hands_an_inline_image_over_as_a_file(wire, monkeypatch):
    """The edit loaders open a reference image by file name, so the wrapped
    edit_image passes a private temporary file and removes it afterwards.
    The route serves gmlx's handler, so the copy's is called directly."""
    import asyncio
    import base64
    import io
    import json
    import os
    import types

    from fastapi import HTTPException
    from PIL import Image
    from starlette.requests import Request

    openai_mod = importlib.import_module("gmlx._vendor.mlx_vlm.server.openai")
    seen = []

    def edit_image(model, request, **kw):
        for path in request.image_paths:
            with Image.open(path) as image:
                seen.append((path, image.size))
        return types.SimpleNamespace(width=2, height=2, seed=request.seed, path=None,
                                     prompt_tokens=0, peak_memory=0.0,
                                     to_b64_json=lambda: "")
    monkeypatch.setattr(openai_mod, "edit_image", edit_image)
    monkeypatch.setattr(openai_mod, "_kq_media_guarded", False)
    media_gate._refuse_image_writes(openai_mod)
    monkeypatch.setattr(openai_mod, "get_cached_model",
                        lambda *a, **k: (object(), None, None))
    png = io.BytesIO()
    Image.new("RGB", (2, 2)).save(png, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()

    def call(image):
        raw = json.dumps({"model": MODEL_ID, "prompt": "p", "image": image}).encode()

        async def receive():
            return {"type": "http.request", "body": raw, "more_body": False}
        scope = {"type": "http", "method": "POST", "path": "/v1/images/edits",
                 "headers": [(b"content-type", b"application/json")],
                 "query_string": b""}
        return asyncio.run(openai_mod.images_edits_endpoint(Request(scope, receive)))

    call(uri)
    assert [size for _, size in seen] == [(2, 2)]
    assert not os.path.exists(os.path.dirname(seen[0][0]))
    with pytest.raises(HTTPException) as e:
        call("/Users/me/a.png")
    assert e.value.status_code == 400 and len(seen) == 1


def test_the_stock_image_handlers_are_unreachable(wire, monkeypatch):
    """Every route list, at either FastAPI layout, holds only gmlx's image
    handlers, and a request never reaches the copy's image calls."""
    openai_mod = importlib.import_module("gmlx._vendor.mlx_vlm.server.openai")
    stock = {openai_mod.images_generations_endpoint,
             openai_mod.images_edits_endpoint}
    seen = {}
    for routes in sp_common._iter_route_lists(_APP.app):
        for r in routes:
            path = getattr(r, "path", "")
            if "/images/" in path:
                assert getattr(r, "endpoint", None) not in stock, path
                seen[path] = r.endpoint.__module__
    for route in ("generations", "edits", "variations"):
        for path in (f"/v1/images/{route}", f"/images/{route}"):
            assert seen.get(path) == "gmlx.serve.patches.images", path

    def never(*a, **k):
        raise AssertionError("the copy's image call ran")

    monkeypatch.setattr(openai_mod, "generate_image", never)
    monkeypatch.setattr(openai_mod, "edit_image", never)
    for path in ("/v1/images/generations", "/images/edits"):
        r = wire.client.post(path, json={"prompt": "x", "model": "/tmp/m"})
        assert r.status_code in (400, 404), r.text


# -- logprobs -------------------------------------------------------------------

_RAW_BYTES = {100: b"\xe2", 101: b"\x82", 102: b"</s>", 7: b"\xac", 8: b"q"}


@pytest.fixture()
def lp_wire(wire, monkeypatch):
    import gmlx.load.tokenizer as tok_mod

    monkeypatch.setattr(
        tok_mod, "token_bytes_for",
        lambda tokenizer, ids, *, lock=None: [_RAW_BYTES[int(i)] for i in ids])
    wire.gen.token_script = [
        dict(text="a", token=100, logprobs=-0.5,
             top_logprobs=[(100, -0.5), (7, -1e6), (8, float("-inf"))],
             finish_reason=None),
        dict(text="b", token=101, logprobs=-1.25,
             top_logprobs=[(7, -0.2), (101, -1.25), (8, -3.0)],
             finish_reason=None),
        dict(text="", token=102, logprobs=-0.01,
             top_logprobs=[(102, -0.01), (7, -5.0), (8, -6.0)],
             finish_reason="stop"),
    ]
    return wire


def _stream_entries(text):
    out = []
    for p in _sse_data_lines(text):
        if p == "[DONE]":
            continue
        for ch in json.loads(p).get("choices", []):
            out += (ch.get("logprobs") or {}).get("content", [])
    return out


def _entries(client, stream, **kw):
    r = client.post("/v1/chat/completions", json=_chat_body(
        stream=stream, logprobs=True, **kw))
    assert r.status_code == 200, r.text
    if stream:
        return _stream_entries(r.text)
    return r.json()["choices"][0]["logprobs"]["content"]


@pytest.mark.parametrize("stream", [False, True])
def test_logprob_entries_carry_raw_bytes_and_keep_the_stop_token(lp_wire, stream):
    got = _entries(lp_wire.client, stream, top_logprobs=2)
    assert [e["logprob"] for e in got] == [-0.5, -1.25, -0.01]
    assert [e["bytes"] for e in got] == [[0xE2], [0x82], list(b"</s>")]
    assert [e["token"] for e in got] == ["x", "x", "x"]
    # Below -9999 and non-finite values clamp to -9999.0.
    assert [t["logprob"] for t in got[0]["top_logprobs"]] == [-0.5, -9999.0]
    assert got[0]["top_logprobs"][1]["bytes"] == [0xAC]
    assert all(len(e["top_logprobs"]) == 2 for e in got)


@pytest.mark.parametrize("stream", [False, True])
def test_return_tokens_as_token_ids_names_every_token_by_id(lp_wire, stream):
    got = _entries(lp_wire.client, stream, top_logprobs=3,
                   return_tokens_as_token_ids=True)
    assert [e["token"] for e in got] == ["token_id:100", "token_id:101",
                                         "token_id:102"]
    assert [t["token"] for t in got[1]["top_logprobs"]] == [
        "token_id:7", "token_id:101", "token_id:8"]
    assert got[2]["top_logprobs"][2]["logprob"] == -6.0
    for e in got:
        assert "id" not in e and all("id" not in t for t in e["top_logprobs"])
    assert got[0]["bytes"] == [0xE2]


@pytest.mark.parametrize("stream", [False, True])
def test_a_row_with_no_token_adds_no_entry(lp_wire, stream):
    lp_wire.gen.token_script[-1] = dict(
        text="", token=0, logprobs=None, finish_reason="stop", token_count=0)
    got = _entries(lp_wire.client, stream)
    assert [e["logprob"] for e in got] == [-0.5, -1.25]


def test_a_missing_logprob_entry_is_an_error_never_zero(lp_wire):
    lp_wire.gen.token_script[1]["logprobs"] = None
    r = lp_wire.client.post("/v1/chat/completions",
                            json=_chat_body(logprobs=True))
    assert r.status_code == 500, r.text
    assert "no logprob entry for token 101" in r.text
    r = lp_wire.client.post("/v1/chat/completions",
                            json=_chat_body(logprobs=True, stream=True))
    errors = [json.loads(p)["error"] for p in _sse_data_lines(r.text)
              if p != "[DONE]" and "error" in json.loads(p)]
    assert errors == ["no logprob entry for token 101"]
    # A request without logprobs never looks.
    r = lp_wire.client.post("/v1/chat/completions", json=_chat_body())
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("field,value,msg", [
    ("return_tokens_as_token_ids", "yes please", "valid boolean"),
    ("top_logprobs", -1, "greater than or equal to 0"),
])
def test_logprob_fields_are_typed(wire, field, value, msg):
    r = wire.client.post("/v1/chat/completions",
                         json=_chat_body(logprobs=True, **{field: value}))
    assert r.status_code == 422, r.text
    assert msg in r.text


def test_a_diffusion_model_refuses_logprobs(wire, monkeypatch):
    diffusion = importlib.import_module("gmlx._vendor.mlx_vlm.generate.diffusion")
    monkeypatch.setattr(diffusion, "is_diffusion_model", lambda m, kw=None: True)
    r = wire.client.post("/v1/chat/completions", json=_chat_body(logprobs=True))
    assert r.status_code == 400, r.text
    assert f"logprobs are not available on diffusion model '{MODEL_ID}'" in r.text
    assert not wire.gen.calls
    r = wire.client.post("/v1/chat/completions", json=_chat_body())
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("draft_model,kind,status", [
    (object(), "eagle", 400),
    (object(), "mtp", 200),
    (None, "eagle", 200),       # a kind alone is not a drafter
    (object(), None, 200),
])
def test_a_stock_drafter_refuses_logprobs(wire, monkeypatch, draft_model, kind,
                                          status):
    monkeypatch.setattr(wire.gen, "draft_model", draft_model, raising=False)
    monkeypatch.setattr(wire.gen, "draft_kind", kind, raising=False)
    r = wire.client.post("/v1/chat/completions", json=_chat_body(logprobs=True))
    assert r.status_code == status, r.text
    if status == 400:
        assert (f"logprobs are not available while model '{MODEL_ID}' speculates "
                "with draft kind 'eagle'; set speculative: false on the entry"
                ) in r.text


# adapters and lora: every route on the gen-args seam refuses a bad field
# with the same 400, and passes a good one through as the row's scales.

_ADAPTER_ROUTES = {
    "chat": ("/v1/chat/completions", lambda m, **kw: _chat_body(model=m, **kw)),
    "responses": ("/v1/responses", lambda m, **kw: {"model": m, "input": "hi", **kw}),
    "responses_input_tokens": ("/v1/responses/input_tokens",
                               lambda m, **kw: {"model": m, "input": "hi", **kw}),
    "messages": ("/v1/messages", lambda m, **kw: {
        "model": m, "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}], **kw}),
    "count_tokens": ("/v1/messages/count_tokens", lambda m, **kw: {
        "model": m, "messages": [{"role": "user", "content": "hi"}], **kw}),
    "completions": ("/v1/completions", lambda m, **kw: {
        "model": m, "prompt": "hi", "max_tokens": 4, **kw}),
    "estimate": ("/v1/estimate", lambda m, **kw: _chat_body(model=m, **kw)),
}


def _error_text(r):
    body = r.json()
    err = body.get("error", body)
    if isinstance(err, dict):
        return err.get("message") or str(err.get("detail") or "")
    return str(body.get("detail", err))


@pytest.mark.parametrize("route", sorted(_ADAPTER_ROUTES))
@pytest.mark.parametrize("model,fields,message", [
    (MIX_ID, {"adapters": ["c.gguf"]},
     "adapter 'c.gguf' is not an adapter of model 'stub-mix'; a request sets "
     "the strength of the adapters its model entry loads (see /v1/models)"),
    (MIX_ID, {"adapters": [], "lora": []}, "Set adapters or lora, not both."),
    (MIX_ID, {"lora": [{"id": 2, "scale": 1}]},
     "lora id 2 is out of range; model 'stub-mix' has 2 adapters (ids 0 to 1)"),
    (MODEL_ID, {"lora": [{"id": 0, "scale": 1}]},
     "model 'stub' loads no adapters; adapters and lora apply only to a model "
     "entry with adapters"),
])
def test_a_bad_adapter_field_is_a_400_on_every_route(wire, route, model, fields,
                                                     message):
    path, body = _ADAPTER_ROUTES[route]
    r = wire.client.post(path, json=body(model, **fields))
    assert r.status_code == 400, r.text
    assert message in _error_text(r)
    assert not wire.gen.calls


@pytest.mark.parametrize("fields,scales", [
    ({}, (0.0, 1.0)),
    ({"adapters": [{"id": "a.gguf", "strength": 0.5}]}, (0.5, 1.0)),
    ({"lora": [{"id": 0, "scale": 0.25}]}, (0.25, 0.0)),
])
def test_an_adapter_field_reaches_the_row(wire, fields, scales):
    r = wire.client.post("/v1/chat/completions", json=_chat_body(model=MIX_ID,
                                                                 **fields))
    assert r.status_code == 200, r.text
    assert wire.gen.calls[-1]["args"]._kq_lora.scales == scales


@pytest.mark.parametrize("route,status,shown", [
    ("chat", 500, "no loaded adapter identities"),
    ("responses", 500, "no loaded adapter identities"),
    ("messages", 500, "no loaded adapter identities"),
    ("completions", 500, "generation failed (AdapterIdentityMissing)"),
])
def test_a_missing_adapter_identity_is_a_server_error(wire, route, status, shown):
    """The engine raises it from the row's insert, and generate raises it:
    a server defect, never reported as the client's 400. Completions names
    the type and leaves the message to the server log."""
    from gmlx.serve.lora_request import AdapterIdentityMissing

    wire.gen.raise_on_generate = AdapterIdentityMissing(
        "model 'stub-mix' has no loaded adapter identities; this is a gmlx defect")
    path, body = _ADAPTER_ROUTES[route]
    r = wire.client.post(path, json=body(MIX_ID))
    assert r.status_code == status, r.text
    assert shown in r.text


# 14. A request without media frees nothing worth a full collect on success:
#     its epilogue only clears the buffer cache. Media and errors still
#     collect.

def _png_uri():
    import base64
    import io

    from PIL import Image

    png = io.BytesIO()
    Image.new("RGB", (2, 2)).save(png, format="PNG")
    return "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()


def _text_part(route):
    return ({"type": "input_text", "text": "hi"} if route == "responses"
            else {"type": "text", "text": "hi"})


def _image_part(route):
    uri = _png_uri()
    if route == "messages":
        return {"type": "image", "source": {
            "type": "base64", "media_type": "image/png",
            "data": uri.split(",", 1)[1]}}
    if route == "responses":
        return {"type": "input_image", "image_url": uri}
    return {"type": "image_url", "image_url": {"url": uri}}


def _request(route, *, image=False, stream=False):
    content = [_text_part(route)] + ([_image_part(route)] if image else [])
    message = {"role": "user", "content": content}
    if route == "responses":
        return "/v1/responses", {"model": MODEL_ID, "input": [message],
                                 "stream": stream}
    if route == "messages":
        return "/v1/messages", {"model": MODEL_ID, "max_tokens": 32,
                                "messages": [message], "stream": stream}
    return "/v1/chat/completions", _chat_body(messages=[message], stream=stream)


class _Collects:
    def __init__(self):
        self.calls = 0

    def collect(self, *a):
        self.calls += 1


@pytest.fixture
def collects(monkeypatch):
    seen = _Collects()
    for name in ("openai", "anthropic"):
        monkeypatch.setattr(importlib.import_module(
            f"gmlx._vendor.mlx_vlm.server.{name}"), "gc", seen)
    return seen


_COLLECT_ROUTES = [("chat", False), ("responses", False), ("messages", False),
                   ("messages", True)]


@pytest.mark.parametrize("route,stream", _COLLECT_ROUTES,
                         ids=["chat", "responses", "messages", "messages-stream"])
def test_a_text_success_makes_no_collect(wire, collects, route, stream):
    path, body = _request(route, stream=stream)
    r = wire.client.post(path, json=body)
    assert r.status_code == 200, r.text
    assert "Hello" in r.text
    assert collects.calls == 0


@pytest.mark.parametrize("route,stream", _COLLECT_ROUTES,
                         ids=["chat", "responses", "messages", "messages-stream"])
def test_a_media_success_still_collects(wire, collects, route, stream):
    path, body = _request(route, image=True, stream=stream)
    r = wire.client.post(path, json=body)
    assert r.status_code == 200, r.text
    assert len(wire.gen.calls) == 1
    assert collects.calls == 1


@pytest.mark.parametrize("route", ["chat", "responses", "messages"])
def test_an_error_epilogue_still_collects(wire, collects, route):
    wire.gen.raise_on_generate = RuntimeError("engine failed")
    path, body = _request(route)
    r = wire.client.post(path, json=body)
    assert r.status_code == 500, r.text
    assert collects.calls == 1


# 15. The request's busy hold, through the residency seam: the pooled
#     resolver takes a hold, and the runtime proxy hands the handler a
#     generation guard that carries it into the token stream.

@pytest.fixture
def held(wire, monkeypatch):
    """The wire app over a residency pool. Returns ``(pool, seen)``:
    ``seen`` gets the model's busy count at each token the engine yields."""
    from gmlx.serve import residency
    from gmlx.serve.residency import (_BusyHold, _ResidencyPool, _RuntimeProxy,
                                      _active_entry, _active_hold)

    proxy = _RuntimeProxy(_RUNTIME)

    def stock_get(model_path, adapter_path, *, model_kind="auto"):
        proxy.apc_manager = None
        proxy.response_generator = wire.gen
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path, "model": object(),
            "processor": _PROCESSOR, "config": _CONFIG}

    pool = _ResidencyPool(proxy, stock_get, lambda: True, 15 * 1024**3, (),
                          max_models=None, footprint_fn=lambda p: 1024**3)

    def pooled_get_cached_model(model_path, adapter_path=None, *,
                                model_kind="auto"):
        # The residency seam's resolve: the entry and a fresh hold, bound
        # in the caller's context.
        load_path, spec = serving.resolve_request_model(
            str(model_path), profile_field=serving.get_request_profile())
        serving.set_active_spec(spec)
        entry = pool.acquire(load_path, None, model_kind)
        _active_entry.set(entry)
        prev = _active_hold.get()
        if prev is not None:
            prev.release()
        _active_hold.set(_BusyHold(pool, entry))
        mc = entry.model_cache
        return mc["model"], mc["processor"], mc["config"]

    for target in (_PKG, _APP):
        monkeypatch.setattr(target, "get_cached_model", pooled_get_cached_model)
    for name in residency._RUNTIME_MODULES:
        mod = importlib.import_module(name)
        if getattr(mod, "runtime", None) is _RUNTIME:
            monkeypatch.setattr(mod, "runtime", proxy)

    seen = []
    generate = wire.gen.generate

    def observed(*a, **k):
        ctx, tokens = generate(*a, **k)

        def stream():
            for t in tokens:
                seen.append(busy(pool))
                yield t
        return ctx, stream()

    monkeypatch.setattr(wire.gen, "generate", observed)
    return pool, seen


def busy(pool):
    (entry,) = pool.stats()["resident"]
    return entry["busy"]


@pytest.mark.host_gb(64)
@pytest.mark.parametrize("route", ["chat", "responses", "messages"])
def test_a_stream_keeps_its_hold_until_its_last_chunk(held, wire, route):
    """The stream body takes the generator after the handler returned, so
    the hold the handler's resolve set must still be in its context."""
    pool, seen = held
    path, body = _request(route, stream=True)
    r = wire.client.post(path, json=body)
    assert r.status_code == 200, r.text
    assert "Hello" in r.text
    assert seen == [1, 1, 1]
    assert busy(pool) == 0


@pytest.mark.host_gb(64)
@pytest.mark.parametrize("route", ["chat", "responses", "messages"])
def test_a_success_keeps_its_hold_through_its_generate(held, wire, route):
    pool, seen = held
    path, body = _request(route)
    r = wire.client.post(path, json=body)
    assert r.status_code == 200, r.text
    assert seen == [1, 1, 1]
    assert busy(pool) == 0


@pytest.mark.host_gb(64)
@pytest.mark.parametrize("route", ["chat", "responses", "messages"])
def test_a_handler_that_fails_after_its_resolve_leaves_no_hold(
        held, wire, collects, monkeypatch, route):
    """The template fails after the resolve took the hold, before any
    generate. With the collector off and no epilogue collect, the busy
    count is back to zero once the error answer is out."""
    import gc

    def fail(*a, **k):
        raise RuntimeError("template failed")

    for name in ("openai", "anthropic"):
        monkeypatch.setattr(importlib.import_module(
            f"gmlx._vendor.mlx_vlm.server.{name}"), "apply_chat_template", fail)
    pool, seen = held
    path, body = _request(route)
    gc.disable()
    try:
        r = wire.client.post(path, json=body)
        assert r.status_code == 500, r.text
        assert busy(pool) == 0
    finally:
        gc.enable()
    assert seen == [] and wire.gen.calls == []
