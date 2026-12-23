#!/usr/bin/env python3
"""Config-driven HTTP-surface patches: sampling-profile injection, /v1/models
override, HF gate, runtime-snapshot enrichment, pool-aware /unload, resolver
error handlers. CPU-only - the pure helpers run directly and the installs are
checked by their effect on the (snapshot/restored) mlx-vlm modules; no live
server, no model load."""
from __future__ import annotations

import importlib
import os
import sys
import time
import types

import pytest

pytest.importorskip("gmlx._vendor.mlx_vlm")

import gmlx.serve.patches as sp  # noqa: E402
from gmlx.serve.patches import _common as sp_common  # noqa: E402
from gmlx.serve.patches import chat_behavior as sp_chat  # noqa: E402
from gmlx.serve.patches import hardening as sp_hardening  # noqa: E402
from gmlx.serve.patches import request_flow as sp_flow  # noqa: E402
from gmlx.serve.patches import routes as sp_routes  # noqa: E402
from gmlx.serve.patches import sampling as sp_sampling  # noqa: E402
import gmlx.serve.bridge_vlm as serving  # noqa: E402
from gmlx.config import ResolvedModel, build_config  # noqa: E402

_APP = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
_UTILS = importlib.import_module("gmlx._vendor.mlx_vlm.utils")
_PKG = importlib.import_module("gmlx._vendor.mlx_vlm.server")




def _spec(**sampling):
    return ResolvedModel(id="m", path="/p", sampling=sampling, load={}, cache={},
                         system=None, speculative=False, mmproj=None,
                         draft_gguf=None, pin=False, ttl_s=None)




class _FakeThinkTok:
    """Encodes the three control strings the criteria resolves."""
    _MAP = {"<think>": [99], "</think>": [100], "\n": [10]}

    def encode(self, text, add_special_tokens=True):
        return self._MAP.get(text, [7])






# 2. gen-args wrapper reference swap
def test_install_wraps_build_gen_args_and_injects():
    def stub(request, processor=None, tenant_id=None):
        return types.SimpleNamespace(temperature=0.7, top_p=0.95, max_tokens=512)

    _APP._build_gen_args = stub
    sp.install_gen_args_profile_injection()
    assert _APP._build_gen_args is not stub                     # wrapped

    spec = _spec(temperature=0.2, top_p=0.9, max_tokens=2048)
    tok = serving.set_active_spec(spec)
    try:
        req = types.SimpleNamespace(model_fields_set=set())
        args = _APP._build_gen_args(req)
    finally:
        serving.reset_active_spec(tok)
    assert (args.temperature, args.top_p, args.max_tokens) == (0.2, 0.9, 2048)


def test_install_gen_args_idempotent():
    sp.install_gen_args_profile_injection()
    first = _APP._build_gen_args
    sp.install_gen_args_profile_injection()
    assert _APP._build_gen_args is first


def test_gen_arg_keys_exist_upstream():
    """Drift guard: every injection key must be a declared GenerationArguments
    field and every request-field alias a declared field on some mlx-vlm request
    schema or a request extra a gmlx patch reads (``_GMLX_CONSUMED``) - a
    rename upstream turns a silent injection no-op into a red X."""
    import dataclasses

    from gmlx.serve.patches import api_contract
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    schemas = importlib.import_module("gmlx._vendor.mlx_vlm.server.schemas")
    ga_fields = {f.name for f in dataclasses.fields(gen.GenerationArguments)}
    request_fields = set(api_contract._GMLX_CONSUMED)
    for cls in (schemas.ChatRequest, schemas.AnthropicRequest,
                schemas.OpenAIRequest):
        request_fields |= set(cls.model_fields)
    for key, req_names in sp_sampling._GEN_ARG_REQUEST_FIELDS.items():
        assert key in ga_fields, \
            f"{key!r} is not a GenerationArguments field anymore"
        for name in req_names:
            assert name in request_fields, \
                f"{name!r} is neither a request schema field nor a gmlx extra"


def test_inject_profile_sampling_on_real_gen_args():
    """End-to-end over the REAL seam: a real ChatRequest through the real
    _build_gen_args, with the injection installed - profile values land on the
    real GenerationArguments and a client-set field still wins."""
    schemas = importlib.import_module("gmlx._vendor.mlx_vlm.server.schemas")
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    sp.install_gen_args_profile_injection()
    spec = _spec(temperature=0.15, top_p=0.8, top_k=40, min_p=0.05,
                 max_tokens=777)
    req = schemas.ChatRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], top_k=7)
    tok = serving.set_active_spec(spec)
    try:
        args = _APP._build_gen_args(req)
    finally:
        serving.reset_active_spec(tok)
    assert isinstance(args, gen.GenerationArguments)
    assert args.temperature == 0.15          # injected (unset on the request)
    assert args.top_p == 0.8
    assert args.min_p == 0.05
    assert args.max_tokens == 777
    assert args.top_k == 7                   # client set it -> request wins


# 3. /v1/models payload + route override
def _register(doc):
    serving.register_resolved_models(build_config(doc))




# 6b. /v1/keep - the keep tier (TTL-exempt, LRU-eligible)
class _FakeKeepPool:
    def __init__(self):
        self.kept = []

    def set_keep(self, path, keep):
        self.kept.append((path, keep))




# 7. vanilla streaming chunks (exclude_none) - the Open WebUI blank-render fix
def _stream_schemas():
    s = importlib.import_module("gmlx._vendor.mlx_vlm.server.schemas")
    return s.ChatStreamChunk, s.ChatStreamChoice, s.ChatMessage, s.UsageStats, s.GenerationTimings


def test_stream_chunk_drops_null_fields_keeps_content():
    """mlx-vlm serialises content chunks with ``timings: null`` (+ other null
    fields). The patch must strip them so the chunk is byte-vanilla OpenAI while
    the actual delta content survives."""
    Chunk, Choice, Msg, _, _ = _stream_schemas()
    sp.install_vanilla_stream_chunks()
    out = Chunk(model="m", choices=[Choice(
        index=0, finish_reason=None, delta=Msg(role="assistant", content="Hi"))]
    ).model_dump_json()
    assert "null" not in out                       # no timings:null/usage:null/etc
    assert '"timings"' not in out and '"usage"' not in out
    assert '"reasoning"' not in out and '"tool_calls"' not in out
    assert '"content":"Hi"' in out and '"role":"assistant"' in out


def test_stream_chunk_keeps_real_usage_and_timings():
    """The final chunk's populated ``usage``/``timings`` dicts (and an empty
    ``choices: []``) are real values, not ``None`` - they must be preserved."""
    Chunk, _, _, Usage, Timings = _stream_schemas()
    sp.install_vanilla_stream_chunks()
    timings = Timings(**{f: 0.0 for f, info in Timings.model_fields.items()
                         if info.is_required()})
    out = Chunk(model="m", choices=[],
                usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
                timings=timings).model_dump_json()
    assert '"usage"' in out and '"timings"' in out and '"choices":[]' in out


def test_stream_chunk_unblocks_open_webui_usage_merge():
    """Reproduces the exact relay line that dropped every content chunk:
    ``raw_usage.update(chunk.get("timings", {}))`` raised ``TypeError`` on our
    ``timings: null``. After the patch the key is absent, so the merge is a
    no-op instead of a crash."""
    import json

    Chunk, Choice, Msg, _, _ = _stream_schemas()
    sp.install_vanilla_stream_chunks()
    chunk = json.loads(Chunk(model="m", choices=[Choice(
        index=0, delta=Msg(role="assistant", content="Hi"))]).model_dump_json())
    raw_usage = chunk.get("usage", {}) or {}
    raw_usage.update(chunk.get("timings", {}))     # was: {}.update(None) -> TypeError
    assert raw_usage == {}


def test_install_vanilla_stream_chunks_idempotent():
    Chunk, _, _, _, _ = _stream_schemas()
    sp.install_vanilla_stream_chunks()
    once = Chunk.model_dump_json
    sp.install_vanilla_stream_chunks()
    assert Chunk.model_dump_json is once           # not re-wrapped


# 8. aux-route request logging - audio/embeddings bypass the metrics funnel AND
# have their uvicorn access line filtered (they sit in _TIMED_PATHS), so without
# an explicit [req] line they go dark. These assert each emits one.
def test_log_aux_request_format(capsys):
    sp_routes._log_aux_request("/v1/audio/speech", "kokoro", time.monotonic() - 0.5,
                        voice="af_heart", chars=12, bytes=34000)
    line = capsys.readouterr().out.strip()
    assert line.startswith("[req] ")
    assert "/v1/audio/speech kokoro" in line
    assert "voice=af_heart" in line and "chars=12" in line and "bytes=34000" in line
    assert "total=" in line and line.endswith("s")


def test_log_aux_request_failed_status_and_skips_none(capsys):
    sp_routes._log_aux_request("/v1/embeddings", "qwen3-embed", time.monotonic(),
                        status="failed", inputs=None, error="RuntimeError")
    line = capsys.readouterr().out.strip()
    assert "/v1/embeddings qwen3-embed failed" in line
    assert "inputs=" not in line                    # None-valued fields dropped
    assert "error=RuntimeError" in line


def test_speech_route_emits_req_line(monkeypatch, capsys):
    from fastapi.testclient import TestClient

    import gmlx.serve.tts as tts
    monkeypatch.setattr(tts, "run_synthesis",
                        lambda *a, **k: (b"AUDIODATA", "audio/mpeg"))
    sp.install_audio_speech_route("mlx-community/Kokoro-82M-bf16")
    client = TestClient(_APP.app)
    r = client.post("/v1/audio/speech",
                    json={"model": "tts-1", "voice": "af_heart",
                          "input": "hello there"})
    assert r.status_code == 200 and r.content == b"AUDIODATA"
    out = capsys.readouterr().out
    assert "[req]" in out and "/v1/audio/speech" in out
    assert "voice=af_heart" in out and "chars=11" in out and "bytes=9" in out


def test_embeddings_route_emits_req_line(monkeypatch, capsys):
    from fastapi.testclient import TestClient

    import gmlx.serve.embeddings as emb
    payload = {"object": "list", "data": [{"embedding": [0.1, 0.2, 0.3]}],
               "model": "m", "usage": {"prompt_tokens": 7}}
    monkeypatch.setattr(emb, "run_embeddings", lambda *a, **k: payload)
    sp.install_embeddings_route("Qwen/Qwen3-Embedding-0.6B")
    client = TestClient(_APP.app)
    r = client.post("/v1/embeddings",
                    json={"model": "text-embedding-3-small", "input": "hi"})
    assert r.status_code == 200
    out = capsys.readouterr().out
    assert "/v1/embeddings" in out and "inputs=1" in out
    assert "dims=3" in out and "tokens=7" in out


def test_transcriptions_route_emits_req_line(monkeypatch, capsys):
    pytest.importorskip("multipart")               # python-multipart (stt extra)
    from fastapi.testclient import TestClient

    import gmlx.serve.stt as stt
    monkeypatch.setattr(stt, "run_transcription",
                        lambda *a, **k: ({"text": "hi"}, "application/json"))
    sp.install_audio_transcription_route("mlx-community/whisper-large-v3-turbo")
    client = TestClient(_APP.app)
    r = client.post("/v1/audio/transcriptions",
                    files={"file": ("a.wav", b"RIFF", "audio/wav")},
                    data={"model": "whisper-1"})
    assert r.status_code == 200
    out = capsys.readouterr().out
    assert "/v1/audio/transcriptions" in out
    assert "file=a.wav" in out and "in_bytes=4" in out




# 6c. /v1/audio/speech - TTS route (mlx-audio stubbed)
def test_speech_route_absent_without_tts():
    """cfg.tts None => 404 on the speech routes (clients feature-detect TTS
    by probing). mlx-vlm >= 0.6.4 registers its own per-request-model speech
    routes at app build, under both the /v1 path and a bare /audio/speech
    alias - the installer must drop both."""
    sp.install_audio_speech_route(None)
    paths = [getattr(r, "path", None) for r in _APP.app.router.routes]
    assert "/v1/audio/speech" not in paths
    assert "/audio/speech" not in paths


def _route_endpoints(path):
    from gmlx.serve.patches._common import _iter_route_lists
    return [r.endpoint for routes in _iter_route_lists(_APP.app) for r in routes
            if getattr(r, "path", None) == path]


def _gmlx_owned(fn) -> bool:
    """gmlx code, not the copy's: the copy's modules start with gmlx too."""
    return (fn.__module__.startswith("gmlx.")
            and not fn.__module__.startswith("gmlx._vendor."))


def test_speech_route_owns_both_aliases_with_tts():
    """With cfg.tts set, gmlx's endpoint serves both speech paths, so a
    client configured without /v1 works, and upstream's per-request-loaded
    route survives at neither."""
    sp.install_audio_speech_route("mlx-community/Kokoro-82M-bf16")
    ours = _route_endpoints("/v1/audio/speech")
    assert len(ours) == 1 and _gmlx_owned(ours[0])
    assert _route_endpoints("/audio/speech") == ours


@pytest.mark.parametrize("install, value, path", [
    ("install_audio_transcription_route", "whisper-turbo", "/v1/audio/transcriptions"),
    ("install_audio_translation_route", "whisper-turbo", "/v1/audio/translations"),
    ("install_audio_voices_route", "mlx-community/Kokoro-82M-bf16", "/v1/audio/voices"),
    ("install_embeddings_route", "/models/embed.gguf", "/v1/embeddings"),
    ("install_rerank_route", "/models/rerank.gguf", "/v1/rerank")])
def test_each_configured_service_serves_both_paths(install, value, path):
    getattr(sp, install)(value)
    ours = _route_endpoints(path)
    assert len(ours) == 1 and _gmlx_owned(ours[0])
    assert _route_endpoints(path.removeprefix("/v1")) == ours


@pytest.mark.parametrize("install, path", [
    ("install_audio_transcription_route", "/v1/audio/transcriptions"),
    ("install_audio_translation_route", "/v1/audio/translations"),
    ("install_audio_speech_route", "/v1/audio/speech"),
    ("install_audio_voices_route", "/v1/audio/voices"),
    ("install_embeddings_route", "/v1/embeddings"),
    ("install_rerank_route", "/v1/rerank")])
def test_an_unconfigured_service_leaves_no_stock_route(install, path):
    # The stock transcription routes run ffmpeg on the upload, and the
    # stock rerank route loads media from any path a document names.
    getattr(sp, install)(None)
    assert _route_endpoints(path) == []
    assert _route_endpoints(path.removeprefix("/v1")) == []


def test_the_runtime_settings_routes_are_removed():
    assert _route_endpoints("/v1/settings")        # the stock app has them
    sp.install_runtime_settings_removal()
    assert _route_endpoints("/v1/settings") == []
    assert _route_endpoints("/settings") == []


def test_speech_route_synthesizes(monkeypatch):
    """POST a real request body (the ``request: Request`` 422 footgun): the
    route must consume JSON and return raw audio bytes with the codec's media
    type, not 422 it away as a query param."""
    from fastapi.testclient import TestClient

    import gmlx.serve.tts as tts

    captured = {}

    def fake_run(text, *, configured_model, model, voice, response_format, speed):
        captured.update(text=text, configured=configured_model, voice=voice,
                        fmt=response_format, speed=speed)
        return b"RIFFfake-wav", "audio/wav"

    monkeypatch.setattr(tts, "run_synthesis", fake_run)
    sp.install_audio_speech_route("mlx-community/Kokoro-82M-bf16")
    client = TestClient(_APP.app)
    r = client.post("/v1/audio/speech", json={
        "model": "tts-1", "input": "hello", "voice": "af_bella",
        "response_format": "wav", "speed": 1.25})
    assert r.status_code == 200, r.text
    assert r.content == b"RIFFfake-wav"
    assert r.headers["content-type"] == "audio/wav"
    assert captured == {"text": "hello", "configured": "mlx-community/Kokoro-82M-bf16",
                        "voice": "af_bella", "fmt": "wav", "speed": "1.25"}


def test_speech_route_maps_request_error_to_4xx(monkeypatch):
    from fastapi.testclient import TestClient

    import gmlx.serve.tts as tts

    def boom(text, **kw):
        raise tts.TTSRequestError(400, "field 'input' is required")

    monkeypatch.setattr(tts, "run_synthesis", boom)
    sp.install_audio_speech_route("mlx-community/Kokoro-82M-bf16")
    client = TestClient(_APP.app)
    r = client.post("/v1/audio/speech", json={"input": ""})
    assert r.status_code == 400
    assert "input" in r.json()["error"]["message"]


def test_models_payload_advertises_tts_when_configured():
    sp.install_models_endpoint_override(tts_model="mlx-community/Kokoro-82M-bf16")
    from fastapi.testclient import TestClient
    client = TestClient(_APP.app)
    data = client.get("/v1/models").json()["data"]
    tts1 = next(m for m in data if m["id"] == "tts-1")
    assert tts1["tts"] is True
    assert tts1["alias_of"] == "mlx-community/Kokoro-82M-bf16"


# embeddings route + models advertisement
EMB_REPO = "mlx-community/all-MiniLM-L6-v2-bf16"


def test_embeddings_route_absent_without_config():
    sp.install_embeddings_route(None)
    paths = [getattr(r, "path", None) for r in _APP.app.router.routes]
    assert "/v1/embeddings" not in paths


def test_embeddings_route_embeds(monkeypatch):
    """POST a real JSON body (the ``request: Request`` 422 footgun): the route
    must consume JSON and return the OpenAI embeddings payload."""
    from fastapi.testclient import TestClient

    import gmlx.serve.embeddings as emb

    captured = {}

    def fake_run(*, configured_model, body, media):
        captured.update(inputs=body["input"], configured=configured_model,
                        model=body["model"], fmt=body["encoding_format"],
                        media=media)
        return {"object": "list",
                "data": [{"object": "embedding", "index": 0,
                          "embedding": [0.1, 0.2]}],
                "model": configured_model,
                "usage": {"prompt_tokens": 4, "total_tokens": 4}}

    monkeypatch.setattr(emb, "run_embeddings", fake_run)
    sp.install_embeddings_route(EMB_REPO)
    client = TestClient(_APP.app)
    r = client.post("/v1/embeddings", json={
        "model": "text-embedding-3-small", "input": ["hi", "yo"],
        "encoding_format": "float"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["data"][0]["embedding"] == [0.1, 0.2]
    assert body["model"] == EMB_REPO
    assert captured == {"inputs": ["hi", "yo"], "configured": EMB_REPO,
                        "model": "text-embedding-3-small", "fmt": "float",
                        "media": None}


def test_embeddings_route_maps_request_error_to_4xx(monkeypatch):
    from fastapi.testclient import TestClient

    import gmlx.serve.embeddings as emb

    def boom(**kw):
        raise emb.EmbeddingsRequestError(400, "field 'input' is required")

    monkeypatch.setattr(emb, "run_embeddings", boom)
    sp.install_embeddings_route(EMB_REPO)
    client = TestClient(_APP.app)
    r = client.post("/v1/embeddings", json={})
    assert r.status_code == 400
    assert "input" in r.json()["error"]["message"]


def test_embeddings_route_unloadable_model_is_typed_501(monkeypatch, tmp_path,
                                                        capsys):
    # A configured model gmlx cannot run: every request gets the reason and
    # the supported models, without the local path, and writes a [req] line.
    import json

    from fastapi.testclient import TestClient

    import gmlx.serve.embeddings as emb

    monkeypatch.setattr(emb, "_UNLOADABLE", {})
    monkeypatch.setattr(emb._EmbeddingsModelHolder, "model", None)
    p = tmp_path / "lfm2-embedder"
    p.mkdir()
    (p / "config.json").write_text(json.dumps({"model_type": "lfm2"}))
    sp.install_embeddings_route(str(p))
    client = TestClient(_APP.app)
    for _ in range(2):
        capsys.readouterr()
        r = client.post("/v1/embeddings", json={"input": "hi"})
        assert r.status_code == 501
        err = r.json()["error"]
        assert err["type"] == "model_unsupported"
        assert err["message"] == (
            "the configured `server.embeddings` model cannot load: model_type "
            "'lfm2' is not a supported embeddings model. Supported: "
            "EmbeddingGemma, EmbeddingGemma 2, BERT, XLM-RoBERTa, ModernBERT "
            "and Qwen3-Embedding.")
        lines = [ln for ln in capsys.readouterr().out.splitlines()
                 if ln.startswith("[req] ")]
        assert len(lines) == 1
        assert f"/v1/embeddings {p} failed" in lines[0]
        assert "error=EmbeddingsModelError" in lines[0]


def test_embeddings_route_malformed_config_is_typed_501(monkeypatch, tmp_path):
    # A config.json that is not valid JSON gives the same 501, not a 500.
    from fastapi.testclient import TestClient

    import gmlx.serve.embeddings as emb

    monkeypatch.setattr(emb, "_UNLOADABLE", {})
    monkeypatch.setattr(emb._EmbeddingsModelHolder, "model", None)
    p = tmp_path / "bge-m3"
    p.mkdir()
    (p / "config.json").write_text("{")
    sp.install_embeddings_route(str(p))
    r = TestClient(_APP.app).post("/v1/embeddings", json={"input": "hi"})
    assert r.status_code == 501
    assert r.json()["error"]["message"].startswith(
        "the configured `server.embeddings` model cannot load: config.json "
        "is not valid JSON (")


def test_embeddings_route_missing_file_is_typed_404(monkeypatch):
    # A deleted embeddings GGUF is disk state, not a server error: the endpoint
    # must answer with a typed 404 naming the config key and the fix - never a
    # raw 500 errno.
    from fastapi.testclient import TestClient

    import gmlx.serve.embeddings as emb

    def boom(**kw):
        raise FileNotFoundError("[Errno 2] No such file: '/lib/e.gguf'")

    monkeypatch.setattr(emb, "run_embeddings", boom)
    sp.install_embeddings_route(EMB_REPO)
    client = TestClient(_APP.app)
    r = client.post("/v1/embeddings", json={"input": "hi"})
    assert r.status_code == 404
    err = r.json()["error"]
    assert err["type"] == "model_file_missing"
    assert "server.embeddings" in err["message"]
    assert "sync-models" in err["message"]


def test_embeddings_route_missing_projector_names_its_key(monkeypatch):
    from fastapi.testclient import TestClient

    import gmlx.serve.embeddings as emb

    def boom(**kw):
        raise emb.ProjectorFileMissing("[Errno 2] No such file: '/lib/mmproj-BF16.gguf'")

    monkeypatch.setattr(emb, "run_embeddings", boom)
    sp.install_embeddings_route(EMB_REPO)
    client = TestClient(_APP.app)
    r = client.post("/v1/embeddings", json={"input": "hi"})
    assert r.status_code == 404
    err = r.json()["error"]
    assert err["type"] == "model_file_missing"
    assert "server.embeddings_mmproj" in err["message"]


def test_models_endpoint_delists_missing_gguf_service(monkeypatch, tmp_path):
    # A GGUF-backed embeddings service whose file is gone must vanish from
    # /v1/models like a chat entry would - and come back with the file.
    import asyncio

    gone = tmp_path / "emb.gguf"
    gone.write_bytes(b"GGUF")
    sp.install_models_endpoint_override(embeddings_model=str(gone))
    route = next(r for r in _APP.app.router.routes
                 if getattr(r, "path", None) == "/v1/models")
    ids = [m["id"] for m in asyncio.run(route.endpoint())["data"]]
    assert "text-embedding-3-small" in ids
    gone.unlink()
    ids = [m["id"] for m in asyncio.run(route.endpoint())["data"]]
    assert "text-embedding-3-small" not in ids


def test_models_endpoint_never_scans_a_request_model_dir(monkeypatch,
                                                        tmp_path):
    # Stock mlx-vlm 0.7.3 lists any model folder a client names in
    # ?model_dir=. The override must replace both stock routes and ignore
    # the query.
    import json
    import sys

    from fastapi.testclient import TestClient

    folder = tmp_path / "secret-model"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (folder / "model.safetensors").write_bytes(b"weights")
    monkeypatch.delenv("MLX_VLM_MODEL_PATHS", raising=False)
    monkeypatch.setattr(sys.modules["gmlx._vendor.mlx_vlm.server"], "scan_cache_dir",
                        lambda: types.SimpleNamespace(repos=[]),
                        raising=False)
    # The fixture is a folder the stock endpoint lists.
    stock = _APP.models_endpoint(model_dir=[str(tmp_path)])
    assert str(folder.resolve()) in [m["id"] for m in stock["data"]]

    sp.install_models_endpoint_override()
    for path in ("/v1/models", "/models"):
        endpoints = [r.endpoint for r in _APP.app.router.routes
                     if getattr(r, "path", None) == path]
        assert endpoints and _APP.models_endpoint not in endpoints
        r = TestClient(_APP.app).get(path, params={"model_dir": str(tmp_path)})
        assert r.status_code == 200
        assert str(tmp_path) not in r.text and "secret-model" not in r.text


def test_rerank_route_reranks(monkeypatch):
    """POST a real JSON body and get the Cohere/Jina rerank payload back."""
    from fastapi.testclient import TestClient

    import gmlx.serve.rerank as rr

    captured = {}

    def fake_run(query, documents, *, configured_model, model, top_n,
                 instruction, return_documents):
        captured.update(query=query, documents=documents, top_n=top_n)
        return {"model": model or configured_model,
                "results": [{"index": 0, "relevance_score": 0.9,
                             "document": {"text": documents[0]}}],
                "usage": {"total_tokens": 7}}

    monkeypatch.setattr(rr, "run_rerank", fake_run)
    sp.install_rerank_route("/models/rerank.gguf")
    client = TestClient(_APP.app)
    r = client.post("/v1/rerank", json={
        "model": "reranker", "query": "q", "documents": ["a", "b"], "top_n": 1})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["results"][0]["index"] == 0
    assert captured == {"query": "q", "documents": ["a", "b"], "top_n": 1}


def test_rerank_top_k_alias(monkeypatch):
    """Cohere/Jina clients send `top_k`; the route must alias it onto `top_n`
    (and a real `top_n` still wins) so results get limited."""
    from fastapi.testclient import TestClient

    import gmlx.serve.rerank as rr

    captured = {}

    def fake_run(query, documents, *, configured_model, model, top_n,
                 instruction, return_documents):
        captured["top_n"] = top_n
        docs = documents[: int(top_n)] if top_n else documents
        return {"model": model or configured_model,
                "results": [{"index": i, "relevance_score": 0.9}
                            for i in range(len(docs))],
                "usage": {"total_tokens": 7}}

    monkeypatch.setattr(rr, "run_rerank", fake_run)
    sp.install_rerank_route("/models/rerank.gguf")
    client = TestClient(_APP.app)
    r = client.post("/v1/rerank", json={
        "query": "q", "documents": ["a", "b", "c"], "top_k": 2})
    assert r.status_code == 200, r.text
    assert captured["top_n"] == 2
    assert len(r.json()["results"]) == 2
    r2 = client.post("/v1/rerank", json={
        "query": "q", "documents": ["a", "b", "c"], "top_n": 1, "top_k": 2})
    assert r2.status_code == 200 and captured["top_n"] == 1


def test_install_server_patches_wires_every_aux_route():
    """Regression: the per-route installers all work in isolation, but a route is
    only live if ``install_server_patches`` actually calls it - ``/v1/rerank`` was
    implemented yet never wired in, so it 404'd at runtime. Drive the aggregate
    installer and assert every configured aux endpoint is registered."""
    cfg = build_config({"server": {
        "embeddings": "/models/embed.gguf",
        "rerank": "/models/rerank.gguf",
        "stt": "whisper-turbo",
    }})
    sp.install_server_patches(cfg, reload_fn=lambda *a, **k: None)
    paths = {getattr(r, "path", None) for r in _APP.app.router.routes}
    assert {"/v1/embeddings", "/v1/rerank",
            "/v1/audio/transcriptions", "/v1/audio/translations"} <= paths


def test_a_second_install_of_the_render_wraps_adds_no_layer(monkeypatch):
    """Each render wrap links to what it wraps, so an installer that runs
    again finds its own layer under the wraps installed after it. One that
    did not added a second layer: a doubled faithful-history layer counts
    a tool-result image out twice, and the prompt loses its placeholder."""
    from gmlx.serve.patches.apc import install_retire_render_capture
    from gmlx.serve.patches.prefill import install_assistant_prefill
    from gmlx.serve.patches.render import install_chat_image_placement, install_faithful_history
    from gmlx.upstream.patching import root

    openai = importlib.import_module("gmlx._vendor.mlx_vlm.server.openai")
    state = importlib.import_module("gmlx._vendor.mlx_vlm.server.responses_state").ThinkingStreamState
    renders = [(t, "apply_chat_template") for t in sp_common._render_target_modules()]
    seams = renders + [(openai, "extract_text_from_content"), (openai, "_normalize_instruction_messages"),
                       (state, "__init__"), (state, "feed")]
    for obj, attr in seams:
        monkeypatch.setattr(obj, attr, getattr(obj, attr))
    sp.install_server_patches(build_config({"server": {}}), reload_fn=lambda *a, **k: None)
    installed = [getattr(obj, attr) for obj, attr in seams]
    for install in (install_faithful_history, install_chat_image_placement, install_assistant_prefill,
                    install_retire_render_capture, sp_chat.install_stream_thinking_seed,
                    sp_chat.install_role_normalization):
        install()
    assert [getattr(obj, attr) for obj, attr in seams] == installed
    for obj, attr in renders:
        assert root(getattr(obj, attr)).__module__.startswith("gmlx._vendor."), (obj, attr)


def _media_salt_layers() -> list:
    """For each seam the media salt wraps, whether its layer is in the
    seam's wrap chain. Other installers wrap over it (install_server_patches
    puts the retire capture over its ``_preprocess_request``), so the layer
    need not be the outermost function."""
    from gmlx.upstream.patching import _walk

    apc = importlib.import_module("gmlx._vendor.mlx_vlm.apc")
    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    seams = (gen.ResponseGenerator.generate,
             gen.ResponseGenerator._preprocess_request,
             ar.BatchGenerator._apc_extra_hash,
             apc.hash_image_payload, apc.semantic_extra_hash)
    return [any(getattr(f, "__qualname__", "").startswith("install_media_salt.")
                for f in _walk(seam)) for seam in seams]


def test_the_seam_restore_lets_the_media_salt_install_again(engine_seams):
    """The restore after each test here puts the engine classes back. The
    media salt wraps three of their methods and two apc functions and keeps
    its install flag on the apc module, so the restore puts the flag and the
    apc functions back too: the flag is set exactly when every layer is
    there, and the next install wraps the classes again. Without it, the
    cache tests that install the salt after this module get the stock salt
    (an int). The salt may already be installed when this test starts."""
    from gmlx.cache import media_salt

    apc = importlib.import_module("gmlx._vendor.mlx_vlm.apc")
    saved = engine_seams.snapshot()
    assert media_salt.install_media_salt()
    assert all(_media_salt_layers())
    engine_seams.restore(saved)
    flag = bool(getattr(apc, media_salt._INSTALLED_FLAG, False))
    assert _media_salt_layers() == [flag] * 5
    assert media_salt.install_media_salt()
    assert all(_media_salt_layers())


def test_models_payload_advertises_embeddings_when_configured():
    sp.install_models_endpoint_override(embeddings_model=EMB_REPO)
    from fastapi.testclient import TestClient
    client = TestClient(_APP.app)
    data = client.get("/v1/models").json()["data"]
    emb_entry = next(m for m in data if m["id"] == "text-embedding-3-small")
    assert emb_entry["embeddings"] is True
    assert emb_entry["alias_of"] == EMB_REPO


def test_models_service_entries_share_chat_schema_and_hide_paths(tmp_path):
    # Service entries must be indexable exactly like chat entries (naive
    # consumers do m["resident"]) and alias_of must never leak a local path.
    from fastapi.testclient import TestClient
    gguf = tmp_path / "Qwen3-Embedding-0.6B.Q6_K.gguf"
    gguf.write_bytes(b"GGUF")
    sp.install_models_endpoint_override(
        stt_model="mlx-community/whisper-turbo",
        embeddings_model=str(gguf))
    data = TestClient(_APP.app).get("/v1/models").json()["data"]
    emb = next(m for m in data if m["id"] == "text-embedding-3-small")
    stt = next(m for m in data if m["id"] == "whisper-1")
    for entry in (emb, stt):
        for key in ("resident", "pinned", "speculative", "vlm", "profile",
                    "family", "default", "created", "owned_by"):
            assert key in entry
    assert emb["alias_of"] == "Qwen3-Embedding-0.6B.Q6_K.gguf"  # basename only
    assert stt["alias_of"] == "mlx-community/whisper-turbo"     # repo id intact


def test_auto_docs_routes_removed():
    from fastapi.testclient import TestClient
    sp.install_auto_docs_removal()
    client = TestClient(_APP.app)
    assert client.get("/openapi.json").status_code == 404
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404


def test_model_not_found_str_is_plain():
    # ModelNotFound subclasses KeyError, whose __str__ is repr() - that
    # double-quoted the message in every HTTP error body built from str(exc).
    import gmlx.serve.bridge_vlm as serving
    msg = str(serving.ModelNotFound("default", ["a", "b"]))
    assert msg.startswith("unknown model id 'default'")
    assert not msg.startswith('"')








# 8. OpenAI stop sequences
def test_request_stop_sequences_normalizes():
    assert sp_chat._request_stop_sequences(types.SimpleNamespace(stop="END")) == ["END"]
    assert sp_chat._request_stop_sequences(
        types.SimpleNamespace(stop=["a", "", "b"])) == ["a", "b"]
    assert sp_chat._request_stop_sequences(types.SimpleNamespace(model="m")) == []


def test_request_stop_sequences_rejects_non_string():
    from fastapi import HTTPException
    for bad in (5, True, {"a": 1}, ["ok", 3]):
        with pytest.raises(HTTPException) as ei:
            sp_chat._request_stop_sequences(types.SimpleNamespace(stop=bad))
        assert ei.value.status_code == 400


def test_request_stop_sequences_profile_fallback():
    """A request that omits `stop` under an active server config inherits the
    resolved spec's sampling stop strings; a request `stop` still wins."""
    _register({
        "profiles": {"strict": {"sampling": {"stop": ["END", "<|eot|>"]}}},
        "models": {"m": {"path": "/abs/m.gguf", "profile": "strict"}},
    })
    assert serving.server_config() is not None
    req = types.SimpleNamespace(model="m")               # no stop attr
    assert sp_chat._request_stop_sequences(req) == ["END", "<|eot|>"]
    req2 = types.SimpleNamespace(model="m", stop="X")    # request wins
    assert sp_chat._request_stop_sequences(req2) == ["X"]


def test_trim_chat_response_cuts_earliest_and_marks_stop():
    msg = types.SimpleNamespace(content="hello STOP world END")
    choice = types.SimpleNamespace(message=msg, finish_reason="length")
    resp = types.SimpleNamespace(choices=[choice])
    sp_chat._trim_chat_response(resp, ["END", "STOP"])
    assert msg.content == "hello "
    assert choice.finish_reason == "stop"


def test_trim_chat_response_passthrough_without_hit():
    msg = types.SimpleNamespace(content="hello world")
    choice = types.SimpleNamespace(message=msg, finish_reason="length")
    sp_chat._trim_chat_response(types.SimpleNamespace(choices=[choice]), ["STOP"])
    assert msg.content == "hello world"
    assert choice.finish_reason == "length"


def _sse(obj):
    import json
    return f"data: {json.dumps(obj)}\n\n"


def _chunk(content=None, finish=None, **meta):
    delta = {} if content is None else {"content": content}
    return {"id": "c1", "object": "chat.completion.chunk", "created": 1,
            "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            **meta}


def _run_sse_filter(events, stops):
    """Drive _stop_filter_sse over a fake upstream; returns (out_events, closed)."""
    import asyncio

    state = {"closed": False}

    async def upstream():
        try:
            for e in events:
                yield e
        finally:
            state["closed"] = True

    async def collect():
        out = []
        async for e in sp_chat._stop_filter_sse(upstream(), stops):
            out.append(e)
        return out

    return asyncio.run(collect()), state["closed"]


def _stream_text(out_events):
    import json
    text = ""
    for e in out_events:
        if not e.startswith("data: ") or "[DONE]" in e:
            continue
        obj = json.loads(e[len("data: "):])
        for ch in obj.get("choices") or []:
            text += (ch.get("delta") or {}).get("content") or ""
    return text


def test_sse_filter_stop_split_across_chunks():
    events = [_sse(_chunk(content="Hello ")), _sse(_chunk(content="wor")),
              _sse(_chunk(content="ld ST")), _sse(_chunk(content="OP more")),
              _sse(_chunk(finish="length")), "data: [DONE]\n\n"]
    out, closed = _run_sse_filter(events, ["STOP"])
    assert _stream_text(out) == "Hello world "
    assert closed                                     # upstream cancelled
    assert out[-1] == "data: [DONE]\n\n"
    import json
    fin = json.loads(out[-2][len("data: "):])
    assert fin["choices"][0]["finish_reason"] == "stop"
    assert fin["model"] == "m"                        # meta carried over


def test_sse_filter_no_hit_releases_holdback_at_finish():
    events = [_sse(_chunk(content="alpha ")), _sse(_chunk(content="beta")),
              _sse(_chunk(finish="length")), "data: [DONE]\n\n"]
    out, _ = _run_sse_filter(events, ["LONG-STOP-SEQ"])
    assert _stream_text(out) == "alpha beta"          # nothing swallowed
    assert out[-1] == "data: [DONE]\n\n"


# _keepalive_sse: comments injected while the upstream is silent, chunks pass
# through untouched, upstream errors propagate, and closing the wrapper closes
# the upstream (the client-disconnect -> token_iter.close -> batch-cancel path).
def test_keepalive_sse_injects_comment_on_silence():
    import asyncio

    async def upstream():
        yield "data: a\n\n"
        await asyncio.sleep(0.2)
        yield "data: b\n\n"

    async def collect():
        out = []
        async for e in sp_flow._keepalive_sse(upstream(), 0.05):
            out.append(e)
        return out

    out = asyncio.run(collect())
    assert [e for e in out if e.startswith("data: ")] == \
        ["data: a\n\n", "data: b\n\n"]
    ia, ib = out.index("data: a\n\n"), out.index("data: b\n\n")
    assert ": keepalive\n\n" in out[ia + 1:ib]


def test_keepalive_sse_quiet_when_upstream_is_fast():
    import asyncio

    async def upstream():
        yield "data: a\n\n"
        yield "data: b\n\n"

    async def collect():
        return [e async for e in sp_flow._keepalive_sse(upstream(), 5.0)]

    assert asyncio.run(collect()) == ["data: a\n\n", "data: b\n\n"]


def test_keepalive_sse_propagates_upstream_error():
    import asyncio

    async def upstream():
        yield "data: a\n\n"
        raise ValueError("boom")

    async def collect():
        async for _ in sp_flow._keepalive_sse(upstream(), 0.05):
            pass

    with pytest.raises(ValueError, match="boom"):
        asyncio.run(collect())


def test_keepalive_sse_close_closes_upstream():
    import asyncio

    state = {"closed": False}

    async def upstream():
        try:
            yield "data: a\n\n"
            await asyncio.sleep(60)
            yield "data: b\n\n"
        finally:
            state["closed"] = True

    async def run():
        gen = sp_flow._keepalive_sse(upstream(), 0.05)
        assert await gen.__anext__() == "data: a\n\n"
        await gen.aclose()

    asyncio.run(run())
    assert state["closed"]


def test_sse_filter_passes_role_usage_and_done():
    role = _sse({"id": "c1", "object": "chat.completion.chunk", "created": 1,
                 "model": "m",
                 "choices": [{"index": 0, "delta": {"role": "assistant"},
                              "finish_reason": None}]})
    usage = _sse({"id": "c1", "choices": [], "usage": {"total_tokens": 3}})
    events = [role, _sse(_chunk(content="hi")), _sse(_chunk(finish="stop")),
              usage, "data: [DONE]\n\n"]
    out, _ = _run_sse_filter(events, ["ZZZ"])
    assert out[0] == role
    assert any("total_tokens" in e for e in out)
    assert out[-1] == "data: [DONE]\n\n"


def test_install_openai_stop_wraps_routes_idempotent():
    sp.install_openai_stop_sequences()
    routes = {getattr(r, "path", None): r for r in _APP.app.router.routes}
    for path in sp_common._CHAT_PATHS:
        ep = routes[path].endpoint
        assert getattr(ep, sp_chat._STOP_FLAG, False)
        # FastAPI must still see the original ChatRequest body annotation
        import inspect
        params = list(inspect.signature(ep).parameters.values())
        assert params[0].annotation.__name__ == "ChatRequest"
    n = len(_APP.app.router.routes)
    sp.install_openai_stop_sequences()                # idempotent
    assert len(_APP.app.router.routes) == n


# Per-chunk stream timings: exact cumulative output-token counts stamped onto
# streamed content chunks when the request asks for timings_per_token.
def test_count_record_chunk_engine_tokens_and_cumulative_results():
    recorded = []
    counted = sp_chat._count_record_chunk(lambda self, c: recorded.append(c))
    cell = {"n": 0}
    token = sp_chat._stream_count_cell.set(cell)
    try:
        counted(None, types.SimpleNamespace(token_count=3))   # MTP verify round
        counted(None, types.SimpleNamespace())                # plain token
        assert cell["n"] == 4
        counted(None, types.SimpleNamespace(generation_tokens=10))  # cumulative
        assert cell["n"] == 10
    finally:
        sp_chat._stream_count_cell.reset(token)
    assert len(recorded) == 3                                 # original still ran


def test_count_record_chunk_noop_without_cell():
    counted = sp_chat._count_record_chunk(lambda self, c: None)
    counted(None, types.SimpleNamespace(token_count=5))       # no cell: no error


def test_timings_sse_stamps_content_chunks_only():
    import asyncio
    import json

    cell = {"n": 0}
    role = _sse({"id": "c1", "object": "chat.completion.chunk", "created": 1,
                 "model": "m",
                 "choices": [{"index": 0, "delta": {"role": "assistant"},
                              "finish_reason": None}]})
    usage = _sse({"id": "c1", "choices": [], "usage": {"total_tokens": 9}})
    feed = [(0, role), (4, _sse(_chunk(content="hi"))),
            (9, _sse(_chunk(content=" there"))),
            (9, _sse(_chunk(finish="stop"))), (9, usage),
            (9, "data: [DONE]\n\n")]

    async def upstream():
        for n, e in feed:              # the count advances as the stream does
            cell["n"] = n
            yield e

    async def collect():
        return [e async for e in sp_chat._timings_sse(upstream(), cell)]

    out = asyncio.run(collect())
    assert out[-1] == "data: [DONE]\n\n"
    objs = [json.loads(e[len("data: "):]) for e in out
            if e.startswith("data: ") and "[DONE]" not in e]
    assert [o["timings"]["predicted_n"] for o in objs if "timings" in o] == [4, 9]
    assert "timings" not in objs[0]                           # role chunk
    assert "timings" not in objs[3]                           # finish chunk
    assert "timings" not in objs[4]                           # usage chunk


def test_install_stream_timings_wraps_routes_idempotent():
    sp.install_stream_timings()
    generation = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    assert getattr(generation.GenerationMetrics.record_chunk,
                   sp_chat._STREAM_TIMINGS_FLAG, False)
    routes = {getattr(r, "path", None): r for r in _APP.app.router.routes}
    for path in sp_common._CHAT_PATHS:
        assert getattr(routes[path].endpoint,
                       sp_chat._STREAM_TIMINGS_FLAG, False)
    n = len(_APP.app.router.routes)
    sp.install_stream_timings()                       # idempotent
    assert len(_APP.app.router.routes) == n


def test_openai_stop_endpoint_e2e_with_stub():
    """POST through FastAPI with a stub original handler: proves the signature
    propagation parses the body and the wrapper trims non-stream responses."""
    from fastapi.testclient import TestClient

    import inspect

    from fastapi import Request as _Request

    schemas = importlib.import_module("gmlx._vendor.mlx_vlm.server.schemas")

    async def stub(request, http_request):
        return schemas.ChatResponse(choices=[schemas.ChatChoice(
            finish_reason="length",
            message=schemas.ChatMessage(role="assistant",
                                        content="hello STOP world"))])

    # Real-class annotations (the module's future-annotations would stringize
    # inline ones, and FastAPI couldn't resolve them against test locals).
    stub.__signature__ = inspect.Signature([
        inspect.Parameter("request", inspect.Parameter.POSITIONAL_OR_KEYWORD,
                          annotation=schemas.ChatRequest),
        inspect.Parameter("http_request",
                          inspect.Parameter.POSITIONAL_OR_KEYWORD,
                          annotation=_Request),
    ])

    sp_common._remove_routes(_APP.app, *sp_common._CHAT_PATHS)
    _APP.app.add_api_route("/v1/chat/completions", stub, methods=["POST"])
    sp.install_openai_stop_sequences()
    client = TestClient(_APP.app)
    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "x"}],
        "stop": "STOP"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["choices"][0]["message"]["content"] == "hello "
    assert body["choices"][0]["finish_reason"] == "stop"
    # without stop: untouched
    r2 = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "x"}]})
    assert r2.json()["choices"][0]["message"]["content"] == "hello STOP world"


# 9-10. API-key auth, host guard, CORS hardening, /health trim
def _auth_client():
    """Auth + a known authed route (/v1/reload) and the exempt /health."""
    from fastapi.testclient import TestClient

    sp.install_api_key_auth("sekrit")
    sp.install_reload_route(lambda: {"reloaded": 1})
    sp.install_health_liveness_override()
    return TestClient(_APP.app)


def test_auth_noop_without_key():
    before = len(_APP.app.user_middleware)
    sp.install_api_key_auth(None)
    sp.install_api_key_auth("")
    assert len(_APP.app.user_middleware) == before
    assert not getattr(_APP.app.state, sp_hardening._AUTH_FLAG, False)


def test_auth_401_without_or_wrong_key():
    client = _auth_client()
    r = client.post("/v1/reload")
    assert r.status_code == 401
    assert r.json()["error"]["type"] == "authentication_error"
    r2 = client.post("/v1/reload", headers={"Authorization": "Bearer wrong"})
    assert r2.status_code == 401
    r3 = client.post("/v1/reload", headers={"x-api-key": "wrong"})
    assert r3.status_code == 401


def test_auth_200_with_bearer_or_x_api_key():
    client = _auth_client()
    r = client.post("/v1/reload", headers={"Authorization": "Bearer sekrit"})
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "success"
    r2 = client.post("/v1/reload", headers={"x-api-key": "sekrit"})
    assert r2.status_code == 200, r2.text


def test_auth_health_exempt():
    client = _auth_client()
    r = client.get("/health")
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "healthy"


def test_auth_options_preflight_exempt():
    """CORS preflight is credential-less by spec - the auth middleware must let
    OPTIONS through so CORSMiddleware can answer it for browser clients."""
    client = _auth_client()
    r = client.options("/v1/reload", headers={
        "Origin": "http://example.com",
        "Access-Control-Request-Method": "POST"})
    assert r.status_code != 401, r.text


def test_auth_install_idempotent():
    before = len(_APP.app.user_middleware)
    sp.install_api_key_auth("sekrit")
    sp.install_api_key_auth("sekrit")
    assert len(_APP.app.user_middleware) == before + 1


def test_auth_non_ascii_key_no_500():
    """A non-ASCII configured key must not 500 (str compare_digest raises
    TypeError on it); the matching key arrives utf-8 on the wire."""
    from fastapi.testclient import TestClient

    sp.install_api_key_auth("klücz-ключ")
    sp.install_reload_route(lambda: {"reloaded": 1})
    client = TestClient(_APP.app)
    r = client.post("/v1/reload",
                    headers={b"x-api-key": "klücz-ключ".encode()})
    assert r.status_code == 200, r.text
    r2 = client.post("/v1/reload", headers={"x-api-key": "wrong"})
    assert r2.status_code == 401


def test_host_guard_rejects_foreign_host():
    from fastapi.testclient import TestClient

    sp.install_loopback_host_guard("127.0.0.1")
    sp.install_health_liveness_override()
    client = TestClient(_APP.app)
    r = client.get("/health", headers={"Host": "evil.example.com"})
    assert r.status_code == 403
    assert r.json()["error"]["type"] == "invalid_host"
    for ok in ("127.0.0.1:8080", "localhost:8080", "localhost", "[::1]:8080",
               "Localhost:8080", "LOCALHOST"):  # Host compares case-insensitively
        assert client.get("/health", headers={"Host": ok}).status_code == 200, ok


def test_host_guard_refuses_a_peer_that_is_not_loopback(monkeypatch, capsys):
    """A localhost domain of Apple container redirects a guest to the
    loopback listener, with any Host header the guest sends."""
    from fastapi.testclient import TestClient

    monkeypatch.setattr(sp_hardening, "_refusal_logs", {})
    sp.install_loopback_host_guard("127.0.0.1")
    sp.install_health_liveness_override()
    host = {"Host": "127.0.0.1:8091"}
    for peer in ("192.168.64.7", "203.0.113.113", "fe80::1"):
        client = TestClient(_APP.app, client=(peer, 40123))
        r = client.get("/health", headers=host)
        assert r.status_code == 403, peer
        err = r.json()["error"]
        assert err["type"] == "peer_not_allowed" and f"came from {peer} " in err["message"]
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("[server] refused a request with status 403: This server "
                               "listens on 127.0.0.1 for processes on this Mac")
    for peer in ("127.0.0.1", "127.0.0.2", "::1", "::ffff:127.0.0.1", "testclient"):
        client = TestClient(_APP.app, client=(peer, 40123))
        assert client.get("/health", headers=host).status_code == 200, peer

    async def on_session(scope, receive, send):
        await _APP.app({**scope, sp_common.SESSION_SCOPE_KEY: "s1"}, receive, send)

    session = TestClient(on_session, client=("192.168.64.7", 40123))
    assert session.get("/health", headers=host).status_code == 200


def test_host_guard_refuses_a_peer_whose_address_is_unknown(monkeypatch, capsys):
    """uvicorn gives no client when the peer resets its connection before
    uvicorn reads the address. Such a peer can be a guest that a localhost
    domain redirects, so the host guard cannot pass it as loopback."""
    from fastapi.testclient import TestClient

    monkeypatch.setattr(sp_hardening, "_refusal_logs", {})
    sp.install_loopback_host_guard("127.0.0.1")
    sp.install_health_liveness_override()
    host = {"Host": "127.0.0.1:8091"}

    def without(client):
        async def app(scope, receive, send):
            await _APP.app({**scope, "client": client}, receive, send)
        return app

    for client in (None, ()):
        r = TestClient(without(client)).get("/health", headers=host)
        assert r.status_code == 403, client
        err = r.json()["error"]
        assert err["type"] == "peer_not_allowed"
        assert "cannot read the address" in err["message"]
    assert "status 403: This server listens on 127.0.0.1" in capsys.readouterr().out

    async def on_session(scope, receive, send):
        await without(None)({**scope, sp_common.SESSION_SCOPE_KEY: "s1"}, receive, send)

    assert TestClient(on_session).get("/health", headers=host).status_code == 200


def test_a_loopback_bind_reads_the_peer_from_the_socket():
    """With proxy headers on, X-Forwarded-For from a local proxy would
    replace the peer that the host guard checks."""
    import ast
    import inspect
    import textwrap

    from gmlx.serve import server

    tree = ast.parse(textwrap.dedent(inspect.getsource(server._serve)))
    run = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
               and ast.unparse(n.func) == "_serve_uvicorn")
    value = next(k.value for k in run.keywords if k.arg == "proxy_headers")
    code = compile(ast.Expression(value), "proxy_headers", "eval")
    for host, want in (("127.0.0.1", False), ("localhost", False), ("::1", False),
                       ("0.0.0.0", True)):
        assert eval(code, {"host": host, "_LOOPBACK": server._LOOPBACK}) is want, host


def test_host_guard_idempotent():
    before = len(_APP.app.user_middleware)
    sp.install_loopback_host_guard("127.0.0.1")
    sp.install_loopback_host_guard("127.0.0.1")
    assert len(_APP.app.user_middleware) == before + 1


def test_host_header_name_parsing():
    assert sp_hardening._host_header_name("127.0.0.1:8080") == "127.0.0.1"
    assert sp_hardening._host_header_name("localhost") == "localhost"
    assert sp_hardening._host_header_name("[::1]:8080") == "::1"
    assert sp_hardening._host_header_name("evil.com:80") == "evil.com"
    assert sp_hardening._host_header_name("LocalHost:8080") == "localhost"
    assert sp_hardening._host_header_name("::1") == "::1"  # bare IPv6, no port strip


def test_disable_credentialed_cors():
    from fastapi.middleware.cors import CORSMiddleware

    cors = [m for m in _APP.app.user_middleware
            if getattr(m, "cls", None) is CORSMiddleware]
    assert cors, "stock mlx-vlm app should carry CORSMiddleware"
    assert cors[0].kwargs.get("allow_credentials") is True   # stock hazard
    sp.disable_credentialed_cors()
    assert cors[0].kwargs.get("allow_credentials") is False


def test_health_liveness_no_paths():
    """/health (the unauthenticated route) must not leak model/adapter paths."""
    from fastapi.testclient import TestClient

    sp.install_health_liveness_override()
    client = TestClient(_APP.app)
    body = client.get("/health").json()
    assert body["status"] == "healthy"
    assert body["pid"] == os.getpid()      # lets the CLI verify process identity
    assert not any(isinstance(v, str) and "/" in v for v in body.values())


# APC lone-request harvest (the single-stream SSD-store fix)
class _FakeKVCache:
    """A plain KVCache stand-in: exposes keys/values/offset, no _idx."""
    def __init__(self, keys, values, offset):
        self.keys = keys
        self.values = values
        self.offset = offset


class _FakeBatchKVCache:
    """A batched cache stand-in: carries _idx + left_padding like BatchKVCache."""
    def __init__(self, keys, values, idx, left_padding):
        self.keys = keys
        self.values = values
        self._idx = idx
        self.left_padding = left_padding


class _RecordingAPC:
    def __init__(self):
        self.calls = []

    def store_kv_blocks(self, token_ids, layer_keys, layer_values, *,
                        extra_hash=0, skip_first_n_tokens=0):
        self.calls.append({
            "n_tokens": len(token_ids),
            "layer_shapes": [k.shape for k in layer_keys],
            "skip": skip_first_n_tokens,
        })
        return ["blk"]


def test_lone_harvest_stores_plain_kvcache():
    """After install, a plain KVCache (offset, no _idx) harvests its
    [0, offset) row (batch_idx omitted = lone request)."""
    import mlx.core as mx
    apc = importlib.import_module("gmlx._vendor.mlx_vlm.apc")

    keys = mx.zeros((1, 2, 40, 8))
    values = mx.zeros((1, 2, 40, 8))
    cache = [_FakeKVCache(keys, values, 40)]

    sp.install_apc_lone_harvest()
    mgr2 = _RecordingAPC()
    out = apc.harvest_blocks_from_batch_cache(mgr2, cache, list(range(40)))
    assert out == ["blk"]
    assert len(mgr2.calls) == 1
    assert mgr2.calls[0]["n_tokens"] == 40
    assert mgr2.calls[0]["layer_shapes"] == [(1, 2, 40, 8)]


def test_lone_harvest_preserves_batched_path():
    """The patch must not change behaviour for a real batched cache (_idx present):
    it still slices [left_padding, _idx) for the requested row."""
    import mlx.core as mx
    apc = importlib.import_module("gmlx._vendor.mlx_vlm.apc")
    sp.install_apc_lone_harvest()

    keys = mx.zeros((2, 2, 48, 8))
    values = mx.zeros((2, 2, 48, 8))
    cache = [_FakeBatchKVCache(keys, values, idx=48, left_padding=mx.array([0, 16]))]
    mgr = _RecordingAPC()
    # row 1 has 16 left-pad -> harvested span is 48-16 = 32
    out = apc.harvest_blocks_from_batch_cache(mgr, cache, list(range(48)),
                                              batch_idx=1)
    assert out == ["blk"]
    assert mgr.calls[0]["layer_shapes"] == [(1, 2, 32, 8)]


def test_lone_harvest_skips_unsupported_cache():
    """A cache with neither _idx nor offset, or with tuple keys and no
    dequantize_for_apc, is declined, not crashed."""
    import mlx.core as mx
    apc = importlib.import_module("gmlx._vendor.mlx_vlm.apc")
    sp.install_apc_lone_harvest()
    mgr = _RecordingAPC()

    # no _idx, no offset
    nocache = [_FakeKVCache(mx.zeros((1, 2, 8, 8)), mx.zeros((1, 2, 8, 8)), None)]
    assert apc.harvest_blocks_from_batch_cache(mgr, nocache, list(range(8))) == []

    # tuple keys that nothing can dequantize
    quant = [_FakeKVCache((mx.zeros((1, 2, 8, 4)),), (mx.zeros((1, 2, 8, 4)),), 8)]
    assert apc.harvest_blocks_from_batch_cache(mgr, quant, list(range(8))) == []
    assert mgr.calls == []


def test_lone_harvest_matches_stock_signature():
    """The replacement accepts exactly the stock 0.6.15 calling
    convention: (manager, caches, full_token_ids) positional with
    batch_idx keyword-only. A drift here turns every harvest into a
    warned-and-skipped TypeError, so the signature is pinned."""
    import inspect
    apc = importlib.import_module("gmlx._vendor.mlx_vlm.apc")
    sp.install_apc_lone_harvest()
    params = inspect.signature(apc.harvest_blocks_from_batch_cache).parameters
    kinds = {n: p.kind for n, p in params.items()}
    pos = [n for n, k in kinds.items()
           if k == inspect.Parameter.POSITIONAL_OR_KEYWORD]
    assert pos == ["apc_manager", "batch_caches", "full_token_ids"]
    for kw in ("batch_idx", "extra_hash", "skip_first_n_tokens"):
        assert kinds[kw] == inspect.Parameter.KEYWORD_ONLY
    assert params["batch_idx"].default is None


def test_lone_harvest_install_idempotent():
    apc = importlib.import_module("gmlx._vendor.mlx_vlm.apc")
    sp.install_apc_lone_harvest()
    first = apc.harvest_blocks_from_batch_cache
    sp.install_apc_lone_harvest()
    assert apc.harvest_blocks_from_batch_cache is first
    assert apc._kq_lone_harvest is True


# 8b. off-loop model load (install_chat_load_offload) - keeps /health responsive
# during a cold load/swap. The route wrapper pre-warms the model on a worker
# thread, then the stock handler's get_cached_model is a cache hit.
import asyncio  # noqa: E402


def _register_fake_chat(handler):
    """Register a fake POST /v1/chat/completions whose endpoint is ``handler``
    (no annotations -> FastAPI treats the params as query params, fine for the
    direct-invocation tests below)."""
    app = _APP.app
    sp_common._remove_routes(app, "/v1/chat/completions")
    app.add_api_route("/v1/chat/completions", handler, methods=["POST"],
                      include_in_schema=False)


def _chat_endpoint():
    return next(r.endpoint for r in _APP.app.router.routes
                if getattr(r, "path", None) == "/v1/chat/completions"
                and "POST" in (getattr(r, "methods", None) or ()))


class _FakeReq:
    def __init__(self, model="m", adapter=None, has_adapter=False):
        self.model = model
        self.model_fields_set = {"adapter_path"} if has_adapter else set()
        if has_adapter:
            self.adapter_path = adapter


def test_chat_load_offload_warms_off_loop_before_handler(monkeypatch):
    order, seen = [], []

    async def fake_handler(request, http_request):
        order.append(("handler", getattr(request, "model", None)))
        return {"ok": True}

    def fake_warm(model_id, adapter):
        import threading
        seen.append((model_id, adapter, threading.current_thread().name))
        order.append(("warm", model_id))

    _register_fake_chat(fake_handler)
    monkeypatch.setattr(sp_routes, "_load_resident", fake_warm)
    sp.install_chat_load_offload()

    res = asyncio.run(_chat_endpoint()(_FakeReq(model="m"), object()))
    assert res == {"ok": True}
    assert order == [("warm", "m"), ("handler", "m")]      # warm strictly first
    assert seen[0][1] is _APP._INHERIT_ADAPTER             # inherit (no adapter set)
    assert seen[0][2] != "MainThread"                      # ran off the event loop


def test_chat_load_offload_passes_explicit_adapter(monkeypatch):
    seen = []

    async def fake_handler(request, http_request):
        return {"ok": True}

    monkeypatch.setattr(sp_routes, "_load_resident",
                        lambda m, a: seen.append((m, a)))
    _register_fake_chat(fake_handler)
    sp.install_chat_load_offload()

    asyncio.run(_chat_endpoint()(
        _FakeReq(model="m", adapter="/lora", has_adapter=True), object()))
    assert seen == [("m", "/lora")]


def test_chat_load_offload_swallows_warm_error(monkeypatch):
    ran = []

    async def fake_handler(request, http_request):
        ran.append(request.model)
        return {"ok": True}

    def boom(model_id, adapter):
        raise RuntimeError("load failed")

    _register_fake_chat(fake_handler)
    monkeypatch.setattr(sp_routes, "_load_resident", boom)
    sp.install_chat_load_offload()

    res = asyncio.run(_chat_endpoint()(_FakeReq(model="m"), object()))
    assert res == {"ok": True}      # handler still ran; warm error swallowed
    assert ran == ["m"]


def test_chat_load_offload_deferred_load_is_a_typed_503(monkeypatch):
    """The gate's retryable refusal never reaches the stock handler (which
    would 500 with a traceback): the pre-warm answers 503 with the typed
    body and a Retry-After."""
    from gmlx.serve.capacity import LoadDeferred
    import gmlx.serve.patches.capacity_routes as cr

    ran = []

    async def fake_handler(request, http_request):
        ran.append(request.model)
        return {"ok": True}

    def deferred(model_id, adapter):
        raise LoadDeferred("model load deferred: m weights 86.7 GB exceed the "
                           "measured free working set 27.0 GB")

    _register_fake_chat(fake_handler)
    monkeypatch.setattr(sp_routes, "_load_resident", deferred)
    monkeypatch.setattr(cr, "readiness", lambda: (False, "busy", 7))
    sp.install_chat_load_offload()

    res = asyncio.run(_chat_endpoint()(_FakeReq(model="m"), object()))
    assert res.status_code == 503 and res.headers["Retry-After"] == "7"
    import json as _json
    body = _json.loads(res.body)
    assert body["error"]["type"] == "model_load_deferred"
    assert body["error"]["model"] == "m" and "86.7 GB" in body["error"]["message"]
    assert body["retry_after_s"] == 7
    assert ran == []                                        # stock handler never ran

    # idle server: the floor
    monkeypatch.setattr(cr, "readiness", lambda: (True, "ok", 0))
    res = asyncio.run(_chat_endpoint()(_FakeReq(model="m"), object()))
    assert res.status_code == 503 and int(res.headers["Retry-After"]) >= 1


def test_chat_load_offload_skips_when_no_model(monkeypatch):
    seen = []

    async def fake_handler(request, http_request):
        return {"ok": True}

    monkeypatch.setattr(sp_routes, "_load_resident",
                        lambda m, a: seen.append(m))
    _register_fake_chat(fake_handler)
    sp.install_chat_load_offload()

    asyncio.run(_chat_endpoint()(_FakeReq(model=None), object()))
    assert seen == []               # nothing to warm -> no off-loop call


def test_chat_load_offload_idempotent():
    async def fake_handler(request, http_request):
        return {"ok": True}

    _register_fake_chat(fake_handler)
    sp.install_chat_load_offload()
    first = _chat_endpoint()
    sp.install_chat_load_offload()
    assert _chat_endpoint() is first     # second install is a no-op


class _FakeRawReq:
    """Duck-typed starlette Request (the anthropic/responses routes take the
    raw request): ``.receive`` + async ``.json()``."""

    def __init__(self, body):
        self._body = body
        self.receive = object()

    async def json(self):
        return self._body


def test_load_offload_covers_raw_request_routes(monkeypatch):
    order, seen = [], []

    async def fake_handler(request):
        order.append("handler")
        return {"ok": True}

    app = _APP.app
    sp_common._remove_routes(app, "/v1/messages")
    app.add_api_route("/v1/messages", fake_handler, methods=["POST"],
                      include_in_schema=False)
    monkeypatch.setattr(sp_routes, "_load_resident",
                        lambda m, a: order.append("warm") or seen.append((m, a)))
    sp.install_chat_load_offload()

    ep = next(r.endpoint for r in app.router.routes
              if getattr(r, "path", None) == "/v1/messages"
              and "POST" in (getattr(r, "methods", None) or ()))
    res = asyncio.run(ep(_FakeRawReq({"model": "raw-m", "max_tokens": 8})))
    assert res == {"ok": True}
    assert order == ["warm", "handler"]                 # warm strictly first
    assert seen == [("raw-m", _APP._INHERIT_ADAPTER)]

    res = asyncio.run(ep(_FakeRawReq({"max_tokens": 8})))
    assert res == {"ok": True}
    assert len(seen) == 1               # no model in the body -> no warm


def _post_endpoint(path):
    return next(r.endpoint for r in _APP.app.router.routes
                if getattr(r, "path", None) == path
                and "POST" in (getattr(r, "methods", None) or ()))


@pytest.mark.parametrize("path", ["/messages/count_tokens",
                                  "/v1/messages/count_tokens",
                                  "/responses/input_tokens",
                                  "/v1/responses/input_tokens"])
def test_a_token_count_loads_its_model_off_the_event_loop(monkeypatch, path):
    """A token count for a model not loaded: the cold load runs on a
    thread while the event loop runs on, and the stock handler then
    counts."""
    import threading

    order = []

    async def fake_handler(request):
        order.append("handler")
        return {"input_tokens": 1}

    sp_common._remove_routes(_APP.app, path)
    _APP.app.add_api_route(path, fake_handler, methods=["POST"],
                           include_in_schema=False)
    free = threading.Event()

    def cold(model_id, adapter):
        # Ends only once the loop has run on.
        order.append(("load", model_id, free.wait(5)))
    monkeypatch.setattr(sp_routes, "_load_resident", cold)
    sp.install_chat_load_offload()

    async def run():
        asyncio.get_running_loop().call_soon(free.set)
        return await _post_endpoint(path)(_FakeRawReq({"model": "m"}))
    assert asyncio.run(run()) == {"input_tokens": 1}
    assert order == [("load", "m", True), "handler"]


@pytest.mark.host_gb(64)
@pytest.mark.parametrize("reply", ["json", "error", "stream"])
def test_a_warmed_model_stays_held_until_its_handler_returns(monkeypatch, reply):
    """The chat pre-warm holds the model it loaded until the stock handler's
    own resolve takes its place: another load meanwhile passes it over, so
    the handler never loads it again on the event loop, and the request
    counts once in flight. The hold is gone once the handler answers or
    raises, and a streamed reply keeps the hold the handler's resolve
    took."""
    from fastapi import HTTPException
    from test_residency import _FakeRG, busy_count, make_pool

    from gmlx.serve.residency import _BusyHold, _GenerationGuard, _active_hold

    _proxy, pool, teardowns = make_pool(15, {"A": 10, "B": 10})

    def pooled_get_cached_model(model_id, *_a, **_k):
        # The pooled resolver's hold, as the residency seam sets it.
        entry = pool.acquire(model_id, None, "auto")
        prev = _active_hold.get()
        if prev is not None:
            prev.release()
        _active_hold.set(_BusyHold(pool, entry))
        return entry.model_cache["model"], None, None

    monkeypatch.setattr(_APP, "get_cached_model", pooled_get_cached_model)
    seen = {}

    async def fake_handler(request, http_request):
        pool.release(pool.acquire("B", None, "auto"))   # B needs A's room
        seen["A kept"] = "A" not in teardowns
        seen["busy before"] = busy_count(pool, "A")
        if reply == "error":                            # refused before its resolve
            raise HTTPException(status_code=400, detail="bad request")
        _APP.get_cached_model(request.model)            # the stock resolve
        seen["busy after"] = busy_count(pool, "A")
        if reply == "json":
            tokens = _GenerationGuard(_FakeRG(), _active_hold.get()).generate("hi")[1]
            return {"text": list(tokens)}

        async def body():
            # The stock routes take the generator when the stream runs,
            # after this handler and the wrapper have returned.
            tokens = _GenerationGuard(_FakeRG(), _active_hold.get()).generate("hi")[1]
            for t in tokens:
                seen.setdefault("busy in stream", busy_count(pool, "A"))
                yield t
        return body()

    _register_fake_chat(fake_handler)
    sp.install_chat_load_offload()
    call = _chat_endpoint()(_FakeReq(model="A"), object())
    if reply == "error":
        with pytest.raises(HTTPException) as raised:
            asyncio.run(call)
        # The error's traceback keeps the wrapper's frame alive.
        assert raised.value.status_code == 400
        assert seen == {"A kept": True, "busy before": 1}
        assert busy_count(pool, "A") == 0
        return
    if reply == "json":
        assert asyncio.run(call) == {"text": ["t1", "t2"]}
        assert seen == {"A kept": True, "busy before": 1, "busy after": 1}
        assert busy_count(pool, "A") == 0
        return

    async def serve():                                  # one task, as the server's
        body = await call
        seen["busy at return"] = busy_count(pool, "A")  # the handler's own hold
        return [t async for t in body]
    assert asyncio.run(serve()) == ["t1", "t2"]
    assert seen == {"A kept": True, "busy before": 1, "busy after": 1,
                    "busy at return": 1, "busy in stream": 1}
    assert busy_count(pool, "A") == 0


def test_a_drain_wait_ends_its_thread_with_its_cancelled_request(monkeypatch):
    """A client that goes while its warm waits out a drain: the wait's
    thread ends with the request, not when the drain does."""
    import threading

    monkeypatch.setattr(sp_flow, "_DRAIN_WAIT_SLICE_S", 0.05, raising=False)
    gone = threading.Event()
    before = set(threading.enumerate())
    mine: list = []

    async def go():
        task = asyncio.ensure_future(sp_flow._wait_gone(gone))
        for _ in range(1000):
            mine[:] = [t for t in threading.enumerate()
                       if t.name == "gmlx-drain-wait" and t not in before]
            if mine:
                break
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(go())
    (t,) = mine
    t.join(10)
    assert not t.is_alive() and not gone.is_set()


def _split_resolver(pool, monkeypatch, drain_first):
    """The pooled resolver's hold on a split model whose follower's drain
    marks it: right after the warm's acquire with ``drain_first``. Returns
    the entries it handed out."""
    from gmlx.serve.residency import _BusyHold, _active_hold

    got = []

    def pooled_get_cached_model(model_id, *_a, **_k):
        entry = pool.acquire(model_id, None, "auto")
        got.append(entry)
        if drain_first and len(got) == 1:
            pool.mark_draining(entry)
        prev = _active_hold.get()
        if prev is not None:
            prev.release()
        _active_hold.set(_BusyHold(pool, entry))
        return entry.model_cache["model"], None, None

    monkeypatch.setattr(_APP, "get_cached_model", pooled_get_cached_model)
    return got


@pytest.mark.host_gb(64)
@pytest.mark.parametrize("when", ["after-the-warm", "before-the-warm"])
def test_a_warm_whose_model_drains_waits_off_the_executor_and_takes_a_fresh_one(
        monkeypatch, when):
    """The follower's drain marks the split entry as the warm takes it, or
    before. The warm lets its hold go, so the coordinator can retire the
    entry, and waits for the teardown on a thread of its own: a token step
    on the one default executor worker runs meanwhile. Then it acquires a
    fresh entry, which the handler's own resolve finds; no row lands on
    the drained one."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from test_residency import busy_count, make_pool

    from gmlx.serve.residency import _active_hold

    _proxy, pool, teardowns = make_pool(64, {"/split.gguf": 8})
    got = _split_resolver(pool, monkeypatch, drain_first=when == "after-the-warm")
    if when == "before-the-warm":
        old = pool.acquire("/split.gguf", None, "auto")      # a live request
        pool.mark_draining(old)
        met = threading.Event()
        pool._seam = lambda n: met.set() if n == "drained" else None
    seen = {}

    async def fake_handler(request, http_request):
        _APP.get_cached_model(request.model)            # the stock resolve
        seen["entry"] = _active_hold.get()._entry
        return {"ok": True}

    _register_fake_chat(fake_handler)
    sp.install_chat_load_offload()

    def warm_waits():
        if when == "before-the-warm":
            return met.wait(60)
        with pool._idle:
            return pool._idle.wait_for(lambda: got and got[0].busy == 0, 60)

    def retire():
        if when == "before-the-warm":
            pool.release(old)
            return pool.retire_draining(old)
        return pool.retire_draining(got[0])

    async def serve():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(1))
        call = asyncio.ensure_future(
            _chat_endpoint()(_FakeReq(model="/split.gguf"), object()))
        with ThreadPoolExecutor(1) as side:
            assert await loop.run_in_executor(side, warm_waits)
        try:
            step = await asyncio.wait_for(asyncio.to_thread(lambda: "token"), 30)
        finally:
            seen["retired"] = retire()
        return step, await asyncio.wait_for(call, 60)

    assert asyncio.run(serve()) == ("token", {"ok": True})
    assert seen["retired"] and teardowns == ["/split.gguf"]
    # The warms, then the handler's resolve, which finds the last warm's.
    assert len(got) == (3 if when == "after-the-warm" else 2)
    assert seen["entry"] is got[-1] is got[-2] and not seen["entry"].draining
    assert busy_count(pool, "/split.gguf") == 0


@pytest.mark.host_gb(64)
def test_a_resolve_on_the_loop_that_meets_a_drain_is_a_503_and_frees_the_warm(
        monkeypatch):
    """The drain lands after the warm and before the handler's own resolve.
    The resolve on the event loop does not wait: its typed 503 takes the
    floor Retry-After with no readiness read, and the warm's hold goes with
    the request, so the coordinator can retire the entry."""
    from test_residency import busy_count, make_pool

    import gmlx.serve.patches.capacity_routes as cr
    from gmlx.serve.capacity import DrainDeferred
    from gmlx.serve.residency import _http_from_load_deferred

    _proxy, pool, _ = make_pool(64, {"/split.gguf": 8})
    got = _split_resolver(pool, monkeypatch, drain_first=False)

    async def fake_handler(request, http_request):
        pool.mark_draining(got[0])
        _APP.get_cached_model(request.model)

    _register_fake_chat(fake_handler)
    sp.install_chat_load_offload()
    with pytest.raises(DrainDeferred, match="is draining"):
        asyncio.run(_chat_endpoint()(_FakeReq(model="/split.gguf"), object()))
    assert len(got) == 1 and busy_count(pool, "/split.gguf") == 0
    assert pool.retire_draining(got[0])

    reads = []

    def readiness():
        reads.append(1)
        return False, "busy", 30
    monkeypatch.setattr(cr, "readiness", readiness)
    err = _http_from_load_deferred("m", DrainDeferred("m is draining"))
    assert err.status_code == 503 and err.headers["Retry-After"] == "2"
    assert reads == []


def test_warm_and_release_drops_hold(monkeypatch):
    import gmlx.serve.residency as residency
    released = []

    class FakeHold:
        def release(self):
            released.append(True)

    def fake_gcm(model_id, *a, **k):
        residency._active_hold.set(FakeHold())
        return (object(), None, None)

    monkeypatch.setattr(_APP, "get_cached_model", fake_gcm)
    residency._active_hold.set(None)
    sp_routes._warm_and_release("m")
    assert released == [True]            # transient warm drops its busy ref


def test_spawn_preload_warm_retains_hold(monkeypatch):
    import gmlx.serve.residency as residency

    class FakeHold:
        def __init__(self):
            self.released = False

        def release(self):
            self.released = True

    def fake_gcm(model_id, *a, **k):
        residency._active_hold.set(FakeHold())
        return (object(), None, None)

    monkeypatch.setattr(_APP, "get_cached_model", fake_gcm)
    sp_routes._PRELOAD_HOLDS.clear()
    try:
        sp.spawn_preload_warm("m").join(timeout=5)
        assert len(sp_routes._PRELOAD_HOLDS) == 1
        assert sp_routes._PRELOAD_HOLDS[0].released is False   # retained -> eviction-proof
    finally:
        sp_routes._PRELOAD_HOLDS.clear()


def test_spawn_preload_warm_unretained_releases_hold(monkeypatch):
    import gmlx.serve.residency as residency

    class FakeHold:
        def __init__(self):
            self.released = False

        def release(self):
            self.released = True

    holds = []

    def fake_gcm(model_id, *a, **k):
        h = FakeHold()
        holds.append(h)
        residency._active_hold.set(h)
        return (object(), None, None)

    monkeypatch.setattr(_APP, "get_cached_model", fake_gcm)
    sp_routes._PRELOAD_HOLDS.clear()
    try:
        sp.spawn_preload_warm("m", retain=False).join(timeout=5)
        assert sp_routes._PRELOAD_HOLDS == []
        assert holds and holds[0].released is True     # evictable after the warm
    finally:
        sp_routes._PRELOAD_HOLDS.clear()


def test_spawn_preload_warm_retries_deferred(monkeypatch):
    # A LoadDeferred at boot is a neighbor-teardown transient, not a
    # verdict: the preload must retry with backoff, not silently give
    # up on its first attempt (2026-08-26 stalls: the preload died on
    # the transient and the server never warmed).
    from gmlx.serve.capacity import LoadDeferred

    calls = []
    naps = []

    def fake_load(m, *a, **k):
        calls.append(m)
        if len(calls) < 3:
            raise LoadDeferred("transient")
        return None

    monkeypatch.setattr(sp_routes, "_load_resident", fake_load)
    monkeypatch.setattr(sp_routes.time, "sleep", lambda s: naps.append(s))
    sp.spawn_preload_warm("m").join(timeout=5)
    assert calls == ["m", "m", "m"]      # deferred twice, then landed
    assert naps == [10.0, 20.0]          # linear backoff


def test_spawn_preload_warm_retries_the_503_the_pooled_resolver_defers_with(
        monkeypatch):
    # The preload loads through the pooled resolver, which answers a
    # deferral with its typed 503 raised from the LoadDeferred: that is
    # the same transient, and the preload retries it.
    from gmlx.serve.capacity import LoadDeferred
    from gmlx.serve.residency import _http_from_load_deferred

    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
    calls = []
    naps = []

    def get_cached_model(m, *a, **k):
        calls.append(m)
        if len(calls) < 2:
            exc = LoadDeferred("model load deferred: m is draining")
            raise _http_from_load_deferred(m, exc) from exc

    monkeypatch.setattr(app, "get_cached_model", get_cached_model)
    monkeypatch.setattr(sp_routes.serving, "is_image_model", lambda m: False)
    monkeypatch.setattr(sp_routes.time, "sleep", lambda s: naps.append(s))
    sp.spawn_preload_warm("m").join(timeout=5)
    assert calls == ["m", "m"] and naps == [10.0]


def test_spawn_preload_warm_deferred_gives_up_at_deadline(monkeypatch):
    from gmlx.serve.capacity import LoadDeferred

    calls = []

    def fake_load(m, *a, **k):
        calls.append(m)
        raise LoadDeferred("transient")

    monkeypatch.setattr(sp_routes, "_load_resident", fake_load)
    monkeypatch.setattr(sp_routes.time, "sleep", lambda s: None)
    monkeypatch.setenv("GMLX_PRELOAD_RETRY_S", "0")
    sp.spawn_preload_warm("m").join(timeout=5)
    assert calls == ["m"]                # zero budget: one attempt, no loop


def test_spawn_preload_warm_extras_after_primary(monkeypatch):
    order = []

    monkeypatch.setattr(sp_routes, "_load_resident",
                        lambda m, *a, **k: order.append(("primary", m)))
    monkeypatch.setattr(sp_routes, "_warm_and_release",
                        lambda m, *a, **k: order.append(("extra", m)))
    monkeypatch.setattr(sp_routes, "_preload_extra_over_budget",
                        lambda m: m == "huge")
    sp.spawn_preload_warm("m", ["e1", "huge", "e2"]).join(timeout=5)
    # primary first, extras in order, the over-budget streaming one skipped
    assert order == [("primary", "m"), ("extra", "e1"), ("extra", "e2")]


def test_spawn_preload_warm_extras_without_primary(monkeypatch):
    order = []

    monkeypatch.setattr(sp_routes, "_load_resident",
                        lambda m, *a, **k: order.append(("primary", m)))
    monkeypatch.setattr(sp_routes, "_warm_and_release",
                        lambda m, *a, **k: order.append(("extra", m)))
    monkeypatch.setattr(sp_routes, "_preload_extra_over_budget", lambda m: False)
    sp.spawn_preload_warm(None, ["e1"]).join(timeout=5)
    assert order == [("extra", "e1")]   # no pin/default primary: extras only


def test_optional_request_model_defaults_blank():
    # Three surfaces promise "fallback model when a request omits `model`";
    # the schemas must therefore accept the omission (the resolver already
    # treats "" as the default).
    schemas = importlib.import_module("gmlx._vendor.mlx_vlm.server.schemas")
    sp.install_optional_request_model()
    req = schemas.ChatRequest(messages=[{"role": "user", "content": "hi"}])
    assert req.model == ""
    ant = schemas.AnthropicRequest(messages=[{"role": "user", "content": "hi"}],
                                   max_tokens=5)
    assert ant.model == ""


def test_profile_capture_rewrites_blank_model_to_default(monkeypatch):
    # An omitted/empty model is rewritten to the resolved default id at the
    # route seam so the response echoes the model that actually served it.
    seen = {}

    async def fake_handler(request, http_request):
        seen["model"] = request.model
        return {"ok": True}

    _register_fake_chat(fake_handler)
    sp.install_request_profile_capture()
    monkeypatch.setattr(serving, "_default_model_id", lambda: "the-default")

    class _Req:
        model_fields_set = set()
        model = ""

    asyncio.run(_chat_endpoint()(_Req(), object()))
    assert seen["model"] == "the-default"

    class _Req2:
        model_fields_set = set()
        model = "explicit"

    asyncio.run(_chat_endpoint()(_Req2(), object()))
    assert seen["model"] == "explicit"                # explicit ids untouched


# 8c. request-body `profile` capture
def test_profile_capture_binds_contextvar_around_handler():
    seen = {}

    async def fake_handler(request, http_request):
        seen["profile"] = serving.get_request_profile()
        return {"ok": True}

    _register_fake_chat(fake_handler)
    sp.install_request_profile_capture()

    class _Req:
        model_fields_set = set()
        profile = "coding"

    res = asyncio.run(_chat_endpoint()(_Req(), object()))
    assert res == {"ok": True}
    assert seen["profile"] == "coding"
    assert serving.get_request_profile() is None      # reset after the request


def test_profile_capture_none_when_absent():
    seen = {}

    async def fake_handler(request, http_request):
        seen["profile"] = serving.get_request_profile()
        return {"ok": True}

    _register_fake_chat(fake_handler)
    sp.install_request_profile_capture()

    class _Req:
        model_fields_set = set()

    asyncio.run(_chat_endpoint()(_Req(), object()))
    assert seen["profile"] is None


def test_profile_capture_reads_raw_request_json():
    """The anthropic / responses routes receive a raw starlette Request - the
    capture falls back to the (cached) JSON body."""

    class _RawReq:
        def receive(self):                       # marks it request-like
            pass

        async def json(self):
            return {"model": "m", "profile": "creative"}

    async def probe():
        return await sp_flow._extract_request_profile([_RawReq()])

    assert asyncio.run(probe()) == "creative"

    class _BadReq(_RawReq):
        async def json(self):
            raise ValueError("no body")

    async def probe_bad():
        return await sp_flow._extract_request_profile([_BadReq()])

    assert asyncio.run(probe_bad()) is None


def test_profile_capture_parsed_body_skips_raw_read():
    """When a parsed request object is present (chat), the raw Request must NOT
    be consulted - no needless body reads on every chat request."""

    class _Parsed:
        model_fields_set = set()

    class _Trap:
        def receive(self):
            pass

        async def json(self):
            raise AssertionError("raw body read despite parsed request")

    async def probe():
        return await sp_flow._extract_request_profile([_Parsed(), _Trap()])

    assert asyncio.run(probe()) is None


def test_profile_capture_reset_on_handler_error():
    async def boom(request, http_request):
        raise RuntimeError("handler failed")

    _register_fake_chat(boom)
    sp.install_request_profile_capture()

    class _Req:
        model_fields_set = set()
        profile = "coding"

    with pytest.raises(RuntimeError):
        asyncio.run(_chat_endpoint()(_Req(), object()))
    assert serving.get_request_profile() is None


def test_profile_capture_idempotent():
    async def fake_handler(request, http_request):
        return {"ok": True}

    _register_fake_chat(fake_handler)
    sp.install_request_profile_capture()
    n = len(_APP.app.router.routes)
    sp.install_request_profile_capture()
    assert len(_APP.app.router.routes) == n


def test_body_profile_shapes_resolution_like_residency():
    """Mirror the residency seam's exact call: with the ContextVar bound, the
    resolved spec carries the body profile's sampling (the original bug: the
    body field reached only the stop resolver)."""
    _register({
        "server": {"model_dirs": ["/models"]},
        "profiles": {"slow": {"sampling": {"temperature": 0.01}}},
        "models": {"m": {"path": "/abs/m.gguf"}},
    })
    tok = serving.set_request_profile("slow")
    try:
        _path, spec = serving.resolve_request_model(
            "m", profile_field=serving.get_request_profile())
    finally:
        serving.reset_request_profile(tok)
    assert spec.sampling["temperature"] == 0.01
    assert spec.profile_name == "slow"


def test_voices_route_lists_and_404s_when_unconfigured(monkeypatch):
    from fastapi.testclient import TestClient

    import gmlx.serve.tts as tts
    monkeypatch.setattr(tts, "available_voices",
                        lambda m: ["af_heart", "am_adam"])
    sp.install_audio_voices_route("mlx-community/Kokoro-82M-bf16")
    client = TestClient(_APP.app)
    r = client.get("/v1/audio/voices")
    assert r.status_code == 200
    body = r.json()
    assert body["voices"] == ["af_heart", "am_adam"]
    assert body["default"] == tts.DEFAULT_VOICE
    # A local folder shows only its name.
    sp_common._remove_routes(_APP.app, "/v1/audio/voices")
    sp.install_audio_voices_route("/Users/me/models/Kokoro-82M-bf16")
    assert TestClient(_APP.app).get("/v1/audio/voices").json()["model"] == "Kokoro-82M-bf16"
    # A model without the Kokoro preset reports no default.
    monkeypatch.setattr(tts, "available_voices", lambda m: ["Chelsie", "Ethan"])
    sp_common._remove_routes(_APP.app, "/v1/audio/voices")
    sp.install_audio_voices_route("mlx-community/Qwen3-TTS-bf16")
    body = TestClient(_APP.app).get("/v1/audio/voices").json()
    assert body["voices"] == ["Chelsie", "Ethan"]
    assert body["default"] is None
    # unconfigured server: no route is added at all
    sp_common._remove_routes(_APP.app, "/v1/audio/voices")
    sp.install_audio_voices_route(None)
    assert TestClient(_APP.app).get("/v1/audio/voices").status_code == 404


def test_request_stop_sequences_caps_request_count():
    from fastapi import HTTPException
    many = [f"s{i}" for i in range(sp_chat._MAX_REQUEST_STOPS + 1)]
    with pytest.raises(HTTPException) as ei:
        sp_chat._request_stop_sequences(types.SimpleNamespace(stop=many))
    assert ei.value.status_code == 400
    ok = sp_chat._request_stop_sequences(
        types.SimpleNamespace(stop=[f"s{i}" for i in range(sp_chat._MAX_REQUEST_STOPS)]))
    assert len(ok) == sp_chat._MAX_REQUEST_STOPS


def test_sampling_float_rejects_non_numeric():
    from fastapi import HTTPException
    assert sp_sampling._sampling_float("xtc_probability", "0.5") == 0.5
    for bad in ("abc", [0.5], {}):
        with pytest.raises(HTTPException) as ei:
            sp_sampling._sampling_float("xtc_probability", bad)
        assert ei.value.status_code == 400




def test_unload_409_keeps_the_preload_hold(monkeypatch):
    """A failed /unload must not unpin the preload: the eviction judges
    busy-ness with the lifetime hold discounted, and the hold is dropped
    only once the entry is really gone. Before, the hold was released
    ahead of the evict, so a 409 on a real stream silently left the
    primary LRU/TTL-evictable for the rest of the process."""
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from gmlx.serve.residency import ModelBusyError

    _register({"models": {"qwen": {"path": "/abs/qwen.gguf"}}})
    monkeypatch.setattr(serving, "resolve_request_model",
                        lambda mid: ("/abs/qwen.gguf", None))
    entry = SimpleNamespace(model_path="/abs/qwen.gguf")

    class _Hold:
        def __init__(self):
            self._entry, self.released = entry, False

        def release(self):
            self.released = True

    class _FakePool:
        busy = 1                       # one real stream
        calls: list = []

        def evict(self, path, *, ignore_retained=False):
            self.calls.append(("evict", path, ignore_retained))
            if self.busy:
                raise ModelBusyError(path, self.busy)
            self.resident = False
            return True

        def clear(self, *, ignore_retained=False):
            self.calls.append(("clear", ignore_retained))
            return False

        def busy_paths(self):
            return ["/abs/qwen.gguf"]

        def busy_segments(self):
            return []

        resident = True

        def entry_resident(self, e):
            return self.resident and e is entry

        def unmark_retained(self, hold):
            self.calls.append(("unmark", hold))

    pool = _FakePool()
    _PKG._kq_residency_pool = pool
    hold = _Hold()
    sp_routes._PRELOAD_HOLDS[:] = [hold]
    try:
        sp.install_pool_aware_unload()
        client = TestClient(_APP.app)
        r = client.post("/unload", json={"model": "qwen"})
        assert r.status_code == 409 and r.json()["in_flight"] == 1
        assert pool.calls[0] == ("evict", "/abs/qwen.gguf", True)
        assert sp_routes._PRELOAD_HOLDS == [hold] and not hold.released
        # the all-models form skips the busy model and keeps its hold too
        r = client.post("/unload")
        assert r.status_code == 200 and r.json()["status"] == "busy"
        assert sp_routes._PRELOAD_HOLDS == [hold] and not hold.released
        # the stream ends: the unload succeeds and only then drops the hold
        pool.busy = 0
        r = client.post("/unload", json={"model": "qwen"})
        assert r.status_code == 200 and r.json()["unloaded"] == "qwen"
        assert sp_routes._PRELOAD_HOLDS == [] and hold.released
    finally:
        sp_routes._PRELOAD_HOLDS.clear()


def test_spawn_preload_warm_fills_context_length_cache(monkeypatch):
    """The first /v1/models after boot must not pay the per-GGUF header
    scans on the event loop: the preload thread warms the cache first."""
    import gmlx.serve.capacity as cap

    _register({"models": {"qwen": {"path": "/abs/qwen.gguf"},
                          "glm": {"path": "/abs/glm.gguf"}}})
    seen = []
    monkeypatch.setattr(cap, "trained_context_length",
                        lambda p: seen.append(p) or None)
    sp.spawn_preload_warm(None).join(timeout=5)
    assert sorted(seen) == ["/abs/glm.gguf", "/abs/qwen.gguf"]


def test_unload_keyword_probe_never_retries_a_failed_eviction():
    """A TypeError from inside the eviction propagates; only a pool whose
    ``evict`` lacks the keyword is called the old way."""
    from types import SimpleNamespace

    calls = []

    def evict_new(path, *, ignore_retained=False):
        calls.append(("new", path, ignore_retained))
        raise TypeError("from inside _teardown")

    def evict_old(path):
        calls.append(("old", path))
        return True

    with pytest.raises(TypeError, match="_teardown"):
        sp_routes._evict_ignoring_retained(SimpleNamespace(evict=evict_new), "/p")
    assert calls == [("new", "/p", True)]              # no second, keywordless call
    assert sp_routes._evict_ignoring_retained(SimpleNamespace(evict=evict_old), "/p")
    assert calls[-1] == ("old", "/p")
    assert sp_routes._clear_ignoring_retained(
        SimpleNamespace(clear=lambda **kw: kw)) == {"ignore_retained": True}


# The media review's route and request fixes, on the full patched app

def _full_app(**server):
    from fastapi.testclient import TestClient
    cfg = build_config({"server": {"host": "127.0.0.1", "port": 8080, **server}})
    sp.install_server_patches(cfg, reload_fn=lambda *a, **k: None)
    return TestClient(_APP.app, base_url="http://127.0.0.1")


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
def test_the_messages_routes_answer_an_unknown_model_with_404(monkeypatch, path):
    """The model lookup's 404 must not reach the route's catch-all 500."""
    import gmlx._vendor.mlx_vlm.server as pkg

    from gmlx.serve import bridge_vlm as serving
    from gmlx.serve.residency import _http_from_resolver_error
    client = _full_app()

    def lookup(model, *a, **k):
        raise _http_from_resolver_error(serving.ModelNotFound(model, {}))
    monkeypatch.setattr(pkg, "get_cached_model", lookup)
    r = client.post(path, json={"model": "org/repo", "max_tokens": 8,
                                "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 404, r.text
    body = r.json()
    assert body["type"] == "error" and body["error"]["type"] == "not_found_error"
    assert "unknown model id 'org/repo'" in body["error"]["message"]


def test_no_websocket_route_survives_the_full_install():
    from starlette.routing import WebSocketRoute
    from starlette.websockets import WebSocketDisconnect
    client = _full_app()
    assert not [r for routes in sp_common._iter_route_lists(_APP.app) for r in routes
                if isinstance(r, WebSocketRoute)]
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/v1/realtime"):
            pass


def test_a_websocket_route_added_later_is_still_refused():
    from starlette.websockets import WebSocketDisconnect
    client = _full_app()
    ran = []

    async def ws(websocket):
        ran.append(True)
        await websocket.accept()
        await websocket.send_text("hello")
    # A plain Starlette route, since FastAPI would refuse the connection
    # itself for want of a WebSocket annotation.
    from starlette.routing import WebSocketRoute
    _APP.app.router.routes.append(WebSocketRoute("/v1/late", ws))
    with pytest.raises(WebSocketDisconnect) as e:
        with client.websocket_connect("/v1/late") as conn:
            conn.receive_text()
    assert e.value.code == 1008 and ran == []


def test_the_full_install_puts_the_checks_in_every_sink():
    from gmlx.serve import media_sinks as ms
    _full_app()
    utils = importlib.import_module("gmlx._vendor.mlx_vlm.utils")
    generation = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    drafters = importlib.import_module("gmlx._vendor.mlx_vlm.speculative.drafters")
    apc = importlib.import_module("gmlx._vendor.mlx_vlm.apc")
    reranking = importlib.import_module("gmlx._vendor.mlx_vlm.server.reranking")
    embeddings = importlib.import_module("gmlx._vendor.mlx_vlm.server.embeddings")
    checked = [utils.load_image, utils.load_audio, utils.load_video, utils.load,
               generation.load, drafters.load_drafter, apc.DiskBlockStore.__init__,
               reranking.load_image, reranking.load_video, embeddings.load_image]
    assert all(getattr(f, ms._FLAG, False) for f in checked)


@pytest.mark.parametrize("method, path, key", [
    ("post", "/v1/audio/transcriptions", "server.stt"),
    ("post", "/audio/translations", "server.stt"),
    ("post", "/rerank", "server.rerank"),
    ("post", "/v1/embeddings", "server.embeddings"),
    ("post", "/audio/speech", "server.tts"),
    ("get", "/v1/audio/voices", "server.tts"),
    ("patch", "/v1/settings", "config file"),
    ("get", "/settings", "config file")])
def test_an_unconfigured_service_names_its_key_before_the_body_is_read(
        monkeypatch, method, path, key):
    from gmlx.serve.patches import media_gate as mg
    client = _full_app()

    async def never(*a, **k):
        raise AssertionError("the gate read the body")
    monkeypatch.setattr(mg, "check_request", never)
    r = getattr(client, method)(path, **({} if method == "get" else
                                         {"content": b"x" * 1000}))
    assert r.status_code == 404 and key in r.text, r.text


def test_an_unconfigured_service_answers_only_inside_the_key_check():
    client = _full_app(api_key="k")
    assert client.post("/v1/audio/transcriptions").status_code == 401
    r = client.post("/v1/audio/transcriptions", headers={"Authorization": "Bearer k"})
    assert r.status_code == 404 and "server.stt" in r.text


def test_a_service_whose_model_was_missing_says_so():
    from gmlx.serve.patches import routes as sp_routes
    sp_routes.note_missing_service("rerank")
    client = _full_app()
    message = client.post("/v1/rerank", json={}).json()["error"]["message"]
    assert "was missing when the server started" in message
    assert "not configured" not in message
    assert "is not configured" in client.post("/v1/embeddings", json={}).text


def _reloading_rerank(monkeypatch, tmp_path):
    """A config file, its reload, and a stand-in reranker that records its
    warm and release calls."""
    from gmlx.serve import rerank as rr
    from gmlx.serve import server as srv
    model = tmp_path / "rerank.gguf"
    model.write_text("x")
    monkeypatch.setattr(serving, "register_resolved_models", lambda cfg: None)
    monkeypatch.setattr(rr, "resolve_rerank_model", lambda v, dirs: str(model))
    calls = []
    monkeypatch.setattr(rr, "prewarm", lambda path: calls.append(("prewarm", path)))
    monkeypatch.setattr(rr, "release", lambda: calls.append(("release",)))
    monkeypatch.setattr(rr, "run_rerank", lambda *a, **k: {"results": []})
    conf = tmp_path / "gmlx.yaml"
    reload_fn = srv._make_reload_fn(str(conf), types.SimpleNamespace(config=str(conf)))
    return conf, reload_fn, calls, str(model)


_MODELS_BLOCK = "models:\n  m: {path: /m/m.gguf}\n"


def test_a_reload_turns_a_service_on_and_off(monkeypatch, tmp_path):
    conf, reload_fn, calls, model = _reloading_rerank(monkeypatch, tmp_path)
    sp_routes.note_missing_service("rerank")
    client = _full_app()
    assert "was missing" in client.post("/v1/rerank", json={}).text

    conf.write_text("server:\n  rerank: qwen3-rerank-0.6b\n" + _MODELS_BLOCK)
    assert reload_fn() == {"models": 1}
    r = client.post("/v1/rerank", json={"query": "q", "documents": ["d"]})
    assert r.status_code == 200, r.text
    ids = [e["id"] for e in client.get("/v1/models").json()["data"]]
    assert "reranker" in ids
    assert calls == [("prewarm", model)]

    conf.write_text(_MODELS_BLOCK)
    reload_fn()
    r = client.post("/v1/rerank", json={"query": "q", "documents": ["d"]})
    assert r.status_code == 404 and "is not configured" in r.text
    ids = [e["id"] for e in client.get("/v1/models").json()["data"]]
    assert "reranker" not in ids
    assert calls == [("prewarm", model), ("release",)]


def test_a_reload_that_moves_a_service_frees_the_old_model(
        monkeypatch, tmp_path, frozen_startup_heap):
    import gc
    import weakref

    import gmlx.load.loader as loader
    from gmlx.serve import rerank as rr
    from gmlx.serve import server as srv

    class _Model:
        def __init__(self, path):
            self.path = path
            self.self = self

    futures = []

    def keep(fn):
        return lambda *a: futures.append(fn(*a)) or futures[-1]

    monkeypatch.setattr(serving, "register_resolved_models", lambda cfg: None)
    monkeypatch.setattr(rr, "resolve_rerank_model",
                        lambda v, dirs: str(tmp_path / f"{v}.gguf"))
    monkeypatch.setattr(loader, "load_model",
                        lambda path, verbose=False: (_Model(path), None, object()))
    monkeypatch.setattr(rr, "prewarm", keep(rr.prewarm))
    monkeypatch.setattr(rr, "release", keep(rr.release))
    for name in ("model", "tokenizer", "model_path"):
        monkeypatch.setattr(rr._GGUFRerankHolder, name, None)
    conf = tmp_path / "gmlx.yaml"
    reload_fn = srv._make_reload_fn(str(conf), types.SimpleNamespace(config=str(conf)))

    conf.write_text("server:\n  rerank: one\n" + _MODELS_BLOCK)
    reload_fn()
    futures.pop().result()
    old = weakref.ref(rr._GGUFRerankHolder.model)
    assert old().path == str(tmp_path / "one.gguf")

    conf.write_text("server:\n  rerank: two\n" + _MODELS_BLOCK)
    reload_fn()
    released, warmed = futures
    released.result()
    warmed.result()
    gc.collect()
    assert old() is None
    assert rr._GGUFRerankHolder.model.path == str(tmp_path / "two.gguf")


def test_a_reload_whose_service_fails_changes_nothing(monkeypatch, tmp_path):
    from gmlx.config import ConfigError
    from gmlx.serve import stt
    conf, reload_fn, calls, _model = _reloading_rerank(monkeypatch, tmp_path)

    def bad(value):
        raise ConfigError("server.stt: not a whisper model")
    monkeypatch.setattr(stt, "resolve_stt_model", bad)
    sp_routes.note_missing_service("rerank")
    sp_routes.note_missing_service("tts", extra="pip install 'gmlx[tts]'")
    client = _full_app()
    conf.write_text("server:\n  stt: whisper-turbo\n  rerank: qwen3-rerank-0.6b\n"
                    + _MODELS_BLOCK)
    with pytest.raises(ConfigError, match="not a whisper model"):
        reload_fn()
    assert sp_routes._MISSING_SERVICES == {"rerank", "tts"}
    assert "was missing" in client.post("/v1/rerank", json={}).text
    assert "pip install 'gmlx[tts]'" in client.post("/v1/audio/speech", json={}).text
    assert calls == []


def test_a_reload_with_a_speech_extra_missing_turns_only_that_service_off(
        monkeypatch, tmp_path):
    from gmlx.commands.extras import install_hint
    conf, reload_fn, calls, model = _reloading_rerank(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "mlx_whisper", None)
    client = _full_app()
    conf.write_text("server:\n  stt: whisper-turbo\n  rerank: qwen3-rerank-0.6b\n"
                    + _MODELS_BLOCK)
    assert reload_fn() == {"models": 1, "services_off": {"stt": install_hint("stt")}}
    r = client.post("/v1/audio/transcriptions")
    assert r.status_code == 404 and "optional stt extra is not installed" in r.text
    assert calls == [("prewarm", model)]


def test_a_failed_reload_drops_what_it_turned_off(monkeypatch, tmp_path):
    """The stt extra is missing and the tts model does not resolve: the
    reload fails, and stt keeps the state it had before it."""
    from gmlx.config import ConfigError
    from gmlx.serve import tts
    conf, reload_fn, calls, _model = _reloading_rerank(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "mlx_whisper", None)

    def bad(value):
        raise ConfigError("server.tts: not a voice model")
    monkeypatch.setattr(tts, "resolve_tts_model", bad)
    sp_routes.note_missing_service("rerank")
    conf.write_text("server:\n  stt: whisper-turbo\n  tts: kokoro\n" + _MODELS_BLOCK)
    with pytest.raises(ConfigError, match="not a voice model"):
        reload_fn()
    assert sp_routes._MISSING_SERVICES == {"rerank"}
    assert sp_routes.missing_extras() == {}
    assert calls == []


def test_a_body_over_the_ceiling_is_refused_before_it_is_read(monkeypatch):
    from gmlx.serve.patches import media_gate as mg
    monkeypatch.setattr(mg, "BODY_MAX_BYTES", 1000)
    client = _full_app()
    body = b'{"model": "m", "messages": []}' + b" " * 2000
    r = client.post("/v1/chat/completions", content=body,
                    headers={"content-type": "application/json"})
    assert r.status_code == 413
    assert r.json()["error"]["message"].endswith(
        "Start a new conversation, compact this one, or send fewer or smaller images.")
    r = client.post("/v1/completions", content=b'{"prompt": "x"}' + b" " * 2000,
                    headers={"content-type": "application/json"})
    assert r.status_code == 413
    assert r.json()["error"]["message"].endswith("Send fewer or shorter inputs.")

    def chunks():
        for _ in range(4):
            yield b" " * 400
    r = client.post("/v1/chat/completions", content=chunks(),
                    headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_an_audio_upload_has_its_own_ceiling(monkeypatch):
    pytest.importorskip("multipart")               # python-multipart (stt extra)
    import gmlx.serve.stt as stt
    from gmlx.serve.patches import media_gate as mg
    monkeypatch.setattr(mg, "BODY_MAX_BYTES", 1000)
    monkeypatch.setattr(mg, "UPLOAD_MAX_BYTES", 4000)
    monkeypatch.setattr(stt, "run_transcription",
                        lambda *a, **k: ({"text": "hi"}, "application/json"))
    client = _full_app(stt="mlx-community/whisper-large-v3-turbo")
    for path in ("/v1/audio/transcriptions", "/audio/transcriptions",
                 "/v1/audio/translations", "/audio/translations"):
        # Over the body ceiling and under the upload ceiling.
        r = client.post(path, files={"file": ("a.wav", b"R" * 2000, "audio/wav")})
        assert r.status_code == 200, (path, r.text)
        r = client.post(path, files={"file": ("a.wav", b"R" * 5000, "audio/wav")})
        assert r.status_code == 413
        message = r.json()["error"]["message"]
        assert "audio upload" in message and "split the recording" in message
        assert "new conversation" not in message
    # A JSON body to an upload route, and a form to any other path, keep the
    # body ceiling.
    r = client.post("/v1/audio/transcriptions", content=b"{}" + b" " * 2000,
                    headers={"content-type": "application/json"})
    assert r.status_code == 413 and "Send fewer or shorter inputs." in r.text
    r = client.post("/v1/x/audio/transcriptions",
                    files={"file": ("a.wav", b"R" * 2000, "audio/wav")})
    assert r.status_code == 413 and "Send fewer or shorter inputs." in r.text


def test_a_declared_upload_length_over_its_ceiling_is_refused_unread():
    from gmlx.serve.patches import media_gate as mg
    _full_app(stt="mlx-community/whisper-large-v3-turbo")

    async def receive():
        raise AssertionError("the gate read the body")
    assert _asgi_post("/v1/audio/transcriptions", [
        (b"content-type", b"multipart/form-data; boundary=x"),
        (b"content-length", str(mg.UPLOAD_MAX_BYTES + 1).encode())], receive) == 413


def _asgi_post(path, headers, receive) -> int:
    """Send one POST straight to the app, with ``receive`` as the body
    source, and return the status it answers."""
    import asyncio
    sent = []
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(),
             "query_string": b"", "root_path": "", "server": ("127.0.0.1", 8080),
             "client": ("127.0.0.1", 50000),
             "headers": [(b"host", b"127.0.0.1:8080"), *headers]}

    async def send(message):
        sent.append(message)
    asyncio.run(_APP.app(scope, receive, send))
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


def test_a_declared_length_over_the_ceiling_is_refused_unread():
    # TestClient reads the whole body before the app runs, so the request
    # goes to the app directly.
    from gmlx.serve.patches import media_gate as mg
    _full_app()

    async def receive():
        raise AssertionError("the gate read the body")
    assert _asgi_post("/v1/chat/completions", [
        (b"content-type", b"application/json"),
        (b"content-length", str(mg.BODY_MAX_BYTES + 1).encode())], receive) == 413


def test_a_session_has_smaller_body_and_upload_ceilings(monkeypatch):
    pytest.importorskip("multipart")               # python-multipart (stt extra)
    from fastapi.testclient import TestClient

    import gmlx.serve.stt as stt
    from gmlx.serve.patches import media_gate as mg
    from gmlx.serve.patches._common import SESSION_SCOPE_KEY
    monkeypatch.setattr(mg, "SESSION_BODY_MAX_BYTES", 1000)
    monkeypatch.setattr(mg, "SESSION_UPLOAD_MAX_BYTES", 4000)
    monkeypatch.setattr(stt, "run_transcription",
                        lambda *a, **k: ({"text": "hi"}, "application/json"))
    client = _full_app(stt="mlx-community/whisper-large-v3-turbo")

    async def session_app(scope, receive, send):
        await _APP.app({**scope, SESSION_SCOPE_KEY: "s1"}, receive, send)
    session = TestClient(session_app, base_url="http://127.0.0.1")
    body = b'{"model": "m", "input": "x"}' + b" " * 2000
    for path in ("/v1/chat/completions", "/v1/responses"):
        r = session.post(path, content=body, headers={"content-type": "application/json"})
        assert r.status_code == 413, (path, r.text)
        message = r.json()["error"]["message"]
        assert "limit of a launch session" in message and "new conversation" in message
        # The TCP listener keeps its own ceiling.
        r = client.post(path, content=body, headers={"content-type": "application/json"})
        assert r.status_code != 413, (path, r.text)
    r = session.post("/v1/audio/transcriptions",
                     files={"file": ("a.wav", b"R" * 2000, "audio/wav")})
    assert r.status_code == 200, r.text
    r = session.post("/v1/audio/transcriptions",
                     files={"file": ("a.wav", b"R" * 5000, "audio/wav")})
    assert r.status_code == 413
    assert "limit of a launch session" in r.json()["error"]["message"]
    assert client.post("/v1/audio/transcriptions",
                       files={"file": ("a.wav", b"R" * 5000, "audio/wav")}).status_code == 200


def test_the_session_ceilings_are_below_the_tcp_ones():
    from gmlx.serve.patches import media_gate as mg
    assert mg.body_limit(False, True) < mg.body_limit(False, False)
    assert mg.body_limit(True, True) < mg.body_limit(True, False)
    # A 20 MB clipboard image, base64-encoded, fits in one session body.
    assert mg.body_limit(False, True) > 20_000_000 * 4 // 3


def test_a_session_request_may_not_name_the_media_folder(tmp_path):
    from fastapi.testclient import TestClient

    from gmlx.serve.patches import media_gate as mg
    from gmlx.serve.patches._common import SESSION_SCOPE_KEY
    client = _full_app()
    root = str(tmp_path)
    mg.set_media_root(root, (root,))
    body = {"model": "m", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"{root}/a.png"}}]}]}

    async def session_app(scope, receive, send):
        await _APP.app({**scope, SESSION_SCOPE_KEY: "s1"}, receive, send)
    session = TestClient(session_app, base_url="http://127.0.0.1")
    r = session.post("/v1/chat/completions", json=body)
    assert r.status_code == 400
    assert "launch container session" in r.json()["error"]["message"]
    # The same request on the TCP listener passes the gate, and the stock
    # route then meets the model check, since no model m is configured.
    r = client.post("/v1/chat/completions", json=body)
    assert "not a configured model" in r.text and "session" not in r.text


def test_a_form_body_on_a_json_route_is_a_clean_400():
    # The content-type tolerance rewrites a form type to JSON before the
    # gate sees it, so the gate refuses a body that is not JSON.
    client = _full_app()
    r = client.post("/v1/chat/completions", content=b"model=m&messages=x",
                    headers={"content-type": "application/x-www-form-urlencoded"})
    assert r.status_code == 400 and "not valid JSON" in r.json()["error"]["message"]
