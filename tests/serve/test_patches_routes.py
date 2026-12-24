#!/usr/bin/env python3
"""/v1/models payload, HF gate, snapshot enrichment, unload and keep
routes - carved from test_server_patches.py. CPU-only."""
from __future__ import annotations

import importlib
import os

import pytest

pytest.importorskip("gmlx._vendor.mlx_vlm")

import gmlx.serve.patches as sp  # noqa: E402
from gmlx.serve.patches import _common as sp_common  # noqa: E402
from gmlx.serve.patches import routes as sp_routes  # noqa: E402
import gmlx.serve.bridge_vlm as serving  # noqa: E402

_APP = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
_UTILS = importlib.import_module("gmlx._vendor.mlx_vlm.utils")
_PKG = importlib.import_module("gmlx._vendor.mlx_vlm.server")

from test_server_patches import _FakeKeepPool, _register  # noqa: E402


def test_models_payload_lists_configured_ids_not_hf():
    _register({"models": {
        "qwen": {"path": "/abs/qwen.gguf"},
        "gemma-vlm": {"path": "/abs/g.gguf", "mmproj": "/abs/mm.gguf"},
    }})
    payload = sp_routes._models_payload()
    ids = {m["id"] for m in payload["data"]}
    assert ids == {"qwen", "gemma-vlm"}
    vlm = next(m for m in payload["data"] if m["id"] == "gemma-vlm")
    assert vlm["vlm"] is True
    assert all(m["resident"] is False for m in payload["data"])  # no pool


def test_models_payload_marks_resident_from_pool():
    _register({"models": {"qwen": {"path": "/abs/qwen.gguf", "pin": True}}})

    class _FakePool:
        def stats(self):
            return {"resident": [{"model_path": "/abs/qwen.gguf", "pinned": True,
                                  "footprint_bytes": 10, "idle_s": 3.0,
                                  "ttl_s": 900}]}

    _PKG._kq_residency_pool = _FakePool()
    m = sp_routes._models_payload()["data"][0]
    assert m["resident"] is True and m["pinned"] is True


def test_models_payload_leaves_out_another_macs_segment_of_the_file():
    _register({"models": {"qwen": {"path": "/abs/qwen.gguf"}}})

    class _FakePool:
        def stats(self):
            return {"resident": [{"model_path": "/abs/qwen.gguf", "kind": "segment",
                                  "pinned": False, "kv_quant": {"bits": 4},
                                  "loaded_as": "qwen"}]}

    _PKG._kq_residency_pool = _FakePool()
    m = sp_routes._models_payload()["data"][0]
    assert m["resident"] is False and m["kv_quant"] is None


def test_models_payload_lists_aliases_as_pickable_entries():
    _register({
        "profiles": {"coder": {"sampling": {"temperature": 0.2}}},
        "models": {"qwen": {"path": "/abs/qwen.gguf", "speculative": False}},
        "aliases": {"big": "qwen", "coder-preset": "qwen@coder"},
    })
    payload = sp_routes._models_payload()
    by_id = {m["id"]: m for m in payload["data"]}
    assert set(by_id) == {"qwen", "big", "coder-preset"}        # aliases listed
    assert by_id["big"]["alias_of"] == "qwen"
    assert by_id["coder-preset"]["alias_of"] == "qwen"
    assert by_id["coder-preset"]["profile"] == "coder"          # baked profile shown
    assert "alias_of" not in by_id["qwen"]                      # real model unmarked


def test_models_payload_caps_context_length_at_max_kv_size(monkeypatch):
    import gmlx._vendor.mlx_vlm.server.generation as gen

    from gmlx.serve import capacity as cap

    monkeypatch.setattr(cap, "trained_context_length", lambda path: 32768)
    monkeypatch.setattr(gen.runtime.config, "max_kv_size", None)
    monkeypatch.delenv("MAX_KV_SIZE", raising=False)
    _register({
        "profiles": {"short": {"load": {"max_kv_size": 2048}}},
        "models": {
            "capped": {"path": "/abs/qwen.gguf",
                       "overrides": {"load": {"max_kv_size": 8192}}},
            "plain": {"path": "/abs/g.gguf"},
        },
        "aliases": {"quick": "plain@short"},
    })
    by_id = {m["id"]: m for m in sp_routes._models_payload()["data"]}
    assert by_id["capped"]["context_length"] == 8192
    assert by_id["plain"]["context_length"] == 32768
    assert by_id["quick"]["context_length"] == 2048   # the alias's profile

    monkeypatch.setenv("MAX_KV_SIZE", "16384")          # process-wide
    by_id = {m["id"]: m for m in sp_routes._models_payload()["data"]}
    assert by_id["plain"]["context_length"] == 16384
    assert by_id["capped"]["context_length"] == 8192


def test_models_payload_marks_default():
    _register({
        "server": {"defaults": {"model": "qwen"}},
        "models": {"qwen": {"path": "/abs/qwen.gguf"},
                   "gemma": {"path": "/abs/g.gguf"}},
    })
    by_id = {m["id"]: m for m in sp_routes._models_payload()["data"]}
    assert by_id["qwen"]["default"] is True
    assert by_id["gemma"]["default"] is False


def test_models_override_registers_single_route():
    sp.install_models_endpoint_override()
    paths = [getattr(r, "path", None) for r in _APP.app.router.routes]
    assert paths.count("/v1/models") == 1
    sp.install_models_endpoint_override()                       # idempotent-ish
    paths = [getattr(r, "path", None) for r in _APP.app.router.routes]
    assert paths.count("/v1/models") == 1


# 4. HF gate
def test_gate_allows_local_and_gguf(tmp_path):
    calls = []
    orig = lambda p, *a, **k: calls.append(p) or "OK"
    local = tmp_path / "f"
    local.write_text("x")
    assert sp_routes._gate_model_path(str(local), False, orig) == "OK"
    assert sp_routes._gate_model_path("/x/model.gguf", False, orig) == "OK"
    assert len(calls) == 2


def test_gate_blocks_hf_id_when_disabled():
    orig = lambda p, *a, **k: "OK"
    with pytest.raises(sp.HFAccessDisabled):
        sp_routes._gate_model_path("org/model", False, orig)


def test_gate_allows_hf_id_when_cache_on():
    calls = []
    orig = lambda p, *a, **k: calls.append(p) or "OK"
    assert sp_routes._gate_model_path("org/model", True, orig) == "OK"
    assert calls == ["org/model"]


def test_install_hf_gate_sets_offline_env(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    sp.install_hf_download_gate(hf_cache=True)
    assert os.environ.get("HF_HUB_OFFLINE") == "1"


# 5. runtime-snapshot enrichment
def test_snapshot_enrichment_adds_resident_models():
    _APP._server_runtime_snapshot = lambda: {"loaded_model": "x"}

    class _FakePool:
        def stats(self):
            return {"resident": [{"model_path": "/abs/qwen.gguf", "pinned": False,
                                  "busy": 3, "footprint_bytes": 99,
                                  "idle_s": 1.234, "ttl_s": 900}]}

    _PKG._kq_residency_pool = _FakePool()
    serving._PATH_TO_IDS["/abs/qwen.gguf"] = ["qwen"]
    try:
        sp.install_runtime_snapshot_enrichment()
        snap = _APP._server_runtime_snapshot()
    finally:
        serving._PATH_TO_IDS.pop("/abs/qwen.gguf", None)
    assert snap["loaded_model"] == "x"                          # base preserved
    assert snap["resident_models"][0]["ids"] == ["qwen"]
    assert snap["resident_models"][0]["idle_s"] == 1.2          # rounded
    assert snap["resident_models"][0]["busy"] == 3              # in-flight count


# 6. error handlers + reload + unload route
def test_error_content_dialect_shapes():
    # One condition, two envelopes: OpenAI-style everywhere, Anthropic's
    # {"type": "error", ...} with its fixed taxonomy on /v1/messages.
    openai = sp_common._error_content(
        "/v1/chat/completions", 404, "model_not_found", "no such model",
        available_models=["a"])
    assert openai == {"error": {"type": "model_not_found",
                                "message": "no such model",
                                "available_models": ["a"]}}
    anthropic = sp_common._error_content(
        "/v1/messages", 404, "model_not_found", "no such model")
    assert anthropic["type"] == "error"
    assert anthropic["error"] == {"type": "not_found_error",
                                  "message": "no such model"}
    assert sp_common._error_content("/v1/messages", 500, "server_error",
                                    "x")["error"]["type"] == "api_error"


def test_http_exception_envelope_unwrapped():
    # The residency resolver path raises HTTPException carrying the unified
    # {"error": {...}} detail; the app-level handler must serve that body
    # directly (no {"detail": ...} wrapper) and wrap plain-string details.
    from fastapi import HTTPException
    from fastapi.testclient import TestClient

    app = _APP.app
    if not any(getattr(r, "path", None) == "/test/raise-envelope"
               for r in app.router.routes):
        @app.get("/test/raise-envelope")
        async def _raise_envelope():
            raise HTTPException(status_code=404, detail={"error": {
                "type": "model_not_found", "message": "no such model",
                "available_models": ["a"]}})

        @app.get("/test/raise-string")
        async def _raise_string():
            raise HTTPException(status_code=500, detail="it broke")

    sp.install_resolver_error_handlers()
    client = TestClient(app)
    r = client.get("/test/raise-envelope")
    assert r.status_code == 404
    assert r.json() == {"error": {"type": "model_not_found",
                                  "message": "no such model",
                                  "available_models": ["a"]}}
    r2 = client.get("/test/raise-string")
    assert r2.status_code == 500
    assert r2.json() == {"error": {"type": "server_error",
                                   "message": "it broke"}}


def test_resolver_error_handlers_registered():
    sp.install_resolver_error_handlers()
    handlers = _APP.app.exception_handlers
    assert serving.ModelNotFound in handlers
    assert serving.ModelFileMissing in handlers
    assert serving.UnknownProfile in handlers
    assert sp.HFAccessDisabled in handlers


def test_unload_and_reload_routes_register():
    sp.install_pool_aware_unload()
    sp.install_reload_route(lambda: {"reloaded": 1})
    paths = [getattr(r, "path", None) for r in _APP.app.router.routes]
    assert paths.count("/unload") == 1
    assert paths.count("/v1/reload") == 1


def test_a_reload_runs_off_the_event_loop():
    """A reload takes the pool's build lock, which a worker's turn or a
    load can hold for seconds: it runs on a thread, so the server keeps
    answering meanwhile."""
    import asyncio
    import threading

    from fastapi.testclient import TestClient

    seen = {}

    def reload_fn():
        seen["thread"] = threading.current_thread()
        try:
            asyncio.get_running_loop()
            seen["loop"] = True
        except RuntimeError:
            seen["loop"] = False
        return {"reloaded": 1}

    sp.install_reload_route(reload_fn)
    r = TestClient(_APP.app).post("/v1/reload")
    assert r.json() == {"status": "success", "reloaded": 1}
    assert seen["loop"] is False


def test_unload_accepts_body_and_empty_post():
    """Regression: the ``request: Request`` annotation must resolve at module level.
    Under ``from __future__ import annotations`` a locally-imported ``Request`` left
    FastAPI treating ``request`` as a required query param, so every POST 422'd before
    the body was read (caught only at e2e). A route-count check can't see this - POST
    it for real and assert the body is actually consumed."""
    from fastapi.testclient import TestClient

    sp.install_pool_aware_unload()
    client = TestClient(_APP.app)
    # no pool registered -> handler runs (no 422) and reports the absence
    # cleanly, as a 503: the unload cannot be honored without a pool
    r_body = client.post("/unload", json={"model": "m"})
    assert r_body.status_code == 503, r_body.text
    assert r_body.json() == {"status": "error", "message": "no residency pool"}
    r_empty = client.post("/unload")
    assert r_empty.status_code == 200, r_empty.text
    assert r_empty.json()["status"] == "no_model_loaded"


def test_json_content_type_tolerance():
    # `curl -d '{...}'` (every doc example) sends form-encoded; the middleware
    # must rewrite it to application/json so pydantic parses the body instead
    # of 422ing. Multipart (audio uploads) must pass through untouched.
    from fastapi.testclient import TestClient

    app = _APP.app
    if not any(getattr(r, "path", None) == "/test/echo-ct"
               for r in app.router.routes):
        # `dict` (a builtin) survives this module's stringized annotations; a
        # test-local pydantic class would resolve as a query param instead.
        @app.post("/test/echo-ct")
        async def _echo_ct(body: dict):
            return {"model": body.get("model")}

    sp.install_json_content_type_tolerance()
    client = TestClient(app)
    r = client.post("/test/echo-ct", content=b'{"model": "m1"}',
                    headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert r.status_code == 200 and r.json() == {"model": "m1"}
    r = client.post("/test/echo-ct", content=b'{"model": "m2"}',
                    headers={"Content-Type": "text/plain"})
    assert r.status_code == 200 and r.json() == {"model": "m2"}
    r = client.post("/test/echo-ct", json={"model": "m3"})   # normal path intact
    assert r.status_code == 200
    r = client.post("/test/echo-ct", files={"file": ("a.txt", b"x")})
    assert r.status_code == 422                              # multipart not rewritten


def test_keep_route_registers():
    sp.install_keep_route()
    paths = [getattr(r, "path", None) for r in _APP.app.router.routes]
    assert paths.count("/v1/keep") == 1


def test_keep_no_pool_reports_error():
    from fastapi.testclient import TestClient

    sp.install_keep_route()
    client = TestClient(_APP.app)
    r = client.post("/v1/keep", json={"model": "m"})
    assert r.status_code == 503, r.text
    assert r.json() == {"status": "error", "message": "no residency pool"}


def test_keep_marks_resolved_model(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(sp_routes, "_spawn_keep_warm", lambda model_id: None)
    _register({"models": {"qwen": {"path": "/abs/qwen.gguf"}}})
    pool = _FakeKeepPool()
    _PKG._kq_residency_pool = pool
    sp.install_keep_route()
    client = TestClient(_APP.app)
    r = client.post("/v1/keep", json={"model": "qwen", "warm": False})
    assert r.status_code == 200, r.text
    assert r.json() == {"status": "kept", "model": "qwen", "warming": False}
    assert pool.kept == [("/abs/qwen.gguf", True)]


def test_keep_warm_default_spawns_warm(monkeypatch):
    from fastapi.testclient import TestClient

    warmed = []
    monkeypatch.setattr(sp_routes, "_spawn_keep_warm", lambda model_id: warmed.append(model_id))
    _register({"models": {"qwen": {"path": "/abs/qwen.gguf"}}})
    _PKG._kq_residency_pool = _FakeKeepPool()
    sp.install_keep_route()
    client = TestClient(_APP.app)
    r = client.post("/v1/keep", json={"model": "qwen"})    # warm omitted -> default True
    assert r.json() == {"status": "kept", "model": "qwen", "warming": True}
    assert warmed == ["qwen"]


def test_keep_false_releases_without_evicting(monkeypatch):
    # A voice session ending releases its hold; the model stays resident
    # under normal LRU/TTL rather than being dumped.
    from fastapi.testclient import TestClient

    warmed = []
    monkeypatch.setattr(sp_routes, "_spawn_keep_warm", lambda model_id: warmed.append(model_id))
    _register({"models": {"qwen": {"path": "/abs/qwen.gguf"}}})
    pool = _FakeKeepPool()
    _PKG._kq_residency_pool = pool
    sp.install_keep_route()
    client = TestClient(_APP.app)
    r = client.post("/v1/keep", json={"model": "qwen", "keep": False})
    assert r.status_code == 200, r.text
    assert r.json() == {"status": "released", "model": "qwen"}
    assert pool.kept == [("/abs/qwen.gguf", False)]
    assert warmed == []                                    # release never warms


def test_keep_unknown_model_graceful():
    from fastapi.testclient import TestClient

    _register({"models": {"qwen": {"path": "/abs/qwen.gguf"}}})
    _PKG._kq_residency_pool = _FakeKeepPool()
    sp.install_keep_route()
    client = TestClient(_APP.app)
    r = client.post("/v1/keep", json={"model": "nope"})
    # 404, not 200: a typo'd keep must not read as success (launch checks the
    # status code); the body still names the id for older/other clients.
    assert r.status_code == 404, r.text
    assert r.json() == {"status": "unknown_model", "model": "nope"}


def test_keep_missing_model_field():
    from fastapi.testclient import TestClient

    _PKG._kq_residency_pool = _FakeKeepPool()
    sp.install_keep_route()
    client = TestClient(_APP.app)
    r = client.post("/v1/keep", json={})
    assert r.status_code == 400, r.text
    assert r.json() == {"status": "error", "message": "missing 'model'"}


def test_release_preload_holds_keeps_hold_on_release_failure(caplog):
    """A hold whose release() raises must stay tracked: dropping it
    un-released would pin the model resident for the process lifetime."""
    from types import SimpleNamespace

    class _BadHold:
        _entry = SimpleNamespace(model_path="/abs/qwen.gguf")
        released = False

        def release(self):
            raise RuntimeError("release broke")

    class _GoodHold:
        _entry = SimpleNamespace(model_path="/abs/qwen.gguf")
        released = False

        def release(self):
            self.released = True

    bad, good = _BadHold(), _GoodHold()
    sp_routes._PRELOAD_HOLDS[:] = [bad, good]
    try:
        with caplog.at_level("WARNING", logger="gmlx.serve.patches.routes"):
            n = sp_routes._release_preload_holds(object(), None)
        assert n == 1
        assert good.released
        assert sp_routes._PRELOAD_HOLDS == [bad]
        assert any("keeping it tracked" in r.message for r in caplog.records)
    finally:
        sp_routes._PRELOAD_HOLDS.clear()


_IMAGE_DOC = {"models": {"qwen": {"path": "/abs/qwen.gguf"}},
              "image_models": {"zit": {"path": "/abs/zit.safetensors",
                                       "encoder": "/abs/enc.gguf",
                                       "vae": "/abs/vae.safetensors"}}}


def test_snapshot_names_the_kind_of_each_resident_model():
    _APP._server_runtime_snapshot = lambda: {}

    row = {"pinned": False, "busy": 0, "footprint_bytes": 1, "idle_s": 0.0,
           "ttl_s": None}

    class _FakePool:
        def stats(self):
            return {"resident": [
                dict(row, model_path="/abs/qwen.gguf", kind="chat"),
                dict(row, model_path="/abs/zit.safetensors", kind="image")]}

    _register(_IMAGE_DOC)
    _PKG._kq_residency_pool = _FakePool()
    try:
        sp.install_runtime_snapshot_enrichment()
        rows = _APP._server_runtime_snapshot()["resident_models"]
    finally:
        serving.clear_resolved_models()
    assert [(r["ids"], r["kind"]) for r in rows] == [
        (["qwen"], "chat"), (["zit"], "image")]


def test_models_payload_lists_image_models_with_their_markers(
        monkeypatch, tmp_path):
    from types import SimpleNamespace

    from gmlx.image import loader
    from gmlx.image.registry import get_family

    files = {n: tmp_path / n for n in ("zit.gguf", "qi.gguf", "enc.gguf",
                                         "mm.gguf", "vae.gguf")}
    for f in files.values():
        f.write_bytes(b"x")
    edit = SimpleNamespace(name="qwen_image21",
                           edit=get_family("qwen_image21").edit)
    plain = SimpleNamespace(name="z_image", edit=None)
    monkeypatch.setattr(loader, "identify_dit", lambda path, **k: SimpleNamespace(
        family=edit if path.endswith("qi.gguf") else plain,
        variant="turbo"))
    sp_routes._IMAGE_IDENTITY.clear()
    _register({
        "server": {"defaults": {"image_model": "qi"}},
        "models": {"qwen": {"path": "/abs/qwen.gguf"}},
        "image_models": {
            "zit": {"path": str(files["zit.gguf"]),
                    "encoder": str(files["enc.gguf"]),
                    "vae": str(files["vae.gguf"]), "pin": True},
            "qi": {"path": str(files["qi.gguf"]),
                   "encoder": str(files["enc.gguf"]),
                   "encoder_mmproj": str(files["mm.gguf"]),
                   "vae": str(files["vae.gguf"])}}})

    class _FakePool:
        def stats(self):
            return {"resident": [{"model_path": str(files["qi.gguf"]),
                                  "pinned": False, "kind": "image",
                                  "footprint_bytes": 1, "idle_s": 0.0}]}

    _PKG._kq_residency_pool = _FakePool()
    try:
        by_id = {m["id"]: m for m in sp_routes._models_payload()["data"]}
    finally:
        _PKG._kq_residency_pool = None
        serving.clear_resolved_models()
    assert by_id["qwen"].get("image") is None
    zit, qi = by_id["zit"], by_id["qi"]
    assert zit["image"] is True and qi["image"] is True
    assert (zit["family"], zit["variant"], zit["edit"]) == ("z_image", "turbo",
                                                           False)
    assert (qi["family"], qi["edit"]) == ("qwen_image21", True)
    assert (zit["resident"], zit["pinned"], zit["default"]) == (False, True,
                                                                False)
    assert (qi["resident"], qi["pinned"], qi["default"]) == (True, False, True)
    assert "context_length" not in zit
    assert set(by_id["qwen"]) - {"context_length", "max_context_at_width_1",
                                  "adapters", "control_vectors",
                                  "modalities"} <= set(zit)
    assert by_id["qwen"]["modalities"] == ["text"]
    assert by_id["qwen"]["adapters"] == [] and "adapters" not in zit
    assert by_id["qwen"]["control_vectors"] == [] and "control_vectors" not in zit


def test_models_payload_lists_the_voices_of_a_model_that_speaks(
        monkeypatch, tmp_path):
    """A chat entry that lists ``speech`` names the model's voices, its
    default first. No other entry has the key."""
    import gmlx.load.discovery as disc
    from lfm3_header import write_lfm3_header, write_projector_header

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(disc, "_HEADER_DISK", None)
    lfm = write_lfm3_header(tmp_path / "lfm3.gguf", templates=("tts",))
    speaks = write_projector_header(tmp_path / "mmproj-omni.gguf",
                                    vision=True, audio=True, speech=True)
    sees = write_projector_header(tmp_path / "mmproj-vl.gguf", vision=True)
    _register({"models": {"omni": {"path": lfm, "mmproj": speaks},
                          "vl": {"path": lfm, "mmproj": sees}}})
    try:
        by_id = {m["id"]: m for m in sp_routes._models_payload()["data"]}
    finally:
        serving.clear_resolved_models()
    assert by_id["omni"]["modalities"] == ["text", "vision", "audio", "speech"]
    assert by_id["omni"]["voices"] == ["female", "male"]
    assert "voices" not in by_id["vl"]


def test_models_payload_lists_krea_2_by_its_header(monkeypatch, tmp_path):
    import json
    from dataclasses import replace
    from pathlib import Path

    from gmlx.image import fingerprint, loader

    fixtures = Path(__file__).resolve().parents[1] / "fixtures" / "image"
    views = {}
    for variant in ("turbo", "raw"):
        d = json.loads((fixtures / f"krea2_{variant}_q4_k_m.header.json")
                       .read_text())
        views[f"k2{variant[0]}.gguf"] = fingerprint.HeaderView(
            kv=dict(d["kv"]), tensors={n: fingerprint.Tensor(tuple(sh), c)
                                       for n, sh, c in d["tensors"]})
    for n in (*views, "enc.gguf", "mm.gguf", "vae.gguf"):
        (tmp_path / n).write_bytes(b"x")
    # A header names the family; the variant comes from the weight hash,
    # which a header fixture does not carry.
    monkeypatch.setattr(loader, "identify_dit", lambda path, **k: replace(
        fingerprint.identify(views[Path(path).name]),
        variant={"k2t": "turbo", "k2r": "unknown"}[Path(path).stem]))
    sp_routes._IMAGE_IDENTITY.clear()
    entry = {"encoder": str(tmp_path / "enc.gguf"),
             "vae": str(tmp_path / "vae.gguf")}
    _register({"image_models": {
        "k2t": {"path": str(tmp_path / "k2t.gguf"), **entry},
        # A vision tower does not make a family that takes no reference
        # images an editing one.
        "k2r": {"path": str(tmp_path / "k2r.gguf"), **entry,
                "encoder_mmproj": str(tmp_path / "mm.gguf")}}})
    _PKG._kq_residency_pool = None
    try:
        by_id = {m["id"]: m for m in sp_routes._models_payload()["data"]}
    finally:
        serving.clear_resolved_models()
    assert [(by_id[i]["image"], by_id[i]["family"], by_id[i]["variant"],
             by_id[i]["edit"]) for i in ("k2t", "k2r")] == [
        (True, "krea2", "turbo", False), (True, "krea2", "unknown", False)]


def test_models_payload_lists_flux3_klein_as_editing_without_a_tower(
        monkeypatch, tmp_path):
    """Both FLUX.3 klein variants by their headers, each an editing entry
    on the encoder alone."""
    import json
    from pathlib import Path

    from gmlx.image import fingerprint, loader

    fixtures = Path(__file__).resolve().parents[1] / "fixtures" / "image"
    views = {}
    for stem, name in (("f3d", "flux3_klein_q4_k_m"),
                       ("f3b", "flux3_klein_base_q4_k_m")):
        d = json.loads((fixtures / f"{name}.header.json").read_text())
        views[f"{stem}.gguf"] = fingerprint.HeaderView(
            kv=dict(d["kv"]), tensors={n: fingerprint.Tensor(tuple(sh), c)
                                       for n, sh, c in d["tensors"]})
    for n in (*views, "enc.gguf", "vae.gguf"):
        (tmp_path / n).write_bytes(b"x")
    monkeypatch.setattr(loader, "identify_dit", lambda path, **k: (
        fingerprint.identify(views[Path(path).name])))
    sp_routes._IMAGE_IDENTITY.clear()
    entry = {"encoder": str(tmp_path / "enc.gguf"),
             "vae": str(tmp_path / "vae.gguf")}
    _register({"image_models": {
        "f3d": {"path": str(tmp_path / "f3d.gguf"), **entry},
        "f3b": {"path": str(tmp_path / "f3b.gguf"), **entry}}})
    _PKG._kq_residency_pool = None
    try:
        by_id = {m["id"]: m for m in sp_routes._models_payload()["data"]}
    finally:
        serving.clear_resolved_models()
    assert [(by_id[i]["family"], by_id[i]["variant"], by_id[i]["edit"])
            for i in ("f3d", "f3b")] == [
        ("flux3_klein", "distilled", True), ("flux3_klein", "base", True)]


def test_snapshot_carries_the_image_section_with_image_models():
    from gmlx.serve.patches import images

    _APP._server_runtime_snapshot = lambda: {}
    _PKG._kq_residency_pool = None
    sp.install_runtime_snapshot_enrichment()
    _register({"models": {"qwen": {"path": "/abs/qwen.gguf"}}})
    try:
        assert "images" not in _APP._server_runtime_snapshot()
        _register(_IMAGE_DOC)
        snap = _APP._server_runtime_snapshot()
    finally:
        serving.clear_resolved_models()
    assert snap["images"] == images.STATE.metrics()


def test_keep_and_unload_take_an_image_model(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(sp_routes, "_spawn_keep_warm", lambda model_id: None)
    _register(_IMAGE_DOC)
    pool = _FakeKeepPool()
    evicted = []
    pool.evict = lambda path, **k: evicted.append(path) or True
    _PKG._kq_residency_pool = pool
    try:
        sp.install_keep_route()
        sp.install_pool_aware_unload()
        client = TestClient(_APP.app)
        r = client.post("/v1/keep", json={"model": "zit", "warm": False})
        assert r.status_code == 200, r.text
        assert pool.kept == [("/abs/zit.safetensors", True)]
        r = client.post("/unload", json={"model": "zit"})
        assert r.status_code == 200, r.text
        assert evicted == ["/abs/zit.safetensors"]
    finally:
        serving.clear_resolved_models()


@pytest.mark.parametrize("family,tower,edit", [
    ("qwen_image21", None, False), ("qwen_image21", "/mm.gguf", True),
    ("flux3_klein", None, True), ("flux2_klein", None, True),
    ("z_image", "/mm.gguf", False)])
def test_a_models_entry_edits_with_the_vision_tower_its_family_needs(
        monkeypatch, tmp_path, family, tower, edit):
    """Qwen-Image edits with its tower, the encoders of FLUX.3 klein and
    FLUX.2 klein read the prompt alone, and Z-Image takes no references."""
    from types import SimpleNamespace

    from gmlx.image import loader
    from gmlx.image.registry import get_family

    p = tmp_path / "d.gguf"
    p.write_bytes(b"x")
    monkeypatch.setattr(loader, "identify_dit", lambda path, variant=None: (
        SimpleNamespace(family=get_family(family), variant="base")))
    sp_routes._IMAGE_IDENTITY.clear()
    rm = SimpleNamespace(path=str(p), family=None, pin=False,
                         encoder_mmproj=tower)
    entry = sp_routes._image_entry("m", rm, resident=False, pinned=False,
                                   default=False)
    assert entry["edit"] is edit and entry["family"] == family


def test_image_identity_reads_the_entry_variant(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from gmlx.image import loader

    p = tmp_path / "d.gguf"
    p.write_bytes(b"x")
    asked = []
    fam = SimpleNamespace(name="krea2", edit=None)
    monkeypatch.setattr(loader, "identify_dit", lambda path, variant=None: (
        asked.append(variant)
        or SimpleNamespace(family=fam, variant=variant or "unknown")))
    sp_routes._IMAGE_IDENTITY.clear()
    assert sp_routes._image_identity(str(p))[1] == "unknown"
    assert sp_routes._image_identity(str(p), "turbo")[1] == "turbo"
    assert asked == [None, "turbo"]
