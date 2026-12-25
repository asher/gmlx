"""Config-driven HTTP routes: /v1/models override, HF-download gate,
runtime-snapshot enrichment, pool-aware /unload, the audio/embeddings/rerank
subservice routes, /v1/reload, keep/preload warming, and resolver error
bodies."""

from __future__ import annotations

import importlib
import logging
import os
import threading
import time

from fastapi import Request  # module-level so stringized annotations resolve
from starlette.concurrency import run_in_threadpool

from .. import capacity as _capacity
from ..subservice import service_display
import gmlx.serve.bridge_vlm as serving
from gmlx.memory import policy as _mem_policy
from gmlx.upstream.patching import link, wrapped_with

from ._common import (
    _error_content,
    _PATCH_FLAG,
    _get_pool,
    _remove_routes,
)
from .api_contract import model_context_limit

_log = logging.getLogger(__name__)


def _mtime(path) -> int:
    try:
        return int(os.path.getmtime(path))
    except Exception:
        return 0


def _context_length(spec) -> int | None:
    """The GGUF's trained context, capped by the model's context limit."""
    trained = _capacity.effective_context_length(
        spec.path, getattr(spec, "rope_scaling", None))
    limit = model_context_limit(spec)
    if trained and limit:
        return min(trained, limit)
    return trained or limit


def _alias_spec(name, rm):
    """The alias resolved with its own profile, whose load keys can differ
    from the target's. The target's spec when the alias does not resolve."""
    try:
        return serving.resolve_request_model(name)[1]
    except Exception:
        return rm


def _models_payload() -> dict:
    """The ``/v1/models`` body: every configured/discovered id, plus alias entries
    (pickable presets, marked ``alias_of``), with resident / pinned / capability /
    ``default`` markers. Never the HF cache."""
    serving.reregister_missing_models()   # a restored file re-appears here
    models = serving.resolved_models()
    resident, pinned = set(), set()
    # Key on the loaded id, not the path. Two ids can share one GGUF
    # and two profiles of one id can load different kv_bits. The path
    # map is the last resort.
    kv_by_loaded, kv_by_id, kv_by_path = {}, {}, {}
    pool = _get_pool()
    if pool is not None:
        for e in pool.stats()["resident"]:
            if e.get("kind") == "segment":   # another Mac's layers, no model here
                continue
            resident.add(e["model_path"])
            if e["pinned"]:
                pinned.add(e["model_path"])
            if e.get("kv_quant") is not None:
                loaded_as = e.get("loaded_as")
                if loaded_as:
                    kv_by_loaded[loaded_as] = e["kv_quant"]
                    kv_by_id.setdefault(loaded_as.split("@", 1)[0],
                                        e["kv_quant"])
                kv_by_path.setdefault(e["model_path"], e["kv_quant"])
    default_id = serving.default_model_id()

    def _kv_for(mid, rm, alias_of, profile):
        base = alias_of or mid
        prof = profile if alias_of else rm.profile_name
        if prof and f"{base}@{prof}" in kv_by_loaded:
            return kv_by_loaded[f"{base}@{prof}"]
        if base in kv_by_loaded:
            return kv_by_loaded[base]
        return kv_by_id.get(base, kv_by_path.get(rm.path))

    def _entry(mid, rm, *, alias_of=None, profile=None, spec=None):
        modalities = _modalities(rm)
        return {
            "id": mid,
            "object": "model",
            "created": _mtime(rm.path),
            "owned_by": "gmlx",
            "resident": rm.path in resident,
            # Resident models only: the policy resolves at load.
            "kv_quant": _kv_for(mid, rm, alias_of, profile),
            "pinned": bool(rm.pin) or rm.path in pinned,
            "speculative": bool(rm.speculative),
            "vlm": rm.mmproj is not None,
            # A decision model answers on /v1/systemone and never chats;
            # chat clients skip an entry that carries this marker.
            **({"decision": True} if _decision(rm) else {}),
            # What the model takes and gives: text, vision, audio (audio
            # input) and speech (speech output).
            "modalities": modalities,
            # The voices of a model that speaks, its default first.
            **({"voices": _voices()} if "speech" in modalities else {}),
            "profile": profile if alias_of else rm.profile_name,
            "family": getattr(rm, "family", None),   # sampling family (profiles.py)
            "default": mid == default_id,            # aliases never == default_id
            # The GGUF's trained context capped by max_kv_size, and (for the
            # model the capacity table was derived from) how much of it fits
            # at width 1 - what a harness sizes its context window /
            # compaction from.
            "context_length": _context_length(spec or rm),
            "max_context_at_width_1": _capacity.max_context_at_width_1(rm.path),
            # Index (the lora id), file name, default strength and the
            # sha256 of the loaded bytes; never a path.
            "adapters": serving.adapter_listing(spec or rm, pool),
            "control_vectors": serving.cvec_listing(spec or rm, pool),
            **({"alias_of": alias_of} if alias_of else {}),
        }

    data = [_entry(mid, rm) for mid, rm in models.items()]
    # Alias entries point at a real model's bytes (so they inherit its residency /
    # capability flags) but carry the alias's own baked profile.
    for name, (target_id, profile) in serving.aliases().items():
        rm = models.get(target_id)
        if rm is not None:
            data.append(_entry(name, rm, alias_of=target_id,
                               profile=profile or rm.profile_name,
                               spec=_alias_spec(name, rm)))
    default_image = serving.default_image_model_id()
    for iid, rm in serving.image_models().items():
        data.append(_image_entry(iid, rm, resident=rm.path in resident,
                                 pinned=rm.path in pinned,
                                 default=iid == default_image))
    return {"object": "list", "data": data}


def _voices() -> list:
    from ..native_tts import voices

    return list(voices())


def _decision(rm) -> bool:
    from gmlx.load.discovery import header_meta

    path = getattr(rm, "path", None)
    return bool(isinstance(path, str)
                and (header_meta(path) or {}).get("decision"))


def _modalities(rm) -> list:
    """The ``modalities`` of a chat entry, from its projector's header."""
    from gmlx.load.discovery import projector_caps

    from ..native_tts import tts_adapter

    out = ["text"]
    mmproj = getattr(rm, "mmproj", None)
    if not mmproj:
        return out
    try:
        caps = projector_caps(mmproj)
        if caps.vision:
            out.append("vision")
        if caps.audio_in or caps.speech_encoder:
            out.append("audio")
        if tts_adapter(rm.path, mmproj):
            out.append("speech")
    except Exception:  # noqa: BLE001  a bad file is listed as text
        return ["text"]
    return out


_IMAGE_IDENTITY: dict = {}


def _image_identity(path: str, variant: str | None = None) -> tuple:
    """``(family, variant, edits)`` of a DiT from its header, under the
    entry's ``variant`` when it names one, cached on the file's size and
    mtime. ``edits`` is whether the edits routes take its references on
    an entry without the vision tower and with it. ``(None, None, (False,
    False))`` for a file that does not identify."""
    none = (None, None, (False, False))
    try:
        st = os.stat(path)
    except OSError:
        return none
    key = (path, variant, st.st_size, st.st_mtime_ns)
    hit = _IMAGE_IDENTITY.get(key)
    if hit is None:
        from gmlx.image.loader import identify_dit
        from gmlx.serve.image_service import serves_edits

        try:
            ident = identify_dit(path, variant=variant)
            hit = (ident.family.name, ident.variant,
                   (serves_edits(ident.family, False),
                    serves_edits(ident.family, True)))
        except Exception:  # noqa: BLE001 - a bad file is listed without them
            hit = none
        if len(_IMAGE_IDENTITY) > 64:
            _IMAGE_IDENTITY.clear()
        _IMAGE_IDENTITY[key] = hit
    return hit


def _image_entry(iid: str, rm, *, resident: bool, pinned: bool,
                 default: bool) -> dict:
    """An image model in ``/v1/models``: the keys of a chat entry without
    the context figures, plus ``image``, the family, the variant and
    ``edit``, which is true when the family takes reference images and
    the entry has its vision tower, or its encoder reads the prompt
    alone."""
    family, variant, edits = _image_identity(rm.path,
                                             getattr(rm, "variant", None))
    return {
        "id": iid, "object": "model", "created": _mtime(rm.path),
        "owned_by": "gmlx", "resident": resident, "kv_quant": None,
        "pinned": bool(rm.pin) or pinned, "speculative": False,
        "vlm": False, "profile": None,
        "family": family or rm.family, "default": default,
        "image": True, "variant": variant,
        "edit": edits[bool(rm.encoder_mmproj)],
    }


def _service_entry(sid: str, marker: str, value) -> dict:
    """A service advertisement shaped like a chat entry (same keys, so naive
    consumers can index any of them) plus its capability marker."""
    return {
        "id": sid, "object": "model", "created": 0, "owned_by": "gmlx",
        "resident": False, "kv_quant": None, "pinned": False,
        "speculative": False, "vlm": False,
        "profile": None, "family": None, "default": False,
        marker: True, "alias_of": service_display(value),
    }


def _service_file_on_disk(value, model_dirs) -> bool:
    """False only when ``value`` names a GGUF whose file is verifiably absent
    right now - the /v1/models advertisement for a service must degrade with
    the disk the way chat entries do. Repo-id services have nothing to stat."""
    from .. import embeddings as _emb
    if not _emb._is_gguf_ref(value):
        return True
    try:
        from gmlx.config import resolve_path
        p = resolve_path(value, list(model_dirs))
        return bool(p) and os.path.exists(p)
    except Exception:
        return False


# The service models that /v1/models advertises, which a reload replaces.
_LISTED_SERVICES: dict = {}


def _list_services(stt_model, tts_model, embeddings_model, rerank_model,
                   model_dirs) -> None:
    _LISTED_SERVICES.clear()
    _LISTED_SERVICES.update(stt=stt_model, tts=tts_model,
                            embeddings=embeddings_model, rerank=rerank_model,
                            model_dirs=tuple(model_dirs or ()))


def install_models_endpoint_override(stt_model: str | None = None,
                                     tts_model: str | None = None,
                                     embeddings_model: str | None = None,
                                     rerank_model: str | None = None,
                                     model_dirs=()
                                     ) -> None:
    """Replace ``/v1/models`` + ``/models`` so they list configured ids, not the
    HF cache. Plain-dict return (no response_model) so the markers survive.
    When STT/TTS/embeddings/rerank is configured, a ``whisper-1`` / ``tts-1`` /
    ``text-embedding-3-small`` / ``reranker`` entry advertises it (the names
    OpenAI/Cohere clients probe for), shaped like a chat entry plus a ``stt`` /
    ``tts`` / ``embeddings`` / ``rerank`` marker; ``alias_of`` names the
    configured model without leaking local paths. A GGUF-backed service whose
    file is missing on disk is de-listed (checked per request; it re-appears
    the moment the file is back, like a chat entry)."""
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    _list_services(stt_model, tts_model, embeddings_model, rerank_model,
                   model_dirs)

    async def models_endpoint():
        # Off the event loop: the first call after boot scans each configured
        # GGUF's header for its trained context (tens of ms of pure Python
        # per file), which would stall every in-flight SSE stream.
        payload = await run_in_threadpool(_models_payload)
        listed = dict(_LISTED_SERVICES)
        stt_model, tts_model = listed["stt"], listed["tts"]
        embeddings_model, rerank_model = listed["embeddings"], listed["rerank"]
        model_dirs = listed["model_dirs"]
        if stt_model:
            payload["data"].append(_service_entry("whisper-1", "stt", stt_model))
        if tts_model:
            payload["data"].append(_service_entry("tts-1", "tts", tts_model))
        if embeddings_model and _service_file_on_disk(embeddings_model,
                                                      model_dirs):
            payload["data"].append(_service_entry(
                "text-embedding-3-small", "embeddings", embeddings_model))
        if rerank_model and _service_file_on_disk(rerank_model, model_dirs):
            payload["data"].append(_service_entry(
                "reranker", "rerank", rerank_model))
        return payload

    _remove_routes(app, "/v1/models", "/models")
    app.add_api_route("/v1/models", models_endpoint, methods=["GET"],
                      include_in_schema=False)
    app.add_api_route("/models", models_endpoint, methods=["GET"],
                      include_in_schema=False)


def install_runtime_settings_removal() -> None:
    """Drop mlx-vlm's ``/v1/settings`` and ``/settings``. Their fields
    include the APC disk folder and the drafter path, which the next model
    build would create and load, and gmlx takes its settings from its
    config file. :func:`install_unconfigured_answers` answers the paths."""
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    _remove_routes(app, "/v1/settings", "/settings")


# The routes of each optional service, with the config key that turns it on.
_SERVICE_ROUTES = {
    "stt": ("Speech to text", ("/v1/audio/transcriptions", "/audio/transcriptions",
                               "/v1/audio/translations", "/audio/translations")),
    "tts": ("Text to speech", ("/v1/audio/speech", "/audio/speech",
                               "/v1/audio/voices", "/audio/voices")),
    "embeddings": ("Embeddings", ("/v1/embeddings", "/embeddings")),
    "rerank": ("Reranking", ("/v1/rerank", "/rerank")),
}
_SETTINGS_PATHS = ("/v1/settings", "/settings")
_UNCONFIGURED_FLAG = "_kq_gguf_unconfigured_answers"
# The services whose key is set but whose model was missing at start, and
# the install command of those whose optional extra was missing.
_MISSING_SERVICES: set[str] = set()
_MISSING_EXTRAS: dict[str, str] = {}


def note_missing_service(key: str, extra: str | None = None) -> None:
    """Record that ``server.<key>`` is set, but the server runs without the
    service because its model was missing, or, with ``extra``, the optional
    extra that this install command adds."""
    _MISSING_SERVICES.add(key)
    if extra:
        _MISSING_EXTRAS[key] = extra
    else:
        _MISSING_EXTRAS.pop(key, None)


def missing_extras() -> dict[str, str]:
    """The services that run off because their optional extra is missing,
    each with the command that adds it."""
    return dict(_MISSING_EXTRAS)


def clear_missing_services() -> dict[str, str | None]:
    """Forget the missing services before a reload resolves them again, and
    return the ones it forgot, each with its install command or None."""
    missing = {key: _MISSING_EXTRAS.get(key) for key in _MISSING_SERVICES}
    _MISSING_SERVICES.clear()
    _MISSING_EXTRAS.clear()
    return missing


def unconfigured_answers(cfg) -> dict[str, str]:
    """The message for each path that has no route because its service is
    not configured, and for the runtime settings paths."""
    out = {}
    for key, (what, paths) in _SERVICE_ROUTES.items():
        if getattr(cfg, key, None):
            continue
        if key in _MISSING_EXTRAS:
            message = (f"{what} is off on this server, because its optional {key} "
                       f"extra is not installed. To add it: {_MISSING_EXTRAS[key]}, "
                       "then run gmlx restart.")
        elif key in _MISSING_SERVICES:
            message = (f"{what} is off on this server, because the model that "
                       f"server.{key} names was missing when the server started "
                       "or last reloaded. The server log names the model. Fetch "
                       "it, then run gmlx restart.")
        else:
            message = (f"{what} is not configured on this server. Set "
                       f"server.{key} in its config file, then run gmlx restart.")
        for path in paths:
            out[path] = message
    for path in _SETTINGS_PATHS:
        out[path] = ("This server takes its settings from its config file, not "
                     "from this route. Edit the file, then send POST /v1/reload, "
                     "or run gmlx restart for a server setting.")
    return out


# The answers of the unconfigured-service middleware, which a reload replaces.
_UNCONFIGURED_ANSWERS: dict[str, str] = {}


def _refresh_unconfigured_answers(cfg) -> None:
    answers = unconfigured_answers(cfg)
    _UNCONFIGURED_ANSWERS.clear()
    _UNCONFIGURED_ANSWERS.update(answers)


def install_unconfigured_answers(cfg) -> None:
    """Answer a request to a service that is not configured with 404 and a
    message that names the config key, before its body is read. Install it
    after the media gate and before the API key check, so it runs inside
    the key check and outside the gate, which reads every body. A second
    call only replaces the answers."""
    from fastapi.responses import JSONResponse

    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    _refresh_unconfigured_answers(cfg)
    if getattr(app.state, _UNCONFIGURED_FLAG, False):
        return

    async def _unconfigured(request, call_next):
        message = _UNCONFIGURED_ANSWERS.get(request.url.path)
        if message is not None:
            from .hardening import _log_refusal
            _log_refusal(f"404 {message}", message, 404, kind="route")
            return JSONResponse(status_code=404, content=_error_content(
                request.url.path, 404, "invalid_request_error", message))
        return await call_next(request)

    app.middleware_stack = None
    app.middleware("http")(_unconfigured)
    setattr(app.state, _UNCONFIGURED_FLAG, True)


def _both_paths(path: str) -> tuple[str, str]:
    """``path`` and the same path without ``/v1``, for clients configured
    without it."""
    return path, path.removeprefix("/v1")


def install_auto_docs_removal() -> None:
    """Drop FastAPI's auto-docs routes (``/openapi.json``, ``/docs``,
    ``/redoc``) - the OpenAI-compatible API itself is untouched. The generated
    schema is mlx-vlm's, not this server's: after the route surgery here it
    describes endpoints that don't exist and misses the ones that do. A 404 is
    honest; the real surface is documented in docs/api.md."""
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    _remove_routes(app, "/openapi.json", "/docs", "/docs/oauth2-redirect",
                   "/redoc")


# HF-download gate
class HFAccessDisabled(RuntimeError):
    """A request would resolve a non-local, non-GGUF id from HF, but HF access is
    off. Enable ``server.hf_cache`` to resolve named hf ids from the local cache."""


def _gate_model_path(path_or_hf_repo, hf_cache: bool, original, *args, **kwargs):
    p = str(path_or_hf_repo)
    if p.endswith(".gguf") or os.path.exists(os.path.expanduser(p)):
        return original(path_or_hf_repo, *args, **kwargs)   # local / GGUF: allow
    if not hf_cache:
        raise HFAccessDisabled(
            f"HF access is disabled and {p!r} is not a local GGUF. Configure it "
            f"in models:, or set server.hf_cache to resolve named hf ids from the "
            f"local cache (never the network).")
    return original(path_or_hf_repo, *args, **kwargs)        # offline-env enforced


def install_hf_download_gate(hf_cache: bool) -> None:
    """Wrap ``utils.get_model_path`` to refuse a network download. With ``hf_cache``
    on, force local-cache-only resolution (``HF_HUB_OFFLINE`` / ``TRANSFORMERS_OFFLINE``)
    so a named hf id resolves from the cache but never the network. Idempotent."""
    utils = importlib.import_module("gmlx._vendor.mlx_vlm.utils")
    if hf_cache:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if wrapped_with(utils.get_model_path, _PATCH_FLAG):
        return
    original = utils.get_model_path

    def get_model_path(path_or_hf_repo, *args, **kwargs):
        return _gate_model_path(path_or_hf_repo, hf_cache, original, *args, **kwargs)

    get_model_path.__dict__[_PATCH_FLAG] = True
    utils.get_model_path = link(get_model_path, original)


# Runtime-snapshot enrichment (lifts /health + /v1/metrics)
def _resident_models_view() -> list:
    """A per-entry view of the residency pool for the runtime snapshot - id(s),
    pinned, idle/ttl, footprint. Empty when no pool is installed."""
    pool = _get_pool()
    if pool is None:
        return []
    path_to_ids = getattr(serving, "_PATH_TO_IDS", {})
    out = []
    for e in pool.stats()["resident"]:
        kind = e.get("kind", "chat")
        if kind == "segment":           # another Mac's layers, no model here
            continue
        if kind == "image":
            ids = serving.image_ids_for_path(e["model_path"])
        elif kind == "video":
            ids = [e["loaded_as"]] if e.get("loaded_as") else []
        else:
            ids = path_to_ids.get(e["model_path"], [])
        out.append({
            "ids": ids,
            "kind": kind,
            "model_path": e["model_path"],
            "loaded_as": e.get("loaded_as"),
            "profile": e.get("profile"),
            "pinned": e["pinned"],
            "kept": e.get("kept", False),
            "busy": e.get("busy", 0),
            "in_flight": e.get("in_flight", e.get("busy", 0)),
            "footprint_bytes": e["footprint_bytes"],
            "idle_s": round(e.get("idle_s", 0.0), 1),
            "ttl_s": e.get("ttl_s"),
            "kv_quant": e.get("kv_quant"),
            **({"remote_bytes": e["remote_bytes"]} if "remote_bytes" in e else {}),
        })
    return out


_SECTION_ERRORS = [0]
_SECTION_WARNED: set[str] = set()


def _section_failed(name: str) -> None:
    """Count a metrics snapshot section failure and log traceback once."""
    _SECTION_ERRORS[0] += 1
    if name in _SECTION_WARNED:
        _log.debug("metrics snapshot: %s unavailable", name, exc_info=True)
        return
    _SECTION_WARNED.add(name)
    _log.warning(
        "metrics snapshot: %s unavailable, omitting from /v1/metrics (logged once)",
        name,
        exc_info=True,
    )


def install_runtime_snapshot_enrichment() -> None:
    """Add ``resident_models[]`` to ``_server_runtime_snapshot`` so both ``/health``
    and ``/v1/metrics`` report the full pool (the handlers call it by name).
    Idempotent."""
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
    if wrapped_with(app._server_runtime_snapshot, _PATCH_FLAG):
        return
    original = app._server_runtime_snapshot

    def snapshot():
        base = original()
        base["resident_models"] = _resident_models_view()
        pool = _get_pool()
        if pool is not None:
            try:
                st = pool.stats()
                base["residency"] = {
                    k: st[k] for k in ("budget_bytes", "resident_bytes")
                    if k in st}
            except Exception:
                _section_failed("residency")
            # gmlx wires APC per residency entry. Any resident manager
            # counts as enabled.
            try:
                if pool.apc_managers() and isinstance(base.get("apc"), dict):
                    base["apc"]["enabled"] = True
            except Exception:
                _section_failed("apc")
        try:
            import mlx.core as mx

            from gmlx.memory.ceiling import headroom_bytes

            head = headroom_bytes()
            mem = {
                "active_bytes": int(mx.get_active_memory()),
                "cache_bytes": int(mx.get_cache_memory()),
                "headroom_bytes": None if head is None else int(head),
            }
            from gmlx.stream.installs import live_arenas

            arenas = live_arenas()
            if arenas:
                mem["arena_bytes"] = sum(int(f.arena_bytes) for f in arenas)
                mem["arena_nominal_bytes"] = sum(
                    int(getattr(f, "nominal_bytes", f.arena_bytes))
                    for f in arenas)
                # The room each arena leaves: KV, scores, prefill chunk,
                # buffer pool and admission reserve.
                mem["kv_room_bytes"] = sum(
                    int(getattr(f, "_room_bytes", 0)) for f in arenas)
                mem["arena_hits"] = sum(
                    int(getattr(f, "_hits", 0)) for f in arenas)
                mem["arena_lookups"] = sum(
                    int(getattr(f, "_lookups", 0)) for f in arenas)
            base["memory"] = mem
        except Exception:
            _section_failed("memory")
        try:
            from gmlx.memory.metrics import memory_view

            base.setdefault("memory", {}).update(memory_view(_section_failed))
        except Exception:
            _section_failed("memory.view")
        try:
            from ..admit_gate import admit_stats

            base["admission"] = admit_stats()
        except Exception:
            _section_failed("admission")
        try:
            from gmlx.cache.fresh_gate import fresh_stats

            base["freshness"] = fresh_stats()
        except Exception:
            _section_failed("freshness")
        try:
            from gmlx.memory.metrics import governor_stats

            base["governor"] = governor_stats()
        except Exception:
            _section_failed("governor")
        try:
            from ..capacity import get_table

            cap = get_table()
            if cap is not None:
                base["capacity"] = cap
        except Exception:
            _section_failed("capacity")
        try:
            from ..queue_cap import queue_cap_stats

            base["queue"] = queue_cap_stats()
        except Exception:
            _section_failed("queue")
        try:
            from ..queue_cap import concurrency_stats

            base["concurrency"] = concurrency_stats()
        except Exception:
            _section_failed("concurrency")
        try:
            from ..estimate import rates_view

            base["rates"] = rates_view()
        except Exception:
            _section_failed("rates")
        try:
            if serving.image_models():
                from .images import STATE as _images

                base["images"] = _images.metrics()
        except Exception:
            _section_failed("images")
        try:
            if serving.video_model_ids():
                from ..video_jobs import STORE as _videos

                base["videos"] = _videos.metrics()
        except Exception:
            _section_failed("videos")
        try:
            from ..live_requests import live_requests_view

            base["requests"] = live_requests_view()
        except Exception:
            _section_failed("requests")
        try:
            from . import cluster as serve_cluster

            node = serve_cluster.node()
            if node is not None:
                from gmlx.cluster.routes import node_view

                base["cluster"] = node_view(node)
        except Exception:
            _section_failed("cluster")
        base["metrics"] = {"section_errors_total": int(_SECTION_ERRORS[0])}
        return base

    snapshot.__dict__[_PATCH_FLAG] = True
    app._server_runtime_snapshot = link(snapshot, original)


# The cluster's routes
def install_cluster_routes() -> None:
    """``GET /v1/cluster``, ``POST /v1/cluster/plan``, ``POST
    /v1/cluster/pin`` and ``GET /v1/cluster/ledger``
    (``gmlx.cluster.routes``). Idempotent."""
    from gmlx.cluster import routes as cluster_routes

    cluster_routes.install(importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app)


# Pool-aware /unload + /v1/reload
def install_pool_aware_unload() -> None:
    """Replace ``/unload`` so an optional ``{"model": "<id>"}`` evicts just that
    resident model; no body clears the whole pool (stock behaviour).

    ``Request`` must be imported at module level: with ``from __future__ import
    annotations`` the ``request: Request`` annotation is a string FastAPI resolves
    against ``unload_endpoint.__globals__``. A local import wouldn't be in globals,
    so FastAPI would miss the special ``Request`` type and treat ``request`` as a
    required query param - every POST then 422s before the body is ever read."""
    from fastapi.responses import JSONResponse

    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app

    async def unload_endpoint(request: Request):
        try:
            body = await request.json()
        except Exception:
            body = None
        model_id = (body or {}).get("model") if isinstance(body, dict) else None
        # An unload waits on the build lock and the image worker: off the
        # event loop.
        return await run_in_threadpool(_unload, model_id)

    def _unload(model_id):
        pool = _get_pool()
        if model_id:
            if pool is None:
                # 503, not 200: without a pool the unload cannot be honored.
                return JSONResponse(status_code=503, content={
                    "status": "error", "message": "no residency pool"})
            try:
                path = serving.resolve_pool_path(model_id)
            except (KeyError, serving.ModelFileMissing):
                # 404, matching /v1/keep: a typo'd unload must not read as
                # success (clients check the status code).
                return JSONResponse(status_code=404, content={
                    "status": "unknown_model", "model": model_id})
            from ..residency import ModelBusyError
            # An explicit unload outranks the preload's lifetime hold (it
            # guards against implicit eviction, not against the operator);
            # real in-flight streams still answer 409. The eviction judges
            # busy-ness with the hold discounted and the hold is dropped only
            # after it succeeds: a 409 must leave the preload pinned, or the
            # operator's "busy, try again" would silently make it evictable.
            try:
                evicted = _evict_ignoring_retained(pool, path)
            except ModelBusyError as e:
                return JSONResponse(status_code=409, content={
                    "status": "busy", "model": model_id,
                    "in_flight": e.in_flight})
            _release_preload_holds(pool, path, only_evicted=True)
            return {"status": "success" if evicted else "not_resident",
                    "unloaded": model_id if evicted else None}

        cleared = _clear_ignoring_retained(pool) if pool is not None else False
        if pool is not None:
            # Same rule: a model skipped as busy keeps its preload hold.
            _release_preload_holds(pool, None, only_evicted=True)
        busy = pool.busy_paths() if pool is not None else []
        # The layers another Mac runs a request on stay too.
        segments = pool.busy_segments() if pool is not None else []
        if busy or segments:
            return {"status": "success" if cleared else "busy",
                    "skipped_busy": [os.path.basename(p) for p in busy],
                    **({"skipped_segments": segments} if segments else {})}
        return {"status": "success" if cleared else "no_model_loaded"}

    _remove_routes(app, "/unload")
    app.add_api_route("/unload", unload_endpoint, methods=["POST"],
                      include_in_schema=False)


def _log_aux_request(endpoint: str, model: str | None, started: float,
                     *, status: str = "ok", **fields) -> None:
    """Emit one ``[req]`` line for an auxiliary (non-generation) route.

    The audio (``/v1/audio/speech``, ``/v1/audio/transcriptions``) and
    ``/v1/embeddings`` routes are served directly here, bypassing the
    ``ServerMetricsStore`` funnel that :func:`install_request_timing_log` hooks -
    so they never produce the ``[req]`` line every chat/completions request does.
    They also sit in ``_TIMED_PATHS``, so :class:`_AccessNoiseFilter` suppresses
    their uvicorn access line on the assumption a timing line replaces it. Without
    this helper they are doubly invisible: no access line and no ``[req]`` line.
    Best-effort - a logging hiccup must never disturb the response."""
    try:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        elapsed = time.monotonic() - started
        extra = " ".join(f"{k}={v}" for k, v in fields.items() if v is not None)
        mark = "" if status == "ok" else f" {status}"
        tail = f"{extra} total={elapsed:.2f}s" if extra else f"total={elapsed:.2f}s"
        print(f"[req] {ts} {endpoint} {model or '?'}{mark} {tail}", flush=True)
    except Exception:  # noqa: S110 - a logging hiccup must never disturb the response
        pass


def _aux_error(status: int, message: str, *, err_type: str = "invalid_request_error"):
    """OpenAI-shaped error body, shared by the aux routes below."""
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=status,
                        content={"error": {"message": message,
                                           "type": err_type}})


async def _aux_json_body(request: Request):
    """Parse a JSON-object request body. Returns ``(body, None)`` on success or
    ``(None, error_response)`` for the caller to return as-is."""
    try:
        body = await request.json()
    except Exception as exc:
        return None, _aux_error(400, f"could not parse JSON body: {exc}")
    if not isinstance(body, dict):
        return None, _aux_error(400, "request body must be a JSON object")
    return body, None


def _aux_server_error(endpoint: str, model: str, started: float, exc: Exception):
    """Log + 500 for an unexpected aux-route failure. The client body stays
    generic - raw exception text can carry local paths and internals; the
    detail goes to the server log."""
    _log_aux_request(endpoint, model, started,
                     status="failed", error=type(exc).__name__, detail=exc)
    return _aux_error(
        500, f"{endpoint} failed ({type(exc).__name__}); see the server log",
        err_type="server_error")


def _aux_model_file_missing(endpoint: str, config_key: str, model: str,
                            started: float, exc: Exception):
    """Log + 404 when a configured aux model's file vanished from disk. The
    resolver detail (searched directories) stays in the server log."""
    _log_aux_request(endpoint, model, started,
                     status="failed", error=type(exc).__name__, detail=exc)
    return _aux_error(
        404,
        f"the configured `{config_key}` model is missing on disk; "
        f"restore the file, update the config, or run `gmlx sync-models`",
        err_type="model_file_missing")


def _install_audio_task_route(stt_model: str | None, *, path: str, task: str,
                              accept_language: bool) -> None:
    """Shared installer for the two Whisper multipart routes. ``task`` is
    "transcribe" (``/v1/audio/transcriptions``) or "translate" (any-language audio
    -> English, ``/v1/audio/translations``); both share the mlx-whisper model
    (``stt`` extra), so they differ only in the Whisper task and whether the
    OpenAI endpoint takes a ``language`` field (transcription does, translation
    doesn't). ``stt_model`` None => no route (404).

    The multipart parse + upload read stay on the event loop; the Whisper Metal
    work runs in Starlette's threadpool under ``stt._TRANSCRIBE_LOCK``, so requests
    serialize against each other but interleave freely with LLM batch decode.
    The route answers at ``path`` and at the same path without ``/v1``, and
    with no ``stt_model`` mlx-vlm's own routes at both are removed, since
    they decode the upload with ffmpeg before any model check."""
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    if not stt_model:
        _remove_routes(app, *_both_paths(path))
        return
    from fastapi.responses import JSONResponse, PlainTextResponse
    from starlette.concurrency import run_in_threadpool

    from .. import native_stt, stt

    async def audio_endpoint(request: Request):
        started = time.monotonic()
        try:
            form = await request.form()
        except Exception as exc:
            return _aux_error(400, f"could not parse multipart form data: {exc} "
                                   "(the stt extra includes python-multipart - "
                                   "pip install 'gmlx[stt]')")
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            return _aux_error(400, "multipart field 'file' is required")
        audio_bytes = await upload.read()
        filename = getattr(upload, "filename", "") or ""
        try:
            native = native_stt.target(str(form.get("model") or ""), stt_model)
            answer = (None if native is None else await native_stt.answer(
                request, form, native, audio_bytes, filename, task))
        except stt.STTRequestError as exc:
            return _aux_error(exc.status_code, str(exc))
        except Exception as exc:
            return _aux_server_error(path, stt_model, started, exc)
        if answer is not None:
            content, media_type = answer
            _log_aux_request(path, native, started, file=filename or None,
                             in_bytes=len(audio_bytes),
                             fmt=(str(form.get("response_format") or "") or None))
            if media_type == "application/json":
                return JSONResponse(content=content)
            return PlainTextResponse(content=content, media_type=media_type)
        try:
            content, media_type = await run_in_threadpool(
                stt.run_transcription, audio_bytes,
                filename=getattr(upload, "filename", "") or "",
                configured_model=stt_model,
                model=str(form.get("model") or ""),
                language=(str(form.get("language") or "") if accept_language
                          else ""),
                prompt=str(form.get("prompt") or ""),
                temperature=str(form.get("temperature") or ""),
                response_format=str(form.get("response_format") or ""),
                task=task,
            )
        except stt.STTRequestError as exc:
            return _aux_error(exc.status_code, str(exc))
        except Exception as exc:
            return _aux_server_error(path, stt_model, started, exc)
        _log_aux_request(path, stt_model, started,
                         file=(getattr(upload, "filename", "") or None),
                         in_bytes=len(audio_bytes),
                         fmt=(str(form.get("response_format") or "") or None))
        if media_type == "application/json":
            return JSONResponse(content=content)
        return PlainTextResponse(content=content, media_type=media_type)

    _remove_routes(app, *_both_paths(path))
    for route_path in _both_paths(path):
        app.add_api_route(route_path, audio_endpoint, methods=["POST"],
                          include_in_schema=False)


def install_audio_transcription_route(stt_model: str | None) -> None:
    """Add OpenAI-compatible ``POST /v1/audio/transcriptions`` (same-language
    speech-to-text) backed by the optional mlx-whisper (``stt`` extra)."""
    _install_audio_task_route(stt_model, path="/v1/audio/transcriptions",
                              task="transcribe", accept_language=True)


def install_audio_translation_route(stt_model: str | None) -> None:
    """Add OpenAI-compatible ``POST /v1/audio/translations`` (any-language audio ->
    English) backed by the same mlx-whisper model via Whisper's ``translate`` task.
    The OpenAI translations endpoint takes no ``language`` field."""
    _install_audio_task_route(stt_model, path="/v1/audio/translations",
                              task="translate", accept_language=False)


def install_audio_speech_route(tts_model: str | None) -> None:
    """Add OpenAI-compatible ``POST /v1/audio/speech`` backed by the optional
    mlx-audio (``tts`` extra). ``tts_model`` is the resolved model (repo id or
    local dir) from ``ServerCfg.tts``; None => no route (404).

    The JSON parse stays on the event loop; ``run_synthesis`` runs in
    Starlette's threadpool but hands the model's Metal work to a dedicated
    single TTS worker thread (mlx-audio binds a model to its loading thread),
    so requests serialize against each other but interleave with LLM decode."""
    if not tts_model:
        # mlx-vlm >= 0.6.4 registers its own speech routes (per-request model
        # loading) at app build; drop them so the cfg.tts contract holds --
        # clients feature-detect TTS by probing this route for 404.
        app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
        _remove_routes(app, "/v1/audio/speech", "/audio/speech")
        return
    from fastapi.responses import Response
    from starlette.concurrency import run_in_threadpool

    from .. import native_tts, tts

    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app

    async def speech_endpoint(request: Request):
        started = time.monotonic()
        body, err = await _aux_json_body(request)
        if err is not None:
            return err
        # A served model that speaks answers the request itself.
        try:
            native = native_tts.target(str(body.get("model") or ""), tts_model)
            answer = (None if native is None
                      else await native_tts.answer(request, body, native))
        except tts.TTSRequestError as exc:
            return _aux_error(exc.status_code, str(exc))
        except Exception as exc:
            return _aux_server_error("/v1/audio/speech", tts_model, started, exc)
        if answer is not None:
            _log_aux_request("/v1/audio/speech", native, started,
                             voice=(str(body.get("voice") or "") or None),
                             chars=len(str(body.get("input") or "")),
                             fmt=(str(body.get("response_format") or "")
                                  or None))
            return answer
        try:
            content, media_type = await run_in_threadpool(
                tts.run_synthesis, str(body.get("input") or ""),
                configured_model=tts_model,
                model=str(body.get("model") or ""),
                voice=str(body.get("voice") or ""),
                response_format=str(body.get("response_format") or ""),
                speed=str(body.get("speed") if body.get("speed") is not None
                          else ""),
            )
        except tts.TTSRequestError as exc:
            return _aux_error(exc.status_code, str(exc))
        except Exception as exc:
            return _aux_server_error("/v1/audio/speech", tts_model, started, exc)
        _log_aux_request("/v1/audio/speech", tts_model, started,
                         voice=(str(body.get("voice") or "") or None),
                         chars=len(str(body.get("input") or "")),
                         bytes=len(content))
        return Response(content=content, media_type=media_type)

    _remove_routes(app, *_both_paths("/v1/audio/speech"))
    for path in _both_paths("/v1/audio/speech"):
        app.add_api_route(path, speech_endpoint, methods=["POST"],
                          include_in_schema=False)


def install_audio_voices_route(tts_model: str | None) -> None:
    """Add ``GET /v1/audio/voices`` listing the configured TTS model's voice
    names (Kokoro's presets / qwen3-tts speakers) so clients can offer a
    picker - the OpenAI API has no voice-listing endpoint to mirror. None =>
    no route (404), which clients treat as "no listing"."""
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    if not tts_model:
        _remove_routes(app, *_both_paths("/v1/audio/voices"))
        return
    from starlette.concurrency import run_in_threadpool

    from .. import native_tts, tts

    async def voices_endpoint():
        if native_tts.is_native(tts_model):
            names = list(native_tts.voices())
            return {"model": service_display(tts_model), "voices": names,
                    "default": names[0]}
        voices = await run_in_threadpool(tts.available_voices, tts_model)
        # The Kokoro preset is the default only where the model ships it,
        # as in synthesis; qwen3-tts uses its own default speaker.
        default = tts.DEFAULT_VOICE if tts.DEFAULT_VOICE in voices else None
        return {"model": service_display(tts_model), "voices": voices,
                "default": default}

    _remove_routes(app, *_both_paths("/v1/audio/voices"))
    for path in _both_paths("/v1/audio/voices"):
        app.add_api_route(path, voices_endpoint, methods=["GET"],
                          include_in_schema=False)


def install_embeddings_route(embeddings_model: str | None, media=None) -> None:
    """Add OpenAI-compatible ``POST /v1/embeddings`` backed by
    :mod:`gmlx.serve.embeddings`. ``embeddings_model`` is the resolved model
    (a GGUF path, repo id or local dir) from ``ServerCfg.embeddings``; None =>
    no route (404). This is what ``gmlx launch open-webui`` points RAG at.
    ``media`` is where EmbeddingGemma 2 finds its towers
    (``embeddings.resolve_media``).

    The JSON parse stays on the event loop; the embedding pass (the model's Metal
    work) dispatches from Starlette's threadpool to the service's single worker
    thread (``subservice.SingleWorker``), so requests serialize against each
    other but interleave freely with LLM batch decode."""
    if not embeddings_model:
        # mlx-vlm >= 0.6.15 ships a stock /v1/embeddings route; the no-config
        # contract is a 404, so drop it rather than let it hub-load a model.
        _remove_routes(importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app,
                       "/embeddings", "/v1/embeddings")
        return
    from fastapi.responses import JSONResponse
    from starlette.concurrency import run_in_threadpool

    from .. import embeddings as embeddings_mod

    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app

    async def embeddings_endpoint(request: Request):
        started = time.monotonic()
        body, err = await _aux_json_body(request)
        if err is not None:
            return err
        try:
            payload = await run_in_threadpool(
                embeddings_mod.run_embeddings,
                configured_model=embeddings_model, body=body, media=media)
        except embeddings_mod.EmbeddingsModelError as exc:
            # The configured model cannot load: a server-side 501, logged
            # like the route's other server-side errors.
            _log_aux_request("/v1/embeddings", embeddings_model, started,
                             status="failed", error=type(exc).__name__,
                             detail=exc)
            return _aux_error(exc.status_code, str(exc), err_type=exc.err_type)
        except embeddings_mod.EmbeddingsRequestError as exc:
            return _aux_error(exc.status_code, str(exc), err_type=getattr(
                exc, "err_type", "invalid_request_error"))
        except FileNotFoundError as exc:
            key = ("server.embeddings_mmproj"
                   if isinstance(exc, embeddings_mod.ProjectorFileMissing)
                   else "server.embeddings")
            return _aux_model_file_missing("/v1/embeddings", key,
                                           embeddings_model, started, exc)
        except Exception as exc:
            return _aux_server_error("/v1/embeddings", embeddings_model,
                                     started, exc)
        data = payload.get("data") if isinstance(payload, dict) else None
        n_inputs = len(data) if isinstance(data, list) else None
        dims = (len(data[0].get("embedding", []))
                if n_inputs and isinstance(data[0], dict) else None)
        tokens = (payload.get("usage", {}) or {}).get("prompt_tokens") \
            if isinstance(payload, dict) else None
        _log_aux_request("/v1/embeddings", embeddings_model, started,
                         inputs=n_inputs, dims=dims, tokens=tokens)
        return JSONResponse(content=payload)

    _remove_routes(app, *_both_paths("/v1/embeddings"))
    for path in _both_paths("/v1/embeddings"):
        app.add_api_route(path, embeddings_endpoint, methods=["POST"],
                          include_in_schema=False)


def install_rerank_route(rerank_model: str | None) -> None:
    """Add the Cohere/Jina-shaped ``POST /v1/rerank`` (+ ``/rerank``) backed by a
    Qwen3-Reranker GGUF. ``rerank_model`` is the resolved local GGUF from
    ``ServerCfg.rerank``; None => no route (404). This is what Open WebUI's external
    reranker points at.

    The JSON parse stays on the event loop; the scoring (one model forward per
    document) dispatches from Starlette's threadpool to the service's single
    worker thread (``subservice.SingleWorker``), so requests serialize against
    each other but interleave with LLM batch decode. With no ``rerank_model``
    mlx-vlm's own routes are removed, since they load media from any path a
    document names."""
    if not rerank_model:
        _remove_routes(importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app,
                       *_both_paths("/v1/rerank"))
        return
    from fastapi.responses import JSONResponse
    from starlette.concurrency import run_in_threadpool

    from .. import rerank as rerank_mod

    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app

    async def rerank_endpoint(request: Request):
        started = time.monotonic()
        body, err = await _aux_json_body(request)
        if err is not None:
            return err
        try:
            payload = await run_in_threadpool(
                rerank_mod.run_rerank, body.get("query"), body.get("documents"),
                configured_model=rerank_model,
                model=str(body.get("model") or ""),
                top_n=body.get("top_n", body.get("top_k")),
                instruction=body.get("instruction"),
                return_documents=bool(body.get("return_documents", True)),
            )
        except rerank_mod.RerankRequestError as exc:
            return _aux_error(exc.status_code, str(exc))
        except FileNotFoundError as exc:
            return _aux_model_file_missing("/v1/rerank", "server.rerank",
                                           rerank_model, started, exc)
        except Exception as exc:
            return _aux_server_error("/v1/rerank", rerank_model, started, exc)
        results = payload.get("results") if isinstance(payload, dict) else None
        tokens = (payload.get("usage", {}) or {}).get("total_tokens") \
            if isinstance(payload, dict) else None
        _log_aux_request("/v1/rerank", rerank_model, started,
                         docs=(len(results) if isinstance(results, list) else None),
                         tokens=tokens)
        return JSONResponse(content=payload)

    _remove_routes(app, "/v1/rerank", "/rerank")
    app.add_api_route("/v1/rerank", rerank_endpoint,
                      methods=["POST"], include_in_schema=False)
    app.add_api_route("/rerank", rerank_endpoint,
                      methods=["POST"], include_in_schema=False)


def install_service_routes(cfg) -> None:
    """Install the routes of the four services for ``cfg``, whose service
    keys hold resolved models, and remove the routes of each service that is
    off. A reload calls it again, so it also replaces the services that
    ``/v1/models`` lists and the 404 answers for services that are off."""
    stt, tts = getattr(cfg, "stt", None), getattr(cfg, "tts", None)
    embeddings, rerank = getattr(cfg, "embeddings", None), getattr(cfg, "rerank", None)
    install_audio_transcription_route(stt)
    install_audio_translation_route(stt)
    install_audio_speech_route(tts)
    install_audio_voices_route(tts)
    install_embeddings_route(embeddings, getattr(cfg, "embeddings_media", None))
    install_rerank_route(rerank)
    from .images import install_image_routes
    install_image_routes(cfg)
    from .image_steps import install_image_step_routes
    install_image_step_routes(cfg)
    from .videos import install_video_routes
    install_video_routes(cfg)
    _list_services(stt, tts, embeddings, rerank,
                   getattr(cfg, "model_dirs", ()) or ())
    _refresh_unconfigured_answers(cfg)


def install_reload_route(reload_fn) -> None:
    """Add ``POST /v1/reload`` running ``reload_fn()`` (re-read config + re-register
    models, keeping warm entries). A no-op 501 when ``reload_fn`` is None."""
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app

    from fastapi.responses import JSONResponse

    async def reload_endpoint():
        if reload_fn is None:
            return JSONResponse(status_code=501, content={
                "status": "unsupported",
                "message": "reload requires a --config launch"})
        try:
            # Off the event loop: a reload re-registers models under the
            # pool's build lock, which a worker's turn or a load holds.
            result = await run_in_threadpool(reload_fn) or {}
        except Exception as exc:
            # An admin route: the message (usually a config-validation error)
            # is the point, but a failed reload must not answer 200.
            return JSONResponse(status_code=500, content={
                "status": "error", "message": str(exc)})
        return {"status": "success", **result}

    _remove_routes(app, "/v1/reload")
    app.add_api_route("/v1/reload", reload_endpoint, methods=["POST"],
                      include_in_schema=False)


def install_adapters_reload_route() -> None:
    """Add ``POST /v1/adapters/reload`` for fenced in-place hot-reload of LoRA
    adapters and control vectors on a resident model. Inherits the server's
    API-key auth middleware like ``POST /v1/reload`` and ``POST /unload``."""
    import asyncio
    import math
    import struct

    from fastapi.responses import JSONResponse

    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app

    _MAX_TIMEOUT_S = 3600.0
    _ALLOWED_FIELDS = frozenset({
        "model", "adapter_id", "cvec_id", "wait", "timeout_s",
    })

    def _err(status: int, err_type: str, message: str, **extra):
        return JSONResponse(
            status_code=status,
            content=_error_content("/v1/adapters/reload", status, err_type,
                                   message, **extra),
        )

    async def adapters_reload_endpoint(request: Request):
        body, err = await _aux_json_body(request)
        if err is not None:
            return err
        unknown = sorted(set(body) - _ALLOWED_FIELDS)
        if unknown:
            return _err(
                400, "invalid_request_error",
                f"unknown field(s): {', '.join(unknown)}; expected model, "
                "adapter_id, cvec_id, wait, timeout_s")
        model_id = body.get("model")
        if not isinstance(model_id, str) or not model_id.strip():
            return _err(400, "invalid_request_error",
                        "'model' must be a non-empty string")
        model_id = model_id.strip()

        adapter_id = body.get("adapter_id")
        if adapter_id is not None:
            if not isinstance(adapter_id, str) or not adapter_id.strip():
                return _err(400, "invalid_request_error",
                            "'adapter_id' must be a non-empty string or null")
            adapter_id = adapter_id.strip()

        cvec_id = body.get("cvec_id")
        if cvec_id is not None:
            if not isinstance(cvec_id, str) or not cvec_id.strip():
                return _err(400, "invalid_request_error",
                            "'cvec_id' must be a non-empty string or null")
            cvec_id = cvec_id.strip()

        wait = body.get("wait", True)
        if not isinstance(wait, bool):
            return _err(400, "invalid_request_error",
                        "'wait' must be true or false")

        timeout_s = body.get("timeout_s", 30.0)
        if (isinstance(timeout_s, bool)
                or not isinstance(timeout_s, (int, float))
                or not math.isfinite(float(timeout_s))
                or float(timeout_s) < 0.0
                or float(timeout_s) > _MAX_TIMEOUT_S):
            return _err(
                400, "invalid_request_error",
                f"'timeout_s' must be a finite number from 0 to "
                f"{int(_MAX_TIMEOUT_S)}")
        timeout_s = float(timeout_s)

        pool = _get_pool()
        if pool is None:
            return _err(503, "server_error", "no residency pool")

        from gmlx.load.modules import AdapterTargetMismatchError
        from ..adapter_reload import reload_model_adapters
        from ..lora_request import AdapterRequestError
        from ..residency_types import (
            ClusterSplitReloadError,
            ModelBusyError,
            ReloadTimeoutError,
        )

        try:
            result = await asyncio.to_thread(
                reload_model_adapters,
                pool,
                model_id,
                adapter_id=adapter_id,
                cvec_id=cvec_id,
                wait=wait,
                timeout_s=timeout_s,
            )
        except serving.ModelNotFound as exc:
            return _err(404, "model_not_found", str(exc),
                        available_models=exc.available)
        except serving.ModelFileMissing as exc:
            return _err(404, "model_file_missing", str(exc))
        except serving.UnknownProfile as exc:
            return _err(400, "unknown_profile", str(exc),
                        available_profiles=exc.available)
        except serving.WrongModelKind as exc:
            return _err(400, "wrong_model_kind", str(exc),
                        available_models=exc.available)
        except serving.NoModelSpecified as exc:
            return _err(400, "no_model_specified", str(exc),
                        available_models=exc.available)
        except AdapterRequestError as exc:
            return _err(400, "invalid_request_error", str(exc))
        except FileNotFoundError as exc:
            fname = os.path.basename(str(exc.filename)) if exc.filename else "file"
            return _err(404, "adapter_file_missing",
                        f"configured adapter or control-vector file is missing on disk: {fname}")
        except AdapterTargetMismatchError as exc:
            return _err(409, "adapter_target_mismatch", str(exc))
        except ClusterSplitReloadError as exc:
            return _err(409, "cluster_split_unsupported", str(exc))
        except ReloadTimeoutError as exc:
            msg = (
                f"model {model_id!r}: {exc.reason}"
                if exc.reason else
                f"model {model_id!r} still has {exc.in_flight} in-flight "
                f"request(s) after {exc.timeout_s:g}s"
            )
            return _err(409, "reload_timeout", msg, in_flight=exc.in_flight)
        except ModelBusyError as exc:
            return _err(
                409, "model_busy",
                f"model {model_id!r} has {exc.in_flight} in-flight "
                "request(s); retry or set wait=true",
                in_flight=exc.in_flight)
        except (ValueError, struct.error, IndexError,
                NotImplementedError) as exc:
            return _err(400, "invalid_adapter", str(exc))
        except OSError as exc:
            fname = os.path.basename(str(exc.filename)) if exc.filename else None
            reason = exc.strerror or type(exc).__name__
            detail = f"{fname}: {reason}" if fname else reason
            return _err(
                400, "invalid_adapter",
                f"failed to read adapter or control-vector file: {detail}")
        except Exception as exc:
            _log.warning("POST /v1/adapters/reload failed for %s", model_id,
                         exc_info=True)
            return _err(
                500, "server_error",
                f"adapter reload failed ({type(exc).__name__}); see the server log")
        return JSONResponse(status_code=200, content=result)

    _remove_routes(app, "/v1/adapters/reload")
    app.add_api_route("/v1/adapters/reload", adapters_reload_endpoint,
                      methods=["POST"], include_in_schema=False)


# Sentinel: warm with the model's inherited (resident) adapter - the common path.
_WARM_DEFAULT = object()

# Preload holds retained for the process lifetime so a background-warmed preload
# stays eviction-proof, exactly as mlx-vlm's lifespan preload hold does (its hold
# lives as long as the lifespan context - here, as long as this module). An
# explicit ``/unload`` releases them (see _release_preload_holds).
_PRELOAD_HOLDS: list = []
_PRELOAD_HOLDS_LOCK = threading.Lock()


def _accepts_ignore_retained(fn) -> bool:
    """Signature probe, not a ``try: ... except TypeError`` around the
    call: a TypeError raised inside a teardown must propagate, not retry
    a destructive eviction without the keyword."""
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "ignore_retained" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _evict_ignoring_retained(pool, path) -> bool:
    """``pool.evict(path)`` with the preload's lifetime hold discounted
    from the busy count (pools without the keyword count it as busy, the
    old behaviour)."""
    if _accepts_ignore_retained(pool.evict):
        return pool.evict(path, ignore_retained=True)
    return pool.evict(path)


def _clear_ignoring_retained(pool) -> bool:
    if _accepts_ignore_retained(pool.clear):
        return pool.clear(ignore_retained=True)
    return pool.clear()


def _prune_preload_holds(holds) -> None:
    """Drop stale holds from ``_PRELOAD_HOLDS`` after forced teardown or
    failed re-home (their refcounts were already cleaned up by the pool)."""
    dead = {id(h) for h in holds}
    with _PRELOAD_HOLDS_LOCK:
        _PRELOAD_HOLDS[:] = [h for h in _PRELOAD_HOLDS if id(h) not in dead]


def _release_preload_holds(pool, path, *, only_evicted: bool = False) -> int:
    """Drop the preload's lifetime hold(s) on ``path`` (every path when
    None). With ``only_evicted`` the holds whose entry is still resident
    (an unload that found the model busy and skipped it) are kept, so a
    409'd unload leaves the preload eviction-proof. Returns how many holds
    were released. A model reloaded later by request has no lifetime hold:
    it is TTL/LRU-managed like any other until a ``/v1/reload`` with
    ``preload`` re-pins it."""
    released = 0
    taker = getattr(pool, "take_retained_hold", None)
    with _PRELOAD_HOLDS_LOCK:
        snapshot = list(_PRELOAD_HOLDS)
    for hold in snapshot:
        if callable(taker) and hasattr(hold, "_pool"):
            action, entry, end = taker(hold, path, only_evicted=only_evicted)
            if action == "skip":
                continue
            if action == "gone":
                with _PRELOAD_HOLDS_LOCK:
                    try:
                        _PRELOAD_HOLDS.remove(hold)
                    except ValueError:
                        pass
                continue
            try:
                if entry is not None:
                    pool.release(entry)
            except Exception:
                _log.warning("preload hold release failed", exc_info=True)
            finally:
                if end is not None:
                    try:
                        end()
                    except Exception:
                        _log.warning("preload hold end hook failed", exc_info=True)
            with _PRELOAD_HOLDS_LOCK:
                try:
                    _PRELOAD_HOLDS.remove(hold)
                except ValueError:
                    pass
            released += 1
            continue
        entry = getattr(hold, "_entry", None)
        if entry is None:
            with _PRELOAD_HOLDS_LOCK:
                try:
                    _PRELOAD_HOLDS.remove(hold)
                except ValueError:
                    pass
            continue
        if path is not None and str(entry.model_path) != str(path):
            continue
        if only_evicted:
            resident = getattr(pool, "entry_resident", None)
            if callable(resident) and resident(entry):
                continue
        try:
            if hasattr(pool, "unmark_retained"):
                pool.unmark_retained(hold)
        except Exception:
            _log.warning("preload hold unmark failed; releasing anyway",
                         exc_info=True)
        try:
            hold.release()
        except Exception:
            # A dropped-but-unreleased hold would pin the model resident
            # for the process lifetime; keep it tracked for a retry.
            _log.warning("preload hold release failed; keeping it tracked",
                         exc_info=True)
            continue
        with _PRELOAD_HOLDS_LOCK:
            try:
                _PRELOAD_HOLDS.remove(hold)
            except ValueError:
                pass
        released += 1
    return released


def _load_resident(model_id, adapter=_WARM_DEFAULT, *, images: bool = False):
    """Load ``model_id`` resident through the pooled resolver and return the busy
    hold it took (or None). Must run off the event loop (a worker/daemon thread):
    the pooled ``get_cached_model`` does the multi-second build synchronously, and
    the whole point is to keep that off the loop. The caller decides the hold's
    fate - release it (a transient warm; the entry stays LRU/TTL-managed) or retain
    it (a preload kept resident for the server's lifetime).

    An image id loads only with ``images`` (keep and preload). The chat
    routes' warm passes none: it returns None without a load, and the
    route answers the image id 400. Keep and preload load a decision model
    too; the chat warm leaves it to the route's 400."""
    import contextlib

    from gmlx.load.decision import decision_scope

    from .. import residency
    if serving.is_image_model(model_id):
        if not images:
            return None
        # An image model loads through its own kind, never the chat seam.
        return residency.acquire_image_model(model_id)
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
    with decision_scope() if images else contextlib.nullcontext():
        if adapter is _WARM_DEFAULT:
            app.get_cached_model(model_id)        # pooled: resolve -> acquire
        else:
            app.get_cached_model(model_id, adapter)
    return residency._active_hold.get()


def _warm_and_release(model_id, adapter=_WARM_DEFAULT, *,
                      images: bool = False) -> None:
    """Load ``model_id`` resident, then drop the in-flight hold so it stays
    LRU/TTL-managed. The transient warm of the keep route and the preload's
    extras (a later request re-acquires the now-resident entry). ``images``
    as in :func:`_load_resident`."""
    hold = _load_resident(model_id, adapter, images=images)
    if hold is not None:
        hold.release()


def _spawn_keep_warm(model_id: str):
    """Background-load ``model_id`` resident (so it is hot before the first request),
    then drop the in-flight hold so it stays LRU-eligible - best-effort. A load
    failure is swallowed: the keep mark stands, and the first real request loads the
    model or surfaces the error normally. The residency build lock serializes this
    against other loads. Returns the started daemon thread (tests join on it)."""
    import threading

    def _run():
        try:
            _warm_and_release(model_id, images=True)
        except Exception:  # noqa: S110 - a load failure surfaces on the first real request
            pass

    thread = threading.Thread(target=_run, name="gmlx-keep-warm", daemon=True)
    thread.start()
    return thread


def _preload_extra_over_budget(model_id: str) -> bool:
    """True when an extra preload model's shard bytes exceed the streaming
    threshold (0.9x the wired budget): its page cache can't be populated and
    the streaming decode arena would fight the LRU pool for RAM, so only the
    primary preload may be a streaming model. False when undeterminable (the
    warm itself then degrades best-effort)."""
    try:
        from gmlx.load.preflight import find_split_shards

        path = serving.resolved_models()[model_id].path
        total = sum(os.path.getsize(p) for p in find_split_shards(path))
        from gmlx.device import stream_budget_bytes

        budget = stream_budget_bytes()
        if budget is None:
            return False
        return total > budget
    except Exception:
        return False


def _warm_context_lengths() -> None:
    """Fill ``capacity.trained_context_length``'s cache for every
    configured model, so the first ``/v1/models`` after boot does not pay
    the header scans on the request path. Best-effort."""
    try:
        for rm in serving.resolved_models().values():
            _capacity.effective_context_length(
                rm.path, getattr(rm, "rope_scaling", None))
    except Exception:  # noqa: S110 - warm only; the request path scans on demand
        pass


def _load_deferral(exc: BaseException):
    """The gate's LoadDeferred behind ``exc``: ``exc`` itself, or the one
    the pooled resolver turned into its 503 (raised from it). None for any
    other failure."""
    for e in (exc, exc.__cause__):
        if isinstance(e, _mem_policy.LoadDeferred):
            return e
    return None


def spawn_preload_warm(model_id: str | None, extras=(), *, retain: bool = True,
                       ready=None):
    """Background-load the preload set without blocking startup. With
    ``retain`` (a pinned primary), ``model_id`` keeps its busy hold for the
    process lifetime so it stays eviction-proof - the same effect mlx-vlm's
    lifespan preload has, but off the startup path so the port binds and
    ``/health`` answers immediately while the load runs. Without it, the
    primary's hold is released after the warm, so it stays TTL- and
    budget-evictable like any unpinned model. ``extras`` (``server.defaults.preload``) warm
    afterwards, sequentially, through ``_warm_and_release`` so they stay
    LRU/TTL-evictable (retained holds on a multi-model set would wedge the
    pool); over-budget streaming extras are skipped with a notice. Best-effort
    per model: a load failure is swallowed and that model loads lazily on
    first request -- except the gate's retryable LoadDeferred, which is
    retried with backoff for up to GMLX_PRELOAD_RETRY_S (default 600):
    a server booted while a neighbor's teardown is still unwinding must
    not permanently lose its preload to that transient. Returns the
    started daemon thread (tests join on it)."""
    import threading

    def _run():
        if ready is not None:
            ready.wait()
        else:
            from .cluster import wait_cluster_ready

            wait_cluster_ready()
        _warm_context_lengths()
        if model_id:
            try:
                retry_s = float(os.environ.get("GMLX_PRELOAD_RETRY_S", "") or 600.0)
            except ValueError:
                retry_s = 600.0
            deadline = time.monotonic() + retry_s
            attempt = 0
            while True:
                try:
                    hold = _load_resident(model_id, images=True)
                    if hold is not None and not retain:
                        hold.release()
                    elif hold is not None:
                        with _PRELOAD_HOLDS_LOCK:
                            _PRELOAD_HOLDS.append(hold)   # retain -> eviction-proof
                        pool = _get_pool()
                        if pool is not None and hasattr(pool, "mark_retained"):
                            pool.mark_retained(hold)  # not an in-flight stream
                    break
                except Exception as exc:
                    deferred = _load_deferral(exc)
                    if deferred is None:
                        print(f"[server] preload: {model_id} failed, loads "
                              f"lazily on first request "
                              f"({type(exc).__name__}: {exc})")
                        break
                    attempt += 1
                    wait = min(60.0, 10.0 * attempt)
                    if time.monotonic() + wait > deadline:
                        print(f"[server] preload: giving up after {attempt} "
                              f"deferred attempt(s); loads lazily on first "
                              f"request ({deferred})")
                        break
                    print(f"[server] preload: deferred, retry {attempt} in "
                          f"{wait:.0f}s ({deferred})")
                    time.sleep(wait)
        for mid in extras:
            if _preload_extra_over_budget(mid):
                print(f"[server] preload: skipping {mid} - over the wired "
                      "budget (streams from disk; loads on first request)")
                continue
            try:
                _warm_and_release(mid, images=True)
            except Exception as exc:
                print(f"[server] preload: {mid} failed, loads lazily on "
                      f"first request ({type(exc).__name__}: {exc})")

    thread = threading.Thread(target=_run, name="gmlx-preload-warm", daemon=True)
    thread.start()
    return thread


def install_keep_route() -> None:
    """Add ``POST /v1/keep {model, warm, keep}``: keep a model resident through the
    idle-TTL reaper, but not against LRU - it stays evictable under memory pressure.
    A softer tier than config ``pin: true`` (which exempts from both). ``warm``
    (default true) background-loads it so it is hot before the first request.
    ``keep: false`` releases the hold without evicting (the model returns to normal
    LRU/TTL life - a voice session ending should not dump a hot model); ``/unload``
    both releases and evicts.

    Module-level ``Request`` import is required (see ``install_pool_aware_unload``)."""
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app

    async def keep_endpoint(request: Request):
        from fastapi.responses import JSONResponse

        pool = _get_pool()
        if pool is None:
            # 503, matching /unload: without a pool the keep cannot be honored.
            return JSONResponse(status_code=503, content={
                "status": "error", "message": "no residency pool"})
        try:
            body = await request.json()
        except Exception:
            body = None
        model_id = (body or {}).get("model") if isinstance(body, dict) else None
        if not model_id:
            return JSONResponse(status_code=400, content={
                "status": "error", "message": "missing 'model'"})
        try:
            path = serving.resolve_pool_path(model_id)
        except (serving.ModelNotFound, serving.ModelFileMissing):
            # 404, not 200: a typo'd keep must not read as success (the
            # `launch` client checks the status code and this exact body shape).
            return JSONResponse(status_code=404, content={
                "status": "unknown_model", "model": model_id})
        except (serving.UnknownProfile, serving.NoModelSpecified) as exc:
            # A bad profile / ambiguous default is a client error (400), matching
            # install_resolver_error_handlers and the documented API - not a 404.
            return JSONResponse(status_code=400, content={
                "status": "error", "model": model_id, "message": str(exc)})
        if not bool((body or {}).get("keep", True)):
            pool.set_keep(path, False)
            return {"status": "released", "model": model_id}
        pool.set_keep(path, True)
        warm = bool((body or {}).get("warm", True))
        if warm:
            _spawn_keep_warm(model_id)
        return {"status": "kept", "model": model_id, "warming": warm}

    _remove_routes(app, "/v1/keep")
    app.add_api_route("/v1/keep", keep_endpoint, methods=["POST"],
                      include_in_schema=False)


# Helpful error bodies for the resolver exceptions
def install_resolver_error_handlers() -> None:
    """Map the friendly-id resolver errors to clean HTTP bodies: unknown id -> 404
    (listing available ids), configured id whose file is gone -> 404 (naming the
    sync-models fix), unknown profile / ambiguous default -> 400. Bodies are
    dialect-shaped per route (``_error_content``): OpenAI-style envelopes
    everywhere, Anthropic's ``{"type": "error", ...}`` on ``/v1/messages``.

    Also registers an ``HTTPException`` handler so an exception carrying the
    same ``{"error": {...}}`` detail (the residency resolver path raises these
    from inside mlx-vlm's endpoint wrappers) serves that body directly instead
    of FastAPI's ``{"detail": ...}`` wrapper, and a plain-string detail is
    wrapped into the standard envelope."""
    from fastapi.responses import JSONResponse
    from starlette.exceptions import HTTPException as StarletteHTTPException

    from ._common import _error_content

    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app

    def _resolver_response(request, status, err_type, exc, **extra):
        return JSONResponse(status_code=status, content=_error_content(
            request.url.path, status, err_type, str(exc), **extra))

    @app.exception_handler(serving.ModelNotFound)
    async def _model_not_found(request, exc):
        return _resolver_response(request, 404, "model_not_found", exc,
                                  available_models=exc.available)

    @app.exception_handler(serving.WrongModelKind)
    async def _wrong_model_kind(request, exc):
        return _resolver_response(request, 400, "wrong_model_kind", exc,
                                  available_models=exc.available)

    from gmlx.load.decision import DecisionModelOnly

    @app.exception_handler(DecisionModelOnly)
    async def _decision_model_only(request, exc):
        return _resolver_response(request, 400, "decision_model_only", exc)

    @app.exception_handler(serving.ModelFileMissing)
    async def _model_file_missing(request, exc):
        return _resolver_response(request, 404, "model_file_missing", exc)

    @app.exception_handler(serving.UnknownProfile)
    async def _unknown_profile(request, exc):
        return _resolver_response(request, 400, "unknown_profile", exc,
                                  available_profiles=exc.available)

    @app.exception_handler(serving.NoModelSpecified)
    async def _no_model(request, exc):
        return _resolver_response(request, 400, "no_model_specified", exc,
                                  available_models=exc.available)

    @app.exception_handler(HFAccessDisabled)
    async def _hf_disabled(request, exc):
        return _resolver_response(request, 403, "hf_access_disabled", exc)

    @app.exception_handler(StarletteHTTPException)
    async def _http_exception(request, exc):
        # mlx-vlm's chat routes turn every exception into a 500, also the
        # TemplateError of a template that rejects the conversation, such as
        # an audio part for a model that takes no audio. That rejection is
        # a client error, as in _template_error below.
        import jinja2

        if exc.status_code == 500 and type(exc.__context__) is jinja2.exceptions.TemplateError:
            return _resolver_response(
                request, 400, "invalid_request_error",
                f"chat template rejected the conversation: {exc.__context__}")
        detail = exc.detail
        headers = getattr(exc, "headers", None)
        if isinstance(detail, dict) and isinstance(detail.get("error"), dict):
            err = dict(detail["error"])
            err_type = err.pop("type", "invalid_request_error")
            message = err.pop("message", "")
            content = _error_content(request.url.path, exc.status_code,
                                     err_type, message, **err)
            return JSONResponse(status_code=exc.status_code, content=content,
                                headers=headers)
        if isinstance(detail, str):
            err_type = "server_error" if exc.status_code >= 500 \
                else "invalid_request_error"
            content = _error_content(request.url.path, exc.status_code,
                                     err_type, detail)
            return JSONResponse(status_code=exc.status_code, content=content,
                                headers=headers)
        return JSONResponse(status_code=exc.status_code,
                            content={"detail": detail}, headers=headers)

    # A chat template that rejects the conversation (raise_exception in the
    # template: unexpected role, misplaced system message, malformed tool
    # call) is a client error: 400 with the template's own message instead
    # of a 500 traceback. Scoped to the exact TemplateError class
    # transformers' raise_exception raises; subclasses (syntax errors,
    # undefined variables) are template bugs and stay 500, with a clean
    # body instead of a stack.
    import jinja2

    @app.exception_handler(jinja2.exceptions.TemplateError)
    async def _template_error(request, exc):
        if type(exc) is jinja2.exceptions.TemplateError:
            return _resolver_response(
                request, 400, "invalid_request_error",
                f"chat template rejected the conversation: {exc}")
        return _resolver_response(
            request, 500, "server_error",
            f"chat template failed to render: {exc}")
