"""Fenced in-place reload of LoRA adapters and control vectors on a resident
chat model (``POST /v1/adapters/reload``).

All disk I/O, GGUF parsing, target-set validation, install-time transforms,
and ``mx.eval`` run off-fence before any request traffic is paused. Only
changed files trigger a fenced drain and in-place swap.
"""

from __future__ import annotations

import hashlib
import logging
import os
from typing import Any

import mlx.core as mx

import gmlx.serve.bridge_vlm as serving
from gmlx.load.adapter import (
    AdapterIdentity,
    adapter_resident_bytes,
    load_lora_adapter,
    prepare_gguf_adapter_slot,
)
from gmlx.load.cvec import load_control_vector
from gmlx.load.cvec_runtime import cvec_state, install_control_vectors
from gmlx.load.modules import (
    apply_prepared_lora_slot,
    invalidate_recorded_graphs,
)

from .lora_request import (
    AdapterIdentityMissing,
    AdapterRequestError,
    _Index,
    _match,
    _model_dirs,
)
from .residency_types import ClusterSplitReloadError, ModelBusyError

_log = logging.getLogger(__name__)
_STALE_RETRY_LIMIT = 2


def _file_sha256(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _spec_slot_maps(spec) -> tuple[tuple, tuple, tuple, tuple, tuple, tuple]:
    """Return ``(adapter_items, a_union, a_slots, cvec_items, cv_union, cv_slots)``
    for ``spec``, falling back to ``effective_*`` when registry slots are unset."""
    adapter_items = tuple(getattr(spec, "adapter_list", ()) or ())
    a_union = tuple(getattr(spec, "adapters", ()) or ())
    a_slots = tuple(getattr(spec, "adapter_slots", ()) or ())
    if adapter_items and (not a_union or len(a_slots) != len(adapter_items)):
        effective = getattr(spec, "effective_adapters", None)
        if callable(effective):
            a_union = tuple(effective())
        a_slots = tuple(a_union.index(ref.path) for ref in adapter_items)

    cvec_items = tuple(getattr(spec, "cvec_list", ()) or ())
    cv_union = tuple(getattr(spec, "control_vectors", ()) or ())
    cv_slots = tuple(getattr(spec, "cvec_slots", ()) or ())
    if cvec_items and (not cv_union or len(cv_slots) != len(cvec_items)):
        effective_cv = getattr(spec, "effective_control_vectors", None)
        if callable(effective_cv):
            cv_union = tuple(effective_cv())
        cv_slots = tuple(
            cv_union.index((ref.path, getattr(ref, "layer_range", None)))
            for ref in cvec_items
        )
    return adapter_items, a_union, a_slots, cvec_items, cv_union, cv_slots


def _select_targets(
    spec,
    model_id: str,
    adapter_id: str | None,
    cvec_id: str | None,
) -> tuple[list[tuple[int, Any]], list[tuple[int, Any]], int, int]:
    """Resolve requested adapter and control-vector targets on ``spec``.

    Returns ``(selected_adapters, selected_cvecs, n_lora, n_cvec)`` where
    ``selected_adapters`` holds ``(union_slot, AdapterRef)`` and
    ``selected_cvecs`` holds ``(cvec_idx, ControlVectorRef)``.
    """
    (
        adapter_items,
        a_union,
        a_slots,
        cvec_items,
        cv_union,
        cv_slots,
    ) = _spec_slot_maps(spec)
    n_lora = len(a_union)
    n_cvec = len(cv_union)
    dirs = _model_dirs()

    sel_adapters: list[tuple[int, Any]] = []
    sel_cvecs: list[tuple[int, Any]] = []
    seen_a: set[int] = set()
    seen_c: set[int] = set()

    if adapter_id is not None:
        if not adapter_items:
            raise AdapterRequestError(
                f"model {model_id!r} loads no adapters; adapter_id applies "
                "only to a model entry with adapters")
        idx = _match(
            adapter_id.strip(), _Index(adapter_items), model_id, dirs,
            kind="adapter")
        slot = int(a_slots[idx])
        if slot not in seen_a:
            seen_a.add(slot)
            sel_adapters.append((slot, adapter_items[idx]))

    if cvec_id is not None:
        if not cvec_items:
            raise AdapterRequestError(
                f"model {model_id!r} loads no control vectors; cvec_id "
                "applies only to a model entry with control_vectors")
        idx = _match(
            cvec_id.strip(), _Index(cvec_items), model_id, dirs,
            kind="control vector")
        cvec_idx = int(cv_slots[idx])
        if cvec_idx not in seen_c:
            seen_c.add(cvec_idx)
            sel_cvecs.append((cvec_idx, cvec_items[idx]))

    if adapter_id is None and cvec_id is None:
        for i, ref in enumerate(adapter_items):
            slot = int(a_slots[i])
            if slot not in seen_a:
                seen_a.add(slot)
                sel_adapters.append((slot, ref))
        for i, ref in enumerate(cvec_items):
            cvec_idx = int(cv_slots[i])
            if cvec_idx not in seen_c:
                seen_c.add(cvec_idx)
                sel_cvecs.append((cvec_idx, ref))

    return sel_adapters, sel_cvecs, n_lora, n_cvec


def _entry_model_and_config(entry):
    rg = getattr(entry, "response_generator", None)
    mc = getattr(entry, "model_cache", None) or {}
    model = getattr(rg, "model", None) or mc.get("model")
    config = mc.get("config") or getattr(model, "config", None)
    return model, config


def _clear_mlx_cache() -> None:
    try:
        mx.synchronize()
    except Exception:  # noqa: S110 - best-effort sync on dummy/CPU setups
        pass
    try:
        (getattr(mx, "clear_cache", None) or mx.metal.clear_cache)()
    except Exception:  # noqa: S110 - cache release is advisory
        pass


def reload_model_adapters(
    pool,
    model_id: str,
    *,
    adapter_id: str | None = None,
    cvec_id: str | None = None,
    wait: bool = True,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Reload changed LoRA adapters and/or control vectors on a resident model.

    Runs synchronously and must be called off the event loop.
    """
    path, spec = serving.resolve_request_model(model_id)
    sel_adapters, sel_cvecs, n_lora, n_cvec = _select_targets(
        spec, model_id, adapter_id, cvec_id)

    base_arch = None
    if isinstance(path, str) and path.endswith(".gguf") and os.path.isfile(path):
        from gmlx.load.discovery import header_meta

        base_arch = (header_meta(path) or {}).get("arch")

    for _attempt in range(_STALE_RETRY_LIMIT + 1):
        entry = pool.resident_chat_entry(path, spec.load_signature())
        if entry is None:
            return {
                "status": "not_resident",
                "model": model_id,
                "reloaded": [],
                "unchanged": [],
            }
        if entry.split is not None:
            raise ClusterSplitReloadError(
                "in-place adapter reload is not supported on cluster-split "
                "models; use POST /unload")

        model, config = _entry_model_and_config(entry)
        if model is None:
            return {
                "status": "not_resident",
                "model": model_id,
                "reloaded": [],
                "unchanged": [],
            }

        if not sel_adapters and not sel_cvecs:
            return {
                "status": "ok",
                "model": model_id,
                "reloaded": [],
                "unchanged": [],
            }

        identities = tuple(getattr(model, "gmlx_adapter_identities", None) or ())
        if len(identities) < n_lora + n_cvec:
            raise AdapterIdentityMissing(
                f"model {model_id!r} has {len(identities)} loaded adapter "
                f"identities, expected {n_lora + n_cvec}")

        unchanged: list[dict[str, Any]] = []
        prepared_loras: list[tuple[int, str, AdapterIdentity, Any]] = []
        prepared_cvecs: list[tuple[int, int, str, Any]] = []

        # Off-fence load, transform, validation, and mx.eval.
        for slot, ref in sel_adapters:
            old_ident = identities[slot]
            display_id = os.path.basename(ref.path)
            disk_sha = _file_sha256(ref.path)
            if disk_sha == old_ident.sha256:
                unchanged.append({
                    "kind": "adapter",
                    "id": display_id,
                    "slot": slot,
                    "sha256": old_ident.sha256,
                })
                continue
            plan = load_lora_adapter(ref.path, base_arch=base_arch)
            if plan.sha256 == old_ident.sha256:
                unchanged.append({
                    "kind": "adapter",
                    "id": display_id,
                    "slot": slot,
                    "sha256": old_ident.sha256,
                })
                continue
            prepared = prepare_gguf_adapter_slot(model, config, plan, slot=slot)
            new_ident = AdapterIdentity(ref.path, plan.sha256, plan.nbytes)
            prepared_loras.append((slot, display_id, new_ident, prepared))

        if sel_cvecs:
            state = cvec_state(model)
            for cvec_idx, ref in sel_cvecs:
                row_slot = n_lora + cvec_idx
                old_ident = identities[row_slot]
                display_id = os.path.basename(ref.path)
                disk_sha = _file_sha256(ref.path)
                if disk_sha == old_ident.sha256:
                    unchanged.append({
                        "kind": "cvec",
                        "id": display_id,
                        "slot": row_slot,
                        "sha256": old_ident.sha256,
                    })
                    continue
                if state is None or cvec_idx >= len(state.sources):
                    raise RuntimeError(
                        f"model {model_id!r} has no installed control vector "
                        f"at slot {row_slot}")
                orig_cv, _orig_strength = state.sources[cvec_idx]
                new_cv = load_control_vector(
                    ref.path,
                    base_arch=state.base_arch,
                    n_layer=state.n_layer,
                    n_embd=state.n_embd,
                    layer_range=orig_cv.layer_range,
                )
                if new_cv.sha256 == old_ident.sha256:
                    unchanged.append({
                        "kind": "cvec",
                        "id": display_id,
                        "slot": row_slot,
                        "sha256": old_ident.sha256,
                    })
                    continue
                prepared_cvecs.append((cvec_idx, row_slot, display_id, new_cv))

        if not prepared_loras and not prepared_cvecs:
            return {
                "status": "ok",
                "model": model_id,
                "reloaded": [],
                "unchanged": unchanged,
            }

        def _swap(live_entry):
            live_model, live_config = _entry_model_and_config(live_entry)
            live_ids = list(
                getattr(live_model, "gmlx_adapter_identities", None) or ())
            reloaded: list[dict[str, Any]] = []
            swap_unchanged: list[dict[str, Any]] = []
            footprint_delta = 0
            changed_any = False

            for slot, display_id, new_ident, prepared in prepared_loras:
                cur = live_ids[slot]
                if cur.sha256 == new_ident.sha256:
                    swap_unchanged.append({
                        "kind": "adapter",
                        "id": display_id,
                        "slot": slot,
                        "sha256": cur.sha256,
                    })
                    continue
                apply_prepared_lora_slot(prepared, invalidate=False)
                live_ids[slot] = new_ident
                old_bytes = int(getattr(cur, "nbytes", 0) or 0)
                footprint_delta += (
                    adapter_resident_bytes(new_ident.nbytes)
                    - adapter_resident_bytes(old_bytes)
                )
                reloaded.append({
                    "kind": "adapter",
                    "id": display_id,
                    "slot": slot,
                    "old_sha256": cur.sha256,
                    "new_sha256": new_ident.sha256,
                })
                changed_any = True

            if prepared_cvecs:
                live_state = cvec_state(live_model)
                if live_state is None:
                    raise RuntimeError(
                        f"model {model_id!r} has no installed control-vector state")
                new_sources = list(live_state.sources)
                cvec_to_apply: list[tuple[int, int, str, str, Any]] = []
                for cvec_idx, row_slot, display_id, new_cv in prepared_cvecs:
                    cur = live_ids[row_slot]
                    if cur.sha256 == new_cv.sha256:
                        swap_unchanged.append({
                            "kind": "cvec",
                            "id": display_id,
                            "slot": row_slot,
                            "sha256": cur.sha256,
                        })
                        continue
                    _old_cv, orig_strength = new_sources[cvec_idx]
                    new_sources[cvec_idx] = (new_cv, orig_strength)
                    cvec_to_apply.append(
                        (cvec_idx, row_slot, display_id, cur.sha256, new_cv))
                if cvec_to_apply:
                    new_state = install_control_vectors(
                        live_state._model or live_model,
                        new_sources,
                        base_arch=live_state.base_arch,
                        config=live_config,
                        mode="rows",
                        slot_offset=n_lora,
                        apply_modes=live_state.apply_modes or None,
                    )
                    for cvec_idx, row_slot, display_id, old_sha, new_cv in cvec_to_apply:
                        live_ids[row_slot] = new_state.identities[cvec_idx]
                        reloaded.append({
                            "kind": "cvec",
                            "id": display_id,
                            "slot": row_slot,
                            "old_sha256": old_sha,
                            "new_sha256": new_cv.sha256,
                        })
                    changed_any = True

            if changed_any:
                invalidate_recorded_graphs()
                serving._stamp_adapter_identities(live_model, tuple(live_ids))
                cache_model = (getattr(live_entry, "model_cache", None) or {}).get("model")
                if cache_model is not None and cache_model is not live_model:
                    serving._stamp_adapter_identities(cache_model, tuple(live_ids))
                _clear_mlx_cache()

            return (reloaded, swap_unchanged), footprint_delta

        status, out = pool.fenced_reload(
            entry.cache_key, _swap, wait=wait, timeout_s=timeout_s,
            expected_entry=entry)
        if status == "stale_entry":
            continue
        if status == "not_resident":
            return {
                "status": "not_resident",
                "model": model_id,
                "reloaded": [],
                "unchanged": [],
            }
        reloaded, swap_unchanged = out
        for item in reloaded:
            _log.info(
                "[adapter-reload] model=%s %s=%s slot=%d %s -> %s",
                model_id, item["kind"], item["id"], item["slot"],
                item["old_sha256"][:12], item["new_sha256"][:12],
            )
        return {
            "status": "ok",
            "model": model_id,
            "reloaded": reloaded,
            "unchanged": unchanged + swap_unchanged,
        }

    raise ModelBusyError(path, 1)
