"""Per-request adapter strengths on text routes.

A text model entry loads a list of adapters, each with a default strength.
A request sets the strength of any of them for itself alone, with the gmlx
``adapters`` field (by path or file name) or the llama-server ``lora``
field (by config index). The result is a :class:`RowLora`: one scale per
slot of the resident entry's adapter union. The gen-args seam parses it on
the request thread; the engine salts it at insert from the identities of
the adapters its own copy loaded, and the row carries it in its
``RowSettings``.
"""
from __future__ import annotations

import math
import os
from typing import Any, NamedTuple

import numpy as np

_STRENGTH_BOUND = 100.0


class RowLora(NamedTuple):
    scales: tuple            # one per union slot, slot order
    row: np.ndarray          # the same scales as float32, built once
    salt: int | None         # 0 when every slot is 0; None until salted
    model: str = ""          # the model id, for messages
    modes: tuple | None = None       # optional per-slot int8 cvec apply modes (-1=default)
    modes_row: np.ndarray | None = None


class AdapterRequestError(ValueError):
    """A request's adapter fields are malformed or name no adapter of its
    model. A client error."""


class AdapterIdentityMissing(RuntimeError):
    """An adapted row runs on a copy with no loaded adapter identities. A
    server defect."""


def _present(request, name: str):
    if isinstance(request, dict):
        return request.get(name)
    return getattr(request, name, None)


def _strength(value, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(float(value)) \
            or not -_STRENGTH_BOUND <= float(value) <= _STRENGTH_BOUND:
        raise AdapterRequestError(
            f"{where} must be a finite number from -100 to 100")
    return float(value)


def _model_dirs() -> list:
    import gmlx.serve.bridge_vlm as serving

    cfg = serving.server_config()
    return list(getattr(cfg, "model_dirs", None) or ())


def _refuse_outside_roots(aid: str, *, kind: str = "adapter") -> None:
    if os.path.isabs(aid) or aid.startswith("~") or ".." in aid.split("/") \
            or "\\" in aid:
        raise AdapterRequestError(
            f"{kind} {aid!r}: an id is a configured {kind} or a path inside "
            "a model folder, never an absolute path")


class _Index:
    """The ways a request names an entry's adapters, built once per
    request: the written relative path, the file name and its stem."""

    def __init__(self, items):
        self.items = items
        self.written: dict = {}
        self.names: dict = {}
        for i, ref in enumerate(items):
            if not os.path.isabs(ref.written):
                self.written.setdefault(os.path.normpath(ref.written), i)
            base = os.path.basename(ref.path)
            for name in {base, os.path.splitext(base)[0]}:
                self.names.setdefault(name, []).append(i)


def _match(aid: str, index: _Index, model_id: str, model_dirs, *,
           kind: str = "adapter") -> int:
    """The config index ``aid`` names among the entry's items."""
    _refuse_outside_roots(aid, kind=kind)
    at = index.written.get(os.path.normpath(aid))
    if at is not None:
        return at
    hits = index.names.get(aid, [])
    if len(hits) > 1:
        hint = (
            "name it by its path in the config, or use lora with its index"
            if kind == "adapter"
            else "name it by its path in the config"
        )
        raise AdapterRequestError(
            f"{kind} {aid!r} matches {kind}s {hits[0]} and {hits[1]} of model "
            f"{model_id!r}; {hint}")
    if hits:
        return hits[0]
    real = {os.path.realpath(ref.path): i for i, ref in enumerate(index.items)}
    for root in model_dirs or ():
        root = os.path.realpath(os.path.expanduser(os.path.expandvars(root)))
        cand = os.path.realpath(os.path.join(root, aid))
        if cand.startswith(root + os.sep) and cand in real:
            return real[cand]
    article = "an" if kind[:1].lower() in "aeiou" else "a"
    raise AdapterRequestError(
        f"{kind} {aid!r} is not {article} {kind} of model {model_id!r}; a request "
        f"sets the strength of the {kind}s its model entry loads (see "
        "/v1/models)")


def _from_adapters(value, items, model_id: str, model_dirs) -> dict:
    if not isinstance(value, list):
        raise AdapterRequestError("adapters must be a list of {id, strength}")
    out: dict = {}
    index = _Index(items)
    for n, item in enumerate(value):
        if isinstance(item, str):
            item = {"id": item}
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) \
                or not item["id"].strip():
            raise AdapterRequestError(
                "each adapter is {id, strength}, with id a string")
        unknown = set(item) - {"id", "strength"}
        if unknown:
            raise AdapterRequestError(
                f"adapter fields {sorted(unknown)} are unknown; an adapter is "
                "{id, strength}")
        st = item.get("strength")
        st = 1.0 if st is None else _strength(st, f"adapters[{n}].strength")
        aid = item["id"].strip()
        i = _match(aid, index, model_id, model_dirs)
        if i in out:
            raise AdapterRequestError(f"adapter {aid!r} is listed twice")
        out[i] = st
    return out


def _from_lora(value, items, model_id: str) -> dict:
    if not isinstance(value, list):
        raise AdapterRequestError("lora must be a list of {id, scale}")
    out: dict = {}
    count = len(items)
    for n, item in enumerate(value):
        if not isinstance(item, dict):
            raise AdapterRequestError("lora must be a list of {id, scale}")
        lid = item.get("id")
        if isinstance(lid, bool) or not isinstance(lid, int):
            raise AdapterRequestError(f"lora[{n}].id must be an integer")
        if not 0 <= lid < count:
            raise AdapterRequestError(
                f"lora id {lid} is out of range; model {model_id!r} has "
                f"{count} adapters (ids 0 to {count - 1})")
        if lid in out:
            raise AdapterRequestError(f"lora id {lid} is listed twice")
        out[lid] = _strength(item.get("scale"), f"lora[{n}].scale")
    return out


def _from_cvecs(value, items, model_id: str, model_dirs) -> dict:
    from gmlx.load.cvec import CVEC_APPLY_MODES

    if not isinstance(value, list):
        raise AdapterRequestError(
            "control_vectors must be a list of {id, strength, mode}")
    out: dict = {}
    index = _Index(items)
    for n, item in enumerate(value):
        if isinstance(item, str):
            item = {"id": item}
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) \
                or not item["id"].strip():
            raise AdapterRequestError(
                "each control_vector is {id, strength, mode}, with id a string")
        unknown = set(item) - {"id", "strength", "mode"}
        if unknown:
            raise AdapterRequestError(
                f"control_vector fields {sorted(unknown)} are unknown; a "
                "control_vector is {id, strength, mode}")
        st = item.get("strength")
        st = 1.0 if st is None else _strength(
            st, f"control_vectors[{n}].strength")
        mode_raw = item.get("mode")
        if mode_raw is not None:
            if not isinstance(mode_raw, str) or mode_raw not in CVEC_APPLY_MODES:
                raise AdapterRequestError(
                    f"control_vectors[{n}].mode must be one of "
                    f"{', '.join(CVEC_APPLY_MODES)}, got {mode_raw!r}")
        cid = item["id"].strip()
        i = _match(cid, index, model_id, model_dirs, kind="control vector")
        if i in out:
            raise AdapterRequestError(
                f"control vector {cid!r} is listed twice")
        out[i] = (st, mode_raw)
    return out


def request_lora(spec, request, *, model_dirs=None) -> RowLora:
    """The request's scales over its entry's adapter and control-vector
    unions. Parse and match only; raises :class:`AdapterRequestError` for a
    client error. The salt is 0 for a row with every slot at 0 and None
    otherwise, until :func:`salted` sets it on the engine. A spec whose union
    lacks one of its own items raises :class:`AdapterIdentityMissing`."""
    from gmlx.serve.patches._common import refuse_both_spellings

    adapters = _present(request, "adapters")
    lora = _present(request, "lora")
    cvecs = _present(request, "control_vectors")
    refuse_both_spellings({k for k, v in (("adapters", adapters), ("lora", lora))
                           if v is not None}, "adapters", "lora")
    model_id = getattr(spec, "id", "") if spec is not None else ""
    items = tuple(getattr(spec, "adapter_list", ()) or ()) if spec is not None else ()
    union = tuple(getattr(spec, "adapters", ()) or ()) if spec is not None else ()
    slots = tuple(getattr(spec, "adapter_slots", ()) or ()) if spec is not None else ()
    cvec_items = tuple(getattr(spec, "cvec_list", ()) or ()) if spec is not None else ()
    cvec_union = tuple(getattr(spec, "control_vectors", ()) or ()) if spec is not None else ()
    cvec_slots = tuple(getattr(spec, "cvec_slots", ()) or ()) if spec is not None else ()

    if not items and ((adapters is not None and adapters != [])
                      or (lora is not None and lora != [])):
        if not isinstance(adapters if adapters is not None else lora, list):
            raise AdapterRequestError(
                "adapters must be a list of {id, strength}" if adapters is not None
                else "lora must be a list of {id, scale}")
        raise AdapterRequestError(
            f"model {model_id!r} loads no adapters; adapters and lora apply "
            "only to a model entry with adapters")
    if not cvec_items and cvecs is not None and cvecs != []:
        if not isinstance(cvecs, list):
            raise AdapterRequestError(
                "control_vectors must be a list of {id, strength, mode}")
        raise AdapterRequestError(
            f"model {model_id!r} loads no control vectors; control_vectors "
            "applies only to a model entry with control_vectors")

    if not items and not cvec_items:
        total = len(union) + len(cvec_union)
        scales = (0.0,) * total
        return RowLora(scales, np.zeros((total,), np.float32), 0, model_id)

    if items and len(slots) != len(items):
        effective = getattr(spec, "effective_adapters", None)
        if callable(effective):
            union = tuple(effective())
        for ref in items:
            if ref.path not in union:
                raise AdapterIdentityMissing(
                    f"model {model_id!r}: adapter {ref.path!r} is not in its "
                    "adapter union; this is a gmlx defect")
        slots = tuple(union.index(ref.path) for ref in items)

    if cvec_items and len(cvec_slots) != len(cvec_items):
        effective_cv = getattr(spec, "effective_control_vectors", None)
        if callable(effective_cv):
            cvec_union = tuple(effective_cv())
        for ref in cvec_items:
            key = (ref.path, getattr(ref, "layer_range", None))
            if key not in cvec_union:
                raise AdapterIdentityMissing(
                    f"model {model_id!r}: control vector {ref.path!r} is not "
                    "in its control-vector union; this is a gmlx defect")
        cvec_slots = tuple(
            cvec_union.index((ref.path, getattr(ref, "layer_range", None)))
            for ref in cvec_items
        )

    vals = [0.0] * (len(union) + len(cvec_union))
    mode_vals = [-1] * (len(union) + len(cvec_union))
    any_mode_override = False
    if items:
        by_index = {i: ref.strength for i, ref in enumerate(items)}
        if adapters is not None:
            dirs = _model_dirs() if model_dirs is None else model_dirs
            by_index.update(_from_adapters(adapters, items, model_id, dirs))
        elif lora is not None:
            got = _from_lora(lora, items, model_id)
            if got:
                by_index = {i: got.get(i, 0.0) for i in range(len(items))}
        for i, st in by_index.items():
            vals[slots[i]] = float(st)
    if cvec_items:
        from gmlx.load.cvec import CVEC_MODE_TO_CODE

        cv_by_index = {
            i: (ref.strength, getattr(ref, "apply_mode", "add") or "add")
            for i, ref in enumerate(cvec_items)
        }
        if cvecs is not None:
            dirs = _model_dirs() if model_dirs is None else model_dirs
            overrides = _from_cvecs(cvecs, cvec_items, model_id, dirs)
            for i, (st, mode_ov) in overrides.items():
                default_mode = cv_by_index[i][1]
                if mode_ov is not None:
                    any_mode_override = True
                cv_by_index[i] = (st, mode_ov if mode_ov is not None else default_mode)
        effective_modes = getattr(spec, "effective_control_vector_modes", None)
        slot_default_modes = (
            tuple(effective_modes())
            if callable(effective_modes)
            else ("add",) * len(cvec_union)
        )
        offset = len(union)
        for i, (st, amode) in cv_by_index.items():
            c_slot = cvec_slots[i]
            slot_idx = offset + c_slot
            vals[slot_idx] = float(st)
            code = CVEC_MODE_TO_CODE.get(amode, 0)
            mode_vals[slot_idx] = code
            slot_def = (
                slot_default_modes[c_slot]
                if c_slot < len(slot_default_modes)
                else "add"
            )
            if code != 0 or amode != slot_def:
                any_mode_override = True

    scales = tuple(vals)
    row = np.asarray(scales, np.float32).reshape(-1)
    if any_mode_override:
        modes_tup: tuple | None = tuple(mode_vals)
        modes_arr: np.ndarray | None = np.asarray(mode_vals, np.int8).reshape(-1)
    else:
        modes_tup = None
        modes_arr = None
    return RowLora(
        scales, row, 0 if not row.any() else None, model_id, modes_tup, modes_arr
    )


def salted(lora: RowLora, identities) -> RowLora:
    """``lora`` with its salt set from the loaded adapter identities of the
    copy that runs the row. Raises :class:`AdapterIdentityMissing` for an
    adapted row on a copy with no identities, or with identities of
    another union; the salt never falls back to 0 for an adapted row."""
    if lora.salt is not None:
        return lora
    from gmlx import lora_rows

    if identities is None or len(identities) != len(lora.scales):
        raise AdapterIdentityMissing(
            f"model {lora.model!r} has no loaded adapter identities; this is a "
            "gmlx defect")
    return lora._replace(
        salt=lora_rows.row_salt(identities, lora.scales, modes=lora.modes)
    )


_GEN_ARGS_FLAG = "_kq_gguf_lora_gen_args"


def install_lora_gen_args() -> None:
    """Request thread: set ``args._kq_lora`` from the resolved spec and the
    request's ``adapters`` or ``lora`` field. A malformed field is a 400."""
    from fastapi import HTTPException

    from gmlx.serve.patches._common import _install_gen_args_transform
    import gmlx.serve.bridge_vlm as serving

    def _stamp(args, request, _processor):
        try:
            args._kq_lora = request_lora(serving.get_active_spec(), request)
        except AdapterRequestError as e:
            raise HTTPException(400, detail=str(e)) from None
        return args

    _install_gen_args_transform(_GEN_ARGS_FLAG, _stamp)


def request_fields_error(spec, request: Any) -> str | None:
    """The message of a request's malformed adapter fields, or None. For
    callers that check before the seam runs."""
    from fastapi import HTTPException

    try:
        request_lora(spec, request)
    except AdapterRequestError as e:
        return str(e)
    except HTTPException as e:
        return str(e.detail)
    return None
