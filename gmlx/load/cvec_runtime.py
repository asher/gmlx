"""Runtime residual-stream steering for GGUF control vectors.

Installs lightweight class-level ``__call__`` wrappers on a model's trunk
decoder layers (in the pattern of ``gmlx/tune/capture.py`` and
``gmlx/tune/checkpoint.py``) with zero edits to ``gmlx/_vendor/``.

Three modes match ``gmlx/lora_rows.py`` and RL training:

- ``static`` (``run``, ``chat``): multiple vectors are combined linearly
  into one float32 vector per steered block index ``k``
  (``1 <= k <= n_layer - 1``). Strengths can be updated live (e.g. ``/cvec``
  in ``chat``) without reloading the model.
- ``rows`` (``serve``, ``kld``, ``capture``): per-layer ``(S_cvec, n_embd)``
  float32 matrices read per-row scales from ``lora_rows`` slots so one
  resident model serves bare and differently-steered requests in the same
  batch. Unsteered batches short-circuit cleanly with no extra array
  allocation.
- ``train`` (``rl --adapter-type cvec``): reads trainable ``layer.cvec.v``
  parameters attached to steered blocks so ``nn.value_and_grad`` and
  ``mx.checkpoint`` differentiate directly into each layer vector.

Every steered forward verifies that every steered layer ran at least once
and that all steered layers ran the same number of times (accommodating
gradient checkpointing and per-row batch splits while catching silent
fast-path bypasses such as recorded Metal graphs).
"""
from __future__ import annotations

import contextlib
import functools
import threading
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import mlx.core as mx

from gmlx import lora_rows
from gmlx.loaded_modules import loaded
from gmlx.models.vlm_text_only import trunk_owner
from gmlx.tune.capture import capture_layers
from gmlx.upstream.patching import link, wrapped_with

from .cvec import (
    CVEC_MODE_TO_CODE,
    ControlVector,
    cvec_arch_refusal,
    load_control_vector,
    validate_cvec_apply_mode,
)

_LAYER_FLAG = "_gmlx_cvec_layer"
_TRUNK_FLAG = "_gmlx_cvec_trunk"
_IDX = "_gmlx_cvec_idx"
_STATE = "_gmlx_cvec_state"


class CvecIdentity(NamedTuple):
    """Per-slot identity folded into ``lora_rows.row_salt`` for APC isolation."""

    path: str
    sha256: str
    active_layers: tuple[int, ...]
    apply_mode: str = "add"


class _Tracker(threading.local):
    def __init__(self):
        self.depth: int = 0
        self.state: Any = None
        self.steered: bool = False
        self.counts: dict[int, int] = {}
        self.active_layers: set[int] = set()


_tracker = _Tracker()


@dataclass
class CvecState:
    """Installed control-vector steering state bound to a model and its trunk."""

    mode: str                                       # "static" | "rows" | "train"
    base_arch: str
    n_layer: int
    n_embd: int
    steered_indices: tuple[int, ...]
    layers: dict[int, mx.array] = field(default_factory=dict)     # static add: k -> [D] f32
    proj_ops: dict[int, list[tuple[str, float, mx.array]]] = field(default_factory=dict)
    stacked: dict[int, mx.array] = field(default_factory=dict)    # rows: k -> [S, D] f32
    unit_stacked: dict[int, mx.array] = field(default_factory=dict)  # rows: k -> [S, D] unit f32
    slots: tuple[int, ...] = ()                                   # lora_rows slot indices
    sources: list[tuple[ControlVector, float]] = field(default_factory=list)
    apply_modes: tuple[str, ...] = ()
    default_mode_codes: mx.array | None = None
    identities: tuple[CvecIdentity, ...] = ()
    enabled: bool = True
    _saved_gemma_next: list[tuple[Any, Any]] = field(default_factory=list)
    _wrapped_layers: list[Any] = field(default_factory=list)
    _model: Any = None
    _trunk: Any = None

    def is_steered_now(self) -> bool:
        """True when the current forward on this thread has active steering."""
        if not self.enabled or not self.steered_indices:
            return False
        if self.mode == "static":
            return bool(self.layers or self.proj_ops)
        if self.mode == "train":
            return True
        if lora_rows.mode() != "rows":
            return False
        return not lora_rows.all_off(self.slots)

    def _rebuild_static(self) -> None:
        modes = self.apply_modes or ("add",) * len(self.sources)
        self.layers, self.proj_ops = _combine_static_ops(self.sources, modes)
        _invalidate_muse_records()

    def set_static_strengths(self, strengths: list[float] | tuple[float, ...]) -> None:
        """Update per-source strengths in ``static`` mode without reloading."""
        if self.mode != "static":
            raise RuntimeError("set_static_strengths requires static mode")
        if len(strengths) != len(self.sources):
            raise ValueError(
                f"expected {len(self.sources)} strength(s), got {len(strengths)}"
            )
        self.sources = [(cv, float(s)) for (cv, _), s in zip(self.sources, strengths)]
        self._rebuild_static()

    def set_static_modes(self, modes: list[str] | tuple[str, ...]) -> None:
        """Update per-source application modes (add/project/clamp) in static
        mode without reloading."""
        if self.mode != "static":
            raise RuntimeError("set_static_modes requires static mode")
        if len(modes) != len(self.sources):
            raise ValueError(
                f"expected {len(self.sources)} mode(s), got {len(modes)}"
            )
        validated = tuple(validate_cvec_apply_mode(m) for m in modes)
        self.apply_modes = validated
        self.identities = tuple(
            CvecIdentity(cv.path, cv.sha256, cv.active_layers, m)
            for (cv, _), m in zip(self.sources, validated)
        )
        self._rebuild_static()


def _invalidate_muse_records() -> None:
    mod = loaded("gmlx.models.muse_glimmer.records")
    if mod is not None:
        mod.invalidate()


def _unit_f32(vec: mx.array) -> mx.array:
    v = vec.astype(mx.float32)
    norm = mx.sqrt(mx.sum(v * v))
    u = mx.where(norm > 0.0, v / mx.maximum(norm, 1e-12), mx.zeros_like(v))
    u = mx.contiguous(u)
    mx.eval(u)
    return u


def _combine_static_ops(
    sources: list[tuple[ControlVector, float]],
    apply_modes: tuple[str, ...],
) -> tuple[dict[int, mx.array], dict[int, list[tuple[str, float, mx.array]]]]:
    """Build per-layer static ops preserving exact source order.

    Layers with only ``add`` sources collapse into a single summed vector in
    ``layers[k]`` (fast path). Layers that contain any ``project`` or ``clamp``
    source keep an ordered op list in ``proj_ops[k]`` (coalescing only adjacent
    ``add`` ops) so static mode matches ``rows`` mode bit-for-bit when
    non-commuting operations stack.
    """
    raw_ops: dict[int, list[tuple[str, float, mx.array]]] = {}
    for (cv, strength), amode in zip(sources, apply_modes):
        s = float(strength)
        if s == 0.0:
            continue
        for k, vec in cv.layers.items():
            ops = raw_ops.setdefault(k, [])
            if amode == "add":
                term = (vec * s).astype(mx.float32)
                if ops and ops[-1][0] == "add":
                    ops[-1] = ("add", 1.0, ops[-1][2] + term)
                else:
                    ops.append(("add", 1.0, term))
            else:
                ops.append((amode, s, _unit_f32(vec)))

    combined: dict[int, mx.array] = {}
    proj_ops: dict[int, list[tuple[str, float, mx.array]]] = {}
    for k, ops in raw_ops.items():
        if len(ops) == 1 and ops[0][0] == "add":
            v = mx.contiguous(ops[0][2].astype(mx.float32))
            mx.eval(v)
            combined[k] = v
        else:
            final_ops: list[tuple[str, float, mx.array]] = []
            for amode, s, arr in ops:
                v = mx.contiguous(arr.astype(mx.float32))
                mx.eval(v)
                final_ops.append((amode, s, v))
            proj_ops[k] = final_ops
    return combined, proj_ops


def _combine_static_layers(
    sources: list[tuple[ControlVector, float]],
) -> dict[int, mx.array]:
    """Linearly combine additive ``[(ControlVector, strength), ...]`` sources."""
    return _combine_static_ops(sources, ("add",) * len(sources))[0]


def _stack_rows_layers(
    vectors: list[ControlVector],
) -> tuple[dict[int, mx.array], dict[int, mx.array], tuple[int, ...]]:
    """Build per-layer ``(S_cvec, n_embd)`` raw and unit-normalized float32
    matrices across slots."""
    all_k = sorted({k for cv in vectors for k in cv.layers})
    n_embd = vectors[0].n_embd
    stacked: dict[int, mx.array] = {}
    unit_stacked: dict[int, mx.array] = {}
    zero = mx.zeros((n_embd,), dtype=mx.float32)
    for k in all_k:
        rows = [cv.layers.get(k, zero) for cv in vectors]
        mat = mx.contiguous(mx.stack(rows, axis=0).astype(mx.float32))
        norms = mx.sqrt(mx.sum(mat * mat, axis=-1, keepdims=True))
        umat = mx.contiguous(
            mx.where(norms > 0.0, mat / mx.maximum(norms, 1e-12), mx.zeros_like(mat))
        )
        mx.eval(mat, umat)
        stacked[k] = mat
        unit_stacked[k] = umat
    return stacked, unit_stacked, tuple(all_k)


def _model_trunk(model):
    from gmlx.models.vlm_text_only import LanguageModel

    inner = model
    lm = getattr(inner, "language_model", None)
    if isinstance(lm, LanguageModel):
        inner = lm._model
    elif isinstance(inner, LanguageModel):
        inner = inner._model
    owner = trunk_owner(inner, layers=True)
    if owner is not None:
        return owner.model
    return inner


def _model_hidden_and_layers(model, config: Any = None) -> tuple[int, int]:
    """Return ``(n_layer, n_embd)`` for ``model``'s text trunk."""
    cfg = config or {}
    if isinstance(cfg, dict) and isinstance(cfg.get("text_config"), dict):
        cfg = cfg["text_config"]
    n_layer = cfg.get("num_hidden_layers") if isinstance(cfg, dict) else None
    n_embd = cfg.get("hidden_size") if isinstance(cfg, dict) else None
    if n_layer is None or n_embd is None:
        for obj in (
            getattr(model, "language_model", None),
            model,
            _model_trunk(model),
        ):
            if obj is None:
                continue
            args = getattr(obj, "args", None) or getattr(obj, "config", None)
            if args is None:
                continue
            tc = getattr(args, "text_config", None)
            if tc is not None:
                args = tc
            if n_layer is None:
                n_layer = getattr(args, "num_hidden_layers", None)
            if n_embd is None:
                n_embd = getattr(args, "hidden_size", None)
    layers = capture_layers(model, int(n_layer) if n_layer is not None else None)
    if n_layer is None:
        n_layer = len(layers)
    if n_embd is None:
        raise ValueError("cannot determine model hidden_size for control vector")
    return int(n_layer), int(n_embd)


def cvec_state(model) -> CvecState | None:
    """Return the installed ``CvecState`` on ``model`` (or its trunk), or None."""
    state = getattr(model, "__dict__", {}).get(_STATE)
    if state is not None:
        return state
    trunk = _model_trunk(model)
    if trunk is not model:
        return getattr(trunk, "__dict__", {}).get(_STATE)
    return None


def cvec_active_for_model(model) -> bool:
    """True when ``model`` has an installed control vector active on the
    current thread's forward (used by fast-path guards such as Muse Glimmer
    to keep unsteered batches on their fast path)."""
    state = cvec_state(model)
    return state is not None and state.is_steered_now()


def has_static_cvec(model) -> bool:
    """True when ``model`` has an active static control vector (e.g. run/chat)."""
    state = cvec_state(model)
    return (
        state is not None
        and state.enabled
        and state.mode == "static"
        and bool(state.layers or state.proj_ops)
    )


def _apply_projection_static(
    h_f32: mx.array, ops: list[tuple[str, float, mx.array]]
) -> mx.array:
    for amode, s, u in ops:
        u3 = u[None, None, :]
        if amode == "add":
            h_f32 = h_f32 + u3
            continue
        dot = mx.sum(h_f32 * u3, axis=-1, keepdims=True)
        if amode == "project":
            h_f32 = h_f32 - (s * dot) * u3
        else:  # "clamp"
            gated = mx.maximum(dot, 0.0) if s >= 0.0 else mx.minimum(dot, 0.0)
            h_f32 = h_f32 - (abs(s) * gated) * u3
    return h_f32


def _apply_rows_general(
    h_f32: mx.array,
    mat: mx.array,
    umat: mx.array,
    scales: mx.array,
    apply_modes: tuple[str, ...],
    row_modes: mx.array | None,
    default_codes: mx.array | None,
) -> mx.array:
    n_slots = mat.shape[0]
    eff = None
    if row_modes is not None:
        defs = (
            default_codes
            if default_codes is not None
            else mx.zeros((1, n_slots), dtype=mx.int8)
        )
        eff = mx.where(row_modes >= 0, row_modes, defs)
    for j in range(n_slots):
        s_j = scales[:, j : j + 1, None]
        v_j = mat[j][None, None, :]
        if eff is None:
            amode = apply_modes[j] if j < len(apply_modes) else "add"
            if amode == "add":
                h_f32 = h_f32 + s_j * v_j
            else:
                u_j = umat[j][None, None, :]
                dot = mx.sum(h_f32 * u_j, axis=-1, keepdims=True)
                if amode == "project":
                    h_f32 = h_f32 - (s_j * dot) * u_j
                else:  # "clamp"
                    gated = mx.where(
                        s_j >= 0.0, mx.maximum(dot, 0.0), mx.minimum(dot, 0.0)
                    )
                    h_f32 = h_f32 - (mx.abs(s_j) * gated) * u_j
        else:
            u_j = umat[j][None, None, :]
            dot = mx.sum(h_f32 * u_j, axis=-1, keepdims=True)
            gated = mx.where(s_j >= 0.0, mx.maximum(dot, 0.0), mx.minimum(dot, 0.0))
            d_add = s_j * v_j
            d_proj = -(s_j * dot) * u_j
            d_clamp = -(mx.abs(s_j) * gated) * u_j
            m_j = eff[:, j : j + 1, None]
            delta_j = mx.where(m_j == 2, d_clamp, mx.where(m_j == 1, d_proj, d_add))
            h_f32 = h_f32 + delta_j
    return h_f32


def _apply_layer_delta(state: CvecState, idx: int, out, train_vec: mx.array | None = None):
    h0 = out[0] if isinstance(out, tuple) else out
    if state.mode == "static":
        vec = state.layers.get(idx)
        ops = state.proj_ops.get(idx)
        if vec is None and not ops:
            return out
        if h0.ndim != 3:
            raise RuntimeError(
                f"control vector on {state.base_arch!r} layer {idx} expected "
                f"3D residual [B, T, D], got shape {tuple(h0.shape)}"
            )
        if _tracker.depth > 0 and _tracker.state is state and idx in _tracker.counts:
            _tracker.counts[idx] += 1
        h_f32 = h0.astype(mx.float32)
        if vec is not None:
            h_f32 = h_f32 + vec[None, None, :]
        if ops:
            h_f32 = _apply_projection_static(h_f32, ops)
        h_steered = h_f32.astype(h0.dtype)
        return (h_steered, *out[1:]) if isinstance(out, tuple) else h_steered

    if state.mode == "train":
        if train_vec is None:
            return out
        if h0.ndim != 3:
            raise RuntimeError(
                f"control vector on {state.base_arch!r} layer {idx} expected "
                f"3D residual [B, T, D], got shape {tuple(h0.shape)}"
            )
        if _tracker.depth > 0 and _tracker.state is state and idx in _tracker.counts:
            _tracker.counts[idx] += 1
        delta = train_vec[None, None, :]
        h_steered = (h0.astype(mx.float32) + delta).astype(h0.dtype)
        return (h_steered, *out[1:]) if isinstance(out, tuple) else h_steered

    # rows mode
    if lora_rows.all_off(state.slots):
        return out
    mat = state.stacked.get(idx)
    if mat is None:
        return out
    if h0.ndim != 3:
        raise RuntimeError(
            f"control vector on {state.base_arch!r} layer {idx} expected "
            f"3D residual [B, T, D], got shape {tuple(h0.shape)}"
        )
    scales = lora_rows.cvec_row_scales(state.slots, int(h0.shape[0]))
    if scales is None:
        return out
    if _tracker.depth > 0 and _tracker.state is state and idx in _tracker.counts:
        _tracker.counts[idx] += 1
    row_modes = lora_rows.cvec_row_modes(state.slots, int(h0.shape[0]))
    all_add = row_modes is None and all(m == "add" for m in state.apply_modes)
    if all_add:
        delta = (scales @ mat)[:, None, :]
        h_steered = (h0.astype(mx.float32) + delta).astype(h0.dtype)
    else:
        umat = state.unit_stacked[idx]
        h_f32 = _apply_rows_general(
            h0.astype(mx.float32),
            mat,
            umat,
            scales,
            state.apply_modes,
            row_modes,
            state.default_mode_codes,
        )
        h_steered = h_f32.astype(h0.dtype)
    return (h_steered, *out[1:]) if isinstance(out, tuple) else h_steered


def _wrap_layer_call(fn):
    @functools.wraps(fn)
    def steered_layer(self, *args, **kwargs):
        state = self.__dict__.get(_STATE)
        idx = self.__dict__.get(_IDX)
        if state is None or idx is None or not state.enabled:
            return fn(self, *args, **kwargs)
        active = _tracker.active_layers
        if idx in active:
            return fn(self, *args, **kwargs)
        # Capture the traced parameter before calling fn so mx.checkpoint
        # wrapper order (above or below steered_layer) sees the active tracer.
        train_vec = None
        if state.mode == "train":
            cvec_mod = getattr(self, "cvec", None)
            if cvec_mod is not None:
                train_vec = cvec_mod.v
        active.add(idx)
        try:
            out = fn(self, *args, **kwargs)
        finally:
            active.discard(idx)
        return _apply_layer_delta(state, idx, out, train_vec=train_vec)

    return link(steered_layer, fn, _LAYER_FLAG)


def _wrap_trunk_call(fn):
    @functools.wraps(fn)
    def steered_trunk(self, *args, **kwargs):
        state = self.__dict__.get(_STATE)
        if state is None or not state.enabled:
            return fn(self, *args, **kwargs)
        outer = _tracker.depth == 0
        if outer:
            steered_now = state.is_steered_now()
            _tracker.state = state
            _tracker.steered = steered_now
            if steered_now:
                active_keys = (
                    set(state.layers.keys()) | set(state.proj_ops.keys())
                    if state.mode == "static"
                    else state.steered_indices
                )
                _tracker.counts = {k: 0 for k in active_keys}
            else:
                _tracker.counts = {}
            _tracker.active_layers.clear()
        _tracker.depth += 1
        failed = False
        try:
            out = fn(self, *args, **kwargs)
        except BaseException:
            failed = True
            raise
        finally:
            _tracker.depth -= 1
            if outer:
                counts = _tracker.counts
                steered_flag = _tracker.steered
                _tracker.state = None
                _tracker.steered = False
                _tracker.counts = {}
                _tracker.active_layers.clear()
                if not failed and steered_flag and counts:
                    vals = list(counts.values())
                    if any(v < 1 for v in vals) or len(set(vals)) != 1:
                        sample = dict(list(sorted(counts.items()))[:8])
                        raise RuntimeError(
                            f"control vector hook mismatch on {state.base_arch!r}: "
                            f"expected every steered layer to run the same "
                            f"positive number of times; counts={sample}"
                        )
        return out

    return link(steered_trunk, fn, _TRUNK_FLAG)


def _ensure_wrapped(cls, flag: str, wrapper_fn) -> None:
    if not wrapped_with(cls.__call__, flag):
        cls.__call__ = wrapper_fn(cls.__call__)


def _check_not_looped(trunk, base_arch: str) -> None:
    if getattr(trunk, "loop", None) is not None:
        raise ValueError(
            f"control vectors are not supported on {base_arch!r}: it runs "
            "looped physical layers multiple times per forward"
        )


def install_control_vectors(
    model,
    vectors: list[tuple[ControlVector, float]],
    *,
    base_arch: str,
    config: Any = None,
    mode: str = "static",
    slot_offset: int = 0,
    apply_modes: list[str] | tuple[str, ...] | None = None,
) -> CvecState:
    """Attach one or more loaded ``ControlVector`` objects to ``model``.

    Parameters
    ----------
    model:
        Loaded text or VLM model (raw mlx-lm/owned model or VLM wrapper).
    vectors:
        List of ``(ControlVector, strength)`` pairs.
    base_arch:
        Canonical GGUF ``general.architecture`` from preflight/header metadata
        (checked directly against ``SUPPORTED_CVEC_ARCHES``).
    mode:
        ``"static"`` (applied directly per layer) or ``"rows"`` (per-row
        scaling via ``lora_rows`` starting at ``slot_offset``).
    slot_offset:
        First ``lora_rows`` column index assigned to these control vectors in
        ``"rows"`` mode (typically ``n_lora_adapters``).
    apply_modes:
        Optional per-vector application modes (``"add"``, ``"project"``, or
        ``"clamp"``). Defaults to ``"add"`` for every vector.
    """
    refusal = cvec_arch_refusal(base_arch)
    if refusal is not None:
        raise ValueError(refusal)
    if mode not in ("static", "rows"):
        raise ValueError(f"cvec mode must be 'static' or 'rows', got {mode!r}")
    if not vectors:
        raise ValueError("install_control_vectors requires at least one vector")
    if apply_modes is None:
        resolved_modes = ("add",) * len(vectors)
    else:
        if len(apply_modes) != len(vectors):
            raise ValueError(
                f"expected {len(vectors)} apply_mode(s), got {len(apply_modes)}"
            )
        resolved_modes = tuple(validate_cvec_apply_mode(m) for m in apply_modes)

    trunk = _model_trunk(model)
    _check_not_looped(trunk, base_arch)
    n_layer, n_embd = _model_hidden_and_layers(model, config)
    layers = capture_layers(model, n_layer)
    if len(layers) < 2:
        raise ValueError(
            f"model has {len(layers)} trunk layer(s); control vectors require "
            "at least 2 layers (indices 1..n_layer-1)"
        )

    for cv, _strength in vectors:
        if cv.n_embd != n_embd:
            raise ValueError(
                f"control vector {cv.path}: width {cv.n_embd} does not match "
                f"model hidden size {n_embd}"
            )
        bad_k = [k for k in cv.layers if k < 1 or k >= len(layers)]
        if bad_k:
            raise ValueError(
                f"control vector {cv.path}: layer index {bad_k[0]} out of "
                f"range 1..{len(layers) - 1}"
            )

    # Remove any prior cvec state on this model cleanly before installing.
    if cvec_state(model) is not None:
        remove_control_vectors(model)

    identities = tuple(
        CvecIdentity(cv.path, cv.sha256, cv.active_layers, amode)
        for (cv, _), amode in zip(vectors, resolved_modes)
    )
    saved_gemma_next: list[tuple[Any, Any]] = []
    if mode == "static":
        combined, proj_ops = _combine_static_ops(vectors, resolved_modes)
        steered_indices = tuple(sorted({k for cv, _ in vectors for k in cv.layers}))
        state = CvecState(
            mode="static",
            base_arch=base_arch,
            n_layer=len(layers),
            n_embd=n_embd,
            steered_indices=steered_indices,
            layers=combined,
            proj_ops=proj_ops,
            sources=[(cv, float(s)) for cv, s in vectors],
            apply_modes=resolved_modes,
            identities=identities,
            _model=model,
            _trunk=trunk,
        )
    else:
        cv_list = [cv for cv, _ in vectors]
        stacked, unit_stacked, steered_indices = _stack_rows_layers(cv_list)
        slots = tuple(range(int(slot_offset), int(slot_offset) + len(cv_list)))
        lora_rows.ensure_rows(int(slot_offset) + len(cv_list))
        default_codes = mx.array(
            [[CVEC_MODE_TO_CODE[m] for m in resolved_modes]], dtype=mx.int8
        )
        mx.eval(default_codes)
        state = CvecState(
            mode="rows",
            base_arch=base_arch,
            n_layer=len(layers),
            n_embd=n_embd,
            steered_indices=steered_indices,
            stacked=stacked,
            unit_stacked=unit_stacked,
            slots=slots,
            sources=[(cv, float(s)) for cv, s in vectors],
            apply_modes=resolved_modes,
            default_mode_codes=default_codes,
            identities=identities,
            _model=model,
            _trunk=trunk,
        )

    wrapped_layers: list[Any] = []
    for k in steered_indices:
        layer = layers[k]
        layer.__dict__[_IDX] = k
        layer.__dict__[_STATE] = state
        _ensure_wrapped(type(layer), _LAYER_FLAG, _wrap_layer_call)
        wrapped_layers.append(layer)
        # In static mode, drop Gemma 4's precomputed next-layer norm handoff on
        # steered layers so the layer skips the unused add_rmsnorm_norm work.
        if mode == "static":
            prev_next = layer.__dict__.get("_kq_next")
            glue = layer.__dict__.get("_kq_glue")
            if prev_next is not None or (isinstance(glue, dict) and glue.get("next") is not None):
                saved_gemma_next.append((layer, prev_next))
                object.__setattr__(layer, "_kq_next", None)
                if isinstance(glue, dict):
                    glue["next"] = None

    state._saved_gemma_next = saved_gemma_next
    state._wrapped_layers = wrapped_layers
    trunk.__dict__[_STATE] = state
    if model is not trunk:
        model.__dict__[_STATE] = state
    _ensure_wrapped(type(trunk), _TRUNK_FLAG, _wrap_trunk_call)
    _invalidate_muse_records()
    return state


def apply_gguf_control_vectors(
    model,
    config: Any,
    specs: list[tuple[str, float]],
    *,
    base_arch: str,
    layer_range: tuple[int, int] | None = None,
    layer_ranges: list[tuple[int, int] | None] | None = None,
    mode: str = "static",
    slot_offset: int = 0,
    apply_mode: str = "add",
    apply_modes: list[str] | tuple[str, ...] | None = None,
) -> CvecState:
    """Load and attach ``[(path, strength), ...]`` control vectors to ``model``."""
    refusal = cvec_arch_refusal(base_arch)
    if refusal is not None:
        raise ValueError(refusal)
    n_layer, n_embd = _model_hidden_and_layers(model, config)
    loaded: list[tuple[ControlVector, float]] = []
    for i, (path, strength) in enumerate(specs):
        lr = layer_ranges[i] if layer_ranges is not None else layer_range
        cv = load_control_vector(
            path,
            base_arch=base_arch,
            n_layer=n_layer,
            n_embd=n_embd,
            layer_range=lr,
        )
        loaded.append((cv, float(strength)))
    if apply_modes is None:
        amodes: tuple[str, ...] = (validate_cvec_apply_mode(apply_mode),) * len(loaded)
    else:
        amodes = tuple(validate_cvec_apply_mode(m) for m in apply_modes)
    return install_control_vectors(
        model,
        loaded,
        base_arch=base_arch,
        config=config,
        mode=mode,
        slot_offset=slot_offset,
        apply_modes=amodes,
    )


def install_trainable_cvec(
    model,
    *,
    base_arch: str | None,
    layer_indices: tuple[int, ...],
    param_factory,
    config: Any = None,
    training: bool = True,
) -> CvecState:
    """Attach trainable ``layer.cvec`` residual parameters to ``model``.

    Freezes base weights first so only the newly attached ``layer.cvec.v``
    parameters are trainable. Uses the same layer/trunk hooks, hook-count
    verification, Gemma 4 handoff clearing, and Muse Glimmer record
    invalidation as inference control vectors.
    """
    if base_arch is not None:
        refusal = cvec_arch_refusal(base_arch, training=training)
        if refusal is not None:
            raise ValueError(refusal)
    trunk = _model_trunk(model)
    _check_not_looped(trunk, base_arch or type(trunk).__name__)
    n_layer, n_embd = _model_hidden_and_layers(model, config)
    layers = capture_layers(model, n_layer)
    if len(layers) < 2:
        raise ValueError(
            f"model has {len(layers)} trunk layer(s); control vectors require "
            "at least 2 layers (indices 1..n_layer-1)"
        )
    if not layer_indices:
        raise ValueError("control vector training requires at least one layer")
    bad_k = [k for k in layer_indices if k < 1 or k >= len(layers)]
    if bad_k:
        raise ValueError(
            f"control vector layer index {bad_k[0]} out of range "
            f"1..{len(layers) - 1}"
        )

    if cvec_state(model) is not None:
        remove_control_vectors(model)

    model.freeze()
    steered_indices = tuple(sorted(set(int(k) for k in layer_indices)))
    state = CvecState(
        mode="train",
        base_arch=base_arch or "unknown",
        n_layer=len(layers),
        n_embd=n_embd,
        steered_indices=steered_indices,
        _model=model,
        _trunk=trunk,
    )

    saved_gemma_next: list[tuple[Any, Any]] = []
    wrapped_layers: list[Any] = []
    for k in steered_indices:
        layer = layers[k]
        layer.cvec = param_factory(n_embd)
        layer.__dict__[_IDX] = k
        layer.__dict__[_STATE] = state
        _ensure_wrapped(type(layer), _LAYER_FLAG, _wrap_layer_call)
        wrapped_layers.append(layer)
        prev_next = layer.__dict__.get("_kq_next")
        glue = layer.__dict__.get("_kq_glue")
        if prev_next is not None or (
            isinstance(glue, dict) and glue.get("next") is not None
        ):
            saved_gemma_next.append((layer, prev_next))
            object.__setattr__(layer, "_kq_next", None)
            if isinstance(glue, dict):
                glue["next"] = None

    state._saved_gemma_next = saved_gemma_next
    state._wrapped_layers = wrapped_layers
    trunk.__dict__[_STATE] = state
    if model is not trunk:
        model.__dict__[_STATE] = state
    _ensure_wrapped(type(trunk), _TRUNK_FLAG, _wrap_trunk_call)
    _invalidate_muse_records()
    return state


def remove_control_vectors(model) -> None:
    """Detach any installed control vectors from ``model`` and restore state."""
    state = cvec_state(model)
    if state is None:
        return
    for layer in state._wrapped_layers:
        layer.__dict__.pop(_IDX, None)
        layer.__dict__.pop(_STATE, None)
        if state.mode == "train" and "cvec" in layer:
            layer.pop("cvec", None)
    for layer, prev_next in state._saved_gemma_next:
        object.__setattr__(layer, "_kq_next", prev_next)
        glue = layer.__dict__.get("_kq_glue")
        if isinstance(glue, dict) and prev_next is not None:
            glue["next"] = prev_next
    if state._trunk is not None:
        state._trunk.__dict__.pop(_STATE, None)
    if state._model is not None:
        state._model.__dict__.pop(_STATE, None)
    _invalidate_muse_records()


@contextlib.contextmanager
def cvec_disabled(model):
    """Temporarily disable installed control vectors on ``model``."""
    state = cvec_state(model)
    if state is None:
        yield
        return
    prev = state.enabled
    state.enabled = False
    try:
        yield
    finally:
        state.enabled = prev
