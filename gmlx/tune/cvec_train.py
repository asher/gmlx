"""Trainable control-vector parameters for ``gmlx rl --adapter-type cvec``.

Attaches one zero-initialized float32 ``ControlVectorParam`` per selected
decoder block as ``layer.cvec`` (a public MLX module attribute so
``trainable_parameters()``, ``mx.checkpoint``, ``nn.value_and_grad``,
optimizer state, and RL checkpoints all include it) and exports the trained
vectors as a llama.cpp-compatible ``controlvector`` GGUF file.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from gmlx.load.cvec import (
    cvec_arch_refusal,
    parse_layer_range,
    parse_layer_spec,
    save_control_vector,
)
from gmlx.load.cvec_runtime import (
    _model_hidden_and_layers,
    cvec_state,
    install_trainable_cvec,
)

__all__ = [
    "ControlVectorParam",
    "extract_cvec_layers",
    "parse_cvec_layers_syntax",
    "prepare_cvec_student",
    "save_trained_cvec",
]


class ControlVectorParam(nn.Module):
    """Trainable float32 residual vector added after one decoder block."""

    def __init__(self, n_embd: int):
        super().__init__()
        self.v = mx.zeros((int(n_embd),), dtype=mx.float32)


def parse_cvec_layers_syntax(spec: str) -> tuple[tuple[int, int], ...]:
    """Validate ``--cvec-layers`` syntax before loading a model without
    expanding unbounded ranges.

    Returns validated ``(lo, hi)`` inclusive 0-based block intervals (all
    ``>= 1``); malformed specs, empty strings, negative indices, and block
    ``0`` fail fast before load.
    """
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("layer spec cannot be empty; expected e.g. '10-24'")
    intervals: list[tuple[int, int]] = []
    for part in parts:
        if "-" in part:
            halves = part.split("-")
            if len(halves) != 2 or not halves[0].isdigit() or not halves[1].isdigit():
                raise ValueError(
                    f"invalid layer range {part!r}; expected 'START-END' with "
                    "integers >= 1"
                )
            lo, hi = parse_layer_range(int(halves[0]), int(halves[1]), None)
            intervals.append((lo, hi))
        else:
            if not part.isdigit():
                raise ValueError(
                    f"invalid layer index {part!r}; expected an integer >= 1"
                )
            idx = int(part)
            parse_layer_range(idx, idx, None)
            intervals.append((idx, idx))
    return tuple(intervals)


def prepare_cvec_student(
    model: Any,
    *,
    base_arch: str | None = None,
    config: Any = None,
    cvec_layers: str | Sequence[int] | None = None,
    training: bool = True,
) -> tuple[int, tuple[int, ...]]:
    """Freeze ``model`` and attach trainable ``layer.cvec`` parameters.

    Returns ``(n_layers_steered, steered_indices)`` where every index ``k``
    satisfies ``1 <= k <= n_layer - 1``.
    """
    if base_arch is not None:
        refusal = cvec_arch_refusal(base_arch, training=training)
        if refusal is not None:
            raise ValueError(refusal)

    n_layer, _n_embd = _model_hidden_and_layers(model, config)
    if n_layer < 2:
        raise ValueError(
            f"model has {n_layer} trunk layer(s); control vector training "
            "requires at least 2 layers (indices 1..n_layer-1)"
        )

    if cvec_layers is None:
        indices = tuple(range(1, n_layer))
    elif isinstance(cvec_layers, str):
        indices = tuple(parse_layer_spec(cvec_layers, n_layer=n_layer))
    else:
        parsed: list[int] = []
        for raw in cvec_layers:
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ValueError(
                    f"cvec_layers entries must be integers, got {raw!r}"
                )
            if raw < 1 or raw >= n_layer:
                raise ValueError(
                    f"cvec_layers index {raw} out of range 1..{n_layer - 1} "
                    "(block 0 cannot be steered in llama.cpp controlvector GGUF)"
                )
            parsed.append(int(raw))
        if not parsed:
            raise ValueError("cvec_layers must select at least one layer")
        indices = tuple(sorted(set(parsed)))

    state = install_trainable_cvec(
        model,
        base_arch=base_arch,
        layer_indices=indices,
        param_factory=ControlVectorParam,
        config=config,
        training=training,
    )
    return len(state.steered_indices), state.steered_indices


def extract_cvec_layers(model: Any) -> dict[int, mx.array]:
    """Return ``{block_index: float32_vec}`` for every trainable ``layer.cvec``."""
    state = cvec_state(model)
    if state is None or state.mode != "train":
        raise ValueError("model does not have trainable control vectors installed")
    out: dict[int, mx.array] = {}
    for layer in state._wrapped_layers:
        idx = layer.__dict__.get("_gmlx_cvec_idx")
        cvec_mod = getattr(layer, "cvec", None)
        if idx is None or cvec_mod is None:
            continue
        vec = mx.contiguous(cvec_mod.v.astype(mx.float32))
        mx.eval(vec)
        out[int(idx)] = vec
    if not out:
        raise ValueError("no trainable control vectors found on model")
    return out


def save_trained_cvec(
    model: Any,
    *,
    base_arch: str,
    out_path: str,
    config: Any = None,
) -> int:
    """Export trained ``layer.cvec`` vectors as a llama.cpp controlvector GGUF."""
    state = cvec_state(model)
    if state is None or state.mode != "train":
        raise ValueError("model does not have trainable control vectors installed")
    layers_dict = extract_cvec_layers(model)
    n_layer = state.n_layer
    if n_layer < 2:
        n_layer, _ = _model_hidden_and_layers(model, config)
    return save_control_vector(
        layers_dict,
        out_path,
        base_arch=base_arch,
        n_layer=n_layer,
    )
