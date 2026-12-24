"""Compatibility shim forwarding serve memory APIs to ``gmlx.memory``."""

from __future__ import annotations

from gmlx.memory import ceiling as _mem_ceiling
from gmlx.memory import policy as _policy
from gmlx.memory.ceiling import (
    _AUTO_CEIL as _AUTO_CEIL,
    _AUTO_FLOOR as _AUTO_FLOOR,
    _AUTO_PRESSURE as _AUTO_PRESSURE,
    _AUTO_SLACK_FRACTION as _AUTO_SLACK_FRACTION,
    _AUTO_SLACK_SHARE as _AUTO_SLACK_SHARE,
    _UNLIMITED_WORDS as _UNLIMITED_WORDS,
    GIB as GIB,
    _parse_explicit as _parse_explicit,
)
from gmlx.memory.limits import cache_release_gate as cache_release_gate
from gmlx.memory.policy import (
    _KV_EWM_ALPHA as _KV_EWM_ALPHA,
    _MODEL_NOW_TOL as _MODEL_NOW_TOL,
    _STEP_BLOCK as _STEP_BLOCK,
    Projection as Projection,
)


def model_weight_bytes(
    path: str, stream: str | None = None, env=None, held_room: bool = True
) -> int:
    return _mem_ceiling.model_weight_bytes(path, stream, env, held_room)


def auto_cache_limit_bytes(ws_bytes: float, weight_bytes: float) -> int | None:
    return _mem_ceiling.auto_cache_limit_bytes(ws_bytes, weight_bytes)


def _placed_weight_bytes(entry) -> int:
    return _mem_ceiling._placed_weight_bytes(entry)


def resolve_cache_limit(cfg_gb, model_paths, ws_bytes) -> tuple[int | None, str]:
    return _mem_ceiling.resolve_cache_limit(cfg_gb, model_paths, ws_bytes)


def admit_reserve_bytes(*a, **k) -> float:
    return _policy.admit_reserve_bytes(*a, **k)


def join_reserve_bytes(
    gen, ws_bytes: float, joiners: int, prompt: int, depth: int, width: int, scale: float = 1.0
) -> float:
    return _policy.join_reserve_bytes(gen, ws_bytes, joiners, prompt, depth, width, scale)


def priced_admit_reserve_bytes(costs, depth: int, rows: int) -> float:
    return _policy.priced_admit_reserve_bytes(costs, depth, rows)


def spec_state_bytes(gen):
    return _policy.spec_state_bytes(gen)


def update_kv_rates(gen, fold: bool = True) -> None:
    return _policy.update_kv_rates(gen, fold=fold)


def live_cache_bytes(gen) -> float:
    return _policy.live_cache_bytes(gen)


def walk_changed_batch(gen) -> None:
    return _policy.walk_changed_batch(gen)


def project_admission(gen, candidates):
    return _policy.project_admission(gen, candidates)


def admission_slack_bytes(gen, n_candidates: int) -> float:
    return _policy.admission_slack_bytes(gen, n_candidates)


def apply_cache_limit(cfg) -> None:
    return _mem_ceiling.apply_cache_limit(cfg)


def apply_local_cache_limit(
    model_paths, verbose: bool = False, stream: str | None = None
) -> None:
    return _mem_ceiling.apply_local_cache_limit(
        model_paths, verbose=verbose, stream=stream
    )


def __getattr__(name: str):
    if hasattr(_policy, name):
        return getattr(_policy, name)
    if hasattr(_mem_ceiling, name):
        return getattr(_mem_ceiling, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
