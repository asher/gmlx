"""Compatibility shim forwarding governor APIs to ``gmlx.memory.policy`` and ``reclaim``."""

from __future__ import annotations

from gmlx.memory import policy as _policy
from gmlx.memory import reclaim as _reclaim
from gmlx.memory.policy import (
    GREEN as GREEN,
    ORANGE as ORANGE,
    RED as RED,
    YELLOW as YELLOW,
    RetireOutcome as RetireOutcome,
    _BAND_NAMES as _BAND_NAMES,
    _Booking as _Booking,
    _GovState as _GovState,
    _INSTALLED_FLAG as _INSTALLED_FLAG,
)


def _record_eviction(kind: str, nbytes: float) -> None:
    return _reclaim._record_eviction(kind, nbytes)


def evicted_by_kind() -> dict[str, tuple[int, int]]:
    return _reclaim.evicted_by_kind()


def registered_holders(kind: str) -> list:
    return _reclaim.registered_holders(kind)


def register_cache(name: str, bytes_fn, evict_fn) -> None:
    return _reclaim.register_cache(name, bytes_fn, evict_fn)


def unregister_cache(name: str) -> None:
    return _reclaim.unregister_cache(name)


def _apc_name(mgr) -> str:
    return _reclaim._apc_name(mgr)


def _maybe_register_apc(gen) -> None:
    return _reclaim._maybe_register_apc(gen)


def unregister_apc(mgr) -> None:
    return _reclaim.unregister_apc(mgr)


def _arena_name(feeder) -> str:
    return _reclaim._arena_name(feeder)


def _maybe_register_arena(gen) -> None:
    return _reclaim._maybe_register_arena(gen)


def unregister_arena(feeder) -> None:
    return _reclaim.unregister_arena(feeder)


def _maybe_register_snaps() -> None:
    return _reclaim._maybe_register_snaps()


def _spec_prefix_name(cache) -> str:
    return _reclaim._spec_prefix_name(cache)


def register_spec_prefix(cache) -> None:
    return _reclaim.register_spec_prefix(cache)


def unregister_spec_prefix(cache) -> None:
    return _reclaim.unregister_spec_prefix(cache)


def unregister_spec_prefix_of(model) -> None:
    return _reclaim.unregister_spec_prefix_of(model)


def spec_prefix_of(gen):
    return _reclaim.spec_prefix_of(gen)


def live_kv_bytes() -> int | None:
    return _policy.live_kv_bytes()


def governor_enabled() -> bool:
    return _policy.governor_enabled()


def governor_stats() -> dict:
    return _policy.governor_stats()


def _state(gen):
    return _policy._state(gen)


def admission_hold_reason(gen) -> str | None:
    return _policy.admission_hold_reason(gen)


def _clear_cache() -> None:
    return _policy._clear_cache()


def make_room_for_admission(gen) -> None:
    return _policy.make_room_for_admission(gen)


def admission_over_budget(gen, projected: float):
    return _policy.admission_over_budget(gen, projected)


def shortfall_eviction_due(gen, uids=()) -> bool:
    return _policy.shortfall_eviction_due(gen, uids)


def shortfall_join_admitted(gen, uids=()) -> None:
    return _policy.shortfall_join_admitted(gen, uids)


def shortfall_join_queued(gen, pending_uids) -> None:
    return _policy.shortfall_join_queued(gen, pending_uids)


def shortfall_waiting(gen, uids=()) -> bool:
    return _policy.shortfall_waiting(gen, uids)


def cover_admission_shortfall(gen, projected: float, slack: float, uids=()) -> bool:
    return _policy.cover_admission_shortfall(gen, projected, slack, uids)


def _ceiling_bytes(ws: float, margin: float) -> float:
    return _policy._ceiling_bytes(ws, margin)


def _read_outside_wired() -> None:
    return _policy._read_outside_wired()


def _headroom_and_ws(margin: float):
    return _policy._headroom_and_ws(margin)


def _kernel_floor_bytes() -> float:
    return _policy._kernel_floor_bytes()


def armed_kernel_floor_bytes() -> float:
    return _policy.armed_kernel_floor_bytes()


def drop_gone_throttles() -> None:
    return _policy.drop_gone_throttles()


def release_throttle(gen) -> None:
    return _policy.release_throttle(gen)


def _shed_pending() -> int:
    return _policy._shed_pending()


def _evict_registered(*a, **k):
    return _policy._evict_registered(*a, **k)


def note_peak_reset(peak: float) -> None:
    return _policy.note_peak_reset(peak)


def _governor_tick(gen) -> None:
    return _policy._governor_tick(gen)


def install_governor() -> bool:
    return _policy.install_governor()


def __getattr__(name: str):
    if name == "mx":
        import mlx.core as mx

        return mx
    if hasattr(_reclaim, name):
        return getattr(_reclaim, name)
    if hasattr(_policy, name):
        return getattr(_policy, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
