"""Compatibility shim forwarding cluster memory APIs to ``gmlx.memory.reclaim``."""

from __future__ import annotations

from gmlx.memory import reclaim as _reclaim
from gmlx.memory.reclaim import (
    ANY as ANY,
    Shed as Shed,
    SnapshotStore as SnapshotStore,
)


def node_memory_report() -> dict:
    return _reclaim.node_memory_report()


def bind_thread(split) -> None:
    return _reclaim.bind_thread(split)


def bound(split):
    return _reclaim.bound(split)


def bound_split():
    return _reclaim.bound_split()


def floor(local):
    return _reclaim.floor(local)


def split_of(model):
    return _reclaim.split_of(model)


def split_admission(model, kv_bytes: float, transient: float, head: float, *,
                    width=None, tokens=None, live_rows=0, live_depth=None):
    return _reclaim.split_admission(
        model, kv_bytes, transient, head,
        width=width, tokens=tokens, live_rows=live_rows, live_depth=live_depth,
    )


def set_snapshot_store(store) -> None:
    return _reclaim.set_snapshot_store(store)


def snapshot_store():
    return _reclaim.snapshot_store()


def _pool():
    return _reclaim._pool()


def peer_reclaimable_bytes() -> int:
    return _reclaim.peer_reclaimable_bytes()


def idle_segment_owner_keys() -> list:
    return _reclaim.idle_segment_owner_keys()


def idle_segment_model_ids() -> list[int]:
    return _reclaim.idle_segment_model_ids()


def idle_segment_untracked_bytes() -> int:
    return _reclaim.idle_segment_untracked_bytes()


def idle_segment_resident_bytes() -> int:
    return _reclaim.idle_segment_resident_bytes()


def peer_pending_bytes(owner=ANY) -> int:
    return _reclaim.peer_pending_bytes(owner)


def peer_shed_figures(owners) -> list[tuple[int, int]]:
    return _reclaim.peer_shed_figures(owners)


def evict_peer_bytes(want: int, owner=None) -> tuple[int, int]:
    return _reclaim.evict_peer_bytes(want, owner)


def note_landed(nbytes: int = 0, *, cached: bool = True, reset: bool = True) -> None:
    return _reclaim.note_landed(nbytes, cached=cached, reset=reset)


def note_cache_cleared() -> None:
    return _reclaim.note_cache_cleared()


def landed_in_cache() -> int:
    return _reclaim.landed_in_cache()


def landed_wired() -> int:
    return _reclaim.landed_wired()


def peer_landings() -> int:
    return _reclaim.peer_landings()


def clear_if_dirty(applies=None) -> bool:
    return _reclaim.clear_if_dirty(applies)


def __getattr__(name: str):
    if hasattr(_reclaim, name):
        return getattr(_reclaim, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
