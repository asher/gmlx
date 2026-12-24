"""Single owner for gmlx memory readings, ceilings, MLX limits, and metrics.

All exports are resolved lazily so lightweight commands and cluster
protocol imports do not load mlx.core at import time.
"""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULES = frozenset({"kernel", "ceiling", "limits", "owners", "metrics"})

_EXPORTS: dict[str, tuple[str, str]] = {
    # kernel.py
    "snapshot": ("kernel", "snapshot"),
    "reclaimable_bytes": ("kernel", "reclaimable_bytes"),
    "live_reclaimable_bytes": ("kernel", "live_reclaimable_bytes"),
    "unwired_bytes": ("kernel", "unwired_bytes"),
    "free_page_waiters": ("kernel", "free_page_waiters"),
    "available_bytes": ("kernel", "available_bytes"),
    "wired_bytes": ("kernel", "wired_bytes"),
    "selfcheck": ("kernel", "selfcheck"),
    "wired_limit_mb": ("kernel", "wired_limit_mb"),
    "ram_bytes": ("kernel", "ram_bytes"),
    "kernel_floor_bytes": ("kernel", "kernel_floor_bytes"),
    "armed_kernel_floor_bytes": ("kernel", "armed_kernel_floor_bytes"),
    "arm_kernel_floor": ("kernel", "arm_kernel_floor"),
    # ceiling.py
    "overcommit": ("ceiling", "overcommit"),
    "tight_raised_limit": ("ceiling", "tight_raised_limit"),
    "margin": ("ceiling", "margin"),
    "working_set_bytes": ("ceiling", "working_set_bytes"),
    "macos_gpu_limit_bytes": ("ceiling", "macos_gpu_limit_bytes"),
    "stream_budget_for": ("ceiling", "stream_budget_for"),
    "stream_budget_bytes": ("ceiling", "stream_budget_bytes"),
    "reserve_bytes": ("ceiling", "reserve_bytes"),
    "ceiling_terms": ("ceiling", "ceiling_terms"),
    "ceiling_bytes": ("ceiling", "ceiling_bytes"),
    "ceiling_in_force": ("ceiling", "ceiling_in_force"),
    "note_outside_wired": ("ceiling", "note_outside_wired"),
    "outside_wired_bytes": ("ceiling", "outside_wired_bytes"),
    "outside_wired_raw": ("ceiling", "outside_wired_raw"),
    "note_live_outside_wired": ("ceiling", "note_live_outside_wired"),
    "note_own_held": ("ceiling", "note_own_held"),
    "note_own_before_clear": ("ceiling", "note_own_before_clear"),
    "priced_outside_wired_bytes": ("ceiling", "priced_outside_wired_bytes"),
    "decide_cap": ("ceiling", "decide_cap"),
    "cap_applies": ("ceiling", "cap_applies"),
    "wired_cap_bytes": ("ceiling", "wired_cap_bytes"),
    "working_budget_bytes": ("ceiling", "working_budget_bytes"),
    "working_set_for_ram": ("ceiling", "working_set_for_ram"),
    "ram_budget_bytes": ("ceiling", "ram_budget_bytes"),
    "classify_weight_share": ("ceiling", "classify_weight_share"),
    "model_weight_bytes": ("ceiling", "model_weight_bytes"),
    "auto_cache_limit_bytes": ("ceiling", "auto_cache_limit_bytes"),
    "resolve_cache_limit": ("ceiling", "resolve_cache_limit"),
    "apply_cache_limit": ("ceiling", "apply_cache_limit"),
    "apply_local_cache_limit": ("ceiling", "apply_local_cache_limit"),
    "note_cache_limit": ("ceiling", "note_cache_limit"),
    "noted_cache_limit": ("ceiling", "noted_cache_limit"),
    "set_untracked_weights_owner": ("ceiling", "set_untracked_weights_owner"),
    "set_thread_untracked_weights_owner": ("ceiling", "set_thread_untracked_weights_owner"),
    "thread_untracked_weights_owner": ("ceiling", "thread_untracked_weights_owner"),
    "untracked_weights_owner": ("ceiling", "untracked_weights_owner"),
    "note_untracked_weights": ("ceiling", "note_untracked_weights"),
    "forget_untracked_weights": ("ceiling", "forget_untracked_weights"),
    "deduct_untracked_weights": ("ceiling", "deduct_untracked_weights"),
    "add_untracked_weights": ("ceiling", "add_untracked_weights"),
    "tracked_weight_bytes": ("ceiling", "tracked_weight_bytes"),
    "add_tracked_weight_bytes": ("ceiling", "add_tracked_weight_bytes"),
    "release_tracked_weight_bytes": ("ceiling", "release_tracked_weight_bytes"),
    "untracked_weight_bytes": ("ceiling", "untracked_weight_bytes"),
    "untracked_weight_bytes_excluding": ("ceiling", "untracked_weight_bytes_excluding"),
    "untracked_weight_bytes_for": ("ceiling", "untracked_weight_bytes_for"),
    "untracked_weight_bytes_of": ("ceiling", "untracked_weight_bytes_of"),
    "untracked_weight_bytes_of_owners": ("ceiling", "untracked_weight_bytes_of_owners"),
    "untracked_sheddable_groups": ("ceiling", "untracked_sheddable_groups"),
    "note_streamed_tracked_bytes": ("ceiling", "note_streamed_tracked_bytes"),
    "credit_streamed": ("ceiling", "credit_streamed"),
    "end_build_credit": ("ceiling", "end_build_credit"),
    "release_streamed_tracked_bytes": ("ceiling", "release_streamed_tracked_bytes"),
    "note_build_credit": ("ceiling", "note_build_credit"),
    "add_build_credit": ("ceiling", "add_build_credit"),
    "build_credit_bytes": ("ceiling", "build_credit_bytes"),
    "streamed_tracked_bytes": ("ceiling", "streamed_tracked_bytes"),
    "own_wired_bytes": ("ceiling", "own_wired_bytes"),
    "headroom_bytes": ("ceiling", "headroom_bytes"),
    "split_headroom_bytes": ("ceiling", "split_headroom_bytes"),
    # limits.py
    "LIMIT_LOCK": ("limits", "LIMIT_LOCK"),
    "hold": ("limits", "hold"),
    "release": ("limits", "release"),
    "holds": ("limits", "holds"),
    "hold_cache_limit": ("limits", "hold_cache_limit"),
    "release_cache_limit": ("limits", "release_cache_limit"),
    "hold_memory_limit": ("limits", "hold_memory_limit"),
    "release_memory_limit": ("limits", "release_memory_limit"),
    "hold_wired_limit": ("limits", "hold_wired_limit"),
    "release_wired_limit": ("limits", "release_wired_limit"),
    "wired_limit_raise": ("limits", "wired_limit_raise"),
    "cache_limit_scope": ("limits", "cache_limit_scope"),
    "cache_release_gate": ("limits", "cache_release_gate"),
    "bounded_cache": ("limits", "bounded_cache"),
    "wired_limit_held": ("limits", "wired_limit_held"),
    "wired_limit_raised": ("limits", "wired_limit_raised"),
    "wired_pinned": ("limits", "wired_pinned"),
    "wired_capped": ("limits", "wired_capped"),
    "pin_wired": ("limits", "pin_wired"),
    "install_wired_cap": ("limits", "install_wired_cap"),
    "install_wired_limit_warn_once": ("limits", "install_wired_limit_warn_once"),
    "configure_cpu_device": ("limits", "configure_cpu_device"),
    "cpu_wired_limit": ("limits", "cpu_wired_limit"),
    "note_untracked_tables": ("limits", "note_untracked_tables"),
    "limits_snapshot": ("limits", "limits_snapshot"),
    "limits_view": ("limits", "limits_view"),
    "cache_limit": ("limits", "cache_limit"),
    # owners.py & metrics.py
    "machine_view": ("owners", "machine_view"),
    "owners_view": ("owners", "owners_view"),
    "memory_view": ("metrics", "memory_view"),
}


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    target = _EXPORTS.get(name)
    if target is not None:
        mod_name, attr = target
        mod = importlib.import_module(f"{__name__}.{mod_name}")
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _SUBMODULES | set(_EXPORTS))
