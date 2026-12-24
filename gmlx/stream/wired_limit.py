"""Compatibility shim; MLX limit ownership now lives in ``gmlx.memory.limits``."""

from __future__ import annotations

from gmlx.memory import limits as _limits
from gmlx.memory.limits import LIMIT_LOCK, _HOLD_LOCK


def track_wired_limit():
    return _limits.track_wired_limit()


def wired_limit_raised():
    return _limits.wired_limit_raised()


def wired_pinned():
    return _limits.wired_pinned()


def wired_capped():
    return _limits.wired_capped()


def wired_limit_held():
    return _limits.wired_limit_held()


def install_wired_cap(announce: bool = False):
    return _limits.install_wired_cap(announce=announce)


def _restore_mlx_memory_limit():
    return _limits._restore_mlx_memory_limit()


def note_untracked_tables(names, nbytes: float):
    return _limits.note_untracked_tables(names, nbytes)


def pin_wired():
    return _limits.pin_wired()


def _neutralize_wired_limit_sweep():
    return _limits._neutralize_wired_limit_sweep()


def _install_wired_limit_warn_once():
    return _limits.install_wired_limit_warn_once()


def cpu_wired_limit(streams=None):
    return _limits.cpu_wired_limit(streams=streams)


def configure_cpu_device():
    return _limits.configure_cpu_device()


__all__ = [
    "LIMIT_LOCK",
    "_HOLD_LOCK",
    "_install_wired_limit_warn_once",
    "_neutralize_wired_limit_sweep",
    "_restore_mlx_memory_limit",
    "configure_cpu_device",
    "cpu_wired_limit",
    "install_wired_cap",
    "note_untracked_tables",
    "pin_wired",
    "track_wired_limit",
    "wired_capped",
    "wired_limit_held",
    "wired_limit_raised",
    "wired_pinned",
]


def __getattr__(name: str):
    return getattr(_limits, name)
