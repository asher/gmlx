"""Compatibility shim forwarding idle release APIs to ``gmlx.memory.policy``."""

from __future__ import annotations

from gmlx.memory import policy as _policy

_INSTALLED_FLAG = _policy._IDLE_INSTALLED_FLAG


def keep_buffers() -> bool:
    return _policy.keep_buffers()


def _pressure_level() -> int:
    return _policy._idle_pressure_level()


def _unwired():
    return _policy._idle_unwired()


def _floor() -> float:
    return _policy._idle_floor()


def release(why: str) -> int:
    return _policy.idle_release(why)


def before_load_gate() -> int:
    return _policy.before_load_gate()


def idle_check(now: float | None = None) -> int:
    return _policy.idle_check(now)


def install_idle_release() -> None:
    return _policy.install_idle_release()


def __getattr__(name: str):
    if name == "mx":
        import mlx.core as mx

        return mx
    alias = {
        "_CHECK_S": "_IDLE_CHECK_S",
        "_MIN_BYTES": "_IDLE_MIN_BYTES",
        "_last_check": "_idle_last_check",
    }.get(name, name)
    if hasattr(_policy, alias):
        return getattr(_policy, alias)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
