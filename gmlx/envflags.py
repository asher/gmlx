"""Tolerant numeric parsing for GMLX_* environment flags.

A malformed value (``GMLX_WALK_PROFILE=yes``) must degrade to the
default, not crash an import or a serve boot with a bare ValueError.
"""
from __future__ import annotations

import contextlib
import os
import threading
import warnings

_THREAD_ENV = threading.local()


@contextlib.contextmanager
def thread_env(overlay):
    """Apply per-thread environment overrides without mutating ``os.environ``."""
    if not overlay:
        yield
        return
    prev = getattr(_THREAD_ENV, "env", None)
    merged = dict(prev) if prev else {}
    merged.update({k: str(v) for k, v in overlay.items()})
    _THREAD_ENV.env = merged
    try:
        yield
    finally:
        _THREAD_ENV.env = prev


def env_int(name: str, default: int) -> int:
    raw = env_value(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    raw = env_value(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def env_choice(name: str, default: str, choices: tuple[str, ...]) -> str:
    raw = env_value(name)
    val = (default if raw is None else raw).strip().lower()
    return val if val in choices else default


_BOOL_TRUE = frozenset(("1", "true", "yes", "on"))
_BOOL_FALSE = frozenset(("0", "false", "no", "off", ""))


def env_value(name: str, overlay=None) -> str | None:
    """The variable's value, from a per-model ``overlay`` mapping first
    (the env window a serve build applies), then thread-local overrides,
    else from ``os.environ``."""
    if overlay and name in overlay:
        return str(overlay[name])
    tl = getattr(_THREAD_ENV, "env", None)
    if tl and name in tl:
        return str(tl[name])
    return os.environ.get(name)


def env_bool(name: str, default: bool, overlay=None) -> bool:
    raw = env_value(name, overlay)
    if raw is None:
        return default
    val = raw.strip().lower()
    if val in _BOOL_TRUE:
        return True
    if val in _BOOL_FALSE:
        return False
    return default


def env_auto_bool(name: str) -> bool | None:
    """True for a true word, False for a false word other than the empty
    string, None (the caller's auto) when unset, empty or ``auto``. Any
    other value warns and gives None."""
    raw = env_value(name) or ""
    val = raw.strip().lower()
    if val in _BOOL_TRUE:
        return True
    if val and val in _BOOL_FALSE:
        return False
    if val not in ("", "auto"):
        warnings.warn(f"{name}={raw!r} is not 0, 1 or auto; using auto",
                      stacklevel=2)
    return None


def env_switch(name: str, choices: tuple[str, ...], default: str = "1") -> str:
    """A switch that is on, off or one of ``choices``: ``"1"`` for a true
    word, ``"0"`` for a false word, a choice as it is, and ``default`` when
    the variable is not set. Any other value warns and gives ``default``."""
    raw = env_value(name)
    if raw is None:
        return default
    val = raw.strip().lower()
    if val in _BOOL_TRUE:
        return "1"
    if val in _BOOL_FALSE:
        return "0"
    if val in choices:
        return val
    warnings.warn(f"{name}={raw!r} is not 0, 1 or one of "
                  f"{', '.join(choices)}; using {default}", stacklevel=2)
    return default
