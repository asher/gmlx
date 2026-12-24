"""Compatibility shim; kernel VM readings now live in ``gmlx.memory.kernel``."""

from __future__ import annotations

from gmlx.memory import kernel as _kernel
from gmlx.memory.kernel import (
    _GB,
    _HOST_VM_INFO64,
    _LIVE_COUNTS,
    _PAGE,
    _UNWIRED_COUNTS,
    _VMStat64,
    _bind,
    _sysctl_count,
)


def snapshot():
    return _kernel.snapshot()


def wired_bytes():
    return _kernel.wired_bytes()


def reclaimable_bytes():
    return _kernel.reclaimable_bytes()


def live_reclaimable_bytes():
    return _kernel.live_reclaimable_bytes()


def available_bytes():
    return _kernel.available_bytes()


def unwired_bytes():
    return _kernel.unwired_bytes()


def free_page_waiters():
    return _kernel.free_page_waiters()


def selfcheck():
    return _kernel.selfcheck()


__all__ = [
    "_GB",
    "_HOST_VM_INFO64",
    "_LIVE_COUNTS",
    "_PAGE",
    "_UNWIRED_COUNTS",
    "_VMStat64",
    "_bind",
    "_sysctl_count",
    "available_bytes",
    "free_page_waiters",
    "live_reclaimable_bytes",
    "reclaimable_bytes",
    "selfcheck",
    "snapshot",
    "unwired_bytes",
    "wired_bytes",
]


def __getattr__(name: str):
    return getattr(_kernel, name)
