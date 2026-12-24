"""Kernel-side memory truth (macOS host_statistics64 and sysctl).

MLX's counters describe the process: active bytes, and a buffer cache
the allocator reuses so it reads as free from inside the process. The
kernel sees that cache as wired. Metal allocations never swap and never
enter the compressor, so a server that grows past the box's free pages
livelocks macOS into a watchdog panic while every MLX-side number still
reads healthy. This module reads the counters that actually predict
the panic: the memory not wired (free + pageable anonymous + file-backed
pages). ``reclaimable_bytes`` (free + purgeable + file-backed) remains
for readers that must not count other apps' memory, and
``free_page_waiters`` reports threads waiting on free pages for
``/v1/metrics``.

Darwin only; ``reclaimable_bytes`` returns None elsewhere or when the
struct layout fails its one-time self-check against sysctl.
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys

_log = logging.getLogger(__name__)

_PAGE = os.sysconf("SC_PAGESIZE") if hasattr(os, "sysconf") else 16384
_GB = 1 << 30


class _VMStat64(ctypes.Structure):
    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed", ctypes.c_uint64),
    ]


_HOST_VM_INFO64 = 4
_libc = None
_host = None
_disabled: str | None = None if sys.platform == "darwin" else "not darwin"

# Armed kernel floor (bytes) and internal selfcheck disable reason. Stored
# internally rather than mutating os.environ["GMLX_GOV_KERNEL_FLOOR_GB"].
_ARMED_FLOOR: float = 0.0
_FLOOR_DISABLED_REASON: str | None = None


def _bind():
    global _libc, _host
    if _libc is None:
        _libc = ctypes.CDLL(None, use_errno=True)
        _host = _libc.mach_host_self()


def snapshot() -> dict | None:
    """Raw byte counters, or None when unavailable or disabled."""
    if _disabled is not None:
        return None
    try:
        _bind()
        st = _VMStat64()
        count = ctypes.c_uint(ctypes.sizeof(_VMStat64) // 4)
        rc = _libc.host_statistics64(
            _host, _HOST_VM_INFO64, ctypes.byref(st), ctypes.byref(count)
        )
        if rc != 0:
            return None
    except Exception:
        return None
    return {
        "free": st.free_count * _PAGE,
        "inactive": st.inactive_count * _PAGE,
        "purgeable": st.purgeable_count * _PAGE,
        "speculative": st.speculative_count * _PAGE,
        "filebacked": st.external_page_count * _PAGE,
        "wired": st.wire_count * _PAGE,
        "compressor": st.compressor_page_count * _PAGE,
    }


def reclaimable_bytes() -> int | None:
    """free + purgeable + file-backed, matching live_reclaimable_bytes.

    Mach's free and file-backed counts both hold speculative pages, so
    speculative is subtracted from free so it counts once.
    """
    s = snapshot()
    if s is None:
        return None
    return s["free"] - s["speculative"] + s["purgeable"] + s["filebacked"]


_LIVE_COUNTS = (
    "vm.page_free_count",
    "vm.page_purgeable_count",
    "vm.page_pageable_external_count",
)


def _sysctl_count(name: str) -> int | None:
    """One integer sysctl, read in process, or None when it fails."""
    try:
        _bind()
        value = ctypes.c_uint64(0)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        rc = _libc.sysctlbyname(
            name.encode(),
            ctypes.byref(value),
            ctypes.byref(size),
            None,
            ctypes.c_size_t(0),
        )
    except Exception:
        return None
    if rc != 0:
        return None
    if size.value == 4:
        return value.value & 0xFFFFFFFF
    return value.value if size.value == 8 else None


def live_reclaimable_bytes() -> int | None:
    """free + purgeable + file-backed pages, read live from sysctl."""
    if sys.platform != "darwin":
        return None
    pages = 0
    for name in _LIVE_COUNTS:
        n = _sysctl_count(name)
        if n is None:
            return None
        pages += n
    return pages * _PAGE


_UNWIRED_COUNTS = (
    "vm.page_free_count",
    "vm.page_pageable_internal_count",
    "vm.page_pageable_external_count",
)


def unwired_bytes() -> int | None:
    """Pages neither wired nor holding compressed data, read live from sysctl.

    Sum of free, pageable anonymous, and file-backed pages. None off Darwin
    or when a read fails.
    """
    if sys.platform != "darwin":
        return None
    pages = 0
    for name in _UNWIRED_COUNTS:
        n = _sysctl_count(name)
        if n is None:
            return None
        pages += n
    return pages * _PAGE


def free_page_waiters() -> int | None:
    """Threads waiting on the kernel for free pages (vm.page_free_wanted)."""
    if sys.platform != "darwin":
        return None
    return _sysctl_count("vm.page_free_wanted")


def available_bytes() -> int | None:
    """free + inactive bytes, read in process without forking vm_stat."""
    s = snapshot()
    if s is None:
        return None
    return s["free"] + s["inactive"]


def wired_bytes() -> int | None:
    """System-wide wired bytes from host_statistics64, or None."""
    s = snapshot()
    return None if s is None else s["wired"]


def wired_limit_mb() -> int:
    """macOS iogpu.wired_limit_mb sysctl (0 at default or off Darwin)."""
    if sys.platform != "darwin":
        return 0
    val = _sysctl_count("iogpu.wired_limit_mb")
    return 0 if val is None else int(val)


def ram_bytes() -> float | None:
    """Physical RAM size in bytes from Metal device info, or None."""
    try:
        from gmlx.device import metal_value

        return float(metal_value("memory_size"))
    except Exception:
        return None


def kernel_floor_bytes() -> float:
    """Kernel floor on unwired memory in bytes.

    Uses GMLX_GOV_KERNEL_FLOOR_GB when set, else min(4 GB, 10% of physical
    RAM). Returns 0.0 when selfcheck disabled the floor internally.
    """
    if _FLOOR_DISABLED_REASON is not None:
        return 0.0
    raw = os.environ.get("GMLX_GOV_KERNEL_FLOOR_GB")
    if raw not in (None, ""):
        try:
            return float(raw) * 1e9
        except ValueError:
            return 4e9
    mem = ram_bytes()
    if mem is None:
        return 4e9
    return min(4e9, 0.10 * mem)


def armed_kernel_floor_bytes() -> float:
    """Floor armed after selfcheck (0 when disabled or not installed)."""
    return _ARMED_FLOOR


def _sync_governor_armed_floor(value: float) -> None:
    gov = sys.modules.get("gmlx.serve.governor")
    if gov is not None:
        gov._ARMED_FLOOR = value


def arm_kernel_floor() -> tuple[float, str]:
    """Run selfcheck and arm the kernel floor without mutating os.environ.

    Returns (armed_bytes, human_note).
    """
    global _ARMED_FLOOR, _FLOOR_DISABLED_REASON
    _FLOOR_DISABLED_REASON = None
    floor = kernel_floor_bytes()
    if floor <= 0:
        _ARMED_FLOOR = 0.0
        _sync_governor_armed_floor(0.0)
        return 0.0, "off"
    why = selfcheck()
    if why is None:
        _ARMED_FLOOR = float(floor)
        _sync_governor_armed_floor(_ARMED_FLOOR)
        return _ARMED_FLOOR, f"{floor / 1e9:.1f} GB"
    _FLOOR_DISABLED_REASON = why
    _ARMED_FLOOR = 0.0
    _sync_governor_armed_floor(0.0)
    return 0.0, f"off ({why})"


def selfcheck() -> str | None:
    """Cross-check the ctypes layout against sysctl once.

    Returns None when the sampler is trustworthy, else the disable reason.
    """
    global _disabled
    if _disabled is not None:
        return _disabled
    import time

    free_b = 0
    ref = 0
    for _ in range(5):
        s = snapshot()
        if s is None:
            _disabled = "host_statistics64 unavailable"
            return _disabled
        try:
            ref = (
                int(
                    subprocess.run(
                        ["/usr/sbin/sysctl", "-n", "vm.page_free_count"],
                        capture_output=True,
                        text=True,
                        timeout=5,
                        close_fds=False,
                    ).stdout
                )
                * _PAGE
            )
        except Exception as e:
            _disabled = f"sysctl cross-check failed: {e}"
            return _disabled
        free_b = s["free"] - s["speculative"]
        if abs(free_b - ref) <= max(2 * _GB, 0.1 * ref):
            return None
        time.sleep(0.2)
    _disabled = (
        f"vm_statistics64 layout mismatch: ctypes free "
        f"{free_b / _GB:.1f} GB vs sysctl {ref / _GB:.1f} GB"
    )
    return _disabled
