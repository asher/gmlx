"""When a process started, from the kernel's process table.

A record that names a process by its ID names it with this time too: the
system can give the ID of a process that ended to another one, and the
start time tells the two apart.
"""
from __future__ import annotations

import struct

# struct timeval on macOS, and room for one struct kinfo_proc (648 bytes
# on arm64).
_TIMEVAL = struct.Struct("@qi")
_KINFO_PROC_MAX = 1024

__all__ = ["process_start"]


def process_start(pid: int) -> int | None:
    """When process ``pid`` started, in microseconds since the epoch, from
    the kernel's process table. None when there is no such process or the
    system cannot tell."""
    import ctypes

    try:
        sysctl = ctypes.CDLL(None, use_errno=True).sysctl
        # CTL_KERN, KERN_PROC, KERN_PROC_PID: one struct kinfo_proc, which
        # starts with the process start time as a struct timeval.
        mib = (ctypes.c_int * 4)(1, 14, 1, pid)
        buf = ctypes.create_string_buffer(_KINFO_PROC_MAX)
        size = ctypes.c_size_t(len(buf))
        if sysctl(mib, 4, buf, ctypes.byref(size), None, ctypes.c_size_t(0)) != 0:
            return None
    except (OSError, AttributeError, TypeError, OverflowError):
        return None
    if size.value < _TIMEVAL.size:
        return None                     # no such process
    seconds, micros = _TIMEVAL.unpack_from(buf.raw)
    return seconds * 1_000_000 + micros
