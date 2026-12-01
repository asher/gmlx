"""Pin a streaming model's every-token (non-expert) weights in RAM.

--stream-experts assumes only the routed-expert stacks stream from disk;
attention, routers, shared experts, norms and the lm head (the every-token
weights) are meant to stay resident (see the prefetch module's design
note). Nothing enforced that: they live in evictable file-backed mmap
pages, and on a box where model plus page cache exceed RAM the kernel
evicts them between uses. Each decode token then re-faults them all from
disk,
which on a large MoE saturates the SSD before the experts read a byte
(Kimi-K3: ~50 GB/token of every-token-weight page-ins vs ~7 GB of
expert misses, a hard
~9 s/token floor on a 6 GB/s NVMe).

This module makes the residency assumption true. Each shard is mapped once
(read-only, shared) and every non-expert tensor range is mlocked through
that mapping; the unified buffer cache shares physical pages across
mappings, so the runtime's own zero-copy views hit wired pages and the
only per-token disk traffic left is expert misses. Pinning runs before the
decode feeder sizes its arena, so arena auto-sizing sees the reduced
budget.

Opt-out with GMLX_PIN_WEIGHTS=0. A partial pin (wire-limit refusal mid-way)
is announced and left partial: unpinned ranges just stay cache-managed.
"""

from __future__ import annotations

import ctypes
import os
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

from gmlx.envflags import env_bool
from gmlx.stream.feeder_common import inner_pages

# Every-token set = everything the expert prefetcher does not stream
# (keep the two definitions in lockstep via the shared regex).
from .prefetch import _EXPS_RE

_PAGE = os.sysconf("SC_PAGESIZE") if hasattr(os, "sysconf") else 16384
_MAP_FAILED = ctypes.c_void_p(-1).value

# Parallel first-touch: mlock faults its range in synchronously, and a
# single call runs at one thread's demand-fault bandwidth. Chunked across
# a pool the initial pin runs at sequential-read speed instead.
_CHUNK = 256 << 20
_WORKERS = 8

# Refuse a pin that would leave the box no working room: wired
# every-token weights + decode arena + KV + anon must fit under RAM with margin.
_MAX_FRACTION = 0.6


# Wire types the load pipeline may convert. Quantized tensors keep their
# wire bytes, so the runtime views them in place and the pin is right.
_FLOAT_WIRE = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}
_MIN_CAST_BYTES = 64 << 20


def _held_float_arrays(model):
    """``element count -> total bytes`` over the model's float parameters."""
    import mlx.core as mx

    def walk(node):
        if isinstance(node, dict):
            for v in node.values():
                yield from walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                yield from walk(v)
        elif isinstance(node, mx.array):
            yield node

    out: dict[int, int] = {}
    for arr in walk(model.parameters()):
        if not mx.issubdtype(arr.dtype, mx.floating):
            continue
        out[arr.size] = out.get(arr.size, 0) + arr.nbytes
    return out


class CastCopies(NamedTuple):
    """``names``: wire tensors the runtime replaced with converted arrays.
    ``dead_bytes``: wire bytes they hold over what the copies weigh."""

    names: frozenset[str]
    dead_bytes: int


def cast_copies(model, gguf_path: str | None) -> CastCopies:
    """Non-expert tensors the runtime reads from a converted copy.

    The pin wires wire bytes so the runtime's zero-copy views hit wired
    pages. A tensor the load pipeline converts has no such view: an F32 lm
    head becomes its own bf16 array, and wiring the F32 range holds bytes
    nothing reads again - on a streaming model, at the arena's expense.

    Matched on element count and width rather than tensor names, so it
    holds for any architecture and for a head under any name, tied or not:
    a float wire tensor whose same-sized float parameters weigh less in
    total than the wire does was converted on the way in.
    """
    none = CastCopies(frozenset(), 0)
    if model is None or gguf_path is None:
        return none
    if not env_bool("GMLX_PIN_CAST_EXCLUDE", True):
        return none
    try:
        from gmlx.load.headerscan import scan_gguf

        tensors = scan_gguf(gguf_path).tensors
        held = _held_float_arrays(model)
    except Exception:
        return none
    wire: dict[int, int] = {}
    cand: dict[int, list] = {}
    for t in tensors:
        width = _FLOAT_WIRE.get(getattr(t, "type_name", None))
        if width is None or _EXPS_RE.fullmatch(t.name):
            continue
        n = t.nbytes // width
        wire[n] = wire.get(n, 0) + t.nbytes
        cand.setdefault(n, []).append(t)
    out, dead = set(), 0
    for n, tot in wire.items():
        if n not in held or held[n] >= tot:
            continue
        # Tiny tensors are not worth the risk of a size collision.
        hit = [t for t in cand[n] if t.nbytes >= _MIN_CAST_BYTES]
        if not hit:
            continue
        out.update(t.name for t in hit)
        dead += max(0, sum(t.nbytes for t in hit) - held[n])
    return CastCopies(frozenset(out), dead)


# Set by a post-load fusion on the module it ran on: the weight paths of
# the members it superseded (deepseek_v4.install_gemv_row_fusion).
FUSED_MEMBERS_ATTR = "_gmlx_fused_members"


def fused_members(model, gguf_path: str | None) -> frozenset[str]:
    """Wire tensors a post-load fusion replaced with a new buffer.

    A row fusion copies each pair into one buffer and rebinds the members
    as views of it, so nothing reads the members' wire bytes again. Pinned,
    they stay wired beside the copy. Returns the GGUF names of the recorded
    members, matched through the remap (the name each one loaded from);
    empty when nothing was fused or the file cannot be read."""
    if model is None or gguf_path is None:
        return frozenset()
    from gmlx.stream.installs import wrapper_chain

    paths = next((getattr(m, FUSED_MEMBERS_ATTR) for m in wrapper_chain(model)
                  if getattr(m, FUSED_MEMBERS_ATTR, None)), None)
    if not paths:
        return frozenset()
    try:
        from gmlx.load.headerscan import scan_gguf
        from gmlx.load.preflight import find_split_shards
        from gmlx.load.remap import parse_gguf_name

        shards = find_split_shards(gguf_path)
        arch = scan_gguf(shards[0], include_tensors=False,
                         array_limit=0).kv.get("general.architecture")
        out = set()
        for path in shards:
            for t in scan_gguf(path, array_limit=0).tensors:
                if parse_gguf_name(arch, t.name).hf_name in paths:
                    out.add(t.name)
    except Exception:
        return frozenset()
    return frozenset(out)


def pin_exclusions(model, gguf_path: str | None) -> CastCopies:
    """The every-token tensors the streaming pin leaves unwired, and the
    dead wire bytes the arena sizer stops charging. Declared streamable
    tables stay evictable (mlocking them starves the expert page cache),
    and one held in memory as its bytes has no view left on the file;
    cast tensors and the members of a row-fused pair have none either."""
    from gmlx.stream.table_stream import streamable_tables_for

    casts = cast_copies(model, gguf_path)
    tables = frozenset(t.gguf_name for t, _ in
                       streamable_tables_for(model, include_in_ram=True))
    return CastCopies(
        tables | casts.names | fused_members(model, gguf_path),
        casts.dead_bytes)


def _libc():
    lc = ctypes.CDLL(None, use_errno=True)
    lc.mmap.restype = ctypes.c_void_p
    lc.mmap.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int64,
    ]
    lc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lc.munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    return lc


def every_token_ranges(
    gguf_path: str, exclude_names: frozenset[str] | set[str] = frozenset(),
) -> dict[str, list[tuple[int, int]]]:
    """``shard_path -> [(offset, nbytes), ...]``: merged, page-aligned byte
    ranges of every non-expert tensor. Headers and metadata are read once
    at load and stay unpinned.

    ``exclude_names``: exact tensor names to leave out of the pin set on
    top of the expert regex - the declared streamable lookup tables
    (gmlx.stream.table_stream) when one is streamed alongside expert
    streaming. A streamed table must stay evictable; mlocking it wires it
    for good, and no GPU-stream guard can catch an mlock."""
    from gmlx.load.headerscan import scan_gguf
    from gmlx.load.preflight import find_split_shards

    out: dict[str, list[tuple[int, int]]] = {}
    for path in find_split_shards(gguf_path):
        scan = scan_gguf(path, array_limit=0)
        raw = []
        for t in scan.tensors:
            if _EXPS_RE.fullmatch(t.name):
                continue
            if t.name in exclude_names:
                continue
            start = scan.data_offset + t.offset
            raw.append((start, start + t.nbytes))
        raw.sort()
        merged: list[list[int]] = []
        for a, b in raw:
            a &= ~(_PAGE - 1)
            b = (b + _PAGE - 1) & ~(_PAGE - 1)
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        out[path] = [(a, b - a) for a, b in merged]
    return out


class WeightsPin:
    """One model's pinned every-token weights: per-shard mappings plus their mlocked
    ranges. ``close()`` (or GC) unlocks and unmaps."""

    def __init__(self, ranges: dict[str, list[tuple[int, int]]]):
        self._libc = _libc()
        self._maps: list[tuple[int, int]] = []  # (base, map_len)
        self._locked: list[tuple[int, int]] = []  # (addr, len)
        self.total_bytes = sum(n for r in ranges.values() for _, n in r)
        self.pinned_bytes = 0
        self._refused = False
        tasks: list[tuple[int, int]] = []
        try:
            for path, rs in ranges.items():
                size = os.stat(path).st_size
                fd = os.open(path, os.O_RDONLY)
                try:
                    base = self._libc.mmap(None, size, 0x1, 0x1, fd, 0)
                finally:
                    os.close(fd)
                if base is None or base == _MAP_FAILED:
                    raise OSError(
                        ctypes.get_errno(), f"mmap failed for {path}")
                self._maps.append((base, size))
                for off, n in rs:
                    for c in range(0, n, _CHUNK):
                        tasks.append((base + off + c, min(_CHUNK, n - c)))
            with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
                for (addr, n), ok in zip(
                        tasks, pool.map(self._lock_one, tasks)):
                    if ok:
                        self._locked.append((addr, n))
                        self.pinned_bytes += n
                    else:
                        self._refused = True
        except BaseException:
            self.close()
            raise

    def _lock_one(self, task: tuple[int, int]) -> bool:
        if self._refused:  # first refusal stops the rest (wire limit hit)
            return False
        addr, n = task
        # A fork copies Metal-mapped pages before the exec; the child
        # never needs the weights. Whole pages only: a page shared with
        # other data would vanish from the child before its exec.
        start, end = inner_pages(addr, n)
        if end > start:
            self._libc.minherit(
                ctypes.c_void_p(start), ctypes.c_size_t(end - start), 2)
        return self._libc.mlock(ctypes.c_void_p(addr), n) == 0

    def close(self) -> None:
        lc = getattr(self, "_libc", None)
        if lc is None:
            return
        for addr, n in self._locked:
            lc.munlock(ctypes.c_void_p(addr), n)
        self._locked = []
        for base, n in self._maps:
            lc.munmap(ctypes.c_void_p(base), n)
        self._maps = []

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: S110 - GC-time cleanup must never raise
            pass


def maybe_pin_weights(
    gguf_path: str | None,
    exclude_names: frozenset[str] | set[str] = frozenset(),
    reserved_bytes: int = 0,
) -> WeightsPin | None:
    """A WeightsPin over the model's non-expert ranges, or None with a printed
    reason. Called only for streaming-mode installs. ``exclude_names``:
    streamed lookup-table tensors to keep out of the pin set (see
    every_token_ranges). ``reserved_bytes``: wired bytes another live
    streaming install already holds (``gmlx.stream.installs``), charged
    against the RAM fraction below - mlock has no backpressure, so a second
    pin that ignores the first wires the two together past what the machine
    has, and wired pages are the one kind jetsam cannot take back."""
    if gguf_path is None:
        return None
    if not env_bool("GMLX_PIN_WEIGHTS", True):
        print("[stream] weight pin off (GMLX_PIN_WEIGHTS=0); every-token "
              "weights stay cache-managed")
        return None
    try:
        ranges = every_token_ranges(gguf_path, exclude_names=exclude_names)
        total = sum(n for rs in ranges.values() for _, n in rs)
        try:
            ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGESIZE")
        except (ValueError, OSError):
            ram = 0
        if ram and total + reserved_bytes > _MAX_FRACTION * ram:
            held = (
                "" if not reserved_bytes else
                f" on top of {reserved_bytes / 1e9:.1f} GB another live "
                "streaming install already holds")
            print(
                f"[stream] weight pin skipped: every-token weights "
                f"({total / 1e9:.1f} GB){held} exceed "
                f"{int(_MAX_FRACTION * 100)}% of RAM ({ram / 1e9:.0f} GB); "
                "staying cache-managed")
            return None
        pin = WeightsPin(ranges)
        if pin._refused:
            print(
                f"[stream] weight pin partial: wired "
                f"{pin.pinned_bytes / 1e9:.1f} of {pin.total_bytes / 1e9:.1f} "
                "GB (mlock refused); the rest stays cache-managed")
        else:
            print(
                f"[stream] every-token weights pinned: "
                f"{pin.pinned_bytes / 1e9:.1f} GB wired "
                "(GMLX_PIN_WEIGHTS=0 disables)")
        return pin
    except Exception as e:
        print(f"[stream] weight pin unavailable ({e}); every-token weights "
              "stay cache-managed")
        return None
