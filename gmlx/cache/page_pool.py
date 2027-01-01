"""Paged KV cache pool: slab extents, page table, spans, and lifecycle.

One PagePool per attention tier manages fixed-size pages across paged attention
layers (dense full-attention and/or sliding-window tiers sharing one unified
idle budget). A live request holds a RowLease over pages in one contiguous run
(or split runs under fragmentation); retirement and APC entries keep reference-
counted PageSpan and PagedBlockHandle holders over the same physical pages with
zero copy.

Gated behind GMLX_KV_PAGED=dense|window|kv8|kvarn|latent|qsa|all. When unset or
off, no PagePool is created and dense cache paths run unchanged.
"""

from __future__ import annotations

import collections
import itertools
import logging
import math
import struct
import threading
import weakref
from typing import Any, Callable, Sequence

import mlx.core as mx

from gmlx.envflags import env_bool, env_value

_log = logging.getLogger(__name__)
_LEASE_HOLDER_SEQ = itertools.count(1)
_POOL_UID_SEQ = itertools.count(1)


def _holder_key(holder: Any) -> int:
    """Stable holder key: monotonic negative int for RowLease (immune to
    Python id() reuse after GC), id(holder) for long-lived span/block holders."""
    if isinstance(holder, RowLease):
        return holder._holder_key
    return id(holder)

# Physical page id encoding: (extent_id << 20) | slot; -1 is unmapped.
MAX_EXTENTS = 16
EXTENT_SHIFT = 20
SLOT_MASK = (1 << EXTENT_SHIFT) - 1
UNMAPPED_PAGE = -1

# MLX strided-view ceiling: each stream region in one slab must hold at most
# 2^31 - 1 elements of its dtype.
REGION_MAX_ELEMS = (1 << 31) - 1

# Slab alignment in bytes (satisfies 64-byte direct-replay alignment and
# 8-byte uint64 slab element divisibility).
REGION_ALIGN_BYTES = 64

# Synchronous allocator-refusal RuntimeError markers from MLX / Metal.
# Command-buffer execution errors (timeouts, page faults, or async
# kIOGPUCommandBufferCallbackErrorOutOfMemory) spoil prior queued GPU work
# and must propagate unchanged to tick_guard rather than being swallowed or
# reclassified as a synchronous allocator refusal.
_METAL_OOM_MARKS = (
    "metal::malloc",
    "Insufficient Memory",
    "Attempting to allocate",
)

_GPU_FAULT_MARKS = (
    "Command buffer execution failed",
    "kIOGPUCommand",
)


def _is_allocator_oom(exc: BaseException) -> bool:
    """True only for synchronous memory-allocation refusals, never for
    command-buffer execution faults or command-buffer OOMs."""
    if isinstance(exc, MemoryError):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    msg = str(exc)
    if any(m in msg for m in _GPU_FAULT_MARKS):
        return False
    return any(m in msg for m in _METAL_OOM_MARKS)

# Page states.
PAGE_FREE = 0
PAGE_LIVE = 1
PAGE_QUARANTINE = 2

# Policy constants (page sizing, idle budget, contiguous-run rules).
DEFAULT_PAGE_SIZE = 256
SMALL_PAGE_SIZE = 128
SMALL_PAGE_THRESHOLD_BYTES = 100_000
DEFAULT_TABLE_ROWS = 128
IDLE_BUDGET_FRACTION = 0.65
SOFT_TAIL_MAX_PAGES = 32
SMALL_ADMIT_FRAC = 0.25


class PagePoolOutOfMemoryError(RuntimeError):
    """Raised when PagePool cannot allocate pages (real Metal/host allocator
    refusal or structural pool capacity limit). Recognized by
    tick_guard.is_memory_error and is_allocator_refusal."""


class PagePoolCapacityLimitError(PagePoolOutOfMemoryError):
    """Raised when a PagePool hits a fixed structural slot limit while host RAM
    is not exhausted: all MAX_EXTENTS extent slots occupied, all max_rows table
    rows occupied, or a row exceeding max_pages_per_row (context_length).

    Subclasses PagePoolOutOfMemoryError so existing OOM callers still catch it,
    while allowing tick_guard to isolate the affected row(s) onto dense replay
    instead of treating a structural pool-table cap as a fatal RAM OOM."""


class PagePoolContextLimitError(PagePoolCapacityLimitError, ValueError):
    """Raised when a row exceeds a PagePool's fixed page-table width
    (``max_pages_per_row * page_size``). Subclasses both
    ``PagePoolCapacityLimitError`` (so ``tick_guard`` isolates and requeues the
    row dense without crashing sibling requests) and ``ValueError``."""


def paged_kv_modes(env: dict[str, Any] | None = None) -> frozenset[str]:
    """Return the set of enabled GMLX_KV_PAGED modes (empty when off)."""
    raw = env_value("GMLX_KV_PAGED", env)
    if not raw:
        return frozenset()
    val = raw.strip().lower()
    if val in ("0", "false", "no", "off", "none"):
        return frozenset()
    if val in ("1", "true", "yes", "on"):
        return frozenset(("dense",))
    modes: set[str] = set()
    for part in val.split(","):
        p = part.strip()
        if not p or p in ("0", "false", "no", "off"):
            continue
        if p in ("1", "true", "yes", "on"):
            modes.add("dense")
        elif p == "all":
            modes.update(("dense", "window", "kv8", "kvarn", "latent", "qsa"))
        else:
            modes.add(p)
    return frozenset(modes)


def paged_dense_enabled(env: dict[str, Any] | None = None) -> bool:
    """True when GMLX_KV_PAGED enables dense full-attention paging."""
    return "dense" in paged_kv_modes(env)


def paged_window_enabled(env: dict[str, Any] | None = None) -> bool:
    """True when GMLX_KV_PAGED enables sliding-window paging."""
    return "window" in paged_kv_modes(env)


def paged_kv8_enabled(env: dict[str, Any] | None = None) -> bool:
    """True when GMLX_KV_PAGED enables uniform affine quantized KV paging."""
    return "kv8" in paged_kv_modes(env)


def paged_kvarn_enabled(env: dict[str, Any] | None = None) -> bool:
    """True when GMLX_KV_PAGED enables KVarN sealed-record KV paging."""
    return "kvarn" in paged_kv_modes(env)


def paged_latent_enabled(env: dict[str, Any] | None = None) -> bool:
    """True when GMLX_KV_PAGED enables MLA latent and indexer-key paging."""
    return "latent" in paged_kv_modes(env)


def paged_qsa_enabled(env: dict[str, Any] | None = None) -> bool:
    """True when GMLX_KV_PAGED enables QSA sparse attention paging."""
    return "qsa" in paged_kv_modes(env)


def paged_any_enabled(env: dict[str, Any] | None = None) -> bool:
    """True when GMLX_KV_PAGED enables any paged KV pool mode."""
    return bool(
        paged_kv_modes(env) & {"dense", "window", "kv8", "kvarn", "latent", "qsa"}
    )


def iter_pools(kv_pool: Any) -> tuple["PagePool", ...]:
    """Yield every distinct PagePool attached to a served model
    (dense, window, kvarn, and/or qsa)."""
    if kv_pool is None:
        return ()
    out: list[PagePool] = []
    seen: set[int] = set()
    for p in (
        kv_pool,
        getattr(kv_pool, "window_pool", None),
        getattr(kv_pool, "kvarn_pool", None),
        getattr(kv_pool, "qsa_pool", None),
    ):
        if p is not None and id(p) not in seen:
            seen.add(id(p))
            out.append(p)
    return tuple(out)


def pool_for_kind(kv_pool: Any, kind: str) -> "PagePool | None":
    """Return the attached PagePool with ``pool_kind == kind``, or None."""
    for p in iter_pools(kv_pool):
        if getattr(p, "pool_kind", "dense") == kind:
            return p
    return None


def paged_audit_enabled() -> bool:
    """True when GMLX_KV_PAGED_AUDIT=1 enables NaN-fill and leak audits."""
    return env_bool("GMLX_KV_PAGED_AUDIT", False)


def paged_hit_policy_override(env: dict[str, Any] | None = None) -> str | None:
    """Read optional GMLX_KV_PAGED_HIT_POLICY override ('copy', 'map', or None)."""
    raw = env_value("GMLX_KV_PAGED_HIT_POLICY", env)
    if not raw:
        return None
    val = raw.strip().lower()
    if val in ("copy", "map"):
        return val
    return None


def resolve_prefix_hit_policy(
    route: str = "single_run",
    *,
    head_dim: int = 0,
    page_size: int = DEFAULT_PAGE_SIZE,
    suffix_len: int = 0,
    kq_batch_ops: bool = False,
    env: dict[str, Any] | None = None,
) -> str:
    """Per-route prefix-hit policy for non-adoptable hits: 'copy' or 'map'.

    'copy' copies the matched prefix into a fresh contiguous run (single-run
    slab-view reads). 'map' maps full shared prefix pages zero-copy into the
    row's page table and copies only the sub-page tail (< P tokens), reading
    through pool SDPA kernels.

    GMLX_KV_PAGED_HIT_POLICY=copy|map overrides the route decision for A/Bs.
    """
    if not kq_batch_ops:
        return "copy"
    override = paged_hit_policy_override(env)
    if override is not None:
        return override
    # Pool SDPA requires head_dim in {64, 128, 256, 512, 576} (0 means unbound yet;
    # 576 is MLA [latent(512)|k_pe(64)] served by sdpa_sparse_decode_pool).
    if head_dim and head_dim not in (64, 128, 256, 512, 576):
        return "copy"
    rt = (route or "single_run").strip().lower()
    if rt == "prefill_stock":
        # Stock SDPA prefill over a long suffix prefers one contiguous copy.
        return "copy" if int(suffix_len) > 64 else "map"
    if rt in ("batch", "branch"):
        # Multi-row warm / branching hits map full shared prefix pages zero-copy
        # to eliminate B-way prefix duplication and share L2/SLC lines.
        return "map"
    # Default lone single-run route keeps a contiguous copy for single-run view parity.
    del page_size
    return "copy"


def choose_page_size(
    per_token_bytes: float, override: int | None = None
) -> int:
    """Choose page size P (128 or 256) from per-token KV size.

    Models above 100 KB/token use P = 128; all other models default to 256.
    """
    if override is not None:
        p = int(override)
        if p <= 0 or p % 128 != 0:
            raise ValueError(
                f"page_size must be a positive multiple of 128, got {p}"
            )
        return p
    if per_token_bytes > SMALL_PAGE_THRESHOLD_BYTES:
        return SMALL_PAGE_SIZE
    return DEFAULT_PAGE_SIZE


def encode_page_id(extent_id: int, slot: int) -> int:
    return (int(extent_id) << EXTENT_SHIFT) | int(slot)


def decode_page_id(page_id: int) -> tuple[int, int]:
    pid = int(page_id)
    return pid >> EXTENT_SHIFT, pid & SLOT_MASK


def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _next_pow2(n: int) -> int:
    n = max(1, int(n))
    return 1 << (n - 1).bit_length()


def _dtype_itemsize(dtype: Any) -> int:
    sz = getattr(dtype, "size", None)
    if sz is not None:
        return int(sz)
    return int(mx.zeros((1,), dtype=dtype).itemsize)


def owned_copy(x: mx.array) -> mx.array:
    """Force an owned buffer copy even when ``x`` is already row-contiguous
    (for example heads == 1 MQA or full-extent slab views)."""
    return mx.contiguous(mx.array(x, dtype=x.dtype))


def _kq_module():
    import mlx_kquant as kq

    return kq


def compute_soft_tail_pages(
    prompt_pages: int, max_tokens: int, page_size: int
) -> int:
    """Bounded soft tail: min(ceil(max_tokens / P) + 1, max(2, prompt_pages), 32)."""
    p_pages = max(1, int(prompt_pages))
    mt = max(0, int(max_tokens))
    need = (mt + page_size - 1) // page_size + 1 if mt > 0 else 2
    return min(need, max(2, p_pages), SOFT_TAIL_MAX_PAGES)


def compute_extent_schedule(
    budget_pages: int, max_pages_by_ceiling: int
) -> list[int]:
    """Compute the 16-entry extent size schedule (in pages), floor 1, ceiling-clamped."""
    bp = max(1, int(budget_pages))
    ceil_p = max(1, int(max_pages_by_ceiling))
    cap = min(_next_pow2(max(1, bp // 8)), ceil_p)
    cap = max(1, cap)
    divs = (32, 32, 16, 8, 4, 2)
    sched = [max(1, cap // d) for d in divs]
    while len(sched) < MAX_EXTENTS:
        sched.append(cap)
    return sched


def _stream_region_bytes(stream: Any, num_pages: int, page_size: int) -> int:
    rows = (int(num_pages) * int(page_size)) // int(stream.tokens_per_row)
    item = _dtype_itemsize(stream.dtype)
    raw = int(stream.heads) * rows * int(stream.width) * item
    return _align_up(raw, REGION_ALIGN_BYTES)


def _stream_max_pages(stream: Any, page_size: int) -> int:
    rows_per_page = int(page_size) // int(stream.tokens_per_row)
    elems_per_page = int(stream.heads) * rows_per_page * int(stream.width)
    if elems_per_page <= 0:
        return SLOT_MASK
    return max(1, REGION_MAX_ELEMS // elems_per_page)


class Extent:
    """One extent of slabs across all paged layers of a PagePool."""

    __slots__ = (
        "extent_id",
        "num_pages",
        "slabs",
        "region_offsets",
        "slab_bytes",
        "total_bytes",
        "refcount",
        "fill_mark",
        "owner",
        "live_readers",
        "shared_bound",
        "generation",
        "state",
        "last_stream",
    )

    def __init__(self, extent_id: int, num_pages: int, num_layers: int) -> None:
        self.extent_id = int(extent_id)
        self.num_pages = int(num_pages)
        self.slabs: list[mx.array | None] = [None] * num_layers
        self.region_offsets: list[list[int]] = [[] for _ in range(num_layers)]
        self.slab_bytes: list[int] = [0] * num_layers
        self.total_bytes = 0
        n = self.num_pages
        self.refcount: list[int] = [0] * n
        self.fill_mark: list[int] = [0] * n
        self.owner: list[Any] = [None] * n
        self.live_readers: list[int] = [0] * n
        self.shared_bound: list[int] = [0] * n
        self.generation: list[int] = [0] * n
        self.state: list[int] = [PAGE_FREE] * n
        self.last_stream: list[Any] = [None] * n

    def is_empty(self) -> bool:
        return all(s == PAGE_FREE for s in self.state)

    def owner_of(self, slot: int) -> Any:
        ref = self.owner[slot]
        return None if ref is None else ref()

    def set_owner(self, slot: int, lease: Any) -> None:
        self.owner[slot] = None if lease is None else weakref.ref(lease)

    def has_live_rows(self) -> bool:
        return any(
            self.owner_of(i) is not None or self.live_readers[i] > 0
            for i in range(self.num_pages)
        )

    def live_page_count(self) -> int:
        return sum(1 for s in self.state if s == PAGE_LIVE)

    def free_page_count(self) -> int:
        return sum(1 for s in self.state if s == PAGE_FREE)

    def free_runs(self) -> list[tuple[int, int]]:
        """Return contiguous (start_slot, length) runs of PAGE_FREE slots."""
        runs: list[tuple[int, int]] = []
        st = self.state
        n = self.num_pages
        i = 0
        while i < n:
            if st[i] != PAGE_FREE:
                i += 1
                continue
            j = i + 1
            while j < n and st[j] == PAGE_FREE:
                j += 1
            runs.append((i, j - i))
            i = j
        return runs


class PageSpan:
    """Reference-counted span of pages shared by APC/L0/disk holders.

    Supports both primary holder refs (one per attached holder or LayerPageSpan)
    and transient external pins (for example pinning an L0 span from lookup to
    restore so concurrent eviction cannot release its pages before restore).
    """

    __slots__ = (
        "pool",
        "pages",
        "length",
        "soft_tail",
        "salted_page_hashes",
        "layout_sig",
        "layer_indices",
        "window_start_pos",
        "window_offset",
        "window_size",
        "valid_start_pos",
        "_layer_valid_start_pos",
        "_holder_refs",
        "_pins",
        "_released",
        "_soft_tail_released",
        "_lock",
        "__weakref__",
    )

    def __init__(
        self,
        pool: "PagePool",
        pages: list[int],
        length: int,
        *,
        soft_tail: list[int] | None = None,
        salted_page_hashes: tuple[int, ...] | None = None,
        layout_sig: tuple[Any, ...] = (),
        layer_indices: Sequence[int] | None = None,
        holder_refs: int = 1,
        window_start_pos: int = 0,
        window_offset: int = 0,
        window_size: int = 0,
        valid_start_pos: int = 0,
        layer_valid_start_pos: dict[int, int] | None = None,
    ) -> None:
        self.pool = pool
        self.pages: list[int] = list(pages)
        self.length = int(length)
        self.soft_tail: list[int] = list(soft_tail) if soft_tail else []
        self.salted_page_hashes = (
            tuple(int(h) for h in salted_page_hashes)
            if salted_page_hashes is not None
            else None
        )
        self.layout_sig = tuple(layout_sig)
        self.layer_indices: tuple[int, ...] | None = (
            tuple(int(i) for i in layer_indices)
            if layer_indices is not None
            else None
        )
        self.window_start_pos = max(0, int(window_start_pos))
        self.window_offset = (
            int(window_offset)
            if window_offset > 0
            else self.window_start_pos + self.length
        )
        self.window_size = max(0, int(window_size))
        self.valid_start_pos = max(self.window_start_pos, int(valid_start_pos))
        self._layer_valid_start_pos: dict[int, int] | None = (
            {int(k): max(self.valid_start_pos, int(v)) for k, v in layer_valid_start_pos.items()}
            if layer_valid_start_pos
            else None
        )
        self._holder_refs = max(1, int(holder_refs))
        self._pins = 0
        self._released = False
        self._soft_tail_released = False
        self._lock = threading.Lock()

    @property
    def is_released(self) -> bool:
        return self._released

    @property
    def nbytes(self) -> int:
        if self._released:
            return 0
        return len(self.pages) * self.pool.bytes_per_page

    def layer_nbytes(self, layer_idx: int) -> int:
        if self._released:
            return 0
        return len(self.pages) * self.pool.layer_bytes_per_page(layer_idx)

    def is_contiguous(self) -> bool:
        if not self.pages:
            return True
        e0, s0 = decode_page_id(self.pages[0])
        for i, pid in enumerate(self.pages):
            e, s = decode_page_id(pid)
            if e != e0 or s != s0 + i:
                return False
        return True

    def page_bound(self, logical_idx: int) -> int:
        """Valid row bound (1..P) this span holds on logical page ``logical_idx``."""
        p = self.pool.page_size
        rem = self.length - logical_idx * p
        if rem <= 0:
            return 0
        return min(p, rem)

    def add_holder_ref(self) -> None:
        with self._lock:
            if self._released:
                raise RuntimeError("cannot add holder ref to released PageSpan")
            self._holder_refs += 1

    def pin(self) -> bool:
        """Pin this span against eviction/release until matching unpin().

        Returns False if the span was already released.
        """
        with self._lock:
            if self._released:
                return False
            self._pins += 1
            return True

    def unpin(self) -> None:
        """Release one pin; if all holder refs were dropped, free pages now."""
        should_free = False
        with self._lock:
            if self._pins > 0:
                self._pins -= 1
            if self._holder_refs <= 0 and self._pins == 0 and not self._released:
                self._released = True
                should_free = True
        if should_free:
            self.pool._release_span_threadsafe(self)

    def release(self, *, _direct: bool = False) -> None:
        """Release one holder reference (idempotent once all refs drop)."""
        should_free = False
        dropped_ref = False
        with self._lock:
            if self._released:
                return
            if self._holder_refs > 0:
                self._holder_refs -= 1
                dropped_ref = True
            if self._holder_refs <= 0 and self._pins == 0:
                self._released = True
                should_free = True
        if dropped_ref:
            with self.pool._lock:
                self.pool._span_release_seq += 1
        if should_free:
            if _direct:
                self.pool._release_span_pages(self)
            else:
                self.pool._release_span_threadsafe(self)

    def rebind_page(self, old_pid: int, new_pid: int) -> None:
        """Update page references in place during idle compaction."""
        for i, pid in enumerate(self.pages):
            if pid == old_pid:
                self.pages[i] = new_pid
        for i, pid in enumerate(self.soft_tail):
            if pid == old_pid:
                self.soft_tail[i] = new_pid

    def layer_valid_start_pos(self, layer_idx: int) -> int:
        if self._layer_valid_start_pos is None:
            return self.valid_start_pos
        return max(
            self.valid_start_pos,
            int(self._layer_valid_start_pos.get(int(layer_idx), 0)),
        )

    def materialize_streams(
        self,
        layer_idx: int,
        *,
        max_size: int = 0,
        stream_indices: Sequence[int] | None = None,
    ) -> tuple[tuple[mx.array, ...], int]:
        """Gather raw per-stream arrays and logical offset for one layer."""
        if self._released:
            raise RuntimeError("cannot materialize a released PageSpan")
        if self.window_size > 0:
            eff_w = (
                min(self.window_size, int(max_size))
                if int(max_size) > 0
                else self.window_size
            )
            win_len = min(self.length, eff_w)
            valid_local = max(
                0,
                int(self.layer_valid_start_pos(layer_idx))
                - int(self.window_start_pos),
            )
            start = max(valid_local, self.length - win_len)
            take = max(0, self.length - start)
            parts = self.pool.gather_pages_layer(
                layer_idx,
                self.pages,
                start,
                take,
                stream_indices=stream_indices,
            )
            return parts, self.window_offset
        parts = self.pool.gather_pages_layer(
            layer_idx,
            self.pages,
            0,
            self.length,
            stream_indices=stream_indices,
        )
        return parts, self.length

    def materialize_layer(
        self,
        layer_idx: int,
        *,
        max_size: int = 0,
        v_dtype: Any = None,
        v_heads: int | None = None,
    ) -> tuple[Any, Any, int]:
        """Gather (keys, values, offset) for one layer out of this span.

        1-stream latent/indexer layers return ``(k, zeros_v_width0, offset)``;
        2-stream dense/window layers return ``(k, v, offset)``; 6-stream
        uniform-quantized layers return ``((kw, ks, kb), (vw, vs, vb), offset)``.
        """
        streams = self.pool.layer_streams(layer_idx)
        if streams is not None and len(streams) == 5 and self.pool.pool_kind == "qsa":
            parts, off = self.materialize_streams(
                layer_idx, max_size=max_size, stream_indices=(0, 1)
            )
            return parts[0], parts[1], off
        parts, off = self.materialize_streams(layer_idx, max_size=max_size)
        if len(parts) == 1:
            k0 = parts[0]
            vdt = v_dtype if v_dtype is not None else k0.dtype
            vh = int(v_heads) if v_heads is not None else int(k0.shape[1])
            v0 = mx.zeros(
                (int(k0.shape[0]), vh, int(k0.shape[2]), 0),
                dtype=vdt,
            )
            return k0, v0, off
        if len(parts) == 2:
            return parts[0], parts[1], off
        if len(parts) == 3:
            return parts[0], parts[1], off
        if len(parts) == 6:
            return (parts[0], parts[1], parts[2]), (parts[3], parts[4], parts[5]), off
        raise ValueError(
            f"materialize_layer expects 1, 2, 3, 5(qsa), or 6 streams, got {len(parts)}; "
            "use materialize_streams for multi-stream layouts"
        )


class LayerPageSpan:
    """Per-layer L0 / exact-tier handle wrapping a shared PageSpan."""

    __slots__ = (
        "span",
        "layer_idx",
        "max_size",
        "bits",
        "group_size",
        "kind",
        "ratio",
        "has_pos",
        "n_blocks",
        "v_dtype",
        "v_heads",
        "kv_quant_unsupported",
        "kv_policy_exempt",
        "kvarn_refused",
        "preserve_auxiliary_kv_state",
        "dense_lift",
        "_released",
    )

    def __init__(
        self,
        span: PageSpan,
        layer_idx: int,
        max_size: int = 0,
        *,
        bits: int = 0,
        group_size: int = 0,
        kind: str = "kv",
        ratio: int = 0,
        has_pos: bool = False,
        n_blocks: int = 0,
        v_dtype: Any = None,
        v_heads: int | None = None,
        kv_quant_unsupported: bool = False,
        kv_policy_exempt: bool = False,
        kvarn_refused: bool = False,
        preserve_auxiliary_kv_state: bool = False,
        dense_lift: bool = False,
    ) -> None:
        self.span = span
        self.layer_idx = int(layer_idx)
        self.max_size = int(max_size)
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.kind = str(kind or "kv")
        self.ratio = int(ratio)
        self.has_pos = bool(has_pos)
        self.n_blocks = max(0, int(n_blocks))
        self.v_dtype = v_dtype
        self.v_heads = int(v_heads) if v_heads is not None else None
        self.kv_quant_unsupported = bool(kv_quant_unsupported)
        self.kv_policy_exempt = bool(kv_policy_exempt)
        self.kvarn_refused = bool(kvarn_refused)
        self.preserve_auxiliary_kv_state = bool(preserve_auxiliary_kv_state)
        self.dense_lift = bool(dense_lift)
        self._released = False

    @property
    def nbytes(self) -> int:
        if self._released or self.span.is_released:
            return 0
        return self.span.layer_nbytes(self.layer_idx)

    def pin(self) -> bool:
        if self._released:
            return False
        return self.span.pin()

    def unpin(self) -> None:
        self.span.unpin()

    def release(self, *, _direct: bool = False) -> None:
        if self._released:
            return
        self._released = True
        self.span.release(_direct=_direct)

    def materialize_streams(
        self, stream_indices: Sequence[int] | None = None
    ) -> tuple[tuple[mx.array, ...], int]:
        return self.span.materialize_streams(
            self.layer_idx,
            max_size=self.max_size,
            stream_indices=stream_indices,
        )

    def materialize(self) -> tuple[Any, Any, int]:
        return self.span.materialize_layer(
            self.layer_idx,
            max_size=self.max_size,
            v_dtype=self.v_dtype,
            v_heads=self.v_heads,
        )


_KVARN_SPAN_LOCK = threading.Lock()


class KVarNPageSpan:
    """Per-layer handle for paged KVarN prompt-cache entries (exact, ckpt, L0).

    CoW-shares the sealed 128-token record pages through ``span`` (a PageSpan
    on ``kvarn_pool``, or None when ``n_sealed == 0``) and keeps owned copies
    of the small fixed fp16 side buffers (stage, horizon, tail) plus the
    11-field ``meta_state``.
    """

    is_kvarn_span = True

    __slots__ = (
        "span",
        "layer_idx",
        "stage_k",
        "stage_v",
        "horizon_k",
        "horizon_v",
        "tail_k",
        "tail_v",
        "meta_state",
        "pool",
        "kv_quant_unsupported",
        "kv_policy_exempt",
        "kvarn_refused",
        "preserve_auxiliary_kv_state",
        "dense_lift",
        "_released",
        "_pins",
        "_pending_release",
    )

    def __init__(
        self,
        span: PageSpan | None,
        layer_idx: int,
        *,
        stage_k: mx.array | None,
        stage_v: mx.array | None,
        horizon_k: mx.array | None,
        horizon_v: mx.array | None,
        tail_k: mx.array | None,
        tail_v: mx.array | None,
        meta_state: tuple[str, ...],
        pool: "PagePool | None" = None,
        kv_quant_unsupported: bool = False,
        kv_policy_exempt: bool = False,
        kvarn_refused: bool = False,
        preserve_auxiliary_kv_state: bool = False,
        dense_lift: bool = False,
    ) -> None:
        self.span = span
        self.pool = span.pool if span is not None else pool
        self.layer_idx = int(layer_idx)
        self.stage_k = stage_k
        self.stage_v = stage_v
        self.horizon_k = horizon_k
        self.horizon_v = horizon_v
        self.tail_k = tail_k
        self.tail_v = tail_v
        self.meta_state = tuple(str(x) for x in meta_state)
        self.kv_quant_unsupported = bool(kv_quant_unsupported)
        self.kv_policy_exempt = bool(kv_policy_exempt)
        self.kvarn_refused = bool(kvarn_refused)
        self.preserve_auxiliary_kv_state = bool(preserve_auxiliary_kv_state)
        self.dense_lift = bool(dense_lift)
        self._released = False
        self._pins = 0
        self._pending_release = False

    @property
    def side_nbytes(self) -> int:
        if self._released:
            return 0
        total = 0
        for a in (
            self.stage_k,
            self.stage_v,
            self.horizon_k,
            self.horizon_v,
            self.tail_k,
            self.tail_v,
        ):
            if isinstance(a, mx.array):
                total += int(a.nbytes)
        return total

    @property
    def nbytes(self) -> int:
        if self._released:
            return 0
        pool_b = (
            self.span.layer_nbytes(self.layer_idx)
            if self.span is not None and not self.span.is_released
            else 0
        )
        return pool_b + self.side_nbytes

    def pin(self) -> bool:
        with _KVARN_SPAN_LOCK:
            if self._released or self._pending_release:
                return False
            self._pins += 1
            sp = self.span
        if sp is not None and not sp.pin():
            sp_rel: PageSpan | None = None
            with _KVARN_SPAN_LOCK:
                self._pins = max(0, self._pins - 1)
                if self._pins == 0 and self._pending_release and not self._released:
                    self._released = True
                    sp_rel = self.span
                    self.stage_k = None
                    self.stage_v = None
                    self.horizon_k = None
                    self.horizon_v = None
                    self.tail_k = None
                    self.tail_v = None
            if sp_rel is not None:
                sp_rel.release()
            return False
        return True

    def unpin(self) -> None:
        sp_un: PageSpan | None = None
        sp_rel: PageSpan | None = None
        with _KVARN_SPAN_LOCK:
            if self._pins > 0:
                self._pins -= 1
                sp_un = self.span
            if self._pins == 0 and self._pending_release and not self._released:
                self._released = True
                sp_rel = self.span
                self.stage_k = None
                self.stage_v = None
                self.horizon_k = None
                self.horizon_v = None
                self.tail_k = None
                self.tail_v = None
        if sp_un is not None:
            sp_un.unpin()
        if sp_rel is not None:
            sp_rel.release()

    def release(self, *, _direct: bool = False) -> None:
        with _KVARN_SPAN_LOCK:
            if self._released:
                return
            if self._pins > 0:
                self._pending_release = True
                return
            self._released = True
            sp = self.span
            self.stage_k = None
            self.stage_v = None
            self.horizon_k = None
            self.horizon_v = None
            self.tail_k = None
            self.tail_v = None
        if sp is not None:
            sp.release(_direct=_direct)

    def to_dense_kvarn(self, *, eval_arrays: bool = True) -> Any:
        """Materialize a standalone dense KVarNKVCache (wire-compatible with
        existing kind='kq_kvarn' disk shards and dense fallback restores)."""
        from gmlx.cache.kvarn_cache import GROUP, KVarNKVCache
        from gmlx.cache.paged_base import LayerCacheMeta

        if self._released:
            raise RuntimeError("cannot materialize a released KVarNPageSpan")
        meta = self.meta_state
        (
            _ver,
            allocated,
            _offset,
            n_sealed,
            k_bits,
            v_bits,
            sink_cap,
            tail_cap,
            _tail_start,
            _tail_end,
            _horizon_valid,
        ) = map(int, meta)
        if not allocated or self.stage_k is None or self.stage_v is None:
            out_empty = KVarNKVCache(
                k_bits=k_bits,
                v_bits=v_bits,
                tail_tokens=tail_cap,
                sink_tokens=sink_cap,
            )
            return LayerCacheMeta.from_cache(self).apply_to(out_empty)
        h = int(self.stage_k.shape[1])
        d = int(self.stage_k.shape[3])
        slices = d // GROUP
        if n_sealed > 0:
            if self.span is None:
                raise RuntimeError("KVarNPageSpan has n_sealed > 0 without a PageSpan")
            parts, _ = self.span.materialize_streams(self.layer_idx)
            ck, ak_flat, cv, av_flat = parts
            ak = ak_flat.reshape(1, h, n_sealed, 3 * slices, GROUP)
            av = av_flat.reshape(1, h, n_sealed, 3 * slices, GROUP)
        else:
            ck = mx.zeros((1, h, 1, slices * 512 * k_bits), dtype=mx.uint32)
            ak = mx.zeros((1, h, 1, 3 * slices, GROUP), dtype=mx.float16)
            cv = mx.zeros((1, h, 1, slices * 512 * v_bits), dtype=mx.uint32)
            av = mx.zeros((1, h, 1, 3 * slices, GROUP), dtype=mx.float16)
        state = (
            ck,
            ak,
            cv,
            av,
            owned_copy(self.stage_k),
            owned_copy(self.stage_v),
            owned_copy(self.horizon_k),
            owned_copy(self.horizon_v),
            owned_copy(self.tail_k),
            owned_copy(self.tail_v),
        )
        if eval_arrays:
            mx.async_eval(*state)
        out = KVarNKVCache.from_state(state, meta)
        return LayerCacheMeta.from_cache(self).apply_to(out)


class PagedBlockHandle:
    """StateHandle for APC block tier pointing directly at a physical page.

    Zero extra tensor copies and zero Metal buffer allocations: the handle
    pins one physical page in PagePool at ``(row_offset, length)`` and updates
    ``page_id`` automatically if idle compaction moves the page.
    """

    is_paged = True

    __slots__ = (
        "pool",
        "page_id",
        "row_offset",
        "length",
        "layer_indices",
        "n_layers",
        "_released",
    )

    def __init__(
        self,
        pool: "PagePool",
        page_id: int,
        row_offset: int,
        length: int,
        layer_indices: Sequence[int],
    ) -> None:
        self.pool = pool
        self.page_id = int(page_id)
        self.row_offset = int(row_offset)
        self.length = int(length)
        self.layer_indices = tuple(int(i) for i in layer_indices)
        self.n_layers = len(self.layer_indices)
        self._released = False

    @property
    def tokens(self) -> int:
        return self.length

    @property
    def parts(self) -> None:
        return None

    def buffers(self) -> int:
        return 0

    def resident_bytes(self) -> int:
        if self._released:
            return 0
        p = max(1, self.pool.page_size)
        return (self.pool.bytes_per_page * self.length) // p

    def rebind_page(self, old_pid: int, new_pid: int) -> None:
        if self.page_id == old_pid:
            self.page_id = new_pid

    def release(self, *, _direct: bool = False) -> None:
        if self._released:
            return
        self._released = True
        if _direct:
            self.pool._release_block_handle(self)
        else:
            self.pool._release_block_handle_threadsafe(self)


class RowLease:
    """Shared row lease for all PagedKVCache layers of one prompt cache list.

    Unadmitted at creation: allocates no pages or page-table row until first
    touch. Tracks ownership, contiguous vs split run layout, committed length,
    rollback state, pending warm hits, and leak finalizer.
    """

    def __init__(
        self,
        pool: "PagePool",
        layer_indices: Sequence[int] | None = None,
        *,
        window_size: int = 0,
    ) -> None:
        self.pool = pool
        self._holder_key: int = -next(_LEASE_HOLDER_SEQ)
        self.layer_indices: list[int] = (
            list(layer_indices) if layer_indices is not None else []
        )
        self.admitted = False
        self.released = False
        self.retired = False
        self.table_row: int = -1
        self.pages: list[int] = []  # all reserved pages (live + live soft tail)
        self.offset: int = 0  # logical absolute token length
        self.committed: int = 0
        self.max_written: int = 0  # high-water mark before trim (for audit)
        self.trimmed: bool = False
        self.no_grow: int = 0  # nesting depth of paged_no_grow guard
        # Sliding-window tail-sliding state (0 / False for full-attention leases).
        self.window_size: int = max(0, int(window_size))
        self.dropped_pages: int = 0
        self.valid_start_pos: int = 0
        self.explicit_commit: bool = False
        # Contiguous single-run fast-path metadata.
        self.single_run: bool = False
        self.extent_id: int = -1
        self.start_slot: int = 0
        self.run_pages: int = 0
        # Admission hints stamped by PromptProcessingBatch.
        self.prompt_tokens_hint: int = 0
        self.max_tokens_hint: int = 0
        # Prefix-hit route ('single_run', 'batch', 'branch', 'prefill_stock')
        # and count of leading mapped read-only shared prefix pages.
        self.hit_route: str = "single_run"
        self.shared_prefix_pages: int = 0
        # Pending warm hit (unadmitted until first touch).
        self.pending_span: PageSpan | None = None
        self.pending_len: int = 0
        self.pending_blocks: list[PagedBlockHandle] | None = None
        self._pending_attached_layers: set[int] = set()
        self._pending_qsa_has_pos: bool = False
        self._pending_qsa_n_blocks: int = 0
        self._touched_layers: set[int] = set()
        # Weakref to the prior turn's PageSpan this lease adopted/continued from
        # (used to dedup only the superseded turn of this conversation).
        self.adopted_from: Any = None
        # Layer cache weakrefs for cursor / view invalidation on move.
        self._layers: list[Any] = []
        # Batch-owner weakrefs (for multi-layer PagedBatchKVarNKVCache sibling
        # OOM fallback so every layer materializes before the shared lease releases).
        self._batch_owners: list[Any] = []
        # Cached max live sibling offset and (obj_id, row_idx) holders so
        # trimming all L layers in a rollback scans siblings O(1) times.
        self._sib_max_val: int = 0
        self._sib_max_holders: dict[tuple[int, int], tuple[Any, int]] | None = None
        # Generation counter bumped whenever pages/run change (invalidates cached run views).
        self.layout_version: int = 0
        # Safety-net finalizer: never primary release, only detects leaked leases.
        self._finalizer = weakref.finalize(
            self, _finalize_leaked_lease, weakref.ref(pool), self._leak_state()
        )
        self._finalizer.atexit = False

    def _leak_state(self) -> list[Any]:
        # Mutable box updated when lease admits/sets pending/releases so the
        # finalizer never captures a strong reference to self.
        # [closed, table_row, pages, pending_span, pending_blocks, shared_prefix_pages, holder_key]
        box: list[Any] = [True, -1, [], None, None, 0, self._holder_key]
        self._leak_box = box
        return box

    def _sync_leak_box(self) -> None:
        box = self._leak_box
        has_resources = (
            self.admitted
            or self.pending_span is not None
            or self.pending_blocks is not None
        )
        box[0] = self.released or not has_resources
        box[1] = self.table_row
        box[2] = list(self.pages)
        box[3] = self.pending_span
        box[4] = list(self.pending_blocks) if self.pending_blocks is not None else None
        box[5] = int(self.shared_prefix_pages)
        box[6] = self._holder_key

    @property
    def start_pos(self) -> int:
        return self.dropped_pages * self.pool.page_size

    @property
    def local_len(self) -> int:
        return max(0, self.offset - self.start_pos)

    @property
    def capacity_rows(self) -> int:
        return len(self.pages) * self.pool.page_size

    def set_admission_hint(self, prompt_tokens: int, max_tokens: int) -> None:
        self.prompt_tokens_hint = max(0, int(prompt_tokens))
        self.max_tokens_hint = max(0, int(max_tokens))

    def set_hit_route(self, route: str) -> None:
        self.hit_route = str(route or "single_run")

    def register_layer(self, layer_cache: Any) -> None:
        li = int(layer_cache.layer_idx)
        cid = id(layer_cache)
        alive: list[Any] = []
        for ref in self._layers:
            c = ref()
            if c is None:
                continue
            if id(c) == cid or int(getattr(c, "layer_idx", -1)) == li:
                continue
            alive.append(ref)
        alive.append(weakref.ref(layer_cache))
        self._layers = alive
        if li not in self.layer_indices:
            self.layer_indices.append(li)
        self._sib_max_holders = None

    def register_batch_owner(self, owner: Any) -> None:
        oid = id(owner)
        li = getattr(owner, "layer_idx", None)
        li_i = int(li) if li is not None else None
        alive: list[Any] = []
        for ref in self._batch_owners:
            o = ref()
            if o is None:
                continue
            if id(o) == oid:
                continue
            if li_i is not None and getattr(o, "layer_idx", None) == li_i:
                continue
            alive.append(ref)
        alive.append(weakref.ref(owner))
        self._batch_owners = alive
        if li_i is not None and li_i not in self.layer_indices:
            self.layer_indices.append(li_i)
        self._sib_max_holders = None

    def unregister_batch_owner(self, owner: Any) -> None:
        oid = id(owner)
        self._batch_owners = [
            ref
            for ref in self._batch_owners
            if (o := ref()) is not None and id(o) != oid
        ]
        self._sib_max_holders = None

    def live_batch_owners(self) -> list[Any]:
        out: list[Any] = []
        alive: list[Any] = []
        for ref in self._batch_owners:
            o = ref()
            if o is not None:
                alive.append(ref)
                out.append(o)
        self._batch_owners = alive
        return out

    def has_other_populated_batch_owner(
        self, caller: Any, *, min_layer_idx: int | None = None
    ) -> bool:
        """True if another layer's active batch owner holds tokens/records on this lease."""
        caller_li = getattr(caller, "layer_idx", None)
        caller_li_i = int(caller_li) if caller_li is not None else None
        for owner in self.live_batch_owners():
            if owner is caller:
                continue
            owner_li = getattr(owner, "layer_idx", None)
            if (
                caller_li_i is not None
                and owner_li is not None
                and int(owner_li) == caller_li_i
            ):
                continue
            if min_layer_idx is not None and (
                owner_li is None or int(owner_li) <= int(min_layer_idx)
            ):
                continue
            leases = getattr(owner, "leases", None)
            if isinstance(leases, (list, tuple)):
                for bi, ls in enumerate(leases):
                    if ls is self:
                        ends = getattr(owner, "ends", None)
                        if ends is not None and bi < len(ends) and int(ends[bi]) > 0:
                            return True
                        ns_fn = getattr(owner, "n_sealed_row", None)
                        if (
                            callable(ns_fn)
                            and ends is not None
                            and bi < len(ends)
                            and int(ns_fn(bi)) > 0
                        ):
                            return True
                continue
            rows = getattr(owner, "rows", None)
            if isinstance(rows, (list, tuple)):
                for r in rows:
                    if (
                        getattr(r, "_lease", None) is self
                        and int(getattr(r, "offset", 0)) > 0
                    ):
                        return True
        return False

    def invalidate_sibling_offset_cache(self) -> None:
        self._sib_max_holders = None

    def _sib_holder_matches(
        self, bi: int, ref: Any, kind: int, expected: int
    ) -> bool:
        obj = ref()
        if obj is None:
            return False
        if kind == 0:
            return int(getattr(obj, "_offset", 0)) == expected
        if kind == 1:
            return int(obj.n_sealed) * 128 == expected
        leases = getattr(obj, "leases", None)
        if not isinstance(leases, (list, tuple)) or bi < 0 or bi >= len(leases):
            return False
        if leases[bi] is not self:
            return False
        ends = getattr(obj, "ends", None)
        if kind == 2:
            if not isinstance(ends, (list, tuple)) or bi >= len(ends):
                return False
            return int(obj.n_sealed_row(bi)) * 128 == expected
        if ends is None or bi >= len(ends):
            return False
        return int(ends[bi]) == expected

    def _scan_max_live_sibling_offset(
        self,
    ) -> tuple[int, dict[tuple[int, int], tuple[Any, int]]]:
        best = 0
        holders: dict[tuple[int, int], tuple[Any, int]] = {}
        kvarn_group = 128
        batch_kvarn_layers: set[int] = set()
        for owner in self.live_batch_owners():
            leases = getattr(owner, "leases", None)
            if isinstance(leases, (list, tuple)):
                ns_fn = getattr(owner, "n_sealed_row", None)
                ends = getattr(owner, "ends", None)
                if callable(ns_fn):
                    owner_li = getattr(owner, "layer_idx", None)
                    if owner_li is not None:
                        batch_kvarn_layers.add(int(owner_li))
                    n_ends = len(ends) if isinstance(ends, (list, tuple)) else 0
                    for bi, ls in enumerate(leases):
                        if ls is self and bi < n_ends:
                            val = int(ns_fn(bi)) * kvarn_group
                            if val > best:
                                best = val
                                holders = {(id(owner), bi): (weakref.ref(owner), 2)}
                            elif val == best and val > 0:
                                holders[(id(owner), bi)] = (weakref.ref(owner), 2)
                elif ends is not None:
                    for bi, ls in enumerate(leases):
                        if ls is self and bi < len(ends):
                            val = int(ends[bi])
                            if val > best:
                                best = val
                                holders = {(id(owner), bi): (weakref.ref(owner), 3)}
                            elif val == best and val > 0:
                                holders[(id(owner), bi)] = (weakref.ref(owner), 3)
                continue
            rows = getattr(owner, "rows", None)
            if isinstance(rows, (list, tuple)):
                for r in rows:
                    if getattr(r, "_lease", None) is self:
                        val = int(getattr(r, "_offset", 0))
                        if val > best:
                            best = val
                            holders = {(id(r), -1): (weakref.ref(r), 0)}
                        elif val == best and val > 0:
                            holders[(id(r), -1)] = (weakref.ref(r), 0)
        for ref in list(self._layers):
            sib = ref()
            if sib is None:
                continue
            if hasattr(sib, "n_sealed"):
                sib_li = getattr(sib, "layer_idx", None)
                if sib_li is not None and int(sib_li) in batch_kvarn_layers:
                    continue
                val = int(sib.n_sealed) * kvarn_group
                if val > best:
                    best = val
                    holders = {(id(sib), -1): (ref, 1)}
                elif val == best and val > 0:
                    holders[(id(sib), -1)] = (ref, 1)
            else:
                val = int(getattr(sib, "_offset", 0))
                if val > best:
                    best = val
                    holders = {(id(sib), -1): (ref, 0)}
                elif val == best and val > 0:
                    holders[(id(sib), -1)] = (ref, 0)
        return best, holders

    def max_live_sibling_offset(self) -> int:
        """Highest live offset (or sealed-record token count for KVarN) across
        active layers and batch owners sharing this lease."""
        return self._scan_max_live_sibling_offset()[0]

    def min_live_sibling_offset(self) -> int | None:
        """Lowest live offset (or sealed-record token count for KVarN) across
        active layers and batch owners sharing this lease."""
        vals: list[int] = []
        kvarn_group = 128
        batch_kvarn_layers: set[int] = set()
        for owner in self.live_batch_owners():
            leases = getattr(owner, "leases", None)
            if isinstance(leases, (list, tuple)):
                ns_fn = getattr(owner, "n_sealed_row", None)
                ends = getattr(owner, "ends", None)
                if callable(ns_fn):
                    owner_li = getattr(owner, "layer_idx", None)
                    if owner_li is not None:
                        batch_kvarn_layers.add(int(owner_li))
                    n_ends = len(ends) if isinstance(ends, (list, tuple)) else 0
                    for bi, ls in enumerate(leases):
                        if ls is self and bi < n_ends:
                            vals.append(int(ns_fn(bi)) * kvarn_group)
                else:
                    if ends is not None:
                        for bi, ls in enumerate(leases):
                            if ls is self and bi < len(ends):
                                vals.append(int(ends[bi]))
                continue
            rows = getattr(owner, "rows", None)
            if isinstance(rows, (list, tuple)):
                for r in rows:
                    if getattr(r, "_lease", None) is self:
                        vals.append(int(getattr(r, "_offset", 0)))
        for ref in list(self._layers):
            sib = ref()
            if sib is None:
                continue
            if hasattr(sib, "n_sealed"):
                sib_li = getattr(sib, "layer_idx", None)
                if sib_li is not None and int(sib_li) in batch_kvarn_layers:
                    continue
                vals.append(int(sib.n_sealed) * kvarn_group)
            else:
                vals.append(int(getattr(sib, "_offset", 0)))
        return min(vals) if vals else None

    def _invalidate_layer_views(self) -> None:
        self.layout_version += 1
        alive = []
        for ref in self._layers:
            c = ref()
            if c is not None:
                c._invalidate_run_view()
                alive.append(ref)
        self._layers = alive
        alive_b = []
        for ref in self._batch_owners:
            o = ref()
            if o is not None:
                inv = getattr(o, "_invalidate_run_view", None)
                if callable(inv):
                    inv()
                alive_b.append(ref)
        self._batch_owners = alive_b

    def release(self) -> None:
        """Idempotently release this lease (safe to call from any thread)."""
        if self.released:
            return
        self.released = True
        self._leak_box[0] = True
        self._leak_box[3] = None
        self._leak_box[4] = None
        self._finalizer.detach()
        if self.pool._is_off_owner_thread():
            self.pool.queue_release(self)
            return
        self.pool._release_lease_now(self)

    def _clear_pending_hit(self) -> None:
        self._l0_capture_group = None
        self._sib_max_holders = None
        if self.pending_span is not None:
            span, self.pending_span = self.pending_span, None
            span.unpin()
        if self.pending_blocks is not None:
            blks, self.pending_blocks = self.pending_blocks, None
            for b in blks:
                b.release()
        self.pending_len = 0
        self._pending_attached_layers.clear()
        self._pending_qsa_has_pos = False
        self._pending_qsa_n_blocks = 0
        if not self.admitted:
            self.valid_start_pos = 0
        self._sync_leak_box()


def _finalize_leaked_lease(
    pool_ref: "weakref.ref[PagePool]", box: list[Any]
) -> None:
    """Safety net if a RowLease was GC'd without release_prompt_cache()."""
    if box[0]:
        return
    pool = pool_ref()
    if pool is None:
        return
    pool.pool_unclosed_leases += 1
    _log.warning(
        "[paged-kv] leaked RowLease finalized without release_prompt_cache "
        "(table_row=%d, pages=%d)",
        box[1],
        len(box[2]),
    )
    pool.queue_release(
        ("leaked_box", box[1], list(box[2]), box[3], box[4], box[5], box[6])
    )


class PagePool:
    """Per-model paged KV pool managing extents, page table, spans, and eviction."""

    def __init__(
        self,
        num_layers: int = 0,
        *,
        page_size: int = DEFAULT_PAGE_SIZE,
        context_length: int = 32768,
        max_rows: int = DEFAULT_TABLE_ROWS,
        budget_bytes: int | None = None,
        boot_per_token_bytes: float = 0.0,
        layer_streams: Sequence[Sequence[Any]] | None = None,
        headroom_fn: Callable[[], int] | None = None,
        layout_sig: tuple[Any, ...] = (),
        name: str = "kvpool",
        supports_paged_view: bool = True,
        pool_kind: str = "dense",
        lock: Any = None,
        kv_quant_config: dict[str, Any] | None = None,
        allow_latent: bool = False,
    ) -> None:
        self._kq = _kq_module()
        self._pool_uid: int = next(_POOL_UID_SEQ)
        self.supports_paged_view: bool = bool(supports_paged_view)
        self.pool_kind: str = str(pool_kind or "dense")
        self.allow_latent: bool = bool(allow_latent)
        self.kv_quant_config: dict[str, Any] | None = (
            dict(kv_quant_config) if kv_quant_config else None
        )
        self.window_pool: PagePool | None = None
        self.kvarn_pool: PagePool | None = None
        self.qsa_pool: PagePool | None = None
        self._budget_peers: list[PagePool] = [self]
        # Bound lazily on first engine-thread operation so building a pool on
        # the HTTP/load thread does not mis-tag the engine worker as off-thread.
        self._owner_thread_id: int | None = None
        self._lock = lock if lock is not None else threading.RLock()
        self.name = str(name)
        self.page_size = choose_page_size(boot_per_token_bytes, override=page_size)
        self.context_length = max(self.page_size, int(context_length))
        self.max_rows = max(1, int(max_rows))
        self.max_pages_per_row = max(
            1, math.ceil(self.context_length / self.page_size)
        )
        self.boot_per_token_bytes = max(0.0, float(boot_per_token_bytes))
        self._budget_bytes_override = (
            int(budget_bytes) if budget_bytes is not None else None
        )
        self._headroom_fn = headroom_fn
        self.layout_sig = tuple(layout_sig)

        # Layer stream bindings (populated eagerly or lazily on first append).
        if layer_streams is not None:
            self.num_layers = len(layer_streams)
            self._layer_streams: list[list[Any] | None] = [
                list(s) for s in layer_streams
            ]
        else:
            self.num_layers = max(0, int(num_layers))
            self._layer_streams = [None] * self.num_layers
        self._refused_layers: set[int] = set()
        self._all_layers_bound = (
            self.num_layers > 0
            and all(s is not None for s in self._layer_streams)
        )

        # Extents (fixed 16 slots so physical page_id = (eid << 20) | slot stays stable).
        self._extents: list[Extent | None] = [None] * MAX_EXTENTS
        # 1-page placeholder slabs used only when a split-row kq op runs with
        # a None extent hole below a higher live extent.
        self._hole_slabs: dict[int, tuple[mx.array, list[int]]] = {}

        # Page table via kq.arena_alloc([T, C], 4) viewed as int32.
        # Materialize the view on the creating thread so a separate engine
        # thread never inherits a lazy View bound to the preload stream.
        self._table_u32, self._table_mv = self._kq.arena_alloc(
            [self.max_rows, self.max_pages_per_row], 4
        )
        self._table_i32 = self._table_u32.view(mx.int32)
        mx.eval(self._table_i32)
        self._table_row_bytes = self.max_pages_per_row * 4
        # Initialize all entries to UNMAPPED_PAGE (-1).
        self._init_table_unmapped()
        self._residency_registered = False
        self._register_residency()

        # Table row allocator + quarantine.
        self._free_rows: collections.deque[int] = collections.deque(
            range(self.max_rows)
        )
        self._quarantine_rows: collections.deque[tuple[int, int]] = (
            collections.deque()
        )
        # Page quarantine: deque of (free_epoch, page_id).
        self._quarantine_pages: collections.deque[tuple[int, int]] = (
            collections.deque()
        )
        self._epoch = 1
        # Pool-wide monotonic generation counter so reused extent_ids never
        # resurrect stale page_hash_index entries.
        self._next_gen = 1

        # Unified reverse holder map: page_id -> {id(holder): (holder, bound_rows, count)}.
        self._holders: dict[int, dict[int, tuple[Any, int, int]]] = {}
        # Retired spans carrying reclaimable soft tails (oldest first).
        self._retired_soft_tails: collections.OrderedDict[int, PageSpan] = (
            collections.OrderedDict()
        )
        # Active spans registered for pressure dedup (oldest first).
        self._dedup_candidates: collections.OrderedDict[int, PageSpan] = (
            collections.OrderedDict()
        )
        # Weak map: (salted_chain_hash, layout_sig) -> (page_id, generation),
        # plus reverse index page_id -> set[key] for O(1) cleanup on quarantine.
        self.page_hash_index: dict[tuple[int, tuple[Any, ...]], tuple[int, int]] = {}
        self._page_to_hash_keys: dict[int, set[tuple[int, tuple[Any, ...]]]] = {}

        # Thread-safe release queue (governor callbacks, disk writer, finalizers)
        # and deferred off-thread eviction work for the engine thread.
        self._release_deque: collections.deque[Any] = collections.deque()
        self._pending_evict_flush: bool = False
        self._pending_idle_budget: bool = False
        self._flushing_pending_evict: bool = False

        # Streams (stream -> owning thread ident) and bound sessions that have
        # written to slabs since last drain.
        self._writer_streams: dict[Any, int] = {}
        self._bound_sessions: set[int] = set()
        # Per-lease same-graph slab write dependencies:
        # (layer_idx, extent_id) -> {lease_id: tuple[mx.array, ...]}.
        self._last_write_deps: dict[tuple[int, int], dict[int, tuple[mx.array, ...]]] = {}
        # Holder keys whose lazy write deps were dropped on unretired abort
        # since last drain/sync, so restore_layer_slabs never resurrects them.
        self._aborted_lease_keys: set[int] = set()
        # (layer_idx, extent_id, pos_key) entries where restore_slab_write_dep
        # rolled a lease back after a retire=False pin so later captures merge.
        self._rolled_back_pins: set[tuple[int, int, int]] = set()
        # Per-(layer_idx, extent_id) slab mutation history so cursor rollback
        # never clobbers another lease's intervening write to a shared extent.
        self._slab_write_seq: dict[tuple[int, int], int] = {}
        self._slab_write_log: dict[
            tuple[int, int], list[tuple[int, frozenset[int] | None]]
        ] = {}
        self._slab_write_trunc: dict[tuple[int, int], int] = {}

        # Optional idle-entry eviction callbacks (APC manager, L0 SpecPrefixCache).
        self._evict_callbacks: list[Callable[[int], int]] = []
        self._span_release_seq: int = 0
        self._closed = False
        self._governor_name: str | None = None

        # Defect and observability counters.
        self.pool_unclosed_leases = 0
        self.pool_rollback_moves = 0
        self.pool_rollback_move_bytes = 0
        self.pool_bind_refusals = 0
        self.pool_dedup_pages = 0
        self.pool_compaction_moves = 0
        self.pool_evicted_extents = 0
        self.pool_gathers = 0
        self.pool_moves = 0
        self.pool_drain_count = 0
        self.pool_hit_adopts = 0
        self.pool_hit_maps = 0
        self.pool_hit_copies = 0

    # ---- Page table & Metal residency ---------------------------------------

    def _init_table_unmapped(self) -> None:
        total_ints = self.max_rows * self.max_pages_per_row
        # Fast bulk fill of -1 (0xFF bytes).
        self._table_mv[: total_ints * 4] = b"\xff" * (total_ints * 4)

    def _write_table_entry(self, row: int, logical_idx: int, page_id: int) -> None:
        if row < 0 or row >= self.max_rows:
            raise IndexError(f"table row {row} out of range [0, {self.max_rows})")
        if logical_idx < 0 or logical_idx >= self.max_pages_per_row:
            raise IndexError(
                f"logical page {logical_idx} out of range [0, {self.max_pages_per_row})"
            )
        off = (row * self.max_pages_per_row + logical_idx) * 4
        struct.pack_into("<i", self._table_mv, off, int(page_id))

    def _write_table_row(self, row: int, pages: Sequence[int]) -> None:
        if len(pages) > self.max_pages_per_row:
            raise ValueError(
                f"row needs {len(pages)} pages, exceeds table width {self.max_pages_per_row}"
            )
        base = row * self.max_pages_per_row * 4
        n = len(pages)
        if n:
            struct.pack_into(f"<{n}i", self._table_mv, base, *(int(p) for p in pages))
        rem = self.max_pages_per_row - n
        if rem > 0:
            self._table_mv[base + n * 4 : base + self._table_row_bytes] = (
                b"\xff" * (rem * 4)
            )

    def _read_table_entry(self, row: int, logical_idx: int) -> int:
        off = (row * self.max_pages_per_row + logical_idx) * 4
        return int(struct.unpack_from("<i", self._table_mv, off)[0])

    def _register_residency(self) -> None:
        if not mx.metal.is_available():
            return
        ins = getattr(self._kq, "residency_insert", None)
        com = getattr(self._kq, "residency_commit", None)
        if callable(ins) and callable(com):
            try:
                if ins(self._table_u32):
                    com()
                    self._residency_registered = True
            except Exception:
                _log.debug("[paged-kv] residency_insert skipped", exc_info=True)

    def _unregister_residency(self) -> None:
        with self._lock:
            if not self._residency_registered:
                return
            self._residency_registered = False
        era = getattr(self._kq, "residency_erase", None)
        com = getattr(self._kq, "residency_commit", None)
        if callable(era):
            try:
                era(self._table_u32)
                if callable(com):
                    com()
            except Exception:
                _log.debug("[paged-kv] residency_erase failed", exc_info=True)

    @property
    def table(self) -> mx.array:
        return self._table_i32

    @property
    def residency_registered(self) -> bool:
        return self._residency_registered

    def register_governor(self) -> str:
        """Register this pool as ``kvpool:<id>`` with gmlx's memory governor."""
        from gmlx.memory.reclaim import register_kvpool

        if self._governor_name is not None:
            return self._governor_name
        name = register_kvpool(self)
        self._governor_name = name
        return name

    def unregister_governor(self) -> None:
        if self._governor_name is None:
            return
        from gmlx.memory.reclaim import unregister_kvpool

        unregister_kvpool(self)
        self._governor_name = None

    def close(self) -> None:
        """Tear down pool: drain in-flight GPU work, unregister governor and
        Metal residency, drop slabs."""
        wp = self.window_pool
        if wp is not None and wp is not self:
            try:
                wp.close()
            except Exception:
                _log.debug("[paged-kv] window pool close failed", exc_info=True)
        kp = self.kvarn_pool
        if kp is not None and kp is not self:
            try:
                kp.close()
            except Exception:
                _log.debug("[paged-kv] kvarn pool close failed", exc_info=True)
        qp = self.qsa_pool
        if qp is not None and qp is not self:
            try:
                qp.close()
            except Exception:
                _log.debug("[paged-kv] qsa pool close failed", exc_info=True)
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.unregister_governor()
        try:
            with self._lock:
                self._drain_for_close_locked()
        except Exception:
            _log.debug("[paged-kv] drain during close failed", exc_info=True)
        self._unregister_residency()
        with self._lock:
            for i in range(MAX_EXTENTS):
                self._extents[i] = None
            self._hole_slabs.clear()
            self._holders.clear()
            self._retired_soft_tails.clear()
            self._dedup_candidates.clear()
            self.page_hash_index.clear()
            self._page_to_hash_keys.clear()
            self._last_write_deps.clear()
            self._aborted_lease_keys.clear()
            self._rolled_back_pins.clear()
            self._slab_write_seq.clear()
            self._slab_write_log.clear()
            self._slab_write_trunc.clear()
            self._writer_streams.clear()
            self._bound_sessions.clear()
            self._evict_callbacks.clear()
            self._release_deque.clear()
            self._quarantine_pages.clear()
            self._quarantine_rows.clear()
            self._pending_evict_flush = False
            self._pending_idle_budget = False
            # Break reference cycles across peer pools so GC collects promptly.
            self.window_pool = None
            self.kvarn_pool = None
            self.qsa_pool = None
            for peer in list(self._budget_peers):
                if peer is not self and peer._closed:
                    peer._budget_peers = [peer]
            self._budget_peers = [self]

    def _drain_for_close_locked(self) -> None:
        """Finalize pending GPU slab writes and streams during teardown, even
        when close() is invoked off the engine thread (never runs compaction or
        idle-budget eviction)."""
        self._drain_release_queue()
        try:
            self._flush_active_bound_sessions_locked()
        except Exception:
            _log.debug("[paged-kv] close bound flush skipped", exc_info=True)
        pending_deps: list[mx.array] = []
        for bucket in list(self._last_write_deps.values()):
            for deps in list(bucket.values()):
                pending_deps.extend(deps)
        for ext in list(self._extents):
            if ext is not None:
                for slab in list(ext.slabs):
                    if slab is not None:
                        pending_deps.append(slab)
        if pending_deps:
            from gmlx.eval_guard import guard

            try:
                guard.eval(
                    *pending_deps, site="page-pool-close", owner="scratch"
                )
            except Exception:
                _log.debug("[paged-kv] close eval skipped", exc_info=True)
        cur_tid = threading.get_ident()
        streams_to_sync: list[Any] = [mx.default_stream(mx.default_device())]
        for s, owner_tid in list(self._writer_streams.items()):
            if owner_tid == cur_tid and s not in streams_to_sync:
                streams_to_sync.append(s)
        try:
            from gmlx.spec import helpers as _spec_helpers

            gs = getattr(_spec_helpers, "generation_stream", None)
            if gs is not None and gs not in streams_to_sync:
                streams_to_sync.append(gs)
        except Exception:  # noqa: S110 - spec helpers optional on minimal imports
            pass
        for s in streams_to_sync:
            try:
                mx.synchronize(s)
            except Exception:
                _log.debug("[paged-kv] close stream sync skipped", exc_info=True)
        self._writer_streams.clear()
        self._wait_bound_sessions_locked((self,), best_effort=True)
        self._last_write_deps.clear()
        self._aborted_lease_keys.clear()
        self._rolled_back_pins.clear()
        self._slab_write_seq.clear()
        self._slab_write_log.clear()
        self._slab_write_trunc.clear()

    def __del__(self) -> None:
        try:
            self._unregister_residency()
        except Exception:  # noqa: S110 - interpreter teardown safety
            pass

    # ---- Layer sizing & binding ---------------------------------------------

    def ensure_num_layers(self, n: int) -> None:
        with self._lock:
            if n <= self.num_layers:
                return
            extra = n - self.num_layers
            self._layer_streams.extend([None] * extra)
            for ext in self._extents:
                if ext is not None:
                    ext.slabs.extend([None] * extra)
                    ext.region_offsets.extend([[] for _ in range(extra)])
                    ext.slab_bytes.extend([0] * extra)
            self.num_layers = n
            self._all_layers_bound = False

    def is_layer_refused(self, layer_idx: int) -> bool:
        return int(layer_idx) in self._refused_layers

    def refuse_layer(self, layer_idx: int) -> None:
        li = int(layer_idx)
        with self._lock:
            if li not in self._refused_layers:
                self._refused_layers.add(li)
                self.pool_bind_refusals += 1
            self._refresh_bound_flag()

    def _refresh_bound_flag(self) -> None:
        if self.num_layers == 0:
            self._all_layers_bound = False
            return
        self._all_layers_bound = all(
            (s is not None) or (i in self._refused_layers)
            for i, s in enumerate(self._layer_streams)
        )

    def bind_layer(self, layer_idx: int, streams: Sequence[Any]) -> None:
        """Bind a paged layer's KVStream specs and materialize any existing extents."""
        with self._lock:
            li = int(layer_idx)
            self.ensure_num_layers(li + 1)
            cur = self._layer_streams[li]
            if cur is not None:
                if len(cur) != len(streams) or any(
                    (a.heads, a.width, a.tokens_per_row, a.dtype)
                    != (b.heads, b.width, b.tokens_per_row, b.dtype)
                    for a, b in zip(cur, streams)
                ):
                    raise ValueError(
                        f"layer {li} stream spec mismatch on rebind: "
                        f"expected {[(a.heads, a.width, a.dtype) for a in cur]}, "
                        f"got {[(b.heads, b.width, b.dtype) for b in streams]}"
                    )
                return
            # Validate existing extents against REGION_MAX_ELEMS before binding.
            for s in streams:
                max_p = _stream_max_pages(s, self.page_size)
                for ext in self._extents:
                    if ext is not None and int(ext.num_pages) > max_p:
                        raise ValueError(
                            f"layer {li} extent num_pages={ext.num_pages} exceeds "
                            f"stream element ceiling max_pages={max_p}"
                        )
            self._layer_streams[li] = list(streams)
            self._refresh_bound_flag()
            # Materialize slab for this layer on any already-created extents,
            # rolling back partial slabs and stream binding on allocation failure.
            allocated_exts: list[Extent] = []
            try:
                for ext in self._extents:
                    if ext is not None and ext.slabs[li] is None:
                        self._alloc_extent_layer_slab(ext, li)
                        allocated_exts.append(ext)
            except (RuntimeError, MemoryError) as exc:
                for ext in allocated_exts:
                    ext.total_bytes = max(0, ext.total_bytes - ext.slab_bytes[li])
                    ext.slabs[li] = None
                    ext.region_offsets[li] = []
                    ext.slab_bytes[li] = 0
                self._layer_streams[li] = None
                self._refresh_bound_flag()
                mx.clear_cache()
                if _is_allocator_oom(exc):
                    raise PagePoolOutOfMemoryError(
                        f"layer {li} slab allocation failed: {exc}"
                    ) from exc
                raise

    def layer_streams(self, layer_idx: int) -> list[Any] | None:
        li = int(layer_idx)
        if 0 <= li < self.num_layers:
            return self._layer_streams[li]
        return None

    def layer_bytes_per_page(self, layer_idx: int) -> int:
        streams = self.layer_streams(layer_idx)
        if not streams:
            active = max(1, self.num_layers - len(self._refused_layers))
            return int(self.boot_per_token_bytes * self.page_size / active)
        return sum(_stream_region_bytes(s, 1, self.page_size) for s in streams)

    def layer_bytes_per_token(self, layer_idx: int) -> float:
        """Exact byte cost per logical token for ``layer_idx``, dividing each
        stream by its ``tokens_per_row``."""
        streams = self.layer_streams(layer_idx)
        if not streams:
            active = max(1, self.num_layers - len(self._refused_layers))
            return float(self.boot_per_token_bytes / active)
        return float(
            sum(
                int(s.heads) * int(s.width) * int(s.dtype.size) / max(1, int(s.tokens_per_row))
                for s in streams
            )
        )

    @property
    def bytes_per_page(self) -> int:
        if self._all_layers_bound:
            total = 0
            for i, streams in enumerate(self._layer_streams):
                if streams is not None and i not in self._refused_layers:
                    total += sum(
                        _stream_region_bytes(s, 1, self.page_size)
                        for s in streams
                    )
            if total > 0:
                return total
        # Before all layers bind, price from boot_costs (or bound partial sum).
        bound = 0
        bound_cnt = 0
        for i, streams in enumerate(self._layer_streams):
            if streams is not None and i not in self._refused_layers:
                bound += sum(
                    _stream_region_bytes(s, 1, self.page_size)
                    for s in streams
                )
                bound_cnt += 1
        if self.boot_per_token_bytes > 0:
            return max(bound, int(self.boot_per_token_bytes * self.page_size))
        if bound_cnt > 0:
            active = max(bound_cnt, self.num_layers - len(self._refused_layers))
            return int(bound * active / bound_cnt)
        return self.page_size * 4096

    @property
    def per_token_bytes(self) -> float:
        return self.bytes_per_page / max(1, self.page_size)

    def max_pages_by_ceiling(self) -> int:
        """Largest extent size (in pages) keeping every stream <= 2^31-1 elems."""
        limit = SLOT_MASK
        qcfg = self.kv_quant_config if isinstance(self.kv_quant_config, dict) else None
        q_uniform_held_fp16 = (
            qcfg is not None
            and qcfg.get("scheme") == "uniform"
            and self.num_layers >= 2
            and not self._all_layers_bound
        )
        q_bits = int(qcfg.get("bits", 8)) if q_uniform_held_fp16 else 0
        for i, streams in enumerate(self._layer_streams):
            if streams is None or i in self._refused_layers:
                continue
            for s in streams:
                limit = min(limit, _stream_max_pages(s, self.page_size))
            if q_uniform_held_fp16 and len(streams) == 6 and q_bits > 0:
                # Account for the unbound held-fp16 sibling layer whose element
                # width is full head_dim rather than packed uint32 words.
                s_k, s_v = streams[0], streams[3]
                full_d_k = max(1, int(s_k.width) * 32 // q_bits)
                full_d_v = max(1, int(s_v.width) * 32 // q_bits)
                elems_k = max(1, int(s_k.heads) * full_d_k * self.page_size)
                elems_v = max(1, int(s_v.heads) * full_d_v * self.page_size)
                limit = min(limit, ((1 << 31) - 1) // max(elems_k, elems_v))
        return max(1, limit)

    def attach_budget_peer(self, other: "PagePool") -> None:
        """Share one unified 0.65 free-RAM idle budget, lock, and owner-thread
        affinity across ``self`` and ``other``."""
        if other is self:
            return
        merged: list[PagePool] = []
        seen: set[int] = set()
        for p in (*self._budget_peers, *other._budget_peers):
            if id(p) not in seen:
                seen.add(id(p))
                merged.append(p)
        unique_locks: list[Any] = []
        seen_locks: set[int] = set()
        for p in sorted(merged, key=lambda x: id(x._lock)):
            if id(p._lock) not in seen_locks:
                seen_locks.add(id(p._lock))
                unique_locks.append(p._lock)
        import contextlib

        with contextlib.ExitStack() as stack:
            for lk in unique_locks:
                stack.enter_context(lk)
            shared_lock = unique_locks[0]
            owner_tid = next(
                (p._owner_thread_id for p in merged if p._owner_thread_id is not None),
                None,
            )
            budget_ovs = [
                p._budget_bytes_override
                for p in merged
                if p._budget_bytes_override is not None
            ]
            budget_ov = min(budget_ovs) if budget_ovs else None
            for p in merged:
                p._lock = shared_lock
                p._budget_peers = merged
                if owner_tid is not None and p._owner_thread_id is None:
                    p._owner_thread_id = owner_tid
                if budget_ov is not None:
                    p._budget_bytes_override = budget_ov

    def budget_peers(self) -> tuple["PagePool", ...]:
        return tuple(self._budget_peers)

    def combined_pool_bytes(self) -> int:
        return sum(p.pool_bytes() for p in self._budget_peers)

    def combined_slab_bytes(self) -> int:
        return sum(p.slab_bytes() for p in self._budget_peers)

    def idle_budget_bytes(self) -> int:
        """Unified idle budget: explicit override or 0.65 of post-weight free
        RAM room (adding back this peer group's own resident slabs so active
        slabs do not shrink their own steady-state budget)."""
        if self._budget_bytes_override is not None:
            return max(0, self._budget_bytes_override)
        for peer in self._budget_peers:
            if peer is not self and peer._budget_bytes_override is not None:
                return max(0, peer._budget_bytes_override)
        try:
            from gmlx.cache.apc_manager import _cache_room_bytes
            from gmlx.memory.ceiling import working_budget_bytes
            from gmlx.memory.reclaim import _accepts_kwarg

            wb = working_budget_bytes()
            if wb:
                slabs = float(self.combined_slab_bytes())
                if _accepts_kwarg(_cache_room_bytes, "exclude_bytes"):
                    room = _cache_room_bytes(float(wb), exclude_bytes=slabs)
                else:
                    room = _cache_room_bytes(float(wb)) + slabs
                return int(room * IDLE_BUDGET_FRACTION)
        except Exception:
            _log.debug("[paged-kv] idle_budget_bytes fallback", exc_info=True)
        return 1 << 30

    def _headroom_bytes(self) -> int:
        if self._headroom_fn is not None:
            return max(0, int(self._headroom_fn()))
        if self._budget_bytes_override is not None:
            return max(0, self._budget_bytes_override - self.combined_slab_bytes())
        for peer in self._budget_peers:
            if peer is not self and peer._budget_bytes_override is not None:
                return max(
                    0, peer._budget_bytes_override - self.combined_slab_bytes()
                )
        try:
            from gmlx.memory.ceiling import split_headroom_bytes

            h = split_headroom_bytes()
            if h is not None:
                return max(0, int(h))
        except Exception:
            _log.debug("[paged-kv] split_headroom_bytes unavailable", exc_info=True)
        return max(0, self.idle_budget_bytes() - self.combined_slab_bytes())

    def extent_schedule(self) -> list[int]:
        bpp = max(1, self.bytes_per_page)
        budget_pages = max(1, self.idle_budget_bytes() // bpp)
        return compute_extent_schedule(budget_pages, self.max_pages_by_ceiling())

    # ---- Extent allocation & teardown ---------------------------------------

    def _alloc_extent_layer_slab(self, ext: Extent, layer_idx: int) -> None:
        streams = self._layer_streams[layer_idx]
        if streams is None or layer_idx in self._refused_layers:
            return
        offsets: list[int] = []
        cursor = 0
        for s in streams:
            offsets.append(cursor)
            cursor += _stream_region_bytes(s, ext.num_pages, self.page_size)
        total = _align_up(cursor, REGION_ALIGN_BYTES)
        # Allocate as uint64 so slabs > 2 GiB still fit int32 shape dims.
        from gmlx.eval_guard import guard

        slab = mx.zeros((total // 8,), dtype=mx.uint64)
        guard.eval(slab, site="page-pool-alloc-slab", owner="scratch")
        ext.slabs[layer_idx] = slab
        ext.region_offsets[layer_idx] = offsets
        ext.slab_bytes[layer_idx] = total
        ext.total_bytes = sum(ext.slab_bytes)
        with self._lock:
            self._invalidate_slab_history_locked(layer_idx, ext.extent_id)

    def _allocate_extent(
        self, need_pages: int, *, allow_floor: bool = False
    ) -> Extent | None:
        """Allocate a new extent following schedule, headroom, 1-page fit floor,
        and partial-allocation rollback.

        When ``allow_floor`` is False (shortfall step 2), refuses to grow past
        ``headroom < bytes_per_page`` so soft-tail reclaim, dedup, and idle
        eviction run first. When ``allow_floor`` is True (shortfall step 6,
        after all reclaim/eviction has run), attempts the 1-page fit floor even
        under zero estimated headroom so live requests match dense KVCache.
        """
        free_eid = next(
            (i for i in range(MAX_EXTENTS) if self._extents[i] is None), None
        )
        if free_eid is None and self.drop_empty_extents() > 0:
            free_eid = next(
                (i for i in range(MAX_EXTENTS) if self._extents[i] is None), None
            )
        if free_eid is None:
            return None
        sched = self.extent_schedule()
        # Size by extents held now, so a pool that emptied starts small again.
        idx = min(sum(e is not None for e in self._extents), MAX_EXTENTS - 1)
        ceil_p = self.max_pages_by_ceiling()
        # Scheduled size is never smaller than need_pages (up to ceiling) unless
        # headroom forces fit fallback.
        target = min(ceil_p, max(sched[idx], max(1, need_pages)))
        bpp = max(1, self.bytes_per_page)
        headroom = self._headroom_bytes()
        if target * bpp > headroom:
            # Drop any empty extents first to recover headroom.
            if self.drop_empty_extents() > 0:
                free_eid = next(
                    (i for i in range(MAX_EXTENTS) if self._extents[i] is None),
                    None,
                )
                if free_eid is None:
                    return None
                idx = min(sum(e is not None for e in self._extents), MAX_EXTENTS - 1)
                target = min(ceil_p, max(sched[idx], max(1, need_pages)))
                headroom = self._headroom_bytes()
            if target * bpp > headroom:
                fit = headroom // bpp
                if allow_floor:
                    # Last-resort step (after soft tails, dedup, and idle
                    # eviction have all run): ask for what the row needs
                    # (clamped to ceiling) so a single extent holds long
                    # prompts instead of burning all 16 slots on 1-page
                    # extents. The allocation loop below halves down to 1
                    # page on a real Metal allocation failure.
                    target = min(ceil_p, max(1, int(need_pages), int(fit)))
                elif fit < 1:
                    return None
                else:
                    target = max(1, min(target, int(fit)))

        # Try allocating target pages; on failure, roll back partial slabs and
        # retry down to 1 page.
        attempt = target
        while attempt >= 1:
            ext = Extent(free_eid, attempt, self.num_layers)
            try:
                for li in range(self.num_layers):
                    if (
                        self._layer_streams[li] is not None
                        and li not in self._refused_layers
                    ):
                        self._alloc_extent_layer_slab(ext, li)
                self._extents[free_eid] = ext
                self._hole_slabs.clear()
                return ext
            except (RuntimeError, MemoryError) as exc:
                # Partial-allocation rollback: discard every slab allocated so
                # far and clear MLX's cache before falling back or failing.
                ext.slabs = [None] * self.num_layers
                ext.total_bytes = 0
                mx.clear_cache()
                # Non-allocator command-buffer failures (timeouts, page faults,
                # or async command-buffer OOMs) must propagate unchanged so
                # callers never swallow, evict, or misclassify them as a
                # synchronous allocator refusal.
                if not _is_allocator_oom(exc):
                    raise
                if attempt <= 1:
                    return None
                attempt = max(1, attempt // 2)
        return None

    def drop_empty_extents(self, *, clear_cache: bool = True) -> int:
        """Drop extents whose slots are all PAGE_FREE. Returns bytes freed."""
        with self._lock:
            if self._is_off_owner_thread():
                return 0
            freed = 0
            for eid in range(MAX_EXTENTS - 1, -1, -1):
                ext = self._extents[eid]
                if ext is None or not ext.is_empty():
                    continue
                freed += ext.total_bytes
                self._extents[eid] = None
                self.pool_evicted_extents += 1
                for key in [k for k in self._last_write_deps if k[1] == eid]:
                    del self._last_write_deps[key]
                for rbk in [k for k in self._rolled_back_pins if k[1] == eid]:
                    self._rolled_back_pins.discard(rbk)
                for li in range(len(ext.slabs)):
                    self._invalidate_slab_history_locked(li, eid)
                # Scrub any remaining page_hash_index entries referencing this extent.
                for slot in range(ext.num_pages):
                    self._index_remove_page(encode_page_id(eid, slot))
            if freed > 0:
                self._hole_slabs.clear()
                if clear_cache:
                    mx.clear_cache()
            return freed

    # ---- Accounting & governor metrics --------------------------------------

    def slab_bytes(self) -> int:
        """Exact sum of resident slab bytes in O(extents)."""
        return sum(e.total_bytes for e in self._extents if e is not None)

    def governor_bytes(self) -> int:
        """Total slab bytes registered with the memory governor."""
        return self.slab_bytes()

    def live_page_count(self) -> int:
        return sum(e.live_page_count() for e in self._extents if e is not None)

    def free_page_count(self) -> int:
        return sum(e.free_page_count() for e in self._extents if e is not None)

    def quarantined_page_count(self) -> int:
        return len(self._quarantine_pages)

    def idle_cached_page_count(self) -> int:
        """Unique live pages held by non-owner holders (APC/L0) with no live
        owner and no live mapped readers."""
        with self._lock:
            n = 0
            for ext in self._extents:
                if ext is None:
                    continue
                for s in range(ext.num_pages):
                    if (
                        ext.state[s] == PAGE_LIVE
                        and ext.owner_of(s) is None
                        and ext.live_readers[s] == 0
                    ):
                        n += 1
            return n

    def pool_bytes(self) -> int:
        """Unique page bytes referenced by stored APC and L0 spans (no live owner)."""
        return self.idle_cached_page_count() * self.bytes_per_page

    def reclaimable_room_bytes(self) -> int:
        """Pool-internal room reusable by paged rows without adding extents:
        free + quarantined + retired soft tails + deduplicable idle pages."""
        with self._lock:
            bpp = self.bytes_per_page
            free_p = self.free_page_count()
            quar_p = self.quarantined_page_count()
            soft_p = sum(len(sp.soft_tail) for sp in self._retired_soft_tails.values())
            dedup_p = self._count_deduplicable_pages()
            return (free_p + quar_p + soft_p + dedup_p) * bpp

    def os_reclaimable_bytes(self) -> int:
        """Bytes that can be returned to OS headroom right now without evicting
        any active APC/L0 entry: only whole extents whose every slot is free,
        quarantined, or a retired soft-tail page (zero live owners and zero
        live data pages). Free slots trapped inside live extents count as 0."""
        with self._lock:
            soft_pids: set[int] = set()
            for sp in self._retired_soft_tails.values():
                if not sp.is_released:
                    soft_pids.update(sp.soft_tail)
            total = 0
            for eid, ext in enumerate(self._extents):
                if ext is None or ext.total_bytes <= 0:
                    continue
                if ext.has_live_rows():
                    continue
                droppable = True
                for s in range(ext.num_pages):
                    st = ext.state[s]
                    if st == PAGE_FREE or st == PAGE_QUARANTINE:
                        continue
                    pid = encode_page_id(eid, s)
                    if (
                        pid in soft_pids
                        and ext.refcount[s] == 1
                        and ext.shared_bound[s] == 0
                    ):
                        continue
                    droppable = False
                    break
                if droppable:
                    total += ext.total_bytes
            return total

    def os_evictable_bytes(self) -> int:
        """Bytes that ``evict_bytes()`` can return to OS headroom by dropping
        whole extents with zero live rows. Free/idle pages inside extents that
        still hold a live row count as 0."""
        with self._lock:
            return sum(
                ext.total_bytes
                for ext in self._extents
                if ext is not None and not ext.has_live_rows()
            )

    def _bind_owner_thread(self) -> None:
        tid = threading.get_ident()
        if self._owner_thread_id is None:
            self._owner_thread_id = tid
        for peer in self._budget_peers:
            if peer._owner_thread_id is None:
                peer._owner_thread_id = self._owner_thread_id

    def _is_off_owner_thread(self) -> bool:
        tid = threading.get_ident()
        for peer in self._budget_peers:
            if peer._owner_thread_id is not None and tid != peer._owner_thread_id:
                return True
        return False

    def has_pending_evict(self) -> bool:
        with self._lock:
            return bool(
                self._pending_evict_flush
                or self._pending_idle_budget
            )

    def has_pending_releases(self) -> bool:
        with self._lock:
            return bool(self._release_deque)

    def drain_releases(self) -> None:
        """Process deferred off-thread PageSpan/RowLease releases without GPU sync."""
        with self._lock:
            self._drain_release_queue()

    def has_flushable_work(self) -> bool:
        with self._lock:
            return bool(
                self._quarantine_pages
                or self._release_deque
                or self._pending_evict_flush
                or self._estimate_pending_drop_bytes_locked() > 0
            )

    def _estimate_pending_drop_bytes_locked(self) -> int:
        """Exact OS bytes expected to drop when the engine thread runs
        drain() + compact_idle() + drop_empty_extents(), mirroring
        compact_idle's two-pointer strictly downward packing (dst < src)."""
        free_slots = [0] * MAX_EXTENTS
        idle_pages = [0] * MAX_EXTENTS
        moved_in = [0] * MAX_EXTENTS
        live_row = [False] * MAX_EXTENTS
        for eid, ext in enumerate(self._extents):
            if ext is None:
                continue
            live_row[eid] = ext.has_live_rows()
            free_slots[eid] = sum(
                1 for s in range(ext.num_pages) if ext.state[s] != PAGE_LIVE
            )
            if not live_row[eid]:
                idle_pages[eid] = sum(
                    1
                    for s in range(ext.num_pages)
                    if ext.state[s] == PAGE_LIVE and ext.refcount[s] > 0
                )
        lo = 0
        hi = MAX_EXTENTS - 1
        while lo < hi:
            if free_slots[lo] <= 0:
                lo += 1
                continue
            if idle_pages[hi] <= 0:
                hi -= 1
                continue
            m = min(free_slots[lo], idle_pages[hi])
            free_slots[lo] -= m
            moved_in[lo] += m
            idle_pages[hi] -= m
        return sum(
            ext.total_bytes
            for eid, ext in enumerate(self._extents)
            if ext is not None
            and not live_row[eid]
            and idle_pages[eid] == 0
            and moved_in[eid] == 0
        )

    def _reconcile_pending_evict_locked(self) -> None:
        """Clear deferred off-thread flush flag only when no droppable,
        quarantined, or queued-release work remains."""
        if (
            self._estimate_pending_drop_bytes_locked() == 0
            and not self._quarantine_pages
            and not self._release_deque
        ):
            self._pending_evict_flush = False

    def flush_pending_evict(self) -> int:
        """Execute deferred off-thread eviction drain/compact (and deferred
        idle-budget enforcement) on the engine thread. Returns exact slab bytes
        freed."""
        with self._lock:
            if (
                (
                    not self._pending_evict_flush
                    and not self._pending_idle_budget
                )
                or self._flushing_pending_evict
                or self._is_off_owner_thread()
            ):
                return 0
            self._flushing_pending_evict = True
            had_evict = self._pending_evict_flush
            run_idle_budget = self._pending_idle_budget
            self._pending_idle_budget = False
        before = self.slab_bytes()
        try:
            if had_evict:
                self.drain()
                self.compact_idle()
                self.drop_empty_extents()
                with self._lock:
                    self._reconcile_pending_evict_locked()
            if run_idle_budget:
                self.enforce_idle_budget()
        finally:
            with self._lock:
                self._flushing_pending_evict = False
        return max(0, before - self.slab_bytes())

    def _flush_pending_evict_if_owner(self) -> None:
        """Execute deferred off-thread eviction drain/compact across all peer
        pools on the engine thread."""
        for peer in list(self._budget_peers):
            if not peer._closed:
                peer.flush_pending_evict()

    def flush_reclaimed_extents_result(self) -> tuple[int, int]:
        """Non-evicting flush after APC/L0 eviction: drain quarantine, compact
        idle pages, and drop empty extents (or defer when off engine thread).
        Returns ``(freed_now, pending_bytes)``."""
        before = self.slab_bytes()
        if self._is_off_owner_thread():
            self._drain_release_queue()
            with self._lock:
                pending = self._estimate_pending_drop_bytes_locked()
                if pending > 0 or self._quarantine_pages or self._release_deque:
                    self._pending_evict_flush = True
            return 0, pending
        self.drain()
        with self._lock:
            can_compact_drop = self._estimate_pending_drop_bytes_locked() > 0
        if can_compact_drop:
            self.compact_idle(reclaim_soft_tails=False)
        self.drop_empty_extents()
        freed = max(0, before - self.slab_bytes())
        with self._lock:
            self._reconcile_pending_evict_locked()
        return freed, 0

    def flush_reclaimed_extents(self) -> int:
        """Non-evicting flush after APC/L0 eviction. Returns slab bytes freed."""
        return self.flush_reclaimed_extents_result()[0]

    def reclaim_non_evicting_result(self, want_bytes: int) -> tuple[int, int]:
        """Reclaim retired soft tails, deduplicate idle entries, and drop empty
        extents without evicting any APC/L0 entry. Returns ``(freed_now, pending)``."""
        want = max(0, int(want_bytes))
        if want <= 0:
            return 0, 0
        before = self.slab_bytes()
        if self._is_off_owner_thread():
            self._drain_release_queue()
            self.reclaim_retired_soft_tails()
            self.dedup_idle_entries()
            with self._lock:
                pending = self._estimate_pending_drop_bytes_locked()
                if pending > 0 or self._quarantine_pages or self._release_deque:
                    self._pending_evict_flush = True
            return 0, min(want, pending) if pending > 0 else 0

        def _finish_non_evicting() -> tuple[int, int]:
            freed = max(0, before - self.slab_bytes())
            with self._lock:
                self._reconcile_pending_evict_locked()
            return freed, 0

        self.drain()
        if self.drop_empty_extents() >= want:
            return _finish_non_evicting()
        soft_freed = self.reclaim_retired_soft_tails()
        with self._lock:
            can_compact_drop = self._estimate_pending_drop_bytes_locked() > 0
        if soft_freed > 0 or can_compact_drop:
            self.drain()
            self.compact_idle()
            self.drop_empty_extents()
        if before - self.slab_bytes() >= want:
            return _finish_non_evicting()
        if self.dedup_idle_entries() > 0:
            self.drain()
            self.compact_idle()
            self.drop_empty_extents()
        return _finish_non_evicting()

    def reclaim_non_evicting_bytes(self, want_bytes: int) -> int:
        """Reclaim retired soft tails, deduplicate idle entries, and drop empty
        extents without evicting any APC/L0 entry. Safe from any thread."""
        return self.reclaim_non_evicting_result(want_bytes)[0]

    def _count_deduplicable_pages(self) -> int:
        if self.pool_kind == "qsa":
            return 0
        seen_keys: set[tuple[int, tuple[Any, ...]]] = set()
        dup = 0
        for span in self._dedup_candidates.values():
            if span.is_released or not span.salted_page_hashes:
                continue
            for i, h in enumerate(span.salted_page_hashes):
                if i >= len(span.pages):
                    break
                key = (h, span.layout_sig)
                entry = self.page_hash_index.get(key)
                if entry is not None and self._page_live(entry[0], entry[1]):
                    if entry[0] != span.pages[i]:
                        dup += 1
                elif key in seen_keys:
                    dup += 1
                else:
                    seen_keys.add(key)
        return dup

    def register_evict_callback(self, fn: Callable[[int], int]) -> None:
        if fn not in self._evict_callbacks:
            self._evict_callbacks.append(fn)

    def governor_evict(self, fraction: float) -> int:
        """Governor eviction hook: drain, reclaim soft tails, dedup idle,
        evict idle APC/L0 oldest-first, compact idle, drop empty extents.
        Returns exact slab bytes freed back to the OS."""
        frac = min(1.0, max(0.0, float(fraction)))
        if frac <= 0.0:
            return 0
        before = self.slab_bytes()
        target_bytes = max(self.bytes_per_page, int(before * frac))
        return self.evict_bytes(target_bytes)

    def _total_pin_refs(self) -> int:
        with self._lock:
            return sum(
                ext.refcount[s]
                for ext in self._extents
                if ext is not None
                for s in range(ext.num_pages)
            )

    def evict_bytes_result(self, want_bytes: int) -> tuple[int, int]:
        """Reclaim at least ``want_bytes`` of slab memory if possible.
        Returns ``(freed_now, pending_bytes)``. Safe from non-engine threads:
        off-thread callers skip Metal drain/compaction, queue flush for the
        engine idle loop, and report expected droppable bytes as ``pending``."""
        want = max(0, int(want_bytes))
        if want <= 0:
            return 0, 0
        before = self.slab_bytes()
        off_thread = self._is_off_owner_thread()

        if off_thread:
            # Drain all peers' release queues before snapshotting peer_pre_pend
            # so pre-existing queued releases on a sibling peer are not
            # misattributed to a callback run below.
            peers = [p for p in list(self._budget_peers) if not p._closed]
            for p in peers:
                p.drain_releases()
            self.reclaim_retired_soft_tails()
            self.dedup_idle_entries()
            # Measure actual pending drop progress on self plus any new pending
            # freed on sibling peers by callbacks (excluding pre-existing
            # sibling pending), and return self's per-pool pending figure so
            # multi-pool callers never double-count.
            peer_pre_pend: dict[int, tuple[int, int, int]] = {}
            for p in peers:
                if p is not self:
                    with p._lock:
                        peer_pre_pend[id(p)] = (
                            p._estimate_pending_drop_bytes_locked(),
                            len(p._quarantine_pages),
                            len(p._release_deque),
                        )

            def _progress_pending_now() -> tuple[int, int]:
                with self._lock:
                    sp = self._estimate_pending_drop_bytes_locked()
                sib_delta = 0
                for p in peers:
                    if p is self:
                        continue
                    with p._lock:
                        cur_p = p._estimate_pending_drop_bytes_locked()
                    pre_p = peer_pre_pend.get(id(p), (0, 0, 0))[0]
                    if cur_p > pre_p:
                        sib_delta += cur_p - pre_p
                return sp, sp + sib_delta

            def _peers_live_pages() -> int:
                return sum(p.live_page_count() for p in peers)

            def _peers_pin_refs() -> int:
                return sum(p._total_pin_refs() for p in peers)

            self_pending, eff_pending = _progress_pending_now()
            cbs = list(self._evict_callbacks)
            ran_cb = False
            while (
                eff_pending < want
                and self_pending < self.os_evictable_bytes()
                and cbs
            ):
                prev_live = _peers_live_pages()
                prev_eff = eff_pending
                prev_refs = _peers_pin_refs()
                prev_rel_seq = self._peers_span_release_seq()
                cb_rem = max(self.bytes_per_page, want - eff_pending)
                for cb in cbs:
                    if cb_rem <= 0:
                        break
                    ev_peers = [
                        p
                        for p in peers
                        if p is self or p.os_evictable_bytes() > 0
                    ]
                    pool_before = sum(p.pool_bytes() for p in ev_peers)
                    try:
                        cb(cb_rem)
                        ran_cb = True
                    except Exception:
                        _log.debug("[paged-kv] evict callback failed", exc_info=True)
                        continue
                    for p in peers:
                        p.drain_releases()
                    unpinned = max(
                        0, pool_before - sum(p.pool_bytes() for p in ev_peers)
                    )
                    cb_rem = max(0, cb_rem - unpinned)
                self_pending, eff_pending = _progress_pending_now()
                if (
                    eff_pending <= prev_eff
                    and _peers_live_pages() >= prev_live
                    and _peers_pin_refs() >= prev_refs
                    and self._peers_span_release_seq() == prev_rel_seq
                ):
                    break
            with self._lock:
                self_pending = self._estimate_pending_drop_bytes_locked()
                if self_pending > 0 or self._quarantine_pages or self._release_deque:
                    self._pending_evict_flush = True
            if ran_cb:
                for p in peers:
                    if p is self:
                        continue
                    with p._lock:
                        now_sig = (
                            p._estimate_pending_drop_bytes_locked(),
                            len(p._quarantine_pages),
                            len(p._release_deque),
                        )
                    if now_sig != peer_pre_pend.get(id(p)) and p.has_flushable_work():
                        p.flush_reclaimed_extents_result()
            return 0, self_pending

        def _snapshot_sibling_peers() -> dict[int, tuple[int, int, int]]:
            snap: dict[int, tuple[int, int, int]] = {}
            for peer in list(self._budget_peers):
                if peer is not self and not peer._closed:
                    with peer._lock:
                        snap[id(peer)] = (
                            len(peer._quarantine_pages),
                            len(peer._release_deque),
                            peer.pool_bytes(),
                        )
            return snap

        def _flush_touched_sibling_peers(
            before_snap: dict[int, tuple[int, int, int]],
        ) -> int:
            pf_total = 0
            for peer in list(self._budget_peers):
                if peer is self or peer._closed:
                    continue
                with peer._lock:
                    now_sig = (
                        len(peer._quarantine_pages),
                        len(peer._release_deque),
                        peer.pool_bytes(),
                    )
                if now_sig != before_snap.get(id(peer)) and peer.has_flushable_work():
                    pf_now, _ = peer.flush_reclaimed_extents_result()
                    pf_total += pf_now
            return pf_total

        def _finish_evict(freed_extra: int) -> tuple[int, int]:
            freed_self = max(0, before - self.slab_bytes())
            with self._lock:
                self._reconcile_pending_evict_locked()
            return freed_self + freed_extra, 0

        self.drain()
        self.drop_empty_extents()
        if before - self.slab_bytes() >= want:
            return _finish_evict(0)
        # Step 1: reclaim retired soft tails + compact already-droppable extents.
        soft_freed = self.reclaim_retired_soft_tails()
        with self._lock:
            can_compact_drop = self._estimate_pending_drop_bytes_locked() > 0
        if soft_freed > 0 or can_compact_drop:
            self.drain()
            self.compact_idle()
            self.drop_empty_extents()
        if before - self.slab_bytes() >= want:
            return _finish_evict(0)
        # Step 2: dedup idle entries before evicting any entry.
        if self.dedup_idle_entries() > 0:
            self.drain()
            self.compact_idle()
            self.drop_empty_extents()
        if before - self.slab_bytes() >= want:
            return _finish_evict(0)
        # Step 3: evict idle APC and L0 entries oldest-first (pool._lock not
        # held), stopping immediately if os_evictable_bytes() == 0 so cached
        # pages trapped inside live extents are never wiped for 0 OS bytes.
        cbs = list(self._evict_callbacks)
        peers = [p for p in list(self._budget_peers) if not p._closed]
        freed_peers = 0
        while (
            before - self.slab_bytes() + freed_peers < want
            and self.os_evictable_bytes() > 0
            and cbs
        ):
            prev_slabs = self.slab_bytes()
            prev_live = self.live_page_count()
            prev_refs = self._total_pin_refs()
            prev_rel_seq = self._peers_span_release_seq()
            prev_freed_peers = freed_peers
            for p in peers:
                p.drain_releases()
            sib_before = _snapshot_sibling_peers()
            cb_rem = max(
                self.bytes_per_page, want - (before - prev_slabs + freed_peers)
            )
            for cb in cbs:
                if cb_rem <= 0:
                    break
                ev_peers = [
                    p
                    for p in peers
                    if p is self or p.os_evictable_bytes() > 0
                ]
                pool_before = sum(p.pool_bytes() for p in ev_peers)
                try:
                    cb(cb_rem)
                except Exception:
                    _log.debug("[paged-kv] evict callback failed", exc_info=True)
                    continue
                for p in peers:
                    p.drain_releases()
                unpinned = max(0, pool_before - sum(p.pool_bytes() for p in ev_peers))
                cb_rem = max(0, cb_rem - unpinned)
            self.drain()
            self.compact_idle()
            self.drop_empty_extents()
            freed_peers += _flush_touched_sibling_peers(sib_before)
            if (
                self.slab_bytes() >= prev_slabs
                and self.live_page_count() >= prev_live
                and self._total_pin_refs() >= prev_refs
                and self._peers_span_release_seq() == prev_rel_seq
                and freed_peers <= prev_freed_peers
            ):
                break
        return _finish_evict(freed_peers)

    def evict_bytes(self, want_bytes: int) -> int:
        """Reclaim at least ``want_bytes`` of slab memory if possible.
        Returns exact slab bytes freed synchronously."""
        return self.evict_bytes_result(want_bytes)[0]

    def _peers_span_release_seq(self) -> int:
        total = 0
        for p in list(self._budget_peers):
            if not p._closed:
                with p._lock:
                    total += p._span_release_seq
        return total

    def _evict_idle_pages(
        self, want_bytes: int, *, budget: int | None = None
    ) -> int:
        """Evict idle cached pages (even inside extents holding live rows) to
        keep combined ``pool_bytes()`` within the 0.65 idle budget. Stops as
        soon as combined peer frees satisfy ``want_bytes`` or ``budget``."""
        want = int(want_bytes)
        if want <= 0 or self._is_off_owner_thread():
            return 0
        before = self.pool_bytes()
        combined_before = self.combined_pool_bytes()
        if before <= 0:
            return 0
        cbs = list(self._evict_callbacks)
        while self.pool_bytes() > 0 and cbs:
            cur_combined = self.combined_pool_bytes()
            if combined_before - cur_combined >= want:
                break
            if budget is not None and cur_combined <= budget:
                break
            prev_pool = self.pool_bytes()
            prev_combined = cur_combined
            prev_refs = self._total_pin_refs()
            prev_rel_seq = self._peers_span_release_seq()
            rem_need = want - (combined_before - cur_combined)
            if budget is not None:
                rem_need = min(rem_need, max(0, cur_combined - budget))
            cb_rem = max(self.bytes_per_page, rem_need)
            for cb in cbs:
                if cb_rem <= 0:
                    break
                if budget is not None and self.combined_pool_bytes() <= budget:
                    break
                comb_before = self.combined_pool_bytes()
                try:
                    cb(cb_rem)
                except Exception:
                    _log.debug("[paged-kv] idle-budget callback failed", exc_info=True)
                    continue
                for peer in list(self._budget_peers):
                    if not peer._closed:
                        peer.drain_releases()
                unpinned = max(0, comb_before - self.combined_pool_bytes())
                cb_rem = max(0, cb_rem - unpinned)
            self.drain()
            with self._lock:
                can_drop = self._estimate_pending_drop_bytes_locked() > 0
            if can_drop:
                self.compact_idle(reclaim_soft_tails=False)
                self.drop_empty_extents()
            if (
                self.pool_bytes() >= prev_pool
                and self.combined_pool_bytes() >= prev_combined
                and self._total_pin_refs() >= prev_refs
                and self._peers_span_release_seq() == prev_rel_seq
            ):
                break
        return max(0, combined_before - self.combined_pool_bytes())

    def enforce_idle_budget(self) -> int:
        """Enforce unified 0.65 free-RAM idle budget across all peer pools
        (soft tails -> dedup -> evict)."""
        peers = [p for p in self._budget_peers if not p._closed]
        if not peers:
            return 0
        for peer in peers:
            peer.drain_releases()
        budget = self.idle_budget_bytes()
        before = sum(p.pool_bytes() for p in peers)
        if before <= budget:
            return 0
        if self._is_off_owner_thread():
            with self._lock:
                self._pending_idle_budget = True
            return 0
        # Step 1: reclaim retired soft tails across peers.
        for peer in peers:
            cur = sum(p.pool_bytes() for p in peers)
            if cur <= budget:
                break
            excess = cur - budget
            if peer.reclaim_retired_soft_tails(
                max_pages=math.ceil(excess / max(1, peer.bytes_per_page))
            ) > 0:
                peer.drain()
                peer.drop_empty_extents()
        # Step 2: dedup idle entries across peers.
        for peer in peers:
            cur = sum(p.pool_bytes() for p in peers)
            if cur <= budget:
                break
            excess = cur - budget
            if peer.dedup_idle_entries(
                max_pages=math.ceil(excess / max(1, peer.bytes_per_page))
            ) > 0:
                peer.drain()
                peer.drop_empty_extents()
        # Step 3a: evict peers with droppable extents first using _evict_idle_pages
        # so only the budget excess is unpinned (never wiping an entire extent on
        # a small overshoot) while still dropping any extent that becomes empty.
        for _ in range(max(1, len(peers) * 2)):
            cur = sum(p.pool_bytes() for p in peers)
            if cur <= budget:
                break
            ordered = sorted(
                (p for p in peers if p.os_evictable_bytes() > 0),
                key=lambda p: p.pool_bytes(),
                reverse=True,
            )
            if not ordered:
                break
            progressed = False
            for peer in ordered:
                cur = sum(p.pool_bytes() for p in peers)
                if cur <= budget:
                    break
                if peer.pool_bytes() <= 0:
                    continue
                prev_total = cur
                peer._evict_idle_pages(cur - budget, budget=budget)
                for sib in peers:
                    if sib is not peer:
                        sib.drain()
                        with sib._lock:
                            can_drop_s = (
                                sib._estimate_pending_drop_bytes_locked() > 0
                            )
                        if can_drop_s:
                            sib.compact_idle(reclaim_soft_tails=False)
                            sib.drop_empty_extents()
                if sum(p.pool_bytes() for p in peers) < prev_total:
                    progressed = True
            if not progressed:
                break
        # Step 3b: if idle bytes still exceed the 0.65 cap (remaining cached
        # pages share extents with live rows), reclaim idle slots down to budget.
        for _ in range(max(1, len(peers) * 2)):
            cur = sum(p.pool_bytes() for p in peers)
            if cur <= budget:
                break
            ordered = sorted(peers, key=lambda p: p.pool_bytes(), reverse=True)
            progressed = False
            for peer in ordered:
                cur = sum(p.pool_bytes() for p in peers)
                if cur <= budget:
                    break
                if peer.pool_bytes() <= 0:
                    continue
                prev_total = cur
                peer._evict_idle_pages(cur - budget, budget=budget)
                for sib in peers:
                    if sib is not peer:
                        sib.drain()
                if sum(p.pool_bytes() for p in peers) < prev_total:
                    progressed = True
            if not progressed:
                break
        for peer in peers:
            with peer._lock:
                needs_compact = peer._estimate_pending_drop_bytes_locked() > 0
                has_q = bool(peer._quarantine_pages or peer._release_deque)
            if needs_compact or has_q:
                peer.drain()
                if needs_compact:
                    peer.compact_idle(reclaim_soft_tails=False)
                peer.drop_empty_extents()
        after = sum(p.pool_bytes() for p in peers)
        return max(0, before - after)

    # ---- Page metadata helpers & unified reverse holder map -----------------

    def _ext_slot(self, page_id: int) -> tuple[Extent, int]:
        eid, slot = decode_page_id(page_id)
        ext = self._extents[eid]
        if ext is None or slot < 0 or slot >= ext.num_pages:
            raise ValueError(f"invalid page_id {page_id} (extent={eid}, slot={slot})")
        return ext, slot

    def page_generation(self, page_id: int) -> int:
        ext, slot = self._ext_slot(page_id)
        return ext.generation[slot]

    def page_owner(self, page_id: int) -> Any:
        ext, slot = self._ext_slot(page_id)
        return ext.owner_of(slot)

    def _page_live(self, page_id: int, generation: int) -> bool:
        eid, slot = decode_page_id(page_id)
        if eid < 0 or eid >= MAX_EXTENTS:
            return False
        ext = self._extents[eid]
        if ext is None or slot < 0 or slot >= ext.num_pages:
            return False
        return (
            ext.state[slot] == PAGE_LIVE
            and ext.refcount[slot] > 0
            and ext.generation[slot] == generation
        )

    def _alloc_gen(self) -> int:
        gen = self._next_gen
        self._next_gen += 1
        return gen

    def _index_set_hash(
        self, key: tuple[int, tuple[Any, ...]], page_id: int, generation: int
    ) -> None:
        old = self.page_hash_index.get(key)
        if old is not None and old[0] != page_id:
            old_keys = self._page_to_hash_keys.get(old[0])
            if old_keys is not None:
                old_keys.discard(key)
                if not old_keys:
                    self._page_to_hash_keys.pop(old[0], None)
        self.page_hash_index[key] = (int(page_id), int(generation))
        self._page_to_hash_keys.setdefault(int(page_id), set()).add(key)

    def _index_remove_page(self, page_id: int) -> None:
        pid = int(page_id)
        keys = self._page_to_hash_keys.pop(pid, None)
        if keys:
            for k in keys:
                cur = self.page_hash_index.get(k)
                if cur is not None and cur[0] == pid:
                    self.page_hash_index.pop(k, None)

    def _recompute_shared_bound(self, page_id: int) -> None:
        ext, slot = self._ext_slot(page_id)
        holders = self._holders.get(page_id)
        if not holders:
            ext.shared_bound[slot] = 0
            self._holders.pop(page_id, None)
        else:
            ext.shared_bound[slot] = max(b for _, b, _ in holders.values())

    def _add_holder(self, page_id: int, holder: Any, bound_rows: int) -> None:
        ext, slot = self._ext_slot(page_id)
        ext.refcount[slot] += 1
        bucket = self._holders.setdefault(page_id, {})
        hid = _holder_key(holder)
        prev = bucket.get(hid)
        b_int = int(bound_rows)
        # Store a weakref for live RowLease holders so leaked mapped leases
        # remain GC-collectible for finalizer cleanup and leak accounting.
        stored = weakref.ref(holder) if isinstance(holder, RowLease) else holder
        if prev is not None and not (
            isinstance(prev[0], weakref.ref) and prev[0]() is None
        ):
            bucket[hid] = (prev[0], max(prev[1], b_int), prev[2] + 1)
        else:
            bucket[hid] = (stored, b_int, 1)
        if b_int > ext.shared_bound[slot]:
            ext.shared_bound[slot] = b_int

    def attach_block_handle(
        self,
        lease: RowLease,
        page_idx: int,
        row_offset: int,
        length: int,
        layer_indices: Sequence[int],
    ) -> PagedBlockHandle | None:
        """Thread-safe locked creation and registration of one PagedBlockHandle."""
        with self._lock:
            if not lease.admitted or page_idx < 0 or page_idx >= len(lease.pages):
                return None
            self._pin_lease_write_deps_locked(lease)
            pid = lease.pages[page_idx]
            handle = PagedBlockHandle(
                self, pid, int(row_offset), int(length), layer_indices
            )
            self._add_holder(pid, handle, int(row_offset) + int(length))
            return handle

    def pin_block_handles(
        self, handles: Sequence[PagedBlockHandle]
    ) -> list[PagedBlockHandle]:
        """Thread-safe locked cloning/pinning of existing PagedBlockHandles."""
        with self._lock:
            pinned: list[PagedBlockHandle] = []
            try:
                for h in handles:
                    if getattr(h, "_released", False) or h.pool is not self:
                        raise RuntimeError("cannot pin released or foreign PagedBlockHandle")
                    ph = PagedBlockHandle(
                        self, h.page_id, h.row_offset, h.length, h.layer_indices
                    )
                    self._add_holder(ph.page_id, ph, ph.row_offset + ph.length)
                    pinned.append(ph)
            except BaseException:
                for ph in pinned:
                    ph._released = True
                    self._remove_holder(ph.page_id, ph)
                raise
            return pinned

    def _remove_holder(self, page_id: int, holder: Any) -> None:
        eid, slot = decode_page_id(page_id)
        ext = self._extents[eid]
        if ext is None or slot >= ext.num_pages:
            return
        bucket = self._holders.get(page_id)
        if bucket is not None:
            hid = _holder_key(holder)
            entry = bucket.get(hid)
            if entry is not None:
                h_obj, h_bound, h_cnt = entry
                if h_cnt > 1:
                    new_bound = h_bound
                    if isinstance(h_obj, PageSpan):
                        rem_bounds = [
                            h_obj.page_bound(idx)
                            for idx, pid in enumerate(h_obj.pages)
                            if pid == page_id
                        ]
                        if rem_bounds:
                            new_bound = max(rem_bounds)
                    bucket[hid] = (h_obj, new_bound, h_cnt - 1)
                else:
                    bucket.pop(hid, None)
            if not bucket:
                self._holders.pop(page_id, None)
        self._recompute_shared_bound(page_id)
        if ext.refcount[slot] > 0:
            ext.refcount[slot] -= 1
        if ext.refcount[slot] == 0 and ext.owner_of(slot) is None:
            self._quarantine_page(page_id)
        elif ext.owner_of(slot) is None:
            # Lower fill_mark to shared_bound if no live owner holds it.
            if ext.fill_mark[slot] > ext.shared_bound[slot]:
                ext.fill_mark[slot] = ext.shared_bound[slot]

    def _quarantine_page(self, page_id: int) -> None:
        eid, slot = decode_page_id(page_id)
        ext = self._extents[eid]
        if ext is None or slot >= ext.num_pages:
            return
        if ext.state[slot] != PAGE_LIVE:
            return
        ext.state[slot] = PAGE_QUARANTINE
        ext.generation[slot] = self._alloc_gen()
        ext.owner[slot] = None
        ext.live_readers[slot] = 0
        ext.fill_mark[slot] = 0
        ext.shared_bound[slot] = 0
        ext.refcount[slot] = 0
        self._holders.pop(page_id, None)
        self._index_remove_page(page_id)
        self._quarantine_pages.append((self._epoch, page_id))

    # ---- Stream, bound session & mx.depends tracking ------------------------

    def note_writer_stream(self, stream: Any = None) -> None:
        s = stream if stream is not None else mx.default_stream(mx.default_device())
        self._writer_streams[s] = threading.get_ident()

    def note_bound_session(self, sid: int) -> None:
        self._bound_sessions.add(int(sid))

    def clear_bound_session(self, sid: int) -> None:
        self._bound_sessions.discard(int(sid))

    def _invalidate_slab_history_locked(
        self, layer_idx: int, extent_id: int
    ) -> None:
        key = (int(layer_idx), int(extent_id))
        seq = self._slab_write_seq.get(key, 0) + 1
        self._slab_write_seq[key] = seq
        self._slab_write_trunc[key] = seq
        self._slab_write_log.pop(key, None)

    def note_slab_write(
        self, layer_idx: int, extent_id: int, arr: Any, lease_id: int = 0
    ) -> None:
        deps = tuple(arr) if isinstance(arr, (tuple, list)) else (arr,)
        key = (int(layer_idx), int(extent_id))
        lid = int(lease_id)
        with self._lock:
            self._bind_owner_thread()
            bucket = self._last_write_deps.setdefault(key, {})
            bucket[lid] = deps
            seq = self._slab_write_seq.get(key, 0) + 1
            self._slab_write_seq[key] = seq
            log = self._slab_write_log.setdefault(key, [])
            log.append((seq, frozenset((lid,)) if lid != 0 else None))
            if len(log) > 64:
                drop_seq, _ = log.pop(0)
                self._slab_write_trunc[key] = drop_seq

    def get_slab_write_dep(
        self, layer_idx: int, extent_id: int, lease_id: int
    ) -> tuple[mx.array, ...] | None:
        with self._lock:
            bucket = self._last_write_deps.get((int(layer_idx), int(extent_id)))
            return None if bucket is None else bucket.get(int(lease_id))

    def restore_slab_write_dep(
        self,
        layer_idx: int,
        extent_id: int,
        lease_id: int,
        old_dep: tuple[mx.array, ...] | None,
    ) -> None:
        key = (int(layer_idx), int(extent_id))
        lid = int(lease_id)
        with self._lock:
            bucket = self._last_write_deps.get(key)
            changed = False
            if old_dep is None:
                if bucket is not None and lid in bucket:
                    bucket.pop(lid, None)
                    changed = True
                    if not bucket:
                        self._last_write_deps.pop(key, None)
            else:
                if bucket is None:
                    bucket = self._last_write_deps[key] = {}
                prev_dep = bucket.get(lid)
                if prev_dep is not old_dep and (
                    prev_dep is None
                    or len(prev_dep) != len(old_dep)
                    or any(a is not b for a, b in zip(prev_dep, old_dep))
                ):
                    bucket[lid] = old_dep
                    changed = True
            if changed:
                if lid < 0 and bucket is not None and (-lid) in bucket:
                    self._rolled_back_pins.add((key[0], key[1], -lid))
                seq = self._slab_write_seq.get(key, 0) + 1
                self._slab_write_seq[key] = seq
                log = self._slab_write_log.setdefault(key, [])
                log.append((seq, frozenset((lid,)) if lid != 0 else None))
                if len(log) > 64:
                    drop_seq, _ = log.pop(0)
                    self._slab_write_trunc[key] = drop_seq

    def append_slab_write_deps(
        self,
        layer_idx: int,
        extent_id: int,
        extra: Sequence[mx.array],
        *,
        lease_id: int,
    ) -> None:
        """Merge extra write-ordering deps into a lease's slab-write bucket so
        the next slab read evaluates them and releases prior references."""
        add = tuple(a for a in extra if isinstance(a, mx.array))
        if not add:
            return
        key = (int(layer_idx), int(extent_id))
        lid = int(lease_id)
        with self._lock:
            self._bind_owner_thread()
            bucket = self._last_write_deps.setdefault(key, {})
            cur = bucket.get(lid) or ()
            seen = {id(a) for a in cur}
            merged = cur + tuple(a for a in add if id(a) not in seen)
            bucket[lid] = merged
            seq = self._slab_write_seq.get(key, 0) + 1
            self._slab_write_seq[key] = seq
            log = self._slab_write_log.setdefault(key, [])
            log.append((seq, frozenset((lid,)) if lid != 0 else None))
            if len(log) > 64:
                drop_seq, _ = log.pop(0)
                self._slab_write_trunc[key] = drop_seq

    def _lease_extent_ids(self, lease: RowLease) -> tuple[int, ...]:
        if not lease.admitted or not lease.pages:
            return ()
        if lease.single_run and int(lease.extent_id) >= 0:
            return (int(lease.extent_id),)
        return tuple(
            dict.fromkeys(
                eid
                for pid in lease.pages
                if (eid := decode_page_id(pid)[0]) >= 0
            )
        )

    def append_lease_extra_deps(
        self,
        layer_idx: int,
        lease: RowLease,
        extra: Sequence[mx.array],
    ) -> None:
        """Attach extra write-ordering deps across every distinct extent in
        ``lease.pages``."""
        for eid in self._lease_extent_ids(lease):
            self.append_slab_write_deps(
                layer_idx, eid, extra, lease_id=lease._holder_key
            )

    def get_lease_write_deps(
        self, layer_idx: int, lease_id: int
    ) -> dict[int, tuple[mx.array, ...]]:
        """Snapshot per-extent write deps recorded for ``lease_id`` on
        ``layer_idx``."""
        li = int(layer_idx)
        lid = int(lease_id)
        with self._lock:
            out: dict[int, tuple[mx.array, ...]] = {}
            for (k_li, eid), bucket in self._last_write_deps.items():
                if k_li == li:
                    dep = bucket.get(lid)
                    if dep is not None:
                        out[eid] = dep
            return out

    def restore_lease_write_deps(
        self,
        layer_idx: int,
        lease_id: int,
        saved: dict[int, tuple[mx.array, ...]] | None,
    ) -> None:
        """Restore per-extent write deps for ``lease_id`` on ``layer_idx``,
        removing entries added after the snapshot."""
        saved_map = saved or {}
        li = int(layer_idx)
        lid = int(lease_id)
        with self._lock:
            cur_eids = {
                eid
                for (k_li, eid), bucket in self._last_write_deps.items()
                if k_li == li and lid in bucket
            }
            for eid in sorted(set(saved_map) | cur_eids):
                self.restore_slab_write_dep(li, eid, lid, saved_map.get(eid))

    def _pin_lease_write_deps_locked(self, lease: RowLease) -> None:
        """Pin a lease's current lazy slab write deps under its positive epoch
        key ``-lease._holder_key`` across every extent in ``lease.pages`` so
        retire=False span/block captures survive an unretired abort or in-place
        reset without unbounded growth across repeated captures."""
        eids = self._lease_extent_ids(lease)
        if not eids:
            return
        lid = lease._holder_key
        pos_key = -lid
        if pos_key <= 0:
            return
        to_evict: list[tuple[int, int, int, tuple[mx.array, ...]]] = []
        for eid in eids:
            for li in range(self.num_layers):
                bucket = self._last_write_deps.get((li, eid))
                if bucket is None:
                    continue
                dep = bucket.get(lid)
                if dep is None:
                    continue
                rb_key = (li, eid, pos_key)
                if rb_key in self._rolled_back_pins and pos_key in bucket:
                    prev_pin = bucket[pos_key]
                    seen_p = {id(a) for a in prev_pin}
                    bucket[pos_key] = prev_pin + tuple(
                        a for a in dep if id(a) not in seen_p
                    )
                else:
                    bucket[pos_key] = dep
                pos_keys = [k for k in bucket if k > 0 and k != pos_key]
                if len(pos_keys) >= 32:
                    pos_keys.sort()
                    for old_k in pos_keys[:-16]:
                        old_dep = bucket.get(old_k)
                        if old_dep is not None:
                            to_evict.append((li, eid, old_k, old_dep))
        if to_evict:
            self._flush_active_bound_sessions_locked()
            evict_arrs: list[mx.array] = []
            for li, eid, _old_k, old_dep in to_evict:
                if old_dep:
                    ext = self._extents[eid]
                    if ext is not None and ext.slabs[li] is not None:
                        dep_slab = mx.depends(ext.slabs[li], list(old_dep))
                        ext.slabs[li] = dep_slab
                        evict_arrs.append(dep_slab)
                        wkey = (li, eid)
                        seq = self._slab_write_seq.get(wkey, 0) + 1
                        self._slab_write_seq[wkey] = seq
                        log = self._slab_write_log.setdefault(wkey, [])
                        log.append((seq, None))
                        if len(log) > 64:
                            drop_seq, _ = log.pop(0)
                            self._slab_write_trunc[wkey] = drop_seq
                    evict_arrs.extend(old_dep)
            if evict_arrs:
                cur_stream = mx.default_stream(mx.default_device())
                mx.async_eval(*evict_arrs)
                self.note_writer_stream(cur_stream)
            for li, eid, old_k, _old_dep in to_evict:
                key = (li, eid)
                bucket = self._last_write_deps.get(key)
                if bucket is not None:
                    bucket.pop(old_k, None)
                    if not bucket:
                        self._last_write_deps.pop(key, None)
                self._rolled_back_pins.discard((li, eid, old_k))

    def _flush_active_bound_sessions_locked(self) -> None:
        """Commit any open bound Metal command buffer that wrote to this pool
        (or a budget peer) before mx.eval / mx.async_eval / bound_wait."""
        sids: set[int] = set()
        for peer in self._budget_peers:
            if peer._bound_sessions:
                sids.update(peer._bound_sessions)
        if not sids:
            return
        import sys

        vb = sys.modules.get("gmlx.models.qwen4_exp.verify_bound")
        if vb is None:
            return
        cur_fn = getattr(vb, "current", None)
        s_vb = cur_fn() if callable(cur_fn) else None
        if (
            s_vb is not None
            and getattr(s_vb, "open", False)
            and int(getattr(s_vb, "sid", -1)) in sids
        ):
            s_vb.flush()

    def _wait_bound_sessions_locked(
        self, peers: Sequence[PagePool], *, best_effort: bool = False
    ) -> None:
        """Wait on registered bound sessions across ``peers``, discarding each
        session id as it completes and dropping the thread-local session on
        command-buffer RuntimeError."""
        bound_wait = getattr(self._kq, "bound_wait", None)
        if not callable(bound_wait):
            for peer in peers:
                peer._bound_sessions.clear()
            return
        seen_sids: set[int] = set()
        for peer in peers:
            for sid in list(peer._bound_sessions):
                if sid in seen_sids:
                    peer._bound_sessions.discard(sid)
                    continue
                seen_sids.add(sid)
                try:
                    bound_wait(sid)
                except ValueError:
                    # Bound session already closed by verify_bound._drop().
                    pass
                except RuntimeError:
                    import sys

                    vb = sys.modules.get(
                        "gmlx.models.qwen4_exp.verify_bound"
                    )
                    drop_fn = getattr(vb, "_drop", None)
                    if callable(drop_fn):
                        cur_fn = getattr(vb, "current", None)
                        cur_s = cur_fn() if callable(cur_fn) else None
                        local_held = getattr(
                            getattr(vb, "_local", None), "sid", None
                        )
                        matches_thread = (
                            cur_s is not None
                            and int(getattr(cur_s, "sid", -1)) == sid
                        ) or (
                            local_held is not None
                            and int(getattr(local_held, "sid", -1)) == sid
                        )
                        if matches_thread:
                            try:
                                drop_fn()
                            except Exception:  # noqa: S110 - best-effort drop
                                pass
                    if best_effort:
                        _log.debug(
                            "[paged-kv] close bound_wait failed",
                            exc_info=True,
                        )
                    else:
                        raise
                except Exception:
                    if best_effort:
                        _log.debug(
                            "[paged-kv] close bound_wait skipped",
                            exc_info=True,
                        )
                    else:
                        raise
                finally:
                    for p in peers:
                        p._bound_sessions.discard(sid)

    def slab_for_read(self, layer_idx: int, extent_id: int) -> mx.array:
        with self._lock:
            ext = self._extents[extent_id]
            if ext is None or ext.slabs[layer_idx] is None:
                raise RuntimeError(
                    f"slab missing for layer={layer_idx}, extent={extent_id}"
                )
            slab = ext.slabs[layer_idx]
            assert slab is not None
            bucket = self._last_write_deps.get((int(layer_idx), int(extent_id)))
            if bucket:
                all_deps: list[mx.array] = []
                seen_ids: set[int] = set()
                for deps in bucket.values():
                    for a in deps:
                        aid = id(a)
                        if aid not in seen_ids:
                            seen_ids.add(aid)
                            all_deps.append(a)
                if all_deps:
                    return mx.depends(slab, all_deps)
            return slab

    def update_layer_slabs(
        self,
        layer_idx: int,
        new_slabs: Sequence[mx.array],
        *,
        writer_leases: frozenset[int] | None = None,
    ) -> None:
        """Chain returned slab handles from kv_pool_scatter/copy_rows/fill."""
        li = int(layer_idx)
        with self._lock:
            for eid, s in enumerate(new_slabs):
                ext = self._extents[eid]
                if ext is not None and ext.slabs[li] is not None:
                    ext.slabs[li] = s
                    key = (li, eid)
                    bucket_u = self._last_write_deps.get(key)
                    if bucket_u is not None:
                        kept_pins = {
                            k: v for k, v in bucket_u.items() if k > 0
                        }
                        if kept_pins:
                            self._last_write_deps[key] = kept_pins
                        else:
                            self._last_write_deps.pop(key, None)
                            for rbk in [
                                k
                                for k in self._rolled_back_pins
                                if k[0] == li and k[1] == eid
                            ]:
                                self._rolled_back_pins.discard(rbk)
                    seq = self._slab_write_seq.get(key, 0) + 1
                    self._slab_write_seq[key] = seq
                    log = self._slab_write_log.setdefault(key, [])
                    log.append((seq, writer_leases))
                    if len(log) > 64:
                        drop_seq, _ = log.pop(0)
                        self._slab_write_trunc[key] = drop_seq

    def snapshot_layer_slabs(
        self, layer_idx: int
    ) -> list[tuple[int, mx.array | None, int, dict[int, tuple[mx.array, ...]]]]:
        """Capture per-extent slab handles, write sequence numbers, and pending
        write dependencies for rollback."""
        li = int(layer_idx)
        with self._lock:
            return [
                (
                    i,
                    ext.slabs[li],
                    self._slab_write_seq.get((li, i), 0),
                    dict(self._last_write_deps.get((li, i)) or ()),
                )
                for i, ext in enumerate(self._extents)
                if ext is not None and li < len(ext.slabs)
            ]

    def restore_layer_slabs(
        self,
        layer_idx: int,
        snap: Sequence[tuple[Any, ...]] | None,
        lease_ids: frozenset[int],
    ) -> None:
        """Restore captured slab handles unless another lease wrote to the extent."""
        if not snap:
            return
        li = int(layer_idx)
        with self._lock:
            for item in snap:
                eid, old_slab, snap_seq = int(item[0]), item[1], int(item[2])
                saved_deps = item[3] if len(item) >= 4 else None
                ext = self._extents[eid] if 0 <= eid < len(self._extents) else None
                if ext is None or li >= len(ext.slabs):
                    continue
                cur_slab = ext.slabs[li]
                if (
                    old_slab is None
                    or cur_slab is None
                    or old_slab.shape != cur_slab.shape
                ):
                    continue
                key = (li, eid)
                if snap_seq < self._slab_write_trunc.get(key, 0):
                    continue
                log = self._slab_write_log.get(key)
                if log is not None and any(
                    w_lids is None or not w_lids.issubset(lease_ids)
                    for s_num, w_lids in log
                    if s_num > snap_seq
                ):
                    continue
                ext.slabs[li] = old_slab
                if saved_deps:
                    bucket = self._last_write_deps.setdefault(key, {})
                    for fk, fdep in saved_deps.items():
                        if (
                            fk not in lease_ids
                            and fk not in bucket
                            and fk not in self._aborted_lease_keys
                        ):
                            bucket[fk] = fdep
                    if not bucket:
                        self._last_write_deps.pop(key, None)

    def _kq_slabs_for_layer(
        self, layer_idx: int
    ) -> tuple[list[mx.array], list[int], list[int]]:
        """Build (slabs, extent_pages, region_offsets) for kq pool ops."""
        li = int(layer_idx)
        with self._lock:
            streams = self._layer_streams[li]
            if not streams:
                raise RuntimeError(f"layer {li} is not bound")
            max_eid = -1
            for eid in range(MAX_EXTENTS - 1, -1, -1):
                if self._extents[eid] is not None:
                    max_eid = eid
                    break
            if max_eid < 0:
                raise RuntimeError("PagePool has no allocated extents")
            slabs: list[mx.array] = []
            ext_pages: list[int] = []
            reg_offsets: list[int] = []
            for eid in range(max_eid + 1):
                ext = self._extents[eid]
                if ext is not None:
                    if ext.slabs[li] is None:
                        self._alloc_extent_layer_slab(ext, li)
                    slabs.append(self.slab_for_read(li, eid))
                    ext_pages.append(ext.num_pages)
                    reg_offsets.extend(ext.region_offsets[li])
                else:
                    # 1-page placeholder slab for an empty interior extent hole.
                    hole = self._hole_slabs.get(li)
                    if hole is None:
                        offs = []
                        cur = 0
                        for s in streams:
                            offs.append(cur)
                            cur += _stream_region_bytes(s, 1, self.page_size)
                        tot = _align_up(cur, REGION_ALIGN_BYTES)
                        arr = mx.zeros((tot // 8,), dtype=mx.uint64)
                        mx.eval(arr)
                        hole = (arr, offs)
                        self._hole_slabs[li] = hole
                    slabs.append(hole[0])
                    ext_pages.append(1)
                    reg_offsets.extend(hole[1])
            return slabs, ext_pages, reg_offsets

    # ---- Thread-safe release queue & cross-stream drain() -------------------

    def queue_release(self, item: Any) -> None:
        """Thread-safe release enqueue (governor callback, disk writer, finalizer)."""
        self._release_deque.append(item)

    def _release_span_threadsafe(self, span: PageSpan) -> None:
        if self._is_off_owner_thread():
            self.queue_release(("span_pages", span))
            return
        with self._lock:
            self._release_span_pages(span)

    def _release_block_handle_threadsafe(self, handle: PagedBlockHandle) -> None:
        if self._is_off_owner_thread():
            self.queue_release(("block_handle", handle))
            return
        with self._lock:
            self._release_block_handle(handle)

    def _drain_release_queue(self) -> int:
        n = 0
        with self._lock:
            while self._release_deque:
                try:
                    item = self._release_deque.popleft()
                except IndexError:
                    break
                n += 1
                if isinstance(item, PageSpan):
                    item.release(_direct=True)
                elif isinstance(item, LayerPageSpan):
                    item.release(_direct=True)
                elif isinstance(item, PagedBlockHandle):
                    item.release(_direct=True)
                elif isinstance(item, RowLease):
                    self._release_lease_now(item)
                elif isinstance(item, tuple) and len(item) == 2 and item[0] == "span_pages":
                    self._release_span_pages(item[1])
                elif isinstance(item, tuple) and len(item) == 2 and item[0] == "block_handle":
                    self._release_block_handle(item[1])
                elif isinstance(item, tuple) and len(item) >= 3 and item[0] == "leaked_box":
                    row = item[1]
                    pages = item[2]
                    p_span = item[3] if len(item) > 3 else None
                    p_blks = item[4] if len(item) > 4 else None
                    shared_n = int(item[5]) if len(item) > 5 else 0
                    lease_id = int(item[6]) if len(item) > 6 else 0
                    self._release_leaked_raw(
                        row, pages, p_span, p_blks, shared_n, lease_id
                    )
        return n

    def _release_leaked_raw(
        self,
        table_row: int,
        pages: Sequence[int],
        pending_span: PageSpan | None = None,
        pending_blocks: Sequence[PagedBlockHandle] | None = None,
        shared_prefix_pages: int = 0,
        lease_id: int = 0,
    ) -> None:
        if pending_span is not None:
            pending_span.unpin()
        if pending_blocks:
            for b in pending_blocks:
                b.release()
        if lease_id != 0:
            self._aborted_lease_keys.add(lease_id)
            for key in list(self._last_write_deps.keys()):
                bucket = self._last_write_deps.get(key)
                if bucket is not None:
                    bucket.pop(lease_id, None)
                    if not bucket:
                        self._last_write_deps.pop(key, None)
        for i, pid in enumerate(pages):
            eid, slot = decode_page_id(pid)
            ext = self._extents[eid]
            if ext is None or slot >= ext.num_pages:
                continue
            if i < shared_prefix_pages:
                if ext.live_readers[slot] > 0:
                    ext.live_readers[slot] -= 1
                holders = self._holders.get(pid)
                if holders is not None and lease_id in holders:
                    h_obj, h_bound, h_cnt = holders[lease_id]
                    if h_cnt > 1:
                        holders[lease_id] = (h_obj, h_bound, h_cnt - 1)
                    else:
                        holders.pop(lease_id, None)
                    if not holders:
                        self._holders.pop(pid, None)
                        ext.shared_bound[slot] = 0
                    else:
                        ext.shared_bound[slot] = max(
                            b for _, b, _ in holders.values()
                        )
            else:
                owner = ext.owner_of(slot)
                if owner is None or getattr(owner, "_holder_key", None) == lease_id:
                    ext.owner[slot] = None
                    ext.fill_mark[slot] = ext.shared_bound[slot]
            if ext.refcount[slot] > 0:
                ext.refcount[slot] -= 1
            if ext.refcount[slot] == 0 and ext.owner_of(slot) is None:
                self._quarantine_page(pid)
            elif (
                ext.refcount[slot] > 0
                and ext.owner_of(slot) is None
                and ext.live_readers[slot] == 0
            ):
                self._pending_idle_budget = True
        if table_row >= 0:
            self._quarantine_rows.append((self._epoch, table_row))

    def drain(self) -> int:
        """Synchronize all writer streams and bound sessions, recycle quarantine.

        Strictly mechanical: never runs compaction, eviction, or external lock
        callbacks. Does NOT bind ``_owner_thread_id`` and safely skips Metal
        sync when called off the owner thread.
        """
        with self._lock:
            if self._is_off_owner_thread():
                self._drain_release_queue()
                return 0
            return self._drain_locked()

    def _drain_locked(self) -> int:
        self._drain_release_queue()
        if self._is_off_owner_thread():
            return 0
        target_epoch = self._epoch
        self._epoch += 1
        self.pool_drain_count += 1

        # Commit any open bound session before evaluating pending slab graphs.
        self._flush_active_bound_sessions_locked()

        # Materialize live lazy slab writes across this pool and its budget
        # peers (both single-run _last_write_deps and batched ext.slabs chains)
        # before synchronizing and recycling quarantined pages or table rows so
        # unevaluated ops never read recycled or audit-filled pages.
        pending_deps: list[mx.array] = []
        for peer in self._budget_peers:
            for bucket in list(peer._last_write_deps.values()):
                for deps in list(bucket.values()):
                    pending_deps.extend(deps)
            for ext in list(peer._extents):
                if ext is not None:
                    for slab in list(ext.slabs):
                        if slab is not None:
                            pending_deps.append(slab)
        if pending_deps:
            mx.eval(*pending_deps)

        # Synchronize default stream, writer streams owned by this thread
        # across budget peers (which share self._lock), and generation_stream.
        cur_tid = threading.get_ident()
        streams_to_sync: list[Any] = [mx.default_stream(mx.default_device())]
        synced_by_peer: list[tuple[PagePool, list[Any]]] = []
        for peer in self._budget_peers:
            p_keys: list[Any] = []
            for s, owner_tid in list(peer._writer_streams.items()):
                if owner_tid == cur_tid:
                    p_keys.append(s)
                    if s not in streams_to_sync:
                        streams_to_sync.append(s)
            if p_keys:
                synced_by_peer.append((peer, p_keys))
        try:
            from gmlx.spec import helpers as _spec_helpers

            gs = getattr(_spec_helpers, "generation_stream", None)
            if gs is not None and gs not in streams_to_sync:
                streams_to_sync.append(gs)
        except Exception:  # noqa: S110 - spec helpers optional on minimal imports
            pass
        for s in streams_to_sync:
            mx.synchronize(s)
        for peer, p_keys in synced_by_peer:
            for s in p_keys:
                peer._writer_streams.pop(s, None)

        # Wait on any active bound command-buffer sessions across budget peers.
        self._wait_bound_sessions_locked(self._budget_peers, best_effort=False)

        # All in-flight writes across budget peers have completed; clear deps
        # and invalidate pre-drain slab rollback history.
        for peer in self._budget_peers:
            peer._last_write_deps.clear()
            peer._aborted_lease_keys.clear()
            peer._rolled_back_pins.clear()
            for eid, ext in enumerate(peer._extents):
                if ext is not None:
                    for li in range(len(ext.slabs)):
                        peer._invalidate_slab_history_locked(li, eid)

        # Collect quarantined pages with free_epoch <= target_epoch.
        recycled: list[int] = []
        while self._quarantine_pages and self._quarantine_pages[0][0] <= target_epoch:
            _, pid = self._quarantine_pages.popleft()
            eid, slot = decode_page_id(pid)
            ext = self._extents[eid]
            if ext is not None and slot < ext.num_pages and ext.state[slot] == PAGE_QUARANTINE:
                recycled.append(pid)

        # Under GMLX_KV_PAGED_AUDIT=1, fill recycled pages with 0xFF (NaN)
        # before returning them to PAGE_FREE so stale readers surface loudly.
        if recycled and paged_audit_enabled():
            self._audit_fill_pages([(pid, 0, self.page_size) for pid in recycled])

        for pid in recycled:
            eid, slot = decode_page_id(pid)
            ext = self._extents[eid]
            if ext is not None and slot < ext.num_pages:
                ext.state[slot] = PAGE_FREE
                ext.refcount[slot] = 0
                ext.fill_mark[slot] = 0
                ext.owner[slot] = None
                ext.shared_bound[slot] = 0
                ext.last_stream[slot] = None

        # Recycle quarantined table rows.
        while self._quarantine_rows and self._quarantine_rows[0][0] <= target_epoch:
            _, row = self._quarantine_rows.popleft()
            self._write_table_row(row, ())
            self._free_rows.append(row)

        return len(recycled)

    def _audit_fill_pages(
        self, ranges: Sequence[tuple[int, int, int]]
    ) -> None:
        """Fill (page_id, first_row, rows) with 0xFF across all bound layers.

        Streams are grouped by ``tokens_per_row`` so mixed-rate layers (such as
        QSA with tpr=1 K/V/ik/pos beside tpr=ratio blocks) fill tpr=1 streams
        at exact token ranges and tpr>1 streams inward-aligned to whole records.
        """
        if not ranges:
            return
        clean = [(int(p), int(r0), int(n)) for p, r0, n in ranges if int(n) > 0]
        if not clean:
            return
        base_arr: mx.array | None = None
        outs: list[mx.array] = []
        for li in range(self.num_layers):
            streams = self._layer_streams[li]
            if not streams or li in self._refused_layers:
                continue
            by_tpr: dict[int, list[int]] = {}
            for si, s in enumerate(streams):
                by_tpr.setdefault(int(s.tokens_per_row), []).append(si)
            for tpr, s_indices in by_tpr.items():
                if tpr <= 1:
                    if base_arr is None:
                        base_arr = mx.array(clean, dtype=mx.int32)
                        mx.eval(base_arr)
                    layer_arr = base_arr
                else:
                    aligned: list[list[int]] = []
                    for p_id, r0, n in clean:
                        a0 = ((r0 + tpr - 1) // tpr) * tpr
                        a1 = ((r0 + n) // tpr) * tpr
                        if a1 > a0:
                            aligned.append([p_id, a0, a1 - a0])
                    if not aligned:
                        continue
                    layer_arr = mx.array(aligned, dtype=mx.int32)
                    mx.eval(layer_arr)
                slabs, ext_pages, reg_offsets, sub_streams = (
                    self._subset_slabs_and_streams(li, s_indices)
                )
                filled = self._kq.kv_pool_fill(
                    slabs,
                    ext_pages,
                    reg_offsets,
                    sub_streams,
                    layer_arr,
                    self.page_size,
                )
                self.update_layer_slabs(li, filled)
                outs.extend(filled)
        if outs:
            mx.eval(*outs)
            mx.synchronize()

    # ---- Table row allocation -----------------------------------------------

    def _alloc_table_row(self) -> int:
        if not self._free_rows:
            self._drain_locked()
        if not self._free_rows:
            raise PagePoolCapacityLimitError(
                f"PagePool exhausted all {self.max_rows} table rows"
            )
        return self._free_rows.popleft()

    # ---- Contiguous-run placement & shortfall ladder ------------------------

    def _find_contiguous_run(
        self,
        need_pages: int,
        *,
        prefer_extent_pages: int | None = None,
    ) -> tuple[int, int] | None:
        """Find (extent_id, start_slot) for ``need_pages`` contiguous FREE slots.

        Rule 2: prefer runs not immediately behind a live row or a retired soft
        tail, then best fit (tie-breaking on prefer_extent_pages). Small
        admissions (< 25% of run length) go at the far end of the chosen run.
        """
        need = max(1, int(need_pages))
        soft_tail_pids: set[int] = set()
        for sp in self._retired_soft_tails.values():
            soft_tail_pids.update(sp.soft_tail)

        preferred: list[tuple[int, int, int, int, int]] = []
        fallback: list[tuple[int, int, int, int, int]] = []
        for eid, ext in enumerate(self._extents):
            if ext is None or ext.num_pages < need:
                continue
            same_size_rank = (
                0
                if (prefer_extent_pages is not None and ext.num_pages == prefer_extent_pages)
                else 1
            )
            for s, length in ext.free_runs():
                if length < need:
                    continue
                behind_live = s > 0 and ext.owner_of(s - 1) is not None
                behind_soft = (
                    s > 0 and encode_page_id(eid, s - 1) in soft_tail_pids
                )
                cand = (same_size_rank, length, eid, s, length)
                if not behind_live and not behind_soft:
                    preferred.append(cand)
                else:
                    fallback.append(cand)

        pool_cands = preferred if preferred else fallback
        if not pool_cands:
            return None
        pool_cands.sort(key=lambda c: (c[0], c[1], c[2]))
        _, _, eid, s, run_len = pool_cands[0]
        # Far-end small admission rule (< 25% of chosen free run).
        if need < SMALL_ADMIT_FRAC * run_len:
            start_slot = s + run_len - need
        else:
            start_slot = s
        return eid, start_slot

    def _try_alloc_contiguous_locked(
        self,
        need: int,
        *,
        prefer_extent_pages: int | None = None,
    ) -> tuple[list[int], bool] | None:
        """Shortfall steps 0..4 under self._lock (never invokes external evict callbacks)."""
        self._drain_release_queue()

        # Fast path: existing free run.
        hit = self._find_contiguous_run(
            need, prefer_extent_pages=prefer_extent_pages
        )
        if hit is not None:
            return self._claim_run(hit[0], hit[1], need), True

        # Step 1: drain quarantine if non-empty.
        if self._quarantine_pages:
            self._drain_locked()
            hit = self._find_contiguous_run(
                need, prefer_extent_pages=prefer_extent_pages
            )
            if hit is not None:
                return self._claim_run(hit[0], hit[1], need), True

        # Step 2: add a new extent (respecting headroom so steps 3-5 run first).
        if need <= self.max_pages_by_ceiling():
            ext = self._allocate_extent(need, allow_floor=False)
            if ext is not None:
                hit = self._find_contiguous_run(
                    need, prefer_extent_pages=prefer_extent_pages
                )
                if hit is not None:
                    return self._claim_run(hit[0], hit[1], need), True

        # Step 3: reclaim retired soft tails from the far end.
        if self.reclaim_retired_soft_tails() > 0:
            self._drain_locked()
            hit = self._find_contiguous_run(
                need, prefer_extent_pages=prefer_extent_pages
            )
            if hit is not None:
                return self._claim_run(hit[0], hit[1], need), True

        # Step 4: dedup idle entries oldest-first via page_hash_index.
        if self.dedup_idle_entries() > 0:
            self._drain_locked()
            hit = self._find_contiguous_run(
                need, prefer_extent_pages=prefer_extent_pages
            )
            if hit is not None:
                return self._claim_run(hit[0], hit[1], need), True

        return None

    def _alloc_contiguous_run_with_shortfall(
        self,
        need_pages: int,
        *,
        prefer_extent_pages: int | None = None,
        allow_split: bool = True,
    ) -> tuple[list[int], bool]:
        """Allocate ``need_pages`` following Rule 4 shortfall ladder.

        IMPORTANT: Must be called WITHOUT ``self._lock`` held so Step 5
        eviction callbacks (which acquire ``apc_manager.lock -> pool._lock``)
        never invert lock ordering.

        Returns ``(page_ids, is_single_run)``.
        """
        need = max(1, int(need_pages))
        with self._lock:
            got = self._try_alloc_contiguous_locked(
                need, prefer_extent_pages=prefer_extent_pages
            )
            if got is not None:
                return got
            want_bytes = need * self.bytes_per_page
            cbs = list(self._evict_callbacks)

        # Step 5: evict idle APC and L0 entries oldest-first (pool._lock NOT held),
        # then re-acquire pool._lock to drain, compact idle pages, and retry.
        for cb in cbs:
            try:
                cb(want_bytes)
            except Exception:
                _log.debug("[paged-kv] shortfall evict callback failed", exc_info=True)
            with self._lock:
                self._drain_locked()
                self.compact_idle()
                hit = self._find_contiguous_run(
                    need, prefer_extent_pages=prefer_extent_pages
                )
                if hit is not None:
                    return self._claim_run(hit[0], hit[1], need), True
                self.drop_empty_extents()
                if need <= self.max_pages_by_ceiling():
                    ext = self._allocate_extent(need, allow_floor=False)
                    if ext is not None:
                        hit = self._find_contiguous_run(
                            need, prefer_extent_pages=prefer_extent_pages
                        )
                        if hit is not None:
                            return self._claim_run(hit[0], hit[1], need), True

        # Step 6: split across available runs (allowing 1-page fit floor even
        # when estimated headroom < bytes_per_page, matching dense KVCache).
        with self._lock:
            if not allow_split:
                return [], False
            picked = self._alloc_split_pages(need)
            is_single = bool(picked) and all(
                decode_page_id(pid)
                == (decode_page_id(picked[0])[0], decode_page_id(picked[0])[1] + i)
                for i, pid in enumerate(picked)
            )
            return picked, is_single

    def _claim_run(self, eid: int, start_slot: int, count: int) -> list[int]:
        ext = self._extents[eid]
        assert ext is not None
        pids = []
        for s in range(start_slot, start_slot + count):
            assert ext.state[s] == PAGE_FREE
            ext.state[s] = PAGE_LIVE
            ext.generation[s] = self._alloc_gen()
            ext.refcount[s] = 1
            ext.fill_mark[s] = 0
            ext.shared_bound[s] = 0
            ext.owner[s] = None
            pids.append(encode_page_id(eid, s))
        return pids

    def _alloc_split_pages(self, need: int) -> list[int]:
        picked: list[int] = []
        while len(picked) < need:
            rem = need - len(picked)
            found_any = False
            for eid, ext in enumerate(self._extents):
                if ext is None:
                    continue
                for s, length in ext.free_runs():
                    take = min(rem, length)
                    picked.extend(self._claim_run(eid, s, take))
                    rem = need - len(picked)
                    found_any = True
                    if rem == 0:
                        return picked
            if not found_any:
                try:
                    ext = self._allocate_extent(rem, allow_floor=True)
                except BaseException:
                    for pid in picked:
                        self._quarantine_page(pid)
                    raise
                if ext is None:
                    # Roll back partial split allocation cleanly.
                    for pid in picked:
                        self._quarantine_page(pid)
                    if all(e is not None for e in self._extents):
                        raise PagePoolCapacityLimitError(
                            f"PagePool exhausted all {MAX_EXTENTS} extent slots "
                            f"(cannot allocate {need} pages, only {len(picked)} available)"
                        )
                    raise PagePoolOutOfMemoryError(
                        f"PagePool out of memory: cannot allocate {need} pages "
                        f"(only {len(picked)} available)"
                    )
        return picked

    # ---- Lease admission, adoption, growth, trim, commit, retirement --------

    def create_lease(
        self,
        layer_indices: Sequence[int] | None = None,
        *,
        window_size: int = 0,
    ) -> RowLease:
        return RowLease(
            self, layer_indices=layer_indices, window_size=window_size
        )

    def admit_lease(
        self,
        lease: RowLease,
        need_rows: int,
        *,
        stream: Any = None,
    ) -> None:
        """Admit an unadmitted RowLease on first touch (cold or pending hit).

        Drops ``self._lock`` around external eviction callbacks to preserve
        strict ``apc_manager.lock -> pool._lock`` ordering.
        """
        with self._lock:
            self._bind_owner_thread()
            lease._sib_max_holders = None
        if lease.admitted:
            return
        if lease.released:
            raise RuntimeError("cannot admit a released RowLease")
        p = self.page_size
        base_start = (
            max(lease.start_pos, int(lease.pending_span.window_start_pos))
            if lease.pending_span is not None
            else lease.start_pos
        )
        need_local_admit = max(0, int(need_rows) - base_start)
        need_pages_admit = max(1, math.ceil(max(1, need_local_admit) / p))
        if need_pages_admit > self.max_pages_per_row:
            msg = (
                f"row needs {need_pages_admit} pages ({need_local_admit} local tokens), "
                f"exceeds PagePool context_length={self.context_length} "
                f"({self.max_pages_per_row} pages)"
            )
            if lease.no_grow > 0:
                raise PagePoolContextLimitError(f"paged_no_grow violation: {msg}")
            raise PagePoolContextLimitError(msg)
        if lease.no_grow > 0:
            raise RuntimeError(
                "paged_no_grow violation: cannot admit RowLease inside droppable graph build"
            )
        self._flush_pending_evict_if_owner()
        cur_stream = (
            stream if stream is not None else mx.default_stream(mx.default_device())
        )

        # Pending warm hit path (span or block handles): keep pending_span /
        # pending_blocks attached until admission succeeds so dense fallback on
        # PagePoolOutOfMemoryError can still materialize the cached prefix.
        if lease.pending_span is not None:
            span = lease.pending_span
            match_len = lease.pending_len
            pre_attached = set(lease._pending_attached_layers)
            pre_touched = set(lease._touched_layers)
            pre_qsa_has_pos = bool(lease._pending_qsa_has_pos)
            pre_qsa_n_blocks = int(lease._pending_qsa_n_blocks)
            self._admit_from_span(lease, span, match_len, need_rows, cur_stream)
            lease.pending_span = None
            lease.pending_len = 0
            lease._pending_qsa_has_pos = False
            lease._pending_qsa_n_blocks = 0
            lease._touched_layers.update(pre_attached)
            lease._pending_attached_layers.clear()
            admitted_off = int(lease.offset)
            if admitted_off > 0:
                for ref in list(lease._layers):
                    sib = ref()
                    if (
                        sib is not None
                        and not getattr(sib, "is_paged_kvarn", False)
                        and sib.layer_idx not in pre_attached
                        and sib.layer_idx not in pre_touched
                        and int(object.__getattribute__(sib, "_offset")) == 0
                    ):
                        object.__setattr__(sib, "_offset", admitted_off)
                        if getattr(sib, "is_paged_window", False):
                            vs = max(
                                int(span.window_start_pos),
                                int(span.layer_valid_start_pos(sib.layer_idx)),
                            )
                            object.__setattr__(sib, "_valid_start_pos", vs)
                        elif getattr(sib, "is_paged_qsa", False):
                            if pre_qsa_has_pos:
                                object.__setattr__(sib, "_has_pos", True)
                            r_q = max(1, int(getattr(sib, "ratio", 1) or 1))
                            object.__setattr__(
                                sib,
                                "_n_blocks",
                                min(
                                    max(0, pre_qsa_n_blocks),
                                    admitted_off // r_q,
                                ),
                            )
            lease.invalidate_sibling_offset_cache()
            lease._sync_leak_box()
            span.unpin()
            return

        if lease.pending_blocks is not None:
            blks = lease.pending_blocks
            match_len = lease.pending_len
            pre_attached = set(lease._pending_attached_layers)
            pre_touched = set(lease._touched_layers)
            self._admit_from_blocks(lease, blks, match_len, need_rows, cur_stream)
            lease.pending_blocks = None
            lease.pending_len = 0
            lease._pending_qsa_has_pos = False
            lease._pending_qsa_n_blocks = 0
            lease._touched_layers.update(pre_attached)
            lease._pending_attached_layers.clear()
            admitted_off = int(lease.offset)
            if admitted_off > 0:
                for ref in list(lease._layers):
                    sib = ref()
                    if (
                        sib is not None
                        and not getattr(sib, "is_paged_kvarn", False)
                        and sib.layer_idx not in pre_attached
                        and sib.layer_idx not in pre_touched
                        and int(object.__getattribute__(sib, "_offset")) == 0
                    ):
                        object.__setattr__(sib, "_offset", admitted_off)
                        if getattr(sib, "is_paged_window", False):
                            object.__setattr__(sib, "_valid_start_pos", 0)
            lease.invalidate_sibling_offset_cache()
            lease._sync_leak_box()
            for b in blks:
                b.release()
            return

        # Cold admission: prompt_pages plus bounded soft_tail_pages (capped
        # around W + slack for sliding-window leases).
        prompt_toks = max(int(need_rows), lease.prompt_tokens_hint)
        if lease.window_size > 0 and lease.prompt_tokens_hint > int(need_rows):
            # Prefill chunks for a sliding window never need the whole prompt
            # at once, so cap the hint to max(need_rows, W + P).
            prompt_toks = max(int(need_rows), min(lease.prompt_tokens_hint, lease.window_size + p))
        prompt_pages = max(1, math.ceil(prompt_toks / p))
        if prompt_pages > self.max_pages_per_row:
            raise PagePoolContextLimitError(
                f"row needs {prompt_pages} pages ({prompt_toks} tokens), "
                f"exceeds PagePool context_length={self.context_length} "
                f"({self.max_pages_per_row} pages)"
            )
        tail_pages = compute_soft_tail_pages(
            prompt_pages, lease.max_tokens_hint, p
        )
        if lease.window_size > 0:
            w_pages = math.ceil(lease.window_size / p)
            win_slack = 2 if lease.hit_route in ("batch", "branch") else 4
            win_cap = max(prompt_pages + 2, w_pages + win_slack)
            total_pages = min(prompt_pages + tail_pages, win_cap, self.max_pages_per_row)
        else:
            total_pages = min(prompt_pages + tail_pages, self.max_pages_per_row)
        pages, is_single = self._alloc_contiguous_run_with_shortfall(total_pages)
        with self._lock:
            try:
                self._bind_lease_pages(lease, pages, is_single, offset=0, committed=0)
            except BaseException:
                for pid in pages:
                    self._quarantine_page(pid)
                raise

    def _bind_lease_pages(
        self,
        lease: RowLease,
        pages: list[int],
        is_single: bool,
        *,
        offset: int,
        committed: int,
        already_owned_refs: set[int] | None = None,
        prealloc_row: int | None = None,
        dropped_pages: int = 0,
    ) -> None:
        row = self._alloc_table_row() if prealloc_row is None else int(prealloc_row)
        lease.table_row = row
        lease.pages = list(pages)
        lease.dropped_pages = max(0, int(dropped_pages))
        lease.offset = int(offset)
        lease.committed = int(committed)
        lease.max_written = int(offset)
        lease.trimmed = False
        lease.admitted = True
        lease._touched_layers.update(lease._pending_attached_layers)
        lease._pending_attached_layers.clear()
        lease.single_run = bool(is_single)
        if is_single and pages:
            eid, s0 = decode_page_id(pages[0])
            lease.extent_id = eid
            lease.start_slot = s0
            lease.run_pages = len(pages)
        else:
            lease.extent_id = -1
            lease.start_slot = 0
            lease.run_pages = 0

        p = self.page_size
        local_off = max(0, int(offset) - lease.start_pos)
        for i, pid in enumerate(pages):
            ext, slot = self._ext_slot(pid)
            ext.set_owner(slot, lease)
            if already_owned_refs is not None and pid in already_owned_refs:
                # Adopting an existing live page adds the owner's refcount.
                ext.refcount[slot] += 1
            rows_here = max(0, min(p, local_off - i * p))
            if rows_here > ext.fill_mark[slot]:
                ext.fill_mark[slot] = rows_here

        self._write_table_row(row, pages)
        lease._sync_leak_box()
        lease._invalidate_layer_views()

    def _can_adopt_span(self, span: PageSpan, match_len: int) -> bool:
        """True iff span is one contiguous run and boundary page can be adopted
        with zero copy (owner is None and fill_mark == match_bound)."""
        if span.is_released or not span.pages or match_len <= 0:
            return False
        if not span.is_contiguous():
            return False
        p = self.page_size
        n_used = math.ceil(match_len / p)
        if n_used > len(span.pages):
            return False
        # Every prefix page up to n_used must be live and unowned.
        for i in range(n_used):
            ext, slot = self._ext_slot(span.pages[i])
            if ext.state[slot] != PAGE_LIVE or ext.owner_of(slot) is not None:
                return False
        # Boundary page check: fill_mark must equal match_bound (rows in last page).
        b_idx = n_used - 1
        b_pid = span.pages[b_idx]
        b_ext, b_slot = self._ext_slot(b_pid)
        match_bound = match_len - b_idx * p
        if b_ext.fill_mark[b_slot] != match_bound:
            return False
        # If match_len ends exactly on a page boundary, we need at least 1
        # contiguous tail page (either span.soft_tail or FREE slot right after)
        # to append without moving immediately, OR we adopt and check tail.
        return True

    def _admit_from_span(
        self,
        lease: RowLease,
        span: PageSpan,
        match_len: int,
        need_rows: int,
        cur_stream: Any,
    ) -> None:
        p = self.page_size
        sp_start = int(span.window_start_pos)
        dropped_p = sp_start // p
        match_local = int(match_len) - sp_start
        if match_local < 0:
            raise ValueError(
                f"match_len {match_len} precedes span window_start_pos {sp_start}"
            )
        prompt_hint = lease.prompt_tokens_hint
        if lease.window_size > 0 and prompt_hint > int(need_rows):
            prompt_hint = max(int(need_rows), min(prompt_hint, sp_start + lease.window_size + p))
        total_need = max(match_len, int(need_rows), prompt_hint)
        need_local = max(match_local, total_need - sp_start)
        need_pages = max(1, math.ceil(max(1, need_local) / p))
        if need_pages > self.max_pages_per_row:
            raise PagePoolContextLimitError(
                f"row needs {need_pages} pages ({need_local} local tokens), "
                f"exceeds PagePool context_length={self.context_length} "
                f"({self.max_pages_per_row} pages)"
            )
        tail_pages = compute_soft_tail_pages(
            need_pages, lease.max_tokens_hint, p
        )
        if lease.window_size > 0:
            w_pages = math.ceil(lease.window_size / p)
            win_slack = 2 if lease.hit_route in ("batch", "branch") else 4
            want_pages = min(
                need_pages + tail_pages,
                max(need_pages + 2, w_pages + win_slack),
                self.max_pages_per_row,
            )
        else:
            want_pages = min(need_pages + tail_pages, self.max_pages_per_row)

        with self._lock:
            self._drain_release_queue()
            if match_local > 0 and self._can_adopt_span(span, match_local):
                n_used = math.ceil(match_local / p)
                adopted = list(span.pages[:n_used])
                adopted_set = set(adopted)

                # Check candidate contiguous tail WITHOUT mutating span.soft_tail or
                # ext.state until we know the combined run satisfies need_local.
                eid, last_slot = decode_page_id(adopted[-1])
                ext = self._extents[eid]
                assert ext is not None
                cand_soft_tail: list[int] = []
                cur_slot = last_slot + 1
                if n_used == len(span.pages) and span.soft_tail:
                    for tpid in span.soft_tail:
                        te, ts = decode_page_id(tpid)
                        if (
                            te == eid
                            and ts == cur_slot
                            and ext.state[ts] == PAGE_LIVE
                            and ext.owner_of(ts) is None
                            and ext.refcount[ts] == 1
                            and ext.shared_bound[ts] == 0
                        ):
                            cand_soft_tail.append(tpid)
                            cur_slot += 1
                        else:
                            break
                cand_free_slots: list[int] = []
                while (
                    len(adopted) + len(cand_soft_tail) + len(cand_free_slots) < want_pages
                    and cur_slot < ext.num_pages
                    and ext.state[cur_slot] == PAGE_FREE
                ):
                    cand_free_slots.append(cur_slot)
                    cur_slot += 1

                total_cand = len(adopted) + len(cand_soft_tail) + len(cand_free_slots)
                if total_cand * p >= need_local:
                    # Allocate table row before mutating span.soft_tail or ext.state
                    # so table-row exhaustion leaves pool state untouched.
                    pre_row = self._alloc_table_row()
                    try:
                        # Cross-stream adoption guard: check all adopted pages (a deduped
                        # earlier page may have been written on a different stream).
                        if any(
                            self._ext_slot(apid)[0].last_stream[self._ext_slot(apid)[1]] is not None
                            and self._ext_slot(apid)[0].last_stream[self._ext_slot(apid)[1]] != cur_stream
                            for apid in adopted
                        ):
                            self._drain_locked()
                    except BaseException:
                        self._free_rows.append(pre_row)
                        raise

                    extra_pages: list[int] = []
                    if cand_soft_tail:
                        span.soft_tail = span.soft_tail[len(cand_soft_tail) :]
                        if not span.soft_tail:
                            self._retired_soft_tails.pop(id(span), None)
                        for tpid in cand_soft_tail:
                            _, ts = decode_page_id(tpid)
                            ext.fill_mark[ts] = 0
                        extra_pages.extend(cand_soft_tail)
                    for fs in cand_free_slots:
                        ext.state[fs] = PAGE_LIVE
                        ext.generation[fs] = self._alloc_gen()
                        ext.refcount[fs] = 1
                        ext.fill_mark[fs] = 0
                        ext.shared_bound[fs] = 0
                        ext.owner[fs] = None
                        extra_pages.append(encode_page_id(eid, fs))

                    all_pages = adopted + extra_pages
                    lease.adopted_from = weakref.ref(span)
                    lease.shared_prefix_pages = 0
                    lease.valid_start_pos = max(
                        dropped_p * p, int(span.valid_start_pos)
                    )
                    self._bind_lease_pages(
                        lease,
                        all_pages,
                        True,
                        offset=match_len,
                        committed=match_len,
                        already_owned_refs=adopted_set,
                        prealloc_row=pre_row,
                        dropped_pages=dropped_p,
                    )
                    self.pool_hit_adopts += 1
                    return

        # Decide whether to map full shared prefix pages zero-copy or copy into
        # a fresh contiguous run.
        full_pages = match_local // p
        rem_len = match_local - full_pages * p
        if full_pages >= 1 and self._should_map_prefix_hit(
            lease, match_len, total_need
        ):
            owned_need = max(1, want_pages - full_pages)
            owned_pages, _ = self._alloc_contiguous_run_with_shortfall(
                owned_need, allow_split=True
            )
            with self._lock:
                try:
                    shared_pages = list(span.pages[:full_pages])
                    stream_check = list(shared_pages)
                    if rem_len > 0:
                        stream_check.append(span.pages[full_pages])
                    if any(
                        self._ext_slot(spid)[0].last_stream[self._ext_slot(spid)[1]]
                        is not None
                        and self._ext_slot(spid)[0].last_stream[self._ext_slot(spid)[1]]
                        != cur_stream
                        for spid in stream_check
                    ):
                        self._drain_locked()
                    if rem_len > 0:
                        self._execute_copy_waves(
                            [(int(span.pages[full_pages]), int(owned_pages[0]), int(rem_len))],
                            stream=cur_stream,
                        )
                    lease.adopted_from = weakref.ref(span)
                    lease.valid_start_pos = max(
                        dropped_p * p, int(span.valid_start_pos)
                    )
                    self._bind_mapped_prefix_lease(
                        lease,
                        shared_pages,
                        owned_pages,
                        match_len,
                        rem_len,
                        cur_stream,
                        dropped_pages=dropped_p,
                    )
                    self.pool_hit_maps += 1
                    return
                except BaseException:
                    if not lease.admitted:
                        for pid in owned_pages:
                            self._quarantine_page(pid)
                    raise

        # Single prefix copy into a fresh contiguous run.
        # span is pinned by caller, so any compaction during shortfall updates
        # span.pages in place before we re-acquire self._lock to copy.
        pages, is_single = self._alloc_contiguous_run_with_shortfall(want_pages)
        with self._lock:
            try:
                if match_local > 0:
                    self._copy_pages_prefix(
                        span.pages, pages, match_local, stream=cur_stream
                    )
                lease.adopted_from = weakref.ref(span)
                lease.shared_prefix_pages = 0
                lease.valid_start_pos = max(
                    dropped_p * p, int(span.valid_start_pos)
                )
                self._bind_lease_pages(
                    lease,
                    pages,
                    is_single,
                    offset=match_len,
                    committed=match_len,
                    dropped_pages=dropped_p,
                )
                self.pool_hit_copies += 1
            except BaseException:
                if not lease.admitted:
                    for pid in pages:
                        self._quarantine_page(pid)
                raise

    def _bound_head_dim(self) -> int:
        for streams in self._layer_streams:
            if not streams:
                continue
            n = len(streams)
            if n == 6:
                cfg = self.kv_quant_config or {}
                gs = int(cfg.get("group_size", 64) or 64)
                return int(streams[1].width) * gs
            if n == 4 and self.pool_kind == "kvarn":
                return int(streams[1].width) // 3
            return int(streams[0].width)
        return 0

    def _should_map_prefix_hit(
        self, lease: RowLease, match_len: int, total_need: int
    ) -> bool:
        if not self.supports_paged_view:
            return False
        from gmlx.cache.paged_kv import kq_has_paged_batch_ops

        head_dim = self._bound_head_dim()
        if self.pool_kind == "kvarn":
            if not hasattr(self._kq, "sdpa_decode_gqa_kvarn_pool"):
                return False
            if head_dim and head_dim not in (128, 256, 512):
                return False
        elif self.pool_kind == "qsa":
            if not hasattr(self._kq, "qsa_batch_sparse_attend_pool"):
                return False
            if head_dim and head_dim not in (64, 128, 256):
                return False
        elif self.kv_quant_config and self.kv_quant_config.get("scheme") == "uniform":
            bits = int(self.kv_quant_config.get("bits", 0) or 0)
            gs = int(self.kv_quant_config.get("group_size", 0) or 0)
            if bits != 8 or gs != 64:
                return False
        elif head_dim == 576 and not (
            self.allow_latent and hasattr(self._kq, "sdpa_sparse_decode_pool")
        ):
            return False
        suffix_len = max(0, int(total_need) - int(match_len))
        policy = resolve_prefix_hit_policy(
            lease.hit_route,
            head_dim=head_dim,
            page_size=self.page_size,
            suffix_len=suffix_len,
            kq_batch_ops=kq_has_paged_batch_ops(self._kq),
        )
        return policy == "map"

    def _bind_mapped_prefix_lease(
        self,
        lease: RowLease,
        shared_pages: list[int],
        owned_pages: list[int],
        match_len: int,
        rem_len: int,
        cur_stream: Any,
        *,
        dropped_pages: int = 0,
    ) -> None:
        """Bind ``lease`` to ``shared_pages`` (read-only mapped, live_readers +1,
        registered in _holders with bound P) followed by ``owned_pages``."""
        p = self.page_size
        row = self._alloc_table_row()
        all_pages = shared_pages + owned_pages
        for spid in shared_pages:
            ext, slot = self._ext_slot(spid)
            ext.live_readers[slot] += 1
            # _add_holder increments ext.refcount[slot] once and updates shared_bound.
            self._add_holder(spid, lease, p)
        for i, opid in enumerate(owned_pages):
            ext, slot = self._ext_slot(opid)
            ext.set_owner(slot, lease)
            if i == 0 and rem_len > 0:
                ext.fill_mark[slot] = max(ext.fill_mark[slot], int(rem_len))
            ext.last_stream[slot] = cur_stream
        lease.table_row = row
        lease.pages = all_pages
        lease.dropped_pages = max(0, int(dropped_pages))
        lease.shared_prefix_pages = len(shared_pages)
        lease.admitted = True
        lease.offset = int(match_len)
        lease.committed = int(match_len)
        lease.max_written = int(match_len)
        lease.trimmed = False
        lease.single_run = False
        lease.extent_id = -1
        lease.start_slot = 0
        lease.run_pages = 0
        self._write_table_row(row, all_pages)
        lease._sync_leak_box()
        lease._invalidate_layer_views()

    def _admit_from_blocks(
        self,
        lease: RowLease,
        blocks: Sequence[PagedBlockHandle],
        match_len: int,
        need_rows: int,
        cur_stream: Any,
    ) -> None:
        p = self.page_size
        total_need = max(match_len, int(need_rows), lease.prompt_tokens_hint)
        need_pages = max(1, math.ceil(total_need / p))
        if need_pages > self.max_pages_per_row:
            raise PagePoolContextLimitError(
                f"row needs {need_pages} pages ({total_need} tokens), "
                f"exceeds PagePool context_length={self.context_length} "
                f"({self.max_pages_per_row} pages)"
            )
        tail_pages = compute_soft_tail_pages(
            need_pages, lease.max_tokens_hint, p
        )
        want_pages = min(need_pages + tail_pages, self.max_pages_per_row)

        # Try zero-copy adoption directly from registered block handles (never
        # create an unregistered temporary PageSpan that compaction would miss).
        with self._lock:
            self._drain_release_queue()
            page_aligned_pids: list[int] | None = []
            cursor = 0
            for b in blocks:
                if b.row_offset == 0 and b.length == p:
                    page_aligned_pids.append(b.page_id)
                    cursor += p
                elif (
                    b.row_offset == cursor % p
                    and page_aligned_pids
                    and page_aligned_pids[-1] == b.page_id
                ):
                    cursor += b.length
                elif b.row_offset == 0 and cursor % p == 0:
                    page_aligned_pids.append(b.page_id)
                    cursor += b.length
                else:
                    page_aligned_pids = None
                    break

            if page_aligned_pids and cursor >= match_len and match_len > 0:
                n_used = math.ceil(match_len / p)
                adopted = page_aligned_pids[:n_used]
                e0, s0 = decode_page_id(adopted[0])
                is_contig = all(
                    decode_page_id(pid) == (e0, s0 + i)
                    for i, pid in enumerate(adopted)
                )
                can_adopt = is_contig and n_used <= len(page_aligned_pids)
                if can_adopt:
                    for i, pid in enumerate(adopted):
                        ext, slot = self._ext_slot(pid)
                        if ext.state[slot] != PAGE_LIVE or ext.owner_of(slot) is not None:
                            can_adopt = False
                            break
                    if can_adopt:
                        b_ext, b_slot = self._ext_slot(adopted[-1])
                        match_bound = match_len - (n_used - 1) * p
                        if b_ext.fill_mark[b_slot] != match_bound:
                            can_adopt = False
                if can_adopt:
                    eid, last_slot = decode_page_id(adopted[-1])
                    ext = self._extents[eid]
                    assert ext is not None
                    cand_free_slots: list[int] = []
                    cur_slot = last_slot + 1
                    while (
                        len(adopted) + len(cand_free_slots) < want_pages
                        and cur_slot < ext.num_pages
                        and ext.state[cur_slot] == PAGE_FREE
                    ):
                        cand_free_slots.append(cur_slot)
                        cur_slot += 1
                    if (len(adopted) + len(cand_free_slots)) * p >= total_need:
                        pre_row = self._alloc_table_row()
                        try:
                            if any(
                                self._ext_slot(apid)[0].last_stream[self._ext_slot(apid)[1]] is not None
                                and self._ext_slot(apid)[0].last_stream[self._ext_slot(apid)[1]] != cur_stream
                                for apid in adopted
                            ):
                                self._drain_locked()
                        except BaseException:
                            self._free_rows.append(pre_row)
                            raise
                        extra_pages: list[int] = []
                        for fs in cand_free_slots:
                            ext.state[fs] = PAGE_LIVE
                            ext.generation[fs] = self._alloc_gen()
                            ext.refcount[fs] = 1
                            ext.fill_mark[fs] = 0
                            ext.shared_bound[fs] = 0
                            ext.owner[fs] = None
                            extra_pages.append(encode_page_id(eid, fs))
                        self._bind_lease_pages(
                            lease,
                            adopted + extra_pages,
                            True,
                            offset=match_len,
                            committed=match_len,
                            already_owned_refs=set(adopted),
                            prealloc_row=pre_row,
                        )
                        lease.shared_prefix_pages = 0
                        self.pool_hit_adopts += 1
                        return

        # Zero-copy map of page-aligned full prefix pages from blocks.
        full_pages = match_len // p
        rem_len = match_len - full_pages * p
        if full_pages >= 1 and self._should_map_prefix_hit(
            lease, match_len, total_need
        ):
            def _extract_aligned_block_pages(
                blk_list: Sequence[PagedBlockHandle],
            ) -> tuple[list[int] | None, list[PagedBlockHandle]]:
                pids: list[int] = []
                rem_b: list[PagedBlockHandle] = []
                cur_t = 0
                target_t = full_pages * p
                for blk in blk_list:
                    if cur_t >= target_t:
                        rem_b.append(blk)
                        continue
                    rem_in_pg = cur_t % p
                    if rem_in_pg == 0 and blk.row_offset == 0 and blk.length <= p:
                        pids.append(blk.page_id)
                        cur_t += blk.length
                    elif (
                        rem_in_pg > 0
                        and blk.row_offset == rem_in_pg
                        and rem_in_pg + blk.length <= p
                        and pids
                        and pids[-1] == blk.page_id
                    ):
                        cur_t += blk.length
                    else:
                        return None, []
                if cur_t != target_t or len(pids) != full_pages:
                    return None, []
                return pids, rem_b

            with self._lock:
                pre_pids, _ = _extract_aligned_block_pages(blocks)
                can_map_blocks = pre_pids is not None
            if can_map_blocks:
                owned_need = max(1, want_pages - full_pages)
                owned_pages, _ = self._alloc_contiguous_run_with_shortfall(
                    owned_need, allow_split=True
                )
                with self._lock:
                    try:
                        # Re-derive shared_pages after shortfall/compaction using
                        # the same exact page-boundary check (preserving consecutive
                        # duplicate full-page IDs).
                        shared_pages_b, rem_blocks = _extract_aligned_block_pages(blocks)
                        if shared_pages_b is None or len(shared_pages_b) != full_pages:
                            for pid in owned_pages:
                                self._quarantine_page(pid)
                        else:
                            stream_check_b = list(shared_pages_b)
                            if rem_len > 0 and rem_blocks:
                                stream_check_b.extend(b.page_id for b in rem_blocks)
                            if any(
                                self._ext_slot(spid)[0].last_stream[
                                    self._ext_slot(spid)[1]
                                ]
                                is not None
                                and self._ext_slot(spid)[0].last_stream[
                                    self._ext_slot(spid)[1]
                                ]
                                != cur_stream
                                for spid in stream_check_b
                            ):
                                self._drain_locked()
                            self._bind_mapped_prefix_lease(
                                lease,
                                shared_pages_b,
                                owned_pages,
                                full_pages * p,
                                0,
                                cur_stream,
                            )
                            if rem_len > 0 and rem_blocks:
                                outs: list[mx.array] = []
                                for li in range(self.num_layers):
                                    streams = self._layer_streams[li]
                                    if not streams or li in self._refused_layers:
                                        continue
                                    rem_parts = self.gather_blocks_layer(
                                        li, rem_blocks, rem_len, stream=cur_stream
                                    )
                                    res = self.scatter_lease_layer(
                                        lease,
                                        li,
                                        list(rem_parts),
                                        full_pages * p,
                                        stream=cur_stream,
                                    )
                                    outs.extend(res)
                                if outs:
                                    from gmlx.eval_guard import guard

                                    guard.async_eval(
                                        *outs,
                                        site="paged-admit-blocks-tail",
                                        owner="scratch",
                                    )
                                lease.offset = match_len
                                lease.committed = match_len
                                lease.max_written = match_len
                                ext0, slot0 = self._ext_slot(owned_pages[0])
                                ext0.fill_mark[slot0] = max(ext0.fill_mark[slot0], rem_len)
                            self.pool_hit_maps += 1
                            return
                    except BaseException:
                        if lease.admitted:
                            self._release_lease_now(lease)
                        else:
                            for pid in owned_pages:
                                self._quarantine_page(pid)
                        raise

        # Allocate a fresh run first (any compaction updates
        # registered PagedBlockHandle.page_id in place), then scatter-copy.
        pages, is_single = self._alloc_contiguous_run_with_shortfall(want_pages)
        with self._lock:
            try:
                lease.shared_prefix_pages = 0
                self._bind_lease_pages(
                    lease, pages, is_single, offset=0, committed=0
                )
                self._scatter_blocks_into_lease(lease, blocks, match_len, stream=cur_stream)
            except BaseException:
                if lease.admitted:
                    self._release_lease_now(lease)
                else:
                    for pid in pages:
                        self._quarantine_page(pid)
                raise
            lease.offset = match_len
            lease.committed = match_len
            lease.max_written = match_len
            for i, pid in enumerate(lease.pages):
                ext, slot = self._ext_slot(pid)
                rows_here = max(0, min(p, match_len - i * p))
                if rows_here > ext.fill_mark[slot]:
                    ext.fill_mark[slot] = rows_here
            self.pool_hit_copies += 1

    def _copy_pages_prefix(
        self,
        src_pages: Sequence[int],
        dst_pages: Sequence[int],
        n_rows: int,
        *,
        stream: Any = None,
    ) -> None:
        """Copy logical rows [0, n_rows) from src_pages into dst_pages across all bound layers."""
        if n_rows <= 0:
            return
        p = self.page_size
        n_full_or_partial = math.ceil(n_rows / p)
        moves_list: list[tuple[int, int, int]] = []
        for i in range(n_full_or_partial):
            rows_here = min(p, n_rows - i * p)
            moves_list.append((int(src_pages[i]), int(dst_pages[i]), int(rows_here)))
        self._execute_copy_waves(moves_list, stream=stream)

    def _execute_copy_waves(
        self,
        moves_list: Sequence[tuple[int, int, int]],
        *,
        stream: Any = None,
        eval_sync: bool = False,
    ) -> None:
        """Execute (src_pid, dst_pid, rows) moves split into disjoint waves."""
        if not moves_list:
            return
        # Split into waves where all dsts are distinct and disjoint from all srcs.
        remaining = list(moves_list)
        waves: list[list[tuple[int, int, int]]] = []
        while remaining:
            wave: list[tuple[int, int, int]] = []
            nxt: list[tuple[int, int, int]] = []
            w_srcs: set[int] = set()
            w_dsts: set[int] = set()
            for m in remaining:
                s, d, r = m
                if s == d or r <= 0:
                    continue
                if d in w_dsts or d in w_srcs or s in w_dsts:
                    nxt.append(m)
                else:
                    wave.append(m)
                    w_srcs.add(s)
                    w_dsts.add(d)
            if not wave:
                if all(s == d or r <= 0 for s, d, r in remaining):
                    break
                # Cycle in remaining moves: break via staging isn't needed for
                # fresh dst pages, which are never in src.
                raise RuntimeError("cyclic page move wave")
            waves.append(wave)
            remaining = nxt

        cur_stream = (
            stream if stream is not None else mx.default_stream(mx.default_device())
        )
        self._flush_active_bound_sessions_locked()
        self.note_writer_stream(cur_stream)
        for wave in waves:
            moves_arr = mx.array(
                [[s, d, r] for s, d, r in wave], dtype=mx.int32
            )
            mx.eval(moves_arr)
            outs: list[mx.array] = []
            for li in range(self.num_layers):
                streams = self._layer_streams[li]
                if not streams or li in self._refused_layers:
                    continue
                slabs, ext_pages, reg_offsets = self._kq_slabs_for_layer(li)
                res = self._kq.kv_pool_copy_rows(
                    slabs,
                    ext_pages,
                    reg_offsets,
                    streams,
                    moves_arr,
                    self.page_size,
                    stream=cur_stream,
                )
                self.update_layer_slabs(li, res)
                outs.extend(res)
            if outs:
                if eval_sync:
                    mx.eval(*outs)
                else:
                    mx.async_eval(*outs)
            for _, d, r in wave:
                ext, slot = self._ext_slot(d)
                if r > ext.fill_mark[slot]:
                    ext.fill_mark[slot] = r
                ext.last_stream[slot] = cur_stream

    def _scatter_blocks_into_lease(
        self,
        lease: RowLease,
        blocks: Sequence[PagedBlockHandle],
        match_len: int,
        *,
        stream: Any = None,
    ) -> None:
        if match_len <= 0 or not blocks:
            return
        cur_stream = (
            stream if stream is not None else mx.default_stream(mx.default_device())
        )
        self.note_writer_stream(cur_stream)
        outs: list[mx.array] = []
        for li in range(self.num_layers):
            streams = self._layer_streams[li]
            if not streams or li in self._refused_layers:
                continue
            parts = self.gather_blocks_layer(li, blocks, match_len, stream=cur_stream)
            res = self.scatter_lease_layer(lease, li, list(parts), 0, stream=cur_stream)
            outs.extend(res)
        if outs:
            mx.async_eval(*outs)

    def would_overwrite_shared(
        self,
        lease: RowLease,
        start_row: int,
        end_row: int,
        *,
        row_granularity: int = 1,
    ) -> bool:
        """True if writing [start_row, end_row) (absolute token offsets) would
        touch a non-owned mapped prefix page or any row below shared_bound on a
        page pinned by a non-owner APC/L0 holder."""
        if not lease.admitted or end_row <= start_row:
            return False
        p = self.page_size
        gran = max(1, int(row_granularity))
        sp = lease.start_pos
        s_loc = max(0, int(start_row) - sp)
        e_loc = int(end_row) - sp
        if e_loc <= s_loc:
            return False
        first_pg = s_loc // p
        last_pg = (e_loc - 1) // p
        for i in range(first_pg, min(last_pg + 1, len(lease.pages))):
            ext, slot = self._ext_slot(lease.pages[i])
            if ext.owner_of(slot) is not lease:
                return True
            sb = ext.shared_bound[slot]
            if sb <= 0:
                continue
            eff_sb = (sb // gran) * gran if gran > 1 else sb
            r0 = max(s_loc - i * p, 0)
            if r0 < eff_sb:
                return True
        return False

    def ensure_capacity(
        self,
        lease: RowLease,
        need_rows: int,
        *,
        stream: Any = None,
        for_rollback: bool = False,
        force_move: bool = False,
        prefer_single_run: bool = True,
    ) -> None:
        """Ensure ``lease`` can hold up to absolute offset ``need_rows``
        (extending in place or moving to a larger run if needed).

        Raises RuntimeError if a move or pool mutation is attempted inside
        ``paged_no_grow``. Raises PagePoolContextLimitError (a ValueError
        subclass) if local rows exceed the pool's ``max_pages_per_row``.
        """
        with self._lock:
            self._bind_owner_thread()
            lease._sib_max_holders = None
        if lease.no_grow == 0:
            self._flush_pending_evict_if_owner()
        if not lease.admitted:
            if lease.no_grow > 0:
                raise RuntimeError(
                    "paged_no_grow violation: attempted admission inside guarded build"
                )
            self.admit_lease(lease, need_rows, stream=stream)
        need = int(need_rows)
        sp = lease.start_pos
        need_local = max(0, need - sp)
        must_move = bool(for_rollback or force_move)
        if must_move:
            sib_local = max(0, lease.max_live_sibling_offset() - sp)
            need_local = max(need_local, lease.local_len, sib_local)
        if not must_move and need_local <= lease.capacity_rows:
            return
        p = self.page_size
        cur_pages = len(lease.pages)
        need_pages = max(1, math.ceil(max(1, need_local) / p))
        if need_pages > self.max_pages_per_row:
            msg = (
                f"row needs {need_pages} pages ({need_local} local tokens), "
                f"exceeds PagePool context_length={self.context_length} "
                f"({self.max_pages_per_row} pages)"
            )
            if lease.no_grow > 0:
                raise PagePoolContextLimitError(f"paged_no_grow violation: {msg}")
            raise PagePoolContextLimitError(msg)
        if lease.no_grow > 0:
            raise RuntimeError(
                f"paged_no_grow violation: row growth ({lease.capacity_rows} -> "
                f"{need_local}) attempted inside guarded droppable build"
            )
        if must_move:
            target_pages = max(cur_pages, need_pages)
        elif lease.window_size > 0:
            w_pages = math.ceil(lease.window_size / p)
            win_slack = 4 if lease.single_run else 2
            target_pages = max(need_pages, w_pages + win_slack)
        else:
            # Rule 5: current_pages + min(current_pages, remaining_need)
            rem_need = max(need_pages - cur_pages, 1)
            grow_by = min(max(1, cur_pages), max(rem_need, 1))
            target_pages = max(need_pages, cur_pages + grow_by)
        target_pages = min(target_pages, self.max_pages_per_row)

        # Zero-copy contiguous tail extension for single-run window leases when
        # slots immediately after the run are already FREE.
        if (
            not must_move
            and lease.single_run
            and lease.window_size > 0
            and lease.extent_id >= 0
            and target_pages > cur_pages
        ):
            cur_stream = (
                stream if stream is not None else mx.default_stream(mx.default_device())
            )
            with self._lock:
                ext = self._extents[lease.extent_id]
                if ext is not None:
                    end_slot = lease.start_slot + lease.run_pages
                    need_extra = max(1, need_pages - cur_pages)
                    want_extra = target_pages - cur_pages
                    avail = 0
                    while (
                        avail < want_extra
                        and end_slot + avail < ext.num_pages
                        and ext.state[end_slot + avail] == PAGE_FREE
                    ):
                        avail += 1
                    if avail < need_extra and self._quarantine_pages:
                        self._drain_locked()
                        avail = 0
                        while (
                            avail < want_extra
                            and end_slot + avail < ext.num_pages
                            and ext.state[end_slot + avail] == PAGE_FREE
                        ):
                            avail += 1
                    if avail >= need_extra:
                        extra_pids = self._claim_run(
                            lease.extent_id, end_slot, avail
                        )
                        old_n = len(lease.pages)
                        for j, pid in enumerate(extra_pids):
                            ex_e, ex_s = self._ext_slot(pid)
                            ex_e.set_owner(ex_s, lease)
                            ex_e.fill_mark[ex_s] = 0
                            ex_e.last_stream[ex_s] = cur_stream
                            self._write_table_entry(
                                lease.table_row, old_n + j, pid
                            )
                        lease.pages.extend(extra_pids)
                        lease.run_pages += len(extra_pids)
                        lease._sync_leak_box()
                        lease._invalidate_layer_views()
                        return

        # Split-row zero-copy tail growth: when a row is already split (for
        # example mapped prefix pages + owned tail) and growing at its
        # tail (not rollback/CoW), append new owned pages directly past the
        # row's live length in the existing table row (pool kernels bounds-check
        # p < ceil(end / P)).
        if not must_move and not lease.single_run and target_pages > cur_pages:
            extra_n = target_pages - cur_pages
            extra_pages, _ = self._alloc_contiguous_run_with_shortfall(
                extra_n, allow_split=True
            )
            cur_stream = (
                stream if stream is not None else mx.default_stream(mx.default_device())
            )
            with self._lock:
                old_n = len(lease.pages)
                for j, pid in enumerate(extra_pages):
                    ext, slot = self._ext_slot(pid)
                    ext.set_owner(slot, lease)
                    ext.fill_mark[slot] = 0
                    ext.last_stream[slot] = cur_stream
                    self._write_table_entry(lease.table_row, old_n + j, pid)
                lease.pages.extend(extra_pages)
                lease._sync_leak_box()
                lease._invalidate_layer_views()
            return

        with self._lock:
            prefer_ext = (
                self._extents[lease.extent_id].num_pages
                if lease.single_run
                and lease.extent_id >= 0
                and self._extents[lease.extent_id] is not None
                else None
            )
        new_pages, is_single = self._alloc_contiguous_run_with_shortfall(
            target_pages,
            prefer_extent_pages=prefer_ext,
            allow_split=True,
        )
        cur_stream = (
            stream if stream is not None else mx.default_stream(mx.default_device())
        )
        with self._lock:
            sib_local = max(0, lease.max_live_sibling_offset() - lease.start_pos)
            copy_rows = max(lease.local_len, sib_local)
            try:
                if copy_rows > 0:
                    self._copy_pages_prefix(
                        lease.pages, new_pages, copy_rows, stream=cur_stream
                    )
                old_pages = lease.pages
                old_row = lease.table_row
                old_shared = int(lease.shared_prefix_pages)
                # Bind new pages and fresh table row, then release/quarantine old run.
                new_row = self._alloc_table_row()
            except BaseException:
                for pid in new_pages:
                    self._quarantine_page(pid)
                raise
            lease.table_row = new_row
            lease.pages = new_pages
            lease.shared_prefix_pages = 0
            lease._l0_capture_group = None
            lease.single_run = is_single
            if is_single and new_pages:
                eid, s0 = decode_page_id(new_pages[0])
                lease.extent_id = eid
                lease.start_slot = s0
                lease.run_pages = len(new_pages)
            else:
                lease.extent_id = -1
                lease.start_slot = 0
                lease.run_pages = 0
            for i, pid in enumerate(new_pages):
                ext, slot = self._ext_slot(pid)
                ext.set_owner(slot, lease)
                ext.fill_mark[slot] = max(0, min(p, copy_rows - i * p))
                ext.last_stream[slot] = cur_stream
            self._write_table_row(new_row, new_pages)

            # Release owner/reader ref on old pages (quarantine those reaching refcount 0).
            for i, pid in enumerate(old_pages):
                eid, slot = decode_page_id(pid)
                ext = self._extents[eid]
                if ext is None or slot >= ext.num_pages:
                    continue
                if i < old_shared and ext.owner_of(slot) is not lease:
                    if ext.live_readers[slot] > 0:
                        ext.live_readers[slot] -= 1
                    # _remove_holder decrements refcount and quarantines if 0.
                    self._remove_holder(pid, lease)
                    if (
                        ext.owner_of(slot) is None
                        and ext.live_readers[slot] == 0
                        and ext.refcount[slot] > 0
                    ):
                        self._pending_idle_budget = True
                else:
                    if ext.owner_of(slot) is lease:
                        ext.set_owner(slot, None)
                        ext.fill_mark[slot] = ext.shared_bound[slot]
                    if ext.refcount[slot] > 0:
                        ext.refcount[slot] -= 1
                    if ext.refcount[slot] == 0 and ext.owner_of(slot) is None:
                        self._quarantine_page(pid)
                    elif (
                        ext.refcount[slot] > 0
                        and ext.owner_of(slot) is None
                        and ext.live_readers[slot] == 0
                    ):
                        self._pending_idle_budget = True
            if old_row >= 0:
                self._quarantine_rows.append((self._epoch, old_row))

            self.pool_moves += 1
            if for_rollback:
                self.pool_rollback_moves += 1
                self.pool_rollback_move_bytes += (
                    math.ceil(max(0, copy_rows) / p) * self.bytes_per_page
                )
                live_off = max(lease.offset, lease.start_pos + copy_rows)
                lease.trimmed = False
                lease.offset = live_off
                lease.committed = min(lease.committed, live_off)
                lease.max_written = live_off
            lease._sync_leak_box()
            lease._invalidate_layer_views()

    def pop_window_front_pages(
        self,
        lease: RowLease,
        *,
        target_committed: int | None = None,
        stream: Any = None,
    ) -> int:
        """Evict leading pages strictly behind ``committed - window_size``.

        Allocates a fresh page-table row and quarantines the old row so in-flight
        GPU kernels reading the prior page table never race the shift. Returns
        the number of leading pages dropped.
        """
        with self._lock:
            if target_committed is None and (
                lease.explicit_commit or lease.trimmed
            ):
                return 0
            return self._evict_window_front_pages_locked(
                lease,
                target_committed=target_committed,
                audit_now=False,
                stream=stream,
            )

    def _sync_streams_for_audit_locked(self, stream: Any = None) -> None:
        """Materialize pending graphs across budget peers and synchronize
        default stream, active writer streams, generation_stream, and bound
        command buffers before issuing audit NaN fills."""
        self._flush_active_bound_sessions_locked()
        pending_deps: list[mx.array] = []
        for peer in self._budget_peers:
            for bucket in list(peer._last_write_deps.values()):
                for deps in list(bucket.values()):
                    pending_deps.extend(deps)
            for ext in list(peer._extents):
                if ext is not None:
                    for slab in list(ext.slabs):
                        if slab is not None:
                            pending_deps.append(slab)
        if pending_deps:
            mx.eval(*pending_deps)
        cur_tid = threading.get_ident()
        streams_to_sync: list[Any] = [mx.default_stream(mx.default_device())]
        if stream is not None and stream not in streams_to_sync:
            streams_to_sync.append(stream)
        for peer in self._budget_peers:
            for s, owner_tid in list(peer._writer_streams.items()):
                if owner_tid == cur_tid and s not in streams_to_sync:
                    streams_to_sync.append(s)
        try:
            from gmlx.spec import helpers as _spec_helpers

            gs = getattr(_spec_helpers, "generation_stream", None)
            if gs is not None and gs not in streams_to_sync:
                streams_to_sync.append(gs)
        except Exception:  # noqa: S110 - optional spec stream
            pass
        for s in streams_to_sync:
            mx.synchronize(s)
        for peer in self._budget_peers:
            for s in list(peer._writer_streams):
                if peer._writer_streams.get(s) == cur_tid:
                    peer._writer_streams.pop(s, None)
        self._wait_bound_sessions_locked(self._budget_peers, best_effort=False)
        for peer in self._budget_peers:
            peer._last_write_deps.clear()
            peer._aborted_lease_keys.clear()
            peer._rolled_back_pins.clear()
            for eid, ext in enumerate(peer._extents):
                if ext is not None:
                    for li in range(len(ext.slabs)):
                        peer._invalidate_slab_history_locked(li, eid)

    def _evict_window_front_pages_locked(
        self,
        lease: RowLease,
        *,
        target_committed: int | None = None,
        audit_now: bool = False,
        stream: Any = None,
    ) -> int:
        if (
            not lease.admitted
            or lease.window_size <= 0
            or lease.no_grow > 0
            or len(lease.pages) <= 1
        ):
            return 0
        p = self.page_size
        comm = (
            lease.committed
            if target_committed is None
            else min(lease.offset, max(lease.committed, int(target_committed)))
        )
        if target_committed is not None and comm > lease.committed:
            lease.committed = comm
        if comm < lease.window_size:
            return 0
        want_dropped = (comm - lease.window_size) // p
        drop = want_dropped - lease.dropped_pages
        if drop <= 0:
            return 0
        drop = min(drop, len(lease.pages) - 1)
        if drop <= 0:
            return 0

        old_row = lease.table_row
        old_pages = lease.pages
        new_pages = list(old_pages[drop:])
        if not self._free_rows:
            self._drain_locked()
        if not self._free_rows:
            return 0
        new_row = self._free_rows.popleft()
        self._write_table_row(new_row, new_pages)
        if old_row >= 0:
            self._quarantine_rows.append((self._epoch, old_row))

        old_shared = int(lease.shared_prefix_pages)
        lease.table_row = new_row
        lease.pages = new_pages
        lease.dropped_pages += drop
        lease.shared_prefix_pages = max(0, old_shared - drop)
        lease._l0_capture_group = None
        if lease.single_run:
            lease.start_slot += drop
            lease.run_pages -= drop
            if lease.run_pages <= 0:
                lease.single_run = False
                lease.extent_id = -1
                lease.start_slot = 0
                lease.run_pages = 0

        quarantined_popped: list[int] = []
        entered_idle = False
        for i, pid in enumerate(old_pages[:drop]):
            eid, slot = decode_page_id(pid)
            ext = self._extents[eid]
            if ext is None or slot >= ext.num_pages:
                continue
            if i < old_shared and ext.owner_of(slot) is not lease:
                if ext.live_readers[slot] > 0:
                    ext.live_readers[slot] -= 1
                self._remove_holder(pid, lease)
            else:
                if ext.owner_of(slot) is lease:
                    ext.set_owner(slot, None)
                    ext.fill_mark[slot] = ext.shared_bound[slot]
                if ext.refcount[slot] > 0:
                    ext.refcount[slot] -= 1
                if ext.refcount[slot] == 0 and ext.owner_of(slot) is None:
                    self._quarantine_page(pid)
            if ext.state[slot] == PAGE_QUARANTINE:
                quarantined_popped.append(pid)
            elif (
                ext.refcount[slot] > 0
                and ext.owner_of(slot) is None
                and ext.live_readers[slot] == 0
            ):
                entered_idle = True
        if entered_idle:
            self._pending_idle_budget = True

        if audit_now and quarantined_popped:
            self._sync_streams_for_audit_locked(stream)
            self._audit_fill_pages(
                [(pid, 0, self.page_size) for pid in quarantined_popped]
            )

        lease._sync_leak_box()
        lease._invalidate_layer_views()
        return drop

    def note_layer_appended(
        self,
        lease: RowLease,
        new_offset: int,
        *,
        prev_offset: int = 0,
        stream: Any = None,
        layer_idx: int | None = None,
    ) -> None:
        """O(new pages touched) update of lease offset, fill marks, and writer stream."""
        with self._lock:
            self._bind_owner_thread()
            cur_stream = (
                stream if stream is not None else mx.default_stream(mx.default_device())
            )
            self.note_writer_stream(cur_stream)
            no = int(new_offset)
            lease._sib_max_holders = None
            if layer_idx is not None:
                lease._touched_layers.add(int(layer_idx))
            lease._l0_capture_group = None
            if no > lease.offset:
                lease.offset = no
            if no > lease.max_written:
                lease.max_written = no
            sp = lease.start_pos
            no_loc = no - sp
            if no_loc <= 0 or not lease.pages:
                return
            p = self.page_size
            prev_loc = max(0, int(prev_offset) - sp)
            first_pg = prev_loc // p
            last_pg = min((no_loc - 1) // p, len(lease.pages) - 1)
            for i in range(first_pg, last_pg + 1):
                pid = lease.pages[i]
                rows_here = min(p, no_loc - i * p)
                ext, slot = self._ext_slot(pid)
                if ext.owner_of(slot) is lease:
                    if rows_here > ext.fill_mark[slot]:
                        ext.fill_mark[slot] = rows_here
                    ext.last_stream[slot] = cur_stream

    def note_layer_trimmed(
        self,
        lease: RowLease,
        target_offset: int,
        *,
        caller_key: tuple[int, int] | None = None,
    ) -> None:
        """Idempotently record a layer trim to ``target_offset`` across sibling layers."""
        with self._lock:
            lease._l0_capture_group = None
            raw_target = max(lease.start_pos, int(target_offset))
            holders = lease._sib_max_holders
            sib_max: int | None = None
            if caller_key is not None and holders is not None:
                if raw_target > lease._sib_max_val:
                    lease._sib_max_holders = None
                else:
                    if raw_target < lease._sib_max_val:
                        holders.pop(caller_key, None)
                    expected = lease._sib_max_val
                    while holders:
                        k_w, (ref_w, kind_w) = next(iter(holders.items()))
                        if lease._sib_holder_matches(
                            k_w[1], ref_w, kind_w, expected
                        ):
                            sib_max = expected
                            break
                        holders.pop(k_w, None)
            if sib_max is None:
                sib_max, new_holders = lease._scan_max_live_sibling_offset()
                lease._sib_max_val = sib_max
                lease._sib_max_holders = new_holders if sib_max > 0 else None
            new_off = max(raw_target, sib_max)
            if not lease.admitted:
                if lease.pending_len > new_off:
                    lease.pending_len = new_off
                return
            old_off = lease.offset
            if raw_target < old_off:
                lease.trimmed = True
            if new_off >= old_off:
                return
            p = self.page_size
            sp = lease.start_pos
            new_loc = max(0, new_off - sp)
            old_loc = max(0, old_off - sp)
            first_pg = new_loc // p
            last_pg = min((old_loc - 1) // p, len(lease.pages) - 1) if old_loc > 0 else -1
            for i in range(first_pg, last_pg + 1):
                pid = lease.pages[i]
                ext, slot = self._ext_slot(pid)
                if ext.owner_of(slot) is lease:
                    rows_here = max(0, min(p, new_loc - i * p))
                    ext.fill_mark[slot] = max(ext.shared_bound[slot], rows_here)
            lease.offset = new_off
            lease.committed = min(lease.committed, new_off)
            lease.trimmed = True

    def trim_lease(self, lease: RowLease, n: int) -> int:
        """Trim ``n`` tokens off ``lease`` (unadmitted pending hit or admitted row)."""
        with self._lock:
            lease._l0_capture_group = None
            lease._sib_max_holders = None
            drop = max(0, int(n))
            if not lease.admitted:
                if lease.pending_len > 0:
                    floor = max(lease.start_pos, int(lease.valid_start_pos))
                    min_off = (
                        floor + int(lease.window_size)
                        if lease.window_size > 0 and floor > 0
                        else floor
                    )
                    max_drop = max(0, lease.pending_len - min_off)
                    actual = min(drop, max_drop)
                    lease.pending_len -= actual
                    return actual
                return 0
            old_off = lease.offset
            sp = lease.start_pos
            floor = max(sp, int(lease.valid_start_pos))
            min_off = (
                floor + int(lease.window_size)
                if lease.window_size > 0 and floor > 0
                else floor
            )
            actual = min(drop, max(0, old_off - min_off))
            if actual <= 0:
                return 0
            new_off = old_off - actual
            p = self.page_size
            new_loc = max(0, new_off - sp)
            old_loc = max(0, old_off - sp)
            first_pg = new_loc // p
            last_pg = min((old_loc - 1) // p, len(lease.pages) - 1) if old_loc > 0 else -1
            for i in range(first_pg, last_pg + 1):
                pid = lease.pages[i]
                ext, slot = self._ext_slot(pid)
                if ext.owner_of(slot) is lease:
                    rows_here = max(0, min(p, new_loc - i * p))
                    ext.fill_mark[slot] = max(ext.shared_bound[slot], rows_here)
            lease.offset = new_off
            lease.committed = min(lease.committed, new_off)
            lease.trimmed = True
            return actual

    def commit_lease(
        self,
        lease: RowLease,
        *,
        stream: Any = None,
        committed_offset: int | None = None,
    ) -> None:
        """Authorize in-place overwrite after trim() once rejected views are dropped,
        and evict expired leading pages on sliding-window leases.

        When ``committed_offset`` is provided, only tokens up to that verified
        offset are committed (leaving any unverified speculative tail untouched).
        """
        with self._lock:
            self._commit_lease_locked(
                lease, stream=stream, committed_offset=committed_offset
            )

    def _commit_lease_locked(
        self,
        lease: RowLease,
        *,
        stream: Any = None,
        committed_offset: int | None = None,
    ) -> None:
        if not lease.admitted:
            return
        audit = paged_audit_enabled()
        if committed_offset is not None:
            target_comm = min(
                lease.offset, max(lease.committed, int(committed_offset))
            )
            lease.committed = target_comm
            if lease.window_size > 0 and lease.no_grow == 0:
                self._evict_window_front_pages_locked(
                    lease,
                    target_committed=target_comm,
                    audit_now=audit,
                    stream=stream,
                )
            return
        if lease.trimmed and audit:
            # Drain all writer streams and NaN-fill rolled-back rows
            # [offset, max_written) on owned pages >= shared_bound.
            self._sync_streams_for_audit_locked(stream)
            p = self.page_size
            sp = lease.start_pos
            ranges: list[tuple[int, int, int]] = []
            lo = max(0, lease.offset - sp)
            hi = max(0, lease.max_written - sp)
            if hi > lo:
                for i, pid in enumerate(lease.pages):
                    ext, slot = self._ext_slot(pid)
                    if ext.owner_of(slot) is not lease:
                        continue
                    page_lo = i * p
                    page_hi = page_lo + p
                    r0 = max(lo, page_lo) - page_lo
                    r1 = min(hi, page_hi) - page_lo
                    # Never overwrite shared_bound rows pinned by APC holders.
                    r0 = max(r0, ext.shared_bound[slot])
                    if r1 > r0:
                        ranges.append((pid, r0, r1 - r0))
            if ranges:
                self._audit_fill_pages(ranges)
        lease.trimmed = False
        lease.committed = lease.offset
        lease.max_written = lease.offset
        if lease.window_size > 0 and lease.no_grow == 0:
            self._evict_window_front_pages_locked(
                lease, audit_now=audit, stream=stream
            )

    def _release_lease_now(self, lease: RowLease) -> None:
        with self._lock:
            lease._l0_capture_group = None
            lease._sib_max_holders = None
            lease._clear_pending_hit()
            lease._touched_layers.clear()
            if not lease.admitted:
                lease.retired = False
                lease.offset = 0
                lease.committed = 0
                lease.max_written = 0
                lease.trimmed = False
                lease.adopted_from = None
                lease._sync_leak_box()
                return
            # Drop unevaluated lazy slab write deps for an unretired abort so
            # drain() / _drop_engine never evaluates an aborted or failed graph.
            if not lease.retired:
                lid = lease._holder_key
                self._aborted_lease_keys.add(lid)
                for key in list(self._last_write_deps.keys()):
                    bucket = self._last_write_deps.get(key)
                    if bucket is not None:
                        bucket.pop(lid, None)
                        if not bucket:
                            self._last_write_deps.pop(key, None)
            # Unretired release: clear owner and reset fill_mark[p] = shared_bound[p]
            # on every surviving owned page so spoiled writes past match_bound are
            # never exposed and retry adopts cleanly. For mapped shared prefix
            # pages, decrement live_readers and remove the lease holder.
            old_shared = int(lease.shared_prefix_pages)
            made_idle = False
            for i, pid in enumerate(lease.pages):
                eid, slot = decode_page_id(pid)
                ext = self._extents[eid]
                if ext is None or slot >= ext.num_pages:
                    continue
                if i < old_shared and ext.owner_of(slot) is not lease:
                    if ext.live_readers[slot] > 0:
                        ext.live_readers[slot] -= 1
                    # _remove_holder decrements refcount and quarantines if 0.
                    self._remove_holder(pid, lease)
                    if (
                        ext.state[slot] == PAGE_LIVE
                        and ext.refcount[slot] > 0
                        and ext.owner_of(slot) is None
                        and ext.live_readers[slot] == 0
                    ):
                        made_idle = True
                else:
                    if ext.owner_of(slot) is lease:
                        ext.set_owner(slot, None)
                        if not lease.retired:
                            ext.fill_mark[slot] = ext.shared_bound[slot]
                    if ext.refcount[slot] > 0:
                        ext.refcount[slot] -= 1
                    if ext.refcount[slot] == 0 and ext.owner_of(slot) is None:
                        self._quarantine_page(pid)
                    elif (
                        ext.state[slot] == PAGE_LIVE
                        and ext.refcount[slot] > 0
                        and ext.owner_of(slot) is None
                        and ext.live_readers[slot] == 0
                    ):
                        made_idle = True
            if made_idle:
                self._pending_idle_budget = True
            if lease.table_row >= 0:
                self._quarantine_rows.append((self._epoch, lease.table_row))
                lease.table_row = -1
            lease.pages = []
            lease.dropped_pages = 0
            lease.valid_start_pos = 0
            lease.shared_prefix_pages = 0
            lease.admitted = False
            lease.retired = False
            lease.offset = 0
            lease.committed = 0
            lease.max_written = 0
            lease.trimmed = False
            lease.adopted_from = None
            lease.single_run = False
            lease.extent_id = -1
            lease.run_pages = 0
            if not lease.released:
                # Rotate holder key on in-place lease reset so a reused
                # RowLease never aliases prior aborted or retired epochs.
                lease._holder_key = -next(_LEASE_HOLDER_SEQ)
            lease._sync_leak_box()
            lease._invalidate_layer_views()

    # ---- Span capture, retirement, block handles, and page dedup -----------

    def unretire_lease(self, lease: RowLease) -> None:
        """Clear ``lease.retired`` when a retire=True store fails before commit."""
        with self._lock:
            if not lease.released:
                lease.retired = False

    def capture_span(
        self,
        lease: RowLease,
        length: int | None = None,
        *,
        retire: bool = False,
        salted_page_hashes: Sequence[int] | None = None,
        chain_root_hash: int | None = None,
        layout_sig: tuple[Any, ...] | None = None,
        layer_indices: Sequence[int] | None = None,
        holder_refs: int = 1,
    ) -> PageSpan | None:
        """Capture a zero-copy PageSpan over rows [0, b) of ``lease``.

        When ``retire=True``, drops fill marks on owned pages to
        ``max(shared_bound, rows_in_page(b))``, hands owned pages strictly
        past ``b`` to the span as its reclaimable soft tail, and registers
        salted page hashes (deduping any superseded tip on the same chain).
        """
        with self._lock:
            return self._capture_span_locked(
                lease,
                length,
                retire=retire,
                salted_page_hashes=salted_page_hashes,
                chain_root_hash=chain_root_hash,
                layout_sig=layout_sig,
                layer_indices=layer_indices,
                holder_refs=holder_refs,
            )

    def _capture_span_locked(
        self,
        lease: RowLease,
        length: int | None = None,
        *,
        retire: bool = False,
        salted_page_hashes: Sequence[int] | None = None,
        chain_root_hash: int | None = None,
        layout_sig: tuple[Any, ...] | None = None,
        layer_indices: Sequence[int] | None = None,
        holder_refs: int = 1,
    ) -> PageSpan | None:
        p = self.page_size
        # Zero-copy re-capture from an unadmitted pending_span (for example a
        # decode_ckpt_tick snapshot assembled into ckpt_store without admitting).
        if not lease.admitted:
            src = lease.pending_span
            if src is None or src.is_released or not src.pages:
                return None
            b = lease.pending_len if length is None else min(int(length), lease.pending_len)
            src_start = int(src.window_start_pos)
            eff_start = max(src_start, int(src.valid_start_pos))
            if b <= src_start:
                return None
            win_sz = int(lease.window_size or src.window_size)
            if win_sz > 0 and eff_start > 0 and b < eff_start + win_sz:
                return None
            skip_pages = (
                max(0, (b - win_sz) // p - (src_start // p))
                if win_sz > 0 and b >= win_sz
                else 0
            )
            span_start = src_start + skip_pages * p
            local_b = b - span_start
            n_used = math.ceil(local_b / p)
            if skip_pages + n_used > len(src.pages):
                return None
            used_pages = list(src.pages[skip_pages : skip_pages + n_used])
            lsig = self.layout_sig if layout_sig is None else tuple(layout_sig)
            l_idx = (
                tuple(int(i) for i in layer_indices)
                if layer_indices is not None
                else src.layer_indices
            )
            hashes = (
                tuple(int(h) for h in salted_page_hashes)
                if salted_page_hashes is not None
                and span_start == 0
                and eff_start == 0
                else None
            )
            base_vsp = max(span_start, eff_start)
            layer_vsp: dict[int, int] = {}
            if src._layer_valid_start_pos:
                for li, v in src._layer_valid_start_pos.items():
                    if int(v) > base_vsp:
                        layer_vsp[int(li)] = int(v)
            for ref in list(lease._layers):
                sib = ref()
                if sib is not None:
                    sv = int(getattr(sib, "_valid_start_pos", 0) or 0)
                    if sv > base_vsp:
                        li_s = int(sib.layer_idx)
                        layer_vsp[li_s] = max(layer_vsp.get(li_s, base_vsp), sv)
            span = PageSpan(
                self,
                used_pages,
                local_b,
                soft_tail=None,
                salted_page_hashes=hashes,
                layout_sig=lsig,
                layer_indices=l_idx,
                holder_refs=holder_refs,
                window_start_pos=span_start,
                window_offset=b,
                window_size=win_sz,
                valid_start_pos=base_vsp,
                layer_valid_start_pos=layer_vsp or None,
            )
            for i, pid in enumerate(used_pages):
                self._add_holder(pid, span, span.page_bound(i))
            if retire and span.salted_page_hashes and self.pool_kind != "qsa":
                self._dedup_candidates[id(span)] = span
                self.register_tip_hashes(span)
            return span

        if not lease.pages:
            return None
        b = lease.offset if length is None else min(int(length), lease.offset)
        sp = lease.start_pos
        eff_start = max(sp, int(lease.valid_start_pos))
        if b <= sp:
            return None
        win_sz = int(lease.window_size)
        if win_sz > 0 and eff_start > 0 and b < eff_start + win_sz:
            return None
        skip_pages = (
            max(0, (b - win_sz) // p - lease.dropped_pages)
            if win_sz > 0 and b >= win_sz
            else 0
        )
        span_start = (lease.dropped_pages + skip_pages) * p
        local_b = b - span_start
        n_used = math.ceil(local_b / p)
        if skip_pages + n_used > len(lease.pages):
            return None
        used_pages = list(lease.pages[skip_pages : skip_pages + n_used])
        soft_tail: list[int] = []
        if retire and lease.single_run and skip_pages + n_used < len(lease.pages):
            # Transfer owned pages strictly above b as the retired span's soft tail.
            for pid in lease.pages[skip_pages + n_used :]:
                ext, slot = self._ext_slot(pid)
                if (
                    ext.owner_of(slot) is lease
                    and ext.refcount[slot] == 1
                    and ext.shared_bound[slot] == 0
                ):
                    soft_tail.append(pid)
                else:
                    break

        lsig = self.layout_sig if layout_sig is None else tuple(layout_sig)
        l_idx = (
            tuple(int(i) for i in layer_indices)
            if layer_indices is not None
            else (tuple(lease.layer_indices) if lease.layer_indices else None)
        )
        hashes = (
            tuple(int(h) for h in salted_page_hashes)
            if salted_page_hashes is not None
            and span_start == 0
            and eff_start == 0
            else None
        )
        base_vsp = max(span_start, eff_start)
        layer_vsp_ad: dict[int, int] = {}
        for ref in list(lease._layers):
            sib = ref()
            if sib is not None:
                sv = int(getattr(sib, "_valid_start_pos", 0) or 0)
                if sv > base_vsp:
                    li_s = int(sib.layer_idx)
                    layer_vsp_ad[li_s] = max(layer_vsp_ad.get(li_s, base_vsp), sv)
        span = PageSpan(
            self,
            used_pages,
            local_b,
            soft_tail=soft_tail,
            salted_page_hashes=hashes,
            layout_sig=lsig,
            layer_indices=l_idx,
            holder_refs=holder_refs,
            window_start_pos=span_start,
            window_offset=b,
            window_size=win_sz,
            valid_start_pos=base_vsp,
            layer_valid_start_pos=layer_vsp_ad or None,
        )
        if not retire:
            self._pin_lease_write_deps_locked(lease)
        if retire and skip_pages > 0:
            for pid in lease.pages[:skip_pages]:
                ext, slot = self._ext_slot(pid)
                if ext.owner_of(slot) is lease:
                    ext.fill_mark[slot] = ext.shared_bound[slot]
        for i, pid in enumerate(used_pages):
            bound = span.page_bound(i)
            self._add_holder(pid, span, bound)
            if retire:
                ext, slot = self._ext_slot(pid)
                if ext.owner_of(slot) is lease:
                    ext.fill_mark[slot] = max(ext.shared_bound[slot], bound)
        for tpid in soft_tail:
            ext, slot = self._ext_slot(tpid)
            ext.refcount[slot] += 1
            ext.fill_mark[slot] = 0
        if soft_tail:
            self._retired_soft_tails[id(span)] = span
        if retire:
            lease.retired = True

        # Register tip hashes and dedup only the superseded prior turn of this
        # conversation (lease.adopted_from), never sibling chats that happen to
        # share a system prompt while RAM is free. Skip QSA pools because lazy
        # stream 3 (blocks) and stream 4 (pos) vary independently of token prefix.
        if span.salted_page_hashes and self.pool_kind != "qsa":
            self._dedup_candidates[id(span)] = span
            self.register_tip_hashes(span)
            prev_ref = lease.adopted_from
            prev_tip = prev_ref() if prev_ref is not None else None
            if (
                retire
                and prev_tip is not None
                and prev_tip is not span
                and not prev_tip.is_released
                and prev_tip.salted_page_hashes
                and len(span.salted_page_hashes) >= len(prev_tip.salted_page_hashes)
                and span.salted_page_hashes[: len(prev_tip.salted_page_hashes)]
                == prev_tip.salted_page_hashes
            ):
                self.dedup_span(prev_tip)

        return span

    def capture_block_handles(
        self,
        lease: RowLease,
        block_size: int,
        n_blocks: int,
        layer_indices: Sequence[int],
    ) -> list[PagedBlockHandle]:
        """Create zero-copy PagedBlockHandles for the first ``n_blocks`` blocks."""
        with self._lock:
            if not lease.admitted or n_blocks <= 0:
                return []
            bs = int(block_size)
            p = self.page_size
            if bs > p or p % bs != 0:
                raise ValueError(
                    f"block_size {bs} must divide page_size {p}"
                )
            max_blocks = min(
                n_blocks,
                lease.offset // bs,
                (len(lease.pages) * p) // bs,
            )
            if max_blocks <= 0:
                return []
            self._pin_lease_write_deps_locked(lease)
            handles: list[PagedBlockHandle] = []
            for bi in range(max_blocks):
                tok_start = bi * bs
                page_idx = tok_start // p
                row_off = tok_start % p
                pid = lease.pages[page_idx]
                h = PagedBlockHandle(self, pid, row_off, bs, layer_indices)
                self._add_holder(pid, h, row_off + bs)
                handles.append(h)
            return handles

    def _release_span_pages(self, span: PageSpan) -> None:
        self._retired_soft_tails.pop(id(span), None)
        self._dedup_candidates.pop(id(span), None)
        for pid in span.pages:
            self._remove_holder(pid, span)
        for tpid in span.soft_tail:
            eid, slot = decode_page_id(tpid)
            ext = self._extents[eid]
            if ext is None or slot >= ext.num_pages:
                continue
            if ext.refcount[slot] > 0:
                ext.refcount[slot] -= 1
            if ext.refcount[slot] == 0 and ext.owner_of(slot) is None:
                self._quarantine_page(tpid)
        span.soft_tail.clear()

    def _release_block_handle(self, handle: PagedBlockHandle) -> None:
        self._remove_holder(handle.page_id, handle)

    def reclaim_retired_soft_tails(self, max_pages: int | None = None) -> int:
        """Rule 4 step 3: reclaim soft tails of retired idle entries from far end.
        Never touches any live row's soft tail."""
        with self._lock:
            reclaimed = 0
            for sid in list(self._retired_soft_tails.keys()):
                if max_pages is not None and reclaimed >= max_pages:
                    break
                span = self._retired_soft_tails.get(sid)
                if span is None or span.is_released or not span.soft_tail:
                    self._retired_soft_tails.pop(sid, None)
                    continue
                while span.soft_tail:
                    if max_pages is not None and reclaimed >= max_pages:
                        break
                    tpid = span.soft_tail.pop()  # far end first
                    eid, slot = decode_page_id(tpid)
                    ext = self._extents[eid]
                    if ext is not None and slot < ext.num_pages:
                        if ext.refcount[slot] > 0:
                            ext.refcount[slot] -= 1
                        if ext.refcount[slot] == 0 and ext.owner_of(slot) is None:
                            self._quarantine_page(tpid)
                            reclaimed += 1
                if not span.soft_tail:
                    self._retired_soft_tails.pop(sid, None)
            return reclaimed

    def register_tip_hashes(self, span: PageSpan) -> None:
        """Register full-page salted chain hashes of a chat's newest tip without
        altering its contiguous pages."""
        with self._lock:
            if (
                self.pool_kind == "qsa"
                or span.is_released
                or not span.salted_page_hashes
            ):
                return
            for i, h in enumerate(span.salted_page_hashes):
                if i >= len(span.pages):
                    break
                pid = span.pages[i]
                key = (int(h), span.layout_sig)
                cur = self.page_hash_index.get(key)
                if cur is None or not self._page_live(cur[0], cur[1]):
                    self._index_set_hash(key, pid, self.page_generation(pid))

    def dedup_span(self, span: PageSpan) -> int:
        """Deduplicate one idle span against page_hash_index.

        Re-registers stale entries (so later chats dedup after an earlier chat
        evicts), swaps duplicate full pages to the canonical live page, and
        quarantines old pages only when refcount reaches 0.
        """
        with self._lock:
            if (
                self.pool_kind == "qsa"
                or span.is_released
                or not span.salted_page_hashes
            ):
                return 0
            deduped = 0
            p = self.page_size
            for i, h in enumerate(span.salted_page_hashes):
                if i >= len(span.pages):
                    break
                old_pid = span.pages[i]
                key = (int(h), span.layout_sig)
                cur = self.page_hash_index.get(key)
                if cur is None or not self._page_live(cur[0], cur[1]):
                    # Stale or absent: re-register this live page as canonical.
                    ext, slot = self._ext_slot(old_pid)
                    if ext.state[slot] == PAGE_LIVE and ext.refcount[slot] > 0:
                        self._index_set_hash(key, old_pid, ext.generation[slot])
                    continue
                cpid, _ = cur
                if cpid == old_pid:
                    continue
                # Swap span.pages[i] -> cpid: add canonical ref BEFORE releasing old.
                span.pages[i] = cpid
                self._add_holder(cpid, span, p)
                self._remove_holder(old_pid, span)
                deduped += 1
                self.pool_dedup_pages += 1
            # A deduped span's pages are no longer contiguous with its old soft tail;
            # release its soft tail immediately so those pages can be reclaimed.
            if deduped > 0 and span.soft_tail:
                self._retired_soft_tails.pop(id(span), None)
                for tpid in span.soft_tail:
                    eid, slot = decode_page_id(tpid)
                    ext = self._extents[eid]
                    if ext is not None and slot < ext.num_pages:
                        if ext.refcount[slot] > 0:
                            ext.refcount[slot] -= 1
                        if ext.refcount[slot] == 0 and ext.owner_of(slot) is None:
                            self._quarantine_page(tpid)
                span.soft_tail.clear()
            return deduped

    def dedup_idle_entries(self, max_pages: int | None = None) -> int:
        """Rule 4 step 4: dedup idle spans oldest-first via page_hash_index."""
        with self._lock:
            total = 0
            for sid in list(self._dedup_candidates.keys()):
                if max_pages is not None and total >= max_pages:
                    break
                span = self._dedup_candidates.get(sid)
                if span is None or span.is_released:
                    self._dedup_candidates.pop(sid, None)
                    continue
                total += self.dedup_span(span)
            return total

    # ---- Idle compaction (at a drain, idle pages only) ----------------------

    def compact_idle(self, *, reclaim_soft_tails: bool = True) -> int:
        """Compact idle pages (owner is None) into lower extents at a drain.

        Never moves any page owned by a live row. Preserves ascending slot order
        within each extent so contiguous multi-page spans remain contiguous after
        compaction. Updates every referencing PagedBlockHandle, PageSpan, and
        page_hash_index entry. Returns count of pages moved.
        """
        with self._lock:
            if self._is_off_owner_thread():
                return 0
            if reclaim_soft_tails:
                self.reclaim_retired_soft_tails()
            self._drain_locked()
            # Collect idle live pages from highest extent downward, preserving
            # ascending slot order within each extent so multi-page spans stay
            # contiguous when moved to lower extents.
            idle_pids: list[int] = []
            free_pids: list[int] = []
            for eid in range(MAX_EXTENTS):
                ext = self._extents[eid]
                if ext is None:
                    continue
                for slot in range(ext.num_pages):
                    if ext.state[slot] == PAGE_FREE:
                        free_pids.append(encode_page_id(eid, slot))
            for eid in range(MAX_EXTENTS - 1, -1, -1):
                ext = self._extents[eid]
                if ext is None or ext.has_live_rows():
                    continue
                for slot in range(ext.num_pages):
                    if (
                        ext.state[slot] == PAGE_LIVE
                        and ext.owner_of(slot) is None
                        and ext.refcount[slot] > 0
                    ):
                        idle_pids.append(encode_page_id(eid, slot))

            if not idle_pids or not free_pids:
                return 0
            moves: list[tuple[int, int, int]] = []
            fi = 0
            for src in idle_pids:
                if fi >= len(free_pids):
                    break
                dst = free_pids[fi]
                if dst >= src:
                    continue
                fi += 1
                se, ss = self._ext_slot(src)
                rows = max(se.fill_mark[ss], se.shared_bound[ss])
                moves.append((src, dst, max(1, rows)))

            if not moves:
                return 0

            # Snapshot pre-move generations so stale page_hash_index entries are
            # never resurrected onto the moved page.
            old_gens = {
                src: self._ext_slot(src)[0].generation[self._ext_slot(src)[1]]
                for src, _, _ in moves
            }

            # Claim destination slots before copying; roll back on copy failure.
            for _, dst, _ in moves:
                de, ds = self._ext_slot(dst)
                de.state[ds] = PAGE_LIVE
                de.generation[ds] = self._alloc_gen()
                de.refcount[ds] = 0
                de.fill_mark[ds] = 0
                de.shared_bound[ds] = 0
                de.owner[ds] = None

            try:
                self._execute_copy_waves(moves, eval_sync=True)
            except BaseException:
                for _, dst, _ in moves:
                    de, ds = self._ext_slot(dst)
                    de.state[ds] = PAGE_FREE
                    de.refcount[ds] = 0
                    de.fill_mark[ds] = 0
                    de.shared_bound[ds] = 0
                raise

            # Rebind live page_hash_index entries ONLY when their recorded
            # generation matches the source page before the move; drop stale
            # entries rather than reviving them.
            rebind_map = {src: dst for src, dst, _ in moves}
            for key, (pid, gen) in list(self.page_hash_index.items()):
                new_pid = rebind_map.get(pid)
                if new_pid is None:
                    continue
                if gen == old_gens[pid]:
                    self._index_set_hash(
                        key, new_pid, self.page_generation(new_pid)
                    )
                else:
                    self.page_hash_index.pop(key, None)
                    old_keys = self._page_to_hash_keys.get(pid)
                    if old_keys is not None:
                        old_keys.discard(key)
                        if not old_keys:
                            self._page_to_hash_keys.pop(pid, None)

            # Rebind every holder and quarantine moved source pages.
            for src, dst, _ in moves:
                se, ss = self._ext_slot(src)
                de, ds = self._ext_slot(dst)
                de.refcount[ds] = se.refcount[ss]
                de.fill_mark[ds] = se.fill_mark[ss]
                de.shared_bound[ds] = se.shared_bound[ss]
                de.owner[ds] = None
                holders = self._holders.pop(src, None)
                if holders:
                    self._holders[dst] = holders
                    for h_ref, _, _ in holders.values():
                        holder = (
                            h_ref() if isinstance(h_ref, weakref.ref) else h_ref
                        )
                        if holder is not None:
                            holder.rebind_page(src, dst)
                for sp in self._retired_soft_tails.values():
                    if src in sp.soft_tail:
                        sp.rebind_page(src, dst)
                se.refcount[ss] = 0
                self._quarantine_page(src)

            self.pool_compaction_moves += len(moves)
            self._drain_locked()
            return len(moves)

    # ---- Low-level per-layer pool view, gather, scatter helpers -------------

    def _subset_slabs_and_streams(
        self,
        layer_idx: int,
        stream_indices: Sequence[int] | None = None,
    ) -> tuple[list[mx.array], list[int], list[int], list[Any]]:
        """Return ``(slabs, ext_pages, reg_offsets, streams)`` for ``layer_idx``,
        optionally projected to ``stream_indices``."""
        li = int(layer_idx)
        all_streams = self._layer_streams[li]
        assert all_streams is not None and len(all_streams) >= 1
        slabs, ext_pages, all_offs = self._kq_slabs_for_layer(li)
        if stream_indices is None:
            return slabs, ext_pages, all_offs, all_streams
        idxs = [int(i) for i in stream_indices]
        n_s = len(all_streams)
        sub_streams = [all_streams[si] for si in idxs]
        if idxs == list(range(n_s)):
            return slabs, ext_pages, all_offs, sub_streams
        n_ext = len(slabs)
        sub_offs = [all_offs[e * n_s + si] for e in range(n_ext) for si in idxs]
        return slabs, ext_pages, sub_offs, sub_streams

    def run_views_for_layer(
        self,
        lease: RowLease,
        layer_idx: int,
        *,
        stream_indices: Sequence[int] | None = None,
    ) -> tuple[mx.array, ...]:
        """Zero-copy single-run [1, H, run_rows / tpr, width] views for every
        (or selected) stream of ``layer_idx``."""
        if not lease.single_run or lease.extent_id < 0:
            raise RuntimeError("run_views_for_layer requires a single-run lease")
        li = int(layer_idx)
        ext = self._extents[lease.extent_id]
        assert ext is not None
        if ext.slabs[li] is None:
            self._alloc_extent_layer_slab(ext, li)
        all_streams = self._layer_streams[li]
        assert all_streams is not None and len(all_streams) >= 1
        idxs = (
            range(len(all_streams))
            if stream_indices is None
            else [int(i) for i in stream_indices]
        )
        slab = self.slab_for_read(li, lease.extent_id)
        tok0 = lease.start_slot * self.page_size
        toks = lease.run_pages * self.page_size
        offs = ext.region_offsets[li]
        return tuple(
            self._kq.kv_pool_view(
                slab,
                ext.num_pages,
                self.page_size,
                all_streams[si],
                offs[si],
                tok0 // int(all_streams[si].tokens_per_row),
                toks // int(all_streams[si].tokens_per_row),
            )
            for si in idxs
        )

    def gather_lease_layer(
        self,
        lease: RowLease,
        layer_idx: int,
        start: int,
        count: int,
        *,
        stream: Any = None,
        stream_indices: Sequence[int] | None = None,
    ) -> tuple[mx.array, ...]:
        """Gather logical tokens [start, start + count) for every (or selected)
        stream of ``layer_idx`` via kv_pool_gather."""
        li = int(layer_idx)
        all_streams = self._layer_streams[li]
        assert all_streams is not None and len(all_streams) >= 1
        streams = (
            all_streams
            if stream_indices is None
            else [all_streams[int(i)] for i in stream_indices]
        )
        s_i = int(start)
        c_i = int(count)
        if not lease.admitted or lease.table_row < 0:
            raise ValueError(
                "gather_lease_layer requires an admitted lease with a valid table_row"
            )
        if s_i < 0 or c_i < 0 or s_i + c_i > lease.local_len:
            raise ValueError(
                f"gather_lease_layer range [{s_i}, {s_i + c_i}) out of bounds "
                f"for lease local_len={lease.local_len}"
            )
        for st in streams:
            tpr = int(st.tokens_per_row)
            if s_i % tpr != 0 or c_i % tpr != 0:
                raise ValueError(
                    f"gather_lease_layer range [{s_i}, {s_i + c_i}) must align "
                    f"to stream tokens_per_row={tpr}"
                )
        if c_i == 0:
            return tuple(
                mx.zeros((1, st.heads, 0, st.width), dtype=st.dtype)
                for st in streams
            )
        slabs, ext_pages, reg_offsets, sub_streams = (
            self._subset_slabs_and_streams(li, stream_indices)
        )
        params = mx.array([lease.table_row, lease.local_len], dtype=mx.int32)
        mx.eval(params)
        ref = self._kq.KVPoolRef(
            slabs,
            ext_pages,
            reg_offsets,
            self._table_i32,
            self.page_size,
            sub_streams,
            params,
            0,
            1,
        )
        self.pool_gathers += 1
        kw = {"stream": stream} if stream is not None else {}
        return tuple(self._kq.kv_pool_gather(ref, s_i, c_i, **kw))

    def gather_rows_layer(
        self,
        leases: Sequence[RowLease],
        layer_idx: int,
        indices: mx.array,
        lengths: Sequence[int],
        *,
        stream: Any = None,
        stream_indices: Sequence[int] | None = None,
    ) -> tuple[mx.array, ...]:
        """Gather arbitrary logical rows named by 1-D [N] or 2-D [B, N] int32/uint32
        ``indices`` via kq.kv_pool_gather_rows."""
        li = int(layer_idx)
        ref, _ = self.make_sdpa_pool_ref(
            leases, li, lengths, stream_indices=stream_indices
        )
        self.pool_gathers += 1
        kw = {"stream": stream} if stream is not None else {}
        return tuple(self._kq.kv_pool_gather_rows(ref, indices, **kw))

    def gather_pages_layer(
        self,
        layer_idx: int,
        pages: Sequence[int],
        start: int,
        count: int,
        *,
        stream: Any = None,
        stream_indices: Sequence[int] | None = None,
    ) -> tuple[mx.array, ...]:
        """Gather [start, start + count) from an arbitrary page list for one layer."""
        with self._lock:
            return self._gather_pages_layer_locked(
                layer_idx,
                pages,
                start,
                count,
                stream=stream,
                stream_indices=stream_indices,
            )

    def _gather_pages_layer_locked(
        self,
        layer_idx: int,
        pages: Sequence[int],
        start: int,
        count: int,
        *,
        stream: Any = None,
        stream_indices: Sequence[int] | None = None,
    ) -> tuple[mx.array, ...]:
        li = int(layer_idx)
        all_streams = self._layer_streams[li]
        assert all_streams is not None and len(all_streams) >= 1
        idxs = (
            list(range(len(all_streams)))
            if stream_indices is None
            else [int(i) for i in stream_indices]
        )
        streams = [all_streams[si] for si in idxs]
        s_i = int(start)
        c_i = int(count)
        if c_i <= 0:
            return tuple(
                mx.zeros((1, st.heads, 0, st.width), dtype=st.dtype)
                for st in streams
            )
        for st in streams:
            tpr = int(st.tokens_per_row)
            if s_i % tpr != 0 or c_i % tpr != 0:
                raise ValueError(
                    f"gather_pages_layer range [{s_i}, {s_i + c_i}) must align "
                    f"to stream tokens_per_row={tpr}"
                )
        # Fast contiguous view path when pages form one run.
        e0, s0 = decode_page_id(pages[0])
        is_contig = all(
            decode_page_id(pid) == (e0, s0 + i) for i, pid in enumerate(pages)
        )
        if is_contig:
            ext = self._extents[e0]
            assert ext is not None
            if ext.slabs[li] is None:
                self._alloc_extent_layer_slab(ext, li)
            slab = self.slab_for_read(li, e0)
            tok0 = s0 * self.page_size + s_i
            offs = ext.region_offsets[li]
            kw = {"stream": stream} if stream is not None else {}
            views = [
                self._kq.kv_pool_view(
                    slab,
                    ext.num_pages,
                    self.page_size,
                    all_streams[si],
                    offs[si],
                    tok0 // int(all_streams[si].tokens_per_row),
                    c_i // int(all_streams[si].tokens_per_row),
                    **kw,
                )
                for si in idxs
            ]
            # Force owned copies even when heads == 1 or full-extent makes a view row-contiguous.
            if stream is not None:
                with mx.stream(stream):
                    outs = tuple(owned_copy(v) for v in views)
            else:
                outs = tuple(owned_copy(v) for v in views)
            mx.async_eval(*outs)
            return outs

        # Split pages: use a temporary table row and kv_pool_gather (falling back
        # to per-page views when all table rows are occupied so dense fallback
        # never fails on table-row exhaustion).
        try:
            row = self._alloc_table_row()
        except PagePoolOutOfMemoryError:
            n_streams = len(streams)
            parts: list[list[mx.array]] = [[] for _ in range(n_streams)]
            p_sz = self.page_size
            pos = s_i
            rem_c = c_i
            kw = {"stream": stream} if stream is not None else {}
            while rem_c > 0:
                pi = pos // p_sz
                in_p = pos % p_sz
                take = min(rem_c, p_sz - in_p)
                eid_p, slot_p = decode_page_id(pages[pi])
                ext_p = self._extents[eid_p]
                assert ext_p is not None
                if ext_p.slabs[li] is None:
                    self._alloc_extent_layer_slab(ext_p, li)
                slab_p = self.slab_for_read(li, eid_p)
                offs_p = ext_p.region_offsets[li]
                tok0_p = slot_p * p_sz + in_p
                for pos_i, si in enumerate(idxs):
                    st = all_streams[si]
                    tpr = int(st.tokens_per_row)
                    parts[pos_i].append(
                        self._kq.kv_pool_view(
                            slab_p,
                            ext_p.num_pages,
                            p_sz,
                            st,
                            offs_p[si],
                            tok0_p // tpr,
                            take // tpr,
                            **kw,
                        )
                    )
                pos += take
                rem_c -= take
            if len(parts[0]) == 1:
                if stream is not None:
                    with mx.stream(stream):
                        outs = tuple(owned_copy(p_l[0]) for p_l in parts)
                else:
                    outs = tuple(owned_copy(p_l[0]) for p_l in parts)
            elif stream is not None:
                with mx.stream(stream):
                    outs = tuple(mx.concatenate(p_l, axis=2) for p_l in parts)
            else:
                outs = tuple(mx.concatenate(p_l, axis=2) for p_l in parts)
            mx.async_eval(*outs)
            return outs
        try:
            self._write_table_row(row, pages)
            slabs, ext_pages, reg_offsets, sub_streams = (
                self._subset_slabs_and_streams(li, stream_indices)
            )
            params = mx.array([row, s_i + c_i], dtype=mx.int32)
            mx.eval(params)
            ref = self._kq.KVPoolRef(
                slabs,
                ext_pages,
                reg_offsets,
                self._table_i32,
                self.page_size,
                sub_streams,
                params,
                0,
                1,
            )
            self.pool_gathers += 1
            kw = {"stream": stream} if stream is not None else {}
            outs = tuple(self._kq.kv_pool_gather(ref, s_i, c_i, **kw))
            # Submit gather before quarantining temporary table row.
            mx.async_eval(*outs)
            return outs
        finally:
            self._quarantine_rows.append((self._epoch, row))

    def gather_blocks_layer(
        self,
        layer_idx: int,
        blocks: Sequence[PagedBlockHandle],
        total_tokens: int | None = None,
        *,
        stream: Any = None,
        stream_indices: Sequence[int] | None = None,
    ) -> tuple[mx.array, ...]:
        """Gather a sequence of PagedBlockHandles for every (or selected) stream of one layer."""
        with self._lock:
            return self._gather_blocks_layer_locked(
                layer_idx,
                blocks,
                total_tokens=total_tokens,
                stream=stream,
                stream_indices=stream_indices,
            )

    def _gather_blocks_layer_locked(
        self,
        layer_idx: int,
        blocks: Sequence[PagedBlockHandle],
        total_tokens: int | None = None,
        *,
        stream: Any = None,
        stream_indices: Sequence[int] | None = None,
    ) -> tuple[mx.array, ...]:
        li = int(layer_idx)
        all_streams = self._layer_streams[li]
        assert all_streams is not None and len(all_streams) >= 1
        idxs = (
            list(range(len(all_streams)))
            if stream_indices is None
            else [int(i) for i in stream_indices]
        )
        streams = [all_streams[si] for si in idxs]
        n_streams = len(streams)
        parts: list[list[mx.array]] = [[] for _ in range(n_streams)]
        rem = total_tokens
        kw = {"stream": stream} if stream is not None else {}
        for b in blocks:
            if rem is not None and rem <= 0:
                break
            take = b.length if rem is None else min(b.length, rem)
            eid, slot = decode_page_id(b.page_id)
            ext = self._extents[eid]
            assert ext is not None
            if ext.slabs[li] is None:
                self._alloc_extent_layer_slab(ext, li)
            slab = self.slab_for_read(li, eid)
            tok0 = slot * self.page_size + b.row_offset
            offs = ext.region_offsets[li]
            for pos_i, si in enumerate(idxs):
                st = all_streams[si]
                tpr = int(st.tokens_per_row)
                if tok0 % tpr != 0 or take % tpr != 0:
                    raise ValueError(
                        f"gather_blocks_layer block range [{tok0}, {tok0 + take}) "
                        f"must align to stream tokens_per_row={tpr}"
                    )
                parts[pos_i].append(
                    self._kq.kv_pool_view(
                        slab,
                        ext.num_pages,
                        self.page_size,
                        st,
                        offs[si],
                        tok0 // tpr,
                        take // tpr,
                        **kw,
                    )
                )
            if rem is not None:
                rem -= take
        if not parts[0]:
            return tuple(
                mx.zeros((1, st.heads, 0, st.width), dtype=st.dtype)
                for st in streams
            )
        if len(parts[0]) == 1:
            if stream is not None:
                with mx.stream(stream):
                    outs = tuple(owned_copy(p_l[0]) for p_l in parts)
            else:
                outs = tuple(owned_copy(p_l[0]) for p_l in parts)
            mx.async_eval(*outs)
            return outs
        if stream is not None:
            with mx.stream(stream):
                outs = tuple(mx.concatenate(p_l, axis=2) for p_l in parts)
        else:
            outs = tuple(mx.concatenate(p_l, axis=2) for p_l in parts)
        mx.async_eval(*outs)
        return outs

    def scatter_lease_layer(
        self,
        lease: RowLease,
        layer_idx: int,
        xs: Sequence[mx.array],
        start: int,
        *,
        stream: Any = None,
        stream_indices: Sequence[int] | None = None,
    ) -> list[mx.array]:
        """Scatter per-stream [1, H, n / tpr, width] arrays into ``lease`` at
        logical token offset ``start``."""
        li = int(layer_idx)
        slabs, ext_pages, reg_offsets, streams = self._subset_slabs_and_streams(
            li, stream_indices
        )
        assert len(streams) == len(xs)
        s_i = int(start)
        n_tokens = int(xs[0].shape[2]) * int(streams[0].tokens_per_row)
        for xi, st in zip(xs, streams):
            tpr = int(st.tokens_per_row)
            if s_i % tpr != 0:
                raise ValueError(
                    f"scatter_lease_layer start={s_i} must align to tokens_per_row={tpr}"
                )
            if int(xi.shape[2]) * tpr != n_tokens:
                raise ValueError(
                    f"scatter_lease_layer stream rows {xi.shape[2]} * tpr={tpr} "
                    f"!= n_tokens={n_tokens}"
                )
        if not lease.admitted or lease.table_row < 0:
            raise ValueError(
                "scatter_lease_layer requires an admitted lease with a valid table_row"
            )
        if s_i < 0 or n_tokens < 0 or s_i + n_tokens > lease.capacity_rows:
            raise ValueError(
                f"scatter_lease_layer range [{s_i}, {s_i + n_tokens}) out of bounds "
                f"for lease capacity_rows={lease.capacity_rows}"
            )
        params = mx.array([lease.table_row, s_i + n_tokens], dtype=mx.int32)
        mx.eval(params)
        ref = self._kq.KVPoolRef(
            slabs,
            ext_pages,
            reg_offsets,
            self._table_i32,
            self.page_size,
            streams,
            params,
            0,
            1,
        )
        cur_stream = (
            stream if stream is not None else mx.default_stream(mx.default_device())
        )
        self.note_writer_stream(cur_stream)
        cast_xs = [
            x if x.dtype == s.dtype else x.astype(s.dtype)
            for x, s in zip(xs, streams)
        ]
        res = self._kq.kv_pool_scatter(ref, cast_xs, s_i, stream=cur_stream)
        self.update_layer_slabs(
            li, res, writer_leases=frozenset((lease._holder_key,))
        )
        return list(res)

    def append_leases_layer(
        self,
        leases: Sequence[RowLease],
        layer_idx: int,
        xs: Sequence[mx.array],
        prev_offsets: Sequence[int],
        *,
        stream: Any = None,
        allow_noop_rows: bool = False,
        stream_indices: Sequence[int] | None = None,
    ) -> list[mx.array]:
        """Batch-append per-stream [B, H, n / tpr, width] arrays into each lease
        at its own logical token offset ``prev_offsets[b]`` via kq.kv_pool_append.

        When ``allow_noop_rows=True``, rows with ``prev_offsets[b] < 0`` are
        encoded as no-op rows; otherwise negative offsets raise ValueError.
        """
        self._bind_owner_thread()
        li = int(layer_idx)
        slabs, ext_pages, reg_offsets, streams = self._subset_slabs_and_streams(
            li, stream_indices
        )
        assert len(streams) == len(xs)
        b_size = len(leases)
        if b_size == 0:
            return []
        if len(prev_offsets) != b_size:
            raise ValueError(
                f"append_leases_layer prev_offsets length {len(prev_offsets)} != batch size {b_size}"
            )
        n_tokens = int(xs[0].shape[2]) * int(streams[0].tokens_per_row)
        if n_tokens <= 0:
            return []
        for xi, st in zip(xs, streams):
            tpr = int(st.tokens_per_row)
            if int(xi.shape[0]) != b_size or int(xi.shape[2]) * tpr != n_tokens:
                raise ValueError(
                    f"append_leases_layer input shape {xi.shape} incompatible "
                    f"with batch size {b_size}, n_tokens={n_tokens}, tpr={tpr}"
                )
        po_ints = [int(o) for o in prev_offsets]
        if allow_noop_rows and all(po < 0 for po in po_ints):
            return []
        trows: list[int] = []
        for b_i, (lease, po) in enumerate(zip(leases, po_ints)):
            if po < 0:
                if allow_noop_rows:
                    trows.append(-1)
                    continue
                raise ValueError(
                    f"append_leases_layer row {b_i} range [{po}, {po + n_tokens}) "
                    f"exceeds lease capacity {lease.capacity_rows}"
                )
            if not lease.admitted or lease.table_row < 0:
                raise ValueError(
                    "append_leases_layer requires admitted leases with valid table_row"
                )
            for st in streams:
                tpr = int(st.tokens_per_row)
                if po % tpr != 0:
                    raise ValueError(
                        f"append_leases_layer row {b_i} offset {po} must align "
                        f"to tokens_per_row={tpr}"
                    )
            if po + n_tokens > lease.capacity_rows:
                raise ValueError(
                    f"append_leases_layer row {b_i} range [{po}, {po + n_tokens}) "
                    f"exceeds lease capacity {lease.capacity_rows}"
                )
            trows.append(int(lease.table_row))
        params = mx.array(trows + po_ints, dtype=mx.int32)
        ref = self._kq.KVPoolRef(
            slabs,
            ext_pages,
            reg_offsets,
            self._table_i32,
            self.page_size,
            streams,
            params,
            0,
            b_size,
        )
        cur_stream = (
            stream if stream is not None else mx.default_stream(mx.default_device())
        )
        self.note_writer_stream(cur_stream)
        cast_xs = [
            x if x.dtype == s.dtype else x.astype(s.dtype)
            for x, s in zip(xs, streams)
        ]
        res = self._kq.kv_pool_append(ref, cast_xs, stream=cur_stream)
        self.update_layer_slabs(
            li, res, writer_leases=frozenset(ls._holder_key for ls in leases)
        )
        return list(res)

    def make_sdpa_pool_ref(
        self,
        leases: Sequence[RowLease],
        layer_idx: int,
        lengths: Sequence[int],
        *,
        allow_kvarn_sink_cap: int = 0,
        stream_indices: Sequence[int] | None = None,
        extra_params: Sequence[int] | None = None,
    ) -> tuple[Any, int]:
        """Build a KVPoolRef and explicit hard max_kv_len for pool SDPA and
        indexer kernels (1..6 stream dense/window/latent/MSA/QSA/kv8/kvarn)."""
        li = int(layer_idx)
        slabs, ext_pages, reg_offsets, streams = self._subset_slabs_and_streams(
            li, stream_indices
        )
        b_size = len(leases)
        if len(lengths) != b_size:
            raise ValueError(
                f"make_sdpa_pool_ref lengths count {len(lengths)} != batch size {b_size}"
            )
        lens = [int(x) for x in lengths]
        max_table_rows = self.max_pages_per_row * self.page_size
        sink_cap = int(allow_kvarn_sink_cap)
        trows: list[int] = []
        for b_i, (lease, ln) in enumerate(zip(leases, lens)):
            if sink_cap > 0:
                if lease.admitted and lease.table_row >= 0:
                    row_lim = (
                        sink_cap
                        + min(lease.capacity_rows, max_table_rows)
                        + 127
                    )
                    trows.append(int(lease.table_row))
                else:
                    # Row has zero sealed record groups (lives strictly inside
                    # stage_k/stage_v); table row 0 is valid and never indexed.
                    row_lim = sink_cap + 127
                    trows.append(0)
            else:
                if not lease.admitted or lease.table_row < 0:
                    raise ValueError(
                        "make_sdpa_pool_ref requires admitted leases with valid table_row"
                    )
                row_lim = min(lease.capacity_rows, max_table_rows)
                trows.append(int(lease.table_row))
            if ln < 0 or ln > row_lim:
                raise ValueError(
                    f"make_sdpa_pool_ref row {b_i} length {ln} out of bounds [0, {row_lim}]"
                )
        max_kv_len = max(lens, default=0)
        p_vals = trows + lens
        if extra_params:
            p_vals.extend(int(v) for v in extra_params)
        params = mx.array(p_vals, dtype=mx.int32)
        ref = self._kq.KVPoolRef(
            slabs,
            ext_pages,
            reg_offsets,
            self._table_i32,
            self.page_size,
            streams,
            params,
            0,
            b_size,
        )
        return ref, max_kv_len

    # ---- Prompt-cache wrapping hooks ----------------------------------------

    def wrap_prompt_cache(
        self, caches: list[Any], *, model: Any = None
    ) -> list[Any]:
        """Swap empty cache leaves for their paged counterparts:
        - ``dense`` pool: ``KVCache`` / ``QuantizedKVCache`` (plus recursive
          ``CacheList`` and ``HyV4KVCache`` / ``HyV4FlashKVCache`` /
          ``MSAKVCache`` / ``NemochonkAttnCache`` when ``allow_latent`` is True).
        - ``window`` pool: ``RotatingKVCache`` with ``keep == 0`` (recursing
          into ``CacheList`` when ``allow_latent`` is True).
        - ``kvarn`` pool: ``KVarNKVCache`` (or policy-selected ``KVCache``).
        - ``qsa`` pool: ``QSAKVCache``.

        Copies custom instance flags (such as inkling2's kv_quant_unsupported).
        Refuses MLA models up front unless ``allow_latent`` is True, and refuses
        window wrapping on models declaring ``reads_paged_kv = False``.
        """
        from gmlx.cache.kv_cache import (
            CacheList,
            KVCache,
            QuantizedKVCache,
            RotatingKVCache,
            kv_policy_flags,
        )
        from gmlx.cache.kvarn_cache import KVarNKVCache
        from gmlx.cache.paged_kv import (
            PagedKVCache,
            PagedWindowKVCache,
            _cache_leaf_kind,
            _get_cache_at_path,
            _set_cache_at_path,
            model_has_explicit_no_paged_kv,
            model_is_mla,
            model_supports_paged_view,
        )
        from gmlx.cache.paged_kvarn import PagedKVarNKVCache
        from gmlx.cache.paged_quant import PagedQuantizedKVCache

        allow_lat = bool(getattr(self, "allow_latent", False))
        if model is not None:
            if model_is_mla(model) and not allow_lat:
                return caches
            if not model_supports_paged_view(model, allow_latent=allow_lat):
                self.supports_paged_view = False

        def _collect_paths(
            items: Sequence[Any], predicate: Any, *, recurse: bool
        ) -> list[tuple[int, ...]]:
            paths: list[tuple[int, ...]] = []

            def _walk(prefix: tuple[int, ...], node: Any) -> None:
                if recurse and isinstance(node, CacheList):
                    for ci, child in enumerate(node.caches):
                        _walk((*prefix, ci), child)
                    return
                if predicate(node):
                    paths.append(prefix)

            for idx, item in enumerate(items):
                _walk((idx,), item)
            return paths

        out = list(caches)
        if self.pool_kind == "qsa":
            eligible_qsa = _collect_paths(
                out,
                lambda c: _cache_leaf_kind(c) == "qsa" and c.empty(),
                recurse=False,
            )
            if eligible_qsa:
                from gmlx.cache.paged_qsa import PagedQSAKVCache

                self.ensure_num_layers(len(eligible_qsa))
                lease = self.create_lease()
                wrapped_any_qsa = False
                try:
                    for paged_li, path in enumerate(eligible_qsa):
                        if self.is_layer_refused(paged_li):
                            continue
                        orig = _get_cache_at_path(out, path)
                        ratio_i = int(getattr(orig, "ratio", 0) or 0)
                        if ratio_i <= 0 or self.page_size % ratio_i != 0:
                            continue
                        existing_st = self.layer_streams(paged_li)
                        if existing_st is not None and (
                            len(existing_st) != 5
                            or int(existing_st[3].tokens_per_row) != ratio_i
                        ):
                            continue
                        _set_cache_at_path(
                            out,
                            path,
                            PagedQSAKVCache.create(
                                self,
                                lease,
                                paged_li,
                                ratio=ratio_i,
                                template=orig,
                            ),
                        )
                        wrapped_any_qsa = True
                except BaseException:
                    lease.release()
                    raise
                if not wrapped_any_qsa:
                    lease.release()
            if self.window_pool is not None:
                try:
                    out = self.window_pool.wrap_prompt_cache(out, model=model)
                except BaseException:
                    from gmlx.cache.kv_cache import release_prompt_cache

                    release_prompt_cache(out)
                    raise
            return out

        if self.pool_kind == "window":
            if model is not None and model_has_explicit_no_paged_kv(model):
                return out
            eligible_win = _collect_paths(
                out,
                lambda c: (
                    type(c) is RotatingKVCache
                    and c.empty()
                    and int(getattr(c, "keep", 0) or 0) == 0
                    and int(getattr(c, "max_size", 0) or 0) > 0
                ),
                recurse=allow_lat,
            )
            if not eligible_win:
                return out
            max_w = max(
                int(_get_cache_at_path(out, p).max_size) for p in eligible_win
            )
            self.ensure_num_layers(len(eligible_win))
            lease = self.create_lease(window_size=max_w)
            wrapped_any_w = False
            try:
                for paged_li, path in enumerate(eligible_win):
                    if self.is_layer_refused(paged_li):
                        continue
                    orig = _get_cache_at_path(out, path)
                    _set_cache_at_path(
                        out,
                        path,
                        PagedWindowKVCache.create(
                            self, lease, paged_li, int(orig.max_size), template=orig
                        ),
                    )
                    wrapped_any_w = True
            except BaseException:
                lease.release()
                raise
            if not wrapped_any_w:
                lease.release()
            return out

        if self.pool_kind == "kvarn":
            qcfg = self.kv_quant_config or {}
            k_bits = int(qcfg.get("k_bits", 6))
            v_bits = int(qcfg.get("v_bits", k_bits))
            tail_tokens = int(qcfg.get("tail_tokens", 1024))
            sink_cap = int(qcfg.get("sink_cap", 128))
            has_kvarn = any(type(c) is KVarNKVCache for c in out)
            eligible_kv: list[int] = []
            if has_kvarn:
                for idx, c in enumerate(out):
                    if type(c) is KVarNKVCache and c.empty():
                        eligible_kv.append(idx)
            else:
                flags = kv_policy_flags(out)
                for idx, c in enumerate(out):
                    if (
                        type(c) is KVCache
                        and c.empty()
                        and flags[idx]
                        and not getattr(c, "kv_quant_unsupported", False)
                    ):
                        eligible_kv.append(idx)
            if eligible_kv:
                self.ensure_num_layers(len(eligible_kv))
                lease = self.create_lease()
                wrapped_any_k = False
                try:
                    for paged_li, list_idx in enumerate(eligible_kv):
                        if self.is_layer_refused(paged_li):
                            object.__setattr__(out[list_idx], "_kvarn_refused", True)
                            continue
                        orig = out[list_idx]
                        kb = int(getattr(orig, "k_bits", k_bits))
                        vb = int(getattr(orig, "v_bits", v_bits))
                        tc = int(getattr(orig, "tail_cap", tail_tokens))
                        sc = int(getattr(orig, "sink_cap", sink_cap))
                        out[list_idx] = PagedKVarNKVCache.create(
                            self,
                            lease,
                            paged_li,
                            k_bits=kb,
                            v_bits=vb,
                            tail_tokens=tc,
                            sink_tokens=sc,
                            template=orig,
                        )
                        wrapped_any_k = True
                except BaseException:
                    lease.release()
                    raise
                if not wrapped_any_k:
                    lease.release()
            try:
                if self.qsa_pool is not None:
                    out = self.qsa_pool.wrap_prompt_cache(out, model=model)
                if self.window_pool is not None:
                    out = self.window_pool.wrap_prompt_cache(out, model=model)
            except BaseException:
                from gmlx.cache.kv_cache import release_prompt_cache

                release_prompt_cache(out)
                raise
            return out

        # If a peer kvarn_pool is attached or this dense_pool is sized only for
        # KVarN held-fp16 layers, run kvarn_pool first and only wrap remaining
        # held-fp16 layers when the stack actually has KVarN layers.
        kvarn_peer_ran = False
        if self.kvarn_pool is not None or getattr(
            self, "_kvarn_held_fp16_only", False
        ):
            if self.kvarn_pool is not None:
                out = self.kvarn_pool.wrap_prompt_cache(out, model=model)
                kvarn_peer_ran = True
            has_kvarn_layer = any(
                getattr(c, "is_paged_kvarn", False)
                or getattr(c, "kv_quant_scheme", None) == "kvarn"
                for c in out
            )
            if not has_kvarn_layer:
                try:
                    if self.qsa_pool is not None:
                        out = self.qsa_pool.wrap_prompt_cache(out, model=model)
                    if self.window_pool is not None:
                        out = self.window_pool.wrap_prompt_cache(out, model=model)
                except BaseException:
                    from gmlx.cache.kv_cache import release_prompt_cache

                    release_prompt_cache(out)
                    raise
                return out

        try:
            qcfg = self.kv_quant_config
            is_uniform_q = isinstance(qcfg, dict) and qcfg.get("scheme") == "uniform"
            if is_uniform_q:
                q_bits = int(qcfg["bits"])
                q_group = int(qcfg["group_size"])
                eligible_q: list[int] = []
                for idx, c in enumerate(out):
                    if (type(c) is KVCache or type(c) is QuantizedKVCache) and c.empty():
                        eligible_q.append(idx)
                if eligible_q:
                    has_pre_q = any(type(out[idx]) is QuantizedKVCache for idx in eligible_q)
                    flags = kv_policy_flags(out) if not has_pre_q else None
                    self.ensure_num_layers(len(eligible_q))
                    lease = self.create_lease()
                    wrapped_any = False
                    try:
                        for paged_li, list_idx in enumerate(eligible_q):
                            orig = out[list_idx]
                            want_q = (
                                type(orig) is QuantizedKVCache
                                if has_pre_q
                                else bool(
                                    flags is not None
                                    and flags[list_idx]
                                    and not getattr(orig, "kv_quant_unsupported", False)
                                )
                            )
                            if self.is_layer_refused(paged_li):
                                if want_q and type(orig) is KVCache:
                                    out[list_idx] = orig.to_quantized(
                                        group_size=q_group, bits=q_bits
                                    )
                                continue
                            if want_q:
                                orig_bits = int(getattr(orig, "bits", q_bits))
                                orig_group = int(getattr(orig, "group_size", q_group))
                                if type(orig) is QuantizedKVCache and (
                                    orig_bits != q_bits or orig_group != q_group
                                ):
                                    raise ValueError(
                                        f"layer {list_idx} QuantizedKVCache geometry "
                                        f"(bits={orig_bits}, group_size={orig_group}) "
                                        f"does not match pool config (bits={q_bits}, group_size={q_group})"
                                    )
                                out[list_idx] = PagedQuantizedKVCache.create(
                                    self,
                                    lease,
                                    paged_li,
                                    group_size=orig_group,
                                    bits=orig_bits,
                                    template=orig,
                                )
                            else:
                                out[list_idx] = PagedKVCache.create(
                                    self, lease, paged_li, template=orig
                                )
                            wrapped_any = True
                    except BaseException:
                        lease.release()
                        raise
                    if not wrapped_any:
                        lease.release()
                try:
                    if self.qsa_pool is not None:
                        out = self.qsa_pool.wrap_prompt_cache(out, model=model)
                    if self.window_pool is not None:
                        out = self.window_pool.wrap_prompt_cache(out, model=model)
                except BaseException:
                    from gmlx.cache.kv_cache import release_prompt_cache

                    release_prompt_cache(out)
                    raise
                return out

            # Plain fp16 dense pool (or allow_latent MLA/indexer dense pool).
            def _is_dense_eligible(c: Any) -> bool:
                kind = _cache_leaf_kind(c)
                if kind == "kv":
                    return (
                        c.empty()
                        and not (
                            self.kvarn_pool is not None
                            and getattr(c, "kv_quant_scheme", None) == "kvarn"
                        )
                        and not getattr(c, "_kvarn_refused", False)
                    )
                if allow_lat and kind in ("hy_v4", "hy_v4_flash", "msa", "nemochonk"):
                    return bool(c.empty())
                return False

            eligible_paths = _collect_paths(
                out, _is_dense_eligible, recurse=allow_lat
            )
            if eligible_paths:
                self.ensure_num_layers(len(eligible_paths))
                lease = self.create_lease()
                wrapped_any_d = False
                latent_mod: Any = None
                try:
                    for paged_li, path in enumerate(eligible_paths):
                        if self.is_layer_refused(paged_li):
                            continue
                        orig = _get_cache_at_path(out, path)
                        kind = _cache_leaf_kind(orig)
                        if kind == "kv":
                            wrapped_leaf: Any = PagedKVCache.create(
                                self, lease, paged_li, template=orig
                            )
                        else:
                            if latent_mod is None:
                                from gmlx.cache import paged_latent as latent_mod
                            if kind == "hy_v4":
                                wrapped_leaf = latent_mod.PagedHyV4KVCache.create(
                                    self, lease, paged_li, template=orig
                                )
                            elif kind == "hy_v4_flash":
                                wrapped_leaf = latent_mod.PagedHyV4FlashKVCache.create(
                                    self, lease, paged_li, template=orig
                                )
                            elif kind == "msa":
                                wrapped_leaf = latent_mod.PagedMSAKVCache.create(
                                    self, lease, paged_li, template=orig
                                )
                            elif kind == "nemochonk":
                                wrapped_leaf = latent_mod.PagedNemochonkAttnCache.create(
                                    self, lease, paged_li, template=orig
                                )
                            else:
                                continue
                        _set_cache_at_path(out, path, wrapped_leaf)
                        wrapped_any_d = True
                except BaseException:
                    lease.release()
                    raise
                if not wrapped_any_d:
                    lease.release()
            try:
                if self.qsa_pool is not None:
                    out = self.qsa_pool.wrap_prompt_cache(out, model=model)
                if self.window_pool is not None:
                    out = self.window_pool.wrap_prompt_cache(out, model=model)
            except BaseException:
                from gmlx.cache.kv_cache import release_prompt_cache

                release_prompt_cache(out)
                raise
            return out
        except BaseException:
            if kvarn_peer_ran:
                from gmlx.cache.kv_cache import release_prompt_cache

                release_prompt_cache(out)
            raise

    def wrap_batch_prompt_cache(
        self,
        caches: list[Any],
        left_padding: Sequence[int],
        *,
        model: Any = None,
    ) -> list[Any]:
        """Swap empty batch cache leaves for their paged batch counterparts:
        - ``dense`` pool: ``BatchKVCache`` / ``BatchQuantizedKVCache`` (plus
          recursive ``CacheList`` and 1-row/batched ``HyV4`` / ``HyV4Flash`` /
          ``MSA`` / ``Nemochonk`` leaves when ``allow_latent`` is True).
        - ``window`` pool: ``BatchRotatingKVCache`` (and 1-row ``RotatingKVCache``
          inside ``CacheList`` when ``allow_latent`` is True).
        - ``kvarn`` pool: ``BatchKVarNKVCache``.
        - ``qsa`` pool: ``BatchQSAKVCache`` (or 1-row ``QSAKVCache``).
        """
        from gmlx.cache.kv_cache import (
            BatchKVCache,
            BatchQuantizedKVCache,
            BatchRotatingKVCache,
            CacheList,
            RotatingKVCache,
        )
        from gmlx.cache.kvarn_cache import BatchKVarNKVCache
        from gmlx.cache.paged_kv import (
            PagedBatchKVCache,
            PagedBatchWindowKVCache,
            PagedKVCache,
            PagedWindowKVCache,
            _cache_leaf_kind,
            _get_cache_at_path,
            _set_cache_at_path,
            kq_has_paged_batch_ops,
            kq_has_paged_kvarn_ops,
            kq_has_paged_qsa_ops,
            model_has_explicit_no_paged_kv,
            model_is_mla,
            model_supports_paged_view,
        )
        from gmlx.cache.paged_kvarn import PagedBatchKVarNKVCache
        from gmlx.cache.paged_quant import (
            PagedBatchQuantizedKVCache,
            PagedQuantizedKVCache,
        )

        allow_lat = bool(getattr(self, "allow_latent", False))
        pads = [int(p) for p in left_padding]
        if not pads:
            return caches
        one_row_unpadded = len(pads) == 1 and pads[0] == 0

        if model is not None:
            if model_is_mla(model) and not allow_lat:
                return caches
            if not model_supports_paged_view(model, allow_latent=allow_lat):
                self.supports_paged_view = False
                if not (allow_lat and one_row_unpadded):
                    return caches
        if not self.supports_paged_view and not (allow_lat and one_row_unpadded):
            return caches
        if not kq_has_paged_batch_ops(self._kq) and not (
            allow_lat and one_row_unpadded
        ):
            return caches

        def _collect_paths(
            items: Sequence[Any], predicate: Any, *, recurse: bool
        ) -> list[tuple[int, ...]]:
            paths: list[tuple[int, ...]] = []

            def _walk(prefix: tuple[int, ...], node: Any) -> None:
                if recurse and isinstance(node, CacheList):
                    for ci, child in enumerate(node.caches):
                        _walk((*prefix, ci), child)
                    return
                if predicate(node):
                    paths.append(prefix)

            for idx, item in enumerate(items):
                _walk((idx,), item)
            return paths

        out = list(caches)
        if self.pool_kind == "qsa":
            if not kq_has_paged_qsa_ops(self._kq):
                return out

            def _is_batch_qsa_leaf(c: Any) -> bool:
                cls = type(c)
                mod = getattr(cls, "__module__", "") or ""
                if not mod.startswith("gmlx.models."):
                    return False
                if cls.__name__ == "BatchQSAKVCache":
                    rows_q = getattr(c, "rows", ())
                    if not (
                        bool(c.empty())
                        and len(rows_q) == len(pads)
                        and len(rows_q) > 0
                    ):
                        return False
                    if any(
                        getattr(r, "dense_lift", False) for r in rows_q
                    ):
                        return False
                    ratios = {int(getattr(r, "ratio", 0) or 0) for r in rows_q}
                    return len(ratios) == 1 and next(iter(ratios)) > 0
                if one_row_unpadded and cls.__name__ == "QSAKVCache":
                    return bool(c.empty())
                return False

            eligible_qsa = _collect_paths(out, _is_batch_qsa_leaf, recurse=False)
            if eligible_qsa:
                from gmlx.cache.paged_qsa import (
                    PagedBatchQSAKVCache,
                    PagedQSAKVCache,
                )

                self.ensure_num_layers(len(eligible_qsa))
                leases = [self.create_lease() for _ in pads]
                if len(pads) > 1:
                    for lease in leases:
                        lease.set_hit_route("batch")
                wrapped_any_q = False
                try:
                    for paged_li, path in enumerate(eligible_qsa):
                        if self.is_layer_refused(paged_li):
                            continue
                        orig = _get_cache_at_path(out, path)
                        ratio_i = (
                            int(orig.ratio)
                            if hasattr(orig, "ratio")
                            else int(orig.rows[0].ratio)
                        )
                        if ratio_i <= 0 or self.page_size % ratio_i != 0:
                            continue
                        existing_st = self.layer_streams(paged_li)
                        if existing_st is not None and (
                            len(existing_st) != 5
                            or int(existing_st[3].tokens_per_row) != ratio_i
                        ):
                            continue
                        if type(orig).__name__ == "QSAKVCache":
                            _set_cache_at_path(
                                out,
                                path,
                                PagedQSAKVCache.create(
                                    self,
                                    leases[0],
                                    paged_li,
                                    ratio=ratio_i,
                                    template=orig,
                                ),
                            )
                        else:
                            from gmlx.cache.paged_base import copy_template_flags

                            plp = getattr(orig, "_prefill_left_pad", None)
                            eff_pads = list(plp) if plp is not None else list(pads)
                            q_rows = [
                                copy_template_flags(
                                    PagedQSAKVCache.create(
                                        self,
                                        lease,
                                        paged_li,
                                        ratio=ratio_i,
                                        template=orig.rows[bi]
                                        if bi < len(orig.rows)
                                        else orig,
                                    ),
                                    orig,
                                )
                                for bi, lease in enumerate(leases)
                            ]
                            _set_cache_at_path(
                                out,
                                path,
                                PagedBatchQSAKVCache(
                                    self,
                                    paged_li,
                                    q_rows,
                                    prefill_left_pad=eff_pads,
                                    template=orig,
                                ),
                            )
                        wrapped_any_q = True
                except BaseException:
                    for lease in leases:
                        lease.release()
                    raise
                if not wrapped_any_q:
                    for lease in leases:
                        lease.release()
            if self.window_pool is not None:
                try:
                    out = self.window_pool.wrap_batch_prompt_cache(
                        out, pads, model=model
                    )
                except BaseException:
                    from gmlx.cache.kv_cache import release_prompt_cache

                    release_prompt_cache(out)
                    raise
            return out

        if self.pool_kind == "window":
            if model is not None and model_has_explicit_no_paged_kv(model):
                return out

            batch_ops_ok = self.supports_paged_view and kq_has_paged_batch_ops(
                self._kq
            )

            def _is_batch_win_leaf(c: Any) -> bool:
                if (
                    batch_ops_ok
                    and type(c) is BatchRotatingKVCache
                    and c.empty()
                    and int(getattr(c, "keep", 0) or 0) == 0
                    and int(getattr(c, "max_size", 0) or 0) > 0
                ):
                    return True
                if (
                    allow_lat
                    and one_row_unpadded
                    and type(c) is RotatingKVCache
                    and c.empty()
                    and int(getattr(c, "keep", 0) or 0) == 0
                    and int(getattr(c, "max_size", 0) or 0) > 0
                ):
                    return True
                return False

            eligible_win = _collect_paths(
                out, _is_batch_win_leaf, recurse=allow_lat
            )
            if not eligible_win:
                return out
            max_w = max(
                int(_get_cache_at_path(out, p).max_size) for p in eligible_win
            )
            self.ensure_num_layers(len(eligible_win))
            leases = [self.create_lease(window_size=max_w) for _ in pads]
            if len(pads) > 1:
                for lease in leases:
                    lease.set_hit_route("batch")
            wrapped_any = False
            try:
                for paged_li, path in enumerate(eligible_win):
                    orig = _get_cache_at_path(out, path)
                    if self.is_layer_refused(paged_li) or (
                        not allow_lat
                        and getattr(orig, "kv_quant_unsupported", False)
                    ):
                        continue
                    if type(orig) is RotatingKVCache:
                        _set_cache_at_path(
                            out,
                            path,
                            PagedWindowKVCache.create(
                                self,
                                leases[0],
                                paged_li,
                                int(orig.max_size),
                                template=orig,
                            ),
                        )
                    else:
                        rows = [
                            PagedWindowKVCache.create(
                                self,
                                lease,
                                paged_li,
                                int(orig.max_size),
                                template=orig,
                            )
                            for lease in leases
                        ]
                        _set_cache_at_path(
                            out,
                            path,
                            PagedBatchWindowKVCache(
                                self,
                                paged_li,
                                rows,
                                int(orig.max_size),
                                left_padding=pads,
                                template=orig,
                            ),
                        )
                    wrapped_any = True
            except BaseException:
                for lease in leases:
                    lease.release()
                raise
            if not wrapped_any:
                for lease in leases:
                    lease.release()
            return out

        if self.pool_kind == "kvarn":
            if not kq_has_paged_kvarn_ops(self._kq):
                return out
            eligible_kv: list[int] = []
            for idx, c in enumerate(out):
                if type(c) is BatchKVarNKVCache and c.empty():
                    eligible_kv.append(idx)
            if eligible_kv:
                self.ensure_num_layers(len(eligible_kv))
                leases = [self.create_lease() for _ in pads]
                if len(pads) > 1:
                    for lease in leases:
                        lease.set_hit_route("batch")
                wrapped_any = False
                try:
                    for paged_li, list_idx in enumerate(eligible_kv):
                        orig = out[list_idx]
                        if self.is_layer_refused(paged_li):
                            continue
                        out[list_idx] = PagedBatchKVarNKVCache(
                            self,
                            paged_li,
                            leases,
                            pads,
                            k_bits=int(orig.k_bits),
                            v_bits=int(orig.v_bits),
                            tail_tokens=int(orig.tail_cap),
                            sink_tokens=int(orig.sink_cap),
                            template=orig,
                        )
                        wrapped_any = True
                except BaseException:
                    for lease in leases:
                        lease.release()
                    raise
                if not wrapped_any:
                    for lease in leases:
                        lease.release()
            try:
                if self.qsa_pool is not None:
                    out = self.qsa_pool.wrap_batch_prompt_cache(
                        out, pads, model=model
                    )
                if self.window_pool is not None:
                    out = self.window_pool.wrap_batch_prompt_cache(
                        out, pads, model=model
                    )
            except BaseException:
                from gmlx.cache.kv_cache import release_prompt_cache

                release_prompt_cache(out)
                raise
            return out

        kvarn_peer_ran = False
        if self.kvarn_pool is not None or getattr(
            self, "_kvarn_held_fp16_only", False
        ):
            if self.kvarn_pool is not None:
                out = self.kvarn_pool.wrap_batch_prompt_cache(
                    out, pads, model=model
                )
                kvarn_peer_ran = True
            # If the stack was not converted to KVarN (e.g. a KVarN-declined
            # path), do not bind all N plain BatchKVCache layers onto a
            # held-fp16-only dense_pool.
            has_paged_kvarn = any(
                getattr(c, "is_paged_kvarn", False)
                or getattr(c, "kv_quant_scheme", None) == "kvarn"
                for c in out
            )
            if not has_paged_kvarn:
                try:
                    if self.qsa_pool is not None:
                        out = self.qsa_pool.wrap_batch_prompt_cache(
                            out, pads, model=model
                        )
                    if self.window_pool is not None:
                        out = self.window_pool.wrap_batch_prompt_cache(
                            out, pads, model=model
                        )
                except BaseException:
                    from gmlx.cache.kv_cache import release_prompt_cache

                    release_prompt_cache(out)
                    raise
                return out

        try:
            qcfg = self.kv_quant_config
            is_uniform_q = isinstance(qcfg, dict) and qcfg.get("scheme") == "uniform"
            if is_uniform_q:
                q_bits = int(qcfg["bits"])
                q_group = int(qcfg["group_size"])
                # Never bind 2-stream fp16 BatchKVCache onto a 6-stream quantized
                # dense_pool (e.g. B > 1 MTP swaps quantized layers to fp16).
                has_quant_batch = any(
                    type(c) is BatchQuantizedKVCache
                    and int(getattr(c, "bits", 0)) == q_bits
                    and int(getattr(c, "group_size", 0)) == q_group
                    for c in out
                )
                if has_quant_batch:
                    eligible_q: list[int] = []
                    for idx, c in enumerate(out):
                        if (
                            type(c) is BatchKVCache or type(c) is BatchQuantizedKVCache
                        ) and c.empty():
                            eligible_q.append(idx)
                    if eligible_q:
                        self.ensure_num_layers(len(eligible_q))
                        leases = [self.create_lease() for _ in pads]
                        if len(pads) > 1:
                            for lease in leases:
                                lease.set_hit_route("batch")
                        wrapped_any = False
                        try:
                            for paged_li, list_idx in enumerate(eligible_q):
                                orig = out[list_idx]
                                if self.is_layer_refused(paged_li) or getattr(
                                    orig, "kv_quant_unsupported", False
                                ):
                                    continue
                                if type(orig) is BatchQuantizedKVCache:
                                    orig_bits = int(getattr(orig, "bits", q_bits))
                                    orig_group = int(
                                        getattr(orig, "group_size", q_group)
                                    )
                                    if orig_bits != q_bits or orig_group != q_group:
                                        raise ValueError(
                                            f"layer {list_idx} BatchQuantizedKVCache geometry "
                                            f"(bits={orig_bits}, group_size={orig_group}) "
                                            f"does not match pool config (bits={q_bits}, group_size={q_group})"
                                        )
                                    rows_q = [
                                        PagedQuantizedKVCache.create(
                                            self,
                                            lease,
                                            paged_li,
                                            group_size=orig_group,
                                            bits=orig_bits,
                                            template=orig,
                                        )
                                        for lease in leases
                                    ]
                                    out[list_idx] = PagedBatchQuantizedKVCache(
                                        self,
                                        paged_li,
                                        rows_q,
                                        group_size=orig_group,
                                        bits=orig_bits,
                                        left_padding=pads,
                                        template=orig,
                                    )
                                else:
                                    rows_f = [
                                        PagedKVCache.create(
                                            self, lease, paged_li, template=orig
                                        )
                                        for lease in leases
                                    ]
                                    out[list_idx] = PagedBatchKVCache(
                                        self,
                                        paged_li,
                                        rows_f,
                                        left_padding=pads,
                                        template=orig,
                                    )
                                wrapped_any = True
                        except BaseException:
                            for lease in leases:
                                lease.release()
                            raise
                        if not wrapped_any:
                            for lease in leases:
                                lease.release()
                try:
                    if self.qsa_pool is not None:
                        out = self.qsa_pool.wrap_batch_prompt_cache(
                            out, pads, model=model
                        )
                    if self.window_pool is not None:
                        out = self.window_pool.wrap_batch_prompt_cache(
                            out, pads, model=model
                        )
                except BaseException:
                    from gmlx.cache.kv_cache import release_prompt_cache

                    release_prompt_cache(out)
                    raise
                return out

            # Enumerate all eligible BatchKVCache (and allow_latent 1-row/batched
            # custom latent/indexer leaves) so paged_li matches wrap_prompt_cache.
            batch_ops_ok_d = self.supports_paged_view and kq_has_paged_batch_ops(
                self._kq
            )

            def _is_batch_dense_leaf(c: Any) -> bool:
                if (
                    (batch_ops_ok_d or (allow_lat and one_row_unpadded))
                    and type(c) is BatchKVCache
                    and c.empty()
                ):
                    return True
                if not allow_lat:
                    return False
                if one_row_unpadded:
                    kind = _cache_leaf_kind(c)
                    if kind in ("kv", "hy_v4", "hy_v4_flash", "msa", "nemochonk"):
                        return bool(c.empty())
                cls = type(c)
                mod = getattr(cls, "__module__", "") or ""
                if mod.startswith("gmlx.models.") and cls.__name__ in (
                    "BatchMSAKVCache",
                    "BatchNemochonkAttnCache",
                    "BatchHyV4KVCache",
                ):
                    if cls.__name__ == "BatchNemochonkAttnCache" and not batch_ops_ok_d:
                        return False
                    rows = getattr(c, "rows", ())
                    if cls.__name__ == "BatchHyV4KVCache" and not all(
                        type(r).__name__ == "HyV4KVCache" for r in rows
                    ):
                        return False
                    return bool(c.empty()) and len(rows) == len(pads)
                return False

            eligible_paths = _collect_paths(
                out, _is_batch_dense_leaf, recurse=allow_lat
            )
            if eligible_paths:
                self.ensure_num_layers(len(eligible_paths))
                leases = [self.create_lease() for _ in pads]
                if len(pads) > 1:
                    for lease in leases:
                        lease.set_hit_route("batch")
                wrapped_any = False
                latent_mod_b: Any = None
                try:
                    for paged_li, path in enumerate(eligible_paths):
                        orig = _get_cache_at_path(out, path)
                        if self.is_layer_refused(paged_li) or (
                            not allow_lat
                            and getattr(orig, "kv_quant_unsupported", False)
                        ):
                            continue
                        if type(orig) is BatchKVCache:
                            rows = [
                                PagedKVCache.create(
                                    self, lease, paged_li, template=orig
                                )
                                for lease in leases
                            ]
                            _set_cache_at_path(
                                out,
                                path,
                                PagedBatchKVCache(
                                    self,
                                    paged_li,
                                    rows,
                                    left_padding=pads,
                                    template=orig,
                                ),
                            )
                            wrapped_any = True
                        elif allow_lat:
                            kind = _cache_leaf_kind(orig)
                            if kind == "kv":
                                _set_cache_at_path(
                                    out,
                                    path,
                                    PagedKVCache.create(
                                        self, leases[0], paged_li, template=orig
                                    ),
                                )
                                wrapped_any = True
                                continue
                            if latent_mod_b is None:
                                from gmlx.cache import paged_latent as latent_mod_b
                            if kind == "hy_v4":
                                _set_cache_at_path(
                                    out,
                                    path,
                                    latent_mod_b.PagedHyV4KVCache.create(
                                        self, leases[0], paged_li, template=orig
                                    ),
                                )
                                wrapped_any = True
                            elif kind == "hy_v4_flash":
                                _set_cache_at_path(
                                    out,
                                    path,
                                    latent_mod_b.PagedHyV4FlashKVCache.create(
                                        self, leases[0], paged_li, template=orig
                                    ),
                                )
                                wrapped_any = True
                            elif kind == "msa":
                                _set_cache_at_path(
                                    out,
                                    path,
                                    latent_mod_b.PagedMSAKVCache.create(
                                        self, leases[0], paged_li, template=orig
                                    ),
                                )
                                wrapped_any = True
                            elif kind == "nemochonk":
                                _set_cache_at_path(
                                    out,
                                    path,
                                    latent_mod_b.PagedNemochonkAttnCache.create(
                                        self, leases[0], paged_li, template=orig
                                    ),
                                )
                                wrapped_any = True
                            elif type(orig).__name__ == "BatchMSAKVCache":
                                from gmlx.cache.paged_base import copy_template_flags
                                from gmlx.models.minimax_m3 import BatchMSAKVCache

                                _set_cache_at_path(
                                    out,
                                    path,
                                    copy_template_flags(
                                        BatchMSAKVCache(
                                            [
                                                copy_template_flags(
                                                    latent_mod_b.PagedMSAKVCache.create(
                                                        self,
                                                        lease,
                                                        paged_li,
                                                        template=orig.rows[bi]
                                                        if bi < len(orig.rows)
                                                        else orig,
                                                    ),
                                                    orig,
                                                )
                                                for bi, lease in enumerate(leases)
                                            ]
                                        ),
                                        orig,
                                    ),
                                )
                                wrapped_any = True
                            elif type(orig).__name__ == "BatchNemochonkAttnCache":
                                from gmlx.cache.paged_base import copy_template_flags

                                _set_cache_at_path(
                                    out,
                                    path,
                                    latent_mod_b.PagedBatchNemochonkAttnCache(
                                        self,
                                        paged_li,
                                        [
                                            copy_template_flags(
                                                latent_mod_b.PagedNemochonkAttnCache.create(
                                                    self,
                                                    lease,
                                                    paged_li,
                                                    template=orig.rows[bi]
                                                    if bi < len(orig.rows)
                                                    else orig,
                                                ),
                                                orig,
                                            )
                                            for bi, lease in enumerate(leases)
                                        ],
                                        template=orig,
                                    ),
                                )
                                wrapped_any = True
                            elif type(orig).__name__ == "BatchHyV4KVCache":
                                from gmlx.cache.paged_base import copy_template_flags
                                from gmlx.models.hy_v4.model import (
                                    BatchHyV4KVCache,
                                )

                                _set_cache_at_path(
                                    out,
                                    path,
                                    copy_template_flags(
                                        BatchHyV4KVCache(
                                            [
                                                copy_template_flags(
                                                    latent_mod_b.PagedHyV4KVCache.create(
                                                        self,
                                                        lease,
                                                        paged_li,
                                                        template=orig.rows[bi]
                                                        if bi < len(orig.rows)
                                                        else orig,
                                                    ),
                                                    orig,
                                                )
                                                for bi, lease in enumerate(leases)
                                            ]
                                        ),
                                        orig,
                                    ),
                                )
                                wrapped_any = True
                except BaseException:
                    for lease in leases:
                        lease.release()
                    raise
                if not wrapped_any:
                    for lease in leases:
                        lease.release()
            try:
                if self.qsa_pool is not None:
                    out = self.qsa_pool.wrap_batch_prompt_cache(
                        out, pads, model=model
                    )
                if self.window_pool is not None:
                    out = self.window_pool.wrap_batch_prompt_cache(
                        out, pads, model=model
                    )
            except BaseException:
                from gmlx.cache.kv_cache import release_prompt_cache

                release_prompt_cache(out)
                raise
            return out
        except BaseException:
            if kvarn_peer_ran:
                from gmlx.cache.kv_cache import release_prompt_cache

                release_prompt_cache(out)
            raise
