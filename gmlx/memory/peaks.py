"""Measured prefill chunk peak table, fast path, and concurrent-work tracking.

Tracks measured prefill chunk peaks and concurrent GPU work:
- When plenty of room is available, prefill runs directly at decayed_step with
  no peak reset and no extra synchronization.
- When room is short, chunk peaks are measured per
  (model, attn_path, depth_bucket, chunk_size) without calling
  mx.synchronize().
- Concurrent MLX work (image/video/audio/embed/rerank sub-services, peer
  segments, other generators, cold loads, APC disk loads, LoRA loads,
  residency keepalive beats) enters ``gpu_work_scope`` so process-wide MLX
  peak readings are never poisoned across owners.
"""

from __future__ import annotations

import collections
import contextlib
import threading
import weakref
from dataclasses import dataclass
from typing import Any

GIB = 1 << 30

# Plenty-of-room floor: avoid percentage-of-GPU-limit thresholds that penalize
# large Macs or split layouts.
FAST_PATH_MIN_BYTES = 2 * GIB

# Maximum cached (attn_path, depth_bucket, chunk_size) entries per loaded model.
_MAX_ENTRIES_PER_MODEL = 64

# <=2x depth buckets indexed by end depth (depth + chunk_size), starting at 1k
# so [0..1k) covers fixed activation overhead without depth-linear scaling.
_DEPTH_EDGES = (
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
    262144,
    524288,
    1048576,
    2097152,
)


def depth_bucket(end_depth: int) -> int:
    """Return the bucket index for ``end_depth`` (<=2x width from 1k upward).

    Bucket 0 is [0, 1024), bucket 1 is [1024, 2048), ..., last bucket is [2M, inf).
    """
    d = max(0, int(end_depth))
    for i, edge in enumerate(_DEPTH_EDGES):
        if d < edge:
            return i
    return len(_DEPTH_EDGES)


def attn_path_key(
    fused: bool,
    rows: int = 0,
    kv_quant_key: tuple[str, int, int] = ("fp16", 16, 16),
) -> tuple[bool, int, tuple[str, int, int]]:
    """Build the attention-path key for peak lookup.

    ``rows`` is 0 for plain single-row caches or the exact batch row count
    (matching ``fused_mask_bytes(rows) = rows + 1``). ``kv_quant_key`` is
    ``(scheme, key_bits, value_bits)`` so distinct KV quant schemes never
    collide.
    """
    return (bool(fused), max(0, int(rows)), tuple(kv_quant_key))  # type: ignore[return-value]


@dataclass(slots=True)
class _PeakEntry:
    peak_bytes: float
    measured_end_depth: int


@dataclass(slots=True)
class ChunkToken:
    """Opaque measurement state handed from ``begin_chunk`` to ``end_chunk``."""

    owner: Any
    model: Any
    attn_path: tuple[bool, int, tuple[str, int, int]]
    start_depth: int
    end_depth: int
    fast_path: bool
    dirty_at_start: bool
    concurrent_hit: bool
    start_untracked: float
    before_cache: float | None
    before_active: float | None
    outer_peak: float | None


_LOCK = threading.RLock()

# owner_id -> active nesting count inside gpu_work_scope
_ACTIVE_WORK: dict[int, int] = {}
# Active measured ChunkTokens; any other owner entering/exiting gpu_work_scope
# flips token.concurrent_hit = True without keeping unbounded per-owner state.
_ACTIVE_CHUNKS: list[ChunkToken] = []

# id(model) -> (weakref.ref(model), OrderedDict[(attn_path, depth_bucket, chunk_size), _PeakEntry])
# Keying by id() with a weakref finalizer handles unhashable mlx.nn.Module
# instances without keeping strong references or leaking on id() reuse.
_MODEL_PEAKS: dict[int, tuple[weakref.ref, collections.OrderedDict]] = {}
# Bounded fallback only for non-weakrefable test stand-in objects (e.g.
# SimpleNamespace); real mlx.nn.Module instances are weakrefable and never
# enter this dict.
_NON_WEAKREF_PEAKS: dict[int, tuple[Any, collections.OrderedDict]] = {}

_STATS = {
    "measured_total": 0,
    "discarded_concurrent_total": 0,
    "discarded_short_total": 0,
    "fast_path_total": 0,
}


def _owner_key(owner: Any) -> int:
    return id(owner)


def _other_active_locked(owner_id: int) -> bool:
    for oid, count in _ACTIVE_WORK.items():
        if oid != owner_id and count > 0:
            return True
    return False


def _mark_other_chunks_locked(owner_id: int) -> None:
    """Mark every in-flight measured chunk belonging to another owner dirty."""
    for tok in _ACTIVE_CHUNKS:
        if _owner_key(tok.owner) != owner_id:
            tok.concurrent_hit = True


@contextlib.contextmanager
def gpu_work_scope(owner: Any, kind: str = "work"):
    """Mark an active MLX allocation/compute span owned by ``owner``.

    Any chunk measurement owned by a different ``owner`` that overlaps this
    scope skips ``mx.reset_peak_memory()`` and discards its process-wide peak
    reading rather than charging this work to that chunk.
    """
    del kind
    oid = _owner_key(owner)
    with _LOCK:
        _ACTIVE_WORK[oid] = _ACTIVE_WORK.get(oid, 0) + 1
        _mark_other_chunks_locked(oid)
    try:
        yield
    finally:
        with _LOCK:
            cur = _ACTIVE_WORK.get(oid, 1) - 1
            if cur <= 0:
                _ACTIVE_WORK.pop(oid, None)
            else:
                _ACTIVE_WORK[oid] = cur
            _mark_other_chunks_locked(oid)


def other_work_active(owner: Any) -> bool:
    """Whether any owner other than ``owner`` currently holds a gpu_work_scope."""
    with _LOCK:
        return _other_active_locked(_owner_key(owner))


def _table_for_locked(model: Any, *, create: bool) -> collections.OrderedDict | None:
    if model is None:
        return None
    mid = id(model)
    hit = _MODEL_PEAKS.get(mid)
    if hit is not None:
        ref, tbl = hit
        if ref() is model:
            return tbl
        _MODEL_PEAKS.pop(mid, None)
    fb = _NON_WEAKREF_PEAKS.get(mid)
    if fb is not None:
        if fb[0] is model:
            return fb[1]
        _NON_WEAKREF_PEAKS.pop(mid, None)
    if not create:
        return None

    # Use a plain weakref with no GC callback so garbage collection never
    # acquires _LOCK or mutates _MODEL_PEAKS during iteration; dead entries
    # are pruned on lookup, creation, and stats().
    if len(_MODEL_PEAKS) > 32:
        dead = [k for k, (r, _t) in _MODEL_PEAKS.items() if r() is None]
        for k in dead:
            _MODEL_PEAKS.pop(k, None)
    try:
        ref = weakref.ref(model)
    except TypeError:
        fb = _NON_WEAKREF_PEAKS.get(mid)
        if fb is not None and fb[0] is model:
            return fb[1]
        tbl = collections.OrderedDict()
        _NON_WEAKREF_PEAKS[mid] = (model, tbl)
        if len(_NON_WEAKREF_PEAKS) > 8:
            _NON_WEAKREF_PEAKS.pop(next(iter(_NON_WEAKREF_PEAKS)), None)
        return tbl
    tbl = collections.OrderedDict()
    _MODEL_PEAKS[mid] = (ref, tbl)
    return tbl


def forget_model(model: Any) -> None:
    """Drop all recorded chunk peaks for ``model`` and any wrapped language_model."""
    if model is None:
        return
    seen: list[Any] = []
    cur = model
    for _ in range(4):
        if cur is None or any(cur is s for s in seen):
            break
        seen.append(cur)
        nxt = getattr(cur, "language_model", None)
        if nxt is None:
            nxt = getattr(cur, "_model", None)
        cur = nxt
    with _LOCK:
        for obj in seen:
            _MODEL_PEAKS.pop(id(obj), None)
            _NON_WEAKREF_PEAKS.pop(id(obj), None)


def lookup_peak(
    model: Any,
    attn_path: tuple[bool, int, tuple[str, int, int]],
    end_depth: int,
    chunk_size: int,
) -> float | None:
    """Look up the measured peak for ``(model, attn_path, bucket, chunk_size)``.

    Never applies a shallower bucket to a deeper bucket. Inside buckets from
    [1k..2k) upward, when attention is unfused and ``end_depth`` exceeds the
    depth where the peak was measured, scales conservatively by
    ``cur_end_depth / measured_end_depth`` (at most 2x within a bucket).
    """
    bucket = depth_bucket(end_depth)
    size = max(1, int(chunk_size))
    fused = bool(attn_path[0])
    with _LOCK:
        tbl = _table_for_locked(model, create=False)
        if tbl is None:
            return None
        key = (attn_path, bucket, size)
        entry = tbl.get(key)
        if entry is None:
            return None
        tbl.move_to_end(key)
        peak = entry.peak_bytes
        measured_d = entry.measured_end_depth
    if not fused and bucket >= 1 and measured_d > 0 and end_depth > measured_d:
        scale = min(2.0, float(end_depth) / float(measured_d))
        peak *= scale
    return float(peak)


def record_peak(
    model: Any,
    attn_path: tuple[bool, int, tuple[str, int, int]],
    end_depth: int,
    chunk_size: int,
    peak_bytes: float,
) -> None:
    """Store a clean measured peak, overwriting any prior entry for that key."""
    if model is None or peak_bytes <= 0:
        return
    bucket = depth_bucket(end_depth)
    size = max(1, int(chunk_size))
    with _LOCK:
        tbl = _table_for_locked(model, create=True)
        if tbl is None:
            return
        key = (attn_path, bucket, size)
        tbl[key] = _PeakEntry(
            peak_bytes=float(peak_bytes),
            measured_end_depth=max(1, int(end_depth)),
        )
        tbl.move_to_end(key)
        while len(tbl) > _MAX_ENTRIES_PER_MODEL:
            tbl.popitem(last=False)
        _STATS["measured_total"] += 1


def is_fast_path(
    room_bytes: float | None,
    est_chunk_transient: float,
    last_known_peak: float | None = None,
    *,
    reclaim_active: bool = False,
) -> bool:
    """Whether room is ample enough to skip chunk-peak measurement.

    Uses a chunk-relative threshold with a 2 GiB floor (never a percentage of
    the macOS GPU limit), so large Macs and split models stay on the fast path.
    """
    if reclaim_active or room_bytes is None:
        return False
    threshold = max(
        2.0 * max(0.0, float(est_chunk_transient)),
        2.0 * max(0.0, float(last_known_peak or 0.0)),
        float(FAST_PATH_MIN_BYTES),
    )
    return float(room_bytes) >= threshold


def note_fast_path() -> None:
    with _LOCK:
        _STATS["fast_path_total"] += 1


def max_measured_peak_up_to(
    model: Any,
    attn_path: tuple[bool, int, tuple[str, int, int]],
    depth: int,
    max_step: int,
    min_step: int = 256,
) -> float | None:
    """Largest measured peak across tiers ``min_step..max_step`` at ``depth``."""
    best: float | None = None
    for t in tiers_for(min_step, max_step):
        p = lookup_peak(model, attn_path, depth + t, t)
        if p is not None and (best is None or p > best):
            best = p
    return best


def begin_chunk(
    owner: Any,
    model: Any,
    attn_path: tuple[bool, int, tuple[str, int, int]],
    end_depth: int,
    *,
    start_depth: int | None = None,
    before_cache: float | None = None,
    fast_path: bool = False,
) -> ChunkToken:
    """Start tracking a prefill chunk.

    Skips ``mx.reset_peak_memory()`` on the plenty-of-room fast path or when
    another owner holds an active ``gpu_work_scope`` (preventing races on MLX's
    process-wide peak counter).
    """
    from . import ceiling as _ceiling

    oid = _owner_key(owner)
    start_untracked = float(_ceiling.untracked_weight_bytes())
    sd = -1 if start_depth is None else max(0, int(start_depth))

    if fast_path:
        note_fast_path()
        return ChunkToken(
            owner=owner,
            model=model,
            attn_path=attn_path,
            start_depth=sd,
            end_depth=int(end_depth),
            fast_path=True,
            dirty_at_start=False,
            concurrent_hit=False,
            start_untracked=start_untracked,
            before_cache=before_cache,
            before_active=None,
            outer_peak=None,
        )

    tok = ChunkToken(
        owner=owner,
        model=model,
        attn_path=attn_path,
        start_depth=sd,
        end_depth=int(end_depth),
        fast_path=False,
        dirty_at_start=False,
        concurrent_hit=False,
        start_untracked=start_untracked,
        before_cache=before_cache,
        before_active=None,
        outer_peak=None,
    )
    with _LOCK:
        dirty = _other_active_locked(oid)
        tok.dirty_at_start = dirty
        tok.concurrent_hit = dirty
        _ACTIVE_CHUNKS.append(tok)

    if not dirty:
        try:
            import mlx.core as mx

            tok.before_active = float(mx.get_active_memory())
            tok.outer_peak = float(mx.get_peak_memory())
            mx.reset_peak_memory()
        except Exception:
            tok.before_active = None
            tok.outer_peak = None

    return tok


def end_chunk(
    token: ChunkToken,
    cols: int,
    step_ran: int,
    *,
    after_cache: float | None = None,
    min_step: int = 256,
    on_peak_reset=None,
) -> float | None:
    """Finish tracking a chunk and record its peak if clean.

    Returns the recorded peak in bytes, or None if fast-path, discarded due to
    concurrent work or untracked-weight change, or filtered as a short tail.
    """
    if token.fast_path:
        return None

    oid = _owner_key(token.owner)
    try:
        after_peak = None
        if token.outer_peak is not None:
            try:
                import mlx.core as mx

                after_peak = float(mx.get_peak_memory())
            except Exception:
                after_peak = None
            if on_peak_reset is not None:
                try:
                    on_peak_reset(max(token.outer_peak, after_peak or 0.0))
                except Exception:  # noqa: S110 - advisory peak relay
                    pass

        if cols <= 0:
            return None

        size = max(1, int(step_ran if step_ran > 0 else cols))
        if cols < min(64, max(1, int(min_step))) or cols * 2 <= size:
            with _LOCK:
                _STATS["discarded_short_total"] += 1
            return None

        from . import ceiling as _ceiling

        with _LOCK:
            concurrent = (
                token.dirty_at_start
                or token.concurrent_hit
                or _other_active_locked(oid)
            )
        untracked_changed = (
            abs(float(_ceiling.untracked_weight_bytes()) - token.start_untracked) > 1.0
        )
        if concurrent or untracked_changed:
            with _LOCK:
                _STATS["discarded_concurrent_total"] += 1
            return None

        kv_delta = 0.0
        if token.before_cache is not None and after_cache is not None:
            kv_delta = max(0.0, float(after_cache) - float(token.before_cache))
        peak_delta = 0.0
        if token.before_active is not None and after_peak is not None:
            peak_delta = max(0.0, after_peak - token.before_active)
        used = max(kv_delta, peak_delta)
        if used <= 0:
            return None

        eff_end = (token.start_depth + size) if token.start_depth >= 0 else token.end_depth
        record_peak(token.model, token.attn_path, eff_end, size, used)
        return used
    finally:
        with _LOCK:
            for i in range(len(_ACTIVE_CHUNKS) - 1, -1, -1):
                if _ACTIVE_CHUNKS[i] is token:
                    _ACTIVE_CHUNKS.pop(i)
                    break


def tiers_for(min_step: int, max_step: int) -> list[int]:
    """Ascending power-of-two chunk tiers from ``min_step`` up to ``max_step``."""
    lo = max(1, int(min_step))
    hi = max(1, int(max_step))
    if hi <= lo:
        return [hi]
    out: list[int] = []
    t = lo
    while t < hi:
        out.append(t)
        t *= 2
    out.append(hi)
    return out


def choose_chunk_size(
    model: Any,
    attn_path: tuple[bool, int, tuple[str, int, int]],
    depth: int,
    max_step: int,
    min_step: int,
    room_bytes: float,
    est_fn,
    *,
    last_succeeded_step: int | None = None,
    reclaim_active: bool = False,
) -> tuple[int, float, bool, bool]:
    """Pick the chunk size for the next prefill step from live room.

    Returns ``(chosen_step, need_bytes, is_measured, need_reclaim)``.
    - Recomputes from live ``room_bytes`` every chunk (never latches a halved
      cap until prompt end).
    - Uses measured peaks when available in the current depth bucket (never
      applying a shallower bucket to a deeper one), doubling one tier at a time
      across unmeasured tiers.
    - When concurrent work prevents clean measurements, falls back to
      ``est_fn(tier)`` to pick the largest tier whose estimate fits
      ``room_bytes``, allowing doubling up one tier above ``last_succeeded_step``
      only when no reclaim ran, so prompts never stay stuck at ``min_step`` nor
      grow while under reclaim pressure.
    """
    tiers = tiers_for(min_step, max_step)
    if room_bytes <= 0:
        lo = tiers[0]
        p = lookup_peak(model, attn_path, depth + lo, lo)
        if p is not None:
            return lo, p, True, True
        return lo, float(est_fn(lo)), False, True

    measured: dict[int, float] = {}
    for t in tiers:
        p = lookup_peak(model, attn_path, depth + t, t)
        if p is not None:
            measured[t] = p

    if not measured:
        # Unmeasured bucket (initial chunk when room is short, or readings
        # discarded under concurrency): pick largest tier whose estimate fits.
        for t in reversed(tiers):
            est = float(est_fn(t))
            if est <= room_bytes:
                return t, est, False, False
        # Even min_step's estimate exceeds room: if a previous chunk already
        # succeeded cleanly without reclaim and room is still positive, step up
        # one tier; otherwise probe at min_step without failing on the estimate.
        if not reclaim_active and last_succeeded_step is not None and last_succeeded_step > 0:
            for t in tiers:
                if t > last_succeeded_step:
                    return t, float(est_fn(t)), False, False
        lo = tiers[0]
        return lo, float(est_fn(lo)), False, False

    best_fit: int | None = None
    best_need = 0.0
    for t in tiers:
        if t in measured:
            if measured[t] <= room_bytes:
                best_fit = t
                best_need = measured[t]
            else:
                if best_fit is not None:
                    return best_fit, best_need, True, False
                smaller = [s for s in tiers if s < t and s not in measured]
                if smaller:
                    pick = smaller[-1]
                    return pick, float(est_fn(pick)), False, False
                return tiers[0], measured[tiers[0]], True, True
        elif best_fit is not None:
            # Grow one doubling above the largest fitting measured tier.
            return t, float(est_fn(t)), False, False

    if best_fit is not None:
        return best_fit, best_need, True, False
    lo = tiers[0]
    return lo, float(est_fn(lo)), False, False


def stats() -> dict[str, int]:
    """Return peak measurement counters and bucket count for /v1/metrics."""
    with _LOCK:
        dead = [mid for mid, (ref, _tbl) in _MODEL_PEAKS.items() if ref() is None]
        for mid in dead:
            _MODEL_PEAKS.pop(mid, None)
        buckets = sum(len(tbl) for _ref, tbl in _MODEL_PEAKS.values()) + sum(
            len(tbl) for _m, tbl in _NON_WEAKREF_PEAKS.values()
        )
        return {
            "measured_total": int(_STATS["measured_total"]),
            "discarded_concurrent_total": int(_STATS["discarded_concurrent_total"]),
            "discarded_short_total": int(_STATS["discarded_short_total"]),
            "fast_path_total": int(_STATS["fast_path_total"]),
            "buckets_count": int(buckets),
        }


def reset_for_tests() -> None:
    """Clear all peak tables, active work scopes, and counters (tests only)."""
    with _LOCK:
        _ACTIVE_WORK.clear()
        _ACTIVE_CHUNKS.clear()
        _MODEL_PEAKS.clear()
        _NON_WEAKREF_PEAKS.clear()
        for k in _STATS:
            _STATS[k] = 0
