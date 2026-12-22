"""Serve-side MLX buffer-cache policy.

The MLX buffer cache retains freed GPU buffers (wired) for reuse. Unbounded,
a deep-context request on a near-RAM-size model accumulates multi-GB prefill
transients in the cache and walks the box toward free-page exhaustion; the
fix is a bounded cache limit, large enough to recycle the biggest legitimate
transient, small enough to leave the slack to KV.

``resolve_cache_limit`` decides the limit once at server start:

  explicit env ``GMLX_CACHE_LIMIT_GB`` > config ``server.cache_limit_gb`` >
  auto policy > unlimited.

Explicit values: GiB float; ``0`` disables the cache entirely (MLX semantics);
``off``/``none``/``unlimited`` (or any negative number) force unlimited and
suppress the auto policy.

Auto policy: always bounded. When the largest configured model's weight
bytes its load can wire (``model_weight_bytes``) exceed ``_AUTO_PRESSURE``
of the recommended working set, cap the cache at a quarter of the
remaining slack, clamped to [4, 12] GiB. Otherwise cap it at
``_AUTO_SLACK_SHARE`` of the working set, same clamp. In a process under
the wired cap (``capacity.cap_applies``), the cap
(``capacity.wired_cap_bytes``) sets the MLX memory limit too, so the
cache also yields there.
MLX's own default is the memory limit (1.5x the working set), so an
uncapped cache can hold tens of GB of wired freed buffers; the kernel
counts those against its free pages while the process reads them as
free, and that gap walked a 128 GB box into a free-page panic
(2026-08-24: 27-48 GB of cache on an 8B model).
"""

from __future__ import annotations

import logging
import os
import time

from gmlx.cluster.memory import split_admission

from .batch_rows import batch_rows

_log = logging.getLogger(__name__)

GIB = 1 << 30
_AUTO_PRESSURE = 0.6      # pressure formula when weights > 60% of WS
_AUTO_SLACK_FRACTION = 0.25
_AUTO_SLACK_SHARE = 0.05  # otherwise: 5% of the working set
_AUTO_FLOOR = 4 * GIB
_AUTO_CEIL = 12 * GIB
_UNLIMITED_WORDS = ("off", "none", "unlimited")


def model_weight_bytes(path: str, stream: str | None = None,
                       env=None, held_room: bool = True) -> int:
    """On-disk bytes of a GGUF (all shards) its load under the stream
    placement ``stream`` (None, ``"experts"`` or ``"cpu"``) and the model's
    table env ``env`` (``config.table_env``; None reads os.environ) can
    wire, never under the one the last load latched: the file,
    less, in a process under the wired cap (``capacity.cap_applies``),
    the streamable tables a served load maps outside MLX's tracker
    (``table_stream.untracked_tables_supported`` and
    ``tables_stream_for_sure``), which MLX never wires, or holds by its
    arch's rule until a reclaim maps them so
    (``capacity.gathered_hold_bytes``, not with ``held_room`` False),
    and, in any process, the tables the load skips and reads from the file
    instead of mapping (``capacity.pread_table_bytes``: tables no array can
    hold unless kept as their bytes, plus read-ahead tables deferred to
    pread). Held by the arch's rule, those kept in memory as their bytes are
    room a reclaim drops (``capacity.reclaimable_table_bytes``), except in a
    process with no reclaim (``held_room`` False: ``run``, ``chat``). A
    table the load writes into a buffer of its own
    (``table_stream.copied_table_bytes``) counts. 0 when unresolvable
    (hf: refs not yet pulled, missing files) - auto policy then treats
    the model as weightless rather than guessing."""
    if not path or str(path).startswith("hf:"):
        return 0
    try:
        from gmlx.load.preflight import find_split_shards

        total = sum(os.path.getsize(p) for p in find_split_shards(str(path)))
    except Exception:
        return 0
    from gmlx.stream.table_stream import (copied_table_bytes,
                                          tables_stream_for_sure,
                                          untracked_tables_supported)

    from .capacity import cap_applies, gathered_hold_bytes

    forced = stream in ("cpu", "experts")
    try:
        # A per-layer table held by its arch's rule maps outside MLX's
        # tracker when a reclaim drops it, as main maps it. Outside the
        # cap a drop leaves it tracked, so it counts, as on main.
        if (cap_applies() and untracked_tables_supported()
                and (tables_stream_for_sure(str(path), env, forced=forced,
                                            latched=False)
                     or (held_room
                         and gathered_hold_bytes(str(path), env=env)))):
            from .capacity import streamed_table_bytes

            total -= (streamed_table_bytes(str(path))
                      - copied_table_bytes(str(path), env))
        else:
            from .capacity import pread_table_bytes, reclaimable_table_bytes

            # Tables the load skips and reads from the file are never
            # mapped. Those held in memory as their file bytes by the arch's
            # rule are reclaimable room in a serve process, not weight.
            total -= (pread_table_bytes(str(path), latched=forced, env=env)
                      + (reclaimable_table_bytes(str(path), latched=forced,
                                                 env=env, gathered=False)
                         if held_room else 0))
    except Exception:
        _log.debug("untracked table bytes unread; the whole file counts",
                   exc_info=True)
    return max(0, total)


def auto_cache_limit_bytes(ws_bytes: float, weight_bytes: float) -> int | None:
    """The auto policy value; None only when the working set is unknown."""
    if ws_bytes <= 0:
        return None
    if weight_bytes > _AUTO_PRESSURE * ws_bytes:
        raw = _AUTO_SLACK_FRACTION * (ws_bytes - weight_bytes)
    else:
        raw = _AUTO_SLACK_SHARE * ws_bytes
    return int(min(max(raw, _AUTO_FLOOR), _AUTO_CEIL))


def _parse_explicit(raw: str) -> tuple[bool, int | None]:
    """(handled, bytes|None). None with handled=True means force-unlimited."""
    raw = raw.strip().lower()
    if not raw:
        return False, None
    if raw in _UNLIMITED_WORDS:
        return True, None
    try:
        gb = float(raw)
    except ValueError:
        return False, None
    if gb < 0:
        return True, None
    return True, int(gb * GIB)


def _placed_weight_bytes(entry) -> int:
    """``model_weight_bytes`` of a path, or of a ``(path, stream)``,
    ``(path, stream, env)`` or ``(path, stream, env, held_room)``
    tuple."""
    if not isinstance(entry, tuple):
        return model_weight_bytes(entry)
    return model_weight_bytes(*entry)


def resolve_cache_limit(cfg_gb, model_paths, ws_bytes) -> tuple[int | None, str]:
    """(cache limit bytes | None, human-readable source). None => leave the
    MLX default (unlimited) in place. ``model_paths`` are paths, or
    ``(path, stream)`` pairs for a load under a stream placement, or
    ``(path, stream, env)`` with the model's table env."""
    handled, val = _parse_explicit(os.environ.get("GMLX_CACHE_LIMIT_GB", ""))
    if handled:
        return val, "env"
    if cfg_gb is not None:
        if float(cfg_gb) < 0:
            return None, "config"
        return int(float(cfg_gb) * GIB), "config"
    weights = max((_placed_weight_bytes(p) for p in model_paths), default=0)
    auto = auto_cache_limit_bytes(ws_bytes, weights)
    if auto is not None:
        return auto, (f"auto: weights {weights / GIB:.1f} GiB of "
                      f"{ws_bytes / GIB:.1f} GiB working set")
    return None, "unlimited (working set unknown)"


# ---- Admission headroom projection ----------------------------------------
#
# Byte arithmetic for the admission gate (admit_gate): how much would
# admitting the candidate rows commit, against the measured free headroom.
# The KV term is measured, never derived: per cache kind, bytes per row
# token from a walk of the live decode batch's allocations, folded into an
# exponentially weighted mean on the generator. It self-corrects as
# kv_bits, pooling, or quantized storage change underneath.
#
# The projection is the padded form: every row is priced at the batch's
# maximum row length rounded up to the allocation block, or to the point
# of the capacity grid for caches that grow on it, because batched caches
# allocate rows to a shared padded length and under-projection is the
# direction that fails to prevent an abort. Rotating-window kinds are
# capped at their window so deep prompts do not price linear growth a ring
# will never hold.

_KV_EWM_ALPHA = 0.3
_STEP_BLOCK = 256
_MODEL_NOW_TOL = 1.5


def _round_block(n: float) -> int:
    return -(-int(n) // _STEP_BLOCK) * _STEP_BLOCK


def _reserve_env() -> float | None:
    env = os.environ.get("GMLX_ADMIT_RESERVE_GB", "")
    if env:
        try:
            return max(0.0, float(env)) * 1e9
        except ValueError:
            pass
    return None


def admit_reserve_bytes(ws_bytes: float, gen=None, *,
                        tight: bool | None = None) -> float:
    """Headroom held back beyond the projection.

    Explicit ``GMLX_ADMIT_RESERVE_GB`` always wins. At the default macOS
    wired limit, or when a raised limit leaves at least 32 GB of RAM
    outside, nothing is held back at load or split-offer time (``gen`` is
    None), and while running only the measured next-step room is kept. When
    a raised limit leaves less than 32 GB outside (``tight``), the legacy
    values stand: geometry-derived ``max(1e9, max_cache + shed_term)``
    once walked, or ``max(2e9, 0.05 * ws_bytes)`` before the first walk.
    Decimal GB (1e9) throughout; GiB consumers convert at the edge."""
    from .capacity import tight_raised_limit

    env = _reserve_env()
    if env is not None:
        return env
    if tight is None:
        tight = tight_raised_limit(ws_bytes)
    max_cache = getattr(gen, "_kq_admit_max_cache_bytes", 0.0) if gen \
        else 0.0
    step_bytes = float(getattr(gen, "_kq_step_growth_bytes", 0.0) or 0.0) \
        if gen else 0.0
    if max_cache > 0:
        live = getattr(gen, "_kq_admit_live_bytes", 0.0)
        rows = max(1, batch_rows(gen))
        n_caches = max(1, getattr(gen, "_kq_admit_n_caches", 1))
        shed_term = live / (rows * n_caches)
        if tight:
            return max(1e9, max_cache + shed_term)
        return max(max_cache + shed_term, step_bytes)
    if not tight:
        return step_bytes if gen is not None else 0.0
    return max(2e9, 0.05 * ws_bytes)


def _priced_rate(kind: dict) -> float:
    """Bytes per row token a kind is priced at: per capacity token for a
    cache on the capacity grid, which is priced at the grid point, and per
    content token otherwise, the padded form."""
    if kind.get("grid"):
        return kind["rate"] * kind.get("fill", 1.0)
    return kind["rate"]


def _span(kind: dict, tokens: int) -> int:
    """Tokens of capacity a kind holds at ``tokens`` of context."""
    from .mem_preflight import FixedRows, StepTokens

    window = kind.get("window")
    if isinstance(window, FixedRows):
        return int(window) if tokens > 0 else 0
    if isinstance(window, StepTokens):
        step = int(window)
        return -(-max(int(tokens), 1) // step) * step if tokens > 0 else 0
    if kind.get("grid"):
        from gmlx.cache.kv_append import grid_capacity

        cap = grid_capacity(max(int(tokens), 1), _STEP_BLOCK)
    else:
        cap = _round_block(tokens)
    return cap if window is None else min(cap, _round_block(window))


def join_reserve_bytes(gen, ws_bytes: float, joiners: int, prompt: int,
                       depth: int, width: int, scale: float = 1.0) -> float:
    """Bytes a join holds beyond the steady KV of the joined batch, which
    the projection prices on its own. At the join: the joiners' own caches
    at their prompt, which go only when the join returns, beside one live
    layer's old buffers. Later: one layer at the joined width and the
    final depth, whose old and new buffers a regrow or a finish holds
    together. The larger of the two, as the moments do not coincide.
    ``scale`` is the projection's rescale of the rates. Before a measured
    walk, and under GMLX_ADMIT_RESERVE_GB, as admit_reserve_bytes."""
    env = _reserve_env()
    if env is not None:
        return env
    layer_now = float(getattr(gen, "_kq_admit_max_cache_bytes", 0.0) or 0.0)
    rates = getattr(gen, "_kq_admit_kv_rates", None)
    if layer_now <= 0 or not rates:
        return admit_reserve_bytes(ws_bytes, gen)
    row = sum(_priced_rate(k) * _span(k, prompt) for k in rates.values())
    row += getattr(gen, "_kq_admit_spec_row_const", 0.0)
    held_join = joiners * row * scale + layer_now
    rate, window, fill, grid = getattr(gen, "_kq_admit_layer",
                                       (0.0, None, 1.0, False))
    one = {"rate": rate, "window": window, "fill": fill, "grid": grid}
    per_row = max(_priced_rate(one) * _span(one, depth),
                  getattr(gen, "_kq_admit_layer_state", 0.0))
    held_later = width * per_row * scale
    return max(1e9, held_join, held_later)


def priced_admit_reserve_bytes(costs, depth: int, rows: int) -> float:
    """``admit_reserve_bytes`` priced from the header before any walk: the
    same one-cache transient plus whole-shed term, for a batch of
    ``rows`` rows at ``depth`` tokens over the per-layer KV ``costs``
    (``mem_preflight.kv_layer_costs``). GMLX_ADMIT_RESERVE_GB overrides.
    Decimal GB (1e9)."""
    env = os.environ.get("GMLX_ADMIT_RESERVE_GB", "")
    if env:
        try:
            return max(0.0, float(env)) * 1e9
        except ValueError:
            pass
    from .mem_preflight import span_tokens

    per_row = [bpt * span_tokens(w, depth) for w, bpt in costs or ()]
    if not per_row:
        return 1e9
    rows = max(1, int(rows))
    shed_term = sum(per_row) / len(per_row)
    return max(1e9, rows * max(per_row) + shed_term)


class cache_release_gate:
    """Pre-armed cache gate for a mutation seam that frees big arrays:
    pin the cache limit at its current fill immediately before the
    mutation, so every byte the mutation frees releases straight to the
    OS instead of growing the pool; synchronize the seam's stream on
    exit (a bare synchronize covers only the default stream), then
    restore the previous limit. Used after the fact the same call can
    no-op or evict the wrong end, so arm it before, never after."""

    def __init__(self, stream=None):
        self._stream = stream
        self._old = None

    def __enter__(self):
        import mlx.core as mx

        self._old = mx.set_cache_limit(int(mx.get_cache_memory()))
        return self

    def __exit__(self, *exc):
        import mlx.core as mx

        try:
            if self._stream is not None:
                mx.synchronize(self._stream)
            else:
                mx.synchronize()
        finally:
            if self._old is not None:
                mx.set_cache_limit(self._old)
        return False


def _cache_arrays(c):
    """The arrays a cache holds, each once: the in-place append keeps a
    second handle on a cache's buffers (``_kv_own``)."""
    from .memtrace import _arrays

    seen = set()
    for v in vars(c).values():
        for a in _arrays(v):
            if id(a) not in seen:
                seen.add(id(a))
                yield a


def _held_buffers(prompt_cache, buffer_id) -> dict:
    """The memory a batch's caches hold, by ``mlx_kquant.buffer_id``: the
    most bytes one cache array counts of each. An array not yet evaluated
    has no id and adds nothing."""
    from .memtrace import _leaf_caches

    held: dict = {}
    for c in _leaf_caches(prompt_cache):
        for a in _cache_arrays(c):
            bid = buffer_id(a)
            if bid is not None:
                held[bid] = max(held.get(bid, 0), a.nbytes)
    return held


def spec_state_bytes(gen):
    """Speculative-batch resident bytes the cache walk cannot see:
    the parked batch attrs (hidden, shared KV snapshot, prompt tokens,
    first tokens) and the drafter's own head KV. Returns
    ``(depth_scaled, row_const)``: bytes that grow with context depth
    (the shared KV snapshot and the drafter cache) and bytes that are
    per-row constants. Both zero when the batch is not speculative.
    The snapshot bytes the cache walk already counts are left out
    (``_spec_state``)."""
    return _spec_state(gen)[:2]


def _spec_state(gen):
    """``spec_state_bytes`` and the shared KV snapshot bytes it leaves
    out, as ``(depth_scaled, row_const, shared_held)``.

    The shared KV snapshot views the KV cache of the last layer of each
    attention type until that cache moves to new memory, and the cache
    walk already counts that memory. A snapshot array whose memory a
    cache array holds, at no fewer bytes, goes to ``shared_held``; one
    that mlx-kquant cannot place (a release without ``buffer_id``, or an
    array not yet evaluated) counts in full."""
    from .memtrace import _arrays, _leaf_caches

    batch = gen._generation_batch
    depth_scaled = 0.0
    row_const = 0.0
    shared_held = 0.0
    shared = list(_arrays(getattr(batch, "shared_kv_states", None), 3))
    if shared:
        import mlx_kquant as kq

        buffer_id = getattr(kq, "buffer_id", None)
        held: dict = {}
        if buffer_id is not None:
            held = _held_buffers(getattr(batch, "prompt_cache", None),
                                 buffer_id)
        for a in shared:
            if (held and buffer_id is not None
                    and held.get(buffer_id(a), 0) >= a.nbytes):
                shared_held += a.nbytes
            else:
                depth_scaled += a.nbytes
    for name in ("hidden", "prompt_tokens", "first_tokens"):
        row_const += sum(a.nbytes for a in _arrays(
            getattr(batch, name, None), 3))
    draft = getattr(gen, "draft_model", None)
    dcache = getattr(draft, "_cache", None)
    if dcache:
        for c in _leaf_caches(dcache):
            nbytes = sum(a.nbytes for a in _cache_arrays(c))
            win = getattr(c, "max_size", None)
            windowed = isinstance(win, int) and win > 0
            if not windowed and _cache_depth(c) > 0:
                depth_scaled += nbytes
            else:
                row_const += nbytes
    return depth_scaled, row_const, shared_held


def _cache_depth(c) -> int:
    """Token depth of a cache for the rate model: its integer ``offset``,
    else ``_offset`` for rotating batch caches (whose ``_idx`` is a ring
    write cursor that wraps to 1 on rotation), else the batch classes'
    integer ``_idx`` watermark (their ``offset`` is a per-row vector, and
    reading it would sync), else 0, which marks constant-size state."""
    off = getattr(c, "offset", None)
    if isinstance(off, int):
        return off
    boff = getattr(c, "_offset", None)
    if isinstance(boff, int):
        return boff
    idx = getattr(c, "_idx", None)
    return idx if isinstance(idx, int) else 0


def _fold_window(kind: dict, c) -> None:
    window = getattr(c, "max_size", None)
    if isinstance(window, int) and window > 0:
        kind["window"] = (window if kind["window"] is None
                          else min(kind["window"], window))


def _held_rows(batch) -> tuple:
    """The rows the batch's cache holds, from its metadata: the leading
    dims of the arrays of the first cache that holds any, or the row count
    of a cache that holds one cache per row (``holds_row_caches``). A
    speculative batch's uids move at a finish or an injection, and its
    cache rows at the end of the round after."""
    from .memtrace import _arrays

    for entry in getattr(batch, "prompt_cache", None) or ():
        for c in getattr(entry, "caches", None) or (entry,):
            if getattr(c, "holds_row_caches", False):
                return (len(c.rows),)
            dims = tuple(int(a.shape[0])
                         for v in (getattr(c, "__dict__", None) or {}).values()
                         for a in _arrays(v) if a.ndim)
            if dims:
                return dims
    return ()


def _walk_key(gen) -> tuple:
    """The rows a walk measures: the active row count, the batch's uids,
    so a leave and a join in the same step change it too, and the rows
    its cache holds, which a speculative batch sheds and merges a round
    after its uids move."""
    batch = getattr(gen, "_generation_batch", None)
    return (batch_rows(gen), tuple(getattr(batch, "uids", None) or ()),
            _held_rows(batch))


def update_kv_rates(gen, fold: bool = True) -> None:
    """Fold a fresh per-kind KV bytes-per-row-token measurement of the live
    decode batch into the generator's running estimate (``_kq_admit_``
    attrs, the same convention the gate's defer state uses). Speculative
    state is folded in the same pass: depth-scaled spec bytes (shared KV
    snapshot, drafter head KV) become a synthetic per-kind rate so the
    projection prices their growth, and per-row constants land in
    ``_kq_admit_spec_row_const``. The rate prices the shared KV snapshot
    in full, since a join or a leave copies it out of the cache it views,
    while the live bytes leave out the part the cache walk already counts
    (``_kq_admit_spec_shared``). Offset-less caches (recurrent and conv
    state) are constant-size: they join the per-row constant, never the
    rate map. A cache that owns its accounting (``admit_bytes``, the kvarn
    classes) supplies its record rate, depth and per-row bytes directly,
    because its arrays' time axis is not its token count. With no row
    decoding, the live bytes and depth go to 0: the batch they measured
    has finished. ``_kq_admit_walk_key`` records the rows the call saw,
    so the governor walks again after a join or a leave
    (``walk_changed_batch``). With ``fold`` False the walk refreshes the
    live figures and leaves the rate estimate as it was."""
    batch = gen._generation_batch
    rows = batch_rows(gen)
    pc = getattr(batch, "prompt_cache", None)
    gen._kq_admit_walk_key = _walk_key(gen)
    if rows <= 0:
        gen._kq_admit_live_bytes = 0.0
        gen._kq_admit_live_depth = 0
        gen._kq_admit_spec_shared = 0.0
        return
    if not pc:
        return
    from .memtrace import _leaf_caches

    fresh: dict = {}
    live_bytes = 0.0
    live_depth = 0
    state_row_bytes = 0.0
    max_cache_bytes = 0.0
    n_caches = 0
    # The largest single layer, per row token, and the largest constant
    # state per row: the layer a regrow or a finish holds twice.
    layer = (0.0, None, 1.0, False)
    layer_state = 0.0
    for c in _leaf_caches(pc):
        if getattr(c, "cluster_remote", False):
            # Remote layers hold their KV on the follower (local nbytes == 0),
            # but their token depth still sets the batch padding depth when
            # local layers are state-only (ArraysCache).
            rsize = getattr(c, "size", None)
            if callable(rsize):
                try:
                    rd = int(rsize())
                except Exception:
                    rd = 0
                if rd > 0:
                    live_depth = max(live_depth, rd)
            continue
        acct = getattr(c, "admit_bytes", None)
        if callable(acct):
            per_token, depth, row_bytes = acct()
            nbytes = per_token * depth + row_bytes
            if not nbytes:
                continue
            live_bytes += nbytes
            max_cache_bytes = max(max_cache_bytes, float(nbytes))
            n_caches += 1
            state_row_bytes += row_bytes
            layer_state = max(layer_state, row_bytes / rows)
            if depth > 0 and per_token > 0:
                live_depth = max(live_depth, depth)
                kind = fresh.setdefault(type(c).__name__,
                                        {"rate": 0.0, "window": None})
                kind["rate"] += per_token / rows
                _fold_window(kind, c)
                if per_token / rows > layer[0]:
                    layer = (per_token / rows, kind["window"], 1.0, False)
            continue
        nbytes = 0
        alen = 0
        for a in _cache_arrays(c):
            nbytes += a.nbytes
            if a.ndim >= 3:
                alen = max(alen, int(a.shape[-2]))
        if not nbytes:
            continue
        live_bytes += nbytes
        max_cache_bytes = max(max_cache_bytes, float(nbytes))
        n_caches += 1
        off = _cache_depth(c)
        if off <= 0:
            # No token offset means constant-size state, not KV: charge
            # per row, never per token. A bytes/state_dim rate would
            # scale constant state with depth.
            state_row_bytes += nbytes
            layer_state = max(layer_state, nbytes / rows)
            continue
        live_depth = max(live_depth, off)
        tokens = min(off, alen) if alen else off
        kind = fresh.setdefault(type(c).__name__,
                                {"rate": 0.0, "window": None})
        kind["rate"] += nbytes / tokens / rows
        _fold_window(kind, c)
        # Content tokens over capacity tokens, so a cache on the grid is
        # priced per token of capacity at the grid point.
        fill = tokens / alen if alen else 1.0
        kind["fill"] = min(kind.get("fill", 1.0), fill)
        kind["grid"] = bool(getattr(c, "_kv_grid", False))
        if nbytes / tokens / rows > layer[0]:
            layer = (nbytes / tokens / rows, kind["window"], fill,
                     kind["grid"])
    if not fresh and not state_row_bytes:
        if live_depth > 0:
            gen._kq_admit_live_depth = live_depth
        return
    spec_depth_bytes, spec_row_const, spec_shared = _spec_state(gen)
    if (spec_depth_bytes or spec_shared) and live_depth > 0:
        fresh["_spec_state"] = {
            "rate": (spec_depth_bytes + spec_shared) / live_depth / rows,
            "window": None}
    live_bytes += spec_depth_bytes + spec_row_const
    gen._kq_admit_spec_shared = spec_shared
    if fold:
        if fresh:
            prev = getattr(gen, "_kq_admit_kv_rates", None) or {}
            merged = {}
            for name, k in fresh.items():
                old = prev.get(name)
                rate = (k["rate"] if old is None else
                        (1 - _KV_EWM_ALPHA) * old["rate"]
                        + _KV_EWM_ALPHA * k["rate"])
                merged[name] = {"rate": rate, "window": k["window"]}
                for key in ("fill", "grid"):
                    if key in k:
                        merged[name][key] = k[key]
            gen._kq_admit_kv_rates = merged
            gen._kq_admit_state_only = False
            model = getattr(gen, "model", None)
            if model is not None:
                try:
                    model._kq_admit_kv_rates = dict(merged)
                except Exception:  # noqa: S110 - model may reject dynamic attrs
                    pass
        elif state_row_bytes > 0:
            gen._kq_admit_kv_rates = {}
            gen._kq_admit_state_only = True
            model = getattr(gen, "model", None)
            if model is not None:
                try:
                    model._kq_admit_kv_rates = {}
                except Exception:  # noqa: S110 - model may reject dynamic attrs
                    pass
    gen._kq_admit_live_bytes = live_bytes
    gen._kq_admit_live_depth = live_depth
    row_const = spec_row_const + state_row_bytes
    gen._kq_admit_spec_row_const = row_const / rows if row_const else 0.0
    gen._kq_admit_max_cache_bytes = max_cache_bytes
    gen._kq_admit_n_caches = n_caches
    gen._kq_admit_layer = layer
    gen._kq_admit_layer_state = layer_state


def live_cache_bytes(gen) -> float:
    """Live cache bytes held by this generator's active decode batch, read
    from array metadata and ``admit_bytes`` only (no sync, no rate fold)."""
    batch = getattr(gen, "_generation_batch", None)
    pc = getattr(batch, "prompt_cache", None) if batch is not None else None
    if not pc:
        return float(getattr(gen, "_kq_admit_live_bytes", 0.0) or 0.0)
    from .memtrace import _leaf_caches

    total = 0.0
    for c in _leaf_caches(pc):
        if getattr(c, "cluster_remote", False):
            continue
        acct = getattr(c, "admit_bytes", None)
        if callable(acct):
            per_token, depth, row_bytes = acct()
            total += float(per_token * depth + row_bytes)
            continue
        for a in _cache_arrays(c):
            total += float(a.nbytes)
    return total


def walk_changed_batch(gen) -> None:
    """Walk the batch for its live figures when its rows are not the ones
    the last walk saw: a join or a leave since then, in the batch or in
    its cache, a join at an idle server among them. The gate walks only
    while a request waits, and the governor's shed and reserve read these
    figures between its walks. The rate estimate still folds only at the
    gate's walks, so the projection prices as it did. Reads array
    metadata and integer depths, never a value."""
    if _walk_key(gen) != getattr(gen, "_kq_admit_walk_key", (0, (), ())):
        update_kv_rates(gen, fold=False)


def project_admission(gen, candidates):
    """Projected bytes committing ``candidates`` on top of the live batch,
    against measured headroom.

    Returns ``(projected, headroom, parts)`` for this Mac, with parts a
    human-readable breakdown, as a :class:`Projection` whose ``peer``
    holds the follower of a split model with the least room left; or None
    when there is no basis to project (no boot table and no measured
    batch, probe failure): the gate must admit then. A
    fresh model prices from the boot table's rates until the first batch
    is measured.
    ``candidates`` are pending-queue tuples (uid, prompt, max_tokens, ...).
    """
    from gmlx.cluster.memory import bound as cluster_bound
    from gmlx.device import metal_value
    from gmlx.gen.prefill_decay import (cluster_split_of, score_transient_bytes,
                                        split_headroom_bytes)

    update_kv_rates(gen)
    rates = getattr(gen, "_kq_admit_kv_rates", None)
    state_only = bool(getattr(gen, "_kq_admit_state_only", False))
    if not rates and not state_only:
        from .capacity import boot_kv_rates

        rates = boot_kv_rates(getattr(gen, "model", None))
    if not rates and not state_only:
        return None
    rates = rates or {}
    head = split_headroom_bytes()
    if head is None:
        return None
    cand_tokens = []
    prompts = []
    for s in candidates:
        try:
            prompt_toks = len(s[1])
        except TypeError:
            prompt_toks = 0
        max_toks = s[2] if isinstance(s[2], int) else 0
        prompts.append(prompt_toks)
        cand_tokens.append(prompt_toks + max_toks)
    if not cand_tokens:
        return None
    rows = batch_rows(gen)
    # With no row decoding there is no live KV to subtract and no batch
    # depth to price at, whatever the last walk left.
    live_bytes = getattr(gen, "_kq_admit_live_bytes", 0.0) if rows else 0.0
    live_depth = getattr(gen, "_kq_admit_live_depth", 0) if rows else 0
    # The rates price the whole shared KV snapshot, and the join copies the
    # part that now views the cache into memory of its own.
    shared = getattr(gen, "_kq_admit_spec_shared", 0.0) if rows else 0.0
    width = rows + len(cand_tokens)
    tokens = max([live_depth] + cand_tokens)
    kv_total = 0.0
    for k in rates.values():
        kv_total += _priced_rate(k) * width * _span(k, tokens)
    kv_total += getattr(gen, "_kq_admit_spec_row_const", 0.0) * width
    # Self-consistency: the rate model evaluated at the live batch must
    # reproduce the measured bytes. A model that overstates the present
    # overstates the future by the same factor; rescale and say so.
    from .mem_preflight import FixedRows, StepTokens

    model_now = getattr(gen, "_kq_admit_spec_row_const", 0.0) * rows
    for k in rates.values():
        w = k["window"]
        if isinstance(w, FixedRows):
            capped = int(w) if live_depth > 0 or rows > 0 else 0
        elif isinstance(w, StepTokens):
            step = int(w)
            capped = -(-live_depth // step) * step if live_depth > 0 else 0
        else:
            capped = live_depth if w is None else min(live_depth, _round_block(w))
        model_now += k["rate"] * rows * capped
    scale = 1.0
    measured = live_bytes + shared
    if measured > 0 and model_now > 0 and not (
            measured / _MODEL_NOW_TOL <= model_now
            <= _MODEL_NOW_TOL * measured):
        scale = measured / model_now
        kv_total *= scale
        _log.warning(
            "[admit] projection rescaled x%.3f: model %.1f GB vs measured"
            " %.1f GB", scale, model_now / 1e9, measured / 1e9)
    kv_new = max(0.0, kv_total - live_bytes)
    with cluster_bound(cluster_split_of(getattr(gen, "model", None))):
        transient = score_transient_bytes(
            gen.model, getattr(gen._generation_batch, "prompt_cache", None),
            max(cand_tokens), prefill_rows=len(cand_tokens),
            base_step=getattr(gen, "prefill_step_size", None))
    try:
        ws = float(metal_value("max_recommended_working_set_size"))
    except Exception:
        ws = 0.0
    reserve = join_reserve_bytes(gen, ws, len(cand_tokens), max(prompts),
                                 tokens, width, scale)
    projected = kv_new + transient + reserve
    parts = (f"kv {kv_new / 1e9:.1f} + transient {transient / 1e9:.1f}"
             f" + reserve {reserve / 1e9:.1f}")
    # Stash for the governor's per-tick demand model: while a join is
    # pending (or its prompt batch is in flight) the declared next-tick
    # peak includes this projection, without re-walking anything. The
    # candidates' uids tie it to that join.
    gen._kq_admit_last_projection = (time.perf_counter(), projected,
                                     tuple(c[0] for c in candidates))
    head, peer = split_admission(getattr(gen, "model", None), kv_new,
                                 transient, head, width=width, tokens=tokens,
                                 live_rows=rows, live_depth=live_depth)
    out = Projection((projected, head, parts))
    if peer is not None:
        theirs, room, node, kv = peer
        peer_t = max(0.0, theirs - kv)
        out.peer = (theirs, room, f"kv {kv / 1e9:.1f} + transient"
                    f" {peer_t / 1e9:.1f} on {node}")
    return out


class Projection(tuple):
    """``(projected, headroom, parts)`` of a join on this Mac. ``peer`` is
    the same triple for the follower of a split model with the least room
    left, or None: a follower holds no reserve of this Mac's, so its parts
    are its share of the new KV and the transient."""

    peer = None


def admission_slack_bytes(gen, n_candidates: int) -> float:
    """What an eviction for a join takes beyond the join's shortfall: one
    more block of KV for every row of the joined batch, at the rates the
    projection prices with. The rows decoding grow by less than that
    before the join lands."""
    from .mem_preflight import FixedRows

    rates = getattr(gen, "_kq_admit_kv_rates", None)
    state_only = bool(getattr(gen, "_kq_admit_state_only", False))
    if not rates and not state_only:
        from .capacity import boot_kv_rates

        rates = boot_kv_rates(getattr(gen, "model", None))
    width = batch_rows(gen) + n_candidates
    per_token = sum(
        k["rate"] for k in (rates or {}).values()
        if not isinstance(k.get("window"), FixedRows)
    )
    return per_token * width * _STEP_BLOCK


def apply_cache_limit(cfg) -> None:
    """Resolve and apply the server's cache limit; called once at startup.
    Working-set source: capacity (the one accounting, U4)."""
    import mlx.core as mx

    from gmlx.config import table_env

    from .capacity import working_set_bytes

    ws = working_set_bytes() or 0.0
    # Each under its own tables key, not the shell's.
    paths = [(str(mc.path), getattr(mc, "stream", None), table_env(mc))
             for mc in getattr(cfg, "models", {}).values()]
    limit, source = resolve_cache_limit(
        getattr(cfg, "cache_limit_gb", None), paths, ws)
    if limit is None:
        if source != "unlimited":
            print(f"[serve] MLX cache limit: unlimited ({source})")
        return
    mx.set_cache_limit(limit)
    from gmlx.gen.prefill_decay import note_cache_limit

    note_cache_limit(limit)
    print(f"[serve] MLX cache limit: {limit / GIB:.1f} GiB ({source})")


def apply_local_cache_limit(model_paths, verbose: bool = False,
                            stream: str | None = None) -> None:
    """The serve policy for the in-process verbs (run, chat), set before
    the load under the stream placement ``stream``: GMLX_CACHE_LIMIT_GB,
    else the auto policy. A later owner (expert streaming's allocator)
    replaces it."""
    import mlx.core as mx

    from .capacity import working_set_bytes

    ws = working_set_bytes() or 0.0
    # No worker steps the model here, so nothing reclaims a held table.
    paths = [(str(p), stream, None, False) for p in model_paths if p]
    limit, source = resolve_cache_limit(None, paths, ws)
    if limit is None:
        return
    mx.set_cache_limit(limit)
    from gmlx.gen.prefill_decay import note_cache_limit

    note_cache_limit(limit)
    if verbose:
        print(f"[cache] MLX cache limit: {limit / GIB:.1f} GiB ({source})")
