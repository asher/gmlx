# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""KV cache append without a whole-cache copy, and the capacity grid.

A slice write puts the new rows in place only when MLX can donate the
cache buffer. Under pipelined decode the pending step still holds it, so
the write copies the whole cache once per token. ``kq.kv_append`` writes
the rows into the buffer itself. That is safe when nothing else reads or
writes those rows, which each cache tracks in two fields:

- ``_kv_own``: the cache's id and the keys and values arrays that the last
  append, regrow or allocation left.
- ``_kv_hw``: the row the next append must start at.

On linear caches, every handout covers only rows below its offset at the
time (a ``state`` view, a prefix store entry, the MTP drafter's shared
views). The one exception is ``prefix_cache_reserve``, which returns the
full grown buffers to callers that only evaluate them. So rows from
``_kv_hw`` up were never seen. A path that swaps the arrays (restore,
filter, extend, extract) or moves the offset (trim, rollback) fails the
check, and its next append takes a slice write instead. A cache built
with ``__new__`` lacks both fields and takes the slice write too.

On rotating caches, whole-layer records replay writes the ring slot in
place through ``kq.kv_append`` when ``ring_owned(cache, cache.keys)`` is
true (exclusively owned and sealed to the preceding attention output).
``RotatingKVCache.state`` does not call ``release_ring``, so any snapshot,
restore, or view-sharing path that keeps a reference to a ring's buffer
must call ``release_ring(cache)`` first so a later in-place ring write
cannot overwrite stored rows.

The gated MTP round restores both fields with the rest of the cache after
dropping a verify graph that appended in place. Its rows are rewritten
safely because the gate clears the verify handle before the restore, so
nothing evaluates the dropped graph.
"""

import os
import weakref
from bisect import bisect_left
from functools import lru_cache

import mlx.core as mx

from gmlx import mlx_guards

# Ring-buffer exclusive ownership table for RotatingKVCache /
# BatchRotatingKVCache / BufferedRotatingKVCache:
# cache -> (keys_array, values_array, sealed_bool). Kept outside
# cache.__dict__ (like HostRow) so cache attributes match stock mlx-vlm.
_RING_OWN: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def mark_ring_own(cache, keys=None, *, values=None, sealed: bool = False) -> None:
    """Record exclusive ring-buffer ownership for ``cache``."""
    k_arr = cache.keys if keys is None else keys
    v_arr = cache.values if values is None else values
    if k_arr is None or v_arr is None:
        _RING_OWN.pop(cache, None)
    else:
        _RING_OWN[cache] = (k_arr, v_arr, bool(sealed))


def seal_ring_own(cache, dep: mx.array) -> None:
    """Bind an unsealed rotating-cache update to its attention output so a
    subsequent in-place kv_append cannot run before ``dep`` reads the ring."""
    if cache is None or not isinstance(dep, mx.array):
        return
    own = _RING_OWN.get(cache)
    if (
        own is not None
        and own[0] is cache.keys
        and own[1] is cache.values
        and not own[2]
    ):
        cache.keys = mx.depends(cache.keys, dep)
        cache.values = mx.depends(cache.values, dep)
        _RING_OWN[cache] = (cache.keys, cache.values, True)


def ring_owned(cache, keys, values=None) -> bool:
    """True iff ``cache`` exclusively owns ``keys`` (and ``values``) with a
    sealed DAG edge."""
    own = _RING_OWN.get(cache)
    if own is None or own[0] is not keys or not own[2]:
        return False
    return True if values is None else own[1] is values


def release_ring(cache) -> None:
    """Drop exclusive ring-buffer ownership for ``cache``."""
    if cache is not None:
        _RING_OWN.pop(cache, None)
        if getattr(cache, "_dense_fallback", False):
            dense = getattr(cache, "_dense", None)
            if dense is not None:
                _RING_OWN.pop(dense, None)

try:
    import mlx_kquant as _kq
except ImportError:  # pragma: no cover - mlx_kquant is a dependency
    _kq = None

# Read once, like the other cache switches: a running process does not see
# a later export.
INPLACE = (_kq is not None and hasattr(_kq, "kv_append")
           and os.environ.get("GMLX_KV_APPEND_INPLACE", "1") != "0")


def mark_fresh(cache, prev) -> None:
    """Record freshly allocated cache buffers, next append at row ``prev``."""
    cache._kv_own = (id(cache), cache.keys, cache.values)
    cache._kv_hw = prev


def release(cache) -> None:
    """Drop the handles the append keeps, for a path that replaces the
    cache's arrays, so the old buffers go with their last reader."""
    cache.__dict__.pop("_kv_own", None)


def eval_cache(cache) -> None:
    """Evaluate every array ``cache`` holds, in one eval, so the copies a
    join or a rollback left lazy are made for this cache alone and not
    with every other layer's at the next step. Walks the members of a
    cache list and the rows of a cache that holds one cache per row.
    Rebinds nothing and keeps no handle, so the next append still donates
    its buffer or writes in place."""
    arrays = cache_arrays(cache)
    if arrays:
        mx.eval(arrays)


def cache_arrays(cache) -> list:
    """The arrays :func:`eval_cache` evaluates for ``cache``."""
    arrays = []
    stack = [cache]
    while stack:
        c = stack.pop()
        members = getattr(c, "caches", None)
        if isinstance(members, (tuple, list)):
            stack.extend(members)
            continue
        pool_fn = getattr(c, "pool_eval_arrays", None)
        if pool_fn is not None:
            arrays.extend(pool_fn())
            continue
        if getattr(c, "holds_row_caches", False):
            stack.extend(c.rows)
            continue
        for v in (getattr(c, "__dict__", None) or {}).values():
            if isinstance(v, mx.array):
                arrays.append(v)
            elif isinstance(v, (tuple, list)):
                arrays.extend(a for a in v if isinstance(a, mx.array))
    return arrays


def _can_attach_deps(node) -> bool:
    if node is None:
        return False
    subs = getattr(node, "caches", None)
    if isinstance(subs, (list, tuple)):
        return any(_can_attach_deps(s) for s in subs)
    if callable(getattr(node, "note_extra_deps", None)):
        return True
    if getattr(node, "holds_row_caches", False):
        return any(_can_attach_deps(r) for r in (getattr(node, "rows", ()) or ()))
    if hasattr(node, "stage_k"):
        return node.stage_k is not None
    if hasattr(node, "_kb") and hasattr(node, "_kt"):
        return (getattr(node, "_tl", 0) > 0 and node._kt is not None) or (
            node._kb is not None
        )
    k_c = getattr(node, "keys", None)
    return (
        isinstance(k_c, tuple)
        and bool(k_c)
        and isinstance(k_c[0], mx.array)
    ) or isinstance(k_c, mx.array)


def depends_keys(cache, deps) -> None:
    """``cache.keys = mx.depends(cache.keys, deps)``, keeping the append in
    place: the result shares the buffer of the keys it wraps."""
    if cache is None:
        return
    dep_list = (
        [deps]
        if isinstance(deps, mx.array)
        else [a for a in (deps or ()) if isinstance(a, mx.array)]
    )
    if not dep_list:
        return
    subs = getattr(cache, "caches", None)
    if isinstance(subs, (list, tuple)):
        for sub in reversed(subs):
            if _can_attach_deps(sub):
                depends_keys(sub, dep_list)
                return
        return
    note = getattr(cache, "note_extra_deps", None)
    if callable(note):
        note(dep_list)
        return
    if getattr(cache, "holds_row_caches", False):
        for r in getattr(cache, "rows", ()) or ():
            depends_keys(r, dep_list)
        return
    if hasattr(cache, "stage_k"):
        if cache.stage_k is not None:
            cache.stage_k = mx.depends(cache.stage_k, dep_list)
        return
    if hasattr(cache, "_kb") and hasattr(cache, "_kt"):
        if getattr(cache, "_tl", 0) > 0 and cache._kt is not None:
            new_kt = mx.depends(cache._kt, dep_list)
            own_t = getattr(cache, "_tail_own", None)
            if own_t is not None and own_t[1] is cache._kt:
                cache._tail_own = (own_t[0], new_kt, *own_t[2:])
            if hasattr(cache, "_w_mark"):
                cache._w_mark = None
            cache._kt = new_kt
        elif cache._kb is not None:
            if hasattr(cache, "_w_mark"):
                cache._w_mark = None
            cache._kb = mx.depends(cache._kb, dep_list)
        return
    k_cur = getattr(cache, "keys", None)
    if isinstance(k_cur, tuple):
        if k_cur and isinstance(k_cur[0], mx.array):
            cache.keys = (mx.depends(k_cur[0], dep_list), *k_cur[1:])
        return
    if k_cur is None:
        return
    own = getattr(cache, "_kv_own", None)
    held = own is not None and own[1] is k_cur
    new_k = mx.depends(k_cur, dep_list)
    cache.keys = new_k
    if held:
        cache._kv_own = (own[0], new_k, own[2])


def depends_cache(dst, src) -> None:
    """Record write-ordering dependencies from ``src`` onto ``dst`` without
    materializing a split-row paged ``src`` via ``.keys`` / ``.values``."""
    if dst is None or src is None:
        return
    if getattr(src, "is_paged", False) and not getattr(
        src, "_dense_fallback", False
    ):
        arrs = src.pool_eval_arrays()
        if arrs:
            depends_keys(dst, arrs)
        return
    depends_keys(dst, (src.keys, src.values))


@lru_cache(maxsize=64)
def _empty(shape, dtype) -> mx.array:
    out = mx.zeros(shape, dtype)
    mx.eval(out)
    return out


def root_values(cache) -> None:
    """Rebind a zero-width value slot to an evaluated array of its shape, and
    the append handle with it, so no unread write chains behind the slot
    until the step-block eval and the keys still append in place."""
    if getattr(cache, "is_paged", False) and not getattr(
        cache, "_dense_fallback", False
    ):
        return
    v = cache.values
    if not isinstance(v, mx.array) or v.shape[-1] != 0:
        return
    # A handle of its own: a ring writes through the handle it holds.
    r = _empty(v.shape, v.dtype).__copy__()
    cache.values = r
    own = getattr(cache, "_kv_own", None)
    if own is not None and own[2] is v:
        cache._kv_own = (own[0], own[1], r)


def kv_write(cache, keys, values, prev, end, routed=True) -> None:
    """Write rows ``[prev, end)`` of ``cache.keys`` and ``cache.values`` and
    rebind both. ``keys`` and ``values`` are arrays, or sequences of arrays
    like the cache's for the quantized caches. ``routed`` False keeps the
    slice write on the arrays the cache holds, for the model-owned
    subclasses that run the base append.

    Both rebinds happen before anything can evaluate. Holding the old
    arrays in ``_kv_own`` until the end is harmless to donation only for
    that reason, so nothing here may evaluate. The decode path runs this
    once per attention layer and token, so it calls no other Python
    function on plain arrays.
    """
    ks, vs = cache.keys, cache.values
    if isinstance(ks, (tuple, list)):
        _kv_write_parts(cache, keys, values, prev, end, routed)
        return
    if not routed:
        ks[..., prev:end, :] = keys
        vs[..., prev:end, :] = values
        return
    # A slice write casts; kv_append takes one dtype.
    if keys.dtype != ks.dtype:
        keys = keys.astype(ks.dtype)
    if values.dtype != vs.dtype:
        values = values.astype(vs.dtype)
    own = getattr(cache, "_kv_own", None)
    if (INPLACE and own is not None and own[1] is ks and own[2] is vs
            and own[0] == id(cache) and getattr(cache, "_kv_hw", None) == prev):
        ks = _kq.kv_append(ks, keys, prev)
        vs = _kq.kv_append(vs, values, prev)
    else:
        # New handles, so a holder of the old arrays keeps its values. The
        # write donates a buffer nothing else holds and copies otherwise.
        ks, vs = ks.__copy__(), vs.__copy__()
        ks[..., prev:end, :] = keys
        vs[..., prev:end, :] = values
    cache.keys, cache.values = ks, vs
    cache._kv_own = (id(cache), ks, vs)
    cache._kv_hw = end


def _same(side, held) -> bool:
    # The MTP gate's restore rebuilds the sequences of a quantized cache,
    # so compare their arrays, not the sequences.
    return (isinstance(held, (tuple, list)) and len(side) == len(held)
            and all(a is b for a, b in zip(side, held)))


def _kv_write_parts(cache, keys, values, prev, end, routed) -> None:
    ks, vs = cache.keys, cache.values
    if not routed:
        for b, x in zip(ks, keys):
            b[..., prev:end, :] = x
        for b, x in zip(vs, values):
            b[..., prev:end, :] = x
        return
    own = getattr(cache, "_kv_own", None)
    inplace = (INPLACE and own is not None and own[0] == id(cache)
               and getattr(cache, "_kv_hw", None) == prev
               and _same(ks, own[1]) and _same(vs, own[2]))
    out = []
    for side, new in ((ks, keys), (vs, values)):
        parts = []
        for b, x in zip(side, new):
            if x.dtype != b.dtype:
                x = x.astype(b.dtype)
            if inplace:
                b = _kq.kv_append(b, x, prev)
            else:
                b = b.__copy__()
                b[..., prev:end, :] = x
            parts.append(b)
        out.append(type(side)(parts))
    cache.keys, cache.values = out
    cache._kv_own = (id(cache), cache.keys, cache.values)
    cache._kv_hw = end


def grow_levers() -> tuple:
    """(divisor, cap): the regrow increment is one ``divisor``-th of the
    capacity, at most ``cap`` rows. A divisor of 0 grows by one step; a
    cap of 0 means no cap."""
    div = int(os.environ.get("GMLX_KV_GROW_DIV", "8"))
    cap = int(os.environ.get("GMLX_KV_GROW_CAP", "8192"))
    return max(0, div), max(0, cap)


def _round_up(rows, step):
    return (rows + step - 1) // step * step


def _increment(capacity, step, div, cap):
    if div == 0:
        return step
    inc = _round_up(max(step, capacity // div), step)
    if cap > 0:
        inc = min(inc, _round_up(cap, step))
    return inc


@lru_cache(maxsize=16)
def _grid(step, div, cap):
    points = [step]
    while points[-1] < 1 << 22:
        points.append(points[-1] + _increment(points[-1], step, div, cap))
    return tuple(points)


def grid_capacity(rows, step, div=None, cap=None) -> int:
    """The smallest point of the capacity grid at or above ``rows``."""
    if div is None:
        div, cap = grow_levers()
    rows = max(int(rows), 1)
    if div == 0:
        return _round_up(rows, step)
    points = _grid(step, div, cap)
    i = bisect_left(points, rows)
    if i < len(points):
        return points[i]
    c = points[-1]
    while c < rows:
        c += _increment(c, step, div, cap)
    return c


def _parts(side):
    # The packed parts of a quantized side are a tuple, or a list after
    # ``to_quantized``.
    return tuple(side) if isinstance(side, (tuple, list)) else (side,)


def _like(side, parts):
    return type(side)(parts) if isinstance(side, (tuple, list)) else parts[0]


def grow(cache, keys, values, prev, need, make, grid=True, routed=True) -> None:
    """Allocate or regrow ``cache.keys`` and ``cache.values`` to hold
    ``need`` rows: the grid point at or above it, or the next multiple of
    ``cache.step`` when ``grid`` is False. ``make(x, rows, dtype)`` returns
    zeros shaped like one side ``x`` of the update with ``rows`` rows (an
    array, or a tuple for the quantized caches), its float parts in
    ``dtype`` (``x``'s when None). A regrown buffer keeps its dtype, as the
    slice write does: rows of a wider dtype must not widen the cache. A
    buffer whose offset is not a multiple of the step is cut to the offset
    first, as upstream does."""
    step = cache.step
    if cache.keys is None:
        rows = grid_capacity(need, step) if grid else _round_up(need, step)
        cache.keys, cache.values = make(keys, rows), make(values, rows)
    else:
        def extend(side, new):
            parts = _parts(side)
            if prev % step != 0:
                parts = tuple(a[..., :prev, :] for a in parts)
            base = parts[0].shape[2]
            if grid:
                rows = grid_capacity(need, step) - base
            else:
                rows = _round_up(need - prev, step)
            # The last part is the float one: the array, or a packed
            # side's biases.
            pads = _parts(make(new, rows, parts[-1].dtype))
            # Past 2^31 elements the stock op misplaces rows on the GPU.
            return _like(side, tuple(
                mlx_guards.concatenate([a, p], axis=2)
                for a, p in zip(parts, pads)))

        cache.keys = extend(cache.keys, keys)
        cache.values = extend(cache.values, values)
        _eval_regrown(cache)
    if routed:
        mark_fresh(cache, prev)


def _eval_regrown(cache) -> None:
    """Evaluate one cache's regrown buffers, so its old and new buffers
    stand together and not every layer's, which the step's one graph would
    hold. It runs inside a forward, so an allocator refusal is left for
    the step's own eval to raise."""
    from gmlx.eval_guard import guard

    try:
        guard.eval(cache.keys, cache.values, site="kv-regrow", owner="owned")
    except RuntimeError as e:
        from gmlx.serve.tick_guard import is_allocator_refusal

        if not is_allocator_refusal(e):
            raise
