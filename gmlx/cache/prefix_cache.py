"""LRU prefix cache for speculative-path automatic prefix caching (APC).

Caches target KV state and hidden after prefill so that subsequent requests
sharing a token prefix (system prompt + conversation history) skip re-prefill
of the shared prefix through the target model's 28+ transformer layers.

Architecture-safe: handles KVCache (standard), RotatingKVCache (gemma-4
sliding-window layers, whose .state setter loses offset/_idx), ArraysCache
(Qwen3.5/3.6 gated-delta conv/SSM state), and CacheList (hybrids with
KV+GDN sub-caches).
"""

from __future__ import annotations

import logging
import math
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import mlx.core as mx

from .kv_cache import ArraysCache, CacheList, ChunkedKVCache, RotatingKVCache
from .media_salt import salt_at

_log = logging.getLogger(__name__)

# Module-wide counters, merged into /v1/cache/stats: spec-path reuse is
# invisible to the APC manager's counters, and a warm turn served from
# this cache must not read as a cold miss (one live model per server).
_HITS = 0
_HIT_TOKENS = 0
_STORES = 0
_LIVE_CACHES: "weakref.WeakSet[SpecPrefixCache]" = weakref.WeakSet()


def spec_prefix_stats() -> dict:
    return {
        "spec_prefix_hits": _HITS,
        "spec_prefix_hit_tokens": _HIT_TOKENS,
        "spec_prefix_stores": _STORES,
    }


def spec_prefix_stats_clear() -> None:
    global _HITS, _HIT_TOKENS, _STORES
    _HITS = 0
    _HIT_TOKENS = 0
    _STORES = 0


def clear_all_spec_prefix_caches() -> None:
    """Drop every live cache's entries (the /v1/cache/reset memory
    contract: pinned snapshots run to GBs and must not survive it)."""
    for cache in list(_LIVE_CACHES):
        cache.clear()

_CACHELIST_TAG = "_CacheList"
_ARRAYS_TAG = "_ArraysCache"
_POOLING_TAG = "_PoolingCache"
_KVARN_TAG = "_KVarNKVCache"
_QUANT_TAG = "_QuantizedKV"
_STATE_TAG = "_StateContract"
_SPAN_TAG = "_SpanRef"


def _trim_rotating_state(c: Any, keys: mx.array, values: mx.array):
    """Trim a sliding-window cache snapshot to its window.

    During chunked prefill the rotating cache accumulates the full prompt
    (trim is deferred to the first decode step for chunked/unchunked output
    parity), so a post-prefill snapshot would pin O(prompt_len) per sliding
    layer -- tens of GB at 32k+ depth on window-heavy models. Only the last
    ``max_size`` positions (plus the ``keep`` head) can ever be attended
    again, so the snapshot keeps exactly the state the first decode step's
    trim would produce.
    """
    window = int(getattr(c, "max_size", 0) or 0)
    n = int(keys.shape[2])
    if window <= 0:
        return keys, values
    # Reorder before any early return: a ring-wrapped buffer at exactly the
    # window length (post-wrap prefill ending on _update_in_place) is in ring
    # order, and the snapshot is tagged temporally ordered.
    order = getattr(c, "_temporal_order", None)
    if callable(order) and int(getattr(c, "_idx", n)) != n:
        keys = order(keys)
        values = order(values)
    if n <= window:
        return keys, values
    keep = min(max(int(getattr(c, "keep", 0) or 0), 0), window)
    tail = window - keep
    if keep > 0:
        keys = mx.concatenate([keys[..., :keep, :], keys[..., -tail:, :]], axis=2)
        values = mx.concatenate(
            [values[..., :keep, :], values[..., -tail:, :]], axis=2)
    else:
        keys = keys[..., -tail:, :]
        values = values[..., -tail:, :]
    return keys, values


def _owned_pair(keys: mx.array, values: mx.array):
    """Copies that share no mutable buffer with the live cache. In-place
    cache updates (RotatingKVCache._update_in_place) __setitem__-mutate the
    assigned object, so snapshot and live cache must never hold the same
    array. K-eq-V layers keep their single shared array.

    ``mx.contiguous`` can share the buffer of an input that is already
    contiguous. That stays safe for two reasons: an mlx slice write donates
    only a buffer nothing else shares, and the in-place KV append
    (gmlx/cache/kv_append.py) writes either past ``_kv_hw`` on linear caches
    or into a ring slot only while ``ring_owned(c, c.keys)`` holds. Because
    ``RotatingKVCache.state`` does not drop ring ownership on read, every
    snapshot and restore path must call ``release_ring(c)`` before exposing
    or rebinding ring buffers so later records steps cannot overwrite a
    stored prefix. ``test_restore_does_not_alias_stored_entry`` and
    ``test_stored_entry_survives_continued_live_decode`` pin it."""
    k = mx.contiguous(keys)
    v = k if values is keys else mx.contiguous(values)
    return k, v


def _snapshot_entry(c: Any) -> Any:
    """Snapshot one prompt_cache entry, preserving offset for all cache types."""
    capture_span = getattr(c, "capture_l0_span", None)
    if callable(capture_span):
        span = capture_span()
        if span is not None:
            return (_SPAN_TAG, span)
    from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache, DS4PoolingCache
    if isinstance(c, CacheList):
        subs: list[Any] = []
        done = False
        try:
            for sub in c.caches:
                subs.append(_snapshot_entry(sub))
            done = True
        finally:
            if not done:
                _release_snaps(subs)
        return (_CACHELIST_TAG, subs)
    if isinstance(c, (DS4PoolingCache, DS4BatchPoolingCache)):
        # DeepSeek-V4 pooled-KV cache: no keys/values attrs, so the generic
        # branch would silently corrupt it on restore. state slices are lazy
        # views over the pre-mutation buffer node; _eval_snapshot pins them.
        return (_POOLING_TAG, c.state, c.meta_state)
    if isinstance(c, ArraysCache):
        return (_ARRAYS_TAG, list(c.cache), c.left_padding, c.lengths)
    from .kvarn_cache import KVarNKVCache
    if isinstance(c, KVarNKVCache):
        # No keys/values attrs (like pooling); owned copies because decode
        # setitem-mutates the live region buffers.
        state = tuple(mx.contiguous(a) for a in c.state)
        return (_KVARN_TAG, state, c.meta_state)
    from .kv_append import release_ring
    release_ring(c)
    state = c.state
    if isinstance(state[0], (tuple, list)):
        # Quantized KV (spec KV_BITS path): a (packed, scales, biases)
        # triple per side, trimmed to offset by the state property. Group
        # quantization runs along head_dim, so the seq axis slices freely.
        keys = tuple(mx.contiguous(a) for a in state[0])
        values = tuple(mx.contiguous(a) for a in state[1])
        return (_QUANT_TAG, keys, values, int(c.offset))
    if len(state) > 2 or isinstance(c, ChunkedKVCache):
        # Multi-stream state contract (qwen4exp QSAKVCache: k/v/ik[/pos]):
        # roundtrip the full state/meta_state, not just the k/v tail. A
        # chunked cache needs its meta_state too: the trimmed front.
        # contiguous may share a whole-buffer state; see _owned_pair.
        return (_STATE_TAG,
                tuple(mx.contiguous(a) for a in state),
                getattr(c, "meta_state", None))
    offset = getattr(c, "offset", None)
    if offset is None:
        offset = state[0].shape[2]
    _idx = getattr(c, "_idx", 0)
    if isinstance(c, RotatingKVCache):
        # When no trim/reorder applies, the returned arrays are the live ring
        # buffers, which decode mutates in place; _owned_pair decouples them.
        keys, values = _owned_pair(*_trim_rotating_state(c, state[0], state[1]))
        # _idx == buffer length marks the buffer temporal-ordered, which the
        # trimmed snapshot is by construction; offset keeps the true position.
        return (keys, values, int(offset), int(keys.shape[2]))
    return (state[0], state[1], int(offset), int(_idx))


def _restore_dense_kv(
    c: Any,
    keys: mx.array,
    values: mx.array,
    offset: int,
    _idx: int | None = None,
) -> None:
    """Restore dense K/V tensors into one cache layer, routing through
    ``restore_dense_kv`` when the target cache manages its own storage."""
    restore_dense = getattr(c, "restore_dense_kv", None)
    if callable(restore_dense):
        restore_dense(keys, values, int(offset))
        return
    from .kv_cache import (
        BufferedRotatingKVCache,
        QuantizedKVCache,
        RotatingKVCache,
    )

    if isinstance(c, QuantizedKVCache):
        c.keys = None
        c.values = None
        c.offset = 0
        off = int(offset)
        if off > 0:
            c.update_and_fetch(keys[:, :, :off, :], values[:, :, :off, :])
        return
    from .kv_append import release_ring
    release_ring(c)
    if (
        isinstance(c, RotatingKVCache)
        and int(getattr(c, "keep", 0) or 0) == 0
    ):
        off = int(offset)
        take = int(keys.shape[2]) if keys is not None else 0
        max_sz = int(c.max_size)
        if type(c) is RotatingKVCache and 0 < take < max_sz and off > take:
            c.__class__ = BufferedRotatingKVCache
            c.keep = 0
            c.max_size = max_sz
            c.buffer_size = 64
            c.start_position = off - take
            c.offset = off
            c._idx = take
            cap = c._capacity_for(take)
            rk = mx.zeros((*keys.shape[:2], cap, keys.shape[-1]), dtype=keys.dtype)
            rv = mx.zeros(
                (*values.shape[:2], cap, values.shape[-1]), dtype=values.dtype
            )
            rk[..., :take, :] = keys
            if int(values.shape[-1]) > 0:
                rv[..., :take, :] = values
            c.keys = rk
            c.values = rv
            return
        if isinstance(c, BufferedRotatingKVCache):
            c.offset = off
            c._idx = take
            c.start_position = max(0, off - take) if take > 0 else 0
            if take > 0:
                cap = c._capacity_for(take)
                if take < cap:
                    rk = mx.zeros(
                        (*keys.shape[:2], cap, keys.shape[-1]), dtype=keys.dtype
                    )
                    rv = mx.zeros(
                        (*values.shape[:2], cap, values.shape[-1]),
                        dtype=values.dtype,
                    )
                    rk[..., :take, :] = keys
                    if int(values.shape[-1]) > 0:
                        rv[..., :take, :] = values
                    c.keys = rk
                    c.values = rv
                else:
                    c.keys, c.values = _owned_pair(keys, values)
            else:
                c.keys = None
                c.values = None
            return
    c.keys, c.values = _owned_pair(keys, values)
    c.offset = int(offset)
    if _idx is not None and hasattr(c, "_idx"):
        c._idx = _idx


def _restore_entry(c: Any, snap: Any) -> None:
    """Restore one prompt_cache entry from a snapshot."""
    if isinstance(snap, tuple) and snap[0] == _SPAN_TAG:
        _, span = snap
        restore_span = getattr(c, "restore_l0_span", None)
        if callable(restore_span):
            restore_span(span)
            return

        from gmlx.cache.family_registry import family_spec_for_span
        from gmlx.cache.paged_base import LayerCacheMeta

        def _copy_span_flags(dst: Any) -> None:
            LayerCacheMeta.from_cache(span).apply_to(dst)

        to_dense_kv = getattr(span, "to_dense_kvarn", None)
        if callable(to_dense_kv):
            dense = to_dense_kv()
            c.state = dense.state
            c.meta_state = dense.meta_state
            _copy_span_flags(c)
            return
        spec = family_spec_for_span(span)
        span_fam = spec.family if spec is not None else ""
        if span_fam in ("qsa", "msa", "nemochonk") and hasattr(
            span, "materialize_streams"
        ):
            has_pos = bool(getattr(span, "has_pos", False))
            s_idx = (
                (0, 1, 2, 4)
                if (span_fam == "qsa" and has_pos)
                else (0, 1, 2)
            )
            arrs, off = span.materialize_streams(stream_indices=s_idx)
            if len(arrs) < 3 or off <= 0:
                c.state = (None, None, None)
                _copy_span_flags(c)
                return
            k_m, v_m = arrs[0], arrs[1]
            ik_m = (
                arrs[2]
                if span_fam == "msa"
                else arrs[2].reshape(1, int(off), -1)
            )
            if span_fam == "qsa":
                if has_pos and len(arrs) >= 4:
                    pos_m = arrs[3][0, :, : int(off), 0][:, None, :]
                    mx.async_eval(k_m, v_m, ik_m, pos_m)
                    c.state = (k_m, v_m, ik_m, pos_m)
                else:
                    mx.async_eval(k_m, v_m, ik_m)
                    c.state = (k_m, v_m, ik_m)
            else:
                mx.async_eval(k_m, v_m, ik_m)
                c.state = (k_m, v_m, ik_m)
            _copy_span_flags(c)
            return
        materialize = getattr(span, "materialize", None)
        if callable(materialize):
            keys, values, offset = materialize()
            if isinstance(keys, tuple) and isinstance(values, tuple):
                from .kv_cache import QuantizedKVCache

                gs = int(getattr(span, "group_size", 64) or 64)
                bits = int(getattr(span, "bits", 8) or 8)
                if (
                    isinstance(c, QuantizedKVCache)
                    and int(getattr(c, "bits", 0) or 0) == bits
                    and int(getattr(c, "group_size", 0) or 0) == gs
                ):
                    c.keys = tuple(mx.contiguous(a) for a in keys)
                    c.values = tuple(mx.contiguous(a) for a in values)
                    mx.async_eval(*c.keys, *c.values)
                    c.offset = int(offset)
                    _copy_span_flags(c)
                    return
                keys = mx.dequantize(*keys, group_size=gs, bits=bits)
                values = mx.dequantize(*values, group_size=gs, bits=bits)
            _restore_dense_kv(
                c, keys, values, int(offset), _idx=int(keys.shape[2])
            )
            _copy_span_flags(c)
            eval_arrs = []
            for side in (getattr(c, "keys", None), getattr(c, "values", None)):
                if isinstance(side, mx.array) and int(side.shape[-1]) > 0:
                    eval_arrs.append(side)
                elif isinstance(side, tuple):
                    eval_arrs.extend(
                        a
                        for a in side
                        if isinstance(a, mx.array) and int(a.shape[-1]) > 0
                    )
            if eval_arrs:
                mx.async_eval(*eval_arrs)
            return
        raise TypeError(
            f"cannot restore L0 span {type(span).__name__} into "
            f"{type(c).__name__}: expected restore_l0_span() or "
            f"span.materialize()"
        )
    if isinstance(snap, tuple) and snap[0] == _CACHELIST_TAG:
        if isinstance(c, CacheList):
            # Member counts vary per layer on the mixed stacks (deepseek_v41
            # gives only its source layers a pool), so a zip would restore a
            # prefix and leave the rest stale.
            if len(c.caches) != len(snap[1]):
                raise ValueError(
                    f"prompt cache layout changed: {len(snap[1])} saved cache "
                    f"members, {len(c.caches)} live")
            for sub, sub_snap in zip(c.caches, snap[1]):
                _restore_entry(sub, sub_snap)
        return
    if isinstance(snap, tuple) and snap[0] == _POOLING_TAG:
        _, state, meta_state = snap
        c.meta_state = meta_state  # ratio first: the state setter re-pools
        c.state = state
        return
    if isinstance(snap, tuple) and snap[0] == _ARRAYS_TAG:
        _, cache_list, left_padding, lengths = snap
        c.cache = [mx.contiguous(a) if isinstance(a, mx.array) else a
                   for a in cache_list]
        c.left_padding = left_padding
        c.lengths = lengths
        return
    if isinstance(snap, tuple) and snap[0] == _KVARN_TAG:
        _, state, meta_state = snap
        restore_kv = getattr(c, "restore_dense_kvarn", None)
        if callable(restore_kv):
            from .kvarn_cache import KVarNKVCache

            dense = KVarNKVCache.from_state(
                tuple(mx.contiguous(a) for a in state), meta_state
            )
            restore_kv(dense)
            return
        # Owned copies again: the restored cache mutates its buffers in
        # place, and the stored entry may be restored more than once.
        c.state = tuple(mx.contiguous(a) for a in state)
        c.meta_state = meta_state
        return
    if isinstance(snap, tuple) and snap[0] == _QUANT_TAG:
        _, keys, values, offset = snap
        restore_q = getattr(c, "restore_quantized_kv", None)
        if callable(restore_q):
            restore_q(keys, values, int(offset))
            return
        c.keys = tuple(mx.contiguous(a) for a in keys)
        c.values = tuple(mx.contiguous(a) for a in values)
        c.offset = offset
        return
    if isinstance(snap, tuple) and snap[0] == _STATE_TAG:
        _, state, meta_state = snap
        restore_qsa = getattr(c, "restore_dense_qsa", None)
        if callable(restore_qsa) and len(state) >= 3:
            off_q = int(state[0].shape[2]) if state[0] is not None else 0
            pos_q = state[3] if len(state) >= 4 else None
            restore_qsa(state[0], state[1], state[2], off_q, pos=pos_q)
            return
        restore_msa = getattr(c, "restore_dense_msa", None)
        if callable(restore_msa) and len(state) >= 3:
            off_m = int(state[0].shape[2]) if state[0] is not None else 0
            restore_msa(state[0], state[1], state[2], off_m)
            return
        restore_nm = getattr(c, "restore_dense_nemochonk", None)
        if callable(restore_nm) and len(state) >= 3:
            off_n = int(state[0].shape[2]) if state[0] is not None else 0
            restore_nm(state[0], state[1], state[2], off_n)
            return
        if meta_state:
            c.meta_state = meta_state  # before state: setters may re-derive
        c.state = tuple(mx.contiguous(a) for a in state)
        return
    keys, values, offset, _idx = snap
    _restore_dense_kv(c, keys, values, int(offset), _idx=_idx)


def _eval_snapshot(snaps: list[Any]) -> None:
    """Materialize all arrays in a snapshot list so they survive cache mutation.

    Shares the tag/length dispatch with :func:`_collect_snapshot_arrays` (one
    batched ``mx.eval`` instead of one per CacheList nesting level - identical
    materialization)."""
    arrays: list[mx.array] = []
    _collect_snapshot_arrays(snaps, arrays)
    if arrays:
        mx.eval(arrays)


def _collect_snapshot_arrays(snaps: list[Any], out: list[mx.array]) -> None:
    for snap in snaps:
        if isinstance(snap, tuple) and len(snap) >= 2 and snap[0] == _SPAN_TAG:
            sp = snap[1]
            if hasattr(sp, "stage_k"):
                for attr in (
                    "stage_k",
                    "stage_v",
                    "horizon_k",
                    "horizon_v",
                    "tail_k",
                    "tail_v",
                ):
                    arr = getattr(sp, attr, None)
                    if isinstance(arr, mx.array):
                        out.append(arr)
            continue
        elif isinstance(snap, tuple) and len(snap) >= 2 and snap[0] == _CACHELIST_TAG:
            _collect_snapshot_arrays(snap[1], out)
        elif (
            isinstance(snap, tuple)
            and len(snap) == 3
            and snap[0] in (_POOLING_TAG, _KVARN_TAG)
        ):
            out.extend(a for a in snap[1] if isinstance(a, mx.array))
        elif isinstance(snap, tuple) and len(snap) == 4 and snap[0] == _ARRAYS_TAG:
            _, cache_list, left_padding, lengths = snap
            out.extend(a for a in cache_list if a is not None)
            if left_padding is not None:
                out.append(left_padding)
            if lengths is not None:
                out.append(lengths)
        elif isinstance(snap, tuple) and len(snap) == 4 and snap[0] == _QUANT_TAG:
            out.extend(snap[1])
            out.extend(snap[2])
        elif isinstance(snap, tuple) and len(snap) == 3 and snap[0] == _STATE_TAG:
            out.extend(a for a in snap[1] if isinstance(a, mx.array))
        elif isinstance(snap, tuple) and len(snap) == 4:
            out.extend([snap[0], snap[1]])


def _span_nbytes(
    snaps: list[Any],
    seen: set[int] | None = None,
    evictable_pools: set[int] | None = None,
) -> int:
    """Pool-slab bytes held by spans in ``snaps`` (side buffers on
    KVarNPageSpan are collected separately via ``_collect_snapshot_arrays``)."""
    total = 0
    if seen is None:
        seen = set()
    for snap in snaps:
        if isinstance(snap, tuple) and len(snap) >= 2:
            if snap[0] == _SPAN_TAG:
                span = snap[1]
                sid = id(span)
                if sid not in seen:
                    seen.add(sid)
                    if evictable_pools is not None:
                        inner = getattr(span, "span", None)
                        pool = (
                            getattr(inner, "pool", None)
                            if inner is not None
                            else getattr(span, "pool", None)
                        )
                        if id(pool) not in evictable_pools:
                            continue
                    nb = int(getattr(span, "nbytes", 0) or 0)
                    side_b = int(getattr(span, "side_nbytes", 0) or 0)
                    total += max(0, nb - side_b)
            elif snap[0] == _CACHELIST_TAG:
                total += _span_nbytes(snap[1], seen, evictable_pools)
    return total


def _pin_snaps(
    snaps: list[Any],
    seen: set[int] | None = None,
    pinned: list[Any] | None = None,
) -> bool:
    if seen is None:
        seen = set()
    is_root = pinned is None
    if pinned is None:
        pinned = []
    for snap in snaps:
        if isinstance(snap, tuple) and len(snap) >= 2:
            if snap[0] == _SPAN_TAG:
                span = snap[1]
                sid = id(span)
                if sid not in seen:
                    seen.add(sid)
                    pin = getattr(span, "pin", None)
                    if callable(pin):
                        if not pin():
                            if is_root:
                                for prev in pinned:
                                    unpin = getattr(prev, "unpin", None)
                                    if callable(unpin):
                                        unpin()
                            return False
                        pinned.append(span)
            elif snap[0] == _CACHELIST_TAG:
                if not _pin_snaps(snap[1], seen, pinned):
                    if is_root:
                        for prev in pinned:
                            unpin = getattr(prev, "unpin", None)
                            if callable(unpin):
                                unpin()
                    return False
    return True


def _unpin_snaps(snaps: list[Any], seen: set[int] | None = None) -> None:
    if seen is None:
        seen = set()
    for snap in snaps:
        if isinstance(snap, tuple) and len(snap) >= 2:
            if snap[0] == _SPAN_TAG:
                span = snap[1]
                sid = id(span)
                if sid not in seen:
                    seen.add(sid)
                    unpin = getattr(span, "unpin", None)
                    if callable(unpin):
                        unpin()
            elif snap[0] == _CACHELIST_TAG:
                _unpin_snaps(snap[1], seen)


def _release_snaps(snaps: list[Any], seen: set[int] | None = None) -> None:
    if seen is None:
        seen = set()
    for snap in snaps:
        if isinstance(snap, tuple) and len(snap) >= 2:
            if snap[0] == _SPAN_TAG:
                span = snap[1]
                sid = id(span)
                if sid not in seen:
                    seen.add(sid)
                    rel = getattr(span, "release", None)
                    if callable(rel):
                        rel()
            elif snap[0] == _CACHELIST_TAG:
                _release_snaps(snap[1], seen)


def _entry_nbytes(kv_snaps: list[Any], hidden: mx.array,
                  first_logits: mx.array | None = None) -> int:
    """Bytes pinned by one entry. Dedup by array identity: K-eq-V layers
    store the same array as both K and V and must be counted once."""
    arrays: list[mx.array] = [hidden]
    if first_logits is not None:
        arrays.append(first_logits)
    _collect_snapshot_arrays(kv_snaps, arrays)
    seen = set()
    total = _span_nbytes(kv_snaps)
    for a in arrays:
        if id(a) in seen:
            continue
        seen.add(id(a))
        total += a.nbytes
    return total


def _ids_tuple(token_ids: mx.array) -> tuple[int, ...]:
    row = token_ids[0] if token_ids.ndim == 2 else token_ids
    return tuple(int(x) for x in row.tolist())


def _salt_at(salt: Any, n: int) -> Any:
    """An L0 salt at prefix length ``n``: a tuple resolves each part."""
    if isinstance(salt, tuple):
        return tuple(salt_at(part, n) for part in salt)
    return salt_at(salt, n)


class _PrefixEntry:
    __slots__ = ("salt", "token_ids", "kv_snaps", "hidden", "first_logits",
                 "nbytes")

    def __init__(
        self,
        salt: Any,
        token_ids: tuple[int, ...],
        kv_snaps: list[Any],
        hidden: mx.array,
        first_logits: mx.array | None = None,
    ):
        self.salt = salt
        self.token_ids = token_ids
        self.kv_snaps = kv_snaps
        self.hidden = hidden
        # The logits of the token after the last one held, when the
        # snapshot was taken with them: such an entry serves its own
        # prompt sent again with no forward.
        self.first_logits = first_logits
        self.nbytes = _entry_nbytes(kv_snaps, hidden, first_logits)

    @property
    def key(self) -> tuple[Any, tuple[int, ...]]:
        return (self.salt, self.token_ids)

    def pin(self) -> bool:
        return _pin_snaps(self.kv_snaps)

    def unpin(self) -> None:
        _unpin_snaps(self.kv_snaps)

    def release(self) -> None:
        _release_snaps(self.kv_snaps)


class SpecPrefixCache:
    """LRU cache of target KV + hidden snapshots keyed by salt and token
    prefix.

    Designed for the chat use case where each turn shares system_prompt +
    conversation_history as a token prefix with the previous turn. The
    salt covers what the ids do not show (an image's pixels, a LoRA
    adapter): an entry matches only a lookup whose salt at the entry's
    length is equal (``_salt_at``).

    Parameters
    ----------
    max_entries : int
        Maximum number of cached prefixes (default 4). Each entry stores
        per-layer KV arrays + the full hidden tensor, so memory scales with
        model size and prefix length (~240 MB per 2K-prefix entry on a 27B
        model, less on gemma-4 due to KV-shared layers).
    min_prefix : int
        Minimum prefix length worth caching (default 32). Shorter prefixes
        are not stored and never returned from lookup.
    max_bytes : int
        Total byte budget for pinned snapshots (default 8 GiB). Entries are
        evicted LRU until under budget; a single entry larger than the whole
        budget is never stored. Full-attention KV at deep context is the
        dominant term (a 32k-prefix entry on a large model runs to GBs), so
        an entry count alone does not bound memory.

    The serve path registers each cache with the memory governor
    (``gmlx.serve.governor.register_spec_prefix``), which evicts entries
    least recently used first under pressure (``governor_evict``) and for
    a join short of memory (``evict_bytes``).
    """

    def __init__(self, max_entries: int = 4, min_prefix: int = 32,
                 max_bytes: int = 8 << 30):
        self._entries: OrderedDict[tuple[Any, tuple[int, ...]], _PrefixEntry] = (
            OrderedDict())
        self._max = max_entries
        self._min_prefix = min_prefix
        self._max_bytes = max_bytes
        self._total_bytes = 0
        # The governor evicts from the engine thread and a cache reset
        # clears from a request thread.
        self._lock = threading.RLock()
        _LIVE_CACHES.add(self)

    def lookup(
        self, token_ids: mx.array, salt: Any = 0,
        accept: Callable[[int], bool] | None = None,
        whole: bool = False,
        *,
        pin: bool = False,
    ) -> tuple[int, _PrefixEntry] | None:
        """Find the longest cached prefix matching token_ids under ``salt``.

        Returns (prefix_len, entry) on hit, None on miss.  Requires at least
        one suffix token (``prefix_len < len(query)``) so the caller always
        has tokens to forward through the model for logits + shared_kv.
        With ``whole``, an entry as long as the query also matches when it
        holds the first token's logits: the caller forwards nothing.
        ``accept`` refuses a prefix length, as the APC media guard does.
        With ``pin=True``, pins any PageSpans on the matched entry under the
        lock so concurrent eviction between lookup and restore cannot release
        them; caller must call ``entry.unpin()`` in a finally block.
        Moves the matched entry to the head of the LRU on access.
        """
        ids = _ids_tuple(token_ids)

        best: tuple[int, _PrefixEntry] | None = None
        best_len = 0
        with self._lock:
            for entry in self._entries.values():
                n = len(entry.token_ids)
                if n > len(ids) or n <= best_len or entry.salt != _salt_at(
                        salt, n):
                    continue
                if n == len(ids) and not (whole
                                          and entry.first_logits is not None):
                    continue
                if ids[:n] == entry.token_ids and (accept is None
                                                   or accept(n)):
                    best = (n, entry)
                    best_len = n

            if best is not None and best_len >= self._min_prefix:
                if pin and not best[1].pin():
                    return None
                self._entries.move_to_end(best[1].key)
                global _HITS, _HIT_TOKENS
                _HITS += 1
                _HIT_TOKENS += best_len
                return best
        return None

    def store(
        self,
        token_ids: mx.array,
        prompt_cache: list,
        hidden: mx.array,
        salt: Any = 0,
        first_logits: mx.array | None = None,
    ) -> None:
        """Cache target KV state + hidden for this token sequence under
        ``salt``, with the logits of the token that follows when the
        caller has them (see ``lookup``'s ``whole``).

        Snapshots every cache entry in prompt_cache (architecture-agnostic:
        handles KVCache, RotatingKVCache, ArraysCache, CacheList) and the
        target hidden. Arrays are evaluated/materialized so they survive
        subsequent in-place cache mutation during decode. An entry the
        bounds would not keep returns before any copy, and least recently
        used entries make room first, so the layer holds at most its bounds
        while the new entry materializes.
        """
        ids = _ids_tuple(token_ids)

        if len(ids) < self._min_prefix:
            return

        # The snapshot is lazy until _eval_snapshot, and nbytes needs only
        # shapes, so the whole keep decision runs before any copy.
        kv_snaps: list[Any] = []
        committed = False
        try:
            for c in prompt_cache:
                kv_snaps.append(_snapshot_entry(c))
            entry = _PrefixEntry(_salt_at(salt, len(ids)), ids, kv_snaps,
                                 hidden, first_logits)
            key = entry.key

            refused = self._refusal(entry)
            if refused:
                _log.info("APC store skipped: %s (prefix len=%d)", refused,
                          len(ids))
                return

            # Make room before materializing, so the copy never lands on a full
            # layer and a store stays within the budget. The new entry is never
            # the victim, so the entries kept are the ones insert-then-trim kept.
            evicted: list[_PrefixEntry] = []
            with self._lock:
                old = self._drop(key)
                if old is not None:
                    evicted.append(old)
                evicted.extend(self._evict_lru_for(1, entry.nbytes))
            for victim in evicted:
                victim.release()

            _eval_snapshot(kv_snaps)
            mx.eval(hidden, *(() if first_logits is None else (first_logits,)))

            # No trim after the insert: only this engine thread stores, and
            # other threads only remove, so the room made above still holds.
            with self._lock:
                old2 = self._drop(key)
                self._entries[key] = entry
                self._total_bytes += entry.nbytes
                global _STORES
                _STORES += 1
            committed = True
            if old2 is not None:
                old2.release()
            # Schedule idle-budget enforcement for any PagePool whose pages
            # were pinned by this L0 snapshot (including nested CacheLists).
            seen_pools: set[int] = set()
            stack = list(kv_snaps)
            while stack:
                sub = stack.pop()
                if not isinstance(sub, tuple) or len(sub) < 2:
                    continue
                if sub[0] == _CACHELIST_TAG:
                    stack.extend(sub[1])
                elif sub[0] == _SPAN_TAG:
                    sp = getattr(sub[1], "span", None)
                    pl = getattr(sp, "pool", None)
                    if pl is not None and id(pl) not in seen_pools:
                        seen_pools.add(id(pl))
                        with pl._lock:
                            pl._pending_idle_budget = True
        finally:
            if not committed:
                _release_snaps(kv_snaps)

    def _refusal(self, entry: _PrefixEntry) -> str | None:
        """Why the layer would keep nothing of ``entry``, or None to keep
        it. Every bound that refuses a whole entry belongs here, so a store
        never materializes a copy its bounds then drop."""
        if self._max < 1:
            return f"the layer keeps {self._max} entries"
        if entry.nbytes > self._max_bytes:
            return (f"entry {entry.nbytes / 2**20:.1f} MB exceeds budget "
                    f"{self._max_bytes / 2**20:.1f} MB")
        return None

    def _drop(self, key) -> _PrefixEntry | None:
        """Pop ``key`` if held and return it so the caller releases outside
        the lock. Caller holds the lock."""
        old = self._entries.pop(key, None)
        if old is not None:
            self._total_bytes -= old.nbytes
        return old

    def _evict_lru_for(self, entries: int, nbytes: int) -> list[_PrefixEntry]:
        """Pop least recently used entries until ``entries`` more entries
        of ``nbytes`` fit both bounds. Returns popped entries for lock-free
        release. Caller holds the lock."""
        victims: list[_PrefixEntry] = []
        while self._entries and (
            len(self._entries) + entries > self._max
            or self._total_bytes + nbytes > self._max_bytes
        ):
            _, evicted = self._entries.popitem(last=False)
            self._total_bytes -= evicted.nbytes
            victims.append(evicted)
            _log.debug(
                "APC evict prefix len=%d (%.1f MB)",
                len(evicted.token_ids), evicted.nbytes / 2**20,
            )
        return victims

    def restore(self, entry: _PrefixEntry, prompt_cache: list) -> None:
        """Restore target KV from a cached entry into prompt_cache."""
        for c, snap in zip(prompt_cache, entry.kv_snaps):
            _restore_entry(c, snap)

    def clear(self) -> None:
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
            self._total_bytes = 0
        for entry in entries:
            entry.release()

    def governor_bytes(self) -> int:
        """Bytes the entries pin, snapshots and hiddens together; the
        governor samples this. Attribute math only, no device sync. Paged
        PageSpans are accounted by PagePool.governor_bytes() to avoid double
        counting."""
        with self._lock:
            span_b = sum(_span_nbytes(e.kv_snaps) for e in self._entries.values())
            return max(0, int(self._total_bytes) - int(span_b))

    def evict_bytes(
        self,
        want: int,
        *,
        include_paged: bool = True,
        include_non_paged: bool = True,
        evictable_pools: set[int] | None = None,
    ) -> int:
        """Evict entries least recently used first until ``want`` bytes are
        freed or unpinned, and return actual non-paged OS bytes freed (paged
        LayerPageSpans are accounted by PagePool). Entries holding only spans
        outside ``evictable_pools`` (or excluded by ``include_paged`` /
        ``include_non_paged``) are skipped so trapped pools are not wiped."""
        want = int(want)
        if want <= 0 or (not include_paged and not include_non_paged):
            return 0
        os_freed = unpinned = n = 0
        victims: list[_PrefixEntry] = []
        with self._lock:
            while (
                self._entries
                and (
                    (os_freed if include_non_paged else 0)
                    + (unpinned if include_paged else 0)
                )
                < want
            ):
                victim_key = None
                victim_os = 0
                victim_elig_paged = 0
                for k, cand in self._entries.items():
                    all_span_b = int(_span_nbytes(cand.kv_snaps))
                    os_b = max(0, int(cand.nbytes) - all_span_b)
                    elig_p = 0
                    if include_paged and cand.kv_snaps:
                        elig_p = int(
                            _span_nbytes(
                                cand.kv_snaps, evictable_pools=evictable_pools
                            )
                        )
                    if (include_non_paged and os_b > 0) or (
                        include_paged
                        and (
                            elig_p > 0
                            if (
                                evictable_pools is not None
                                or not include_non_paged
                            )
                            else True
                        )
                    ):
                        victim_key = k
                        victim_os = os_b
                        victim_elig_paged = elig_p
                        break
                if victim_key is None:
                    break
                evicted = self._entries.pop(victim_key)
                self._total_bytes -= evicted.nbytes
                victims.append(evicted)
                os_freed += victim_os
                unpinned += victim_elig_paged
                n += 1
        for victim in victims:
            victim.release()
        if n:
            _log.info("APC prefix layer: evicted %d entries, %.2f GB, for "
                      "memory", n, (os_freed + unpinned) / 1e9)
        return os_freed

    def governor_evict(self, fraction: float) -> int:
        """Evict ``fraction`` of the bytes held, least recently used first,
        for the governor (``evict_bytes``). Returns the bytes freed."""
        fraction = min(1.0, max(0.0, float(fraction)))
        if fraction <= 0.0:
            return 0
        with self._lock:
            want = max(1, math.ceil(self._total_bytes * fraction))
        return self.evict_bytes(want)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def __repr__(self) -> str:
        with self._lock:
            lens = [len(e.token_ids) for e in self._entries.values()]
            n, nbytes = len(self._entries), self._total_bytes
        return (f"SpecPrefixCache(entries={n}, prefix_lens={lens}, "
                f"bytes={nbytes / 2**20:.1f}MB)")
