"""Owned speculative-decoding round helpers.

The round orchestration the owned engine needs, vendored from mlx-vlm's
speculative.{common,mtp} so the engine does not depend on mlx-vlm's private
speculative API (underscore-prefixed, unstable across versions). The drafter
model classes are still consumed from mlx-vlm by design, and the cache classes
come from gmlx.cache.kv_cache. Only the round logic is owned here.

Logic is a faithful copy (acceptance must stay token-identical to the validated
path); keep it in sync when mlx-vlm's round changes in a way we want to track.
"""
from __future__ import annotations

import importlib
import logging
import os
from dataclasses import dataclass
from typing import Any
from collections.abc import Callable

import mlx.core as mx
import mlx.nn as nn

from gmlx.cache.kv_append import release_ring
from gmlx.cache.kv_cache import (
    BatchRotatingKVCache,
    BufferedRotatingKVCache,
    CacheList,
    RotatingKVCache,
)
from .drafter_protocol import default_block_size, native_block_size

_log = logging.getLogger(__name__)

# Shared generation stream (the drafter model pins no stream of its own, so the
# round and verify forward run here; cross-stream deps are handled by MLX events).
# On a CPU default device the round loop stays on the default stream: a second
# CPU stream intermittently dies with a bus error in mlx's CPU gather mid
# _stochastic_walk on loaded hosts (hosted-CI runners), and CPU-only runs gain
# nothing from the split. GMLX_SPEC_STREAM=new / =default overrides either way.


def _generation_stream():
    mode = os.environ.get("GMLX_SPEC_STREAM", "").lower()
    dev = mx.default_device()
    if mode == "new":
        return mx.new_thread_local_stream(dev)
    if mode == "default" or dev == mx.Device(mx.cpu):
        return mx.default_stream(dev)
    return mx.new_thread_local_stream(dev)


generation_stream = _generation_stream()


# --- draft/target sampler RNG coupling -------------------------------------

def _rng_state() -> list[mx.array]:
    # The mlx.core.random stub does not type ``state``.
    return mx.random.state  # pyright: ignore[reportReturnType]


def _copy_rng_state() -> list[mx.array]:
    return [mx.array(state) for state in _rng_state()]


def _rng_state_is(state: list[mx.array] | None) -> bool:
    """Whether the thread's key is still ``state``, so nothing drew since."""
    if state is None:
        return False
    return all(bool(mx.array_equal(live, kept).item())
               for live, kept in zip(_rng_state(), state))


def _restore_rng_state(state: list[mx.array]) -> None:
    live = _rng_state()
    for i, value in enumerate(state):
        try:
            live[i] = value
        except TypeError:
            # mlx 0.32's state object takes no item assignment; the key
            # array it hands out is the live one and takes a slice write.
            live[i][:] = value


def _append_arrays(value: Any, arrays: list[mx.array]) -> None:
    if isinstance(value, mx.array):
        arrays.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            _append_arrays(item, arrays)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _append_arrays(item, arrays)


def _draft_sampler_state_arrays(draft_model: nn.Module) -> list[mx.array]:
    state_fn = getattr(draft_model, "draft_eval_state", None)
    if callable(state_fn):
        arrays: list[mx.array] = []
        _append_arrays(state_fn(), arrays)
        return arrays

    attrs = getattr(draft_model, "sampler_state_attrs", ("_seed_token",))
    if isinstance(attrs, str):
        attrs = (attrs,)

    arrays = []
    for attr in attrs:
        _append_arrays(getattr(draft_model, attr, None), arrays)
    return arrays


class _SpeculativeSamplerRNG:
    """Keep target and drafter sampler RNG streams independent."""

    def __init__(self, draft_model: nn.Module, *, enabled: bool):
        self.draft_model = draft_model
        self.enabled = bool(enabled)
        self._target_rng_state: list[mx.array] = (
            _copy_rng_state() if self.enabled else [])
        self._draft_rng_state: list[mx.array] = (
            _copy_rng_state() if self.enabled else [])

    def draft_call(self, fn: Callable, *args, **kwargs):
        if not self.enabled:
            result = fn(*args, **kwargs)
            arrays = []
            _append_arrays(result, arrays)
            arrays.extend(_draft_sampler_state_arrays(self.draft_model))
            if arrays:
                mx.async_eval(*arrays)
            return result

        self._target_rng_state = _copy_rng_state()
        _restore_rng_state(self._draft_rng_state)
        result = fn(*args, **kwargs)

        arrays = _draft_sampler_state_arrays(self.draft_model)
        arrays.extend(_rng_state())
        if arrays:
            mx.async_eval(*arrays)

        self._draft_rng_state = _copy_rng_state()
        _restore_rng_state(self._target_rng_state)
        return result

    def draft_tokens(self, fn: Callable, *args, **kwargs):
        if not self.enabled:
            result = fn(*args, **kwargs)
            arrays: list[mx.array] = []
            _append_arrays(result, arrays)
            if arrays:
                mx.async_eval(*arrays)
            return result

        self._target_rng_state = _copy_rng_state()
        _restore_rng_state(self._draft_rng_state)
        result = fn(*args, **kwargs)

        arrays = []
        _append_arrays(result, arrays)
        arrays.extend(_draft_sampler_state_arrays(self.draft_model))
        arrays.extend(_rng_state())
        if arrays:
            mx.async_eval(*arrays)

        self._draft_rng_state = _copy_rng_state()
        _restore_rng_state(self._target_rng_state)
        return result

    def target_sampled(self, *, sync_draft: bool = False) -> None:
        if self.enabled:
            self._target_rng_state = _copy_rng_state()
            if sync_draft:
                self._draft_rng_state = _copy_rng_state()


# --- round bookkeeping + block sizing --------------------------------------

def _record_speculative_round(
    draft_model: nn.Module, accepted: float, draft_count: int
) -> None:
    draft_model.accept_lens.append(accepted)
    if hasattr(draft_model, "draft_lens"):
        draft_model.draft_lens.append(int(draft_count))


def _drafter_block_ceiling(draft_model: nn.Module) -> int | None:
    if not getattr(draft_model, "cap_at_configured_depth", False):
        return None
    declared = native_block_size(draft_model.config)
    if declared is not None:
        return declared
    return int(getattr(draft_model, "_native_block_size",
                       draft_model.config.block_size))


def _warn_block_over_depth(draft_model: nn.Module, requested: int,
                           ceiling: int) -> None:
    if getattr(draft_model, "_depth_cap_warned", False):
        return
    draft_model._depth_cap_warned = True
    _log.warning(
        "draft block %d is deeper than this drafter can produce (%d); "
        "drafting %d token(s)/round",
        requested, ceiling, ceiling - 1)


def _resolve_block_total(draft_model: nn.Module, draft_block_size: int | None) -> int:
    """The block total for a run: the caller's depth, else the drafter's own
    default, clamped to the deepest block the drafter can produce."""
    requested = (int(draft_block_size) if draft_block_size is not None
                 else default_block_size(draft_model.config))
    ceiling = _drafter_block_ceiling(draft_model)
    if ceiling is None or requested <= ceiling:
        return requested
    if draft_block_size is not None:
        _warn_block_over_depth(draft_model, requested, ceiling)
    return ceiling


def _effective_mtp_block_size(
    requested_block_total: int,
    configured_block_total: int,
    accept_lens: list[int],
    remaining_budget: int,
) -> int:
    """Choose the MTP block size for the next round.

    Treat user-provided block sizes above the assistant's configured depth as a
    ceiling. Larger tails are useful only if the prefix reaches the configured
    depth often enough; otherwise each round pays extra autoregressive drafter
    forwards for tokens that cannot be accepted.
    """
    block_total = min(requested_block_total, remaining_budget)
    configured_block_total = min(configured_block_total, block_total)
    if block_total <= configured_block_total or configured_block_total <= 1:
        return block_total

    if len(accept_lens) < 8:
        return configured_block_total

    recent = accept_lens[-32:]
    configured_draft_count = configured_block_total - 1
    configured_prefix_hits = sum(
        1 for accepted in recent if accepted >= configured_draft_count
    )
    configured_prefix_hit_rate = configured_prefix_hits / len(recent)
    if configured_prefix_hit_rate < 0.65:
        return configured_block_total

    return block_total


def _mtp_next_block_size(
    draft_model: nn.Module,
    requested_block_total: int,
    configured_block_total: int,
    remaining_budget: int,
) -> int:
    budget = min(requested_block_total, remaining_budget)
    if getattr(draft_model, "cap_at_configured_depth", False):
        native = _drafter_block_ceiling(draft_model) or configured_block_total
        if requested_block_total > native:
            _warn_block_over_depth(draft_model, requested_block_total, native)
        return min(budget, native)
    if getattr(draft_model, "prefer_requested_block_size", False):
        return budget
    accept_lens: Any = draft_model.accept_lens
    return _effective_mtp_block_size(
        requested_block_total,
        configured_block_total,
        accept_lens,
        remaining_budget,
    )


# --- target cache + shared-KV plumbing -------------------------------------

def _buffer_mtp_target_cache(
    prompt_cache: list[Any],
    draft_model: nn.Module,
    draft_block_size: int | None,
    *,
    paged_fallback_only: bool = False,
) -> None:
    configured = int(getattr(draft_model.config, "block_size", draft_block_size or 1))
    requested = int(draft_block_size or configured)
    buffer_size = max(32, min(128, max(configured, requested) * 8))

    def buffer_entry(entry):
        if isinstance(entry, CacheList):
            entry.caches = tuple(buffer_entry(child) for child in entry.caches)
            return entry
        if getattr(entry, "is_paged_window", False):
            # Paged window caches trim in O(1) without BufferedRotatingKVCache
            # copies, and decode loops arm explicit_commit=True after prefill so
            # prefill chunks still slide front pages normally. If any row fell
            # back to plain RotatingKVCache during prefill OOM, upgrade that
            # dense fallback to BufferedRotatingKVCache for rollback support.
            targets = (
                getattr(entry, "rows", ())
                if getattr(entry, "is_paged_batch", False)
                else (entry,)
            )
            for row_c in targets:
                if getattr(row_c, "_dense_fallback", False):
                    d_r = getattr(row_c, "_dense", None)
                    if isinstance(d_r, BufferedRotatingKVCache):
                        d_r.buffer_size = max(d_r.buffer_size, buffer_size)
                    elif (
                        isinstance(d_r, RotatingKVCache)
                        and getattr(d_r, "keep", 0) == 0
                    ):
                        object.__setattr__(
                            row_c,
                            "_dense",
                            BufferedRotatingKVCache.from_cache(
                                d_r, buffer_size=buffer_size
                            ),
                        )
            return entry
        if paged_fallback_only:
            return entry
        if (isinstance(entry, BatchRotatingKVCache) and entry.keys is not None
                and int(entry.keys.shape[0]) == 1):
            # A warm batch of one row from the stock admission (an exact
            # hit merged into batch caches): the row's own sliding cache,
            # which buffers below and rolls back.
            entry = entry.extract(0)
        if isinstance(entry, BufferedRotatingKVCache):
            entry.buffer_size = max(entry.buffer_size, buffer_size)
        elif (
            isinstance(entry, RotatingKVCache)
            and getattr(entry, "keep", 0) == 0
        ):
            return BufferedRotatingKVCache.from_cache(
                entry, buffer_size=buffer_size
            )
        return entry

    for idx, entry in enumerate(prompt_cache):
        prompt_cache[idx] = buffer_entry(entry)


def _mtp_cache_offset(prompt_cache: list[Any]) -> Any:
    for cache_entry in prompt_cache:
        offset = getattr(cache_entry, "offset", None)
        if offset is not None:
            return offset
    for cache_entry in prompt_cache:
        idx = getattr(cache_entry, "_idx", None)
        if idx is not None:
            return idx
    return 0


def _mtp_cache_offset_max(prompt_cache: list[Any]) -> int:
    offset = _mtp_cache_offset(prompt_cache)
    return int(offset.max()) if isinstance(offset, mx.array) else int(offset)


def _mtp_draft_position(kv_valid_len: Any) -> Any:
    if isinstance(kv_valid_len, int):
        return max(kv_valid_len - 1, 0)
    if isinstance(kv_valid_len, mx.array):
        return mx.maximum(kv_valid_len.astype(mx.int32) - 1, 0)
    return mx.maximum(mx.array(kv_valid_len, dtype=mx.int32) - 1, 0)


def _has_state_attr(c: Any) -> bool:
    """Check whether ``c`` exposes ``state`` without invoking a ``@property``."""
    return c is not None and (
        hasattr(type(c), "state") or "state" in getattr(c, "__dict__", ())
    )


def _kvarn_cache_is_empty(k_cache: Any) -> bool:
    alloc_fn = getattr(k_cache, "_allocated", None)
    if callable(alloc_fn) and not alloc_fn():
        return True
    starts = getattr(k_cache, "starts", None)
    ends = getattr(k_cache, "ends", None)
    if starts is not None and ends is not None:
        return (
            len(starts) == 0
            or max(
                (max(0, int(e) - max(0, int(s))) for s, e in zip(starts, ends)),
                default=0,
            )
            <= 0
        )
    return int(getattr(k_cache, "offset", 0)) <= 0


def _unwrap_shared_kv_pair(
    kv: tuple,
) -> tuple[mx.array | None, mx.array | None]:
    K, V = kv
    k_cache = getattr(K, "cache", None)
    v_cache = getattr(V, "cache", None)
    if k_cache is not None and k_cache is v_cache:
        if getattr(k_cache, "kv_quant_scheme", None) == "kvarn":
            if _kvarn_cache_is_empty(k_cache):
                return None, None
            import mlx_kquant as kq

            km, vm = k_cache.materialize()
            if int(km.ndim) == 4 and int(km.shape[2]) <= 0:
                return None, None
            rk, rv = kq.kvarn_rotate(km), kq.kvarn_rotate(vm)
            if getattr(k_cache, "is_paged", False) or getattr(
                k_cache, "is_paged_kvarn", False
            ):
                mx.async_eval(rk, rv)
            return rk, rv
        if getattr(k_cache, "is_paged_batch", False):
            km, vm = k_cache._materialize_padded_kv(left_align=False)
            if km is not None and vm is not None:
                if isinstance(km, tuple) and isinstance(vm, tuple):
                    gs = int(getattr(k_cache, "group_size", 64) or 64)
                    bits = int(getattr(k_cache, "bits", 8) or 8)
                    return (
                        mx.dequantize(*km, group_size=gs, bits=bits),
                        mx.dequantize(*vm, group_size=gs, bits=bits),
                    )
                return km, vm
        elif _has_state_attr(k_cache):
            st = k_cache.state
            if (
                st is not None
                and len(st) >= 2
                and st[0] is not None
                and st[1] is not None
            ):
                sk, sv = st[0], st[1]
                if isinstance(sk, tuple) and isinstance(sv, tuple):
                    gs = int(getattr(k_cache, "group_size", 64) or 64)
                    bits = int(getattr(k_cache, "bits", 8) or 8)
                    return (
                        mx.dequantize(*sk, group_size=gs, bits=bits),
                        mx.dequantize(*sv, group_size=gs, bits=bits),
                    )
                return sk, sv
    if hasattr(K, "materialize"):
        K = K.materialize()
    if hasattr(V, "materialize"):
        V = V.materialize()
    if isinstance(K, tuple) and isinstance(V, tuple) and k_cache is not None:
        gs = int(getattr(k_cache, "group_size", 64) or 64)
        bits = int(getattr(k_cache, "bits", 8) or 8)
        K = mx.dequantize(*K, group_size=gs, bits=bits)
        V = mx.dequantize(*V, group_size=gs, bits=bits)
    return K, V


class _SharedKVSink(dict):
    """Dict passed to ``lm.model(..., shared_kv_sink=...)`` carrying whether
    the model already unwrapped and detached all paged/view entries."""

    __slots__ = ("detached",)

    def __init__(self) -> None:
        super().__init__()
        self.detached = False


def _is_kv_view(x: Any) -> bool:
    return hasattr(x, "materialize") or (
        hasattr(x, "cache") and hasattr(x, "side")
    )


def _left_align_kvarn_pair(k_cache: Any) -> tuple[mx.array | None, mx.array | None]:
    import mlx_kquant as kq

    starts = getattr(k_cache, "starts", None)
    ends = getattr(k_cache, "ends", None)
    if _kvarn_cache_is_empty(k_cache):
        return None, None

    km, vm = k_cache.materialize()
    if int(km.ndim) == 4 and int(km.shape[2]) <= 0:
        return None, None
    km, vm = kq.kvarn_rotate(km), kq.kvarn_rotate(vm)
    def _finish_pair(rk_out: mx.array, rv_out: mx.array) -> tuple[mx.array, mx.array]:
        if getattr(k_cache, "is_paged", False) or getattr(
            k_cache, "is_paged_kvarn", False
        ):
            mx.async_eval(rk_out, rv_out)
        return rk_out, rv_out

    if starts is None or ends is None or int(km.ndim) != 4:
        return _finish_pair(km, vm)
    b_sz = int(km.shape[0])
    if b_sz != len(starts) or b_sz != len(ends):
        return _finish_pair(km, vm)
    t_tot = int(km.shape[2])
    lens = [max(0, min(int(e), t_tot) - max(0, int(s))) for s, e in zip(starts, ends)]
    max_v = max(lens, default=0)
    if max_v <= 0:
        return None, None
    if all(int(s) == 0 and int(e) >= t_tot for s, e in zip(starts, ends)):
        return _finish_pair(km, vm)
    h, d = int(km.shape[1]), int(km.shape[3])
    rows_k: list[mx.array] = []
    rows_v: list[mx.array] = []
    for b, (s, e) in enumerate(zip(starts, ends)):
        s_i = max(0, min(int(s), t_tot))
        e_i = max(s_i, min(int(e), t_tot))
        v_len = e_i - s_i
        rk = km[b : b + 1, :, s_i:e_i, :]
        rv = vm[b : b + 1, :, s_i:e_i, :]
        if v_len < max_v:
            pad_r = max_v - v_len
            rk = mx.concatenate(
                [rk, mx.zeros((1, h, pad_r, d), dtype=km.dtype)], axis=2
            )
            rv = mx.concatenate(
                [rv, mx.zeros((1, h, pad_r, d), dtype=vm.dtype)], axis=2
            )
        rows_k.append(rk)
        rows_v.append(rv)
    return _finish_pair(
        rows_k[0] if len(rows_k) == 1 else mx.concatenate(rows_k, axis=0),
        rows_v[0] if len(rows_v) == 1 else mx.concatenate(rows_v, axis=0),
    )


def _dequant_if_packed_pair(
    km: Any, vm: Any, cache_obj: Any
) -> tuple[Any, Any]:
    if isinstance(km, tuple) and isinstance(vm, tuple) and cache_obj is not None:
        gs = int(getattr(cache_obj, "group_size", 64) or 64)
        bits = int(getattr(cache_obj, "bits", 8) or 8)
        return (
            mx.dequantize(*km, group_size=gs, bits=bits),
            mx.dequantize(*vm, group_size=gs, bits=bits),
        )
    return km, vm


def _align_shared_kv_states(
    shared_kv: dict,
    *,
    left_align: bool = False,
    left_padding: Any = None,
    kv_valid_len: Any = None,
    detach: bool = False,
) -> dict:
    """Materialize, optionally prefix-align per layer, and optionally detach
    shared K/V states for speculative drafters."""
    out: dict = {}
    detach_arrays: list[mx.array] = []
    norm_fn = None
    if left_align and (left_padding is not None or kv_valid_len is not None):
        norm_fn = _shared_kv_normalizer()
    if detach:
        from gmlx.cache.page_pool import owned_copy as _owned_copy
    else:
        _owned_copy = None

    for k, pair in shared_kv.items():
        K, V = pair
        fresh = False
        was_paged = False
        if (
            left_align
            and _is_kv_view(K)
            and getattr(getattr(K, "cache", None), "kv_quant_scheme", None) == "kvarn"
            and hasattr(K.cache, "starts")
        ):
            km, vm = _left_align_kvarn_pair(K.cache)
            if km is not None and vm is not None:
                if _owned_copy is not None:
                    detach_arrays.extend((km, vm))
                out[k] = (km, vm)
            continue
        if (
            left_align
            and _is_kv_view(K)
            and getattr(getattr(K, "cache", None), "is_paged_batch", False)
            and hasattr(K.cache, "_materialize_padded_kv")
        ):
            km, vm = K.cache._materialize_padded_kv(left_align=True)
            if km is not None and vm is not None:
                dk, dv = _dequant_if_packed_pair(km, vm, K.cache)
                if _owned_copy is not None and isinstance(dk, mx.array) and isinstance(dv, mx.array):
                    detach_arrays.extend((dk, dv))
                out[k] = (dk, dv)
                continue
        if _is_kv_view(K) or _is_kv_view(V):
            k_cache_v = getattr(K, "cache", None)
            is_kvarn_view = (
                getattr(k_cache_v, "kv_quant_scheme", None) == "kvarn"
            )
            K, V = _unwrap_shared_kv_pair((K, V))
            if K is None or V is None:
                continue
            was_paged = True
            fresh = is_kvarn_view
        if norm_fn is not None and not was_paged:
            if kv_valid_len is not None and K.ndim == 4 and int(K.shape[-2]) > 0:
                inferred_lp = (
                    mx.maximum(0, int(K.shape[-2]) - kv_valid_len)
                    if isinstance(kv_valid_len, mx.array)
                    else max(0, int(K.shape[-2]) - int(kv_valid_len))
                )
                if left_padding is not None:
                    if isinstance(left_padding, mx.array) or isinstance(
                        inferred_lp, mx.array
                    ):
                        lp_arr = (
                            left_padding
                            if isinstance(left_padding, mx.array)
                            else mx.array(left_padding, dtype=mx.int32)
                        )
                        layer_lp = mx.minimum(lp_arr, inferred_lp)
                    else:
                        layer_lp = min(int(left_padding), int(inferred_lp))
                elif int(K.shape[0]) == 1:
                    layer_lp = 0
                else:
                    layer_lp = inferred_lp
                orig_k, orig_v = K, V
                K = norm_fn(K, kv_valid_len, layer_lp)
                V = norm_fn(V, kv_valid_len, layer_lp)
                fresh = K is not orig_k and V is not orig_v
            elif left_padding is not None:
                lp_arr = (
                    left_padding
                    if isinstance(left_padding, mx.array)
                    else mx.array(left_padding, dtype=mx.int32)
                )
                vlen = mx.maximum(0, int(K.shape[-2]) - mx.maximum(0, lp_arr))
                orig_k, orig_v = K, V
                K = norm_fn(K, vlen, lp_arr)
                V = norm_fn(V, vlen, lp_arr)
                fresh = K is not orig_k and V is not orig_v
        if _owned_copy is not None:
            if not fresh:
                K = _owned_copy(K)
                V = _owned_copy(V)
            detach_arrays.append(K)
            detach_arrays.append(V)
        out[k] = (K, V)
    if detach_arrays:
        mx.async_eval(*detach_arrays)
    return out


def _slice_shared_kv_batch(
    shared_kv_states: dict,
    rejected_global: int,
    accepted_list: list[int],
    max_a: int,
    *,
    already_rolled_back: bool = True,
    pre_filter_positions: list[int] | None = None,
    prefix_align: bool = False,
    keep_mx: mx.array | None = None,
) -> dict:
    """Slice and per-row tail-zero shared_kv after batched reject.

    When an entry holds a live PagedKVView after rollback, materialize() already
    reads the rolled-back layout, so skip double-slicing and right-side masking
    that would erase newest valid tokens on shorter rows. When ``prefix_align``
    is True with ``pre_filter_positions``, each dense layer is normalized to
    column 0 using its own width so wrapped sliding windows and full layers
    align. If ``keep_mx`` is given, dense rows are filtered after alignment
    while live post-filter PagedKVViews are left at their current batch width.
    """
    next_shared_kv = {}
    norm_fn = (
        _shared_kv_normalizer() if (prefix_align and pre_filter_positions) else None
    )
    pre_filter_valid_mx = (
        mx.array(pre_filter_positions, dtype=mx.int32)
        if norm_fn is not None and pre_filter_positions is not None
        else None
    )
    view_is_current = already_rolled_back or (
        rejected_global <= 0 and not any(a < max_a for a in accepted_list)
    )
    for k, kv in shared_kv_states.items():
        K, V = kv
        k_cache = getattr(K, "cache", None) if _is_kv_view(K) else None
        v_cache = getattr(V, "cache", None) if _is_kv_view(V) else None
        is_live_view = k_cache is not None or v_cache is not None
        if is_live_view and prefix_align and view_is_current:
            if (
                getattr(k_cache, "kv_quant_scheme", None) == "kvarn"
                and hasattr(k_cache, "starts")
            ):
                km, vm = _left_align_kvarn_pair(k_cache)
                if km is not None and vm is not None:
                    next_shared_kv[k] = (km, vm)
                continue
            if getattr(k_cache, "is_paged_batch", False) and hasattr(
                k_cache, "_materialize_padded_kv"
            ):
                km, vm = k_cache._materialize_padded_kv(left_align=True)
                if km is not None and vm is not None:
                    next_shared_kv[k] = _dequant_if_packed_pair(km, vm, k_cache)
                    continue
            uk, uv = _unwrap_shared_kv_pair(kv)
            if uk is not None and uv is not None:
                next_shared_kv[k] = (uk, uv)
            continue
        if is_live_view:
            K, V = _unwrap_shared_kv_pair(kv)
            if K is None or V is None:
                continue
        else:
            if hasattr(K, "materialize"):
                K = K.materialize()
            if hasattr(V, "materialize"):
                V = V.materialize()
        if is_live_view and view_is_current:
            next_shared_kv[k] = (K, V)
            continue
        valid = K.shape[-2] - rejected_global
        if valid >= K.shape[-2]:
            K_next, V_next = K, V
        elif valid <= 0:
            K_next = K[..., :1, :]
            V_next = V[..., :1, :]
        else:
            K_next = K[..., :valid, :]
            V_next = V[..., :valid, :]
        if any(a < max_a for a in accepted_list):
            mask_rows = mx.arange(K_next.shape[-2])
            keep_lens = mx.array(
                [valid - max_a + a for a in accepted_list], dtype=mx.int32
            )
            keep_mask = mask_rows[None, :] < keep_lens[:, None]
            keep_f = keep_mask.astype(K_next.dtype)[:, None, :, None]
            K_next = K_next * keep_f
            V_next = V_next * keep_f
            keep_end = mx.minimum(keep_lens, int(K_next.shape[-2]))
        else:
            keep_end = (
                mx.full(
                    (len(pre_filter_positions),),
                    int(K_next.shape[-2]),
                    dtype=mx.int32,
                )
                if pre_filter_positions is not None
                else None
            )
        if (
            norm_fn is not None
            and pre_filter_valid_mx is not None
            and keep_end is not None
            and K_next.ndim == 4
            and int(K_next.shape[-2]) > 0
        ):
            layer_lp = mx.maximum(0, keep_end - pre_filter_valid_mx)
            K_next = norm_fn(K_next, pre_filter_valid_mx, layer_lp)
            V_next = norm_fn(V_next, pre_filter_valid_mx, layer_lp)
        if keep_mx is not None:
            K_next = K_next[keep_mx]
            V_next = V_next[keep_mx]
        next_shared_kv[k] = (K_next, V_next)
    return next_shared_kv


def _slice_shared_kv_after_reject(
    shared_kv_states: dict,
    rejected: int,
    *,
    already_rolled_back: bool = False,
) -> dict:
    if rejected <= 0:
        if any(_is_kv_view(kv[0]) or _is_kv_view(kv[1]) for kv in shared_kv_states.values()):
            out_r = {}
            for k, kv in shared_kv_states.items():
                uk, uv = _unwrap_shared_kv_pair(kv)
                if uk is not None and uv is not None:
                    out_r[k] = (uk, uv)
            return out_r
        return shared_kv_states

    next_shared_kv = {}
    for k, kv in shared_kv_states.items():
        is_live_view = _is_kv_view(kv[0]) or _is_kv_view(kv[1])
        K, V = _unwrap_shared_kv_pair(kv)
        if K is None or V is None:
            continue
        if is_live_view and already_rolled_back:
            next_shared_kv[k] = (K, V)
            continue
        # rejected >= 1 here (early return above), so valid < K.shape[-2] always.
        valid = K.shape[-2] - rejected
        if valid <= 0:
            next_shared_kv[k] = (K[..., :1, :], V[..., :1, :])
        else:
            next_shared_kv[k] = (K[..., :valid, :], V[..., :valid, :])
    return next_shared_kv


# --- verify forward over the draft block -----------------------------------

# One-shot note naming the verify branch the target resolves to (hook vs plain
# forward), opt in with GMLX_MTP_DEBUG=1. The branch decides the verify
# Attention shape (hook path: target_verify per-token/folded; plain forward:
# one standard causal call) and whether gdn_states reach rollback -- exactly
# the facts a perf/parity investigation needs pinned first.
_VERIFY_BRANCH_NOTED: set = set()


def _note_verify_branch(branch: str, lm) -> None:
    import os
    import sys
    if os.environ.get("GMLX_MTP_DEBUG", "") not in ("1", "true", "TRUE"):
        return
    key = (branch, type(lm).__name__)
    if key in _VERIFY_BRANCH_NOTED:
        return
    _VERIFY_BRANCH_NOTED.add(key)
    print(f"[mtp] verify branch: {branch} (lm={type(lm).__name__})",
          file=sys.stderr, flush=True)


@dataclass
class _MTPVerifyResult:
    hidden: mx.array
    shared_kv_states: dict
    target_tokens: mx.array | None = None
    gdn_states: list | None = None
    # Head output the forward already produced; the walk samples from it
    # instead of projecting the hidden a second time.
    logits: mx.array | None = None


def _mtp_draft_hidden(lm: nn.Module, hidden: mx.array) -> mx.array:
    prepare: Callable[..., Any] | None = getattr(lm, "speculative_draft_hidden", None)
    return prepare(hidden) if callable(prepare) else hidden


def _can_reread_shared_kv(lm: nn.Module, prompt_cache: list[Any]) -> bool:
    """True when ``_mtp_shared_kv_from_prompt_cache`` can read shared K/V
    directly from ``prompt_cache`` after rollback."""
    model = getattr(lm, "model", None)
    layers = getattr(model, "layers", [])
    n_cache = len(prompt_cache)
    if n_cache <= 0:
        return False
    first_shared = getattr(model, "first_kv_shared_layer_idx", None)
    if n_cache != len(layers) and not (
        isinstance(first_shared, int)
        and 0 < first_shared <= len(layers)
        and n_cache == first_shared
    ):
        return False
    return any(
        (
            _has_state_attr(c)
            or (
                getattr(c, "kv_quant_scheme", None) == "kvarn"
                and callable(getattr(c, "materialize", None))
            )
        )
        and getattr(layer, "layer_type", None) is not None
        for layer, c in zip(layers[:n_cache], prompt_cache)
    )


def _shared_kv_normalizer() -> Callable:
    """The Gemma 4 drafter's own front-alignment of one shared-KV tensor."""
    return importlib.import_module(
        "gmlx._vendor.mlx_vlm.speculative.drafters.gemma4_assistant.masks"
    )._normalize_shared_kv_tensor


def _mtp_shared_kv_from_prompt_cache(
    lm: nn.Module,
    prompt_cache: list[Any],
    *,
    prefix_align_paged_batch: bool = False,
) -> dict:
    model = getattr(lm, "model", None)
    layers = getattr(model, "layers", [])
    n_cache = len(prompt_cache)
    first_shared = getattr(model, "first_kv_shared_layer_idx", None)
    if n_cache != len(layers) and not (
        isinstance(first_shared, int)
        and 0 < first_shared <= len(layers)
        and n_cache == first_shared
    ):
        return {}
    shared_kv_states = {}
    for layer, layer_cache in reversed(list(zip(layers[:n_cache], prompt_cache))):
        lt = getattr(layer, "layer_type", None)
        if lt is None or lt in shared_kv_states:
            continue
        if getattr(layer_cache, "kv_quant_scheme", None) == "kvarn":
            alloc_fn = getattr(layer_cache, "_allocated", None)
            if (
                callable(getattr(layer_cache, "materialize", None))
                and (not callable(alloc_fn) or alloc_fn())
            ):
                if hasattr(layer_cache, "starts") and prefix_align_paged_batch:
                    keys, values = _left_align_kvarn_pair(layer_cache)
                    if keys is None or values is None:
                        continue
                else:
                    starts_c = getattr(layer_cache, "starts", None)
                    ends_c = getattr(layer_cache, "ends", None)
                    if starts_c is not None and ends_c is not None:
                        if (
                            max(
                                (
                                    max(0, int(e) - max(0, int(s)))
                                    for s, e in zip(starts_c, ends_c)
                                ),
                                default=0,
                            )
                            <= 0
                        ):
                            continue
                    elif int(getattr(layer_cache, "offset", 0)) <= 0:
                        continue
                    import mlx_kquant as kq

                    km, vm = layer_cache.materialize()
                    if int(km.shape[2]) <= 0:
                        continue
                    keys, values = kq.kvarn_rotate(km), kq.kvarn_rotate(vm)
                    if getattr(layer_cache, "is_paged", False) or getattr(
                        layer_cache, "is_paged_kvarn", False
                    ):
                        mx.async_eval(keys, values)
                shared_kv_states[lt] = (keys, values)
            continue
        if not _has_state_attr(layer_cache):
            continue
        # Handing layer_cache.state to the drafter creates a live alias;
        # release rotating-ring ownership so the next 1-token append copies
        # rather than overwriting the drafter's view in place.
        release_ring(layer_cache)
        if getattr(layer_cache, "is_paged_batch", False):
            rows = layer_cache.rows
            if len(rows) == 1 and not getattr(rows[0], "_dense_fallback", False):
                st0 = rows[0].state
                keys, values = (
                    st0[:2] if st0 is not None and len(st0) >= 2 else (None, None)
                )
            elif prefix_align_paged_batch:
                keys, values = layer_cache._materialize_padded_kv(left_align=True)
            else:
                keys, values = layer_cache._materialize_padded_kv()
            if keys is None or values is None:
                continue
            if isinstance(keys, tuple) and isinstance(values, tuple):
                gs = int(getattr(layer_cache, "group_size", 64))
                bits = int(getattr(layer_cache, "bits", 8))
                keys = mx.dequantize(*keys, group_size=gs, bits=bits)
                values = mx.dequantize(*values, group_size=gs, bits=bits)
            shared_kv_states[lt] = (keys, values)
            continue
        state = layer_cache.state
        if state is None or len(state) < 2:
            continue
        keys, values = state[:2]
        if keys is None or values is None:
            continue
        if isinstance(keys, tuple) and isinstance(values, tuple):
            gs = int(getattr(layer_cache, "group_size", 64))
            bits = int(getattr(layer_cache, "bits", 8))
            keys = mx.dequantize(*keys, group_size=gs, bits=bits)
            values = mx.dequantize(*values, group_size=gs, bits=bits)
        if (
            isinstance(layer_cache, RotatingKVCache)
            and not isinstance(layer_cache, BufferedRotatingKVCache)
            and not (
                getattr(layer_cache, "is_paged_window", False)
                and not getattr(layer_cache, "_dense_fallback", False)
            )
            and hasattr(layer_cache, "_temporal_order")
        ):
            keys = layer_cache._temporal_order(keys)
            values = layer_cache._temporal_order(values)
        elif hasattr(layer_cache, "rotated") and hasattr(layer_cache, "_idx"):
            # BatchRotatingKVCache does not subclass RotatingKVCache and its
            # .state returns ring-ordered buffers without rolling.
            idx = int(layer_cache._idx)
            if getattr(layer_cache, "rotated", False):
                if idx != int(keys.shape[2]):
                    keys = mx.roll(keys, -idx, axis=2)
                    values = mx.roll(values, -idx, axis=2)
            elif idx < int(keys.shape[2]):
                keys = keys[..., :idx, :]
                values = values[..., :idx, :]
        if prefix_align_paged_batch and hasattr(layer_cache, "left_padding"):
            # Mixed paged + dense batch: normalize dense batch layers using
            # each layer's own left_padding and offset so every layer type
            # enters set_shared_kv(..., left_padding=None) prefix-aligned.
            front_align = _shared_kv_normalizer()
            lp_c = layer_cache.left_padding
            off_c = getattr(layer_cache, "offset", None)
            if off_c is None:
                lp_arr_c = (
                    lp_c
                    if isinstance(lp_c, mx.array)
                    else mx.array(lp_c, dtype=mx.int32)
                )
                off_c = mx.maximum(0, int(keys.shape[2]) - mx.maximum(0, lp_arr_c))
            keys = front_align(keys, off_c, lp_c)
            values = front_align(values, off_c, lp_c)
        shared_kv_states[lt] = (keys, values)
    return shared_kv_states


def _mtp_verify_without_logits(
    lm: nn.Module,
    verify_input: mx.array,
    prompt_cache: list[Any],
    *,
    need_shared_kv: bool = True,
    **fwd_kw: Any,
) -> _MTPVerifyResult | None:
    verify_hidden: Callable[..., Any] | None = getattr(
        lm, "speculative_verify_hidden", None)
    if callable(verify_hidden):
        _note_verify_branch("hook:speculative_verify_hidden", lm)
        result = verify_hidden(verify_input, prompt_cache, **fwd_kw)
        if isinstance(result, tuple):
            if len(result) == 3:
                hidden, shared_kv_states, gdn_states = result
            elif len(result) == 2:
                hidden, shared_kv_states = result
                gdn_states = None
            else:
                raise ValueError(
                    "speculative_verify_hidden() must return "
                    "(hidden, shared_kv_states) or "
                    "(hidden, shared_kv_states, gdn_states)."
                )
        else:
            hidden = result
            shared_kv_states = {}
            gdn_states = None
        return _MTPVerifyResult(
            hidden=hidden,
            shared_kv_states=shared_kv_states or {},
            gdn_states=gdn_states,
        )

    if not need_shared_kv and not fwd_kw:
        _note_verify_branch("inner-model-forward", lm)
        try:
            hidden = lm.model(
                verify_input, cache=prompt_cache, skip_final_norm=True
            )
        except TypeError:
            return None
        return _MTPVerifyResult(hidden=hidden, shared_kv_states={})

    layers = getattr(getattr(lm, "model", None), "layers", [])
    has_kvarn_layer = any(
        getattr(c, "kv_quant_scheme", None) == "kvarn" for c in prompt_cache
    )
    if len(prompt_cache) == len(layers) and not has_kvarn_layer:
        _note_verify_branch("inner-model-forward", lm)
        hidden = lm.model(verify_input, cache=prompt_cache, skip_final_norm=True)
        shared_kv_states = _mtp_shared_kv_from_prompt_cache(lm, prompt_cache)
        if shared_kv_states:
            if any(
                getattr(c, "is_paged", False) or getattr(c, "is_paged_batch", False)
                for c in prompt_cache
            ):
                from gmlx.cache.page_pool import owned_copy

                detached_arrs: list[mx.array] = []
                detached_map: dict[Any, tuple[mx.array, mx.array]] = {}
                for k_lt, (sk, sv) in shared_kv_states.items():
                    dk, dv = owned_copy(sk), owned_copy(sv)
                    detached_map[k_lt] = (dk, dv)
                    detached_arrs.extend((dk, dv))
                if detached_arrs:
                    mx.async_eval(*detached_arrs)
                shared_kv_states = detached_map
        # Never re-run lm.model(..., cache=prompt_cache) after mutating
        # prompt_cache above; return whatever shared_kv_states were extracted.
        return _MTPVerifyResult(hidden=hidden, shared_kv_states=shared_kv_states)

    shared_kv_sink: dict = _SharedKVSink()
    hidden = lm.model(
        verify_input,
        cache=prompt_cache,
        shared_kv_sink=shared_kv_sink,
        skip_final_norm=True,
    )
    if shared_kv_sink:
        has_views = any(
            _is_kv_view(kv[0]) or _is_kv_view(kv[1])
            for kv in shared_kv_sink.values()
        )
        already_detached = bool(getattr(shared_kv_sink, "detached", False))
        has_paged = any(
            getattr(c, "is_paged", False) or getattr(c, "is_paged_batch", False)
            for c in prompt_cache
        )
        if has_views or (has_paged and not already_detached):
            from gmlx.cache.page_pool import owned_copy

            detached_arrs_s: list[mx.array] = []
            detached_sink: dict[Any, Any] = {}
            for k_lt, (sk, sv) in shared_kv_sink.items():
                was_view = _is_kv_view(sk) or _is_kv_view(sv)
                k_cache = getattr(sk, "cache", None) if was_view else None
                already_fresh = bool(
                    was_view
                    and getattr(k_cache, "kv_quant_scheme", None) == "kvarn"
                )
                if was_view:
                    sk, sv = _unwrap_shared_kv_pair((sk, sv))
                    if sk is None or sv is None:
                        continue
                if isinstance(sk, mx.array) and isinstance(sv, mx.array):
                    dk = sk if already_fresh else owned_copy(sk)
                    dv = sv if already_fresh else owned_copy(sv)
                    detached_sink[k_lt] = (dk, dv)
                    detached_arrs_s.extend((dk, dv))
                elif isinstance(sk, tuple) and isinstance(sv, tuple):
                    dk = tuple(
                        (a if already_fresh else owned_copy(a))
                        if isinstance(a, mx.array)
                        else a
                        for a in sk
                    )
                    dv = tuple(
                        (a if already_fresh else owned_copy(a))
                        if isinstance(a, mx.array)
                        else a
                        for a in sv
                    )
                    detached_sink[k_lt] = (dk, dv)
                    detached_arrs_s.extend(
                        a for a in (*dk, *dv) if isinstance(a, mx.array)
                    )
                else:
                    detached_sink[k_lt] = (sk, sv)
            if detached_arrs_s:
                mx.async_eval(*detached_arrs_s)
            shared_kv_sink = detached_sink
    return _MTPVerifyResult(hidden=hidden, shared_kv_states=shared_kv_sink)


def _mtp_verify_with_model_method(
    lm: nn.Module,
    verify_input: mx.array,
    prompt_cache: list[Any],
    sampler: Callable[[mx.array], mx.array],
    **fwd_kw: Any,
) -> _MTPVerifyResult | None:
    verify_logits = getattr(lm, "speculative_verify_logits", None)
    if not callable(verify_logits):
        return None

    _note_verify_branch("hook:speculative_verify_logits", lm)
    result = verify_logits(verify_input, prompt_cache, sampler, **fwd_kw)
    if not isinstance(result, tuple) or len(result) != 4:
        raise ValueError(
            "speculative_verify_logits() must return "
            "(hidden, shared_kv_states, gdn_states, target_tokens)."
        )

    hidden, shared_kv_states, gdn_states, target_tokens = result
    return _MTPVerifyResult(
        hidden=hidden,
        shared_kv_states=shared_kv_states or {},
        target_tokens=target_tokens,
        gdn_states=gdn_states,
    )


def _mtp_verify_target(
    lm: nn.Module,
    verify_input: mx.array,
    prompt_cache: list[Any],
    sampler: Callable[[mx.array], mx.array],
    *,
    sample_target_tokens: bool = True,
    rope_deltas: mx.array | None = None,
    need_shared_kv: bool = True,
) -> _MTPVerifyResult:
    # The rounds loop owns each row's mrope delta. Targets without deltas
    # never get the kwarg, so their hooks keep the two-argument form.
    fwd_kw = {} if rope_deltas is None else {"rope_deltas": rope_deltas}
    if sample_target_tokens:
        argmax_from_hidden: Callable[..., Any] | None = getattr(
            lm, "speculative_argmax_from_hidden", None)
        if callable(argmax_from_hidden):
            result = _mtp_verify_without_logits(
                lm,
                verify_input,
                prompt_cache,
                need_shared_kv=need_shared_kv,
                **fwd_kw,
            )
            if result is not None:
                target_tokens = argmax_from_hidden(result.hidden)
                if target_tokens is not None:
                    result.target_tokens = target_tokens
                    return result

        result = _mtp_verify_with_model_method(
            lm, verify_input, prompt_cache, sampler, **fwd_kw)
        if result is not None:
            return result

    if hasattr(lm, "speculative_logits_from_hidden"):
        result = _mtp_verify_without_logits(
            lm,
            verify_input,
            prompt_cache,
            need_shared_kv=need_shared_kv,
            **fwd_kw,
        )
        if result is not None:
            return result

    _note_verify_branch("plain-forward", lm)
    verify_out = lm(
        verify_input,
        cache=prompt_cache,
        return_hidden=True,
        return_shared_kv=need_shared_kv,
        **fwd_kw,
    )
    return _MTPVerifyResult(
        hidden=verify_out.hidden_states[-1],
        shared_kv_states=verify_out.shared_kv_states or {},
        # Greedy callers pass sampler=None; argmax instead of calling None
        # (mirrors the hooked path in speculative.py).
        target_tokens=(mx.argmax(verify_out.logits, axis=-1)
                       if sampler is None else sampler(verify_out.logits)),
        gdn_states=verify_out.gdn_states,
        # A grammar-constrained walk samples from these instead.
        logits=verify_out.logits,
    )
