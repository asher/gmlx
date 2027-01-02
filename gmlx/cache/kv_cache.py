# SPDX-License-Identifier: MIT AND Apache-2.0
# Copyright (c) 2026 Asher Feldman
# Portions copyright (c) 2025 Prince Canuma (mlx-vlm, MIT)
# Portions copyright (c) 2023-2024 Apple Inc. (mlx-lm, MIT)
# The MTP undo log of the rotating classes is ported from omlx
# patches/mlx_lm_mtp/cache_rollback.py (Apache-2.0; see licenses/omlx-LICENSE).
# Vendored from mlx-vlm 0.7.3, mlx_vlm/models/cache.py.
# Source sha256: cf39d3de8c2014fcb5e919ebf33b9e2bf506925aa3d6a979cd28e871c275800b
"""mlx-vlm 0.7.3 KV cache classes, owned by gmlx.

All of ``mlx_vlm/models/cache.py``: every cache class, ``_BaseCache``,
``CacheMemory`` and the module helpers. It imports nothing beyond mlx,
the standard library, its sibling ``attention`` to record decode mask
starts, its sibling ``kv_append`` for the append and regrow of the
growing caches, and its sibling ``host_rows`` for the host copies of a
rotating batch cache's rows. Edits to the upstream file: comments are
ASCII, and each gmlx change carries a comment where it sits.
"""

import os
import threading
from dataclasses import dataclass, replace
from math import ceil
from typing import Any, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map, tree_reduce

from gmlx import mlx_guards

# gmlx: the host copies of a batch cache's rows; see gmlx/cache/host_rows.py.
from .host_rows import (HostRow, host_row, int_rows, set_host_row, shift_host_row,
                        sub_rows)
# gmlx: in-place append and the capacity grid; see gmlx/cache/kv_append.py.
from .kv_append import (INPLACE, _kq, grid_capacity, grow, grow_levers,
                        kv_write, mark_fresh, mark_ring_own, release,
                        release_ring, ring_owned)


def should_quantize_kv_layer(layer_idx: int, num_layers: int) -> bool:
    """Whether layer ``layer_idx`` should use a quantized KV cache.

    Live batch generation (``_make_cache``), stream quantize, and APC warm
    restore must share this policy so continuous-batching ``extend`` always
    joins same-typed peers.

    For deep stacks (``num_layers > 2``) the last full-attention layer stays
    unquantized, since it is sensitive to quantization (see gemma-4-class models).
    Shallow stacks (``num_layers <= 2``) quantize every layer when kv-bits is on.
    """
    if num_layers <= 2:
        return True
    return layer_idx < num_layers - 1


def refuses_padded_merge(c) -> bool:
    """Whether cache ``c``, a class or an instance, carries the refusal
    members of gmlx.cache.refusals: its rows keep state a padded batch row
    drops, so its merge must be its own. A ``to_batch`` bound on the
    instance counts as one set on the class."""
    from .refusals import keeps_own_rows

    return (keeps_own_rows(c)
            or bool(getattr(c, "preserve_auxiliary_kv_state", False)))


def check_padded_merge(cls, caches) -> None:
    """Raise TypeError if ``cls`` or an entry of ``caches`` refuses the
    padded merge of KVCache and RotatingKVCache (refuses_padded_merge).

    A class that inherits that merge would land in a padded batch that
    holds keys and values only, and its layer would decode the joined rows
    without the rest of their state. Such a class defines its own merge
    (gmlx.cache.row_batch); one that does not fails here instead of
    decoding other tokens."""
    for c in (cls, *caches):
        if refuses_padded_merge(c):
            name = (c if isinstance(c, type) else type(c)).__name__
            raise TypeError(
                f"{name} keeps state a padded batch row drops and has no "
                "merge of its own")


def opts_out_of_kv_quant(c) -> bool:
    """Whether a stack entry declares ``kv_quant_unsupported``, itself or
    through a member of a cache list or tuple. The KV policy holds such a
    layer fp16 whole (``kv_policy._classify``)."""
    if getattr(c, "kv_quant_unsupported", False):
        return True
    inner = c if isinstance(c, tuple) else getattr(c, "caches", None)
    return (isinstance(inner, (tuple, list))
            and any(opts_out_of_kv_quant(m) for m in inner))


def kv_policy_flags(caches) -> list[bool]:
    """``should_quantize_kv_layer`` for each entry of a cache stack. An
    entry that sets ``kv_policy_exempt`` (a side cache past the trunk, such
    as Granite Switch's router lanes) never quantizes and does not count,
    so the last real layer keeps the policy's plain slot. An entry that
    opts out (``opts_out_of_kv_quant``) counts, as the policy counts it,
    and never quantizes: the batch constructor builds it fp16 while the
    plain layers beside it quantize."""
    exempt = [bool(getattr(c, "kv_policy_exempt", False)) for c in caches]
    n = len(exempt) - sum(exempt)
    out, i = [], 0
    for c, e in zip(caches, exempt):
        if e:
            out.append(False)
            continue
        out.append(should_quantize_kv_layer(i, n)
                   and not opts_out_of_kv_quant(c))
        i += 1
    return out


def create_causal_mask(
    N: int,
    offset: int = 0,
    window_size: Optional[int] = None,
    right_padding: Optional[mx.array] = None,
    left_padding: Optional[mx.array] = None,
):
    rinds = mx.arange(offset + N)
    linds = mx.arange(offset, offset + N) if offset else rinds
    linds = linds[:, None]
    rinds = rinds[None]
    mask = linds >= rinds
    if window_size is not None:
        mask = mask & (linds < rinds + window_size)
    if right_padding is not None:
        mask = mask & (rinds < mx.expand_dims((offset + N) - right_padding, (1, 2, 3)))
    if left_padding is not None:
        mask = mask & (mx.expand_dims(left_padding, (1, 2, 3)) <= rinds)
    return mask


def is_plain_kv_cache(c: Any) -> bool:
    """Whether ``c`` is a plain single-row KV cache (``KVCache`` or a
    subclass opting in via ``is_plain_kv``)."""
    return type(c) is KVCache or bool(getattr(c, "is_plain_kv", False))


def is_truncatable_kv_layer(c: Any) -> bool:
    """True when ``c`` can be faithfully truncated to a shorter prefix length
    (plain K/V caches and positional KVCache subclasses whose ``state`` slices
    all per-token streams in lockstep with ``offset``)."""
    if getattr(c, "window_size", None) is not None:
        return False
    if is_plain_kv_cache(c) or bool(getattr(c, "plain_kv", False)):
        return True
    return isinstance(c, KVCache) and bool(
        getattr(c, "preserve_auxiliary_kv_state", False)
    )


_PLAIN_KV_POLICY_FLAGS = (
    "kv_quant_unsupported",
    "kv_policy_exempt",
    "_kvarn_refused",
)

_AUX_ONLY_POLICY_FLAGS = (
    "preserve_auxiliary_kv_state",
    "dense_lift",
)

_POLICY_FLAG_ATTRS = _PLAIN_KV_POLICY_FLAGS + _AUX_ONLY_POLICY_FLAGS


def _is_plain_kv_or_quant_target(dst: Any) -> bool:
    """True for stock plain/rotating/quantized KV classes that do not hold
    auxiliary streams and must never receive ``dense_lift`` or
    ``preserve_auxiliary_kv_state`` (which ``KVCache.merge`` refuses)."""
    return type(dst) in (
        KVCache,
        BatchKVCache,
        RotatingKVCache,
        BatchRotatingKVCache,
        BufferedRotatingKVCache,
        QuantizedKVCache,
        BatchQuantizedKVCache,
    )


def _copy_policy_flags(dst: Any, src: Any) -> Any:
    """Copy truthy per-layer policy flags without polluting vars(dst) with
    default-False entries or stamping auxiliary-only flags onto plain KV rows."""
    if dst is None or src is None:
        return dst
    dst_cls = type(dst)
    flags = (
        _PLAIN_KV_POLICY_FLAGS
        if _is_plain_kv_or_quant_target(dst)
        else _POLICY_FLAG_ATTRS
    )
    for attr in flags:
        if getattr(src, attr, False) and not getattr(dst_cls, attr, False):
            object.__setattr__(dst, attr, True)
    return dst


def _collect_cache_ids(obj: Any, seen: set[int]) -> None:
    if obj is None:
        return
    oid = id(obj)
    if oid in seen:
        return
    if callable(getattr(obj, "release", None)):
        seen.add(oid)
        lease = getattr(obj, "_lease", None)
        if lease is not None:
            seen.add(id(lease))
        leases = getattr(obj, "leases", None)
        if isinstance(leases, (list, tuple)):
            for ls in leases:
                if ls is not None:
                    seen.add(id(ls))
        for attr in ("caches", "rows"):
            nested = getattr(obj, attr, None)
            if isinstance(nested, (list, tuple)):
                for item in nested:
                    _collect_cache_ids(item, seen)
        return
    if isinstance(obj, (list, tuple)):
        seen.add(oid)
        for item in obj:
            _collect_cache_ids(item, seen)
        return
    for attr in ("caches", "rows"):
        inner = getattr(obj, attr, None)
        if isinstance(inner, (list, tuple)):
            seen.add(oid)
            for item in inner:
                _collect_cache_ids(item, seen)


def release_prompt_cache(
    caches: Any, *, exclude: Any = None, _seen: set[int] | None = None
) -> None:
    """Release any pool leases held by ``caches``. Idempotent and a fast
    no-op on dense caches. Objects reachable from ``exclude`` are skipped."""
    if caches is None or caches is exclude:
        return
    seen = _seen
    if exclude is not None:
        if seen is None:
            seen = set()
        _collect_cache_ids(exclude, seen)
    rel = getattr(caches, "release", None)
    if callable(rel):
        cid = id(caches)
        lease = getattr(caches, "_lease", None)
        lid = id(lease) if lease is not None else None
        leases = getattr(caches, "leases", None)
        if isinstance(leases, (list, tuple)) and seen is not None:
            if cid not in seen:
                seen.add(cid)
                for ls in list(leases):
                    if ls is not None:
                        ls.unregister_batch_owner(caches)
                        if id(ls) not in seen:
                            seen.add(id(ls))
                            ls.release()
                if isinstance(leases, list):
                    leases.clear()
                inv = getattr(caches, "_invalidate_run_view", None)
                if callable(inv):
                    inv()
            return
        rows = getattr(caches, "rows", None)
        if isinstance(rows, (list, tuple)) and seen is not None:
            if cid not in seen:
                seen.add(cid)
                for r in rows:
                    if r is None:
                        continue
                    r_rel = getattr(r, "release", None)
                    if not callable(r_rel):
                        continue
                    rid = id(r)
                    r_lease = getattr(r, "_lease", None)
                    rlid = id(r_lease) if r_lease is not None else None
                    if rid not in seen and (rlid is None or rlid not in seen):
                        seen.add(rid)
                        if rlid is not None:
                            seen.add(rlid)
                        r_rel()
            return
        if seen is None or (cid not in seen and (lid is None or lid not in seen)):
            if seen is not None:
                seen.add(cid)
                if lid is not None:
                    seen.add(lid)
            rel()
        return
    if not isinstance(caches, (list, tuple)):
        if seen is not None and id(caches) in seen:
            return
        containers = [
            inner
            for attr in ("caches", "rows")
            if isinstance(inner := getattr(caches, attr, None), (list, tuple))
        ]
        if not containers:
            return
        if seen is None:
            seen = set()
        seen.add(id(caches))
        for inner in containers:
            release_prompt_cache(inner, _seen=seen)
        return
    if not caches:
        return
    if seen is not None:
        if id(caches) in seen:
            return
        seen.add(id(caches))
    for c in caches:
        if c is None:
            continue
        c_rel = getattr(c, "release", None)
        if callable(c_rel):
            if seen is None:
                seen = set()
                seen.add(id(caches))
            cid = id(c)
            lease = getattr(c, "_lease", None)
            lid = id(lease) if lease is not None else None
            leases = getattr(c, "leases", None)
            rows = getattr(c, "rows", None)
            if isinstance(leases, (list, tuple)):
                if cid not in seen:
                    seen.add(cid)
                    for ls in list(leases):
                        if ls is not None:
                            ls.unregister_batch_owner(c)
                            if id(ls) not in seen:
                                seen.add(id(ls))
                                ls.release()
                    if isinstance(leases, list):
                        leases.clear()
                    inv = getattr(c, "_invalidate_run_view", None)
                    if callable(inv):
                        inv()
            elif isinstance(rows, (list, tuple)):
                if cid not in seen:
                    seen.add(cid)
                    for r in rows:
                        if r is None:
                            continue
                        r_rel = getattr(r, "release", None)
                        if not callable(r_rel):
                            continue
                        rid = id(r)
                        r_lease = getattr(r, "_lease", None)
                        rlid = id(r_lease) if r_lease is not None else None
                        if rid not in seen and (rlid is None or rlid not in seen):
                            seen.add(rid)
                            if rlid is not None:
                                seen.add(rlid)
                            r_rel()
            elif cid not in seen and (lid is None or lid not in seen):
                seen.add(cid)
                if lid is not None:
                    seen.add(lid)
                c_rel()
        elif isinstance(c, (list, tuple)):
            if seen is None:
                seen = set()
                seen.add(id(caches))
            release_prompt_cache(c, _seen=seen)
        else:
            containers = [
                inner
                for attr in ("caches", "rows")
                if isinstance(inner := getattr(c, attr, None), (list, tuple))
            ]
            if containers:
                if seen is None:
                    seen = set()
                    seen.add(id(caches))
                if id(c) not in seen:
                    seen.add(id(c))
                    for inner in containers:
                        release_prompt_cache(inner, _seen=seen)


def make_prompt_cache(
    model: nn.Module,
    max_kv_size: Optional[int] = None,
    *,
    kv_pool: Any = None,
) -> List[Any]:
    """
    Construct the model's cache for use in generation.

    This function will defer the cache construction to the model if it has a
    ``make_cache`` method, otherwise it will make a default KV cache.

    Args:
        model (nn.Module): The language model.
        max_kv_size (Optional[int]): If provided and the model does not have a
            ``make_cache`` method, a ``RotatingKVCache`` is used with a maximum
            size of ``max_kv_size``
        kv_pool (Any): Optional page pool for paged KV layers. None keeps the
            dense caches as built.
    """
    if hasattr(model, "make_cache"):
        caches = model.make_cache()
    else:
        num_layers = len(model.layers)
        if max_kv_size is not None:
            caches = [
                RotatingKVCache(max_size=max_kv_size, keep=4)
                for _ in range(num_layers)
            ]
        else:
            caches = [KVCache() for _ in range(num_layers)]
    if kv_pool is not None:
        wrap = getattr(kv_pool, "wrap_prompt_cache", None)
        if callable(wrap):
            try:
                return wrap(caches, model=model)
            except TypeError:
                return wrap(caches)
    return caches


def create_attention_mask(
    N: int, offset: int, return_array: bool, window_size: Optional[int]
):
    if window_size is not None:
        return create_causal_mask(N, offset, window_size=window_size)
    elif N == 1:
        return None
    elif return_array:
        return create_causal_mask(N, offset, window_size=window_size)
    else:
        return "causal"


@dataclass(frozen=True)
class CacheMemory:
    """One row's allocation policy, measured without copying cache tensors."""

    source_bytes: int = 0
    fixed_bytes: int = 0
    bytes_per_token: float = 0
    step: int = 1
    window_size: Optional[int] = None
    fallback: bool = False
    min_capacity: int = 0
    # gmlx: the capacity grid of gmlx/cache/kv_append.py, for the caches
    # that grow on it. 0 predicts step rounding.
    grow_div: int = 0
    grow_cap: int = 0

    def footprint(self, tokens: int, chunk_size: Optional[int] = None) -> int:
        if tokens <= 0:
            return 0
        if self.window_size is not None and chunk_size is not None:
            tokens = min(tokens, self.window_size - 1 + chunk_size)
        tokens = max(tokens, self.min_capacity)
        step = max(1, self.step)
        if self.grow_div:
            capacity = grid_capacity(tokens, step, self.grow_div, self.grow_cap)
        else:
            capacity = ((tokens + step - 1) // step) * step
        return self.fixed_bytes + ceil(capacity * self.bytes_per_token)


def cache_nbytes(value: Any, seen: Optional[set[int]] = None) -> int:
    """Account cache buffers without evaluating or cloning their contents."""
    if value is None:
        return 0
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 0
    seen.add(id(value))
    if isinstance(value, dict):
        return sum(cache_nbytes(v, seen) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(cache_nbytes(v, seen) for v in value)
    try:
        size = value.nbytes
        if isinstance(size, int):
            return size
    except (AttributeError, NotImplementedError):
        pass
    return cache_nbytes(getattr(value, "state", None), seen) + cache_nbytes(
        getattr(value, "meta_state", None), seen
    )


def _kv_memory_profile(c, token_count):
    if c.keys is None:
        return CacheMemory()
    keys = c.keys[0] if isinstance(c.keys, tuple) else c.keys
    capacity = keys.shape[2]
    size = cache_nbytes(c.keys) + cache_nbytes(c.values)
    div, cap = grow_levers() if getattr(c, "_kv_grid", False) else (0, 0)
    return CacheMemory(
        source_bytes=size,
        bytes_per_token=size / capacity if capacity else 0,
        step=getattr(c, "step", 1),
        grow_div=div,
        grow_cap=cap,
    )


def _windowed_memory_profile(c, token_count):
    return replace(_kv_memory_profile(c, token_count), window_size=c.max_size)


def _pooling_memory_profile(c, token_count):
    size = cache_nbytes(c)
    pooled = c.pooled if c.pooled is not None else c.buf_kv
    capacity = 0 if pooled is None else pooled.shape[1]
    return CacheMemory(
        source_bytes=size,
        fixed_bytes=size - cache_nbytes(c.pooled),
        bytes_per_token=(pooled.nbytes / capacity / c.ratio if capacity else 0),
        step=c.ratio,
    )


class _BaseCache:
    # gmlx: whether the class's own append writes in place
    # (``_kv_routed``) and grows on the capacity grid (``_kv_grid``); see
    # gmlx/cache/kv_append.py. A subclass does not inherit them: a
    # model-owned cache that runs the base append keeps the slice write
    # and the step regrow, unless it sets them itself.
    _kv_routed = False
    _kv_grid = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for name in ("_kv_routed", "_kv_grid"):
            if name not in cls.__dict__:
                setattr(cls, name, False)

    def memory_profile(self, token_count):
        """Describe standard KV buffers; other layouts override this method."""
        if not hasattr(self, "keys") or not hasattr(self, "values"):
            return None
        profile = _kv_memory_profile(self, token_count)
        try:
            if self.nbytes > profile.source_bytes:
                return None  # Auxiliary state needs its own profile.
        except (AttributeError, NotImplementedError):
            pass
        return profile

    @property
    def state(self):
        return []

    @state.setter
    def state(self, v):
        if v is not None and v:
            raise ValueError("This cache has no state but a state was set.")

    @property
    def meta_state(self):
        return ""

    @meta_state.setter
    def meta_state(self, v):
        if v is not None and v:
            raise ValueError("This cache has no meta_state but a meta_state was set.")

    def is_trimmable(self):
        return False

    def size(self):
        """
        Return the size (i.e. sequence length) of the cache.

        Not every cache is required to implement this, in which case the size
        will always be 0 (though the cache may not be empty).
        """
        return 0

    @property
    def nbytes(self):
        """Return the size of this cache in bytes"""
        raise NotImplementedError("Cache sub-class must implement nbytes")

    def empty(self):
        """
        Return if the cache is empty or not.
        """
        raise NotImplementedError("Cache sub-class must implement this.")

    @classmethod
    def from_state(cls, state, meta_state):
        # Create an instance of cls without calling __init__
        obj = cls.__new__(cls)
        obj.state = state
        obj.meta_state = meta_state
        return obj

    def prefix_cache_snapshot(self):
        """Return an opaque, restorable snapshot of this cache's state.

        The returned object must round-trip through ``prefix_cache_restore``
        into a fresh cache from ``model.make_cache()``. References are returned
        as-is; the caller (adapter) is responsible for any detaching copy.
        """
        release_ring(self)
        return {"state": self.state, "meta_state": self.meta_state}

    def prefix_cache_restore(self, snapshot):
        """Restore a snapshot from :meth:`prefix_cache_snapshot` into ``self``."""
        release_ring(self)
        self.state = snapshot["state"]
        self.meta_state = snapshot["meta_state"]

    def prefix_cache_reserve(self, min_capacity_tokens):
        """Reserve optional post-restore capacity and return arrays to evaluate."""
        del min_capacity_tokens
        return ()

    def prefix_cache_merge(self, rows, prefix_lens):
        """Merge single-row snapshots into a batched cache, or ``None``.

        Default: not batch-mergeable. Pageable/windowed caches override to
        return a batched cache built from ``rows``.
        """
        return None


class ConcatenateKVCache(_BaseCache):
    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        if self.keys is None:
            self.keys = keys
            self.values = values
        else:
            self.keys = mx.concatenate(
                [self.keys, _keep_dtype(keys, self.keys)], axis=-2)
            self.values = mx.concatenate(
                [self.values, _keep_dtype(values, self.values)], axis=-2)
        self.offset = self.keys.shape[-2]
        return self.keys, self.values

    @property
    def state(self):
        return self.keys, self.values

    @state.setter
    def state(self, value):
        self.keys, self.values = value
        self.offset = 0 if self.keys is None else self.keys.shape[-2]

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        if self.keys is not None:
            self.keys = self.keys[..., : self.offset, :]
            self.values = self.values[..., : self.offset, :]
        return n

    def make_mask(self, *args, **kwargs):
        return create_attention_mask(*args, offset=self.offset, **kwargs)

    def empty(self):
        return self.keys is None

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


def _dequantize_uniform(keys_tuple, values_tuple, length, group_size, bits):
    """Dequantize uniform-quantized K/V tuples to raw float arrays.

    Shared by QuantizedKVCache and BatchQuantizedKVCache for APC storage.
    Returns None, None if the cache is empty.
    """
    if keys_tuple is None or values_tuple is None or length == 0:
        return None, None
    keys = mx.dequantize(
        mx.contiguous(keys_tuple[0][..., :length, :]),
        mx.contiguous(keys_tuple[1][..., :length, :]),
        mx.contiguous(keys_tuple[2][..., :length, :]),
        group_size=group_size,
        bits=bits,
    )
    values = mx.dequantize(
        mx.contiguous(values_tuple[0][..., :length, :]),
        mx.contiguous(values_tuple[1][..., :length, :]),
        mx.contiguous(values_tuple[2][..., :length, :]),
        group_size=group_size,
        bits=bits,
    )
    return keys, values


def _packed_words(dim: int, bits: int) -> int:
    """uint32 words ``mx.quantize`` packs one head vector into.

    The codes run across word boundaries, so a head takes dim * bits / 32
    words. The upstream first allocation sized it as dim // (32 // bits),
    which is wider at bits 3, 5 and 6 for most head widths and made the
    first append into an empty cache fail to broadcast.
    """
    return dim * bits // 32


def _zeros_rows(x, rows, dtype=None):
    """Zeros shaped like the update ``x`` [B, H, n, D] with ``rows`` rows,
    in ``dtype`` or ``x``'s."""
    return mx.zeros((*x.shape[:2], rows, x.shape[3]),
                    x.dtype if dtype is None else dtype)


def _quant_zeros(group_size, bits):
    """Packed zeros (wire, scales, biases) for a float update ``x``, the
    scales and biases in ``dtype`` or ``x``'s."""

    def make(x, rows, dtype=None):
        shape = (*x.shape[:2], rows)
        dim = x.shape[3]
        dt = x.dtype if dtype is None else dtype
        return (
            mx.zeros((*shape, _packed_words(dim, bits)), dtype=mx.uint32),
            mx.zeros((*shape, dim // group_size), dtype=dt),
            mx.zeros((*shape, dim // group_size), dtype=dt),
        )

    return make


def _grow_dtype(base, x):
    """The dtype a cache buffer grows in: its own, or the first rows' when
    there is none yet. Rows of a wider dtype, such as a decode-width
    step's off a float32 hc residual, must not widen the whole cache."""
    return x.dtype if base is None else base.dtype


def _keep_dtype(x, base):
    """``x`` in the dtype of the buffer ``base`` it joins."""
    dt = _grow_dtype(base, x)
    return x if x.dtype == dt else x.astype(dt)


class QuantizedKVCache(_BaseCache):
    step = 256
    _kv_routed = True
    _kv_grid = True

    def __init__(self, group_size: int = 64, bits: int = 8):
        self.keys = None
        self.values = None
        self.offset = 0
        self.group_size = group_size
        self.bits = bits

    def update_and_fetch(self, keys, values):
        # gmlx: grid regrow and in-place append (gmlx/cache/kv_append.py).
        prev = self.offset
        end = prev + keys.shape[2]
        routed = self._kv_routed
        if self.keys is None or end > self.keys[0].shape[-2]:
            grow(self, keys, values, prev, end,
                 _quant_zeros(self.group_size, self.bits),
                 grid=self._kv_grid, routed=routed)
        self.offset = end

        keys = mx.quantize(keys, group_size=self.group_size, bits=self.bits)
        values = mx.quantize(values, group_size=self.group_size, bits=self.bits)
        kv_write(self, tuple(keys), tuple(values), prev, end, routed=routed)

        return tree_map(lambda x: x[..., :end, :], (self.keys, self.values))

    @property
    def state(self):
        if self.offset == self.keys[0].shape[2]:
            return self.keys, self.values
        else:
            return tree_map(
                lambda x: x[..., : self.offset, :], (self.keys, self.values)
            )

    @state.setter
    def state(self, v):
        release(self)
        self.keys, self.values = v

    @property
    def meta_state(self):
        return tuple(map(str, (self.offset, self.group_size, self.bits)))

    @meta_state.setter
    def meta_state(self, v):
        self.offset, self.group_size, self.bits = map(int, v)

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        return n

    def dequantize_for_apc(self):
        """Return raw float (keys, values) sliced to current offset for APC storage.

        Returns (None, None) if the cache is empty.
        """
        if self.keys is None or self.offset == 0:
            return None, None
        return _dequantize_uniform(
            self.keys, self.values, self.offset, self.group_size, self.bits
        )

    def prefix_cache_snapshot(self):
        """Capture the packed cache state without a float round-trip."""
        state = (None, None) if self.keys is None else self.state
        return {"state": state, "meta_state": self.meta_state}

    def prefix_cache_restore(self, snapshot):
        """Restore a native packed snapshot into a fresh cache."""
        release(self)
        self.__init__()
        self.state = snapshot["state"]
        self.meta_state = snapshot["meta_state"]

    def prefix_cache_reserve(self, min_capacity_tokens):
        """Reserve packed capacity for the first post-restore update."""
        if self.keys is None or self.values is None:
            return ()
        needed = int(min_capacity_tokens)
        capacity = int(self.keys[0].shape[2])
        if needed <= capacity:
            return self.keys, self.values
        if self._kv_grid:
            capacity = grid_capacity(needed, self.step)
        else:
            capacity = ((needed + self.step - 1) // self.step) * self.step
        pad_tokens = capacity - int(self.keys[0].shape[2])
        pad = [(0, 0), (0, 0), (0, pad_tokens), (0, 0)]
        self.keys = tuple(mx.pad(part, pad) for part in self.keys)
        self.values = tuple(mx.pad(part, pad) for part in self.values)
        if self._kv_routed:
            mark_fresh(self, self.offset)
        return self.keys, self.values

    def prefix_cache_merge(self, rows, prefix_lens):
        """Merge packed rows directly into ``BatchQuantizedKVCache``.

        Empty float ``KVCache`` rows are accepted because continuous batching
        represents cold rows with the model's fresh, unquantized cache layout.
        """
        if not rows or len(rows) != len(prefix_lens):
            return None

        def is_cold_empty(row):
            return (
                is_plain_kv_cache(row)
                and row.keys is None
                and row.values is None
            )

        for row in rows:
            if isinstance(row, QuantizedKVCache):
                if row.group_size != self.group_size or row.bits != self.bits:
                    return None
            elif not is_cold_empty(row):
                return None

        prefix_lens = [int(length) for length in prefix_lens]
        if any(
            int(row.offset) != length
            for row, length in zip(rows, prefix_lens)
            if isinstance(row, QuantizedKVCache)
        ):
            return None

        has_paged_row = any(getattr(r, "is_paged", False) for r in rows)
        paged_deps = []
        batch_rows = []
        for row in rows:
            batch = BatchQuantizedKVCache(
                [0], group_size=self.group_size, bits=self.bits
            )
            if isinstance(row, QuantizedKVCache):
                if getattr(row, "is_paged", False):
                    fn = getattr(row, "_pending_dense_deps", None)
                    if callable(fn):
                        paged_deps.extend(fn())
                    if int(getattr(row, "offset", 0) or 0) > 0:
                        dc = row._detached_dense_copy(eval_now=False)
                        if dc.keys is not None and dc.offset > 0:
                            batch.keys = dc.keys
                            batch.values = dc.values
                            batch._idx = int(dc.offset)
                            batch.offset = mx.array([dc.offset])
                elif row.keys is not None:
                    batch.keys = row.keys
                    batch.values = row.values
                    batch._idx = int(row.offset)
                    batch.offset = mx.array([row.offset])
            batch_rows.append(batch)

        out = batch_rows[0]
        for batch in batch_rows[1:]:
            out.extend(batch)
        for src in (self, *rows):
            _copy_policy_flags(out, src)
        if paged_deps:
            if out.keys is not None:
                out.keys = tuple(mx.depends(a, paged_deps) for a in out.keys)
                if out.values is not None:
                    out.values = tuple(
                        mx.depends(a, paged_deps) for a in out.values
                    )
            else:
                mx.async_eval(*paged_deps)
        if has_paged_row and out.keys is not None:
            mx.async_eval(*out.keys, *out.values)
        return out

    def make_mask(self, *args, **kwargs):
        return create_attention_mask(*args, offset=self.offset, **kwargs)

    def empty(self):
        return self.keys is None

    @property
    def nbytes(self):
        return tree_reduce(lambda a, x: a + x.nbytes, (self.keys, self.values), 0)


class KVCache(_BaseCache):
    step = 256
    _kv_routed = True
    _kv_grid = True

    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        # gmlx: grid regrow and in-place append (gmlx/cache/kv_append.py).
        # Subclasses that run this append keep the step regrow and the
        # slice write.
        prev = self.offset
        end = prev + keys.shape[2]
        routed = self._kv_routed
        if self.keys is None or end > self.keys.shape[2]:
            grow(self, keys, values, prev, end, _zeros_rows,
                 grid=self._kv_grid, routed=routed)
        self.offset = end
        kv_write(self, keys, values, prev, end, routed=routed)
        return self.keys[..., :end, :], self.values[..., :end, :]

    def size(self):
        return self.offset

    @property
    def state(self):
        if self.keys is None or self.offset == self.keys.shape[2]:
            return self.keys, self.values
        else:
            return (
                self.keys[..., : self.offset, :],
                self.values[..., : self.offset, :],
            )

    @state.setter
    def state(self, v):
        release(self)
        self.keys, self.values = v
        self.offset = 0 if self.keys is None else self.keys.shape[2]

    def prefix_cache_reserve(self, min_capacity_tokens):
        if self.keys is None or self.values is None:
            return ()
        capacity = max(self.offset, int(min_capacity_tokens))
        if self._kv_grid:
            capacity = grid_capacity(capacity, self.step)
        elif self.step > 0:
            capacity = ((capacity + self.step - 1) // self.step) * self.step
        if capacity <= self.keys.shape[2]:
            return ()

        # Fill one full-size buffer in place. A concat with a zeros pad
        # also allocates the pad, a second buffer nearly as large.
        def grown(a):
            out = mx.zeros((*a.shape[:2], capacity, a.shape[3]), dtype=a.dtype)
            out[..., : a.shape[2], :] = a
            return out

        self.keys = grown(self.keys)
        self.values = grown(self.values)
        if self._kv_routed:
            mark_fresh(self, self.offset)
        return self.keys, self.values

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        return n

    def extract(self, idx):
        cache = self._row_view(idx)
        if cache.keys is not None:
            cache.keys = mx.contiguous(cache.keys)
            cache.values = mx.contiguous(cache.values)
        return cache

    def _row_view(self, idx):
        """Row ``idx`` over views of this cache's buffers: what ``extract``
        copies, for a caller that makes its own copy of it."""
        cache = KVCache()
        if self.keys is None:
            if idx not in (0, -1):
                raise IndexError("KVCache row index out of range")
            return cache

        batch_size = int(self.keys.shape[0])
        if idx < 0:
            idx += batch_size
        if idx < 0 or idx >= batch_size:
            raise IndexError(
                f"KVCache row index {idx} out of range for batch size {batch_size}"
            )

        cache.keys = self.keys[idx : idx + 1, :, : self.offset, :]
        cache.values = self.values[idx : idx + 1, :, : self.offset, :]
        cache.offset = self.offset
        return cache

    def to_quantized(self, group_size: int = 64, bits: int = 4) -> QuantizedKVCache:
        quant_cache = QuantizedKVCache(group_size=group_size, bits=bits)
        quant_cache.offset = self.offset
        if self.keys is not None:
            quant_cache.keys = mx.quantize(self.keys, group_size=group_size, bits=bits)
            quant_cache.values = mx.quantize(
                self.values, group_size=group_size, bits=bits
            )
        return quant_cache

    def make_mask(self, *args, **kwargs):
        return create_attention_mask(*args, offset=self.offset, **kwargs)

    @classmethod
    def merge(cls, caches):
        # gmlx: a subclass with row state of its own merges by its own
        # merge, never into this padded one (check_padded_merge).
        check_padded_merge(cls, caches)
        return BatchKVCache.merge(caches)

    def prefix_cache_merge(self, rows, prefix_lens):
        if any(
            getattr(type(c), "is_paged", False)
            and getattr(type(c), "prefix_cache_merge", None)
            not in (None, KVCache.prefix_cache_merge)
            for c in rows
        ):
            return None
        if all(is_plain_kv_cache(c) for c in rows):
            return self.merge(rows)
        return None

    def empty(self):
        return self.keys is None

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


def _sliding_notrim() -> bool:
    """GMLX_SLIDING_NOTRIM=1: RotatingKVCache keeps every key through a
    chunked prefill and trims to its window at the first decode step.

    The window trim does not change what a query attends to, but it hands
    SDPA a shorter key tensor than an unchunked prefill does, and the fused
    kernel tiles the two lengths differently, so near-tie tokens can flip
    between the two runs. In this mode each chunk sees a prefix of the key
    tensor the unchunked run sees. The cost is prefill memory linear in the
    prompt on each sliding layer, so the window trim is the default.
    """
    return os.environ.get("GMLX_SLIDING_NOTRIM", "0") == "1"


def _ordered_size(cache) -> int:
    """The key width ``_temporal_order`` gives before an update."""
    if cache.keys is None:
        return 0
    if cache._idx == cache.keys.shape[2] or cache._idx < cache.offset:
        return cache.keys.shape[2]
    return cache._idx


# gmlx: the MTP undo log of the rotating classes, a port of omlx
# patches/mlx_lm_mtp/cache_rollback.py with the same semantics.
#
# A rotated RotatingKVCache is not trimmable, since the evicted token's slot
# has been written over, so an MTP draft rejection could not roll back the
# verify write, and the rejected tokens would stay in the cache and corrupt
# the output more with each round (seen on DeepSeek-V4-Flash, sliding
# window 128). A verify-width update always takes the ``_update_concat``
# path, which rebinds ``keys`` and ``values`` and writes nothing in place,
# so the attribute references from before the update and the update's
# inputs give an exact undo, and ``trim(n)`` then replays the kept prefix
# as a normal update. The batch update rebinds the ``offset`` and
# ``left_padding`` arrays too, so references would keep them; the stash
# copies them anyway, two arrays of one value per row.
#
# Stashing is armed only around the DeepSeek-V4 MTP verify forward, so a
# prefix-cache trim never sees a cache that reports itself trimmable when
# it is not. A cache without a stash, which is every other model's cache
# and a DeepSeek-V4 cache outside a verify round, runs each method as the
# class without the log does.

# Thread-local, so an engine step of another model on another thread never
# sees the flag a verify forward armed.
_UNDO_ARMED = threading.local()
# Widest update an undo log covers, here and in the DeepSeek-V4 pooling
# caches: the widest verify a target with these caches can roll back.
MTP_UNDO_WIDTH = 6
_ROTATING_UNDO_FIELDS = ("keys", "values", "offset", "_idx")
_BATCH_ROTATING_UNDO_FIELDS = ("keys", "values", "offset", "_offset", "_idx",
                               "rotated", "left_padding")


def _rows_unpadded(cache) -> bool:
    """Whether no row of a batch cache holds left padding, read on the host
    once for each left_padding array. An update that can raise a row's
    padding rebinds the attribute; one in place only lowers it, which keeps
    a no-padding answer true."""
    if isinstance(getattr(type(cache), "left_padding", None), HostRow):
        return max(host_row(cache, "left_padding"), default=0) <= 0
    lp = cache.left_padding
    memo = cache.__dict__.get("_left_padding_max")
    if memo is None or memo[0] is not lp:
        memo = (lp, int(mx.max(lp)) if lp.size else 0)
        cache._left_padding_max = memo
    return memo[1] <= 0


def set_undo_armed(flag: bool, max_width: int = MTP_UNDO_WIDTH) -> None:
    """Arm or disarm the rotating-cache undo stash (MTP verify forwards)."""
    _UNDO_ARMED.value = bool(flag)
    _UNDO_ARMED.max_width = int(max_width) if flag else MTP_UNDO_WIDTH


def _stash_value(field, value):
    """A stashed field the update cannot change: a copy of an array other
    than the rebound keys and values."""
    if field in ("keys", "values") or not isinstance(value, mx.array):
        return value
    return mx.array(value)


def _stash_undo(cache, keys, values, fields) -> None:
    """Before an update, stash the undo of an armed verify-width update, or
    drop a stale stash.

    Only widths 2 to MTP_UNDO_WIDTH are undoable (nextn verifies up to 4,
    dspark up to 6). A one-token update writes the ring in place, which would change the
    stashed buffers, and a prompt chunk has no rollback. The concat path
    rebinds the buffers, so plain references keep the values from before
    the update, and no copy of the ring is made.
    """
    max_w = getattr(_UNDO_ARMED, "max_width", MTP_UNDO_WIDTH)
    if (2 <= keys.shape[2] <= max_w
            and getattr(_UNDO_ARMED, "value", False)):
        cls = type(cache)
        snap = {}
        for f in fields:
            if isinstance(getattr(cls, f, None), HostRow):
                # Keep HostRow tuples on the host so rollback avoids
                # array copies and per-layer .tolist() GPU syncs.
                snap[f] = host_row(cache, f)
            else:
                snap[f] = _stash_value(f, getattr(cache, f))
        cache._mtp_undo = (snap, keys, values)
        release_ring(cache)
    elif cache._mtp_undo is not None:
        cache._mtp_undo = None


def _undo_trim(cache, cls, undo, n) -> int:
    """Restore the stash of a verify update and replay its kept prefix.
    When ``k > 0`` rows stay, keep the narrowed stash so a second rollback
    on the same verify lands where one trim of the sum would."""
    snap, keys, values = undo
    k = keys.shape[2] - n
    if k < 0:
        return 0
    for f, v in snap.items():
        if isinstance(getattr(cls, f, None), HostRow) and isinstance(v, tuple):
            set_host_row(cache, f, v)
            continue
        # Copy array handles when replaying into the cache so a k=1 slice
        # assignment cannot mutate the handle snap still holds.
        if k > 0 and isinstance(v, mx.array):
            v = v.__copy__()
        setattr(cache, f, v)
    if k > 0:
        # The class body, so the replay stashes nothing and no instance
        # recorder sees it.
        kept_k = keys[..., :k, :]
        kept_v = values[..., :k, :]
        cls.update_and_fetch(cache, kept_k, kept_v)
        cache._mtp_undo = (snap, kept_k, kept_v)
    else:
        cache._mtp_undo = None
    return n


# gmlx: a trim of a rotating cache in temporal order drops the trimmed
# columns.
#
# The upstream trim moves ``_idx`` and the offsets back and keeps the
# trimmed columns in the buffer. A wider update leaves the buffer in
# temporal order with ``_idx`` at its length, and past a full window the
# buffer then holds ``max_size - 1`` older keys plus the update. When a
# speculative rollback trims the rejected drafts of such an update, the
# next wider update drops them: the batch ``_update_concat`` slices the
# buffer to ``_idx``, and the single-row ``_temporal_order`` moves them to
# the front, where the window trim takes them. A one-token update does
# not. ``_update_in_place`` trims ``keys.shape[2] - max_size`` of the
# oldest keys and rotates, so the rejected drafts stay in the ring and are
# attended while valid keys are lost in their place, and ``make_mask``,
# which reads its trim from ``_idx``, matches neither. A batch reaches this
# when a request joins a speculating batch after a rejected draft: the
# upstream ``extend`` keeps the trimmed columns, and the width gate turns
# the next rounds into one-token steps.


def _check_trim_depth(cache, n, total) -> None:
    """A trim deeper than ``_idx`` raises ValueError and leaves the cache as
    it was. It can only reach a buffer that has wrapped or dropped tokens
    off its window, where the upstream trim leaves ``_idx`` negative: the
    tokens it would keep are no longer in the buffer. ``is_trimmable``
    reports such a cache as not trimmable, and no rollback trims one that
    deep."""
    if cache.keys is not None and min(total, n) > cache._idx:
        raise ValueError(
            f"{type(cache).__name__}.trim({n}) goes past the write "
            f"position {cache._idx} of a buffer that has wrapped or dropped "
            f"tokens off its window, so the trimmed state cannot be held")


def _drop_trimmed(cache, total) -> None:
    """Cut the keys and values to ``_idx`` after a trim through a buffer in
    temporal order. A buffer below ``max_size`` that no longer starts at
    the first token stays whole, since ``_update_in_place`` would then grow
    it from an offset past the window."""
    idx = cache._idx
    if cache.keys.shape[2] > idx and (idx >= cache.max_size or total == idx):
        cache.keys = cache.keys[..., :idx, :]
        cache.values = cache.values[..., :idx, :]


class RotatingKVCache(_BaseCache):
    memory_profile = _windowed_memory_profile
    step = 256
    # gmlx: the undo stash of an armed verify update (see set_undo_armed).
    _mtp_undo = None

    def __init__(self, max_size, keep=0):
        self.keep = keep
        self.keys = None
        self.values = None
        self.offset = 0
        self.max_size = max_size
        self._idx = 0

    def _trim(self, trim_size, v, append=None):
        to_cat = []
        if trim_size > 0:
            to_cat = [v[..., : self.keep, :], v[..., trim_size + self.keep :, :]]
        else:
            to_cat = [v]
        if append is not None:
            to_cat.append(_keep_dtype(append, v))
        return mx.concatenate(to_cat, axis=2)

    def _temporal_order(self, v):
        """
        Rearrange the cache into temporal order, slicing off the end if unused.
        """
        if self._idx == v.shape[2]:
            return v
        elif self._idx < self.offset:
            return mx.concatenate(
                [
                    v[..., : self.keep, :],
                    v[..., self._idx :, :],
                    v[..., self.keep : self._idx, :],
                ],
                axis=2,
            )
        else:
            return v[..., : self._idx, :]

    def _update_concat(self, keys, values):
        release_ring(self)
        if self.keys is None:
            self.keys = keys
            self.values = values
        else:
            # Put the keys/values in temporal order to
            # preserve context
            self.keys = self._temporal_order(self.keys)
            self.values = self._temporal_order(self.values)
            self._idx = self.keys.shape[2]

            # The largest size is self.max_size + S - 1 to ensure
            # every token gets at least self.max_size context
            trim_size = self._idx - self.max_size + 1
            # gmlx: the no-trim mode leaves the trim to the first decode
            # step (see _sliding_notrim).
            if _sliding_notrim():
                trim_size = 0
            self.keys = self._trim(trim_size, self.keys, keys)
            self.values = self._trim(trim_size, self.values, values)
        self.offset += keys.shape[2]
        self._idx = self.keys.shape[2]
        return self.keys, self.values

    def _update_in_place(self, keys, values):
        # May not have hit the max size yet, so potentially
        # keep growing the cache
        B, n_kv_heads, S, k_head_dim = keys.shape
        prev = self.offset
        if self.keys is None or (
            prev >= self.keys.shape[2] and self.keys.shape[2] < self.max_size
        ):
            v_head_dim = values.shape[3]
            new_size = min(self.step, self.max_size - prev)
            k_shape = (B, n_kv_heads, new_size, k_head_dim)
            v_shape = (B, n_kv_heads, new_size, v_head_dim)
            new_k = mx.zeros(k_shape, _grow_dtype(self.keys, keys))
            new_v = mx.zeros(v_shape, _grow_dtype(self.values, values))
            if self.keys is not None:
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v
            self._idx = prev

        # Trim if needed
        trim_size = self.keys.shape[2] - self.max_size
        if trim_size > 0:
            self.keys = self._trim(trim_size, self.keys)
            self.values = self._trim(trim_size, self.values)
            self._idx = self.max_size

        # Rotate
        if self._idx == self.max_size:
            self._idx = self.keep

        # Assign (gmlx: when ring ownership is sealed against the preceding
        # attention output, write the ring slot in place via kq.kv_append to
        # avoid copying the whole rotating buffer under pipelined decode;
        # otherwise take fresh handles so any snapshot keeps its buffer).
        if (INPLACE and self.keys is not self.values
                and ring_owned(self, self.keys, self.values)
                and self._idx + S <= self.keys.shape[2]
                and mx.default_device().type == mx.DeviceType.gpu):
            k_in = keys if keys.dtype == self.keys.dtype else keys.astype(self.keys.dtype)
            v_in = values if values.dtype == self.values.dtype else values.astype(self.values.dtype)
            self.keys = _kq.kv_append(self.keys, k_in, self._idx)
            self.values = _kq.kv_append(self.values, v_in, self._idx)
        else:
            self.keys = self.keys.__copy__()
            self.values = self.values.__copy__()
            self.keys[..., self._idx : self._idx + S, :] = keys
            self.values[..., self._idx : self._idx + S, :] = values
        mark_ring_own(self, sealed=False)
        self.offset += S
        self._idx += S

        # If the buffer is not full, slice off the end
        if self.offset < self.max_size:
            return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]
        return self.keys, self.values

    def update_and_fetch(self, keys, values):
        # gmlx: an armed verify update stashes its undo.
        _stash_undo(self, keys, values, _ROTATING_UNDO_FIELDS)
        if keys.shape[2] == 1:
            return self._update_in_place(keys, values)
        return self._update_concat(keys, values)

    def size(self):
        return min(self.offset, self.max_size)

    @property
    def state(self):
        if self.keys is not None and self.offset < self.keys.shape[2]:
            return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]
        else:
            return self.keys, self.values

    @state.setter
    def state(self, v):
        release_ring(self)
        self.keys, self.values = v

    @property
    def meta_state(self):
        return tuple(map(str, (self.keep, self.max_size, self.offset, self._idx)))

    @meta_state.setter
    def meta_state(self, v):
        self.keep, self.max_size, self.offset, self._idx = map(
            int,
            v,
        )

    def prefix_cache_snapshot(self):
        release_ring(self)
        return {"state": (self.keys, self.values), "meta_state": self.meta_state}

    def prefix_cache_restore(self, snapshot):
        release_ring(self)
        k, v = snapshot["state"]
        ms = tuple(map(int, snapshot["meta_state"]))
        if len(ms) >= 6:
            # gmlx: accept 6-tuple BufferedRotatingKVCache / partial-window snapshots.
            keep, max_sz, off, idx, start_pos, buf_sz = ms[:6]
            if k is None or v is None or off <= 0 or idx <= 0:
                self.keys = None
                self.values = None
                self.keep = keep
                self.max_size = max_sz
                self.offset = 0
                self._idx = 0
                if isinstance(self, BufferedRotatingKVCache):
                    self.start_position = 0
                    self.buffer_size = buf_sz
                return
            if keep > 0:
                # gmlx: keep > 0 BufferedRotatingKVCache uses RotatingKVCache
                # ring storage, so _idx is the write pointer, not valid length.
                self.keys = k
                self.values = v
                self.keep = keep
                self.max_size = max_sz
                self.offset = off
                self._idx = idx
                if isinstance(self, BufferedRotatingKVCache):
                    self.start_position = start_pos
                    self.buffer_size = buf_sz
                return
            t_len = int(k.shape[2])
            if idx < t_len:
                k = k[..., :idx, :]
                v = v[..., :idx, :]
                t_len = idx
            if (
                type(self) is RotatingKVCache
                and keep == 0
                and 0 < t_len < max_sz
                and off > t_len
            ):
                self.__class__ = BufferedRotatingKVCache
                self.keep = keep
                self.max_size = max_sz
                self.buffer_size = buf_sz
                self.start_position = start_pos
                self.offset = off
                self._idx = t_len
                cap = self._capacity_for(t_len)
                if int(k.shape[2]) < cap:
                    rk = mx.zeros((*k.shape[:2], cap, k.shape[-1]), dtype=k.dtype)
                    rv = mx.zeros((*v.shape[:2], cap, v.shape[-1]), dtype=v.dtype)
                    rk[..., :t_len, :] = k
                    rv[..., :t_len, :] = v
                    self.keys = rk
                    self.values = rv
                else:
                    self.keys = k
                    self.values = v
                return
            self.keys = k
            self.values = v
            self.keep = keep
            self.max_size = max_sz
            self.offset = off
            self._idx = t_len
            if isinstance(self, BufferedRotatingKVCache):
                self.start_position = start_pos
                self.buffer_size = buf_sz
            return
        if isinstance(self, BufferedRotatingKVCache) and int(ms[0]) == 0:
            # gmlx: un-rotate 4-tuple RotatingKVCache snapshots onto buffered
            # temporal-order caches (keep == 0) instead of truncating at _idx.
            keep, max_sz, off, idx = ms[:4]
            self.keep = keep
            self.max_size = max_sz
            self.buffer_size = getattr(self, "buffer_size", 64)
            if k is None or v is None or off <= 0 or idx <= 0:
                self.keys = None
                self.values = None
                self.offset = 0
                self._idx = 0
                self.start_position = 0
                return
            t_len = int(k.shape[2])
            if off > max_sz and 0 < idx < t_len:
                k = mx.concatenate([k[..., idx:, :], k[..., :idx, :]], axis=2)
                v = mx.concatenate([v[..., idx:, :], v[..., :idx, :]], axis=2)
            elif idx < t_len:
                k = k[..., :idx, :]
                v = v[..., :idx, :]
                t_len = idx
            self.keys = k
            self.values = v
            self.offset = off
            self._idx = t_len
            self.start_position = max(0, off - t_len)
            return
        self.keys, self.values = k, v
        self.meta_state = snapshot["meta_state"]

    def prefix_cache_merge(self, rows, prefix_lens):
        if any(
            getattr(type(c), "is_paged", False)
            and getattr(type(c), "prefix_cache_merge", None)
            not in (None, RotatingKVCache.prefix_cache_merge)
            for c in rows
        ):
            return None
        if all(isinstance(c, RotatingKVCache) for c in rows):
            return BatchRotatingKVCache.merge(rows)
        return None

    def is_trimmable(self):
        # gmlx: a stashed verify update can be undone.
        if self._mtp_undo is not None:
            return True
        return self.offset < self.max_size

    def _can_trim(self, n):
        # gmlx: n-aware trimmability probe for repeatable MTP rollbacks.
        if n <= 0:
            return True
        if self.offset < self.max_size:
            return n <= self._idx
        undo = self._mtp_undo
        return undo is not None and n <= undo[1].shape[2]

    def trim(self, n):
        release_ring(self)
        # gmlx: an armed verify update past a full window is undone from its
        # stash.
        undo = self._mtp_undo
        if undo is not None:
            if not self.offset < self.max_size:
                return _undo_trim(self, RotatingKVCache, undo, n)
            self._mtp_undo = None
        # gmlx: a trim past the write position raises, and a trim through a
        # buffer in temporal order drops the trimmed columns.
        _check_trim_depth(self, n, self.offset)
        in_order = self.keys is not None and self._idx == self.keys.shape[2]
        n = min(self.offset, n)
        self.offset -= n
        self._idx -= n
        if in_order and n:
            _drop_trimmed(self, self.offset)
        return n

    def to_quantized(self, group_size: int = 64, bits: int = 4) -> QuantizedKVCache:
        raise NotImplementedError("RotatingKVCache Quantization NYI")

    def make_mask(
        self, N: int, window_size: Optional[int] = None, return_array: bool = False
    ):
        if N > 1:
            window_size = window_size or self.max_size
            offset = min(self.max_size - 1, self.offset)
            # gmlx: in the no-trim mode the update keeps every key, so the
            # mask spans the ordered buffer.
            if _sliding_notrim():
                offset = _ordered_size(self)
            if offset + N > window_size or return_array:
                return create_causal_mask(N, offset, window_size=window_size)
            else:
                return "causal"
        else:
            if window_size is None:
                return None
            # May need a mask for when window_size < max_size
            if self.offset >= window_size and self.max_size > window_size:
                idx = self._idx
                if idx >= self.max_size:
                    idx = 0
                if self.offset < self.max_size:
                    mask_size = self.offset + 1
                else:
                    mask_size = self.max_size
                mask = mx.arange(mask_size) >= (mask_size - window_size)
                mask = mx.roll(mask, shift=idx + 1)
                return mask

    @classmethod
    def merge(cls, caches):
        # gmlx: as KVCache.merge (check_padded_merge).
        check_padded_merge(cls, caches)
        return BatchRotatingKVCache.merge(caches)

    def empty(self):
        return self.keys is None

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


_ARRAYS_POOL_OK = None


def _arrays_pool_enabled() -> bool:
    """True when fixed-slot ArraysCache pooling is enabled and supported by
    mlx-kquant (``GMLX_ARRAYS_CACHE_POOL=0`` disables)."""
    global _ARRAYS_POOL_OK
    if _ARRAYS_POOL_OK is None:
        ok = False
        if os.environ.get("GMLX_ARRAYS_CACHE_POOL", "1") not in (
            "0",
            "false",
            "False",
            "no",
            "off",
            "",
        ):
            try:
                import mlx_kquant as _kq

                ok = hasattr(_kq, "slot_write") and hasattr(
                    _kq, "gdn_decode_slotted"
                )
            except ImportError:
                ok = False
        _ARRAYS_POOL_OK = ok
    return _ARRAYS_POOL_OK


def _pool_cap_for(needed: int) -> int:
    cap = 8
    while cap < needed:
        cap *= 2
    return cap


class ArraysCache(_BaseCache):
    _pooled = False
    _pool = None
    _conv_alt = None
    _state_alt = None
    _slots = None
    _free = None
    _slots_arr = None
    _pool_cap = 0

    def memory_profile(self, token_count):
        if self._slots is not None:
            size = self.nbytes
            return CacheMemory(
                source_bytes=size,
                fixed_bytes=size,
                bytes_per_token=0.0,
            )
        size = cache_nbytes(self)
        fixed = cache_nbytes(self.state)
        return CacheMemory(
            source_bytes=size,
            fixed_bytes=fixed,
            bytes_per_token=max(0, size - fixed) / max(1, token_count),
        )

    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        instance._left_padding = None
        instance._left_padding_advance = 0
        instance._lengths = None
        instance._lengths_advance = 0
        instance._speculation = None
        instance._speculation_generation = 0
        instance.metadata_revision = 0
        return instance

    def __init__(
        self,
        size,
        left_padding: Optional[List[int]] = None,
        *,
        pooled: bool = False,
    ):
        self.cache = [None] * size
        if pooled and _arrays_pool_enabled():
            self._pooled = True
        if left_padding:
            self.left_padding = mx.array(left_padding)

    @property
    def left_padding(self):
        if self._left_padding is None:
            return None
        if self._left_padding_advance == 0:
            return self._left_padding
        return self._left_padding - self._left_padding_advance

    @left_padding.setter
    def left_padding(self, value):
        self._left_padding = value
        self._left_padding_advance = 0

    @property
    def lengths(self):
        if self._lengths is None:
            return None
        if self._lengths_advance == 0:
            return self._lengths
        return self._lengths - self._lengths_advance

    @lengths.setter
    def lengths(self, value):
        self._lengths = value
        self._lengths_advance = 0

    @property
    def is_pooled(self) -> bool:
        return self._slots is not None

    @property
    def batch_size(self):
        if self._slots is not None:
            return len(self._slots)
        for c in self.cache:
            if c is not None:
                return c.shape[0]
        if self._left_padding is not None:
            return self._left_padding.size
        elif self._lengths is not None:
            return self._lengths.size
        else:
            return 1

    def _ensure_slots_arr(self) -> mx.array:
        arr = self._slots_arr
        if arr is None:
            arr = mx.array(self._slots, dtype=mx.int32)
            self._slots_arr = arr
        return arr

    def _init_pool(self, min_cap: int) -> None:
        import mlx_kquant as kq

        B = self.batch_size
        cap = _pool_cap_for(max(min_cap, B))
        n = len(self.cache)
        n_pool = min(2, n)
        pool: List[Optional[mx.array]] = [None] * n_pool
        conv_alt = None
        state_alt = None
        init_slots = mx.arange(B, dtype=mx.int32) if B > 0 else None
        for e in range(n_pool):
            arr = self.cache[e]
            if arr is None:
                continue
            buf = mx.zeros((cap, *arr.shape[1:]), dtype=arr.dtype)
            if B > 0:
                buf = kq.slot_write(buf, arr, init_slots)
            pool[e] = buf
            if e == 0:
                conv_alt = mx.zeros((cap, *arr.shape[1:]), dtype=arr.dtype)
            elif e == 1:
                state_alt = mx.zeros((cap, *arr.shape[1:]), dtype=arr.dtype)
            self.cache[e] = None
        self._pool = pool
        self._conv_alt = conv_alt
        self._state_alt = state_alt
        self._slots = list(range(B))
        self._free = list(range(B, cap))
        self._slots_arr = None
        self._pool_cap = cap

    def _grow_pool(self, min_cap: int) -> None:
        import mlx_kquant as kq

        B = len(self._slots)
        new_cap = _pool_cap_for(max(min_cap, B))
        old_slots = self._ensure_slots_arr() if B > 0 else None
        new_slots = mx.arange(B, dtype=mx.int32) if B > 0 else None
        new_pool: List[Optional[mx.array]] = [None] * len(self._pool)
        conv_alt = None
        state_alt = None
        for e, p in enumerate(self._pool):
            if p is None:
                continue
            buf = mx.zeros((new_cap, *p.shape[1:]), dtype=p.dtype)
            if B > 0:
                active = mx.take(p, old_slots, axis=0)
                buf = kq.slot_write(buf, active, new_slots)
            new_pool[e] = buf
            if e == 0:
                conv_alt = mx.zeros((new_cap, *p.shape[1:]), dtype=p.dtype)
            elif e == 1:
                state_alt = mx.zeros((new_cap, *p.shape[1:]), dtype=p.dtype)
        self._pool = new_pool
        self._conv_alt = conv_alt
        self._state_alt = state_alt
        self._slots = list(range(B))
        self._free = list(range(B, new_cap))
        self._slots_arr = None
        self._pool_cap = new_cap

    def _unpool(self) -> None:
        if self._slots is None:
            return
        B = len(self._slots)
        n_pool = len(self._pool)
        if B == 0:
            for e in range(n_pool):
                p = self._pool[e]
                self.cache[e] = (
                    mx.zeros((0, *p.shape[1:]), dtype=p.dtype)
                    if p is not None
                    else None
                )
        else:
            sa = self._ensure_slots_arr()
            for e in range(n_pool):
                p = self._pool[e]
                self.cache[e] = (
                    mx.take(p, sa, axis=0) if p is not None else None
                )
        self._pool = None
        self._conv_alt = None
        self._state_alt = None
        self._slots = None
        self._free = None
        self._slots_arr = None
        self._pool_cap = 0

    def slotted_gdn(self):
        """Return ``(conv_in, conv_alt, state_in, state_alt, slots_arr)`` when
        this cache is in fixed-slot pool mode and ready for ping-pong slotted
        GDN decode, else ``None``."""
        if (
            self._slots is None
            or self._pool is None
            or len(self._pool) < 2
            or self._pool[0] is None
            or self._pool[1] is None
            or self._conv_alt is None
            or self._state_alt is None
            or self._speculation is not None
            or self._lengths is not None
        ):
            return None
        return (
            self._pool[0],
            self._conv_alt,
            self._pool[1],
            self._state_alt,
            self._ensure_slots_arr(),
        )

    def commit_slotted_gdn(self, conv_out: mx.array, state_out: mx.array) -> None:
        """Commit outputs of a slotted GDN decode step, swapping both the
        ping-pong conv and recurrent state pool buffers."""
        old_conv = self._pool[0]
        self._pool[0] = conv_out
        self._conv_alt = old_conv
        old_state = self._pool[1]
        self._pool[1] = state_out
        self._state_alt = old_state

    def pool_eval_arrays(self) -> list:
        """Return all backing arrays of this cache without triggering gather
        copies on pooled slots."""
        if self._slots is None:
            out = [a for a in self.cache if isinstance(a, mx.array)]
            if isinstance(self._left_padding, mx.array):
                out.append(self._left_padding)
            if isinstance(self._lengths, mx.array):
                out.append(self._lengths)
            return out
        out = [a for a in self._pool if isinstance(a, mx.array)]
        out.extend(a for a in self.cache[len(self._pool):] if isinstance(a, mx.array))
        if isinstance(self._conv_alt, mx.array):
            out.append(self._conv_alt)
        if isinstance(self._state_alt, mx.array):
            out.append(self._state_alt)
        if isinstance(self._slots_arr, mx.array):
            out.append(self._slots_arr)
        if isinstance(self._left_padding, mx.array):
            out.append(self._left_padding)
        if isinstance(self._lengths, mx.array):
            out.append(self._lengths)
        return out

    def __setitem__(self, idx, value):
        if self._slots is None:
            self.cache[idx] = value
            return
        if isinstance(idx, slice):
            self._unpool()
            self.cache[idx] = value
            return
        orig_idx = idx
        if idx < 0:
            idx += len(self.cache)
        if not (0 <= idx < len(self._pool)):
            self.cache[orig_idx] = value
            return
        if value is None:
            self._pool[idx] = None
            if idx == 0:
                self._conv_alt = None
            elif idx == 1:
                self._state_alt = None
            return
        if value.shape[0] != len(self._slots):
            self._unpool()
            self.cache[idx] = value
            return
        import mlx_kquant as kq

        p = self._pool[idx]
        if (
            p is None
            or p.shape[1:] != value.shape[1:]
            or p.dtype != value.dtype
        ):
            p = mx.zeros((self._pool_cap, *value.shape[1:]), dtype=value.dtype)
            if idx == 0:
                self._conv_alt = mx.zeros(
                    (self._pool_cap, *value.shape[1:]), dtype=value.dtype
                )
            elif idx == 1:
                self._state_alt = mx.zeros(
                    (self._pool_cap, *value.shape[1:]), dtype=value.dtype
                )
        if len(self._slots) > 0:
            p = kq.slot_write(p, value, self._ensure_slots_arr())
        self._pool[idx] = p

    def __getitem__(self, idx):
        if self._slots is None:
            return self.cache[idx]
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self.cache)))]
        orig_idx = idx
        if idx < 0:
            idx += len(self.cache)
        if not (0 <= idx < len(self._pool)):
            return self.cache[orig_idx]
        p = self._pool[idx]
        if p is None:
            return None
        if len(self._slots) == 0:
            return mx.zeros((0, *p.shape[1:]), dtype=p.dtype)
        return mx.take(p, self._ensure_slots_arr(), axis=0)

    @property
    def is_speculating(self):
        """Whether this cache is recording a bounded speculative timeline."""
        return self._speculation is not None

    @property
    def history_capacity(self):
        """Maximum post-token states retained per slot in the current window."""
        return 0 if self._speculation is None else self._speculation["length"]

    def _recorded_length(self, index):
        record = self._speculation["records"].get(index)
        if record is None:
            return 0
        if record[0] == "window":
            return record[1].shape[1] - record[2]
        return 1 if record[1] is None else record[1].shape[1] + 1

    def update_recurrent(self, index, length, update):
        """Run a state transition and retain only the requested temporal history.

        ``update(state, state_steps)`` returns output, final state, and optional
        intermediate states. The operator knows how to produce states; this
        cache owns whether and how many to retain. Both one block update and
        several smaller updates can fill the same bounded window.
        """
        if self._slots is not None:
            self._unpool()
        if length < 1:
            raise ValueError("Recurrent updates must contain at least one token.")
        if self.history_capacity:
            if self._recorded_length(index) + length > self.history_capacity:
                raise ValueError("Recurrent update exceeds the cache history capacity.")
            state_steps = length - 1 if length > 1 else None
        else:
            state_steps = None
        result = update(self.cache[index], state_steps)
        output, state = result[:2]
        if self.history_capacity:
            intermediate = result[2] if len(result) > 2 else None
            if (0 if intermediate is None else intermediate.shape[1]) != length - 1:
                raise ValueError(
                    "Recurrent update did not return the requested history."
                )
            self.record_speculative_states(index, intermediate, state)
        self.cache[index] = state
        return output, state

    def update_window(self, index, source, width, *, lengths=None):
        """Store the trailing causal window and retain its temporal views."""
        if self._slots is not None:
            self._unpool()
        width = int(width)
        length = source.shape[1] - width
        if width < 0 or length < 0:
            raise ValueError("Invalid causal cache window width.")
        if self.history_capacity:
            self.record_speculative_window(index, source, width)
        if lengths is None:
            state = mx.contiguous(source[:, length : length + width])
        else:
            positions = mx.clip(lengths, 0, length)[:, None] + mx.arange(width)
            positions = positions.reshape(*positions.shape, *([1] * (source.ndim - 2)))
            state = mx.take_along_axis(source, positions, axis=1)
        self.cache[index] = state
        return state

    def start_speculation(self, length: int) -> int:
        """Start recording state transitions for a speculative block.

        Cache-aware operators use ``update_recurrent`` or ``update_window``;
        the cache retains recurrent states or views into causal-window inputs.
        The records exist only for the active block and are discarded when the
        next block starts or the transaction is committed.
        """
        if self._slots is not None:
            self._unpool()
        length = int(length)
        if length < 1:
            raise ValueError("Speculative cache length must be positive.")
        self._speculation_generation += 1
        self._speculation = {
            "generation": self._speculation_generation,
            "length": length,
            "initial_state": list(self.cache),
            "initial_metadata": (
                self._left_padding,
                self._left_padding_advance,
                self._lengths,
                self._lengths_advance,
            ),
            "settled": {},
            "records": {},
        }
        return self._speculation_generation

    def record_speculative_states(
        self,
        index: int,
        intermediate_states: Optional[mx.array],
        final_state: mx.array,
    ) -> None:
        """Record post-token recurrent states for one cache slot.

        ``intermediate_states[:, i]`` is the state after token ``i`` of this
        update. Keeping ``final_state`` separately avoids a concatenation and
        duplicate full-state allocation for a single block update.
        """
        transaction = self._speculation
        if transaction is None:
            return
        index = int(index)
        length = 1 if intermediate_states is None else intermediate_states.shape[1] + 1
        previous = transaction["records"].get(index)
        if self._recorded_length(index) + length > self.history_capacity:
            raise ValueError("Recurrent update exceeds the cache history capacity.")
        if previous is not None:
            if previous[0] != "states":
                raise ValueError("A cache slot cannot change its temporal state kind.")
            parts = [previous[1], previous[2][:, None], intermediate_states]
            intermediate_states = mx.concatenate(
                [part for part in parts if part is not None], axis=1
            )
        transaction["records"][index] = (
            "states",
            intermediate_states,
            final_state,
        )

    def record_speculative_window(
        self,
        index: int,
        source: mx.array,
        width: int,
    ) -> None:
        """Record fixed-width temporal states as views into ``source``.

        ``source[:, t:t + width]`` is the cache state after retaining ``t``
        tokens from the active block. This covers short convolutions, token
        histories, and similar causal windows without materializing a stack.
        """
        transaction = self._speculation
        if transaction is None:
            return
        width = int(width)
        if width < 0:
            raise ValueError("Speculative cache window width cannot be negative.")
        index = int(index)
        length = source.shape[1] - width
        if length < 0 or self._recorded_length(index) + length > self.history_capacity:
            raise ValueError("Window update exceeds the cache history capacity.")
        previous = transaction["records"].get(index)
        if previous is not None:
            if previous[0] != "window" or previous[2] != width:
                raise ValueError("A cache slot cannot change its temporal window.")
            source = mx.concatenate([previous[1], source[:, width:]], axis=1)
        transaction["records"][index] = ("window", source, width)

    @staticmethod
    def _select_speculative_states(record, initial, lengths, total):
        _, intermediate, final = record
        if len(set(lengths)) == 1:
            keep = lengths[0]
            if keep == 0:
                return initial
            if keep == total:
                return final
            return intermediate[:, keep - 1]

        keep = mx.array(lengths, dtype=mx.int32)
        batch = len(lengths)
        if intermediate is None:
            selected = final
        else:
            indices = mx.clip(keep - 1, 0, intermediate.shape[1] - 1)
            indices = indices.reshape(batch, 1, *([1] * (intermediate.ndim - 2)))
            selected = mx.take_along_axis(intermediate, indices, axis=1).squeeze(1)
            final_rows = (keep == total).reshape(batch, *([1] * (final.ndim - 1)))
            selected = mx.where(final_rows, final, selected)

        if any(length == 0 for length in lengths):
            if initial is None:
                initial = mx.zeros_like(final)
            initial_rows = (keep == 0).reshape(batch, *([1] * (final.ndim - 1)))
            selected = mx.where(initial_rows, initial, selected)
        return selected

    @staticmethod
    def _select_speculative_window(record, lengths):
        _, source, width = record
        if len(set(lengths)) == 1:
            keep = lengths[0]
            return mx.contiguous(source[:, keep : keep + width])
        positions = mx.array(lengths, dtype=mx.int32)[:, None] + mx.arange(width)
        positions = positions.reshape(*positions.shape, *([1] * (source.ndim - 2)))
        return mx.take_along_axis(source, positions, axis=1)

    def _invalidate_derived_metadata(self):
        self.metadata_revision += 1

    def _restore_speculative_metadata(self, lengths, initial_metadata):
        left_padding, left_advance, valid_lengths, lengths_advance = initial_metadata
        pad_bound, len_bound = self._block_bounds()
        if len(set(lengths)) == 1:
            keep = lengths[0]
            self._left_padding = left_padding
            self._left_padding_advance = left_advance + (
                keep if left_padding is not None else 0
            )
            self._lengths = valid_lengths
            self._lengths_advance = lengths_advance + (
                keep if valid_lengths is not None else 0
            )
        else:
            keep = mx.array(lengths, dtype=mx.int32)
            self._left_padding = (
                None if left_padding is None else left_padding - left_advance - keep
            )
            self._left_padding_advance = 0
            self._lengths = (
                None
                if valid_lengths is None
                else valid_lengths - lengths_advance - keep
            )
            self._lengths_advance = 0
            # The host bounds follow the ragged restore as bounds: the
            # largest padding drops by at least the smallest accept and the
            # smallest length by at most the largest one. A verdict from
            # them can only keep the stock path longer, never admit a
            # padded row, and the next step reads nothing. The slack
            # uneven accepts leave stays across advances and adds up
            # across ragged commits, at most the spread of a block's
            # accepts each; a setter (filter, extend, prepare, finalize)
            # rebinds the array and the next read is fresh.
            if pad_bound is not None:
                pad_bound -= left_advance + min(lengths)
            if len_bound is not None:
                len_bound -= lengths_advance + max(lengths)
        self._bind_host_bounds(pad_bound, len_bound)
        self._invalidate_derived_metadata()

    def validate_speculation(self, lengths, generation: Optional[int] = None):
        transaction = self._speculation
        if transaction is None:
            raise RuntimeError("No speculative cache transaction is active.")
        if generation is not None and generation != transaction["generation"]:
            raise RuntimeError("Attempted to commit a stale cache transaction.")

        total = transaction["length"]
        lengths = _speculative_lengths(lengths, self.batch_size, total)
        records = transaction["records"]
        initial_state = transaction["initial_state"]
        missing = [
            index
            for index, (initial, current) in enumerate(zip(initial_state, self.cache))
            if initial is not current and index not in records
        ]
        if missing:
            raise RuntimeError(
                "Speculative cache state changed without temporal records for "
                f"slots {missing}."
            )
        if any(self._recorded_length(index) != total for index in records):
            raise RuntimeError("Temporal cache history does not cover the full window.")
        return transaction, lengths

    def commit_speculation(self, lengths, generation: Optional[int] = None) -> None:
        """Keep a per-row prefix of the active speculative block."""
        transaction, lengths = self.validate_speculation(lengths, generation)
        total = transaction["length"]

        initial_state = transaction["initial_state"]
        for index, record in transaction["records"].items():
            if record[0] == "states":
                self.cache[index] = self._select_speculative_states(
                    record,
                    initial_state[index],
                    lengths,
                    total,
                )
            else:
                self.cache[index] = self._select_speculative_window(record, lengths)
        self._restore_speculative_metadata(
            lengths,
            transaction["initial_metadata"],
        )
        self._speculation = None

    def abort_speculation(self, generation: Optional[int] = None) -> None:
        """Restore the state that preceded the active speculative block."""
        transaction = self._speculation
        if transaction is None:
            return
        if generation is not None and generation != transaction["generation"]:
            raise RuntimeError("Attempted to abort a stale cache transaction.")
        self.cache = transaction["initial_state"]
        pad_bound, len_bound = self._block_bounds()
        (
            self._left_padding,
            self._left_padding_advance,
            self._lengths,
            self._lengths_advance,
        ) = transaction["initial_metadata"]
        self._bind_host_bounds(pad_bound, len_bound)
        self._invalidate_derived_metadata()
        self._speculation = None

    @property
    def state(self):
        if self._slots is not None:
            return [self[i] for i in range(len(self.cache))]
        return self.cache

    @state.setter
    def state(self, v):
        if self._slots is not None:
            self._pool = None
            self._conv_alt = None
            self._state_alt = None
            self._slots = None
            self._free = None
            self._slots_arr = None
            self._pool_cap = 0
        self.cache = v

    def prefix_cache_snapshot(self):
        if self._slots is not None:
            self._unpool()
        return {
            "state": self.state,
            "meta_state": self.meta_state,
            "left_padding": self.left_padding,
            "lengths": self.lengths,
        }

    def prefix_cache_restore(self, snapshot):
        super().prefix_cache_restore(snapshot)
        self.left_padding = snapshot.get("left_padding")
        self.lengths = snapshot.get("lengths")

    def prefix_cache_merge(self, rows, prefix_lens):
        if all(isinstance(c, ArraysCache) for c in rows):
            return self.merge(rows)
        return None

    def filter(self, batch_indices):
        """
        In-place filter to keep just the given indices in the cache.
        """
        if self._slots is not None:
            raw_keep = (
                batch_indices.tolist()
                if isinstance(batch_indices, mx.array)
                else list(batch_indices)
            )
            n_cur = len(self._slots)
            keep = [int(i) + n_cur if int(i) < 0 else int(i) for i in raw_keep]
            kept_set = set(keep)
            if len(kept_set) != len(keep):
                # Duplicate indices cannot alias one physical pool slot safely.
                self._unpool()
                self.cache = [
                    c[batch_indices] if c is not None else None for c in self.cache
                ]
                if self.left_padding is not None:
                    self.left_padding = self.left_padding[batch_indices]
                if self.lengths is not None:
                    self.lengths = self.lengths[batch_indices]
                return
            freed = [
                self._slots[i]
                for i in range(n_cur)
                if i not in kept_set
            ]
            self._slots = [self._slots[i] for i in keep]
            if freed:
                self._free.extend(freed)
                self._free.sort()
            self._slots_arr = None
            n_pool = len(self._pool)
            for e in range(n_pool, len(self.cache)):
                if self.cache[e] is not None:
                    self.cache[e] = self.cache[e][batch_indices]
            if self.left_padding is not None:
                self.left_padding = self.left_padding[batch_indices]
            if self.lengths is not None:
                self.lengths = self.lengths[batch_indices]
            return
        self.cache = [c[batch_indices] if c is not None else None for c in self.cache]
        if self.left_padding is not None:
            self.left_padding = self.left_padding[batch_indices]
        if self.lengths is not None:
            self.lengths = self.lengths[batch_indices]

    def extend(self, other):
        """
        In-place extend this cache with the other cache.
        """

        a_batch = self.batch_size
        b_batch = other.batch_size

        def cat(a, b):
            shape = dtype = None
            if a is not None:
                shape = a.shape
                dtype = a.dtype
            if b is not None:
                shape = b.shape
                dtype = b.dtype

            if shape is None:
                return None

            if a is None:
                a = mx.zeros((a_batch,) + shape[1:], dtype=dtype)
            if b is None:
                b = mx.zeros((b_batch,) + shape[1:], dtype=dtype)

            return mx.concatenate([a, b])

        if (
            self._pooled
            and self._speculation is None
            and not other.is_speculating
            and self._lengths is None
            and other._lengths is None
            and len(self.cache) == len(other.cache)
        ):
            import mlx_kquant as kq

            if self._slots is None:
                self._init_pool(a_batch + b_batch)
            elif len(self._slots) + b_batch > self._pool_cap:
                self._grow_pool(len(self._slots) + b_batch)
            dst_slots = [self._free.pop(0) for _ in range(b_batch)]
            dst_arr = mx.array(dst_slots, dtype=mx.int32) if b_batch > 0 else None
            n_pool = len(self._pool)
            for e in range(n_pool):
                p = self._pool[e]
                o = other[e]
                if p is None and o is None:
                    continue
                if p is None:
                    p = mx.zeros((self._pool_cap, *o.shape[1:]), dtype=o.dtype)
                    if e == 0:
                        self._conv_alt = mx.zeros(
                            (self._pool_cap, *o.shape[1:]), dtype=o.dtype
                        )
                    elif e == 1:
                        self._state_alt = mx.zeros(
                            (self._pool_cap, *o.shape[1:]), dtype=o.dtype
                        )
                if o is None:
                    o = mx.zeros((b_batch, *p.shape[1:]), dtype=p.dtype)
                elif o.dtype != p.dtype:
                    o = o.astype(p.dtype)
                if b_batch > 0:
                    p = kq.slot_write(p, o, dst_arr)
                self._pool[e] = p
            for e in range(n_pool, len(self.cache)):
                self.cache[e] = cat(self.cache[e], other[e])
            self._slots.extend(dst_slots)
            self._slots_arr = None
            self.left_padding = cat(self.left_padding, other.left_padding)
            self.lengths = cat(self.lengths, other.lengths)
            return

        if self._slots is not None:
            self._unpool()
        self.cache = [cat(c, other[i]) for i, c in enumerate(self.cache)]
        self.left_padding = cat(self.left_padding, other.left_padding)
        self.lengths = cat(self.lengths, other.lengths)

    def extract(self, idx):
        if self._slots is not None:
            if idx < 0:
                idx += len(self._slots)
            if not (0 <= idx < len(self._slots)):
                raise IndexError(idx)
            s = self._slots[idx]
            n_pool = len(self._pool)
            s_arr = mx.array([s], dtype=mx.int32)
            cache = type(self)(len(self.cache), pooled=self._pooled)
            cache.cache = [
                mx.take(p, s_arr, axis=0) if p is not None else None
                for p in self._pool
            ] + [
                c[idx : idx + 1] if c is not None else None
                for c in self.cache[n_pool:]
            ]
            return cache
        cache = (
            type(self)(len(self.cache), pooled=True)
            if self._pooled
            else type(self)(len(self.cache))
        )
        cache.cache = [c[idx : idx + 1] if c is not None else None for c in self.cache]
        return cache

    def prepare(self, lengths=None, **kwargs):
        self.lengths = mx.array(lengths)
        # A lengths layout is right-padded, and make_mask prefers
        # left_padding: drop the zeros a merge or the engine seeded.
        if lengths is not None:
            self.left_padding = None

    def finalize(self):
        self.lengths = None
        self.left_padding = None

    def advance(self, N):
        if self._lengths is not None:
            self._lengths_advance += N
        if self._left_padding is not None:
            self._left_padding_advance += N

    def make_mask(self, N: int):
        if self.left_padding is not None:
            pos = mx.arange(N)
            return pos >= self.left_padding[:, None]
        elif self.lengths is not None:
            pos = mx.arange(N)
            return pos < self.lengths[:, None]
        else:
            return None

    def mask_excludes_nothing(self, N: int) -> bool:
        """Whether ``make_mask(N)`` admits every entry, decided on the host.

        A left padding mask admits everything when no row's padding is
        still ahead, a lengths mask when every row has at least N tokens
        left. The bound of an array is read when it is first asked about
        and advanced as an integer after that; the end of a speculative
        block and a subclass that settles its advance carry it to the
        arrays they bind. So asking on every decode step never waits for
        the GPU. The memo attrs are set on first use, like the
        model-level memos the recurrent layers keep here."""
        if self._left_padding is not None:
            base = self._left_padding
            if not base.size:
                return True
            memo = getattr(self, "_left_padding_max", None)
            if memo is None or memo[0] is not base:
                memo = (base, int(mx.max(base)))
                self._left_padding_max = memo
            return memo[1] - self._left_padding_advance <= 0
        if self._lengths is not None:
            base = self._lengths
            if not base.size:
                return True
            memo = getattr(self, "_lengths_min", None)
            if memo is None or memo[0] is not base:
                memo = (base, int(mx.min(base)))
                self._lengths_min = memo
            return memo[1] - self._lengths_advance >= N
        return True

    def _block_bounds(self):
        """The host bounds of the arrays the active speculative block
        saved, from the memos as they stand when it ends: one keyed on the
        saved array itself, or on a rebinding of it that a subclass
        settled and recorded with its distance in steps. None for an
        array with neither."""
        block = self._speculation
        saved = block["initial_metadata"]
        settled = block["settled"]
        bounds = []
        for slot, array, attr in (
            (0, self._left_padding, "_left_padding_max"),
            (2, self._lengths, "_lengths_min"),
        ):
            memo = getattr(self, attr, None)
            bound = None
            if memo is not None and memo[0] is array:
                if saved[slot] is array:
                    bound = memo[1]
                elif slot in settled and settled[slot][0] is array:
                    bound = memo[1] + settled[slot][1]
            bounds.append(bound)
        return bounds

    def _bind_host_bounds(self, pad_bound, len_bound):
        """Key the bounds of the arrays a speculative block saved on the
        arrays its end bound. A subclass that rebinds the arrays on advance
        moves them along from here."""
        if pad_bound is not None:
            self._left_padding_max = (self._left_padding, pad_bound)
        if len_bound is not None:
            self._lengths_min = (self._lengths, len_bound)

    @classmethod
    def merge(cls, caches):
        n_state = len(caches[0].cache)
        B = len(caches)
        want_pool = any(c._pooled for c in caches)
        cache = cls(n_state, pooled=True) if want_pool else cls(n_state)

        # All caches are empty so return early
        if all(c.empty() for c in caches):
            cache.left_padding = mx.array([0] * B)
            return cache

        for e in range(n_state):
            c_init = next((c[e] for c in caches if c[e] is not None), None)
            if c_init is None:
                continue
            shape = list(c_init.shape)
            shape[0] = B
            cache[e] = mx.zeros(shape, c_init.dtype)
            for i in range(B):
                if caches[i][e] is None:
                    continue
                cache[e][i : i + 1] = caches[i][e]
        return cache

    def empty(self):
        if self._slots is not None:
            return all(state is None for state in self._pool) and all(
                state is None for state in self.cache[len(self._pool):]
            )
        return all(state is None for state in self.cache)

    @property
    def nbytes(self):
        if self._slots is not None:
            arrays = {
                id(c): c for c in self._pool if isinstance(c, mx.array)
            }
            for c in self.cache[len(self._pool):]:
                if isinstance(c, mx.array):
                    arrays[id(c)] = c
            if isinstance(self._conv_alt, mx.array):
                arrays[id(self._conv_alt)] = self._conv_alt
            if isinstance(self._state_alt, mx.array):
                arrays[id(self._state_alt)] = self._state_alt
            return sum(array.nbytes for array in arrays.values())
        arrays = {id(c): c for c in self.cache if isinstance(c, mx.array)}
        if self._speculation is not None:
            for value in self._speculation["initial_state"]:
                if isinstance(value, mx.array):
                    arrays[id(value)] = value
            for record in self._speculation["records"].values():
                for value in record[1:]:
                    if isinstance(value, mx.array):
                        arrays[id(value)] = value
        return sum(array.nbytes for array in arrays.values())


def _chunked_as_kv(c):
    kv = KVCache()
    if c.keys is not None:
        kv.keys, kv.values, kv.offset = c.keys, c.values, c.offset
    return kv


class ChunkedKVCache(_BaseCache):
    step = 256
    _kv_routed = True

    def memory_profile(self, token_count):
        profile = _kv_memory_profile(self, token_count)
        # A trimmed prefix can be followed by a partially filled allocation block.
        return replace(
            profile,
            fixed_bytes=ceil((self.step - 1) * profile.bytes_per_token),
            step=1,
            window_size=self.chunk_size + 1,
        )

    def __init__(self, chunk_size):
        self.keys = None
        self.values = None
        self.offset = 0
        self.chunk_size = chunk_size
        self.start_position = 0

    def maybe_trim_front(self):
        # Maintain the cache below the chunk size.
        #
        # Trim on the number of valid cached tokens, not on the allocated
        # buffer width: update_and_fetch pads the buffer up to a multiple of
        # ``step``, so ``self.keys.shape[2]`` overstates how much live data is
        # there and the old arithmetic dropped up to ``step - 1`` valid tokens
        # off the front of the attention window on every trim.
        if self.keys is None:
            return
        valid = self.offset - self.start_position
        if valid > self.chunk_size:
            trim = valid - self.chunk_size
            self.start_position += trim
            self.keys = self.keys[..., trim:valid, :]
            self.values = self.values[..., trim:valid, :]

    def update_and_fetch(self, keys, values):
        prev = self.offset - self.start_position
        if self.keys is None or (prev + keys.shape[2]) > self.keys.shape[2]:
            B, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            n_steps = (self.step + keys.shape[2] - 1) // self.step
            k_shape = (B, n_kv_heads, n_steps * self.step, k_head_dim)
            v_shape = (B, n_kv_heads, n_steps * self.step, v_head_dim)
            new_k = mx.zeros(k_shape, _grow_dtype(self.keys, keys))
            new_v = mx.zeros(v_shape, _grow_dtype(self.values, values))
            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v
            if self._kv_routed:
                mark_fresh(self, prev)

        self.offset += keys.shape[2]
        end = self.offset - self.start_position
        # gmlx: in-place append (gmlx/cache/kv_append.py). The regrow keeps
        # its step: the chunk window bounds the buffer.
        kv_write(self, keys, values, prev, end, routed=self._kv_routed)
        return self.keys[..., :end, :], self.values[..., :end, :]

    @property
    def state(self):
        # gmlx: the buffer starts at start_position, so the live rows end at
        # offset - start_position, not at offset.
        end = self.offset - self.start_position
        if end == self.keys.shape[2]:
            return self.keys, self.values
        else:
            return (
                self.keys[..., :end, :],
                self.values[..., :end, :],
            )

    @state.setter
    def state(self, v):
        release(self)
        self.keys, self.values = v
        # from_state builds the cache with __new__.
        self.offset = getattr(self, "start_position", 0) + self.keys.shape[2]

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(self.offset - self.start_position, n)
        self.offset -= n
        return n

    @property
    def meta_state(self):
        return tuple(map(str, (self.chunk_size, self.start_position)))

    @meta_state.setter
    def meta_state(self, v):
        self.chunk_size, self.start_position = map(int, v)
        # gmlx: either setter may run first; the offset counts the trimmed
        # front.
        if getattr(self, "keys", None) is not None:
            self.offset = self.start_position + self.keys.shape[2]

    def prefix_cache_snapshot(self):
        return {
            "state": (self.keys, self.values),
            "meta_state": self.meta_state,
            "offset": self.offset,
        }

    def prefix_cache_restore(self, snapshot):
        self.keys, self.values = snapshot["state"]
        self.meta_state = snapshot["meta_state"]
        self.offset = snapshot["offset"]

    def prefix_cache_merge(self, rows, prefix_lens):
        # gmlx: serve batches a chunked layer as a BatchKVCache, which reads
        # size(), 0 here. Merge the rows as plain KV caches; a row whose
        # front was trimmed no longer holds its whole prefix.
        if all(isinstance(c, ChunkedKVCache) and c.start_position == 0
               for c in rows):
            return BatchKVCache.merge([_chunked_as_kv(c) for c in rows])
        return None

    def empty(self):
        return self.keys is None

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


class CacheList(_BaseCache):
    def __init__(self, *caches):
        self.caches = caches

    def __getitem__(self, idx):
        return self.caches[idx]

    def is_trimmable(self):
        return all(c.is_trimmable() for c in self.caches)

    def trim(self, n):
        for c in self.caches:
            m = c.trim(n)
        return m

    @property
    def state(self):
        return [c.state for c in self.caches]

    def lazy_arrays(self):
        out = []
        for c in self.caches:
            if getattr(c, "is_pooled", False) and callable(
                getattr(c, "pool_eval_arrays", None)
            ):
                out.append(c.pool_eval_arrays())
            elif callable(getattr(c, "lazy_arrays", None)):
                out.append(c.lazy_arrays())
            else:
                out.append(c.state)
        return out

    @state.setter
    def state(self, v):
        for c, s in zip(self.caches, v):
            c.state = s

    @property
    def meta_state(self):
        return (
            [type(c).__name__ for c in self.caches],
            [c.meta_state for c in self.caches],
        )

    @meta_state.setter
    def meta_state(self, v):
        for c, m in zip(self.caches, v[1]):
            c.meta_state = m

    def filter(self, batch_indices):
        """
        In-place filter to keep just the given indices in the cache.
        """
        for c in self.caches:
            c.filter(batch_indices)

    def extend(self, other):
        """
        In-place extend this cache with the other cache.
        """
        for c, o in zip(self.caches, other.caches):
            c.extend(o)

    @classmethod
    def merge(cls, caches):
        # gmlx: a lead member whose class sets ``merge_entries`` takes the
        # entries whole (hy_v4's latent with its indexer cache), so each
        # row keeps the members beside it.
        take = getattr(type(caches[0].caches[0]), "merge_entries", None)
        if take is not None:
            return take(caches)
        cache = cls()
        cache.caches = tuple(
            caches[0].caches[i].merge([c.caches[i] for c in caches])
            for i in range(len(caches[0].caches))
        )
        return cache

    def extract(self, idx):
        return CacheList(*(c.extract(idx) for c in self.caches))

    def prepare(self, **kwargs):
        for c in self.caches:
            c.prepare(**kwargs)

    def finalize(self):
        for c in self.caches:
            c.finalize()

    def size(self):
        return max(c.size() for c in self.caches)

    def empty(self):
        return self.caches[0].empty()

    @property
    def nbytes(self):
        return sum(c.nbytes for c in self.caches)

    @classmethod
    def from_state(cls, state, meta_state):
        obj = cls.__new__(cls)
        obj.caches = [
            globals()[c].from_state(s, m) for s, c, m in zip(state, *meta_state)
        ]
        return obj


def dynamic_roll(x, shifts, axis):
    n = x.shape[axis]
    expand_shifts = (...,) + (None,) * (x.ndim - axis)
    expand_indices = expand_shifts[:-1]
    idx = (mx.arange(n)[expand_indices] - shifts[expand_shifts]) % n
    rolled = mx.take_along_axis(x, idx, axis=axis)
    return rolled


# gmlx: the cascade stamp. The shared-prefix decode route in
# gmlx.upstream.cascade_sdpa stamps a batch cache with ``_gmlx_cascade``,
# {"P": shared prefix length, "tok": each row's packed prompt token bytes,
# in row order}. BatchKVCache and BatchQuantizedKVCache carry it: extend
# derives it again from both sides' token bytes, and filter keeps the
# entries of the rows its indices name.


def _cascade_lcp(rows) -> int:
    """The common prefix length, in tokens, of packed int32 token rows."""
    if not rows or any(not r for r in rows):
        return 0
    if not all(isinstance(r, (bytes, bytearray)) for r in rows):
        return len(os.path.commonprefix(list(rows))) // 4
    # gmlx: binary search on 4-byte token boundaries via C memcmp instead of
    # os.path.commonprefix's byte-by-byte Python loop over deep prompts.
    first = rows[0]
    hi = len(first) // 4
    if hi == 0:
        return 0
    for row in rows[1:]:
        hi = min(hi, len(row) // 4)
        if hi == 0:
            return 0
        if first[: hi * 4] == row[: hi * 4]:
            continue
        lo = 0
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if first[: mid * 4] == row[: mid * 4]:
                lo = mid
            else:
                hi = mid - 1
        hi = lo
        if hi == 0:
            return 0
    return hi


def _cascade_merge(a, b):
    """The stamp of a batch that extend forms from stamps ``a`` (this
    cache's rows) and ``b`` (the rows it takes in), or None when either
    side is unstamped or the shared prefix is gone."""
    if a is None or b is None:
        return None
    P = _cascade_lcp([a["tok"][0][: 4 * a["P"]], b["tok"][0][: 4 * b["P"]]])
    if P <= 0:
        return None
    return {"P": P, "tok": a["tok"] + b["tok"]}


def _cascade_extend(cache, other) -> None:
    merged = _cascade_merge(cache.__dict__.get("_gmlx_cascade"),
                            getattr(other, "_gmlx_cascade", None))
    if merged is None:
        cache.__dict__.pop("_gmlx_cascade", None)
    else:
        cache._gmlx_cascade = merged


def _cascade_filter(cache, keep) -> None:
    """Keep the stamp entries of the rows ``keep`` names. A stamp whose rows
    do not cover them is dropped."""
    info = cache.__dict__.get("_gmlx_cascade")
    if info is None:
        return
    ks = keep.tolist() if hasattr(keep, "tolist") else list(keep)
    rows = info["tok"]
    tok = ()
    if all(0 <= int(k) < len(rows) for k in ks):
        tok = tuple(rows[int(k)] for k in ks)
    if tok:
        cache._gmlx_cascade = {"P": info["P"], "tok": tok}
    else:
        cache.__dict__.pop("_gmlx_cascade", None)


class BatchKVCache(_BaseCache):
    step = 256
    _kv_routed = True
    _kv_grid = True
    _right_padding = None

    def __init__(self, left_padding: List[int]):
        """
        The BatchKV cache expects inputs to be left-padded.

        E.g. the following prompts:

            [1, 3, 5]
            [7]
            [2, 6, 8, 9]

        Should be padded like so:

            [0, 1, 3, 5]
            [0, 0, 0, 7]
            [2, 6, 8, 9]

        And ``left_padding`` specifies the amount of padding for each.
        In this case, ``left_padding = [1, 3, 0]``.
        """
        self.keys = None
        self.values = None
        self.left_padding = mx.array(left_padding)
        self.offset = mx.array([-pad for pad in left_padding])
        self._idx = 0

        self._right_padding = None

    # gmlx: row ends (gmlx/cache/row_ends.py). An armed cache's rollback
    # lowers each row's end instead of rolling the row right; None means
    # every row ends at _idx. _idx stays the largest end.
    _row_ends = None
    _row_ends_armed = False

    def _set_row_ends(self, ends):
        """Record per-row ends; equal ends drop back to right-justified rows
        and the write index follows the largest end."""
        if ends:
            self._idx = max(ends)
        if not ends or min(ends) == self._idx:
            self._clear_row_ends()
        else:
            self._row_ends = list(ends)

    def _clear_row_ends(self):
        # The class default reads None; an even cache keeps the instance
        # attributes stock has.
        self.__dict__.pop("_row_ends", None)

    def _append_at_row_ends(self, keys, values):
        """Write each row's ``L`` new rows at its own end."""
        L = keys.shape[2]
        prev = self._idx
        new = [e + L for e in self._row_ends]
        end = max(new)
        if end > self.keys.shape[2]:
            grow(self, keys, values, prev, end, _zeros_rows,
                 grid=self._kv_grid, routed=self._kv_routed)
        # The next even append takes a slice write: these arrays are not the
        # ones the in-place append recorded.
        release(self)
        if keys.dtype != self.keys.dtype:
            keys = keys.astype(self.keys.dtype)
        if values.dtype != self.values.dtype:
            values = values.astype(self.values.dtype)
        idx = (mx.array(self._row_ends, dtype=mx.int32)[:, None]
               + mx.arange(L, dtype=mx.int32)[None, :])[:, None, :, None]
        self.keys = mx.put_along_axis(self.keys, idx, keys, axis=2)
        self.values = mx.put_along_axis(self.values, idx, values, axis=2)
        self.offset = self.offset + L
        self._set_row_ends(new)
        return self.keys[..., :end, :], self.values[..., :end, :]

    def justify_rows(self):
        """Right-justify an uneven cache, the roll finalize does unarmed, and
        drop its row ends."""
        ends = self._row_ends
        if ends is None:
            return
        release(self)
        shift = mx.array([self._idx - e for e in ends], dtype=mx.int32)
        if self.keys is not None:
            self.keys = dynamic_roll(self.keys, shift[:, None], axis=2)
            self.values = dynamic_roll(self.values, shift[:, None], axis=2)
        self.left_padding = self.left_padding + shift
        self._clear_row_ends()

    def update_and_fetch(self, keys, values):
        extra = self.__dict__.get("_extra_deps")
        if extra and int(keys.shape[2]) > 0:
            keys = mx.depends(keys, list(extra))
            self.__dict__.pop("_extra_deps", None)
        if self._row_ends is not None:
            return self._append_at_row_ends(keys, values)
        # gmlx: grid regrow and in-place append (gmlx/cache/kv_append.py).
        prev = self._idx
        end = prev + keys.shape[2]
        routed = self._kv_routed
        if self.keys is None or end > self.keys.shape[2]:
            grow(self, keys, values, prev, end, _zeros_rows,
                 grid=self._kv_grid, routed=routed)
        # gmlx: the offset and the left padding rebind on every change,
        # never add in place, here and in the other batch caches. A layer
        # holds the step's offset array across its update (its rope, then
        # an indexer, a mask or a pool), and an add in place moved that
        # array to the next step's positions.
        self.offset = self.offset + keys.shape[2]
        self._idx = end
        kv_write(self, keys, values, prev, end, routed=routed)
        return self.keys[..., :end, :], self.values[..., :end, :]

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
        if left_padding is not None:
            if self.keys is not None:
                raise ValueError(
                    "Left padding can only be added to an empty BatchKVCache"
                )
            left_padding = mx.array(left_padding)
            # gmlx: rebind, never add in place (see _rows_unpadded).
            self.left_padding = self.left_padding + left_padding
            self.offset = self.offset - left_padding

        if right_padding is not None and max(right_padding) > 0:
            self._right_padding = mx.array(right_padding)

    def finalize(self):
        if self._right_padding is not None:
            release(self)
            if self.keys is None:
                # Some sparse-attention side caches are prepared with the
                # layer cache list but are not updated on single-token decode.
                # There is no appended padding to roll back in that case.
                self._right_padding = None
                return
            padding = self._right_padding
            if self._row_ends_armed:
                # gmlx: each row keeps its own end; nothing moves.
                ends = self._row_ends or [self._idx] * padding.shape[0]
                self.offset = self.offset - padding
                self._right_padding = None
                self._set_row_ends(
                    [e - p for e, p in zip(ends, padding.tolist())])
                return
            self.keys = dynamic_roll(self.keys, padding[:, None], axis=2)
            self.values = dynamic_roll(self.values, padding[:, None], axis=2)
            self.offset = self.offset - padding
            # Rebind, never add in place: gmlx pad memos key on the identity
            # of left_padding.
            self.left_padding = self.left_padding + padding
            self._right_padding = None

    @property
    def state(self):
        k, v = self.keys, self.values
        if k is not None and self._idx < k.shape[2]:
            k = k[..., : self._idx, :]
            v = v[..., : self._idx, :]
        return k, v, self.offset, self.left_padding

    @state.setter
    def state(self, v):
        release(self)
        self.keys, self.values, self.offset, self.left_padding = v
        self._idx = 0 if self.keys is None else self.keys.shape[2]
        self._clear_row_ends()

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(self._idx, n)
        self._idx -= n
        self.offset = self.offset - n
        if self._row_ends is not None:
            self._set_row_ends([e - n for e in self._row_ends])
        return n

    def make_mask(self, N: int, return_array: bool = False, **kwargs):
        # gmlx: a decode step whose rows are unpadded and end together sees
        # every key, as a solo cache's step does. It takes no mask, so it
        # runs the attention kernels a solo step runs: with an all-true mask
        # array, a one-row batch left kq's GQA decode for stock SDPA and
        # differed from the same request alone.
        window = kwargs.get("window_size")
        if (N == 1 and not return_array and self._row_ends is None
                and self._right_padding is None
                and (window is None or self._idx < window)
                and _rows_unpadded(self)):
            return None
        mask = create_causal_mask(
            N, offset=self._idx, left_padding=self.left_padding, **kwargs
        )
        # gmlx: a plain decode mask of even rows is causal over the left
        # padding: record its row starts for the decode SDPA routes.
        if (
            N == 1
            and self._row_ends is None
            and not any(v is not None for v in kwargs.values())
        ):
            from .attention import _register_starts

            _register_starts(mask, self.left_padding)
        return mask

    def filter(self, batch_indices):
        """
        In-place filter to keep just the given indices in the cache.
        """
        release(self)
        kept = (batch_indices.tolist() if isinstance(batch_indices, mx.array)
                else list(batch_indices))
        ends = None
        if self._row_ends is not None:
            ends = [self._row_ends[int(i)] for i in kept]
        if self.keys is not None:
            self.keys = self.keys[batch_indices]
            self.values = self.values[batch_indices]
        self.offset = self.offset[batch_indices]
        self.left_padding = self.left_padding[batch_indices]
        if self._right_padding is not None:
            self._right_padding = self._right_padding[batch_indices]
        if not kept:
            # gmlx: a batch that keeps no row (the native head of a batch
            # that drained whole) goes back to the empty state; the min
            # below has nothing to reduce.
            self.keys = self.values = None
            self._idx = 0
            self._right_padding = None
            self._clear_row_ends()
            self.__dict__.pop("_extra_deps", None)
            _cascade_filter(self, batch_indices)
            return

        # Shift left to reduce padding, clamped to _idx (and min(ends) when
        # _row_ends is active) so cold/mid-prefill survivors keep _idx >= 0
        # and non-negative _row_ends.
        if all(int(x) <= 0 for x in self.offset.tolist()):
            self.keys = self.values = None
            self._idx = 0
            self.left_padding = mx.maximum(0, -self.offset)
            self._clear_row_ends()
            ends = None
        else:
            min_left_pad = int(self.left_padding.min().item())
            shift = min(min_left_pad, max(0, int(self._idx)))
            if ends is not None:
                shift = min(shift, max(0, min(ends)))
            if shift > 0:
                if self.keys is not None:
                    self.keys = self.keys[..., shift:, :]
                    self.values = self.values[..., shift:, :]
                self._idx -= shift
                # gmlx: rebind, never subtract in place (see _rows_unpadded).
                self.left_padding = self.left_padding - shift
                if ends is not None:
                    ends = [e - shift for e in ends]
            if self._idx == 0 and self.keys is not None:
                self.keys = self.values = None
                self._clear_row_ends()
                ends = None
        if ends is not None:
            self._set_row_ends(ends)
        # gmlx: the cascade stamp keeps the surviving rows.
        _cascade_filter(self, batch_indices)

    def extend(self, other):
        """
        In-place extend this cache with the other cache.
        """
        release(self)
        # gmlx: the cascade stamp covers both sides' rows.
        _cascade_extend(self, other)
        if self.keys is None and other.keys is None:
            self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
            self.offset = mx.concatenate([self.offset, other.offset])
            return

        max_idx = max(self._idx, other._idx)
        L1 = L2 = 0
        if self.keys is not None:
            B, H, L1, D = self.keys.shape
            M = self.values.shape[3]
        if other.keys is not None:
            B, H, L2, D = other.keys.shape
            M = other.values.shape[3]
        max_size = max(L1, L2)
        # gmlx: a join of buffers with no spare row takes the grid point,
        # or the first append after it regrows every layer in one graph.
        if max_size == max_idx and self._kv_grid:
            max_size = grid_capacity(max_idx + 1, self.step)

        # gmlx: the joined buffers keep this cache's dtype, or the other's
        # when this one has none.
        kb = self.keys if self.keys is not None else other.keys
        vb = self.values if self.values is not None else other.values

        # Pad the keys and values so they are right-justified
        # with the index and the same size
        def pad(c):
            k, v = c.keys, c.values
            if k is None:
                Bc = c.offset.shape[0]
                k = mx.zeros((Bc, H, 0, D), kb.dtype)
                v = mx.zeros((Bc, H, 0, M), vb.dtype)
            k, v = _keep_dtype(k, kb), _keep_dtype(v, vb)
            left = max_idx - c._idx
            right = max_size - k.shape[2] - left
            if right < 0:
                k = k[..., :right, :]
                v = v[..., :right, :]
                right = 0
            if left != 0 or right != 0:
                pad = [(0, 0), (0, 0), (left, right), (0, 0)]
                # gmlx: past 2^31 elements the stock op misplaces rows on the
                # GPU.
                k = mlx_guards.pad(k, pad)
                v = mlx_guards.pad(v, pad)
            left_padding = c.left_padding + left
            return k, v, c.offset, left_padding

        # gmlx: every row's end moves with its side's left pad. A side with
        # no buffers has no row ends to keep.
        ends = None
        s_ends = self._row_ends if self.keys is not None else None
        o_ends = getattr(other, "_row_ends", None) if other.keys is not None else None
        if s_ends is not None or o_ends is not None:
            ends = [e + max_idx - c._idx
                    for c, own in ((self, s_ends), (other, o_ends))
                    for e in (own or [c._idx] * c.offset.shape[0])]
        self.keys, self.values, self.offset, self.left_padding = map(
            mx.concatenate, zip(*(pad(self), pad(other)))
        )
        self._idx = max_idx
        if ends is not None:
            self._set_row_ends(ends)
        else:
            self._clear_row_ends()

    def extract(self, idx):
        cache = self._row_view(idx)
        if cache.keys is not None:
            cache.keys = mx.contiguous(cache.keys)
            cache.values = mx.contiguous(cache.values)
        return cache

    def _row_view(self, idx):
        """Row ``idx`` over views of this cache's buffers: what ``extract``
        copies, for a caller that makes its own copy of it."""
        cache = _copy_policy_flags(KVCache(), self)
        if self.keys is None or self.values is None:
            return cache
        padding = self.left_padding[idx].item()
        end = self._idx if self._row_ends is None else self._row_ends[idx]
        cache.keys = self.keys[idx : idx + 1, :, padding : end]
        cache.values = self.values[idx : idx + 1, :, padding : end]
        cache.offset = cache.keys.shape[2]
        return cache

    @classmethod
    def merge(cls, caches):
        lengths = [c.size() for c in caches]
        max_length = max(lengths)

        # No cache has content so make an empty one
        if max_length == 0:
            out_empty = BatchKVCache([0] * len(caches))
            for c in caches:
                _copy_policy_flags(out_empty, c)
            return out_empty

        padding = [max_length - length for length in lengths]
        B = len(caches)
        Hk = max(c.keys.shape[1] for c in caches if c.keys is not None)
        Hv = max(c.values.shape[1] for c in caches if c.values is not None)
        Dk = max(c.keys.shape[3] for c in caches if c.keys is not None)
        Dv = max(c.values.shape[3] for c in caches if c.values is not None)
        dt_k = next(iter(c.keys.dtype for c in caches if c.keys is not None))
        dt_v = next(iter(c.values.dtype for c in caches if c.values is not None))

        keys = mx.zeros((B, Hk, max_length, Dk), dtype=dt_k)
        values = mx.zeros((B, Hv, max_length, Dv), dtype=dt_v)
        for i, (p, c) in enumerate(zip(padding, caches)):
            if c.keys is None:
                continue
            keys[i : i + 1, :, p : p + c.offset] = c.keys[..., : c.offset, :]
            values[i : i + 1, :, p : p + c.offset] = c.values[..., : c.offset, :]

        cache = cls(padding)
        cache.keys = keys
        cache.values = values
        cache.offset = cache.offset + keys.shape[2]
        cache._idx = keys.shape[2]
        for c in caches:
            _copy_policy_flags(cache, c)

        return cache

    def size(self):
        return self._idx

    def empty(self):
        return self.keys is None

    @property
    def batch_size(self):
        if self.keys is not None:
            return int(self.keys.shape[0])
        return int(self.left_padding.shape[0])

    def is_single_row(self):
        return self.batch_size == 1

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


class BatchRotatingKVCache(_BaseCache):
    memory_profile = _windowed_memory_profile
    step = 256
    # gmlx: the undo stash of an armed verify update (see set_undo_armed).
    _mtp_undo = None
    # gmlx: the rows' padding and offsets, moved on the host (see HostRow).
    left_padding = HostRow()
    offset = HostRow()

    def __init__(self, max_size, left_padding: List[int]):
        self.keys = None
        self.values = None

        set_host_row(self, "left_padding", left_padding)
        set_host_row(self, "offset", [-pad for pad in left_padding])

        self.max_size = max_size
        self._idx = 0
        self._offset = 0
        self.rotated = False

        # Lengths for right_padded inputs to make sure that padding tokens do
        # not evict valid tokens.
        self._lengths = None

    def _trim(self, trim_size, v, append=None):
        if trim_size > 0:
            v = v[..., trim_size:, :]
        if append is not None:
            return mx.concatenate([v, _keep_dtype(append, v)], axis=2)
        return v

    def _temporal_order(self):
        """
        Rearrange the cache into temporal order.
        """
        if self.rotated:
            self.keys = mx.roll(self.keys, -self._idx, axis=2)
            self.values = mx.roll(self.values, -self._idx, axis=2)
            self._idx = self.keys.shape[2]
            self.rotated = False

    def _update_concat(self, keys, values):
        release_ring(self)
        if self.keys is None:
            self.keys = keys
            self.values = values
        else:
            # Put the keys/values in temporal order to
            # preserve context
            self._temporal_order()

            # Slice off the end if needed
            if self.keys.shape[2] > self._idx:
                self.keys = self.keys[..., : self._idx, :]
                self.values = self.values[..., : self._idx, :]

            # Roll right sequences that are padded to make sure that we don't
            # trim valid cache entries
            if self._lengths is not None:
                roll = mx.maximum(0, self.offset - self._lengths)
                self.keys = dynamic_roll(self.keys, roll[:, None], axis=2)
                self.values = dynamic_roll(self.values, roll[:, None], axis=2)
                # gmlx: rebind, never add in place (see _rows_unpadded).
                self.left_padding = self.left_padding + roll
                self.offset = self.offset - roll

            # The largest size is self.max_size + S - 1 to ensure
            # every token gets at least self.max_size context
            trim_size = self._idx - self.max_size + 1
            if trim_size > 0:
                self._shift_rows("left_padding", -trim_size)
            self.keys = self._trim(trim_size, self.keys, keys)
            self.values = self._trim(trim_size, self.values, values)
        self._shift_rows("offset", keys.shape[2])
        self._offset += keys.shape[2]
        self._idx = self.keys.shape[2]

        # Make sure left_padding and offset are evaluated
        # gmlx: only arrays the rows' roll computed; the host's are constants.
        if self._lengths is not None:
            self.keys = mx.depends(self.keys, (self.left_padding, self.offset))

        return self.keys, self.values

    def _shift_rows(self, name, n):
        """``<name> += n``: on the host, or on the array while the rows'
        roll (``_lengths``) computes them there."""
        if self._lengths is None:
            shift_host_row(self, name, n)
        else:
            setattr(self, name, getattr(self, name) + n)

    def _update_in_place(self, keys, values):
        if self._lengths is not None:
            raise RuntimeError(
                "finalize() should be called before deocoding with BatchRotatingKVCache"
            )

        # May not have hit the max size yet, so potentially
        # keep growing the cache
        B, n_kv_heads, S, k_head_dim = keys.shape
        prev = self._offset
        if self.keys is None or (
            prev >= self.keys.shape[2] and self.keys.shape[2] < self.max_size
        ):
            v_head_dim = values.shape[3]
            new_size = min(self.step, self.max_size - prev)
            k_shape = (B, n_kv_heads, new_size, k_head_dim)
            v_shape = (B, n_kv_heads, new_size, v_head_dim)
            new_k = mx.zeros(k_shape, _grow_dtype(self.keys, keys))
            new_v = mx.zeros(v_shape, _grow_dtype(self.values, values))
            if self.keys is not None:
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v
            self._idx = prev

        # Trim if needed
        trim_size = self.keys.shape[2] - self.max_size
        if trim_size > 0:
            self.keys = self._trim(trim_size, self.keys)
            self.values = self._trim(trim_size, self.values)
            self._idx = self.max_size
            shift_host_row(self, "left_padding", -trim_size)

        # Rotate
        if self._idx == self.max_size:
            self.rotated = True
            self._idx = 0
        if self.rotated:
            shift_host_row(self, "left_padding", -S)

        # Assign (gmlx: when ring ownership is sealed against the preceding
        # attention output, write the ring slot in place via kq.kv_append to
        # avoid copying the whole rotating buffer under pipelined decode;
        # otherwise take fresh handles so any snapshot keeps its buffer).
        if (INPLACE and self.keys is not self.values
                and ring_owned(self, self.keys, self.values)
                and self._idx + S <= self.keys.shape[2]
                and mx.default_device().type == mx.DeviceType.gpu):
            k_in = keys if keys.dtype == self.keys.dtype else keys.astype(self.keys.dtype)
            v_in = values if values.dtype == self.values.dtype else values.astype(self.values.dtype)
            self.keys = _kq.kv_append(self.keys, k_in, self._idx)
            self.values = _kq.kv_append(self.values, v_in, self._idx)
        else:
            self.keys = self.keys.__copy__()
            self.values = self.values.__copy__()
            self.keys[..., self._idx : self._idx + S, :] = keys
            self.values[..., self._idx : self._idx + S, :] = values
        mark_ring_own(self, sealed=False)
        self._offset += S
        shift_host_row(self, "offset", S)
        self._idx += S

        # gmlx: left_padding and offset are host constants (see HostRow),
        # so nothing ties their evaluation to the keys.

        # If the buffer is not full, slice off the end
        if self._offset < self.max_size:
            return (
                self.keys[..., : self._offset, :],
                self.values[..., : self._offset, :],
            )
        return self.keys, self.values

    def update_and_fetch(self, keys, values):
        # Single-token updates normally use the in-place decode path. While
        # right-padding bookkeeping is active (_lengths set by prepare()), the
        # last prefill step may still be S=1; that must go through concat so
        # pad tokens are tracked until finalize() rolls them out.
        # gmlx: an armed verify update stashes its undo.
        _stash_undo(self, keys, values, _BATCH_ROTATING_UNDO_FIELDS)
        if keys.shape[2] == 1 and self._lengths is None:
            return self._update_in_place(keys, values)
        return self._update_concat(keys, values)

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
        if left_padding is not None:
            if self.keys is not None:
                raise ValueError(
                    "Left padding can only be added to an empty BatchRotatingKVCache"
                )
            pads = int_rows(left_padding)
            left_padding = mx.array(left_padding)
            # gmlx: rebind, never add in place (see _rows_unpadded).
            sub_rows(self, "left_padding",
                      None if pads is None else [-p for p in pads], -left_padding)
            sub_rows(self, "offset", pads, left_padding)

        if right_padding is not None and max(right_padding) > 0:
            self._lengths = mx.array(lengths) + self.offset

    def finalize(self):
        release_ring(self)
        if self._lengths is not None:
            roll = mx.maximum(0, self.offset - self._lengths)
            self.keys = dynamic_roll(self.keys, roll[:, None], axis=2)
            self.values = dynamic_roll(self.values, roll[:, None], axis=2)
            # Rebind, never add in place: gmlx pad memos key on the identity
            # of left_padding.
            self.left_padding = self.left_padding + roll
            self.offset = self.offset - roll
            self._lengths = None

    @property
    def state(self):
        k, v = self.keys, self.values
        if k is not None and self._offset < k.shape[2]:
            k, v = k[..., : self._offset, :], v[..., : self._offset, :]
        return k, v, self.offset, self.left_padding

    @state.setter
    def state(self, v):
        release_ring(self)
        self.keys, self.values, self.offset, self.left_padding = v

    @property
    def meta_state(self):
        return tuple(map(str, (self.max_size, self._offset, self._idx, self.rotated)))

    @meta_state.setter
    def meta_state(self, v):
        self.max_size, self._offset, self._idx = map(
            int,
            v[:3],
        )
        # The getter writes the flag as a string, and bool("False") is True.
        self.rotated = v[3] if isinstance(v[3], bool) else v[3] == "True"
        # from_state skips __init__; a restored cache has no pending lengths.
        self.__dict__.setdefault("_lengths", None)

    def is_trimmable(self):
        # gmlx: a stashed verify update can be undone.
        if self._mtp_undo is not None:
            return True
        return self._offset < self.max_size

    def _can_trim_rows(self, ns):
        """Per-row trimmability probe for ragged speculative rollback."""
        ns = [int(n) for n in ns]
        B = len(host_row(self, "offset"))
        if len(ns) != B or any(n < 0 for n in ns):
            return False
        if all(n == 0 for n in ns):
            return True
        undo = self._mtp_undo
        if undo is not None:
            if len(undo) == 4:
                prev_ks = undo[3]
                return len(prev_ks) == B and all(
                    pk - n >= 0 for pk, n in zip(prev_ks, ns)
                )
            if not self._offset < self.max_size:
                width = undo[1].shape[2]
                return all(n <= width for n in ns)
        if self._offset < self.max_size and not self.rotated:
            off_cur = host_row(self, "offset")
            return all(n <= self._idx and n <= o for n, o in zip(ns, off_cur))
        return False

    def _can_trim(self, n):
        # gmlx: n-aware trimmability probe for repeatable MTP rollbacks.
        if n <= 0:
            return True
        n_int = int(n)
        undo = self._mtp_undo
        if undo is not None and len(undo) == 4:
            return self._can_trim_rows([n_int] * len(host_row(self, "offset")))
        if self._offset < self.max_size:
            return (
                not self.rotated
                and n_int <= self._offset
                and (self.keys is None or n_int <= self._idx)
            )
        return undo is not None and n_int <= undo[1].shape[2]

    def trim_rows(self, ns):
        """Drop ``ns[i]`` trailing tokens from row ``i`` while preserving each
        row's full sliding window (repeatable within an armed verify update)."""
        release_ring(self)
        ns = [int(n) for n in ns]
        B = len(host_row(self, "offset"))
        if len(ns) != B or any(n < 0 for n in ns):
            return [0] * B
        if all(n == 0 for n in ns):
            return ns
        undo = self._mtp_undo
        if (
            all(n == ns[0] for n in ns)
            and (undo is None or len(undo) == 3)
            and self._can_trim(ns[0])
            and (
                not (self._offset < self.max_size)
                or all(ns[0] <= o for o in host_row(self, "offset"))
            )
        ):
            trimmed = self.trim(ns[0])
            return [trimmed] * B
        if undo is not None and len(undo) == 3 and self._offset < self.max_size:
            self._mtp_undo = None
            undo = None
        if undo is not None:
            if len(undo) == 3:
                snap, keys, values = undo
                prev_ks = [keys.shape[2]] * B
            else:
                snap, keys, values, prev_ks = undo
            ks = [pk - n for pk, n in zip(prev_ks, ns)]
            if any(k < 0 for k in ks):
                return [0] * B
            k_pre, v_pre = snap["keys"], snap["values"]
            idx_pre = int(snap["_idx"])
            off_pre_scalar = int(snap["_offset"])
            rot_pre = bool(snap["rotated"])
            off_raw = snap["offset"]
            lp_raw = snap["left_padding"]
            off_pre = (
                list(off_raw)
                if isinstance(off_raw, tuple)
                else [int(x) for x in off_raw.tolist()]
            )
            lp_pre = (
                list(lp_raw)
                if isinstance(lp_raw, tuple)
                else [int(x) for x in lp_raw.tolist()]
            )
            if k_pre is not None:
                zero_v_pre = v_pre.shape[3] == 0
                if rot_pre:
                    k_pre = mx.roll(k_pre, -idx_pre, axis=2)
                    if not zero_v_pre:
                        v_pre = mx.roll(v_pre, -idx_pre, axis=2)
                    s_pre = k_pre.shape[2]
                else:
                    s_pre = min(idx_pre, k_pre.shape[2])
                    k_pre = k_pre[..., :s_pre, :]
                    if not zero_v_pre:
                        v_pre = v_pre[..., :s_pre, :]
                if s_pre > self.max_size:
                    drop0 = s_pre - self.max_size
                    k_pre = k_pre[..., drop0:, :]
                    if not zero_v_pre:
                        v_pre = v_pre[..., drop0:, :]
                    lp_pre = [p - drop0 for p in lp_pre]
                    s_pre = self.max_size
            else:
                s_pre = 0
            max_k = max(ks)
            s_post = min(self.max_size, s_pre + max_k)
            new_lp = [lp_pre[i] + (s_post - (s_pre + ks[i])) for i in range(B)]
            new_off = [off_pre[i] + ks[i] for i in range(B)]
            if s_post <= 0:
                self.keys = None
                self.values = None
            elif k_pre is not None and all(s_pre + k_i >= s_post for k_i in ks):
                # Fast vectorized full-window gather (common steady-state path):
                # each row's post-rollback window sits contiguously in [k_pre | keys].
                starts = [s_pre + k_i - s_post for k_i in ks]
                gidx = (
                    mx.array(starts, dtype=mx.int32)[:, None, None, None]
                    + mx.arange(s_post, dtype=mx.int32)[None, None, :, None]
                )
                all_k = mx.concatenate([k_pre, _keep_dtype(keys, k_pre)], axis=2)
                self.keys = mx.take_along_axis(all_k, gidx, axis=2)
                if v_pre.shape[3] == 0:
                    self.values = mx.zeros(
                        (B, v_pre.shape[1], s_post, 0), dtype=v_pre.dtype
                    )
                else:
                    all_v = mx.concatenate(
                        [v_pre, _keep_dtype(values, v_pre)], axis=2
                    )
                    self.values = mx.take_along_axis(all_v, gidx, axis=2)
            else:
                zero_v = (v_pre if v_pre is not None else values).shape[3] == 0
                out_k, out_v = [], []
                for i in range(B):
                    k_i = ks[i]
                    nk = keys[i : i + 1, :, :k_i, :]
                    if k_pre is not None:
                        rk = (
                            mx.concatenate(
                                [k_pre[i : i + 1], _keep_dtype(nk, k_pre)], axis=2
                            )
                            if k_i > 0
                            else k_pre[i : i + 1]
                        )
                    else:
                        rk = nk
                    shift = s_post - (s_pre + k_i)
                    if shift < 0:
                        rk = rk[..., -shift:, :]
                    elif shift > 0:
                        pk = mx.zeros(
                            (1, rk.shape[1], shift, rk.shape[3]), dtype=rk.dtype
                        )
                        rk = mx.concatenate([pk, rk], axis=2)
                    out_k.append(rk)
                    if not zero_v:
                        nv = values[i : i + 1, :, :k_i, :]
                        if v_pre is not None:
                            rv = (
                                mx.concatenate(
                                    [v_pre[i : i + 1], _keep_dtype(nv, v_pre)],
                                    axis=2,
                                )
                                if k_i > 0
                                else v_pre[i : i + 1]
                            )
                        else:
                            rv = nv
                        if shift < 0:
                            rv = rv[..., -shift:, :]
                        elif shift > 0:
                            pv = mx.zeros(
                                (1, rv.shape[1], shift, rv.shape[3]),
                                dtype=rv.dtype,
                            )
                            rv = mx.concatenate([pv, rv], axis=2)
                        out_v.append(rv)
                self.keys = mx.concatenate(out_k, axis=0)
                if zero_v:
                    v_ref = v_pre if v_pre is not None else values
                    self.values = mx.zeros(
                        (B, v_ref.shape[1], s_post, 0), dtype=v_ref.dtype
                    )
                else:
                    self.values = mx.concatenate(out_v, axis=0)
            self._offset = off_pre_scalar + max_k
            self._idx = s_post
            self.rotated = False
            set_host_row(self, "offset", new_off)
            set_host_row(self, "left_padding", new_lp)
            self._mtp_undo = (snap, keys, values, ks) if max_k > 0 else None
            return ns
        off_cur = list(host_row(self, "offset"))
        if (
            self._offset >= self.max_size
            or self.rotated
            or any(n > self._idx or n > o for n, o in zip(ns, off_cur))
        ):
            return [0] * B
        min_n = min(ns)
        s_post = self._idx - min_n
        lp_cur = list(host_row(self, "left_padding"))
        if self.keys is not None and s_post > 0:
            zero_v = self.values.shape[3] == 0
            out_k, out_v = [], []
            for i in range(B):
                keep_i = self._idx - ns[i]
                pad_i = s_post - keep_i
                rk = self.keys[i : i + 1, :, :keep_i, :]
                if pad_i > 0:
                    pk = mx.zeros(
                        (1, rk.shape[1], pad_i, rk.shape[3]), dtype=rk.dtype
                    )
                    rk = mx.concatenate([pk, rk], axis=2)
                out_k.append(rk)
                if not zero_v:
                    rv = self.values[i : i + 1, :, :keep_i, :]
                    if pad_i > 0:
                        pv = mx.zeros(
                            (1, rv.shape[1], pad_i, rv.shape[3]), dtype=rv.dtype
                        )
                        rv = mx.concatenate([pv, rv], axis=2)
                    out_v.append(rv)
            self.keys = mx.concatenate(out_k, axis=0)
            if zero_v:
                self.values = mx.zeros(
                    (B, self.values.shape[1], s_post, 0), dtype=self.values.dtype
                )
            else:
                self.values = mx.concatenate(out_v, axis=0)
        elif s_post == 0:
            self.keys = None
            self.values = None
        self._offset -= min_n
        self._idx = s_post
        set_host_row(self, "offset", [o - n for o, n in zip(off_cur, ns)])
        set_host_row(
            self, "left_padding", [p + (n - min_n) for p, n in zip(lp_cur, ns)]
        )
        return ns

    def trim(self, n):
        release_ring(self)
        # gmlx: an armed verify update past a full window is undone from its
        # stash.
        undo = self._mtp_undo
        if undo is not None:
            if len(undo) == 4:
                return self.trim_rows([int(n)] * len(host_row(self, "offset")))[0]
            if not self._offset < self.max_size:
                return _undo_trim(self, BatchRotatingKVCache, undo, n)
            self._mtp_undo = None
        # gmlx: a trim past the write position raises, and a trim through a
        # buffer in temporal order drops the trimmed columns.
        _check_trim_depth(self, n, self._offset)
        in_order = self.keys is not None and not self.rotated
        n = min(self._offset, n)
        self._offset -= n
        self._idx -= n
        shift_host_row(self, "offset", -n)
        if in_order and n:
            _drop_trimmed(self, self._offset)
        return n

    def to_quantized(self, group_size: int = 64, bits: int = 4) -> QuantizedKVCache:
        raise NotImplementedError("BatchRotatingKVCache Quantization NYI")

    def make_mask(
        self, N: int, window_size: Optional[int] = None, return_array: bool = False
    ):
        # gmlx: an in-place decode step over unpadded rows, with a window
        # that spans the ring, sees every key it fetches, as a solo
        # RotatingKVCache's step does. It takes no mask, so it runs the
        # attention routes a solo step runs (see BatchKVCache.make_mask).
        if (N == 1 and not return_array and self._lengths is None
                and (window_size is None or window_size >= self.max_size)
                and _rows_unpadded(self)):
            return None
        left_padding = self.left_padding
        window_size = window_size or self.max_size
        offset = min(self.max_size - 1, self._offset)
        rinds = mx.arange(offset + N)
        linds = mx.arange(offset, offset + N) if offset else rinds
        linds = linds[:, None]
        rinds = rinds[None]
        mask = linds >= rinds
        mask &= linds < rinds + window_size
        in_place = N == 1 and self._lengths is None
        # A wider update puts a rotated buffer in temporal order before it
        # trims, which sets _idx to the buffer length. Trim from that here.
        idx = self._idx
        if not in_place and self.rotated and self.keys is not None:
            idx = self.keys.shape[2]
        if (trim_size := idx - self.max_size + int(not in_place)) > 0:
            left_padding = left_padding - trim_size

        rotated = in_place and (self.rotated or self._idx >= self.max_size)
        if rotated:
            left_padding = left_padding - 1

        mask = mask & (rinds >= mx.expand_dims(left_padding, (1, 2, 3)))

        if rotated:
            idx = self._idx
            if idx >= self.max_size:
                idx = 0
            mask = mx.roll(mask, shift=idx + 1, axis=-1)

        return mask

    def filter(self, batch_indices):
        """
        In-place filter to keep just the given indices in the cache.
        """
        release_ring(self)
        if self.keys is not None:
            self.keys = self.keys[batch_indices]
            self.values = self.values[batch_indices]
        kept = int_rows(batch_indices)
        if kept is None:
            self.offset = self.offset[batch_indices]
            self.left_padding = self.left_padding[batch_indices]
        else:
            for name in ("offset", "left_padding"):
                rows = host_row(self, name)
                set_host_row(self, name, [rows[i] for i in kept])
        if self._lengths is not None:
            self._lengths = self._lengths[batch_indices]
        if int(self.offset.shape[0]) == 0:
            self.keys = None
            self.values = None
            self._idx = 0
            self._offset = 0
            self.rotated = False
            self._lengths = None
        vars(self).pop("_mtp_undo", None)

    def extend(self, other):
        """
        In-place extend this cache with the other cache.
        """
        release_ring(self)
        release_ring(other)
        if self.keys is None and other.keys is None:
            for name in ("left_padding", "offset"):
                set_host_row(self, name,
                              host_row(self, name) + host_row(other, name))
            vars(self).pop("_mtp_undo", None)
            return

        if (self.rotated != other.rotated) or self._idx != other._idx:
            self._temporal_order()
            other._temporal_order()

        max_idx = max(self._idx, other._idx)
        L1 = L2 = 0
        if self.keys is not None:
            B, H, L1, D = self.keys.shape
            M = self.values.shape[3]
        if other.keys is not None:
            B, H, L2, D = other.keys.shape
            M = other.values.shape[3]
        max_size = max(L1, L2)
        # gmlx: as BatchKVCache.extend, the join keeps this cache's dtype.
        kb = self.keys if self.keys is not None else other.keys
        vb = self.values if self.values is not None else other.values

        def pad(c):
            left = max_idx - c._idx
            k, v = c.keys, c.values
            if k is None:
                Bc = c.offset.shape[0]
                k = mx.zeros((Bc, H, 0, D), kb.dtype)
                v = mx.zeros((Bc, H, 0, M), vb.dtype)
            k, v = _keep_dtype(k, kb), _keep_dtype(v, vb)
            right = max_size - k.shape[2] - left
            if right < 0:
                k = k[..., :right, :]
                v = v[..., :right, :]
                right = 0
            if left != 0 or right != 0:
                pad = [(0, 0), (0, 0), (left, right), (0, 0)]
                # gmlx: past 2^31 elements the stock op misplaces rows on the
                # GPU.
                k = mlx_guards.pad(k, pad)
                v = mlx_guards.pad(v, pad)
            # gmlx: the rows' padding and offsets on the host.
            lp = [p + left for p in host_row(c, "left_padding")]
            return k, v, list(host_row(c, "offset")), lp

        mine, theirs = pad(self), pad(other)
        self.keys, self.values = (
            mx.concatenate(pair) for pair in zip(mine[:2], theirs[:2]))
        set_host_row(self, "offset", mine[2] + theirs[2])
        set_host_row(self, "left_padding", mine[3] + theirs[3])
        self._idx = max_idx
        self._offset = max(self._offset, other._offset)
        vars(self).pop("_mtp_undo", None)

    def extract(self, idx):
        release_ring(self)
        padding = max(0, host_row(self, "left_padding")[idx])
        offset = host_row(self, "offset")[idx]
        ek = self.keys[idx : idx + 1]
        ev = self.values[idx : idx + 1]
        eidx = self._idx
        if self.rotated:
            ek = mx.roll(ek, -self._idx, axis=2)
            ev = mx.roll(ev, -self._idx, axis=2)
            eidx = self.max_size
        ek = mx.contiguous(ek[:, :, padding:eidx])
        ev = mx.contiguous(ev[:, :, padding:eidx])
        take = int(ek.shape[2])
        # gmlx: partial window rows (0 < take < max_size < offset) require
        # BufferedRotatingKVCache so size(), mask, and future appends stay valid.
        if 0 < take < self.max_size and int(offset) > take:
            cache = BufferedRotatingKVCache(self.max_size, keep=0, buffer_size=64)
            cap = cache._capacity_for(take)
            cache.keys = mx.zeros((*ek.shape[:2], cap, ek.shape[-1]), dtype=ek.dtype)
            cache.values = mx.zeros((*ev.shape[:2], cap, ev.shape[-1]), dtype=ev.dtype)
            cache.keys[..., :take, :] = ek
            cache.values[..., :take, :] = ev
            cache.offset = int(offset)
            cache._idx = take
            cache.start_position = int(offset) - take
            return _copy_policy_flags(cache, self)
        cache = RotatingKVCache(self.max_size)
        cache.keys = ek
        cache.values = ev
        cache.offset = offset
        cache._idx = take
        return _copy_policy_flags(cache, self)

    @classmethod
    def merge(cls, caches):
        if not all(c.max_size == caches[0].max_size for c in caches):
            raise ValueError(
                "BatchRotatingKVCache can only merge caches with the same maximum size"
            )
        for c in caches:
            release_ring(c)

        offsets = [c.offset for c in caches]
        ordered: List[tuple] = []
        lengths: List[int] = []
        for c in caches:
            if c.keys is None:
                ordered.append((None, None))
                lengths.append(0)
            else:
                tk = c._temporal_order(c.keys)
                tv = c._temporal_order(c.values)
                length = min(max(0, int(c.size())), int(tk.shape[2]))
                ordered.append((tk, tv))
                lengths.append(length)
        max_length = max(lengths)

        # No cache has content so make an empty one
        if max_length == 0:
            out_empty = cls(caches[0].max_size, [0] * len(caches))
            for c in caches:
                _copy_policy_flags(out_empty, c)
            return out_empty

        padding = [max_length - length for length in lengths]
        B = len(caches)
        Hk = max(tk.shape[1] for tk, _ in ordered if tk is not None)
        Hv = max(tv.shape[1] for _, tv in ordered if tv is not None)
        Dk = max(tk.shape[3] for tk, _ in ordered if tk is not None)
        Dv = max(tv.shape[3] for _, tv in ordered if tv is not None)
        dt_k = next(iter(tk.dtype for tk, _ in ordered if tk is not None))
        dt_v = next(iter(tv.dtype for _, tv in ordered if tv is not None))

        keys = mx.zeros((B, Hk, max_length, Dk), dtype=dt_k)
        values = mx.zeros((B, Hv, max_length, Dv), dtype=dt_v)
        for i, (p, length, (tk, tv)) in enumerate(
            zip(padding, lengths, ordered)
        ):
            if tk is None or tv is None or length == 0:
                continue
            keys[i : i + 1, :, p : p + length] = tk[..., -length:, :]
            values[i : i + 1, :, p : p + length] = tv[..., -length:, :]

        cache = cls(caches[0].max_size, padding)
        cache.keys = keys
        cache.values = values
        set_host_row(cache, "offset", offsets)
        cache._idx = keys.shape[2]
        cache._offset = keys.shape[2]
        for c in caches:
            _copy_policy_flags(cache, c)

        return cache

    def size(self):
        return min(self._offset, self.max_size)

    def empty(self):
        return self.keys is None

    @property
    def batch_size(self):
        if self.keys is not None:
            return int(self.keys.shape[0])
        return int(self.left_padding.shape[0])

    def is_single_row(self):
        return self.batch_size == 1

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


# MLX-VLM cache extensions.


class BufferedRotatingKVCache(RotatingKVCache):
    """Temporal sliding-window cache with rollback slack for speculative blocks."""

    def memory_profile(self, token_count):
        profile = _windowed_memory_profile(self, token_count)
        if self.keep:
            return profile
        return replace(
            profile,
            min_capacity=self._target_size(),
            window_size=self.max_size + 1,
        )

    def __init__(self, max_size: int, keep: int = 0, buffer_size: int = 64):
        super().__init__(max_size=max_size, keep=keep)
        self.buffer_size = max(0, int(buffer_size))
        self.start_position = 0

    @classmethod
    def from_cache(
        cls, other: RotatingKVCache, buffer_size: int = 64
    ) -> "BufferedRotatingKVCache":
        cache = cls(other.max_size, other.keep, buffer_size=buffer_size)
        cache.offset = int(other.offset)
        if other.keys is None:
            return cache

        keys = other._temporal_order(other.keys)
        values = other._temporal_order(other.values)
        keep = min(int(keys.shape[2]), other.max_size)
        if keep < int(keys.shape[2]):
            keys = keys[..., -keep:, :]
            values = values[..., -keep:, :]

        cache.start_position = cache.offset - keep
        cache._idx = keep
        capacity = cache._capacity_for(keep)
        k_shape = (*keys.shape[:2], capacity, keys.shape[-1])
        v_shape = (*values.shape[:2], capacity, values.shape[-1])
        cache.keys = mx.zeros(k_shape, dtype=keys.dtype)
        cache.values = mx.zeros(v_shape, dtype=values.dtype)
        cache.keys[..., :keep, :] = keys
        cache.values[..., :keep, :] = values
        return cache

    def _target_size(self, incoming: int = 0) -> int:
        return self.max_size + max(self.buffer_size, incoming)

    def _capacity_for(self, needed: int) -> int:
        target = max(needed, self._target_size())
        return ((target + self.step - 1) // self.step) * self.step

    def _planned_drop(self, incoming: int) -> int:
        needed = self._idx + incoming
        target_size = self._target_size(incoming)
        if needed <= target_size:
            return 0
        target_start = max(0, self.offset - self.max_size + 1)
        return min(max(0, target_start - self.start_position), self._idx)

    def _compact(self, drop: int) -> None:
        if drop <= 0:
            return
        keep = self._idx - drop
        keys = self.keys[..., drop : self._idx, :]
        values = self.values[..., drop : self._idx, :]
        capacity = self.keys.shape[2]
        new_keys = mx.zeros((*keys.shape[:2], capacity, keys.shape[-1]), keys.dtype)
        new_values = mx.zeros(
            (*values.shape[:2], capacity, values.shape[-1]), values.dtype
        )
        new_keys[..., :keep, :] = keys
        new_values[..., :keep, :] = values
        self.keys = new_keys
        self.values = new_values
        self.start_position += drop
        self._idx = keep

    def _ensure_capacity(self, keys: mx.array, values: mx.array, needed: int) -> None:
        if self.keys is not None and needed <= self.keys.shape[2]:
            return

        capacity = self._capacity_for(needed)
        k_shape = (*keys.shape[:2], capacity, keys.shape[-1])
        v_shape = (*values.shape[:2], capacity, values.shape[-1])
        new_keys = mx.zeros(k_shape, dtype=_grow_dtype(self.keys, keys))
        new_values = mx.zeros(v_shape, dtype=_grow_dtype(self.values, values))
        if self.keys is not None and self._idx > 0:
            new_keys[..., : self._idx, :] = self.keys[..., : self._idx, :]
            new_values[..., : self._idx, :] = self.values[..., : self._idx, :]
        self.keys = new_keys
        self.values = new_values

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        if self.keep:
            return super().update_and_fetch(keys, values)

        incoming = int(keys.shape[2])
        drop = self._planned_drop(incoming)
        self._compact(drop)
        needed = self._idx + incoming
        self._ensure_capacity(keys, values, needed)

        self.keys = self.keys.__copy__()
        self.values = self.values.__copy__()
        self.keys[..., self._idx : needed, :] = keys
        self.values[..., self._idx : needed, :] = values
        mark_ring_own(self, sealed=False)
        self._idx = needed
        self.offset += incoming
        return self.keys[..., : self._idx, :], self.values[..., : self._idx, :]

    def _temporal_order(self, v):
        if self.keep:
            return super()._temporal_order(v)
        return v[..., : self._idx, :]

    def size(self):
        if self.keep:
            return super().size()
        return min(int(self._idx), self.max_size)

    def trim(self, n):
        n = min(int(n), self._idx, self.offset)
        self.offset -= n
        self._idx -= n
        return n

    def is_trimmable(self):
        return True

    def _can_trim(self, n):
        if self.keep:
            return super()._can_trim(n)
        return n <= 0 or n <= min(self._idx, self.offset)

    def make_mask(
        self, N: int, window_size: Optional[int] = None, return_array: bool = False
    ):
        if self.keep:
            return super().make_mask(
                N, window_size=window_size, return_array=return_array
            )

        window_size = window_size or self.max_size
        drop = self._planned_drop(N)
        start = self.start_position + drop
        end = self.offset + N
        key_len = end - start
        if N == 1 and key_len <= window_size and not return_array:
            return None

        q_idx = mx.arange(self.offset, end)[:, None]
        k_idx = mx.arange(start, end)[None, :]
        mask = (q_idx >= k_idx) & (q_idx < k_idx + window_size)
        if N > 1 and key_len <= window_size and not return_array:
            return "causal"
        return mask

    @property
    def state(self):
        if self.keys is None:
            return None, None
        return self.keys[..., : self._idx, :], self.values[..., : self._idx, :]

    @state.setter
    def state(self, v):
        release_ring(self)
        self.keys, self.values = v
        if getattr(self, "keep", 0) == 0:
            self._idx = 0 if self.keys is None else int(self.keys.shape[2])
            off = getattr(self, "offset", None)
            self.start_position = 0 if off is None else max(0, int(off) - self._idx)

    @property
    def meta_state(self):
        return tuple(
            map(
                str,
                (
                    self.keep,
                    self.max_size,
                    self.offset,
                    self._idx,
                    self.start_position,
                    self.buffer_size,
                ),
            )
        )

    @meta_state.setter
    def meta_state(self, v):
        vals = list(map(int, v))
        self.keep, self.max_size, self.offset, self._idx = vals[:4]
        if len(vals) > 4:
            self.start_position = vals[4]
        else:
            self.start_position = (
                0
                if getattr(self, "keys", None) is None
                else max(0, self.offset - self._idx)
            )
        self.buffer_size = vals[5] if len(vals) > 5 else 64

    def prefix_cache_snapshot(self):
        if not self.keep and self.keys is not None and self.values is not None:
            release_ring(self)
            return {
                "state": (
                    self.keys[..., : self._idx, :],
                    self.values[..., : self._idx, :],
                ),
                "meta_state": self.meta_state,
            }
        return super().prefix_cache_snapshot()

    @classmethod
    def from_state(cls, state, meta_state):
        # gmlx: set meta_state before state so offset exists in state.setter.
        obj = cls.__new__(cls)
        obj.meta_state = meta_state
        obj.state = state
        return obj


class BatchQuantizedKVCache(_BaseCache):
    """Batch-aware quantized KV cache for continuous batching.

    Mirrors ``BatchKVCache`` but stores keys/values in quantized form
    (packed uint32 + scales + biases), matching the format produced by
    ``mx.quantize``.  Supports ``extend()`` and ``filter()`` so that
    ``Batch.extend`` / ``Batch.filter`` work during continuous-batching.
    """

    step = 256
    _kv_routed = True
    _kv_grid = True
    _right_padding = None

    def __init__(
        self,
        left_padding: List[int],
        group_size: int = 64,
        bits: int = 8,
    ):
        self.keys = None  # tuple (packed, scales, biases) or None
        self.values = None
        self.left_padding = mx.array(left_padding)
        self.offset = mx.array([-lp for lp in left_padding])
        self._idx = 0
        self.group_size = group_size
        self.bits = bits
        # Set by prepare() for multi-row right-pad prefill; cleared in finalize().
        self._right_padding = None

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
        """Batch pad lifecycle, the same contract as :class:`BatchKVCache`."""
        if left_padding is not None:
            if self.keys is not None:
                raise ValueError(
                    "Left padding can only be added to an empty BatchQuantizedKVCache"
                )
            left_padding = mx.array(left_padding)
            self.left_padding = self.left_padding + left_padding
            self.offset = self.offset - left_padding

        if right_padding is not None and max(right_padding) > 0:
            self._right_padding = mx.array(right_padding)

    def finalize(self):
        """Roll right-padding into left-padding after multi-row prefill."""
        if self._right_padding is None:
            return
        release(self)
        padding = self._right_padding
        if self.keys is not None:
            # Seq axis is 2 for packed/scales/biases (B, H, S, ...), as in BatchKVCache.
            self.keys = tuple(
                dynamic_roll(k, padding[:, None], axis=2) for k in self.keys
            )
            self.values = tuple(
                dynamic_roll(v, padding[:, None], axis=2) for v in self.values
            )
        self.offset = self.offset - padding
        # Rebind, never add in place: gmlx pad memos key on the identity of
        # left_padding.
        self.left_padding = self.left_padding + padding
        self._right_padding = None

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        """Quantize incoming keys/values and append to the cache.

        Args:
            keys:   float [B, H, S, D_k]
            values: float [B, H, S, D_v]

        Returns:
            Quantized (keys_tuple, values_tuple) sliced to ``_idx``.
        """
        # gmlx: grid regrow and in-place append (gmlx/cache/kv_append.py).
        prev = self._idx
        end = prev + keys.shape[2]
        routed = self._kv_routed
        if self.keys is None or end > self.keys[0].shape[-2]:
            grow(self, keys, values, prev, end,
                 _quant_zeros(self.group_size, self.bits),
                 grid=self._kv_grid, routed=routed)
        # Rebind, never add in place (BatchKVCache.update_and_fetch).
        self.offset = self.offset + keys.shape[2]
        self._idx = end

        q_keys = mx.quantize(keys, group_size=self.group_size, bits=self.bits)
        q_values = mx.quantize(values, group_size=self.group_size, bits=self.bits)
        kv_write(self, tuple(q_keys), tuple(q_values), prev, end, routed=routed)

        return (
            tuple(k[..., :end, :] for k in self.keys),
            tuple(v[..., :end, :] for v in self.values),
        )

    def dequantize_for_apc(self):
        """Return raw float (keys, values) sliced to current _idx for APC storage.

        Returns (None, None) if the cache is empty.
        """
        if self.keys is None or self._idx == 0:
            return None, None
        return _dequantize_uniform(
            self.keys, self.values, self._idx, self.group_size, self.bits
        )

    def extract(self, idx):
        """Extract one batch row as a single-sequence QuantizedKVCache."""
        cache = _copy_policy_flags(
            QuantizedKVCache(group_size=self.group_size, bits=self.bits), self
        )
        if self.keys is None or self._idx == 0:
            return cache
        padding = int(self.left_padding[idx].item())
        end = self._idx
        cache.keys = tuple(
            mx.contiguous(k[idx : idx + 1, :, padding:end, :]) for k in self.keys
        )
        cache.values = tuple(
            mx.contiguous(v[idx : idx + 1, :, padding:end, :]) for v in self.values
        )
        cache.offset = int(cache.keys[0].shape[2])
        return cache

    def filter(self, batch_indices: mx.array):
        """Keep only the sequences at *batch_indices*."""
        release(self)
        if self.keys is not None:
            self.keys = tuple(k[batch_indices] for k in self.keys)
            self.values = tuple(v[batch_indices] for v in self.values)
        self.offset = self.offset[batch_indices]
        self.left_padding = self.left_padding[batch_indices]
        if self._right_padding is not None:
            self._right_padding = self._right_padding[batch_indices]
        if int(self.left_padding.size) == 0:
            self.keys = self.values = None
            self._idx = 0
            self._right_padding = None
            _cascade_filter(self, batch_indices)
            return

        min_lp = int(self.left_padding.min().item())
        shift = min(min_lp, max(0, int(self._idx)))
        if shift > 0:
            if self.keys is not None:
                self.keys = tuple(k[..., shift:, :] for k in self.keys)
                self.values = tuple(v[..., shift:, :] for v in self.values)
            self._idx -= shift
            self.left_padding = self.left_padding - shift
        if self._idx == 0 and self.keys is not None:
            self.keys = self.values = None
        # gmlx: the cascade stamp keeps the surviving rows.
        _cascade_filter(self, batch_indices)

    def extend(self, other: "BatchQuantizedKVCache"):
        """Concatenate *other* batch into this cache along the batch dim."""
        release(self)
        # gmlx: the cascade stamp covers both sides' rows.
        _cascade_extend(self, other)
        if self.keys is None and other.keys is None:
            self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
            self.offset = mx.concatenate([self.offset, other.offset])
            return

        max_idx = max(self._idx, other._idx)
        self_len = 0 if self.keys is None else self.keys[0].shape[-2]
        other_len = 0 if other.keys is None else other.keys[0].shape[-2]
        max_size = max(max_idx, self_len, other_len)
        # gmlx: as BatchKVCache.extend, the grid point for a join with no
        # spare row.
        if max_size == max_idx and self._kv_grid:
            max_size = grid_capacity(max_idx + 1, self.step)
        ref_keys = self.keys if self.keys is not None else other.keys
        ref_values = self.values if self.values is not None else other.values

        def _empty_like(parts, batch_size: int):
            out = []
            for part in parts:
                shape = list(part.shape)
                shape[0] = batch_size
                shape[-2] = 0
                out.append(mx.zeros(tuple(shape), dtype=part.dtype))
            return tuple(out)

        def _pad_quant(cache_obj):
            if cache_obj.keys is None:
                batch_size = int(cache_obj.offset.shape[0])
                keys = _empty_like(ref_keys, batch_size)
                values = _empty_like(ref_values, batch_size)
            else:
                # gmlx: the join keeps this cache's dtypes.
                keys = tuple(_keep_dtype(a, r)
                             for a, r in zip(cache_obj.keys, ref_keys))
                values = tuple(_keep_dtype(a, r)
                               for a, r in zip(cache_obj.values, ref_values))
            left = max_idx - cache_obj._idx
            right = max_size - keys[0].shape[-2] - left
            if right < 0:
                trimmed_keys = tuple(k[..., : max_size - left, :] for k in keys)
                trimmed_values = tuple(v[..., : max_size - left, :] for v in values)
                right = 0
            else:
                trimmed_keys = keys
                trimmed_values = values

            if left != 0 or right != 0:
                pad_spec = [(0, 0)] * len(trimmed_keys[0].shape)
                pad_spec[-2] = (left, right)
                # gmlx: past 2^31 elements the stock op misplaces rows on the
                # GPU.
                padded_keys = tuple(mlx_guards.pad(k, pad_spec) for k in trimmed_keys)
                padded_values = tuple(mlx_guards.pad(v, pad_spec) for v in trimmed_values)
            else:
                padded_keys = trimmed_keys
                padded_values = trimmed_values

            lp = cache_obj.left_padding + left
            return padded_keys, padded_values, cache_obj.offset, lp

        r_self = _pad_quant(self)
        r_other = _pad_quant(other)

        sk, sv, so, slp = r_self
        ok, ov, oo, olp = r_other

        self.keys = tuple(mx.concatenate([s, o]) for s, o in zip(sk, ok))
        self.values = tuple(mx.concatenate([s, o]) for s, o in zip(sv, ov))
        self.offset = mx.concatenate([so, oo])
        self.left_padding = mx.concatenate([slp, olp])
        self._idx = max_idx

    @property
    def state(self):
        if self.keys is None:
            return None, None, self.offset, self.left_padding
        k = tuple(x[..., : self._idx, :] for x in self.keys)
        v = tuple(x[..., : self._idx, :] for x in self.values)
        return k, v, self.offset, self.left_padding

    @state.setter
    def state(self, val):
        release(self)
        self.keys, self.values, self.offset, self.left_padding = val
        if self.keys is not None:
            self._idx = self.keys[0].shape[2]

    @property
    def meta_state(self):
        return tuple(map(str, (self._idx, self.group_size, self.bits)))

    @meta_state.setter
    def meta_state(self, v):
        self._idx, self.group_size, self.bits = map(int, v)

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(self._idx, n)
        self._idx -= n
        self.offset = self.offset - n
        return n

    def empty(self):
        return self.keys is None

    @property
    def batch_size(self):
        if self.keys is not None:
            return int(self.keys[0].shape[0])
        return int(self.left_padding.shape[0])

    def is_single_row(self):
        return self.batch_size == 1

    def make_mask(self, N: int, return_array: bool = False, **kwargs):
        mask = create_causal_mask(
            N, offset=self._idx, left_padding=self.left_padding, **kwargs
        )
        # A plain decode mask is causal over the left padding: record its
        # row starts for the quantized SDPA decode route.
        if (
            N == 1
            and isinstance(mask, mx.array)
            and mask.dtype == mx.bool_
            and not any(v is not None for v in kwargs.values())
        ):
            from .attention import _register_starts

            _register_starts(mask, self.left_padding)
        return mask


def _select_pooling_remainder(
    initial: Optional[mx.array],
    values: mx.array,
    remainders: List[int],
    starts: List[int],
    valid_lengths: List[int],
    ratio: int,
) -> mx.array:
    """Select per-row remainder windows without replaying the compressor."""
    batch = values.shape[0]
    if initial is None:
        initial = mx.zeros((batch, ratio, values.shape[-1]), dtype=values.dtype)

    slots = mx.arange(ratio, dtype=mx.int32)[None]
    remainder = mx.array(remainders, dtype=mx.int32)[:, None]
    start = mx.array(starts, dtype=mx.int32)[:, None]
    valid = mx.array(valid_lengths, dtype=mx.int32)[:, None]
    total = remainder + valid
    new_remainder = total % ratio
    logical = total - new_remainder + slots

    initial_index = mx.clip(logical, 0, ratio - 1)[..., None]
    value_index = mx.clip(start + logical - remainder, 0, values.shape[1] - 1)[
        ..., None
    ]
    from_initial = mx.take_along_axis(initial, initial_index, axis=1)
    from_values = mx.take_along_axis(values, value_index, axis=1)
    selected = mx.where((logical < remainder)[..., None], from_initial, from_values)
    return mx.where((slots < new_remainder)[..., None], selected, 0)


def _speculative_lengths(lengths, batch_size: int, total: int) -> List[int]:
    if isinstance(lengths, int):
        values = [int(lengths)] * batch_size
    elif isinstance(lengths, mx.array):
        values = [int(value) for value in lengths.reshape(-1).tolist()]
    else:
        values = [int(value) for value in lengths]
    if len(values) != batch_size:
        raise ValueError(
            f"Speculative cache has batch {batch_size}, got "
            f"{len(values)} commit lengths."
        )
    if any(value < 0 or value > total for value in values):
        raise ValueError(f"Speculative commit lengths must be between 0 and {total}.")
    return values


def _record_pooling_speculative_inputs(transaction, kv, gate) -> None:
    """Retain verifier inputs without joining tokenwise updates eagerly."""
    if transaction is None or not transaction["needs_history"]:
        return
    next_length = transaction["input_length"] + kv.shape[1]
    if next_length > transaction["length"]:
        raise ValueError(
            f"Speculative pooling inputs exceed length {transaction['length']}."
        )
    transaction["inputs"].append((kv, gate))
    transaction["input_length"] = next_length


def _pooling_speculative_inputs(transaction):
    inputs = transaction["inputs"]
    if len(inputs) == 1:
        return inputs[0]
    return tuple(
        mx.concatenate([segment[index] for segment in inputs], axis=1)
        for index in range(2)
    )


def _pooling_speculative_nbytes(transaction, arrays) -> None:
    for kv, gate in transaction["inputs"]:
        arrays[id(kv)] = kv
        arrays[id(gate)] = gate


class PoolingCache(_BaseCache):
    """Cache for pooled (compressed) KV tokens with a remainder buffer.

    Stores two things:
      1. A growing pool of compressed tokens (step-allocated).
      2. A small remainder buffer of tokens not yet forming a full window.
    """

    memory_profile = _pooling_memory_profile

    def __init__(self, ratio: int):
        self.ratio = ratio

        self.buf_kv = None
        self.buf_gate = None
        self.remainder = 0

        self.pooled = None
        self._speculation = None
        self._speculation_generation = 0

    @property
    def batch_size(self):
        for value in (self.buf_kv, self.pooled):
            if value is not None:
                return value.shape[0]
        return 1

    @property
    def is_speculating(self):
        return self._speculation is not None

    def start_speculation(self, length: int) -> int:
        length = int(length)
        if length < 1:
            raise ValueError("Speculative cache length must be positive.")
        needs_history = self.remainder + length >= self.ratio
        self._speculation_generation += 1
        self._speculation = {
            "generation": self._speculation_generation,
            "length": length,
            "remainder": int(self.remainder),
            "buf_kv": (
                mx.array(self.buf_kv)
                if needs_history and self.buf_kv is not None
                else None
            ),
            "buf_gate": (
                mx.array(self.buf_gate)
                if needs_history and self.buf_gate is not None
                else None
            ),
            "pooled": self.pooled,
            "pooled_length": self.offset,
            "needs_history": needs_history,
            "inputs": [],
            "input_length": 0,
        }
        return self._speculation_generation

    def _record_speculative_inputs(self, kv, gate):
        _record_pooling_speculative_inputs(self._speculation, kv, gate)

    def validate_speculation(self, lengths, generation: Optional[int] = None):
        transaction = self._speculation
        if transaction is None:
            raise RuntimeError("No speculative cache transaction is active.")
        if generation is not None and generation != transaction["generation"]:
            raise RuntimeError("Attempted to commit a stale cache transaction.")
        lengths = _speculative_lengths(lengths, self.batch_size, transaction["length"])
        if len(set(lengths)) != 1:
            raise ValueError("PoolingCache requires uniform batch commit lengths.")
        if (
            transaction["needs_history"]
            and transaction["input_length"] != transaction["length"]
        ):
            raise RuntimeError(
                "Speculative pooling inputs cover "
                f"{transaction['input_length']} of {transaction['length']} tokens."
            )
        return transaction, lengths

    def commit_speculation(self, lengths, generation: Optional[int] = None) -> None:
        transaction, lengths = self.validate_speculation(lengths, generation)
        keep = lengths[0]
        initial_remainder = transaction["remainder"]
        if transaction["needs_history"]:
            kv, gate = _pooling_speculative_inputs(transaction)
            remainders = [initial_remainder] * self.batch_size
            starts = [0] * self.batch_size
            valid_lengths = [keep] * self.batch_size
            self.buf_kv = _select_pooling_remainder(
                transaction["buf_kv"],
                kv,
                remainders,
                starts,
                valid_lengths,
                self.ratio,
            )
            self.buf_gate = _select_pooling_remainder(
                transaction["buf_gate"],
                gate,
                remainders,
                starts,
                valid_lengths,
                self.ratio,
            )

        self.remainder = (initial_remainder + keep) % self.ratio
        pooled_length = transaction["pooled_length"] + (
            (initial_remainder + keep) // self.ratio
        )
        if pooled_length == 0:
            self.pooled = None
        elif self.pooled is not None:
            self.pooled = mx.contiguous(self.pooled[:, :pooled_length])
        self._speculation = None

    def abort_speculation(self, generation: Optional[int] = None) -> None:
        transaction = self._speculation
        if transaction is None:
            return
        if generation is not None and generation != transaction["generation"]:
            raise RuntimeError("Attempted to abort a stale cache transaction.")
        self.remainder = transaction["remainder"]
        if transaction["needs_history"]:
            self.buf_kv = transaction["buf_kv"]
            self.buf_gate = transaction["buf_gate"]
        self.pooled = transaction["pooled"]
        self._speculation = None

    @property
    def offset(self):
        return 0 if self.pooled is None else self.pooled.shape[1]

    def accumulate_windows(self, kv: mx.array, gate: mx.array, offset):
        B, L, D1 = kv.shape
        _, _, D2 = gate.shape
        self._record_speculative_inputs(kv, gate)

        if self.buf_kv is None:
            self.buf_kv = mx.zeros((B, self.ratio, D1), dtype=kv.dtype)
            self.buf_gate = mx.zeros((B, self.ratio, D2), dtype=gate.dtype)

        # Prompt mode
        if L > 1:
            total = L + self.remainder
            usable = (total // self.ratio) * self.ratio
            new_remainder = total % self.ratio

            if usable > 0:
                r_kv = mx.concatenate(
                    [
                        self.buf_kv[:, : self.remainder],
                        kv[:, : (usable - self.remainder)],
                    ],
                    axis=1,
                )
                r_gate = mx.concatenate(
                    [
                        self.buf_gate[:, : self.remainder],
                        gate[:, : (usable - self.remainder)],
                    ],
                    axis=1,
                )
                r_base = offset - self.remainder
                self.remainder = 0
            else:
                r_kv = mx.zeros((B, 0, D1), dtype=kv.dtype)
                r_gate = mx.zeros((B, 0, D2), dtype=gate.dtype)
                r_base = 0

            if new_remainder > 0:
                self.buf_kv[:, self.remainder : new_remainder] = kv[:, -new_remainder:]
                self.buf_gate[:, self.remainder : new_remainder] = gate[
                    :, -new_remainder:
                ]
            self.remainder = new_remainder

            return r_kv, r_gate, r_base

        # Decode mode
        else:
            self.buf_kv[:, self.remainder : self.remainder + 1] = kv
            self.buf_gate[:, self.remainder : self.remainder + 1] = gate
            self.remainder = (self.remainder + 1) % self.ratio

            if self.remainder == 0:
                r_kv = self.buf_kv
                r_gate = self.buf_gate
                r_base = offset - self.ratio + 1
            else:
                r_kv = mx.zeros((B, 0, D1), dtype=kv.dtype)
                r_gate = mx.zeros((B, 0, D2), dtype=gate.dtype)
                r_base = 0

            return r_kv, r_gate, r_base

    def update_and_fetch(self, px: mx.array):
        if px.shape[1] == 0:
            if self.pooled is None:
                return mx.zeros((px.shape[0], 0, px.shape[-1]), dtype=px.dtype)
            return self.pooled

        if self.pooled is None:
            self.pooled = px
        else:
            self.pooled = mx.concatenate(
                [self.pooled, _keep_dtype(px, self.pooled)], axis=1)
        return self.pooled

    def make_mask(self, L: int = 1, offset: int = 0):
        """Build a causal validity mask for pooled positions.

        Query at absolute position ``offset + j`` can attend to pooled token
        ``i`` iff ``i < (offset + j) // ratio``.

        Returns ``(N, P)`` bool mask, or ``None`` when every pooled position
        is visible to every query (common during decode).
        """
        if self.pooled is None or L == 1:
            return None

        pool_idx = mx.arange(self.pooled.shape[1])
        query_idx = mx.arange(offset + 1, offset + L + 1)
        return pool_idx < query_idx[:, None] // self.ratio

    @property
    def state(self):
        buf_kv = self.buf_kv[:, : self.remainder] if self.remainder > 0 else None
        buf_gate = self.buf_gate[:, : self.remainder] if self.remainder > 0 else None
        return (buf_kv, buf_gate, self.pooled)

    @state.setter
    def state(self, v):
        buf_kv, buf_gate, pooled = v
        self.remainder = 0
        self.buf_kv = self.buf_gate = None
        if buf_kv is not None:
            self.accumulate_windows(buf_kv, buf_gate, 0)
        self.pooled = pooled

    @property
    def meta_state(self):
        return self.ratio

    @meta_state.setter
    def meta_state(self, v):
        self.ratio = v

    @classmethod
    def from_state(cls, state, meta_state):
        # Restoring buffered state calls ``accumulate_windows``, which needs
        # the compression ratio before the generic state setter can run.
        obj = cls(meta_state)
        obj.state = state
        return obj

    def prefix_cache_snapshot(self):
        return {
            "state": (self.buf_kv, self.buf_gate, self.pooled),
            "meta_state": self.ratio,
            "remainder": self.remainder,
        }

    def prefix_cache_restore(self, snapshot):
        self.__init__(snapshot["meta_state"])
        self.buf_kv, self.buf_gate, self.pooled = snapshot["state"]
        self.remainder = snapshot["remainder"]

    def prefix_cache_merge(self, rows, prefix_lens):
        if all(isinstance(c, PoolingCache) for c in rows):
            return self.merge(rows, prefix_lens)
        return None

    def is_trimmable(self):
        return self.pooled is None

    def trim(self, n):
        n = min(self.remainder, n)
        self.remainder -= n
        return n

    def size(self):
        return 0 if self.pooled is None else self.pooled.shape[1]

    def empty(self):
        return self.pooled is None and self.remainder == 0

    @property
    def nbytes(self):
        arrays = {
            id(value): value
            for value in (self.buf_kv, self.buf_gate, self.pooled)
            if isinstance(value, mx.array)
        }
        if self._speculation is not None:
            for key in ("buf_kv", "buf_gate", "pooled"):
                value = self._speculation[key]
                if isinstance(value, mx.array):
                    arrays[id(value)] = value
            _pooling_speculative_nbytes(self._speculation, arrays)
        return sum(value.nbytes for value in arrays.values())

    @classmethod
    def merge(cls, caches, prefix_lens=None):
        return BatchPoolingCache.merge(caches, prefix_lens)


class BatchPoolingCache(_BaseCache):
    """Batched pooling cache with per-element variable-length tracking."""

    memory_profile = _pooling_memory_profile

    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        instance._speculation = None
        instance._speculation_generation = 0
        return instance

    def __init__(self, ratio: int, left_padding: List[int]):
        self.ratio = ratio

        if isinstance(left_padding, mx.array):
            left_padding = left_padding.tolist()
        self.left_padding = [int(p) for p in left_padding]

        batch_size = len(left_padding)

        self.buf_kv = None
        self.buf_gate = None
        self.remainder = [0] * batch_size

        self.pooled = None
        self._pool_lengths = [0] * batch_size

        self._lengths = [2**31] * batch_size
        self._processed = [0] * batch_size
        self._speculation = None
        self._speculation_generation = 0

    @property
    def batch_size(self):
        return len(self.remainder)

    @property
    def is_speculating(self):
        return self._speculation is not None

    def _speculative_valid_lengths(self, physical_lengths):
        starts = [
            min(padding, physical)
            for padding, physical in zip(self.left_padding, physical_lengths)
        ]
        valid = [
            max(0, min(limit - processed, physical - start))
            for limit, processed, physical, start in zip(
                self._lengths,
                self._processed,
                physical_lengths,
                starts,
            )
        ]
        return starts, valid

    def start_speculation(self, length: int) -> int:
        length = int(length)
        if length < 1:
            raise ValueError("Speculative cache length must be positive.")
        _, valid = self._speculative_valid_lengths([length] * self.batch_size)
        needs_history = any(
            remainder + count >= self.ratio
            for remainder, count in zip(self.remainder, valid)
        )
        self._speculation_generation += 1
        self._speculation = {
            "generation": self._speculation_generation,
            "length": length,
            "remainder": list(self.remainder),
            "pool_lengths": list(self._pool_lengths),
            "lengths": list(self._lengths),
            "processed": list(self._processed),
            "left_padding": list(self.left_padding),
            "buf_kv": (
                mx.array(self.buf_kv)
                if needs_history and self.buf_kv is not None
                else None
            ),
            "buf_gate": (
                mx.array(self.buf_gate)
                if needs_history and self.buf_gate is not None
                else None
            ),
            "pooled": self.pooled,
            "needs_history": needs_history,
            "inputs": [],
            "input_length": 0,
        }
        return self._speculation_generation

    def _record_speculative_inputs(self, kv, gate):
        _record_pooling_speculative_inputs(self._speculation, kv, gate)

    def validate_speculation(self, lengths, generation: Optional[int] = None):
        transaction = self._speculation
        if transaction is None:
            raise RuntimeError("No speculative cache transaction is active.")
        if generation is not None and generation != transaction["generation"]:
            raise RuntimeError("Attempted to commit a stale cache transaction.")
        lengths = _speculative_lengths(lengths, self.batch_size, transaction["length"])
        if (
            transaction["needs_history"]
            and transaction["input_length"] != transaction["length"]
        ):
            raise RuntimeError(
                "Speculative pooling inputs cover "
                f"{transaction['input_length']} of {transaction['length']} tokens."
            )
        return transaction, lengths

    def commit_speculation(self, lengths, generation: Optional[int] = None) -> None:
        transaction, lengths = self.validate_speculation(lengths, generation)
        self.remainder = list(transaction["remainder"])
        self._pool_lengths = list(transaction["pool_lengths"])
        self._lengths = list(transaction["lengths"])
        self._processed = list(transaction["processed"])
        self.left_padding = list(transaction["left_padding"])
        starts, valid = self._speculative_valid_lengths(lengths)

        if transaction["needs_history"]:
            kv, gate = _pooling_speculative_inputs(transaction)
            self.buf_kv = _select_pooling_remainder(
                transaction["buf_kv"],
                kv,
                self.remainder,
                starts,
                valid,
                self.ratio,
            )
            self.buf_gate = _select_pooling_remainder(
                transaction["buf_gate"],
                gate,
                self.remainder,
                starts,
                valid,
                self.ratio,
            )

        new_counts = [
            (remainder + count) // self.ratio
            for remainder, count in zip(self.remainder, valid)
        ]
        self.remainder = [
            (remainder + count) % self.ratio
            for remainder, count in zip(self.remainder, valid)
        ]
        self._pool_lengths = [
            pooled + count for pooled, count in zip(self._pool_lengths, new_counts)
        ]
        self._processed = [
            processed + count for processed, count in zip(self._processed, valid)
        ]
        self.left_padding = [
            padding - start for padding, start in zip(self.left_padding, starts)
        ]

        pooled_length = max(self._pool_lengths, default=0)
        if pooled_length == 0:
            self.pooled = None
        elif self.pooled is not None:
            self.pooled = mx.contiguous(self.pooled[:, :pooled_length])
        self._speculation = None

    def abort_speculation(self, generation: Optional[int] = None) -> None:
        transaction = self._speculation
        if transaction is None:
            return
        if generation is not None and generation != transaction["generation"]:
            raise RuntimeError("Attempted to abort a stale cache transaction.")
        self.remainder = transaction["remainder"]
        self._pool_lengths = transaction["pool_lengths"]
        self._lengths = transaction["lengths"]
        self._processed = transaction["processed"]
        self.left_padding = transaction["left_padding"]
        if transaction["needs_history"]:
            self.buf_kv = transaction["buf_kv"]
            self.buf_gate = transaction["buf_gate"]
        self.pooled = transaction["pooled"]
        self._speculation = None

    @property
    def offset(self):
        return mx.array(self._pool_lengths, dtype=mx.int32)

    def prepare(self, *, lengths=None, right_padding=None, left_padding=None):
        if left_padding is not None:
            if (
                self.buf_kv is not None
                or self.pooled is not None
                or any(self.remainder)
            ):
                raise ValueError(
                    "Left padding can only be added to an empty BatchPoolingCache"
                )
            if isinstance(left_padding, mx.array):
                left_padding = left_padding.tolist()
            if len(left_padding) != len(self.left_padding):
                raise ValueError("Left padding must match the cache batch size")
            self.left_padding = [
                current + int(pad)
                for current, pad in zip(self.left_padding, left_padding)
            ]
        if lengths is not None:
            self._lengths = [
                processed + length
                for processed, length in zip(self._processed, lengths)
            ]

    def finalize(self):
        self._lengths = [2**31] * len(self._pool_lengths)

    def accumulate_windows(self, kv: mx.array, gate: mx.array, offset):
        B, L, D1 = kv.shape
        _, _, D2 = gate.shape
        ratio = self.ratio
        self._record_speculative_inputs(kv, gate)

        if not (
            len(self.left_padding) == len(self._lengths) == len(self._processed) == B
        ):
            raise ValueError("Pooling cache metadata must match the input batch size")

        if self.buf_kv is None:
            self.buf_kv = mx.zeros((B, ratio, D1), dtype=kv.dtype)
            self.buf_gate = mx.zeros((B, ratio, D2), dtype=gate.dtype)

        # Each row can start at a different physical position because prompt
        # batches are left-padded. Only logical tokens participate in pooling.
        starts = [min(pad, L) for pad in self.left_padding]
        self.left_padding = [
            pad - start for pad, start in zip(self.left_padding, starts)
        ]
        valid_lengths = [
            max(0, min(length - processed, L - start))
            for length, processed, start in zip(self._lengths, self._processed, starts)
        ]
        for i in range(B):
            self._processed[i] += valid_lengths[i]

        totals = [vl + r for vl, r in zip(valid_lengths, self.remainder)]
        usable = [(t // ratio) * ratio for t in totals]
        max_usable = max(usable)
        new_remainder = [t % ratio for t in totals]

        # No sequence produced a full window yet
        if max_usable == 0:
            for i in range(B):
                r = self.remainder[i]
                vl = valid_lengths[i]
                start = starts[i]
                self.buf_kv[i, r : r + vl] = kv[i, start : start + vl]
                self.buf_gate[i, r : r + vl] = gate[i, start : start + vl]
            self.remainder = new_remainder

            r_kv = mx.zeros((B, 0, D1), dtype=kv.dtype)
            r_gate = mx.zeros((B, 0, D2), dtype=gate.dtype)
            r_base = 0
            return r_kv, r_gate, r_base

        # At least one sequence completed a window
        r_kv = mx.zeros((B, max_usable, D1), dtype=kv.dtype)
        r_gate = mx.zeros((B, max_usable, D2), dtype=gate.dtype)
        r_base = [0] * B

        new_buf_kv = mx.zeros_like(self.buf_kv)
        new_buf_gate = mx.zeros_like(self.buf_gate)

        for i in range(B):
            r = self.remainder[i]
            vl = valid_lengths[i]
            u = usable[i]
            nr = new_remainder[i]
            start = starts[i]

            if u > 0:
                # Tokens from the buffer (the leftover from last call)
                if r > 0:
                    r_kv[i, :r] = self.buf_kv[i, :r]
                    r_gate[i, :r] = self.buf_gate[i, :r]

                # Tokens from the new input that complete full windows
                consume = u - r
                r_kv[i, r : r + consume] = kv[i, start : start + consume]
                r_gate[i, r : r + consume] = gate[i, start : start + consume]

                r_base[i] = (
                    offset[i] + start - r
                    if isinstance(offset, mx.array)
                    else offset + start - r
                )

            # Fill new remainder buffer from the tail of the input
            if nr > 0:
                if u > 0:
                    # Old remainder was consumed into usable output;
                    # new remainder is purely from the tail of new input.
                    new_buf_kv[i, :nr] = kv[i, start + vl - nr : start + vl]
                    new_buf_gate[i, :nr] = gate[i, start + vl - nr : start + vl]
                else:
                    # No full window produced: carry over old buffer and
                    # append any new valid tokens.
                    if r > 0:
                        new_buf_kv[i, :r] = self.buf_kv[i, :r]
                        new_buf_gate[i, :r] = self.buf_gate[i, :r]
                    if vl > 0:
                        new_buf_kv[i, r : r + vl] = kv[i, start : start + vl]
                        new_buf_gate[i, r : r + vl] = gate[i, start : start + vl]

        self.buf_kv = new_buf_kv
        self.buf_gate = new_buf_gate
        self.remainder = new_remainder

        r_base = mx.array(r_base)
        return r_kv, r_gate, r_base

    def update_and_fetch(self, px: mx.array):
        B, N, D = px.shape

        if N == 0:
            if self.pooled is None:
                return mx.zeros((B, 0, D), dtype=px.dtype)
            return self.pooled

        # Derive how many new pooled tokens each sequence actually produced.
        new_counts = [
            (self._processed[i] - self.remainder[i]) // self.ratio
            - self._pool_lengths[i]
            for i in range(B)
        ]
        max_new = max(new_counts)
        if max_new == 0:
            if self.pooled is None:
                return mx.zeros((B, 0, D), dtype=px.dtype)
            return self.pooled

        max_pool = max(self._pool_lengths) + max_new

        if self.pooled is None:
            self.pooled = mx.zeros((B, max_pool, D), dtype=px.dtype)
        elif self.pooled.shape[1] < max_pool:
            pad = mx.zeros((B, max_pool - self.pooled.shape[1], D),
                           dtype=self.pooled.dtype)
            self.pooled = mx.concatenate([self.pooled, pad], axis=1)

        for i in range(B):
            nc = new_counts[i]
            if nc > 0:
                pl = self._pool_lengths[i]
                self.pooled[i, pl : pl + nc] = px[i, :nc]
                self._pool_lengths[i] = pl + nc

        return self.pooled

    def make_mask(self, L: int = 1, offset=0):
        if self.pooled is None:
            return None

        B, P, _ = self.pooled.shape
        pool_lengths = mx.array(self._pool_lengths)

        # Length based mask
        pool_idx = mx.arange(P)[None, None, :]
        valid = pool_idx < pool_lengths[:, None, None]

        # Decode so no need for causal masking
        if L == 1:
            if all(pl == P for pl in self._pool_lengths):
                return None
            return valid

        # Prompt so we need to combine with causal
        if isinstance(offset, mx.array):
            query_pos = offset[:, None] + mx.arange(1, L + 1)
        else:
            query_pos = offset + mx.arange(offset + 1, offset + L + 1)[None]

        causal = pool_idx < (query_pos[..., None] // self.ratio)
        mask = causal & valid
        return mask

    @property
    def state(self):
        return (self.buf_kv, self.buf_gate, self.pooled)

    @state.setter
    def state(self, v):
        self.buf_kv, self.buf_gate, self.pooled = v

    @property
    def meta_state(self):
        return (
            self.ratio,
            self.remainder,
            self._pool_lengths,
            self._processed,
            self.left_padding,
        )

    @meta_state.setter
    def meta_state(self, v):
        if len(v) == 4:
            self.ratio, self.remainder, self._pool_lengths, self._processed = v
            self.left_padding = [0] * len(self.remainder)
        else:
            (
                self.ratio,
                self.remainder,
                self._pool_lengths,
                self._processed,
                self.left_padding,
            ) = v
        self._lengths = [2**31] * len(self.remainder)

    def is_trimmable(self):
        return self.pooled is None

    def trim(self, n):
        n = min(min(self.remainder), n)
        for i in range(len(self.remainder)):
            self.remainder[i] -= n
            self._processed[i] -= n
        return n

    def size(self):
        return 0 if self.pooled is None else self.pooled.shape[1]

    def empty(self):
        return self.pooled is None and all(r == 0 for r in self.remainder)

    @property
    def nbytes(self):
        arrays = {
            id(value): value
            for value in (self.buf_kv, self.buf_gate, self.pooled)
            if isinstance(value, mx.array)
        }
        if self._speculation is not None:
            for key in ("buf_kv", "buf_gate", "pooled"):
                value = self._speculation[key]
                if isinstance(value, mx.array):
                    arrays[id(value)] = value
            _pooling_speculative_nbytes(self._speculation, arrays)
        return sum(value.nbytes for value in arrays.values())

    def filter(self, batch_indices):
        if isinstance(batch_indices, mx.array):
            idx_list = batch_indices.tolist()
        else:
            idx_list = list(batch_indices)

        if self.buf_kv is not None:
            self.buf_kv = self.buf_kv[batch_indices]
            self.buf_gate = self.buf_gate[batch_indices]
        if self.pooled is not None:
            self.pooled = self.pooled[batch_indices]

        self.remainder = [self.remainder[i] for i in idx_list]
        self._pool_lengths = [self._pool_lengths[i] for i in idx_list]
        self._lengths = [self._lengths[i] for i in idx_list]
        self._processed = [self._processed[i] for i in idx_list]
        self.left_padding = [self.left_padding[i] for i in idx_list]

    def extend(self, other):
        # Merge the remainder buffers
        if self.buf_kv is None and other.buf_kv is None:
            pass
        elif self.buf_kv is not None and other.buf_kv is not None:
            self.buf_kv = mx.concatenate(
                [self.buf_kv, _keep_dtype(other.buf_kv, self.buf_kv)], axis=0)
            self.buf_gate = mx.concatenate(
                [self.buf_gate, _keep_dtype(other.buf_gate, self.buf_gate)],
                axis=0)
        elif self.buf_kv is None:
            B = len(self.remainder)
            D1 = other.buf_kv.shape[2]
            D2 = other.buf_gate.shape[2]
            self.buf_kv = mx.concatenate(
                [mx.zeros((B, self.ratio, D1), dtype=other.buf_kv.dtype), other.buf_kv],
                axis=0,
            )
            self.buf_gate = mx.concatenate(
                [
                    mx.zeros((B, self.ratio, D2), dtype=other.buf_gate.dtype),
                    other.buf_gate,
                ],
                axis=0,
            )
        else:
            B2 = len(other.remainder)
            D1 = self.buf_kv.shape[2]
            D2 = self.buf_gate.shape[2]
            self.buf_kv = mx.concatenate(
                [self.buf_kv, mx.zeros((B2, self.ratio, D1), dtype=self.buf_kv.dtype)],
                axis=0,
            )
            self.buf_gate = mx.concatenate(
                [
                    self.buf_gate,
                    mx.zeros((B2, self.ratio, D2), dtype=self.buf_gate.dtype),
                ],
                axis=0,
            )

        # Merge the pooled buffers
        if self.pooled is None and other.pooled is None:
            pass
        else:
            B1 = len(self.remainder)
            B2 = len(other.remainder)
            P1 = 0 if self.pooled is None else self.pooled.shape[1]
            P2 = 0 if other.pooled is None else other.pooled.shape[1]
            max_P = max(P1, P2)

            if max_P > 0:
                if self.pooled is not None:
                    D = self.pooled.shape[2]
                else:
                    D = other.pooled.shape[2]
                dt = (self.pooled if self.pooled is not None else other.pooled).dtype

                def pad_pool(pooled, B, P):
                    if pooled is None:
                        return mx.zeros((B, max_P, D), dtype=dt)
                    if pooled.dtype != dt:
                        pooled = pooled.astype(dt)
                    if P < max_P:
                        pad = mx.zeros((pooled.shape[0], max_P - P, D), dtype=dt)
                        return mx.concatenate([pooled, pad], axis=1)
                    return pooled

                self.pooled = mx.concatenate(
                    [pad_pool(self.pooled, B1, P1), pad_pool(other.pooled, B2, P2)],
                    axis=0,
                )

        self.remainder = self.remainder + other.remainder
        self._pool_lengths = self._pool_lengths + other._pool_lengths
        self._lengths = self._lengths + other._lengths
        self._processed = self._processed + other._processed
        self.left_padding = self.left_padding + other.left_padding

    def extract(self, idx):
        cache = PoolingCache(self.ratio)
        pl = self._pool_lengths[idx]
        r = self.remainder[idx]

        if self.pooled is not None and pl > 0:
            cache.pooled = mx.contiguous(self.pooled[idx : idx + 1, :pl])

        if self.buf_kv is not None and r > 0:
            cache.buf_kv = mx.contiguous(self.buf_kv[idx : idx + 1])
            cache.buf_gate = mx.contiguous(self.buf_gate[idx : idx + 1])
            cache.remainder = r

        return cache

    @classmethod
    def merge(cls, caches, prefix_lens=None):
        """Merge a list of PoolingCache instances into a BatchPoolingCache."""
        # APC passes prefix lengths to custom merge implementations. Pooling
        # caches derive progress from each row's pooled length and remainder.
        del prefix_lens
        B = len(caches)
        if not all(c.ratio == caches[0].ratio for c in caches):
            raise ValueError(
                "BatchPoolingCache can only merge caches with the same ratio"
            )
        ratio = caches[0].ratio
        batch_cache = cls(ratio, [0] * B)

        # Check if all caches are empty
        if all(c.empty() for c in caches):
            return batch_cache

        # Merge pooled buffers
        pool_sizes = [c.size() for c in caches]
        max_pool = max(pool_sizes)
        if max_pool > 0:
            D = next(c.pooled.shape[2] for c in caches if c.pooled is not None)
            dt = next(c.pooled.dtype for c in caches if c.pooled is not None)
            pooled = mx.zeros((B, max_pool, D), dtype=dt)
            for i, c in enumerate(caches):
                if c.pooled is not None:
                    ps = c.pooled.shape[1]
                    pooled[i, :ps] = c.pooled[0]
            batch_cache.pooled = pooled

        batch_cache._pool_lengths = pool_sizes
        batch_cache.remainder = [c.remainder for c in caches]
        batch_cache._processed = [
            c.remainder + ps * ratio for c, ps in zip(caches, pool_sizes)
        ]

        # Merge remainder buffers
        has_buf = any(c.buf_kv is not None for c in caches)
        if has_buf:
            D1 = next(c.buf_kv.shape[2] for c in caches if c.buf_kv is not None)
            D2 = next(c.buf_gate.shape[2] for c in caches if c.buf_gate is not None)
            dt = next(c.buf_kv.dtype for c in caches if c.buf_kv is not None)
            buf_kv = mx.zeros((B, ratio, D1), dtype=dt)
            buf_gate = mx.zeros((B, ratio, D2), dtype=dt)
            for i, c in enumerate(caches):
                if c.buf_kv is not None and c.remainder > 0:
                    buf_kv[i, : c.remainder] = c.buf_kv[0, : c.remainder]
                    buf_gate[i, : c.remainder] = c.buf_gate[0, : c.remainder]
            batch_cache.buf_kv = buf_kv
            batch_cache.buf_gate = buf_gate

        return batch_cache


class SimpleKVCache(_BaseCache):
    """A simple key-value cache for transformer attention layers.

    Stores and concatenates key/value tensors along sequence dimension.
    """

    def __init__(self):
        self.keys = None
        self.values = None
        self.cache_length = 0

    def update_and_fetch(self, keys, values):
        """Update cache with new key/value tensors and return full cache.

        Args:
            keys: New key tensor to add [batch, heads, seq_len, head_dim]
            values: New value tensor to add [batch, heads, seq_len, head_dim]

        Returns:
            Tuple of (cached_keys, cached_values) containing full cache history
        """
        if self.cache_length == 0:
            # First update - just store tensors
            self.keys = keys
            self.values = values
        else:
            # Concatenate with existing cache along sequence dimension
            self.keys = mx.concatenate(
                [self.keys, _keep_dtype(keys, self.keys)], axis=2)
            self.values = mx.concatenate(
                [self.values, _keep_dtype(values, self.values)], axis=2)

        self.cache_length += keys.shape[2]
        return self.keys, self.values

    def fetch(self):
        return self.keys, self.values

    def update(self, keys, values):
        """Update cache with new key/value tensors without returning.

        Args:
            keys: New key tensor to store
            values: New value tensor to store
        """
        self.keys = keys
        self.values = values
        self.cache_length += keys.shape[2]

    @property
    def state(self):
        if self.keys is None:
            return None, None
        return (
            self.keys[..., : self.cache_length, :],
            self.values[..., : self.cache_length, :],
        )

    @state.setter
    def state(self, value):
        self.keys, self.values = value
        self.cache_length = 0 if self.keys is None else int(self.keys.shape[2])

    @property
    def meta_state(self):
        return str(self.cache_length)

    @meta_state.setter
    def meta_state(self, value):
        self.cache_length = int(value or 0)

    @classmethod
    def from_state(cls, state, meta_state):
        cache = cls()
        cache.state = state
        cache.meta_state = meta_state
        return cache

    def prefix_cache_snapshot(self):
        return {"state": self.state, "meta_state": self.meta_state}

    def prefix_cache_restore(self, snapshot):
        self.state = snapshot["state"]
        self.meta_state = snapshot["meta_state"]

    def empty(self):
        return self.keys is None

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


class StaticPrefixKVCache(_BaseCache):
    """Fixed-capacity KV cache with prefix fetch semantics.

    ``update_and_fetch`` returns only the populated prefix so normal encoder
    prefill attention sees the same shapes as a dynamic cache. Decoder code can
    use ``decoder_state`` to attend over the full fixed allocation together with
    an attention mask that hides unpopulated entries.
    """

    def memory_profile(self, token_count):
        if self.read_only:
            return CacheMemory(source_bytes=self.nbytes, fixed_bytes=self.nbytes)
        return replace(
            _kv_memory_profile(self, token_count), min_capacity=self.max_size
        )

    def __init__(self, max_size: int, step: int = 256, read_only: bool = False):
        self.max_size = int(max_size)
        self.step = int(step)
        self.keys = None
        self.values = None
        self.offset = 0
        self.read_only = read_only

    @classmethod
    def from_prefix(cls, other: "StaticPrefixKVCache") -> "StaticPrefixKVCache":
        cache = cls(other.max_size, other.step, read_only=True)
        cache.reset_from_prefix(other)
        return cache

    def reset_from_prefix(self, other: "StaticPrefixKVCache") -> None:
        self.keys = other.keys
        self.values = other.values
        self.offset = other.offset
        self.max_size = other.max_size
        self.step = other.step
        self.read_only = True

    def _capacity_for(self, needed: int) -> int:
        if needed <= self.max_size:
            return self.max_size
        return ((needed + self.step - 1) // self.step) * self.step

    def _ensure_capacity(self, keys: mx.array, values: mx.array, needed: int) -> None:
        if self.keys is not None and needed <= self.keys.shape[2]:
            return

        B, n_kv_heads, _, k_head_dim = keys.shape
        v_head_dim = values.shape[-1]
        capacity = self._capacity_for(needed)
        new_keys = mx.zeros((B, n_kv_heads, capacity, k_head_dim),
                            dtype=_grow_dtype(self.keys, keys))
        new_values = mx.zeros((B, n_kv_heads, capacity, v_head_dim),
                              dtype=_grow_dtype(self.values, values))
        if self.keys is not None and self.offset > 0:
            new_keys[..., : self.offset, :] = self.keys[..., : self.offset, :]
            new_values[..., : self.offset, :] = self.values[..., : self.offset, :]
        self.keys = new_keys
        self.values = new_values
        self.max_size = capacity

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> Tuple[mx.array, mx.array]:
        if self.read_only:
            if self.keys is None:
                return keys, values
            return (
                mx.concatenate([self.keys[..., : self.offset, :], keys], axis=2),
                mx.concatenate([self.values[..., : self.offset, :], values], axis=2),
            )

        seq_len = keys.shape[2]
        prev = self.offset
        end = prev + seq_len
        self._ensure_capacity(keys, values, end)
        self.keys[..., prev:end, :] = keys
        self.values[..., prev:end, :] = values
        self.offset = end
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    @property
    def state(self):
        if self.keys is None:
            return None, None
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    @state.setter
    def state(self, v):
        if v is not None and len(v) == 2:
            self.keys, self.values = v
            if self.keys is not None:
                self.offset = self.keys.shape[2]
                self.max_size = self.keys.shape[2]

    @property
    def decoder_state(self):
        if self.keys is None:
            return None, None
        return self.keys, self.values

    @property
    def meta_state(self):
        return tuple(
            map(str, (self.max_size, self.step, self.offset, int(self.read_only)))
        )

    @meta_state.setter
    def meta_state(self, v):
        values = list(map(int, v))
        self.max_size, self.step, self.offset = values[:3]
        self.read_only = bool(values[3]) if len(values) > 3 else False

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(int(n), self.offset)
        self.offset -= n
        return n

    def empty(self):
        return self.keys is None

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes
