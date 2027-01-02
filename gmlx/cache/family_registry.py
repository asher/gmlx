# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Declarative cache-family registry unifying KV cache dispatch across gmlx.

Replaces open-coded per-class ``isinstance`` and method-identity switch ladders
across prompt caching, checkpoints, L0 prefix reuse, pool wrapping, batch
promotion, and cluster snapshot booking without importing ``gmlx._vendor`` or
``gmlx.models.*`` at module load time.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mlx.core as mx

from gmlx.cache import kv_cache as kc
from gmlx.cache.paged_base import LayerCacheMeta, copy_template_flags


@dataclass(frozen=True)
class CacheFamilySpec:
    """Declarative metadata and lifecycle hooks for one KV cache family."""

    family: str
    pool_kind: str | None = None
    paged_mode: str | None = None
    span_kind: str = ""
    is_latent: bool = False
    is_container: bool = False
    is_recurrent: bool = False
    apc_capability: str = "checkpoint"  # pageable|windowed|checkpoint|composite|unsupported
    block_eligible: bool = False
    block_eligible_dense_batch: bool = True
    exact_trimmable: bool = False
    exact_offset_must_match: bool = True
    supports_ckpt_tier: bool = False
    ckpt_span_slot: str | None = None  # "kv" | "rot" | "kvarn" | None
    kv_policy_kind: str = "other"  # kv|window|kvarn|pool|state|optout|other
    leaf_kind: str | None = None  # single-row probe leaf kind for pool building
    class_keys: tuple[tuple[str, str], ...] = ()
    # Zero-alloc booking hooks for cluster/host._copied_bytes.
    copied_bytes_single: Callable[[Any], int | None] | None = None
    copied_bytes_batch: Callable[[Any], int | None] | None = None
    snapshot_owner_names: tuple[tuple[str, str], ...] = ()
    extract_owner_name: tuple[str, str] | None = None


_SPECS_BY_NAME: dict[str, CacheFamilySpec] = {}
_SPECS_BY_CLASS_KEY: dict[tuple[str, str], CacheFamilySpec] = {}
_SPECS_BY_SPAN_KIND: dict[str, CacheFamilySpec] = {}
_TYPE_CACHE: dict[type, CacheFamilySpec | None] = {}
_EXACT_TYPE_CACHE: dict[type, CacheFamilySpec | None] = {}


def register_family(spec: CacheFamilySpec) -> CacheFamilySpec:
    """Register (or replace) a CacheFamilySpec in the global registry."""
    _SPECS_BY_NAME[spec.family] = spec
    for key in spec.class_keys:
        _SPECS_BY_CLASS_KEY[key] = spec
    if spec.span_kind:
        _SPECS_BY_SPAN_KIND[spec.span_kind] = spec
    _TYPE_CACHE.clear()
    _EXACT_TYPE_CACHE.clear()
    return spec


def all_family_specs() -> tuple[CacheFamilySpec, ...]:
    """Return every registered CacheFamilySpec in registration order."""
    return tuple(_SPECS_BY_NAME.values())


def paged_family_specs() -> tuple[CacheFamilySpec, ...]:
    """Return every registered CacheFamilySpec backed by a PagePool."""
    return tuple(s for s in _SPECS_BY_NAME.values() if s.pool_kind is not None)


def family_spec_for_name(family: str) -> CacheFamilySpec | None:
    return _SPECS_BY_NAME.get(family)


def family_spec_for_span_kind(span_kind: str) -> CacheFamilySpec | None:
    if not span_kind or span_kind == "kv":
        return _SPECS_BY_NAME.get("kv")
    return _SPECS_BY_SPAN_KIND.get(span_kind)


def _lookup_class_key(cls: type) -> CacheFamilySpec | None:
    mod = getattr(cls, "__module__", "") or ""
    name = getattr(cls, "__name__", "") or ""
    spec = _SPECS_BY_CLASS_KEY.get((mod, name))
    if spec is not None:
        return spec
    # Allow module-prefix registrations for vendored or moved aliases.
    for (reg_mod, reg_name), cand in _SPECS_BY_CLASS_KEY.items():
        if reg_name == name and (
            reg_mod == "*"
            or (reg_mod.endswith(".") and mod.startswith(reg_mod))
        ):
            return cand
    return None


def family_spec_for(
    obj_or_cls: Any, *, exact: bool = False
) -> CacheFamilySpec | None:
    """Resolve the CacheFamilySpec for a cache instance or class."""
    if obj_or_cls is None:
        return None
    cls = obj_or_cls if isinstance(obj_or_cls, type) else type(obj_or_cls)
    if exact:
        if cls in _EXACT_TYPE_CACHE:
            return _EXACT_TYPE_CACHE[cls]
        spec = _lookup_class_key(cls)
        _EXACT_TYPE_CACHE[cls] = spec
        return spec
    if cls in _TYPE_CACHE:
        return _TYPE_CACHE[cls]
    spec = None
    for base in cls.__mro__:
        if base is object:
            break
        spec = _lookup_class_key(base)
        if spec is not None:
            break
    _TYPE_CACHE[cls] = spec
    return spec


def family_spec_for_span(item: Any) -> CacheFamilySpec | None:
    """Resolve the CacheFamilySpec for a LayerPageSpan or KVarNPageSpan."""
    if item is None:
        return None
    if getattr(item, "is_kvarn_span", False):
        return _SPECS_BY_NAME.get("kvarn")
    if not (hasattr(item, "span") and hasattr(item, "layer_idx")):
        return None
    kind = str(getattr(item, "kind", "") or "kv")
    if kind in ("", "kv"):
        if (
            int(
                getattr(item, "max_size", 0)
                or getattr(getattr(item, "span", None), "window_size", 0)
                or 0
            )
            > 0
        ):
            return _SPECS_BY_NAME.get("window")
        if int(getattr(item, "bits", 0) or 0) > 0:
            return _SPECS_BY_NAME.get("quant")
        return _SPECS_BY_NAME.get("kv")
    return _SPECS_BY_SPAN_KIND.get(kind)


# ---- Zero-alloc snapshot byte sizing helpers (cluster/host._copied_bytes) --


def _array_bytes(tree: Any) -> int:
    if isinstance(tree, mx.array):
        return int(tree.nbytes)
    if isinstance(tree, dict):
        return sum(_array_bytes(v) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        return sum(_array_bytes(v) for v in tree)
    return 0


def _slice_axis2_bytes(tree: Any, length: int) -> int:
    if tree is None:
        return 0
    if isinstance(tree, (list, tuple)):
        return sum(_slice_axis2_bytes(x, length) for x in tree)
    if not isinstance(tree, mx.array):
        return 0
    if tree.ndim < 3:
        return int(tree.nbytes)
    n = int(tree.shape[2])
    if n <= 0 or length <= 0:
        return 0
    take = min(int(length), n)
    return (int(tree.nbytes) // n) * take


def _quantized_deq_bytes(c: Any, n_toks: int) -> int | None:
    if n_toks <= 0:
        return 0
    bits = getattr(c, "bits", None)
    if (
        not isinstance(bits, int)
        or isinstance(bits, bool)
        or bits <= 0
        or 32 % bits != 0
    ):
        return None
    pack = 32 // bits
    total = 0
    for side in (getattr(c, "keys", None), getattr(c, "values", None)):
        if not isinstance(side, (tuple, list)) or len(side) < 2:
            return None
        q, scales = side[0], side[1]
        if (
            not isinstance(q, mx.array)
            or not isinstance(scales, mx.array)
            or q.ndim < 4
        ):
            return None
        toks = max(0, min(int(n_toks), int(q.shape[2])))
        elems = (
            int(q.shape[0]) * int(q.shape[1]) * toks * int(q.shape[3]) * pack
        )
        total += elems * int(scales.dtype.size)
    return total


def _copied_bytes_batch_kv(c: Any) -> int:
    pad = int(kc.host_row(c, "left_padding")[0])
    end = c._idx if c._row_ends is None else c._row_ends[0]
    end_i = int(end) if isinstance(end, (int, float)) else 0
    toks = max(0, end_i - pad)
    return _slice_axis2_bytes(c.keys, toks) + _slice_axis2_bytes(c.values, toks)


def _copied_bytes_batch_rot(c: Any) -> int:
    pad = max(0, kc.host_row(c, "left_padding")[0])
    end = c.max_size if c.rotated else c._idx
    end_i = int(end) if isinstance(end, (int, float)) else 0
    toks = max(0, end_i - pad)
    return _slice_axis2_bytes(c.keys, toks) + _slice_axis2_bytes(c.values, toks)


def _copied_bytes_batch_quant(c: Any) -> int:
    pad = int(kc.host_row(c, "left_padding")[0])
    end = c._idx
    end_i = int(end) if isinstance(end, (int, float)) else 0
    toks = max(0, end_i - pad)
    return _slice_axis2_bytes(c.keys, toks) + _slice_axis2_bytes(c.values, toks)


def _copied_bytes_arrays(c: Any) -> int:
    if c._slots is not None and c._pool is not None:
        rows = len(c._slots)
        total = 0
        for p in c._pool:
            if p is not None and p.shape[0] > 0:
                total += (int(p.nbytes) // int(p.shape[0])) * rows
        if len(c.cache) > len(c._pool):
            total += _array_bytes(c.cache[len(c._pool) :])
    else:
        total = _array_bytes(c.cache)
    return total + _array_bytes(c.left_padding) + _array_bytes(c.lengths)


def _copied_bytes_buffered_rot(c: Any) -> int:
    if int(getattr(c, "keep", 0) or 0) == 0:
        if (
            int(getattr(c, "offset", 0) or 0) <= 0
            or int(getattr(c, "_idx", 0) or 0) <= 0
        ):
            return 0
        return _slice_axis2_bytes(c.keys, c._idx) + _slice_axis2_bytes(
            c.values, c._idx
        )
    return _array_bytes((c.keys, c.values))


def _copied_bytes_rot(c: Any) -> int:
    return _array_bytes((c.keys, c.values))


def _copied_bytes_chunked(c: Any) -> int:
    return _array_bytes((c.keys, c.values))


def _copied_bytes_quant(c: Any) -> int:
    return _slice_axis2_bytes(c.keys, c.offset) + _slice_axis2_bytes(
        c.values, c.offset
    )


def _copied_bytes_kv(c: Any) -> int:
    total = _slice_axis2_bytes(c.keys, c.offset) + _slice_axis2_bytes(
        c.values, c.offset
    )
    ik = getattr(c, "ik", None)
    if ik is not None:
        total += _slice_axis2_bytes(ik, c.offset)
    return total


def _copied_bytes_ring_sliding(c: Any) -> int:
    prefill = getattr(c, "prefill_length", None)
    if prefill is None:
        end = int(c.offset)
    else:
        end = min(int(c.offset), int(prefill) + int(c.window_size))
    return _slice_axis2_bytes(c.keys, end) + _slice_axis2_bytes(c.values, end)


def _copied_bytes_pooling(c: Any) -> int:
    return _array_bytes((c.buf_kv, c.buf_gate, c.pooled))


def _method_matches_owner(
    cls: type, attr: str, owner_names: tuple[tuple[str, str], ...]
) -> bool:
    """Verify ``cls.<attr>`` is defined on one of the allowed ``(mod, qualname)``
    owner classes, rejecting custom subclass overrides."""
    fn = getattr(cls, attr, None)
    if fn is None:
        return False
    fn_mod = getattr(fn, "__module__", "") or ""
    fn_qual = getattr(fn, "__qualname__", "") or ""
    expected = {f"{cls_name}.{attr}" for _, cls_name in owner_names}
    if fn_qual not in expected:
        return False
    allowed_mods = {mod for mod, _ in owner_names}
    return fn_mod in allowed_mods or "*" in allowed_mods


def copied_bytes_for_cache(c: Any) -> int | None:
    """Compute exact clone bytes for layer ``c`` from shapes and metadata with
    zero allocations and zero side effects. Returns None to fall back to source
    bytes when ``c`` overrides cloning in an unrecognized way."""
    if getattr(c, "is_paged", False):
        return None
    if callable(getattr(c, "extract", None)) and callable(
        getattr(c, "is_single_row", None)
    ):
        if not c.is_single_row():
            return None
        if c.empty():
            return 0
        if getattr(c, "holds_row_caches", False):
            rows = getattr(c, "rows", None)
            return copied_bytes_for_cache(rows[0]) if rows else 0
        spec = family_spec_for(c)
        if (
            spec is not None
            and spec.copied_bytes_batch is not None
            and spec.extract_owner_name is not None
            and _method_matches_owner(
                type(c), "extract", (spec.extract_owner_name,)
            )
        ):
            return spec.copied_bytes_batch(c)
        return None
    if isinstance(c, (kc.CacheList, tuple)):
        items = c.caches if isinstance(c, kc.CacheList) else c
        parts = [copied_bytes_for_cache(s) for s in items]
        if any(p is None for p in parts):
            return None
        return sum(p for p in parts if p is not None)
    spec = family_spec_for(c)
    if (
        spec is not None
        and spec.copied_bytes_single is not None
        and spec.snapshot_owner_names
        and _method_matches_owner(
            type(c), "prefix_cache_snapshot", spec.snapshot_owner_names
        )
    ):
        return spec.copied_bytes_single(c)
    if callable(getattr(c, "dequantize_for_apc", None)) and not callable(
        getattr(c, "prefix_cache_snapshot", None)
    ):
        n_toks = int(getattr(c, "offset", getattr(c, "_idx", 0)) or 0)
        return _quantized_deq_bytes(c, n_toks)
    return None


# ---- High-level declarative dispatch helpers -------------------------------


def cache_leaf_kind(c: Any) -> str | None:
    """Classify a single-row cache leaf for pool building without importing
    unused model modules."""
    if type(c) is kc.KVCache:
        return "kv"
    if type(c) is kc.RotatingKVCache:
        return (
            "window"
            if int(getattr(c, "keep", 0) or 0) == 0
            and int(getattr(c, "max_size", 0) or 0) > 0
            else None
        )
    spec = family_spec_for(c, exact=True)
    if spec is not None and spec.leaf_kind is not None:
        return spec.leaf_kind
    return None


def apc_capability_for(c: Any) -> str | None:
    """Return the APC capability string ('pageable', 'windowed', 'checkpoint',
    'composite', or 'unsupported') for ``c``, or None for unregistered types."""
    if c is None:
        return None
    if isinstance(c, tuple):
        return "composite"
    if getattr(c, "is_paged_window", False):
        return "windowed"
    if getattr(c, "preserve_auxiliary_kv_state", False) or getattr(
        c, "is_paged_hy_v4_flash", False
    ):
        return "checkpoint"
    spec = family_spec_for(c, exact=True)
    if spec is not None:
        return spec.apc_capability
    if getattr(c, "is_paged", False):
        spec_mro = family_spec_for(c)
        if spec_mro is not None:
            return spec_mro.apc_capability
    return None


def is_block_tier_eligible(c: Any) -> bool:
    """True when cache layer ``c`` can participate in APC block-tier storage
    and harvest (full-attention plain or uniform-quantized KV only)."""
    if c is None:
        return False
    if isinstance(c, (kc.CacheList, tuple)):
        return False
    if (
        getattr(c, "preserve_auxiliary_kv_state", False)
        or getattr(c, "is_paged_hy_v4_flash", False)
        or getattr(c, "is_paged_window", False)
    ):
        return False
    spec = family_spec_for(c, exact=True)
    if spec is not None:
        if not spec.block_eligible:
            return False
        if not spec.block_eligible_dense_batch and type(c) is kc.BatchKVCache:
            return False
        return True
    if getattr(c, "is_paged", False):
        spec_mro = family_spec_for(c)
        if spec_mro is not None:
            return spec_mro.block_eligible
    if hasattr(c, "dequantize_for_apc"):
        return True
    return kc.is_plain_kv_cache(c)


def is_block_harvest_eligible(c: Any) -> bool:
    """True when ``c`` may be harvested into APC prefix blocks.

    Rejects every registered non-block-eligible cache family, non-block paged
    cache, container, windowed cache, and KVCache subclass carrying auxiliary
    state, while allowing plain BatchKVCache rows and duck-typed plain KV
    stand-ins with ``keys`` and ``values`` compatible with
    ``harvest_blocks_from_batch_cache``.
    """
    if is_block_tier_eligible(c):
        return True
    if c is None or isinstance(c, (kc.CacheList, tuple)):
        return False
    if getattr(c, "preserve_auxiliary_kv_state", False) or getattr(
        c, "is_paged", False
    ):
        return False
    if type(c) is kc.BatchKVCache:
        return True
    if family_spec_for(c, exact=True) is not None:
        return False
    if isinstance(
        c,
        (kc.KVCache, kc.BatchKVCache, kc.RotatingKVCache, kc.BatchRotatingKVCache),
    ):
        return False
    if (
        getattr(c, "max_size", None) is not None
        or getattr(c, "window_size", None) is not None
        or getattr(c, "chunk_size", None) is not None
    ):
        return False
    return hasattr(c, "keys") and hasattr(c, "values")


def is_exact_trimmable_span(
    item: Any, entry_len: int | None = None
) -> bool:
    """True when a stored exact-tier span item can be safely prefix-trimmed."""
    spec = family_spec_for_span(item)
    if spec is None:
        return False
    sp = getattr(item, "span", None)
    if spec.family == "window":
        if sp is None:
            return False
        w_start = int(getattr(sp, "window_start_pos", 0) or 0)
        if w_start > 0 or int(sp.layer_valid_start_pos(item.layer_idx)) > 0:
            return False
        ms = int(getattr(item, "max_size", 0) or sp.window_size or 0)
        if ms > 0:
            if int(sp.length) > ms:
                return False
            if entry_len is not None and int(entry_len) > ms:
                return False
        return True
    if sp is not None and int(getattr(sp, "window_size", 0) or 0) > 0:
        return False
    return spec.exact_trimmable


def exact_offset_must_match(entry: Any) -> bool:
    """False for pooling caches whose offset counts pooled rows rather than
    logical tokens."""
    if isinstance(entry, (kc.CacheList, tuple)):
        return True
    spec = family_spec_for(entry)
    if spec is not None:
        return spec.exact_offset_must_match
    return True


def exact_entry_is_paged(entry: Any) -> bool:
    """True if an exact-tier prompt-cache list holds any LayerPageSpan or
    KVarNPageSpan (including inside nested CacheLists or tuples)."""
    stack = list(getattr(entry, "prompt_cache", ()) or ())
    while stack:
        item = stack.pop()
        if getattr(item, "is_kvarn_span", False) or (
            hasattr(item, "span") and hasattr(item, "layer_idx")
        ):
            return True
        if isinstance(item, kc.CacheList):
            stack.extend(item.caches)
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return False


def exact_item_non_paged_bytes(item: Any) -> int:
    """Non-paged RAM bytes owned by a stored exact-tier span item."""
    if getattr(item, "is_kvarn_span", False):
        return int(getattr(item, "side_nbytes", 0) or 0)
    if hasattr(item, "span") and hasattr(item, "layer_idx"):
        return 0
    return -1


def non_paged_bytes_for_cache(c: Any) -> float:
    """Live non-paged KV bytes owned by cache ``c`` for memory policy tracking.

    Paged caches own slab bytes tracked via PagePool governor registrants; only
    KVarN fixed side buffers count as non-paged live bytes.
    """
    if c is None or getattr(c, "cluster_remote", False):
        return 0.0
    if getattr(c, "is_paged_kvarn", False):
        return float(getattr(c, "side_nbytes", 0) or 0)
    if getattr(c, "is_paged", False):
        return 0.0
    if isinstance(c, kc.CacheList):
        return sum(non_paged_bytes_for_cache(sub) for sub in c.caches)
    if getattr(c, "holds_row_caches", False):
        rows = getattr(c, "rows", None)
        if isinstance(rows, (list, tuple)):
            return sum(non_paged_bytes_for_cache(r) for r in rows)
    fn = getattr(c, "admit_bytes", None)
    if callable(fn):
        rate, depth, fixed = fn()
        return float(rate) * int(depth) + float(fixed)
    return float(getattr(c, "nbytes", 0) or 0)


def ckpt_layout_tag(c: Any) -> str | None:
    """Return the checkpoint-tier layout tag for single-row layer ``c``, or None
    if ``c`` does not participate in the checkpoint tier."""
    if c is None:
        return None
    if getattr(c, "is_paged_batch", False) or getattr(
        c, "holds_row_caches", False
    ):
        return None
    if getattr(c, "is_paged_window", False) or isinstance(c, kc.RotatingKVCache):
        ms = int(getattr(c, "max_size", 0) or 0)
        keep = int(getattr(c, "keep", 0) or 0)
        return f"rot:{ms}:{keep}"
    if hasattr(c, "update_and_fetch_qsa") or getattr(c, "is_paged_qsa", False):
        ratio = int(getattr(c, "ratio", 4) or 4)
        return f"qsa:{ratio}"
    if (
        hasattr(c, "update_and_fetch_msa")
        or getattr(c, "is_paged_msa", False)
        or getattr(c, "is_paged_hy_v4", False)
        or getattr(c, "is_paged_hy_v4_flash", False)
        or getattr(c, "is_paged_nemochonk", False)
        or type(c).__name__ in ("HyV4KVCache", "HyV4FlashKVCache")
    ):
        return None
    spec = family_spec_for(c, exact=True)
    if spec is not None and not spec.supports_ckpt_tier:
        return None
    if getattr(c, "is_paged_kvarn", False) or (
        spec is not None and spec.family == "kvarn" and not hasattr(c, "ends")
    ):
        kb = int(getattr(c, "k_bits", 0) or 0)
        vb = int(getattr(c, "v_bits", 0) or 0)
        tc = int(getattr(c, "tail_cap", 0) or 0)
        return f"kvarn:{kb}:{vb}:{tc}"
    if isinstance(c, kc.KVCache):
        return "kv"
    if isinstance(c, kc.ArraysCache):
        return "arr"
    return None


def demote_paged_to_dense(c: Any) -> Any:
    """Convert any paged single-row or batched cache (or CacheList containing
    paged leaves) into a detached real dense cache copy."""
    if isinstance(c, kc.CacheList):
        sub = [demote_paged_to_dense(x) for x in c.caches]
        return copy_template_flags(kc.CacheList(*sub), c)
    if getattr(c, "is_paged_batch", False) and hasattr(c, "to_dense_batch"):
        return c.to_dense_batch()
    if getattr(c, "is_paged", False) and hasattr(c, "_detached_dense_copy"):
        return c._detached_dense_copy()
    return c


def paged_extend_compatible(ca: Any, cb: Any) -> bool:
    """True when two active paged batch caches belong to the same family,
    PagePool, layer index, and family-specific parameters for zero-copy extend."""
    if not (getattr(ca, "is_paged_batch", False) and getattr(cb, "is_paged_batch", False)):
        return False
    spec_a = family_spec_for(ca)
    spec_b = family_spec_for(cb)
    if spec_a is None or spec_a is not spec_b:
        return False
    if ca.pool is not cb.pool or int(ca.layer_idx) != int(cb.layer_idx):
        return False
    fam = spec_a.family
    if fam == "window":
        return int(ca.max_size) == int(cb.max_size)
    if fam == "quant":
        return (int(ca.bits), int(ca.group_size)) == (
            int(cb.bits),
            int(cb.group_size),
        )
    if fam == "kvarn":
        return bool(ca._compatible_paged(cb))
    if fam == "qsa":
        return int(ca.ratio) == int(cb.ratio)
    if fam == "kv":
        # Do not mix HyV4Flash 1-stream latent rows with 2-stream K/V rows.
        return bool(getattr(ca, "is_paged_hy_v4_flash", False)) == bool(
            getattr(cb, "is_paged_hy_v4_flash", False)
        )
    return True


def _carry_force_dense(dst: Any, src: Any) -> Any:
    if getattr(src, "_kq_force_dense", False):
        try:
            setattr(dst, "_kq_force_dense", True)
        except (AttributeError, TypeError):
            pass
    return dst


def promote_single_to_batch(c: Any) -> Any:
    """Promote a single-row cache into its 1-row batch counterpart, preserving
    per-layer policy metadata."""
    if isinstance(c, kc.CacheList):
        if (
            c.caches
            and getattr(type(c.caches[0]), "merge_entries", None) is not None
        ):
            out_cl = type(c).merge([c])
            copy_template_flags(out_cl, c)
            return _carry_force_dense(out_cl, c)
        out_cl = kc.CacheList(*(promote_single_to_batch(x) for x in c.caches))
        copy_template_flags(out_cl, c)
        return _carry_force_dense(out_cl, c)
    if getattr(c, "is_paged_batch", False):
        return c
    if getattr(c, "is_paged_kvarn", False):
        from gmlx.cache.paged_kvarn import PagedBatchKVarNKVCache

        return PagedBatchKVarNKVCache.merge([c])
    if type(c) is kc.QuantizedKVCache:
        b = kc.BatchQuantizedKVCache([0], group_size=c.group_size, bits=c.bits)
        if c.keys is not None and int(getattr(c, "offset", 0)) > 0:
            b.keys = c.keys
            b.values = c.values
            b._idx = c.offset
            b.offset = mx.array([c.offset])
        copy_template_flags(b, c)
        return _carry_force_dense(b, c)
    if getattr(c, "kv_quant_scheme", None) == "kvarn" and not hasattr(
        c, "ends"
    ):
        from gmlx.cache.kvarn_cache import BatchKVarNKVCache, KVarNKVCache

        if type(c) is KVarNKVCache:
            out = BatchKVarNKVCache.merge([c])
            copy_template_flags(out, c)
            return _carry_force_dense(out, c)
    merge_fn = getattr(c, "merge", None)
    if callable(merge_fn):
        out = merge_fn([c])
        copy_template_flags(out, c)
        return _carry_force_dense(out, c)
    return c


def materialize_span_to_dense(
    item: Any, *, eval_copy: bool = True
) -> tuple[Any, list[mx.array]]:
    """Materialize a LayerPageSpan, KVarNPageSpan, CacheList, or tuple of
    spans into a detached dense cache object plus any arrays requiring
    async_eval."""
    if isinstance(item, kc.CacheList):
        subs = []
        evals: list[mx.array] = []
        for s in item.caches:
            ds, ev = materialize_span_to_dense(s, eval_copy=eval_copy)
            subs.append(ds)
            evals.extend(ev)
        return copy_template_flags(kc.CacheList(*subs), item), evals
    if isinstance(item, tuple):
        subs = []
        evals = []
        for s in item:
            ds, ev = materialize_span_to_dense(s, eval_copy=eval_copy)
            subs.append(ds)
            evals.extend(ev)
        return tuple(subs), evals

    if getattr(item, "is_kvarn_span", False):
        dk = item.to_dense_kvarn(eval_arrays=eval_copy)
        LayerCacheMeta.from_cache(item).apply_to(dk)
        ev = [a for a in getattr(dk, "state", ()) if isinstance(a, mx.array)]
        return dk, ev

    if not (hasattr(item, "span") and hasattr(item, "layer_idx")):
        return item, []

    spec = family_spec_for_span(item)
    fam = spec.family if spec is not None else "kv"
    meta = LayerCacheMeta.from_cache(item)
    evals = []

    if fam == "qsa":
        from gmlx.models.qwen4_exp.model import QSAKVCache

        ratio = max(1, int(getattr(item, "ratio", 4) or 4))
        has_pos = bool(getattr(item, "has_pos", False))
        s_idx = (0, 1, 2, 4) if has_pos else (0, 1, 2)
        arrs, off = item.materialize_streams(stream_indices=s_idx)
        qc = QSAKVCache(ratio)
        if off > 0 and len(arrs) >= 3:
            k_q, v_q = arrs[0], arrs[1]
            ik_q = arrs[2].reshape(1, int(off), -1)
            if has_pos and len(arrs) >= 4:
                pos_q = arrs[3][0, :, : int(off), 0][:, None, :]
                evals.extend((k_q, v_q, ik_q, pos_q))
                qc.state = (k_q, v_q, ik_q, pos_q)
            else:
                evals.extend((k_q, v_q, ik_q))
                qc.state = (k_q, v_q, ik_q)
        meta.apply_to(qc)
        return qc, evals

    if fam == "msa":
        from gmlx.models.minimax_m3 import MSAKVCache

        arrs, off = item.materialize_streams(stream_indices=(0, 1, 2))
        mc = MSAKVCache()
        if off > 0 and len(arrs) >= 3:
            evals.extend((arrs[0], arrs[1], arrs[2]))
            mc.state = (arrs[0], arrs[1], arrs[2])
        meta.apply_to(mc)
        return mc, evals

    if fam == "nemochonk":
        from gmlx.models.nemochonk.cache import NemochonkAttnCache

        arrs, off = item.materialize_streams(stream_indices=(0, 1, 2))
        nc = NemochonkAttnCache()
        if off > 0 and len(arrs) >= 3:
            ik_n = arrs[2].reshape(1, int(off), -1)
            evals.extend((arrs[0], arrs[1], ik_n))
            nc.state = (arrs[0], arrs[1], ik_n)
        meta.apply_to(nc)
        return nc, evals

    k, v, off = item.materialize()
    if fam == "quant" or isinstance(k, tuple):
        bits = int(getattr(item, "bits", 8) or 8)
        gs = int(getattr(item, "group_size", 64) or 64)
        qc_u = kc.QuantizedKVCache(group_size=gs, bits=bits)
        if off > 0 and k is not None and v is not None:
            qc_u.keys = k
            qc_u.values = v
            qc_u.offset = off
            if isinstance(k, tuple):
                evals.extend(a for a in (*k, *v) if isinstance(a, mx.array))
        meta.apply_to(qc_u)
        return qc_u, evals

    if fam == "window":
        from gmlx.cache.paged_kv import PagedWindowKVCache

        ms = int(getattr(item, "max_size", 0) or item.span.window_size or 0)
        rc = PagedWindowKVCache._build_dense_window_cache(
            ms, k, v, off, eval_arrays=eval_copy
        )
        if rc.keys is None and off > 0:
            rc.offset = int(off)
        if rc.keys is not None:
            evals.append(rc.keys)
            if rc.values is not None and int(rc.values.shape[-1]) > 0:
                evals.append(rc.values)
        meta.apply_to(rc)
        return rc, evals

    if fam == "hy_v4":
        from gmlx.models.hy_v4.model import HyV4KVCache

        dc: Any = HyV4KVCache()
    elif fam == "hy_v4_flash":
        from gmlx.models.hy_v4_flash.model import HyV4FlashKVCache

        dc = HyV4FlashKVCache()
    else:
        dc = kc.KVCache()
    if off > 0 and k is not None and v is not None:
        dc.keys = k
        dc.values = v
        dc.offset = off
        evals.append(k)
        if int(v.shape[-1]) > 0:
            evals.append(v)
    meta.apply_to(dc)
    return dc, evals


def restore_exact_span_item(
    item: Any,
    lease_for_span: Callable[[Any, Any, int], Any],
    *,
    target_len: int | None = None,
    clone_fn: Callable[[Any], Any],
) -> Any:
    """Restore one stored exact-tier item (LayerPageSpan, KVarNPageSpan,
    CacheList, or dense cache) into a warm single-row cache."""
    if isinstance(item, (kc.CacheList, tuple)):
        children = item.caches if isinstance(item, kc.CacheList) else item
        sub: list[Any] = []
        for s in children:
            got = restore_exact_span_item(
                s, lease_for_span, target_len=target_len, clone_fn=clone_fn
            )
            if got is None:
                if sub:
                    kc.release_prompt_cache(sub)
                return None
            sub.append(got)
        if isinstance(item, kc.CacheList):
            return copy_template_flags(kc.CacheList(*sub), item)
        return tuple(sub)

    if getattr(item, "is_kvarn_span", False):
        kp = item.span.pool if item.span is not None else item.pool
        if kp is None:
            return item.to_dense_kvarn()
        from gmlx.cache.paged_kvarn import PagedKVarNKVCache

        lease = lease_for_span(kp, item.span, 0)
        meta = item.meta_state
        k_bits = int(meta[4])
        v_bits = int(meta[5])
        sink_cap = int(meta[6])
        tail_cap = int(meta[7])
        pc_k = PagedKVarNKVCache.create(
            kp,
            lease,
            item.layer_idx,
            k_bits=k_bits,
            v_bits=v_bits,
            tail_tokens=tail_cap,
            sink_tokens=sink_cap,
            template=item,
        )
        pc_k.restore_kvarn_span(item)
        return pc_k

    if hasattr(item, "span") and hasattr(item, "layer_idx"):
        spec = family_spec_for_span(item)
        fam = spec.family if spec is not None else "kv"
        sp = item.span
        p_pool = sp.pool
        lease = lease_for_span(p_pool, sp, int(getattr(sp, "window_size", 0) or 0))
        match_n = int(sp.length) if target_len is None else int(target_len)
        if fam == "qsa":
            from gmlx.cache.paged_qsa import PagedQSAKVCache

            pc: Any = PagedQSAKVCache.create(
                p_pool,
                lease,
                item.layer_idx,
                ratio=max(1, int(getattr(item, "ratio", 4) or 4)),
                template=item,
            )
            pc.set_pending_span(
                sp,
                match_n,
                has_pos=bool(getattr(item, "has_pos", False)),
                n_blocks=int(getattr(item, "n_blocks", 0) or 0),
            )
            return pc
        if fam == "hy_v4":
            from gmlx.cache.paged_latent import PagedHyV4KVCache

            pc = PagedHyV4KVCache.create(
                p_pool, lease, item.layer_idx, template=item
            )
            pc.set_pending_span(sp, match_n)
            return pc
        if fam == "hy_v4_flash":
            from gmlx.cache.paged_latent import PagedHyV4FlashKVCache

            pc = PagedHyV4FlashKVCache.create(
                p_pool, lease, item.layer_idx, template=item
            )
            pc.set_pending_span(sp, match_n)
            return pc
        if fam == "msa":
            from gmlx.cache.paged_latent import PagedMSAKVCache

            pc = PagedMSAKVCache.create(
                p_pool, lease, item.layer_idx, template=item
            )
            pc.set_pending_span(sp, match_n)
            return pc
        if fam == "nemochonk":
            from gmlx.cache.paged_latent import PagedNemochonkAttnCache

            pc = PagedNemochonkAttnCache.create(
                p_pool, lease, item.layer_idx, template=item
            )
            pc.set_pending_span(sp, match_n)
            return pc
        if fam == "window":
            from gmlx.cache.paged_kv import PagedWindowKVCache

            w_c = int(getattr(item, "max_size", 0) or sp.window_size or 0)
            pc = PagedWindowKVCache.create(
                p_pool,
                lease,
                item.layer_idx,
                max_size=w_c,
                keep=0,
                template=item,
            )
            pc.set_pending_span(sp, match_n)
            return pc
        if fam == "quant":
            from gmlx.cache.paged_quant import PagedQuantizedKVCache

            pc = PagedQuantizedKVCache.create(
                p_pool,
                lease,
                item.layer_idx,
                group_size=int(item.group_size or 64),
                bits=int(item.bits or 8),
                template=item,
            )
            pc.set_pending_span(sp, match_n)
            return pc
        from gmlx.cache.paged_kv import PagedKVCache

        pc = PagedKVCache.create(p_pool, lease, item.layer_idx, template=item)
        pc.set_pending_span(sp, match_n)
        return pc

    return clone_fn(item)


def capture_exact_span_item(
    c: Any,
    span_by_pool: dict[int, Any],
    *,
    clone_fn: Callable[[Any], Any],
    on_dense_item: Callable[[Any], None] | None = None,
    retire: bool = False,
    target_len: int | None = None,
) -> Any:
    """Capture one live single-row cache layer into a LayerPageSpan,
    KVarNPageSpan, CacheList, or cloned dense cache for exact-tier storage."""
    from gmlx.cache.page_pool import KVarNPageSpan, LayerPageSpan

    if isinstance(c, (kc.CacheList, tuple)):
        children = c.caches if isinstance(c, kc.CacheList) else c
        sub: list[Any] = []
        for s in children:
            got = capture_exact_span_item(
                s,
                span_by_pool,
                clone_fn=clone_fn,
                on_dense_item=on_dense_item,
                retire=retire,
                target_len=target_len,
            )
            if got is None:
                stack = list(sub)
                while stack:
                    cur = stack.pop()
                    if isinstance(cur, kc.CacheList):
                        stack.extend(cur.caches)
                    elif isinstance(cur, (list, tuple)):
                        stack.extend(cur)
                    elif isinstance(cur, (LayerPageSpan, KVarNPageSpan)):
                        cur.release()
                return None
            sub.append(got)
        if isinstance(c, kc.CacheList):
            return copy_template_flags(kc.CacheList(*sub), c)
        return tuple(sub)

    if getattr(c, "is_paged_kvarn", False):
        sp_k = span_by_pool.get(id(c.pool))
        return c.capture_kvarn_span(
            retire=bool(retire), shared_records_span=sp_k
        )

    if getattr(c, "is_paged", False) and not getattr(c, "is_paged_batch", False):
        sp = span_by_pool.get(id(c.pool))
        if sp is not None:
            sp.add_holder_ref()
            spec = family_spec_for(c)
            meta = LayerCacheMeta.from_cache(c)
            fam = spec.family if spec is not None else "kv"
            if fam == "qsa":
                ratio_v = max(1, int(getattr(c, "ratio", 4) or 4))
                nb_raw = int(getattr(c, "_n_blocks", 0) or 0)
                nb_v = (
                    min(nb_raw, int(target_len) // ratio_v)
                    if target_len is not None
                    else nb_raw
                )
                return LayerPageSpan(
                    sp,
                    c.layer_idx,
                    kind="qsa",
                    ratio=ratio_v,
                    has_pos=bool(
                        getattr(c, "_has_pos", False)
                        or getattr(
                            getattr(c, "_lease", None),
                            "_pending_qsa_has_pos",
                            False,
                        )
                    ),
                    n_blocks=nb_v,
                    **meta.span_kwargs(),
                )
            if fam in ("hy_v4", "hy_v4_flash", "msa", "nemochonk"):
                return LayerPageSpan(
                    sp,
                    c.layer_idx,
                    kind=fam,
                    v_dtype=meta.v_dtype,
                    v_heads=meta.v_heads,
                    **meta.span_kwargs(),
                )
            if fam == "quant":
                return LayerPageSpan(
                    sp,
                    c.layer_idx,
                    bits=int(c.bits),
                    group_size=int(c.group_size),
                    **meta.span_kwargs(),
                )
            if fam == "window":
                return LayerPageSpan(
                    sp,
                    c.layer_idx,
                    max_size=int(c.max_size),
                    v_dtype=meta.v_dtype,
                    v_heads=meta.v_heads,
                    **meta.span_kwargs(),
                )
            return LayerPageSpan(
                sp,
                c.layer_idx,
                v_dtype=meta.v_dtype,
                v_heads=meta.v_heads,
                **meta.span_kwargs(),
            )

    cloned = clone_fn(c)
    if cloned is None:
        return None
    if on_dense_item is not None:
        on_dense_item(cloned)
    return cloned


# ---- Built-in family registrations -----------------------------------------

_KC_MOD = "gmlx.cache.kv_cache"

register_family(
    CacheFamilySpec(
        family="kv",
        pool_kind="dense",
        paged_mode="dense",
        span_kind="kv",
        apc_capability="pageable",
        block_eligible=True,
        block_eligible_dense_batch=False,
        exact_trimmable=True,
        supports_ckpt_tier=True,
        ckpt_span_slot="kv",
        kv_policy_kind="kv",
        leaf_kind="kv",
        class_keys=(
            (_KC_MOD, "KVCache"),
            (_KC_MOD, "BatchKVCache"),
            ("gmlx.cache.paged_kv", "PagedKVCache"),
            ("gmlx.cache.paged_kv", "PagedBatchKVCache"),
        ),
        copied_bytes_single=_copied_bytes_kv,
        copied_bytes_batch=_copied_bytes_batch_kv,
        snapshot_owner_names=((_KC_MOD, "_BaseCache"), (_KC_MOD, "KVCache")),
        extract_owner_name=(_KC_MOD, "BatchKVCache"),
    )
)

register_family(
    CacheFamilySpec(
        family="window",
        pool_kind="window",
        paged_mode="window",
        span_kind="window",
        apc_capability="windowed",
        block_eligible=False,
        exact_trimmable=False,
        supports_ckpt_tier=True,
        ckpt_span_slot="rot",
        kv_policy_kind="window",
        leaf_kind="window",
        class_keys=(
            (_KC_MOD, "RotatingKVCache"),
            (_KC_MOD, "BatchRotatingKVCache"),
            ("gmlx.cache.paged_kv", "PagedWindowKVCache"),
            ("gmlx.cache.paged_kv", "PagedBatchWindowKVCache"),
        ),
        copied_bytes_single=_copied_bytes_rot,
        copied_bytes_batch=_copied_bytes_batch_rot,
        snapshot_owner_names=(
            (_KC_MOD, "BufferedRotatingKVCache"),
            (_KC_MOD, "RotatingKVCache"),
        ),
        extract_owner_name=(_KC_MOD, "BatchRotatingKVCache"),
    )
)

register_family(
    CacheFamilySpec(
        family="buffered_window",
        pool_kind=None,
        paged_mode=None,
        apc_capability="windowed",
        block_eligible=False,
        exact_trimmable=False,
        supports_ckpt_tier=True,
        ckpt_span_slot="rot",
        kv_policy_kind="window",
        class_keys=((_KC_MOD, "BufferedRotatingKVCache"),),
        copied_bytes_single=_copied_bytes_buffered_rot,
        snapshot_owner_names=(
            (_KC_MOD, "BufferedRotatingKVCache"),
            (_KC_MOD, "RotatingKVCache"),
        ),
    )
)

register_family(
    CacheFamilySpec(
        family="quant",
        pool_kind="dense",
        paged_mode="kv8",
        span_kind="quant",
        apc_capability="pageable",
        block_eligible=True,
        exact_trimmable=True,
        supports_ckpt_tier=False,
        kv_policy_kind="kv",
        class_keys=(
            (_KC_MOD, "QuantizedKVCache"),
            (_KC_MOD, "BatchQuantizedKVCache"),
            ("gmlx.cache.paged_quant", "PagedQuantizedKVCache"),
            ("gmlx.cache.paged_quant", "PagedBatchQuantizedKVCache"),
        ),
        copied_bytes_single=_copied_bytes_quant,
        copied_bytes_batch=_copied_bytes_batch_quant,
        snapshot_owner_names=((_KC_MOD, "QuantizedKVCache"),),
        extract_owner_name=(_KC_MOD, "BatchQuantizedKVCache"),
    )
)

register_family(
    CacheFamilySpec(
        family="kvarn",
        pool_kind="kvarn",
        paged_mode="kvarn",
        span_kind="kvarn",
        apc_capability="checkpoint",
        block_eligible=False,
        exact_trimmable=False,
        supports_ckpt_tier=True,
        ckpt_span_slot="kvarn",
        kv_policy_kind="kvarn",
        class_keys=(
            ("gmlx.cache.kvarn_cache", "KVarNKVCache"),
            ("gmlx.cache.kvarn_cache", "BatchKVarNKVCache"),
            ("gmlx.cache.paged_kvarn", "PagedKVarNKVCache"),
            ("gmlx.cache.paged_kvarn", "PagedBatchKVarNKVCache"),
        ),
    )
)

register_family(
    CacheFamilySpec(
        family="kvarn_rot",
        pool_kind=None,
        apc_capability="windowed",
        block_eligible=False,
        exact_trimmable=False,
        supports_ckpt_tier=False,
        kv_policy_kind="window",
        class_keys=(("gmlx.cache.kvarn_cache", "KVarNRotatingKVCache"),),
    )
)

register_family(
    CacheFamilySpec(
        family="qsa",
        pool_kind="qsa",
        paged_mode="qsa",
        span_kind="qsa",
        apc_capability="checkpoint",
        block_eligible=False,
        exact_trimmable=False,
        supports_ckpt_tier=True,
        ckpt_span_slot="kv",
        kv_policy_kind="optout",
        leaf_kind="qsa",
        class_keys=(
            ("gmlx.models.", "QSAKVCache"),
            ("gmlx.models.", "BatchQSAKVCache"),
            ("gmlx.cache.paged_qsa", "PagedQSAKVCache"),
            ("gmlx.cache.paged_qsa", "PagedBatchQSAKVCache"),
        ),
    )
)

register_family(
    CacheFamilySpec(
        family="hy_v4",
        pool_kind="dense",
        paged_mode="latent",
        span_kind="hy_v4",
        is_latent=True,
        apc_capability="checkpoint",
        block_eligible=False,
        exact_trimmable=True,
        supports_ckpt_tier=False,
        kv_policy_kind="optout",
        leaf_kind="hy_v4",
        class_keys=(
            ("gmlx.models.", "HyV4KVCache"),
            ("gmlx._vendor.", "HyV4KVCache"),
            ("gmlx.models.", "BatchHyV4KVCache"),
            ("gmlx.cache.paged_latent", "PagedHyV4KVCache"),
        ),
        copied_bytes_single=_copied_bytes_kv,
        snapshot_owner_names=((_KC_MOD, "_BaseCache"), (_KC_MOD, "KVCache")),
    )
)

register_family(
    CacheFamilySpec(
        family="hy_v4_flash",
        pool_kind="dense",
        paged_mode="latent",
        span_kind="hy_v4_flash",
        is_latent=True,
        apc_capability="checkpoint",
        block_eligible=False,
        exact_trimmable=True,
        supports_ckpt_tier=False,
        kv_policy_kind="optout",
        leaf_kind="hy_v4_flash",
        class_keys=(
            ("gmlx.models.", "HyV4FlashKVCache"),
            ("gmlx.cache.paged_latent", "PagedHyV4FlashKVCache"),
        ),
        copied_bytes_single=_copied_bytes_kv,
        snapshot_owner_names=((_KC_MOD, "_BaseCache"), (_KC_MOD, "KVCache")),
    )
)

register_family(
    CacheFamilySpec(
        family="msa",
        pool_kind="dense",
        paged_mode="latent",
        span_kind="msa",
        is_latent=True,
        apc_capability="checkpoint",
        block_eligible=False,
        exact_trimmable=True,
        supports_ckpt_tier=False,
        kv_policy_kind="optout",
        leaf_kind="msa",
        class_keys=(
            ("gmlx.models.", "MSAKVCache"),
            ("gmlx.models.", "BatchMSAKVCache"),
            ("gmlx.cache.paged_latent", "PagedMSAKVCache"),
        ),
        copied_bytes_single=_copied_bytes_kv,
        snapshot_owner_names=((_KC_MOD, "_BaseCache"), (_KC_MOD, "KVCache")),
    )
)

register_family(
    CacheFamilySpec(
        family="nemochonk",
        pool_kind="dense",
        paged_mode="latent",
        span_kind="nemochonk",
        is_latent=True,
        apc_capability="checkpoint",
        block_eligible=False,
        exact_trimmable=True,
        supports_ckpt_tier=False,
        kv_policy_kind="optout",
        leaf_kind="nemochonk",
        class_keys=(
            ("gmlx.models.", "NemochonkAttnCache"),
            ("gmlx.models.", "BatchNemochonkAttnCache"),
            ("gmlx.cache.paged_latent", "PagedNemochonkAttnCache"),
            ("gmlx.cache.paged_latent", "PagedBatchNemochonkAttnCache"),
        ),
    )
)

register_family(
    CacheFamilySpec(
        family="ds4_pooling",
        pool_kind=None,
        apc_capability="checkpoint",
        block_eligible=False,
        exact_trimmable=False,
        exact_offset_must_match=False,
        supports_ckpt_tier=False,
        kv_policy_kind="pool",
        class_keys=(
            ("gmlx.models.", "DS4PoolingCache"),
            ("gmlx.models.", "DS4BatchPoolingCache"),
        ),
    )
)

register_family(
    CacheFamilySpec(
        family="pooling",
        pool_kind=None,
        apc_capability="checkpoint",
        block_eligible=False,
        exact_trimmable=False,
        exact_offset_must_match=False,
        supports_ckpt_tier=False,
        kv_policy_kind="pool",
        class_keys=(
            (_KC_MOD, "PoolingCache"),
            (_KC_MOD, "BatchPoolingCache"),
        ),
        copied_bytes_single=_copied_bytes_pooling,
        snapshot_owner_names=((_KC_MOD, "PoolingCache"),),
    )
)

register_family(
    CacheFamilySpec(
        family="arrays",
        pool_kind=None,
        is_recurrent=True,
        apc_capability="checkpoint",
        block_eligible=False,
        exact_trimmable=False,
        supports_ckpt_tier=True,
        kv_policy_kind="state",
        class_keys=(
            (_KC_MOD, "ArraysCache"),
            ("gmlx.models.", "Qwen35ArraysCache"),
        ),
        copied_bytes_single=_copied_bytes_arrays,
        snapshot_owner_names=((_KC_MOD, "ArraysCache"),),
    )
)

register_family(
    CacheFamilySpec(
        family="switch_router",
        pool_kind=None,
        apc_capability="checkpoint",
        block_eligible=False,
        exact_trimmable=False,
        supports_ckpt_tier=False,
        kv_policy_kind="optout",
        class_keys=(
            ("gmlx.models.", "SwitchRouterCache"),
            ("gmlx.models.", "SwitchRouterBatchCache"),
        ),
        copied_bytes_single=_copied_bytes_kv,
        copied_bytes_batch=_copied_bytes_batch_kv,
        snapshot_owner_names=((_KC_MOD, "_BaseCache"), (_KC_MOD, "KVCache")),
        extract_owner_name=(
            "gmlx.models.granite_switch.model",
            "SwitchRouterBatchCache",
        ),
    )
)

register_family(
    CacheFamilySpec(
        family="chunked",
        pool_kind=None,
        apc_capability="windowed",
        block_eligible=False,
        exact_trimmable=False,
        supports_ckpt_tier=False,
        kv_policy_kind="window",
        class_keys=((_KC_MOD, "ChunkedKVCache"),),
        copied_bytes_single=_copied_bytes_chunked,
        snapshot_owner_names=((_KC_MOD, "ChunkedKVCache"),),
    )
)

register_family(
    CacheFamilySpec(
        family="simple",
        pool_kind=None,
        apc_capability="pageable",
        block_eligible=False,
        exact_trimmable=False,
        supports_ckpt_tier=False,
        class_keys=((_KC_MOD, "SimpleKVCache"),),
    )
)

register_family(
    CacheFamilySpec(
        family="static",
        pool_kind=None,
        apc_capability="checkpoint",
        block_eligible=False,
        exact_trimmable=False,
        supports_ckpt_tier=False,
        class_keys=((_KC_MOD, "StaticPrefixKVCache"),),
    )
)

register_family(
    CacheFamilySpec(
        family="concatenate",
        pool_kind=None,
        apc_capability="checkpoint",
        block_eligible=False,
        exact_trimmable=False,
        supports_ckpt_tier=False,
        class_keys=((_KC_MOD, "ConcatenateKVCache"),),
    )
)

register_family(
    CacheFamilySpec(
        family="cache_list",
        pool_kind=None,
        is_container=True,
        apc_capability="composite",
        block_eligible=False,
        exact_trimmable=False,
        supports_ckpt_tier=False,
        class_keys=((_KC_MOD, "CacheList"),),
    )
)

register_family(
    CacheFamilySpec(
        family="row_batch",
        pool_kind=None,
        apc_capability="checkpoint",
        block_eligible=False,
        exact_trimmable=False,
        supports_ckpt_tier=False,
        class_keys=(("gmlx.cache.row_batch", "RowBatchCache"),),
    )
)

register_family(
    CacheFamilySpec(
        family="remote",
        pool_kind=None,
        apc_capability="checkpoint",
        block_eligible=False,
        exact_trimmable=False,
        supports_ckpt_tier=False,
        kv_policy_kind="optout",
        class_keys=(("gmlx.cluster.cache", "RemoteSegmentCache"),),
    )
)

register_family(
    CacheFamilySpec(
        family="turbo_quant",
        pool_kind=None,
        apc_capability="pageable",
        block_eligible=True,
        exact_trimmable=True,
        supports_ckpt_tier=False,
        class_keys=(
            ("gmlx._vendor.", "TurboQuantKVCache"),
            ("gmlx._vendor.", "BatchTurboQuantKVCache"),
        ),
    )
)

register_family(
    CacheFamilySpec(
        family="hybrid_quant",
        pool_kind=None,
        apc_capability="checkpoint",
        block_eligible=False,
        exact_trimmable=False,
        supports_ckpt_tier=False,
        class_keys=(("gmlx._vendor.", "HybridQuantKVCache"),),
    )
)

register_family(
    CacheFamilySpec(
        family="ring_sliding",
        pool_kind=None,
        apc_capability="windowed",
        block_eligible=False,
        exact_trimmable=False,
        supports_ckpt_tier=False,
        class_keys=(("gmlx._vendor.", "RingSlidingKVCache"),),
        copied_bytes_single=_copied_bytes_ring_sliding,
        snapshot_owner_names=((_KC_MOD, "_BaseCache"), (_KC_MOD, "KVCache")),
    )
)

register_family(
    CacheFamilySpec(
        family="minimax_m3_vendor",
        pool_kind=None,
        apc_capability="checkpoint",
        block_eligible=False,
        exact_trimmable=False,
        supports_ckpt_tier=False,
        class_keys=(
            ("gmlx._vendor.", "MiniMaxM3KVCache"),
            ("gmlx._vendor.", "MiniMaxM3BatchKVCache"),
        ),
    )
)


__all__ = [
    "CacheFamilySpec",
    "all_family_specs",
    "apc_capability_for",
    "cache_leaf_kind",
    "capture_exact_span_item",
    "ckpt_layout_tag",
    "copied_bytes_for_cache",
    "demote_paged_to_dense",
    "exact_entry_is_paged",
    "exact_item_non_paged_bytes",
    "exact_offset_must_match",
    "family_spec_for",
    "family_spec_for_name",
    "family_spec_for_span",
    "family_spec_for_span_kind",
    "is_block_harvest_eligible",
    "is_block_tier_eligible",
    "is_exact_trimmable_span",
    "materialize_span_to_dense",
    "non_paged_bytes_for_cache",
    "paged_extend_compatible",
    "paged_family_specs",
    "promote_single_to_batch",
    "register_family",
    "restore_exact_span_item",
]
