# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Shared base mixins, policy metadata, and write-fence helpers for paged KV caches.

Every paged cache class is strictly single-mode: a ``Paged*`` or ``PagedBatch*``
instance always stores its tokens in a ``PagePool`` and never mutates in place
into a dense proxy. Static capability or shape mismatches construct real dense
caches up front, and post-eviction pool exhaustion propagates
``PagePoolOutOfMemoryError`` cleanly to the serving containment path.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypedDict

import mlx.core as mx

from gmlx.cache.kv_cache import _POLICY_FLAG_ATTRS as TEMPLATE_POLICY_FLAGS
from gmlx.cache.page_pool import (
    LayerPageSpan,
    PagePool,
    PagePoolContextLimitError,
    PagePoolOutOfMemoryError,
    PageSpan,
    RowLease,
)


def effective_row_offset(row_c: Any, layer_idx: int) -> int:
    """Resolve a row's effective token offset, including unattached pending hits."""
    off_r = int(row_c.offset)
    ls = getattr(row_c, "lease", None)
    if (
        off_r == 0
        and isinstance(ls, RowLease)
        and not ls.admitted
        and int(ls.pending_len) > 0
        and layer_idx not in ls._pending_attached_layers
        and layer_idx not in ls._touched_layers
    ):
        return int(ls.pending_len)
    return off_r


class _SpanPolicyKwargs(TypedDict):
    kv_quant_unsupported: bool
    kv_policy_exempt: bool
    kvarn_refused: bool
    preserve_auxiliary_kv_state: bool
    dense_lift: bool


@dataclass(frozen=True, slots=True)
class LayerCacheMeta:
    """Per-layer policy and shape metadata carried across cache transitions."""

    kv_quant_unsupported: bool = False
    kv_policy_exempt: bool = False
    kvarn_refused: bool = False
    preserve_auxiliary_kv_state: bool = False
    dense_lift: bool = False
    v_dtype: Any = None
    v_heads: int | None = None

    @classmethod
    def from_cache(cls, obj: Any) -> LayerCacheMeta:
        """Extract layer policy metadata from a cache, class, span, or meta."""
        if obj is None:
            return cls()
        if isinstance(obj, cls):
            return obj
        v_dt = getattr(obj, "_v_dtype", None)
        if v_dt is None:
            v_dt = getattr(obj, "v_dtype", None)
        v_h = getattr(obj, "_v_heads", None)
        if v_h is None:
            v_h = getattr(obj, "v_heads", None)
        v_h_i = int(v_h) if v_h is not None else None
        return cls(
            kv_quant_unsupported=bool(getattr(obj, "kv_quant_unsupported", False)),
            kv_policy_exempt=bool(getattr(obj, "kv_policy_exempt", False)),
            kvarn_refused=bool(
                getattr(obj, "_kvarn_refused", False)
                or getattr(obj, "kvarn_refused", False)
            ),
            preserve_auxiliary_kv_state=bool(
                getattr(obj, "preserve_auxiliary_kv_state", False)
            ),
            dense_lift=bool(getattr(obj, "dense_lift", False)),
            v_dtype=v_dt,
            v_heads=v_h_i,
        )

    @classmethod
    def merge(cls, *sources: Any) -> LayerCacheMeta:
        """Combine metadata across multiple sources by ORing booleans and
        keeping the first non-None latent value-stream hint."""
        q_unsup = False
        p_exempt = False
        k_ref = False
        aux = False
        d_lift = False
        v_dt: Any = None
        v_h: int | None = None
        for src in sources:
            if src is None:
                continue
            m = src if isinstance(src, cls) else cls.from_cache(src)
            q_unsup = q_unsup or m.kv_quant_unsupported
            p_exempt = p_exempt or m.kv_policy_exempt
            k_ref = k_ref or m.kvarn_refused
            aux = aux or m.preserve_auxiliary_kv_state
            d_lift = d_lift or m.dense_lift
            if v_dt is None and m.v_dtype is not None:
                v_dt = m.v_dtype
            if v_h is None and m.v_heads is not None:
                v_h = m.v_heads
        return cls(
            kv_quant_unsupported=q_unsup,
            kv_policy_exempt=p_exempt,
            kvarn_refused=k_ref,
            preserve_auxiliary_kv_state=aux,
            dense_lift=d_lift,
            v_dtype=v_dt,
            v_heads=v_h,
        )

    def apply_to(self, dst: Any) -> Any:
        """Stamp truthy policy flags and non-None latent hints onto ``dst``.

        Leaves default-False attributes untouched so stock dense caches never
        gain extra entries in ``vars(dst)``.
        """
        if dst is None:
            return dst
        dst_cls = type(dst)
        if self.kv_quant_unsupported and not getattr(
            dst_cls, "kv_quant_unsupported", False
        ):
            object.__setattr__(dst, "kv_quant_unsupported", True)
        if self.kv_policy_exempt and not getattr(dst_cls, "kv_policy_exempt", False):
            object.__setattr__(dst, "kv_policy_exempt", True)
        if self.kvarn_refused and not getattr(dst_cls, "_kvarn_refused", False):
            object.__setattr__(dst, "_kvarn_refused", True)
        from gmlx.cache.kv_cache import _is_plain_kv_or_quant_target

        if not _is_plain_kv_or_quant_target(dst):
            if self.preserve_auxiliary_kv_state and not getattr(
                dst_cls, "preserve_auxiliary_kv_state", False
            ):
                object.__setattr__(dst, "preserve_auxiliary_kv_state", True)
            if self.dense_lift and not getattr(dst_cls, "dense_lift", False):
                object.__setattr__(dst, "dense_lift", True)
        if self.v_dtype is not None and hasattr(dst, "_v_dtype"):
            object.__setattr__(dst, "_v_dtype", self.v_dtype)
        if self.v_heads is not None and hasattr(dst, "_v_heads"):
            object.__setattr__(dst, "_v_heads", int(self.v_heads))
        return dst

    def span_kwargs(self) -> _SpanPolicyKwargs:
        """Policy flag keyword arguments shared by LayerPageSpan and KVarNPageSpan."""
        return {
            "kv_quant_unsupported": self.kv_quant_unsupported,
            "kv_policy_exempt": self.kv_policy_exempt,
            "kvarn_refused": self.kvarn_refused,
            "preserve_auxiliary_kv_state": self.preserve_auxiliary_kv_state,
            "dense_lift": self.dense_lift,
        }


def _attached_dep_targets(node: Any) -> list[mx.array]:
    if node is None:
        return []
    if getattr(node, "is_paged", False):
        return list(node.pool_eval_arrays())
    subs = getattr(node, "caches", None)
    if isinstance(subs, (list, tuple)):
        out: list[mx.array] = []
        for s in subs:
            out.extend(_attached_dep_targets(s))
        return out
    if getattr(node, "holds_row_caches", False):
        out = []
        for r in getattr(node, "rows", ()) or ():
            out.extend(_attached_dep_targets(r))
        return out
    if hasattr(node, "stage_k"):
        out = []
        for attr in (
            "stage_k",
            "stage_v",
            "horizon_k",
            "horizon_v",
            "tail_k",
            "tail_v",
            "codes_k",
            "axes_k",
            "codes_v",
            "axes_v",
        ):
            a = getattr(node, attr, None)
            if isinstance(a, mx.array):
                out.append(a)
        return out
    if hasattr(node, "_kb") and hasattr(node, "_kt"):
        out = []
        if getattr(node, "_tl", 0) > 0:
            for attr in ("_kt", "_vt", "_it"):
                a = getattr(node, attr, None)
                if isinstance(a, mx.array):
                    out.append(a)
        else:
            for attr in ("_kb", "_vb", "_ib"):
                a = getattr(node, attr, None)
                if isinstance(a, mx.array):
                    out.append(a)
        p_arr = getattr(node, "pos", None)
        if isinstance(p_arr, mx.array):
            out.append(p_arr)
        return out
    out = []
    for attr in ("keys", "values", "ik"):
        cur = getattr(node, attr, None)
        if isinstance(cur, tuple):
            out.extend(a for a in cur if isinstance(a, mx.array))
        elif isinstance(cur, mx.array):
            out.append(cur)
    return out


def _attach_all_streams_deps(cache: Any, dep_list: list[mx.array]) -> bool:
    """Attach ``dep_list`` across every materialized stream of a detached dense
    cache (or delegate to ``note_extra_deps`` on paged caches). Returns True if
    at least one array carried the fence."""
    if cache is None or not dep_list:
        return False
    note = getattr(cache, "note_extra_deps", None)
    if callable(note):
        note(dep_list)
        return True
    subs = getattr(cache, "caches", None)
    if isinstance(subs, (list, tuple)):
        attached = False
        for s in subs:
            if _attach_all_streams_deps(s, dep_list):
                attached = True
        return attached
    if getattr(cache, "holds_row_caches", False):
        attached = False
        for r in getattr(cache, "rows", ()) or ():
            if _attach_all_streams_deps(r, dep_list):
                attached = True
        return attached
    if hasattr(cache, "stage_k"):
        attached = False
        for attr in (
            "stage_k",
            "stage_v",
            "horizon_k",
            "horizon_v",
            "tail_k",
            "tail_v",
            "codes_k",
            "axes_k",
            "codes_v",
            "axes_v",
        ):
            a = getattr(cache, attr, None)
            if isinstance(a, mx.array):
                setattr(cache, attr, mx.depends(a, dep_list))
                attached = True
        return attached
    if hasattr(cache, "_kb") and hasattr(cache, "_kt"):
        attached = False
        if getattr(cache, "_tl", 0) > 0 and isinstance(cache._kt, mx.array):
            if hasattr(cache, "_w_mark"):
                cache._w_mark = None
            new_kt = mx.depends(cache._kt, dep_list)
            new_vt = (
                mx.depends(cache._vt, dep_list)
                if isinstance(getattr(cache, "_vt", None), mx.array)
                else getattr(cache, "_vt", None)
            )
            new_it = (
                mx.depends(cache._it, dep_list)
                if isinstance(getattr(cache, "_it", None), mx.array)
                else getattr(cache, "_it", None)
            )
            own_t = getattr(cache, "_tail_own", None)
            if own_t is not None and own_t[1] is cache._kt:
                cache._tail_own = (own_t[0], new_kt, new_vt, new_it)
            cache._kt = new_kt
            if new_vt is not None:
                cache._vt = new_vt
            if new_it is not None:
                cache._it = new_it
            attached = True
        elif isinstance(cache._kb, mx.array):
            if hasattr(cache, "_w_mark"):
                cache._w_mark = None
            cache._kb = mx.depends(cache._kb, dep_list)
            if isinstance(getattr(cache, "_vb", None), mx.array):
                cache._vb = mx.depends(cache._vb, dep_list)
            if isinstance(getattr(cache, "_ib", None), mx.array):
                cache._ib = mx.depends(cache._ib, dep_list)
            attached = True
        p_arr = getattr(cache, "pos", None)
        if isinstance(p_arr, mx.array):
            cache.pos = mx.depends(p_arr, dep_list)
            attached = True
        return attached
    k_cur = getattr(cache, "keys", None)
    v_cur = getattr(cache, "values", None)
    attached = False
    if isinstance(k_cur, tuple):
        if any(isinstance(a, mx.array) for a in k_cur):
            cache.keys = tuple(
                mx.depends(a, dep_list) if isinstance(a, mx.array) else a
                for a in k_cur
            )
            attached = True
        if isinstance(v_cur, tuple) and any(isinstance(a, mx.array) for a in v_cur):
            cache.values = tuple(
                mx.depends(a, dep_list) if isinstance(a, mx.array) else a
                for a in v_cur
            )
            attached = True
        return attached
    if isinstance(k_cur, mx.array):
        own = getattr(cache, "_kv_own", None)
        held = own is not None and own[1] is k_cur
        new_k = mx.depends(k_cur, dep_list)
        cache.keys = new_k
        new_v = v_cur
        if isinstance(v_cur, mx.array):
            new_v = mx.depends(v_cur, dep_list)
            cache.values = new_v
        if held:
            cache._kv_own = (own[0], new_k, new_v if new_v is not None else own[2])
        attached = True
    ik_cur = getattr(cache, "ik", None)
    if isinstance(ik_cur, mx.array):
        cache.ik = mx.depends(ik_cur, dep_list)
        attached = True
    return attached


def attach_or_eval_deps(
    cache: Any, deps: Sequence[Any], *, eval_now: bool = True
) -> None:
    """Attach pending write-ordering deps onto ``cache`` (and submit via
    mx.async_eval when ``eval_now`` is True), or submit ``deps`` directly when
    ``cache`` has no allocated arrays to carry them."""
    dep_list = [a for a in deps if isinstance(a, mx.array)]
    if not dep_list:
        return
    if _attach_all_streams_deps(cache, dep_list):
        if eval_now:
            targets = _attached_dep_targets(cache)
            if targets:
                mx.async_eval(*targets)
            else:
                mx.async_eval(*dep_list)
    else:
        mx.async_eval(*dep_list)


def copy_template_flags(dst: Any, src: Any) -> Any:
    """Copy per-layer policy flags from ``src`` onto ``dst``."""
    if src is None or dst is None:
        return dst
    meta = LayerCacheMeta.from_cache(src)
    if hasattr(dst, "_layer_meta"):
        cur = object.__getattribute__(dst, "_layer_meta")
        if isinstance(cur, LayerCacheMeta):
            meta = LayerCacheMeta.merge(cur, meta)
            object.__setattr__(dst, "_layer_meta", meta)
    return meta.apply_to(dst)


def merge_template_flags(dst: Any, *srcs: Any) -> Any:
    """Merge per-layer policy flags from ``srcs`` onto ``dst``."""
    if dst is None or not srcs:
        return dst
    meta = LayerCacheMeta.merge(*srcs)
    if hasattr(dst, "_layer_meta"):
        cur = object.__getattribute__(dst, "_layer_meta")
        if isinstance(cur, LayerCacheMeta):
            meta = LayerCacheMeta.merge(cur, meta)
            object.__setattr__(dst, "_layer_meta", meta)
    return meta.apply_to(dst)


def walk_paged_leases(caches: Any) -> list[RowLease]:
    """Collect unique live RowLeases referenced anywhere inside ``caches``."""
    leases: list[RowLease] = []
    seen_lease: set[int] = set()
    seen_obj: set[int] = set()
    stack: list[Any] = [caches] if caches is not None else []
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen_obj:
            continue
        seen_obj.add(id(cur))
        if isinstance(cur, RowLease):
            if id(cur) not in seen_lease:
                seen_lease.add(id(cur))
                leases.append(cur)
            continue
        if isinstance(cur, (list, tuple)):
            stack.extend(reversed(cur))
            continue
        if getattr(cur, "is_paged", False):
            ls = getattr(cur, "_lease", None)
            if isinstance(ls, RowLease) and id(ls) not in seen_lease:
                seen_lease.add(id(ls))
                leases.append(ls)
            ls_list = getattr(cur, "leases", None)
            if isinstance(ls_list, (list, tuple)):
                for item in ls_list:
                    if isinstance(item, RowLease) and id(item) not in seen_lease:
                        seen_lease.add(id(item))
                        leases.append(item)
        for attr in ("rows", "caches"):
            sub = getattr(cur, attr, None)
            if isinstance(sub, (list, tuple)):
                stack.extend(reversed(sub))
    return leases


def iter_paged_caches(caches: Any) -> list[Any]:
    """Return every paged cache object (single-row or batched) in ``caches``."""
    out: list[Any] = []
    seen: set[int] = set()
    stack: list[Any] = [caches] if caches is not None else []
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if getattr(cur, "is_paged", False):
            out.append(cur)
            continue
        if isinstance(cur, (list, tuple)):
            stack.extend(reversed(cur))
            continue
        for attr in ("rows", "caches"):
            sub = getattr(cur, attr, None)
            if isinstance(sub, (list, tuple)):
                stack.extend(reversed(sub))
    return out


class PagedCacheBase:
    """Single-row paged KV cache mixin owning pool binding, write fences,
    policy metadata, cursor snapshots, L0/pending spans, and release."""

    is_paged: bool = True
    is_active_paged: bool = True
    is_pooled: bool = True
    _is_single_row_cache: bool = True

    def _init_paged_base(
        self,
        pool: PagePool,
        lease: RowLease,
        layer_idx: int,
        *,
        template: Any = None,
        extra_meta: LayerCacheMeta | None = None,
        register: bool = True,
    ) -> None:
        object.__setattr__(self, "_pool", pool)
        object.__setattr__(self, "_lease", lease)
        object.__setattr__(self, "layer_idx", int(layer_idx))
        object.__setattr__(self, "_offset", 0)
        object.__setattr__(self, "_run_version", -1)
        object.__setattr__(self, "_split_deps", [])
        object.__setattr__(self, "_extra_deps", [])

        meta = LayerCacheMeta.merge(
            LayerCacheMeta.from_cache(type(self)),
            LayerCacheMeta.from_cache(template),
            extra_meta,
        )
        if template is None:
            qcfg = getattr(pool, "kv_quant_config", None)
            if isinstance(qcfg, dict):
                unsup = qcfg.get("unsupported_mask")
                li_i = int(layer_idx)
                if (
                    isinstance(unsup, (list, tuple))
                    and 0 <= li_i < len(unsup)
                    and unsup[li_i]
                ):
                    meta = LayerCacheMeta.merge(
                        meta, LayerCacheMeta(kv_quant_unsupported=True)
                    )
        object.__setattr__(self, "_layer_meta", meta)
        meta.apply_to(self)
        if register:
            lease.register_layer(self)

    @property
    def pool(self) -> PagePool:
        return object.__getattribute__(self, "_pool")

    @property
    def lease(self) -> RowLease:
        return object.__getattribute__(self, "_lease")

    @property
    def layer_meta(self) -> LayerCacheMeta:
        return object.__getattribute__(self, "_layer_meta")

    @property
    def start_pos(self) -> int:
        return 0

    @property
    def local_len(self) -> int:
        return max(0, int(self.offset) - int(self.start_pos))

    @property
    def offset(self) -> int:
        return int(object.__getattribute__(self, "_offset"))

    @offset.setter
    def offset(self, value: int) -> None:
        raise TypeError(
            f"{type(self).__name__}.offset cannot be assigned directly; "
            "use trim() or restore_dense_kv()"
        )

    def empty(self) -> bool:
        return self.offset == 0

    def size(self) -> int:
        return self.offset

    def is_trimmable(self) -> bool:
        return True

    # ---- Subclass hooks ---------------------------------------------------

    def _run_view_arrays(self) -> tuple[mx.array, ...]:
        return ()

    def _clear_run_views(self) -> None:
        object.__setattr__(self, "_run_version", -1)

    def _extra_eval_arrays(self) -> list[mx.array]:
        return []

    def _invalidate_run_view(self) -> None:
        self._clear_run_views()
        object.__getattribute__(self, "_split_deps").clear()

    def _on_sibling_reset(self) -> None:
        object.__setattr__(self, "_offset", 0)
        self._invalidate_run_view()

    def _trim_floor(self) -> int:
        return 0

    def _on_trimmed(self, new_off: int) -> None:
        return None

    def _nbytes_tokens(self) -> int:
        return self.offset

    def _cursor_extra_state(self) -> dict[str, Any]:
        return {}

    def _restore_cursor_extra_state(self, snap: dict[str, Any]) -> None:
        return None

    def _cursor_fill_mark_rows(self, lease: RowLease) -> int:
        return int(lease.offset)

    # ---- Write fences & evaluation ---------------------------------------

    def _pop_extra_deps(self) -> list[mx.array]:
        extra: list[mx.array] = object.__getattribute__(self, "_extra_deps")
        if not extra:
            return []
        out = list(extra)
        extra.clear()
        return out

    def _drain_extra_deps(self, arr: mx.array) -> mx.array:
        extra = self._pop_extra_deps()
        if extra:
            arr = mx.depends(arr, extra)
        return arr

    def note_extra_deps(self, deps: Sequence[Any]) -> None:
        """Record write-ordering dependencies (from kv_append.depends_keys)."""
        dep_list = [d for d in deps if isinstance(d, mx.array)]
        if not dep_list:
            return
        lease: RowLease = object.__getattribute__(self, "_lease")
        pool: PagePool = object.__getattribute__(self, "_pool")
        if lease.admitted and lease.pages:
            pool.append_lease_extra_deps(self.layer_idx, lease, dep_list)
            sdeps = object.__getattribute__(self, "_split_deps")
            if lease.single_run:
                prior = self._run_view_arrays()
                if prior:
                    sdeps.extend(prior)
                self._clear_run_views()
            sdeps.extend(dep_list)
            return
        object.__getattribute__(self, "_extra_deps").extend(dep_list)

    def _pending_dense_deps(self) -> list[mx.array]:
        """Collect all queued write-ordering deps (_extra_deps + _split_deps)."""
        out: list[mx.array] = []
        ed = object.__getattribute__(self, "_extra_deps")
        if ed:
            out.extend(a for a in ed if isinstance(a, mx.array))
        sd = object.__getattribute__(self, "_split_deps")
        if sd:
            out.extend(a for a in sd if isinstance(a, mx.array))
        return out

    def _attach_pending_deps_to_dense(
        self, out: Any, *, eval_now: bool = True
    ) -> Any:
        """Preserve queued write-ordering deps when materializing a dense copy."""
        pending = self._pending_dense_deps()
        if pending:
            attach_or_eval_deps(out, pending, eval_now=eval_now)
        return out

    def pool_eval_arrays(self) -> list[mx.array]:
        """Arrays whose evaluation submits this layer's pending pool writes."""
        out: list[mx.array] = list(object.__getattribute__(self, "_extra_deps"))
        out.extend(self._extra_eval_arrays())
        out.extend(self._run_view_arrays())
        out.extend(object.__getattribute__(self, "_split_deps"))
        return out

    def lazy_arrays(self) -> list[mx.array]:
        return self.pool_eval_arrays()

    # ---- Lifecycle & pricing ----------------------------------------------

    def trim(self, n: int) -> int:
        """Roll back up to ``n`` tokens in O(1)."""
        cur = self.offset
        floor = self._trim_floor()
        max_drop = max(0, cur - floor)
        drop = min(max(0, int(n)), max_drop)
        if drop <= 0:
            return 0
        new_off = cur - drop
        object.__setattr__(self, "_offset", new_off)
        self._on_trimmed(new_off)
        self._pool.note_layer_trimmed(
            self._lease, new_off, caller_key=(id(self), -1)
        )
        return drop

    def commit(self, *, stream: Any = None) -> None:
        self._pool.commit_lease(self._lease, stream=stream)

    def release(self) -> None:
        """Release the underlying RowLease and drop all lazy view/dep refs."""
        object.__getattribute__(self, "_extra_deps").clear()
        self._invalidate_run_view()
        self._lease.release()

    def set_admission_hint(
        self, prompt_tokens: int, max_tokens: int = 0
    ) -> None:
        self._lease.set_admission_hint(prompt_tokens, max_tokens)

    @property
    def nbytes(self) -> int:
        toks = self._nbytes_tokens()
        if toks <= 0:
            return 0
        return int(round(toks * self._pool.layer_bytes_per_token(self.layer_idx)))

    def _window_size_for_profile(self) -> int | None:
        return None

    def memory_profile(self, token_count: int = 0) -> Any:
        from gmlx.cache.kv_cache import CacheMemory

        del token_count
        toks = self._nbytes_tokens()
        if toks <= 0:
            return CacheMemory()
        nb = int(self.nbytes)
        if nb <= 0:
            return CacheMemory()
        return CacheMemory(
            source_bytes=nb,
            bytes_per_token=nb / toks,
            step=1,
            window_size=self._window_size_for_profile(),
        )

    def admit_bytes(self) -> tuple[float, int, float]:
        toks = self._nbytes_tokens()
        if toks <= 0:
            return 0.0, 0, 0.0
        nb = int(self.nbytes)
        if nb <= 0:
            return 0.0, 0, 0.0
        return nb / toks, toks, 0.0

    # ---- Cursor snapshot / restore ----------------------------------------

    def snapshot_cursor(self) -> dict[str, Any]:
        """Lightweight cursor snapshot for droppable builds inside paged_no_grow."""
        lease: RowLease = self._lease
        pool: PagePool = self._pool
        eid = int(lease.extent_id)
        slab_dep = (
            pool.get_slab_write_dep(self.layer_idx, eid, lease._holder_key)
            if lease.single_run and eid >= 0
            else None
        )
        split_slabs = None
        lease_write_deps = None
        if lease.admitted and not lease.single_run:
            split_slabs = pool.snapshot_layer_slabs(self.layer_idx)
        if lease.admitted and not (lease.single_run and eid >= 0):
            lease_write_deps = pool.get_lease_write_deps(
                self.layer_idx, lease._holder_key
            )
        snap: dict[str, Any] = {
            "offset": int(object.__getattribute__(self, "_offset")),
            "run_version": int(object.__getattribute__(self, "_run_version")),
            "split_deps": list(object.__getattribute__(self, "_split_deps")),
            "extra_deps": list(object.__getattribute__(self, "_extra_deps")),
            "extent_id": eid,
            "slab_dep": slab_dep,
            "lease_write_deps": lease_write_deps,
            "split_slabs": split_slabs,
            "lease_offset": int(lease.offset),
            "lease_max_written": int(lease.max_written),
            "lease_trimmed": bool(lease.trimmed),
        }
        extra = self._cursor_extra_state()
        if extra:
            snap.update(extra)
        return snap

    def restore_cursor(self, snap: dict[str, Any]) -> None:
        object.__setattr__(self, "_offset", int(snap["offset"]))
        object.__setattr__(self, "_run_version", int(snap["run_version"]))
        object.__setattr__(self, "_split_deps", list(snap.get("split_deps") or ()))
        object.__setattr__(self, "_extra_deps", list(snap.get("extra_deps") or ()))
        self._restore_cursor_extra_state(snap)
        lease: RowLease = self._lease
        lease.invalidate_sibling_offset_cache()
        pool: PagePool = self._pool
        eid = int(snap.get("extent_id", -1))
        if eid >= 0:
            pool.restore_slab_write_dep(
                self.layer_idx, eid, lease._holder_key, snap.get("slab_dep")
            )
        else:
            pool.restore_lease_write_deps(
                self.layer_idx, lease._holder_key, snap.get("lease_write_deps")
            )
        split_slabs = snap.get("split_slabs")
        if split_slabs is not None:
            pool.restore_layer_slabs(
                self.layer_idx, split_slabs, frozenset((lease._holder_key,))
            )
        lease.offset = int(snap["lease_offset"])
        lease.max_written = int(snap["lease_max_written"])
        lease.trimmed = bool(snap["lease_trimmed"])
        lease._l0_capture_group = None
        if lease.admitted:
            p = pool.page_size
            loc = self._cursor_fill_mark_rows(lease)
            for i, pid in enumerate(lease.pages):
                ext, slot = pool._ext_slot(pid)
                if ext.owner_of(slot) is lease:
                    rows_here = max(0, min(p, loc - i * p))
                    ext.fill_mark[slot] = max(ext.shared_bound[slot], rows_here)

    # ---- Pending span / L0 / dense restore coordination -------------------

    def _on_sync_pending_offset(self, span: PageSpan | None) -> None:
        return None

    def sync_pending_offset(self) -> int:
        """Synchronize ``_offset`` from an unattached pending span before
        building masks, RoPE positions, or indexer offsets."""
        cur = int(object.__getattribute__(self, "_offset"))
        lease: RowLease = self._lease
        if (
            not lease.admitted
            and cur == 0
            and int(lease.pending_len) > 0
            and self.layer_idx not in lease._pending_attached_layers
            and self.layer_idx not in lease._touched_layers
        ):
            cur = int(lease.pending_len)
            self._on_sync_pending_offset(lease.pending_span)
            object.__setattr__(self, "_offset", cur)
            lease._pending_attached_layers.add(self.layer_idx)
            lease.invalidate_sibling_offset_cache()
        return cur

    def _apply_span_meta(self, span_ref: Any) -> None:
        if span_ref is None:
            return
        merged = LayerCacheMeta.merge(
            object.__getattribute__(self, "_layer_meta"),
            LayerCacheMeta.from_cache(span_ref),
        )
        object.__setattr__(self, "_layer_meta", merged)
        merged.apply_to(self)

    def _capture_l0_span_core(
        self,
        *,
        kind: str = "kv",
        max_size: int = 0,
        bits: int = 0,
        group_size: int = 0,
        ratio: int = 0,
        has_pos: bool = False,
        n_blocks: int = 0,
    ) -> LayerPageSpan | None:
        """Capture a LayerPageSpan sharing one PageSpan across sibling layers."""
        lease: RowLease = self._lease
        off = self.offset
        if (
            not lease.admitted
            and lease.pending_span is None
            and lease.pending_blocks is None
        ) or off <= 0:
            return None
        meta = LayerCacheMeta.merge(
            object.__getattribute__(self, "_layer_meta"),
            LayerCacheMeta.from_cache(self),
        )
        group = getattr(lease, "_l0_capture_group", None)
        if (
            group is not None
            and group[0] == off
            and not group[1].is_released
            and self.layer_idx not in group[2]
        ):
            span = group[1]
            span.add_holder_ref()
            group[2].add(self.layer_idx)
        else:
            span = self._pool.capture_span(
                lease, off, retire=False, holder_refs=1
            )
            if span is None:
                return None
            lease._l0_capture_group = (off, span, {self.layer_idx})
        return LayerPageSpan(
            span,
            self.layer_idx,
            max_size=max_size,
            bits=bits,
            group_size=group_size,
            kind=kind,
            ratio=ratio,
            has_pos=has_pos,
            n_blocks=n_blocks,
            v_dtype=meta.v_dtype,
            v_heads=meta.v_heads,
            **meta.span_kwargs(),
        )

    def _other_siblings_populated(self) -> bool:
        lease: RowLease = self._lease
        return any(
            (sib := ref()) is not None
            and sib is not self
            and int(sib.offset) > 0
            for ref in list(lease._layers)
        ) or lease.has_other_populated_batch_owner(self)

    def _has_later_sibling_populated(self) -> bool:
        lease: RowLease = self._lease
        return any(
            (sib := ref()) is not None
            and sib is not self
            and int(getattr(sib, "layer_idx", -1)) > self.layer_idx
            and int(sib.offset) > 0
            for ref in list(lease._layers)
        ) or lease.has_other_populated_batch_owner(
            self, min_layer_idx=self.layer_idx
        )

    def _is_reverse_order_l0_restore(self, span: PageSpan) -> bool:
        lease: RowLease = self._lease
        return (
            self.offset == 0
            and self.layer_idx not in lease._pending_attached_layers
            and self.layer_idx not in lease._touched_layers
            and lease.pending_span is not span
            and self._other_siblings_populated()
        )

    def _reset_other_siblings(self) -> None:
        lease: RowLease = self._lease
        for ref in list(lease._layers):
            sib = ref()
            if sib is not None and sib is not self:
                sib._on_sibling_reset()

    def _set_pending_span_core(
        self,
        span: PageSpan,
        match_len: int,
        *,
        on_attach: Callable[[], None] | None = None,
    ) -> None:
        """Attach a zero-copy pending PageSpan to this unadmitted layer/lease."""
        lease: RowLease = self._lease
        if lease.pending_span is not span:
            if not span.pin():
                raise RuntimeError("cannot restore a released PageSpan")
            need_sib_reset = (
                lease.admitted
                or lease.pending_span is not None
                or lease.pending_blocks is not None
                or self.offset > 0
            )
            if need_sib_reset:
                self._reset_other_siblings()
            if lease.admitted:
                self._pool._release_lease_now(lease)
            lease._clear_pending_hit()
            lease.pending_span = span
            lease.pending_len = int(match_len)
            lease._pending_attached_layers = {self.layer_idx}
            lease._sync_leak_box()
        else:
            if self.offset > 0 or self.layer_idx in lease._pending_attached_layers:
                self._reset_other_siblings()
                lease.invalidate_sibling_offset_cache()
                lease._pending_attached_layers = {self.layer_idx}
                new_plen = int(match_len)
            else:
                lease._pending_attached_layers.add(self.layer_idx)
                new_plen = max(int(lease.pending_len), int(match_len))
            if int(lease.pending_len) != new_plen:
                lease.pending_len = new_plen
                lease._sync_leak_box()
        lease.invalidate_sibling_offset_cache()
        object.__setattr__(self, "_offset", int(match_len))
        if on_attach is not None:
            on_attach()

    def _set_pending_blocks_core(
        self, blocks: Sequence[Any], match_len: int
    ) -> None:
        """Attach zero-copy pending PagedBlockHandles to this layer/lease."""
        lease: RowLease = self._lease
        blks = list(blocks) if not isinstance(blocks, list) else blocks
        if lease.pending_blocks is None or list(lease.pending_blocks) != blks:
            need_sib_reset = (
                lease.admitted
                or lease.pending_span is not None
                or lease.pending_blocks is not None
                or self.offset > 0
            )
            if need_sib_reset:
                self._reset_other_siblings()
            if lease.admitted:
                self._pool._release_lease_now(lease)
            lease._clear_pending_hit()
            lease.pending_blocks = blks
            lease.pending_len = int(match_len)
            lease._pending_attached_layers = {self.layer_idx}
            lease._sync_leak_box()
        else:
            if self.offset > 0 or self.layer_idx in lease._pending_attached_layers:
                self._reset_other_siblings()
                lease.invalidate_sibling_offset_cache()
                lease._pending_attached_layers = {self.layer_idx}
                new_plen = int(match_len)
            else:
                lease._pending_attached_layers.add(self.layer_idx)
                new_plen = max(int(lease.pending_len), int(match_len))
            if int(lease.pending_len) != new_plen:
                lease.pending_len = new_plen
                lease._sync_leak_box()
        lease.invalidate_sibling_offset_cache()
        object.__setattr__(self, "_offset", int(match_len))

    def _prepare_dense_restore_siblings(self) -> bool:
        """Reset the shared lease if this layer is starting a fresh restore on
        a reused stack; returns whether other sibling layers remain populated."""
        lease: RowLease = self._lease
        other_sib_populated = self._other_siblings_populated()
        has_later_sib_pop = self._has_later_sibling_populated()
        need_reset = (
            self.offset > 0
            or (
                (
                    self.layer_idx in lease._pending_attached_layers
                    or self.layer_idx in lease._touched_layers
                )
                and has_later_sib_pop
            )
            or (
                not other_sib_populated
                and (
                    lease.admitted
                    or lease.pending_span is not None
                    or lease.pending_blocks is not None
                )
            )
        )
        if need_reset:
            for ref in list(lease._layers):
                sib = ref()
                if sib is not None:
                    sib._on_sibling_reset()
            self._pool._release_lease_now(lease)
            return False
        return other_sib_populated

    def _prepare_admit_and_grow(
        self,
        n: int,
        *,
        cur_stream: Any,
        row_granularity: int = 1,
        extra_cow_check: Callable[[RowLease, int, int], bool] | None = None,
    ) -> int:
        """Admit an unadmitted lease and ensure capacity + CoW safety for
        appending ``n`` rows; returns the effective previous offset."""
        lease: RowLease = self._lease
        pool: PagePool = self._pool
        prev = self.offset
        try:
            if not lease.admitted:
                was_pending_attached = (
                    self.layer_idx in lease._pending_attached_layers
                )
                pool.admit_lease(
                    lease,
                    max(int(lease.pending_len), prev) + n,
                    stream=cur_stream,
                )
                if (
                    lease.offset != prev
                    and prev == 0
                    and not was_pending_attached
                ):
                    prev = lease.offset
                    object.__setattr__(self, "_offset", prev)
            new_off = prev + n
            is_rollback = bool(
                lease.trimmed and prev < int(lease.max_written)
            )
            is_shared_cow = pool.would_overwrite_shared(
                lease, prev, new_off, row_granularity=row_granularity
            )
            if not is_shared_cow and extra_cow_check is not None:
                is_shared_cow = bool(extra_cow_check(lease, prev, new_off))
            if is_rollback or is_shared_cow:
                pool.ensure_capacity(
                    lease,
                    max(new_off, lease.offset),
                    stream=cur_stream,
                    for_rollback=is_rollback,
                    force_move=True,
                )
            elif new_off - int(lease.start_pos) > lease.capacity_rows:
                pool.ensure_capacity(lease, new_off, stream=cur_stream)
        except PagePoolContextLimitError as exc:
            if lease.no_grow > 0:
                raise PagePoolContextLimitError(
                    f"paged_no_grow violation: {exc}"
                ) from None
            raise
        except (PagePoolOutOfMemoryError, ValueError):
            if lease.no_grow > 0:
                raise RuntimeError(
                    "paged_no_grow violation: cannot grow inside "
                    "droppable graph build"
                ) from None
            raise
        return prev

    def _finalize_dense_copy(self, dense: Any) -> Any:
        """Apply this layer's policy metadata onto a detached dense copy."""
        meta = LayerCacheMeta.merge(
            object.__getattribute__(self, "_layer_meta"),
            LayerCacheMeta.from_cache(self),
        )
        return meta.apply_to(dense)

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        return self._detached_dense_copy()

    def __reduce__(self):
        raise TypeError(f"{type(self).__name__} cannot be pickled")


class PagedBatchBase:
    """Base mixin for all batched paged KV caches."""

    is_paged: bool = True
    is_paged_batch: bool = True
    is_active_paged: bool = True
    is_pooled: bool = True

    def _init_batch_base(
        self,
        pool: PagePool,
        layer_idx: int,
        *,
        template: Any = None,
        sources: Sequence[Any] = (),
    ) -> None:
        object.__setattr__(self, "pool", pool)
        object.__setattr__(self, "layer_idx", int(layer_idx))
        object.__setattr__(self, "_batch_deps", [])
        object.__setattr__(self, "_extra_deps", [])
        meta = LayerCacheMeta.merge(
            LayerCacheMeta.from_cache(type(self)),
            LayerCacheMeta.from_cache(template),
            *(LayerCacheMeta.from_cache(s) for s in sources),
        )
        object.__setattr__(self, "_layer_meta", meta)
        meta.apply_to(self)

    @property
    def layer_meta(self) -> LayerCacheMeta:
        return object.__getattribute__(self, "_layer_meta")

    def _merge_partner_meta(self, other: Any) -> None:
        if other is None:
            return
        merged = LayerCacheMeta.merge(
            object.__getattribute__(self, "_layer_meta"),
            LayerCacheMeta.from_cache(self),
            LayerCacheMeta.from_cache(other),
        )
        object.__setattr__(self, "_layer_meta", merged)
        merged.apply_to(self)

    def _finalize_dense_batch(self, dense: Any) -> Any:
        meta = LayerCacheMeta.merge(
            object.__getattribute__(self, "_layer_meta"),
            LayerCacheMeta.from_cache(self),
        )
        return meta.apply_to(dense)

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        return self.to_dense_batch()

    def __reduce__(self):
        raise TypeError(f"{type(self).__name__} cannot be pickled")


class PagedRowBatchBase(PagedBatchBase):
    """Base mixin for batched paged KV caches that hold per-row paged caches
    in ``self.rows``."""

    holds_row_caches: bool = True

    @property
    def batch_size(self) -> int:
        return len(self.rows)

    def is_single_row(self) -> bool:
        return len(self.rows) == 1

    def row_lengths(self) -> list[int]:
        return [int(r.offset) for r in self.rows]

    def row_cache(self, idx: int) -> Any:
        rc = self.rows[int(idx)]
        # Forward only unadmitted batch _extra_deps directly into rc._extra_deps
        # without acquiring pool._lock, mutating _slab_write_log, clearing
        # single_run views, or stamping sibling policy flags onto rc.
        ed = object.__getattribute__(self, "_extra_deps")
        if ed and not rc.lease.admitted:
            row_ed = object.__getattribute__(rc, "_extra_deps")
            existing_ids = {id(a) for a in row_ed}
            for a in ed:
                if isinstance(a, mx.array) and id(a) not in existing_ids:
                    row_ed.append(a)
                    existing_ids.add(id(a))
        return rc

    def take_row_cache(
        self, idx: int, *, clear_batch_deps: bool = False
    ) -> Any:
        """Return live row entry ``idx`` and transfer pending batch write
        fences (both ``_extra_deps`` and ``_batch_deps``) onto it, for callers
        that run single-row attention and replace or re-merge the batch wrapper."""
        rc = self.row_cache(idx)
        pending: list[mx.array] = []
        seen_ids: set[int] = set()
        for attr in ("_extra_deps", "_batch_deps"):
            dep_list = object.__getattribute__(self, attr)
            if dep_list:
                for a in dep_list:
                    if isinstance(a, mx.array) and id(a) not in seen_ids:
                        seen_ids.add(id(a))
                        pending.append(a)
        if pending:
            note = getattr(rc, "note_extra_deps", None)
            if callable(note):
                rc_lease = getattr(rc, "lease", None)
                existing_ids = (
                    {id(a) for a in object.__getattribute__(rc, "_extra_deps")}
                    if (
                        rc_lease is not None
                        and not rc_lease.admitted
                        and hasattr(rc, "_extra_deps")
                    )
                    else set()
                )
                missing = [a for a in pending if id(a) not in existing_ids]
                if missing:
                    note(missing)
            else:
                attach_or_eval_deps(rc, pending)
        if clear_batch_deps:
            object.__getattribute__(self, "_extra_deps").clear()
            object.__getattribute__(self, "_batch_deps").clear()
        return rc

    def commit(self, *, stream: Any = None) -> None:
        for r in self.rows:
            r.commit(stream=stream)

    def commit_rows(self, *, stream: Any = None) -> None:
        self.commit(stream=stream)

    def release(self) -> None:
        object.__getattribute__(self, "_extra_deps").clear()
        object.__getattribute__(self, "_batch_deps").clear()
        for r in self.rows:
            r.release()

    def note_extra_deps(self, deps: Sequence[Any]) -> None:
        """Route write-ordering dependencies to every admitted row and queue
        them on the batch when any row is still unadmitted."""
        dep_list = [d for d in deps if isinstance(d, mx.array)]
        if not dep_list:
            return
        needs_batch_queue = False
        for r in self.rows:
            if r.lease.admitted and r.lease.pages:
                r.note_extra_deps(dep_list)
            else:
                needs_batch_queue = True
        if needs_batch_queue or not self.rows:
            object.__getattribute__(self, "_extra_deps").extend(dep_list)

    def _transfer_extend_deps(self, other: Any) -> None:
        """Transfer write fences and policy metadata from ``other`` during extend."""
        self._merge_partner_meta(other)
        other_bd = getattr(other, "_batch_deps", None)
        if other_bd:
            object.__getattribute__(self, "_batch_deps").extend(other_bd)
            other_bd.clear()
        other_ed = getattr(other, "_extra_deps", None)
        if other_ed:
            ed_copy = list(other_ed)
            other_ed.clear()
            self.note_extra_deps(ed_copy)

    def _collect_pending_batch_deps(
        self, *, row_idx: int | None = None
    ) -> list[mx.array]:
        deps: list[mx.array] = [
            a
            for a in (
                *object.__getattribute__(self, "_extra_deps"),
                *object.__getattribute__(self, "_batch_deps"),
            )
            if isinstance(a, mx.array)
        ]
        rows = [self.rows[row_idx]] if row_idx is not None else list(self.rows)
        for r in rows:
            fn = getattr(r, "_pending_dense_deps", None)
            if callable(fn):
                deps.extend(fn())
            else:
                red = getattr(r, "_extra_deps", None)
                if red:
                    deps.extend(a for a in red if isinstance(a, mx.array))
        return deps

    def _attach_pending_deps_to_dense(
        self,
        out: Any,
        *,
        row_idx: int | None = None,
        eval_now: bool = True,
    ) -> Any:
        pending = self._collect_pending_batch_deps(row_idx=row_idx)
        if pending:
            attach_or_eval_deps(out, pending, eval_now=eval_now)
        return out

    def pool_eval_arrays(self) -> list[mx.array]:
        out: list[mx.array] = list(object.__getattribute__(self, "_extra_deps"))
        out.extend(object.__getattribute__(self, "_batch_deps"))
        for r in self.rows:
            out.extend(r.pool_eval_arrays())
        return out

    def lazy_arrays(self) -> list[mx.array]:
        return self.pool_eval_arrays()

    @property
    def nbytes(self) -> int:
        return sum(int(r.nbytes) for r in self.rows)

    def _row_rate_bytes_per_tok(self) -> float:
        return float(self.pool.layer_bytes_per_token(self.layer_idx))

    def _row_admit_depth(self, r: Any) -> int:
        return int(r.offset)

    def _row_bpt(self, r: Any) -> float:
        depth = self._row_admit_depth(r)
        nb = int(r.nbytes)
        if depth > 0 and nb > 0:
            return float(nb) / float(depth)
        return self._row_rate_bytes_per_tok()

    def _batch_window_size_for_profile(self) -> int | None:
        return None

    def memory_profile(self, token_count: int = 0) -> Any:
        from gmlx.cache.kv_cache import CacheMemory

        del token_count
        nb = int(self.nbytes)
        if nb <= 0 or not self.rows or all(self._row_admit_depth(r) <= 0 for r in self.rows):
            return CacheMemory()
        per_tok_sum = sum(self._row_bpt(r) for r in self.rows)
        if per_tok_sum <= 0.0:
            return CacheMemory()
        return CacheMemory(
            source_bytes=nb,
            bytes_per_token=per_tok_sum,
            step=1,
            window_size=self._batch_window_size_for_profile(),
        )

    def admit_bytes(self) -> tuple[float, int, float]:
        per_tok_sum = 0.0
        max_depth = 0
        fallback_rate: float | None = None
        for r in self.rows:
            depth = self._row_admit_depth(r)
            if depth > 0:
                max_depth = max(max_depth, depth)
                per_tok_sum += self._row_bpt(r)
            else:
                if fallback_rate is None:
                    fallback_rate = self._row_rate_bytes_per_tok()
                per_tok_sum += fallback_rate
        if max_depth <= 0 or per_tok_sum <= 0.0:
            return 0.0, 0, 0.0
        return per_tok_sum, max_depth, 0.0

    # ---- Batch cursor snapshot / restore ----------------------------------

    def _batch_cursor_extra(self) -> dict[str, Any]:
        return {}

    def _restore_batch_cursor_extra(self, snap: dict[str, Any]) -> None:
        return None

    def snapshot_cursor(self) -> dict[str, Any]:
        if any(not getattr(r, "is_paged", False) for r in self.rows):
            raise TypeError(
                f"{type(self).__name__}.snapshot_cursor requires all paged rows"
            )
        snap: dict[str, Any] = {
            "rows": [r.snapshot_cursor() for r in self.rows],
            "batch_deps": list(object.__getattribute__(self, "_batch_deps")),
            "extra_deps": list(object.__getattribute__(self, "_extra_deps")),
            "layer_slabs": self.pool.snapshot_layer_slabs(self.layer_idx),
        }
        extra = self._batch_cursor_extra()
        if extra:
            snap.update(extra)
        return snap

    def restore_cursor(self, snap: dict[str, Any]) -> None:
        for r, r_snap in zip(self.rows, snap["rows"]):
            r.restore_cursor(r_snap)
        object.__setattr__(self, "_batch_deps", list(snap.get("batch_deps") or ()))
        object.__setattr__(self, "_extra_deps", list(snap.get("extra_deps") or ()))
        self._restore_batch_cursor_extra(snap)
        layer_slabs = snap.get("layer_slabs")
        if layer_slabs is not None:
            row_ids = frozenset(
                r.lease._holder_key for r in self.rows if hasattr(r, "lease")
            )
            self.pool.restore_layer_slabs(self.layer_idx, layer_slabs, row_ids)


__all__ = [
    "LayerCacheMeta",
    "PagePoolOutOfMemoryError",
    "PagedBatchBase",
    "PagedCacheBase",
    "PagedRowBatchBase",
    "TEMPLATE_POLICY_FLAGS",
    "attach_or_eval_deps",
    "copy_template_flags",
    "iter_paged_caches",
    "merge_template_flags",
    "walk_paged_leases",
]
