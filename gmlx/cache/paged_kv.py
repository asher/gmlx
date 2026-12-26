"""PagedKVCache: single-row paged attention cache backed by PagePool.

Subclasses KVCache to preserve _BaseCache signatures and is_plain_kv_cache()
compatibility while storing K and V rows in a per-model PagePool. Single-run
rows append in place via kq.kv_append_strided and expose zero-copy slab views;
split rows fall back to kv_pool_scatter / kv_pool_gather until Milestone 3.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any, Iterator

import mlx.core as mx

from gmlx.cache.kv_cache import BatchKVCache, KVCache, QuantizedKVCache
from gmlx.cache.page_pool import (
    LayerPageSpan,
    PagePool,
    PagePoolOutOfMemoryError,
    PageSpan,
    RowLease,
    choose_page_size,
    owned_copy,
    paged_dense_enabled,
)

_log = logging.getLogger(__name__)


def _is_mla_refusal(keys: mx.array, values: mx.array) -> bool:
    """Detect top-level MLA latents (1 head with mismatched K/V widths) or
    unsupported non-4D / B != 1 layouts."""
    if keys.ndim != 4 or values.ndim != 4:
        return True
    if int(keys.shape[0]) != 1 or int(values.shape[0]) != 1:
        return True
    if (
        int(keys.shape[1]) == 1
        and int(values.shape[1]) == 1
        and int(keys.shape[-1]) != int(values.shape[-1])
    ):
        return True
    return False


class PagedKVCache(KVCache):
    """Single-row paged KV cache sharing a RowLease with sibling layers."""

    is_plain_kv = True
    is_paged = True
    _kv_routed = False
    _kv_grid = False

    def __new__(cls, *args: Any, **kwargs: Any):
        # Generic ``type(c)()`` construction returns a dense KVCache so callers
        # that instantiate empty caches by type keep working.
        if not args and not kwargs:
            return KVCache()
        return super().__new__(cls)

    def __init__(
        self,
        pool: PagePool,
        lease: RowLease,
        layer_idx: int,
        *,
        template: Any = None,
    ) -> None:
        # Deliberately bypass KVCache.__init__ so raising setters are not called.
        object.__setattr__(self, "_pool", pool)
        object.__setattr__(self, "_lease", lease)
        object.__setattr__(self, "layer_idx", int(layer_idx))
        object.__setattr__(self, "_offset", 0)
        object.__setattr__(self, "_run_k", None)
        object.__setattr__(self, "_run_v", None)
        object.__setattr__(self, "_run_version", -1)
        object.__setattr__(self, "_split_deps", [])
        object.__setattr__(self, "_dense_fallback", False)
        object.__setattr__(self, "_dense", None)
        # Copy custom instance flags from template KVCache (e.g. inkling2's
        # kv_quant_unsupported).
        if template is not None:
            for k, v in vars(template).items():
                if k in ("keys", "values", "offset", "_kv_own", "_kv_hw"):
                    continue
                object.__setattr__(self, k, v)
        lease.register_layer(self)

    @classmethod
    def create(
        cls,
        pool: PagePool,
        lease: RowLease,
        layer_idx: int,
        *,
        template: Any = None,
    ) -> "PagedKVCache":
        return cls(pool, lease, layer_idx, template=template)

    @property
    def pool(self) -> PagePool:
        return object.__getattribute__(self, "_pool")

    @property
    def lease(self) -> RowLease:
        return object.__getattribute__(self, "_lease")

    def _invalidate_run_view(self) -> None:
        object.__setattr__(self, "_run_k", None)
        object.__setattr__(self, "_run_v", None)
        object.__setattr__(self, "_run_version", -1)
        object.__setattr__(self, "_split_deps", [])

    def _ensure_run_views(self) -> tuple[mx.array, mx.array]:
        lease: RowLease = self._lease
        rk = object.__getattribute__(self, "_run_k")
        rv = object.__getattribute__(self, "_run_v")
        ver = object.__getattribute__(self, "_run_version")
        if rk is None or rv is None or ver != lease.layout_version:
            rk, rv = self._pool.run_views_for_layer(lease, self.layer_idx)
            object.__setattr__(self, "_run_k", rk)
            object.__setattr__(self, "_run_v", rv)
            object.__setattr__(self, "_run_version", lease.layout_version)
        return rk, rv

    def _fall_back_dense(self) -> KVCache:
        if not self._dense_fallback:
            dense = KVCache()
            object.__setattr__(self, "_dense", dense)
            object.__setattr__(self, "_dense_fallback", True)
            object.__setattr__(self, "is_paged", False)
            self._pool.refuse_layer(self.layer_idx)
        return self._dense

    def _switch_lease_to_dense(self) -> KVCache:
        """Per-request capacity fallback when PagePool has no extent slots left:
        materialize every sibling layer on this RowLease into a dense KVCache
        without refusing the layer permanently on the pool, then release the lease."""
        lease: RowLease = self._lease
        pool: PagePool = self._pool
        pending_span = lease.pending_span
        pending_blocks = lease.pending_blocks
        pending_len = int(lease.pending_len)
        siblings = [ref() for ref in list(lease._layers)]
        for sib in siblings:
            if sib is None or sib._dense_fallback:
                continue
            if lease.admitted and int(sib._offset) > 0:
                dense = sib._detached_dense_copy()
            elif pending_span is not None and pending_len > 0:
                dk, dv = pool.gather_pages_layer(
                    sib.layer_idx, pending_span.pages, 0, pending_len
                )
                mx.async_eval(dk, dv)
                dense = KVCache()
                dense.keys = dk
                dense.values = dv
                dense.offset = pending_len
            elif pending_blocks is not None and pending_len > 0:
                dk, dv = pool.gather_blocks_layer(
                    sib.layer_idx, pending_blocks, pending_len
                )
                mx.async_eval(dk, dv)
                dense = KVCache()
                dense.keys = dk
                dense.values = dv
                dense.offset = pending_len
            else:
                dense = KVCache()
            object.__setattr__(sib, "_dense", dense)
            object.__setattr__(sib, "_dense_fallback", True)
            object.__setattr__(sib, "is_paged", False)
            sib._invalidate_run_view()
        lease.release()
        return self._dense

    def _bind_if_needed(self, keys: mx.array, values: mx.array) -> bool:
        """Bind layer stream specs on first touch. Returns False on MLA refusal."""
        pool: PagePool = self._pool
        if pool.layer_streams(self.layer_idx) is not None:
            return True
        if _is_mla_refusal(keys, values):
            self._fall_back_dense()
            return False
        kq = pool._kq
        s_k = kq.KVStream(int(keys.shape[1]), int(keys.shape[3]), 1, keys.dtype)
        s_v = kq.KVStream(
            int(values.shape[1]), int(values.shape[3]), 1, values.dtype
        )
        pool.bind_layer(self.layer_idx, [s_k, s_v])
        return True

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        if self._dense_fallback:
            return self._dense.update_and_fetch(keys, values)

        if not self._bind_if_needed(keys, values):
            return self._dense.update_and_fetch(keys, values)

        pool: PagePool = self._pool
        lease: RowLease = self._lease
        prev = int(self._offset)
        n = int(keys.shape[2])
        new_off = prev + n
        cur_stream = mx.default_stream(mx.default_device())

        try:
            if not lease.admitted:
                pool.admit_lease(lease, new_off, stream=cur_stream)
                # If pending hit had fewer tokens than expected, sync offset.
                if lease.offset != prev and prev == 0:
                    prev = lease.offset
                    new_off = prev + n

            # Conservative move-copy if caller appended after trim() without commit(),
            # or if appending [prev, new_off) would overwrite rows below shared_bound
            # on a page pinned by an APC/L0 holder. Only missed-commit rollbacks
            # increment pool_rollback_moves; committed shared CoW uses force_move.
            is_rollback = bool(lease.trimmed and prev < lease.max_written)
            is_shared_cow = pool.would_overwrite_shared(lease, prev, new_off)
            if is_rollback or is_shared_cow:
                pool.ensure_capacity(
                    lease,
                    new_off,
                    stream=cur_stream,
                    for_rollback=is_rollback,
                    force_move=True,
                )

            if new_off > lease.capacity_rows:
                pool.ensure_capacity(lease, new_off, stream=cur_stream)
        except PagePoolOutOfMemoryError:
            _log.warning(
                "[paged-kv] PagePool exhausted; falling back to dense KVCache for this request"
            )
            return self._switch_lease_to_dense().update_and_fetch(keys, values)

        streams = pool.layer_streams(self.layer_idx)
        assert streams is not None
        k_in = keys if keys.dtype == streams[0].dtype else keys.astype(streams[0].dtype)
        v_in = values if values.dtype == streams[1].dtype else values.astype(streams[1].dtype)

        if lease.single_run:
            rk, rv = self._ensure_run_views()
            kq = pool._kq
            rk = kq.kv_append_strided(rk, k_in, prev)
            rv = kq.kv_append_strided(rv, v_in, prev)
            object.__setattr__(self, "_run_k", rk)
            object.__setattr__(self, "_run_v", rv)
            pool.note_slab_write(
                self.layer_idx, lease.extent_id, (rk, rv), lease_id=id(lease)
            )
            object.__setattr__(self, "_offset", new_off)
            pool.note_layer_appended(
                lease, new_off, prev_offset=prev, stream=cur_stream
            )
            return rk[..., :new_off, :], rv[..., :new_off, :]

        # Split-row fallback (M2): scatter write + gather read.
        res = pool.scatter_lease_layer(
            lease, self.layer_idx, [k_in, v_in], prev, stream=cur_stream
        )
        object.__setattr__(self, "_split_deps", list(res))
        object.__setattr__(self, "_offset", new_off)
        pool.note_layer_appended(
            lease, new_off, prev_offset=prev, stream=cur_stream
        )
        return pool.gather_lease_layer(lease, self.layer_idx, 0, new_off)

    # ---- Properties & raising setters ---------------------------------------

    @property
    def offset(self) -> int:
        if self._dense_fallback:
            return int(self._dense.offset)
        return int(object.__getattribute__(self, "_offset"))

    @offset.setter
    def offset(self, value: int) -> None:
        if self._dense_fallback:
            self._dense.offset = int(value)
            return
        raise TypeError("direct offset assignment is forbidden on PagedKVCache")

    def _read_kv_pair(self) -> tuple[mx.array | None, mx.array | None]:
        if self._dense_fallback:
            return self._dense.keys, self._dense.values
        off = int(object.__getattribute__(self, "_offset"))
        lease: RowLease = self._lease
        if off <= 0 and lease.pending_span is None and lease.pending_blocks is None:
            return None, None
        if not lease.admitted:
            if lease.pending_span is None and lease.pending_blocks is None:
                return None, None
            try:
                self._pool.admit_lease(lease, max(off, lease.pending_len))
            except PagePoolOutOfMemoryError:
                _log.warning(
                    "[paged-kv] PagePool exhausted on warm read; falling back to dense KVCache"
                )
                dense = self._switch_lease_to_dense()
                return dense.keys, dense.values
            off = int(object.__getattribute__(self, "_offset"))
        if off <= 0:
            return None, None
        if lease.single_run:
            rk, rv = self._ensure_run_views()
            return rk[..., :off, :], rv[..., :off, :]
        return self._pool.gather_lease_layer(lease, self.layer_idx, 0, off)

    @property
    def keys(self) -> mx.array | None:
        return self._read_kv_pair()[0]

    @keys.setter
    def keys(self, value: Any) -> None:
        if self._dense_fallback:
            self._dense.keys = value
            return
        rk = object.__getattribute__(self, "_run_k")
        if rk is not None and value is rk:
            return
        raise TypeError("foreign keys assignment is forbidden on PagedKVCache")

    @property
    def values(self) -> mx.array | None:
        return self._read_kv_pair()[1]

    @values.setter
    def values(self, value: Any) -> None:
        if self._dense_fallback:
            self._dense.values = value
            return
        rv = object.__getattribute__(self, "_run_v")
        if rv is not None and value is rv:
            return
        raise TypeError("foreign values assignment is forbidden on PagedKVCache")

    @property
    def state(self) -> tuple[mx.array | None, mx.array | None]:
        if self._dense_fallback:
            return self._dense.state
        return self._read_kv_pair()

    @state.setter
    def state(self, value: Any) -> None:
        if self._dense_fallback:
            self._dense.state = value
            return
        raise TypeError("direct state assignment is forbidden on PagedKVCache")

    # ---- Size, empty, trim, commit, release, accounting ---------------------

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return self.offset == 0

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        if self._dense_fallback:
            return self._dense.trim(n)
        cur = int(object.__getattribute__(self, "_offset"))
        drop = min(cur, max(0, int(n)))
        if drop <= 0:
            return 0
        new_off = cur - drop
        object.__setattr__(self, "_offset", new_off)
        self._pool.note_layer_trimmed(self._lease, new_off)
        return drop

    def commit(self, *, stream: Any = None) -> None:
        if self._dense_fallback:
            return
        self._pool.commit_lease(self._lease, stream=stream)

    def release(self) -> None:
        if self._dense_fallback:
            return
        self._lease.release()

    def set_admission_hint(self, prompt_tokens: int, max_tokens: int) -> None:
        self._lease.set_admission_hint(prompt_tokens, max_tokens)

    def pool_eval_arrays(self) -> list[mx.array]:
        if self._dense_fallback:
            d = self._dense
            return [a for a in (d.keys, d.values) if isinstance(a, mx.array)]
        out: list[mx.array] = []
        rk = object.__getattribute__(self, "_run_k")
        rv = object.__getattribute__(self, "_run_v")
        if isinstance(rk, mx.array):
            out.append(rk)
        if isinstance(rv, mx.array):
            out.append(rv)
        for dep in object.__getattribute__(self, "_split_deps"):
            if isinstance(dep, mx.array):
                out.append(dep)
        return out

    @property
    def nbytes(self) -> int:
        """Dense byte size of rows [0, offset) (what a dense copy costs)."""
        if self._dense_fallback:
            return self._dense.nbytes
        off = self.offset
        if off <= 0:
            return 0
        streams = self._pool.layer_streams(self.layer_idx)
        if not streams:
            return int(
                off * self._pool.layer_bytes_per_page(self.layer_idx)
                / max(1, self._pool.page_size)
            )
        total = 0
        for s in streams:
            item = int(getattr(s.dtype, "size", 2))
            total += int(s.heads) * off * int(s.width) * item
        return total

    def admit_bytes(self) -> tuple[float, int, float]:
        """Governor / update_kv_rates accounting: price the full dense
        per-token byte rate of all tokens [0, offset) in O(1), without walking
        arrays or discounting shared checkpoint pages (M2 batch joins copy all
        tokens into dense BatchKVCache)."""
        if self._dense_fallback:
            d = self._dense
            off = int(d.offset)
            nb = int(d.nbytes)
            if off <= 0 or nb <= 0:
                return 0.0, 0, 0.0
            return nb / off, off, 0.0
        off = self.offset
        if off <= 0:
            return 0.0, 0, 0.0
        nb = int(self.nbytes)
        if nb <= 0:
            return 0.0, 0, 0.0
        return nb / off, off, 0.0

    # ---- Droppable build cursor snapshot/restore ----------------------------

    def snapshot_cursor(self) -> dict[str, Any]:
        """Lightweight cursor snapshot for droppable builds inside paged_no_grow."""
        if self._dense_fallback:
            d = self._dense
            return {
                "dense": True,
                "keys": d.keys.astype(d.keys.dtype) if d.keys is not None else None,
                "values": d.values.astype(d.values.dtype) if d.values is not None else None,
                "offset": int(d.offset),
            }
        lease: RowLease = self._lease
        pool: PagePool = self._pool
        eid = int(lease.extent_id)
        slab_dep = (
            pool.get_slab_write_dep(self.layer_idx, eid, id(lease))
            if lease.single_run and eid >= 0
            else None
        )
        split_slabs = None
        if lease.admitted and not lease.single_run:
            split_slabs = [
                (i, ext.slabs[self.layer_idx])
                for i, ext in enumerate(pool._extents)
                if ext is not None and self.layer_idx < len(ext.slabs)
            ]
        return {
            "dense": False,
            "offset": int(object.__getattribute__(self, "_offset")),
            "run_k": object.__getattribute__(self, "_run_k"),
            "run_v": object.__getattribute__(self, "_run_v"),
            "run_version": int(object.__getattribute__(self, "_run_version")),
            "split_deps": list(object.__getattribute__(self, "_split_deps")),
            "extent_id": eid,
            "slab_dep": slab_dep,
            "split_slabs": split_slabs,
            "lease_offset": int(lease.offset),
            "lease_max_written": int(lease.max_written),
            "lease_trimmed": bool(lease.trimmed),
        }

    def restore_cursor(self, snap: dict[str, Any]) -> None:
        if snap.get("dense"):
            d = self._dense
            d.keys = snap["keys"]
            d.values = snap["values"]
            d.offset = snap["offset"]
            return
        object.__setattr__(self, "_offset", int(snap["offset"]))
        object.__setattr__(self, "_run_k", snap["run_k"])
        object.__setattr__(self, "_run_v", snap["run_v"])
        object.__setattr__(self, "_run_version", int(snap["run_version"]))
        object.__setattr__(self, "_split_deps", list(snap.get("split_deps") or ()))
        lease: RowLease = self._lease
        pool: PagePool = self._pool
        eid = int(snap.get("extent_id", -1))
        if eid >= 0:
            pool.restore_slab_write_dep(
                self.layer_idx, eid, id(lease), snap.get("slab_dep")
            )
        split_slabs = snap.get("split_slabs")
        if split_slabs is not None:
            for i, old_slab in split_slabs:
                ext = pool._extents[i]
                if ext is not None and self.layer_idx < len(ext.slabs):
                    ext.slabs[self.layer_idx] = old_slab
        lease.offset = int(snap["lease_offset"])
        lease.max_written = int(snap["lease_max_written"])
        lease.trimmed = bool(snap["lease_trimmed"])
        if lease.admitted:
            p = pool.page_size
            for i, pid in enumerate(lease.pages):
                ext, slot = pool._ext_slot(pid)
                if ext.owner_of(slot) is lease:
                    rows_here = max(0, min(p, lease.offset - i * p))
                    ext.fill_mark[slot] = max(ext.shared_bound[slot], rows_here)

    # ---- L0 & APC span capture / restore / dense fallback -------------------

    def capture_l0_span(self) -> LayerPageSpan | None:
        """Capture a LayerPageSpan sharing one PageSpan across sibling layers."""
        if self._dense_fallback:
            return None
        lease: RowLease = self._lease
        off = self.offset
        if not lease.admitted or off <= 0:
            return None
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
            return LayerPageSpan(span, self.layer_idx)
        span = self._pool.capture_span(lease, off, retire=False, holder_refs=1)
        if span is None:
            return None
        lease._l0_capture_group = (off, span, {self.layer_idx})
        return LayerPageSpan(span, self.layer_idx)

    def restore_l0_span(self, span_ref: Any) -> None:
        """Restore a LayerPageSpan or PageSpan as a pending warm hit."""
        if self._dense_fallback:
            k, v, off = span_ref.materialize()
            self.restore_dense_kv(k, v, off)
            return
        span = span_ref.span if isinstance(span_ref, LayerPageSpan) else span_ref
        if not isinstance(span, PageSpan) or span.pool is not self._pool:
            k, v, off = span_ref.materialize()
            self.restore_dense_kv(k, v, off)
            return
        self.set_pending_span(span, span.length)

    def set_pending_span(self, span: PageSpan, match_len: int) -> None:
        """Attach a zero-copy pending span hit to this unadmitted layer/lease."""
        lease: RowLease = self._lease
        if lease.pending_span is not span:
            if lease.admitted:
                self._pool._release_lease_now(lease)
            lease._clear_pending_hit()
            if not span.pin():
                raise RuntimeError("cannot restore a released PageSpan")
            lease.pending_span = span
            lease.pending_len = int(match_len)
            lease._sync_leak_box()
        object.__setattr__(self, "_offset", int(match_len))

    def set_pending_blocks(
        self, blocks: list[Any], match_len: int
    ) -> None:
        """Attach zero-copy pending PagedBlockHandles to this unadmitted layer/lease."""
        lease: RowLease = self._lease
        if lease.pending_blocks is not blocks:
            if lease.admitted:
                self._pool._release_lease_now(lease)
            lease._clear_pending_hit()
            lease.pending_blocks = blocks
            lease.pending_len = int(match_len)
            lease._sync_leak_box()
        object.__setattr__(self, "_offset", int(match_len))

    def restore_dense_kv(
        self, keys: mx.array, values: mx.array, offset: int
    ) -> None:
        """Restore dense K/V arrays into this layer (dense L0 / materialize fallback).

        If the shared lease was already populated, releases it once across all
        sibling layers before writing layer 0 so multi-layer restores never
        overwrite shared pages or NaN-wipe already-restored sibling layers.
        """
        off = int(offset)
        if self._dense_fallback:
            self._dense.keys = owned_copy(keys[..., :off, :])
            self._dense.values = owned_copy(values[..., :off, :])
            self._dense.offset = off
            return
        lease: RowLease = self._lease
        if self.offset > 0 or lease.pending_span is not None or lease.pending_blocks is not None:
            # Reset the shared lease cleanly once (before layer 0 writes) so
            # every sibling layer starts fresh at offset 0 on fresh pages.
            for ref in list(lease._layers):
                sib = ref()
                if sib is not None:
                    object.__setattr__(sib, "_offset", 0)
            self._pool._release_lease_now(lease)
        if off <= 0:
            return
        k_in = keys[..., :off, :]
        v_in = values[..., :off, :]
        rk, rv = self.update_and_fetch(k_in, v_in)
        mx.async_eval(rk, rv)
        lease.committed = max(lease.committed, off)

    # ---- Dense copy-out methods (submit-before-release via mx.async_eval) ---

    def _detached_dense_copy(self) -> KVCache:
        out = KVCache()
        if self._dense_fallback:
            d = self._dense
            if d.keys is not None and d.offset > 0:
                k = owned_copy(d.keys[..., : d.offset, :])
                v = owned_copy(d.values[..., : d.offset, :])
                mx.async_eval(k, v)
                out.keys = k
                out.values = v
                out.offset = int(d.offset)
            return out
        k, v = self._read_kv_pair()
        off = self.offset
        if k is None or v is None or off <= 0:
            return out
        kc = owned_copy(k)
        vc = owned_copy(v)
        # Submit-before-release: ensure owned copy reads slab before any drain.
        mx.async_eval(kc, vc)
        out.keys = kc
        out.values = vc
        out.offset = off
        return out

    def _row_view(self, idx: int) -> KVCache:
        if idx != 0:
            raise IndexError(f"PagedKVCache holds 1 row, got idx={idx}")
        return self._detached_dense_copy()

    def extract(self, idx: int) -> KVCache:
        if idx != 0:
            raise IndexError(f"PagedKVCache holds 1 row, got idx={idx}")
        return self._detached_dense_copy()

    def to_quantized(
        self, group_size: int = 64, bits: int = 4
    ) -> QuantizedKVCache:
        dense = self._detached_dense_copy()
        q = dense.to_quantized(group_size=group_size, bits=bits)
        # Submit quantized copy before source lease can release.
        arrays = []
        if q.keys is not None:
            arrays.extend(q.keys)
        if q.values is not None:
            arrays.extend(q.values)
        if arrays:
            mx.async_eval(*arrays)
        return q

    @classmethod
    def from_state(cls, state: Any, meta_state: Any) -> KVCache:
        copied = tuple(
            owned_copy(a) if isinstance(a, mx.array) else a for a in state
        )
        arrays = [a for a in copied if isinstance(a, mx.array)]
        if arrays:
            mx.async_eval(*arrays)
        return KVCache.from_state(copied, meta_state)

    @classmethod
    def merge(cls, caches: list[Any]) -> BatchKVCache:
        """Q11(a) join conversion: copy paged rows into BatchKVCache and submit
        via mx.async_eval before callers release source leases."""
        dense_list: list[Any] = []
        for c in caches:
            if isinstance(c, PagedKVCache):
                dense_list.append(c._detached_dense_copy())
            else:
                dense_list.append(c)
        merged = KVCache.merge(dense_list)
        if merged.keys is not None and merged.values is not None:
            mx.async_eval(merged.keys, merged.values)
        return merged

    def prefix_cache_merge(
        self, rows: list[Any], prefix_lens: list[int]
    ) -> BatchKVCache:
        dense_rows = [
            r._detached_dense_copy() if isinstance(r, PagedKVCache) else r
            for r in rows
        ]
        merged = KVCache().prefix_cache_merge(dense_rows, prefix_lens)
        if merged.keys is not None and merged.values is not None:
            mx.async_eval(merged.keys, merged.values)
        return merged

    def __deepcopy__(self, memo: dict[int, Any]) -> KVCache:
        return self._detached_dense_copy()

    def __reduce__(self):
        raise TypeError("PagedKVCache cannot be pickled")


# ---- Prompt-cache helper utilities ------------------------------------------


def _walk_paged_leases(caches: Any) -> list[RowLease]:
    """Return unique RowLeases reachable from ``caches`` (preserving order)."""
    if caches is None:
        return []
    seen_obj: set[int] = set()
    seen_lease: set[int] = set()
    leases: list[RowLease] = []
    stack: list[Any] = [caches]
    while stack:
        cur = stack.pop()
        if cur is None:
            continue
        oid = id(cur)
        if oid in seen_obj:
            continue
        seen_obj.add(oid)
        if isinstance(cur, PagedKVCache) and not cur._dense_fallback:
            lid = id(cur._lease)
            if lid not in seen_lease:
                seen_lease.add(lid)
                leases.append(cur._lease)
            continue
        if isinstance(cur, (list, tuple)):
            stack.extend(reversed(cur))
            continue
        members = getattr(cur, "caches", None)
        if isinstance(members, (list, tuple)):
            stack.extend(reversed(members))
        rows = getattr(cur, "rows", None)
        if isinstance(rows, (list, tuple)):
            stack.extend(reversed(rows))
    return leases


def has_paged_layers(caches: Any) -> bool:
    """True if any layer in ``caches`` is an active PagedKVCache."""
    return bool(_walk_paged_leases(caches))


def commit_prompt_cache(caches: Any, *, stream: Any = None) -> None:
    """Idempotently commit all paged leases in ``caches`` (no-op on dense)."""
    for lease in _walk_paged_leases(caches):
        lease.pool.commit_lease(lease, stream=stream)


def queue_release_prompt_cache(caches: Any) -> None:
    """Thread-safe release of paged leases in ``caches`` via pool.queue_release.

    Used from governor callbacks (_drop_held_stores) and worker threads so
    pool state is never mutated off the engine thread or re-entrantly.
    """
    for lease in _walk_paged_leases(caches):
        if lease.released:
            continue
        lease.released = True
        lease._leak_box[0] = True
        lease._finalizer.detach()
        lease.pool.queue_release(lease)


def prepare_paged_capacity(
    caches: Any, extra_rows: int, *, stream: Any = None
) -> None:
    """Ensure every paged lease in ``caches`` holds ``extra_rows`` more rows
    outside any droppable snapshot, moving and submitting via mx.async_eval
    if needed."""
    extra = max(0, int(extra_rows))
    if extra <= 0:
        return
    for lease in _walk_paged_leases(caches):
        if lease.admitted:
            need = lease.offset + extra
            if need > lease.capacity_rows:
                try:
                    lease.pool.ensure_capacity(lease, need, stream=stream)
                except PagePoolOutOfMemoryError:
                    _log.warning(
                        "[paged-kv] PagePool exhausted during prepare_paged_capacity; "
                        "falling back to dense KVCache"
                    )
                    for ref in list(lease._layers):
                        sib = ref()
                        if sib is not None and not sib._dense_fallback:
                            sib._switch_lease_to_dense()
                            break


@contextlib.contextmanager
def paged_no_grow(caches: Any) -> Iterator[None]:
    """Forbid pool growth/moves inside droppable speculative builds."""
    leases = _walk_paged_leases(caches)
    for lease in leases:
        lease.no_grow += 1
    try:
        yield
    finally:
        for lease in leases:
            lease.no_grow = max(0, lease.no_grow - 1)


def paged_caches_of(caches: Any) -> list[PagedKVCache]:
    """Return top-level active PagedKVCache layers in list order."""
    if not isinstance(caches, (list, tuple)):
        return []
    return [
        c for c in caches if isinstance(c, PagedKVCache) and not c._dense_fallback
    ]


def restore_disk_layers_to_paged(
    pool: PagePool,
    layer_keys: list[mx.array],
    layer_values: list[mx.array],
    prefix_len: int,
    *,
    chunk_tokens: int = 1024,
) -> list[PagedKVCache]:
    """Scatter disk-restored per-layer K/V into a fresh PagedKVCache stack in
    chunks (one-chunk transient) and commit."""
    n_layers = len(layer_keys)
    pool.ensure_num_layers(n_layers)
    lease = pool.create_lease()
    lease.set_admission_hint(prefix_len, 0)
    out = [PagedKVCache.create(pool, lease, i) for i in range(n_layers)]
    step = max(1, int(chunk_tokens))
    from gmlx.eval_guard import guard

    try:
        for start in range(0, int(prefix_len), step):
            end = min(int(prefix_len), start + step)
            outs: list[mx.array] = []
            for li in range(n_layers):
                k_chunk = mx.contiguous(layer_keys[li][..., start:end, :])
                v_chunk = mx.contiguous(layer_values[li][..., start:end, :])
                rk, rv = out[li].update_and_fetch(k_chunk, v_chunk)
                outs.append(rk)
                outs.append(rv)
            if outs:
                guard.eval(*outs, site="paged-disk-restore", owner="scratch")
        commit_prompt_cache(out)
    except BaseException:
        from gmlx.cache.kv_cache import release_prompt_cache

        release_prompt_cache(out)
        raise
    return out


def _read_cfg_int(cfg: Any, attr: str) -> int | None:
    if cfg is None:
        return None
    if isinstance(cfg, dict):
        v = cfg.get(attr)
    else:
        v = getattr(cfg, attr, None)
    if isinstance(v, bool):
        return None
    if isinstance(v, int) and v > 0:
        return v
    return None


def _resolve_model_context_length(model: Any, base_ctx: int) -> tuple[int, str]:
    """Resolve maximum context length and model_type across wrapper chains and
    nested VLM text_config / language_model.{config,args} objects."""
    ctx = int(base_ctx)
    model_type = ""
    candidates: list[Any] = []
    seen: set[int] = set()
    cur = model
    for _ in range(6):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        candidates.append(cur)
        lm = getattr(cur, "language_model", None)
        if lm is not None and id(lm) not in seen:
            seen.add(id(lm))
            candidates.append(lm)
        nxt = getattr(cur, "_model", None)
        if nxt is None:
            nxt = getattr(cur, "model", None)
        cur = nxt

    cfg_objs: list[Any] = []
    for obj in candidates:
        for attr in ("config", "args"):
            c = getattr(obj, attr, None)
            if c is None:
                continue
            cfg_objs.append(c)
            tc = c.get("text_config") if isinstance(c, dict) else getattr(c, "text_config", None)
            if tc is not None:
                cfg_objs.append(tc)

    for cfg in cfg_objs:
        if not model_type:
            mt = cfg.get("model_type") if isinstance(cfg, dict) else getattr(cfg, "model_type", None)
            if isinstance(mt, str) and mt:
                model_type = mt
        for attr in (
            "max_position_embeddings",
            "max_seq_len",
            "context_length",
            "n_ctx",
            "max_sequence_length",
        ):
            v = _read_cfg_int(cfg, attr)
            if v is not None:
                ctx = max(ctx, min(v, 1 << 20))
    if not model_type:
        model_type = type(model).__name__
    return ctx, model_type


_REQUIRED_KQ_POOL_OPS = (
    "KVStream",
    "KVPoolRef",
    "kv_append_strided",
    "kv_pool_view",
    "kv_pool_gather",
    "kv_pool_scatter",
    "kv_pool_copy_rows",
    "kv_pool_fill",
)


def kq_has_paged_pool_ops(kq_mod: Any = None) -> bool:
    """True when the installed mlx_kquant exposes all M1 paged KV pool ops."""
    if kq_mod is None:
        try:
            import mlx_kquant as kq_mod
        except ImportError:
            return False
    return all(hasattr(kq_mod, name) for name in _REQUIRED_KQ_POOL_OPS)


def build_page_pool_for_model(
    model: Any,
    *,
    apc_manager: Any = None,
    env: dict[str, Any] | None = None,
    context_length: int = 32768,
    kv_quant_active: bool = False,
) -> PagePool | None:
    """Construct and governor-register a PagePool for a served model when
    GMLX_KV_PAGED includes ``dense`` and kv quant is off (Q15a)."""
    if kv_quant_active or not paged_dense_enabled(env):
        return None
    if model is None:
        return None
    if not kq_has_paged_pool_ops():
        _log.warning(
            "[paged-kv] GMLX_KV_PAGED=dense requested, but installed mlx-kquant "
            "lacks paged pool ops (requires mlx-kquant>=0.7.3); falling back "
            "to dense KVCache"
        )
        return None

    # Estimate per-token bytes from boot_kv_costs or model block_costs.
    per_tok = 0.0
    try:
        from gmlx.serve.mem_preflight import block_costs, per_token_bytes

        costs = block_costs(model)
        if costs:
            per_tok = float(per_token_bytes(costs) or 0.0)
    except Exception:
        _log.debug("[paged-kv] block_costs probe skipped", exc_info=True)
    if per_tok <= 0.0:
        boot = getattr(model, "_kq_boot_kv_costs", None)
        if isinstance(boot, dict):
            per_tok = float(boot.get("per_token_bytes", 0.0) or 0.0)

    p = choose_page_size(per_tok)
    # Count full-attention layers from a cheap probe cache if available
    # (falling back to language_model on VLM wrappers).
    num_layers = 0
    from gmlx.cache.kv_cache import make_prompt_cache

    try:
        probe = make_prompt_cache(model)
        num_layers = sum(1 for c in probe if type(c) is KVCache)
    except Exception:
        _log.debug("[paged-kv] probe layer count skipped", exc_info=True)
    if num_layers == 0:
        lm = getattr(model, "language_model", None)
        if lm is not None:
            try:
                probe_lm = make_prompt_cache(lm)
                num_layers = sum(1 for c in probe_lm if type(c) is KVCache)
            except Exception:
                _log.debug("[paged-kv] lm probe layer count skipped", exc_info=True)

    base_ctx = max(p, int(context_length or 32768))
    ctx, model_type = _resolve_model_context_length(model, base_ctx)

    pool = PagePool(
        num_layers=num_layers,
        page_size=p,
        context_length=ctx,
        boot_per_token_bytes=per_tok,
        layout_sig=(model_type, p, num_layers),
        name=f"kvpool:{model_type}",
    )
    pool.register_governor()
    if apc_manager is not None:
        pool.register_evict_callback(
            lambda want: int(apc_manager.evict_bytes(want) or 0)
        )
        try:
            apc_manager.kv_pool = pool
        except Exception:  # noqa: S110 - manager may restrict attrs
            pass
    # Also wire L0 SpecPrefixCache eviction callback when present.
    spec_cache = getattr(model, "_spec_prefix_cache", None)
    if spec_cache is None and getattr(model, "language_model", None) is not None:
        spec_cache = getattr(model.language_model, "_spec_prefix_cache", None)
    if spec_cache is not None and callable(getattr(spec_cache, "evict_bytes", None)):
        pool.register_evict_callback(
            lambda want, sc=spec_cache: int(sc.evict_bytes(want) or 0)
        )
    return pool
