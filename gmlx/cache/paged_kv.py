"""PagedKVCache: single-row paged attention cache backed by PagePool.

Subclasses KVCache to preserve _BaseCache signatures and is_plain_kv_cache()
compatibility while storing K and V rows in a per-model PagePool. Single-run
rows append in place via kq.kv_append_strided and expose zero-copy slab views;
split rows fall back to kv_pool_scatter / kv_pool_gather until Milestone 3.
"""

from __future__ import annotations

import contextlib
import logging
import sys
from typing import Any, Iterator

import mlx.core as mx

from gmlx.cache.kv_cache import (
    KVCache,
    QuantizedKVCache,
    _BaseCache,
    _cascade_extend,
    _cascade_filter,
    _cascade_merge,
    create_causal_mask,
)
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

        # Split-row path: use M3 kv_pool_append + PagedKVView when pool SDPA
        # ops support this layer's shape/dtype AND the model supports PagedKVView
        # (zero gathers); otherwise use scatter + gather returning real arrays.
        if (
            pool.supports_paged_view
            and kq_has_paged_batch_ops(pool._kq)
            and not getattr(self, "kv_quant_unsupported", False)
            and int(streams[0].width) in (64, 128, 256, 512)
            and streams[0].width == streams[1].width
            and streams[0].heads == streams[1].heads
            and streams[0].dtype in (mx.float16, mx.bfloat16)
            and streams[1].dtype == streams[0].dtype
        ):
            from gmlx.cache.paged_sdpa import PagedKVView

            res = pool.append_leases_layer(
                [lease], self.layer_idx, [k_in, v_in], [prev], stream=cur_stream
            )
            object.__setattr__(self, "_split_deps", list(res))
            object.__setattr__(self, "_offset", new_off)
            pool.note_layer_appended(
                lease, new_off, prev_offset=prev, stream=cur_stream
            )
            return PagedKVView(self, "k"), PagedKVView(self, "v")  # type: ignore[return-value]

        # Scatter + gather fallback (small test head dims, f32, or pre-M3 kq).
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
        self.update_and_fetch(k_in, v_in)
        eval_arrs = self.pool_eval_arrays()
        if eval_arrs:
            mx.async_eval(*eval_arrs)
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
    def merge(cls, caches: list[Any]) -> Any:
        """Join single-row paged caches into an unpadded PagedBatchKVCache
        (zero-copy) when M3 kq batch pool ops are available and all rows share
        one PagePool and layer_idx; otherwise fall back to Q11(a) dense
        BatchKVCache copy submitted via mx.async_eval."""
        if (
            caches
            and all(
                isinstance(c, PagedKVCache)
                and not c._dense_fallback
                and not getattr(c, "kv_quant_unsupported", False)
                for c in caches
            )
            and len({id(c.pool) for c in caches}) == 1
            and len({c.layer_idx for c in caches}) == 1
            and caches[0].pool.supports_paged_view
            and kq_has_paged_batch_ops(caches[0].pool._kq)
        ):
            return PagedBatchKVCache.merge(caches)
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
    ) -> Any:
        if (
            rows
            and all(
                isinstance(r, PagedKVCache)
                and not r._dense_fallback
                and not getattr(r, "kv_quant_unsupported", False)
                for r in rows
            )
            and len({id(r.pool) for r in rows}) == 1
            and len({r.layer_idx for r in rows}) == 1
            and rows[0].pool.supports_paged_view
            and kq_has_paged_batch_ops(rows[0].pool._kq)
        ):
            for r, pl in zip(rows, prefix_lens):
                target = int(pl)
                if r.offset > target:
                    r.trim(r.offset - target)
                if not r.lease.admitted and len(rows) > 1:
                    r.lease.set_hit_route("batch")
            return PagedBatchKVCache.merge(rows)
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


class PagedBatchKVCache(_BaseCache):
    """Unpadded batched paged KV cache holding one PagedKVCache per batch row.

    Rows share one PagePool and never allocate left-padding buffers in slabs.
    Appends route through ``kq.kv_pool_append`` (single dispatch for all rows
    at their own per-row lengths) and return ``PagedKVView`` handles for
    ``kq.sdpa_decode_gqa_pool`` / ``kq.sdpa_fa_verify_pool``. At B == 1 on a
    single-run row with no query left-padding, ``update_and_fetch`` delegates
    directly to ``rows[0].update_and_fetch`` (``kv_append_strided`` + slab
    views) so drained 1-row batches keep 1.00x single-run parity.

    Shadow geometry (``_idx``, ``left_padding``, ``offset``, ``_row_ends``)
    tracks BatchKVCache's arithmetic so sibling non-paged layers (for example
    rotating windows or recurrent state) and cascade stamps stay aligned.
    """

    is_paged = True
    is_paged_batch = True
    holds_row_caches = True
    is_pooled = True
    _row_ends: list[int] | None = None
    _row_ends_armed = False

    def __init__(
        self,
        pool: PagePool,
        layer_idx: int,
        rows: list[PagedKVCache],
        *,
        left_padding: list[int] | None = None,
        template: Any = None,
    ) -> None:
        object.__setattr__(self, "pool", pool)
        object.__setattr__(self, "layer_idx", int(layer_idx))
        object.__setattr__(self, "rows", list(rows))
        object.__setattr__(self, "_right_padding", None)
        object.__setattr__(self, "_batch_deps", [])
        object.__setattr__(self, "_last_step_query_pads", None)
        object.__setattr__(self, "_last_step_len", 0)
        if template is not None:
            for k, v in vars(template).items():
                if k in (
                    "keys",
                    "values",
                    "offset",
                    "left_padding",
                    "_idx",
                    "_right_padding",
                    "_row_ends",
                    "_row_ends_armed",
                    "_kv_own",
                    "_kv_hw",
                ):
                    continue
                object.__setattr__(self, k, v)
        if left_padding is not None:
            pads = [int(p) for p in left_padding]
            has_content = any(r.offset > 0 for r in self.rows)
            q_pads = [0] * len(self.rows) if has_content else list(pads)
            idx = (
                max((r.offset + p for r, p in zip(self.rows, pads)), default=0)
                if has_content
                else 0
            )
        else:
            lens = [int(r.offset) for r in self.rows]
            idx = max(lens, default=0)
            pads = [idx - length for length in lens]
            q_pads = [0] * len(self.rows)
        object.__setattr__(self, "_pads", pads)
        object.__setattr__(self, "_query_left_pad", q_pads)
        object.__setattr__(self, "_idx", int(idx))
        object.__setattr__(
            self, "left_padding", mx.array(pads, dtype=mx.int32)
        )
        self._rebind_offset()

    def _rebind_offset(self) -> None:
        offs = [
            int(r.offset) - int(qp)
            for r, qp in zip(self.rows, self._query_left_pad)
        ]
        object.__setattr__(self, "_offset_arr", mx.array(offs, dtype=mx.int32))

    def _set_pads(self, pads: list[int]) -> None:
        p_list = [int(p) for p in pads]
        object.__setattr__(self, "_pads", p_list)
        object.__setattr__(
            self, "left_padding", mx.array(p_list, dtype=mx.int32)
        )

    def _set_row_ends(self, ends: list[int]) -> None:
        if ends:
            object.__setattr__(self, "_idx", max(int(e) for e in ends))
        if not ends or min(ends) == self._idx:
            self._clear_row_ends()
        else:
            object.__setattr__(self, "_row_ends", [int(e) for e in ends])

    def _clear_row_ends(self) -> None:
        self.__dict__.pop("_row_ends", None)

    def justify_rows(self) -> None:
        """Align shadow pads to physical row lengths and clear _row_ends
        without copying or moving any slab data."""
        ends = self._row_ends
        if ends is None:
            return
        new_pads = [max(0, self._idx - int(r.offset)) for r in self.rows]
        self._set_pads(new_pads)
        self._clear_row_ends()
        self._rebind_offset()

    @property
    def offset(self) -> mx.array:
        return object.__getattribute__(self, "_offset_arr")

    @offset.setter
    def offset(self, value: Any) -> None:
        raise TypeError("direct offset assignment is forbidden on PagedBatchKVCache")

    def restore_shadow_padding(
        self, original_offsets: mx.array | None, step_len: int
    ) -> "PagedBatchKVCache":
        """Sync shadow offset/left_padding after a per-row padded prefill loop
        without touching slabs or using forbidden direct setters."""
        if original_offsets is None:
            return self
        orig = [int(x) for x in original_offsets.tolist()]
        new_offs = [o + int(step_len) for o in orig]
        max_end = max((int(r.offset) for r in self.rows), default=0)
        new_idx = max(max_end, max((max(0, o) for o in new_offs), default=0))
        new_qpad = [max(0, -o) for o in new_offs]
        new_pads = [new_idx - o for o in new_offs]
        object.__setattr__(self, "_idx", int(new_idx))
        object.__setattr__(self, "_query_left_pad", new_qpad)
        self._set_pads(new_pads)
        self._rebind_offset()
        return self

    def row_cache(self, idx: int) -> PagedKVCache:
        """Direct zero-copy access to row ``idx``'s live PagedKVCache."""
        return self.rows[int(idx)]

    def row_lengths(self) -> list[int]:
        """Current physical token lengths of all rows in batch order."""
        return [int(r.offset) for r in self.rows]

    def shared_prefix_pages(self) -> int:
        """Number of leading physical page IDs identical across all live rows."""
        if len(self.rows) < 2:
            return 0
        if any(
            r._dense_fallback or not r.lease.admitted or not r.lease.pages
            for r in self.rows
        ):
            return 0
        min_pages = min(len(r.lease.pages) for r in self.rows)
        first = self.rows[0].lease.pages
        shared = 0
        for i in range(min_pages):
            pid = first[i]
            if all(r.lease.pages[i] == pid for r in self.rows[1:]):
                shared += 1
            else:
                break
        return shared

    def cascade_prefix_len(self) -> int:
        """Shared prefix token length from _gmlx_cascade metadata or shared pages."""
        info = getattr(self, "_gmlx_cascade", None)
        p_meta = int(info.get("P", 0)) if isinstance(info, dict) else 0
        p_phys = self.shared_prefix_pages() * self.pool.page_size
        return max(p_meta, p_phys)

    def _prepare_row_for_append(
        self, row_c: PagedKVCache, k_row: mx.array, v_row: mx.array, n: int, cur_stream: Any
    ) -> bool:
        """Bind, admit, CoW, and ensure capacity for one row. Returns False if
        the row fell back to dense."""
        if row_c._dense_fallback:
            return False
        if not row_c._bind_if_needed(k_row, v_row):
            return False
        pool = self.pool
        lease = row_c.lease
        prev = int(row_c.offset)
        new_off = prev + n
        try:
            if not lease.admitted:
                pool.admit_lease(lease, new_off, stream=cur_stream)
                if lease.offset != prev and prev == 0:
                    prev = lease.offset
                    object.__setattr__(row_c, "_offset", prev)
                    new_off = prev + n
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
                "[paged-kv] PagePool exhausted on batch row; falling back to dense KVCache"
            )
            row_c._switch_lease_to_dense()
            return False
        return True

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[Any, Any]:
        b_size = int(keys.shape[0])
        n = int(keys.shape[2])
        if b_size != len(self.rows):
            raise ValueError(
                f"PagedBatchKVCache batch size {b_size} does not match "
                f"rows ({len(self.rows)})"
            )
        cur_stream = mx.default_stream(mx.default_device())
        has_qpad = any(qp > 0 for qp in self._query_left_pad)

        # Fast path A: B == 1 unpadded single-run with no shadow left-padding or
        # row_ends keeps 1.00x single-run parity via kv_append_strided + slab views.
        if (
            b_size == 1
            and not has_qpad
            and self._pads[0] == 0
            and self._row_ends is None
        ):
            r0 = self.rows[0]
            object.__setattr__(self, "_last_step_query_pads", None)
            object.__setattr__(self, "_last_step_len", n)
            out_k, out_v = r0.update_and_fetch(keys, values)
            object.__setattr__(self, "_idx", int(self._idx) + n)
            self._rebind_offset()
            return out_k, out_v

        # Fast path B: all rows unpadded on query side -> single kq.kv_pool_append.
        if not has_qpad and kq_has_paged_batch_ops(self.pool._kq):
            object.__setattr__(self, "_last_step_query_pads", None)
            object.__setattr__(self, "_last_step_len", n)
            all_paged = True
            for b, row_c in enumerate(self.rows):
                if not self._prepare_row_for_append(
                    row_c, keys[b : b + 1], values[b : b + 1], n, cur_stream
                ):
                    all_paged = False
            if all_paged:
                streams = self.pool.layer_streams(self.layer_idx)
                assert streams is not None
                k_in = keys if keys.dtype == streams[0].dtype else keys.astype(streams[0].dtype)
                v_in = values if values.dtype == streams[1].dtype else values.astype(streams[1].dtype)
                prev_offsets = [int(r.offset) for r in self.rows]
                leases = [r.lease for r in self.rows]
                res = self.pool.append_leases_layer(
                    leases, self.layer_idx, [k_in, v_in], prev_offsets, stream=cur_stream
                )
                object.__setattr__(self, "_batch_deps", list(res))
                for r, prev in zip(self.rows, prev_offsets):
                    new_off = prev + n
                    object.__setattr__(r, "_offset", new_off)
                    r._invalidate_run_view()
                    self.pool.note_layer_appended(
                        r.lease, new_off, prev_offset=prev, stream=cur_stream
                    )
                object.__setattr__(self, "_idx", int(self._idx) + n)
                if self._row_ends is not None:
                    self._set_row_ends([e + n for e in self._row_ends])
                self._rebind_offset()
                from gmlx.cache.paged_sdpa import PagedKVView

                return PagedKVView(self, "k"), PagedKVView(self, "v")

        # Per-row path: cold left-padded prefill chunk (skip left-pad tokens)
        # or mixed dense-fallback rows.
        step_pads = [min(n, qp) for qp in self._query_left_pad]
        object.__setattr__(self, "_last_step_query_pads", step_pads if any(step_pads) else None)
        object.__setattr__(self, "_last_step_len", n)
        for b, row_c in enumerate(self.rows):
            skip = step_pads[b]
            self._query_left_pad[b] -= skip
            if skip < n:
                row_c.update_and_fetch(
                    keys[b : b + 1, :, skip:, :],
                    values[b : b + 1, :, skip:, :],
                )
        object.__setattr__(self, "_idx", int(self._idx) + n)
        if self._row_ends is not None:
            self._set_row_ends([e + n for e in self._row_ends])
        self._rebind_offset()
        # Defense-in-depth: if every row fell back to dense (for example an MLA
        # refusal on a raw pool without model metadata), return real padded K/V
        # arrays instead of PagedKVView.
        if self.rows and all(r._dense_fallback for r in self.rows):
            return self._materialize_padded_kv()
        from gmlx.cache.paged_sdpa import PagedKVView

        return PagedKVView(self, "k"), PagedKVView(self, "v")

    def prepare(
        self,
        *,
        left_padding: Any = None,
        lengths: Any = None,
        right_padding: Any = None,
    ) -> None:
        del lengths
        if left_padding is not None:
            if not self.empty():
                raise ValueError(
                    "Left padding can only be added to an empty PagedBatchKVCache"
                )
            lp = [int(p) for p in left_padding]
            self._set_pads([a + b for a, b in zip(self._pads, lp)])
            object.__setattr__(
                self,
                "_query_left_pad",
                [a + b for a, b in zip(self._query_left_pad, lp)],
            )
            self._rebind_offset()
        if right_padding is not None and max(right_padding) > 0:
            object.__setattr__(
                self, "_right_padding", mx.array(right_padding, dtype=mx.int32)
            )

    def finalize(self) -> None:
        rp = self._right_padding
        if rp is None:
            return
        if self.empty():
            object.__setattr__(self, "_right_padding", None)
            return
        rps = [int(x) for x in rp.tolist()]
        for row_c, trim_n in zip(self.rows, rps):
            if trim_n > 0:
                row_c.trim(trim_n)
        object.__setattr__(self, "_right_padding", None)
        if self._row_ends_armed:
            ends = self._row_ends or [self._idx] * len(self.rows)
            self._set_row_ends([e - p for e, p in zip(ends, rps)])
        elif len(self.rows) == 1 and self._query_left_pad[0] == 0:
            # Normalize a lone row so it stays unpadded for Fast Path A.
            object.__setattr__(self, "_idx", int(self.rows[0].offset))
            self._set_pads([0])
        else:
            self._set_pads([a + b for a, b in zip(self._pads, rps)])
        self._rebind_offset()

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        drop = min(int(self._idx), max(0, int(n)))
        if drop <= 0:
            return 0
        for row_c in self.rows:
            if row_c.offset > 0:
                row_c.trim(min(row_c.offset, drop))
        object.__setattr__(self, "_idx", int(self._idx) - drop)
        if self._row_ends is not None:
            self._set_row_ends([e - drop for e in self._row_ends])
        self._rebind_offset()
        return drop

    def commit(self, *, stream: Any = None) -> None:
        for row_c in self.rows:
            row_c.commit(stream=stream)

    def release(self) -> None:
        for row_c in self.rows:
            row_c.release()

    def make_mask(
        self, N: int, return_array: bool = False, **kwargs: Any
    ) -> Any:
        window = kwargs.get("window_size")
        unpadded = not any(p > 0 for p in self._pads)
        if (
            N == 1
            and not return_array
            and self._row_ends is None
            and self._right_padding is None
            and (window is None or self._idx < window)
            and unpadded
        ):
            return None
        mask = create_causal_mask(
            N, offset=self._idx, left_padding=self.left_padding, **kwargs
        )
        if not any(v is not None for v in kwargs.values()):
            from gmlx.cache.paged_sdpa import register_paged_mask

            register_paged_mask(mask)
            if N == 1 and self._row_ends is None:
                from gmlx.cache.attention import _register_starts

                _register_starts(mask, self.left_padding)
        return mask

    def filter(self, batch_indices: Any) -> None:
        kept = (
            [int(i) for i in batch_indices.tolist()]
            if isinstance(batch_indices, mx.array)
            else [int(i) for i in batch_indices]
        )
        keep_set = set(kept)
        for idx, row_c in enumerate(self.rows):
            if idx not in keep_set:
                row_c.release()
        ends = (
            [self._row_ends[i] for i in kept]
            if self._row_ends is not None
            else None
        )
        new_rows = [self.rows[i] for i in kept]
        new_pads = [self._pads[i] for i in kept]
        new_qpad = [self._query_left_pad[i] for i in kept]
        object.__setattr__(self, "rows", new_rows)
        object.__setattr__(self, "_query_left_pad", new_qpad)
        object.__setattr__(self, "_batch_deps", [])
        object.__setattr__(self, "_last_step_query_pads", None)
        if self._right_padding is not None:
            if kept:
                idx_mx = (
                    batch_indices
                    if isinstance(batch_indices, mx.array)
                    else mx.array(kept, dtype=mx.int32)
                )
                object.__setattr__(
                    self, "_right_padding", self._right_padding[idx_mx]
                )
            else:
                object.__setattr__(self, "_right_padding", None)
        if not kept:
            object.__setattr__(self, "_idx", 0)
            self._set_pads([])
            self._clear_row_ends()
            self._rebind_offset()
            _cascade_filter(self, batch_indices)
            return
        min_pad = min(new_pads)
        if min_pad > 0:
            new_pads = [p - min_pad for p in new_pads]
            object.__setattr__(self, "_idx", int(self._idx) - min_pad)
            if ends is not None:
                ends = [e - min_pad for e in ends]
        self._set_pads(new_pads)
        if ends is not None:
            self._set_row_ends(ends)
        self._rebind_offset()
        _cascade_filter(self, batch_indices)

    def extend(self, other: Any) -> None:
        if isinstance(other, PagedKVCache):
            other = PagedBatchKVCache.merge([other])
        if not isinstance(other, PagedBatchKVCache) or other.pool is not self.pool or other.layer_idx != self.layer_idx:
            # Ingesting a dense BatchKVCache inside single-layer extend() would
            # mint an independent RowLease per layer on multi-layer pools.
            if self.pool.num_layers > 1:
                raise TypeError(
                    "PagedBatchKVCache.extend cannot ingest a dense BatchKVCache "
                    "layer-by-layer on a multi-layer PagePool; convert the stack "
                    "to paged rows with a shared RowLease before extend()"
                )
            b_other = int(other.batch_size) if hasattr(other, "batch_size") else 0
            in_rows: list[PagedKVCache] = []
            for bi in range(b_other):
                ex = other.extract(bi)
                lease = self.pool.create_lease()
                lease.set_hit_route("batch")
                rc = PagedKVCache.create(self.pool, lease, self.layer_idx)
                if ex.keys is not None and ex.offset > 0:
                    rc.restore_dense_kv(ex.keys, ex.values, ex.offset)
                in_rows.append(rc)
            other_wrapped = PagedBatchKVCache(self.pool, self.layer_idx, in_rows)
            stamp = getattr(other, "_gmlx_cascade", None)
            if stamp is not None:
                other_wrapped._gmlx_cascade = stamp
            other = other_wrapped

        _cascade_extend(self, other)
        s_has = not self.empty()
        o_has = not other.empty()
        if not s_has and not o_has:
            self.rows.extend(other.rows)
            other.rows = []
            self._set_pads(self._pads + other._pads)
            object.__setattr__(
                self,
                "_query_left_pad",
                self._query_left_pad + other._query_left_pad,
            )
            self._rebind_offset()
            return

        max_idx = max(int(self._idx), int(other._idx))
        s_shift = max_idx - int(self._idx)
        o_shift = max_idx - int(other._idx)
        s_ends = self._row_ends if s_has else None
        o_ends = getattr(other, "_row_ends", None) if o_has else None
        ends: list[int] | None = None
        if s_ends is not None or o_ends is not None:
            ends = [
                e + s_shift for e in (s_ends or [int(self._idx)] * len(self.rows))
            ] + [
                e + o_shift for e in (o_ends or [int(other._idx)] * len(other.rows))
            ]

        new_pads = [p + s_shift for p in self._pads] + [
            p + o_shift for p in other._pads
        ]
        new_qpad = self._query_left_pad + other._query_left_pad
        self.rows.extend(other.rows)
        # Transfer row ownership cleanly so releasing ``other`` does not release moved rows.
        other.rows = []
        other._set_pads([])
        object.__setattr__(other, "_query_left_pad", [])
        object.__setattr__(other, "_idx", 0)
        other._rebind_offset()

        object.__setattr__(self, "_idx", int(max_idx))
        object.__setattr__(self, "_query_left_pad", new_qpad)
        self._set_pads(new_pads)
        if ends is not None:
            self._set_row_ends(ends)
        else:
            self._clear_row_ends()
        self._rebind_offset()

    @classmethod
    def merge(cls, caches: list[Any]) -> "PagedBatchKVCache":
        if not caches:
            raise ValueError("PagedBatchKVCache.merge requires at least one cache")
        first = caches[0]
        if not isinstance(first, PagedKVCache):
            raise TypeError(
                f"PagedBatchKVCache.merge expects PagedKVCache rows, got {type(first).__name__}"
            )
        batch = cls(first.pool, first.layer_idx, list(caches), template=first)
        # Preserve / merge _gmlx_cascade metadata across rows.
        stamps = [getattr(c, "_gmlx_cascade", None) for c in caches]
        if all(s is not None for s in stamps):
            merged_stamp = stamps[0]
            for st in stamps[1:]:
                merged_stamp = _cascade_merge(merged_stamp, st)
                if merged_stamp is None:
                    break
            if merged_stamp is not None:
                batch._gmlx_cascade = merged_stamp
        return batch

    def extract(self, idx: int) -> KVCache:
        return self.rows[int(idx)]._detached_dense_copy()

    def _row_view(self, idx: int) -> KVCache:
        return self.rows[int(idx)]._detached_dense_copy()

    def to_dense_batch(self) -> Any:
        """Materialize a detached dense BatchKVCache (submitted via mx.async_eval
        before any source lease release) preserving shadow padding, row_ends,
        and cascade metadata for mixed paged + dense batch joins."""
        from gmlx.cache.kv_cache import BatchKVCache

        dense = BatchKVCache(list(self._pads))
        k, v = self._materialize_padded_kv()
        dense.keys = k
        dense.values = v
        dense._idx = int(self._idx)
        dense.offset = mx.array(self.offset)
        if self._right_padding is not None:
            dense._right_padding = mx.array(self._right_padding)
        if self._row_ends_armed:
            dense._row_ends_armed = True
        if self._row_ends is not None:
            dense._set_row_ends(list(self._row_ends))
        stamp = getattr(self, "_gmlx_cascade", None)
        if stamp is not None:
            dense._gmlx_cascade = stamp
        return dense

    def _materialize_padded_kv(self) -> tuple[mx.array | None, mx.array | None]:
        """Materialize a dense left-padded [B, H, _idx, D] pair for external
        readers (for example _mtp_shared_kv_from_prompt_cache or tests)."""
        if self.empty() or self._idx <= 0:
            return None, None
        row_pairs: list[tuple[mx.array | None, mx.array | None]] = []
        sample_k: mx.array | None = None
        sample_v: mx.array | None = None
        for r in self.rows:
            rk, rv = r._read_kv_pair()
            row_pairs.append((rk, rv))
            if sample_k is None and rk is not None and rv is not None:
                sample_k, sample_v = rk, rv
        if sample_k is None or sample_v is None:
            return None, None
        b_size = len(self.rows)
        h = int(sample_k.shape[1])
        dk = int(sample_k.shape[3])
        dv = int(sample_v.shape[3])
        t = int(self._idx)
        keys = mx.zeros((b_size, h, t, dk), dtype=sample_k.dtype)
        vals = mx.zeros((b_size, h, t, dv), dtype=sample_v.dtype)
        for bi, (rk, rv) in enumerate(row_pairs):
            if rk is None or rv is None:
                continue
            rlen = int(rk.shape[2])
            if rlen <= 0:
                continue
            pad = int(self._pads[bi])
            end = min(t, pad + rlen)
            take = max(0, end - pad)
            if take > 0:
                keys[bi : bi + 1, :, pad:end, :] = rk[:, :, :take, :]
                vals[bi : bi + 1, :, pad:end, :] = rv[:, :, :take, :]
        mx.async_eval(keys, vals)
        return keys, vals

    @property
    def keys(self) -> mx.array | None:
        return self._materialize_padded_kv()[0]

    @keys.setter
    def keys(self, value: Any) -> None:
        raise TypeError("direct keys assignment is forbidden on PagedBatchKVCache")

    @property
    def values(self) -> mx.array | None:
        return self._materialize_padded_kv()[1]

    @values.setter
    def values(self, value: Any) -> None:
        raise TypeError("direct values assignment is forbidden on PagedBatchKVCache")

    @property
    def state(self) -> tuple[mx.array | None, mx.array | None, mx.array, mx.array]:
        k, v = self._materialize_padded_kv()
        return k, v, self.offset, self.left_padding

    @state.setter
    def state(self, value: Any) -> None:
        raise TypeError("direct state assignment is forbidden on PagedBatchKVCache")

    def pool_eval_arrays(self) -> list[mx.array]:
        out: list[mx.array] = [
            a for a in self._batch_deps if isinstance(a, mx.array)
        ]
        for r in self.rows:
            out.extend(r.pool_eval_arrays())
        return out

    def lazy_arrays(self) -> list[mx.array]:
        return self.pool_eval_arrays()

    def size(self) -> int:
        return int(self._idx)

    def empty(self) -> bool:
        return not self.rows or all(r.offset <= 0 for r in self.rows)

    @property
    def batch_size(self) -> int:
        return len(self.rows)

    def is_single_row(self) -> bool:
        return len(self.rows) == 1

    @property
    def nbytes(self) -> int:
        return sum(int(r.nbytes) for r in self.rows)

    def admit_bytes(self) -> tuple[float, int, float]:
        """Price unpadded real tokens across all rows without double-counting
        shared physical pages."""
        total_tok = sum(int(r.offset) for r in self.rows)
        if total_tok <= 0:
            return 0.0, 0, 0.0
        total_bytes = sum(int(r.nbytes) for r in self.rows)
        if total_bytes <= 0:
            return 0.0, 0, 0.0
        return total_bytes / total_tok, total_tok, 0.0

    def snapshot_cursor(self) -> dict[str, Any]:
        # Unconditionally save ext.slabs[layer_idx] because Fast Path B calls
        # kv_pool_append -> update_layer_slabs even on single_run=True rows.
        layer_slabs = [
            (i, ext.slabs[self.layer_idx])
            for i, ext in enumerate(self.pool._extents)
            if ext is not None and self.layer_idx < len(ext.slabs)
        ]
        return {
            "rows": [r.snapshot_cursor() for r in self.rows],
            "idx": int(self._idx),
            "pads": list(self._pads),
            "query_left_pad": list(self._query_left_pad),
            "row_ends": list(self._row_ends) if self._row_ends is not None else None,
            "right_padding": self._right_padding,
            "batch_deps": list(self._batch_deps),
            "layer_slabs": layer_slabs,
        }

    def restore_cursor(self, snap: dict[str, Any]) -> None:
        for r, rsnap in zip(self.rows, snap["rows"]):
            r.restore_cursor(rsnap)
        for i, old_slab in snap.get("layer_slabs") or ():
            ext = self.pool._extents[i]
            if ext is not None and self.layer_idx < len(ext.slabs):
                ext.slabs[self.layer_idx] = old_slab
        object.__setattr__(self, "_idx", int(snap["idx"]))
        object.__setattr__(self, "_query_left_pad", list(snap["query_left_pad"]))
        self._set_pads(list(snap["pads"]))
        re = snap.get("row_ends")
        if re is not None:
            self._set_row_ends(re)
        else:
            self._clear_row_ends()
        object.__setattr__(self, "_right_padding", snap.get("right_padding"))
        object.__setattr__(self, "_batch_deps", list(snap.get("batch_deps") or ()))
        self._rebind_offset()

    def __reduce__(self):
        raise TypeError("PagedBatchKVCache cannot be pickled")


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
                out[li].update_and_fetch(k_chunk, v_chunk)
                outs.extend(out[li].pool_eval_arrays())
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

_REQUIRED_KQ_BATCH_POOL_OPS = (
    "kv_pool_append",
    "sdpa_decode_gqa_pool",
    "sdpa_fa_verify_pool",
)


def kq_has_paged_pool_ops(kq_mod: Any = None) -> bool:
    """True when the installed mlx_kquant exposes all M1 paged KV pool ops."""
    if kq_mod is None:
        try:
            import mlx_kquant as kq_mod
        except ImportError:
            return False
    return all(hasattr(kq_mod, name) for name in _REQUIRED_KQ_POOL_OPS)


def kq_has_paged_batch_ops(kq_mod: Any = None) -> bool:
    """True when the installed mlx_kquant exposes all M1 + M3 paged KV pool ops."""
    if kq_mod is None:
        try:
            import mlx_kquant as kq_mod
        except ImportError:
            return False
    return kq_has_paged_pool_ops(kq_mod) and all(
        hasattr(kq_mod, name) for name in _REQUIRED_KQ_BATCH_POOL_OPS
    )


def ingest_dense_stack_for_paged_batch(
    paged_stack: list[Any], dense_stack: list[Any]
) -> list[Any] | None:
    """Ingest incoming dense BatchKVCache / KVCache rows into a PagePool with
    one shared RowLease per incoming row across all paged layers so a dense
    row joining an active PagedBatchKVCache does not force copying the entire
    live paged batch to dense. Returns a replacement ``dense_stack`` (with
    paged layers converted to PagedBatchKVCache) or None on OOM / mismatch."""
    from .kv_cache import BatchKVCache, KVCache

    if not paged_stack or not dense_stack or len(paged_stack) != len(dense_stack):
        return None
    paged_indices: list[int] = []
    pool: PagePool | None = None
    b_in: int | None = None
    for i, (ca, cb) in enumerate(zip(paged_stack, dense_stack)):
        ca_is_paged = (
            getattr(ca, "is_paged_batch", False)
            or (
                getattr(ca, "is_paged", False)
                and not getattr(ca, "_dense_fallback", False)
            )
        ) and not getattr(ca, "kv_quant_unsupported", False)
        if not ca_is_paged or getattr(cb, "is_paged_batch", False):
            continue
        if getattr(cb, "is_paged", False) and not getattr(cb, "_dense_fallback", False):
            # Single-row PagedKVCache will promote via merge() zero-copy.
            continue
        if pool is None:
            pool = ca.pool
        elif ca.pool is not pool:
            return None
        if not pool.supports_paged_view or not kq_has_paged_batch_ops(pool._kq):
            return None
        is_dense_batch = type(cb) is BatchKVCache
        is_dense_single = type(cb) is KVCache or (
            getattr(cb, "is_paged", False) and getattr(cb, "_dense_fallback", False)
        )
        if not (is_dense_batch or is_dense_single):
            return None
        b_cur = int(cb.batch_size) if is_dense_batch else 1
        if b_in is None:
            b_in = b_cur
        elif b_cur != b_in:
            return None
        paged_indices.append(i)

    if not paged_indices or pool is None or not b_in:
        return None

    leases = [pool.create_lease() for _ in range(b_in)]
    for lease in leases:
        lease.set_hit_route("batch")
    out = list(dense_stack)
    try:
        for i in paged_indices:
            ca = paged_stack[i]
            cb = dense_stack[i]
            li = int(ca.layer_idx)
            in_rows: list[PagedKVCache] = []
            for bi in range(b_in):
                ex = cb.extract(bi) if type(cb) is BatchKVCache else cb
                rc = PagedKVCache.create(pool, leases[bi], li)
                if ex.keys is not None and int(ex.offset) > 0:
                    rc.restore_dense_kv(ex.keys, ex.values, int(ex.offset))
                    if rc._dense_fallback:
                        raise PagePoolOutOfMemoryError(
                            "PagePool exhausted while ingesting dense row"
                        )
                in_rows.append(rc)
            lp_raw = getattr(cb, "left_padding", None)
            lp = (
                [int(x) for x in lp_raw.tolist()]
                if isinstance(lp_raw, mx.array)
                else None
            )
            wrapped = PagedBatchKVCache(pool, li, in_rows, left_padding=lp)
            rp = getattr(cb, "_right_padding", None)
            if rp is not None:
                wrapped._right_padding = mx.array(rp, dtype=mx.int32)
            if getattr(cb, "_row_ends_armed", False):
                wrapped._row_ends_armed = True
            re_in = getattr(cb, "_row_ends", None)
            if re_in is not None:
                wrapped._set_row_ends(list(re_in))
                wrapped._rebind_offset()
            stamp = getattr(cb, "_gmlx_cascade", None)
            if stamp is not None:
                wrapped._gmlx_cascade = stamp
            out[i] = wrapped
        return out
    except PagePoolOutOfMemoryError:
        for lease in leases:
            lease.release()
        return None
    except BaseException:
        for lease in leases:
            lease.release()
        raise


def _walk_model_candidates(model: Any) -> list[Any]:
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
    return candidates


def model_is_mla(model: Any) -> bool:
    """True when ``model`` uses MLA / compressed latent KV (refused whole-model
    until Milestone 6 rather than failing layer-by-layer on first append)."""
    if model is None:
        return False
    for obj in _walk_model_candidates(model):
        for attr in ("config", "args"):
            cfg = getattr(obj, attr, None)
            if cfg is None:
                continue
            cfgs = [cfg]
            tc = (
                cfg.get("text_config")
                if isinstance(cfg, dict)
                else getattr(cfg, "text_config", None)
            )
            if tc is not None:
                cfgs.append(tc)
            for c in cfgs:
                for key in ("kv_lora_rank", "compress_ratios"):
                    val = c.get(key) if isinstance(c, dict) else getattr(c, key, None)
                    if val:
                        return True
    try:
        from gmlx.cache.kv_policy import _layer_attentions

        lm = getattr(model, "language_model", model)
        for attn in _layer_attentions(lm):
            if hasattr(attn, "kv_a_proj_with_mqa") or hasattr(attn, "kv_a_layernorm"):
                return True
    except Exception:
        _log.debug("[paged-kv] MLA layer probe skipped", exc_info=True)
    return False


def attn_class_supports_paged_view(cls: type) -> bool:
    """True when attention class ``cls`` routes through paged-aware SDPA.

    Owned and fused attention classes declare ``reads_paged_kv`` explicitly
    (matching ``reads_quantized_kv`` in ``kv_policy.py``). Vendored classes
    without the attribute are checked by their module's patched
    ``scaled_dot_product_attention`` binding.
    """
    flag = getattr(cls, "reads_paged_kv", None)
    if flag is not None:
        return bool(flag)
    mod_name = getattr(cls, "__module__", "") or ""
    mod = sys.modules.get(mod_name)
    sdpa_fn = (
        getattr(mod, "scaled_dot_product_attention", None)
        if mod is not None
        else None
    )
    return (
        sdpa_fn is not None
        and sdpa_fn is not mx.fast.scaled_dot_product_attention
    )


_attn_class_supports_paged_view = attn_class_supports_paged_view


def model_supports_paged_view(model: Any) -> bool:
    """True when every attention layer of ``model`` routes through paged-aware
    SDPA and can consume ``PagedKVView`` (False for MLA models and models that
    score attention manually such as gemma2 softcap or inkling2)."""
    if model is None:
        return True
    if model_is_mla(model):
        return False
    try:
        from gmlx.cache.kv_policy import _layer_attentions, attention_softcap

        if attention_softcap(model):
            return False
        lm = getattr(model, "language_model", model)
        attns = list(_layer_attentions(lm))
        if not attns:
            return True
        for attn in attns:
            if getattr(attn, "attn_logit_softcapping", None):
                return False
            if not _attn_class_supports_paged_view(type(attn)):
                return False
    except Exception:
        return False
    return True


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
    if model_is_mla(model):
        _log.info(
            "[paged-kv] skipping PagePool for MLA model %s (dense paging covers full-attention K/V only)",
            type(model).__name__,
        )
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
    supports_view = model_supports_paged_view(model)
    if not supports_view:
        _log.info(
            "[paged-kv] %s attention does not read PagedKVView; batches stay dense BatchKVCache",
            model_type,
        )

    pool = PagePool(
        num_layers=num_layers,
        page_size=p,
        context_length=ctx,
        boot_per_token_bytes=per_tok,
        layout_sig=(model_type, p, num_layers),
        name=f"kvpool:{model_type}",
        supports_paged_view=supports_view,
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
