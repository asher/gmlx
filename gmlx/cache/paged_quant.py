"""Paged uniform affine quantized KV caches backed by PagePool.

``PagedQuantizedKVCache`` and ``PagedBatchQuantizedKVCache`` store 6 streams
per layer (``k_wire, k_scales, k_biases, v_wire, v_scales, v_biases``, all
``tokens_per_row = 1``) inside the model's dense ``PagePool``, sharing one
``RowLease`` with sibling layers (including any held-fp16 ``PagedKVCache``
last layer on the same pool).

Single-run rows append in place via ``kq.kv_append_strided`` and return the
native 3-tuple slab views ``((kw, ks, kb), (vw, vs, vb))`` so ``attention.py``
dispatches directly to ``kq.sdpa_decode_gqa`` at 1.00x single-run parity.
Split rows and multi-row batches return ``PagedKVView`` and dispatch through
``paged_attention`` (6-stream ``kq.sdpa_decode_gqa_pool`` for 8-bit group-64
decode/narrow verify, or exact per-row dequantize fallback for prefill and
non-(8, 64) widths).
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

import mlx.core as mx

from gmlx.cache.kv_cache import (
    BatchQuantizedKVCache,
    QuantizedKVCache,
    _BaseCache,
    _cascade_extend,
    _cascade_filter,
    _cascade_merge,
    _dequantize_uniform,
    create_causal_mask,
    is_plain_kv_cache,
)
from gmlx.cache.page_pool import (
    LayerPageSpan,
    PagePool,
    PageSpan,
    RowLease,
    owned_copy,
)
from gmlx.cache.paged_base import (
    PagedCacheBase,
    PagedRowBatchBase,
    attach_or_eval_deps,
    effective_row_offset as _effective_row_offset,
    merge_template_flags,
)

_log = logging.getLogger(__name__)


def _quant_shape_refusal(
    keys: mx.array, values: mx.array, group_size: int, bits: int
) -> bool:
    """True when (keys, values) cannot be stored as a 6-stream affine quantized
    paged layer (wrong ndim, B != 1, head/width mismatch, or unaligned dims)."""
    if keys.ndim != 4 or values.ndim != 4:
        return True
    if int(keys.shape[0]) != 1 or int(values.shape[0]) != 1:
        return True
    if int(keys.shape[1]) != int(values.shape[1]):
        return True
    d = int(keys.shape[-1])
    if d != int(values.shape[-1]) or d <= 0:
        return True
    if d % int(group_size) != 0 or (d * int(bits)) % 32 != 0:
        return True
    return False


class PagedQuantizedKVCache(PagedCacheBase, QuantizedKVCache):
    """Single-row paged affine quantized KV cache sharing a RowLease with
    sibling layers on ``dense_pool``."""

    is_plain_kv = False
    is_paged_quant = True
    kv_quant_scheme = "uniform"
    _kv_routed = True
    _kv_grid = False
    layer_idx: int

    def __new__(cls, *args: Any, **kwargs: Any):
        # Generic ``type(c)(...)`` without a pool returns a dense QuantizedKVCache.
        if (not args and "pool" not in kwargs) or (
            args and not isinstance(args[0], PagePool)
        ):
            return QuantizedKVCache(*args, **kwargs)
        return super().__new__(cls)

    @classmethod
    def from_state(cls, state, meta_state):
        obj = QuantizedKVCache()
        keys, values = state
        if keys is not None and values is not None:
            obj.keys = tuple(owned_copy(a) for a in keys)
            obj.values = tuple(owned_copy(a) for a in values)
            mx.async_eval(*obj.keys, *obj.values)
        obj.meta_state = meta_state
        return obj

    def __init__(
        self,
        pool: PagePool,
        lease: RowLease,
        layer_idx: int,
        *,
        group_size: int = 64,
        bits: int = 8,
        template: Any = None,
    ) -> None:
        object.__setattr__(self, "group_size", int(group_size))
        object.__setattr__(self, "bits", int(bits))
        object.__setattr__(self, "_run_views", None)
        self._init_paged_base(pool, lease, layer_idx, template=template)

    @classmethod
    def create(
        cls,
        pool: PagePool,
        lease: RowLease,
        layer_idx: int,
        *,
        group_size: int = 64,
        bits: int = 8,
        template: Any = None,
    ) -> "PagedQuantizedKVCache":
        return cls(
            pool,
            lease,
            layer_idx,
            group_size=group_size,
            bits=bits,
            template=template,
        )

    def _run_view_arrays(self) -> tuple[mx.array, ...]:
        rv = object.__getattribute__(self, "_run_views")
        if rv is None:
            return ()
        return tuple(a for a in rv if isinstance(a, mx.array))

    def _clear_run_views(self) -> None:
        object.__setattr__(self, "_run_views", None)
        object.__setattr__(self, "_run_version", -1)

    def _cursor_extra_state(self) -> dict[str, Any]:
        return {"run_views": object.__getattribute__(self, "_run_views")}

    def _restore_cursor_extra_state(self, snap: dict[str, Any]) -> None:
        object.__setattr__(self, "_run_views", snap.get("run_views"))

    def _ensure_run_views(self) -> tuple[mx.array, ...]:
        lease: RowLease = self._lease
        rv = object.__getattribute__(self, "_run_views")
        ver = object.__getattribute__(self, "_run_version")
        if rv is None or ver != lease.layout_version:
            rv = self._pool.run_views_for_layer(lease, self.layer_idx)
            if len(rv) != 6:
                raise RuntimeError(
                    f"PagedQuantizedKVCache expected 6 stream views, got {len(rv)}"
                )
            object.__setattr__(self, "_run_views", rv)
            object.__setattr__(self, "_run_version", lease.layout_version)
        return rv

    def _bind_if_needed(
        self,
        k_q: tuple[mx.array, mx.array, mx.array],
        v_q: tuple[mx.array, mx.array, mx.array],
    ) -> None:
        pool: PagePool = self._pool
        existing = pool.layer_streams(self.layer_idx)
        if existing is not None:
            if len(existing) != 6:
                raise ValueError(
                    f"PagedQuantizedKVCache layer {self.layer_idx} expected 6 "
                    f"streams, got {len(existing)}"
                )
            return
        if self._lease.no_grow > 0:
            raise RuntimeError(
                "paged_no_grow violation: cannot bind layer inside "
                "droppable graph build"
            )
        kq = pool._kq
        xs = (*k_q, *v_q)
        streams = [
            kq.KVStream(int(a.shape[1]), int(a.shape[3]), 1, a.dtype)
            for a in xs
        ]
        try:
            pool.bind_layer(self.layer_idx, streams)
        except ValueError:
            if pool.layer_streams(self.layer_idx) is None:
                pool.refuse_layer(self.layer_idx)
            raise

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[Any, Any]:
        if _quant_shape_refusal(keys, values, self.group_size, self.bits):
            if (
                keys.ndim == 4
                and values.ndim == 4
                and int(keys.shape[0]) == 1
                and int(values.shape[0]) == 1
                and self._pool.layer_streams(self.layer_idx) is None
            ):
                self._pool.refuse_layer(self.layer_idx)
            raise ValueError(
                f"PagedQuantizedKVCache layer {self.layer_idx} incompatible with "
                f"K {tuple(keys.shape)} / V {tuple(values.shape)} "
                f"(bits={self.bits}, group_size={self.group_size}); "
                "route to dense QuantizedKVCache up front"
            )

        n = int(keys.shape[2])
        if n <= 0:
            kt, vt = self._read_kv_tuples()
            if kt is not None and vt is not None:
                return kt, vt
            q_k = tuple(mx.quantize(keys, group_size=self.group_size, bits=self.bits))
            q_v = tuple(mx.quantize(values, group_size=self.group_size, bits=self.bits))
            return q_k, q_v

        k_q = tuple(mx.quantize(keys, group_size=self.group_size, bits=self.bits))
        v_q = tuple(mx.quantize(values, group_size=self.group_size, bits=self.bits))
        self._bind_if_needed(k_q, v_q)

        pool: PagePool = self._pool
        lease: RowLease = self._lease
        cur_stream = mx.default_stream(mx.default_device())
        prev = self._prepare_admit_and_grow(n, cur_stream=cur_stream)
        new_off = prev + n

        streams = pool.layer_streams(self.layer_idx)
        assert streams is not None and len(streams) == 6
        raw_xs = (*k_q, *v_q)
        xs = [
            x if x.dtype == st.dtype else x.astype(st.dtype)
            for x, st in zip(raw_xs, streams)
        ]
        extra = self._pop_extra_deps()
        if extra:
            if lease.single_run:
                xs = [mx.depends(x, extra) for x in xs]
            else:
                xs[0] = mx.depends(xs[0], extra)

        if lease.single_run:
            views = self._ensure_run_views()
            object.__getattribute__(self, "_split_deps").clear()
            kq = pool._kq
            new_views = tuple(
                kq.kv_append_strided(views[i], xs[i], prev) for i in range(6)
            )
            object.__setattr__(self, "_run_views", new_views)
            pool.note_slab_write(
                self.layer_idx,
                lease.extent_id,
                new_views,
                lease_id=lease._holder_key,
            )
            object.__setattr__(self, "_offset", new_off)
            pool.note_layer_appended(
                lease,
                new_off,
                prev_offset=prev,
                stream=cur_stream,
                layer_idx=self.layer_idx,
            )
            k_out = (
                new_views[0][..., :new_off, :],
                new_views[1][..., :new_off, :],
                new_views[2][..., :new_off, :],
            )
            v_out = (
                new_views[3][..., :new_off, :],
                new_views[4][..., :new_off, :],
                new_views[5][..., :new_off, :],
            )
            return k_out, v_out

        # Split-row path: use kv_pool_append + PagedKVView when 6-stream kv8
        # pool SDPA supports this geometry; else scatter + gather.
        from gmlx.cache.paged_kv import kq_has_paged_batch_ops

        head_dim = int(streams[1].width) * int(self.group_size)
        if (
            pool.supports_paged_view
            and kq_has_paged_batch_ops(pool._kq)
            and not getattr(self, "kv_quant_unsupported", False)
            and self.bits == 8
            and self.group_size == 64
            and head_dim in (64, 128, 256, 512)
            and streams[0].dtype == mx.uint32
            and streams[3].dtype == mx.uint32
            and streams[1].dtype in (mx.float16, mx.bfloat16)
            and streams[4].dtype == streams[1].dtype
        ):
            from gmlx.cache.paged_sdpa import PagedKVView

            res = pool.append_leases_layer(
                [lease], self.layer_idx, xs, [prev], stream=cur_stream
            )
            object.__setattr__(self, "_split_deps", list(res))
            object.__setattr__(self, "_offset", new_off)
            pool.note_layer_appended(
                lease,
                new_off,
                prev_offset=prev,
                stream=cur_stream,
                layer_idx=self.layer_idx,
            )
            return PagedKVView(self, "k"), PagedKVView(self, "v")

        res = pool.scatter_lease_layer(
            lease, self.layer_idx, xs, prev, stream=cur_stream
        )
        object.__setattr__(self, "_split_deps", list(res))
        object.__setattr__(self, "_offset", new_off)
        pool.note_layer_appended(
            lease,
            new_off,
            prev_offset=prev,
            stream=cur_stream,
            layer_idx=self.layer_idx,
        )
        parts = pool.gather_lease_layer(lease, self.layer_idx, 0, new_off)
        return (parts[0], parts[1], parts[2]), (parts[3], parts[4], parts[5])

    # ---- Properties & raising setters ---------------------------------------

    def _read_kv_tuples(
        self,
    ) -> tuple[
        tuple[mx.array, mx.array, mx.array] | None,
        tuple[mx.array, mx.array, mx.array] | None,
    ]:
        off = int(object.__getattribute__(self, "_offset"))
        if off <= 0 or self._pool.layer_streams(self.layer_idx) is None:
            return None, None
        lease: RowLease = self._lease
        if not lease.admitted:
            take = min(off, int(lease.pending_len))
            if take <= 0:
                return None, None
            if lease.pending_span is not None:
                parts = self._pool.gather_pages_layer(
                    self.layer_idx, lease.pending_span.pages, 0, take
                )
                return (parts[0], parts[1], parts[2]), (parts[3], parts[4], parts[5])
            if lease.pending_blocks is not None:
                parts = self._pool.gather_blocks_layer(
                    self.layer_idx, lease.pending_blocks, take
                )
                return (parts[0], parts[1], parts[2]), (parts[3], parts[4], parts[5])
            return None, None
        if lease.single_run:
            views = self._ensure_run_views()
            return (
                (views[0][..., :off, :], views[1][..., :off, :], views[2][..., :off, :]),
                (views[3][..., :off, :], views[4][..., :off, :], views[5][..., :off, :]),
            )
        parts = self._pool.gather_lease_layer(lease, self.layer_idx, 0, off)
        return (parts[0], parts[1], parts[2]), (parts[3], parts[4], parts[5])

    @property
    def keys(self) -> tuple[mx.array, mx.array, mx.array] | None:
        return self._read_kv_tuples()[0]

    @keys.setter
    def keys(self, value: Any) -> None:
        raise TypeError(
            "foreign keys assignment is forbidden on PagedQuantizedKVCache"
        )

    @property
    def values(self) -> tuple[mx.array, mx.array, mx.array] | None:
        return self._read_kv_tuples()[1]

    @values.setter
    def values(self, value: Any) -> None:
        raise TypeError(
            "foreign values assignment is forbidden on PagedQuantizedKVCache"
        )

    @property
    def state(self) -> tuple[Any, Any]:
        return self._read_kv_tuples()

    @state.setter
    def state(self, v: Any) -> None:
        raise TypeError(
            "direct state assignment is forbidden on PagedQuantizedKVCache"
        )

    @property
    def meta_state(self) -> tuple[str, str, str]:
        return (str(self.offset), str(self.group_size), str(self.bits))

    @meta_state.setter
    def meta_state(self, v: Any) -> None:
        off, gs, bits = map(int, v)
        if gs != self.group_size or bits != self.bits:
            raise ValueError(
                f"PagedQuantizedKVCache meta_state ({gs}, {bits}) != "
                f"({self.group_size}, {self.bits})"
            )
        if off != self.offset:
            raise TypeError(
                "direct meta_state offset change is forbidden on PagedQuantizedKVCache"
            )

    def set_pending_span(self, span: PageSpan, match_len: int) -> None:
        """Attach a zero-copy pending span hit to this unadmitted layer/lease."""
        self._set_pending_span_core(span, match_len)

    def set_pending_blocks(
        self, blocks: Sequence[Any], match_len: int
    ) -> None:
        """Attach zero-copy pending PagedBlockHandles to this unadmitted layer/lease."""
        self._set_pending_blocks_core(blocks, match_len)

    # ---- APC / L0 / Disk restore & detached dense conversions ---------------

    def dequantize_for_apc(self):
        off = self.offset
        if off <= 0 or self._pool.layer_streams(self.layer_idx) is None:
            return None, None
        kt, vt = self._read_kv_tuples()
        if kt is None or vt is None:
            return None, None
        dk, dv = _dequantize_uniform(kt, vt, off, self.group_size, self.bits)
        pending = self._pending_dense_deps()
        if pending:
            dk = mx.depends(dk, pending)
            dv = mx.depends(dv, pending)
        mx.async_eval(dk, dv)
        return dk, dv

    def _detached_dense_copy(self, *, eval_now: bool = True) -> QuantizedKVCache:
        """Materialize a detached dense QuantizedKVCache, submitting the copy
        via mx.async_eval before any source lease release."""
        self.sync_pending_offset()
        off = self.offset
        out = self._finalize_dense_copy(
            QuantizedKVCache(group_size=self.group_size, bits=self.bits)
        )
        if off <= 0:
            return self._attach_pending_deps_to_dense(out, eval_now=eval_now)
        kt, vt = self._read_kv_tuples()
        if kt is None or vt is None:
            return self._attach_pending_deps_to_dense(out, eval_now=eval_now)
        out.keys = tuple(owned_copy(a[..., :off, :]) for a in kt)
        out.values = tuple(owned_copy(a[..., :off, :]) for a in vt)
        out.offset = off
        self._attach_pending_deps_to_dense(out, eval_now=False)
        if eval_now:
            mx.async_eval(*out.keys, *out.values)
        return out

    def restore_quantized_kv(
        self,
        keys: tuple[mx.array, mx.array, mx.array],
        values: tuple[mx.array, mx.array, mx.array],
        offset: int,
    ) -> None:
        """Restore packed 6-stream quantized K/V directly into PagePool.

        Multi-layer restores must iterate in ascending layer order (0..L-1) so
        a reset triggered by a trimmed-to-0 layer runs before higher layers are
        populated rather than wiping them afterward.
        """
        off = int(offset)
        pool: PagePool = self._pool
        lease: RowLease = self._lease
        self._prepare_dense_restore_siblings()
        if off <= 0:
            object.__setattr__(self, "_offset", 0)
            return
        k_q = tuple(a[..., :off, :] for a in keys)
        v_q = tuple(a[..., :off, :] for a in values)
        self._bind_if_needed(k_q, v_q)
        cur_stream = mx.default_stream(mx.default_device())
        if not lease.admitted:
            pool.admit_lease(
                lease, max(off, int(lease.pending_len)), stream=cur_stream
            )
        need_rows = max(
            off, int(lease.offset), lease.max_live_sibling_offset()
        )
        is_rollback = bool(lease.trimmed and 0 < lease.max_written)
        if is_rollback or pool.would_overwrite_shared(lease, 0, off):
            pool.ensure_capacity(
                lease,
                need_rows,
                stream=cur_stream,
                for_rollback=is_rollback,
                force_move=True,
            )
        elif need_rows > lease.capacity_rows:
            pool.ensure_capacity(lease, need_rows, stream=cur_stream)
        streams = pool.layer_streams(self.layer_idx)
        assert streams is not None and len(streams) == 6
        raw_xs = (*k_q, *v_q)
        xs = [
            x if x.dtype == st.dtype else x.astype(st.dtype)
            for x, st in zip(raw_xs, streams)
        ]
        extra = self._pop_extra_deps()
        if extra:
            if lease.single_run:
                xs = [mx.depends(x, extra) for x in xs]
            else:
                xs[0] = mx.depends(xs[0], extra)
        if lease.single_run:
            views = self._ensure_run_views()
            object.__getattribute__(self, "_split_deps").clear()
            kq = pool._kq
            new_views = tuple(
                kq.kv_append_strided(views[i], xs[i], 0) for i in range(6)
            )
            object.__setattr__(self, "_run_views", new_views)
            pool.note_slab_write(
                self.layer_idx,
                lease.extent_id,
                new_views,
                lease_id=lease._holder_key,
            )
            mx.async_eval(*new_views)
        else:
            res = pool.scatter_lease_layer(
                lease, self.layer_idx, xs, 0, stream=cur_stream
            )
            object.__setattr__(self, "_split_deps", list(res))
            mx.async_eval(*res)
        object.__setattr__(self, "_offset", off)
        pool.note_layer_appended(
            lease,
            off,
            prev_offset=0,
            stream=cur_stream,
            layer_idx=self.layer_idx,
        )
        lease.committed = max(lease.committed, off)

    def restore_dense_kv(
        self, keys: mx.array, values: mx.array, offset: int
    ) -> None:
        """Restore float K/V (from disk block restore or dense L0 entry) into
        this paged quantized layer by quantizing once and writing into PagePool."""
        off = int(offset)
        if off <= 0:
            self.restore_quantized_kv((), (), 0)
            return
        k_q = tuple(
            mx.quantize(
                keys[..., :off, :], group_size=self.group_size, bits=self.bits
            )
        )
        v_q = tuple(
            mx.quantize(
                values[..., :off, :], group_size=self.group_size, bits=self.bits
            )
        )
        self.restore_quantized_kv(k_q, v_q, off)

    def capture_l0_span(self) -> LayerPageSpan | None:
        return self._capture_l0_span_core(
            kind="kv", bits=self.bits, group_size=self.group_size
        )

    def restore_l0_span(self, span: LayerPageSpan | PageSpan) -> None:
        if isinstance(span, PageSpan):
            keys, values, off = span.materialize_layer(self.layer_idx)
            if isinstance(keys, tuple):
                qcfg = getattr(span.pool, "kv_quant_config", None) or {}
                span_bits = int(qcfg.get("bits", 0) or 0)
                span_gs = int(qcfg.get("group_size", 0) or 0)
                if span_bits == self.bits and span_gs == self.group_size:
                    self.restore_quantized_kv(keys, values, off)
                else:
                    fk, fv = _dequantize_uniform(
                        keys, values, off, span_gs or 64, span_bits or 8
                    )
                    self.restore_dense_kv(fk, fv, off)
            else:
                self.restore_dense_kv(keys, values, off)
            return
        if not isinstance(span, LayerPageSpan):
            raise TypeError(
                f"PagedQuantizedKVCache.restore_l0_span expects LayerPageSpan, "
                f"got {type(span).__name__}"
            )
        self._apply_span_meta(span)
        span_bits = int(getattr(span, "bits", 0) or 0)
        span_gs = int(getattr(span, "group_size", 0) or 0)
        geom_match = span_bits == self.bits and span_gs == self.group_size
        if span.span.pool is not self._pool or span.layer_idx != self.layer_idx:
            keys, values, off = span.materialize()
            if isinstance(keys, tuple):
                if geom_match:
                    self.restore_quantized_kv(keys, values, off)
                else:
                    fk, fv = _dequantize_uniform(
                        keys, values, off, span_gs or 64, span_bits or 8
                    )
                    self.restore_dense_kv(fk, fv, off)
            else:
                self.restore_dense_kv(keys, values, off)
            return
        if not geom_match:
            raise ValueError(
                f"PagedQuantizedKVCache.restore_l0_span geometry mismatch: "
                f"span has (bits={span_bits}, group_size={span_gs}), "
                f"expected (bits={self.bits}, group_size={self.group_size})"
            )
        if self._is_reverse_order_l0_restore(span.span):
            keys, values, off = span.materialize()
            if isinstance(keys, tuple):
                self.restore_quantized_kv(keys, values, off)
            else:
                self.restore_dense_kv(keys, values, off)
            return
        self.set_pending_span(span.span, span.span.length)

    def prefix_cache_snapshot(self):
        return self._detached_dense_copy().prefix_cache_snapshot()

    def prefix_cache_restore(self, snapshot):
        state = snapshot.get("state")
        meta = snapshot.get("meta_state")
        if state is None or state[0] is None or meta is None:
            self.restore_quantized_kv((), (), 0)
            return
        if len(meta) >= 3:
            snap_gs = int(meta[1])
            snap_bits = int(meta[2])
            if snap_gs != self.group_size or snap_bits != self.bits:
                raise ValueError(
                    f"PagedQuantizedKVCache.prefix_cache_restore geometry mismatch: "
                    f"snapshot has (bits={snap_bits}, group_size={snap_gs}), "
                    f"expected (bits={self.bits}, group_size={self.group_size})"
                )
        off = int(meta[0])
        self.restore_quantized_kv(state[0], state[1], off)

    def prefix_cache_reserve(self, min_capacity_tokens: int):
        del min_capacity_tokens
        return ()

    def prefix_cache_merge(self, rows, prefix_lens):
        if not rows or len(rows) != len(prefix_lens):
            return None
        prefix_lens = [int(x) for x in prefix_lens]
        pool = self._pool
        from gmlx.cache.paged_kv import kq_has_paged_batch_ops

        can_paged = (
            pool.supports_paged_view
            and kq_has_paged_batch_ops(pool._kq)
            and all(
                (
                    isinstance(r, PagedQuantizedKVCache)
                    and r.pool is pool
                    and r.layer_idx == self.layer_idx
                    and r.bits == self.bits
                    and r.group_size == self.group_size
                    and int(r.offset) == pl
                )
                for r, pl in zip(rows, prefix_lens)
            )
        )
        if can_paged:
            if len(rows) > 1:
                for r in rows:
                    r.lease.set_hit_route("batch")
            return PagedBatchQuantizedKVCache(
                pool,
                self.layer_idx,
                list(rows),
                group_size=self.group_size,
                bits=self.bits,
                template=self,
            )

        # Fallback: merge into detached dense BatchQuantizedKVCache.
        def _is_cold_empty(row: Any) -> bool:
            return (
                is_plain_kv_cache(row)
                and getattr(row, "offset", 0) == 0
                and getattr(row, "keys", None) is None
            )

        extra_deps: list[mx.array] = []
        batch_rows: list[BatchQuantizedKVCache] = []
        eval_targets: list[mx.array] = []
        for r, pl in zip(rows, prefix_lens):
            if isinstance(r, PagedQuantizedKVCache):
                if r.bits != self.bits or r.group_size != self.group_size or int(r.offset) != pl:
                    return None
                extra_deps.extend(r._pending_dense_deps())
                dc = r._detached_dense_copy(eval_now=False)
            elif isinstance(r, QuantizedKVCache):
                if r.bits != self.bits or r.group_size != self.group_size or int(r.offset) != pl:
                    return None
                dc = r
            elif _is_cold_empty(r) and pl == 0:
                dc = QuantizedKVCache(group_size=self.group_size, bits=self.bits)
            else:
                return None
            b = BatchQuantizedKVCache([0], group_size=self.group_size, bits=self.bits)
            if dc.keys is not None and dc.offset > 0:
                b.keys = dc.keys
                b.values = dc.values
                b._idx = int(dc.offset)
                b.offset = mx.array([int(dc.offset)])
                eval_targets.extend(b.keys)
                eval_targets.extend(b.values)
            batch_rows.append(b)
        out = batch_rows[0]
        for b in batch_rows[1:]:
            out.extend(b)
        merge_template_flags(out, *rows)
        if extra_deps:
            attach_or_eval_deps(out, extra_deps, eval_now=False)
        if out.keys is not None:
            mx.async_eval(*out.keys, *out.values)
        elif eval_targets:
            mx.async_eval(*eval_targets)
        return out

    @classmethod
    def merge(cls, caches: list[Any]) -> Any:
        if not caches:
            raise ValueError("PagedQuantizedKVCache.merge requires at least one cache")
        first = caches[0]
        from gmlx.cache.paged_kv import kq_has_paged_batch_ops

        if (
            isinstance(first, PagedQuantizedKVCache)
            and first.pool.supports_paged_view
            and kq_has_paged_batch_ops(first.pool._kq)
            and all(
                isinstance(c, PagedQuantizedKVCache)
                and c.pool is first.pool
                and c.layer_idx == first.layer_idx
                and c.bits == first.bits
                and c.group_size == first.group_size
                for c in caches
            )
        ):
            if len(caches) > 1:
                for c in caches:
                    c.lease.set_hit_route("batch")
            return PagedBatchQuantizedKVCache.merge(caches)
        extra_deps: list[mx.array] = []
        dense_rows = []
        for c in caches:
            if isinstance(c, PagedQuantizedKVCache):
                extra_deps.extend(c._pending_dense_deps())
                dense_rows.append(c._detached_dense_copy(eval_now=False))
            else:
                dense_rows.append(c)
        batch_rows: list[BatchQuantizedKVCache] = []
        for dc in dense_rows:
            b = BatchQuantizedKVCache(
                [0], group_size=first.group_size, bits=first.bits
            )
            if dc.keys is not None and dc.offset > 0:
                b.keys = dc.keys
                b.values = dc.values
                b._idx = int(dc.offset)
                b.offset = mx.array([int(dc.offset)])
            batch_rows.append(b)
        out = batch_rows[0]
        for b in batch_rows[1:]:
            out.extend(b)
        merge_template_flags(out, *caches)
        if extra_deps:
            attach_or_eval_deps(out, extra_deps, eval_now=False)
        if out.keys is not None:
            mx.async_eval(*out.keys, *out.values)
        return out

    def to_quantized(
        self, group_size: int = 64, bits: int = 8
    ) -> QuantizedKVCache:
        if int(group_size) == self.group_size and int(bits) == self.bits:
            return self._detached_dense_copy()
        fk, fv = self.dequantize_for_apc()
        out = self._finalize_dense_copy(
            QuantizedKVCache(group_size=group_size, bits=bits)
        )
        if fk is not None and fv is not None and self.offset > 0:
            out.update_and_fetch(fk, fv)
        if out.keys is not None:
            self._attach_pending_deps_to_dense(out, eval_now=False)
            mx.async_eval(*out.keys, *out.values)
        else:
            self._attach_pending_deps_to_dense(out)
        return out

    def _row_view(self, idx: int = 0) -> QuantizedKVCache:
        del idx
        return self._detached_dense_copy()


class PagedBatchQuantizedKVCache(PagedRowBatchBase, _BaseCache):
    """Unpadded batch quantized KV cache backed by per-row PagedQuantizedKVCache
    leases on ``dense_pool``."""

    is_plain_kv = False
    is_paged_quant = True
    kv_quant_scheme = "uniform"
    _kv_routed = True
    _kv_grid = False

    def __init__(
        self,
        pool: PagePool,
        layer_idx: int,
        rows: Sequence[PagedQuantizedKVCache],
        *,
        group_size: int = 64,
        bits: int = 8,
        left_padding: Sequence[int] | None = None,
        template: Any = None,
    ) -> None:
        row_list = list(rows)
        object.__setattr__(self, "rows", row_list)
        object.__setattr__(self, "group_size", int(group_size))
        object.__setattr__(self, "bits", int(bits))
        object.__setattr__(self, "_right_padding", None)
        object.__setattr__(self, "_row_ends", None)
        object.__setattr__(self, "_row_ends_mx", None)
        object.__setattr__(self, "_row_ends_armed", False)
        object.__setattr__(self, "_last_step_query_pads", None)
        object.__setattr__(self, "_last_step_query_right_pads", None)
        object.__setattr__(self, "_last_step_len", 0)
        object.__setattr__(self, "_valid_ends", None)
        object.__setattr__(self, "_skipped_right_pad", None)
        self._init_batch_base(
            pool, layer_idx, template=template, sources=row_list
        )

        if left_padding is not None:
            pads = [int(p) for p in left_padding]
            if len(pads) != len(row_list):
                raise ValueError(
                    f"left_padding length {len(pads)} != rows ({len(row_list)})"
                )
            has_content = any(int(r.offset) > 0 for r in row_list)
            q_pads = [0] * len(row_list) if has_content else [max(0, p) for p in pads]
            idx = (
                max((p + int(r.offset) for p, r in zip(pads, row_list)), default=0)
                if has_content
                else 0
            )
            object.__setattr__(self, "_idx", int(idx))
            object.__setattr__(self, "_query_left_pad", q_pads)
            self._set_pads(pads)
        else:
            offs = [int(r.offset) for r in row_list]
            max_off = max(offs, default=0)
            pads = [max_off - o for o in offs]
            object.__setattr__(self, "_idx", int(max_off))
            object.__setattr__(self, "_query_left_pad", [0] * len(row_list))
            self._set_pads(pads)
        self._rebind_offset()

    def _set_pads(self, pads: Sequence[int]) -> None:
        pad_list = [int(p) for p in pads]
        object.__setattr__(self, "_pads", pad_list)
        object.__setattr__(self, "left_padding", mx.array(pad_list, dtype=mx.int32))

    def _set_row_ends(self, ends: Sequence[int]) -> None:
        end_list = [int(e) for e in ends]
        if end_list:
            object.__setattr__(self, "_idx", max(end_list))
        if not end_list or min(end_list) == self._idx:
            self._clear_row_ends()
        else:
            object.__setattr__(self, "_row_ends", end_list)
            object.__setattr__(
                self, "_row_ends_mx", mx.array(end_list, dtype=mx.int32)
            )

    def _clear_row_ends(self) -> None:
        object.__setattr__(self, "_row_ends", None)
        object.__setattr__(self, "_row_ends_mx", None)

    def justify_rows(self) -> None:
        """Align shadow pads to physical row lengths and clear _row_ends
        without copying or moving any slab data."""
        if self._row_ends is None:
            return
        new_pads = [
            max(0, int(self._idx) - int(r.offset) + int(qp))
            for r, qp in zip(self.rows, self._query_left_pad)
        ]
        self._set_pads(new_pads)
        self._clear_row_ends()
        self._rebind_offset()

    def _rebind_offset(self) -> None:
        if self._row_ends is not None:
            offs = [e - p for e, p in zip(self._row_ends, self._pads)]
        elif self._idx == 0 and any(qp > 0 for qp in self._query_left_pad):
            offs = [-qp for qp in self._query_left_pad]
        else:
            offs = [
                int(r.offset) - qp
                for r, qp in zip(self.rows, self._query_left_pad)
            ]
        object.__setattr__(self, "_offset_arr", mx.array(offs, dtype=mx.int32))

    @property
    def offset(self) -> mx.array:
        return object.__getattribute__(self, "_offset_arr")

    @offset.setter
    def offset(self, value: Any) -> None:
        raise TypeError(
            "direct offset assignment is forbidden on PagedBatchQuantizedKVCache"
        )

    def restore_shadow_padding(
        self, original_offsets: mx.array | None, step_len: int
    ) -> "PagedBatchQuantizedKVCache":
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

    def shared_prefix_pages(self) -> int:
        if len(self.rows) < 2:
            return 0
        if any(not r.lease.admitted or not r.lease.pages for r in self.rows):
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
        info = getattr(self, "_gmlx_cascade", None)
        p_meta = int(info.get("P", 0)) if isinstance(info, dict) else 0
        p_phys = self.shared_prefix_pages() * self.pool.page_size
        return max(p_meta, p_phys)

    def _prepare_row_for_append(
        self,
        row_c: PagedQuantizedKVCache,
        k_q_row: tuple[mx.array, mx.array, mx.array],
        v_q_row: tuple[mx.array, mx.array, mx.array],
        n: int,
        cur_stream: Any,
    ) -> None:
        row_c._bind_if_needed(k_q_row, v_q_row)
        row_c._prepare_admit_and_grow(n, cur_stream=cur_stream)

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[Any, Any]:
        b_size = int(keys.shape[0])
        n = int(keys.shape[2])
        if b_size != len(self.rows):
            raise ValueError(
                f"PagedBatchQuantizedKVCache batch size {b_size} != rows ({len(self.rows)})"
            )
        if n <= 0:
            object.__setattr__(self, "_last_step_query_pads", None)
            object.__setattr__(self, "_last_step_query_right_pads", None)
            object.__setattr__(self, "_last_step_len", 0)
            if not self.pool.supports_paged_view:
                kt, vt = self._materialize_padded_kv()
                if kt is not None and vt is not None:
                    return kt, vt
                t_pad = int(self._idx)
                zk = mx.zeros(
                    (b_size, int(keys.shape[1]), t_pad, int(keys.shape[3])),
                    dtype=keys.dtype,
                )
                zv = mx.zeros(
                    (b_size, int(values.shape[1]), t_pad, int(values.shape[3])),
                    dtype=values.dtype,
                )
                return (
                    tuple(
                        mx.quantize(
                            zk, group_size=self.group_size, bits=self.bits
                        )
                    ),
                    tuple(
                        mx.quantize(
                            zv, group_size=self.group_size, bits=self.bits
                        )
                    ),
                )
            from gmlx.cache.paged_sdpa import PagedKVView

            return PagedKVView(self, "k"), PagedKVView(self, "v")

        cur_stream = mx.default_stream(mx.default_device())
        ed = object.__getattribute__(self, "_extra_deps")
        extra_deps = list(ed) if ed else []
        bd = object.__getattribute__(self, "_batch_deps")
        batch_deps = list(bd) if bd else []
        all_pending = [*extra_deps, *batch_deps]
        has_qpad = any(qp > 0 for qp in self._query_left_pad)
        valid_ends = object.__getattribute__(self, "_valid_ends")
        has_rpad_cap = valid_ends is not None and any(
            _effective_row_offset(r, self.layer_idx) + n > int(ve)
            for r, ve in zip(self.rows, valid_ends)
        )

        # Fast path A: B == 1 unpadded single-run -> native 3-tuple slab views.
        if (
            b_size == 1
            and not has_qpad
            and not has_rpad_cap
            and self._pads[0] == 0
            and self._row_ends is None
            and self._right_padding is None
        ):
            r0 = self.rows[0]
            k_a = mx.depends(keys, all_pending) if all_pending else keys
            v_a = mx.depends(values, all_pending) if all_pending else values
            out_k, out_v = r0.update_and_fetch(k_a, v_a)
            if extra_deps:
                del ed[: len(extra_deps)]
            if batch_deps:
                del bd[: len(batch_deps)]
            object.__setattr__(self, "_last_step_query_pads", None)
            object.__setattr__(self, "_last_step_query_right_pads", None)
            object.__setattr__(self, "_last_step_len", n)
            object.__setattr__(self, "_idx", int(self._idx) + n)
            self._rebind_offset()
            return out_k, out_v

        from gmlx.cache.paged_kv import kq_has_paged_batch_ops

        # Fast path B: all rows unpadded on query side -> single batched
        # mx.quantize + single kq.kv_pool_append across 6 streams.
        d_in = int(keys.shape[-1])
        dims_ok = (
            keys.ndim == 4
            and values.ndim == 4
            and int(keys.shape[1]) == int(values.shape[1])
            and d_in == int(values.shape[-1])
            and d_in > 0
            and d_in % self.group_size == 0
            and (d_in * self.bits) % 32 == 0
        )
        if (
            dims_ok
            and not has_qpad
            and not has_rpad_cap
            and self.pool.supports_paged_view
            and kq_has_paged_batch_ops(self.pool._kq)
        ):
            q_keys = tuple(
                mx.quantize(keys, group_size=self.group_size, bits=self.bits)
            )
            q_vals = tuple(
                mx.quantize(values, group_size=self.group_size, bits=self.bits)
            )
            for b, row_c in enumerate(self.rows):
                kq_b = (q_keys[0][b : b + 1], q_keys[1][b : b + 1], q_keys[2][b : b + 1])
                vq_b = (q_vals[0][b : b + 1], q_vals[1][b : b + 1], q_vals[2][b : b + 1])
                self._prepare_row_for_append(row_c, kq_b, vq_b, n, cur_stream)
            streams = self.pool.layer_streams(self.layer_idx)
            assert streams is not None and len(streams) == 6
            raw_xs = (*q_keys, *q_vals)
            xs = [
                x if x.dtype == st.dtype else x.astype(st.dtype)
                for x, st in zip(raw_xs, streams)
            ]
            row_extra_counts: list[tuple[list[mx.array], int]] = []
            all_extra: list[mx.array] = list(all_pending)
            for r in self.rows:
                red = object.__getattribute__(r, "_extra_deps")
                if red:
                    all_extra.extend(red)
                    row_extra_counts.append((red, len(red)))
            if all_extra:
                xs[0] = mx.depends(xs[0], all_extra)
            prev_offsets = [int(r.offset) for r in self.rows]
            leases = [r.lease for r in self.rows]
            res = self.pool.append_leases_layer(
                leases, self.layer_idx, xs, prev_offsets, stream=cur_stream
            )
            if extra_deps:
                del ed[: len(extra_deps)]
            for red, cnt in row_extra_counts:
                del red[:cnt]
            object.__setattr__(self, "_last_step_query_pads", None)
            object.__setattr__(self, "_last_step_query_right_pads", None)
            object.__setattr__(self, "_last_step_len", n)
            object.__setattr__(self, "_batch_deps", list(res))
            for r, prev in zip(self.rows, prev_offsets):
                new_off = prev + n
                object.__setattr__(r, "_offset", new_off)
                r._invalidate_run_view()
                self.pool.note_layer_appended(
                    r.lease,
                    new_off,
                    prev_offset=prev,
                    stream=cur_stream,
                    layer_idx=self.layer_idx,
                )
            object.__setattr__(self, "_idx", int(self._idx) + n)
            if self._row_ends is not None:
                self._set_row_ends([e + n for e in self._row_ends])
            self._rebind_offset()
            from gmlx.cache.paged_sdpa import PagedKVView

            return PagedKVView(self, "k"), PagedKVView(self, "v")

        # Per-row path: left-padded prefill or right-padded warm rows.
        # Pre-prepare every writing row before mutating batch cursors or
        # appending so mid-batch OOM skips all row appends (earlier prepared
        # rows may retain their admission or CoW moves).
        step_pads = [min(n, qp) for qp in self._query_left_pad]
        step_rpads = [0] * len(self.rows)
        plan: list[tuple[int, PagedQuantizedKVCache, int, int, int]] = []
        for b, row_c in enumerate(self.rows):
            skip = step_pads[b]
            rem_n = n - skip
            take = 0
            rpad_b = 0
            if rem_n > 0:
                cap_c = (
                    valid_ends[b]
                    if valid_ends is not None and b < len(valid_ends)
                    else None
                )
                take = rem_n
                if cap_c is not None:
                    eff_off = _effective_row_offset(row_c, self.layer_idx)
                    take = min(rem_n, max(0, int(cap_c) - eff_off))
                    rpad_b = rem_n - take
                    step_rpads[b] = rpad_b
            plan.append((b, row_c, skip, take, rpad_b))
        for b, row_c, skip, take, _ in plan:
            if take > 0:
                k_sl = keys[b : b + 1, :, skip : skip + take, :]
                v_sl = values[b : b + 1, :, skip : skip + take, :]
                if _quant_shape_refusal(k_sl, v_sl, self.group_size, self.bits):
                    if (
                        k_sl.ndim == 4
                        and v_sl.ndim == 4
                        and int(k_sl.shape[0]) == 1
                        and int(v_sl.shape[0]) == 1
                        and int(k_sl.shape[2]) == int(v_sl.shape[2])
                        and k_sl.dtype == v_sl.dtype
                        and self.pool.layer_streams(self.layer_idx) is None
                    ):
                        self.pool.refuse_layer(self.layer_idx)
                    raise ValueError(
                        f"PagedQuantizedKVCache layer {self.layer_idx} incompatible with "
                        f"K {tuple(k_sl.shape)} / V {tuple(v_sl.shape)} "
                        f"(bits={self.bits}, group_size={self.group_size}); "
                        "route to dense QuantizedKVCache up front"
                    )
                if self.pool.layer_streams(self.layer_idx) is None:
                    kq_sl = tuple(
                        mx.quantize(k_sl, group_size=self.group_size, bits=self.bits)
                    )
                    vq_sl = tuple(
                        mx.quantize(v_sl, group_size=self.group_size, bits=self.bits)
                    )
                    self._prepare_row_for_append(
                        row_c, kq_sl, vq_sl, take, cur_stream
                    )
                else:
                    row_c._prepare_admit_and_grow(take, cur_stream=cur_stream)
        keys_dep = mx.depends(keys, all_pending) if all_pending else keys
        values_dep = mx.depends(values, all_pending) if all_pending else values
        wrote_any = False
        for b, row_c, skip, take, _ in plan:
            if take > 0:
                wrote_any = True
                row_c.update_and_fetch(
                    keys_dep[b : b + 1, :, skip : skip + take, :],
                    values_dep[b : b + 1, :, skip : skip + take, :],
                )
        if wrote_any:
            if all_pending:
                for _, row_c, _, take, _ in plan:
                    if take <= 0:
                        row_c.note_extra_deps(all_pending)
            if extra_deps:
                del ed[: len(extra_deps)]
            if batch_deps:
                del bd[: len(batch_deps)]
        for b, _, skip, _, rpad_b in plan:
            self._query_left_pad[b] -= skip
            if rpad_b > 0:
                skipped_rp = object.__getattribute__(self, "_skipped_right_pad")
                if skipped_rp is None:
                    skipped_rp = [0] * len(self.rows)
                    object.__setattr__(self, "_skipped_right_pad", skipped_rp)
                skipped_rp[b] += rpad_b
        object.__setattr__(
            self, "_last_step_query_pads", step_pads if any(step_pads) else None
        )
        object.__setattr__(self, "_last_step_len", n)
        object.__setattr__(
            self,
            "_last_step_query_right_pads",
            step_rpads if any(step_rpads) else None,
        )
        object.__setattr__(self, "_idx", int(self._idx) + n)
        if self._row_ends is not None:
            self._set_row_ends([e + n for e in self._row_ends])
        self._rebind_offset()

        if not self.pool.supports_paged_view:
            kt, vt = self._materialize_padded_kv()
            if kt is not None and vt is not None:
                return kt, vt
            t_pad = int(self._idx)
            zk = mx.zeros(
                (b_size, int(keys.shape[1]), t_pad, int(keys.shape[3])),
                dtype=keys.dtype,
            )
            zv = mx.zeros(
                (b_size, int(values.shape[1]), t_pad, int(values.shape[3])),
                dtype=values.dtype,
            )
            return (
                tuple(
                    mx.quantize(zk, group_size=self.group_size, bits=self.bits)
                ),
                tuple(
                    mx.quantize(zv, group_size=self.group_size, bits=self.bits)
                ),
            )
        from gmlx.cache.paged_sdpa import PagedKVView

        return PagedKVView(self, "k"), PagedKVView(self, "v")

    def prepare(
        self,
        *,
        left_padding: Any = None,
        lengths: Any = None,
        right_padding: Any = None,
    ) -> None:
        if left_padding is not None:
            if not self.empty():
                raise ValueError(
                    "Left padding can only be added to an empty PagedBatchQuantizedKVCache"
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
            if lengths is not None:
                ve = [int(r.offset) + int(ln) for r, ln in zip(self.rows, lengths)]
                object.__setattr__(self, "_valid_ends", ve)
                object.__setattr__(self, "_skipped_right_pad", [0] * len(self.rows))
            else:
                object.__setattr__(self, "_valid_ends", None)
                object.__setattr__(self, "_skipped_right_pad", None)

    def finalize(self) -> None:
        rp = self._right_padding
        skipped = object.__getattribute__(self, "_skipped_right_pad")
        object.__setattr__(self, "_valid_ends", None)
        object.__setattr__(self, "_skipped_right_pad", None)
        object.__setattr__(self, "_last_step_query_right_pads", None)
        if rp is None:
            return
        if self.empty():
            object.__setattr__(self, "_right_padding", None)
            return
        rps = [int(x) for x in rp.tolist()]
        actual_drops: list[int] = []
        for b, (row_c, trim_n) in enumerate(zip(self.rows, rps)):
            sk = int(skipped[b]) if skipped is not None and b < len(skipped) else 0
            phys_trim = max(0, trim_n - sk)
            dropped = int(row_c.trim(phys_trim)) if phys_trim > 0 else 0
            actual_drops.append(dropped + sk)
        object.__setattr__(self, "_right_padding", None)
        if self._row_ends_armed:
            ends = self._row_ends or [self._idx] * len(self.rows)
            self._set_row_ends([e - d for e, d in zip(ends, actual_drops)])
        elif len(self.rows) == 1 and self._query_left_pad[0] == 0:
            object.__setattr__(self, "_idx", int(self.rows[0].offset))
            self._set_pads([0])
        else:
            new_pads = [a + d for a, d in zip(self._pads, actual_drops)]
            min_p = min(new_pads) if new_pads else 0
            if min_p > 0:
                shift = min(min_p, max(0, int(self._idx)))
                if shift > 0:
                    new_pads = [p - shift for p in new_pads]
                    object.__setattr__(self, "_idx", int(self._idx) - shift)
            self._set_pads(new_pads)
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

    def trim_rows(self, drops: Sequence[int]) -> list[int]:
        if len(drops) != len(self.rows):
            raise ValueError(
                f"trim_rows count {len(drops)} != batch size {len(self.rows)}"
            )
        actual: list[int] = []
        for row_c, d in zip(self.rows, drops):
            actual.append(int(row_c.trim(max(0, int(d)))))
        if self._row_ends is not None:
            self._set_row_ends([e - a for e, a in zip(self._row_ends, actual)])
        elif len(self.rows) == 1 and self._query_left_pad[0] == 0:
            object.__setattr__(self, "_idx", int(self.rows[0].offset))
            self._set_pads([0])
        else:
            new_pads = [p + a for p, a in zip(self._pads, actual)]
            min_p = min(new_pads) if new_pads else 0
            if min_p > 0:
                shift = min(min_p, max(0, int(self._idx)))
                if shift > 0:
                    new_pads = [p - shift for p in new_pads]
                    object.__setattr__(self, "_idx", int(self._idx) - shift)
            self._set_pads(new_pads)
        self._rebind_offset()
        return actual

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
        raw_kept = (
            [int(i) for i in batch_indices.tolist()]
            if isinstance(batch_indices, mx.array)
            else [int(i) for i in batch_indices]
        )
        n_rows = len(self.rows)
        kept = [i if i >= 0 else n_rows + i for i in raw_kept]
        keep_set = set(kept)
        dropped = [row_c for idx, row_c in enumerate(self.rows) if idx not in keep_set]
        ends = (
            [self._row_ends[i] for i in kept]
            if self._row_ends is not None
            else None
        )
        new_rows = [self.rows[i] for i in kept]
        new_pads = [self._pads[i] for i in kept]
        new_qpad = [self._query_left_pad[i] for i in kept]
        object.__setattr__(self, "rows", new_rows)
        if dropped:
            from gmlx.cache.kv_cache import release_prompt_cache

            release_prompt_cache(dropped, exclude=new_rows)
        object.__setattr__(self, "_query_left_pad", new_qpad)
        object.__setattr__(self, "_last_step_query_pads", None)
        object.__setattr__(self, "_last_step_query_right_pads", None)
        ve = object.__getattribute__(self, "_valid_ends")
        if ve is not None:
            object.__setattr__(
                self,
                "_valid_ends",
                [ve[i] for i in kept if i < len(ve)] if kept else None,
            )
        sk = object.__getattribute__(self, "_skipped_right_pad")
        if sk is not None:
            object.__setattr__(
                self,
                "_skipped_right_pad",
                [sk[i] for i in kept if i < len(sk)] if kept else None,
            )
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
            object.__getattribute__(self, "_extra_deps").clear()
            object.__setattr__(self, "_batch_deps", [])
            object.__setattr__(self, "_idx", 0)
            self._set_pads([])
            self._clear_row_ends()
            self._rebind_offset()
            _cascade_filter(self, batch_indices)
            return
        if all(int(r.offset) == 0 for r in self.rows):
            new_pads = list(new_qpad)
            object.__setattr__(self, "_idx", 0)
            ends = None
            self._clear_row_ends()
        else:
            min_pad = min(new_pads)
            if min_pad > 0:
                shift = min(min_pad, max(0, int(self._idx)))
                if ends is not None:
                    shift = min(shift, max(0, min(ends)))
                if shift > 0:
                    new_pads = [p - shift for p in new_pads]
                    object.__setattr__(self, "_idx", int(self._idx) - shift)
                    if ends is not None:
                        ends = [e - shift for e in ends]
        self._set_pads(new_pads)
        if ends is not None:
            self._set_row_ends(ends)
        self._rebind_offset()
        _cascade_filter(self, kept)

    def extend(self, other: Any) -> None:
        if isinstance(other, PagedQuantizedKVCache):
            other = PagedBatchQuantizedKVCache.merge([other])
        if (
            not isinstance(other, PagedBatchQuantizedKVCache)
            or other.pool is not self.pool
            or other.layer_idx != self.layer_idx
            or other.bits != self.bits
            or other.group_size != self.group_size
        ):
            if hasattr(other, "bits") and hasattr(other, "group_size") and (
                int(other.bits) != self.bits
                or int(other.group_size) != self.group_size
            ):
                raise ValueError(
                    f"PagedBatchQuantizedKVCache.extend geometry mismatch: "
                    f"expected (bits={self.bits}, group_size={self.group_size}), "
                    f"got (bits={int(other.bits)}, group_size={int(other.group_size)})"
                )
            if getattr(other, "_kq_force_dense", False):
                raise TypeError(
                    "PagedBatchQuantizedKVCache.extend cannot ingest a dense-only "
                    "(_kq_force_dense) BatchQuantizedKVCache into a PagePool"
                )
            if self.pool.num_layers > 1:
                raise TypeError(
                    "PagedBatchQuantizedKVCache.extend cannot ingest a dense "
                    "BatchQuantizedKVCache layer-by-layer on a multi-layer PagePool"
                )
            if not isinstance(other, BatchQuantizedKVCache):
                raise TypeError(
                    "PagedBatchQuantizedKVCache.extend expected "
                    "BatchQuantizedKVCache or PagedBatchQuantizedKVCache, "
                    f"got {type(other).__name__}"
                )
            b_other = int(other.batch_size)
            other_has_kv = getattr(other, "keys", None) is not None
            in_rows: list[PagedQuantizedKVCache] = []
            try:
                for bi in range(b_other):
                    lease = self.pool.create_lease()
                    lease.set_hit_route("batch")
                    try:
                        rc = PagedQuantizedKVCache.create(
                            self.pool,
                            lease,
                            self.layer_idx,
                            group_size=self.group_size,
                            bits=self.bits,
                            template=other,
                        )
                    except BaseException:
                        lease.release()
                        raise
                    in_rows.append(rc)
                    if other_has_kv:
                        ex = other.extract(bi)
                        if ex.keys is not None and ex.offset > 0:
                            rc.restore_quantized_kv(ex.keys, ex.values, int(ex.offset))
                o_off_raw = getattr(other, "offset", None)
                o_lp_raw = getattr(other, "left_padding", None)
                o_offs = (
                    [int(x) for x in o_off_raw.tolist()]
                    if isinstance(o_off_raw, mx.array)
                    and int(o_off_raw.size) == len(in_rows)
                    else None
                )
                o_lp = (
                    [max(0, int(x)) for x in o_lp_raw.tolist()]
                    if (
                        isinstance(o_lp_raw, mx.array)
                        and int(o_lp_raw.size) == len(in_rows)
                    )
                    else None
                )
                o_qpad = (
                    [max(0, -o) for o in o_offs]
                    if o_offs is not None
                    else [0] * len(in_rows)
                )
                has_warm = any(int(r.offset) > 0 for r in in_rows)
                init_lp = (
                    [max(0, p - qp) for p, qp in zip(o_lp, o_qpad)]
                    if (o_lp is not None and has_warm)
                    else (o_qpad if (not has_warm and o_offs is not None) else o_lp)
                )
                other_wrapped = PagedBatchQuantizedKVCache(
                    self.pool,
                    self.layer_idx,
                    in_rows,
                    group_size=self.group_size,
                    bits=self.bits,
                    left_padding=init_lp,
                    template=other,
                )
                if o_offs is not None and (has_warm or any(o < 0 for o in o_offs)):
                    o_idx = (
                        max(
                            max((int(r.offset) for r in in_rows), default=0),
                            int(getattr(other, "_idx", 0) or 0),
                        )
                        if has_warm
                        else 0
                    )
                    object.__setattr__(other_wrapped, "_idx", o_idx)
                    object.__setattr__(other_wrapped, "_query_left_pad", o_qpad)
                    other_wrapped._set_pads([max(0, o_idx - o) for o in o_offs])
                    other_wrapped._rebind_offset()
                stamp = getattr(other, "_gmlx_cascade", None)
                if stamp is not None:
                    other_wrapped._gmlx_cascade = stamp
                other = other_wrapped
            except BaseException:
                for r_tmp in in_rows:
                    r_tmp.release()
                raise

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
            other._set_pads([])
            object.__setattr__(other, "_query_left_pad", [])
            object.__setattr__(other, "_idx", 0)
            object.__setattr__(other, "_right_padding", None)
            other._clear_row_ends()
            other._rebind_offset()
            self._rebind_offset()
            self._transfer_extend_deps(other)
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
        other.rows = []
        other._set_pads([])
        object.__setattr__(other, "_query_left_pad", [])
        object.__setattr__(other, "_idx", 0)
        object.__setattr__(other, "_right_padding", None)
        other._clear_row_ends()
        other._rebind_offset()

        object.__setattr__(self, "_idx", int(max_idx))
        object.__setattr__(self, "_query_left_pad", new_qpad)
        object.__setattr__(self, "_last_step_query_pads", None)
        object.__setattr__(self, "_last_step_query_right_pads", None)
        object.__setattr__(self, "_valid_ends", None)
        object.__setattr__(self, "_skipped_right_pad", None)
        self._set_pads(new_pads)
        if ends is not None:
            self._set_row_ends(ends)
        else:
            self._clear_row_ends()
        self._rebind_offset()
        self._transfer_extend_deps(other)

    @classmethod
    def merge(cls, caches: list[Any]) -> "PagedBatchQuantizedKVCache":
        if not caches:
            raise ValueError(
                "PagedBatchQuantizedKVCache.merge requires at least one cache"
            )
        first = caches[0]
        if len(caches) == 1 and type(first) is cls:
            return first
        if not isinstance(first, PagedQuantizedKVCache):
            raise TypeError(
                f"PagedBatchQuantizedKVCache.merge expects PagedQuantizedKVCache, "
                f"got {type(first).__name__}"
            )
        batch = cls(
            first.pool,
            first.layer_idx,
            list(caches),
            group_size=first.group_size,
            bits=first.bits,
            template=first,
        )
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

    def extract(self, idx: int) -> QuantizedKVCache:
        ri = int(idx)
        out = self._finalize_dense_batch(
            self.rows[ri]._detached_dense_copy(eval_now=False)
        )
        self._attach_pending_deps_to_dense(out, row_idx=ri, eval_now=False)
        if out.keys is not None and out.values is not None:
            mx.async_eval(*out.keys, *out.values)
        return out

    def _row_view(self, idx: int) -> QuantizedKVCache:
        return self.extract(idx)

    def to_dense_batch(self) -> BatchQuantizedKVCache:
        if all(int(r.offset) == 0 for r in self.rows):
            dense = self._finalize_dense_batch(
                BatchQuantizedKVCache(
                    list(self._query_left_pad),
                    group_size=self.group_size,
                    bits=self.bits,
                )
            )
            stamp = getattr(self, "_gmlx_cascade", None)
            if stamp is not None:
                dense._gmlx_cascade = stamp
            return self._attach_pending_deps_to_dense(dense)
        # BatchQuantizedKVCache does not carry _row_ends, so when uneven
        # _row_ends are active right-align each row to _idx (preserving any
        # unconsumed query_left_pad on cold rows).
        if self._row_ends is not None:
            pads = [
                max(0, int(self._idx) - int(r.offset)) + int(qp)
                for r, qp in zip(self.rows, self._query_left_pad)
            ]
        else:
            pads = list(self._pads)
        dense = self._finalize_dense_batch(
            BatchQuantizedKVCache(
                pads, group_size=self.group_size, bits=self.bits
            )
        )
        kt, vt = self._materialize_padded_kv(custom_pads=pads, eval_now=False)
        dense.keys = kt
        dense.values = vt
        dense._idx = int(self._idx)
        dense.offset = mx.array(self.offset)
        if self._right_padding is not None:
            dense._right_padding = mx.array(self._right_padding)
        stamp = getattr(self, "_gmlx_cascade", None)
        if stamp is not None:
            dense._gmlx_cascade = stamp
        self._attach_pending_deps_to_dense(dense, eval_now=False)
        if dense.keys is not None and dense.values is not None:
            mx.async_eval(*dense.keys, *dense.values)
        return dense

    def _materialize_padded_kv(
        self,
        *,
        left_align: bool = False,
        custom_pads: Sequence[int] | None = None,
        eval_now: bool = True,
    ) -> tuple[
        tuple[mx.array, mx.array, mx.array] | None,
        tuple[mx.array, mx.array, mx.array] | None,
    ]:
        if self.empty() or self._idx <= 0:
            return None, None
        row_pairs: list[tuple[Any, Any]] = []
        sample_k: tuple[mx.array, mx.array, mx.array] | None = None
        sample_v: tuple[mx.array, mx.array, mx.array] | None = None
        for r in self.rows:
            rk, rv = r._read_kv_tuples()
            row_pairs.append((rk, rv))
            if sample_k is None and rk is not None and rv is not None:
                sample_k, sample_v = rk, rv
        if sample_k is None or sample_v is None:
            return None, None
        b_size = len(self.rows)
        t = int(self._idx)
        k_out = [
            mx.zeros(
                (b_size, int(s.shape[1]), t, int(s.shape[3])), dtype=s.dtype
            )
            for s in sample_k
        ]
        v_out = [
            mx.zeros(
                (b_size, int(s.shape[1]), t, int(s.shape[3])), dtype=s.dtype
            )
            for s in sample_v
        ]
        pads_src = custom_pads if custom_pads is not None else self._pads
        for bi, (rk, rv) in enumerate(row_pairs):
            if rk is None or rv is None:
                continue
            rlen = min(int(rk[0].shape[2]), max(0, int(self.rows[bi].offset)))
            if rlen <= 0:
                continue
            pad = 0 if left_align else int(pads_src[bi])
            end = min(t, pad + rlen)
            take = max(0, end - pad)
            if take > 0:
                for p_i in range(3):
                    k_out[p_i][bi : bi + 1, :, pad:end, :] = rk[p_i][:, :, :take, :]
                    v_out[p_i][bi : bi + 1, :, pad:end, :] = rv[p_i][:, :, :take, :]
        kt = (k_out[0], k_out[1], k_out[2])
        vt = (v_out[0], v_out[1], v_out[2])
        if eval_now:
            pending = self._collect_pending_batch_deps()
            if pending:
                kt = (mx.depends(kt[0], pending), kt[1], kt[2])
            mx.async_eval(*kt, *vt)
        return kt, vt

    def dequantize_for_apc(self):
        kt, vt = self._materialize_padded_kv(eval_now=False)
        if kt is None or vt is None or self._idx <= 0:
            return None, None
        dk, dv = _dequantize_uniform(
            kt, vt, int(self._idx), self.group_size, self.bits
        )
        pending = self._collect_pending_batch_deps()
        if pending:
            dk = mx.depends(dk, pending)
            dv = mx.depends(dv, pending)
        mx.async_eval(dk, dv)
        return dk, dv

    @property
    def keys(self):
        return self._materialize_padded_kv()[0]

    @keys.setter
    def keys(self, value: Any) -> None:
        raise TypeError(
            "direct keys assignment is forbidden on PagedBatchQuantizedKVCache"
        )

    @property
    def values(self):
        return self._materialize_padded_kv()[1]

    @values.setter
    def values(self, value: Any) -> None:
        raise TypeError(
            "direct values assignment is forbidden on PagedBatchQuantizedKVCache"
        )

    @property
    def state(self):
        if self._row_ends is not None:
            pads = [
                max(0, int(self._idx) - int(r.offset)) + int(qp)
                for r, qp in zip(self.rows, self._query_left_pad)
            ]
            kt, vt = self._materialize_padded_kv(custom_pads=pads)
            return kt, vt, self.offset, mx.array(pads, dtype=mx.int32)
        kt, vt = self._materialize_padded_kv()
        return kt, vt, self.offset, self.left_padding

    @state.setter
    def state(self, value: Any) -> None:
        raise TypeError(
            "direct state assignment is forbidden on PagedBatchQuantizedKVCache"
        )

    def size(self) -> int:
        return int(self._idx)

    def empty(self) -> bool:
        return not self.rows or all(r.offset <= 0 for r in self.rows)

    @property
    def meta_state(self) -> tuple[str, str, str]:
        return (str(self._idx), str(self.group_size), str(self.bits))

    @classmethod
    def from_state(cls, state: Any, meta_state: Any) -> BatchQuantizedKVCache:
        copied = tuple(
            tuple(owned_copy(a) if isinstance(a, mx.array) else a for a in s)
            if isinstance(s, tuple)
            else (owned_copy(s) if isinstance(s, mx.array) else s)
            for s in state
        )
        arrays = [
            a
            for s in copied
            for a in (s if isinstance(s, tuple) else (s,))
            if isinstance(a, mx.array)
        ]
        if arrays:
            mx.async_eval(*arrays)
        return BatchQuantizedKVCache.from_state(copied, meta_state)

    def _batch_cursor_extra(self) -> dict[str, Any]:
        ve = object.__getattribute__(self, "_valid_ends")
        sk = object.__getattribute__(self, "_skipped_right_pad")
        qrp = object.__getattribute__(self, "_last_step_query_right_pads")
        return {
            "idx": int(self._idx),
            "pads": list(self._pads),
            "query_left_pad": list(self._query_left_pad),
            "row_ends": list(self._row_ends) if self._row_ends is not None else None,
            "right_padding": self._right_padding,
            "valid_ends": list(ve) if ve is not None else None,
            "skipped_right_pad": list(sk) if sk is not None else None,
            "last_step_query_right_pads": list(qrp) if qrp is not None else None,
        }

    def _restore_batch_cursor_extra(self, snap: dict[str, Any]) -> None:
        object.__setattr__(self, "_idx", int(snap["idx"]))
        object.__setattr__(self, "_query_left_pad", list(snap["query_left_pad"]))
        self._set_pads(list(snap["pads"]))
        re = snap.get("row_ends")
        if re is not None:
            self._set_row_ends(re)
        else:
            self._clear_row_ends()
        object.__setattr__(self, "_right_padding", snap.get("right_padding"))
        ve = snap.get("valid_ends")
        sk = snap.get("skipped_right_pad")
        qrp = snap.get("last_step_query_right_pads")
        object.__setattr__(self, "_valid_ends", list(ve) if ve is not None else None)
        object.__setattr__(
            self, "_skipped_right_pad", list(sk) if sk is not None else None
        )
        object.__setattr__(
            self,
            "_last_step_query_right_pads",
            list(qrp) if qrp is not None else None,
        )
        self._rebind_offset()
