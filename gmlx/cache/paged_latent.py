"""Paged MLA latent and indexer-key caches backed by PagePool.

Provides paged subclasses for models whose full-attention or sparse-attention
layers carry 1-stream latents or 3-stream (K, V, ik) indexer keys:
- ``PagedHyV4KVCache``: 1-stream 576-wide latent + rope for ``hy_v4``.
- ``PagedHyV4FlashKVCache``: 1-stream 576-wide latent + rope for ``hy_v4_flash``.
- ``PagedMSAKVCache``: 3-stream (K, V, ik) cache for ``minimax_m3``.
- ``PagedNemochonkAttnCache`` & ``PagedBatchNemochonkAttnCache``: 3-stream
  (K, V, ik) cache for ``nemochonk``.
"""

from __future__ import annotations

from typing import Any, Sequence

import mlx.core as mx

from gmlx.cache import refusals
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
    merge_template_flags,
)
from gmlx.cache.paged_kv import (
    PagedBatchKVCache,
    PagedKVCache,
    kq_has_paged_batch_ops,
)
from gmlx.models.hy_v4.model import BatchHyV4KVCache, HyV4KVCache
from gmlx.models.hy_v4_flash.model import HyV4FlashKVCache
from gmlx.models.minimax_m3 import MSAKVCache
from gmlx.models.nemochonk.cache import (
    BatchNemochonkAttnCache,
    NemochonkAttnCache,
)


def _attach_deps_to_dense_nemochonk_batch(
    batch: BatchNemochonkAttnCache,
    deps: Sequence[mx.array],
    *,
    eval_now: bool = True,
) -> None:
    attach_or_eval_deps(batch, deps, eval_now=eval_now)


def _eval_dense_nemochonk_arrays(cache: Any) -> None:
    arrs: list[mx.array] = []
    if isinstance(cache, BatchNemochonkAttnCache):
        for r in cache.rows:
            for attr in ("_kb", "_vb", "_ib"):
                a = getattr(r, attr, None)
                if isinstance(a, mx.array):
                    arrs.append(a)
    elif isinstance(cache, NemochonkAttnCache):
        for attr in ("_kb", "_vb", "_ib"):
            a = getattr(cache, attr, None)
            if isinstance(a, mx.array):
                arrs.append(a)
    if arrs:
        mx.async_eval(*arrs)


class PagedHyV4KVCache(PagedKVCache, HyV4KVCache):
    """Single-row paged 1-stream MLA latent cache for ``hy_v4``.

    Inherits from both ``PagedKVCache`` and ``HyV4KVCache`` so ``isinstance``
    checks, ``RowBatchCache`` merging (``BatchHyV4KVCache``), and single-run
    ``kv_append_strided`` slab views work seamlessly.
    """

    is_plain_kv = False
    is_paged = True
    is_paged_hy_v4 = True
    is_pooled = True
    _is_single_row_cache = True
    _kv_routed = True
    _kv_grid = True
    kv_quant_unsupported = True
    preserve_auxiliary_kv_state = True
    row_batch_merge = True
    to_batch = refusals.refuse_batch
    extract = refusals.no_extract

    def prefix_cache_merge(
        self, rows: list[Any], prefix_lens: list[int]
    ) -> Any:
        return None

    def __new__(cls, *args: Any, **kwargs: Any):
        if not args and not kwargs:
            return HyV4KVCache()
        return super().__new__(cls, *args, **kwargs)

    def _new_dense_copy(self) -> HyV4KVCache:
        return HyV4KVCache()

    def capture_l0_span(self) -> LayerPageSpan | None:
        return self._capture_l0_span_core(kind="hy_v4")

    def to_quantized(self, group_size: int = 64, bits: int = 4):
        raise NotImplementedError(
            "PagedHyV4KVCache cannot quantize: Hy4 carries per-head sinks"
        )

    @classmethod
    def merge(cls, caches: list[Any], prefix_lens: list[int] | None = None) -> Any:
        if prefix_lens is not None:
            return None
        return BatchHyV4KVCache.merge(caches)

    @classmethod
    def merge_entries(cls, entries: list[Any]) -> Any:
        return BatchHyV4KVCache.merge(entries)


class PagedHyV4FlashKVCache(PagedKVCache, HyV4FlashKVCache):
    """Single-row paged 1-stream MLA latent cache for ``hy_v4_flash``.

    Merges into ``PagedBatchKVCache`` when all rows share an active latent
    ``PagePool``, matching ``HyV4FlashKVCache``'s merge into ``BatchKVCache``.
    """

    is_plain_kv = False
    is_paged = True
    is_paged_hy_v4_flash = True
    is_pooled = True
    _is_single_row_cache = True
    _kv_routed = True
    _kv_grid = True
    kv_quant_unsupported = True
    preserve_auxiliary_kv_state = True
    row_batch_merge = False
    merge_entries = None
    to_batch = refusals.refuse_batch
    extract = refusals.no_extract

    def prefix_cache_merge(
        self, rows: list[Any], prefix_lens: list[int]
    ) -> Any:
        return None

    def __new__(cls, *args: Any, **kwargs: Any):
        if not args and not kwargs:
            return HyV4FlashKVCache()
        return super().__new__(cls, *args, **kwargs)

    def _new_dense_copy(self) -> HyV4FlashKVCache:
        return HyV4FlashKVCache()

    def capture_l0_span(self) -> LayerPageSpan | None:
        return self._capture_l0_span_core(kind="hy_v4_flash")

    def to_quantized(self, group_size: int = 64, bits: int = 4):
        raise NotImplementedError(
            "PagedHyV4FlashKVCache cannot quantize: Hy4-flash carries per-head sinks"
        )

    @classmethod
    def merge(cls, caches: list[Any], prefix_lens: list[int] | None = None) -> Any:
        if prefix_lens is not None:
            return None
        from gmlx.cache.kv_cache import BatchKVCache

        if (
            len(caches) == 1
            and isinstance(caches[0], PagedBatchKVCache)
            and caches[0].pool.allow_latent
            and caches[0].pool.supports_paged_view
            and kq_has_paged_batch_ops(caches[0].pool._kq)
        ):
            return caches[0]
        flat: list[Any] = []
        merged_batch_deps: list[mx.array] = []
        merged_extra_deps: list[mx.array] = []
        can_flatten_paged = True
        for c in caches:
            if (
                isinstance(c, PagedBatchKVCache)
                and not any(c._pads)
                and not any(c._query_left_pad)
                and c._row_ends is None
                and c._right_padding is None
            ):
                flat.extend(c.rows)
                merged_batch_deps.extend(
                    a
                    for a in object.__getattribute__(c, "_batch_deps")
                    if isinstance(a, mx.array)
                )
                merged_extra_deps.extend(
                    a
                    for a in object.__getattribute__(c, "_extra_deps")
                    if isinstance(a, mx.array)
                )
            elif isinstance(c, BatchKVCache):
                can_flatten_paged = False
                flat.append(c)
            else:
                if isinstance(c, PagedBatchKVCache):
                    merged_batch_deps.extend(
                        a
                        for a in object.__getattribute__(c, "_batch_deps")
                        if isinstance(a, mx.array)
                    )
                    merged_extra_deps.extend(
                        a
                        for a in object.__getattribute__(c, "_extra_deps")
                        if isinstance(a, mx.array)
                    )
                flat.append(c)
        if (
            can_flatten_paged
            and flat
            and all(
                isinstance(c, PagedKVCache) and c.pool.allow_latent for c in flat
            )
            and len({id(c.pool) for c in flat}) == 1
            and len({c.layer_idx for c in flat}) == 1
            and flat[0].pool.supports_paged_view
            and kq_has_paged_batch_ops(flat[0].pool._kq)
        ):
            if len(flat) > 1:
                for c in flat:
                    c.lease.set_hit_route("batch")
            out_pb = PagedBatchKVCache.merge(flat)
            if isinstance(out_pb, PagedBatchKVCache):
                if merged_batch_deps:
                    object.__getattribute__(out_pb, "_batch_deps").extend(
                        merged_batch_deps
                    )
                if merged_extra_deps:
                    out_pb.note_extra_deps(merged_extra_deps)
                merge_template_flags(out_pb, *caches)
            return out_pb

        dense_list: list[Any] = []
        row_extra_deps: list[mx.array] = []
        for c in flat:
            if isinstance(c, PagedBatchKVCache):
                for r in c.rows:
                    row_extra_deps.extend(r._pending_dense_deps())
                dense_list.extend(
                    c._finalize_dense_batch(
                        r._detached_dense_copy(eval_now=False)
                    )
                    for r in c.rows
                )
            elif isinstance(c, BatchKVCache):
                dense_list.extend(c.extract(i) for i in range(c.batch_size))
            elif isinstance(c, PagedKVCache):
                row_extra_deps.extend(c._pending_dense_deps())
                dense_list.append(c._detached_dense_copy(eval_now=False))
            else:
                dense_list.append(c)
        out_b = BatchKVCache.merge(dense_list)
        all_deps = [*merged_batch_deps, *merged_extra_deps, *row_extra_deps]
        if all_deps:
            attach_or_eval_deps(out_b, all_deps, eval_now=False)
        if out_b.keys is not None:
            if out_b.values is not None and int(out_b.values.shape[-1]) > 0:
                mx.async_eval(out_b.keys, out_b.values)
            else:
                mx.async_eval(out_b.keys)
        merge_template_flags(out_b, *caches)
        return out_b


class PagedMSAKVCache(PagedCacheBase, MSAKVCache):
    """Single-row 3-stream (K, V, ik) paged cache for ``minimax_m3``."""

    is_plain_kv = False
    is_paged = True
    is_paged_msa = True
    is_pooled = True
    _is_single_row_cache = True
    kv_quant_unsupported = True
    preserve_auxiliary_kv_state = True
    row_batch_merge = True
    to_batch = refusals.refuse_batch
    extract = refusals.no_extract

    def __new__(cls, *args: Any, **kwargs: Any):
        if not args and not kwargs:
            return MSAKVCache()
        return super().__new__(cls)

    def __init__(
        self,
        pool: PagePool,
        lease: RowLease,
        layer_idx: int,
        *,
        template: Any = None,
    ) -> None:
        object.__setattr__(self, "_run_k", None)
        object.__setattr__(self, "_run_v", None)
        object.__setattr__(self, "_run_ik", None)
        self._init_paged_base(pool, lease, layer_idx, template=template)

    @classmethod
    def create(
        cls,
        pool: PagePool,
        lease: RowLease,
        layer_idx: int,
        *,
        template: Any = None,
    ) -> "PagedMSAKVCache":
        return cls(pool, lease, layer_idx, template=template)

    def _run_view_arrays(self) -> tuple[mx.array, ...]:
        return tuple(
            a
            for a in (
                object.__getattribute__(self, "_run_k"),
                object.__getattribute__(self, "_run_v"),
                object.__getattribute__(self, "_run_ik"),
            )
            if isinstance(a, mx.array)
        )

    def _clear_run_views(self) -> None:
        object.__setattr__(self, "_run_k", None)
        object.__setattr__(self, "_run_v", None)
        object.__setattr__(self, "_run_ik", None)
        object.__setattr__(self, "_run_version", -1)

    def _cursor_extra_state(self) -> dict[str, Any]:
        return {
            "run_k": object.__getattribute__(self, "_run_k"),
            "run_v": object.__getattribute__(self, "_run_v"),
            "run_ik": object.__getattribute__(self, "_run_ik"),
        }

    def _restore_cursor_extra_state(self, snap: dict[str, Any]) -> None:
        object.__setattr__(self, "_run_k", snap.get("run_k"))
        object.__setattr__(self, "_run_v", snap.get("run_v"))
        object.__setattr__(self, "_run_ik", snap.get("run_ik"))

    def _ensure_run_views(self) -> tuple[mx.array, mx.array, mx.array]:
        lease: RowLease = self._lease
        rk = object.__getattribute__(self, "_run_k")
        rv = object.__getattribute__(self, "_run_v")
        rik = object.__getattribute__(self, "_run_ik")
        ver = object.__getattribute__(self, "_run_version")
        if rk is None or rv is None or rik is None or ver != lease.layout_version:
            rk, rv, rik = self._pool.run_views_for_layer(lease, self.layer_idx)
            object.__setattr__(self, "_run_k", rk)
            object.__setattr__(self, "_run_v", rv)
            object.__setattr__(self, "_run_ik", rik)
            object.__setattr__(self, "_run_version", lease.layout_version)
        return rk, rv, rik

    def _bind_if_needed(
        self, keys: mx.array, values: mx.array, ik: mx.array
    ) -> None:
        pool: PagePool = self._pool
        existing = pool.layer_streams(self.layer_idx)
        if existing is not None:
            if len(existing) != 3:
                raise ValueError(
                    f"PagedMSAKVCache layer {self.layer_idx} expected 3 streams, "
                    f"got {len(existing)}"
                )
            return
        if self._lease.no_grow > 0:
            raise RuntimeError(
                "paged_no_grow violation: cannot bind layer inside "
                "droppable graph build"
            )
        if (
            keys.ndim != 4
            or values.ndim != 4
            or ik.ndim != 4
            or int(keys.shape[0]) != 1
            or int(values.shape[0]) != 1
            or int(ik.shape[0]) != 1
            or int(keys.shape[2]) != int(values.shape[2])
            or int(keys.shape[2]) != int(ik.shape[2])
            or not bool(pool.allow_latent)
        ):
            if (
                keys.ndim == 4
                and values.ndim == 4
                and int(keys.shape[0]) == 1
                and int(values.shape[0]) == 1
            ):
                pool.refuse_layer(self.layer_idx)
            raise ValueError(
                f"PagedMSAKVCache layer {self.layer_idx} incompatible shapes "
                f"K={tuple(keys.shape)}, V={tuple(values.shape)}, "
                f"ik={tuple(ik.shape)} (allow_latent={pool.allow_latent})"
            )
        kq = pool._kq
        specs = [
            kq.KVStream(int(keys.shape[1]), int(keys.shape[3]), 1, keys.dtype),
            kq.KVStream(int(values.shape[1]), int(values.shape[3]), 1, values.dtype),
            kq.KVStream(int(ik.shape[1]), int(ik.shape[3]), 1, ik.dtype),
        ]
        try:
            pool.bind_layer(self.layer_idx, specs)
        except ValueError:
            if pool.layer_streams(self.layer_idx) is None:
                pool.refuse_layer(self.layer_idx)
            raise

    def _append_msa_core(
        self, keys: mx.array, values: mx.array, ik: mx.array
    ) -> int:
        """Bind, admit, CoW, grow, and write (keys, values, ik); return new offset."""
        self._bind_if_needed(keys, values, ik)
        pool: PagePool = self._pool
        lease: RowLease = self._lease
        n = int(keys.shape[2])
        cur_stream = mx.default_stream(mx.default_device())
        prev = self._prepare_admit_and_grow(n, cur_stream=cur_stream)
        new_off = prev + n

        streams = pool.layer_streams(self.layer_idx)
        assert streams is not None and len(streams) == 3
        extra = self._pop_extra_deps() if n > 0 else []
        if extra:
            keys = mx.depends(keys, extra)
            if lease.single_run:
                values = mx.depends(values, extra)
                ik = mx.depends(ik, extra)
        k_in = keys if keys.dtype == streams[0].dtype else keys.astype(streams[0].dtype)
        v_in = values if values.dtype == streams[1].dtype else values.astype(streams[1].dtype)
        ik_in = ik if ik.dtype == streams[2].dtype else ik.astype(streams[2].dtype)

        if lease.single_run:
            rk, rv, rik = self._ensure_run_views()
            object.__getattribute__(self, "_split_deps").clear()
            kq = pool._kq
            rk = kq.kv_append_strided(rk, k_in, prev)
            rv = kq.kv_append_strided(rv, v_in, prev)
            rik = kq.kv_append_strided(rik, ik_in, prev)
            object.__setattr__(self, "_run_k", rk)
            object.__setattr__(self, "_run_v", rv)
            object.__setattr__(self, "_run_ik", rik)
            pool.note_slab_write(
                self.layer_idx,
                lease.extent_id,
                (rk, rv, rik),
                lease_id=lease._holder_key,
            )
        elif kq_has_paged_batch_ops(pool._kq):
            res = pool.append_leases_layer(
                [lease],
                self.layer_idx,
                [k_in, v_in, ik_in],
                [prev],
                stream=cur_stream,
            )
            if res:
                object.__setattr__(self, "_split_deps", list(res))
        else:
            res = pool.scatter_lease_layer(
                lease,
                self.layer_idx,
                [k_in, v_in, ik_in],
                prev,
                stream=cur_stream,
            )
            if res:
                object.__setattr__(self, "_split_deps", list(res))

        object.__setattr__(self, "_offset", new_off)
        pool.note_layer_appended(
            lease,
            new_off,
            prev_offset=prev,
            stream=cur_stream,
            layer_idx=self.layer_idx,
        )
        return new_off

    def update_and_fetch_msa(
        self, keys: mx.array, values: mx.array, ik: mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        new_off = self._append_msa_core(keys, values, ik)
        lease: RowLease = self._lease
        if lease.single_run:
            rk, rv, rik = self._ensure_run_views()
            return rk[..., :new_off, :], rv[..., :new_off, :], rik[..., :new_off, :]
        gk, gv, gik = self._pool.gather_lease_layer(
            lease, self.layer_idx, 0, new_off
        )
        return gk, gv, gik

    def update_and_fetch_msa_views(
        self, keys: mx.array, values: mx.array, ik: mx.array
    ) -> tuple[Any, Any, Any]:
        """Append (keys, values, ik) and return zero-copy slab views on
        single-run rows or ``PagedKVView`` handles on split rows so dense MSA
        attention can dispatch directly onto ``sdpa_decode_gqa_pool``."""
        new_off = self._append_msa_core(keys, values, ik)
        lease: RowLease = self._lease
        if lease.single_run:
            rk, rv, rik = self._ensure_run_views()
            return rk[..., :new_off, :], rv[..., :new_off, :], rik[..., :new_off, :]
        from gmlx.cache.paged_sdpa import PagedKVView

        return (
            PagedKVView(self, "k"),
            PagedKVView(self, "v"),
            PagedKVView(self, "ik"),
        )

    def read_ik(self) -> mx.array | None:
        off = int(object.__getattribute__(self, "_offset"))
        lease: RowLease = self._lease
        if off <= 0:
            return None
        if not lease.admitted:
            return self._read_msa_triple()[2]
        if lease.single_run:
            _, _, rik = self._ensure_run_views()
            return rik[..., :off, :]
        (gik,) = self._pool.gather_lease_layer(
            lease, self.layer_idx, 0, off, stream_indices=(2,)
        )
        return gik

    def _read_msa_triple(
        self,
    ) -> tuple[mx.array | None, mx.array | None, mx.array | None]:
        off = int(object.__getattribute__(self, "_offset"))
        if off <= 0 or self._pool.layer_streams(self.layer_idx) is None:
            return None, None, None
        lease: RowLease = self._lease
        if not lease.admitted:
            span = lease.pending_span
            take = min(off, int(lease.pending_len))
            if span is None or take <= 0:
                return None, None, None
            gk, gv, gik = self._pool.gather_pages_layer(
                self.layer_idx, span.pages, 0, take
            )
            return gk, gv, gik
        if lease.single_run:
            rk, rv, rik = self._ensure_run_views()
            return rk[..., :off, :], rv[..., :off, :], rik[..., :off, :]
        gk, gv, gik = self._pool.gather_lease_layer(lease, self.layer_idx, 0, off)
        return gk, gv, gik

    @property
    def keys(self) -> mx.array | None:
        return self._read_msa_triple()[0]

    @keys.setter
    def keys(self, value: Any) -> None:
        raise TypeError("foreign keys assignment is forbidden on PagedMSAKVCache")

    @property
    def values(self) -> mx.array | None:
        return self._read_msa_triple()[1]

    @values.setter
    def values(self, value: Any) -> None:
        raise TypeError("foreign values assignment is forbidden on PagedMSAKVCache")

    @property
    def ik(self) -> mx.array | None:
        return self._read_msa_triple()[2]

    @ik.setter
    def ik(self, value: Any) -> None:
        raise TypeError("foreign ik assignment is forbidden on PagedMSAKVCache")

    @property
    def state(self) -> tuple[mx.array | None, mx.array | None, mx.array | None]:
        return self._read_msa_triple()

    @state.setter
    def state(self, value: Any) -> None:
        raise TypeError("direct state assignment is forbidden on PagedMSAKVCache")

    def capture_l0_span(self) -> LayerPageSpan | None:
        return self._capture_l0_span_core(kind="msa")

    def restore_l0_span(self, span_ref: Any) -> None:
        if isinstance(span_ref, LayerPageSpan):
            self._apply_span_meta(span_ref)
        span = span_ref.span if isinstance(span_ref, LayerPageSpan) else span_ref
        if (
            not isinstance(span, PageSpan)
            or span.pool is not self._pool
            or self._is_reverse_order_l0_restore(span)
        ):
            arrs, off = (
                span_ref.materialize_streams(self.layer_idx)
                if isinstance(span_ref, PageSpan)
                else span_ref.materialize_streams()
            )
            if len(arrs) >= 3:
                self.restore_dense_msa(arrs[0], arrs[1], arrs[2], off)
            return
        self.set_pending_span(span, span.length)

    def set_pending_span(self, span: PageSpan, match_len: int) -> None:
        self._set_pending_span_core(span, match_len)

    def restore_dense_msa(
        self,
        keys: mx.array | None,
        values: mx.array | None,
        ik: mx.array | None,
        offset: int,
    ) -> None:
        off = int(offset)
        lease: RowLease = self._lease
        pool: PagePool = self._pool
        other_sib_populated = self._prepare_dense_restore_siblings()
        if off <= 0 or keys is None or values is None or ik is None:
            object.__setattr__(self, "_offset", 0)
            return
        k_in = keys[..., :off, :]
        v_in = values[..., :off, :]
        ik_in = ik[..., :off, :]
        if other_sib_populated and (
            lease.admitted
            or lease.pending_span is not None
            or lease.pending_blocks is not None
        ):
            cur_stream = mx.default_stream(mx.default_device())
            self._bind_if_needed(k_in, v_in, ik_in)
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
            assert streams is not None and len(streams) == 3
            extra = self._pop_extra_deps()
            if extra:
                k_in = mx.depends(k_in, extra)
                if lease.single_run:
                    v_in = mx.depends(v_in, extra)
                    ik_in = mx.depends(ik_in, extra)
            k_in = k_in if k_in.dtype == streams[0].dtype else k_in.astype(streams[0].dtype)
            v_in = v_in if v_in.dtype == streams[1].dtype else v_in.astype(streams[1].dtype)
            ik_in = ik_in if ik_in.dtype == streams[2].dtype else ik_in.astype(streams[2].dtype)
            if lease.single_run:
                rk, rv, rik = self._ensure_run_views()
                object.__getattribute__(self, "_split_deps").clear()
                kq = pool._kq
                rk = kq.kv_append_strided(rk, k_in, 0)
                rv = kq.kv_append_strided(rv, v_in, 0)
                rik = kq.kv_append_strided(rik, ik_in, 0)
                object.__setattr__(self, "_run_k", rk)
                object.__setattr__(self, "_run_v", rv)
                object.__setattr__(self, "_run_ik", rik)
                pool.note_slab_write(
                    self.layer_idx,
                    lease.extent_id,
                    (rk, rv, rik),
                    lease_id=lease._holder_key,
                )
                mx.async_eval(rk, rv, rik)
            else:
                res = pool.scatter_lease_layer(
                    lease, self.layer_idx, [k_in, v_in, ik_in], 0, stream=cur_stream
                )
                object.__setattr__(self, "_split_deps", list(res))
                mx.async_eval(*res)
            object.__setattr__(self, "_offset", off)
            pool.note_layer_appended(
                lease, off, prev_offset=0, stream=cur_stream, layer_idx=self.layer_idx
            )
            lease.committed = max(lease.committed, off)
            return
        self._append_msa_core(k_in, v_in, ik_in)
        eval_arrs = self.pool_eval_arrays()
        if eval_arrs:
            mx.async_eval(*eval_arrs)
        lease.committed = max(lease.committed, off)

    def _detached_dense_copy(self) -> MSAKVCache:
        self.sync_pending_offset()
        out = self._finalize_dense_copy(MSAKVCache())
        off = self.offset
        if off <= 0:
            return self._attach_pending_deps_to_dense(out)
        lease: RowLease = self._lease
        if not lease.admitted:
            span = lease.pending_span
            plen = min(off, int(lease.pending_len))
            if (
                span is None
                or plen <= 0
                or self._pool.layer_streams(self.layer_idx) is None
            ):
                return self._attach_pending_deps_to_dense(out)
            dk, dv, dik = self._pool.gather_pages_layer(
                self.layer_idx, span.pages, 0, plen
            )
            out.keys, out.values, out.ik = dk, dv, dik
            out.offset = plen
            self._attach_pending_deps_to_dense(out, eval_now=False)
            mx.async_eval(out.keys, out.values, out.ik)
            return out
        k, v, ik = self._read_msa_triple()
        if k is None or v is None or ik is None:
            return self._attach_pending_deps_to_dense(out)
        kc, vc, ikc = owned_copy(k), owned_copy(v), owned_copy(ik)
        out.keys, out.values, out.ik = kc, vc, ikc
        out.offset = off
        self._attach_pending_deps_to_dense(out, eval_now=False)
        mx.async_eval(out.keys, out.values, out.ik)
        return out

    def prefix_cache_snapshot(self) -> dict[str, Any]:
        dense = self._detached_dense_copy()
        return {"state": dense.state, "meta_state": dense.meta_state}

    def prefix_cache_restore(self, snapshot: dict[str, Any]) -> None:
        st = snapshot.get("state")
        if st is None or len(st) < 3 or st[0] is None or st[1] is None or st[2] is None:
            self.restore_dense_msa(None, None, None, 0)
            return
        off = int(st[0].shape[2])
        self.restore_dense_msa(st[0], st[1], st[2], off)


class PagedNemochonkAttnCache(PagedCacheBase, NemochonkAttnCache):
    """Single-row 3-stream (K, V, ik) paged attention cache for ``nemochonk``."""

    is_plain_kv = False
    is_paged = True
    is_paged_nemochonk = True
    is_pooled = True
    _is_single_row_cache = True
    kv_quant_unsupported = True
    holds_config_pools = True
    preserve_auxiliary_kv_state = True
    row_batch_merge = True
    to_batch = refusals.refuse_batch
    extract = refusals.no_extract

    def __new__(cls, *args: Any, **kwargs: Any):
        if not args and not kwargs:
            return NemochonkAttnCache()
        return super().__new__(cls)

    def __init__(
        self,
        pool: PagePool,
        lease: RowLease,
        layer_idx: int,
        *,
        template: Any = None,
    ) -> None:
        object.__setattr__(
            self, "_tail_cap", int(getattr(template, "_tail_cap", 64))
        )
        object.__setattr__(self, "_run_k", None)
        object.__setattr__(self, "_run_v", None)
        object.__setattr__(self, "_run_ik", None)
        self._init_paged_base(pool, lease, layer_idx, template=template)

    @classmethod
    def create(
        cls,
        pool: PagePool,
        lease: RowLease,
        layer_idx: int,
        *,
        template: Any = None,
    ) -> "PagedNemochonkAttnCache":
        return cls(pool, lease, layer_idx, template=template)

    def _run_view_arrays(self) -> tuple[mx.array, ...]:
        return tuple(
            a
            for a in (
                object.__getattribute__(self, "_run_k"),
                object.__getattribute__(self, "_run_v"),
                object.__getattribute__(self, "_run_ik"),
            )
            if isinstance(a, mx.array)
        )

    def _clear_run_views(self) -> None:
        object.__setattr__(self, "_run_k", None)
        object.__setattr__(self, "_run_v", None)
        object.__setattr__(self, "_run_ik", None)
        object.__setattr__(self, "_run_version", -1)

    def _cursor_extra_state(self) -> dict[str, Any]:
        return {
            "run_k": object.__getattribute__(self, "_run_k"),
            "run_v": object.__getattribute__(self, "_run_v"),
            "run_ik": object.__getattribute__(self, "_run_ik"),
        }

    def _restore_cursor_extra_state(self, snap: dict[str, Any]) -> None:
        object.__setattr__(self, "_run_k", snap.get("run_k"))
        object.__setattr__(self, "_run_v", snap.get("run_v"))
        object.__setattr__(self, "_run_ik", snap.get("run_ik"))

    def _ensure_run_views(self) -> tuple[mx.array, mx.array, mx.array]:
        lease: RowLease = self._lease
        rk = object.__getattribute__(self, "_run_k")
        rv = object.__getattribute__(self, "_run_v")
        rik = object.__getattribute__(self, "_run_ik")
        ver = object.__getattribute__(self, "_run_version")
        if rk is None or rv is None or rik is None or ver != lease.layout_version:
            rk, rv, rik = self._pool.run_views_for_layer(lease, self.layer_idx)
            object.__setattr__(self, "_run_k", rk)
            object.__setattr__(self, "_run_v", rv)
            object.__setattr__(self, "_run_ik", rik)
            object.__setattr__(self, "_run_version", lease.layout_version)
        return rk, rv, rik

    def _bind_if_needed(
        self, keys: mx.array, values: mx.array, ik: mx.array
    ) -> None:
        pool: PagePool = self._pool
        existing = pool.layer_streams(self.layer_idx)
        if existing is not None:
            if len(existing) != 3:
                raise ValueError(
                    f"PagedNemochonkAttnCache layer {self.layer_idx} expected "
                    f"3 streams, got {len(existing)}"
                )
            return
        if self._lease.no_grow > 0:
            raise RuntimeError(
                "paged_no_grow violation: cannot bind layer inside "
                "droppable graph build"
            )
        if (
            keys.ndim != 4
            or values.ndim != 4
            or not (ik.ndim == 3 or (ik.ndim == 4 and int(ik.shape[1]) == 1))
            or int(keys.shape[0]) != 1
            or int(values.shape[0]) != 1
            or int(ik.shape[0]) != 1
            or int(keys.shape[2]) != int(values.shape[2])
            or int(keys.shape[2]) != int(ik.shape[-2])
            or not bool(pool.allow_latent)
        ):
            if (
                keys.ndim == 4
                and values.ndim == 4
                and int(keys.shape[0]) == 1
                and int(values.shape[0]) == 1
            ):
                pool.refuse_layer(self.layer_idx)
            raise ValueError(
                f"PagedNemochonkAttnCache layer {self.layer_idx} incompatible "
                f"shapes K={tuple(keys.shape)}, V={tuple(values.shape)}, "
                f"ik={tuple(ik.shape)} (allow_latent={pool.allow_latent})"
            )
        ik_dim = int(ik.shape[-1])
        kq = pool._kq
        specs = [
            kq.KVStream(int(keys.shape[1]), int(keys.shape[3]), 1, keys.dtype),
            kq.KVStream(int(values.shape[1]), int(values.shape[3]), 1, values.dtype),
            kq.KVStream(1, ik_dim, 1, ik.dtype),
        ]
        try:
            pool.bind_layer(self.layer_idx, specs)
        except ValueError:
            if pool.layer_streams(self.layer_idx) is None:
                pool.refuse_layer(self.layer_idx)
            raise

    def _prepare_row_for_append(
        self,
        keys: mx.array,
        values: mx.array,
        ik: mx.array,
        cur_stream: Any,
    ) -> int:
        self._bind_if_needed(keys, values, ik)
        return self._prepare_admit_and_grow(
            int(keys.shape[2]), cur_stream=cur_stream
        )

    def append(self, keys: mx.array, values: mx.array, ik: mx.array) -> bool:
        cur_stream = mx.default_stream(mx.default_device())
        prev = self._prepare_row_for_append(keys, values, ik, cur_stream)
        pool: PagePool = self._pool
        lease: RowLease = self._lease
        n = int(keys.shape[2])
        new_off = prev + n
        streams = pool.layer_streams(self.layer_idx)
        assert streams is not None and len(streams) == 3
        extra = self._pop_extra_deps() if n > 0 else []
        ik_4d = ik if ik.ndim == 4 else ik[:, None, :, :]
        if extra:
            keys = mx.depends(keys, extra)
            if lease.single_run:
                values = mx.depends(values, extra)
                ik_4d = mx.depends(ik_4d, extra)
        k_in = keys if keys.dtype == streams[0].dtype else keys.astype(streams[0].dtype)
        v_in = values if values.dtype == streams[1].dtype else values.astype(streams[1].dtype)
        ik_in = ik_4d if ik_4d.dtype == streams[2].dtype else ik_4d.astype(streams[2].dtype)
        if lease.single_run:
            rk, rv, rik = self._ensure_run_views()
            object.__getattribute__(self, "_split_deps").clear()
            kq = pool._kq
            rk = kq.kv_append_strided(rk, k_in, prev)
            rv = kq.kv_append_strided(rv, v_in, prev)
            rik = kq.kv_append_strided(rik, ik_in, prev)
            object.__setattr__(self, "_run_k", rk)
            object.__setattr__(self, "_run_v", rv)
            object.__setattr__(self, "_run_ik", rik)
            pool.note_slab_write(
                self.layer_idx,
                lease.extent_id,
                (rk, rv, rik),
                lease_id=lease._holder_key,
            )
        elif kq_has_paged_batch_ops(pool._kq):
            res = pool.append_leases_layer(
                [lease],
                self.layer_idx,
                [k_in, v_in, ik_in],
                [prev],
                stream=cur_stream,
            )
            if res:
                object.__setattr__(self, "_split_deps", list(res))
        else:
            res = pool.scatter_lease_layer(
                lease,
                self.layer_idx,
                [k_in, v_in, ik_in],
                prev,
                stream=cur_stream,
            )
            if res:
                object.__setattr__(self, "_split_deps", list(res))
        object.__setattr__(self, "_offset", new_off)
        pool.note_layer_appended(
            lease,
            new_off,
            prev_offset=prev,
            stream=cur_stream,
            layer_idx=self.layer_idx,
        )
        return False

    def make_pool_ref(
        self,
        *,
        stream_indices: Sequence[int] | None = None,
        length: int | None = None,
    ) -> tuple[Any, int]:
        ln = self.offset if length is None else int(length)
        return self._pool.make_sdpa_pool_ref(
            [self._lease], self.layer_idx, [ln], stream_indices=stream_indices
        )

    @property
    def base_len(self) -> int:
        return self.offset

    @property
    def tail_len(self) -> int:
        return 0

    @property
    def _kb(self) -> mx.array | None:
        if self.offset <= 0:
            return None
        return self.kv_full()[0]

    @property
    def _vb(self) -> mx.array | None:
        if self.offset <= 0:
            return None
        return self.kv_full()[1]

    @property
    def _ib(self) -> mx.array | None:
        if self.offset <= 0:
            return None
        return self.ik_full()

    def kv_full(self) -> tuple[mx.array, mx.array]:
        off = int(object.__getattribute__(self, "_offset"))
        lease: RowLease = self._lease
        if off <= 0 or self._pool.layer_streams(self.layer_idx) is None:
            raise RuntimeError("PagedNemochonkAttnCache.kv_full on empty cache")
        if not lease.admitted:
            span = lease.pending_span
            take = min(off, int(lease.pending_len))
            if span is None or take <= 0:
                raise RuntimeError("PagedNemochonkAttnCache.kv_full on empty cache")
            gk, gv = self._pool.gather_pages_layer(
                self.layer_idx, span.pages, 0, take, stream_indices=(0, 1)
            )
            return gk, gv
        if lease.single_run:
            rk, rv, _ = self._ensure_run_views()
            return rk[..., :off, :], rv[..., :off, :]
        gk, gv = self._pool.gather_lease_layer(
            lease, self.layer_idx, 0, off, stream_indices=(0, 1)
        )
        return gk, gv

    def ik_full(self) -> mx.array:
        off = int(object.__getattribute__(self, "_offset"))
        lease: RowLease = self._lease
        if off <= 0 or self._pool.layer_streams(self.layer_idx) is None:
            raise RuntimeError("PagedNemochonkAttnCache.ik_full on empty cache")
        if not lease.admitted:
            span = lease.pending_span
            take = min(off, int(lease.pending_len))
            if span is None or take <= 0:
                raise RuntimeError("PagedNemochonkAttnCache.ik_full on empty cache")
            (gik,) = self._pool.gather_pages_layer(
                self.layer_idx, span.pages, 0, take, stream_indices=(2,)
            )
            return gik.reshape(1, take, -1)
        if lease.single_run:
            _, _, rik = self._ensure_run_views()
            return rik[..., :off, :].reshape(1, off, -1)
        (gik,) = self._pool.gather_lease_layer(
            lease, self.layer_idx, 0, off, stream_indices=(2,)
        )
        return gik.reshape(1, off, -1)

    def kv_segments(self):
        kb, vb = self.kv_full()
        off = int(kb.shape[2])
        return kb, kb[..., :0, :], vb, vb[..., :0, :], off, off

    def ik_segments(self, dtype: mx.Dtype):
        bb = self.ik_full()
        if bb.dtype != dtype:
            bb = bb.astype(dtype)
        return bb, bb[:, :0, :]

    @property
    def keys(self) -> mx.array | None:
        if self.offset <= 0:
            return None
        return self.kv_full()[0]

    @keys.setter
    def keys(self, value: Any) -> None:
        raise TypeError("foreign keys assignment is forbidden on PagedNemochonkAttnCache")

    @property
    def values(self) -> mx.array | None:
        if self.offset <= 0:
            return None
        return self.kv_full()[1]

    @values.setter
    def values(self, value: Any) -> None:
        raise TypeError("foreign values assignment is forbidden on PagedNemochonkAttnCache")

    @property
    def ik(self) -> mx.array | None:
        if self.offset <= 0:
            return None
        return self.ik_full()

    @ik.setter
    def ik(self, value: Any) -> None:
        raise TypeError("foreign ik assignment is forbidden on PagedNemochonkAttnCache")

    @property
    def state(self):
        if self.offset <= 0:
            return (None, None, None)
        k, v = self.kv_full()
        ik = self.ik_full()
        return (k, v, ik)

    @state.setter
    def state(self, v):
        raise TypeError("direct state assignment is forbidden on PagedNemochonkAttnCache")

    def capture_l0_span(self) -> LayerPageSpan | None:
        return self._capture_l0_span_core(kind="nemochonk")

    def restore_l0_span(self, span_ref: Any) -> None:
        if isinstance(span_ref, LayerPageSpan):
            self._apply_span_meta(span_ref)
        span = span_ref.span if isinstance(span_ref, LayerPageSpan) else span_ref
        if (
            not isinstance(span, PageSpan)
            or span.pool is not self._pool
            or self._is_reverse_order_l0_restore(span)
        ):
            arrs, off = (
                span_ref.materialize_streams(self.layer_idx)
                if isinstance(span_ref, PageSpan)
                else span_ref.materialize_streams()
            )
            if len(arrs) >= 3:
                self.restore_dense_nemochonk(
                    arrs[0], arrs[1], arrs[2].reshape(1, off, -1), off
                )
            return
        self.set_pending_span(span, span.length)

    def set_pending_span(self, span: PageSpan, match_len: int) -> None:
        self._set_pending_span_core(span, match_len)

    def restore_dense_nemochonk(
        self,
        keys: mx.array | None,
        values: mx.array | None,
        ik: mx.array | None,
        offset: int,
    ) -> None:
        off = int(offset)
        lease: RowLease = self._lease
        pool: PagePool = self._pool
        other_sib_populated = self._prepare_dense_restore_siblings()
        if off <= 0 or keys is None or values is None or ik is None:
            object.__setattr__(self, "_offset", 0)
            return
        k_in = keys[..., :off, :]
        v_in = values[..., :off, :]
        ik_3d = ik[:, :off, :] if ik.ndim == 3 else ik[:, 0, :off, :]
        if other_sib_populated and (
            lease.admitted
            or lease.pending_span is not None
            or lease.pending_blocks is not None
        ):
            cur_stream = mx.default_stream(mx.default_device())
            self._bind_if_needed(k_in, v_in, ik_3d)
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
            assert streams is not None and len(streams) == 3
            extra = self._pop_extra_deps()
            ik_4d = ik_3d[:, None, :, :]
            if extra:
                k_in = mx.depends(k_in, extra)
                if lease.single_run:
                    v_in = mx.depends(v_in, extra)
                    ik_4d = mx.depends(ik_4d, extra)
            k_in = k_in if k_in.dtype == streams[0].dtype else k_in.astype(streams[0].dtype)
            v_in = v_in if v_in.dtype == streams[1].dtype else v_in.astype(streams[1].dtype)
            ik_in = ik_4d if ik_4d.dtype == streams[2].dtype else ik_4d.astype(streams[2].dtype)
            if lease.single_run:
                rk, rv, rik = self._ensure_run_views()
                object.__getattribute__(self, "_split_deps").clear()
                kq = pool._kq
                rk = kq.kv_append_strided(rk, k_in, 0)
                rv = kq.kv_append_strided(rv, v_in, 0)
                rik = kq.kv_append_strided(rik, ik_in, 0)
                object.__setattr__(self, "_run_k", rk)
                object.__setattr__(self, "_run_v", rv)
                object.__setattr__(self, "_run_ik", rik)
                pool.note_slab_write(
                    self.layer_idx,
                    lease.extent_id,
                    (rk, rv, rik),
                    lease_id=lease._holder_key,
                )
                mx.async_eval(rk, rv, rik)
            else:
                res = pool.scatter_lease_layer(
                    lease, self.layer_idx, [k_in, v_in, ik_in], 0, stream=cur_stream
                )
                object.__setattr__(self, "_split_deps", list(res))
                mx.async_eval(*res)
            object.__setattr__(self, "_offset", off)
            pool.note_layer_appended(
                lease, off, prev_offset=0, stream=cur_stream, layer_idx=self.layer_idx
            )
            lease.committed = max(lease.committed, off)
            return
        self.append(k_in, v_in, ik_3d)
        eval_arrs = self.pool_eval_arrays()
        if eval_arrs:
            mx.async_eval(*eval_arrs)
        lease.committed = max(lease.committed, off)

    def _detached_dense_copy(self, *, eval_now: bool = True) -> NemochonkAttnCache:
        self.sync_pending_offset()
        out = self._finalize_dense_copy(NemochonkAttnCache(self._tail_cap))
        off = self.offset
        if off <= 0:
            return self._attach_pending_deps_to_dense(out, eval_now=eval_now)
        lease: RowLease = self._lease
        if not lease.admitted:
            span = lease.pending_span
            plen = min(off, int(lease.pending_len))
            if (
                span is None
                or plen <= 0
                or self._pool.layer_streams(self.layer_idx) is None
            ):
                return self._attach_pending_deps_to_dense(out, eval_now=eval_now)
            dk, dv, dik4 = self._pool.gather_pages_layer(
                self.layer_idx, span.pages, 0, plen
            )
            dik = dik4.reshape(1, plen, -1)
            out._kb, out._vb, out._ib = dk, dv, dik
            out.offset = plen
            self._attach_pending_deps_to_dense(out, eval_now=False)
            if eval_now:
                mx.async_eval(out._kb, out._vb, out._ib)
            return out
        k, v = self.kv_full()
        ik = self.ik_full()
        kc, vc, ikc = owned_copy(k), owned_copy(v), owned_copy(ik)
        out._kb, out._vb, out._ib = kc, vc, ikc
        out.offset = off
        self._attach_pending_deps_to_dense(out, eval_now=False)
        if eval_now:
            mx.async_eval(out._kb, out._vb, out._ib)
        return out

    def prefix_cache_snapshot(self) -> dict[str, Any]:
        dense = self._detached_dense_copy()
        return {"state": dense.state, "meta_state": dense.meta_state}

    def prefix_cache_restore(self, snapshot: dict[str, Any]) -> None:
        st = snapshot.get("state")
        if st is None or len(st) < 3 or st[0] is None or st[1] is None or st[2] is None:
            self.restore_dense_nemochonk(None, None, None, 0)
            return
        off = int(st[0].shape[2])
        self.restore_dense_nemochonk(st[0], st[1], st[2], off)

    @classmethod
    def merge(cls, entries: list[Any], prefix_lens: list[int] | None = None) -> Any:
        if prefix_lens is not None:
            if len(entries) != 1:
                return None
            e, p = entries[0], int(prefix_lens[0])
            if isinstance(e, PagedNemochonkAttnCache):
                d = e._detached_dense_copy()
                if p < d.offset:
                    d.trim(d.offset - p)
                return d
            return NemochonkAttnCache.merge(entries, prefix_lens)
        if (
            len(entries) == 1
            and type(entries[0]) is PagedBatchNemochonkAttnCache
            and entries[0].all_rows_compatible()
            and entries[0].pool.supports_paged_view
            and kq_has_paged_batch_ops(entries[0].pool._kq)
        ):
            return entries[0]
        flat: list[Any] = []
        merged_deps: list[mx.array] = []
        merged_extra_deps: list[mx.array] = []
        for e in entries:
            if isinstance(e, BatchNemochonkAttnCache):
                flat.extend(e.rows)
                if isinstance(e, PagedBatchNemochonkAttnCache):
                    merged_deps.extend(
                        a for a in e._batch_deps if isinstance(a, mx.array)
                    )
                    merged_extra_deps.extend(
                        a for a in e._extra_deps if isinstance(a, mx.array)
                    )
            else:
                flat.append(e)
        if (
            flat
            and all(isinstance(r, PagedNemochonkAttnCache) for r in flat)
            and len({id(r.pool) for r in flat}) == 1
            and len({r.layer_idx for r in flat}) == 1
            and flat[0].pool.supports_paged_view
            and kq_has_paged_batch_ops(flat[0].pool._kq)
        ):
            if len(flat) > 1:
                for r in flat:
                    r.lease.set_hit_route("batch")
            out_b = PagedBatchNemochonkAttnCache(
                flat[0].pool, flat[0].layer_idx, flat
            )
            if merged_deps:
                out_b._batch_deps = merged_deps
            if merged_extra_deps:
                out_b.note_extra_deps(merged_extra_deps)
            merge_template_flags(out_b, *entries)
            return out_b
        row_extra_deps = [
            a
            for r in flat
            if isinstance(r, PagedNemochonkAttnCache)
            for a in r._pending_dense_deps()
        ]
        dense_rows = [
            r._detached_dense_copy(eval_now=False)
            if isinstance(r, PagedNemochonkAttnCache)
            else r
            for r in flat
        ]
        out_dense = BatchNemochonkAttnCache.merge(dense_rows)
        _attach_deps_to_dense_nemochonk_batch(
            out_dense,
            (*merged_deps, *merged_extra_deps, *row_extra_deps),
            eval_now=False,
        )
        _eval_dense_nemochonk_arrays(out_dense)
        merge_template_flags(out_dense, *entries)
        return out_dense


class PagedBatchNemochonkAttnCache(PagedRowBatchBase, BatchNemochonkAttnCache):
    """Batched 3-stream paged cache for ``nemochonk`` using ``kv_pool_append``
    and pool sparse/dense attention kernels."""

    is_paged = True
    is_paged_batch = True
    is_paged_nemochonk = True
    is_pooled = True
    holds_row_caches = True

    def __init__(
        self,
        pool: PagePool,
        layer_idx: int,
        rows: Sequence[PagedNemochonkAttnCache],
        *,
        template: Any = None,
    ) -> None:
        BatchNemochonkAttnCache.__init__(self, list(rows))
        self._init_batch_base(
            pool, layer_idx, template=template, sources=rows
        )

    @classmethod
    def merge(cls, caches: Sequence[Any]) -> BatchNemochonkAttnCache:
        if not caches:
            raise ValueError("Cannot merge empty cache list")
        if (
            len(caches) == 1
            and type(caches[0]) is cls
            and caches[0].all_rows_compatible()
            and caches[0].pool.supports_paged_view
            and kq_has_paged_batch_ops(caches[0].pool._kq)
        ):
            return caches[0]
        return PagedNemochonkAttnCache.merge(list(caches))

    def all_rows_compatible(self) -> bool:
        return bool(self.rows) and all(
            isinstance(r, PagedNemochonkAttnCache)
            and r.pool is self.pool
            and r.layer_idx == self.layer_idx
            for r in self.rows
        )

    def all_rows_active_paged(
        self, subset: Sequence[NemochonkAttnCache] | None = None
    ) -> bool:
        target = self.rows if subset is None else subset
        return bool(target) and all(
            isinstance(r, PagedNemochonkAttnCache)
            and r.pool is self.pool
            and r.layer_idx == self.layer_idx
            and r.lease.admitted
            for r in target
        )

    def make_pool_ref(
        self,
        subset: Sequence[PagedNemochonkAttnCache] | None = None,
        *,
        stream_indices: Sequence[int] | None = None,
    ) -> tuple[Any, int]:
        rows = self.rows if subset is None else subset
        leases = [r.lease for r in rows]  # type: ignore[union-attr]
        lens = [int(r.offset) for r in rows]
        return self.pool.make_sdpa_pool_ref(
            leases, self.layer_idx, lens, stream_indices=stream_indices
        )

    def append_batch(
        self, keys: mx.array, values: mx.array, ik: mx.array
    ) -> None:
        B, _, L, _ = keys.shape
        if len(self.rows) != B:
            raise ValueError(
                f"PagedBatchNemochonkAttnCache holds {len(self.rows)} rows, got batch {B}"
            )
        if L <= 0 or not self.rows:
            return
        cur_stream = mx.default_stream(mx.default_device())
        if kq_has_paged_batch_ops(self.pool._kq) and self.all_rows_compatible():
            for b, row_c in enumerate(self.rows):
                assert isinstance(row_c, PagedNemochonkAttnCache)
                row_c._prepare_row_for_append(
                    keys[b : b + 1],
                    values[b : b + 1],
                    ik[b : b + 1],
                    cur_stream,
                )
            streams = self.pool.layer_streams(self.layer_idx)
            assert streams is not None and len(streams) == 3
            k_in = (
                keys
                if keys.dtype == streams[0].dtype
                else keys.astype(streams[0].dtype)
            )
            n_ed = len(self._extra_deps)
            row_extra_counts: list[tuple[list[mx.array], int]] = []
            all_deps: list[mx.array] = [*self._extra_deps, *self._batch_deps]
            for r in self.rows:
                if isinstance(r, PagedNemochonkAttnCache):
                    red = object.__getattribute__(r, "_extra_deps")
                    if red:
                        all_deps.extend(red)
                        row_extra_counts.append((red, len(red)))
            if all_deps:
                k_in = mx.depends(k_in, all_deps)
            v_in = (
                values
                if values.dtype == streams[1].dtype
                else values.astype(streams[1].dtype)
            )
            ik_4d = ik if ik.ndim == 4 else ik[:, None, :, :]
            ik_in = (
                ik_4d
                if ik_4d.dtype == streams[2].dtype
                else ik_4d.astype(streams[2].dtype)
            )
            prev_offsets = [int(r.offset) for r in self.rows]
            leases = [r.lease for r in self.rows]  # type: ignore[union-attr]
            res = self.pool.append_leases_layer(
                leases,
                self.layer_idx,
                [k_in, v_in, ik_in],
                prev_offsets,
                stream=cur_stream,
            )
            if n_ed:
                del self._extra_deps[:n_ed]
            for red, cnt in row_extra_counts:
                del red[:cnt]
            self._batch_deps = list(res)
            for r, prev in zip(self.rows, prev_offsets):
                assert isinstance(r, PagedNemochonkAttnCache)
                new_off = prev + L
                object.__setattr__(r, "_offset", new_off)
                r._invalidate_run_view()
                self.pool.note_layer_appended(
                    r.lease,
                    new_off,
                    prev_offset=prev,
                    stream=cur_stream,
                    layer_idx=self.layer_idx,
                )
            return
        for b, r in enumerate(self.rows):
            if isinstance(r, PagedNemochonkAttnCache):
                r._prepare_row_for_append(
                    keys[b : b + 1], values[b : b + 1], ik[b : b + 1], cur_stream
                )
        n_ed = len(self._extra_deps)
        prev_deps = [*self._extra_deps, *self._batch_deps]
        keys_dep = mx.depends(keys, prev_deps) if prev_deps else keys
        values_dep = mx.depends(values, prev_deps) if prev_deps else values
        ik_dep = mx.depends(ik, prev_deps) if prev_deps else ik
        for b, r in enumerate(self.rows):
            r.append(keys_dep[b : b + 1], values_dep[b : b + 1], ik_dep[b : b + 1])
        if n_ed:
            del self._extra_deps[:n_ed]
        self._batch_deps = []

    @classmethod
    def ingest_dense_nemochonk_for_batch(
        cls,
        pool: PagePool,
        leases: Sequence[RowLease],
        layer_idx: int,
        cb: Any,
    ) -> "PagedBatchNemochonkAttnCache":
        """Ingest dense ``BatchNemochonkAttnCache`` or single-row
        ``NemochonkAttnCache`` into ``pool`` using pre-created shared ``leases``."""
        src_rows = list(cb.rows) if isinstance(cb, BatchNemochonkAttnCache) else [cb]
        if len(src_rows) != len(leases):
            raise ValueError(
                f"ingest_dense_nemochonk_for_batch row count {len(src_rows)} "
                f"!= leases {len(leases)}"
            )
        out_rows: list[PagedNemochonkAttnCache] = []
        for src, lease in zip(src_rows, leases):
            rc = PagedNemochonkAttnCache.create(
                pool,
                lease,
                layer_idx,
                template=src,
            )
            if int(src.offset) > 0:
                k, v = src.kv_full()
                ik = src.ik_full()
                rc.restore_dense_nemochonk(k, v, ik, int(src.offset))
            out_rows.append(rc)
        return cls(pool, layer_idx, out_rows, template=cb)

    def extend(self, other: Any) -> None:
        if isinstance(other, PagedBatchNemochonkAttnCache) and (
            other.pool is not self.pool or other.layer_idx != self.layer_idx
        ):
            raise ValueError(
                "PagedBatchNemochonkAttnCache.extend requires matching pool "
                "and layer_idx"
            )
        other_rows = (
            other.rows if isinstance(other, BatchNemochonkAttnCache) else [other]
        )
        if not self.all_rows_compatible() or any(
            not isinstance(r, PagedNemochonkAttnCache)
            or r.pool is not self.pool
            or r.layer_idx != self.layer_idx
            for r in other_rows
        ):
            raise ValueError(
                "PagedBatchNemochonkAttnCache.extend requires compatible "
                "paged rows on the same pool and layer"
            )
        self.rows.extend(other_rows)
        self._transfer_extend_deps(other)
        if isinstance(other, BatchNemochonkAttnCache):
            other.rows.clear()

    @property
    def state(self):
        deps = tuple(
            a
            for a in (*self._extra_deps, *self._batch_deps)
            if isinstance(a, mx.array)
        )
        out = []
        for bi, r in enumerate(self.rows):
            row_arrs = tuple(r.pool_eval_arrays())
            if bi == 0 and deps:
                row_arrs = deps + row_arrs
            out.append(row_arrs)
        return out

    def filter(self, batch_indices: Any) -> None:
        keep_raw = (
            batch_indices.tolist()
            if isinstance(batch_indices, mx.array)
            else list(batch_indices)
        )
        n = len(self.rows)
        keep = [int(i) + n if int(i) < 0 else int(i) for i in keep_raw]
        keep_set = set(keep)
        dropped = [r for idx, r in enumerate(self.rows) if idx not in keep_set]
        self.rows = [self.rows[i] for i in keep]
        if not keep:
            self._batch_deps = []
            self._extra_deps = []
        if dropped:
            from gmlx.cache.kv_cache import release_prompt_cache

            release_prompt_cache(dropped, exclude=self.rows)

    def extract(self, idx: int) -> NemochonkAttnCache:
        ri = int(idx)
        out = self._finalize_dense_batch(
            self.rows[ri]._detached_dense_copy(eval_now=False)
        )
        self._attach_pending_deps_to_dense(out, row_idx=ri, eval_now=False)
        _eval_dense_nemochonk_arrays(out)
        return out

    def to_dense_batch(self) -> BatchNemochonkAttnCache:
        out = self._finalize_dense_batch(
            BatchNemochonkAttnCache(
                [r._detached_dense_copy(eval_now=False) for r in self.rows]
            )
        )
        _attach_deps_to_dense_nemochonk_batch(
            out, (*self._extra_deps, *self._batch_deps), eval_now=False
        )
        _eval_dense_nemochonk_arrays(out)
        return out
