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

import logging
from typing import Any, Sequence

import mlx.core as mx

from gmlx.cache import refusals
from gmlx.cache.page_pool import (
    LayerPageSpan,
    PagePool,
    PagePoolOutOfMemoryError,
    PageSpan,
    RowLease,
    owned_copy,
)
from gmlx.cache.paged_kv import (
    PagedBatchKVCache,
    PagedKVCache,
    _copy_template_flags,
    kq_has_paged_batch_ops,
)
from gmlx.models.hy_v4.model import BatchHyV4KVCache, HyV4KVCache
from gmlx.models.hy_v4_flash.model import HyV4FlashKVCache
from gmlx.models.minimax_m3 import MSAKVCache
from gmlx.models.nemochonk.cache import (
    BatchNemochonkAttnCache,
    NemochonkAttnCache,
)

_log = logging.getLogger(__name__)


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

    def _new_dense_fallback(self) -> HyV4KVCache:
        return HyV4KVCache()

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

    def _new_dense_fallback(self) -> HyV4FlashKVCache:
        return HyV4FlashKVCache()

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
            and caches[0].is_active_paged
            and all(
                not getattr(r, "_dense_fallback", False)
                for r in caches[0].rows
            )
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
                and c.is_active_paged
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
                isinstance(c, PagedKVCache)
                and not c._dense_fallback
                and c.pool.allow_latent
                for c in flat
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
                    object.__getattribute__(out_pb, "_extra_deps").extend(
                        merged_extra_deps
                    )
            return out_pb

        dense_list: list[Any] = []
        has_aux = any(
            getattr(c, "preserve_auxiliary_kv_state", False) for c in caches
        )
        has_unsup = any(
            getattr(c, "kv_quant_unsupported", False) for c in caches
        )
        for c in flat:
            if isinstance(c, PagedBatchKVCache):
                dense_list.extend(
                    c.extract(i) for i in range(c.batch_size)
                )
            elif isinstance(c, BatchKVCache):
                dense_list.extend(
                    c.extract(i) for i in range(c.batch_size)
                )
            elif isinstance(c, PagedKVCache):
                dense_list.append(c._detached_dense_copy())
            else:
                dense_list.append(c)
        out_b = BatchKVCache.merge(dense_list)
        if (merged_batch_deps or merged_extra_deps) and out_b.keys is not None:
            out_b.keys = mx.depends(
                out_b.keys, [*merged_batch_deps, *merged_extra_deps]
            )
        if has_aux:
            out_b.preserve_auxiliary_kv_state = True
        if has_unsup:
            out_b.kv_quant_unsupported = True
        return out_b


class PagedMSAKVCache(MSAKVCache):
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
        object.__setattr__(self, "_pool", pool)
        object.__setattr__(self, "_lease", lease)
        object.__setattr__(self, "layer_idx", int(layer_idx))
        object.__setattr__(self, "_offset", 0)
        object.__setattr__(self, "_run_k", None)
        object.__setattr__(self, "_run_v", None)
        object.__setattr__(self, "_run_ik", None)
        object.__setattr__(self, "_run_version", -1)
        object.__setattr__(self, "_split_deps", [])
        object.__setattr__(self, "_extra_deps", [])
        object.__setattr__(self, "_dense_fallback", False)
        object.__setattr__(self, "_dense", None)
        _copy_template_flags(self, template)
        lease.register_layer(self)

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

    @property
    def pool(self) -> PagePool:
        return object.__getattribute__(self, "_pool")

    @property
    def lease(self) -> RowLease:
        return object.__getattribute__(self, "_lease")

    @property
    def is_active_paged(self) -> bool:
        return not self._dense_fallback

    def _invalidate_run_view(self) -> None:
        object.__setattr__(self, "_run_k", None)
        object.__setattr__(self, "_run_v", None)
        object.__setattr__(self, "_run_ik", None)
        object.__setattr__(self, "_run_version", -1)
        object.__setattr__(self, "_split_deps", [])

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

    def note_extra_deps(self, arrs: Sequence[mx.array]) -> None:
        dep_list = [a for a in arrs if isinstance(a, mx.array)]
        if not dep_list:
            return
        if self._dense_fallback:
            if getattr(self._dense, "keys", None) is not None:
                from gmlx.cache.kv_append import depends_keys

                depends_keys(self._dense, dep_list)
            else:
                object.__getattribute__(self, "_extra_deps").extend(dep_list)
            return
        lease: RowLease = self._lease
        deps = object.__getattribute__(self, "_split_deps")
        if lease.admitted and lease.pages:
            self._pool.append_lease_extra_deps(
                self.layer_idx, lease, dep_list
            )
            if lease.single_run:
                for attr in ("_run_k", "_run_v", "_run_ik"):
                    prev_a = object.__getattribute__(self, attr)
                    if isinstance(prev_a, mx.array):
                        deps.append(prev_a)
                    object.__setattr__(self, attr, None)
                object.__setattr__(self, "_run_version", -1)
            deps.extend(dep_list)
        else:
            object.__getattribute__(self, "_extra_deps").extend(dep_list)

    def _fall_back_dense(self) -> MSAKVCache:
        if not self._dense_fallback:
            lease: RowLease = self._lease
            streams = self._pool.layer_streams(self.layer_idx)
            streams_ok = streams is not None and len(streams) == 3
            if streams_ok and lease.admitted and int(self._offset) > 0:
                dense = self._detached_dense_copy()
            elif (
                streams_ok
                and lease.pending_span is not None
                and int(lease.pending_len) > 0
            ):
                dense = self._materialize_pending_dense(
                    lease.pending_span, lease.pending_blocks, int(lease.pending_len)
                )
            else:
                dense = MSAKVCache()
            object.__setattr__(self, "_dense", dense)
            object.__setattr__(self, "_dense_fallback", True)
            lease.invalidate_sibling_offset_cache()
            self._invalidate_run_view()
            if streams is None:
                self._pool.refuse_layer(self.layer_idx)
            if (
                not lease.live_batch_owners()
                and all(
                    (sib := ref()) is None or sib._dense_fallback
                    for ref in list(lease._layers)
                )
            ):
                lease.release()
        return self._dense

    def _materialize_pending_dense(
        self,
        pending_span: PageSpan | None,
        pending_blocks: Any = None,
        pending_len: int = 0,
    ) -> MSAKVCache:
        pool: PagePool = self._pool
        dense = MSAKVCache()
        if (
            pending_span is None
            or pending_len <= 0
            or pool.layer_streams(self.layer_idx) is None
        ):
            return dense
        dk, dv, dik = pool.gather_pages_layer(
            self.layer_idx, pending_span.pages, 0, pending_len
        )
        mx.async_eval(dk, dv, dik)
        dense.keys = dk
        dense.values = dv
        dense.ik = dik
        dense.offset = pending_len
        return dense

    def _switch_lease_to_dense(self) -> MSAKVCache:
        lease: RowLease = self._lease
        pending_span = lease.pending_span
        pending_blocks = lease.pending_blocks
        pending_len = int(lease.pending_len)
        for ref in list(lease._layers):
            sib = ref()
            if sib is None or sib._dense_fallback:
                continue
            if (
                lease.admitted
                and int(sib._offset) > 0
                and self._pool.layer_streams(sib.layer_idx) is not None
            ):
                dense = sib._detached_dense_copy()
            elif hasattr(sib, "_materialize_pending_dense"):
                dense = sib._materialize_pending_dense(
                    pending_span, pending_blocks, pending_len
                )
            else:
                dense = sib._detached_dense_copy()
            object.__setattr__(sib, "_dense", dense)
            object.__setattr__(sib, "_dense_fallback", True)
            sib._invalidate_run_view()
        lease.release()
        return self._dense

    def _bind_if_needed(
        self, keys: mx.array, values: mx.array, ik: mx.array
    ) -> bool:
        pool: PagePool = self._pool
        existing = pool.layer_streams(self.layer_idx)
        if existing is not None:
            if len(existing) != 3:
                if self._lease.no_grow > 0:
                    raise RuntimeError(
                        "paged_no_grow violation: cannot fall back inside "
                        "droppable graph build"
                    )
                self._fall_back_dense()
                return False
            return True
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
            self._fall_back_dense()
            return False
        kq = pool._kq
        specs = [
            kq.KVStream(int(keys.shape[1]), int(keys.shape[3]), 1, keys.dtype),
            kq.KVStream(int(values.shape[1]), int(values.shape[3]), 1, values.dtype),
            kq.KVStream(int(ik.shape[1]), int(ik.shape[3]), 1, ik.dtype),
        ]
        try:
            pool.bind_layer(self.layer_idx, specs)
        except ValueError:
            self._fall_back_dense()
            return False
        except (RuntimeError, MemoryError):
            if self._lease.no_grow > 0:
                raise
            self._switch_lease_to_dense()
            return False
        return True

    def _append_msa_core(
        self, keys: mx.array, values: mx.array, ik: mx.array
    ) -> tuple[bool, int]:
        """Bind, admit, CoW, grow, and write (keys, values, ik).

        Returns ``(wrote_paged, new_off)``. When ``wrote_paged`` is False, the
        row fell back to dense and the caller must invoke ``self._dense``.
        """
        if self._dense_fallback:
            return False, 0
        if not self._bind_if_needed(keys, values, ik):
            return False, 0
        pool: PagePool = self._pool
        lease: RowLease = self._lease
        prev = int(object.__getattribute__(self, "_offset"))
        n = int(keys.shape[2])
        new_off = prev + n
        cur_stream = mx.default_stream(mx.default_device())
        try:
            if not lease.admitted:
                was_pending_attached = (
                    self.layer_idx in lease._pending_attached_layers
                )
                pool.admit_lease(lease, new_off, stream=cur_stream)
                if lease.offset != prev and prev == 0 and not was_pending_attached:
                    prev = lease.offset
                    object.__setattr__(self, "_offset", prev)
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
        except (PagePoolOutOfMemoryError, ValueError):
            if lease.no_grow > 0:
                raise RuntimeError(
                    "paged_no_grow violation: cannot grow or fall back inside "
                    "droppable graph build"
                ) from None
            _log.warning(
                "[paged-kv] PagePool exhausted on MSA layer; falling back to dense MSAKVCache"
            )
            self._switch_lease_to_dense()
            return False, 0

        streams = pool.layer_streams(self.layer_idx)
        assert streams is not None and len(streams) == 3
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
            object.__setattr__(self, "_split_deps", list(res))
        else:
            res = pool.scatter_lease_layer(
                lease,
                self.layer_idx,
                [k_in, v_in, ik_in],
                prev,
                stream=cur_stream,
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
        return True, new_off

    def update_and_fetch_msa(
        self, keys: mx.array, values: mx.array, ik: mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        extra = object.__getattribute__(self, "_extra_deps")
        if extra and int(keys.shape[2]) > 0:
            keys = mx.depends(keys, list(extra))
            extra.clear()
        ok, new_off = self._append_msa_core(keys, values, ik)
        if not ok:
            return self._dense.update_and_fetch_msa(keys, values, ik)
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
        extra = object.__getattribute__(self, "_extra_deps")
        if extra and int(keys.shape[2]) > 0:
            keys = mx.depends(keys, list(extra))
            extra.clear()
        ok, new_off = self._append_msa_core(keys, values, ik)
        if not ok:
            return self._dense.update_and_fetch_msa(keys, values, ik)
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
        if self._dense_fallback:
            d = self._dense
            if d.ik is None or d.offset <= 0:
                return None
            return d.ik[..., : d.offset, :]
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
        if self._dense_fallback:
            d = self._dense
            if d.keys is None or d.offset <= 0:
                return None, None, None
            n = int(d.offset)
            return (
                d.keys[..., :n, :],
                None if d.values is None else d.values[..., :n, :],
                None if d.ik is None else d.ik[..., :n, :],
            )
        off = int(object.__getattribute__(self, "_offset"))
        lease: RowLease = self._lease
        if off <= 0 and lease.pending_span is None:
            return None, None, None
        if not lease.admitted:
            if lease.pending_span is None:
                return None, None, None
            try:
                self._pool.admit_lease(lease, max(off, lease.pending_len))
            except (PagePoolOutOfMemoryError, ValueError):
                if lease.no_grow > 0:
                    raise RuntimeError(
                        "paged_no_grow violation: cannot admit or fall back "
                        "inside droppable graph build"
                    ) from None
                dense = self._switch_lease_to_dense()
                return dense.state
            off = int(object.__getattribute__(self, "_offset"))
        if off <= 0:
            return None, None, None
        if lease.single_run:
            rk, rv, rik = self._ensure_run_views()
            return rk[..., :off, :], rv[..., :off, :], rik[..., :off, :]
        gk, gv, gik = self._pool.gather_lease_layer(lease, self.layer_idx, 0, off)
        return gk, gv, gik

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
        raise TypeError("direct offset assignment is forbidden on PagedMSAKVCache")

    @property
    def start_pos(self) -> int:
        return 0

    @property
    def local_len(self) -> int:
        return self.offset

    @property
    def keys(self) -> mx.array | None:
        return self._read_msa_triple()[0]

    @keys.setter
    def keys(self, value: Any) -> None:
        if self._dense_fallback:
            self._dense.keys = value
            return
        raise TypeError("foreign keys assignment is forbidden on PagedMSAKVCache")

    @property
    def values(self) -> mx.array | None:
        return self._read_msa_triple()[1]

    @values.setter
    def values(self, value: Any) -> None:
        if self._dense_fallback:
            self._dense.values = value
            return
        raise TypeError("foreign values assignment is forbidden on PagedMSAKVCache")

    @property
    def ik(self) -> mx.array | None:
        return self._read_msa_triple()[2]

    @ik.setter
    def ik(self, value: Any) -> None:
        if self._dense_fallback:
            self._dense.ik = value
            return
        raise TypeError("foreign ik assignment is forbidden on PagedMSAKVCache")

    @property
    def state(self) -> tuple[mx.array | None, mx.array | None, mx.array | None]:
        return self._read_msa_triple()

    @state.setter
    def state(self, value: Any) -> None:
        if self._dense_fallback:
            self._dense.state = value
            return
        raise TypeError("direct state assignment is forbidden on PagedMSAKVCache")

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
        self._pool.note_layer_trimmed(
            self._lease, new_off, caller_key=(id(self), -1)
        )
        return drop

    def commit(self, *, stream: Any = None) -> None:
        if self._dense_fallback:
            return
        self._pool.commit_lease(self._lease, stream=stream)

    def release(self) -> None:
        object.__getattribute__(self, "_extra_deps").clear()
        if self._dense_fallback:
            return
        self._lease.release()

    def set_admission_hint(self, prompt_tokens: int, max_tokens: int) -> None:
        self._lease.set_admission_hint(prompt_tokens, max_tokens)

    def pool_eval_arrays(self) -> list[mx.array]:
        extra = [
            a
            for a in object.__getattribute__(self, "_extra_deps")
            if isinstance(a, mx.array)
        ]
        if self._dense_fallback:
            d = self._dense
            return extra + [
                a for a in (d.keys, d.values, d.ik) if isinstance(a, mx.array)
            ]
        out: list[mx.array] = list(extra)
        for attr in ("_run_k", "_run_v", "_run_ik"):
            a = object.__getattribute__(self, attr)
            if isinstance(a, mx.array):
                out.append(a)
        for dep in object.__getattribute__(self, "_split_deps"):
            if isinstance(dep, mx.array):
                out.append(dep)
        return out

    def lazy_arrays(self) -> list[mx.array]:
        return self.pool_eval_arrays()

    @property
    def nbytes(self) -> int:
        if self._dense_fallback:
            return int(self._dense.nbytes)
        off = self.offset
        if off <= 0:
            return 0
        return int(round(off * self._pool.layer_bytes_per_token(self.layer_idx)))

    def memory_profile(self, token_count: int = 0) -> Any:
        from gmlx.cache.kv_cache import CacheMemory

        if self._dense_fallback:
            return self._dense.memory_profile(token_count)
        off = self.offset
        if off <= 0:
            return CacheMemory()
        nb = int(self.nbytes)
        return CacheMemory(
            source_bytes=nb,
            bytes_per_token=nb / off if off > 0 else 0.0,
            step=1,
        )

    def admit_bytes(self) -> tuple[float, int, float]:
        if self._dense_fallback:
            off = int(self._dense.offset)
            nb = int(self._dense.nbytes)
            if off <= 0 or nb <= 0:
                return 0.0, 0, 0.0
            return nb / off, off, 0.0
        off = self.offset
        nb = int(self.nbytes)
        if off <= 0 or nb <= 0:
            return 0.0, 0, 0.0
        return nb / off, off, 0.0

    def snapshot_cursor(self) -> dict[str, Any]:
        if self._dense_fallback:
            d = self._dense
            ck = owned_copy(d.keys) if d.keys is not None else None
            cv = owned_copy(d.values) if d.values is not None else None
            cik = owned_copy(d.ik) if d.ik is not None else None
            arrs = [a for a in (ck, cv, cik) if a is not None]
            if arrs:
                mx.async_eval(*arrs)
            return {
                "dense": True,
                "keys": ck,
                "values": cv,
                "ik": cik,
                "offset": int(d.offset),
                "extra_deps": list(object.__getattribute__(self, "_extra_deps")),
            }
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
        return {
            "dense": False,
            "offset": int(object.__getattribute__(self, "_offset")),
            "run_k": object.__getattribute__(self, "_run_k"),
            "run_v": object.__getattribute__(self, "_run_v"),
            "run_ik": object.__getattribute__(self, "_run_ik"),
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

    def restore_cursor(self, snap: dict[str, Any]) -> None:
        if bool(snap.get("dense")) != bool(self._dense_fallback):
            raise RuntimeError(
                "cannot restore cursor across dense-fallback transition"
            )
        if snap.get("dense"):
            d = self._dense
            d.keys = snap["keys"]
            d.values = snap["values"]
            d.ik = snap["ik"]
            d.offset = snap["offset"]
            object.__setattr__(
                self, "_extra_deps", list(snap.get("extra_deps") or ())
            )
            return
        object.__setattr__(self, "_offset", int(snap["offset"]))
        object.__setattr__(self, "_run_k", snap["run_k"])
        object.__setattr__(self, "_run_v", snap["run_v"])
        object.__setattr__(self, "_run_ik", snap["run_ik"])
        object.__setattr__(self, "_run_version", int(snap["run_version"]))
        object.__setattr__(self, "_split_deps", list(snap.get("split_deps") or ()))
        object.__setattr__(self, "_extra_deps", list(snap.get("extra_deps") or ()))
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
            for i, pid in enumerate(lease.pages):
                ext, slot = pool._ext_slot(pid)
                if ext.owner_of(slot) is lease:
                    rows_here = max(0, min(p, lease.offset - i * p))
                    ext.fill_mark[slot] = max(ext.shared_bound[slot], rows_here)

    def capture_l0_span(self) -> LayerPageSpan | None:
        if self._dense_fallback:
            return None
        lease: RowLease = self._lease
        off = self.offset
        if (not lease.admitted and lease.pending_span is None) or off <= 0:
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
            return LayerPageSpan(
                span,
                self.layer_idx,
                kind="msa",
                kv_quant_unsupported=bool(
                    getattr(self, "kv_quant_unsupported", True)
                ),
                kv_policy_exempt=bool(
                    getattr(self, "kv_policy_exempt", False)
                ),
            )
        span = self._pool.capture_span(lease, off, retire=False, holder_refs=1)
        if span is None:
            return None
        lease._l0_capture_group = (off, span, {self.layer_idx})
        return LayerPageSpan(
            span,
            self.layer_idx,
            kind="msa",
            kv_quant_unsupported=bool(
                getattr(self, "kv_quant_unsupported", True)
            ),
            kv_policy_exempt=bool(getattr(self, "kv_policy_exempt", False)),
        )

    def restore_l0_span(self, span_ref: Any) -> None:
        if isinstance(span_ref, LayerPageSpan):
            if getattr(span_ref, "kv_quant_unsupported", False):
                object.__setattr__(self, "kv_quant_unsupported", True)
                if self._dense is not None:
                    self._dense.kv_quant_unsupported = True
            if getattr(span_ref, "kv_policy_exempt", False):
                object.__setattr__(self, "kv_policy_exempt", True)
                if self._dense is not None:
                    self._dense.kv_policy_exempt = True
        if self._dense_fallback:
            arrs, off = (
                span_ref.materialize_streams(self.layer_idx)
                if isinstance(span_ref, PageSpan)
                else span_ref.materialize_streams()
            )
            if len(arrs) >= 3:
                self.restore_dense_msa(arrs[0], arrs[1], arrs[2], off)
            return
        span = span_ref.span if isinstance(span_ref, LayerPageSpan) else span_ref
        if not isinstance(span, PageSpan) or span.pool is not self._pool:
            arrs, off = (
                span_ref.materialize_streams(self.layer_idx)
                if isinstance(span_ref, PageSpan)
                else span_ref.materialize_streams()
            )
            if len(arrs) >= 3:
                self.restore_dense_msa(arrs[0], arrs[1], arrs[2], off)
            return
        lease: RowLease = self._lease
        other_sib_pop = any(
            (sib := ref()) is not None
            and sib is not self
            and not getattr(sib, "_dense_fallback", False)
            and int(sib.offset) > 0
            for ref in list(lease._layers)
        ) or lease.has_other_populated_batch_owner(self)
        if (
            self.offset == 0
            and self.layer_idx not in lease._pending_attached_layers
            and self.layer_idx not in lease._touched_layers
            and lease.pending_span is not span
            and other_sib_pop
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
        if self._dense_fallback:
            arrs, _ = span.materialize_streams(self.layer_idx)
            if len(arrs) >= 3:
                self.restore_dense_msa(arrs[0], arrs[1], arrs[2], int(match_len))
            return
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
                for ref in list(lease._layers):
                    sib = ref()
                    if (
                        sib is not None
                        and sib is not self
                        and not getattr(sib, "_dense_fallback", False)
                    ):
                        object.__setattr__(sib, "_offset", 0)
                        sib._invalidate_run_view()
            if lease.admitted:
                self._pool._release_lease_now(lease)
            lease._clear_pending_hit()
            lease.pending_span = span
            lease.pending_len = int(match_len)
            lease._pending_attached_layers = {self.layer_idx}
            lease._sync_leak_box()
        else:
            if self.offset > 0 or self.layer_idx in lease._pending_attached_layers:
                for ref in list(lease._layers):
                    sib = ref()
                    if (
                        sib is not None
                        and sib is not self
                        and not getattr(sib, "_dense_fallback", False)
                    ):
                        object.__setattr__(sib, "_offset", 0)
                        sib._invalidate_run_view()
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

    def restore_dense_msa(
        self,
        keys: mx.array | None,
        values: mx.array | None,
        ik: mx.array | None,
        offset: int,
    ) -> None:
        off = int(offset)
        extra = object.__getattribute__(self, "_extra_deps")
        if extra and off > 0 and keys is not None and int(keys.shape[2]) > 0:
            keys = mx.depends(keys, list(extra))
            extra.clear()
        if self._dense_fallback:
            d = self._dense
            if off > 0 and keys is not None and values is not None and ik is not None:
                dk = owned_copy(keys[..., :off, :])
                dv = owned_copy(values[..., :off, :])
                dik = owned_copy(ik[..., :off, :])
                mx.async_eval(dk, dv, dik)
                d.keys, d.values, d.ik = dk, dv, dik
                d.offset = off
            else:
                d.keys = d.values = d.ik = None
                d.offset = 0
            return
        lease: RowLease = self._lease
        pool: PagePool = self._pool
        other_sib_populated = any(
            (sib := ref()) is not None
            and sib is not self
            and not getattr(sib, "_dense_fallback", False)
            and int(sib.offset) > 0
            for ref in list(lease._layers)
        ) or lease.has_other_populated_batch_owner(self)
        has_later_sib_pop = any(
            (sib := ref()) is not None
            and sib is not self
            and not getattr(sib, "_dense_fallback", False)
            and int(getattr(sib, "layer_idx", -1)) > self.layer_idx
            and int(sib.offset) > 0
            for ref in list(lease._layers)
        ) or lease.has_other_populated_batch_owner(
            self, min_layer_idx=self.layer_idx
        )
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
                if sib is not None and not getattr(sib, "_dense_fallback", False):
                    object.__setattr__(sib, "_offset", 0)
            pool._release_lease_now(lease)
            other_sib_populated = False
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
            if not self._bind_if_needed(k_in, v_in, ik_in):
                self.restore_dense_msa(k_in, v_in, ik_in, off)
                return
            try:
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
            except (PagePoolOutOfMemoryError, ValueError):
                self._switch_lease_to_dense()
                self.restore_dense_msa(k_in, v_in, ik_in, off)
                return
            streams = pool.layer_streams(self.layer_idx)
            assert streams is not None and len(streams) == 3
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
        ok, _ = self._append_msa_core(k_in, v_in, ik_in)
        if not ok:
            self.restore_dense_msa(k_in, v_in, ik_in, off)
            return
        eval_arrs = self.pool_eval_arrays()
        if eval_arrs:
            mx.async_eval(*eval_arrs)
        lease.committed = max(lease.committed, off)

    def _detached_dense_copy(self) -> MSAKVCache:
        out = MSAKVCache()
        _copy_template_flags(out, self)
        if self._dense_fallback:
            d = self._dense
            if d.keys is not None and d.offset > 0:
                n = int(d.offset)
                kc = owned_copy(d.keys[..., :n, :])
                vc = owned_copy(d.values[..., :n, :])
                ikc = owned_copy(d.ik[..., :n, :])
                mx.async_eval(kc, vc, ikc)
                out.keys, out.values, out.ik = kc, vc, ikc
                out.offset = n
            return out
        off = self.offset
        if off <= 0:
            return out
        if not self._lease.admitted:
            dense = self._materialize_pending_dense(
                self._lease.pending_span,
                self._lease.pending_blocks,
                min(off, int(self._lease.pending_len)),
            )
            _copy_template_flags(dense, self)
            return dense
        k, v, ik = self._read_msa_triple()
        if k is None or v is None or ik is None or off <= 0:
            return out
        kc = owned_copy(k)
        vc = owned_copy(v)
        ikc = owned_copy(ik)
        mx.async_eval(kc, vc, ikc)
        out.keys, out.values, out.ik = kc, vc, ikc
        out.offset = off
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

    def __deepcopy__(self, memo: dict[int, Any]) -> MSAKVCache:
        return self._detached_dense_copy()

    def __reduce__(self):
        raise TypeError("PagedMSAKVCache cannot be pickled")


class PagedNemochonkAttnCache(NemochonkAttnCache):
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
        object.__setattr__(self, "_pool", pool)
        object.__setattr__(self, "_lease", lease)
        object.__setattr__(self, "layer_idx", int(layer_idx))
        object.__setattr__(self, "_offset", 0)
        object.__setattr__(self, "_tail_cap", int(getattr(template, "_tail_cap", 64)))
        object.__setattr__(self, "_run_k", None)
        object.__setattr__(self, "_run_v", None)
        object.__setattr__(self, "_run_ik", None)
        object.__setattr__(self, "_run_version", -1)
        object.__setattr__(self, "_split_deps", [])
        object.__setattr__(self, "_extra_deps", [])
        object.__setattr__(self, "_dense_fallback", False)
        object.__setattr__(self, "_dense", None)
        _copy_template_flags(self, template)
        lease.register_layer(self)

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

    @property
    def pool(self) -> PagePool:
        return object.__getattribute__(self, "_pool")

    @property
    def lease(self) -> RowLease:
        return object.__getattribute__(self, "_lease")

    @property
    def is_active_paged(self) -> bool:
        return not self._dense_fallback

    def _invalidate_run_view(self) -> None:
        object.__setattr__(self, "_run_k", None)
        object.__setattr__(self, "_run_v", None)
        object.__setattr__(self, "_run_ik", None)
        object.__setattr__(self, "_run_version", -1)
        object.__setattr__(self, "_split_deps", [])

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

    def note_extra_deps(self, arrs: Sequence[mx.array]) -> None:
        dep_list = [a for a in arrs if isinstance(a, mx.array)]
        if not dep_list:
            return
        if self._dense_fallback:
            d = self._dense
            if d._tl > 0 and d._kt is not None:
                new_kt = mx.depends(d._kt, dep_list)
                own = getattr(d, "_tail_own", None)
                if own is not None and own[1] is d._kt:
                    d._tail_own = (own[0], new_kt, *own[2:])
                d._kt = new_kt
            elif d._kb is not None:
                d._kb = mx.depends(d._kb, dep_list)
            else:
                object.__getattribute__(self, "_extra_deps").extend(dep_list)
            return
        lease: RowLease = self._lease
        deps = object.__getattribute__(self, "_split_deps")
        if lease.admitted and lease.pages:
            self._pool.append_lease_extra_deps(
                self.layer_idx, lease, dep_list
            )
            if lease.single_run:
                for attr in ("_run_k", "_run_v", "_run_ik"):
                    prev_a = object.__getattribute__(self, attr)
                    if isinstance(prev_a, mx.array):
                        deps.append(prev_a)
                    object.__setattr__(self, attr, None)
                object.__setattr__(self, "_run_version", -1)
            deps.extend(dep_list)
        else:
            object.__getattribute__(self, "_extra_deps").extend(dep_list)

    def _fall_back_dense(self) -> NemochonkAttnCache:
        if not self._dense_fallback:
            lease: RowLease = self._lease
            streams = self._pool.layer_streams(self.layer_idx)
            streams_ok = streams is not None and len(streams) == 3
            if streams_ok and lease.admitted and int(self._offset) > 0:
                dense = self._detached_dense_copy()
            elif (
                streams_ok
                and lease.pending_span is not None
                and int(lease.pending_len) > 0
            ):
                dense = self._materialize_pending_dense(
                    lease.pending_span, lease.pending_blocks, int(lease.pending_len)
                )
            else:
                dense = NemochonkAttnCache(self._tail_cap)
            object.__setattr__(self, "_dense", dense)
            object.__setattr__(self, "_dense_fallback", True)
            lease.invalidate_sibling_offset_cache()
            self._invalidate_run_view()
            if streams is None:
                self._pool.refuse_layer(self.layer_idx)
            if (
                not lease.live_batch_owners()
                and all(
                    (sib := ref()) is None or sib._dense_fallback
                    for ref in list(lease._layers)
                )
            ):
                lease.release()
        return self._dense

    def _materialize_pending_dense(
        self,
        pending_span: PageSpan | None,
        pending_blocks: Any = None,
        pending_len: int = 0,
    ) -> NemochonkAttnCache:
        pool: PagePool = self._pool
        dense = NemochonkAttnCache(self._tail_cap)
        if (
            pending_span is None
            or pending_len <= 0
            or pool.layer_streams(self.layer_idx) is None
        ):
            return dense
        dk, dv, dik4 = pool.gather_pages_layer(
            self.layer_idx, pending_span.pages, 0, pending_len
        )
        dik = dik4.reshape(1, pending_len, -1)
        mx.async_eval(dk, dv, dik)
        dense._kb = dk
        dense._vb = dv
        dense._ib = dik
        dense.offset = pending_len
        return dense

    def _switch_lease_to_dense(self) -> NemochonkAttnCache:
        lease: RowLease = self._lease
        pending_span = lease.pending_span
        pending_blocks = lease.pending_blocks
        pending_len = int(lease.pending_len)
        for ref in list(lease._layers):
            sib = ref()
            if sib is None or sib._dense_fallback:
                continue
            if (
                lease.admitted
                and int(sib._offset) > 0
                and self._pool.layer_streams(sib.layer_idx) is not None
            ):
                dense = sib._detached_dense_copy()
            else:
                dense = sib._materialize_pending_dense(
                    pending_span, pending_blocks, pending_len
                )
            object.__setattr__(sib, "_dense", dense)
            object.__setattr__(sib, "_dense_fallback", True)
            sib._invalidate_run_view()
        lease.release()
        return self._dense

    def _bind_if_needed(
        self, keys: mx.array, values: mx.array, ik: mx.array
    ) -> bool:
        pool: PagePool = self._pool
        existing = pool.layer_streams(self.layer_idx)
        if existing is not None:
            if len(existing) != 3:
                if self._lease.no_grow > 0:
                    raise RuntimeError(
                        "paged_no_grow violation: cannot fall back inside "
                        "droppable graph build"
                    )
                self._fall_back_dense()
                return False
            return True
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
            self._fall_back_dense()
            return False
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
            self._fall_back_dense()
            return False
        except (RuntimeError, MemoryError):
            if self._lease.no_grow > 0:
                raise
            self._switch_lease_to_dense()
            return False
        return True

    def _prepare_row_for_append(
        self,
        keys: mx.array,
        values: mx.array,
        ik: mx.array,
        cur_stream: Any,
    ) -> bool:
        if self._dense_fallback:
            return False
        if not self._bind_if_needed(keys, values, ik):
            return False
        pool: PagePool = self._pool
        lease: RowLease = self._lease
        prev = int(object.__getattribute__(self, "_offset"))
        n = int(keys.shape[2])
        new_off = prev + n
        try:
            if not lease.admitted:
                was_pending_attached = (
                    self.layer_idx in lease._pending_attached_layers
                )
                pool.admit_lease(lease, new_off, stream=cur_stream)
                if lease.offset != prev and prev == 0 and not was_pending_attached:
                    prev = lease.offset
                    object.__setattr__(self, "_offset", prev)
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
        except (PagePoolOutOfMemoryError, ValueError):
            if lease.no_grow > 0:
                raise RuntimeError(
                    "paged_no_grow violation: cannot grow or fall back inside "
                    "droppable graph build"
                ) from None
            _log.warning(
                "[paged-kv] PagePool exhausted on nemochonk layer; falling back to dense NemochonkAttnCache"
            )
            self._switch_lease_to_dense()
            return False
        return True

    def append(self, keys: mx.array, values: mx.array, ik: mx.array) -> bool:
        extra = object.__getattribute__(self, "_extra_deps")
        if extra and int(keys.shape[2]) > 0:
            keys = mx.depends(keys, list(extra))
            extra.clear()
        cur_stream = mx.default_stream(mx.default_device())
        if not self._prepare_row_for_append(keys, values, ik, cur_stream):
            return self._dense.append(keys, values, ik)
        pool: PagePool = self._pool
        lease: RowLease = self._lease
        prev = int(object.__getattribute__(self, "_offset"))
        n = int(keys.shape[2])
        new_off = prev + n
        streams = pool.layer_streams(self.layer_idx)
        assert streams is not None and len(streams) == 3
        k_in = keys if keys.dtype == streams[0].dtype else keys.astype(streams[0].dtype)
        v_in = values if values.dtype == streams[1].dtype else values.astype(streams[1].dtype)
        ik_4d = ik if ik.ndim == 4 else ik[:, None, :, :]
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
            object.__setattr__(self, "_split_deps", list(res))
        else:
            res = pool.scatter_lease_layer(
                lease,
                self.layer_idx,
                [k_in, v_in, ik_in],
                prev,
                stream=cur_stream,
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
    def offset(self) -> int:
        if self._dense_fallback:
            return int(self._dense.offset)
        return int(object.__getattribute__(self, "_offset"))

    @offset.setter
    def offset(self, value: int) -> None:
        if self._dense_fallback:
            self._dense.offset = int(value)
            return
        raise TypeError(
            "direct offset assignment is forbidden on PagedNemochonkAttnCache"
        )

    @property
    def start_pos(self) -> int:
        return 0

    @property
    def local_len(self) -> int:
        return self.offset

    @property
    def base_len(self) -> int:
        if self._dense_fallback:
            return int(self._dense.base_len)
        return self.offset

    @property
    def tail_len(self) -> int:
        if self._dense_fallback:
            return int(self._dense.tail_len)
        return 0

    @property
    def _kb(self) -> mx.array | None:
        if self._dense_fallback:
            return self._dense._kb
        if self.offset <= 0:
            return None
        return self.kv_full()[0]

    @property
    def _vb(self) -> mx.array | None:
        if self._dense_fallback:
            return self._dense._vb
        if self.offset <= 0:
            return None
        return self.kv_full()[1]

    @property
    def _ib(self) -> mx.array | None:
        if self._dense_fallback:
            return self._dense._ib
        if self.offset <= 0:
            return None
        return self.ik_full()

    def _ensure_admitted_for_read(self) -> bool:
        lease: RowLease = self._lease
        if lease.admitted:
            return True
        if lease.pending_span is None:
            return False
        off = int(object.__getattribute__(self, "_offset"))
        try:
            self._pool.admit_lease(lease, max(off, lease.pending_len))
        except (PagePoolOutOfMemoryError, ValueError):
            if lease.no_grow > 0:
                raise RuntimeError(
                    "paged_no_grow violation: cannot admit or fall back "
                    "inside droppable graph build"
                ) from None
            self._switch_lease_to_dense()
            return False
        return True

    def kv_full(self) -> tuple[mx.array, mx.array]:
        if self._dense_fallback:
            return self._dense.kv_full()
        if not self._ensure_admitted_for_read():
            if self._dense_fallback:
                return self._dense.kv_full()
            raise RuntimeError("PagedNemochonkAttnCache.kv_full on empty cache")
        off = int(object.__getattribute__(self, "_offset"))
        if off <= 0:
            raise RuntimeError("PagedNemochonkAttnCache.kv_full on empty cache")
        if self._lease.single_run:
            rk, rv, _ = self._ensure_run_views()
            return rk[..., :off, :], rv[..., :off, :]
        gk, gv = self._pool.gather_lease_layer(
            self._lease, self.layer_idx, 0, off, stream_indices=(0, 1)
        )
        return gk, gv

    def ik_full(self) -> mx.array:
        if self._dense_fallback:
            return self._dense.ik_full()
        if not self._ensure_admitted_for_read():
            if self._dense_fallback:
                return self._dense.ik_full()
            raise RuntimeError("PagedNemochonkAttnCache.ik_full on empty cache")
        off = int(object.__getattribute__(self, "_offset"))
        if off <= 0:
            raise RuntimeError("PagedNemochonkAttnCache.ik_full on empty cache")
        if self._lease.single_run:
            _, _, rik = self._ensure_run_views()
            return rik[..., :off, :].reshape(1, off, -1)
        (gik,) = self._pool.gather_lease_layer(
            self._lease, self.layer_idx, 0, off, stream_indices=(2,)
        )
        return gik.reshape(1, off, -1)

    def kv_segments(self):
        if self._dense_fallback:
            return self._dense.kv_segments()
        kb, vb = self.kv_full()
        off = int(kb.shape[2])
        return kb, kb[..., :0, :], vb, vb[..., :0, :], off, off

    def ik_segments(self, dtype: mx.Dtype):
        if self._dense_fallback:
            return self._dense.ik_segments(dtype)
        bb = self.ik_full()
        if bb.dtype != dtype:
            bb = bb.astype(dtype)
        return bb, bb[:, :0, :]

    @property
    def keys(self) -> mx.array | None:
        if self._dense_fallback:
            return self._dense.keys
        if self.offset <= 0:
            return None
        return self.kv_full()[0]

    @keys.setter
    def keys(self, value: Any) -> None:
        if self._dense_fallback:
            self._dense.keys = value
            return
        raise TypeError("foreign keys assignment is forbidden on PagedNemochonkAttnCache")

    @property
    def values(self) -> mx.array | None:
        if self._dense_fallback:
            return self._dense.values
        if self.offset <= 0:
            return None
        return self.kv_full()[1]

    @values.setter
    def values(self, value: Any) -> None:
        if self._dense_fallback:
            self._dense.values = value
            return
        raise TypeError("foreign values assignment is forbidden on PagedNemochonkAttnCache")

    @property
    def ik(self) -> mx.array | None:
        if self._dense_fallback:
            return self._dense.ik
        if self.offset <= 0:
            return None
        return self.ik_full()

    @ik.setter
    def ik(self, value: Any) -> None:
        if self._dense_fallback:
            self._dense.ik = value
            return
        raise TypeError("foreign ik assignment is forbidden on PagedNemochonkAttnCache")

    @property
    def state(self):
        if self._dense_fallback:
            return self._dense.state
        if self.offset <= 0:
            return (None, None, None)
        k, v = self.kv_full()
        ik = self.ik_full()
        return (k, v, ik)

    @state.setter
    def state(self, v):
        if self._dense_fallback:
            self._dense.state = v
            return
        raise TypeError("direct state assignment is forbidden on PagedNemochonkAttnCache")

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
        self._pool.note_layer_trimmed(
            self._lease, new_off, caller_key=(id(self), -1)
        )
        return drop

    def commit(self, *, stream: Any = None) -> None:
        if self._dense_fallback:
            return
        self._pool.commit_lease(self._lease, stream=stream)

    def release(self) -> None:
        object.__getattribute__(self, "_extra_deps").clear()
        if self._dense_fallback:
            return
        self._lease.release()

    def set_admission_hint(self, prompt_tokens: int, max_tokens: int) -> None:
        self._lease.set_admission_hint(prompt_tokens, max_tokens)

    def pool_eval_arrays(self) -> list[mx.array]:
        extra = [
            a
            for a in object.__getattribute__(self, "_extra_deps")
            if isinstance(a, mx.array)
        ]
        if self._dense_fallback:
            return extra + self._dense.lazy_arrays()
        out: list[mx.array] = list(extra)
        for attr in ("_run_k", "_run_v", "_run_ik"):
            a = object.__getattribute__(self, attr)
            if isinstance(a, mx.array):
                out.append(a)
        for dep in object.__getattribute__(self, "_split_deps"):
            if isinstance(dep, mx.array):
                out.append(dep)
        return out

    def lazy_arrays(self) -> list[mx.array]:
        return self.pool_eval_arrays()

    @property
    def nbytes(self) -> int:
        if self._dense_fallback:
            return int(self._dense.nbytes)
        off = self.offset
        if off <= 0:
            return 0
        return int(round(off * self._pool.layer_bytes_per_token(self.layer_idx)))

    def memory_profile(self, token_count: int = 0) -> Any:
        from gmlx.cache.kv_cache import CacheMemory

        if self._dense_fallback:
            return self._dense.memory_profile(token_count)
        off = self.offset
        if off <= 0:
            return CacheMemory()
        nb = int(self.nbytes)
        return CacheMemory(
            source_bytes=nb,
            bytes_per_token=nb / off if off > 0 else 0.0,
            step=1,
        )

    def admit_bytes(self) -> tuple[float, int, float]:
        if self._dense_fallback:
            off = int(self._dense.offset)
            nb = int(self._dense.nbytes)
            if off <= 0 or nb <= 0:
                return 0.0, 0, 0.0
            return nb / off, off, 0.0
        off = self.offset
        nb = int(self.nbytes)
        if off <= 0 or nb <= 0:
            return 0.0, 0, 0.0
        return nb / off, off, 0.0

    def snapshot_cursor(self) -> dict[str, Any]:
        if self._dense_fallback:
            d = self._dense
            d._fold()
            ckb = owned_copy(d._kb) if d._kb is not None else None
            cvb = owned_copy(d._vb) if d._vb is not None else None
            cib = owned_copy(d._ib) if d._ib is not None else None
            arrs = [a for a in (ckb, cvb, cib) if a is not None]
            if arrs:
                mx.async_eval(*arrs)
            return {
                "dense": True,
                "kb": ckb,
                "vb": cvb,
                "ib": cib,
                "offset": int(d.offset),
                "extra_deps": list(object.__getattribute__(self, "_extra_deps")),
            }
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
        return {
            "dense": False,
            "offset": int(object.__getattribute__(self, "_offset")),
            "run_k": object.__getattribute__(self, "_run_k"),
            "run_v": object.__getattribute__(self, "_run_v"),
            "run_ik": object.__getattribute__(self, "_run_ik"),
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

    def restore_cursor(self, snap: dict[str, Any]) -> None:
        if bool(snap.get("dense")) != bool(self._dense_fallback):
            raise RuntimeError(
                "cannot restore cursor across dense-fallback transition"
            )
        if snap.get("dense"):
            d = self._dense
            d._kb = snap["kb"]
            d._vb = snap["vb"]
            d._ib = snap["ib"]
            d._kt = d._vt = d._it = None
            d._tl = 0
            d._tail_own = None
            d.offset = int(snap["offset"])
            object.__setattr__(
                self, "_extra_deps", list(snap.get("extra_deps") or ())
            )
            return
        object.__setattr__(self, "_offset", int(snap["offset"]))
        object.__setattr__(self, "_run_k", snap["run_k"])
        object.__setattr__(self, "_run_v", snap["run_v"])
        object.__setattr__(self, "_run_ik", snap["run_ik"])
        object.__setattr__(self, "_run_version", int(snap["run_version"]))
        object.__setattr__(self, "_split_deps", list(snap.get("split_deps") or ()))
        object.__setattr__(self, "_extra_deps", list(snap.get("extra_deps") or ()))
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
            for i, pid in enumerate(lease.pages):
                ext, slot = pool._ext_slot(pid)
                if ext.owner_of(slot) is lease:
                    rows_here = max(0, min(p, lease.offset - i * p))
                    ext.fill_mark[slot] = max(ext.shared_bound[slot], rows_here)

    def capture_l0_span(self) -> LayerPageSpan | None:
        if self._dense_fallback:
            return None
        lease: RowLease = self._lease
        off = self.offset
        if (not lease.admitted and lease.pending_span is None) or off <= 0:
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
            return LayerPageSpan(
                span,
                self.layer_idx,
                kind="nemochonk",
                kv_quant_unsupported=bool(
                    getattr(self, "kv_quant_unsupported", True)
                ),
                kv_policy_exempt=bool(
                    getattr(self, "kv_policy_exempt", False)
                ),
            )
        span = self._pool.capture_span(lease, off, retire=False, holder_refs=1)
        if span is None:
            return None
        lease._l0_capture_group = (off, span, {self.layer_idx})
        return LayerPageSpan(
            span,
            self.layer_idx,
            kind="nemochonk",
            kv_quant_unsupported=bool(
                getattr(self, "kv_quant_unsupported", True)
            ),
            kv_policy_exempt=bool(getattr(self, "kv_policy_exempt", False)),
        )

    def restore_l0_span(self, span_ref: Any) -> None:
        if isinstance(span_ref, LayerPageSpan):
            if getattr(span_ref, "kv_quant_unsupported", False):
                object.__setattr__(self, "kv_quant_unsupported", True)
                if self._dense is not None:
                    self._dense.kv_quant_unsupported = True
            if getattr(span_ref, "kv_policy_exempt", False):
                object.__setattr__(self, "kv_policy_exempt", True)
                if self._dense is not None:
                    self._dense.kv_policy_exempt = True
        if self._dense_fallback:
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
        span = span_ref.span if isinstance(span_ref, LayerPageSpan) else span_ref
        if not isinstance(span, PageSpan) or span.pool is not self._pool:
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
        lease: RowLease = self._lease
        other_sib_pop = any(
            (sib := ref()) is not None
            and sib is not self
            and not getattr(sib, "_dense_fallback", False)
            and int(sib.offset) > 0
            for ref in list(lease._layers)
        ) or lease.has_other_populated_batch_owner(self)
        if (
            self.offset == 0
            and self.layer_idx not in lease._pending_attached_layers
            and self.layer_idx not in lease._touched_layers
            and lease.pending_span is not span
            and other_sib_pop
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
        if self._dense_fallback:
            arrs, _ = span.materialize_streams(self.layer_idx)
            ml = int(match_len)
            if len(arrs) >= 3:
                self.restore_dense_nemochonk(
                    arrs[0], arrs[1], arrs[2].reshape(1, arrs[2].shape[2], -1), ml
                )
            return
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
                for ref in list(lease._layers):
                    sib = ref()
                    if (
                        sib is not None
                        and sib is not self
                        and not getattr(sib, "_dense_fallback", False)
                    ):
                        object.__setattr__(sib, "_offset", 0)
                        sib._invalidate_run_view()
            if lease.admitted:
                self._pool._release_lease_now(lease)
            lease._clear_pending_hit()
            lease.pending_span = span
            lease.pending_len = int(match_len)
            lease._pending_attached_layers = {self.layer_idx}
            lease._sync_leak_box()
        else:
            if self.offset > 0 or self.layer_idx in lease._pending_attached_layers:
                for ref in list(lease._layers):
                    sib = ref()
                    if (
                        sib is not None
                        and sib is not self
                        and not getattr(sib, "_dense_fallback", False)
                    ):
                        object.__setattr__(sib, "_offset", 0)
                        sib._invalidate_run_view()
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

    def restore_dense_nemochonk(
        self,
        keys: mx.array | None,
        values: mx.array | None,
        ik: mx.array | None,
        offset: int,
    ) -> None:
        off = int(offset)
        extra = object.__getattribute__(self, "_extra_deps")
        if extra and off > 0 and keys is not None and int(keys.shape[2]) > 0:
            keys = mx.depends(keys, list(extra))
            extra.clear()
        if self._dense_fallback:
            d = self._dense
            d._kt = d._vt = d._it = None
            d._tl = 0
            d._tail_own = None
            if off > 0 and keys is not None and values is not None and ik is not None:
                dk = owned_copy(keys[..., :off, :])
                dv = owned_copy(values[..., :off, :])
                ik3 = ik[:, :off, :] if ik.ndim == 3 else ik[:, 0, :off, :]
                dik = owned_copy(ik3)
                mx.async_eval(dk, dv, dik)
                d._kb, d._vb, d._ib = dk, dv, dik
                d.offset = off
            else:
                d._kb = d._vb = d._ib = None
                d.offset = 0
            return
        lease: RowLease = self._lease
        pool: PagePool = self._pool
        other_sib_populated = any(
            (sib := ref()) is not None
            and sib is not self
            and not getattr(sib, "_dense_fallback", False)
            and int(sib.offset) > 0
            for ref in list(lease._layers)
        ) or lease.has_other_populated_batch_owner(self)
        has_later_sib_pop = any(
            (sib := ref()) is not None
            and sib is not self
            and not getattr(sib, "_dense_fallback", False)
            and int(getattr(sib, "layer_idx", -1)) > self.layer_idx
            and int(sib.offset) > 0
            for ref in list(lease._layers)
        ) or lease.has_other_populated_batch_owner(
            self, min_layer_idx=self.layer_idx
        )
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
                if sib is not None and not getattr(sib, "_dense_fallback", False):
                    object.__setattr__(sib, "_offset", 0)
            pool._release_lease_now(lease)
            other_sib_populated = False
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
            if not self._bind_if_needed(k_in, v_in, ik_3d):
                self.restore_dense_nemochonk(k_in, v_in, ik_3d, off)
                return
            try:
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
            except (PagePoolOutOfMemoryError, ValueError):
                self._switch_lease_to_dense()
                self.restore_dense_nemochonk(k_in, v_in, ik_3d, off)
                return
            streams = pool.layer_streams(self.layer_idx)
            assert streams is not None and len(streams) == 3
            k_in = k_in if k_in.dtype == streams[0].dtype else k_in.astype(streams[0].dtype)
            v_in = v_in if v_in.dtype == streams[1].dtype else v_in.astype(streams[1].dtype)
            ik_4d = ik_3d[:, None, :, :]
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
        if not self._dense_fallback:
            lease.committed = max(lease.committed, off)

    def _detached_dense_copy(self) -> NemochonkAttnCache:
        out = NemochonkAttnCache(self._tail_cap)
        _copy_template_flags(out, self)
        if self._dense_fallback:
            d = self._dense
            if d.offset > 0:
                k, v = d.kv_full()
                ik = d.ik_full()
                kc, vc, ikc = owned_copy(k), owned_copy(v), owned_copy(ik)
                mx.async_eval(kc, vc, ikc)
                out._kb, out._vb, out._ib = kc, vc, ikc
                out.offset = int(d.offset)
            return out
        off = self.offset
        if off <= 0:
            return out
        if not self._lease.admitted:
            dense = self._materialize_pending_dense(
                self._lease.pending_span,
                self._lease.pending_blocks,
                min(off, int(self._lease.pending_len)),
            )
            _copy_template_flags(dense, self)
            return dense
        k, v = self.kv_full()
        ik = self.ik_full()
        kc, vc, ikc = owned_copy(k), owned_copy(v), owned_copy(ik)
        mx.async_eval(kc, vc, ikc)
        out._kb, out._vb, out._ib = kc, vc, ikc
        out.offset = off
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
            and all(
                isinstance(r, PagedNemochonkAttnCache) and not r._dense_fallback
                for r in flat
            )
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
                out_b._extra_deps = merged_extra_deps
            return out_b
        dense_rows = [
            r._detached_dense_copy()
            if isinstance(r, PagedNemochonkAttnCache)
            else r
            for r in flat
        ]
        return BatchNemochonkAttnCache.merge(dense_rows)

    def __deepcopy__(self, memo: dict[int, Any]) -> NemochonkAttnCache:
        return self._detached_dense_copy()

    def __reduce__(self):
        raise TypeError("PagedNemochonkAttnCache cannot be pickled")


class PagedBatchNemochonkAttnCache(BatchNemochonkAttnCache):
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
        rows: Sequence[NemochonkAttnCache],
    ) -> None:
        super().__init__(list(rows))
        self.pool = pool
        self.layer_idx = int(layer_idx)
        self._batch_deps: list[mx.array] = []
        self._extra_deps: list[mx.array] = []

    @classmethod
    def merge(cls, caches: Sequence[Any]) -> BatchNemochonkAttnCache:
        if not caches:
            raise ValueError("Cannot merge empty cache list")
        if len(caches) == 1 and type(caches[0]) is cls:
            return caches[0]
        return PagedNemochonkAttnCache.merge(list(caches))

    @property
    def is_active_paged(self) -> bool:
        return any(
            isinstance(r, PagedNemochonkAttnCache) and not r._dense_fallback
            for r in self.rows
        )

    def all_rows_compatible(self) -> bool:
        return bool(self.rows) and all(
            isinstance(r, PagedNemochonkAttnCache)
            and not r._dense_fallback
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
            and not r._dense_fallback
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
        if (
            kq_has_paged_batch_ops(self.pool._kq)
            and all(
                isinstance(r, PagedNemochonkAttnCache)
                and r.pool is self.pool
                and r.layer_idx == self.layer_idx
                for r in self.rows
            )
        ):
            all_paged = True
            for b, row_c in enumerate(self.rows):
                assert isinstance(row_c, PagedNemochonkAttnCache)
                if not row_c._prepare_row_for_append(
                    keys[b : b + 1],
                    values[b : b + 1],
                    ik[b : b + 1],
                    cur_stream,
                ):
                    all_paged = False
            if all_paged:
                streams = self.pool.layer_streams(self.layer_idx)
                assert streams is not None and len(streams) == 3
                k_in = (
                    keys
                    if keys.dtype == streams[0].dtype
                    else keys.astype(streams[0].dtype)
                )
                if L > 0:
                    all_deps: list[mx.array] = [
                        *self._extra_deps,
                        *self._batch_deps,
                    ]
                    self._extra_deps = []
                    for r in self.rows:
                        if isinstance(r, PagedNemochonkAttnCache):
                            red = object.__getattribute__(r, "_extra_deps")
                            if red:
                                all_deps.extend(red)
                                red.clear()
                    if all_deps:
                        k_in = mx.depends(k_in, all_deps)
                elif self._batch_deps:
                    k_in = mx.depends(k_in, self._batch_deps)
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
        prev_deps = [*self._extra_deps, *self._batch_deps]
        self._batch_deps = []
        self._extra_deps = []
        if prev_deps:
            keys = mx.depends(keys, prev_deps)
        for b, r in enumerate(self.rows):
            r.append(keys[b : b + 1], values[b : b + 1], ik[b : b + 1])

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
        if isinstance(cb, BatchNemochonkAttnCache):
            src_rows = list(cb.rows)
        else:
            src_rows = [cb]
        if len(src_rows) != len(leases):
            raise ValueError(
                f"ingest_dense_nemochonk_for_batch row count {len(src_rows)} "
                f"!= leases {len(leases)}"
            )
        out_rows: list[PagedNemochonkAttnCache] = []
        for src, lease in zip(src_rows, leases):
            if isinstance(src, PagedNemochonkAttnCache) and src._dense_fallback:
                src = src._dense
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
                if rc._dense_fallback:
                    raise PagePoolOutOfMemoryError(
                        "Nemochonk PagePool exhausted while ingesting dense row"
                    )
            out_rows.append(rc)
        return cls(pool, layer_idx, out_rows)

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
            or r._dense_fallback
            or r.pool is not self.pool
            or r.layer_idx != self.layer_idx
            for r in other_rows
        ):
            raise ValueError(
                "PagedBatchNemochonkAttnCache.extend requires compatible "
                "active paged rows on the same pool and layer"
            )
        if isinstance(other, PagedBatchNemochonkAttnCache):
            if other._batch_deps:
                self._batch_deps.extend(other._batch_deps)
                other._batch_deps = []
            if other._extra_deps:
                self._extra_deps.extend(other._extra_deps)
                other._extra_deps = []
        self.rows.extend(other_rows)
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
            if isinstance(r, PagedNemochonkAttnCache):
                row_arrs = tuple(r.pool_eval_arrays())
            else:
                row_arrs = tuple(r.lazy_arrays())
            if bi == 0 and deps:
                row_arrs = deps + row_arrs
            out.append(row_arrs)
        return out

    def __deepcopy__(self, memo: dict[int, Any]) -> BatchNemochonkAttnCache:
        return self.to_dense_batch()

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
        self._batch_deps = []
        if not keep:
            self._extra_deps = []
        if dropped:
            from gmlx.cache.kv_cache import release_prompt_cache

            release_prompt_cache(dropped, exclude=self.rows)

    def row_cache(self, idx: int) -> NemochonkAttnCache:
        return self.rows[int(idx)]

    def extract(self, idx: int) -> NemochonkAttnCache:
        row = self.rows[int(idx)]
        if isinstance(row, PagedNemochonkAttnCache):
            return row._detached_dense_copy()
        return super().extract(int(idx))

    def to_dense_batch(self) -> BatchNemochonkAttnCache:
        return BatchNemochonkAttnCache(
            [
                r._detached_dense_copy()
                if isinstance(r, PagedNemochonkAttnCache)
                else r
                for r in self.rows
            ]
        )

    def commit(self, *, stream: Any = None) -> None:
        for r in self.rows:
            if isinstance(r, PagedNemochonkAttnCache):
                r.commit(stream=stream)

    def release(self) -> None:
        self._batch_deps = []
        self._extra_deps = []
        for r in self.rows:
            if isinstance(r, PagedNemochonkAttnCache):
                r.release()

    def pool_eval_arrays(self) -> list[mx.array]:
        out: list[mx.array] = [
            a
            for a in (*self._extra_deps, *self._batch_deps)
            if isinstance(a, mx.array)
        ]
        for r in self.rows:
            if isinstance(r, PagedNemochonkAttnCache):
                out.extend(r.pool_eval_arrays())
            else:
                out.extend(r.lazy_arrays())
        return out

    def note_extra_deps(self, arrs: Sequence[mx.array]) -> None:
        dep_list = [a for a in arrs if isinstance(a, mx.array)]
        if not dep_list:
            return
        from gmlx.cache.kv_append import depends_keys

        needs_batch_queue = not self.rows
        for r in self.rows:
            if isinstance(r, PagedNemochonkAttnCache) and not r._dense_fallback:
                if r.lease.admitted and r.lease.pages:
                    r.note_extra_deps(dep_list)
                else:
                    needs_batch_queue = True
            elif int(getattr(r, "offset", 0) or 0) > 0:
                depends_keys(r, dep_list)
            else:
                needs_batch_queue = True
        if needs_batch_queue:
            self._extra_deps.extend(dep_list)

    def lazy_arrays(self) -> list[mx.array]:
        return self.pool_eval_arrays()

    @property
    def nbytes(self) -> int:
        return sum(int(r.nbytes) for r in self.rows)

    def admit_bytes(self) -> tuple[float, int, float]:
        per_tok = 0.0
        max_depth = 0
        for r in self.rows:
            off = int(r.offset)
            nb = int(r.nbytes)
            if off > 0 and nb > 0:
                max_depth = max(max_depth, off)
                per_tok += float(nb) / float(off)
            else:
                per_tok += float(self.pool.layer_bytes_per_token(self.layer_idx))
        if max_depth <= 0 or per_tok <= 0.0:
            return 0.0, 0, 0.0
        return per_tok, max_depth, 0.0

    def snapshot_cursor(self) -> dict[str, Any]:
        if any(
            not isinstance(r, PagedNemochonkAttnCache) or r._dense_fallback
            for r in self.rows
        ):
            raise TypeError(
                "PagedBatchNemochonkAttnCache.snapshot_cursor requires all active paged rows"
            )
        layer_slabs = self.pool.snapshot_layer_slabs(self.layer_idx)
        return {
            "rows": [r.snapshot_cursor() for r in self.rows],
            "batch_deps": list(self._batch_deps),
            "extra_deps": list(self._extra_deps),
            "layer_slabs": layer_slabs,
        }

    def restore_cursor(self, snap: dict[str, Any]) -> None:
        for r, rsnap in zip(self.rows, snap["rows"]):
            if rsnap is not None and isinstance(r, PagedNemochonkAttnCache):
                r.restore_cursor(rsnap)
        self.pool.restore_layer_slabs(
            self.layer_idx,
            snap.get("layer_slabs"),
            frozenset(
                r.lease._holder_key
                for r in self.rows
                if isinstance(r, PagedNemochonkAttnCache)
            ),
        )
        self._batch_deps = list(snap.get("batch_deps") or ())
        self._extra_deps = list(snap.get("extra_deps") or ())

    def __reduce__(self):
        raise TypeError("PagedBatchNemochonkAttnCache cannot be pickled")
