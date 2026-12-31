"""Paged QSA sparse-attention caches backed by a 5-stream PagePool.

Implements ``PagedQSAKVCache`` (subclassing ``QSAKVCache``) and
``PagedBatchQSAKVCache`` (subclassing ``BatchQSAKVCache``) for ``qwen4_exp``
(text and VLM).

Each QSA layer binds 5 heterogeneous streams in ``qsa_pool`` (``pool_kind="qsa"``):
  0: K      (H_kv, D,     tpr=1,     k_dtype)
  1: V      (H_kv, D,     tpr=1,     v_dtype)
  2: ik     (1,    D_idx, tpr=1,     ik_dtype)
  3: blocks (1,    D_idx, tpr=ratio, blk_dtype)
  4: pos    (3,    1,     tpr=1,     mx.int32)

Text-only turns keep ``_has_pos = False`` and never touch stream 4; VLM turns
backfill ``[0, prev)`` once if needed and append mrope positions into stream 4.
Single-run rows append in place via ``kq.kv_append_strided`` and expose zero-copy
contiguous slab views; split rows and batches route through ``kq.kv_pool_append``
and the ``mlx-kquant`` 0.7.4 QSA pool kernels.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Sequence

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
    _copy_template_flags,
    kq_has_paged_batch_ops,
    kq_has_paged_qsa_ops,
)
from gmlx.models.qwen4_exp.model import BatchQSAKVCache, QSAKVCache

_log = logging.getLogger(__name__)


def _pos_to_slab(pos: mx.array) -> mx.array:
    """Convert ``[3, 1, L]`` mrope positions to slab stream layout ``[1, 3, L, 1]``."""
    return pos.astype(mx.int32).transpose(1, 0, 2)[..., None]


def _pos_from_slab(arr: mx.array, n: int) -> mx.array:
    """Convert slab stream layout ``[1, 3, cap, 1]`` to ``[3, 1, n]``."""
    return arr[0, :, :n, 0][:, None, :]


def _identity_pos_slab(start: int, count: int) -> mx.array:
    """Identity text mrope positions ``[start, start + count)`` in ``[1, 3, count, 1]``."""
    return mx.broadcast_to(
        mx.arange(start, start + count, dtype=mx.int32)[None, None, :, None],
        (1, 3, count, 1),
    )


def _merge_qsa_rows_to_batch_kv(
    dense_rows: Sequence[Any],
    prefill_left_pad: Sequence[int] | None = None,
) -> Any:
    """Merge detached dense QSA rows into a ``BatchKVCache`` while keeping
    per-row ``_prefill_left_pad`` on empty cold rows."""
    from gmlx.cache.kv_cache import BatchKVCache

    row_list = list(dense_rows)
    out_kv = BatchKVCache.merge(row_list)
    if out_kv.keys is not None and out_kv.values is not None:
        mx.async_eval(out_kv.keys, out_kv.values)
    if (
        prefill_left_pad is not None
        and len(prefill_left_pad) == len(row_list)
        and any(int(p) > 0 for p in prefill_left_pad)
    ):
        if out_kv.keys is None:
            out_kv = BatchKVCache([int(p) for p in prefill_left_pad])
        elif any(
            int(r.size()) == 0 and int(p) > 0
            for r, p in zip(row_list, prefill_left_pad)
        ):
            base_lp = [int(x) for x in out_kv.left_padding.tolist()]
            base_off = [int(x) for x in out_kv.offset.tolist()]
            for bi, (r, p) in enumerate(zip(row_list, prefill_left_pad)):
                if int(r.size()) == 0 and int(p) > 0:
                    base_lp[bi] += int(p)
                    base_off[bi] -= int(p)
            out_kv.left_padding = mx.array(base_lp, dtype=mx.int32)
            out_kv.offset = mx.array(base_off, dtype=mx.int32)
    return out_kv


class PagedQSAKVCache(QSAKVCache):
    """Single-row 5-stream paged QSA cache sharing a RowLease across QSA layers."""

    _pool: PagePool
    _lease: RowLease
    layer_idx: int
    ratio: int
    _offset: int
    _n_blocks: int
    _has_pos: bool
    _dense_fallback: bool
    _dense: Any

    is_plain_kv = False
    is_paged = True
    is_paged_qsa = True
    is_pooled = True
    _is_single_row_cache = True
    kv_quant_unsupported = True
    holds_config_pools = True
    preserve_auxiliary_kv_state = True
    row_batch_merge = True
    extract = refusals.no_extract

    def __new__(cls, *args: Any, **kwargs: Any):
        if not args and not kwargs:
            return QSAKVCache()
        pool_arg = args[0] if args else kwargs.get("pool")
        if not isinstance(pool_arg, PagePool):
            return QSAKVCache(*args, **kwargs)
        return super().__new__(cls)

    def __init__(
        self,
        pool: PagePool,
        lease: RowLease,
        layer_idx: int,
        ratio: int = 4,
        *,
        template: Any = None,
    ) -> None:
        r = int(ratio)
        if r <= 0 or pool.page_size % r != 0:
            raise ValueError(
                f"PagedQSAKVCache ratio={r} must divide page_size={pool.page_size}"
            )
        object.__setattr__(self, "_pool", pool)
        object.__setattr__(self, "_lease", lease)
        object.__setattr__(self, "layer_idx", int(layer_idx))
        object.__setattr__(self, "ratio", r)
        object.__setattr__(self, "_offset", 0)
        object.__setattr__(self, "_n_blocks", 0)
        object.__setattr__(self, "_has_pos", False)
        object.__setattr__(self, "_run_views", None)
        object.__setattr__(self, "_run_version", -1)
        object.__setattr__(self, "_split_deps", [])
        object.__setattr__(self, "_extra_deps", [])
        object.__setattr__(self, "_dense_fallback", False)
        object.__setattr__(self, "_dense", None)
        object.__setattr__(
            self,
            "dense_lift",
            bool(getattr(template, "dense_lift", False))
            if template is not None
            else False,
        )
        _copy_template_flags(self, template)
        lease.register_layer(self)

    @classmethod
    def create(
        cls,
        pool: PagePool,
        lease: RowLease,
        layer_idx: int,
        ratio: int = 4,
        *,
        template: Any = None,
    ) -> "PagedQSAKVCache":
        return cls(pool, lease, layer_idx, ratio=ratio, template=template)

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
        object.__setattr__(self, "_run_views", None)
        object.__setattr__(self, "_run_version", -1)
        object.__setattr__(self, "_split_deps", [])

    def _ensure_run_views(
        self,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        lease: RowLease = self._lease
        views = object.__getattribute__(self, "_run_views")
        ver = object.__getattribute__(self, "_run_version")
        if views is None or ver != lease.layout_version:
            views = self._pool.run_views_for_layer(lease, self.layer_idx)
            assert len(views) == 5
            object.__setattr__(self, "_run_views", views)
            object.__setattr__(self, "_run_version", lease.layout_version)
        return views

    def sync_pending_offset(self) -> int:
        """Synchronize ``_offset`` from an unattached pending span before
        building masks, RoPE positions, or indexer offsets."""
        if self._dense_fallback:
            return int(self._dense.offset)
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
            object.__setattr__(self, "_offset", cur)
            if lease._pending_qsa_has_pos:
                object.__setattr__(self, "_has_pos", True)
            object.__setattr__(
                self,
                "_n_blocks",
                min(
                    max(0, int(lease._pending_qsa_n_blocks)),
                    cur // max(1, int(self.ratio)),
                ),
            )
            lease._pending_attached_layers.add(self.layer_idx)
            lease.invalidate_sibling_offset_cache()
        return cur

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
                d._w_mark = None
                d._kt = new_kt
            elif d._kb is not None:
                d._w_mark = None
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
                prev_views = object.__getattribute__(self, "_run_views")
                if prev_views is not None:
                    deps.extend(
                        a for a in prev_views if isinstance(a, mx.array)
                    )
                object.__setattr__(self, "_run_views", None)
                object.__setattr__(self, "_run_version", -1)
            deps.extend(dep_list)
        else:
            object.__getattribute__(self, "_extra_deps").extend(dep_list)

    def _fall_back_dense(self) -> QSAKVCache:
        if not self._dense_fallback:
            lease: RowLease = self._lease
            streams = self._pool.layer_streams(self.layer_idx)
            streams_ok = streams is not None and len(streams) == 5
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
                dense = QSAKVCache(self.ratio)
                dense.dense_lift = bool(self.dense_lift)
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
    ) -> QSAKVCache:
        pool: PagePool = self._pool
        dense = QSAKVCache(self.ratio)
        dense.dense_lift = bool(self.dense_lift)
        if (
            pending_span is None
            or pending_len <= 0
            or pool.layer_streams(self.layer_idx) is None
        ):
            return dense
        has_pos = bool(
            object.__getattribute__(self, "_has_pos")
            or getattr(self._lease, "_pending_qsa_has_pos", False)
        )
        idx_sel = (0, 1, 2, 4) if has_pos else (0, 1, 2)
        arrs = pool.gather_pages_layer(
            self.layer_idx,
            pending_span.pages,
            0,
            pending_len,
            stream_indices=idx_sel,
        )
        dk = arrs[0]
        dv = arrs[1]
        dik = arrs[2].reshape(1, pending_len, -1)
        if has_pos:
            dpos = _pos_from_slab(arrs[3], pending_len)
            mx.async_eval(dk, dv, dik, dpos)
            dense.pos = dpos
        else:
            mx.async_eval(dk, dv, dik)
            dense.pos = None
        dense._kb = dk
        dense._vb = dv
        dense._ib = dik
        dense.offset = pending_len
        return dense

    def _switch_lease_to_dense(self) -> QSAKVCache:
        lease: RowLease = self._lease
        if lease.admitted:
            with self._pool._lock:
                self._pool._flush_active_bound_sessions_locked()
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
            if len(existing) != 5 or int(existing[3].tokens_per_row) != self.ratio:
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
        ):
            self._fall_back_dense()
            return False
        ik_dim = int(ik.shape[-1])
        kq = pool._kq
        specs = [
            kq.KVStream(int(keys.shape[1]), int(keys.shape[3]), 1, keys.dtype),
            kq.KVStream(int(values.shape[1]), int(values.shape[3]), 1, values.dtype),
            kq.KVStream(1, ik_dim, 1, ik.dtype),
            kq.KVStream(1, ik_dim, self.ratio, ik.dtype),
            kq.KVStream(3, 1, 1, mx.int32),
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
                "[paged-kv] QSA PagePool exhausted; falling back to dense QSAKVCache"
            )
            self._switch_lease_to_dense()
            return False
        return True

    def _write_pos_range(
        self, pos_slab: mx.array, start: int, cur_stream: Any
    ) -> None:
        pool: PagePool = self._pool
        lease: RowLease = self._lease
        if lease.single_run:
            rk, rv, rik, rblk, rpos = self._ensure_run_views()
            rpos = pool._kq.kv_append_strided(rpos, pos_slab, start)
            views = (rk, rv, rik, rblk, rpos)
            object.__setattr__(self, "_run_views", views)
            pool.note_slab_write(
                self.layer_idx,
                lease.extent_id,
                views,
                lease_id=lease._holder_key,
            )
            pool.note_writer_stream(cur_stream)
        elif kq_has_paged_batch_ops(pool._kq):
            res = pool.append_leases_layer(
                [lease],
                self.layer_idx,
                [pos_slab],
                [start],
                stream=cur_stream,
                stream_indices=(4,),
            )
            object.__getattribute__(self, "_split_deps").extend(res)
        else:
            res = pool.scatter_lease_layer(
                lease,
                self.layer_idx,
                [pos_slab],
                start,
                stream=cur_stream,
                stream_indices=(4,),
            )
            object.__getattribute__(self, "_split_deps").extend(res)

    def append_qsa(
        self,
        keys: mx.array,
        values: mx.array,
        ik: mx.array,
        pos: mx.array | None = None,
    ) -> bool:
        extra = object.__getattribute__(self, "_extra_deps")
        if extra and int(keys.shape[2]) > 0:
            keys = mx.depends(keys, list(extra))
            extra.clear()
        cur_stream = mx.default_stream(mx.default_device())
        if not self._prepare_row_for_append(keys, values, ik, cur_stream):
            return self._dense.append_qsa(keys, values, ik, pos=pos)
        pool: PagePool = self._pool
        lease: RowLease = self._lease
        prev = int(object.__getattribute__(self, "_offset"))
        n = int(keys.shape[2])
        new_off = prev + n
        streams = pool.layer_streams(self.layer_idx)
        assert streams is not None and len(streams) == 5
        k_in = keys if keys.dtype == streams[0].dtype else keys.astype(streams[0].dtype)
        v_in = values if values.dtype == streams[1].dtype else values.astype(streams[1].dtype)
        ik_4d = ik if ik.ndim == 4 else ik[:, None, :, :]
        ik_in = ik_4d if ik_4d.dtype == streams[2].dtype else ik_4d.astype(streams[2].dtype)

        has_pos = bool(
            object.__getattribute__(self, "_has_pos")
            or getattr(self._lease, "_pending_qsa_has_pos", False)
        )
        need_pos = pos is not None or has_pos
        pos_in: mx.array | None = None
        if need_pos:
            if not has_pos:
                if prev > 0:
                    # Backfill [0, prev) with identity positions before writing new pos.
                    if pool.would_overwrite_shared(lease, 0, prev):
                        try:
                            pool.ensure_capacity(
                                lease, new_off, stream=cur_stream, force_move=True
                            )
                        except (PagePoolOutOfMemoryError, ValueError):
                            if lease.no_grow > 0:
                                raise RuntimeError(
                                    "paged_no_grow violation: cannot grow or "
                                    "fall back inside droppable graph build"
                                ) from None
                            self._switch_lease_to_dense()
                            return self._dense.append_qsa(keys, values, ik, pos=pos)
                    self._write_pos_range(
                        _identity_pos_slab(0, prev), 0, cur_stream
                    )
                object.__setattr__(self, "_has_pos", True)
            pos_in = (
                _pos_to_slab(pos)
                if pos is not None
                else _identity_pos_slab(prev, n)
            )

        if lease.single_run:
            rk, rv, rik, rblk, rpos = self._ensure_run_views()
            object.__getattribute__(self, "_split_deps").clear()
            kq = pool._kq
            rk = kq.kv_append_strided(rk, k_in, prev)
            rv = kq.kv_append_strided(rv, v_in, prev)
            rik = kq.kv_append_strided(rik, ik_in, prev)
            if pos_in is not None:
                rpos = kq.kv_append_strided(rpos, pos_in, prev)
            views = (rk, rv, rik, rblk, rpos)
            object.__setattr__(self, "_run_views", views)
            pool.note_slab_write(
                self.layer_idx,
                lease.extent_id,
                views,
                lease_id=lease._holder_key,
            )
        else:
            xs = [k_in, v_in, ik_in] if pos_in is None else [k_in, v_in, ik_in, pos_in]
            s_idx = (0, 1, 2) if pos_in is None else (0, 1, 2, 4)
            if kq_has_paged_batch_ops(pool._kq):
                res = pool.append_leases_layer(
                    [lease],
                    self.layer_idx,
                    xs,
                    [prev],
                    stream=cur_stream,
                    stream_indices=s_idx,
                )
            else:
                res = pool.scatter_lease_layer(
                    lease,
                    self.layer_idx,
                    xs,
                    prev,
                    stream=cur_stream,
                    stream_indices=s_idx,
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

    def ensure_blocks_finished(
        self, n_blocks: int, finish: Callable[[mx.array, int], mx.array]
    ) -> None:
        """Finish any newly completed block keys ``[self._n_blocks, n_blocks)``
        into stream 3 without gathering stream 3 back."""
        if self._dense_fallback:
            self._dense.block_segments(n_blocks, finish)
            return
        nb_target = int(n_blocks)
        nb_cur = int(object.__getattribute__(self, "_n_blocks"))
        if nb_target <= nb_cur:
            return
        pool: PagePool = self._pool
        lease: RowLease = self._lease
        r = self.ratio
        if not lease.admitted:
            if not self._ensure_admitted_for_read():
                if self._dense_fallback:
                    self._dense.block_segments(nb_target, finish)
                return
        cur_stream = mx.default_stream(mx.default_device())
        tok_start = nb_cur * r
        tok_end = nb_target * r
        if pool.would_overwrite_shared(
            lease, tok_start, tok_end, row_granularity=r
        ):
            try:
                pool.ensure_capacity(
                    lease,
                    max(self.offset, tok_end),
                    stream=cur_stream,
                    force_move=True,
                )
            except (PagePoolOutOfMemoryError, ValueError):
                if lease.no_grow > 0:
                    raise RuntimeError(
                        "paged_no_grow violation: cannot grow or fall back "
                        "inside droppable graph build"
                    ) from None
                self._switch_lease_to_dense()
                self._dense.block_segments(nb_target, finish)
                return
        raw = self._ik_rows(tok_start, tok_end)
        new_blk = finish(raw, nb_cur)  # [1, m, D_idx]
        streams = pool.layer_streams(self.layer_idx)
        assert streams is not None and len(streams) == 5
        new_4d = new_blk[:, None, :, :]
        if new_4d.dtype != streams[3].dtype:
            new_4d = new_4d.astype(streams[3].dtype)
        if lease.single_run:
            rk, rv, rik, rblk, rpos = self._ensure_run_views()
            rblk = pool._kq.kv_append_strided(rblk, new_4d, nb_cur)
            views = (rk, rv, rik, rblk, rpos)
            object.__setattr__(self, "_run_views", views)
            pool.note_slab_write(
                self.layer_idx,
                lease.extent_id,
                views,
                lease_id=lease._holder_key,
            )
            pool.note_writer_stream(cur_stream)
        elif kq_has_paged_batch_ops(pool._kq):
            res = pool.append_leases_layer(
                [lease],
                self.layer_idx,
                [new_4d],
                [tok_start],
                stream=cur_stream,
                stream_indices=(3,),
            )
            object.__getattribute__(self, "_split_deps").extend(res)
        else:
            res = pool.scatter_lease_layer(
                lease,
                self.layer_idx,
                [new_4d],
                tok_start,
                stream=cur_stream,
                stream_indices=(3,),
            )
            object.__getattribute__(self, "_split_deps").extend(res)
        object.__setattr__(self, "_n_blocks", nb_target)

    def _ik_rows(self, a: int, b: int) -> mx.array:
        if self._dense_fallback:
            return self._dense._ik_rows(a, b)
        if self._lease.single_run:
            _, _, rik, _, _ = self._ensure_run_views()
            return rik[..., a:b, :].reshape(1, b - a, -1)
        (gik,) = self._pool.gather_lease_layer(
            self._lease, self.layer_idx, a, b - a, stream_indices=(2,)
        )
        return gik.reshape(1, b - a, -1)

    def block_segments(
        self, n_blocks: int, finish: Callable[[mx.array, int], mx.array]
    ) -> tuple[mx.array, mx.array | None]:
        if self._dense_fallback:
            return self._dense.block_segments(n_blocks, finish)
        self.ensure_blocks_finished(n_blocks, finish)
        if self._dense_fallback:
            return self._dense.block_segments(n_blocks, finish)
        if not self._ensure_admitted_for_read():
            if self._dense_fallback:
                return self._dense.block_segments(n_blocks, finish)
            raise RuntimeError("PagedQSAKVCache.block_segments on empty cache")
        nb = int(n_blocks)
        if self._lease.single_run:
            _, _, _, rblk, _ = self._ensure_run_views()
            return rblk[..., :nb, :].reshape(1, nb, -1), None
        (gblk,) = self._pool.gather_lease_layer(
            self._lease,
            self.layer_idx,
            0,
            nb * self.ratio,
            stream_indices=(3,),
        )
        return gblk.reshape(1, nb, -1), None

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
            raise RuntimeError("PagedQSAKVCache.kv_full on empty cache")
        off = int(object.__getattribute__(self, "_offset"))
        if off <= 0:
            raise RuntimeError("PagedQSAKVCache.kv_full on empty cache")
        if self._lease.single_run:
            rk, rv, _, _, _ = self._ensure_run_views()
            return rk[..., :off, :], rv[..., :off, :]
        gk, gv = self._pool.gather_lease_layer(
            self._lease, self.layer_idx, 0, off, stream_indices=(0, 1)
        )
        return gk, gv

    def ik_full(self) -> mx.array:
        if self._dense_fallback:
            return self._dense.ik[:, : self._dense.offset, :]
        if not self._ensure_admitted_for_read():
            if self._dense_fallback:
                return self._dense.ik[:, : self._dense.offset, :]
            raise RuntimeError("PagedQSAKVCache.ik_full on empty cache")
        off = int(object.__getattribute__(self, "_offset"))
        if off <= 0:
            raise RuntimeError("PagedQSAKVCache.ik_full on empty cache")
        if self._lease.single_run:
            _, _, rik, _, _ = self._ensure_run_views()
            return rik[..., :off, :].reshape(1, off, -1)
        (gik,) = self._pool.gather_lease_layer(
            self._lease, self.layer_idx, 0, off, stream_indices=(2,)
        )
        return gik.reshape(1, off, -1)

    def attend_all(self, q: mx.array, scale: float) -> mx.array | None:
        if self._dense_fallback:
            return self._dense.attend_all(q, scale)
        # Single-run rows return None so _attend runs native SDPA on zero-copy
        # slab views; split rows use qsa_batch_dense_attend_pool directly.
        if self._lease.single_run or not self._lease.admitted:
            return None
        kq = self._pool._kq
        dense_pool = getattr(kq, "qsa_batch_dense_attend_pool", None)
        sts = self._pool.layer_streams(self.layer_idx)
        if (
            dense_pool is None
            or sts is None
            or len(sts) < 2
            or sts[0].width > 256
            or sts[0].width % 32 != 0
            or sts[0].dtype not in (mx.float16, mx.bfloat16)
            or sts[1].dtype != sts[0].dtype
            or q.dtype not in (mx.float32, sts[0].dtype)
        ):
            return None
        ref, max_kv = self.make_pool_ref(stream_indices=(0, 1))
        return dense_pool(
            q,
            ref,
            scale,
            causal=False,
            k_stream_idx=0,
            v_stream_idx=1,
            max_kv_len=max_kv,
        )

    def gather_kv(self, rows: mx.array, dtype=None):
        if self._dense_fallback:
            return self._dense.gather_kv(rows, dtype=dtype)
        k, v = self.kv_full()
        B, Hkv, _, _ = k.shape
        n = rows.shape[1]
        flat = mx.broadcast_to(rows.reshape(B, 1, n, 1), (B, Hkv, n, 1))
        ko = mx.take_along_axis(k, flat, axis=2)
        vo = mx.take_along_axis(v, flat, axis=2)
        if dtype is not None:
            ko = ko.astype(dtype)
            vo = vo.astype(dtype)
        return ko, vo

    def gather_kv_sel(self, sel: mx.array, tail: mx.array, dtype=None):
        if self._dense_fallback:
            return self._dense.gather_kv_sel(sel, tail, dtype=dtype)
        return None

    def attend_sel(self, q, sel: mx.array, tail: mx.array, bias, scale):
        if self._dense_fallback:
            return self._dense.attend_sel(q, sel, tail, bias, scale)
        return None

    def hold_writes(self, arrays: list) -> None:
        if self._dense_fallback:
            self._dense.hold_writes(arrays)

    def _fold(self) -> None:
        if self._dense_fallback:
            self._dense._fold()

    @property
    def _kb(self):
        return self._dense._kb if self._dense_fallback else None

    @_kb.setter
    def _kb(self, v):
        if self._dense_fallback:
            self._dense._kb = v

    @property
    def _vb(self):
        return self._dense._vb if self._dense_fallback else None

    @_vb.setter
    def _vb(self, v):
        if self._dense_fallback:
            self._dense._vb = v

    @property
    def _ib(self):
        return self._dense._ib if self._dense_fallback else None

    @_ib.setter
    def _ib(self, v):
        if self._dense_fallback:
            self._dense._ib = v

    @property
    def _kt(self):
        return self._dense._kt if self._dense_fallback else None

    @_kt.setter
    def _kt(self, v):
        if self._dense_fallback:
            self._dense._kt = v

    @property
    def _vt(self):
        return self._dense._vt if self._dense_fallback else None

    @_vt.setter
    def _vt(self, v):
        if self._dense_fallback:
            self._dense._vt = v

    @property
    def _it(self):
        return self._dense._it if self._dense_fallback else None

    @_it.setter
    def _it(self, v):
        if self._dense_fallback:
            self._dense._it = v

    @property
    def _tl(self) -> int:
        return int(self._dense._tl) if self._dense_fallback else 0

    @_tl.setter
    def _tl(self, v: int):
        if self._dense_fallback:
            self._dense._tl = int(v)

    @property
    def blocks(self):
        return self._dense.blocks if self._dense_fallback else None

    @blocks.setter
    def blocks(self, v):
        if self._dense_fallback:
            self._dense.blocks = v

    @property
    def _bt(self):
        return self._dense._bt if self._dense_fallback else None

    @_bt.setter
    def _bt(self, v):
        if self._dense_fallback:
            self._dense._bt = v

    @property
    def _nbb(self) -> int:
        return int(self._dense._nbb) if self._dense_fallback else 0

    @_nbb.setter
    def _nbb(self, v: int):
        if self._dense_fallback:
            self._dense._nbb = int(v)

    @property
    def _fence(self):
        return self._dense._fence if self._dense_fallback else None

    @_fence.setter
    def _fence(self, v):
        if self._dense_fallback:
            self._dense._fence = v

    @property
    def _w_mark(self):
        return self._dense._w_mark if self._dense_fallback else None

    @_w_mark.setter
    def _w_mark(self, v):
        if self._dense_fallback:
            self._dense._w_mark = v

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
        raise TypeError("direct offset assignment is forbidden on PagedQSAKVCache")

    @property
    def n_blocks(self) -> int:
        if self._dense_fallback:
            return int(self._dense.n_blocks)
        return int(object.__getattribute__(self, "_n_blocks"))

    @n_blocks.setter
    def n_blocks(self, value: int) -> None:
        if self._dense_fallback:
            self._dense.n_blocks = int(value)
            return
        object.__setattr__(self, "_n_blocks", int(value))

    @property
    def start_pos(self) -> int:
        return 0

    @property
    def local_len(self) -> int:
        return self.offset

    @property
    def pos(self) -> mx.array | None:
        if self._dense_fallback:
            return self._dense.pos
        if not object.__getattribute__(self, "_has_pos") or self.offset <= 0:
            return None
        if not self._ensure_admitted_for_read():
            return self._dense.pos if self._dense_fallback else None
        off = int(object.__getattribute__(self, "_offset"))
        if self._lease.single_run:
            _, _, _, _, rpos = self._ensure_run_views()
            return _pos_from_slab(rpos, off)
        (gpos,) = self._pool.gather_lease_layer(
            self._lease, self.layer_idx, 0, off, stream_indices=(4,)
        )
        return _pos_from_slab(gpos, off)

    @pos.setter
    def pos(self, value: Any) -> None:
        if self._dense_fallback:
            self._dense.pos = value
            return
        raise TypeError("direct pos assignment is forbidden on PagedQSAKVCache")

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
        raise TypeError("foreign keys assignment is forbidden on PagedQSAKVCache")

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
        raise TypeError("foreign values assignment is forbidden on PagedQSAKVCache")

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
        raise TypeError("foreign ik assignment is forbidden on PagedQSAKVCache")

    @property
    def state(self):
        if self._dense_fallback:
            return self._dense.state
        if self.offset <= 0:
            return (None, None, None)
        k, v = self.kv_full()
        ik = self.ik_full()
        p = self.pos
        return (k, v, ik) if p is None else (k, v, ik, p)

    @state.setter
    def state(self, v):
        if self._dense_fallback:
            self._dense.state = v
            return
        raise TypeError("direct state assignment is forbidden on PagedQSAKVCache")

    @property
    def meta_state(self) -> str:
        return str(self.ratio)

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
        nb = int(object.__getattribute__(self, "_n_blocks"))
        object.__setattr__(self, "_n_blocks", min(nb, new_off // self.ratio))
        if new_off == 0:
            object.__setattr__(self, "_has_pos", False)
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
        views = object.__getattribute__(self, "_run_views")
        if views is not None:
            for a in views:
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
            cpos = owned_copy(d.pos) if d.pos is not None else None
            arrs = [a for a in (ckb, cvb, cib, cpos) if a is not None]
            if arrs:
                mx.async_eval(*arrs)
            return {
                "dense": True,
                "kb": ckb,
                "vb": cvb,
                "ib": cib,
                "pos": cpos,
                "offset": int(d.offset),
                "n_blocks": int(d.n_blocks),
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
            "n_blocks": int(object.__getattribute__(self, "_n_blocks")),
            "has_pos": bool(object.__getattribute__(self, "_has_pos")),
            "run_views": object.__getattribute__(self, "_run_views"),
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
            d.pos = snap["pos"]
            d._kt = d._vt = d._it = None
            d._tl = 0
            d._tail_own = None
            d._w_mark = None
            d.blocks = d._bt = None
            d._nbb = 0
            d.n_blocks = 0
            d.offset = int(snap["offset"])
            object.__setattr__(
                self, "_extra_deps", list(snap.get("extra_deps") or ())
            )
            return
        object.__setattr__(self, "_offset", int(snap["offset"]))
        object.__setattr__(self, "_n_blocks", int(snap["n_blocks"]))
        object.__setattr__(self, "_has_pos", bool(snap["has_pos"]))
        object.__setattr__(self, "_run_views", snap["run_views"])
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
        has_pos = bool(
            object.__getattribute__(self, "_has_pos")
            or getattr(self._lease, "_pending_qsa_has_pos", False)
        )
        nb = int(object.__getattribute__(self, "_n_blocks"))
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
                kind="qsa",
                ratio=self.ratio,
                has_pos=has_pos,
                n_blocks=nb,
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
            kind="qsa",
            ratio=self.ratio,
            has_pos=has_pos,
            n_blocks=nb,
            kv_quant_unsupported=bool(
                getattr(self, "kv_quant_unsupported", True)
            ),
            kv_policy_exempt=bool(getattr(self, "kv_policy_exempt", False)),
        )

    def restore_l0_span(
        self,
        span_ref: Any,
        *,
        has_pos: bool | None = None,
        n_blocks: int = 0,
    ) -> None:
        if isinstance(span_ref, PageSpan) and has_pos is None:
            raise TypeError(
                "PagedQSAKVCache.restore_l0_span requires LayerPageSpan "
                "(or explicit has_pos=...) so VLM positions are not lost"
            )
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
            self._restore_from_span_materialized(span_ref, has_pos=has_pos)
            return
        span = span_ref.span if isinstance(span_ref, LayerPageSpan) else span_ref
        if not isinstance(span, PageSpan) or span.pool is not self._pool:
            self._restore_from_span_materialized(span_ref, has_pos=has_pos)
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
            self._restore_from_span_materialized(span_ref, has_pos=has_pos)
            return
        eff_has_pos = (
            bool(has_pos)
            if has_pos is not None
            else bool(getattr(span_ref, "has_pos", False))
        )
        eff_nb = (
            int(n_blocks)
            if isinstance(span_ref, PageSpan)
            else int(getattr(span_ref, "n_blocks", 0) or 0)
        )
        self.set_pending_span(
            span, span.length, has_pos=eff_has_pos, n_blocks=eff_nb
        )

    def _restore_from_span_materialized(
        self, span_ref: Any, *, has_pos: bool | None = None
    ) -> None:
        eff_has_pos = (
            bool(has_pos)
            if has_pos is not None
            else bool(getattr(span_ref, "has_pos", False))
        )
        s_idx = (0, 1, 2, 4) if eff_has_pos else (0, 1, 2)
        arrs, off = (
            span_ref.materialize_streams(self.layer_idx, stream_indices=s_idx)
            if isinstance(span_ref, PageSpan)
            else span_ref.materialize_streams(stream_indices=s_idx)
        )
        if len(arrs) < 3 or off <= 0:
            self.restore_dense_qsa(None, None, None, 0)
            return
        k, v = arrs[0], arrs[1]
        ik = arrs[2].reshape(1, off, -1)
        pos = _pos_from_slab(arrs[3], off) if eff_has_pos and len(arrs) >= 4 else None
        self.restore_dense_qsa(k, v, ik, off, pos=pos)

    def set_pending_span(
        self,
        span: PageSpan,
        match_len: int,
        *,
        has_pos: bool = False,
        n_blocks: int = 0,
    ) -> None:
        if self._dense_fallback:
            s_idx = (0, 1, 2, 4) if has_pos else (0, 1, 2)
            arrs, _ = span.materialize_streams(
                self.layer_idx, stream_indices=s_idx
            )
            ml = int(match_len)
            if len(arrs) < 3 or ml <= 0:
                self.restore_dense_qsa(None, None, None, 0)
                return
            k, v = arrs[0], arrs[1]
            ik = arrs[2].reshape(1, arrs[2].shape[2], -1)
            pos = _pos_from_slab(arrs[3], ml) if has_pos and len(arrs) >= 4 else None
            self.restore_dense_qsa(k, v, ik, ml, pos=pos)
            return
        lease: RowLease = self._lease
        ml = int(match_len)
        clamped_nb = min(max(0, int(n_blocks)), ml // self.ratio)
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
                        object.__setattr__(sib, "_n_blocks", 0)
                        object.__setattr__(sib, "_has_pos", False)
                        sib._invalidate_run_view()
            if lease.admitted:
                self._pool._release_lease_now(lease)
            lease._clear_pending_hit()
            lease.pending_span = span
            lease.pending_len = ml
            lease._pending_attached_layers = {self.layer_idx}
            lease._pending_qsa_has_pos = bool(has_pos)
            lease._pending_qsa_n_blocks = clamped_nb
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
                        object.__setattr__(sib, "_n_blocks", 0)
                        object.__setattr__(sib, "_has_pos", False)
                        sib._invalidate_run_view()
                lease.invalidate_sibling_offset_cache()
                lease._pending_attached_layers = {self.layer_idx}
                lease._pending_qsa_has_pos = bool(has_pos)
                lease._pending_qsa_n_blocks = clamped_nb
                new_plen = ml
            else:
                lease._pending_attached_layers.add(self.layer_idx)
                lease._pending_qsa_has_pos = bool(
                    lease._pending_qsa_has_pos or has_pos
                )
                lease._pending_qsa_n_blocks = min(
                    int(lease._pending_qsa_n_blocks), clamped_nb
                )
                new_plen = max(int(lease.pending_len), ml)
            if int(lease.pending_len) != new_plen:
                lease.pending_len = new_plen
                lease._sync_leak_box()
        lease.invalidate_sibling_offset_cache()
        object.__setattr__(self, "_offset", ml)
        object.__setattr__(self, "_has_pos", bool(has_pos))
        object.__setattr__(self, "_n_blocks", clamped_nb)

    def restore_dense_qsa(
        self,
        keys: mx.array | None,
        values: mx.array | None,
        ik: mx.array | None,
        offset: int,
        *,
        pos: mx.array | None = None,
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
            d.blocks = d._bt = None
            d._nbb = d.n_blocks = 0
            if off > 0 and keys is not None and values is not None and ik is not None:
                dk = owned_copy(keys[..., :off, :])
                dv = owned_copy(values[..., :off, :])
                ik3 = ik[:, :off, :] if ik.ndim == 3 else ik[:, 0, :off, :]
                dik = owned_copy(ik3)
                if pos is not None:
                    dpos = owned_copy(pos[:, :, :off].astype(mx.int32))
                    mx.async_eval(dk, dv, dik, dpos)
                    d.pos = dpos
                else:
                    mx.async_eval(dk, dv, dik)
                    d.pos = None
                d._kb, d._vb, d._ib = dk, dv, dik
                d.offset = off
            else:
                d._kb = d._vb = d._ib = d.pos = None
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
                    object.__setattr__(sib, "_n_blocks", 0)
                    object.__setattr__(sib, "_has_pos", False)
            pool._release_lease_now(lease)
            other_sib_populated = False
        if off <= 0 or keys is None or values is None or ik is None:
            object.__setattr__(self, "_offset", 0)
            object.__setattr__(self, "_n_blocks", 0)
            object.__setattr__(self, "_has_pos", False)
            return
        k_in = keys[..., :off, :]
        v_in = values[..., :off, :]
        ik_3d = ik[:, :off, :] if ik.ndim == 3 else ik[:, 0, :off, :]
        pos_in = pos[:, :, :off] if pos is not None else None
        if other_sib_populated and (
            lease.admitted
            or lease.pending_span is not None
            or lease.pending_blocks is not None
        ):
            cur_stream = mx.default_stream(mx.default_device())
            if not self._bind_if_needed(k_in, v_in, ik_3d):
                self.restore_dense_qsa(k_in, v_in, ik_3d, off, pos=pos_in)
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
                self.restore_dense_qsa(k_in, v_in, ik_3d, off, pos=pos_in)
                return
            streams = pool.layer_streams(self.layer_idx)
            assert streams is not None and len(streams) == 5
            k_in = k_in if k_in.dtype == streams[0].dtype else k_in.astype(streams[0].dtype)
            v_in = v_in if v_in.dtype == streams[1].dtype else v_in.astype(streams[1].dtype)
            ik_4d = ik_3d[:, None, :, :]
            ik_in = ik_4d if ik_4d.dtype == streams[2].dtype else ik_4d.astype(streams[2].dtype)
            pos_slab = _pos_to_slab(pos_in) if pos_in is not None else None
            if lease.single_run:
                rk, rv, rik, rblk, rpos = self._ensure_run_views()
                object.__getattribute__(self, "_split_deps").clear()
                kq = pool._kq
                rk = kq.kv_append_strided(rk, k_in, 0)
                rv = kq.kv_append_strided(rv, v_in, 0)
                rik = kq.kv_append_strided(rik, ik_in, 0)
                if pos_slab is not None:
                    rpos = kq.kv_append_strided(rpos, pos_slab, 0)
                views = (rk, rv, rik, rblk, rpos)
                object.__setattr__(self, "_run_views", views)
                pool.note_slab_write(
                    self.layer_idx,
                    lease.extent_id,
                    views,
                    lease_id=lease._holder_key,
                )
                mx.async_eval(*views)
            else:
                xs = [k_in, v_in, ik_in] if pos_slab is None else [k_in, v_in, ik_in, pos_slab]
                s_idx = (0, 1, 2) if pos_slab is None else (0, 1, 2, 4)
                res = pool.scatter_lease_layer(
                    lease,
                    self.layer_idx,
                    xs,
                    0,
                    stream=cur_stream,
                    stream_indices=s_idx,
                )
                object.__setattr__(self, "_split_deps", list(res))
                mx.async_eval(*res)
            object.__setattr__(self, "_offset", off)
            object.__setattr__(self, "_n_blocks", 0)
            object.__setattr__(self, "_has_pos", pos_in is not None)
            pool.note_layer_appended(
                lease, off, prev_offset=0, stream=cur_stream, layer_idx=self.layer_idx
            )
            lease.committed = max(lease.committed, off)
            return
        self.append_qsa(k_in, v_in, ik_3d, pos=pos_in)
        if self._dense_fallback:
            d = self._dense
            d.blocks = d._bt = None
            d._nbb = d.n_blocks = 0
            eval_arrs = self.pool_eval_arrays()
            if eval_arrs:
                mx.async_eval(*eval_arrs)
            return
        object.__setattr__(self, "_n_blocks", 0)
        eval_arrs = self.pool_eval_arrays()
        if eval_arrs:
            mx.async_eval(*eval_arrs)
        lease.committed = max(lease.committed, off)

    def _detached_dense_copy(self) -> QSAKVCache:
        out = QSAKVCache(self.ratio)
        out.dense_lift = bool(self.dense_lift)
        _copy_template_flags(out, self)
        if self._dense_fallback:
            d = self._dense
            if d.offset > 0:
                k, v = d.kv_full()
                ik = d.ik[:, : d.offset, :]
                kc, vc, ikc = owned_copy(k), owned_copy(v), owned_copy(ik)
                if d.pos is not None:
                    pc = owned_copy(d.pos[:, :, : d.offset])
                    mx.async_eval(kc, vc, ikc, pc)
                    out.pos = pc
                else:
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
        with self._pool._lock:
            self._pool._flush_active_bound_sessions_locked()
        k, v = self.kv_full()
        ik = self.ik_full()
        p = self.pos
        kc, vc, ikc = owned_copy(k), owned_copy(v), owned_copy(ik)
        if p is not None:
            pc = owned_copy(p)
            mx.async_eval(kc, vc, ikc, pc)
            out.pos = pc
        else:
            mx.async_eval(kc, vc, ikc)
        out._kb, out._vb, out._ib = kc, vc, ikc
        out.offset = off
        return out

    def prefix_cache_snapshot(self) -> dict[str, Any]:
        dense = self._detached_dense_copy()
        return {"state": dense.state, "meta_state": dense.meta_state}

    def prefix_cache_restore(self, snapshot: dict[str, Any]) -> None:
        meta = snapshot.get("meta_state")
        if meta is not None and str(meta) != "" and int(meta) != self.ratio:
            raise ValueError(
                f"PagedQSAKVCache ratio mismatch: snapshot has {meta}, "
                f"cache has {self.ratio}"
            )
        st = snapshot.get("state")
        if st is None or len(st) < 3 or st[0] is None or st[1] is None or st[2] is None:
            self.restore_dense_qsa(None, None, None, 0)
            return
        off = int(st[0].shape[2])
        pos = st[3] if len(st) >= 4 else None
        self.restore_dense_qsa(st[0], st[1], st[2], off, pos=pos)

    @classmethod
    def merge(cls, entries: list[Any], prefix_lens: list[int] | None = None) -> Any:
        if prefix_lens is not None:
            if len(entries) != 1:
                return None
            e, p = entries[0], int(prefix_lens[0])
            if isinstance(e, PagedQSAKVCache):
                d = e._detached_dense_copy()
                if p < d.offset:
                    d.trim(d.offset - p)
                return d
            return QSAKVCache.merge(entries, prefix_lens)
        if (
            len(entries) == 1
            and type(entries[0]) is PagedBatchQSAKVCache
            and entries[0].all_rows_compatible()
            and entries[0].pool.supports_paged_view
            and kq_has_paged_qsa_ops(entries[0].pool._kq)
        ):
            return entries[0]
        flat: list[Any] = []
        lpad: list[int] = []
        merged_deps: list[mx.array] = []
        merged_extra_deps: list[mx.array] = []
        has_lpad = False
        for e in entries:
            if isinstance(e, BatchQSAKVCache):
                flat.extend(e.rows)
                if isinstance(e, PagedBatchQSAKVCache):
                    merged_deps.extend(
                        a for a in e._batch_deps if isinstance(a, mx.array)
                    )
                    merged_extra_deps.extend(
                        a for a in e._extra_deps if isinstance(a, mx.array)
                    )
                if e._prefill_left_pad is not None:
                    has_lpad = True
                    lpad.extend(e._prefill_left_pad)
                else:
                    lpad.extend([0] * len(e.rows))
            else:
                flat.append(e)
                lpad.append(0)
        if any(getattr(e, "dense_lift", False) for e in entries) or any(
            getattr(r, "dense_lift", False) for r in flat
        ):
            dense_rows = [
                r._detached_dense_copy() if isinstance(r, PagedQSAKVCache) else r
                for r in flat
            ]
            return _merge_qsa_rows_to_batch_kv(
                dense_rows, lpad if has_lpad else None
            )
        if (
            flat
            and all(
                isinstance(r, PagedQSAKVCache) and not r._dense_fallback
                for r in flat
            )
            and len({id(r.pool) for r in flat}) == 1
            and len({r.layer_idx for r in flat}) == 1
            and len({r.ratio for r in flat}) == 1
            and flat[0].pool.supports_paged_view
            and kq_has_paged_qsa_ops(flat[0].pool._kq)
        ):
            if len(flat) > 1:
                for r in flat:
                    r.lease.set_hit_route("batch")
            out_b = PagedBatchQSAKVCache(
                flat[0].pool,
                flat[0].layer_idx,
                flat,
                prefill_left_pad=lpad if has_lpad else None,
            )
            if merged_deps:
                out_b._batch_deps = merged_deps
            if merged_extra_deps:
                out_b._extra_deps = merged_extra_deps
            return out_b
        dense_rows = [
            r._detached_dense_copy() if isinstance(r, PagedQSAKVCache) else r
            for r in flat
        ]
        return BatchQSAKVCache(
            dense_rows, prefill_left_pad=lpad if has_lpad else None
        )

    def __deepcopy__(self, memo: dict[int, Any]) -> QSAKVCache:
        return self._detached_dense_copy()

    def __reduce__(self):
        raise TypeError("PagedQSAKVCache cannot be pickled")


class PagedBatchQSAKVCache(BatchQSAKVCache):
    """Batched 5-stream paged QSA cache backed by ``qsa_pool``."""

    is_paged = True
    is_paged_batch = True
    is_paged_qsa = True
    is_pooled = True
    holds_row_caches = True

    def __init__(
        self,
        pool: PagePool,
        layer_idx: int,
        rows: Sequence[QSAKVCache],
        *,
        prefill_left_pad: Sequence[int] | None = None,
    ) -> None:
        super().__init__(list(rows), prefill_left_pad=prefill_left_pad)
        self.pool = pool
        self.layer_idx = int(layer_idx)
        self.ratio = int(rows[0].ratio) if rows else 4
        self._batch_deps: list[mx.array] = []
        self._extra_deps: list[mx.array] = []

    @classmethod
    def merge(cls, caches: Sequence[Any]) -> BatchQSAKVCache:
        if not caches:
            raise ValueError("Cannot merge empty cache list")
        if (
            len(caches) == 1
            and type(caches[0]) is cls
            and caches[0].all_rows_compatible()
            and caches[0].pool.supports_paged_view
            and kq_has_paged_qsa_ops(caches[0].pool._kq)
        ):
            return caches[0]
        return PagedQSAKVCache.merge(list(caches))

    def all_rows_compatible(self) -> bool:
        return bool(self.rows) and all(
            isinstance(r, PagedQSAKVCache)
            and not r._dense_fallback
            and r.pool is self.pool
            and r.layer_idx == self.layer_idx
            and int(r.ratio) == self.ratio
            and not bool(r.dense_lift)
            for r in self.rows
        )

    @property
    def is_active_paged(self) -> bool:
        return any(
            isinstance(r, PagedQSAKVCache) and not r._dense_fallback
            for r in self.rows
        )

    def all_rows_active_paged(self) -> bool:
        return bool(self.rows) and all(
            isinstance(r, PagedQSAKVCache)
            and not r._dense_fallback
            and r.pool is self.pool
            and r.layer_idx == self.layer_idx
            and r.lease.admitted
            for r in self.rows
        )

    def append_batch_qsa(
        self,
        keys: mx.array,
        values: mx.array,
        ik: mx.array,
    ) -> bool:
        """Batch-append ``[B, H_kv, L, D]`` K/V and ``[B, L, D_idx]`` ik into
        all active paged text-only rows via ONE ``kv_pool_append`` dispatch.

        Returns False if any row fell back to dense or carries VLM positions
        (caller falls back to per-row ``_attend`` cleanly).
        """
        B, _, L, _ = keys.shape
        if (
            len(self.rows) != B
            or not kq_has_paged_batch_ops(self.pool._kq)
            or not all(
                isinstance(r, PagedQSAKVCache)
                and not r._dense_fallback
                and not r._has_pos
                and not getattr(r.lease, "_pending_qsa_has_pos", False)
                and r.pool is self.pool
                and r.layer_idx == self.layer_idx
                for r in self.rows
            )
        ):
            return False
        if L <= 0:
            return True
        cur_stream = mx.default_stream(mx.default_device())
        for b, row_c in enumerate(self.rows):
            assert isinstance(row_c, PagedQSAKVCache)
            if not row_c._prepare_row_for_append(
                keys[b : b + 1],
                values[b : b + 1],
                ik[b : b + 1],
                cur_stream,
            ):
                pending_fb = [*self._extra_deps, *self._batch_deps]
                if pending_fb:
                    from gmlx.cache.kv_append import _can_attach_deps, depends_keys

                    all_attached = bool(self.rows)
                    for r_fb in self.rows:
                        if isinstance(r_fb, PagedQSAKVCache):
                            r_fb.note_extra_deps(pending_fb)
                        elif _can_attach_deps(r_fb):
                            depends_keys(r_fb, pending_fb)
                        else:
                            all_attached = False
                    if all_attached:
                        self._batch_deps = []
                        self._extra_deps = []
                    else:
                        self._extra_deps = pending_fb
                        self._batch_deps = []
                return False
        streams = self.pool.layer_streams(self.layer_idx)
        assert streams is not None and len(streams) == 5
        k_in = keys if keys.dtype == streams[0].dtype else keys.astype(streams[0].dtype)
        if L > 0:
            all_deps: list[mx.array] = [*self._extra_deps, *self._batch_deps]
            self._extra_deps = []
            for r in self.rows:
                if isinstance(r, PagedQSAKVCache):
                    red = object.__getattribute__(r, "_extra_deps")
                    if red:
                        all_deps.extend(red)
                        red.clear()
            if all_deps:
                k_in = mx.depends(k_in, all_deps)
        elif self._batch_deps:
            k_in = mx.depends(k_in, self._batch_deps)
        v_in = values if values.dtype == streams[1].dtype else values.astype(streams[1].dtype)
        ik_4d = ik if ik.ndim == 4 else ik[:, None, :, :]
        ik_in = ik_4d if ik_4d.dtype == streams[2].dtype else ik_4d.astype(streams[2].dtype)
        prev_offsets = [int(r.offset) for r in self.rows]
        leases = [r.lease for r in self.rows]  # type: ignore[union-attr]
        res = self.pool.append_leases_layer(
            leases,
            self.layer_idx,
            [k_in, v_in, ik_in],
            prev_offsets,
            stream=cur_stream,
            stream_indices=(0, 1, 2),
        )
        self._batch_deps = list(res)
        for r, prev in zip(self.rows, prev_offsets):
            assert isinstance(r, PagedQSAKVCache)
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
        return True

    def finish_batch_blocks(
        self, finish: Callable[[mx.array, int], mx.array]
    ) -> bool:
        """Finish any newly completed blocks across all rows into stream 3.

        Returns False if any row fell back to dense during CoW/finish.
        """
        r = self.ratio
        for row_c in self.rows:
            if not isinstance(row_c, PagedQSAKVCache) or row_c._dense_fallback:
                return False
            row_c.ensure_blocks_finished(row_c.offset // r, finish)
            if row_c._dense_fallback:
                return False
        return True

    def make_pool_ref(
        self,
        *,
        stream_indices: Sequence[int] | None = None,
        lengths: Sequence[int] | None = None,
    ) -> tuple[Any, int]:
        leases = [r.lease for r in self.rows]  # type: ignore[union-attr]
        lens = (
            [int(r.offset) for r in self.rows]
            if lengths is None
            else [int(x) for x in lengths]
        )
        return self.pool.make_sdpa_pool_ref(
            leases, self.layer_idx, lens, stream_indices=stream_indices
        )

    @classmethod
    def ingest_dense_qsa_for_batch(
        cls,
        pool: PagePool,
        leases: Sequence[RowLease],
        layer_idx: int,
        cb: Any,
    ) -> "PagedBatchQSAKVCache":
        """Ingest dense ``BatchQSAKVCache`` or single-row ``QSAKVCache`` into
        ``pool`` using the pre-created shared ``leases``."""
        if isinstance(cb, BatchQSAKVCache):
            src_rows = list(cb.rows)
            plp = list(cb._prefill_left_pad) if cb._prefill_left_pad is not None else None
        else:
            src_rows = [cb]
            plp = None
        if len(src_rows) != len(leases):
            raise ValueError(
                f"ingest_dense_qsa_for_batch row count {len(src_rows)} != leases {len(leases)}"
            )
        out_rows: list[PagedQSAKVCache] = []
        for src, lease in zip(src_rows, leases):
            if isinstance(src, PagedQSAKVCache) and src._dense_fallback:
                src = src._dense
            rc = PagedQSAKVCache.create(
                pool, lease, layer_idx, ratio=int(src.ratio), template=src
            )
            if int(src.offset) > 0:
                k, v = src.kv_full()
                ik = src.ik[:, : src.offset, :]
                rc.restore_dense_qsa(k, v, ik, int(src.offset), pos=src.pos)
                if rc._dense_fallback:
                    raise PagePoolOutOfMemoryError(
                        "QSA PagePool exhausted while ingesting dense row"
                    )
            out_rows.append(rc)
        return cls(pool, layer_idx, out_rows, prefill_left_pad=plp)

    def extend(self, other: Any) -> None:
        if isinstance(other, PagedBatchQSAKVCache) and (
            other.pool is not self.pool
            or other.layer_idx != self.layer_idx
            or int(other.ratio) != self.ratio
        ):
            raise ValueError(
                "PagedBatchQSAKVCache.extend requires matching pool, "
                "layer_idx, and ratio"
            )
        other_rows = other.rows if isinstance(other, BatchQSAKVCache) else [other]
        if not self.all_rows_compatible() or any(
            not isinstance(r, PagedQSAKVCache)
            or r._dense_fallback
            or r.pool is not self.pool
            or r.layer_idx != self.layer_idx
            or int(r.ratio) != self.ratio
            or bool(r.dense_lift)
            for r in other_rows
        ):
            raise ValueError(
                "PagedBatchQSAKVCache.extend requires compatible active paged "
                "non-dense_lift rows on the same pool, layer, and ratio"
            )
        n_self = len(self.rows)
        n_other = len(other_rows)
        other_lpad = (
            other._prefill_left_pad if isinstance(other, BatchQSAKVCache) else None
        )
        if self._prefill_left_pad is not None or other_lpad is not None:
            lpad = (
                list(self._prefill_left_pad)
                if self._prefill_left_pad is not None
                else [0] * n_self
            )
            lpad.extend(
                list(other_lpad) if other_lpad is not None else [0] * n_other
            )
            self._prefill_left_pad = lpad if any(p > 0 for p in lpad) else None
        if isinstance(other, PagedBatchQSAKVCache):
            if other._batch_deps:
                self._batch_deps.extend(other._batch_deps)
                other._batch_deps = []
            if other._extra_deps:
                self._extra_deps.extend(other._extra_deps)
                other._extra_deps = []
        self.rows.extend(other_rows)
        if isinstance(other, BatchQSAKVCache):
            other.rows.clear()
            other._prefill_left_pad = None

    @property
    def state(self):
        deps = tuple(
            a
            for a in (*self._extra_deps, *self._batch_deps)
            if isinstance(a, mx.array)
        )
        out = []
        for bi, r in enumerate(self.rows):
            if isinstance(r, PagedQSAKVCache):
                row_arrs = tuple(r.pool_eval_arrays())
            else:
                row_arrs = tuple(
                    a
                    for a in (
                        r._kb,
                        r._vb,
                        r._ib,
                        r._kt,
                        r._vt,
                        r._it,
                        r.blocks,
                        r._bt,
                        r.pos,
                    )
                    if a is not None
                )
            if bi == 0 and deps:
                row_arrs = deps + row_arrs
            out.append(row_arrs)
        return out

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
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
        if self._prefill_left_pad is not None:
            lpad = [self._prefill_left_pad[i] for i in keep]
            self._prefill_left_pad = lpad if any(p > 0 for p in lpad) else None
        if dropped:
            from gmlx.cache.kv_cache import release_prompt_cache

            release_prompt_cache(dropped, exclude=self.rows)

    def row_cache(self, idx: int) -> QSAKVCache:
        return self.rows[int(idx)]

    def extract(self, idx: int) -> QSAKVCache:
        row = self.rows[int(idx)]
        if isinstance(row, PagedQSAKVCache):
            return row._detached_dense_copy()
        return super().extract(int(idx))

    def to_dense_batch(self) -> Any:
        dense_rows = [
            r._detached_dense_copy() if isinstance(r, PagedQSAKVCache) else r
            for r in self.rows
        ]
        if any(getattr(r, "dense_lift", False) for r in self.rows):
            return _merge_qsa_rows_to_batch_kv(
                dense_rows, self._prefill_left_pad
            )
        return BatchQSAKVCache(
            dense_rows,
            prefill_left_pad=(
                list(self._prefill_left_pad)
                if self._prefill_left_pad is not None
                else None
            ),
        )

    def note_extra_deps(self, arrs: Sequence[mx.array]) -> None:
        dep_list = [a for a in arrs if isinstance(a, mx.array)]
        if not dep_list:
            return
        from gmlx.cache.kv_append import depends_keys

        needs_batch_queue = not self.rows
        for r in self.rows:
            if isinstance(r, PagedQSAKVCache) and not r._dense_fallback:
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

    def commit(self, *, stream: Any = None) -> None:
        for r in self.rows:
            if isinstance(r, PagedQSAKVCache):
                r.commit(stream=stream)

    def release(self) -> None:
        self._batch_deps = []
        self._extra_deps = []
        for r in self.rows:
            if isinstance(r, PagedQSAKVCache):
                r.release()

    def pool_eval_arrays(self) -> list[mx.array]:
        out: list[mx.array] = [
            a
            for a in (*self._extra_deps, *self._batch_deps)
            if isinstance(a, mx.array)
        ]
        for r in self.rows:
            if isinstance(r, PagedQSAKVCache):
                out.extend(r.pool_eval_arrays())
            else:
                out.extend(r.lazy_arrays())
        return out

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
            not isinstance(r, PagedQSAKVCache) or r._dense_fallback
            for r in self.rows
        ):
            raise TypeError(
                "PagedBatchQSAKVCache.snapshot_cursor requires all active paged rows"
            )
        layer_slabs = self.pool.snapshot_layer_slabs(self.layer_idx)
        return {
            "rows": [r.snapshot_cursor() for r in self.rows],
            "prefill_left_pad": (
                list(self._prefill_left_pad)
                if self._prefill_left_pad is not None
                else None
            ),
            "batch_deps": list(self._batch_deps),
            "extra_deps": list(self._extra_deps),
            "layer_slabs": layer_slabs,
        }

    def restore_cursor(self, snap: dict[str, Any]) -> None:
        for r, rsnap in zip(self.rows, snap["rows"]):
            if rsnap is not None and isinstance(r, PagedQSAKVCache):
                r.restore_cursor(rsnap)
        self.pool.restore_layer_slabs(
            self.layer_idx,
            snap.get("layer_slabs"),
            frozenset(
                r.lease._holder_key
                for r in self.rows
                if isinstance(r, PagedQSAKVCache)
            ),
        )
        plp = snap.get("prefill_left_pad")
        self._prefill_left_pad = list(plp) if plp is not None else None
        self._batch_deps = list(snap.get("batch_deps") or ())
        self._extra_deps = list(snap.get("extra_deps") or ())

    def __reduce__(self):
        raise TypeError("PagedBatchQSAKVCache cannot be pickled")
