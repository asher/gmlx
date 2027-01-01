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
and the ``mlx-kquant`` QSA pool kernels.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import mlx.core as mx

from gmlx.cache import refusals
from gmlx.cache.page_pool import (
    LayerPageSpan,
    PagePool,
    PagePoolContextLimitError,
    PagePoolOutOfMemoryError,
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
    kq_has_paged_batch_ops,
    kq_has_paged_qsa_ops,
)
from gmlx.models.qwen4_exp.model import BatchQSAKVCache, QSAKVCache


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


def _attach_deps_to_dense_qsa_batch(
    batch: Any, deps: Sequence[mx.array], *, eval_now: bool = True
) -> None:
    attach_or_eval_deps(batch, deps, eval_now=eval_now)


def _eval_dense_qsa_arrays(cache: Any) -> None:
    arrs: list[mx.array] = []
    if isinstance(cache, BatchQSAKVCache):
        for r in cache.rows:
            for attr in ("_kb", "_vb", "_ib", "pos"):
                a = getattr(r, attr, None)
                if isinstance(a, mx.array):
                    arrs.append(a)
    elif isinstance(cache, QSAKVCache):
        for attr in ("_kb", "_vb", "_ib", "pos"):
            a = getattr(cache, attr, None)
            if isinstance(a, mx.array):
                arrs.append(a)
    else:
        k = getattr(cache, "keys", None)
        v = getattr(cache, "values", None)
        if isinstance(k, mx.array):
            arrs.append(k)
        if isinstance(v, mx.array) and int(v.shape[-1]) > 0:
            arrs.append(v)
    if arrs:
        mx.async_eval(*arrs)


def _merge_qsa_rows_to_batch_kv(
    dense_rows: Sequence[Any],
    prefill_left_pad: Sequence[int] | None = None,
    *,
    eval_now: bool = True,
) -> Any:
    """Merge detached dense QSA rows into a ``BatchKVCache`` while keeping
    per-row ``_prefill_left_pad`` on empty cold rows."""
    from gmlx.cache.kv_cache import BatchKVCache

    row_list = list(dense_rows)
    out_kv = BatchKVCache.merge(row_list)
    if eval_now and out_kv.keys is not None and out_kv.values is not None:
        mx.async_eval(out_kv.keys, out_kv.values)
    if (
        prefill_left_pad is not None
        and len(prefill_left_pad) == len(row_list)
        and any(int(p) > 0 for p in prefill_left_pad)
    ):
        if out_kv.keys is None:
            out_kv = merge_template_flags(
                BatchKVCache([int(p) for p in prefill_left_pad]), *row_list
            )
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


class PagedQSAKVCache(PagedCacheBase, QSAKVCache):
    """Single-row 5-stream paged QSA cache sharing a RowLease across QSA layers."""

    _pool: PagePool
    _lease: RowLease
    layer_idx: int
    ratio: int
    _offset: int
    _n_blocks: int
    _has_pos: bool

    is_plain_kv = False
    is_paged = True
    is_paged_qsa = True
    is_pooled = True
    _is_single_row_cache = True
    kv_quant_unsupported = True
    holds_config_pools = True
    preserve_auxiliary_kv_state = True
    row_batch_merge = True
    dense_lift = False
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
        object.__setattr__(self, "ratio", r)
        object.__setattr__(self, "_n_blocks", 0)
        object.__setattr__(self, "_has_pos", False)
        object.__setattr__(self, "_run_views", None)
        self._init_paged_base(pool, lease, layer_idx, template=template)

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

    def _run_view_arrays(self) -> tuple[mx.array, ...]:
        views = object.__getattribute__(self, "_run_views")
        if views is None:
            return ()
        return tuple(a for a in views if isinstance(a, mx.array))

    def _clear_run_views(self) -> None:
        object.__setattr__(self, "_run_views", None)
        object.__setattr__(self, "_run_version", -1)

    def _on_sibling_reset(self) -> None:
        object.__setattr__(self, "_offset", 0)
        object.__setattr__(self, "_n_blocks", 0)
        object.__setattr__(self, "_has_pos", False)
        self._invalidate_run_view()

    def _on_trimmed(self, new_off: int) -> None:
        nb = int(object.__getattribute__(self, "_n_blocks"))
        object.__setattr__(self, "_n_blocks", min(nb, new_off // self.ratio))
        if new_off == 0:
            object.__setattr__(self, "_has_pos", False)

    def _on_sync_pending_offset(self, span: PageSpan | None) -> None:
        del span
        lease: RowLease = self._lease
        cur = int(lease.pending_len)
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

    def _cursor_extra_state(self) -> dict[str, Any]:
        return {
            "n_blocks": int(object.__getattribute__(self, "_n_blocks")),
            "has_pos": bool(object.__getattribute__(self, "_has_pos")),
            "run_views": object.__getattribute__(self, "_run_views"),
        }

    def _restore_cursor_extra_state(self, snap: dict[str, Any]) -> None:
        object.__setattr__(self, "_n_blocks", int(snap["n_blocks"]))
        object.__setattr__(self, "_has_pos", bool(snap["has_pos"]))
        object.__setattr__(self, "_run_views", snap.get("run_views"))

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

    def _bind_if_needed(
        self, keys: mx.array, values: mx.array, ik: mx.array
    ) -> None:
        pool: PagePool = self._pool
        existing = pool.layer_streams(self.layer_idx)
        if existing is not None:
            if len(existing) != 5 or int(existing[3].tokens_per_row) != self.ratio:
                raise ValueError(
                    f"PagedQSAKVCache layer {self.layer_idx} bound streams "
                    f"incompatible with ratio={self.ratio}"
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
        ):
            if (
                keys.ndim == 4
                and values.ndim == 4
                and int(keys.shape[0]) == 1
                and int(values.shape[0]) == 1
            ):
                pool.refuse_layer(self.layer_idx)
            raise ValueError(
                f"PagedQSAKVCache layer {self.layer_idx} incompatible shapes "
                f"K={tuple(keys.shape)}, V={tuple(values.shape)}, "
                f"ik={tuple(ik.shape)}"
            )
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
            if pool.layer_streams(self.layer_idx) is None:
                pool.refuse_layer(self.layer_idx)
            raise

    def _prepare_row_for_append(
        self,
        keys: mx.array,
        values: mx.array,
        ik: mx.array,
        cur_stream: Any,
        *,
        need_pos: bool = False,
        check_blocks: bool = False,
    ) -> int:
        self._bind_if_needed(keys, values, ik)
        has_pos = bool(
            object.__getattribute__(self, "_has_pos")
            or getattr(self._lease, "_pending_qsa_has_pos", False)
        )
        n = int(keys.shape[2])
        want_pos_cow = bool(need_pos and not has_pos)
        ratio = self.ratio
        n_blocks_cur = int(object.__getattribute__(self, "_n_blocks"))

        def _extra_cow(ls: RowLease, prev_o: int, new_o: int) -> bool:
            if want_pos_cow and prev_o > 0 and self._pool.would_overwrite_shared(
                ls, 0, prev_o
            ):
                return True
            if check_blocks and ratio > 0:
                new_b = new_o // ratio
                if new_b > n_blocks_cur and self._pool.would_overwrite_shared(
                    ls,
                    n_blocks_cur * ratio,
                    new_b * ratio,
                    row_granularity=ratio,
                ):
                    return True
            return False

        cow_fn = _extra_cow if (want_pos_cow or check_blocks) else None
        return self._prepare_admit_and_grow(
            n, cur_stream=cur_stream, extra_cow_check=cow_fn
        )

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
        # Read pending_qsa_has_pos BEFORE _prepare_row_for_append because
        # admit_lease clears lease._pending_qsa_has_pos on admission.
        pre_has_pos = bool(
            object.__getattribute__(self, "_has_pos")
            or getattr(self._lease, "_pending_qsa_has_pos", False)
        )
        need_pos = pos is not None or pre_has_pos
        cur_stream = mx.default_stream(mx.default_device())
        prev = self._prepare_row_for_append(
            keys, values, ik, cur_stream, need_pos=need_pos
        )
        pool: PagePool = self._pool
        lease: RowLease = self._lease
        n = int(keys.shape[2])
        new_off = prev + n
        streams = pool.layer_streams(self.layer_idx)
        assert streams is not None and len(streams) == 5

        has_pos = bool(pre_has_pos or object.__getattribute__(self, "_has_pos"))
        pos_in: mx.array | None = None
        extra: list[mx.array] = []
        if need_pos:
            if not has_pos:
                if prev > 0:
                    if pool.would_overwrite_shared(lease, 0, prev):
                        try:
                            pool.ensure_capacity(
                                lease, new_off, stream=cur_stream, force_move=True
                            )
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
                    extra = self._pop_extra_deps()
                    backfill = _identity_pos_slab(0, prev)
                    if extra:
                        backfill = mx.depends(backfill, extra)
                    self._write_pos_range(backfill, 0, cur_stream)
            object.__setattr__(self, "_has_pos", True)
            pos_in = (
                _pos_to_slab(pos)
                if pos is not None
                else _identity_pos_slab(prev, n)
            )

        if not extra and n > 0:
            extra = self._pop_extra_deps()
        ik_4d = ik if ik.ndim == 4 else ik[:, None, :, :]
        if extra:
            keys = mx.depends(keys, extra)
            if lease.single_run:
                values = mx.depends(values, extra)
                ik_4d = mx.depends(ik_4d, extra)
                if pos_in is not None:
                    pos_in = mx.depends(pos_in, extra)
        k_in = keys if keys.dtype == streams[0].dtype else keys.astype(streams[0].dtype)
        v_in = values if values.dtype == streams[1].dtype else values.astype(streams[1].dtype)
        ik_in = ik_4d if ik_4d.dtype == streams[2].dtype else ik_4d.astype(streams[2].dtype)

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

    def ensure_blocks_finished(
        self, n_blocks: int, finish: Callable[[mx.array, int], mx.array]
    ) -> None:
        """Finish any newly completed block keys ``[self._n_blocks, n_blocks)``
        into stream 3 without gathering stream 3 back."""
        nb_target = int(n_blocks)
        nb_cur = int(object.__getattribute__(self, "_n_blocks"))
        if nb_target <= nb_cur:
            return
        pool: PagePool = self._pool
        lease: RowLease = self._lease
        r = self.ratio
        if not lease.admitted:
            if not self._ensure_admitted_for_read():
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
        self.ensure_blocks_finished(n_blocks, finish)
        if not self._ensure_admitted_for_read():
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
        except PagePoolContextLimitError as exc:
            if lease.no_grow > 0:
                raise PagePoolContextLimitError(
                    f"paged_no_grow violation: {exc}"
                ) from None
            raise
        except (PagePoolOutOfMemoryError, ValueError):
            if lease.no_grow > 0:
                raise RuntimeError(
                    "paged_no_grow violation: cannot admit inside "
                    "droppable graph build"
                ) from None
            raise
        return True

    def kv_full(self) -> tuple[mx.array, mx.array]:
        off = int(object.__getattribute__(self, "_offset"))
        lease: RowLease = self._lease
        if off <= 0 or self._pool.layer_streams(self.layer_idx) is None:
            raise RuntimeError("PagedQSAKVCache.kv_full on empty cache")
        if not lease.admitted:
            span = lease.pending_span
            take = min(off, int(lease.pending_len))
            if span is None or take <= 0:
                raise RuntimeError("PagedQSAKVCache.kv_full on empty cache")
            gk, gv = self._pool.gather_pages_layer(
                self.layer_idx, span.pages, 0, take, stream_indices=(0, 1)
            )
            return gk, gv
        if lease.single_run:
            rk, rv, _, _, _ = self._ensure_run_views()
            return rk[..., :off, :], rv[..., :off, :]
        gk, gv = self._pool.gather_lease_layer(
            lease, self.layer_idx, 0, off, stream_indices=(0, 1)
        )
        return gk, gv

    def ik_full(self) -> mx.array:
        off = int(object.__getattribute__(self, "_offset"))
        lease: RowLease = self._lease
        if off <= 0 or self._pool.layer_streams(self.layer_idx) is None:
            raise RuntimeError("PagedQSAKVCache.ik_full on empty cache")
        if not lease.admitted:
            span = lease.pending_span
            take = min(off, int(lease.pending_len))
            if span is None or take <= 0:
                raise RuntimeError("PagedQSAKVCache.ik_full on empty cache")
            (gik,) = self._pool.gather_pages_layer(
                self.layer_idx, span.pages, 0, take, stream_indices=(2,)
            )
            return gik.reshape(1, take, -1)
        if lease.single_run:
            _, _, rik, _, _ = self._ensure_run_views()
            return rik[..., :off, :].reshape(1, off, -1)
        (gik,) = self._pool.gather_lease_layer(
            lease, self.layer_idx, 0, off, stream_indices=(2,)
        )
        return gik.reshape(1, off, -1)

    def attend_all(self, q: mx.array, scale: float) -> mx.array | None:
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
        return None

    def attend_sel(self, q, sel: mx.array, tail: mx.array, bias, scale):
        return None

    def hold_writes(self, arrays: list) -> None:
        return None

    def _fold(self) -> None:
        return None

    @property
    def n_blocks(self) -> int:
        return int(object.__getattribute__(self, "_n_blocks"))

    @n_blocks.setter
    def n_blocks(self, value: int) -> None:
        object.__setattr__(self, "_n_blocks", int(value))

    @property
    def pos(self) -> mx.array | None:
        lease: RowLease = self._lease
        has_pos = bool(
            object.__getattribute__(self, "_has_pos")
            or (
                not lease.admitted
                and getattr(lease, "_pending_qsa_has_pos", False)
            )
        )
        off = int(object.__getattribute__(self, "_offset"))
        if not has_pos or off <= 0 or self._pool.layer_streams(self.layer_idx) is None:
            return None
        if not lease.admitted:
            span = lease.pending_span
            take = min(off, int(lease.pending_len))
            if span is None or take <= 0:
                return None
            (gpos,) = self._pool.gather_pages_layer(
                self.layer_idx, span.pages, 0, take, stream_indices=(4,)
            )
            return _pos_from_slab(gpos, take)
        if lease.single_run:
            _, _, _, _, rpos = self._ensure_run_views()
            return _pos_from_slab(rpos, off)
        (gpos,) = self._pool.gather_lease_layer(
            lease, self.layer_idx, 0, off, stream_indices=(4,)
        )
        return _pos_from_slab(gpos, off)

    @pos.setter
    def pos(self, value: Any) -> None:
        raise TypeError("direct pos assignment is forbidden on PagedQSAKVCache")

    @property
    def keys(self) -> mx.array | None:
        if self.offset <= 0:
            return None
        return self.kv_full()[0]

    @keys.setter
    def keys(self, value: Any) -> None:
        raise TypeError("foreign keys assignment is forbidden on PagedQSAKVCache")

    @property
    def values(self) -> mx.array | None:
        if self.offset <= 0:
            return None
        return self.kv_full()[1]

    @values.setter
    def values(self, value: Any) -> None:
        raise TypeError("foreign values assignment is forbidden on PagedQSAKVCache")

    @property
    def ik(self) -> mx.array | None:
        if self.offset <= 0:
            return None
        return self.ik_full()

    @ik.setter
    def ik(self, value: Any) -> None:
        raise TypeError("foreign ik assignment is forbidden on PagedQSAKVCache")

    @property
    def state(self):
        if self.offset <= 0:
            return (None, None, None)
        k, v = self.kv_full()
        ik = self.ik_full()
        p = self.pos
        return (k, v, ik) if p is None else (k, v, ik, p)

    @state.setter
    def state(self, v):
        raise TypeError("direct state assignment is forbidden on PagedQSAKVCache")

    @property
    def meta_state(self) -> str:
        return str(self.ratio)

    def capture_l0_span(self) -> LayerPageSpan | None:
        has_pos = bool(
            object.__getattribute__(self, "_has_pos")
            or getattr(self._lease, "_pending_qsa_has_pos", False)
        )
        nb = int(object.__getattribute__(self, "_n_blocks"))
        return self._capture_l0_span_core(
            kind="qsa", ratio=self.ratio, has_pos=has_pos, n_blocks=nb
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
            self._apply_span_meta(span_ref)
        span = span_ref.span if isinstance(span_ref, LayerPageSpan) else span_ref
        if (
            not isinstance(span, PageSpan)
            or span.pool is not self._pool
            or self._is_reverse_order_l0_restore(span)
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
        lease: RowLease = self._lease
        ml = int(match_len)
        clamped_nb = min(max(0, int(n_blocks)), ml // self.ratio)
        is_fresh_or_reset = (
            lease.pending_span is not span
            or self.offset > 0
            or self.layer_idx in lease._pending_attached_layers
        )
        self._set_pending_span_core(span, ml)
        if is_fresh_or_reset:
            lease._pending_qsa_has_pos = bool(has_pos)
            lease._pending_qsa_n_blocks = clamped_nb
        else:
            lease._pending_qsa_has_pos = bool(
                lease._pending_qsa_has_pos or has_pos
            )
            lease._pending_qsa_n_blocks = min(
                int(lease._pending_qsa_n_blocks), clamped_nb
            )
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
        lease: RowLease = self._lease
        pool: PagePool = self._pool
        other_sib_populated = self._prepare_dense_restore_siblings()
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
            assert streams is not None and len(streams) == 5
            extra = self._pop_extra_deps()
            ik_4d = ik_3d[:, None, :, :]
            pos_slab = _pos_to_slab(pos_in) if pos_in is not None else None
            if extra:
                k_in = mx.depends(k_in, extra)
                if lease.single_run:
                    v_in = mx.depends(v_in, extra)
                    ik_4d = mx.depends(ik_4d, extra)
                    if pos_slab is not None:
                        pos_slab = mx.depends(pos_slab, extra)
            k_in = k_in if k_in.dtype == streams[0].dtype else k_in.astype(streams[0].dtype)
            v_in = v_in if v_in.dtype == streams[1].dtype else v_in.astype(streams[1].dtype)
            ik_in = ik_4d if ik_4d.dtype == streams[2].dtype else ik_4d.astype(streams[2].dtype)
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
                if res:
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
        object.__setattr__(self, "_n_blocks", 0)
        eval_arrs = self.pool_eval_arrays()
        if eval_arrs:
            mx.async_eval(*eval_arrs)
        lease.committed = max(lease.committed, off)

    def _detached_dense_copy(self, *, eval_now: bool = True) -> QSAKVCache:
        self.sync_pending_offset()
        out = self._finalize_dense_copy(QSAKVCache(self.ratio))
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
            has_pos = bool(
                object.__getattribute__(self, "_has_pos")
                or getattr(lease, "_pending_qsa_has_pos", False)
            )
            idx_sel = (0, 1, 2, 4) if has_pos else (0, 1, 2)
            arrs = self._pool.gather_pages_layer(
                self.layer_idx,
                span.pages,
                0,
                plen,
                stream_indices=idx_sel,
            )
            dk = arrs[0]
            dv = arrs[1]
            dik = arrs[2].reshape(1, plen, -1)
            out._kb, out._vb, out._ib = dk, dv, dik
            out.offset = plen
            if has_pos:
                dpos = _pos_from_slab(arrs[3], plen)
                out.pos = dpos
                self._attach_pending_deps_to_dense(out, eval_now=False)
                if eval_now:
                    mx.async_eval(out._kb, out._vb, out._ib, out.pos)
            else:
                out.pos = None
                self._attach_pending_deps_to_dense(out, eval_now=False)
                if eval_now:
                    mx.async_eval(out._kb, out._vb, out._ib)
            return out
        with self._pool._lock:
            self._pool._flush_active_bound_sessions_locked()
        k, v = self.kv_full()
        ik = self.ik_full()
        p = self.pos
        kc, vc, ikc = owned_copy(k), owned_copy(v), owned_copy(ik)
        out._kb, out._vb, out._ib = kc, vc, ikc
        out.offset = off
        if p is not None:
            pc = owned_copy(p)
            out.pos = pc
            self._attach_pending_deps_to_dense(out, eval_now=False)
            if eval_now:
                mx.async_eval(out._kb, out._vb, out._ib, out.pos)
        else:
            self._attach_pending_deps_to_dense(out, eval_now=False)
            if eval_now:
                mx.async_eval(out._kb, out._vb, out._ib)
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
            and not bool(getattr(entries[0], "dense_lift", False))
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
            row_extra_deps = [
                a
                for r in flat
                if isinstance(r, PagedQSAKVCache)
                for a in r._pending_dense_deps()
            ]
            dense_rows = [
                r._detached_dense_copy(eval_now=False)
                if isinstance(r, PagedQSAKVCache)
                else r
                for r in flat
            ]
            out_kv = _merge_qsa_rows_to_batch_kv(
                dense_rows, lpad if has_lpad else None, eval_now=False
            )
            _attach_deps_to_dense_qsa_batch(
                out_kv,
                (*merged_deps, *merged_extra_deps, *row_extra_deps),
                eval_now=False,
            )
            _eval_dense_qsa_arrays(out_kv)
            merge_template_flags(out_kv, *entries)
            return out_kv
        if (
            flat
            and all(isinstance(r, PagedQSAKVCache) for r in flat)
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
                out_b.note_extra_deps(merged_extra_deps)
            merge_template_flags(out_b, *entries)
            return out_b
        row_extra_deps = [
            a
            for r in flat
            if isinstance(r, PagedQSAKVCache)
            for a in r._pending_dense_deps()
        ]
        dense_rows = [
            r._detached_dense_copy(eval_now=False)
            if isinstance(r, PagedQSAKVCache)
            else r
            for r in flat
        ]
        out_dense = BatchQSAKVCache(
            dense_rows, prefill_left_pad=lpad if has_lpad else None
        )
        _attach_deps_to_dense_qsa_batch(
            out_dense,
            (*merged_deps, *merged_extra_deps, *row_extra_deps),
            eval_now=False,
        )
        _eval_dense_qsa_arrays(out_dense)
        merge_template_flags(out_dense, *entries)
        return out_dense


class PagedBatchQSAKVCache(PagedRowBatchBase, BatchQSAKVCache):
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
        rows: Sequence[PagedQSAKVCache],
        *,
        prefill_left_pad: Sequence[int] | None = None,
        template: Any = None,
    ) -> None:
        BatchQSAKVCache.__init__(
            self, list(rows), prefill_left_pad=prefill_left_pad
        )
        self.ratio = int(rows[0].ratio) if rows else 4
        self._init_batch_base(
            pool, layer_idx, template=template, sources=rows
        )

    @classmethod
    def merge(cls, caches: Sequence[Any]) -> BatchQSAKVCache:
        if not caches:
            raise ValueError("Cannot merge empty cache list")
        if (
            len(caches) == 1
            and type(caches[0]) is cls
            and not bool(getattr(caches[0], "dense_lift", False))
            and caches[0].all_rows_compatible()
            and caches[0].pool.supports_paged_view
            and kq_has_paged_qsa_ops(caches[0].pool._kq)
        ):
            return caches[0]
        return PagedQSAKVCache.merge(list(caches))

    def all_rows_compatible(self) -> bool:
        return bool(self.rows) and all(
            isinstance(r, PagedQSAKVCache)
            and r.pool is self.pool
            and r.layer_idx == self.layer_idx
            and int(r.ratio) == self.ratio
            and not bool(r.dense_lift)
            for r in self.rows
        )

    def all_rows_active_paged(self) -> bool:
        return bool(self.rows) and all(
            isinstance(r, PagedQSAKVCache)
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
        *,
        check_blocks: bool = False,
    ) -> bool:
        """Batch-append ``[B, H_kv, L, D]`` K/V and ``[B, L, D_idx]`` ik into
        all text-only paged rows via ONE ``kv_pool_append`` dispatch.

        Returns False if any row carries VLM positions or batch pool ops are
        unavailable (caller falls back to per-row ``_attend`` cleanly).
        """
        B, _, L, _ = keys.shape
        if (
            len(self.rows) != B
            or not kq_has_paged_batch_ops(self.pool._kq)
            or not all(
                isinstance(r, PagedQSAKVCache)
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
            row_c._prepare_row_for_append(
                keys[b : b + 1],
                values[b : b + 1],
                ik[b : b + 1],
                cur_stream,
                check_blocks=check_blocks,
            )
        streams = self.pool.layer_streams(self.layer_idx)
        assert streams is not None and len(streams) == 5
        k_in = keys if keys.dtype == streams[0].dtype else keys.astype(streams[0].dtype)
        n_ed = len(self._extra_deps)
        row_extra_counts: list[tuple[list[mx.array], int]] = []
        all_deps: list[mx.array] = [*self._extra_deps, *self._batch_deps]
        for r in self.rows:
            if isinstance(r, PagedQSAKVCache):
                red = object.__getattribute__(r, "_extra_deps")
                if red:
                    all_deps.extend(red)
                    row_extra_counts.append((red, len(red)))
        if all_deps:
            k_in = mx.depends(k_in, all_deps)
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
        if n_ed:
            del self._extra_deps[:n_ed]
        for red, cnt in row_extra_counts:
            del red[:cnt]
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
        """Finish any newly completed blocks across all rows into stream 3."""
        r = self.ratio
        for row_c in self.rows:
            if not isinstance(row_c, PagedQSAKVCache):
                return False
            row_c.ensure_blocks_finished(row_c.offset // r, finish)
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
            plp = (
                list(cb._prefill_left_pad)
                if cb._prefill_left_pad is not None
                else None
            )
        else:
            src_rows = [cb]
            plp = None
        if len(src_rows) != len(leases):
            raise ValueError(
                f"ingest_dense_qsa_for_batch row count {len(src_rows)} != leases {len(leases)}"
            )
        out_rows: list[PagedQSAKVCache] = []
        for src, lease in zip(src_rows, leases):
            rc = PagedQSAKVCache.create(
                pool, lease, layer_idx, ratio=int(src.ratio), template=src
            )
            if int(src.offset) > 0:
                k, v = src.kv_full()
                ik = src.ik[:, : src.offset, :]
                rc.restore_dense_qsa(k, v, ik, int(src.offset), pos=src.pos)
            out_rows.append(rc)
        return cls(
            pool, layer_idx, out_rows, prefill_left_pad=plp, template=cb
        )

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
        if (
            bool(getattr(self, "dense_lift", False))
            or bool(getattr(other, "dense_lift", False))
            or not self.all_rows_compatible()
            or any(
                not isinstance(r, PagedQSAKVCache)
                or r.pool is not self.pool
                or r.layer_idx != self.layer_idx
                or int(r.ratio) != self.ratio
                or bool(r.dense_lift)
                for r in other_rows
            )
        ):
            raise ValueError(
                "PagedBatchQSAKVCache.extend requires compatible paged "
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
        self.rows.extend(other_rows)
        self._transfer_extend_deps(other)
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
        if self._prefill_left_pad is not None:
            lpad = [self._prefill_left_pad[i] for i in keep]
            self._prefill_left_pad = lpad if any(p > 0 for p in lpad) else None
        if dropped:
            from gmlx.cache.kv_cache import release_prompt_cache

            release_prompt_cache(dropped, exclude=self.rows)

    def extract(self, idx: int) -> QSAKVCache:
        ri = int(idx)
        out = self._finalize_dense_batch(
            self.rows[ri]._detached_dense_copy(eval_now=False)
        )
        self._attach_pending_deps_to_dense(out, row_idx=ri, eval_now=False)
        _eval_dense_qsa_arrays(out)
        return out

    def to_dense_batch(self) -> Any:
        dense_rows = [r._detached_dense_copy(eval_now=False) for r in self.rows]
        if any(getattr(r, "dense_lift", False) for r in self.rows) or bool(
            getattr(self, "dense_lift", False)
        ):
            out = _merge_qsa_rows_to_batch_kv(
                dense_rows, self._prefill_left_pad, eval_now=False
            )
        else:
            out = BatchQSAKVCache(
                dense_rows,
                prefill_left_pad=(
                    list(self._prefill_left_pad)
                    if self._prefill_left_pad is not None
                    else None
                ),
            )
        _attach_deps_to_dense_qsa_batch(
            out, (*self._extra_deps, *self._batch_deps), eval_now=False
        )
        _eval_dense_qsa_arrays(out)
        return self._finalize_dense_batch(out)

    def _batch_cursor_extra(self) -> dict[str, Any]:
        return {
            "prefill_left_pad": (
                list(self._prefill_left_pad)
                if self._prefill_left_pad is not None
                else None
            ),
        }

    def _restore_batch_cursor_extra(self, snap: dict[str, Any]) -> None:
        plp = snap.get("prefill_left_pad")
        self._prefill_left_pad = list(plp) if plp is not None else None
