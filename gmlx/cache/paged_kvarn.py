"""Paged KVarN KV caches backed by a dedicated ``kvarn_pool`` PagePool.

``PagedKVarNKVCache`` and ``PagedBatchKVarNKVCache`` store the growing sealed
128-token record groups (4 streams: ``codes_k, axes_k, codes_v, axes_v``, all
``tokens_per_row = 128`` with 5-D ``axes`` flattened to width ``3 * D``) inside
a dedicated ``kvarn`` ``PagePool`` (``P in {128, 256}``) while keeping the
small fixed per-row fp16 side buffers (``stage_k/v`` for sink + live,
``horizon_k/v``, and ``tail_k/v``) outside slabs.

Single-run rows read zero-copy slab views through ``kq.sdpa_decode_gqa_kvarn``
and ``kq.sdpa_fa_verify_kvarn``; split rows and batches dispatch through
``kq.sdpa_decode_gqa_kvarn_pool`` and ``kq.sdpa_fa_verify_kvarn_pool``.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

import mlx.core as mx

from gmlx.cache.kvarn_cache import (
    GROUP,
    BatchKVarNKVCache,
    KVarNKVCache,
    KVarNView,
    _dequant_head,
    _int_list,
    _quantize_head,
)
from gmlx.cache.page_pool import (
    KVarNPageSpan,
    PagePool,
    PagePoolOutOfMemoryError,
    PageSpan,
    RowLease,
    owned_copy,
)

try:
    import mlx_kquant as kq
except ImportError:  # pragma: no cover
    kq = None

_log = logging.getLogger(__name__)

_SIDE_FIELDS = (
    "stage_k",
    "stage_v",
    "horizon_k",
    "horizon_v",
    "tail_k",
    "tail_v",
)


def _flatten_axes(axes_5d: mx.array) -> mx.array:
    """Flatten 5-D [B, H, G, 3*sl, 128] axes to 4-D [B, H, G, 3*D] for PagePool."""
    b, h, g, a3, gsz = axes_5d.shape
    return axes_5d.reshape(b, h, g, a3 * gsz)


def _unflatten_axes(axes_4d: mx.array, head_dim: int) -> mx.array:
    """Reshape 4-D [B, H, G, 3*D] slab view back to 5-D [B, H, G, 3*sl, 128]."""
    b, h, g, _ = axes_4d.shape
    slices = head_dim // GROUP
    return axes_4d.reshape(b, h, g, 3 * slices, GROUP)


def _reset_kvarn_sibling(sib: Any) -> None:
    sib.n_sealed = 0
    sib.offset = 0
    sib.tail_start = 0
    sib.tail_end = 0
    sib.horizon_valid = False
    for f in _SIDE_FIELDS:
        setattr(sib, f, None)
    sib._invalidate_run_view()


class PagedKVarNKVCache(KVarNKVCache):
    """Single-row paged KVarN KV cache storing sealed records in ``kvarn_pool``
    and fixed fp16 side buffers (stage, horizon, tail) per row."""

    is_plain_kv = False
    is_paged = True
    is_paged_kvarn = True
    is_pooled = True
    _is_single_row_cache = True
    kv_quant_scheme = "kvarn"
    kvarn_layout_version = 1
    layer_idx: int

    def __new__(cls, *args: Any, **kwargs: Any):
        if not args and not kwargs:
            return KVarNKVCache()
        return super().__new__(cls)

    def __init__(
        self,
        pool: PagePool,
        lease: RowLease,
        layer_idx: int,
        *,
        k_bits: int = 6,
        v_bits: int = 6,
        tail_tokens: int = 1024,
        sink_tokens: int = GROUP,
        template: Any = None,
    ) -> None:
        super().__init__(
            k_bits=k_bits,
            v_bits=v_bits,
            tail_tokens=tail_tokens,
            sink_tokens=sink_tokens,
        )
        self._pool: PagePool = pool
        self._lease: RowLease = lease
        self.layer_idx = int(layer_idx)
        self._run_views: tuple[mx.array, ...] | None = None
        self._run_version: int = -1
        self._split_deps: list[mx.array] = []
        self._extra_deps: list[mx.array] = []
        self._dense_fallback: bool = False
        self._dense: KVarNKVCache | None = None
        from gmlx.cache.paged_kv import _copy_template_flags

        _copy_template_flags(self, template)
        lease.register_layer(self)

    @classmethod
    def create(
        cls,
        pool: PagePool,
        lease: RowLease,
        layer_idx: int,
        *,
        k_bits: int = 6,
        v_bits: int = 6,
        tail_tokens: int = 1024,
        sink_tokens: int = GROUP,
        template: Any = None,
    ) -> "PagedKVarNKVCache":
        return cls(
            pool,
            lease,
            layer_idx,
            k_bits=k_bits,
            v_bits=v_bits,
            tail_tokens=tail_tokens,
            sink_tokens=sink_tokens,
            template=template,
        )

    @property
    def pool(self) -> PagePool:
        return self._pool

    @property
    def lease(self) -> RowLease:
        return self._lease

    @property
    def is_active_paged(self) -> bool:
        return not self._dense_fallback

    def _invalidate_run_view(self) -> None:
        self._run_views = None
        self._run_version = -1
        self._split_deps = []

    def note_extra_deps(self, arrs: Sequence[mx.array]) -> None:
        dep_list = [a for a in arrs if isinstance(a, mx.array)]
        if not dep_list:
            return
        if self._dense_fallback:
            d = self._dense
            if d is not None and d._allocated():
                d.stage_k = mx.depends(d.stage_k, dep_list)
                self.stage_k = d.stage_k
            else:
                self._extra_deps.extend(dep_list)
            return
        extra = list(dep_list)
        if self._lease.admitted and self._lease.pages:
            self._pool.append_lease_extra_deps(
                self.layer_idx, self._lease, dep_list
            )
            if self._lease.single_run:
                if self._run_views is not None:
                    extra = [
                        a for a in self._run_views if isinstance(a, mx.array)
                    ] + extra
                self._run_views = None
                self._run_version = -1
        if self.stage_k is not None:
            self.stage_k = mx.depends(self.stage_k, extra)
        else:
            self._extra_deps.extend(extra)

    def _allocated(self) -> bool:
        if self._dense_fallback:
            return self._dense._allocated()
        return self.stage_k is not None

    @property
    def head_dim(self) -> int:
        if self._dense_fallback:
            return self._dense.head_dim
        return int(self.stage_k.shape[-1])

    def _alloc_side_buffers(self, h: int, d: int) -> None:
        stage_rows = self.sink_cap + GROUP
        self.stage_k = mx.zeros((1, h, stage_rows, d), mx.float16)
        self.stage_v = mx.zeros((1, h, stage_rows, d), mx.float16)
        self.horizon_k = mx.zeros((1, h, GROUP, d), mx.float16)
        self.horizon_v = mx.zeros((1, h, GROUP, d), mx.float16)
        t_rows = (self.tail_cap + self.tail_slack) if self.tail_cap else 1
        self.tail_k = mx.zeros((1, h, t_rows, d), mx.float16)
        self.tail_v = mx.zeros((1, h, t_rows, d), mx.float16)

    def _ensure_horizon(self) -> None:
        if self.horizon_k is not None and self.horizon_k.shape[2] != GROUP:
            h, d = int(self.stage_k.shape[1]), int(self.stage_k.shape[3])
            self.horizon_k = mx.zeros((1, h, GROUP, d), mx.float16)
            self.horizon_v = mx.zeros((1, h, GROUP, d), mx.float16)

    def _bind_records_if_needed(self, h: int, d: int) -> bool:
        pool = self._pool
        slices = d // GROUP
        k_words = slices * 512 * self.k_bits
        v_words = slices * 512 * self.v_bits
        ax_w = 3 * d
        existing = pool.layer_streams(self.layer_idx)
        if existing is not None:
            if (
                len(existing) != 4
                or int(existing[0].heads) != h
                or int(existing[1].heads) != h
                or int(existing[2].heads) != h
                or int(existing[3].heads) != h
                or int(existing[0].width) != k_words
                or int(existing[1].width) != ax_w
                or int(existing[2].width) != v_words
                or int(existing[3].width) != ax_w
                or int(existing[0].tokens_per_row) != GROUP
                or int(existing[1].tokens_per_row) != GROUP
                or int(existing[2].tokens_per_row) != GROUP
                or int(existing[3].tokens_per_row) != GROUP
                or existing[0].dtype != mx.uint32
                or existing[1].dtype != mx.float16
                or existing[2].dtype != mx.uint32
                or existing[3].dtype != mx.float16
            ):
                self._fall_back_dense()
                return False
            return True
        kq_m = pool._kq
        streams = [
            kq_m.KVStream(h, k_words, GROUP, mx.uint32),
            kq_m.KVStream(h, ax_w, GROUP, mx.float16),
            kq_m.KVStream(h, v_words, GROUP, mx.uint32),
            kq_m.KVStream(h, ax_w, GROUP, mx.float16),
        ]
        try:
            pool.bind_layer(self.layer_idx, streams)
        except ValueError:
            self._fall_back_dense()
            return False
        except (RuntimeError, MemoryError):
            if self._lease.no_grow > 0:
                raise
            self._switch_lease_to_dense()
            return False
        return True

    def _ensure_run_views(self) -> tuple[mx.array, ...]:
        lease = self._lease
        if self._run_views is None or self._run_version != lease.layout_version:
            rv = self._pool.run_views_for_layer(lease, self.layer_idx)
            if len(rv) != 4:
                raise RuntimeError(
                    f"PagedKVarNKVCache expected 4 stream views, got {len(rv)}"
                )
            self._run_views = rv
            self._run_version = lease.layout_version
        return self._run_views

    def single_run_record_views(
        self,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array] | None:
        """Zero-copy (codes_k, axes_k_5d, codes_v, axes_v_5d) slab views when
        this row's sealed records occupy one contiguous run in ``kvarn_pool``."""
        if (
            self._dense_fallback
            or self.n_sealed <= 0
            or not self._lease.admitted
            or not self._lease.single_run
        ):
            return None
        views = self._ensure_run_views()
        d = self.head_dim
        return (
            views[0],
            _unflatten_axes(views[1], d),
            views[2],
            _unflatten_axes(views[3], d),
        )

    def _read_record_groups(
        self, g0: int, g1: int
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Read sealed record groups [g0, g1) as (ck, ak_5d, cv, av_5d)."""
        count_g = int(g1) - int(g0)
        d = self.head_dim
        if count_g <= 0:
            h = int(self.stage_k.shape[1])
            slices = d // GROUP
            return (
                mx.zeros((1, h, 0, slices * 512 * self.k_bits), dtype=mx.uint32),
                mx.zeros((1, h, 0, 3 * slices, GROUP), dtype=mx.float16),
                mx.zeros((1, h, 0, slices * 512 * self.v_bits), dtype=mx.uint32),
                mx.zeros((1, h, 0, 3 * slices, GROUP), dtype=mx.float16),
            )
        if self._dense_fallback:
            return (
                self._dense.codes_k[:, :, g0:g1],
                self._dense.axes_k[:, :, g0:g1],
                self._dense.codes_v[:, :, g0:g1],
                self._dense.axes_v[:, :, g0:g1],
            )
        lease = self._lease
        if not lease.admitted:
            if lease.pending_span is not None and g1 * GROUP <= lease.pending_len:
                parts = self._pool.gather_pages_layer(
                    self.layer_idx,
                    lease.pending_span.pages,
                    g0 * GROUP,
                    count_g * GROUP,
                )
                return (
                    parts[0],
                    _unflatten_axes(parts[1], d),
                    parts[2],
                    _unflatten_axes(parts[3], d),
                )
            raise RuntimeError("PagedKVarNKVCache has sealed groups without admitted pages")
        if lease.single_run:
            views = self._ensure_run_views()
            return (
                views[0][:, :, g0:g1],
                _unflatten_axes(views[1][:, :, g0:g1], d),
                views[2][:, :, g0:g1],
                _unflatten_axes(views[3][:, :, g0:g1], d),
            )
        parts = self._pool.gather_lease_layer(
            lease, self.layer_idx, g0 * GROUP, count_g * GROUP
        )
        return (
            parts[0],
            _unflatten_axes(parts[1], d),
            parts[2],
            _unflatten_axes(parts[3], d),
        )

    def _fall_back_dense(self) -> KVarNKVCache:
        if not self._dense_fallback:
            dense = self._detached_dense_copy()
            self._dense = dense
            self._dense_fallback = True
            self._invalidate_run_view()
            if self._pool.layer_streams(self.layer_idx) is None:
                self._pool.refuse_layer(self.layer_idx)
            lease = self._lease
            lease.invalidate_sibling_offset_cache()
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
        pending_blocks: Sequence[Any] | None,
        pending_len: int,
    ) -> KVarNKVCache:
        del pending_blocks
        return self._detached_dense_copy(
            override_span=pending_span, override_len=pending_len
        )

    def _switch_lease_to_dense(self) -> KVarNKVCache:
        lease = self._lease
        owners = lease.live_batch_owners()
        if owners:
            for owner in owners:
                if not getattr(owner, "_dense_fallback", False) and hasattr(
                    owner, "_switch_batch_to_dense"
                ):
                    owner._switch_batch_to_dense()
                    break
            if self._dense_fallback and self._dense is not None:
                return self._dense
        pending_span = lease.pending_span
        pending_len = int(lease.pending_len)
        siblings = [ref() for ref in list(lease._layers)]
        for sib in siblings:
            if sib is None or sib._dense_fallback:
                continue
            dense = sib._detached_dense_copy(
                override_span=pending_span if not lease.admitted else None,
                override_len=pending_len if not lease.admitted else 0,
            )
            sib._dense = dense
            sib._dense_fallback = True
            sib._invalidate_run_view()
            if hasattr(sib, "_sync_from_dense"):
                sib._sync_from_dense()
        lease.release()
        return self._dense

    def _ensure_records_admitted(self, cur_stream: Any) -> bool:
        """Admit a pending KVarN records span on first touch even when this
        step does not cross a 128-token seal boundary."""
        if self._dense_fallback or self.n_sealed <= 0:
            return not self._dense_fallback
        lease = self._lease
        if lease.admitted:
            return True
        if not self._bind_records_if_needed(
            int(self.stage_k.shape[1]), self.head_dim
        ):
            return False
        need_tok = self.n_sealed * GROUP
        try:
            self._pool.admit_lease(lease, need_tok, stream=cur_stream)
        except (PagePoolOutOfMemoryError, ValueError):
            if lease.no_grow > 0:
                raise RuntimeError(
                    "paged_no_grow violation: cannot admit KVarN records inside "
                    "droppable graph build"
                ) from None
            _log.warning(
                "[paged-kv] kvarn PagePool exhausted on pending adopt; falling back dense"
            )
            self._switch_lease_to_dense()
            return False
        return True

    def _sync_from_dense(self) -> None:
        d = self._dense
        if d is None:
            return
        self.k_bits = int(d.k_bits)
        self.v_bits = int(d.v_bits)
        self.sink_cap = int(d.sink_cap)
        self.tail_cap = int(d.tail_cap)
        self.offset = int(d.offset)
        self.n_sealed = int(d.n_sealed)
        self.tail_start = int(d.tail_start)
        self.tail_end = int(d.tail_end)
        self.horizon_valid = bool(d.horizon_valid)
        self.stage_k = d.stage_k
        self.stage_v = d.stage_v
        self.horizon_k = d.horizon_k
        self.horizon_v = d.horizon_v
        self.tail_k = d.tail_k
        self.tail_v = d.tail_v

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        if self._extra_deps and int(keys.shape[2]) > 0:
            keys = mx.depends(keys, list(self._extra_deps))
            self._extra_deps.clear()
        if self._dense_fallback:
            views = self._dense.update_and_fetch(keys, values)
            self._sync_from_dense()
            return views
        self._check_kv(keys, values)
        if int(keys.shape[0]) != 1:
            raise ValueError(
                f"[kvarn] PagedKVarNKVCache is single-stream (B=1), got B={keys.shape[0]}."
            )
        h = int(keys.shape[1])
        d = int(keys.shape[-1])
        if not self._allocated():
            self._alloc_side_buffers(h, d)
            if self._split_deps:
                self.stage_k = mx.depends(self.stage_k, self._split_deps)
                self._split_deps.clear()
        elif int(self.stage_k.shape[1]) != h:
            raise RuntimeError("[kvarn] cache head count changed mid-stream.")

        cur_stream = mx.default_stream(mx.default_device())
        if not self._ensure_records_admitted(cur_stream):
            views = self._dense.update_and_fetch(keys, values)
            self._sync_from_dense()
            return views

        views = self._ingest(keys, values)
        t = int(keys.shape[2])
        if self._dense_fallback:
            d_c = self._dense
            d_c.stage_k = self.stage_k
            d_c.stage_v = self.stage_v
            d_c.tail_k = self.tail_k
            d_c.tail_v = self.tail_v
            d_c.tail_start = self.tail_start
            d_c.tail_end = self.tail_end
            d_c.offset = int(self.offset) + t
            self._sync_from_dense()
            return KVarNView(d_c, "k"), KVarNView(d_c, "v")
        self.offset += t
        return views

    def _seal(self, rk_block: mx.array, rv_block: mx.array) -> None:
        """Quantize complete 128-token rotated groups and write into kvarn_pool."""
        if self._dense_fallback:
            self._dense._seal(rk_block, rv_block)
            self.n_sealed = int(self._dense.n_sealed)
            self.horizon_k = self._dense.horizon_k
            self.horizon_v = self._dense.horizon_v
            self.horizon_valid = bool(self._dense.horizon_valid)
            return
        m = int(rk_block.shape[2]) // GROUP
        if m <= 0:
            return
        h = int(rk_block.shape[1])
        d = int(rk_block.shape[3])
        if not self._bind_records_if_needed(h, d):
            self._dense._seal(rk_block, rv_block)
            self.n_sealed = int(self._dense.n_sealed)
            self.horizon_k = self._dense.horizon_k
            self.horizon_v = self._dense.horizon_v
            self.horizon_valid = bool(self._dense.horizon_valid)
            return

        ck, ak = _quantize_head(rk_block, self.k_bits, "k")
        cv, av = _quantize_head(rv_block, self.v_bits, "v")
        ak_flat = _flatten_axes(ak)
        av_flat = _flatten_axes(av)

        pool = self._pool
        lease = self._lease
        g = int(self.n_sealed)
        prev_tok = g * GROUP
        new_tok = (g + m) * GROUP
        cur_stream = mx.default_stream(mx.default_device())

        try:
            if not lease.admitted:
                pool.admit_lease(lease, new_tok, stream=cur_stream)
            is_rollback = bool(lease.trimmed and prev_tok < lease.max_written)
            is_shared_cow = pool.would_overwrite_shared(lease, prev_tok, new_tok)
            if is_rollback or is_shared_cow:
                pool.ensure_capacity(
                    lease,
                    new_tok,
                    stream=cur_stream,
                    for_rollback=is_rollback,
                    force_move=True,
                )
            if new_tok > lease.capacity_rows:
                pool.ensure_capacity(lease, new_tok, stream=cur_stream)
        except (PagePoolOutOfMemoryError, ValueError):
            if lease.no_grow > 0:
                raise RuntimeError(
                    "paged_no_grow violation: cannot grow kvarn_pool inside "
                    "droppable graph build"
                ) from None
            _log.warning(
                "[paged-kv] kvarn PagePool exhausted on seal; falling back to dense KVarNKVCache"
            )
            dense = self._switch_lease_to_dense()
            dense._ensure_gcap(g + m)
            dense.codes_k[:, :, g : g + m] = ck
            dense.axes_k[:, :, g : g + m] = ak
            dense.codes_v[:, :, g : g + m] = cv
            dense.axes_v[:, :, g : g + m] = av
            dense.n_sealed = g + m
            dense.horizon_k = mx.contiguous(rk_block[:, :, -GROUP:])
            dense.horizon_v = mx.contiguous(rv_block[:, :, -GROUP:])
            dense.horizon_valid = True
            self.stage_k = dense.stage_k
            self.stage_v = dense.stage_v
            self.tail_k = dense.tail_k
            self.tail_v = dense.tail_v
            self.horizon_k = dense.horizon_k
            self.horizon_v = dense.horizon_v
            self.n_sealed = g + m
            self.horizon_valid = True
            return

        xs = [ck, ak_flat, cv, av_flat]
        if lease.single_run:
            views = self._ensure_run_views()
            if self._split_deps:
                if self.stage_k is not None:
                    self.stage_k = mx.depends(self.stage_k, self._split_deps)
                self._split_deps.clear()
            kq_m = pool._kq
            new_views = tuple(
                kq_m.kv_append_strided(views[i], xs[i], g) for i in range(4)
            )
            self._run_views = new_views
            pool.note_slab_write(
                self.layer_idx,
                lease.extent_id,
                new_views,
                lease_id=lease._holder_key,
            )
        else:
            res = pool.scatter_lease_layer(
                lease, self.layer_idx, xs, prev_tok, stream=cur_stream
            )
            self._split_deps = list(res)

        self.n_sealed = g + m
        pool.note_layer_appended(
            lease,
            new_tok,
            prev_offset=prev_tok,
            stream=cur_stream,
            layer_idx=self.layer_idx,
        )
        self.horizon_k = mx.contiguous(rk_block[:, :, -GROUP:])
        self.horizon_v = mx.contiguous(rv_block[:, :, -GROUP:])
        self.horizon_valid = True

    def materialize(self, dtype: mx.Dtype = mx.float16):
        if self._dense_fallback:
            return self._dense.materialize(dtype=dtype)
        d = self.head_dim
        outs = []
        ck = ak = cv = av = None
        if self.n_sealed:
            ck, ak, cv, av = self._read_record_groups(0, self.n_sealed)
        for side, codes, axes, bits in (
            ("k", ck, ak, self.k_bits),
            ("v", cv, av, self.v_bits),
        ):
            stage = getattr(self, f"stage_{side}")
            parts = [stage[:, :, : self.sink_used].astype(dtype)]
            if self.n_sealed:
                parts.append(
                    _dequant_head(codes, axes, bits, side, d, dtype)
                )
            if self.live_len:
                s0 = self.sink_cap
                parts.append(stage[:, :, s0 : s0 + self.live_len].astype(dtype))
            outs.append(mx.concatenate(parts, axis=2) if len(parts) > 1 else parts[0])
        return outs[0], outs[1]

    def trim(self, n: int) -> int:
        if self._dense_fallback:
            got = self._dense.trim(n)
            self._sync_from_dense()
            return got
        n = min(int(n), self.offset)
        if n <= 0:
            return 0
        plan = self._trim_plan(n)
        if plan is None:
            return 0
        new_off = self.offset - n
        old_sealed = int(self.n_sealed)
        kind = plan[0]
        if kind == "sink":
            self.n_sealed = 0
            self.horizon_valid = False
            self.evicted = 0
        elif kind == "horizon":
            live = plan[1]
            s0 = self.sink_cap
            if live:
                self.stage_k[:, :, s0 : s0 + live] = self.horizon_k[:, :, :live]
                self.stage_v[:, :, s0 : s0 + live] = self.horizon_v[:, :, :live]
            self.n_sealed -= 1
            self.horizon_valid = False
        elif kind == "tail":
            g, live, cover0 = plan[1:]
            if live:
                a = self.sink_cap + self.evicted + g * GROUP - cover0
                tk = self.tail_k[:, :, self.tail_start + a : self.tail_start + a + live]
                tv = self.tail_v[:, :, self.tail_start + a : self.tail_start + a + live]
                s0 = self.sink_cap
                self.stage_k[:, :, s0 : s0 + live] = kq.kvarn_rotate(tk)
                self.stage_v[:, :, s0 : s0 + live] = kq.kvarn_rotate(tv)
            self.n_sealed = g
            self.horizon_valid = False
        elif kind == "records":
            g, live = plan[1:]
            if live:
                d = self.head_dim
                s0 = self.sink_cap
                ck, ak, cv, av = self._read_record_groups(g, g + 1)
                for side, codes, axes, bits, stage in (
                    ("k", ck, ak, self.k_bits, self.stage_k),
                    ("v", cv, av, self.v_bits, self.stage_v),
                ):
                    rows = _dequant_head(codes, axes, bits, side, d, stage.dtype)
                    stage[:, :, s0 : s0 + live] = rows[:, :, :live]
            self.n_sealed = g
            self.horizon_valid = False
        self.tail_end = max(self.tail_start, self.tail_end - n)
        self.offset = new_off
        if self.n_sealed < old_sealed:
            self._pool.note_layer_trimmed(
                self._lease, self.n_sealed * GROUP, caller_key=(id(self), -1)
            )
        if self.offset == 0 and self.n_sealed == 0:
            lease = self._lease
            other_pop = any(
                (sib := ref()) is not None
                and sib is not self
                and not getattr(sib, "_dense_fallback", False)
                and (
                    int(getattr(sib, "offset", 0)) > 0
                    or int(getattr(sib, "n_sealed", 0)) > 0
                )
                for ref in list(lease._layers)
            ) or lease.has_other_populated_batch_owner(self)
            if other_pop:
                if lease.admitted:
                    lease._touched_layers.add(self.layer_idx)
                else:
                    lease._pending_attached_layers.add(self.layer_idx)
            elif (
                not lease.admitted
                and lease.pending_span is None
                and lease.pending_blocks is None
            ):
                lease._pending_attached_layers.clear()
                lease._touched_layers.clear()
        return n

    def commit(self, *, stream: Any = None) -> None:
        if self._dense_fallback:
            return
        self._pool.commit_lease(self._lease, stream=stream)

    def release(self) -> None:
        self._extra_deps.clear()
        self._split_deps.clear()
        if not self._dense_fallback:
            self._lease.release()
            self._invalidate_run_view()

    # ---- Eval, accounting, and cursor snapshots -----------------------------

    def pool_eval_arrays(self) -> list[mx.array]:
        extra = [a for a in self._extra_deps if isinstance(a, mx.array)]
        if self._dense_fallback:
            d = self._dense
            if not d._allocated():
                return extra
            return extra + [
                getattr(d, f)
                for f in d._STATE_FIELDS
                if isinstance(getattr(d, f, None), mx.array)
            ]
        out: list[mx.array] = list(extra)
        for f in _SIDE_FIELDS:
            a = getattr(self, f, None)
            if isinstance(a, mx.array):
                out.append(a)
        if self._run_views is not None:
            out.extend(a for a in self._run_views if isinstance(a, mx.array))
        out.extend(a for a in self._split_deps if isinstance(a, mx.array))
        return out

    def lazy_arrays(self) -> list[mx.array]:
        return self.pool_eval_arrays()

    @property
    def side_nbytes(self) -> int:
        if self._dense_fallback:
            return self._dense.nbytes
        if not self._allocated():
            return 0
        total = 0
        for f in _SIDE_FIELDS:
            a = getattr(self, f, None)
            if isinstance(a, mx.array):
                total += int(a.nbytes)
        return total

    @property
    def nbytes(self) -> int:
        if self._dense_fallback:
            return self._dense.nbytes
        if not self._allocated():
            return 0
        rec_b = int(
            round(
                self.n_sealed
                * GROUP
                * self._pool.layer_bytes_per_token(self.layer_idx)
            )
        )
        return self.side_nbytes + rec_b

    def admit_bytes(self) -> tuple[float, int, float]:
        if self._dense_fallback:
            return self._dense.admit_bytes()
        if not self._allocated():
            return 0.0, 0, 0.0
        bpt = self._pool.layer_bytes_per_token(self.layer_idx)
        return bpt, int(self.offset), float(self.side_nbytes)

    def snapshot_cursor(self) -> dict[str, Any]:
        if self._dense_fallback:
            d = self._dense
            return {
                "dense": True,
                "state": tuple(mx.contiguous(a) for a in d.state)
                if d._allocated()
                else None,
                "meta_state": d.meta_state,
                "extra_deps": list(self._extra_deps),
            }
        lease = self._lease
        pool = self._pool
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
        side_copies = {
            f: mx.contiguous(getattr(self, f))
            if isinstance(getattr(self, f, None), mx.array)
            else None
            for f in _SIDE_FIELDS
        }
        return {
            "dense": False,
            "offset": int(self.offset),
            "n_sealed": int(self.n_sealed),
            "tail_start": int(self.tail_start),
            "tail_end": int(self.tail_end),
            "horizon_valid": bool(self.horizon_valid),
            "side_copies": side_copies,
            "run_views": self._run_views,
            "run_version": int(self._run_version),
            "split_deps": list(self._split_deps),
            "extra_deps": list(self._extra_deps),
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
            if snap["state"] is not None:
                d.state = snap["state"]
            d.meta_state = snap["meta_state"]
            self._sync_from_dense()
            self._extra_deps = list(snap.get("extra_deps") or ())
            return
        lease = self._lease
        pool = self._pool
        self.offset = int(snap["offset"])
        self.n_sealed = int(snap["n_sealed"])
        self.tail_start = int(snap["tail_start"])
        self.tail_end = int(snap["tail_end"])
        self.horizon_valid = bool(snap["horizon_valid"])
        for f, a in snap["side_copies"].items():
            setattr(self, f, a)
        self._run_views = snap["run_views"]
        self._run_version = int(snap["run_version"])
        self._split_deps = list(snap["split_deps"])
        self._extra_deps = list(snap.get("extra_deps") or ())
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
        lease.invalidate_sibling_offset_cache()
        if lease.admitted:
            p = pool.page_size
            for i, pid in enumerate(lease.pages):
                ext, slot = pool._ext_slot(pid)
                if ext.owner_of(slot) is lease:
                    rows_here = max(0, min(p, lease.offset - i * p))
                    ext.fill_mark[slot] = max(ext.shared_bound[slot], rows_here)

    # ---- Span capture / restore & detached dense serialization --------------

    def _side_content(self, f: str) -> mx.array:
        a = getattr(self, f)
        if f.startswith("tail"):
            return a[:, :, : max(1, self.tail_end)]
        if f.startswith("horizon") and not self.horizon_valid:
            return a[:, :, :1]
        return a

    def capture_kvarn_span(
        self,
        *,
        shared_records_span: PageSpan | None = None,
        retire: bool = False,
        salted_page_hashes: Sequence[int] | None = None,
        layer_indices: Sequence[int] | None = None,
        holder_refs: int = 1,
    ) -> KVarNPageSpan | None:
        """Capture a CoW-shared ``KVarNPageSpan`` for exact/ckpt/L0 tiers."""
        if self._dense_fallback or not self._allocated() or self.offset <= 0:
            return None
        cur_stream = mx.default_stream(mx.default_device())
        rec_span: PageSpan | None = None
        was_retired = bool(self._lease.retired)
        if self.n_sealed > 0:
            if shared_records_span is not None:
                shared_records_span.add_holder_ref()
                rec_span = shared_records_span
            else:
                if not self._ensure_records_admitted(cur_stream):
                    return None
                rec_span = self._pool.capture_span(
                    self._lease,
                    self.n_sealed * GROUP,
                    retire=retire,
                    salted_page_hashes=salted_page_hashes,
                    layer_indices=layer_indices,
                    holder_refs=holder_refs,
                )
                if rec_span is None:
                    return None
        from gmlx.eval_guard import guard

        try:
            sides = {f: owned_copy(self._side_content(f)) for f in _SIDE_FIELDS}
            guard.async_eval(
                *sides.values(), site="paged-kvarn-capture", owner="scratch"
            )
        except BaseException:
            if rec_span is not None:
                if shared_records_span is None:
                    for _ in range(max(1, int(holder_refs))):
                        rec_span.release()
                    if retire and not was_retired:
                        self._pool.unretire_lease(self._lease)
                else:
                    rec_span.release()
            raise
        return KVarNPageSpan(
            rec_span,
            self.layer_idx,
            stage_k=sides["stage_k"],
            stage_v=sides["stage_v"],
            horizon_k=sides["horizon_k"],
            horizon_v=sides["horizon_v"],
            tail_k=sides["tail_k"],
            tail_v=sides["tail_v"],
            meta_state=self.meta_state,
            pool=self._pool,
            kv_quant_unsupported=bool(
                getattr(self, "kv_quant_unsupported", False)
            ),
            kv_policy_exempt=bool(getattr(self, "kv_policy_exempt", False)),
        )

    def restore_kvarn_span(self, kspan: KVarNPageSpan) -> None:
        """Restore a ``KVarNPageSpan`` into this layer (zero-copy pending
        records span when on the same ``kvarn_pool``)."""
        if not isinstance(kspan, KVarNPageSpan):
            raise TypeError(
                f"PagedKVarNKVCache.restore_kvarn_span expects KVarNPageSpan, "
                f"got {type(kspan).__name__}"
            )
        if kspan._released:
            raise RuntimeError("cannot restore a released KVarNPageSpan")
        if getattr(kspan, "kv_quant_unsupported", False):
            self.kv_quant_unsupported = True
            if self._dense is not None:
                self._dense.kv_quant_unsupported = True
        if getattr(kspan, "kv_policy_exempt", False):
            self.kv_policy_exempt = True
            if self._dense is not None:
                self._dense.kv_policy_exempt = True
        if self._dense_fallback:
            dense = kspan.to_dense_kvarn()
            self._dense = dense
            self._sync_from_dense()
            return
        if kspan.span is not None and (
            kspan.span.pool is not self._pool or kspan.layer_idx != self.layer_idx
        ):
            self.restore_dense_kvarn(kspan.to_dense_kvarn())
            return
        meta = kspan.meta_state
        (
            version,
            allocated,
            offset,
            n_sealed,
            k_bits,
            v_bits,
            sink_cap,
            tail_cap,
            tail_start,
            tail_end,
            horizon_valid,
        ) = map(int, meta)
        if version != self.kvarn_layout_version:
            raise ValueError(
                f"[kvarn] layout version {version} != {self.kvarn_layout_version}"
            )
        if (k_bits, v_bits, sink_cap, tail_cap) != (
            self.k_bits,
            self.v_bits,
            self.sink_cap,
            self.tail_cap,
        ):
            raise ValueError("[kvarn] span geometry mismatch on restore")
        if allocated and kspan.stage_k is None:
            raise RuntimeError("cannot restore KVarNPageSpan with missing side buffers")
        lease = self._lease
        sp = kspan.span if n_sealed > 0 else None
        if n_sealed > 0 and sp is None:
            raise ValueError(
                "cannot restore KVarNPageSpan with n_sealed > 0 and missing records span"
            )
        other_sib_pop = any(
            (sib := ref()) is not None
            and sib is not self
            and not getattr(sib, "_dense_fallback", False)
            and (
                int(getattr(sib, "offset", 0)) > 0
                or int(getattr(sib, "n_sealed", 0)) > 0
            )
            for ref in list(lease._layers)
        ) or lease.has_other_populated_batch_owner(self)
        if (
            self.offset == 0
            and self.n_sealed == 0
            and self.layer_idx not in lease._pending_attached_layers
            and self.layer_idx not in lease._touched_layers
            and (sp is None or lease.pending_span is not sp)
            and other_sib_pop
        ):
            # Reverse-order mixed L0 restore: an earlier sibling already
            # populated this lease. Scatter into this layer instead of
            # resetting the shared lease.
            self.restore_dense_kvarn(kspan.to_dense_kvarn())
            return
        pinned_now = False
        if sp is not None and lease.pending_span is not sp:
            if not sp.pin():
                raise RuntimeError("cannot restore a released PageSpan")
            pinned_now = True
        need_reset = (
            self.n_sealed > 0
            or self.offset > 0
            or self.layer_idx in lease._pending_attached_layers
            or self.layer_idx in lease._touched_layers
            or lease.admitted
            or lease.pending_blocks is not None
            or (lease.pending_span is not None and lease.pending_span is not sp)
        )
        try:
            reset_sibs_now = False
            if need_reset and (sp is None or lease.pending_span is not sp):
                for ref in list(lease._layers):
                    sib = ref()
                    if (
                        sib is not None
                        and not getattr(sib, "_dense_fallback", False)
                        and hasattr(sib, "n_sealed")
                    ):
                        _reset_kvarn_sibling(sib)
                self._pool._release_lease_now(lease)
                reset_sibs_now = True
            elif (
                sp is not None
                and lease.pending_span is sp
                and (
                    self.offset > 0
                    or self.n_sealed > 0
                    or self.layer_idx in lease._pending_attached_layers
                    or self.layer_idx in lease._touched_layers
                )
            ):
                for ref in list(lease._layers):
                    sib = ref()
                    if (
                        sib is not None
                        and sib is not self
                        and not getattr(sib, "_dense_fallback", False)
                        and hasattr(sib, "n_sealed")
                    ):
                        _reset_kvarn_sibling(sib)
                lease.invalidate_sibling_offset_cache()
                reset_sibs_now = True
            if allocated and kspan.stage_k is not None:
                from gmlx.eval_guard import guard

                sk = owned_copy(kspan.stage_k)
                sv = owned_copy(kspan.stage_v)
                hk = owned_copy(kspan.horizon_k)
                hv = owned_copy(kspan.horizon_v)
                tk = owned_copy(kspan.tail_k)
                tv = owned_copy(kspan.tail_v)
                guard.async_eval(
                    sk,
                    sv,
                    hk,
                    hv,
                    tk,
                    tv,
                    site="paged-kvarn-restore",
                    owner="scratch",
                )
                self.stage_k, self.stage_v = sk, sv
                self.horizon_k, self.horizon_v = hk, hv
                self.tail_k, self.tail_v = tk, tv
                if self._extra_deps:
                    self.stage_k = mx.depends(
                        self.stage_k, list(self._extra_deps)
                    )
                    self._extra_deps.clear()
            else:
                for f in _SIDE_FIELDS:
                    setattr(self, f, None)
            self.offset = offset
            self.n_sealed = n_sealed
            self.tail_start = tail_start
            self.tail_end = tail_end
            self.horizon_valid = bool(horizon_valid)
            if sp is not None:
                if pinned_now:
                    lease.pending_span = sp
                    pinned_now = False
                    lease._pending_attached_layers = {self.layer_idx}
                    lease.pending_len = int(n_sealed * GROUP)
                elif reset_sibs_now:
                    lease._pending_attached_layers = {self.layer_idx}
                    lease.pending_len = int(n_sealed * GROUP)
                else:
                    lease._pending_attached_layers.add(self.layer_idx)
                    lease.pending_len = max(
                        int(lease.pending_len), int(n_sealed * GROUP)
                    )
                lease.invalidate_sibling_offset_cache()
                lease._sync_leak_box()
            elif offset > 0:
                lease._pending_attached_layers = {self.layer_idx}
                lease.invalidate_sibling_offset_cache()
        except BaseException:
            if pinned_now and sp is not None:
                sp.unpin()
            raise

    def restore_dense_kvarn(self, dense: KVarNKVCache) -> None:
        """Ingest a standalone dense KVarNKVCache (e.g. from disk restore)
        into this paged layer, scattering its sealed records into ``kvarn_pool``.

        Multi-layer restores must iterate in ascending layer order (0..L-1) so
        a reset triggered by a trimmed-to-0 layer runs before higher layers are
        populated rather than wiping them afterward.
        """
        if (
            int(dense.k_bits),
            int(dense.v_bits),
            int(dense.sink_cap),
            int(dense.tail_cap),
        ) != (self.k_bits, self.v_bits, self.sink_cap, self.tail_cap):
            raise ValueError("[kvarn] dense restore geometry mismatch")

        def _clone_dense(src: KVarNKVCache) -> KVarNKVCache:
            if not src._allocated():
                return KVarNKVCache(
                    k_bits=self.k_bits,
                    v_bits=self.v_bits,
                    tail_tokens=self.tail_cap,
                    sink_tokens=self.sink_cap,
                )
            st = tuple(owned_copy(a) for a in src.state)
            mx.async_eval(*st)
            return KVarNKVCache.from_state(st, src.meta_state)

        if self._dense_fallback:
            self._dense = _clone_dense(dense)
            self._sync_from_dense()
            if self._extra_deps and self.stage_k is not None:
                self.stage_k = mx.depends(
                    self.stage_k, list(self._extra_deps)
                )
                self._dense.stage_k = self.stage_k
                self._extra_deps.clear()
            return
        pool = self._pool
        lease = self._lease
        other_sib_populated = any(
            (sib := ref()) is not None
            and sib is not self
            and not getattr(sib, "_dense_fallback", False)
            and (
                int(getattr(sib, "offset", 0)) > 0
                or int(getattr(sib, "n_sealed", 0)) > 0
            )
            for ref in list(lease._layers)
        ) or lease.has_other_populated_batch_owner(self)
        has_later_sib_pop = any(
            (sib := ref()) is not None
            and sib is not self
            and not getattr(sib, "_dense_fallback", False)
            and int(getattr(sib, "layer_idx", -1)) > self.layer_idx
            and (
                int(getattr(sib, "offset", 0)) > 0
                or int(getattr(sib, "n_sealed", 0)) > 0
            )
            for ref in list(lease._layers)
        ) or lease.has_other_populated_batch_owner(
            self, min_layer_idx=self.layer_idx
        )
        need_reset = (
            self.n_sealed > 0
            or self.offset > 0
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
                if (
                    sib is not None
                    and not getattr(sib, "_dense_fallback", False)
                    and hasattr(sib, "n_sealed")
                ):
                    _reset_kvarn_sibling(sib)
            pool._release_lease_now(lease)
            other_sib_populated = False
        if not dense._allocated():
            self.offset = 0
            self.n_sealed = 0
            self.tail_start = 0
            self.tail_end = 0
            self.horizon_valid = False
            for f in _SIDE_FIELDS:
                setattr(self, f, None)
            return
        g = int(dense.n_sealed)
        rec_tok = g * GROUP
        cur_stream = mx.default_stream(mx.default_device())
        if g > 0:
            h = int(dense.stage_k.shape[1])
            d = int(dense.stage_k.shape[3])
            try:
                if not self._bind_records_if_needed(h, d):
                    if not self._dense_fallback:
                        self._switch_lease_to_dense()
                    self._dense = _clone_dense(dense)
                    self._sync_from_dense()
                    return
                if not lease.admitted:
                    pool.admit_lease(
                        lease,
                        max(rec_tok, int(lease.pending_len)),
                        stream=cur_stream,
                    )
                need_rows = max(
                    rec_tok, int(lease.offset), lease.max_live_sibling_offset()
                )
                is_rollback = bool(lease.trimmed and 0 < lease.max_written)
                if is_rollback or pool.would_overwrite_shared(lease, 0, rec_tok):
                    pool.ensure_capacity(
                        lease,
                        need_rows,
                        stream=cur_stream,
                        for_rollback=is_rollback,
                        force_move=True,
                    )
                elif need_rows > lease.capacity_rows:
                    pool.ensure_capacity(lease, need_rows, stream=cur_stream)
            except (PagePoolOutOfMemoryError, ValueError, RuntimeError, MemoryError):
                if lease.no_grow > 0:
                    raise
                if not self._dense_fallback:
                    self._switch_lease_to_dense()
                self._dense = _clone_dense(dense)
                self._sync_from_dense()
                return
        self.offset = int(dense.offset)
        self.n_sealed = g
        self.tail_start = int(dense.tail_start)
        self.tail_end = int(dense.tail_end)
        self.horizon_valid = bool(dense.horizon_valid)
        self.stage_k = owned_copy(dense.stage_k)
        self.stage_v = owned_copy(dense.stage_v)
        self.horizon_k = owned_copy(dense.horizon_k)
        self.horizon_v = owned_copy(dense.horizon_v)
        self.tail_k = owned_copy(dense.tail_k)
        self.tail_v = owned_copy(dense.tail_v)
        if self._extra_deps:
            self.stage_k = mx.depends(self.stage_k, list(self._extra_deps))
            self._extra_deps.clear()
        mx.async_eval(
            self.stage_k,
            self.stage_v,
            self.horizon_k,
            self.horizon_v,
            self.tail_k,
            self.tail_v,
        )
        if g <= 0:
            if self.offset > 0:
                if lease.admitted:
                    lease._touched_layers.add(self.layer_idx)
                else:
                    lease._pending_attached_layers.add(self.layer_idx)
            return
        ck = dense.codes_k[:, :, :g]
        ak = _flatten_axes(dense.axes_k[:, :, :g])
        cv = dense.codes_v[:, :, :g]
        av = _flatten_axes(dense.axes_v[:, :, :g])
        xs = [ck, ak, cv, av]
        if lease.single_run:
            views = self._ensure_run_views()
            if self._split_deps:
                if self.stage_k is not None:
                    self.stage_k = mx.depends(self.stage_k, self._split_deps)
                self._split_deps.clear()
            kq_m = pool._kq
            new_views = tuple(
                kq_m.kv_append_strided(views[i], xs[i], 0) for i in range(4)
            )
            self._run_views = new_views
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
            self._split_deps = list(res)
            mx.async_eval(*res)
        pool.note_layer_appended(
            lease,
            rec_tok,
            prev_offset=0,
            stream=cur_stream,
            layer_idx=self.layer_idx,
        )
        lease.committed = max(lease.committed, rec_tok)

    def capture_l0_span(self) -> KVarNPageSpan | None:
        if self._dense_fallback or not self._allocated() or self.offset <= 0:
            return None
        if self.n_sealed <= 0:
            return self.capture_kvarn_span(retire=False)
        lease = self._lease
        rec_tok = int(self.n_sealed) * GROUP
        group = getattr(lease, "_l0_capture_group", None)
        if (
            group is not None
            and group[0] == rec_tok
            and group[1].pool is self._pool
            and not group[1].is_released
            and self.layer_idx not in group[2]
        ):
            ksp = self.capture_kvarn_span(
                retire=False, shared_records_span=group[1]
            )
            if ksp is not None:
                group[2].add(self.layer_idx)
            return ksp
        ksp = self.capture_kvarn_span(retire=False)
        if ksp is not None and ksp.span is not None:
            lease._l0_capture_group = (rec_tok, ksp.span, {self.layer_idx})
        return ksp

    def restore_l0_span(self, span: Any) -> None:
        if isinstance(span, KVarNPageSpan):
            self.restore_kvarn_span(span)
            return
        raise TypeError(
            f"PagedKVarNKVCache.restore_l0_span expects KVarNPageSpan, "
            f"got {type(span).__name__}"
        )

    @classmethod
    def merge(cls, caches: list[Any]) -> Any:
        return PagedBatchKVarNKVCache.merge(caches)

    def prefix_cache_merge(
        self, rows: Sequence[Any], prefix_lens: Sequence[int]
    ) -> Any:
        """Merge single-row paged KVarN exact hits. Multi-row mixed warm/cold
        prefill right-pads suffix tokens, which KVarN sealed records cannot
        roll, so len(rows) != 1 returns None (matching kvarn_apc)."""
        row_list = list(rows)
        if len(row_list) != 1:
            return None
        r0 = row_list[0]
        if not isinstance(r0, PagedKVarNKVCache):
            return None
        if len(prefix_lens) == 1 and int(r0.offset) != int(prefix_lens[0]):
            return None
        return PagedBatchKVarNKVCache.merge([r0])

    def _detached_dense_copy(
        self,
        *,
        override_span: PageSpan | None = None,
        override_len: int = 0,
    ) -> KVarNKVCache:
        from gmlx.cache.paged_kv import _copy_template_flags

        if self._dense_fallback and self._dense is not None:
            d = self._dense
            if not d._allocated():
                out_empty = KVarNKVCache(
                    k_bits=self.k_bits,
                    v_bits=self.v_bits,
                    tail_tokens=self.tail_cap,
                    sink_tokens=self.sink_cap,
                )
                _copy_template_flags(out_empty, self)
                return out_empty
            st = tuple(owned_copy(a) for a in d.state)
            mx.async_eval(*st)
            out_d = KVarNKVCache.from_state(st, d.meta_state)
            _copy_template_flags(out_d, self)
            return out_d
        if not self._allocated():
            out_unalloc = KVarNKVCache(
                k_bits=self.k_bits,
                v_bits=self.v_bits,
                tail_tokens=self.tail_cap,
                sink_tokens=self.sink_cap,
            )
            _copy_template_flags(out_unalloc, self)
            return out_unalloc
        h = int(self.stage_k.shape[1])
        d = self.head_dim
        slices = d // GROUP
        g = int(self.n_sealed)
        if g > 0:
            if override_span is not None and override_len >= g * GROUP:
                parts = self._pool.gather_pages_layer(
                    self.layer_idx, override_span.pages, 0, g * GROUP
                )
                ck, ak_f, cv, av_f = parts
                ak = _unflatten_axes(ak_f, d)
                av = _unflatten_axes(av_f, d)
            else:
                ck_r, ak_r, cv_r, av_r = self._read_record_groups(0, g)
                ck, ak, cv, av = (
                    owned_copy(ck_r),
                    owned_copy(ak_r),
                    owned_copy(cv_r),
                    owned_copy(av_r),
                )
        else:
            ck = mx.zeros((1, h, 1, slices * 512 * self.k_bits), dtype=mx.uint32)
            ak = mx.zeros((1, h, 1, 3 * slices, GROUP), dtype=mx.float16)
            cv = mx.zeros((1, h, 1, slices * 512 * self.v_bits), dtype=mx.uint32)
            av = mx.zeros((1, h, 1, 3 * slices, GROUP), dtype=mx.float16)
        state = (
            ck,
            ak,
            cv,
            av,
            owned_copy(self._side_content("stage_k")),
            owned_copy(self._side_content("stage_v")),
            owned_copy(self._side_content("horizon_k")),
            owned_copy(self._side_content("horizon_v")),
            owned_copy(self._side_content("tail_k")),
            owned_copy(self._side_content("tail_v")),
        )
        mx.async_eval(*state)
        out = KVarNKVCache.from_state(state, self.meta_state)
        _copy_template_flags(out, self)
        return out

    @property
    def state(self):
        return self._detached_dense_copy().state

    @state.setter
    def state(self, v):
        if self._dense_fallback:
            self._dense.state = v
            self._sync_from_dense()
            return
        raise TypeError("direct state assignment is forbidden on PagedKVarNKVCache")

    @property
    def meta_state(self):
        if self._dense_fallback:
            return self._dense.meta_state
        return super().meta_state

    @meta_state.setter
    def meta_state(self, v):
        if self._dense_fallback:
            self._dense.meta_state = v
            self._sync_from_dense()
            return
        raise TypeError(
            "direct meta_state assignment is forbidden on PagedKVarNKVCache"
        )

    def prefix_cache_restore(self, snapshot: dict[str, Any]) -> None:
        state = snapshot.get("state")
        meta = snapshot.get("meta_state")
        if state is None or meta is None:
            empty = KVarNKVCache(
                k_bits=self.k_bits,
                v_bits=self.v_bits,
                tail_tokens=self.tail_cap,
                sink_tokens=self.sink_cap,
            )
            self.restore_dense_kvarn(empty)
            return
        dense = KVarNKVCache.from_state(state, meta)
        self.restore_dense_kvarn(dense)

    def __deepcopy__(self, memo: dict[int, Any]) -> KVarNKVCache:
        return self._detached_dense_copy()

    def __reduce__(self):
        raise TypeError("PagedKVarNKVCache cannot be pickled")


class PagedBatchKVarNKVCache(BatchKVarNKVCache):
    """Batched paged KVarN KV cache holding fixed per-row fp16 side buffers
    (``stage``, ``horizon``, ``tail``) in contiguous ``[B, H, ...]`` batch
    arrays while storing all sealed 128-token record groups per row in
    ``kvarn_pool`` via ``RowLease``s."""

    is_plain_kv = False
    is_paged = True
    is_paged_batch = True
    is_paged_kvarn = True
    is_pooled = True
    ragged_trim = True
    kv_quant_scheme = "kvarn"

    def __init__(
        self,
        pool: PagePool,
        layer_idx: int,
        leases: Sequence[RowLease],
        left_padding: Sequence[int],
        *,
        k_bits: int = 6,
        v_bits: int = 6,
        tail_tokens: int = 1024,
        sink_tokens: int = GROUP,
    ) -> None:
        super().__init__(
            left_padding,
            k_bits=k_bits,
            v_bits=v_bits,
            tail_tokens=tail_tokens,
            sink_tokens=sink_tokens,
        )
        self.pool: PagePool = pool
        self.layer_idx: int = int(layer_idx)
        self.leases: list[RowLease] = list(leases)
        if len(self.leases) != len(self._pads):
            raise ValueError(
                f"PagedBatchKVarNKVCache leases ({len(self.leases)}) != "
                f"left_padding ({len(self._pads)})"
            )
        self._batch_deps: list[mx.array] = []
        self._run_views: tuple[mx.array, ...] | None = None
        self._run_version: int = -1
        self._dense_fallback: bool = False
        self._dense: BatchKVarNKVCache | None = None
        self._ingest_sealed: dict[int, int] = {}
        for lease in self.leases:
            lease.register_batch_owner(self)

    @property
    def batch_size(self) -> int:
        return len(self.ends)

    def _invalidate_run_view(self) -> None:
        self._run_views = None
        self._run_version = -1

    def _allocated(self) -> bool:
        if self._dense_fallback:
            return self._dense._allocated()
        return self.stage_k is not None

    @property
    def head_dim(self) -> int:
        if self._dense_fallback:
            return self._dense.head_dim
        return int(self.stage_k.shape[-1])

    def _alloc(self, b: int, h: int, d: int) -> None:
        stage_rows = self.sink_cap + GROUP
        self.stage_k = mx.zeros((b, h, stage_rows, d), mx.float16)
        self.stage_v = mx.zeros((b, h, stage_rows, d), mx.float16)
        self.horizon_k = mx.zeros((b, h, GROUP, d), mx.float16)
        self.horizon_v = mx.zeros((b, h, GROUP, d), mx.float16)
        t_rows = (self.tail_cap + self.tail_slack) if self.tail_cap else 1
        self.tail_k = mx.zeros((b, h, t_rows, d), mx.float16)
        self.tail_v = mx.zeros((b, h, t_rows, d), mx.float16)

    def _bind_records_if_needed(self, h: int, d: int) -> bool:
        pool = self.pool
        slices = d // GROUP
        k_words = slices * 512 * self.k_bits
        v_words = slices * 512 * self.v_bits
        ax_w = 3 * d
        existing = pool.layer_streams(self.layer_idx)
        if existing is not None:
            return (
                len(existing) == 4
                and int(existing[0].heads) == h
                and int(existing[1].heads) == h
                and int(existing[2].heads) == h
                and int(existing[3].heads) == h
                and int(existing[0].width) == k_words
                and int(existing[1].width) == ax_w
                and int(existing[2].width) == v_words
                and int(existing[3].width) == ax_w
                and int(existing[0].tokens_per_row) == GROUP
                and int(existing[1].tokens_per_row) == GROUP
                and int(existing[2].tokens_per_row) == GROUP
                and int(existing[3].tokens_per_row) == GROUP
                and existing[0].dtype == mx.uint32
                and existing[1].dtype == mx.float16
                and existing[2].dtype == mx.uint32
                and existing[3].dtype == mx.float16
            )
        kq_m = pool._kq
        streams = [
            kq_m.KVStream(h, k_words, GROUP, mx.uint32),
            kq_m.KVStream(h, ax_w, GROUP, mx.float16),
            kq_m.KVStream(h, v_words, GROUP, mx.uint32),
            kq_m.KVStream(h, ax_w, GROUP, mx.float16),
        ]
        try:
            pool.bind_layer(self.layer_idx, streams)
        except ValueError:
            if pool.layer_streams(self.layer_idx) is None:
                pool.refuse_layer(self.layer_idx)
            return False
        except (RuntimeError, MemoryError):
            if any(ls.no_grow > 0 for ls in self.leases):
                raise
            return False
        return True

    def _ensure_single_run_views(self) -> tuple[mx.array, ...]:
        lease = self.leases[0]
        if self._run_views is None or self._run_version != lease.layout_version:
            rv = self.pool.run_views_for_layer(lease, self.layer_idx)
            self._run_views = rv
            self._run_version = lease.layout_version
        return self._run_views

    def _ensure_lease_capacity(
        self, b: int, prev_g: int, new_g: int, cur_stream: Any
    ) -> None:
        pool = self.pool
        lease = self.leases[b]
        prev_tok = prev_g * GROUP
        new_tok = new_g * GROUP
        if not lease.admitted:
            pool.admit_lease(lease, new_tok, stream=cur_stream)
        is_rollback = bool(lease.trimmed and prev_tok < lease.max_written)
        is_shared_cow = pool.would_overwrite_shared(lease, prev_tok, new_tok)
        if is_rollback or is_shared_cow:
            pool.ensure_capacity(
                lease,
                new_tok,
                stream=cur_stream,
                for_rollback=is_rollback,
                force_move=True,
            )
        if new_tok > lease.capacity_rows:
            pool.ensure_capacity(lease, new_tok, stream=cur_stream)

    def _switch_batch_to_dense(
        self,
        *,
        self_sealed_override: dict[int, int] | None = None,
    ) -> BatchKVarNKVCache:
        """Switch this batch layer and all sibling layers sharing any of its
        RowLeases to dense BatchKVarNKVCache before releasing the leases.

        ``self_sealed_override`` supplies per-row already-sealed group counts
        for ``self`` when OOM hits mid-``_ingest`` (after an earlier group in
        the same call sealed into ``kvarn_pool`` before ``self.ends`` advanced).
        """
        if self._dense_fallback and self._dense is not None:
            return self._dense
        # Collect every unique lease and every live sibling batch owner first so
        # all layers materialize their sealed records while leases stay admitted.
        seen_owners: dict[int, PagedBatchKVarNKVCache] = {id(self): self}
        seen_leases: dict[int, RowLease] = {}
        queue: list[PagedBatchKVarNKVCache] = [self]
        while queue:
            cur = queue.pop()
            for lease in cur.leases:
                lease.invalidate_sibling_offset_cache()
                lid = id(lease)
                if lid not in seen_leases:
                    seen_leases[lid] = lease
                    for sib in lease.live_batch_owners():
                        if isinstance(sib, PagedBatchKVarNKVCache):
                            sid = id(sib)
                            if sid not in seen_owners:
                                seen_owners[sid] = sib
                                queue.append(sib)
        for owner in seen_owners.values():
            if owner._dense_fallback and owner._dense is not None:
                continue
            ov = self_sealed_override if owner is self else None
            dense = owner.to_dense_batch(sealed_override=ov)
            owner._dense = dense
            owner._dense_fallback = True
            owner._invalidate_run_view()
        # Also materialize any live single-row sibling caches attached to these
        # shared leases (e.g., row_cache() views or lifted single-row caches)
        # before releasing the leases.
        for lease in seen_leases.values():
            pending_span = lease.pending_span
            pending_len = int(lease.pending_len)
            for ref in list(lease._layers):
                sib = ref()
                if sib is None or getattr(sib, "_dense_fallback", False):
                    continue
                if hasattr(sib, "_detached_dense_copy"):
                    sib._dense = sib._detached_dense_copy(
                        override_span=pending_span if not lease.admitted else None,
                        override_len=pending_len if not lease.admitted else 0,
                    )
                    sib._dense_fallback = True
                    sib._invalidate_run_view()
                    if hasattr(sib, "_sync_from_dense"):
                        sib._sync_from_dense()
        for owner in seen_owners.values():
            for lease in owner.leases:
                lease.unregister_batch_owner(owner)
            owner.leases = []
        for lease in seen_leases.values():
            lease.release()
        return self._dense

    def _read_row_record_groups(
        self, b: int, g0: int, g1: int
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        count_g = int(g1) - int(g0)
        d = self.head_dim
        h = int(self.stage_k.shape[1])
        slices = d // GROUP
        if count_g <= 0:
            return (
                mx.zeros((1, h, 0, slices * 512 * self.k_bits), dtype=mx.uint32),
                mx.zeros((1, h, 0, 3 * slices, GROUP), dtype=mx.float16),
                mx.zeros((1, h, 0, slices * 512 * self.v_bits), dtype=mx.uint32),
                mx.zeros((1, h, 0, 3 * slices, GROUP), dtype=mx.float16),
            )
        if self._dense_fallback:
            return (
                self._dense.codes_k[b : b + 1, :, g0:g1],
                self._dense.axes_k[b : b + 1, :, g0:g1],
                self._dense.codes_v[b : b + 1, :, g0:g1],
                self._dense.axes_v[b : b + 1, :, g0:g1],
            )
        lease = self.leases[b]
        if not lease.admitted:
            if lease.pending_span is not None and g1 * GROUP <= lease.pending_len:
                parts = self.pool.gather_pages_layer(
                    self.layer_idx,
                    lease.pending_span.pages,
                    g0 * GROUP,
                    count_g * GROUP,
                )
                return (
                    parts[0],
                    _unflatten_axes(parts[1], d),
                    parts[2],
                    _unflatten_axes(parts[3], d),
                )
            raise RuntimeError(
                f"PagedBatchKVarNKVCache row {b} has sealed groups without admitted pages"
            )
        parts = self.pool.gather_lease_layer(
            lease, self.layer_idx, g0 * GROUP, count_g * GROUP
        )
        return (
            parts[0],
            _unflatten_axes(parts[1], d),
            parts[2],
            _unflatten_axes(parts[3], d),
        )

    def _ensure_all_pending_admitted(self, cur_stream: Any) -> bool:
        if self._dense_fallback or not self._allocated():
            return not self._dense_fallback
        h = int(self.stage_k.shape[1])
        d = self.head_dim
        for b, lease in enumerate(self.leases):
            g = self.n_sealed_row(b)
            if g > 0 and not lease.admitted:
                if not self._bind_records_if_needed(h, d):
                    self._switch_batch_to_dense()
                    return False
                try:
                    self.pool.admit_lease(lease, g * GROUP, stream=cur_stream)
                except (PagePoolOutOfMemoryError, ValueError):
                    if any(ls.no_grow > 0 for ls in self.leases):
                        raise RuntimeError(
                            "paged_no_grow violation: cannot admit kvarn_pool "
                            "inside droppable graph build"
                        ) from None
                    self._switch_batch_to_dense()
                    return False
        return True

    def _sync_batch_from_dense(self) -> None:
        d = self._dense
        if d is None:
            return
        self.k_bits = int(d.k_bits)
        self.v_bits = int(d.v_bits)
        self.sink_cap = int(d.sink_cap)
        self.tail_cap = int(d.tail_cap)
        self._idx = int(d._idx)
        self.starts = list(d.starts)
        self.ends = list(d.ends)
        self.tail_ends = list(d.tail_ends)
        self.horizon_valid = list(d.horizon_valid)
        self.stage_k = d.stage_k
        self.stage_v = d.stage_v
        self.horizon_k = d.horizon_k
        self.horizon_v = d.horizon_v
        self.tail_k = d.tail_k
        self.tail_v = d.tail_v
        self._right_padding = (
            list(d._right_padding) if d._right_padding is not None else None
        )
        self._set_pads(list(d._pads))

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        if self._dense_fallback:
            if self._batch_deps and int(keys.shape[2]) > 0:
                keys = mx.depends(keys, list(self._batch_deps))
                self._batch_deps.clear()
            views = self._dense.update_and_fetch(keys, values)
            self._sync_batch_from_dense()
            return views
        self._check_kv(keys, values)
        if int(keys.shape[0]) != len(self.ends):
            raise ValueError(
                f"[kvarn] batch size {keys.shape[0]} does not match "
                f"left_padding ({len(self.ends)} rows)."
            )
        if self._batch_deps and int(keys.shape[2]) > 0:
            keys = mx.depends(keys, list(self._batch_deps))
            self._batch_deps.clear()
        if not self._allocated() or int(self.stage_k.shape[1]) != int(keys.shape[1]):
            if self._pos:
                raise RuntimeError("[kvarn] cache head count changed mid-stream.")
            self._alloc(int(keys.shape[0]), int(keys.shape[1]), int(keys.shape[-1]))
            if self._batch_deps:
                self.stage_k = mx.depends(self.stage_k, self._batch_deps)
                self._batch_deps.clear()
        cur_stream = mx.default_stream(mx.default_device())
        if not self._ensure_all_pending_admitted(cur_stream):
            views = self._dense.update_and_fetch(keys, values)
            self._sync_batch_from_dense()
            return views
        self._ingest_sealed = {}
        try:
            views = self._ingest(keys, values)
        finally:
            self._ingest_sealed = {}
        t = int(keys.shape[2])
        if self._dense_fallback:
            d_c = self._dense
            d_c.stage_k = self.stage_k
            d_c.stage_v = self.stage_v
            d_c.tail_k = self.tail_k
            d_c.tail_v = self.tail_v
            d_c.tail_ends = list(self.tail_ends)
            d_c.ends = [e + t for e in self.ends]
            d_c._idx = self._idx + t
            d_c._touch()
            self._sync_batch_from_dense()
            return KVarNView(d_c, "k"), KVarNView(d_c, "v")
        self.ends = [e + t for e in self.ends]
        self._idx += t
        self._touch()
        return views

    def _seal_all(self, g: int, rk_block: mx.array, rv_block: mx.array) -> None:
        if self._dense_fallback:
            self._dense._seal_all(g, rk_block, rv_block)
            self.horizon_k = self._dense.horizon_k
            self.horizon_v = self._dense.horizon_v
            self.horizon_valid = list(self._dense.horizon_valid)
            return
        m = int(rk_block.shape[2]) // GROUP
        if m <= 0:
            return
        b_size = len(self.ends)
        h = int(rk_block.shape[1])
        d = int(rk_block.shape[3])
        if not self._bind_records_if_needed(h, d):
            ov = {**self._ingest_sealed, **{b: g for b in range(b_size)}}
            dense = self._switch_batch_to_dense(self_sealed_override=ov)
            dense._seal_all(g, rk_block, rv_block)
            self.horizon_k = dense.horizon_k
            self.horizon_v = dense.horizon_v
            self.horizon_valid = list(dense.horizon_valid)
            return
        ck, ak = _quantize_head(rk_block, self.k_bits, "k")
        cv, av = _quantize_head(rv_block, self.v_bits, "v")
        ak_flat = _flatten_axes(ak)
        av_flat = _flatten_axes(av)
        cur_stream = mx.default_stream(mx.default_device())
        try:
            for b in range(b_size):
                self._ensure_lease_capacity(b, g, g + m, cur_stream)
        except (PagePoolOutOfMemoryError, ValueError):
            if any(ls.no_grow > 0 for ls in self.leases):
                raise RuntimeError(
                    "paged_no_grow violation: cannot grow kvarn_pool "
                    "inside droppable graph build"
                ) from None
            _log.warning(
                "[paged-kv] kvarn PagePool exhausted on batch seal; falling back dense"
            )
            ov = {**self._ingest_sealed, **{b: g for b in range(b_size)}}
            dense = self._switch_batch_to_dense(self_sealed_override=ov)
            dense._ensure_gcap(g + m)
            dense.codes_k[:, :, g : g + m] = ck
            dense.axes_k[:, :, g : g + m] = ak
            dense.codes_v[:, :, g : g + m] = cv
            dense.axes_v[:, :, g : g + m] = av
            dense.horizon_k = mx.contiguous(rk_block[:, :, -GROUP:])
            dense.horizon_v = mx.contiguous(rv_block[:, :, -GROUP:])
            dense.horizon_valid = [True] * b_size
            self.stage_k = dense.stage_k
            self.stage_v = dense.stage_v
            self.tail_k = dense.tail_k
            self.tail_v = dense.tail_v
            self.horizon_k = dense.horizon_k
            self.horizon_v = dense.horizon_v
            self.horizon_valid = list(dense.horizon_valid)
            return

        xs = [ck, ak_flat, cv, av_flat]
        if b_size == 1 and self.leases[0].single_run:
            views = self._ensure_single_run_views()
            if self._batch_deps:
                if self.stage_k is not None:
                    self.stage_k = mx.depends(self.stage_k, self._batch_deps)
                self._batch_deps.clear()
            kq_m = self.pool._kq
            new_views = tuple(
                kq_m.kv_append_strided(views[i], xs[i], g) for i in range(4)
            )
            self._run_views = new_views
            self.pool.note_slab_write(
                self.layer_idx,
                self.leases[0].extent_id,
                new_views,
                lease_id=self.leases[0]._holder_key,
            )
        else:
            res = self.pool.append_leases_layer(
                self.leases,
                self.layer_idx,
                xs,
                [g * GROUP] * b_size,
                stream=cur_stream,
            )
            self._batch_deps = list(res)
            self._invalidate_run_view()
        for lease in self.leases:
            self.pool.note_layer_appended(
                lease,
                (g + m) * GROUP,
                prev_offset=g * GROUP,
                stream=cur_stream,
                layer_idx=self.layer_idx,
            )
        for b in range(b_size):
            self._ingest_sealed[b] = max(self._ingest_sealed.get(b, 0), g + m)
        self.horizon_k = mx.contiguous(rk_block[:, :, -GROUP:])
        self.horizon_v = mx.contiguous(rv_block[:, :, -GROUP:])
        self.horizon_valid = [True] * b_size

    def _seal_rows(
        self,
        rows: list[int],
        groups: list[int],
        blk_k: mx.array,
        blk_v: mx.array,
    ) -> None:
        if self._dense_fallback:
            self._dense._seal_rows(rows, groups, blk_k, blk_v)
            self.horizon_k = self._dense.horizon_k
            self.horizon_v = self._dense.horizon_v
            self.horizon_valid = list(self._dense.horizon_valid)
            return
        if not rows:
            return
        h = int(blk_k.shape[1])
        d = int(blk_k.shape[3])
        if not self._bind_records_if_needed(h, d):
            ov = {
                **self._ingest_sealed,
                **{b: g_b for b, g_b in zip(rows, groups)},
            }
            dense = self._switch_batch_to_dense(self_sealed_override=ov)
            dense._seal_rows(rows, groups, blk_k, blk_v)
            self.horizon_k = dense.horizon_k
            self.horizon_v = dense.horizon_v
            self.horizon_valid = list(dense.horizon_valid)
            return
        self._ensure_horizon()
        ck, ak = _quantize_head(blk_k, self.k_bits, "k")
        cv, av = _quantize_head(blk_v, self.v_bits, "v")
        ak_flat = _flatten_axes(ak)
        av_flat = _flatten_axes(av)
        cur_stream = mx.default_stream(mx.default_device())
        try:
            for b, g_b in zip(rows, groups):
                self._ensure_lease_capacity(b, g_b, g_b + 1, cur_stream)
        except (PagePoolOutOfMemoryError, ValueError):
            if any(ls.no_grow > 0 for ls in self.leases):
                raise RuntimeError(
                    "paged_no_grow violation: cannot grow kvarn_pool "
                    "inside droppable graph build"
                ) from None
            _log.warning(
                "[paged-kv] kvarn PagePool exhausted on ragged seal; falling back dense"
            )
            ov = {
                **self._ingest_sealed,
                **{b: g_b for b, g_b in zip(rows, groups)},
            }
            dense = self._switch_batch_to_dense(self_sealed_override=ov)
            dense._ensure_gcap(max(groups) + 1)
            dense._ensure_horizon()
            r_mx = mx.array(rows, dtype=mx.int32)
            g_mx = mx.array(groups, dtype=mx.int32)
            dense.codes_k[r_mx, :, g_mx] = ck[:, :, 0]
            dense.axes_k[r_mx, :, g_mx] = ak[:, :, 0]
            dense.codes_v[r_mx, :, g_mx] = cv[:, :, 0]
            dense.axes_v[r_mx, :, g_mx] = av[:, :, 0]
            dense.horizon_k[r_mx] = blk_k
            dense.horizon_v[r_mx] = blk_v
            for b in rows:
                dense.horizon_valid[b] = True
            self.stage_k = dense.stage_k
            self.stage_v = dense.stage_v
            self.tail_k = dense.tail_k
            self.tail_v = dense.tail_v
            self.horizon_k = dense.horizon_k
            self.horizon_v = dense.horizon_v
            self.horizon_valid = list(dense.horizon_valid)
            return

        xs = [ck, ak_flat, cv, av_flat]
        target_leases = [self.leases[b] for b in rows]
        prev_toks = [g_b * GROUP for g_b in groups]
        res = self.pool.append_leases_layer(
            target_leases,
            self.layer_idx,
            xs,
            prev_toks,
            stream=cur_stream,
        )
        self._batch_deps = list(res)
        self._invalidate_run_view()
        for lease, pt in zip(target_leases, prev_toks):
            self.pool.note_layer_appended(
                lease,
                pt + GROUP,
                prev_offset=pt,
                stream=cur_stream,
                layer_idx=self.layer_idx,
            )
        for b, g_b in zip(rows, groups):
            self._ingest_sealed[b] = max(self._ingest_sealed.get(b, 0), g_b + 1)
        r_mx = mx.array(rows, dtype=mx.int32)
        self.horizon_k[r_mx] = blk_k
        self.horizon_v[r_mx] = blk_v
        for b in rows:
            self.horizon_valid[b] = True

    def _materialize_row(self, b: int, dtype: mx.Dtype = mx.float16):
        if self._dense_fallback:
            return self._dense._materialize_row(b, dtype=dtype)
        e = self.ends[b]
        sc = self.sink_cap
        g = self.n_sealed_row(b)
        live = self.live_len_row(b)
        ck = ak = cv = av = None
        if g:
            ck, ak, cv, av = self._read_row_record_groups(b, 0, g)
        outs = []
        for side, codes, axes, bits in (
            ("k", ck, ak, self.k_bits),
            ("v", cv, av, self.v_bits),
        ):
            stage = getattr(self, f"stage_{side}")[b : b + 1]
            parts = [stage[:, :, : min(e, sc)].astype(dtype)]
            if g:
                parts.append(
                    _dequant_head(codes, axes, bits, side, self.head_dim, dtype)
                )
            if live:
                parts.append(stage[:, :, sc : sc + live].astype(dtype))
            outs.append(mx.concatenate(parts, axis=2) if len(parts) > 1 else parts[0])
        return outs[0], outs[1]

    def materialize(self, dtype: mx.Dtype = mx.float16):
        if self._dense_fallback:
            return self._dense.materialize(dtype=dtype)
        n = self._pos
        b_size = len(self.ends)
        if b_size == 1:
            return self._materialize_row(0, dtype=dtype)
        ks, vs = [], []
        for b in range(b_size):
            kb, vb = self._materialize_row(b, dtype=dtype)
            pad = n - int(kb.shape[2])
            if pad > 0:
                z = mx.zeros(kb.shape[:2] + (pad,) + kb.shape[3:], dtype)
                kb = mx.concatenate([kb, z], axis=2)
                vb = mx.concatenate([vb, z], axis=2)
            ks.append(kb)
            vs.append(vb)
        return mx.concatenate(ks, axis=0), mx.concatenate(vs, axis=0)

    def _row_span(self, b: int, p0: int, p1: int):
        if self._dense_fallback:
            return self._dense._row_span(b, p0, p1)
        sc = self.sink_cap
        have = self.n_sealed_row(b)
        rec_end = sc + have * GROUP
        d = self.head_dim
        g0 = g1 = 0
        ck = ak = cv = av = None
        if p0 < rec_end and p1 > sc and have > 0:
            a0 = max(p0, sc)
            a1 = min(p1, rec_end)
            if a1 > a0:
                g0 = (a0 - sc) // GROUP
                g1 = (a1 - sc + GROUP - 1) // GROUP
                ck, ak, cv, av = self._read_row_record_groups(b, g0, g1)
        outs = []
        for side, codes, axes, bits in (
            ("k", ck, ak, self.k_bits),
            ("v", cv, av, self.v_bits),
        ):
            stage = getattr(self, f"stage_{side}")[b : b + 1]
            parts = []
            a0 = p0
            if a0 < sc:
                a1 = min(p1, sc)
                parts.append(stage[:, :, a0:a1])
                a0 = a1
            if a0 < p1 and a0 < rec_end and codes is not None:
                a1 = min(p1, rec_end)
                rows = _dequant_head(codes, axes, bits, side, d, mx.float16)
                off = a0 - (sc + g0 * GROUP)
                parts.append(rows[:, :, off : off + (a1 - a0)])
                a0 = a1
            if a0 < p1:
                parts.append(stage[:, :, sc + (a0 - rec_end) : sc + (p1 - rec_end)])
            outs.append(mx.concatenate(parts, axis=2) if len(parts) > 1 else parts[0])
        return outs[0], outs[1]

    def _trim_row(self, b: int, n: int) -> None:
        if self._dense_fallback:
            self._dense._trim_row(b, n)
            return
        e = self.ends[b]
        new_end = e - n
        sc = self.sink_cap
        old_sealed = self.n_sealed_row(b)
        if new_end > sc:
            body = new_end - sc
            g = body // GROUP
            live = body % GROUP
            if g == old_sealed:
                pass
            elif g == old_sealed - 1 and self.horizon_valid[b]:
                if live:
                    self.stage_k[b : b + 1, :, sc : sc + live] = self.horizon_k[
                        b : b + 1, :, :live
                    ]
                    self.stage_v[b : b + 1, :, sc : sc + live] = self.horizon_v[
                        b : b + 1, :, :live
                    ]
                self.horizon_valid[b] = False
            else:
                cover0 = e - self.tail_ends[b]
                if sc + g * GROUP >= cover0:
                    if live:
                        a = sc + g * GROUP - cover0
                        tk = self.tail_k[b : b + 1, :, a : a + live]
                        tv = self.tail_v[b : b + 1, :, a : a + live]
                        self.stage_k[b : b + 1, :, sc : sc + live] = kq.kvarn_rotate(tk)
                        self.stage_v[b : b + 1, :, sc : sc + live] = kq.kvarn_rotate(tv)
                elif live:
                    d = self.head_dim
                    ck, ak, cv, av = self._read_row_record_groups(b, g, g + 1)
                    for side, codes, axes, bits, stage in (
                        ("k", ck, ak, self.k_bits, self.stage_k),
                        ("v", cv, av, self.v_bits, self.stage_v),
                    ):
                        rows = _dequant_head(codes, axes, bits, side, d, stage.dtype)
                        stage[b : b + 1, :, sc : sc + live] = rows[:, :, :live]
                self.horizon_valid[b] = False
        else:
            self.horizon_valid[b] = False
        self.tail_ends[b] = max(0, self.tail_ends[b] - n)
        self.ends[b] = new_end
        new_sealed = self.n_sealed_row(b)
        if new_sealed < old_sealed:
            self.pool.note_layer_trimmed(
                self.leases[b], new_sealed * GROUP, caller_key=(id(self), b)
            )
        self._top_up_tail(b)

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
        if self._dense_fallback:
            self._dense.prepare(
                left_padding=left_padding,
                lengths=lengths,
                right_padding=right_padding,
            )
            self._sync_batch_from_dense()
            return
        super().prepare(
            left_padding=left_padding,
            lengths=lengths,
            right_padding=right_padding,
        )

    def finalize(self):
        if self._dense_fallback:
            self._dense.finalize()
            self._sync_batch_from_dense()
            return
        super().finalize()

    def trim(self, n: int) -> int:
        if self._dense_fallback:
            got = self._dense.trim(n)
            self._sync_batch_from_dense()
            return got
        return super().trim(n)

    def commit(self, *, stream: Any = None) -> None:
        if self._dense_fallback:
            return
        for lease in self.leases:
            self.pool.commit_lease(lease, stream=stream)

    def commit_rows(self, *, stream: Any = None) -> None:
        self.commit(stream=stream)

    def release(self) -> None:
        self._batch_deps = []
        if not self._dense_fallback:
            for lease in self.leases:
                lease.unregister_batch_owner(self)
                lease.release()
            self.leases = []
            self._invalidate_run_view()

    def filter(self, batch_indices) -> None:
        if self._dense_fallback:
            self._dense.filter(batch_indices)
            self._sync_batch_from_dense()
            if not self.ends:
                self._batch_deps = []
            return
        raw_idx = _int_list(batch_indices)
        n_rows = len(self.leases)
        idx = [i if i >= 0 else n_rows + i for i in raw_idx]
        keep_set = set(idx)
        for i, lease in enumerate(self.leases):
            if i not in keep_set:
                lease.unregister_batch_owner(self)
                lease.release()
        self.leases = [self.leases[i] for i in idx]
        for lease in self.leases:
            lease.invalidate_sibling_offset_cache()
        self._invalidate_run_view()
        if not idx:
            self._batch_deps = []
            for f in _SIDE_FIELDS:
                setattr(self, f, None)
            self._idx = 0
            self._right_padding = None
            self._reset_rows([])
            return
        sel = mx.array(idx, dtype=mx.int32)
        for f in _SIDE_FIELDS:
            a = getattr(self, f, None)
            if a is not None:
                setattr(self, f, a[sel])
        self.starts = [self.starts[i] for i in idx]
        self.ends = [self.ends[i] for i in idx]
        self.tail_ends = [self.tail_ends[i] for i in idx]
        self.horizon_valid = [self.horizon_valid[i] for i in idx]
        if self._right_padding is not None:
            self._right_padding = [self._right_padding[i] for i in idx]
        pads = [self._pads[i] for i in idx]
        m = min(pads) if pads else 0
        shift = min(m, max(0, int(self._idx)))
        if shift > 0:
            self._idx -= shift
            pads = [p - shift for p in pads]
        if self._idx == 0 and self._allocated():
            for f in _SIDE_FIELDS:
                setattr(self, f, None)
            for lease in self.leases:
                if (
                    lease.admitted
                    or lease.pending_span is not None
                    or lease.pending_blocks is not None
                ):
                    self.pool._release_lease_now(lease)
            self._reset_rows(pads)
            return
        if self._batch_deps and self.stage_k is not None:
            self.stage_k = mx.depends(self.stage_k, list(self._batch_deps))
            self._batch_deps = []
        self._set_pads(pads)

    def _compatible_paged(self, other: Any) -> bool:
        return (
            isinstance(other, PagedBatchKVarNKVCache)
            and not self._dense_fallback
            and not other._dense_fallback
            and other.pool is self.pool
            and other.layer_idx == self.layer_idx
            and (self.k_bits, self.v_bits, self.sink_cap, self.tail_cap)
            == (other.k_bits, other.v_bits, other.sink_cap, other.tail_cap)
        )

    def extend(self, other: Any) -> None:
        if self._dense_fallback:
            saved_other_deps: list[mx.array] = []
            saved_dep_sources: list[tuple[Any, str]] = []
            for attr in ("_extra_deps", "_split_deps", "_batch_deps"):
                d_list = getattr(other, attr, None)
                if d_list:
                    saved_other_deps.extend(
                        a for a in d_list if isinstance(a, mx.array)
                    )
                    saved_dep_sources.append((other, attr))

            def _clear_saved_deps() -> None:
                for src_obj, attr in saved_dep_sources:
                    if attr == "_batch_deps":
                        src_obj._batch_deps = []
                    else:
                        getattr(src_obj, attr).clear()

            if isinstance(other, PagedKVarNKVCache):
                was_active = not other._dense_fallback
                other_d = BatchKVarNKVCache.merge(
                    [other._detached_dense_copy() if was_active else other._dense]
                )
                self._dense.extend(other_d)
                _clear_saved_deps()
                if was_active:
                    other._switch_lease_to_dense()
                self._sync_batch_from_dense()
                if saved_other_deps:
                    self.note_extra_deps(saved_other_deps)
                return
            if isinstance(other, PagedBatchKVarNKVCache):
                was_active = not other._dense_fallback
                other_d = other.to_dense_batch() if was_active else other._dense
                self._dense.extend(other_d)
                _clear_saved_deps()
                if was_active:
                    other._switch_batch_to_dense()
                self._sync_batch_from_dense()
                if saved_other_deps:
                    self.note_extra_deps(saved_other_deps)
                return
            self._dense.extend(other)
            _clear_saved_deps()
            self._sync_batch_from_dense()
            if saved_other_deps:
                self.note_extra_deps(saved_other_deps)
            return
        if isinstance(other, PagedKVarNKVCache):
            if (
                other._dense_fallback
                or other.pool is not self.pool
                or other.layer_idx != self.layer_idx
                or (self.k_bits, self.v_bits, self.sink_cap, self.tail_cap)
                != (other.k_bits, other.v_bits, other.sink_cap, other.tail_cap)
            ):
                raise ValueError(
                    f"[kvarn] PagedBatchKVarNKVCache cannot extend with "
                    f"{type(other).__name__}"
                )
            other_filled = int(other.offset) > 0
            if self._pads and (self._allocated() != other_filled):
                raise ValueError(
                    "[kvarn] cannot extend an empty batch with a filled one."
                )
            if self._allocated() and other_filled:
                if (
                    int(self.stage_k.shape[1]),
                    int(self.stage_k.shape[3]),
                    int(self.stage_v.shape[1]),
                    int(self.stage_v.shape[3]),
                ) != (
                    int(other.stage_k.shape[1]),
                    int(other.stage_k.shape[3]),
                    int(other.stage_v.shape[1]),
                    int(other.stage_v.shape[3]),
                ):
                    raise ValueError(
                        "[kvarn] PagedBatchKVarNKVCache extend head/dim mismatch"
                    )
            other = PagedBatchKVarNKVCache.merge([other])
        if not self._compatible_paged(other):
            raise ValueError(
                f"[kvarn] PagedBatchKVarNKVCache cannot extend with {type(other).__name__}"
            )
        if not self._pads:
            for f in _SIDE_FIELDS:
                setattr(self, f, getattr(other, f))
            transferred = list(other.leases)
            for lease in transferred:
                lease.unregister_batch_owner(other)
                lease.register_batch_owner(self)
            self.leases = transferred
            other.leases = []
            self.starts = list(other.starts)
            self.ends = list(other.ends)
            self.tail_ends = list(other.tail_ends)
            self.horizon_valid = list(other.horizon_valid)
            self._right_padding = None
            self._idx = other._idx
            self._set_pads(other._pads)
            self._invalidate_run_view()
            if other._batch_deps:
                bd = [a for a in other._batch_deps if isinstance(a, mx.array)]
                other._batch_deps = []
                if bd:
                    if self.stage_k is not None:
                        self.stage_k = mx.depends(self.stage_k, bd)
                    else:
                        self._batch_deps.extend(bd)
            return
        target = max(self._idx, other._idx)
        pads = [p + target - self._idx for p in self._pads] + [
            p + target - other._idx for p in other._pads
        ]
        if not self._allocated() and not other._allocated():
            transferred = list(other.leases)
            for lease in transferred:
                lease.unregister_batch_owner(other)
                lease.register_batch_owner(self)
            self.leases.extend(transferred)
            other.leases = []
            self.starts += list(other.starts)
            self.ends += list(other.ends)
            self.tail_ends += list(other.tail_ends)
            self.horizon_valid += list(other.horizon_valid)
            self._idx = target
            self._set_pads(pads)
            if other._batch_deps:
                bd = [a for a in other._batch_deps if isinstance(a, mx.array)]
                other._batch_deps = []
                if bd:
                    if self.stage_k is not None:
                        self.stage_k = mx.depends(self.stage_k, bd)
                    else:
                        self._batch_deps.extend(bd)
            return
        if not (self._allocated() and other._allocated()):
            raise ValueError(
                "[kvarn] cannot extend an empty batch with a filled one."
            )
        if (
            int(self.stage_k.shape[1]),
            int(self.stage_k.shape[3]),
            int(self.stage_v.shape[1]),
            int(self.stage_v.shape[3]),
        ) != (
            int(other.stage_k.shape[1]),
            int(other.stage_k.shape[3]),
            int(other.stage_v.shape[1]),
            int(other.stage_v.shape[3]),
        ):
            raise ValueError(
                "[kvarn] PagedBatchKVarNKVCache extend head/dim mismatch"
            )
        new_sides: dict[str, mx.array] = {}
        for f in _SIDE_FIELDS:
            xa, xb = getattr(self, f), getattr(other, f)
            rows = max(int(xa.shape[2]), int(xb.shape[2]))
            grown = []
            for x in (xa, xb):
                if int(x.shape[2]) < rows:
                    pad = mx.zeros(
                        x.shape[:2] + (rows - int(x.shape[2]),) + x.shape[3:],
                        x.dtype,
                    )
                    x = mx.concatenate([x, pad], axis=2)
                grown.append(x)
            new_sides[f] = mx.concatenate(grown, axis=0)
        for f, val in new_sides.items():
            setattr(self, f, val)
        transferred = list(other.leases)
        for lease in transferred:
            lease.unregister_batch_owner(other)
            lease.register_batch_owner(self)
        self.leases.extend(transferred)
        other.leases = []
        self.starts += list(other.starts)
        self.ends += list(other.ends)
        self.tail_ends += list(other.tail_ends)
        self.horizon_valid += list(other.horizon_valid)
        self._right_padding = None
        self._idx = target
        self._set_pads(pads)
        self._invalidate_run_view()
        if other._batch_deps:
            bd = [a for a in other._batch_deps if isinstance(a, mx.array)]
            other._batch_deps = []
            if bd:
                if self.stage_k is not None:
                    self.stage_k = mx.depends(self.stage_k, bd)
                else:
                    self._batch_deps.extend(bd)

    def row_cache(self, idx: int) -> Any:
        """Zero-copy single-row PagedKVarNKVCache view sharing ``self.leases[idx]``
        (with copied fixed side buffers) when ``starts[idx] == 0``, or dense
        ``extract(idx)`` on fallback / shifted rows."""
        i = int(idx)
        if self._dense_fallback:
            return self._dense.extract(i)
        s, e = self.starts[i], self.ends[i]
        if e > 0 and s != 0:
            return self.extract(i)
        rc = PagedKVarNKVCache.create(
            self.pool,
            self.leases[i],
            self.layer_idx,
            k_bits=self.k_bits,
            v_bits=self.v_bits,
            tail_tokens=self.tail_cap,
            sink_tokens=self.sink_cap,
        )
        if e <= 0 or not self._allocated():
            return rc
        sides = []
        for f in _SIDE_FIELDS:
            a = getattr(self, f)[i : i + 1]
            if f.startswith("tail"):
                a = a[:, :, : max(1, self.tail_ends[i])]
            elif f.startswith("horizon") and not self.horizon_valid[i]:
                a = a[:, :, :1]
            ca = owned_copy(a)
            setattr(rc, f, ca)
            sides.append(ca)
        rc.offset = int(e)
        rc.n_sealed = int(self.n_sealed_row(i))
        rc.tail_start = int(self.tail_start_row(i))
        rc.tail_end = int(self.tail_ends[i])
        rc.horizon_valid = bool(self.horizon_valid[i])
        if sides:
            mx.async_eval(*sides)
        return rc

    def restore_shadow_padding(
        self, original_offsets: mx.array | None, step_len: int
    ) -> "PagedBatchKVarNKVCache":
        """Sync shadow offset/left_padding after a per-row padded prefill loop."""
        if original_offsets is None:
            return self
        if self._dense_fallback and self._dense is not None:
            self._dense.restore_shadow_padding(original_offsets, step_len)
            self._sync_batch_from_dense()
            return self
        orig = [int(x) for x in original_offsets.tolist()]
        new_offs = [o + int(step_len) for o in orig]
        max_end = max(self.ends, default=0)
        new_idx = max(max_end, max((max(0, o) for o in new_offs), default=0))
        new_pads = [new_idx - o for o in new_offs]
        self.starts = [
            s if e > s else e + max(0, -o)
            for s, e, o in zip(self.starts, self.ends, new_offs)
        ]
        self._idx = int(new_idx)
        self._set_pads(new_pads)
        return self

    def extract(self, idx: int) -> KVarNKVCache:
        if self._dense_fallback:
            return self._dense.extract(idx)
        s, e = self.starts[idx], self.ends[idx]
        out = KVarNKVCache(
            k_bits=self.k_bits,
            v_bits=self.v_bits,
            tail_tokens=self.tail_cap,
            sink_tokens=self.sink_cap,
        )
        if e - s <= 0:
            return out
        if s == 0:
            g = self.n_sealed_row(idx)
            h = int(self.stage_k.shape[1])
            d = self.head_dim
            slices = d // GROUP
            if g > 0:
                ck_r, ak_r, cv_r, av_r = self._read_row_record_groups(idx, 0, g)
                out.codes_k = owned_copy(ck_r)
                out.axes_k = owned_copy(ak_r)
                out.codes_v = owned_copy(cv_r)
                out.axes_v = owned_copy(av_r)
            else:
                out.codes_k = mx.zeros(
                    (1, h, 1, slices * 512 * self.k_bits), dtype=mx.uint32
                )
                out.axes_k = mx.zeros(
                    (1, h, 1, 3 * slices, GROUP), dtype=mx.float16
                )
                out.codes_v = mx.zeros(
                    (1, h, 1, slices * 512 * self.v_bits), dtype=mx.uint32
                )
                out.axes_v = mx.zeros(
                    (1, h, 1, 3 * slices, GROUP), dtype=mx.float16
                )
            for f in _SIDE_FIELDS:
                a = getattr(self, f)[idx : idx + 1]
                if f.startswith("tail"):
                    a = a[:, :, : max(1, self.tail_ends[idx])]
                elif f.startswith("horizon") and not self.horizon_valid[idx]:
                    a = a[:, :, :1]
                setattr(out, f, owned_copy(a))
            out.offset = e
            out.n_sealed = g
            out.tail_start = self.tail_start_row(idx)
            out.tail_end = self.tail_ends[idx]
            out.horizon_valid = self.horizon_valid[idx]
            mx.async_eval(*(getattr(out, f) for f in out._STATE_FIELDS))
            return out
        rk, rv = self._raw_row(idx)
        out.update_and_fetch(rk[:, :, s:], rv[:, :, s:])
        if out._allocated():
            mx.async_eval(*(getattr(out, f) for f in out._STATE_FIELDS))
        return out

    def to_dense_batch(
        self,
        *,
        sealed_override: dict[int, int] | None = None,
    ) -> BatchKVarNKVCache:
        if self._dense_fallback and self._dense is not None:
            d = self._dense
            out = BatchKVarNKVCache(
                list(d._pads),
                k_bits=d.k_bits,
                v_bits=d.v_bits,
                tail_tokens=d.tail_cap,
                sink_tokens=d.sink_cap,
            )
            out.starts = list(d.starts)
            out.ends = list(d.ends)
            out.tail_ends = list(d.tail_ends)
            out.horizon_valid = list(d.horizon_valid)
            out._idx = int(d._idx)
            out._right_padding = (
                list(d._right_padding) if d._right_padding is not None else None
            )
            out._set_pads(list(d._pads))
            if d._allocated():
                copied = []
                for f in d._ARRAY_FIELDS:
                    ca = owned_copy(getattr(d, f))
                    setattr(out, f, ca)
                    copied.append(ca)
                mx.async_eval(*copied)
            return out
        out = BatchKVarNKVCache(
            list(self._pads),
            k_bits=self.k_bits,
            v_bits=self.v_bits,
            tail_tokens=self.tail_cap,
            sink_tokens=self.sink_cap,
        )
        if not self._allocated():
            out.starts = list(self.starts)
            out.ends = list(self.ends)
            out.tail_ends = list(self.tail_ends)
            out.horizon_valid = list(self.horizon_valid)
            out._idx = int(self._idx)
            out._set_pads(list(self._pads))
            return out
        b_size = len(self.ends)
        h = int(self.stage_k.shape[1])
        d = self.head_dim
        slices = d // GROUP
        row_g = [
            max(
                self.n_sealed_row(b),
                int(sealed_override[b]) if sealed_override and b in sealed_override else 0,
            )
            for b in range(b_size)
        ]
        gmax = max(1, max(row_g, default=0))
        ck_rows, ak_rows, cv_rows, av_rows = [], [], [], []
        for b in range(b_size):
            g = row_g[b]
            if g > 0:
                ck_b, ak_b, cv_b, av_b = self._read_row_record_groups(b, 0, g)
            else:
                ck_b = mx.zeros((1, h, 0, slices * 512 * self.k_bits), dtype=mx.uint32)
                ak_b = mx.zeros((1, h, 0, 3 * slices, GROUP), dtype=mx.float16)
                cv_b = mx.zeros((1, h, 0, slices * 512 * self.v_bits), dtype=mx.uint32)
                av_b = mx.zeros((1, h, 0, 3 * slices, GROUP), dtype=mx.float16)
            pad_g = gmax - g
            if pad_g > 0:
                ck_b = mx.concatenate(
                    [ck_b, mx.zeros((1, h, pad_g, ck_b.shape[-1]), dtype=mx.uint32)],
                    axis=2,
                )
                ak_b = mx.concatenate(
                    [ak_b, mx.zeros((1, h, pad_g, 3 * slices, GROUP), dtype=mx.float16)],
                    axis=2,
                )
                cv_b = mx.concatenate(
                    [cv_b, mx.zeros((1, h, pad_g, cv_b.shape[-1]), dtype=mx.uint32)],
                    axis=2,
                )
                av_b = mx.concatenate(
                    [av_b, mx.zeros((1, h, pad_g, 3 * slices, GROUP), dtype=mx.float16)],
                    axis=2,
                )
            ck_rows.append(ck_b)
            ak_rows.append(ak_b)
            cv_rows.append(cv_b)
            av_rows.append(av_b)
        out.codes_k = mx.concatenate(ck_rows, axis=0) if b_size > 1 else owned_copy(ck_rows[0])
        out.axes_k = mx.concatenate(ak_rows, axis=0) if b_size > 1 else owned_copy(ak_rows[0])
        out.codes_v = mx.concatenate(cv_rows, axis=0) if b_size > 1 else owned_copy(cv_rows[0])
        out.axes_v = mx.concatenate(av_rows, axis=0) if b_size > 1 else owned_copy(av_rows[0])
        for f in _SIDE_FIELDS:
            setattr(out, f, owned_copy(getattr(self, f)))
        out.starts = list(self.starts)
        out.ends = list(self.ends)
        out.tail_ends = list(self.tail_ends)
        out.horizon_valid = list(self.horizon_valid)
        out._idx = int(self._idx)
        out._right_padding = (
            list(self._right_padding) if self._right_padding is not None else None
        )
        out._set_pads(list(self._pads))
        mx.async_eval(*(getattr(out, f) for f in out._ARRAY_FIELDS))
        return out

    @classmethod
    def merge(cls, caches: list[Any]) -> Any:
        """Zero-copy merge of ``PagedKVarNKVCache`` rows on the same
        ``kvarn_pool`` (adopting each row's RowLease without re-quantizing or
        padding records, concatenating only small fixed side buffers)."""
        if not caches:
            raise ValueError("[kvarn] merge requires at least one cache.")
        first = caches[0]
        if len(caches) == 1 and type(first) is cls:
            return first
        pending_deps: list[mx.array] = []
        dep_sources: list[tuple[Any, str]] = []
        for c in caches:
            if isinstance(c, PagedKVarNKVCache):
                if c._extra_deps:
                    pending_deps.extend(
                        a for a in c._extra_deps if isinstance(a, mx.array)
                    )
                    dep_sources.append((c, "_extra_deps"))
                if c._split_deps:
                    pending_deps.extend(
                        a for a in c._split_deps if isinstance(a, mx.array)
                    )
                    dep_sources.append((c, "_split_deps"))
            elif isinstance(c, PagedBatchKVarNKVCache):
                if c._batch_deps:
                    pending_deps.extend(
                        a for a in c._batch_deps if isinstance(a, mx.array)
                    )
                    dep_sources.append((c, "_batch_deps"))

        def _clear_collected_deps() -> None:
            for src_obj, attr in dep_sources:
                if attr == "_batch_deps":
                    src_obj._batch_deps = []
                else:
                    getattr(src_obj, attr).clear()

        if (
            not isinstance(first, PagedKVarNKVCache)
            or first._dense_fallback
            or any(
                not isinstance(c, PagedKVarNKVCache)
                or c._dense_fallback
                or c.pool is not first.pool
                or c.layer_idx != first.layer_idx
                or (c.k_bits, c.v_bits, c.sink_cap, c.tail_cap)
                != (first.k_bits, first.v_bits, first.sink_cap, first.tail_cap)
                for c in caches
            )
        ):
            dense_rows = [
                c._detached_dense_copy() if isinstance(c, PagedKVarNKVCache) else c
                for c in caches
            ]
            merged = BatchKVarNKVCache.merge(dense_rows)
            _clear_collected_deps()
            if pending_deps:
                if merged._allocated():
                    merged.stage_k = mx.depends(merged.stage_k, pending_deps)
                else:
                    merged._extra_deps = list(pending_deps)
            for c in caches:
                if isinstance(c, PagedKVarNKVCache) and not c._dense_fallback:
                    c._switch_lease_to_dense()
            return merged
        lengths = [int(c.offset) for c in caches]
        max_len = max(lengths)
        pads = [max_len - n for n in lengths]
        leases = [c.lease for c in caches]
        for lease in leases:
            if len(caches) > 1:
                lease.set_hit_route("batch")
        out = cls(
            first.pool,
            first.layer_idx,
            leases,
            pads,
            k_bits=first.k_bits,
            v_bits=first.v_bits,
            tail_tokens=first.tail_cap,
            sink_tokens=first.sink_cap,
        )
        _clear_collected_deps()
        if max_len == 0:
            if pending_deps:
                out._batch_deps.extend(pending_deps)
            return out
        sample = next(c for c in caches if c._allocated())
        h = int(sample.stage_k.shape[1])
        d = sample.head_dim
        for c in caches:
            if not c._allocated():
                c._alloc_side_buffers(h, d)
        for f in _SIDE_FIELDS:
            if f.startswith("tail"):
                parts = [
                    getattr(c, f)[:, :, c.tail_start : c.tail_end]
                    if c.tail_len > 0
                    else mx.zeros((1, h, 1, d), mx.float16)
                    for c in caches
                ]
            else:
                parts = [c._side_content(f) for c in caches]
            rows = max(int(p.shape[2]) for p in parts)
            grown = []
            for p in parts:
                if int(p.shape[2]) < rows:
                    pad = mx.zeros(
                        p.shape[:2] + (rows - int(p.shape[2]),) + p.shape[3:],
                        p.dtype,
                    )
                    p = mx.concatenate([p, pad], axis=2)
                grown.append(p)
            setattr(
                out,
                f,
                mx.concatenate(grown, axis=0)
                if len(grown) > 1
                else owned_copy(grown[0]),
            )
        if pending_deps and out.stage_k is not None:
            out.stage_k = mx.depends(out.stage_k, pending_deps)
        out.starts = [0] * len(caches)
        out.ends = list(lengths)
        out.tail_ends = [int(c.tail_len) for c in caches]
        out.horizon_valid = [bool(c.horizon_valid) for c in caches]
        out._idx = max_len
        out._set_pads(pads)
        for b in range(len(caches)):
            if out.ends[b] > 0:
                out._top_up_tail(b)
        return out

    def pool_eval_arrays(self) -> list[mx.array]:
        if self._dense_fallback:
            extra = [a for a in self._batch_deps if isinstance(a, mx.array)]
            d = self._dense
            if not d._allocated():
                return extra
            return extra + [
                getattr(d, f)
                for f in d._ARRAY_FIELDS
                if isinstance(getattr(d, f, None), mx.array)
            ]
        out: list[mx.array] = []
        for f in _SIDE_FIELDS:
            a = getattr(self, f, None)
            if isinstance(a, mx.array):
                out.append(a)
        if self._run_views is not None:
            out.extend(a for a in self._run_views if isinstance(a, mx.array))
        out.extend(a for a in self._batch_deps if isinstance(a, mx.array))
        return out

    def lazy_arrays(self) -> list[mx.array]:
        return self.pool_eval_arrays()

    @property
    def side_nbytes(self) -> int:
        if self._dense_fallback:
            return self._dense.nbytes
        if not self._allocated():
            return 0
        total = 0
        for f in _SIDE_FIELDS:
            a = getattr(self, f, None)
            if isinstance(a, mx.array):
                total += int(a.nbytes)
        return total

    @property
    def nbytes(self) -> int:
        if self._dense_fallback:
            return self._dense.nbytes
        if not self._allocated():
            return 0
        bpt = self.pool.layer_bytes_per_token(self.layer_idx)
        rec_b = sum(
            int(round(self.n_sealed_row(b) * GROUP * bpt))
            for b in range(len(self.ends))
        )
        return self.side_nbytes + rec_b

    def admit_bytes(self) -> tuple[float, int, float]:
        if self._dense_fallback:
            return self._dense.admit_bytes()
        if not self._allocated():
            return 0.0, 0, 0.0
        b_size = len(self.ends)
        bpt = self.pool.layer_bytes_per_token(self.layer_idx)
        return b_size * bpt, int(self._pos), float(self.side_nbytes)

    @classmethod
    def from_state(cls, state, meta_state):
        copied = tuple(
            owned_copy(a) if isinstance(a, mx.array) else a for a in state
        )
        arrays = [a for a in copied if isinstance(a, mx.array)]
        if arrays:
            mx.async_eval(*arrays)
        return BatchKVarNKVCache.from_state(copied, meta_state)

    @property
    def state(self):
        if self._dense_fallback and self._dense is not None:
            return self._dense.state
        return self.to_dense_batch().state

    @state.setter
    def state(self, v):
        if self._dense_fallback:
            self._dense.state = v
            self._sync_batch_from_dense()
            return
        raise TypeError(
            "direct state assignment is forbidden on PagedBatchKVarNKVCache"
        )

    @property
    def meta_state(self):
        if self._dense_fallback:
            return self._dense.meta_state
        return super().meta_state

    @meta_state.setter
    def meta_state(self, v):
        if self._dense_fallback:
            self._dense.meta_state = v
            self._sync_batch_from_dense()
            return
        raise TypeError(
            "direct meta_state assignment is forbidden on PagedBatchKVarNKVCache"
        )

    def note_extra_deps(self, arrs: Sequence[mx.array]) -> None:
        dep_list = [a for a in arrs if isinstance(a, mx.array)]
        if not dep_list:
            return
        if self._dense_fallback:
            d = self._dense
            if d is not None and d._allocated():
                d.stage_k = mx.depends(d.stage_k, dep_list)
                self.stage_k = d.stage_k
            else:
                self._batch_deps.extend(dep_list)
            return
        extra = list(dep_list)
        for ls in self.leases:
            if ls.admitted and ls.pages:
                self.pool.append_lease_extra_deps(self.layer_idx, ls, dep_list)
        if self._run_views is not None:
            extra = [
                a for a in self._run_views if isinstance(a, mx.array)
            ] + extra
            self._run_views = None
            self._run_version = -1
        if self.stage_k is not None:
            self.stage_k = mx.depends(self.stage_k, extra)
        else:
            self._batch_deps.extend(extra)

    def __reduce__(self):
        raise TypeError("PagedBatchKVarNKVCache cannot be pickled")
