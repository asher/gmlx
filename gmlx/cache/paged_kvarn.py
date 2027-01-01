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

from typing import Any, Sequence

import mlx.core as mx

from gmlx.cache.kvarn_cache import (
    GROUP,
    BatchKVarNKVCache,
    KVarNKVCache,
    _dequant_head,
    _int_list,
    _quantize_head,
)
from gmlx.cache.page_pool import (
    KVarNPageSpan,
    PagePool,
    PagePoolContextLimitError,
    PagePoolOutOfMemoryError,
    PageSpan,
    RowLease,
    owned_copy,
)
from gmlx.cache.paged_base import (
    LayerCacheMeta,
    PagedBatchBase,
    PagedCacheBase,
    attach_or_eval_deps,
    copy_template_flags,
    merge_template_flags,
)

try:
    import mlx_kquant as kq
except ImportError:  # pragma: no cover
    kq = None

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


class PagedKVarNKVCache(PagedCacheBase, KVarNKVCache):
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
        KVarNKVCache.__init__(
            self,
            k_bits=k_bits,
            v_bits=v_bits,
            tail_tokens=tail_tokens,
            sink_tokens=sink_tokens,
        )
        object.__setattr__(self, "_run_views", None)
        self._init_paged_base(pool, lease, layer_idx, template=template)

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
    def offset(self) -> int:
        return int(object.__getattribute__(self, "_offset"))

    @offset.setter
    def offset(self, value: int) -> None:
        object.__setattr__(self, "_offset", int(value))

    def _run_view_arrays(self) -> tuple[mx.array, ...]:
        rv = object.__getattribute__(self, "_run_views")
        if rv is None:
            return ()
        return tuple(a for a in rv if isinstance(a, mx.array))

    def _clear_run_views(self) -> None:
        object.__setattr__(self, "_run_views", None)
        object.__setattr__(self, "_run_version", -1)

    def _extra_eval_arrays(self) -> list[mx.array]:
        out: list[mx.array] = []
        for f in _SIDE_FIELDS:
            a = getattr(self, f, None)
            if isinstance(a, mx.array):
                out.append(a)
        return out

    def _on_sibling_reset(self) -> None:
        _reset_kvarn_sibling(self)

    def _cursor_extra_state(self) -> dict[str, Any]:
        side_copies = {
            f: mx.contiguous(getattr(self, f))
            if isinstance(getattr(self, f, None), mx.array)
            else None
            for f in _SIDE_FIELDS
        }
        return {
            "n_sealed": int(self.n_sealed),
            "tail_start": int(self.tail_start),
            "tail_end": int(self.tail_end),
            "horizon_valid": bool(self.horizon_valid),
            "side_copies": side_copies,
            "run_views": object.__getattribute__(self, "_run_views"),
        }

    def _restore_cursor_extra_state(self, snap: dict[str, Any]) -> None:
        self.n_sealed = int(snap["n_sealed"])
        self.tail_start = int(snap["tail_start"])
        self.tail_end = int(snap["tail_end"])
        self.horizon_valid = bool(snap["horizon_valid"])
        for f, a in snap["side_copies"].items():
            setattr(self, f, a)
        object.__setattr__(self, "_run_views", snap.get("run_views"))

    def note_extra_deps(self, arrs: Sequence[mx.array]) -> None:
        dep_list = [a for a in arrs if isinstance(a, mx.array)]
        if not dep_list:
            return
        extra = list(dep_list)
        if self._lease.admitted and self._lease.pages:
            self._pool.append_lease_extra_deps(
                self.layer_idx, self._lease, dep_list
            )
            if self._lease.single_run:
                rv = object.__getattribute__(self, "_run_views")
                if rv is not None:
                    extra = [a for a in rv if isinstance(a, mx.array)] + extra
                self._clear_run_views()
        if self.stage_k is not None:
            for f in _SIDE_FIELDS:
                a = getattr(self, f, None)
                if isinstance(a, mx.array):
                    setattr(self, f, mx.depends(a, extra))
        object.__getattribute__(self, "_extra_deps").extend(extra)

    def _allocated(self) -> bool:
        return self.stage_k is not None

    @property
    def head_dim(self) -> int:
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

    def _bind_records_if_needed(self, h: int, d: int) -> None:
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
                raise ValueError(
                    f"[kvarn] layer {self.layer_idx} bound streams incompatible "
                    f"with heads={h}, head_dim={d}, bits=({self.k_bits},{self.v_bits})"
                )
            return
        if self._lease.no_grow > 0:
            raise RuntimeError(
                "paged_no_grow violation: cannot bind kvarn layer inside "
                "droppable graph build"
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
            raise

    def _ensure_run_views(self) -> tuple[mx.array, ...]:
        lease = self._lease
        rv = object.__getattribute__(self, "_run_views")
        ver = object.__getattribute__(self, "_run_version")
        if rv is None or ver != lease.layout_version:
            rv = self._pool.run_views_for_layer(lease, self.layer_idx)
            if len(rv) != 4:
                raise RuntimeError(
                    f"PagedKVarNKVCache expected 4 stream views, got {len(rv)}"
                )
            object.__setattr__(self, "_run_views", rv)
            object.__setattr__(self, "_run_version", lease.layout_version)
        return rv

    def single_run_record_views(
        self,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array] | None:
        """Zero-copy (codes_k, axes_k_5d, codes_v, axes_v_5d) slab views when
        this row's sealed records occupy one contiguous run in ``kvarn_pool``."""
        if (
            self.n_sealed <= 0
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

    def _ensure_records_admitted(self, cur_stream: Any) -> None:
        """Admit a pending KVarN records span on first touch even when this
        step does not cross a 128-token seal boundary."""
        if self.n_sealed <= 0:
            return
        lease = self._lease
        if lease.admitted:
            return
        self._bind_records_if_needed(int(self.stage_k.shape[1]), self.head_dim)
        need_tok = self.n_sealed * GROUP
        try:
            self._pool.admit_lease(lease, need_tok, stream=cur_stream)
        except PagePoolContextLimitError as exc:
            if lease.no_grow > 0:
                raise PagePoolContextLimitError(
                    f"paged_no_grow violation: {exc}"
                ) from None
            raise
        except (PagePoolOutOfMemoryError, ValueError):
            if lease.no_grow > 0:
                raise RuntimeError(
                    "paged_no_grow violation: cannot admit KVarN records inside "
                    "droppable graph build"
                ) from None
            raise

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        try:
            self._check_kv(keys, values)
        except ValueError:
            if (
                keys.ndim == 4
                and values.ndim == 4
                and int(keys.shape[0]) == 1
                and int(values.shape[0]) == 1
                and keys.shape == values.shape
                and keys.dtype == values.dtype
                and self._pool.layer_streams(self.layer_idx) is None
            ):
                self._pool.refuse_layer(self.layer_idx)
            raise
        if int(keys.shape[0]) != 1:
            raise ValueError(
                f"[kvarn] PagedKVarNKVCache is single-stream (B=1), got B={keys.shape[0]}."
            )
        h = int(keys.shape[1])
        d = int(keys.shape[-1])
        if self._allocated() and int(self.stage_k.shape[1]) != h:
            raise RuntimeError("[kvarn] cache head count changed mid-stream.")

        cur_stream = mx.default_stream(mx.default_device())
        self._ensure_records_admitted(cur_stream)
        t = int(keys.shape[2])
        old_g = int(self.n_sealed)
        new_g = max(0, self.offset + t - self.sink_cap) // GROUP
        if new_g > old_g:
            self._bind_records_if_needed(h, d)
            self._ensure_lease_capacity(old_g, new_g, cur_stream)

        if not self._allocated():
            self._alloc_side_buffers(h, d)
            sdeps = object.__getattribute__(self, "_split_deps")
            if sdeps:
                sd_list = list(sdeps)
                self.stage_k = mx.depends(self.stage_k, sd_list)
                self.stage_v = mx.depends(self.stage_v, sd_list)
                sdeps.clear()
        if t > 0:
            extra = self._pop_extra_deps()
            if extra:
                keys = mx.depends(keys, extra)
                values = mx.depends(values, extra)

        views = self._ingest(keys, values)
        self.offset += t
        return views

    def _ensure_lease_capacity(
        self, old_g: int, new_g: int, cur_stream: Any
    ) -> None:
        pool = self._pool
        lease = self._lease
        prev_tok = int(old_g) * GROUP
        new_tok = int(new_g) * GROUP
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
        except PagePoolContextLimitError as exc:
            if lease.no_grow > 0:
                raise PagePoolContextLimitError(
                    f"paged_no_grow violation: {exc}"
                ) from None
            raise
        except (PagePoolOutOfMemoryError, ValueError):
            if lease.no_grow > 0:
                raise RuntimeError(
                    "paged_no_grow violation: cannot grow kvarn_pool inside "
                    "droppable graph build"
                ) from None
            raise

    def _seal(self, rk_block: mx.array, rv_block: mx.array) -> None:
        """Quantize complete 128-token rotated groups and write into kvarn_pool."""
        m = int(rk_block.shape[2]) // GROUP
        if m <= 0:
            return
        h = int(rk_block.shape[1])
        d = int(rk_block.shape[3])
        self._bind_records_if_needed(h, d)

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
        self._ensure_lease_capacity(g, g + m, cur_stream)

        xs = [ck, ak_flat, cv, av_flat]
        if lease.single_run:
            views = self._ensure_run_views()
            sdeps = object.__getattribute__(self, "_split_deps")
            if sdeps:
                deps = list(sdeps)
                xs = [mx.depends(x, deps) for x in xs]
                if self.stage_k is not None:
                    self.stage_k = mx.depends(self.stage_k, deps)
                sdeps.clear()
            kq_m = pool._kq
            new_views = tuple(
                kq_m.kv_append_strided(views[i], xs[i], g) for i in range(4)
            )
            object.__setattr__(self, "_run_views", new_views)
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
            object.__setattr__(self, "_split_deps", list(res))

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
                parts.append(_dequant_head(codes, axes, bits, side, d, dtype))
            if self.live_len:
                s0 = self.sink_cap
                parts.append(stage[:, :, s0 : s0 + self.live_len].astype(dtype))
            outs.append(mx.concatenate(parts, axis=2) if len(parts) > 1 else parts[0])
        return outs[0], outs[1]

    def trim(self, n: int) -> int:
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

    # ---- Accounting ---------------------------------------------------------

    @property
    def side_nbytes(self) -> int:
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

    def memory_profile(self, token_count: int = 0) -> Any:
        del token_count
        return None

    def admit_bytes(self) -> tuple[float, int, float]:
        if not self._allocated():
            return 0.0, 0, 0.0
        bpt = self._pool.layer_bytes_per_token(self.layer_idx)
        return bpt, int(self.offset), float(self.side_nbytes)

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
        if not self._allocated() or self.offset <= 0:
            return None
        cur_stream = mx.default_stream(mx.default_device())
        rec_span: PageSpan | None = None
        was_retired = bool(self._lease.retired)
        if self.n_sealed > 0:
            if shared_records_span is not None:
                shared_records_span.add_holder_ref()
                rec_span = shared_records_span
            else:
                self._ensure_records_admitted(cur_stream)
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
        meta = LayerCacheMeta.merge(
            object.__getattribute__(self, "_layer_meta"),
            LayerCacheMeta.from_cache(self),
        )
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
            **meta.span_kwargs(),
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
        self._apply_span_meta(kspan)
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
            # Reverse-order mixed L0 restore: scatter into this layer instead
            # of resetting the shared lease.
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
                    if sib is not None and hasattr(sib, "n_sealed"):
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
                    if sib is not None and sib is not self and hasattr(sib, "n_sealed"):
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
                extra = self._pop_extra_deps()
                if extra:
                    sk = mx.depends(sk, extra)
                    sv = mx.depends(sv, extra)
                    hk = mx.depends(hk, extra)
                    hv = mx.depends(hv, extra)
                    tk = mx.depends(tk, extra)
                    tv = mx.depends(tv, extra)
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
        pool = self._pool
        lease = self._lease
        other_sib_populated = any(
            (sib := ref()) is not None
            and sib is not self
            and (
                int(getattr(sib, "offset", 0)) > 0
                or int(getattr(sib, "n_sealed", 0)) > 0
            )
            for ref in list(lease._layers)
        ) or lease.has_other_populated_batch_owner(self)
        has_later_sib_pop = any(
            (sib := ref()) is not None
            and sib is not self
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
                if sib is not None and hasattr(sib, "n_sealed"):
                    _reset_kvarn_sibling(sib)
            pool._release_lease_now(lease)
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
            self._bind_records_if_needed(h, d)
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
        extra = self._pop_extra_deps()
        if extra:
            self.stage_k = mx.depends(self.stage_k, extra)
            self.stage_v = mx.depends(self.stage_v, extra)
            self.horizon_k = mx.depends(self.horizon_k, extra)
            self.horizon_v = mx.depends(self.horizon_v, extra)
            self.tail_k = mx.depends(self.tail_k, extra)
            self.tail_v = mx.depends(self.tail_v, extra)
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
        if extra:
            if lease.single_run:
                xs = [mx.depends(x, extra) for x in xs]
            else:
                xs[0] = mx.depends(xs[0], extra)
        if lease.single_run:
            views = self._ensure_run_views()
            sdeps = object.__getattribute__(self, "_split_deps")
            if sdeps:
                deps = list(sdeps)
                xs = [mx.depends(x, deps) for x in xs]
                if self.stage_k is not None:
                    self.stage_k = mx.depends(self.stage_k, deps)
                sdeps.clear()
            kq_m = pool._kq
            new_views = tuple(
                kq_m.kv_append_strided(views[i], xs[i], 0) for i in range(4)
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
        pool.note_layer_appended(
            lease,
            rec_tok,
            prev_offset=0,
            stream=cur_stream,
            layer_idx=self.layer_idx,
        )
        lease.committed = max(lease.committed, rec_tok)

    def capture_l0_span(self) -> KVarNPageSpan | None:
        if not self._allocated() or self.offset <= 0:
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
        if len(prefix_lens) != 1 or int(r0.offset) != int(prefix_lens[0]):
            return None
        return PagedBatchKVarNKVCache.merge([r0])

    def _detached_dense_copy(
        self,
        *,
        override_span: PageSpan | None = None,
        override_len: int = 0,
    ) -> KVarNKVCache:
        if not self._allocated():
            out_empty = self._finalize_dense_copy(
                KVarNKVCache(
                    k_bits=self.k_bits,
                    v_bits=self.v_bits,
                    tail_tokens=self.tail_cap,
                    sink_tokens=self.sink_cap,
                )
            )
            return self._attach_pending_deps_to_dense(out_empty)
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
        out = self._finalize_dense_copy(
            KVarNKVCache.from_state(state, self.meta_state)
        )
        self._attach_pending_deps_to_dense(out, eval_now=False)
        mx.async_eval(*(getattr(out, f) for f in out._STATE_FIELDS))
        return out

    @property
    def state(self):
        return self._detached_dense_copy().state

    @state.setter
    def state(self, v):
        raise TypeError("direct state assignment is forbidden on PagedKVarNKVCache")

    @property
    def meta_state(self):
        return KVarNKVCache.meta_state.fget(self)

    @meta_state.setter
    def meta_state(self, v):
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


class PagedBatchKVarNKVCache(PagedBatchBase, BatchKVarNKVCache):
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
        template: Any = None,
        sources: Sequence[Any] = (),
    ) -> None:
        BatchKVarNKVCache.__init__(
            self,
            left_padding,
            k_bits=k_bits,
            v_bits=v_bits,
            tail_tokens=tail_tokens,
            sink_tokens=sink_tokens,
        )
        self._init_batch_base(
            pool, layer_idx, template=template, sources=sources
        )
        self.leases: list[RowLease] = list(leases)
        if len(self.leases) != len(self._pads):
            raise ValueError(
                f"PagedBatchKVarNKVCache leases ({len(self.leases)}) != "
                f"left_padding ({len(self._pads)})"
            )
        self._run_views: tuple[mx.array, ...] | None = None
        self._run_version: int = -1
        for lease in self.leases:
            lease.register_batch_owner(self)

    @property
    def batch_size(self) -> int:
        return len(self.ends)

    def _invalidate_run_view(self) -> None:
        self._run_views = None
        self._run_version = -1

    def _allocated(self) -> bool:
        return self.stage_k is not None

    @property
    def head_dim(self) -> int:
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

    def _bind_records_if_needed(self, h: int, d: int) -> None:
        pool = self.pool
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
                raise ValueError(
                    f"[kvarn] batch layer {self.layer_idx} bound streams "
                    f"incompatible with heads={h}, head_dim={d}, "
                    f"bits=({self.k_bits},{self.v_bits})"
                )
            return
        if any(ls.no_grow > 0 for ls in self.leases):
            raise RuntimeError(
                "paged_no_grow violation: cannot bind kvarn layer inside "
                "droppable graph build"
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
            raise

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

    def _ensure_all_pending_admitted(self, cur_stream: Any) -> None:
        if not self._allocated():
            return
        h = int(self.stage_k.shape[1])
        d = self.head_dim
        for b, lease in enumerate(self.leases):
            g = self.n_sealed_row(b)
            if g > 0 and not lease.admitted:
                self._bind_records_if_needed(h, d)
                try:
                    self.pool.admit_lease(lease, g * GROUP, stream=cur_stream)
                except PagePoolContextLimitError as exc:
                    if any(ls.no_grow > 0 for ls in self.leases):
                        raise PagePoolContextLimitError(
                            f"paged_no_grow violation: {exc}"
                        ) from None
                    raise
                except (PagePoolOutOfMemoryError, ValueError):
                    if any(ls.no_grow > 0 for ls in self.leases):
                        raise RuntimeError(
                            "paged_no_grow violation: cannot admit kvarn_pool "
                            "inside droppable graph build"
                        ) from None
                    raise

    def _all_pending_deps(self) -> list[mx.array]:
        rv = self._run_views or ()
        return [
            a
            for a in (*rv, *self._extra_deps, *self._batch_deps)
            if isinstance(a, mx.array)
        ]

    def _drain_pending_batch_deps(
        self, *, include_run_views: bool = False
    ) -> list[mx.array]:
        rv = (self._run_views or ()) if include_run_views else ()
        deps = [
            a
            for a in (*rv, *self._extra_deps, *self._batch_deps)
            if isinstance(a, mx.array)
        ]
        self._extra_deps.clear()
        self._batch_deps.clear()
        if include_run_views:
            self._invalidate_run_view()
        return deps

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        try:
            self._check_kv(keys, values)
        except ValueError:
            if (
                keys.ndim == 4
                and values.ndim == 4
                and int(keys.shape[0]) == len(self.ends)
                and keys.shape == values.shape
                and keys.dtype == values.dtype
                and self.pool.layer_streams(self.layer_idx) is None
            ):
                self.pool.refuse_layer(self.layer_idx)
            raise
        if int(keys.shape[0]) != len(self.ends):
            raise ValueError(
                f"[kvarn] batch size {keys.shape[0]} does not match "
                f"left_padding ({len(self.ends)} rows)."
            )
        if (
            self._allocated()
            and int(self.stage_k.shape[1]) != int(keys.shape[1])
            and self._pos
        ):
            raise RuntimeError("[kvarn] cache head count changed mid-stream.")
        cur_stream = mx.default_stream(mx.default_device())
        self._ensure_all_pending_admitted(cur_stream)
        t = int(keys.shape[2])
        h = int(keys.shape[1])
        d = int(keys.shape[-1])
        pre_seals = [
            (
                b,
                self.n_sealed_row(b),
                max(0, self.ends[b] + t - self.sink_cap) // GROUP,
            )
            for b in range(len(self.ends))
        ]
        if any(ng > og for _, og, ng in pre_seals):
            self._bind_records_if_needed(h, d)
            try:
                for b, og, ng in pre_seals:
                    if ng > og:
                        self._ensure_lease_capacity(b, og, ng, cur_stream)
            except PagePoolContextLimitError as exc:
                if any(ls.no_grow > 0 for ls in self.leases):
                    raise PagePoolContextLimitError(
                        f"paged_no_grow violation: {exc}"
                    ) from None
                raise
            except (PagePoolOutOfMemoryError, ValueError):
                if any(ls.no_grow > 0 for ls in self.leases):
                    raise RuntimeError(
                        "paged_no_grow violation: cannot grow kvarn_pool "
                        "inside droppable graph build"
                    ) from None
                raise
        newly_alloc = not self._allocated() or int(self.stage_k.shape[1]) != h
        if newly_alloc:
            self._alloc(int(keys.shape[0]), h, d)
        if newly_alloc or t > 0:
            deps = self._drain_pending_batch_deps()
            if deps:
                if newly_alloc:
                    self.stage_k = mx.depends(self.stage_k, deps)
                    self.stage_v = mx.depends(self.stage_v, deps)
                if t > 0:
                    keys = mx.depends(keys, deps)
                    values = mx.depends(values, deps)
        views = self._ingest(keys, values)
        self.ends = [e + t for e in self.ends]
        self._idx += t
        self._touch()
        return views

    def _seal_all(self, g: int, rk_block: mx.array, rv_block: mx.array) -> None:
        m = int(rk_block.shape[2]) // GROUP
        if m <= 0:
            return
        b_size = len(self.ends)
        h = int(rk_block.shape[1])
        d = int(rk_block.shape[3])
        self._bind_records_if_needed(h, d)
        ck, ak = _quantize_head(rk_block, self.k_bits, "k")
        cv, av = _quantize_head(rv_block, self.v_bits, "v")
        ak_flat = _flatten_axes(ak)
        av_flat = _flatten_axes(av)
        cur_stream = mx.default_stream(mx.default_device())
        try:
            for b in range(b_size):
                self._ensure_lease_capacity(b, g, g + m, cur_stream)
        except PagePoolContextLimitError as exc:
            if any(ls.no_grow > 0 for ls in self.leases):
                raise PagePoolContextLimitError(
                    f"paged_no_grow violation: {exc}"
                ) from None
            raise
        except (PagePoolOutOfMemoryError, ValueError):
            if any(ls.no_grow > 0 for ls in self.leases):
                raise RuntimeError(
                    "paged_no_grow violation: cannot grow kvarn_pool "
                    "inside droppable graph build"
                ) from None
            raise

        xs = [ck, ak_flat, cv, av_flat]
        if b_size == 1 and self.leases[0].single_run:
            views = self._ensure_single_run_views()
            deps = self._drain_pending_batch_deps()
            if deps:
                xs = [mx.depends(x, deps) for x in xs]
                if self.stage_k is not None:
                    self.stage_k = mx.depends(self.stage_k, deps)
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
            deps = self._drain_pending_batch_deps(include_run_views=True)
            if deps:
                xs[0] = mx.depends(xs[0], deps)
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
        if not rows:
            return
        h = int(blk_k.shape[1])
        d = int(blk_k.shape[3])
        self._bind_records_if_needed(h, d)
        self._ensure_horizon()
        ck, ak = _quantize_head(blk_k, self.k_bits, "k")
        cv, av = _quantize_head(blk_v, self.v_bits, "v")
        ak_flat = _flatten_axes(ak)
        av_flat = _flatten_axes(av)
        cur_stream = mx.default_stream(mx.default_device())
        try:
            for b, g_b in zip(rows, groups):
                self._ensure_lease_capacity(b, g_b, g_b + 1, cur_stream)
        except PagePoolContextLimitError as exc:
            if any(ls.no_grow > 0 for ls in self.leases):
                raise PagePoolContextLimitError(
                    f"paged_no_grow violation: {exc}"
                ) from None
            raise
        except (PagePoolOutOfMemoryError, ValueError):
            if any(ls.no_grow > 0 for ls in self.leases):
                raise RuntimeError(
                    "paged_no_grow violation: cannot grow kvarn_pool "
                    "inside droppable graph build"
                ) from None
            raise

        xs = [ck, ak_flat, cv, av_flat]
        deps = self._drain_pending_batch_deps(include_run_views=True)
        if deps:
            xs[0] = mx.depends(xs[0], deps)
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
        r_mx = mx.array(rows, dtype=mx.int32)
        self.horizon_k[r_mx] = blk_k
        self.horizon_v[r_mx] = blk_v
        for b in rows:
            self.horizon_valid[b] = True

    def _materialize_row(self, b: int, dtype: mx.Dtype = mx.float16):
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

    def commit(self, *, stream: Any = None) -> None:
        for lease in self.leases:
            self.pool.commit_lease(lease, stream=stream)

    def commit_rows(self, *, stream: Any = None) -> None:
        self.commit(stream=stream)

    def release(self) -> None:
        self._batch_deps.clear()
        self._extra_deps.clear()
        for lease in self.leases:
            lease.unregister_batch_owner(self)
            lease.release()
        self.leases = []
        self._invalidate_run_view()

    def filter(self, batch_indices) -> None:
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
        prev_rv = [
            a for a in (self._run_views or ()) if isinstance(a, mx.array)
        ]
        self._invalidate_run_view()
        if not idx:
            self._batch_deps.clear()
            self._extra_deps.clear()
            for f in _SIDE_FIELDS:
                setattr(self, f, None)
            self._idx = 0
            self._right_padding = None
            self._reset_rows([])
            return
        if prev_rv:
            self._batch_deps.extend(prev_rv)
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
        if self.stage_k is not None:
            deps = self._all_pending_deps()
            if deps:
                for f in _SIDE_FIELDS:
                    a = getattr(self, f, None)
                    if isinstance(a, mx.array):
                        setattr(self, f, mx.depends(a, deps))
        self._set_pads(pads)

    def _compatible_paged(self, other: Any) -> bool:
        return (
            isinstance(other, PagedBatchKVarNKVCache)
            and other.pool is self.pool
            and other.layer_idx == self.layer_idx
            and (self.k_bits, self.v_bits, self.sink_cap, self.tail_cap)
            == (other.k_bits, other.v_bits, other.sink_cap, other.tail_cap)
        )

    def extend(self, other: Any) -> None:
        if isinstance(other, PagedKVarNKVCache):
            if (
                other.pool is not self.pool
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
        self._merge_partner_meta(other)

        def _adopt_pending_deps(extra: Sequence[mx.array] = ()) -> None:
            od = [
                *extra,
                *other._drain_pending_batch_deps(include_run_views=True),
            ]
            if od:
                if self.stage_k is not None:
                    for f in _SIDE_FIELDS:
                        a = getattr(self, f, None)
                        if isinstance(a, mx.array):
                            setattr(self, f, mx.depends(a, od))
                self._batch_deps.extend(od)

        if not self._pads:
            self_deps = self._drain_pending_batch_deps(include_run_views=True)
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
            _adopt_pending_deps(self_deps)
            return
        target = max(self._idx, other._idx)
        pads = [p + target - self._idx for p in self._pads] + [
            p + target - other._idx for p in other._pads
        ]
        if not self._allocated() and not other._allocated():
            self_deps = self._drain_pending_batch_deps(include_run_views=True)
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
            _adopt_pending_deps(self_deps)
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
        self_deps = self._drain_pending_batch_deps(include_run_views=True)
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
        _adopt_pending_deps(self_deps)

    def row_cache(self, idx: int) -> Any:
        """Zero-copy single-row PagedKVarNKVCache view sharing ``self.leases[idx]``
        (with copied fixed side buffers) when ``starts[idx] == 0``, or dense
        ``extract(idx)`` on shifted rows."""
        i = int(idx)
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
            template=self,
        )
        pending = self._all_pending_deps()
        if e <= 0 or not self._allocated():
            if pending:
                rc.note_extra_deps(pending)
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
        if pending:
            rc.note_extra_deps(pending)
            sides = [
                getattr(rc, f)
                for f in _SIDE_FIELDS
                if isinstance(getattr(rc, f, None), mx.array)
            ]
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
        s, e = self.starts[idx], self.ends[idx]
        out = copy_template_flags(
            KVarNKVCache(
                k_bits=self.k_bits,
                v_bits=self.v_bits,
                tail_tokens=self.tail_cap,
                sink_tokens=self.sink_cap,
            ),
            self,
        )
        pending = self._all_pending_deps()
        if e - s <= 0:
            attach_or_eval_deps(out, pending)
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
            attach_or_eval_deps(out, pending, eval_now=False)
            mx.async_eval(*(getattr(out, f) for f in out._STATE_FIELDS))
            return out
        rk, rv = self._raw_row(idx)
        out.update_and_fetch(rk[:, :, s:], rv[:, :, s:])
        attach_or_eval_deps(out, pending, eval_now=False)
        if out._allocated():
            mx.async_eval(*(getattr(out, f) for f in out._STATE_FIELDS))
        return out

    def to_dense_batch(self) -> BatchKVarNKVCache:
        out = self._finalize_dense_batch(
            BatchKVarNKVCache(
                list(self._pads),
                k_bits=self.k_bits,
                v_bits=self.v_bits,
                tail_tokens=self.tail_cap,
                sink_tokens=self.sink_cap,
            )
        )
        pending = self._all_pending_deps()
        if not self._allocated():
            out.starts = list(self.starts)
            out.ends = list(self.ends)
            out.tail_ends = list(self.tail_ends)
            out.horizon_valid = list(self.horizon_valid)
            out._idx = int(self._idx)
            out._set_pads(list(self._pads))
            attach_or_eval_deps(out, pending)
            return out
        b_size = len(self.ends)
        h = int(self.stage_k.shape[1])
        d = self.head_dim
        slices = d // GROUP
        row_g = [self.n_sealed_row(b) for b in range(b_size)]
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
        if pending:
            attach_or_eval_deps(out, pending, eval_now=False)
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
        from gmlx.cache.paged_kv import kq_has_paged_kvarn_ops

        first = caches[0]
        if (
            len(caches) == 1
            and type(first) is cls
            and first.pool.supports_paged_view
            and kq_has_paged_kvarn_ops(first.pool._kq)
        ):
            return first
        pending_deps: list[mx.array] = []
        dep_sources: list[tuple[Any, str]] = []
        run_view_sources: list[Any] = []
        for c in caches:
            if isinstance(c, PagedKVarNKVCache):
                rv = object.__getattribute__(c, "_run_views")
                if rv is not None:
                    pending_deps.extend(
                        a for a in rv if isinstance(a, mx.array)
                    )
                    run_view_sources.append(c)
                ed = object.__getattribute__(c, "_extra_deps")
                if ed:
                    pending_deps.extend(a for a in ed if isinstance(a, mx.array))
                    dep_sources.append((c, "_extra_deps"))
                sd = object.__getattribute__(c, "_split_deps")
                if sd:
                    pending_deps.extend(a for a in sd if isinstance(a, mx.array))
                    dep_sources.append((c, "_split_deps"))
            elif isinstance(c, PagedBatchKVarNKVCache):
                if c._run_views is not None:
                    pending_deps.extend(
                        a for a in c._run_views if isinstance(a, mx.array)
                    )
                    run_view_sources.append(c)
                if c._batch_deps:
                    pending_deps.extend(
                        a for a in c._batch_deps if isinstance(a, mx.array)
                    )
                    dep_sources.append((c, "_batch_deps"))
                if c._extra_deps:
                    pending_deps.extend(
                        a for a in c._extra_deps if isinstance(a, mx.array)
                    )
                    dep_sources.append((c, "_extra_deps"))

        def _clear_collected_deps() -> None:
            for src_obj, attr in dep_sources:
                getattr(src_obj, attr).clear()
            for src_obj in run_view_sources:
                src_obj._invalidate_run_view()

        if (
            not isinstance(first, PagedKVarNKVCache)
            or not first.pool.supports_paged_view
            or not kq_has_paged_kvarn_ops(first.pool._kq)
            or any(
                not isinstance(c, PagedKVarNKVCache)
                or c.pool is not first.pool
                or c.layer_idx != first.layer_idx
                or (c.k_bits, c.v_bits, c.sink_cap, c.tail_cap)
                != (first.k_bits, first.v_bits, first.sink_cap, first.tail_cap)
                for c in caches
            )
        ):
            dense_rows: list[Any] = []
            for c in caches:
                if isinstance(c, PagedBatchKVarNKVCache):
                    dense_rows.extend(c.extract(i) for i in range(len(c.leases)))
                elif isinstance(c, BatchKVarNKVCache):
                    dense_rows.extend(c.extract(i) for i in range(len(c.ends)))
                elif isinstance(c, PagedKVarNKVCache):
                    dense_rows.append(c._detached_dense_copy())
                else:
                    dense_rows.append(c)
            merged = BatchKVarNKVCache.merge(dense_rows)
            if pending_deps:
                attach_or_eval_deps(merged, pending_deps)
            merge_template_flags(merged, *caches)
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
            sources=caches,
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
        if pending_deps:
            if out.stage_k is not None:
                for f in _SIDE_FIELDS:
                    a = getattr(out, f, None)
                    if isinstance(a, mx.array):
                        setattr(out, f, mx.depends(a, pending_deps))
            out._batch_deps.extend(pending_deps)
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
        out: list[mx.array] = []
        for f in _SIDE_FIELDS:
            a = getattr(self, f, None)
            if isinstance(a, mx.array):
                out.append(a)
        if self._run_views is not None:
            out.extend(a for a in self._run_views if isinstance(a, mx.array))
        out.extend(a for a in self._extra_deps if isinstance(a, mx.array))
        out.extend(a for a in self._batch_deps if isinstance(a, mx.array))
        return out

    def lazy_arrays(self) -> list[mx.array]:
        return self.pool_eval_arrays()

    @property
    def side_nbytes(self) -> int:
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
        if not self._allocated():
            return 0
        bpt = self.pool.layer_bytes_per_token(self.layer_idx)
        rec_b = sum(
            int(round(self.n_sealed_row(b) * GROUP * bpt))
            for b in range(len(self.ends))
        )
        return self.side_nbytes + rec_b

    def admit_bytes(self) -> tuple[float, int, float]:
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
        return self.to_dense_batch().state

    @state.setter
    def state(self, v):
        raise TypeError(
            "direct state assignment is forbidden on PagedBatchKVarNKVCache"
        )

    @property
    def meta_state(self):
        return BatchKVarNKVCache.meta_state.fget(self)

    @meta_state.setter
    def meta_state(self, v):
        raise TypeError(
            "direct meta_state assignment is forbidden on PagedBatchKVarNKVCache"
        )

    def note_extra_deps(self, arrs: Sequence[mx.array]) -> None:
        dep_list = [a for a in arrs if isinstance(a, mx.array)]
        if not dep_list:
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
            for f in _SIDE_FIELDS:
                a = getattr(self, f, None)
                if isinstance(a, mx.array):
                    setattr(self, f, mx.depends(a, extra))
        self._batch_deps.extend(extra)
