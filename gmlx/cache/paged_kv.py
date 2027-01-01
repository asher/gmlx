"""PagedKVCache: single-row paged attention cache backed by PagePool.

Subclasses KVCache to preserve _BaseCache signatures and is_plain_kv_cache()
compatibility while storing K and V rows in a per-model PagePool. Single-run
rows append in place via kq.kv_append_strided and expose zero-copy slab views;
split rows fall back to kv_pool_scatter / kv_pool_gather when pool SDPA ops do not cover the layer.
"""

from __future__ import annotations

import contextlib
import logging
import math
import sys
from typing import Any, Iterator, Sequence

import mlx.core as mx

from gmlx.cache.kv_cache import (
    BatchRotatingKVCache,
    BufferedRotatingKVCache,
    KVCache,
    QuantizedKVCache,
    RotatingKVCache,
    _BaseCache,
    _cascade_extend,
    _cascade_filter,
    _cascade_merge,
    create_causal_mask,
    is_plain_kv_cache,
)
from gmlx.cache.page_pool import (
    SMALL_PAGE_SIZE,
    KVarNPageSpan as KVarNPageSpan,
    LayerPageSpan,
    PagePool,
    PagePoolContextLimitError,
    PagePoolOutOfMemoryError,
    PageSpan,
    RowLease,
    choose_page_size,
    iter_pools,
    owned_copy,
    paged_dense_enabled,
    paged_kv8_enabled,
    paged_kvarn_enabled,
    paged_latent_enabled,
    paged_qsa_enabled,
    paged_window_enabled,
)

from gmlx.cache.paged_base import (
    PagedCacheBase,
    PagedRowBatchBase,
    attach_or_eval_deps,
    copy_template_flags as _copy_template_flags,
    effective_row_offset as _effective_row_offset,
    merge_template_flags,
    walk_paged_leases,
)

_log = logging.getLogger(__name__)


def _is_mla_refusal(
    keys: mx.array, values: mx.array, *, allow_latent: bool = False
) -> bool:
    """Detect unsupported non-4D / B != 1 layouts, or MLA latents (1-stream
    width-0 V or 1-head mismatched K/V widths) when ``allow_latent`` is False."""
    if keys.ndim != 4 or values.ndim != 4:
        return True
    if int(keys.shape[0]) != 1 or int(values.shape[0]) != 1:
        return True
    if int(keys.shape[1]) <= 0 or int(keys.shape[-1]) <= 0:
        return True
    if int(values.shape[-1]) == 0:
        return not bool(allow_latent)
    if int(keys.shape[-1]) != int(values.shape[-1]):
        return not (
            bool(allow_latent)
            and int(keys.shape[1]) == 1
            and int(values.shape[1]) == 1
        )
    return False


def is_uniform_affine_kv_quant_config(cfg: Any) -> bool:
    """True iff *cfg* describes a homogeneous integer-bit uniform affine KV
    quantization config (no TurboQuant, fractional bits, or split key/value
    overrides)."""
    if not isinstance(cfg, dict):
        return False
    scheme = cfg.get("scheme", "uniform")
    if scheme not in (None, "uniform"):
        return False
    key_scheme = cfg.get("key_scheme")
    val_scheme = cfg.get("value_scheme")
    if key_scheme not in (None, "uniform") or val_scheme not in (None, "uniform"):
        return False
    bits = cfg.get("bits")
    if bits is None or isinstance(bits, bool):
        return False
    try:
        bits_f = float(bits)
    except (TypeError, ValueError, OverflowError):
        return False
    if not math.isfinite(bits_f):
        return False
    bits_i = int(round(bits_f))
    if abs(bits_f - bits_i) > 1e-6 or bits_i <= 0:
        return False
    for split_key in ("key_bits", "value_bits"):
        sb = cfg.get(split_key)
        if sb is not None:
            if isinstance(sb, bool):
                return False
            try:
                sb_f = float(sb)
            except (TypeError, ValueError, OverflowError):
                return False
            if not math.isfinite(sb_f):
                return False
            if abs(sb_f - bits_i) > 1e-6:
                return False
    return True


def _parse_group_size(cfg: dict[str, Any]) -> int | None:
    raw = cfg.get("group_size", 64)
    if raw is None:
        return 64
    if isinstance(raw, bool):
        return None
    try:
        gs_f = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(gs_f):
        return None
    gs_i = int(round(gs_f))
    if abs(gs_f - gs_i) > 1e-6 or gs_i <= 0:
        return None
    return gs_i


def uniform_kv_quant_matches_pool(
    kv_quant_config: Any, pool_qcfg: Any
) -> bool:
    """True iff *kv_quant_config* matches *pool_qcfg* for a plain fp16 or
    homogeneous integer-bit uniform affine PagePool."""
    if kv_quant_config is None:
        return pool_qcfg is None
    if not is_uniform_affine_kv_quant_config(kv_quant_config):
        return False
    if not is_uniform_affine_kv_quant_config(pool_qcfg):
        return False
    if pool_qcfg.get("scheme") != "uniform":
        return False
    pool_gs = _parse_group_size(pool_qcfg)
    cfg_gs = _parse_group_size(kv_quant_config)
    if pool_gs is None or cfg_gs is None:
        return False
    return (
        int(round(float(pool_qcfg["bits"])))
        == int(round(float(kv_quant_config["bits"])))
        and pool_gs == cfg_gs
    )


class PagedKVCache(PagedCacheBase, KVCache):
    """Single-row paged KV cache sharing a RowLease with sibling layers."""

    is_plain_kv = True
    _kv_routed = False
    _kv_grid = False
    layer_idx: int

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
        object.__setattr__(self, "_run_k", None)
        object.__setattr__(self, "_run_v", None)
        object.__setattr__(self, "_v_dtype", None)
        object.__setattr__(self, "_v_heads", None)
        self._init_paged_base(pool, lease, layer_idx, template=template)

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

    def _run_view_arrays(self) -> tuple[mx.array, ...]:
        rk = object.__getattribute__(self, "_run_k")
        rv = object.__getattribute__(self, "_run_v")
        return tuple(a for a in (rk, rv) if isinstance(a, mx.array))

    def _clear_run_views(self) -> None:
        object.__setattr__(self, "_run_k", None)
        object.__setattr__(self, "_run_v", None)
        object.__setattr__(self, "_run_version", -1)

    def _cursor_extra_state(self) -> dict[str, Any]:
        return {
            "run_k": object.__getattribute__(self, "_run_k"),
            "run_v": object.__getattribute__(self, "_run_v"),
        }

    def _restore_cursor_extra_state(self, snap: dict[str, Any]) -> None:
        object.__setattr__(self, "_run_k", snap.get("run_k"))
        object.__setattr__(self, "_run_v", snap.get("run_v"))

    def _new_dense_copy(self) -> KVCache:
        return KVCache()

    def _empty_v_for(self, k: mx.array) -> mx.array:
        v_dt = object.__getattribute__(self, "_v_dtype")
        v_h = object.__getattribute__(self, "_v_heads")
        return mx.zeros(
            (
                int(k.shape[0]),
                int(v_h) if v_h is not None else int(k.shape[1]),
                int(k.shape[2]),
                0,
            ),
            dtype=v_dt if v_dt is not None else k.dtype,
        )

    def _ensure_run_views(self) -> tuple[mx.array, mx.array | None]:
        lease: RowLease = self._lease
        streams = self._pool.layer_streams(self.layer_idx)
        is_single = streams is not None and len(streams) == 1
        rk = object.__getattribute__(self, "_run_k")
        rv = object.__getattribute__(self, "_run_v")
        ver = object.__getattribute__(self, "_run_version")
        if rk is None or ver != lease.layout_version or (not is_single and rv is None):
            views = self._pool.run_views_for_layer(lease, self.layer_idx)
            rk = views[0]
            rv = views[1] if len(views) > 1 else None
            object.__setattr__(self, "_run_k", rk)
            object.__setattr__(self, "_run_v", rv)
            object.__setattr__(self, "_run_version", lease.layout_version)
        return rk, rv

    def _bind_if_needed(self, keys: mx.array, values: mx.array) -> None:
        """Bind layer stream specs on first touch; raise ValueError on static
        layout incompatibility or PagePoolOutOfMemoryError on slab OOM."""
        pool: PagePool = self._pool
        allow_lat = bool(pool.allow_latent)
        existing = pool.layer_streams(self.layer_idx)
        if existing is not None:
            if len(existing) == 1:
                if not allow_lat or int(values.shape[-1]) != 0:
                    raise ValueError(
                        f"PagedKVCache layer {self.layer_idx} bound for 1-stream "
                        f"latent KV, incompatible with V shape {tuple(values.shape)}"
                    )
                if object.__getattribute__(self, "_v_dtype") is None:
                    object.__setattr__(self, "_v_dtype", values.dtype)
                    object.__setattr__(self, "_v_heads", int(values.shape[1]))
                return
            if len(existing) != 2 or int(values.shape[-1]) == 0:
                raise ValueError(
                    f"PagedKVCache layer {self.layer_idx} expected 2-stream KV, "
                    f"got {len(existing)} streams and V shape {tuple(values.shape)}"
                )
            return
        if self._lease.no_grow > 0:
            raise RuntimeError(
                "paged_no_grow violation: cannot bind layer inside "
                "droppable graph build"
            )
        if _is_mla_refusal(keys, values, allow_latent=allow_lat):
            if (
                keys.ndim == 4
                and values.ndim == 4
                and int(keys.shape[0]) == 1
                and int(values.shape[0]) == 1
            ):
                pool.refuse_layer(self.layer_idx)
            raise ValueError(
                f"PagedKVCache layer {self.layer_idx} incompatible with K "
                f"{tuple(keys.shape)} / V {tuple(values.shape)} "
                f"(allow_latent={allow_lat}); route to dense cache up front"
            )
        kq = pool._kq
        s_k = kq.KVStream(int(keys.shape[1]), int(keys.shape[3]), 1, keys.dtype)
        if int(values.shape[-1]) == 0:
            object.__setattr__(self, "_v_dtype", values.dtype)
            object.__setattr__(self, "_v_heads", int(values.shape[1]))
            bind_specs = [s_k]
        else:
            s_v = kq.KVStream(
                int(values.shape[1]), int(values.shape[3]), 1, values.dtype
            )
            bind_specs = [s_k, s_v]
        try:
            pool.bind_layer(self.layer_idx, bind_specs)
        except ValueError:
            if pool.layer_streams(self.layer_idx) is None:
                pool.refuse_layer(self.layer_idx)
            raise

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        self._bind_if_needed(keys, values)

        pool: PagePool = self._pool
        lease: RowLease = self._lease
        n = int(keys.shape[2])
        cur_stream = mx.default_stream(mx.default_device())
        prev = self._prepare_admit_and_grow(n, cur_stream=cur_stream)
        new_off = prev + n

        streams = pool.layer_streams(self.layer_idx)
        assert streams is not None
        is_single = len(streams) == 1
        extra = self._pop_extra_deps() if n > 0 else []
        k_in = keys if keys.dtype == streams[0].dtype else keys.astype(streams[0].dtype)
        if extra:
            k_in = mx.depends(k_in, extra)
        v_in = (
            None
            if is_single
            else (
                values
                if values.dtype == streams[1].dtype
                else values.astype(streams[1].dtype)
            )
        )
        if extra and v_in is not None and lease.single_run:
            v_in = mx.depends(v_in, extra)

        if lease.single_run:
            rk, rv = self._ensure_run_views()
            object.__getattribute__(self, "_split_deps").clear()
            kq = pool._kq
            rk = kq.kv_append_strided(rk, k_in, prev)
            if is_single:
                object.__setattr__(self, "_run_k", rk)
                object.__setattr__(self, "_run_v", None)
                pool.note_slab_write(
                    self.layer_idx,
                    lease.extent_id,
                    (rk,),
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
                k_ret = rk[..., :new_off, :]
                return k_ret, self._empty_v_for(k_ret)
            assert rv is not None and v_in is not None
            rv = kq.kv_append_strided(rv, v_in, prev)
            object.__setattr__(self, "_run_k", rk)
            object.__setattr__(self, "_run_v", rv)
            pool.note_slab_write(
                self.layer_idx,
                lease.extent_id,
                (rk, rv),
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
            return rk[..., :new_off, :], rv[..., :new_off, :]

        # Split-row path: use kv_pool_append + PagedKVView when pool SDPA
        # ops support this layer's shape/dtype AND the model supports PagedKVView
        # (zero gathers); otherwise use scatter + gather returning real arrays.
        can_view = (
            pool.supports_paged_view
            and kq_has_paged_batch_ops(pool._kq)
            and (pool.allow_latent or not getattr(self, "kv_quant_unsupported", False))
            and streams[0].dtype in (mx.float16, mx.bfloat16)
            and (
                (is_single and int(streams[0].width) in (64, 128, 256, 512, 576))
                or (
                    not is_single
                    and int(streams[0].width) in (64, 128, 256, 512)
                    and streams[0].width == streams[1].width
                    and streams[0].heads == streams[1].heads
                    and streams[1].dtype == streams[0].dtype
                )
            )
        )
        if can_view:
            from gmlx.cache.paged_sdpa import PagedKVView

            xs_in = [k_in] if is_single else [k_in, v_in]
            res = pool.append_leases_layer(
                [lease], self.layer_idx, xs_in, [prev], stream=cur_stream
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
            return PagedKVView(self, "k"), PagedKVView(self, "v")  # type: ignore[return-value]

        # Scatter + gather fallback (small test head dims, f32, asymmetric MLA,
        # or kq without pool SDPA ops).
        xs_sc = [k_in] if is_single else [k_in, v_in]
        res = pool.scatter_lease_layer(
            lease, self.layer_idx, xs_sc, prev, stream=cur_stream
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
        gathered = pool.gather_lease_layer(lease, self.layer_idx, 0, new_off)
        if is_single:
            return gathered[0], self._empty_v_for(gathered[0])
        return gathered[0], gathered[1]

    # ---- Properties & raising setters ---------------------------------------

    def _read_kv_pair(self) -> tuple[mx.array | None, mx.array | None]:
        off = int(object.__getattribute__(self, "_offset"))
        if off <= 0:
            return None, None
        streams = self._pool.layer_streams(self.layer_idx)
        if streams is None:
            return None, None
        is_single = len(streams) == 1
        lease: RowLease = self._lease
        if not lease.admitted:
            take = min(off, int(lease.pending_len))
            if take <= 0:
                return None, None
            if lease.pending_span is not None:
                gathered = self._pool.gather_pages_layer(
                    self.layer_idx, lease.pending_span.pages, 0, take
                )
            elif lease.pending_blocks is not None:
                gathered = self._pool.gather_blocks_layer(
                    self.layer_idx, lease.pending_blocks, take
                )
            else:
                return None, None
            if is_single or len(gathered) == 1:
                return gathered[0], self._empty_v_for(gathered[0])
            return gathered[0], gathered[1]
        if lease.single_run:
            rk, rv = self._ensure_run_views()
            k_out = rk[..., :off, :]
            if is_single:
                return k_out, self._empty_v_for(k_out)
            assert rv is not None
            return k_out, rv[..., :off, :]
        gathered = self._pool.gather_lease_layer(lease, self.layer_idx, 0, off)
        if is_single or len(gathered) == 1:
            return gathered[0], self._empty_v_for(gathered[0])
        return gathered[0], gathered[1]

    @property
    def keys(self) -> mx.array | None:
        return self._read_kv_pair()[0]

    @keys.setter
    def keys(self, value: Any) -> None:
        rk = object.__getattribute__(self, "_run_k")
        if rk is not None and value is rk:
            return
        raise TypeError("foreign keys assignment is forbidden on PagedKVCache")

    @property
    def values(self) -> mx.array | None:
        return self._read_kv_pair()[1]

    @values.setter
    def values(self, value: Any) -> None:
        rv = object.__getattribute__(self, "_run_v")
        if rv is not None and value is rv:
            return
        raise TypeError("foreign values assignment is forbidden on PagedKVCache")

    @property
    def state(self) -> tuple[mx.array | None, mx.array | None]:
        return self._read_kv_pair()

    @state.setter
    def state(self, value: Any) -> None:
        raise TypeError("direct state assignment is forbidden on PagedKVCache")

    def prefix_cache_reserve(self, min_capacity_tokens: int):
        del min_capacity_tokens
        return ()

    def prefix_cache_snapshot(self) -> dict[str, Any]:
        return self._detached_dense_copy().prefix_cache_snapshot()

    def prefix_cache_restore(self, snapshot: dict[str, Any]) -> None:
        state = snapshot.get("state")
        meta = snapshot.get("meta_state")
        if state is None or state[0] is None or state[1] is None:
            self.restore_dense_kv(None, None, 0)
            return
        k, v = state[0], state[1]
        if meta is not None and str(meta) != "":
            off = int(meta)
        else:
            off = int(k.shape[2])
        self.restore_dense_kv(k, v, off)

    # ---- L0 & APC span capture / restore ------------------------------------

    def capture_l0_span(self) -> LayerPageSpan | None:
        """Capture a LayerPageSpan sharing one PageSpan across sibling layers."""
        return self._capture_l0_span_core(kind="kv")

    def restore_l0_span(self, span_ref: Any) -> None:
        """Restore a LayerPageSpan or PageSpan as a pending warm hit."""
        self._apply_span_meta(span_ref)
        v_dt = object.__getattribute__(self, "_v_dtype")
        v_h = object.__getattribute__(self, "_v_heads")
        span = span_ref.span if isinstance(span_ref, LayerPageSpan) else span_ref
        if not isinstance(span, PageSpan) or span.pool is not self._pool:
            k, v, off = (
                span_ref.materialize_layer(
                    self.layer_idx, v_dtype=v_dt, v_heads=v_h
                )
                if isinstance(span_ref, PageSpan)
                else span_ref.materialize()
            )
            self.restore_dense_kv(k, v, off)
            return
        if self._is_reverse_order_l0_restore(span):
            k, v, off = (
                span_ref.materialize_layer(
                    self.layer_idx, v_dtype=v_dt, v_heads=v_h
                )
                if isinstance(span_ref, PageSpan)
                else span_ref.materialize()
            )
            self.restore_dense_kv(k, v, off)
            return
        self.set_pending_span(span, span.length)

    def set_pending_span(self, span: PageSpan, match_len: int) -> None:
        """Attach a zero-copy pending span hit to this unadmitted layer/lease."""
        self._set_pending_span_core(span, match_len)

    def set_pending_blocks(
        self, blocks: Sequence[Any], match_len: int
    ) -> None:
        """Attach zero-copy pending PagedBlockHandles to this unadmitted layer/lease."""
        self._set_pending_blocks_core(blocks, match_len)

    def restore_dense_kv(
        self, keys: mx.array | None, values: mx.array | None, offset: int
    ) -> None:
        """Restore dense K/V arrays into this layer (dense L0 / materialize fallback).

        Multi-layer restores must iterate in ascending layer order (0..L-1) so
        a reset triggered by a trimmed-to-0 layer runs before higher layers are
        populated rather than wiping them afterward.
        """
        off = int(offset)
        lease: RowLease = self._lease
        pool: PagePool = self._pool
        other_sib_populated = self._prepare_dense_restore_siblings()
        if off <= 0 or keys is None or values is None:
            object.__setattr__(self, "_offset", 0)
            return
        k_in = keys[..., :off, :]
        v_in = values[..., :off, :]
        if other_sib_populated and (
            lease.admitted
            or lease.pending_span is not None
            or lease.pending_blocks is not None
        ):
            cur_stream = mx.default_stream(mx.default_device())
            self._bind_if_needed(k_in, v_in)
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
            assert streams is not None and len(streams) in (1, 2)
            is_single = len(streams) == 1
            extra = self._pop_extra_deps()
            k_in = k_in if k_in.dtype == streams[0].dtype else k_in.astype(streams[0].dtype)
            if extra:
                k_in = mx.depends(k_in, extra)
            if is_single:
                if lease.single_run:
                    rk, _ = self._ensure_run_views()
                    rk_new = pool._kq.kv_append_strided(rk, k_in, 0)
                    object.__setattr__(self, "_run_k", rk_new)
                    object.__setattr__(self, "_run_v", None)
                    pool.note_slab_write(
                        self.layer_idx,
                        lease.extent_id,
                        (rk_new,),
                        lease_id=lease._holder_key,
                    )
                    mx.async_eval(rk_new)
                else:
                    res = pool.scatter_lease_layer(
                        lease, self.layer_idx, [k_in], 0, stream=cur_stream
                    )
                    object.__setattr__(self, "_split_deps", list(res))
                    mx.async_eval(*res)
            else:
                v_in = (
                    v_in
                    if v_in.dtype == streams[1].dtype
                    else v_in.astype(streams[1].dtype)
                )
                if lease.single_run:
                    if extra:
                        v_in = mx.depends(v_in, extra)
                    rk, rv = self._ensure_run_views()
                    assert rv is not None
                    kq = pool._kq
                    rk_new = kq.kv_append_strided(rk, k_in, 0)
                    rv_new = kq.kv_append_strided(rv, v_in, 0)
                    object.__setattr__(self, "_run_k", rk_new)
                    object.__setattr__(self, "_run_v", rv_new)
                    pool.note_slab_write(
                        self.layer_idx,
                        lease.extent_id,
                        (rk_new, rv_new),
                        lease_id=lease._holder_key,
                    )
                    mx.async_eval(rk_new, rv_new)
                else:
                    res = pool.scatter_lease_layer(
                        lease, self.layer_idx, [k_in, v_in], 0, stream=cur_stream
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
            return
        self.update_and_fetch(k_in, v_in)
        eval_arrs = self.pool_eval_arrays()
        if eval_arrs:
            mx.async_eval(*eval_arrs)
        lease.committed = max(lease.committed, off)

    # ---- Dense copy-out methods (submit-before-release via mx.async_eval) ---

    def _detached_dense_copy(self, *, eval_now: bool = True) -> KVCache:
        self.sync_pending_offset()
        out = self._finalize_dense_copy(self._new_dense_copy())
        k, v = self._read_kv_pair()
        off = self.offset
        if k is None or v is None or off <= 0:
            return self._attach_pending_deps_to_dense(out, eval_now=eval_now)
        kc = owned_copy(k)
        if int(v.shape[-1]) > 0:
            vc = owned_copy(v)
        else:
            vc = mx.zeros(v.shape, dtype=v.dtype)
        out.keys = kc
        out.values = vc
        out.offset = off
        self._attach_pending_deps_to_dense(out, eval_now=False)
        # Submit-before-release: ensure owned copy reads slab before any drain.
        if eval_now:
            if int(v.shape[-1]) > 0:
                mx.async_eval(out.keys, out.values)
            else:
                mx.async_eval(out.keys)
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
        dense_cls = type(cls())
        return dense_cls.from_state(copied, meta_state)

    @classmethod
    def merge(
        cls, caches: list[Any], prefix_lens: list[int] | None = None
    ) -> Any:
        """Join single-row paged caches into an unpadded PagedBatchKVCache
        (zero-copy) when kq batch pool ops are available and all rows share
        one PagePool and layer_idx, otherwise fall back to a dense
        BatchKVCache copy submitted via mx.async_eval."""
        if prefix_lens is not None:
            return caches[0].prefix_cache_merge(caches, prefix_lens) if caches else None
        if (
            caches
            and all(
                isinstance(c, PagedKVCache)
                and not getattr(c, "row_batch_merge", False)
                and (c.pool.allow_latent or not getattr(c, "kv_quant_unsupported", False))
                for c in caches
            )
            and len({id(c.pool) for c in caches}) == 1
            and len({c.layer_idx for c in caches}) == 1
            and caches[0].pool.supports_paged_view
            and kq_has_paged_batch_ops(caches[0].pool._kq)
        ):
            return PagedBatchKVCache.merge(caches)
        extra_deps: list[mx.array] = []
        dense_list: list[Any] = []
        for c in caches:
            if isinstance(c, PagedKVCache):
                extra_deps.extend(c._pending_dense_deps())
                dense_list.append(c._detached_dense_copy(eval_now=False))
            else:
                dense_list.append(c)
        merged = KVCache.merge(dense_list)
        if caches:
            merge_template_flags(merged, *caches)
        if extra_deps:
            attach_or_eval_deps(merged, extra_deps, eval_now=False)
        if merged.keys is not None and merged.values is not None:
            if int(merged.values.shape[-1]) > 0:
                mx.async_eval(merged.keys, merged.values)
            else:
                mx.async_eval(merged.keys)
        return merged

    def prefix_cache_merge(
        self, rows: list[Any], prefix_lens: list[int]
    ) -> Any:
        if (
            rows
            and all(
                isinstance(r, PagedKVCache)
                and not getattr(r, "row_batch_merge", False)
                and (r.pool.allow_latent or not getattr(r, "kv_quant_unsupported", False))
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
        if not rows or not all(
            isinstance(r, PagedKVCache) or is_plain_kv_cache(r) for r in rows
        ):
            return None
        extra_deps: list[mx.array] = []
        dense_rows: list[KVCache] = []
        for r in rows:
            if isinstance(r, PagedKVCache):
                extra_deps.extend(r._pending_dense_deps())
                dense_rows.append(r._detached_dense_copy(eval_now=False))
            else:
                view = KVCache()
                view.keys = r.keys
                view.values = r.values
                view.offset = int(r.offset)
                _copy_template_flags(view, r)
                dense_rows.append(view)
        for r, pl in zip(dense_rows, prefix_lens):
            target = int(pl)
            if int(r.offset) > target:
                r.trim(int(r.offset) - target)
        merged = KVCache().prefix_cache_merge(dense_rows, prefix_lens)
        if merged is None:
            return None
        merge_template_flags(merged, *rows)
        if extra_deps:
            attach_or_eval_deps(merged, extra_deps, eval_now=False)
        if merged.keys is not None and merged.values is not None:
            if int(merged.values.shape[-1]) > 0:
                mx.async_eval(merged.keys, merged.values)
            else:
                mx.async_eval(merged.keys)
        return merged


class PagedBatchKVCache(PagedRowBatchBase, _BaseCache):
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
        object.__setattr__(self, "rows", list(rows))
        object.__setattr__(self, "_right_padding", None)
        object.__setattr__(self, "_valid_ends", None)
        object.__setattr__(self, "_skipped_right_pad", None)
        object.__setattr__(self, "_last_step_query_pads", None)
        object.__setattr__(self, "_last_step_query_right_pads", None)
        object.__setattr__(self, "_last_step_len", 0)
        self._init_batch_base(
            pool, layer_idx, template=template, sources=self.rows
        )
        if any(getattr(r, "is_paged_hy_v4_flash", False) for r in self.rows):
            object.__setattr__(self, "is_paged_hy_v4_flash", True)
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
        new_pads = [
            max(0, self._idx - int(r.offset) + int(qp))
            for r, qp in zip(self.rows, self._query_left_pad)
        ]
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

    def shared_prefix_pages(self) -> int:
        """Number of leading physical page IDs identical across all live rows."""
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
        """Shared prefix token length from _gmlx_cascade metadata or shared pages."""
        info = getattr(self, "_gmlx_cascade", None)
        p_meta = int(info.get("P", 0)) if isinstance(info, dict) else 0
        p_phys = self.shared_prefix_pages() * self.pool.page_size
        return max(p_meta, p_phys)

    def _prepare_row_for_append(
        self, row_c: PagedKVCache, k_row: mx.array, v_row: mx.array, n: int, cur_stream: Any
    ) -> None:
        """Bind, admit, CoW, and ensure capacity for one row."""
        row_c._bind_if_needed(k_row, v_row)
        row_c._prepare_admit_and_grow(n, cur_stream=cur_stream)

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
        if n <= 0:
            object.__setattr__(self, "_last_step_query_pads", None)
            object.__setattr__(self, "_last_step_query_right_pads", None)
            object.__setattr__(self, "_last_step_len", 0)
            if not self.pool.supports_paged_view:
                km, vm = self._materialize_padded_kv()
                if km is None or vm is None:
                    t_pad = int(self._idx)
                    return (
                        mx.zeros(
                            (b_size, int(keys.shape[1]), t_pad, int(keys.shape[3])),
                            dtype=keys.dtype,
                        ),
                        mx.zeros(
                            (b_size, int(values.shape[1]), t_pad, int(values.shape[3])),
                            dtype=values.dtype,
                        ),
                    )
                return km, vm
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

        # Fast path A: B == 1 unpadded single-run with no shadow left-padding or
        # row_ends keeps 1.00x single-run parity via kv_append_strided + slab views.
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

        # Fast path B: all rows unpadded on query side -> single kq.kv_pool_append.
        if (
            not has_qpad
            and not has_rpad_cap
            and self.pool.supports_paged_view
            and kq_has_paged_batch_ops(self.pool._kq)
        ):
            for b, row_c in enumerate(self.rows):
                self._prepare_row_for_append(
                    row_c, keys[b : b + 1], values[b : b + 1], n, cur_stream
                )
            streams = self.pool.layer_streams(self.layer_idx)
            assert streams is not None
            is_single = len(streams) == 1
            k_in = keys if keys.dtype == streams[0].dtype else keys.astype(streams[0].dtype)
            row_extra_counts: list[tuple[list[mx.array], int]] = []
            all_extra: list[mx.array] = list(all_pending)
            for r in self.rows:
                red = object.__getattribute__(r, "_extra_deps")
                if red:
                    all_extra.extend(red)
                    row_extra_counts.append((red, len(red)))
            if all_extra:
                k_in = mx.depends(k_in, all_extra)
            if is_single:
                xs_in = [k_in]
            else:
                v_in = (
                    values
                    if values.dtype == streams[1].dtype
                    else values.astype(streams[1].dtype)
                )
                xs_in = [k_in, v_in]
            prev_offsets = [int(r.offset) for r in self.rows]
            leases = [r.lease for r in self.rows]
            res = self.pool.append_leases_layer(
                leases, self.layer_idx, xs_in, prev_offsets, stream=cur_stream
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

        # Per-row path: cold left-padded prefill chunk or right-padded warm rows
        # capped by _valid_ends. Pre-prepare every writing row before mutating
        # batch cursors or appending so mid-batch OOM skips all row appends
        # (earlier prepared rows may retain their admission or CoW moves).
        step_pads = [min(n, qp) for qp in self._query_left_pad]
        step_rpads = [0] * len(self.rows)
        plan: list[tuple[int, PagedKVCache, int, int, int]] = []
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
                self._prepare_row_for_append(
                    row_c,
                    keys[b : b + 1, :, skip : skip + take, :],
                    values[b : b + 1, :, skip : skip + take, :],
                    take,
                    cur_stream,
                )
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
            km, vm = self._materialize_padded_kv()
            if km is not None and vm is not None:
                return km, vm
            t_pad = int(self._idx)
            return (
                mx.zeros(
                    (b_size, int(keys.shape[1]), t_pad, int(keys.shape[3])),
                    dtype=keys.dtype,
                ),
                mx.zeros(
                    (b_size, int(values.shape[1]), t_pad, int(values.shape[3])),
                    dtype=values.dtype,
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
            # Normalize a lone row so it stays unpadded for Fast Path A.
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
        min_pad = min(new_pads)
        if all(int(r.offset) == 0 for r in self.rows):
            new_pads = list(new_qpad)
            object.__setattr__(self, "_idx", 0)
            ends = None
            self._clear_row_ends()
        elif min_pad > 0:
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
        if isinstance(other, PagedKVCache):
            other = PagedBatchKVCache.merge([other])
        if not isinstance(other, PagedBatchKVCache) or other.pool is not self.pool or other.layer_idx != self.layer_idx:
            # Ingesting a dense BatchKVCache inside single-layer extend() would
            # mint an independent RowLease per layer on multi-layer pools.
            if getattr(other, "_kq_force_dense", False):
                raise TypeError(
                    "PagedBatchKVCache.extend cannot ingest a dense-only "
                    "(_kq_force_dense) BatchKVCache into a PagePool"
                )
            if self.pool.num_layers > 1:
                raise TypeError(
                    "PagedBatchKVCache.extend cannot ingest a dense BatchKVCache "
                    "layer-by-layer on a multi-layer PagePool; convert the stack "
                    "to paged rows with a shared RowLease before extend()"
                )
            from gmlx.cache.kv_cache import BatchKVCache

            if not isinstance(other, BatchKVCache):
                raise TypeError(
                    "PagedBatchKVCache.extend expected BatchKVCache or "
                    f"PagedBatchKVCache, got {type(other).__name__}"
                )
            b_other = int(other.batch_size)
            other_has_kv = getattr(other, "keys", None) is not None
            in_rows: list[PagedKVCache] = []
            try:
                for bi in range(b_other):
                    lease = self.pool.create_lease()
                    lease.set_hit_route("batch")
                    try:
                        rc = PagedKVCache.create(
                            self.pool, lease, self.layer_idx, template=other
                        )
                    except BaseException:
                        lease.release()
                        raise
                    in_rows.append(rc)
                    if other_has_kv:
                        ex = other.extract(bi)
                        if ex.keys is not None and ex.offset > 0:
                            rc.restore_dense_kv(ex.keys, ex.values, ex.offset)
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
                    if isinstance(o_lp_raw, mx.array)
                    and int(o_lp_raw.size) == len(in_rows)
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
                other_wrapped = PagedBatchKVCache(
                    self.pool,
                    self.layer_idx,
                    in_rows,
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
        # Transfer row ownership cleanly so releasing ``other`` does not release moved rows.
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
    def merge(cls, caches: list[Any]) -> "PagedBatchKVCache":
        if not caches:
            raise ValueError("PagedBatchKVCache.merge requires at least one cache")
        first = caches[0]
        if len(caches) == 1 and type(first) is cls:
            return first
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
        ri = int(idx)
        out = self._finalize_dense_batch(
            self.rows[ri]._detached_dense_copy(eval_now=False)
        )
        self._attach_pending_deps_to_dense(out, row_idx=ri, eval_now=False)
        if out.keys is not None:
            if out.values is not None and int(out.values.shape[-1]) > 0:
                mx.async_eval(out.keys, out.values)
            else:
                mx.async_eval(out.keys)
        return out

    def _row_view(self, idx: int) -> KVCache:
        return self.extract(idx)

    def to_dense_batch(self) -> Any:
        """Materialize a detached dense BatchKVCache (submitted via mx.async_eval
        before any source lease release) preserving shadow padding, row_ends,
        and cascade metadata for mixed paged + dense batch joins."""
        from gmlx.cache.kv_cache import BatchKVCache

        if all(int(r.offset) == 0 for r in self.rows):
            dense = self._finalize_dense_batch(
                BatchKVCache(list(self._query_left_pad))
            )
            stamp = getattr(self, "_gmlx_cascade", None)
            if stamp is not None:
                dense._gmlx_cascade = stamp
            return self._attach_pending_deps_to_dense(dense)
        dense = self._finalize_dense_batch(BatchKVCache(list(self._pads)))
        k, v = self._materialize_padded_kv(eval_now=False)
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
        self._attach_pending_deps_to_dense(dense, eval_now=False)
        if dense.keys is not None:
            if dense.values is not None and int(dense.values.shape[-1]) > 0:
                mx.async_eval(dense.keys, dense.values)
            else:
                mx.async_eval(dense.keys)
        return dense

    def _materialize_padded_kv(
        self,
        *,
        left_align: bool = False,
        custom_pads: Sequence[int] | None = None,
        eval_now: bool = True,
    ) -> tuple[mx.array | None, mx.array | None]:
        """Materialize a dense [B, H, _idx, D] pair for external readers (for
        example _mtp_shared_kv_from_prompt_cache or tests). When ``left_align``
        is True, each row starts at column 0 with tail zeros."""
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
        hk = int(sample_k.shape[1])
        hv = int(sample_v.shape[1])
        dk = int(sample_k.shape[3])
        dv = int(sample_v.shape[3])
        t = int(self._idx)
        keys = mx.zeros((b_size, hk, t, dk), dtype=sample_k.dtype)
        vals = mx.zeros((b_size, hv, t, dv), dtype=sample_v.dtype)
        pads_src = custom_pads if custom_pads is not None else self._pads
        for bi, (rk, rv) in enumerate(row_pairs):
            if rk is None or rv is None:
                continue
            rlen = min(int(rk.shape[2]), max(0, int(self.rows[bi].offset)))
            if rlen <= 0:
                continue
            pad = 0 if left_align else int(pads_src[bi])
            end = min(t, pad + rlen)
            take = max(0, end - pad)
            if take > 0:
                keys[bi : bi + 1, :, pad:end, :] = rk[:, :, :take, :]
                if dv > 0:
                    vals[bi : bi + 1, :, pad:end, :] = rv[:, :, :take, :]
        if eval_now:
            pending = self._collect_pending_batch_deps()
            if pending:
                keys = mx.depends(keys, pending)
            if dv > 0:
                mx.async_eval(keys, vals)
            else:
                mx.async_eval(keys)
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
        if self._row_ends is not None:
            pads = [
                max(0, int(self._idx) - int(r.offset)) + int(qp)
                for r, qp in zip(self.rows, self._query_left_pad)
            ]
            k, v = self._materialize_padded_kv(custom_pads=pads)
            return k, v, self.offset, mx.array(pads, dtype=mx.int32)
        k, v = self._materialize_padded_kv()
        return k, v, self.offset, self.left_padding

    @state.setter
    def state(self, value: Any) -> None:
        raise TypeError("direct state assignment is forbidden on PagedBatchKVCache")

    @classmethod
    def from_state(cls, state: Any, meta_state: Any = "") -> Any:
        from gmlx.cache.kv_cache import BatchKVCache

        copied = tuple(
            owned_copy(a) if isinstance(a, mx.array) else a for a in state
        )
        arrays = [a for a in copied if isinstance(a, mx.array)]
        if arrays:
            mx.async_eval(*arrays)
        return BatchKVCache.from_state(copied, meta_state)

    def size(self) -> int:
        return int(self._idx)

    def empty(self) -> bool:
        return not self.rows or all(r.offset <= 0 for r in self.rows)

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


class PagedWindowKVCache(PagedCacheBase, RotatingKVCache):
    """Single-row tail-sliding paged window KV cache backed by a window PagePool.

    Subclasses RotatingKVCache with keep == 0 while storing tokens in temporal
    order across [start_pos, offset) where start_pos = dropped_pages * P.
    Leading pages strictly behind committed - W are evicted after commit() (or
    before the next append in plain non-spec decode), so speculative trim() is
    an O(1) offset decrement with zero _mtp_undo stash and no ring wrap.
    """

    is_plain_kv = False
    is_paged_window = True
    _mtp_undo = None

    def __new__(cls, *args: Any, **kwargs: Any):
        if not args and not kwargs:
            out = RotatingKVCache.__new__(RotatingKVCache)
            out.keys = None
            out.values = None
            out.offset = 0
            out._idx = 0
            out.keep = 0
            out.max_size = 0
            return out
        if not args or not isinstance(args[0], PagePool):
            return RotatingKVCache(*args, **kwargs)
        return super().__new__(cls)

    def __init__(
        self,
        pool: PagePool,
        lease: RowLease,
        layer_idx: int,
        max_size: int,
        *,
        keep: int = 0,
        template: Any = None,
    ) -> None:
        if int(keep) != 0:
            raise ValueError(
                f"PagedWindowKVCache requires keep == 0, got keep={keep}"
            )
        w = int(max_size)
        if w <= 0:
            raise ValueError(
                f"PagedWindowKVCache requires max_size > 0, got max_size={w}"
            )
        object.__setattr__(self, "max_size", w)
        object.__setattr__(self, "keep", 0)
        object.__setattr__(self, "_valid_start_pos", 0)
        object.__setattr__(self, "_run_k", None)
        object.__setattr__(self, "_run_v", None)
        object.__setattr__(self, "_v_dtype", None)
        object.__setattr__(self, "_v_heads", None)
        if w > int(lease.window_size):
            lease.window_size = w
        self._init_paged_base(pool, lease, layer_idx, template=template)

    @classmethod
    def create(
        cls,
        pool: PagePool,
        lease: RowLease,
        layer_idx: int,
        max_size: int,
        *,
        keep: int = 0,
        template: Any = None,
    ) -> "PagedWindowKVCache":
        return cls(
            pool,
            lease,
            layer_idx,
            max_size,
            keep=keep,
            template=template,
        )

    @property
    def window_size(self) -> int:
        return int(object.__getattribute__(self, "max_size"))

    @property
    def start_pos(self) -> int:
        return int(self._lease.start_pos)

    @property
    def valid_start_pos(self) -> int:
        return max(
            int(self._lease.valid_start_pos),
            int(object.__getattribute__(self, "_valid_start_pos")),
        )

    def _run_view_arrays(self) -> tuple[mx.array, ...]:
        rk = object.__getattribute__(self, "_run_k")
        rv = object.__getattribute__(self, "_run_v")
        return tuple(a for a in (rk, rv) if isinstance(a, mx.array))

    def _clear_run_views(self) -> None:
        object.__setattr__(self, "_run_k", None)
        object.__setattr__(self, "_run_v", None)
        object.__setattr__(self, "_run_version", -1)

    def _on_sibling_reset(self) -> None:
        object.__setattr__(self, "_offset", 0)
        object.__setattr__(self, "_valid_start_pos", 0)
        self._invalidate_run_view()

    def _on_sync_pending_offset(self, span: PageSpan | None) -> None:
        vs = (
            max(
                int(span.window_start_pos),
                int(span.layer_valid_start_pos(self.layer_idx)),
            )
            if span is not None
            else 0
        )
        object.__setattr__(self, "_valid_start_pos", vs)

    def _trim_floor(self) -> int:
        return self._trim_min_offset()

    def _nbytes_tokens(self) -> int:
        return self.size()

    def _window_size_for_profile(self) -> int | None:
        return self.max_size

    def _cursor_extra_state(self) -> dict[str, Any]:
        return {
            "valid_start_pos": int(
                object.__getattribute__(self, "_valid_start_pos")
            ),
            "run_k": object.__getattribute__(self, "_run_k"),
            "run_v": object.__getattribute__(self, "_run_v"),
            "lease_dropped_pages": int(self._lease.dropped_pages),
        }

    def _restore_cursor_extra_state(self, snap: dict[str, Any]) -> None:
        object.__setattr__(
            self,
            "_valid_start_pos",
            int(
                snap.get(
                    "valid_start_pos",
                    object.__getattribute__(self, "_valid_start_pos"),
                )
            ),
        )
        object.__setattr__(self, "_run_k", snap.get("run_k"))
        object.__setattr__(self, "_run_v", snap.get("run_v"))
        if "lease_dropped_pages" in snap:
            self._lease.dropped_pages = int(snap["lease_dropped_pages"])

    def _cursor_fill_mark_rows(self, lease: RowLease) -> int:
        return max(0, int(lease.offset) - int(lease.start_pos))

    def _empty_v_for(self, k: mx.array) -> mx.array:
        v_dt = object.__getattribute__(self, "_v_dtype")
        v_h = object.__getattribute__(self, "_v_heads")
        return mx.zeros(
            (
                int(k.shape[0]),
                int(v_h) if v_h is not None else int(k.shape[1]),
                int(k.shape[2]),
                0,
            ),
            dtype=v_dt if v_dt is not None else k.dtype,
        )

    def _ensure_run_views(self) -> tuple[mx.array, mx.array | None]:
        lease: RowLease = self._lease
        streams = self._pool.layer_streams(self.layer_idx)
        is_single = streams is not None and len(streams) == 1
        rk = object.__getattribute__(self, "_run_k")
        rv = object.__getattribute__(self, "_run_v")
        ver = object.__getattribute__(self, "_run_version")
        if rk is None or ver != lease.layout_version or (not is_single and rv is None):
            views = self._pool.run_views_for_layer(lease, self.layer_idx)
            rk = views[0]
            rv = views[1] if len(views) > 1 else None
            object.__setattr__(self, "_run_k", rk)
            object.__setattr__(self, "_run_v", rv)
            object.__setattr__(self, "_run_version", lease.layout_version)
        return rk, rv

    @staticmethod
    def _build_dense_window_cache(
        max_size: int,
        dk: mx.array | None,
        dv: mx.array | None,
        off: int,
        *,
        use_buffered: bool = False,
        eval_arrays: bool = True,
    ) -> RotatingKVCache:
        take = int(dk.shape[2]) if dk is not None else 0
        need_buf = bool(use_buffered or (0 < take < max_size and off > take))
        if need_buf:
            dense_b = BufferedRotatingKVCache(
                max_size=max_size, keep=0, buffer_size=64
            )
            dense_b.offset = int(off) if take > 0 else 0
            if take > 0 and dk is not None and dv is not None:
                cap = dense_b._capacity_for(take)
                dense_b.start_position = max(0, int(off) - take)
                dense_b._idx = take
                dense_b.keys = mx.zeros(
                    (*dk.shape[:2], cap, dk.shape[-1]), dtype=dk.dtype
                )
                dense_b.values = mx.zeros(
                    (*dv.shape[:2], cap, dv.shape[-1]), dtype=dv.dtype
                )
                dense_b.keys[..., :take, :] = dk
                if int(dv.shape[-1]) > 0:
                    dense_b.values[..., :take, :] = dv
                    if eval_arrays:
                        mx.async_eval(dense_b.keys, dense_b.values)
                elif eval_arrays:
                    mx.async_eval(dense_b.keys)
            return dense_b
        dense_r = RotatingKVCache(max_size=max_size, keep=0)
        if take > 0 and dk is not None and dv is not None:
            kc = owned_copy(dk)
            if int(dv.shape[-1]) > 0:
                vc = owned_copy(dv)
                if eval_arrays:
                    mx.async_eval(kc, vc)
            else:
                vc = mx.zeros(dv.shape, dtype=dv.dtype)
                if eval_arrays:
                    mx.async_eval(kc)
            dense_r.keys = kc
            dense_r.values = vc
            dense_r.offset = int(off)
            dense_r._idx = take
        return dense_r

    def _bind_if_needed(self, keys: mx.array, values: mx.array) -> None:
        pool: PagePool = self._pool
        allow_lat = bool(pool.allow_latent)
        existing = pool.layer_streams(self.layer_idx)
        if existing is not None:
            if len(existing) == 1:
                if not allow_lat or int(values.shape[-1]) != 0:
                    raise ValueError(
                        f"PagedWindowKVCache layer {self.layer_idx} bound for 1-stream "
                        f"latent KV, incompatible with V shape {tuple(values.shape)}"
                    )
                if object.__getattribute__(self, "_v_dtype") is None:
                    object.__setattr__(self, "_v_dtype", values.dtype)
                    object.__setattr__(self, "_v_heads", int(values.shape[1]))
                return
            if len(existing) != 2 or int(values.shape[-1]) == 0:
                raise ValueError(
                    f"PagedWindowKVCache layer {self.layer_idx} expected 2-stream KV, "
                    f"got {len(existing)} streams and V shape {tuple(values.shape)}"
                )
            return
        if self._lease.no_grow > 0:
            raise RuntimeError(
                "paged_no_grow violation: cannot bind layer inside "
                "droppable graph build"
            )
        if _is_mla_refusal(keys, values, allow_latent=allow_lat):
            if (
                keys.ndim == 4
                and values.ndim == 4
                and int(keys.shape[0]) == 1
                and int(values.shape[0]) == 1
            ):
                pool.refuse_layer(self.layer_idx)
            raise ValueError(
                f"PagedWindowKVCache layer {self.layer_idx} incompatible with K "
                f"{tuple(keys.shape)} / V {tuple(values.shape)} "
                f"(allow_latent={allow_lat}); route to dense cache up front"
            )
        kq = pool._kq
        s_k = kq.KVStream(int(keys.shape[1]), int(keys.shape[3]), 1, keys.dtype)
        if int(values.shape[-1]) == 0:
            object.__setattr__(self, "_v_dtype", values.dtype)
            object.__setattr__(self, "_v_heads", int(values.shape[1]))
            bind_specs = [s_k]
        else:
            s_v = kq.KVStream(
                int(values.shape[1]), int(values.shape[3]), 1, values.dtype
            )
            bind_specs = [s_k, s_v]
        try:
            pool.bind_layer(self.layer_idx, bind_specs)
        except ValueError:
            if pool.layer_streams(self.layer_idx) is None:
                pool.refuse_layer(self.layer_idx)
            raise

    def _prepare_window_admit_and_grow(
        self,
        n: int,
        cur_stream: Any,
        *,
        max_auto_commit: int | None = None,
    ) -> int:
        pool: PagePool = self._pool
        lease: RowLease = self._lease
        prev = int(object.__getattribute__(self, "_offset"))
        new_off = prev + n
        max_win_rows = pool.max_pages_per_row * pool.page_size
        try:
            if not lease.admitted:
                base_start = (
                    max(lease.start_pos, int(lease.pending_span.window_start_pos))
                    if lease.pending_span is not None
                    else lease.start_pos
                )
                if (new_off - base_start) > max_win_rows:
                    raise PagePoolContextLimitError(
                        f"window step needs {new_off - base_start} local rows, "
                        f"exceeds window PagePool table limit {max_win_rows}"
                    )
                was_pending_attached = (
                    self.layer_idx in lease._pending_attached_layers
                )
                pool.admit_lease(lease, new_off, stream=cur_stream)
                if lease.offset != prev and prev == 0 and not was_pending_attached:
                    prev = lease.offset
                    object.__setattr__(self, "_offset", prev)
                    new_off = prev + n
            if (
                not lease.explicit_commit
                and lease.no_grow == 0
                and not lease.trimmed
            ):
                cap_comm = (
                    min(prev, int(max_auto_commit))
                    if max_auto_commit is not None
                    else prev
                )
                if cap_comm >= lease.window_size:
                    pool.pop_window_front_pages(
                        lease, target_committed=cap_comm, stream=cur_stream
                    )
            if (new_off - lease.start_pos) > max_win_rows:
                raise PagePoolContextLimitError(
                    f"window step needs {new_off - lease.start_pos} local rows, "
                    f"exceeds window PagePool table limit {max_win_rows}"
                )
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
            if new_off - lease.start_pos > lease.capacity_rows:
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
                    "paged_no_grow violation: window cache cannot grow inside "
                    "droppable graph build"
                ) from None
            raise
        return prev

    def update_and_fetch(
        self,
        keys: mx.array,
        values: mx.array,
        *,
        _max_auto_commit: int | None = None,
    ) -> tuple[mx.array, mx.array]:
        self._bind_if_needed(keys, values)

        pool: PagePool = self._pool
        lease: RowLease = self._lease
        n = int(keys.shape[2])
        if n == 0:
            rk, rv = self._read_window_kv()
            if rk is not None and rv is not None:
                return rk, rv
            return keys, values
        cur_stream = mx.default_stream(mx.default_device())
        prev = self._prepare_window_admit_and_grow(
            n, cur_stream, max_auto_commit=_max_auto_commit
        )
        new_off = prev + n

        streams = pool.layer_streams(self.layer_idx)
        assert streams is not None
        is_single = len(streams) == 1
        extra = self._pop_extra_deps()
        k_in = (
            keys
            if keys.dtype == streams[0].dtype
            else keys.astype(streams[0].dtype)
        )
        if extra:
            k_in = mx.depends(k_in, extra)
        v_in = (
            None
            if is_single
            else (
                values
                if values.dtype == streams[1].dtype
                else values.astype(streams[1].dtype)
            )
        )
        if extra and v_in is not None and lease.single_run:
            v_in = mx.depends(v_in, extra)

        sp = lease.start_pos
        prev_local = prev - sp
        new_local = new_off - sp
        vsp = self.valid_start_pos
        valid_local = max(0, vsp - sp)
        ret_len = min(max(0, prev - vsp), self.max_size - 1) + n
        ret_start = max(valid_local, new_local - ret_len)
        object.__setattr__(self, "_last_step_len", n)

        if lease.single_run:
            rk, rv = self._ensure_run_views()
            object.__getattribute__(self, "_split_deps").clear()
            kq = pool._kq
            rk = kq.kv_append_strided(rk, k_in, prev_local)
            if is_single:
                object.__setattr__(self, "_run_k", rk)
                object.__setattr__(self, "_run_v", None)
                pool.note_slab_write(
                    self.layer_idx,
                    lease.extent_id,
                    (rk,),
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
                k_ret = rk[..., ret_start:new_local, :]
                return k_ret, self._empty_v_for(k_ret)
            assert rv is not None and v_in is not None
            rv = kq.kv_append_strided(rv, v_in, prev_local)
            object.__setattr__(self, "_run_k", rk)
            object.__setattr__(self, "_run_v", rv)
            pool.note_slab_write(
                self.layer_idx,
                lease.extent_id,
                (rk, rv),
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
            return rk[..., ret_start:new_local, :], rv[..., ret_start:new_local, :]

        can_view = (
            pool.supports_paged_view
            and kq_has_paged_batch_ops(pool._kq)
            and (pool.allow_latent or not getattr(self, "kv_quant_unsupported", False))
            and streams[0].dtype in (mx.float16, mx.bfloat16)
            and (
                (is_single and int(streams[0].width) in (64, 128, 256, 512, 576))
                or (
                    not is_single
                    and int(streams[0].width) in (64, 128, 256, 512)
                    and streams[0].width == streams[1].width
                    and streams[0].heads == streams[1].heads
                    and streams[1].dtype == streams[0].dtype
                )
            )
        )
        if can_view:
            from gmlx.cache.paged_sdpa import PagedKVView

            xs_in = [k_in] if is_single else [k_in, v_in]
            res = pool.append_leases_layer(
                [lease], self.layer_idx, xs_in, [prev_local], stream=cur_stream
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
            return PagedKVView(self, "k"), PagedKVView(self, "v")  # type: ignore[return-value]

        xs_sc = [k_in] if is_single else [k_in, v_in]
        res = pool.scatter_lease_layer(
            lease, self.layer_idx, xs_sc, prev_local, stream=cur_stream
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
        gathered = pool.gather_lease_layer(
            lease, self.layer_idx, ret_start, new_local - ret_start
        )
        if is_single:
            return gathered[0], self._empty_v_for(gathered[0])
        return gathered[0], gathered[1]

    # ---- Properties & raising setters ---------------------------------------

    @property
    def _idx(self) -> int:
        avail = max(0, self.offset - self.valid_start_pos)
        return min(avail, self.max_size)

    @_idx.setter
    def _idx(self, value: int) -> None:
        raise TypeError("direct _idx assignment is forbidden on PagedWindowKVCache")

    def _read_window_kv(
        self, *, extra_tail: int = 0
    ) -> tuple[mx.array | None, mx.array | None]:
        extra = max(0, int(extra_tail))
        off = int(object.__getattribute__(self, "_offset"))
        if off <= 0:
            return None, None
        streams = self._pool.layer_streams(self.layer_idx)
        if streams is None:
            return None, None
        is_single = len(streams) == 1
        lease: RowLease = self._lease
        if not lease.admitted:
            span = lease.pending_span
            if span is None:
                return None, None
            sp_start = int(span.window_start_pos)
            eff_off = min(off, int(lease.pending_len), sp_start + int(span.length))
            loc = max(0, eff_off - sp_start)
            valid_local = max(0, self.valid_start_pos - sp_start)
            win_len = min(loc, self.max_size + extra)
            if win_len <= 0:
                return None, None
            win_start = max(valid_local, loc - win_len)
            take = max(0, loc - win_start)
            if take <= 0:
                return None, None
            gathered = self._pool.gather_pages_layer(
                self.layer_idx, span.pages, win_start, take
            )
            if is_single or len(gathered) == 1:
                return gathered[0], self._empty_v_for(gathered[0])
            return gathered[0], gathered[1]
        loc = max(0, off - lease.start_pos)
        valid_local = max(0, self.valid_start_pos - lease.start_pos)
        win_len = min(loc, self.max_size + extra)
        if win_len <= 0:
            return None, None
        win_start = max(valid_local, loc - win_len)
        take = max(0, loc - win_start)
        if take <= 0:
            return None, None
        if lease.single_run:
            rk, rv = self._ensure_run_views()
            k_out = rk[..., win_start:loc, :]
            if is_single:
                return k_out, self._empty_v_for(k_out)
            assert rv is not None
            return k_out, rv[..., win_start:loc, :]
        gathered = self._pool.gather_lease_layer(
            lease, self.layer_idx, win_start, take
        )
        if is_single or len(gathered) == 1:
            return gathered[0], self._empty_v_for(gathered[0])
        return gathered[0], gathered[1]

    def _temporal_order(self, v: mx.array) -> mx.array:
        return v

    @property
    def keys(self) -> mx.array | None:
        return self._read_window_kv()[0]

    @keys.setter
    def keys(self, value: Any) -> None:
        rk = object.__getattribute__(self, "_run_k")
        if rk is not None and value is rk:
            return
        raise TypeError("foreign keys assignment is forbidden on PagedWindowKVCache")

    @property
    def values(self) -> mx.array | None:
        return self._read_window_kv()[1]

    @values.setter
    def values(self, value: Any) -> None:
        rv = object.__getattribute__(self, "_run_v")
        if rv is not None and value is rv:
            return
        raise TypeError("foreign values assignment is forbidden on PagedWindowKVCache")

    @property
    def state(self) -> tuple[mx.array | None, mx.array | None]:
        return self._read_window_kv()

    @state.setter
    def state(self, value: Any) -> None:
        raise TypeError("direct state assignment is forbidden on PagedWindowKVCache")

    @property
    def meta_state(self) -> tuple[str, ...]:
        return tuple(map(str, (0, self.max_size, self.offset, self._idx)))

    @meta_state.setter
    def meta_state(self, value: Any) -> None:
        raise TypeError("direct meta_state assignment is forbidden on PagedWindowKVCache")

    # ---- Size, trim, mask ---------------------------------------------------

    def size(self) -> int:
        avail = max(0, self.offset - self.valid_start_pos)
        return min(avail, self.max_size)

    def _trim_min_offset(self) -> int:
        lease_floor = max(self.start_pos, int(self._lease.valid_start_pos))
        layer_vsp = int(object.__getattribute__(self, "_valid_start_pos"))
        min_off = (
            lease_floor + int(self._lease.window_size)
            if lease_floor > 0
            else 0
        )
        if layer_vsp > 0:
            min_off = max(min_off, layer_vsp + self.max_size)
        return min_off

    def _can_trim(self, n: int) -> bool:
        n_int = int(n)
        if n_int <= 0:
            return True
        cur = self.offset
        new_off = cur - n_int
        if new_off < 0:
            return False
        min_off = self._trim_min_offset()
        if min_off == 0:
            return True
        return new_off >= min_off

    def is_trimmable(self) -> bool:
        min_off = self._trim_min_offset()
        return min_off == 0 or self.offset > min_off

    def make_mask(
        self,
        N: int,
        window_size: int | None = None,
        return_array: bool = False,
    ) -> Any:
        avail = max(0, self.offset - self.valid_start_pos)
        if N > 1:
            w = window_size or self.max_size
            off = min(self.max_size - 1, avail)
            if off + N > w or return_array:
                mask = create_causal_mask(N, off, window_size=w)
                if w == self.max_size:
                    from gmlx.cache.paged_sdpa import register_paged_mask

                    register_paged_mask(mask)
                return mask
            return "causal"
        if window_size is None:
            return None
        if avail >= window_size and self.max_size > window_size:
            mask_size = min(avail + 1, self.max_size)
            return mx.arange(mask_size) >= (mask_size - window_size)
        return None

    # ---- L0 & APC span capture / restore ------------------------------------

    def capture_l0_span(self) -> LayerPageSpan | None:
        return self._capture_l0_span_core(kind="kv", max_size=self.max_size)

    def restore_l0_span(self, span_ref: Any) -> None:
        self._apply_span_meta(span_ref)
        v_dt = object.__getattribute__(self, "_v_dtype")
        v_h = object.__getattribute__(self, "_v_heads")
        span = span_ref.span if isinstance(span_ref, LayerPageSpan) else span_ref
        if not isinstance(span, PageSpan) or span.pool is not self._pool:
            k, v, off = (
                span_ref.materialize_layer(
                    self.layer_idx,
                    max_size=self.max_size,
                    v_dtype=v_dt,
                    v_heads=v_h,
                )
                if isinstance(span_ref, PageSpan)
                else span_ref.materialize()
            )
            self.restore_dense_kv(k, v, off)
            return
        if self._is_reverse_order_l0_restore(span):
            k, v, off = (
                span_ref.materialize_layer(
                    self.layer_idx,
                    max_size=self.max_size,
                    v_dtype=v_dt,
                    v_heads=v_h,
                )
                if isinstance(span_ref, PageSpan)
                else span_ref.materialize()
            )
            self.restore_dense_kv(k, v, off)
            return
        self.set_pending_span(span, int(span.window_offset))

    def set_pending_span(self, span: PageSpan, match_len: int) -> None:
        lease: RowLease = self._lease

        def _sync_window_lease() -> None:
            new_dropped = int(span.window_start_pos) // self._pool.page_size
            new_vsp = max(
                new_dropped * self._pool.page_size, int(span.valid_start_pos)
            )
            if (
                int(lease.dropped_pages) != new_dropped
                or int(lease.valid_start_pos) != new_vsp
            ):
                lease.dropped_pages = new_dropped
                lease.valid_start_pos = new_vsp
                lease._sync_leak_box()
            object.__setattr__(
                self,
                "_valid_start_pos",
                max(
                    int(span.window_start_pos),
                    int(span.layer_valid_start_pos(self.layer_idx)),
                ),
            )

        self._set_pending_span_core(span, match_len, on_attach=_sync_window_lease)

    def restore_dense_kv(
        self, keys: mx.array | None, values: mx.array | None, offset: int
    ) -> None:
        """Restore dense temporal-order K/V arrays (length L <= offset) into
        this window layer, aligning start_pos on a page boundary when offset > L.

        Multi-layer restores must iterate in ascending layer order (0..L-1) so
        a reset triggered by a trimmed-to-0 layer runs before higher layers are
        populated rather than wiping them afterward.
        """
        off = int(offset)
        L = int(keys.shape[2]) if keys is not None else 0
        if off > 0 and keys is not None and values is not None and L > off:
            keys = keys[..., L - off :, :]
            values = values[..., L - off :, :]
            L = off
        lease: RowLease = self._lease
        pool: PagePool = self._pool
        other_sib_populated = self._prepare_dense_restore_siblings()
        if off <= 0 or L <= 0 or keys is None or values is None:
            object.__setattr__(self, "_offset", 0)
            object.__setattr__(self, "_valid_start_pos", 0)
            return
        self._bind_if_needed(keys, values)
        if other_sib_populated and not lease.admitted and (
            lease.pending_span is not None or lease.pending_blocks is not None
        ):
            pool.admit_lease(lease, max(off, int(lease.pending_len)))
        p = pool.page_size
        valid_start = max(0, off - L)
        lease_valid_start = (
            max(0, off - int(lease.window_size))
            if (L >= self.max_size and int(lease.window_size) > self.max_size)
            else valid_start
        )
        if lease.admitted:
            dropped_p = int(lease.dropped_pages)
            sp = dropped_p * p
            if valid_start < sp:
                # Sibling layer already established a higher start_pos: trim
                # leading rows below sp so all layers stay aligned.
                cut = sp - valid_start
                if cut < L:
                    keys = keys[..., cut:, :]
                    values = values[..., cut:, :]
                    L -= cut
                    valid_start = sp
                else:
                    return
        else:
            dropped_p = lease_valid_start // p
            sp = dropped_p * p
        pad_left = max(0, valid_start - sp)
        if pad_left > 0:
            zk = mx.zeros(
                (keys.shape[0], keys.shape[1], pad_left, keys.shape[3]),
                dtype=keys.dtype,
            )
            k_in = mx.concatenate([zk, keys], axis=2)
            if int(values.shape[-1]) > 0:
                zv = mx.zeros(
                    (values.shape[0], values.shape[1], pad_left, values.shape[3]),
                    dtype=values.dtype,
                )
                v_in = mx.concatenate([zv, values], axis=2)
            else:
                v_in = mx.zeros(
                    (values.shape[0], values.shape[1], pad_left + L, 0),
                    dtype=values.dtype,
                )
        else:
            k_in = keys
            v_in = values
        total_in = int(k_in.shape[2])
        cur_stream = mx.default_stream(mx.default_device())
        if not lease.admitted:
            pool.admit_lease(lease, total_in, stream=cur_stream)
            lease.dropped_pages = dropped_p
            lease.offset = sp
            lease.committed = sp
            lease.max_written = sp
        need_end = max(
            sp + total_in, int(lease.offset), lease.max_live_sibling_offset()
        )
        is_rollback = bool(lease.trimmed and sp < lease.max_written)
        if is_rollback or pool.would_overwrite_shared(
            lease, sp, sp + total_in
        ):
            pool.ensure_capacity(
                lease,
                need_end,
                stream=cur_stream,
                for_rollback=is_rollback,
                force_move=True,
            )
        elif need_end - sp > lease.capacity_rows:
            pool.ensure_capacity(lease, need_end, stream=cur_stream)
        if lease_valid_start > lease.valid_start_pos:
            lease.valid_start_pos = lease_valid_start
        object.__setattr__(self, "_valid_start_pos", valid_start)
        object.__setattr__(self, "_offset", sp)
        streams = pool.layer_streams(self.layer_idx)
        assert streams is not None
        is_single = len(streams) == 1
        extra = self._pop_extra_deps()
        k_in = k_in if k_in.dtype == streams[0].dtype else k_in.astype(streams[0].dtype)
        if extra:
            k_in = mx.depends(k_in, extra)
        if is_single:
            if lease.single_run:
                rk, _ = self._ensure_run_views()
                rk = pool._kq.kv_append_strided(rk, k_in, 0)
                object.__setattr__(self, "_run_k", rk)
                object.__setattr__(self, "_run_v", None)
                pool.note_slab_write(
                    self.layer_idx,
                    lease.extent_id,
                    (rk,),
                    lease_id=lease._holder_key,
                )
            else:
                res = pool.scatter_lease_layer(
                    lease, self.layer_idx, [k_in], 0, stream=cur_stream
                )
                object.__setattr__(self, "_split_deps", list(res))
        else:
            v_in = (
                v_in
                if v_in.dtype == streams[1].dtype
                else v_in.astype(streams[1].dtype)
            )
            if lease.single_run:
                if extra:
                    v_in = mx.depends(v_in, extra)
                rk, rv = self._ensure_run_views()
                assert rv is not None
                rk = pool._kq.kv_append_strided(rk, k_in, 0)
                rv = pool._kq.kv_append_strided(rv, v_in, 0)
                object.__setattr__(self, "_run_k", rk)
                object.__setattr__(self, "_run_v", rv)
                pool.note_slab_write(
                    self.layer_idx,
                    lease.extent_id,
                    (rk, rv),
                    lease_id=lease._holder_key,
                )
            else:
                res = pool.scatter_lease_layer(
                    lease, self.layer_idx, [k_in, v_in], 0, stream=cur_stream
                )
                object.__setattr__(self, "_split_deps", list(res))
        object.__setattr__(self, "_offset", off)
        pool.note_layer_appended(
            lease,
            off,
            prev_offset=sp,
            stream=cur_stream,
            layer_idx=self.layer_idx,
        )
        eval_arrs = self.pool_eval_arrays()
        if eval_arrs:
            mx.async_eval(*eval_arrs)
        lease.committed = max(lease.committed, off)

    # ---- Dense copy-out methods (submit-before-release via mx.async_eval) ---

    def _detached_dense_copy(self, *, eval_now: bool = True) -> RotatingKVCache:
        self.sync_pending_offset()
        k, v = self._read_window_kv()
        off = self.offset
        if k is None or v is None or off <= 0:
            out = self._finalize_dense_copy(
                RotatingKVCache(max_size=self.max_size, keep=0)
            )
            return self._attach_pending_deps_to_dense(out, eval_now=eval_now)
        out = self._finalize_dense_copy(
            self._build_dense_window_cache(
                self.max_size, k, v, off, eval_arrays=False
            )
        )
        self._attach_pending_deps_to_dense(out, eval_now=False)
        if eval_now and out.keys is not None:
            if out.values is not None and int(out.values.shape[-1]) > 0:
                mx.async_eval(out.keys, out.values)
            else:
                mx.async_eval(out.keys)
        return out

    @classmethod
    def from_state(cls, state: Any, meta_state: Any = None) -> RotatingKVCache:
        from gmlx.cache.kv_cache import BufferedRotatingKVCache

        ms = tuple(int(x) for x in meta_state) if meta_state is not None else ()
        if len(ms) >= 6:
            keep, max_sz, off, idx, start_pos, buf_sz = ms[:6]
            out: RotatingKVCache = BufferedRotatingKVCache(
                max_size=max_sz, keep=keep, buffer_size=buf_sz
            )
            out.start_position = start_pos
        elif len(ms) >= 4:
            keep, max_sz, off, idx = ms[:4]
            out = RotatingKVCache(max_size=max_sz, keep=keep)
        else:
            out = RotatingKVCache(max_size=1, keep=0)
            off, idx = 0, 0
        if state is not None and len(state) >= 2:
            k, v = state[0], state[1]
            if k is not None and v is not None:
                l_k = int(k.shape[2])
                eff_off = off if ms else l_k
                if (
                    not isinstance(out, BufferedRotatingKVCache)
                    and int(out.keep) == 0
                    and 0 < l_k < int(out.max_size)
                    and eff_off > l_k
                ):
                    out = BufferedRotatingKVCache(
                        max_size=int(out.max_size), keep=0, buffer_size=64
                    )
                    out.start_position = eff_off - l_k
                    cap = out._capacity_for(l_k)
                    out._idx = l_k
                    out.offset = eff_off
                    out.keys = mx.zeros(
                        (*k.shape[:2], cap, k.shape[-1]), dtype=k.dtype
                    )
                    out.values = mx.zeros(
                        (*v.shape[:2], cap, v.shape[-1]), dtype=v.dtype
                    )
                    out.keys[..., :l_k, :] = k
                    if int(v.shape[-1]) > 0:
                        out.values[..., :l_k, :] = v
                        mx.async_eval(out.keys, out.values)
                    else:
                        mx.async_eval(out.keys)
                else:
                    out.keys = owned_copy(k)
                    if int(v.shape[-1]) > 0:
                        out.values = owned_copy(v)
                        mx.async_eval(out.keys, out.values)
                    else:
                        out.values = mx.zeros(v.shape, dtype=v.dtype)
                        mx.async_eval(out.keys)
                    out.offset = eff_off
                    out._idx = idx if ms else l_k
        return out

    def _row_view(self, idx: int) -> RotatingKVCache:
        if idx != 0:
            raise IndexError(f"PagedWindowKVCache holds 1 row, got idx={idx}")
        return self._detached_dense_copy()

    def extract(self, idx: int) -> RotatingKVCache:
        if idx != 0:
            raise IndexError(f"PagedWindowKVCache holds 1 row, got idx={idx}")
        return self._detached_dense_copy()

    def prefix_cache_snapshot(self) -> dict[str, Any]:
        dense = self._detached_dense_copy()
        return dense.prefix_cache_snapshot()

    def prefix_cache_restore(self, snapshot: dict[str, Any]) -> None:
        k, v = snapshot["state"]
        ms = tuple(int(x) for x in snapshot["meta_state"])
        keep, max_sz, off, idx = ms[:4]
        is_buffered_snap = len(ms) >= 6
        if keep != 0:
            raise ValueError(
                f"PagedWindowKVCache does not support keep={keep}; only keep=0 is supported"
            )
        if k is not None and v is not None and off > 0:
            t_len = int(k.shape[2])
            if is_buffered_snap:
                if idx <= 0:
                    self.restore_dense_kv(None, None, 0)
                    return
                if idx < t_len:
                    k = k[..., :idx, :]
                    v = v[..., :idx, :]
            elif off > max_sz and 0 < idx < t_len:
                k = mx.concatenate([k[..., idx:, :], k[..., :idx, :]], axis=2)
                v = mx.concatenate([v[..., idx:, :], v[..., :idx, :]], axis=2)
            elif off < t_len and 0 < idx < t_len:
                k = k[..., :idx, :]
                v = v[..., :idx, :]
            self.restore_dense_kv(k, v, off)
        else:
            self.restore_dense_kv(None, None, 0)

    @classmethod
    def merge(
        cls, caches: list[Any], prefix_lens: list[int] | None = None
    ) -> Any:
        if prefix_lens is not None:
            return caches[0].prefix_cache_merge(caches, prefix_lens) if caches else None
        if (
            caches
            and all(
                isinstance(c, PagedWindowKVCache)
                and (c.pool.allow_latent or not getattr(c, "kv_quant_unsupported", False))
                for c in caches
            )
            and len({id(c.pool) for c in caches}) == 1
            and len({c.layer_idx for c in caches}) == 1
            and len({c.max_size for c in caches}) == 1
            and caches[0].pool.supports_paged_view
            and kq_has_paged_batch_ops(caches[0].pool._kq)
        ):
            return PagedBatchWindowKVCache.merge(caches)
        extra_deps: list[mx.array] = []
        dense_list = []
        for c in caches:
            if isinstance(c, PagedWindowKVCache):
                extra_deps.extend(c._pending_dense_deps())
                dense_list.append(c._detached_dense_copy(eval_now=False))
            else:
                dense_list.append(c)
        merged = BatchRotatingKVCache.merge(dense_list)
        if caches:
            merge_template_flags(merged, *caches)
        if extra_deps:
            attach_or_eval_deps(merged, extra_deps, eval_now=False)
        if merged.keys is not None and merged.values is not None:
            if int(merged.values.shape[-1]) > 0:
                mx.async_eval(merged.keys, merged.values)
            else:
                mx.async_eval(merged.keys)
        return merged

    def prefix_cache_merge(
        self, rows: list[Any], prefix_lens: list[int]
    ) -> Any:
        if (
            rows
            and all(
                isinstance(r, PagedWindowKVCache)
                and (r.pool.allow_latent or not getattr(r, "kv_quant_unsupported", False))
                for r in rows
            )
            and len({id(r.pool) for r in rows}) == 1
            and len({r.layer_idx for r in rows}) == 1
            and len({r.max_size for r in rows}) == 1
            and rows[0].pool.supports_paged_view
            and kq_has_paged_batch_ops(rows[0].pool._kq)
        ):
            for r, pl in zip(rows, prefix_lens):
                target = int(pl)
                if r.offset > target and not r._can_trim(r.offset - target):
                    return None
            for r, pl in zip(rows, prefix_lens):
                target = int(pl)
                if r.offset > target:
                    r.trim(r.offset - target)
                if not r.lease.admitted and len(rows) > 1:
                    r.lease.set_hit_route("batch")
            return PagedBatchWindowKVCache.merge(rows)
        if (
            not rows
            or not all(isinstance(r, RotatingKVCache) for r in rows)
            or len({int(r.max_size) for r in rows}) != 1
            or len({int(r.keep) for r in rows}) != 1
        ):
            return None
        extra_deps: list[mx.array] = []
        dense_rows: list[RotatingKVCache] = []
        for r in rows:
            if isinstance(r, PagedWindowKVCache):
                extra_deps.extend(r._pending_dense_deps())
                dense_rows.append(r._detached_dense_copy(eval_now=False))
            elif isinstance(r, BufferedRotatingKVCache):
                view_b = BufferedRotatingKVCache(
                    max_size=int(r.max_size),
                    keep=int(r.keep),
                    buffer_size=int(r.buffer_size),
                )
                view_b.keys = r.keys
                view_b.values = r.values
                view_b.offset = int(r.offset)
                view_b._idx = int(r._idx)
                view_b.start_position = int(r.start_position)
                _copy_template_flags(view_b, r)
                dense_rows.append(view_b)
            else:
                view_r = RotatingKVCache(
                    max_size=int(r.max_size), keep=int(r.keep)
                )
                view_r.keys = r.keys
                view_r.values = r.values
                view_r.offset = int(r.offset)
                view_r._idx = int(r._idx)
                if getattr(r, "_mtp_undo", None) is not None:
                    view_r._mtp_undo = r._mtp_undo
                _copy_template_flags(view_r, r)
                dense_rows.append(view_r)
        for r, pl in zip(dense_rows, prefix_lens):
            target = int(pl)
            if int(r.offset) > target:
                drop = int(r.offset) - target
                if not r.is_trimmable() or (
                    hasattr(r, "_can_trim") and not r._can_trim(drop)
                ):
                    return None
                if isinstance(r, BufferedRotatingKVCache) and (
                    (
                        r.start_position > 0
                        and target < r.start_position + r.max_size
                    )
                    or (r._idx - drop < min(target, r.max_size))
                ):
                    return None
        for r, pl in zip(dense_rows, prefix_lens):
            target = int(pl)
            if int(r.offset) > target:
                drop = int(r.offset) - target
                if int(r.trim(drop)) != drop:
                    return None
        merged = BatchRotatingKVCache.merge(dense_rows)
        merge_template_flags(merged, *rows)
        if extra_deps:
            attach_or_eval_deps(merged, extra_deps, eval_now=False)
        if merged.keys is not None and merged.values is not None:
            if int(merged.values.shape[-1]) > 0:
                mx.async_eval(merged.keys, merged.values)
            else:
                mx.async_eval(merged.keys)
        return merged


class PagedBatchWindowKVCache(PagedBatchKVCache):
    """Unpadded batched paged sliding-window cache holding one
    PagedWindowKVCache per batch row.

    Appends route through ``kq.kv_pool_append`` at each row's ``local_len``,
    and attention routes through ``paged_attention(..., window=max_size)``
    (``sdpa_decode_gqa_pool`` pre-wrap, ``sdpa_fa_verify_pool`` post-wrap for
    sinks=None, per-row fallback when sinks are present). Speculative
    ``trim()`` and ragged ``trim_rows()`` decrement row offsets in O(1) with
    zero ``_mtp_undo`` stash.
    """

    is_paged_window = True
    _mtp_undo = None

    def __init__(
        self,
        pool: PagePool,
        layer_idx: int,
        rows: list[PagedWindowKVCache],
        max_size: int,
        *,
        left_padding: list[int] | None = None,
        template: Any = None,
    ) -> None:
        object.__setattr__(self, "max_size", int(max_size))
        object.__setattr__(self, "keep", 0)
        object.__setattr__(self, "_valid_ends", None)
        object.__setattr__(self, "_skipped_right_pad", None)
        object.__setattr__(self, "_last_step_query_right_pads", None)
        super().__init__(
            pool,
            layer_idx,
            rows,  # type: ignore[arg-type]
            left_padding=left_padding,
            template=template,
        )

    @property
    def window_size(self) -> int:
        return int(object.__getattribute__(self, "max_size"))

    def _prepare_window_row_for_append(
        self,
        row_c: PagedWindowKVCache,
        k_row: mx.array,
        v_row: mx.array,
        n: int,
        cur_stream: Any,
        max_auto_commit: int | None = None,
    ) -> None:
        row_c._bind_if_needed(k_row, v_row)
        row_c._prepare_window_admit_and_grow(
            n, cur_stream, max_auto_commit=max_auto_commit
        )

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[Any, Any]:
        b_size = int(keys.shape[0])
        n = int(keys.shape[2])
        step_width = min(int(self._idx), self.max_size - 1) + n
        step_kv: list[Any] = []
        if b_size != len(self.rows):
            raise ValueError(
                f"PagedBatchWindowKVCache batch size {b_size} does not match "
                f"rows ({len(self.rows)})"
            )
        if n <= 0:
            object.__setattr__(self, "_last_step_query_pads", None)
            object.__setattr__(self, "_last_step_query_right_pads", None)
            object.__setattr__(self, "_last_step_len", 0)
            if not self.pool.supports_paged_view:
                km, vm = self._materialize_padded_kv()
                if km is None or vm is None:
                    w_pad = min(int(self._idx), self.max_size)
                    return (
                        mx.zeros(
                            (b_size, int(keys.shape[1]), w_pad, int(keys.shape[3])),
                            dtype=keys.dtype,
                        ),
                        mx.zeros(
                            (b_size, int(values.shape[1]), w_pad, int(values.shape[3])),
                            dtype=values.dtype,
                        ),
                    )
                return km, vm
            from gmlx.cache.paged_sdpa import PagedKVView

            return PagedKVView(self, "k"), PagedKVView(self, "v")
        cur_stream = mx.default_stream(mx.default_device())
        ed = object.__getattribute__(self, "_extra_deps")
        extra_deps = list(ed) if ed else []
        has_qpad = any(qp > 0 for qp in self._query_left_pad)
        valid_ends = object.__getattribute__(self, "_valid_ends")
        has_unbounded_rpad = (
            self._right_padding is not None and valid_ends is None
        )
        has_rpad_cap = valid_ends is not None and any(
            _effective_row_offset(r, self.layer_idx) + n > int(ve)
            for r, ve in zip(self.rows, valid_ends)
        )

        # Fast path A: B == 1 unpadded single-run keeps 1.00x native speed,
        # sinks, gemma4 shared_kv, and window_sdpa.claim prefill parity.
        bd = object.__getattribute__(self, "_batch_deps")
        batch_deps = list(bd) if bd else []
        all_pending = [*extra_deps, *batch_deps]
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

        # Fast path B: all rows unpadded on query side -> single kq.kv_pool_append.
        if (
            not has_qpad
            and not has_rpad_cap
            and self.pool.supports_paged_view
            and kq_has_paged_batch_ops(self.pool._kq)
        ):
            for b, row_c in enumerate(self.rows):
                ve_b = (
                    valid_ends[b]
                    if valid_ends is not None and b < len(valid_ends)
                    else None
                )
                cap_c = ve_b if ve_b is not None else (0 if has_unbounded_rpad else None)
                self._prepare_window_row_for_append(
                    row_c,
                    keys[b : b + 1],
                    values[b : b + 1],
                    n,
                    cur_stream,
                    max_auto_commit=cap_c,
                )
            streams = self.pool.layer_streams(self.layer_idx)
            assert streams is not None
            is_single = len(streams) == 1
            k_in = (
                keys
                if keys.dtype == streams[0].dtype
                else keys.astype(streams[0].dtype)
            )
            row_extra_counts: list[tuple[list[mx.array], int]] = []
            all_extra: list[mx.array] = list(all_pending)
            for r in self.rows:
                red = object.__getattribute__(r, "_extra_deps")
                if red:
                    all_extra.extend(red)
                    row_extra_counts.append((red, len(red)))
            if all_extra:
                k_in = mx.depends(k_in, all_extra)
            if is_single:
                xs_in = [k_in]
            else:
                v_in = (
                    values
                    if values.dtype == streams[1].dtype
                    else values.astype(streams[1].dtype)
                )
                xs_in = [k_in, v_in]
            prev_offsets = [int(r.offset) for r in self.rows]
            prev_locals = [int(r.local_len) for r in self.rows]
            leases = [r.lease for r in self.rows]
            res = self.pool.append_leases_layer(
                leases,
                self.layer_idx,
                xs_in,
                prev_locals,
                stream=cur_stream,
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
            self._rebind_offset()
            from gmlx.cache.paged_sdpa import PagedKVView

            return PagedKVView(self, "k"), PagedKVView(self, "v")

        # Per-row path: cold left-padded prefill chunk or right-padded warm rows
        # capped by _valid_ends. Pre-prepare every writing row before mutating
        # batch cursors or appending so mid-batch OOM skips all row appends
        # (earlier prepared rows may retain their admission or CoW moves).
        step_pads = [min(n, qp) for qp in self._query_left_pad]
        step_rpads = [0] * len(self.rows)
        skipped_rp_cur = object.__getattribute__(self, "_skipped_right_pad")
        plan: list[tuple[int, PagedWindowKVCache, int, int, int, int | None, int]] = []
        for b, row_c in enumerate(self.rows):
            skip = step_pads[b]
            rem_n = n - skip
            take = 0
            rpad_b = 0
            cap_c: int | None = None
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
            prior_rpad = (
                int(skipped_rp_cur[b])
                if skipped_rp_cur is not None and b < len(skipped_rp_cur)
                else 0
            )
            cum_rpad = prior_rpad + rpad_b
            plan.append((b, row_c, skip, take, rpad_b, cap_c, cum_rpad))
        for b, row_c, skip, take, _, cap_c, _ in plan:
            if take > 0:
                max_ac = 0 if (cap_c is None and has_unbounded_rpad) else cap_c
                self._prepare_window_row_for_append(
                    row_c,
                    keys[b : b + 1, :, skip : skip + take, :],
                    values[b : b + 1, :, skip : skip + take, :],
                    take,
                    cur_stream,
                    max_auto_commit=max_ac,
                )
        keys_dep = mx.depends(keys, all_pending) if all_pending else keys
        values_dep = mx.depends(values, all_pending) if all_pending else values
        wrote_any = False
        want_dense_step = not self.pool.supports_paged_view
        for b, row_c, skip, take, _, cap_c, cum_rpad in plan:
            if take > 0:
                wrote_any = True
                rk, rv = row_c.update_and_fetch(
                    keys_dep[b : b + 1, :, skip : skip + take, :],
                    values_dep[b : b + 1, :, skip : skip + take, :],
                    _max_auto_commit=(
                        0 if (cap_c is None and has_unbounded_rpad) else cap_c
                    ),
                )
                if want_dense_step:
                    step_kv.append((b, rk, rv, cum_rpad))
            elif want_dense_step and int(row_c.offset) > 0:
                rk_e, rv_e = row_c._read_window_kv()
                if rk_e is not None and rv_e is not None:
                    step_kv.append((b, rk_e, rv_e, cum_rpad))
        if wrote_any:
            if all_pending:
                for _, row_c, _, take, _, _, _ in plan:
                    if take <= 0:
                        row_c.note_extra_deps(all_pending)
            if extra_deps:
                del ed[: len(extra_deps)]
            if batch_deps:
                del bd[: len(batch_deps)]
        for b, _, skip, _, rpad_b, _, _ in plan:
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
        self._rebind_offset()
        if want_dense_step:
            if step_kv:
                return self._pad_step_kv(step_kv, step_width)
            return (
                mx.zeros(
                    (b_size, int(keys.shape[1]), step_width, int(keys.shape[3])),
                    dtype=keys.dtype,
                ),
                mx.zeros(
                    (b_size, int(values.shape[1]), step_width, int(values.shape[3])),
                    dtype=values.dtype,
                ),
            )
        from gmlx.cache.paged_sdpa import PagedKVView

        return PagedKVView(self, "k"), PagedKVView(self, "v")

    def _pad_step_kv(self, step_kv: list[Any], width: int) -> tuple[Any, Any]:
        """Dense rows of one step, aligned to the step's mask width."""
        _, k0, v0, _ = step_kv[0]
        v_w = int(v0.shape[3])
        keys = mx.zeros(
            (len(self.rows), int(k0.shape[1]), width, int(k0.shape[3])),
            dtype=k0.dtype,
        )
        vals = mx.zeros(
            (len(self.rows), int(v0.shape[1]), width, v_w),
            dtype=v0.dtype,
        )
        for b, rk, rv, rpad in step_kv:
            end = width - rpad
            m = min(int(rk.shape[2]), end)
            if m > 0:
                keys[b : b + 1, :, end - m : end, :] = rk[:, :, -m:, :]
                if v_w > 0:
                    vals[b : b + 1, :, end - m : end, :] = rv[:, :, -m:, :]
        return keys, vals

    def is_trimmable(self) -> bool:
        return all(r.is_trimmable() for r in self.rows)

    def _can_trim_rows(self, ns: Any) -> bool:
        n_list = [int(x) for x in ns]
        if len(n_list) != len(self.rows) or any(x < 0 for x in n_list):
            return False
        for r, n in zip(self.rows, n_list):
            if n > 0 and int(r.offset) <= 0:
                return False
            if not r._can_trim(n):
                return False
        return True

    def _can_trim(self, n: int) -> bool:
        n_int = int(n)
        if n_int <= 0:
            return True
        return self._can_trim_rows([n_int] * len(self.rows))

    def trim(self, n: int) -> int:
        n_int = max(0, int(n))
        if n_int <= 0 or not self.rows:
            return 0
        if not self._can_trim(n_int):
            return 0
        return self.trim_rows([n_int] * len(self.rows))[0]

    def trim_rows(self, ns: Any) -> list[int]:
        """O(1) ragged per-row rollback across all rows with zero undo stash."""
        n_list = [int(x) for x in ns]
        b_size = len(self.rows)
        if len(n_list) != b_size or any(x < 0 for x in n_list):
            return [0] * b_size
        if all(x == 0 for x in n_list):
            return n_list
        if not self._can_trim_rows(n_list):
            return [0] * b_size
        for row_c, drop in zip(self.rows, n_list):
            if drop > 0:
                row_c.trim(drop)
        min_n = min(n_list)
        prev_idx = int(self._idx)
        object.__setattr__(self, "_idx", max(0, prev_idx - min_n))
        new_pads = [p + (d - min_n) for p, d in zip(self._pads, n_list)]
        min_p = min(new_pads) if new_pads else 0
        if min_p > 0:
            shift = min(min_p, max(0, int(self._idx)))
            if shift > 0:
                new_pads = [p - shift for p in new_pads]
                object.__setattr__(self, "_idx", int(self._idx) - shift)
        self._set_pads(new_pads)
        self._rebind_offset()
        return n_list

    def make_mask(
        self, N: int, return_array: bool = False, **kwargs: Any
    ) -> Any:
        window = kwargs.get("window_size") or self.max_size
        win_offset = min(self.max_size - 1, int(self._idx))
        trim_size = max(0, int(self._idx) - win_offset)
        extra_drops = [
            max(0, int(r.offset) - min(max(0, int(r.size())), int(r.offset)))
            if int(r.offset) > 0
            else 0
            for r in self.rows
        ]
        win_pads = [
            max(0, p + ed - trim_size)
            for p, ed in zip(self._pads, extra_drops)
        ]
        win_unpadded = not any(p > 0 for p in win_pads)
        if (
            len(self.rows) == 1
            and self._pads[0] == 0
            and self._query_left_pad[0] == 0
            and self._row_ends is None
            and self._right_padding is None
            and not any(
                v is not None for k, v in kwargs.items() if k != "window_size"
            )
        ):
            return self.rows[0].make_mask(
                N, window_size=window, return_array=return_array
            )
        if (
            N == 1
            and not return_array
            and self._row_ends is None
            and self._right_padding is None
            and window >= self.max_size
            and win_unpadded
        ):
            return None
        kw = dict(kwargs)
        kw["window_size"] = window
        win_lp = (
            self.left_padding
            if (trim_size == 0 and not any(ed > 0 for ed in extra_drops))
            else mx.array(win_pads, dtype=mx.int32)
        )
        mask = create_causal_mask(
            N, offset=win_offset, left_padding=win_lp, **kw
        )
        if window == self.max_size and not any(
            v is not None for k, v in kwargs.items() if k != "window_size"
        ):
            from gmlx.cache.paged_sdpa import register_paged_mask

            register_paged_mask(mask)
        return mask

    def extend(self, other: Any) -> None:
        if isinstance(other, PagedWindowKVCache):
            other = PagedBatchWindowKVCache.merge([other])
        if (
            not isinstance(other, PagedBatchWindowKVCache)
            or other.pool is not self.pool
            or other.layer_idx != self.layer_idx
            or other.max_size != self.max_size
        ):
            if hasattr(other, "max_size") and int(other.max_size) != self.max_size:
                raise ValueError(
                    f"PagedBatchWindowKVCache.extend window mismatch: "
                    f"expected max_size={self.max_size}, got {int(other.max_size)}"
                )
            if getattr(other, "_kq_force_dense", False):
                raise TypeError(
                    "PagedBatchWindowKVCache.extend cannot ingest a dense-only "
                    "(_kq_force_dense) BatchRotatingKVCache into a PagePool"
                )
            if self.pool.num_layers > 1:
                raise TypeError(
                    "PagedBatchWindowKVCache.extend cannot ingest a dense "
                    "BatchRotatingKVCache layer-by-layer on a multi-layer "
                    "PagePool; convert the stack to paged rows before extend()"
                )
            if not isinstance(other, BatchRotatingKVCache):
                raise TypeError(
                    "PagedBatchWindowKVCache.extend expected "
                    "BatchRotatingKVCache or PagedBatchWindowKVCache, "
                    f"got {type(other).__name__}"
                )
            b_other = int(other.batch_size)
            other_has_kv = getattr(other, "keys", None) is not None
            in_rows: list[PagedWindowKVCache] = []
            try:
                for bi in range(b_other):
                    lease = self.pool.create_lease(window_size=self.max_size)
                    lease.set_hit_route("batch")
                    try:
                        rc = PagedWindowKVCache.create(
                            self.pool,
                            lease,
                            self.layer_idx,
                            self.max_size,
                            template=other,
                        )
                    except BaseException:
                        lease.release()
                        raise
                    in_rows.append(rc)
                    if other_has_kv:
                        ex = other.extract(bi)
                        if ex.keys is not None and int(ex.offset) > 0:
                            tk = ex._temporal_order(ex.keys) if hasattr(ex, "_temporal_order") else ex.keys
                            tv = ex._temporal_order(ex.values) if hasattr(ex, "_temporal_order") else ex.values
                            rc.restore_dense_kv(tk, tv, int(ex.offset))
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
                    if isinstance(o_lp_raw, mx.array)
                    and int(o_lp_raw.size) == len(in_rows)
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
                other_wrapped = PagedBatchWindowKVCache(
                    self.pool,
                    self.layer_idx,
                    in_rows,
                    self.max_size,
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
        super().extend(other)

    @classmethod
    def merge(cls, caches: list[Any]) -> "PagedBatchWindowKVCache":
        if not caches:
            raise ValueError(
                "PagedBatchWindowKVCache.merge requires at least one cache"
            )
        first = caches[0]
        if len(caches) == 1 and type(first) is cls:
            return first
        if not isinstance(first, PagedWindowKVCache):
            raise TypeError(
                "PagedBatchWindowKVCache.merge expects PagedWindowKVCache rows, "
                f"got {type(first).__name__}"
            )
        batch = cls(
            first.pool,
            first.layer_idx,
            list(caches),
            first.max_size,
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

    def extract(self, idx: int) -> RotatingKVCache:
        ri = int(idx)
        out = self._finalize_dense_batch(
            self.rows[ri]._detached_dense_copy(eval_now=False)
        )
        self._attach_pending_deps_to_dense(out, row_idx=ri, eval_now=False)
        if out.keys is not None:
            if out.values is not None and int(out.values.shape[-1]) > 0:
                mx.async_eval(out.keys, out.values)
            else:
                mx.async_eval(out.keys)
        return out

    def _row_view(self, idx: int) -> RotatingKVCache:
        return self.extract(idx)

    def _materialize_padded_kv(
        self,
        *,
        left_align: bool = False,
        extra_tail: int = 0,
        eval_now: bool = True,
    ) -> tuple[mx.array | None, mx.array | None]:
        """Materialize a dense [B, H, T_win, D] pair matching
        BatchRotatingKVCache._temporal_order for external readers. When
        ``left_align`` is True, each row starts at column 0 with tail zeros."""
        if self.empty() or self._idx <= 0:
            return None, None
        extra = max(0, int(extra_tail))
        skipped_rp = (
            object.__getattribute__(self, "_skipped_right_pad")
            if (extra > 0 and not left_align)
            else None
        )
        row_pairs: list[tuple[mx.array | None, mx.array | None, int]] = []
        sample_k: mx.array | None = None
        sample_v: mx.array | None = None
        t_win = 0
        for bi, r in enumerate(self.rows):
            rk, rv = r._read_window_kv(extra_tail=extra)
            if rk is not None and rv is not None:
                cap = min(max(0, int(r.offset)), self.max_size + extra)
                if cap <= 0:
                    rk, rv = None, None
                elif int(rk.shape[2]) > cap:
                    rk = rk[:, :, -cap:, :]
                    rv = rv[:, :, -cap:, :]
            rpad_b = (
                int(skipped_rp[bi])
                if skipped_rp is not None and bi < len(skipped_rp)
                else 0
            )
            row_pairs.append((rk, rv, rpad_b))
            if rk is not None and rv is not None:
                t_win = max(t_win, int(rk.shape[2]) + rpad_b)
                if sample_k is None:
                    sample_k, sample_v = rk, rv
        if sample_k is None or sample_v is None or t_win <= 0:
            return None, None
        b_size = len(self.rows)
        hk = int(sample_k.shape[1])
        hv = int(sample_v.shape[1])
        dk = int(sample_k.shape[3])
        dv = int(sample_v.shape[3])
        keys = mx.zeros((b_size, hk, t_win, dk), dtype=sample_k.dtype)
        vals = mx.zeros((b_size, hv, t_win, dv), dtype=sample_v.dtype)
        for bi, (rk, rv, rpad_b) in enumerate(row_pairs):
            if rk is None or rv is None:
                continue
            rlen = int(rk.shape[2])
            if rlen <= 0:
                continue
            if left_align:
                keys[bi : bi + 1, :, :rlen, :] = rk
                if dv > 0:
                    vals[bi : bi + 1, :, :rlen, :] = rv
            else:
                end = t_win - rpad_b
                start = end - rlen
                keys[bi : bi + 1, :, start:end, :] = rk
                if dv > 0:
                    vals[bi : bi + 1, :, start:end, :] = rv
        if eval_now:
            pending = self._collect_pending_batch_deps()
            if pending:
                keys = mx.depends(keys, pending)
            if dv > 0:
                mx.async_eval(keys, vals)
            else:
                mx.async_eval(keys)
        return keys, vals

    @property
    def state(
        self,
    ) -> tuple[mx.array | None, mx.array | None, mx.array, mx.array]:
        k, v = self._materialize_padded_kv()
        if k is not None:
            t_win = int(k.shape[2])
            win_lp = mx.array(
                [
                    max(0, t_win - int(r.size()))
                    + (int(qp) if int(r.offset) == 0 else 0)
                    for r, qp in zip(self.rows, self._query_left_pad)
                ],
                dtype=mx.int32,
            )
            return k, v, self.offset, win_lp
        return k, v, self.offset, self.left_padding

    @property
    def meta_state(self) -> tuple[str, str, str, str]:
        t_win = max((int(r.size()) for r in self.rows), default=0)
        return tuple(map(str, (self.max_size, t_win, t_win, False)))  # type: ignore[return-value]

    @classmethod
    def from_state(cls, state: Any, meta_state: Any) -> BatchRotatingKVCache:
        copied = tuple(
            owned_copy(a) if isinstance(a, mx.array) else a for a in state
        )
        arrays = [a for a in copied if isinstance(a, mx.array)]
        if arrays:
            mx.async_eval(*arrays)
        return BatchRotatingKVCache.from_state(copied, meta_state)

    def to_dense_batch(self) -> BatchRotatingKVCache:
        """Materialize a detached dense BatchRotatingKVCache submitted via
        mx.async_eval before any source lease release, preserving cold
        left-padding and batch metadata without incompatible _row_ends."""
        if all(int(r.offset) == 0 for r in self.rows):
            dense = self._finalize_dense_batch(
                BatchRotatingKVCache(self.max_size, list(self._query_left_pad))
            )
            stamp = getattr(self, "_gmlx_cascade", None)
            if stamp is not None:
                dense._gmlx_cascade = stamp
            return self._attach_pending_deps_to_dense(dense)
        dense_rows = [r._detached_dense_copy(eval_now=False) for r in self.rows]
        dense = self._finalize_dense_batch(BatchRotatingKVCache.merge(dense_rows))
        self._attach_pending_deps_to_dense(dense, eval_now=False)
        if dense.keys is not None and dense.values is not None:
            if int(dense.values.shape[-1]) > 0:
                mx.async_eval(dense.keys, dense.values)
            else:
                mx.async_eval(dense.keys)
        if any(
            int(r.offset) == 0 and int(qp) > 0
            for r, qp in zip(self.rows, self._query_left_pad)
        ):
            base_lp = [int(x) for x in dense.left_padding.tolist()]
            base_off = [int(x) for x in dense.offset.tolist()]
            for bi, (r, qp) in enumerate(zip(self.rows, self._query_left_pad)):
                if int(r.offset) == 0 and int(qp) > 0:
                    base_lp[bi] += int(qp)
                    base_off[bi] = -int(qp)
            dense.left_padding = mx.array(base_lp, dtype=mx.int32)
            dense.offset = mx.array(base_off, dtype=mx.int32)
        stamp = getattr(self, "_gmlx_cascade", None)
        if stamp is not None:
            dense._gmlx_cascade = stamp
        return dense

    def size(self) -> int:
        return min(int(self._idx), self.max_size)

    def _row_admit_depth(self, r: Any) -> int:
        return int(r.size())

    def _batch_window_size_for_profile(self) -> int | None:
        return self.max_size


# ---- Prompt-cache helper utilities ------------------------------------------


def _walk_paged_leases(caches: Any) -> list[RowLease]:
    """Return unique RowLeases reachable from ``caches`` (preserving order)."""
    return walk_paged_leases(caches)


def has_paged_layers(caches: Any) -> bool:
    """True if any layer in ``caches`` is an active PagedKVCache."""
    return bool(_walk_paged_leases(caches))


def commit_prompt_cache(
    caches: Any, *, stream: Any = None, committed_offset: int | None = None
) -> None:
    """Idempotently commit all paged leases in ``caches`` (no-op on dense)."""
    for lease in _walk_paged_leases(caches):
        eff_off = committed_offset
        if (
            eff_off is not None
            and getattr(lease.pool, "pool_kind", "dense") == "kvarn"
        ):
            sink_cap = 128
            for ref in list(lease._layers):
                sib = ref()
                if sib is not None and hasattr(sib, "sink_cap"):
                    sink_cap = int(sib.sink_cap)
                    break
            else:
                for owner in lease.live_batch_owners():
                    if hasattr(owner, "sink_cap"):
                        sink_cap = int(owner.sink_cap)
                        break
            eff_off = max(0, (int(eff_off) - sink_cap) // 128) * 128
        lease.pool.commit_lease(
            lease, stream=stream, committed_offset=eff_off
        )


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


def mark_explicit_commit(caches: Any, enabled: bool = True) -> None:
    """Mark all paged leases in ``caches`` as requiring explicit commit()
    before sliding-window front-page eviction (used by speculative decoding)."""
    flag = bool(enabled)
    for lease in _walk_paged_leases(caches):
        lease.explicit_commit = flag


def prepare_paged_capacity(
    caches: Any, extra_rows: int, *, stream: Any = None
) -> None:
    """Ensure every paged lease in ``caches`` holds ``extra_rows`` more rows
    outside any droppable snapshot, moving and submitting via mx.async_eval
    if needed."""
    extra = max(0, int(extra_rows))
    if extra <= 0:
        return
    # Compute sealed-record token targets for kvarn leases (each record group
    # covers 128 tokens past sink_cap) and track batch owners for fallback.
    kvarn_targets: dict[int, int] = {}
    kvarn_write_ranges: dict[int, list[tuple[int, int]]] = {}
    kvarn_batch_owners: dict[int, list[Any]] = {}
    walk_stack: list[Any] = [caches] if caches is not None else []
    seen_w: set[int] = set()
    while walk_stack:
        cur = walk_stack.pop()
        if cur is None or id(cur) in seen_w:
            continue
        seen_w.add(id(cur))
        if getattr(cur, "is_paged_kvarn", False):
            sc = int(getattr(cur, "sink_cap", 128))
            if getattr(cur, "is_paged_batch", False):
                ns_fn = getattr(cur, "n_sealed_row", None)
                for b_i, lease in enumerate(getattr(cur, "leases", ())):
                    if lease is None:
                        continue
                    end_b = (
                        int(cur.ends[b_i])
                        if b_i < len(getattr(cur, "ends", ()))
                        else 0
                    )
                    cur_b = (
                        int(ns_fn(b_i)) * 128
                        if callable(ns_fn) and b_i < len(getattr(cur, "ends", ()))
                        else 0
                    )
                    tgt = max(0, (end_b + extra - sc) // 128) * 128
                    lid = id(lease)
                    kvarn_targets[lid] = max(kvarn_targets.get(lid, 0), tgt)
                    if tgt > cur_b:
                        kvarn_write_ranges.setdefault(lid, []).append((cur_b, tgt))
                    kvarn_batch_owners.setdefault(lid, []).append(cur)
            elif hasattr(cur, "_lease"):
                cur_b = int(getattr(cur, "n_sealed", 0)) * 128
                tgt = max(0, (int(getattr(cur, "offset", 0)) + extra - sc) // 128) * 128
                lid = id(cur._lease)
                kvarn_targets[lid] = max(kvarn_targets.get(lid, 0), tgt)
                if tgt > cur_b:
                    kvarn_write_ranges.setdefault(lid, []).append((cur_b, tgt))
            continue
        if isinstance(cur, (list, tuple)):
            walk_stack.extend(cur)
        else:
            for attr in ("caches", "rows"):
                sub = getattr(cur, attr, None)
                if isinstance(sub, (list, tuple)):
                    walk_stack.extend(sub)

    for lease in _walk_paged_leases(caches):
        if lease.released:
            continue
        max_table_rows = int(lease.pool.max_pages_per_row) * int(
            lease.pool.page_size
        )
        is_kvarn = getattr(lease.pool, "pool_kind", "dense") == "kvarn"
        if is_kvarn:
            target_rec = kvarn_targets.get(id(lease), 0)
            if target_rec <= 0 and not lease.admitted:
                continue
            cur_rec = int(lease.offset) if lease.admitted else int(lease.pending_len)
            if max_table_rows > 0 and cur_rec < max_table_rows:
                target_rec = min(target_rec, max_table_rows)
            if not lease.admitted and target_rec > 0:
                # Bind allocated KVarN layers before admitting so the new
                # extent allocates its slabs outside paged_no_grow.
                bound_any = any(
                    lease.pool.layer_streams(li) is not None
                    for li in range(lease.pool.num_layers)
                )
                cand_layers: list[Any] = list(
                    kvarn_batch_owners.get(id(lease), ())
                )
                for ref in list(lease._layers):
                    sib = ref()
                    if sib is not None:
                        cand_layers.append(sib)
                for layer_obj in cand_layers:
                    if (
                        getattr(layer_obj, "stage_k", None) is not None
                        and hasattr(layer_obj, "_bind_records_if_needed")
                    ):
                        layer_obj._bind_records_if_needed(
                            int(layer_obj.stage_k.shape[1]),
                            layer_obj.head_dim,
                        )
                        bound_any = True
                if not bound_any:
                    continue
            if not lease.admitted:
                lease.pool.admit_lease(
                    lease, max(int(lease.pending_len), target_rec), stream=stream
                )
            if lease.admitted and target_rec > 0:
                is_rollback = bool(
                    lease.trimmed and 0 < int(lease.max_written)
                )
                is_shared_cow = any(
                    lease.pool.would_overwrite_shared(
                        lease, s_b, min(e_b, target_rec)
                    )
                    for s_b, e_b in kvarn_write_ranges.get(
                        id(lease), ((lease.offset, target_rec),)
                    )
                    if min(e_b, target_rec) > s_b
                )
                if is_rollback or is_shared_cow:
                    lease.pool.ensure_capacity(
                        lease,
                        max(int(lease.offset), target_rec),
                        stream=stream,
                        for_rollback=is_rollback,
                        force_move=True,
                    )
                elif target_rec > lease.capacity_rows:
                    lease.pool.ensure_capacity(lease, target_rec, stream=stream)
            continue
        if (
            lease.admitted
            and lease.window_size > 0
            and not lease.trimmed
            and int(lease.committed) >= int(lease.window_size)
        ):
            lease.pool.pop_window_front_pages(lease, stream=stream)
        max_abs = int(lease.start_pos) + max_table_rows
        if not lease.admitted:
            base_off = max(int(lease.pending_len), int(lease.offset))
            target_off = base_off + extra
            if max_table_rows > 0 and base_off < max_abs:
                target_off = min(target_off, max_abs)
            lease.pool.admit_lease(lease, target_off, stream=stream)
        if lease.admitted:
            if (
                lease.window_size > 0
                and not lease.trimmed
                and int(lease.committed) >= int(lease.window_size)
            ):
                lease.pool.pop_window_front_pages(lease, stream=stream)
            max_abs = int(lease.start_pos) + max_table_rows
            cur_off = int(lease.offset)
            target_off = cur_off + extra
            if max_table_rows > 0 and cur_off < max_abs:
                target_off = min(target_off, max_abs)
            min_sib = lease.min_live_sibling_offset()
            cow_start = (
                min(cur_off, min_sib) if min_sib is not None else cur_off
            )
            is_rollback = bool(
                lease.trimmed
                and int(lease.start_pos) < int(lease.max_written)
            )
            is_shared_cow = lease.pool.would_overwrite_shared(
                lease, cow_start, target_off
            )
            if not is_shared_cow:
                for ref in list(lease._layers):
                    sib = ref()
                    if sib is not None and getattr(sib, "is_paged_qsa", False):
                        r_q = max(1, int(getattr(sib, "ratio", 1) or 1))
                        blk_start = int(getattr(sib, "_n_blocks", 0) or 0) * r_q
                        blk_end = (target_off // r_q) * r_q
                        if (
                            blk_end > blk_start
                            and lease.pool.would_overwrite_shared(
                                lease,
                                blk_start,
                                blk_end,
                                row_granularity=r_q,
                            )
                        ):
                            is_shared_cow = True
                            break
            if is_rollback or is_shared_cow:
                lease.pool.ensure_capacity(
                    lease,
                    target_off,
                    stream=stream,
                    for_rollback=is_rollback,
                    force_move=True,
                )
            elif (target_off - int(lease.start_pos)) > lease.capacity_rows:
                lease.pool.ensure_capacity(lease, target_off, stream=stream)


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


def paged_caches_of(caches: Any) -> list[Any]:
    """Return top-level single-row paged cache layers in list order."""
    if not isinstance(caches, (list, tuple)):
        return []
    return [
        c
        for c in caches
        if getattr(c, "is_paged", False) and not getattr(c, "is_paged_batch", False)
    ]


def restore_disk_layers_to_paged(
    pool: PagePool,
    layer_keys: list[mx.array],
    layer_values: list[mx.array],
    prefix_len: int,
    *,
    chunk_tokens: int = 1024,
    kv_quant_config: dict[str, Any] | None = None,
    unsupported_mask: Sequence[bool] | None = None,
) -> list[Any]:
    """Scatter disk-restored per-layer K/V into a fresh PagedKVCache /
    PagedQuantizedKVCache stack in chunks (one-chunk transient) and commit."""
    n_layers = len(layer_keys)
    plen = int(prefix_len)
    if len(layer_values) != n_layers or plen < 0:
        raise ValueError("disk restore layer_keys/layer_values mismatch")
    for li in range(n_layers):
        if (
            int(layer_keys[li].shape[2]) < plen
            or int(layer_values[li].shape[2]) < plen
        ):
            raise ValueError(
                f"disk restore layer {li} length mismatch: expected >= {plen}, "
                f"got K={int(layer_keys[li].shape[2])} V={int(layer_values[li].shape[2])}"
            )
    if getattr(pool, "pool_kind", "dense") != "dense":
        raise ValueError(
            f"restore_disk_layers_to_paged requires pool_kind='dense', "
            f"got {getattr(pool, 'pool_kind', None)!r}"
        )
    if (
        getattr(pool, "_kvarn_held_fp16_only", False)
        and n_layers > int(pool.num_layers)
    ):
        raise ValueError(
            f"restore_disk_layers_to_paged refused to expand held-fp16 pool "
            f"from {int(pool.num_layers)} to {n_layers} layers"
        )
    pool_qcfg = getattr(pool, "kv_quant_config", None)
    if kv_quant_config is None:
        if (
            isinstance(pool_qcfg, dict)
            and pool_qcfg.get("scheme") == "uniform"
            and pool_qcfg.get("bits") is not None
        ):
            kv_quant_config = pool_qcfg
    if unsupported_mask is None:
        if isinstance(kv_quant_config, dict) and "unsupported_mask" in kv_quant_config:
            unsupported_mask = kv_quant_config["unsupported_mask"]
        elif isinstance(pool_qcfg, dict) and "unsupported_mask" in pool_qcfg:
            unsupported_mask = pool_qcfg["unsupported_mask"]
    quant_mask = None
    if isinstance(kv_quant_config, dict) and "quant_mask" in kv_quant_config:
        quant_mask = kv_quant_config["quant_mask"]
    elif isinstance(pool_qcfg, dict) and "quant_mask" in pool_qcfg:
        quant_mask = pool_qcfg["quant_mask"]
    use_q = kv_quant_config is not None
    if use_q and not uniform_kv_quant_matches_pool(kv_quant_config, pool_qcfg):
        raise ValueError(
            "restore_disk_layers_to_paged kv_quant_config does not match pool"
        )
    if not use_q and isinstance(pool_qcfg, dict) and pool_qcfg.get("scheme") is not None:
        raise ValueError(
            "restore_disk_layers_to_paged requires unquantized pool for fp16 restore"
        )
    q_bits = 0
    q_group = 64
    if use_q:
        assert kv_quant_config is not None
        q_bits = int(round(float(kv_quant_config["bits"])))
        parsed_gs = _parse_group_size(kv_quant_config)
        if parsed_gs is None:
            raise ValueError(
                "restore_disk_layers_to_paged kv_quant_config has invalid group_size"
            )
        q_group = parsed_gs
    # Validate per-layer eligibility and stream compatibility before calling
    # pool.ensure_num_layers(n_layers) so a mismatch never mutates pool width.
    layer_is_q: list[bool] = []
    layer_is_unsup: list[bool] = []
    from gmlx.cache.kv_cache import should_quantize_kv_layer

    for i in range(n_layers):
        if pool.is_layer_refused(i):
            raise ValueError(f"disk restore layer {i} is refused on paged pool")
        st_l = pool.layer_streams(i) if i < int(pool.num_layers) else None
        if use_q:
            is_unsup = bool(
                unsupported_mask is not None
                and i < len(unsupported_mask)
                and unsupported_mask[i]
            )
            if st_l is not None:
                if len(st_l) == 6:
                    is_q_layer = True
                elif len(st_l) == 2:
                    is_q_layer = False
                else:
                    raise ValueError(
                        f"disk restore layer {i} has unexpected stream count {len(st_l)}"
                    )
            elif quant_mask is not None and i < len(quant_mask):
                is_q_layer = (not is_unsup) and bool(quant_mask[i])
            elif unsupported_mask is not None and i < len(unsupported_mask):
                is_q_layer = (not is_unsup) and should_quantize_kv_layer(
                    i, n_layers
                )
            elif n_layers > 2 and i == n_layers - 1:
                is_q_layer = False
            else:
                raise ValueError(
                    f"disk restore layer {i} is unbound on uniform paged pool "
                    "without unsupported_mask"
                )
            layer_is_q.append(is_q_layer)
            layer_is_unsup.append(is_unsup)
        else:
            ok_counts = (1, 2) if bool(getattr(pool, "allow_latent", False)) else (2,)
            if st_l is not None and len(st_l) not in ok_counts:
                raise ValueError(
                    f"disk restore layer {i} has unexpected stream count {len(st_l)}"
                )
            layer_is_q.append(False)
            layer_is_unsup.append(False)

    pool.ensure_num_layers(n_layers)
    lease = pool.create_lease()
    lease.set_admission_hint(plen, 0)
    try:
        if use_q:
            from gmlx.cache.paged_quant import PagedQuantizedKVCache

            out: list[Any] = []
            for i in range(n_layers):
                if layer_is_q[i]:
                    out.append(
                        PagedQuantizedKVCache.create(
                            pool, lease, i, group_size=q_group, bits=q_bits
                        )
                    )
                else:
                    pk = PagedKVCache.create(pool, lease, i)
                    if layer_is_unsup[i]:
                        object.__setattr__(pk, "kv_quant_unsupported", True)
                    out.append(pk)
        else:
            out = [PagedKVCache.create(pool, lease, i) for i in range(n_layers)]
    except BaseException:
        lease.release()
        raise
    step = max(1, int(chunk_tokens))
    from gmlx.eval_guard import guard

    try:
        for start in range(0, plen, step):
            end = min(plen, start + step)
            outs: list[mx.array] = []
            for li in range(n_layers):
                k_chunk = mx.contiguous(layer_keys[li][..., start:end, :])
                v_raw = layer_values[li][..., start:end, :]
                v_chunk = (
                    mx.contiguous(v_raw)
                    if int(v_raw.shape[-1]) > 0
                    else mx.zeros(v_raw.shape, dtype=v_raw.dtype)
                )
                out[li].update_and_fetch(k_chunk, v_chunk)
                outs.extend(out[li].pool_eval_arrays())
            if outs:
                guard.eval(*outs, site="paged-disk-restore", owner="scratch")
        for li in range(n_layers):
            if int(out[li].offset) != plen:
                raise ValueError(
                    f"disk restore layer {li} assembled offset {int(out[li].offset)} != {plen}"
                )
        commit_prompt_cache(out)
    except BaseException:
        from gmlx.cache.kv_cache import release_prompt_cache

        release_prompt_cache(out)
        raise
    return out


def restore_disk_window_layers_to_paged(
    pool: PagePool,
    layer_keys: list[mx.array],
    layer_values: list[mx.array],
    offset: int,
    max_sizes: Sequence[int],
) -> list[PagedWindowKVCache]:
    """Scatter disk-restored per-layer canonical window K/V into a fresh
    PagedWindowKVCache stack sharing one window RowLease, then commit."""
    n_layers = len(layer_keys)
    pool.ensure_num_layers(n_layers)
    max_w = max((int(w) for w in max_sizes), default=0)
    lease = pool.create_lease(window_size=max_w)
    out: list[PagedWindowKVCache] = []
    from gmlx.eval_guard import guard

    try:
        out = [
            PagedWindowKVCache.create(pool, lease, i, max_size=int(max_sizes[i]))
            for i in range(n_layers)
        ]
        outs: list[mx.array] = []
        for li in range(n_layers):
            out[li].restore_dense_kv(layer_keys[li], layer_values[li], int(offset))
            outs.extend(out[li].pool_eval_arrays())
        if outs:
            guard.eval(*outs, site="paged-window-disk-restore", owner="scratch")
        commit_prompt_cache(out)
    except BaseException:
        from gmlx.cache.kv_cache import release_prompt_cache

        release_prompt_cache(out)
        lease.release()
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


def _model_config_objs(model: Any) -> tuple[list[Any], list[Any]]:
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
            tc = (
                c.get("text_config")
                if isinstance(c, dict)
                else getattr(c, "text_config", None)
            )
            if tc is not None:
                cfg_objs.append(tc)
    return candidates, cfg_objs


def _resolve_model_context_length(model: Any, base_ctx: int) -> tuple[int, str]:
    """Resolve maximum context length and model_type across wrapper chains and
    nested VLM text_config / language_model.{config,args} objects."""
    ctx = int(base_ctx)
    model_type = ""
    _, cfg_objs = _model_config_objs(model)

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


def _resolve_model_dense_head_dim(model: Any) -> int | None:
    """Resolve the full-attention head dimension across model wrappers and
    nested VLM text_config objects, or None when unavailable."""
    _, cfg_objs = _model_config_objs(model)
    for attr in ("global_head_dim", "head_dim"):
        for cfg in cfg_objs:
            v = _read_cfg_int(cfg, attr)
            if v is not None and v > 0:
                return v
    for cfg in cfg_objs:
        hidden = _read_cfg_int(cfg, "hidden_size")
        heads = _read_cfg_int(cfg, "num_attention_heads")
        if (
            hidden is not None
            and heads is not None
            and hidden > 0
            and heads > 0
            and hidden % heads == 0
        ):
            return hidden // heads
    return None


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

_REQUIRED_KQ_KVARN_POOL_OPS = (
    "sdpa_decode_gqa_kvarn_pool",
    "sdpa_fa_verify_kvarn_pool",
)

_REQUIRED_KQ_LATENT_POOL_OPS = (
    "kv_pool_gather_rows",
    "sdpa_fa_indexed_pool",
    "sdpa_sparse_decode_pool",
    "sdpa_sparse_prefill_pool",
    "dsa_indexer_score_decode_pool",
)

_REQUIRED_KQ_QSA_POOL_OPS = (
    "qsa_batch_dense_attend_pool",
    "qsa_batch_sparse_select_pool",
    "qsa_batch_sparse_attend_pool",
    "sdpa_paged_rows_pool",
    "dsa_indexer_score_decode_pool",
)


def kq_has_paged_pool_ops(kq_mod: Any = None) -> bool:
    """True when the installed mlx_kquant exposes base paged KV pool ops."""
    if kq_mod is None:
        try:
            import mlx_kquant as kq_mod
        except ImportError:
            return False
    return all(hasattr(kq_mod, name) for name in _REQUIRED_KQ_POOL_OPS)


def kq_has_paged_batch_ops(kq_mod: Any = None) -> bool:
    """True when the installed mlx_kquant exposes batched paged KV pool SDPA ops."""
    if kq_mod is None:
        try:
            import mlx_kquant as kq_mod
        except ImportError:
            return False
    return kq_has_paged_pool_ops(kq_mod) and all(
        hasattr(kq_mod, name) for name in _REQUIRED_KQ_BATCH_POOL_OPS
    )


def kq_has_paged_kvarn_ops(kq_mod: Any = None) -> bool:
    """True when the installed mlx_kquant exposes paged KVarN pool SDPA ops."""
    if kq_mod is None:
        try:
            import mlx_kquant as kq_mod
        except ImportError:
            return False
    return kq_has_paged_batch_ops(kq_mod) and all(
        hasattr(kq_mod, name) for name in _REQUIRED_KQ_KVARN_POOL_OPS
    )


def kq_has_paged_latent_ops(kq_mod: Any = None) -> bool:
    """True when the installed mlx_kquant exposes paged MLA / indexer pool ops."""
    if kq_mod is None:
        try:
            import mlx_kquant as kq_mod
        except ImportError:
            return False
    return kq_has_paged_batch_ops(kq_mod) and all(
        hasattr(kq_mod, name) for name in _REQUIRED_KQ_LATENT_POOL_OPS
    )


def kq_has_paged_qsa_ops(kq_mod: Any = None) -> bool:
    """True when the installed mlx_kquant exposes paged QSA sparse pool ops."""
    if kq_mod is None:
        try:
            import mlx_kquant as kq_mod
        except ImportError:
            return False
    return kq_has_paged_batch_ops(kq_mod) and all(
        hasattr(kq_mod, name) for name in _REQUIRED_KQ_QSA_POOL_OPS
    )


def _get_cache_at_path(stack: list[Any], path: tuple[int, ...]) -> Any:
    cur: Any = stack[path[0]]
    for idx in path[1:]:
        cur = cur.caches[idx]
    return cur


def _set_cache_at_path(stack: list[Any], path: tuple[int, ...], val: Any) -> None:
    if len(path) == 1:
        stack[path[0]] = val
        return
    from .kv_cache import CacheList

    def _rebuild(node: Any, sub_path: tuple[int, ...], new_val: Any) -> Any:
        members = list(node.caches)
        if len(sub_path) == 1:
            members[sub_path[0]] = new_val
        else:
            members[sub_path[0]] = _rebuild(members[sub_path[0]], sub_path[1:], new_val)
        rebuilt = _copy_template_flags(CacheList(*members), node)
        stamp = getattr(node, "_gmlx_cascade", None)
        if stamp is not None:
            rebuilt._gmlx_cascade = stamp
        return rebuilt

    stack[path[0]] = _rebuild(stack[path[0]], path[1:], val)


def _iter_aligned_leaf_paths(
    paged_stack: list[Any], dense_stack: list[Any]
) -> list[tuple[tuple[int, ...], Any, Any]]:
    pairs: list[tuple[tuple[int, ...], Any, Any]] = []

    def _walk(prefix: tuple[int, ...], ca: Any, cb: Any) -> None:
        ca_sub = getattr(ca, "caches", None)
        cb_sub = getattr(cb, "caches", None)
        if (
            isinstance(ca_sub, (list, tuple))
            and isinstance(cb_sub, (list, tuple))
            and len(ca_sub) == len(cb_sub)
        ):
            for j, (sa, sb) in enumerate(zip(ca_sub, cb_sub)):
                _walk((*prefix, j), sa, sb)
            return
        pairs.append((prefix, ca, cb))

    for i, (ca, cb) in enumerate(zip(paged_stack, dense_stack)):
        _walk((i,), ca, cb)
    return pairs


def ingest_dense_stack_for_paged_batch(
    paged_stack: list[Any], dense_stack: list[Any]
) -> list[Any] | None:
    """Ingest incoming dense BatchKVCache / KVCache / BatchRotatingKVCache /
    RotatingKVCache / BatchQuantizedKVCache / QuantizedKVCache /
    BatchKVarNKVCache / KVarNKVCache / BatchQSAKVCache / QSAKVCache rows into
    their target PagePools with one shared RowLease per (incoming row, pool)
    so a dense row joining an active paged batch does not copy the live paged
    batch to dense."""
    from .kv_cache import (
        BatchKVCache,
        BatchQuantizedKVCache,
        BatchRotatingKVCache,
        BufferedRotatingKVCache,
        KVCache,
        QuantizedKVCache,
        RotatingKVCache,
    )
    from .kvarn_cache import BatchKVarNKVCache, KVarNKVCache
    from .paged_kvarn import (
        PagedBatchKVarNKVCache as _PagedBatchKVarNKVCache,
        PagedKVarNKVCache as _PagedKVarNKVCache,
    )
    from .paged_quant import (
        PagedBatchQuantizedKVCache as _PagedBatchQuantizedKVCache,
        PagedQuantizedKVCache as _PagedQuantizedKVCache,
    )

    if not paged_stack or not dense_stack or len(paged_stack) != len(dense_stack):
        return None
    if _entry_has_force_dense(dense_stack):
        return None
    # Group layers to ingest by pool id so dense, window, kvarn, and qsa pools
    # each get one shared RowLease per incoming row.
    pool_groups: dict[
        int, tuple[PagePool, list[tuple[tuple[int, ...], str, bool]]]
    ] = {}
    b_in: int | None = None
    leaf_pairs = _iter_aligned_leaf_paths(paged_stack, dense_stack)
    for path, ca, cb in leaf_pairs:
        ca_pool = getattr(ca, "pool", None)
        ca_allow_unsup = bool(
            getattr(ca, "is_paged_qsa", False)
            or (ca_pool is not None and getattr(ca_pool, "allow_latent", False))
        )
        ca_is_paged = (
            getattr(ca, "is_paged_batch", False)
            or getattr(ca, "is_paged", False)
        ) and (ca_allow_unsup or not getattr(ca, "kv_quant_unsupported", False))
        if not ca_is_paged or ca_pool is None:
            continue
        if getattr(cb, "is_paged_batch", False) or getattr(cb, "is_paged", False):
            continue
        pool: PagePool = ca_pool
        if not pool.supports_paged_view or not kq_has_paged_batch_ops(pool._kq):
            return None
        if getattr(ca, "is_paged_qsa", False):
            # Hybrid qwen4_exp sets dense_lift=True on QSA layers so B>=2
            # batches run on BatchKVCache; skip QSA ingest so other sibling
            # layers still ingest cleanly.
            if (
                getattr(ca, "dense_lift", False)
                or getattr(cb, "dense_lift", False)
                or any(
                    getattr(r, "dense_lift", False)
                    for r in getattr(ca, "rows", ())
                )
                or any(
                    getattr(r, "dense_lift", False)
                    for r in getattr(cb, "rows", ())
                )
            ):
                continue
            kind = "qsa"
            if not kq_has_paged_qsa_ops(pool._kq):
                return None
            cb_cls = type(cb).__name__
            is_dense_batch = cb_cls == "BatchQSAKVCache"
            is_dense_single = cb_cls == "QSAKVCache"
            if not (is_dense_batch or is_dense_single):
                return None
            ca_ratio = int(getattr(ca, "ratio", 0) or 0)
            if is_dense_batch:
                cb_rows = getattr(cb, "rows", ())
                if not cb_rows or not all(
                    int(getattr(r, "ratio", 0) or 0) == ca_ratio
                    for r in cb_rows
                ):
                    return None
                b_cur = len(cb_rows)
            else:
                if int(getattr(cb, "ratio", 0) or 0) != ca_ratio:
                    return None
                b_cur = 1
        elif getattr(ca, "is_paged_window", False):
            kind = "window"
            is_dense_batch = type(cb) is BatchRotatingKVCache
            is_dense_single = (
                type(cb) in (RotatingKVCache, BufferedRotatingKVCache)
                and int(getattr(cb, "keep", 0) or 0) == 0
            )
            if not (is_dense_batch or is_dense_single):
                return None
            if int(getattr(cb, "max_size", 0) or 0) != int(ca.max_size):
                return None
            b_cur = (
                int(getattr(cb, "batch_size", len(getattr(cb, "ends", ()))))
                if is_dense_batch
                else 1
            )
        elif getattr(ca, "is_paged_quant", False):
            kind = "quant"
            is_dense_batch = type(cb) is BatchQuantizedKVCache
            is_dense_single = type(cb) is QuantizedKVCache
            if not (is_dense_batch or is_dense_single):
                return None
            if (
                int(getattr(cb, "bits", 0) or 0) != int(ca.bits)
                or int(getattr(cb, "group_size", 0) or 0) != int(ca.group_size)
            ):
                return None
            b_cur = (
                int(getattr(cb, "batch_size", len(getattr(cb, "ends", ()))))
                if is_dense_batch
                else 1
            )
        elif getattr(ca, "is_paged_kvarn", False):
            kind = "kvarn"
            if not kq_has_paged_kvarn_ops(pool._kq):
                return None
            is_dense_batch = type(cb) in (BatchKVarNKVCache, BatchKVCache)
            is_dense_single = type(cb) in (KVarNKVCache, KVCache)
            if not (is_dense_batch or is_dense_single):
                return None
            b_cur = (
                int(getattr(cb, "batch_size", len(getattr(cb, "ends", ()))))
                if is_dense_batch
                else 1
            )
        elif getattr(ca, "is_paged_nemochonk", False):
            kind = "nemochonk"
            cb_cls = type(cb).__name__
            is_dense_batch = cb_cls == "BatchNemochonkAttnCache"
            is_dense_single = cb_cls == "NemochonkAttnCache"
            if not (is_dense_batch or is_dense_single):
                return None
            if is_dense_batch:
                cb_rows = getattr(cb, "rows", ())
                if not cb_rows:
                    return None
                b_cur = len(cb_rows)
            else:
                b_cur = 1
        elif getattr(ca, "is_paged_hy_v4", False) or (
            type(ca).__name__ == "BatchHyV4KVCache"
        ):
            # HyV4 uses BatchHyV4KVCache whose extend() joins mixed paged and
            # dense rows zero-copy; return None so sibling indexer leaves inside
            # the same CacheList are not converted to PagedBatchKVCache.
            return None
        elif getattr(ca, "is_paged_msa", False):
            # MSA uses RowBatchCache whose extend() keeps mixed rows cleanly
            # without copying.
            continue
        else:
            kind = "dense"
            is_dense_batch = type(cb) is BatchKVCache
            is_dense_single = (
                type(cb) is KVCache
                or type(cb).__name__ == "HyV4FlashKVCache"
            )
            if not (is_dense_batch or is_dense_single):
                return None
            b_cur = (
                int(getattr(cb, "batch_size", len(getattr(cb, "ends", ()))))
                if is_dense_batch
                else 1
            )
        is_single_nested = len(path) > 1 and bool(is_dense_single)
        if b_in is None:
            b_in = b_cur
        elif b_cur != b_in:
            return None
        grp = pool_groups.get(id(pool))
        if grp is None:
            pool_groups[id(pool)] = (pool, [(path, kind, is_single_nested)])
        else:
            grp[1].append((path, kind, is_single_nested))

    if not pool_groups or not b_in:
        return None

    all_leases: list[RowLease] = []
    out = list(dense_stack)

    def _apply_ingest_flags(dst: Any, ca_in: Any, cb_in: Any) -> None:
        _copy_template_flags(dst, ca_in)
        _copy_template_flags(dst, cb_in)
        for src in (ca_in, cb_in):
            for r_s in getattr(src, "rows", ()) or ():
                _copy_template_flags(dst, r_s)

    try:
        for pool, items in pool_groups.values():
            max_w = max(
                (
                    int(_get_cache_at_path(paged_stack, path).max_size)
                    for path, kind, _ in items
                    if kind == "window"
                ),
                default=0,
            )
            leases = [
                pool.create_lease(window_size=max_w) for _ in range(b_in)
            ]
            for lease in leases:
                lease.set_hit_route("batch")
            all_leases.extend(leases)
            for path, kind, is_single_nested in items:
                ca = _get_cache_at_path(paged_stack, path)
                cb = _get_cache_at_path(dense_stack, path)
                li = int(ca.layer_idx)
                if kind == "qsa":
                    from gmlx.cache.paged_qsa import PagedBatchQSAKVCache

                    wrapped = PagedBatchQSAKVCache.ingest_dense_qsa_for_batch(
                        pool, leases, li, cb
                    )
                    for r_qsa in wrapped.rows:
                        _apply_ingest_flags(r_qsa, ca, cb)
                    _apply_ingest_flags(wrapped, ca, cb)
                    if is_single_nested and len(wrapped.rows) == 1:
                        wrapped = wrapped.rows[0]
                elif kind == "nemochonk":
                    from gmlx.cache.paged_latent import (
                        PagedBatchNemochonkAttnCache,
                    )

                    wrapped = (
                        PagedBatchNemochonkAttnCache.ingest_dense_nemochonk_for_batch(
                            pool, leases, li, cb
                        )
                    )
                    for r_nm in wrapped.rows:
                        _apply_ingest_flags(r_nm, ca, cb)
                    _apply_ingest_flags(wrapped, ca, cb)
                    if is_single_nested and len(wrapped.rows) == 1:
                        wrapped = wrapped.rows[0]
                elif kind == "window":
                    w = int(ca.max_size)
                    win_rows: list[PagedWindowKVCache] = []
                    cb_has_keys = getattr(cb, "keys", None) is not None
                    for bi in range(b_in):
                        rc_w = PagedWindowKVCache.create(
                            pool, leases[bi], li, w, template=ca
                        )
                        _apply_ingest_flags(rc_w, ca, cb)
                        if cb_has_keys:
                            ex = (
                                cb.extract(bi)
                                if type(cb) is BatchRotatingKVCache
                                else cb
                            )
                            if ex.keys is not None and int(ex.offset) > 0:
                                tk = (
                                    ex._temporal_order(ex.keys)
                                    if hasattr(ex, "_temporal_order")
                                    else ex.keys
                                )
                                tv = (
                                    ex._temporal_order(ex.values)
                                    if hasattr(ex, "_temporal_order")
                                    else ex.values
                                )
                                rc_w.restore_dense_kv(tk, tv, int(ex.offset))
                        win_rows.append(rc_w)
                    if is_single_nested and len(win_rows) == 1:
                        wrapped = win_rows[0]
                    else:
                        lp_raw = getattr(cb, "left_padding", None)
                        lp_list = (
                            [max(0, int(x)) for x in lp_raw.tolist()]
                            if isinstance(lp_raw, mx.array)
                            else None
                        )
                        all_cold_w = all(int(r.offset) == 0 for r in win_rows)
                        cb_offs_w = getattr(cb, "offset", None)
                        cold_lp_w = lp_list
                        if all_cold_w and isinstance(cb_offs_w, mx.array):
                            offs_w = [int(x) for x in cb_offs_w.tolist()]
                            if len(offs_w) == b_in:
                                cold_lp_w = [max(0, -x) for x in offs_w]
                        wrapped = PagedBatchWindowKVCache(
                            pool,
                            li,
                            win_rows,
                            w,
                            left_padding=cold_lp_w if all_cold_w else None,
                            template=ca,
                        )
                        _apply_ingest_flags(wrapped, ca, cb)
                        if not all_cold_w:
                            cb_offs = getattr(cb, "offset", None)
                            if isinstance(cb_offs, mx.array):
                                offs_list = [int(x) for x in cb_offs.tolist()]
                                if len(offs_list) == b_in:
                                    q_pads = [
                                        max(0, -offs_list[bi])
                                        if int(win_rows[bi].offset) == 0
                                        else 0
                                        for bi in range(b_in)
                                    ]
                                    if any(q_pads):
                                        object.__setattr__(
                                            wrapped, "_query_left_pad", q_pads
                                        )
                                        wrapped._set_pads(
                                            [
                                                p + q
                                                for p, q in zip(
                                                    wrapped._pads, q_pads
                                                )
                                            ]
                                        )
                                        wrapped._rebind_offset()
                        rp = getattr(cb, "_right_padding", None)
                        if rp is not None:
                            wrapped._right_padding = mx.array(rp, dtype=mx.int32)
                elif kind == "quant":
                    in_qrows: list[_PagedQuantizedKVCache] = []
                    cb_has_keys = getattr(cb, "keys", None) is not None
                    for bi in range(b_in):
                        rc_q = _PagedQuantizedKVCache.create(
                            pool,
                            leases[bi],
                            li,
                            group_size=int(ca.group_size),
                            bits=int(ca.bits),
                            template=ca,
                        )
                        _apply_ingest_flags(rc_q, ca, cb)
                        if cb_has_keys:
                            ex = (
                                cb.extract(bi)
                                if type(cb) is BatchQuantizedKVCache
                                else cb
                            )
                            if ex.keys is not None and int(ex.offset) > 0:
                                rc_q.restore_quantized_kv(
                                    ex.keys, ex.values, int(ex.offset)
                                )
                        in_qrows.append(rc_q)
                    if is_single_nested and len(in_qrows) == 1:
                        wrapped = in_qrows[0]
                    else:
                        lp_raw = getattr(cb, "left_padding", None)
                        lp = (
                            [int(x) for x in lp_raw.tolist()]
                            if isinstance(lp_raw, mx.array)
                            else None
                        )
                        all_cold_q = all(int(r.offset) == 0 for r in in_qrows)
                        q_pads_q: list[int] | None = None
                        cb_offs_q = getattr(cb, "offset", None)
                        if all_cold_q and isinstance(cb_offs_q, mx.array):
                            offs_q = [int(x) for x in cb_offs_q.tolist()]
                            if len(offs_q) == b_in:
                                lp = [max(0, -x) for x in offs_q]
                        elif not all_cold_q and isinstance(cb_offs_q, mx.array):
                            offs_list = [int(x) for x in cb_offs_q.tolist()]
                            if len(offs_list) == b_in:
                                cand_q = [
                                    max(0, -offs_list[bi])
                                    if int(in_qrows[bi].offset) == 0
                                    else 0
                                    for bi in range(b_in)
                                ]
                                if any(cand_q):
                                    q_pads_q = cand_q
                        base_lp_q = (
                            [max(0, p - q) for p, q in zip(lp, q_pads_q)]
                            if (lp is not None and q_pads_q is not None)
                            else lp
                        )
                        wrapped = _PagedBatchQuantizedKVCache(
                            pool,
                            li,
                            in_qrows,
                            group_size=int(ca.group_size),
                            bits=int(ca.bits),
                            left_padding=base_lp_q,
                            template=ca,
                        )
                        _apply_ingest_flags(wrapped, ca, cb)
                        if q_pads_q is not None:
                            object.__setattr__(
                                wrapped, "_query_left_pad", q_pads_q
                            )
                            if lp is not None:
                                wrapped._set_pads(lp)
                            wrapped._rebind_offset()
                        rp = getattr(cb, "_right_padding", None)
                        if rp is not None:
                            wrapped._right_padding = mx.array(rp, dtype=mx.int32)
                elif kind == "kvarn":
                    cb_empty_kv_batch = (
                        (type(cb) is BatchKVarNKVCache and not cb._allocated())
                        or (type(cb) is BatchKVCache and cb.keys is None)
                    )
                    if cb_empty_kv_batch:
                        if is_single_nested and b_in == 1:
                            wrapped = _PagedKVarNKVCache.create(
                                pool,
                                leases[0],
                                li,
                                k_bits=int(ca.k_bits),
                                v_bits=int(ca.v_bits),
                                tail_tokens=int(ca.tail_cap),
                                sink_tokens=int(ca.sink_cap),
                                template=ca,
                            )
                            _apply_ingest_flags(wrapped, ca, cb)
                        else:
                            if type(cb) is BatchKVarNKVCache:
                                cold_pads = list(cb._pads)
                            else:
                                lp_raw_k = getattr(cb, "left_padding", None)
                                cold_pads = (
                                    [max(0, int(x)) for x in lp_raw_k.tolist()]
                                    if isinstance(lp_raw_k, mx.array)
                                    else [0] * b_in
                                )
                            wrapped = _PagedBatchKVarNKVCache(
                                pool,
                                li,
                                leases,
                                cold_pads,
                                k_bits=int(ca.k_bits),
                                v_bits=int(ca.v_bits),
                                tail_tokens=int(ca.tail_cap),
                                sink_tokens=int(ca.sink_cap),
                            )
                            _apply_ingest_flags(wrapped, ca, cb)
                            rp_k = getattr(cb, "_right_padding", None)
                            if rp_k is not None:
                                wrapped._right_padding = (
                                    [int(x) for x in rp_k.tolist()]
                                    if isinstance(rp_k, mx.array)
                                    else list(rp_k)
                                )
                    else:
                        target_params = (
                            int(ca.k_bits),
                            int(ca.v_bits),
                            int(ca.sink_cap),
                            int(ca.tail_cap),
                        )
                        kv_rows: list[_PagedKVarNKVCache] = []
                        for bi in range(b_in):
                            rc_k = _PagedKVarNKVCache.create(
                                pool,
                                leases[bi],
                                li,
                                k_bits=int(ca.k_bits),
                                v_bits=int(ca.v_bits),
                                tail_tokens=int(ca.tail_cap),
                                sink_tokens=int(ca.sink_cap),
                                template=ca,
                            )
                            _apply_ingest_flags(rc_k, ca, cb)
                            if type(cb) in (BatchKVarNKVCache, BatchKVCache):
                                ex = cb.extract(bi)
                            else:
                                ex = cb
                            if isinstance(ex, KVarNKVCache):
                                if ex._allocated() and int(ex.offset) > 0:
                                    ex_params = (
                                        int(ex.k_bits),
                                        int(ex.v_bits),
                                        int(ex.sink_cap),
                                        int(ex.tail_cap),
                                    )
                                    if ex_params == target_params:
                                        rc_k.restore_dense_kvarn(ex)
                                    else:
                                        rk, rv = ex._raw_single()
                                        if rk.shape[2]:
                                            rc_k.update_and_fetch(rk, rv)
                            elif ex is not None:
                                off_ex = int(getattr(ex, "offset", 0) or 0)
                                if off_ex > 0:
                                    ek, ev = ex.state[:2]
                                    rc_k.update_and_fetch(
                                        ek[:, :, :off_ex], ev[:, :, :off_ex]
                                    )
                            kv_rows.append(rc_k)
                        if is_single_nested and len(kv_rows) == 1:
                            wrapped = kv_rows[0]
                        else:
                            wrapped = _PagedBatchKVarNKVCache.merge(kv_rows)
                            if not isinstance(wrapped, _PagedBatchKVarNKVCache):
                                raise PagePoolOutOfMemoryError(
                                    "kvarn batch merge returned dense during ingest"
                                )
                            cb_off_raw = getattr(cb, "offset", None)
                            cb_lp_raw = getattr(cb, "left_padding", None)
                            if isinstance(cb_off_raw, mx.array):
                                cb_offs = [int(x) for x in cb_off_raw.tolist()]
                                if len(cb_offs) == len(wrapped.ends):
                                    max_end = max(wrapped.ends, default=0)
                                    cb_idx = (
                                        int(getattr(cb, "_idx", 0) or 0)
                                        if max_end > 0
                                        else 0
                                    )
                                    new_idx = max(
                                        max_end,
                                        cb_idx,
                                        max((max(0, o) for o in cb_offs), default=0),
                                    )
                                    new_pads = [new_idx - o for o in cb_offs]
                                    if (
                                        new_idx > int(wrapped._idx)
                                        or any(o < 0 for o in cb_offs)
                                        or new_pads != list(wrapped._pads)
                                    ):
                                        wrapped.starts = [
                                            s if e > s else e + max(0, -o)
                                            for s, e, o in zip(
                                                wrapped.starts, wrapped.ends, cb_offs
                                            )
                                        ]
                                        wrapped._idx = int(new_idx)
                                        wrapped._set_pads(new_pads)
                            elif isinstance(cb_lp_raw, mx.array):
                                lp_list = [int(x) for x in cb_lp_raw.tolist()]
                                if len(lp_list) == len(wrapped.ends):
                                    cb_idx = int(getattr(cb, "_idx", wrapped._idx))
                                    max_end = max(wrapped.ends, default=0)
                                    new_idx = max(max_end, cb_idx)
                                    wrapped.starts = [
                                        s if e > s else e + max(0, p - cb_idx)
                                        for s, e, p in zip(
                                            wrapped.starts, wrapped.ends, lp_list
                                        )
                                    ]
                                    wrapped._idx = int(new_idx)
                                    wrapped._set_pads(
                                        [p + (new_idx - cb_idx) for p in lp_list]
                                    )
                            rp_k = getattr(cb, "_right_padding", None)
                            if rp_k is not None:
                                wrapped._right_padding = (
                                    [int(x) for x in rp_k.tolist()]
                                    if isinstance(rp_k, mx.array)
                                    else list(rp_k)
                                )
                else:
                    in_rows: list[PagedKVCache] = []
                    cb_has_keys = getattr(cb, "keys", None) is not None
                    is_hvf_target = getattr(
                        ca, "is_paged_hy_v4_flash", False
                    ) or any(
                        getattr(r, "is_paged_hy_v4_flash", False)
                        for r in getattr(ca, "rows", ())
                    )
                    row_cls: type[PagedKVCache] = PagedKVCache
                    if is_hvf_target:
                        from gmlx.cache.paged_latent import (
                            PagedHyV4FlashKVCache,
                        )

                        row_cls = PagedHyV4FlashKVCache
                    for bi in range(b_in):
                        rc = row_cls.create(pool, leases[bi], li, template=ca)
                        _apply_ingest_flags(rc, ca, cb)
                        if cb_has_keys:
                            ex = cb.extract(bi) if type(cb) is BatchKVCache else cb
                            if ex.keys is not None and int(ex.offset) > 0:
                                rc.restore_dense_kv(ex.keys, ex.values, int(ex.offset))
                        in_rows.append(rc)
                    if is_single_nested and len(in_rows) == 1:
                        wrapped = in_rows[0]
                    else:
                        lp_raw = getattr(cb, "left_padding", None)
                        lp = (
                            [int(x) for x in lp_raw.tolist()]
                            if isinstance(lp_raw, mx.array)
                            else None
                        )
                        all_cold_d = all(int(r.offset) == 0 for r in in_rows)
                        q_pads: list[int] | None = None
                        cb_offs_d = getattr(cb, "offset", None)
                        if all_cold_d and isinstance(cb_offs_d, mx.array):
                            offs_d = [int(x) for x in cb_offs_d.tolist()]
                            if len(offs_d) == b_in:
                                lp = [max(0, -x) for x in offs_d]
                        elif not all_cold_d:
                            if isinstance(cb_offs_d, mx.array):
                                offs_list = [int(x) for x in cb_offs_d.tolist()]
                                if len(offs_list) == b_in:
                                    cand_q = [
                                        max(0, -offs_list[bi])
                                        if int(in_rows[bi].offset) == 0
                                        else 0
                                        for bi in range(b_in)
                                    ]
                                    if any(cand_q):
                                        q_pads = cand_q
                        base_lp = (
                            [max(0, p - q) for p, q in zip(lp, q_pads)]
                            if (lp is not None and q_pads is not None)
                            else lp
                        )
                        wrapped = PagedBatchKVCache(
                            pool,
                            li,
                            in_rows,
                            left_padding=base_lp,
                            template=ca,
                        )
                        _apply_ingest_flags(wrapped, ca, cb)
                        if q_pads is not None:
                            object.__setattr__(
                                wrapped, "_query_left_pad", q_pads
                            )
                            if lp is not None:
                                wrapped._set_pads(lp)
                            wrapped._rebind_offset()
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
                _apply_ingest_flags(wrapped, ca, cb)
                _set_cache_at_path(out, path, wrapped)
        return out
    except (PagePoolOutOfMemoryError, ValueError):
        for lease in all_leases:
            lease.release()
        return None
    except BaseException:
        for lease in all_leases:
            lease.release()
        raise


def _entry_has_force_dense(entry: Any) -> bool:
    """True when ``entry`` (or any nested list/CacheList/row child) is stamped
    dense-only (for example over-length or replay rows)."""
    if entry is None:
        return False
    if isinstance(entry, (list, tuple)):
        return any(_entry_has_force_dense(sub) for sub in entry)
    if getattr(entry, "_kq_force_dense", False):
        return True
    subs = getattr(entry, "caches", None)
    if isinstance(subs, (list, tuple)):
        return any(_entry_has_force_dense(s) for s in subs)
    if getattr(entry, "holds_row_caches", False):
        rows = getattr(entry, "rows", None)
        if isinstance(rows, (list, tuple)):
            return any(_entry_has_force_dense(r) for r in rows)
    return False


def _entry_has_active_paged(entry: Any) -> bool:
    """True when ``entry`` (or any nested list/CacheList/row child) holds a
    paged cache."""
    if entry is None:
        return False
    if isinstance(entry, (list, tuple)):
        return any(_entry_has_active_paged(sub) for sub in entry)
    if getattr(entry, "is_paged_batch", False) or getattr(
        entry, "is_paged", False
    ):
        if getattr(entry, "holds_row_caches", False):
            rows = getattr(entry, "rows", None)
            if isinstance(rows, (list, tuple)):
                return any(_entry_has_active_paged(r) for r in rows)
        leases = getattr(entry, "leases", None)
        if isinstance(leases, (list, tuple)):
            return any(
                ls is not None and not getattr(ls, "released", False)
                for ls in leases
            )
        return True
    if getattr(entry, "holds_row_caches", False):
        rows = getattr(entry, "rows", None)
        if isinstance(rows, (list, tuple)):
            return any(_entry_has_active_paged(r) for r in rows)
    caches = getattr(entry, "caches", None)
    if isinstance(caches, (list, tuple)):
        return any(_entry_has_active_paged(sub) for sub in caches)
    return False


def _reconcile_paged_extend_pair(ca: Any, cb: Any) -> tuple[Any, Any, list[Any]]:
    """Reconcile a promoted batch pair ``(ca, cb)`` before ``ca.extend(cb)``.

    Recursively walks ``CacheList`` wrappers so nested paged children reconcile
    identically to top-level layers. Demotes any ``PagedBatch*`` side when:
    - one side is active paged and the other is dense (mixed join), or
    - either side uses a pool with ``supports_paged_view == False`` (e.g.
      deepseek_v3 / deepseek_v32 / kimi_k3 / kimi_linear joining a 2nd row).

    Returns ``(new_ca, new_cb, demoted_originals)``.
    """
    from gmlx.cache.kv_cache import BatchKVCache, CacheList

    if isinstance(ca, CacheList) and isinstance(cb, CacheList):
        n = min(len(ca.caches), len(cb.caches))
        new_a = list(ca.caches)
        new_b = list(cb.caches)
        changed_a = False
        changed_b = False
        demoted: list[Any] = []
        for idx in range(n):
            sa, sb, d_sub = _reconcile_paged_extend_pair(new_a[idx], new_b[idx])
            if sa is not new_a[idx]:
                new_a[idx] = sa
                changed_a = True
            if sb is not new_b[idx]:
                new_b[idx] = sb
                changed_b = True
            demoted.extend(d_sub)
        out_a = _copy_template_flags(CacheList(*new_a), ca) if changed_a else ca
        out_b = _copy_template_flags(CacheList(*new_b), cb) if changed_b else cb
        if changed_a and getattr(ca, "_gmlx_cascade", None) is not None:
            out_a._gmlx_cascade = ca._gmlx_cascade
        if changed_b and getattr(cb, "_gmlx_cascade", None) is not None:
            out_b._gmlx_cascade = cb._gmlx_cascade
        return out_a, out_b, demoted

    demoted = []

    def _is_qsa_batch(x: Any) -> bool:
        if getattr(x, "is_paged_qsa", False) and getattr(
            x, "is_paged_batch", False
        ):
            return True
        cls_x = type(x)
        return cls_x.__name__ == "BatchQSAKVCache" and (
            getattr(cls_x, "__module__", "") or ""
        ).startswith("gmlx.models.")

    def _qsa_wants_dense_lift(x: Any) -> bool:
        return bool(getattr(x, "dense_lift", False)) or any(
            getattr(r, "dense_lift", False) for r in getattr(x, "rows", ())
        )

    def _lift_qsa_to_batch_kv(x: Any) -> Any:
        from gmlx.cache.paged_qsa import _merge_qsa_rows_to_batch_kv

        rows_x = getattr(x, "rows", ()) or ()
        dense_rows = [
            r._detached_dense_copy()
            if getattr(r, "is_paged_qsa", False)
            else r
            for r in rows_x
        ]
        out_kv = _merge_qsa_rows_to_batch_kv(
            dense_rows, getattr(x, "_prefill_left_pad", None)
        )
        pending_q = [
            a
            for a in (
                *(getattr(x, "_extra_deps", ()) or ()),
                *(getattr(x, "_batch_deps", ()) or ()),
            )
            if isinstance(a, mx.array)
        ]
        for r in rows_x:
            fn = getattr(r, "_pending_dense_deps", None)
            if callable(fn):
                pending_q.extend(fn())
        if pending_q:
            attach_or_eval_deps(out_kv, pending_q)
        merge_template_flags(out_kv, x, *rows_x)
        stamp = getattr(x, "_gmlx_cascade", None)
        if stamp is not None:
            out_kv._gmlx_cascade = stamp
        return out_kv

    def _qsa_holds_paged_rows(x: Any) -> bool:
        return bool(getattr(x, "is_paged_batch", False)) or any(
            getattr(r, "is_paged", False) for r in (getattr(x, "rows", ()) or ())
        )

    qsa_a = _is_qsa_batch(ca)
    qsa_b = _is_qsa_batch(cb)
    if (
        qsa_a
        and (
            _qsa_wants_dense_lift(ca)
            or (qsa_b and _qsa_wants_dense_lift(cb))
            or type(cb) is BatchKVCache
        )
    ) or (
        qsa_b
        and (_qsa_wants_dense_lift(cb) or type(ca) is BatchKVCache)
    ):
        if qsa_a:
            if _qsa_holds_paged_rows(ca):
                demoted.append(ca)
            ca = _lift_qsa_to_batch_kv(ca)
        elif getattr(ca, "is_paged_batch", False):
            to_dense_a = getattr(ca, "to_dense_batch", None)
            if callable(to_dense_a):
                demoted.append(ca)
                ca = to_dense_a()
        if qsa_b:
            if _qsa_holds_paged_rows(cb):
                demoted.append(cb)
            cb = _lift_qsa_to_batch_kv(cb)
        elif getattr(cb, "is_paged_batch", False):
            to_dense_b = getattr(cb, "to_dense_batch", None)
            if callable(to_dense_b):
                demoted.append(cb)
                cb = to_dense_b()
        return ca, cb, demoted

    from gmlx.cache.family_registry import paged_extend_compatible

    ca_paged = bool(getattr(ca, "is_paged_batch", False))
    cb_paged = bool(getattr(cb, "is_paged_batch", False))
    # 1-row unpadded MLA models (supports_paged_view=False) stay paged at B=1
    # and demote cleanly to dense BatchKVCache when a 2nd row joins.
    force_dense = (
        ca_paged
        and not getattr(getattr(ca, "pool", None), "supports_paged_view", True)
    ) or (
        cb_paged
        and not getattr(getattr(cb, "pool", None), "supports_paged_view", True)
    )
    if not force_dense and ca_paged and cb_paged:
        pool_a = getattr(ca, "pool", None)
        if (
            pool_a is None
            or not kq_has_paged_batch_ops(pool_a._kq)
            or not paged_extend_compatible(ca, cb)
        ):
            force_dense = True
        elif getattr(ca, "is_paged_qsa", False) and (
            not kq_has_paged_qsa_ops(pool_a._kq)
            or not ca.all_rows_compatible()
            or not cb.all_rows_compatible()
        ):
            force_dense = True
        elif getattr(ca, "is_paged_nemochonk", False) and (
            not ca.all_rows_compatible() or not cb.all_rows_compatible()
        ):
            force_dense = True
    if force_dense or ca_paged != cb_paged:
        if ca_paged:
            to_dense = getattr(ca, "to_dense_batch", None)
            if callable(to_dense):
                demoted.append(ca)
                ca = to_dense()
        if cb_paged:
            to_dense = getattr(cb, "to_dense_batch", None)
            if callable(to_dense):
                demoted.append(cb)
                cb = to_dense()
    return ca, cb, demoted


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


def model_is_qsa(model: Any) -> bool:
    """True when ``model`` uses QSA sparse attention (qwen4_exp /
    qwen3.8-flash-next text or VLM)."""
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
                mt = (
                    c.get("model_type")
                    if isinstance(c, dict)
                    else getattr(c, "model_type", None)
                )
                if isinstance(mt, str) and mt in ("qwen4_exp", "qwen4_exp_vl"):
                    return True
    try:
        from gmlx.cache.kv_policy import _layer_attentions

        lm = getattr(model, "language_model", model)
        for attn in _layer_attentions(lm):
            if (
                getattr(attn, "ratio", 0)
                and hasattr(attn, "indexer")
                and not hasattr(attn, "kv_a_proj_with_mqa")
            ):
                return True
    except Exception:
        _log.debug("[paged-kv] QSA layer probe skipped", exc_info=True)
    return False


def model_is_mla(model: Any) -> bool:
    """True when ``model`` uses MLA / compressed latent KV (refused unless
    ``GMLX_KV_PAGED`` enables ``latent``)."""
    if model is None:
        return False
    if model_is_qsa(model):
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


def _all_layer_attentions(model: Any) -> list[Any]:
    """Collect KV attention modules from ``layer.self_attn`` and ``layer.attn``,
    skipping linear/recurrent/SSM layers that use ``ArraysCache``."""
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", None)
    layers = getattr(lm, "layers", None)
    if layers is None and inner is not None:
        layers = getattr(inner, "layers", None)
    attns: list[Any] = []
    for layer in layers or []:
        if getattr(layer, "is_linear", False):
            continue
        for attr in ("self_attn", "attn"):
            a = getattr(layer, attr, None)
            if a is None:
                continue
            if isinstance(a, (list, tuple)):
                attns.extend(x for x in a if x is not None)
            else:
                attns.append(a)
    return attns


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


def model_has_explicit_no_paged_kv(model: Any) -> bool:
    """True when any attention layer explicitly declares ``reads_paged_kv = False``
    (for example inkling2, whose attention inspects concrete cache classes)."""
    if model is None:
        return False
    try:
        for attn in _all_layer_attentions(model):
            if getattr(type(attn), "reads_paged_kv", None) is False:
                return True
    except Exception:
        return False
    return False


def model_supports_paged_view(
    model: Any, *, allow_latent: bool = False
) -> bool:
    """True when every attention layer of ``model`` routes through paged-aware
    SDPA or pool kernels and can consume ``PagedKVView`` (False for manual-score
    models such as gemma2 softcap, inkling2, and pe_scores MLA models such as
    deepseek_v3/kimi_k3/kimi_linear)."""
    if model is None:
        return True
    is_mla = model_is_mla(model)
    if is_mla and not allow_latent:
        return False
    try:
        from gmlx.cache.kv_policy import attention_softcap

        if attention_softcap(model):
            return False
        attns = _all_layer_attentions(model)
        if not attns:
            return not is_mla
        for attn in attns:
            if getattr(attn, "attn_logit_softcapping", None):
                return False
            if is_mla:
                if getattr(type(attn), "reads_paged_kv", False) is not True:
                    return False
            elif not _attn_class_supports_paged_view(type(attn)):
                return False
    except Exception:
        return False
    return True


def _cache_leaf_kind(c: Any) -> str | None:
    """Classify a single-row cache leaf without importing unused model modules."""
    from gmlx.cache.family_registry import cache_leaf_kind

    return cache_leaf_kind(c)


def _iter_probe_leaves(caches: Sequence[Any], *, recurse_lists: bool) -> list[Any]:
    out: list[Any] = []
    for c in caches:
        if recurse_lists and isinstance(getattr(c, "caches", None), (list, tuple)):
            out.extend(_iter_probe_leaves(c.caches, recurse_lists=True))
        else:
            out.append(c)
    return out


def build_page_pool_for_model(
    model: Any,
    *,
    apc_manager: Any = None,
    env: dict[str, Any] | None = None,
    context_length: int = 32768,
    kv_quant_active: bool = False,
    kv_policy: Any = None,
) -> PagePool | None:
    """Construct and governor-register PagePool(s) for a served model when
    GMLX_KV_PAGED enables ``dense``, ``window``, ``kv8``, ``kvarn``, ``latent``,
    ``qsa``, or ``all``.

    Hybrid and quantized models may receive peer pools sharing one lock and one
    unified 0.65 free-RAM budget peer group:
    - ``dense_pool``: full-attention fp16, uniform affine quantized, or MLA /
      indexer layers (with ``allow_latent=True`` when ``latent`` is active).
    - ``window_pool``: sliding-window layers (``keep == 0``) when ``window``
      (or ``latent`` on sliding-window MLA models) is enabled.
    - ``kvarn_pool``: KVarN sealed-record layers (``tpr == 128``) when
      ``kv_policy`` is ``kvarn`` and ``kvarn`` is enabled.
    - ``qsa_pool``: 5-stream QSA sparse-attention layers (``K, V, ik, blocks,
      pos``) for ``qwen4_exp`` when ``qsa`` is enabled.
    """
    want_dense = paged_dense_enabled(env)
    want_window = paged_window_enabled(env)
    want_kv8 = paged_kv8_enabled(env)
    want_kvarn = paged_kvarn_enabled(env)
    want_latent = paged_latent_enabled(env)
    want_qsa = paged_qsa_enabled(env)
    if not (
        want_dense
        or want_window
        or want_kv8
        or want_kvarn
        or want_latent
        or want_qsa
    ):
        return None
    if model is None:
        return None

    # Resolve stamped ServeKvPolicy / KvQuantPolicy if caller omitted kv_policy.
    single_pol = None
    if kv_policy is not None:
        single_pol = getattr(kv_policy, "single", kv_policy)
    else:
        for obj in (model, getattr(model, "language_model", None)):
            stamped = getattr(obj, "_gmlx_kv_policy", None) if obj is not None else None
            if stamped is not None:
                single_pol = getattr(stamped, "single", stamped)
                break
    pol_active = (
        single_pol is not None
        and getattr(single_pol, "verdict", None) in ("full", "partial")
        and int(getattr(single_pol, "n_quant", 0) or 0) > 0
    )
    pol_scheme = getattr(single_pol, "scheme", None) if pol_active else None
    if kv_quant_active and not pol_active:
        return None

    try:
        from gmlx.gen.diffusion import is_diffusion_model

        if is_diffusion_model(model) or (
            getattr(getattr(model, "config", None), "canvas_length", None)
            is not None
        ):
            _log.info(
                "[paged-kv] skipping PagePool for diffusion model %s",
                type(model).__name__,
            )
            return None
    except Exception:
        _log.debug("[paged-kv] is_diffusion_model probe skipped", exc_info=True)

    is_mla_model = model_is_mla(model)
    if is_mla_model:
        if not want_latent:
            _log.info(
                "[paged-kv] skipping PagePool for MLA model %s "
                "(enable GMLX_KV_PAGED=latent or all for MLA paging)",
                type(model).__name__,
            )
            return None
        if pol_active or kv_quant_active:
            _log.info(
                "[paged-kv] skipping latent PagePool for MLA model %s under KV quantization",
                type(model).__name__,
            )
            return None

    if pol_scheme == "uniform":
        if not want_kv8 and not want_window:
            return None
    elif pol_scheme == "kvarn":
        if not want_kvarn and not want_dense and not want_window:
            return None
    elif not (want_dense or want_window or want_latent or want_qsa):
        return None

    if not kq_has_paged_pool_ops():
        _log.warning(
            "[paged-kv] GMLX_KV_PAGED requested, but installed mlx-kquant "
            "lacks paged pool ops (requires mlx-kquant>=0.7.4); falling back "
            "to dense caches"
        )
        return None

    # Probe cache stack (falling back to language_model on VLM wrappers).
    from gmlx.cache.kv_cache import make_prompt_cache

    probe: list[Any] = []
    try:
        probe = list(make_prompt_cache(model))
    except Exception:
        _log.debug("[paged-kv] probe layer count skipped", exc_info=True)
    if not probe:
        lm = getattr(model, "language_model", None)
        if lm is not None:
            try:
                probe = list(make_prompt_cache(lm))
            except Exception:
                _log.debug("[paged-kv] lm probe layer count skipped", exc_info=True)

    all_leaves = _iter_probe_leaves(probe, recurse_lists=True)
    qsa_caches = [c for c in probe if _cache_leaf_kind(c) == "qsa"]
    qsa_layers = len(qsa_caches)
    has_custom_latent = any(
        _cache_leaf_kind(c) in ("hy_v4", "hy_v4_flash", "msa", "nemochonk")
        for c in all_leaves
    )
    latent_active = (
        want_latent
        and (is_mla_model or has_custom_latent)
        and not pol_active
        and not kv_quant_active
    )
    if latent_active and not kq_has_paged_latent_ops():
        _log.warning(
            "[paged-kv] GMLX_KV_PAGED=latent requested, but installed "
            "mlx-kquant lacks paged latent/indexer ops (requires "
            "mlx-kquant>=0.7.4); falling back to dense caches"
        )
        latent_active = False
        if is_mla_model:
            return None

    qsa_active = (
        want_qsa
        and qsa_layers > 0
        and not pol_active
        and not kv_quant_active
    )
    if qsa_active and not kq_has_paged_qsa_ops():
        _log.warning(
            "[paged-kv] GMLX_KV_PAGED=qsa requested, but installed "
            "mlx-kquant lacks paged QSA pool ops (requires "
            "mlx-kquant>=0.7.4); falling back to dense caches"
        )
        qsa_active = False

    if latent_active:
        probe_leaves = all_leaves
        dense_layers = sum(
            1
            for c in probe_leaves
            if _cache_leaf_kind(c)
            in ("kv", "hy_v4", "hy_v4_flash", "msa", "nemochonk")
        )
    else:
        probe_leaves = probe
        dense_layers = sum(1 for c in probe_leaves if type(c) is KVCache)
    win_keep_nonzero = [
        c
        for c in probe_leaves
        if type(c) is RotatingKVCache and int(getattr(c, "keep", 0) or 0) > 0
    ]
    win_caches = [c for c in probe_leaves if _cache_leaf_kind(c) == "window"]
    window_layers = len(win_caches)
    max_window = max((int(c.max_size) for c in win_caches), default=0)

    eff_want_dense = want_dense or latent_active
    eff_want_window = want_window or (latent_active and is_mla_model)
    if eff_want_window and win_keep_nonzero:
        _, _keep_mt = _resolve_model_context_length(
            model, max(SMALL_PAGE_SIZE, int(context_length or 32768))
        )
        _log.info(
            "[paged-kv] %s has %d RotatingKVCache layer(s) with keep > 0; keeping them dense",
            _keep_mt,
            len(win_keep_nonzero),
        )
    if (
        not (eff_want_dense and dense_layers > 0)
        and not (eff_want_window and window_layers > 0)
        and not (want_kv8 and pol_scheme == "uniform" and dense_layers > 0)
        and not (want_kvarn and pol_scheme == "kvarn" and dense_layers > 0)
        and not qsa_active
    ):
        return None

    # Price full-attention, QSA, and sliding-window layers separately.
    dense_per_tok = 0.0
    window_per_tok = 0.0
    qsa_per_tok = 0.0
    total_per_tok = 0.0
    try:
        from gmlx.serve.mem_preflight import (
            block_costs,
            kv_layer_costs,
            per_token_bytes,
            pool_bytes_per_token,
        )

        costs = block_costs(model)
        if costs:
            total_per_tok = float(per_token_bytes(costs) or 0.0)
            for w, bpt in costs:
                if w is None:
                    dense_per_tok += float(bpt)
                elif type(w) is int and w > 0:
                    window_per_tok += float(bpt)
        if qsa_active:
            live_costs = kv_layer_costs(model)
            if live_costs:
                live_full = sum(
                    float(bpt) for w, bpt in live_costs if w is None
                )
                # Include stream 4 (pos: [3, 1, 1, int32] = 12 B/tok/layer).
                qsa_per_tok = live_full + 12.0 * qsa_layers
            else:
                qsa_per_tok = dense_per_tok + 12.0 * qsa_layers
            if dense_layers > 0 and qsa_layers > 0 and live_costs:
                frac_q = qsa_layers / float(qsa_layers + dense_layers)
                qsa_per_tok = (
                    sum(float(bpt) for w, bpt in live_costs if w is None) * frac_q
                    + 12.0 * qsa_layers
                )
                dense_per_tok = dense_per_tok * (1.0 - frac_q)
        elif latent_active:
            _, cfg_objs = _model_config_objs(model)
            cfg0 = cfg_objs[0] if cfg_objs else None
            mt0 = (
                cfg0.get("model_type")
                if isinstance(cfg0, dict)
                else getattr(cfg0, "model_type", None)
            )
            n_cfg_layers = _read_cfg_int(cfg0, "num_hidden_layers") or len(probe)
            if mt0 in ("glm5_next", "hy_v4_flash") and cfg0 is not None:
                # DS4PoolingCache remains dense; price only the paged
                # latent stream in dense_pool.
                ds4_pool_bpt = sum(pool_bytes_per_token(cfg0, n_cfg_layers))
                if ds4_pool_bpt > 0.0 and dense_per_tok > ds4_pool_bpt:
                    dense_per_tok -= ds4_pool_bpt
            elif mt0 == "minimax_m3" and cfg0 is not None:
                msa_dim = _read_cfg_int(cfg0, "sparse_index_dim") or 0
                n_msa = sum(
                    1 for c in probe_leaves if _cache_leaf_kind(c) == "msa"
                )
                if msa_dim > 0 and n_msa > 0:
                    dense_per_tok += float(msa_dim * 2 * n_msa)
    except Exception:
        _log.debug("[paged-kv] block_costs probe skipped", exc_info=True)
    if total_per_tok <= 0.0:
        boot = getattr(model, "_kq_boot_kv_costs", None)
        if isinstance(boot, (list, tuple)):
            try:
                from gmlx.serve.mem_preflight import FixedRows

                for w, bpt in boot:
                    if isinstance(w, FixedRows):
                        continue
                    total_per_tok += float(bpt)
                    if w is None:
                        dense_per_tok += float(bpt)
                    elif type(w) is int and w > 0:
                        window_per_tok += float(bpt)
            except Exception:
                _log.debug("[paged-kv] boot_kv_costs parse skipped", exc_info=True)
        elif isinstance(boot, dict):
            total_per_tok = float(boot.get("per_token_bytes", 0.0) or 0.0)
    if qsa_active and qsa_per_tok <= 0.0:
        qsa_per_tok = max(dense_per_tok, total_per_tok)

    base_ctx = max(SMALL_PAGE_SIZE, int(context_length or 32768))
    ctx, model_type = _resolve_model_context_length(model, base_ctx)
    explicit_no_paged = model_has_explicit_no_paged_kv(model)
    supports_view = model_supports_paged_view(model, allow_latent=latent_active)
    if not supports_view:
        _log.info(
            "[paged-kv] %s attention does not read PagedKVView; batches stay dense BatchKVCache",
            model_type,
        )
    if eff_want_window and window_layers > 0 and explicit_no_paged:
        _log.info(
            "[paged-kv] skipping window PagePool for %s (reads_paged_kv=False)",
            model_type,
        )
        eff_want_window = False

    if dense_per_tok <= 0.0 and total_per_tok > 0.0:
        tot_l = max(1, dense_layers + window_layers)
        dense_per_tok = (
            total_per_tok * (dense_layers / tot_l)
            if dense_layers
            else total_per_tok
        )
    if window_per_tok <= 0.0 and total_per_tok > 0.0 and window_layers > 0:
        tot_l = max(1, dense_layers + window_layers)
        window_per_tok = total_per_tok * (window_layers / tot_l)

    if dense_layers == 0 and window_layers == 0 and not qsa_active:
        return None

    dense_pool: PagePool | None = None
    window_pool: PagePool | None = None
    kvarn_pool: PagePool | None = None
    qsa_pool: PagePool | None = None
    try:
        if pol_scheme == "uniform" and single_pol is not None:
            if want_kv8 and dense_layers > 0:
                from gmlx.cache.paged_sdpa import _POOL_HEAD_DIMS

                q_bits = int(single_pol.bits)
                q_group = int(single_pol.group_size or 64)
                q_head_dim = _resolve_model_dense_head_dim(model)
                if (
                    q_bits != 8
                    or q_group != 64
                    or (
                        q_head_dim is not None
                        and q_head_dim not in _POOL_HEAD_DIMS
                    )
                ):
                    _log.info(
                        "[paged-kv] skipping uniform dense PagePool for %s "
                        "(bits=%d, group_size=%d, head_dim=%s); paged batch "
                        "kernel only supports bits=8, group_size=64, head_dim "
                        "in %s",
                        model_type,
                        q_bits,
                        q_group,
                        q_head_dim,
                        _POOL_HEAD_DIMS,
                    )
                else:
                    from gmlx.cache.kv_policy import (
                        FP16_BPE,
                        packed_bytes_per_element,
                    )

                    packed_bpe = packed_bytes_per_element(q_bits, q_group)
                    n_q = min(dense_layers, int(single_pol.n_quant))
                    n_fp = max(0, dense_layers - n_q)
                    eff_ratio = (
                        (n_q * packed_bpe + n_fp * FP16_BPE)
                        / (dense_layers * FP16_BPE)
                    )
                    q_per_tok = dense_per_tok * eff_ratio
                    p_dense = choose_page_size(q_per_tok)
                    from gmlx.cache.kv_cache import kv_policy_flags

                    p_flags = kv_policy_flags(probe)
                    plain_pairs = [
                        (idx, c)
                        for idx, c in enumerate(probe)
                        if type(c) is KVCache
                    ]
                    unsup_mask = tuple(
                        bool(getattr(c, "kv_quant_unsupported", False))
                        for _, c in plain_pairs
                    )
                    quant_mask = tuple(
                        bool(
                            p_flags[idx]
                            and not getattr(c, "kv_quant_unsupported", False)
                        )
                        for idx, c in plain_pairs
                    )
                    qcfg_u = {
                        "scheme": "uniform",
                        "bits": q_bits,
                        "group_size": q_group,
                        "unsupported_mask": unsup_mask,
                        "quant_mask": quant_mask,
                    }
                    dense_pool = PagePool(
                        num_layers=dense_layers,
                        page_size=p_dense,
                        context_length=max(p_dense, ctx),
                        boot_per_token_bytes=q_per_tok,
                        layout_sig=(
                            model_type,
                            "kv8",
                            p_dense,
                            dense_layers,
                            q_bits,
                            q_group,
                        ),
                        name=f"kvpool-q{q_bits}:{model_type}",
                        supports_paged_view=supports_view,
                        pool_kind="dense",
                        kv_quant_config=qcfg_u,
                    )
        elif pol_scheme == "kvarn" and single_pol is not None:
            n_kvarn = min(dense_layers, int(single_pol.n_quant))
            n_held_fp16 = max(0, dense_layers - n_kvarn)
            if want_dense and n_held_fp16 > 0:
                fp_per_tok = (
                    dense_per_tok * (n_held_fp16 / max(1, dense_layers))
                    if dense_per_tok > 0.0
                    else 0.0
                )
                p_fp = choose_page_size(fp_per_tok)
                dense_pool = PagePool(
                    num_layers=n_held_fp16,
                    page_size=p_fp,
                    context_length=max(p_fp, ctx),
                    boot_per_token_bytes=fp_per_tok,
                    layout_sig=(model_type, "dense", p_fp, n_held_fp16),
                    name=f"kvpool:{model_type}",
                    supports_paged_view=supports_view,
                    pool_kind="dense",
                )
                dense_pool._kvarn_held_fp16_only = True
            if want_kvarn and n_kvarn > 0:
                if not kq_has_paged_kvarn_ops():
                    _log.warning(
                        "[paged-kv] GMLX_KV_PAGED=kvarn requested, but installed "
                        "mlx-kquant lacks paged KVarN SDPA ops (requires "
                        "mlx-kquant>=0.7.4); keeping KVarN dense"
                    )
                else:
                    k_bits = int(single_pol.bits)
                    v_bits = int(single_pol.value_bits or k_bits)
                    tail_tok = int(single_pol.tail_tokens or 0)
                    from gmlx.cache.kv_policy import FP16_BPE, kvarn_bytes_per_element

                    kv_bpe = kvarn_bytes_per_element(k_bits, v_bits)
                    kvarn_per_tok = (
                        dense_per_tok
                        * (n_kvarn / max(1, dense_layers))
                        * (kv_bpe / FP16_BPE)
                        if dense_per_tok > 0.0
                        else 0.0
                    )
                    p_kv = choose_page_size(kvarn_per_tok)
                    qcfg_k = {
                        "scheme": "kvarn",
                        "k_bits": k_bits,
                        "v_bits": v_bits,
                        "tail_tokens": tail_tok,
                        "sink_cap": 128,
                    }
                    kvarn_pool = PagePool(
                        num_layers=n_kvarn,
                        page_size=p_kv,
                        context_length=max(p_kv, ctx),
                        boot_per_token_bytes=kvarn_per_tok,
                        layout_sig=(
                            model_type,
                            "kvarn",
                            p_kv,
                            n_kvarn,
                            k_bits,
                            v_bits,
                            tail_tok,
                        ),
                        name=f"kvpool-kvarn:{model_type}",
                        supports_paged_view=supports_view,
                        pool_kind="kvarn",
                        lock=dense_pool._lock if dense_pool is not None else None,
                        kv_quant_config=qcfg_k,
                    )
        else:
            if eff_want_dense and dense_layers > 0:
                p_dense = choose_page_size(dense_per_tok)
                dense_pool = PagePool(
                    num_layers=dense_layers,
                    page_size=p_dense,
                    context_length=max(p_dense, ctx),
                    boot_per_token_bytes=dense_per_tok,
                    layout_sig=(
                        model_type,
                        "latent" if latent_active else "dense",
                        p_dense,
                        dense_layers,
                    ),
                    name=f"kvpool:{model_type}",
                    supports_paged_view=supports_view,
                    pool_kind="dense",
                )
                dense_pool.allow_latent = bool(latent_active)

        shared_lock = (
            dense_pool._lock
            if dense_pool is not None
            else (kvarn_pool._lock if kvarn_pool is not None else None)
        )
        if qsa_active:
            p_qsa = choose_page_size(qsa_per_tok)
            qsa_ratios = tuple(int(getattr(c, "ratio", 4)) for c in qsa_caches)
            qsa_pool = PagePool(
                num_layers=qsa_layers,
                page_size=p_qsa,
                context_length=max(p_qsa, ctx),
                boot_per_token_bytes=qsa_per_tok,
                layout_sig=(model_type, "qsa", p_qsa, qsa_layers, qsa_ratios),
                name=f"kvpool-qsa:{model_type}",
                supports_paged_view=supports_view,
                pool_kind="qsa",
                lock=shared_lock,
            )
            if shared_lock is None:
                shared_lock = qsa_pool._lock

        if eff_want_window and window_layers > 0:
            p_win = SMALL_PAGE_SIZE
            # Size page-table width from max window + prefill chunk slack rather
            # than full context length.
            win_ctx = max(max_window + 8192, min(ctx, 32768))
            window_pool = PagePool(
                num_layers=window_layers,
                page_size=p_win,
                context_length=max(p_win, win_ctx),
                boot_per_token_bytes=window_per_tok,
                layout_sig=(
                    model_type,
                    "window-latent" if latent_active else "window",
                    p_win,
                    window_layers,
                    max_window,
                ),
                name=f"kvpool-win:{model_type}",
                supports_paged_view=supports_view,
                pool_kind="window",
                lock=shared_lock,
            )
            window_pool.allow_latent = bool(latent_active)

        pools_ordered = [
            p for p in (dense_pool, kvarn_pool, qsa_pool, window_pool) if p is not None
        ]
        if not pools_ordered:
            return None
        primary = pools_ordered[0]
        for peer in pools_ordered[1:]:
            if peer is window_pool:
                primary.window_pool = window_pool
            elif peer is kvarn_pool:
                primary.kvarn_pool = kvarn_pool
            elif peer is qsa_pool:
                primary.qsa_pool = qsa_pool
            primary.attach_budget_peer(peer)

        # Wire governor and eviction callbacks on every constructed pool.
        spec_cache = getattr(model, "_spec_prefix_cache", None)
        if spec_cache is None and getattr(model, "language_model", None) is not None:
            spec_cache = getattr(model.language_model, "_spec_prefix_cache", None)
        from gmlx.memory.reclaim import _accepts_kwarg

        def _evict_pool_apc(mgr: Any, want: int, pid: int) -> int:
            fn = getattr(mgr, "evict_bytes", None)
            if not callable(fn) or not _accepts_kwarg(fn, "evictable_pools"):
                return 0
            return int(
                fn(want, evictable_pools={pid}, include_non_paged=False) or 0
            )

        def _evict_pool_spec(sc: Any, want: int, pid: int) -> int:
            fn = getattr(sc, "evict_bytes", None)
            if not callable(fn) or not _accepts_kwarg(fn, "evictable_pools"):
                return 0
            return int(
                fn(want, evictable_pools={pid}, include_non_paged=False) or 0
            )

        def _evict_pool_snaps(want: int, pid: int) -> int:
            from gmlx.cache.snapshot import evict_snapshot_rings_bytes

            return int(
                evict_snapshot_rings_bytes(
                    want,
                    include_paged=True,
                    include_non_paged=False,
                    evictable_pools={pid},
                )
                or 0
            )

        for pool in iter_pools(primary):
            pool.register_governor()
            if apc_manager is not None:
                pool.register_evict_callback(
                    lambda want, mgr=apc_manager, pid=id(pool): _evict_pool_apc(
                        mgr, want, pid
                    )
                )
            if spec_cache is not None and callable(
                getattr(spec_cache, "evict_bytes", None)
            ):
                pool.register_evict_callback(
                    lambda want, sc=spec_cache, pid=id(pool): _evict_pool_spec(
                        sc, want, pid
                    )
                )
            pool.register_evict_callback(
                lambda want, pid=id(pool): _evict_pool_snaps(want, pid)
            )
        if apc_manager is not None:
            try:
                apc_manager.kv_pool = primary
            except Exception:  # noqa: S110 - manager may restrict attrs
                pass
        return primary
    except BaseException:
        if window_pool is not None:
            window_pool.close()
        if qsa_pool is not None:
            qsa_pool.close()
        if kvarn_pool is not None:
            kvarn_pool.close()
        if dense_pool is not None:
            dense_pool.close()
        raise


from gmlx.cache.paged_kvarn import (  # noqa: E402, F401
    PagedBatchKVarNKVCache,
    PagedKVarNKVCache,
)
from gmlx.cache.paged_quant import (  # noqa: E402, F401
    PagedBatchQuantizedKVCache,
    PagedQuantizedKVCache,
)
