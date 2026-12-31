"""Paged KV pool SDPA route: attention over PagedBatchKVCache and split-row PagedKVCache.

``PagedKVView`` is a lightweight handle returned by ``PagedBatchKVCache.update_and_fetch``
(and split-row ``PagedKVCache.update_and_fetch`` when M3 kq pool SDPA ops are
available). Attention dispatchers (``gmlx.cache.attention``, ``gmlx.models.qwen35.attn``,
``gmlx.models.gemma4.dispatch``, ``gmlx.models.muse_glimmer.model``, and
``gmlx.cache.row_ends``) unwrap ``PagedKVView`` and call ``paged_attention``.

Decode (qL == 1) and narrow verify folds route to ``kq.sdpa_decode_gqa_pool``;
wider speculative verify folds (qL up to 64, or 32 at head_dim 512) route to
``kq.sdpa_fa_verify_pool`` with single-dispatch ``q_chunks``. Both pool kernels
read per-row page tables directly with explicit ``max_kv_len`` (hard upper bound:
known lengths above ``max_kv_len`` raise ValueError and runtime lengths past it
return NaN). Prefill chunks, left-padded cold chunks, unsupported head dims/dtypes,
and custom array masks fall back cleanly per row without padding other rows.
"""

from __future__ import annotations

import collections
import contextlib
import os
import threading
from typing import Any

import mlx.core as mx

_POOL_HEAD_DIMS = (64, 128, 256, 512)
_POOL_DTYPES = (mx.float16, mx.bfloat16)

# Thread-local pinned registry of cache-generated causal batch masks so every
# layer sharing one mask built on layer 0 recognizes it in O(1) without syncing.
_PAGED_MASK_MEMO: dict[int, mx.array] = {}
_PAGED_MASK_CAP = 16
_paged_mask_mine = threading.local()


class _RegisteredPagedMasks(collections.deque):
    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            while self:
                _forget_paged_mask(self.popleft())


def _forget_paged_mask(mask: mx.array) -> None:
    ent = _PAGED_MASK_MEMO.get(id(mask))
    if ent is mask:
        _PAGED_MASK_MEMO.pop(id(mask), None)


def register_paged_mask(mask: mx.array) -> None:
    """Record a standard causal batch mask built by PagedBatchKVCache.make_mask."""
    _PAGED_MASK_MEMO[id(mask)] = mask
    try:
        mine = _paged_mask_mine.masks
    except AttributeError:
        mine = _paged_mask_mine.masks = _RegisteredPagedMasks()
    for m in mine:
        if m is mask:
            return
    mine.append(mask)
    if len(mine) > _PAGED_MASK_CAP:
        _forget_paged_mask(mine.popleft())


def is_registered_paged_mask(mask: Any) -> bool:
    """True when ``mask`` is an exact cache-generated mask from PagedBatchKVCache."""
    if not isinstance(mask, mx.array):
        return False
    return _PAGED_MASK_MEMO.get(id(mask)) is mask


class PagedKVView:
    """Lightweight handle returned by paged update_and_fetch for pool SDPA routes.

    Exposes ``shape``, ``dtype``, and ``ndim`` without materializing slab data.
    Direct array indexing fails loudly so a model that bypasses paged SDPA is
    caught immediately rather than producing wrong output.
    """

    __slots__ = ("cache", "side")

    def __init__(self, cache: Any, side: str) -> None:
        self.cache = cache
        self.side = side

    @property
    def ndim(self) -> int:
        return 4

    @property
    def dtype(self) -> mx.Dtype:
        streams = self.cache.pool.layer_streams(self.cache.layer_idx)
        if streams:
            if len(streams) == 6:
                return streams[1 if self.side == "k" else 4].dtype
            if len(streams) == 1:
                if self.side == "v":
                    vdt = getattr(self.cache, "_v_dtype", None)
                    return vdt if vdt is not None else streams[0].dtype
                return streams[0].dtype
            if self.side == "ik" and len(streams) >= 3:
                return streams[2].dtype
            idx = 0 if self.side == "k" else 1
            return streams[idx].dtype
        return mx.float16

    @property
    def shape(self) -> tuple[int, int, int, int]:
        c = self.cache
        streams = c.pool.layer_streams(c.layer_idx)
        if streams and len(streams) == 6:
            s_idx = 0 if self.side == "k" else 3
            sc_idx = 1 if self.side == "k" else 4
            heads = int(streams[s_idx].heads)
            gs = int(getattr(c, "group_size", 64) or 64)
            width = int(streams[sc_idx].width) * gs
        elif streams and len(streams) == 1:
            heads = int(streams[0].heads)
            width = int(streams[0].width) if self.side == "k" else 0
        elif streams and self.side == "ik" and len(streams) >= 3:
            heads = int(streams[2].heads)
            width = int(streams[2].width)
        else:
            idx = 0 if self.side == "k" else 1
            heads = int(streams[idx].heads) if streams else 0
            width = int(streams[idx].width) if streams else 0
        if getattr(c, "is_paged_batch", False):
            b = c.batch_size
            t = int(c._idx)
        else:
            b = 1
            vsp = (
                int(getattr(c, "valid_start_pos", c.lease.valid_start_pos))
                if getattr(c, "is_paged_window", False)
                and not getattr(c, "_dense_fallback", False)
                else 0
            )
            t = max(0, int(c.offset) - vsp)
        w = int(getattr(c, "window_size", 0) or 0)
        if w > 0:
            last_n = max(1, int(getattr(c, "_last_step_len", 1) or 1))
            t = min(t, w + last_n - 1)
        return (b, heads, t, width)

    def materialize(self) -> Any:
        """Materialize dense [B, H, T, D] arrays (or packed 3-tuples) for callers that require them."""
        c = self.cache
        w = int(getattr(c, "window_size", 0) or 0)
        if w > 0:
            last_n = max(1, int(getattr(c, "_last_step_len", 1) or 1))
            extra = max(0, last_n - 1)
            if extra > 0:
                mat = getattr(c, "_materialize_padded_kv", None)
                if callable(mat):
                    km, vm = mat(extra_tail=extra)
                    if km is not None and vm is not None:
                        return km if self.side == "k" else vm
                rd = getattr(c, "_read_window_kv", None)
                if callable(rd):
                    rk, rv = rd(extra_tail=extra)
                    if rk is not None and rv is not None:
                        return rk if self.side == "k" else rv
        if self.side == "ik":
            return c.ik
        return c.keys if self.side == "k" else c.values

    def _bypass(self, what: str) -> None:
        raise RuntimeError(
            f"[paged-kv] {what} on PagedKVView: attention bypassed the paged "
            "SDPA route; materialize via .materialize() or route through "
            "gmlx.cache.paged_sdpa.paged_attention"
        )

    def __getitem__(self, idx: Any) -> Any:
        self._bypass("indexing")

    def __len__(self) -> int:
        self._bypass("len()")

    def __iter__(self) -> Any:
        self._bypass("iteration")


def _fa_pool_chunks(gqa: int, q_len: int, max_rows: int) -> int | None:
    """Smallest divisor ``q_chunks`` of ``gqa`` with ``(gqa // q_chunks) * q_len <= max_rows``."""
    if q_len <= 0 or q_len > max_rows or gqa <= 0:
        return None
    for chunks in range(1, gqa + 1):
        if gqa % chunks == 0 and (gqa // chunks) * q_len <= max_rows:
            return chunks
    return None


def _is_standard_causal_mask(mask: Any, q_len: int, cache: Any) -> bool:
    """True if ``mask`` encodes only standard end-aligned causal visibility
    (and optional batch left-padding, which paged caches never store in slabs)."""
    if mask is None:
        return q_len == 1
    if isinstance(mask, str):
        return mask in ("causal", "left_padded_decode")
    if isinstance(mask, mx.array):
        if is_registered_paged_mask(mask):
            return True
        if q_len == 1:
            from gmlx.cache.attention import _registered_starts

            if _registered_starts(mask) is not None:
                return True
    del cache
    return False


def _row_kv_for_fallback(
    row_cache: Any, q_len: int = 1
) -> tuple[mx.array, mx.array]:
    """Zero-copy single-run view or gather for one paged row cache."""
    from gmlx.cache.paged_kv import PagedWindowKVCache

    if isinstance(row_cache, PagedWindowKVCache) or getattr(
        row_cache, "is_paged_window", False
    ):
        if getattr(row_cache, "_dense_fallback", False):
            d = row_cache._dense
            if d.keys is None or d.values is None:
                raise RuntimeError("dense fallback RotatingKVCache has no keys")
            tk, tv = d._temporal_order(d.keys), d._temporal_order(d.values)
            if int(tv.shape[-1]) == 0:
                tv = tk
            w_cap = int(getattr(row_cache, "max_size", 0) or 0)
            if w_cap > 0:
                need_cap = max(0, w_cap - 1) + max(1, int(q_len))
                if int(tk.shape[2]) > need_cap:
                    tk = tk[..., -need_cap:, :]
                    tv = tv[..., -need_cap:, :]
            return tk, tv
        lease = row_cache.lease
        loc = int(row_cache.local_len)
        w = int(row_cache.max_size)
        need = min(loc, max(0, w - 1) + max(1, int(q_len)))
        valid_pos = int(getattr(row_cache, "valid_start_pos", lease.valid_start_pos))
        valid_local = max(0, valid_pos - lease.start_pos)
        start = max(valid_local, loc - need)
        take = max(0, loc - start)
        if lease.single_run:
            views = row_cache._ensure_run_views()
            rk = views[0][..., start:loc, :]
            rv = (
                rk
                if (len(views) == 1 or views[1] is None)
                else views[1][..., start:loc, :]
            )
            return rk, rv
        parts = row_cache.pool.gather_lease_layer(
            lease, row_cache.layer_idx, start, take
        )
        return parts[0], (parts[0] if len(parts) == 1 else parts[1])
    if getattr(row_cache, "is_paged_quant", False):
        from gmlx.cache.kv_cache import _dequantize_uniform

        off = int(row_cache.offset)
        if getattr(row_cache, "_dense_fallback", False):
            kt, vt = row_cache._dense.keys, row_cache._dense.values
        else:
            lease = row_cache.lease
            if lease.single_run:
                views = row_cache._ensure_run_views()
                kt = (
                    views[0][..., :off, :],
                    views[1][..., :off, :],
                    views[2][..., :off, :],
                )
                vt = (
                    views[3][..., :off, :],
                    views[4][..., :off, :],
                    views[5][..., :off, :],
                )
            else:
                parts = row_cache.pool.gather_lease_layer(
                    lease, row_cache.layer_idx, 0, off
                )
                kt = (parts[0], parts[1], parts[2])
                vt = (parts[3], parts[4], parts[5])
        return _dequantize_uniform(
            kt, vt, off, int(row_cache.group_size), int(row_cache.bits)
        )
    off = int(row_cache.offset)
    if getattr(row_cache, "_dense_fallback", False):
        rk = row_cache.keys[..., :off, :]
        rv = row_cache.values[..., :off, :]
        if int(rv.shape[-1]) == 0:
            rv = rk
        return rk, rv
    lease = row_cache.lease
    if lease.single_run:
        views = row_cache._ensure_run_views()
        rk = views[0][..., :off, :]
        rv = (
            rk
            if (len(views) == 1 or views[1] is None)
            else views[1][..., :off, :]
        )
        return rk, rv
    streams = row_cache.pool.layer_streams(row_cache.layer_idx)
    s_idx = (
        (0, 1)
        if streams is not None and len(streams) >= 2
        else (0,)
    )
    parts = row_cache.pool.gather_lease_layer(
        lease, row_cache.layer_idx, 0, off, stream_indices=s_idx
    )
    return parts[0], (parts[0] if len(parts) == 1 else parts[1])


def _slice_custom_row_mask(
    mask: mx.array,
    b: int,
    pad: int,
    real_q: int,
    row_len: int,
    row_off: int,
    row_pad: int,
    shadow_idx: int,
    *,
    rpad: int = 0,
    is_row_ends_decode: bool = False,
) -> mx.array:
    """Slice a 2D/3D/4D custom array mask to row ``b``'s real query and key spans."""
    m = mask
    while m.ndim < 4:
        m = mx.expand_dims(m, axis=max(m.ndim - 2, 0))
    b_idx = 0 if m.shape[0] == 1 else b
    m = m[b_idx : b_idx + 1]
    if m.shape[-2] > real_q:
        m = m[..., pad : pad + real_q, :]
    k_w = int(m.shape[-1])
    if rpad > 0 and k_w > rpad:
        m = m[..., : k_w - rpad]
        k_w = int(m.shape[-1])
    if k_w == row_len:
        return m
    if k_w > row_len:
        if is_row_ends_decode and real_q == 1 and k_w == shadow_idx:
            end_k = min(k_w, row_pad + row_off)
            if end_k >= row_len:
                return m[..., end_k - row_len : end_k]
        return m[..., k_w - row_len : k_w]
    return m


def _combine_row_mask_with_window(
    row_mask: Any,
    real_q: int,
    row_len: int,
    window: int,
    dtype: mx.Dtype,
    *,
    is_window_cache: bool = False,
) -> Any:
    if window <= 0 or row_len <= window:
        return row_mask
    if isinstance(row_mask, mx.array):
        if is_window_cache:
            # Custom array masks on sliding-window caches (for example Gemma-4
            # VLM bidirectional vision overlays) may allow upper-triangular
            # attention inside an image block: enforce only the left window
            # bound (rinds > linds - window) without forcing linds >= rinds.
            off = row_len - real_q
            linds = mx.arange(off, off + real_q)[:, None]
            rinds = mx.arange(row_len)[None, :]
            left_ok = linds < (rinds + window)
            if row_mask.dtype == mx.bool_:
                return row_mask & left_ok
            return mx.where(left_ok, row_mask, mx.array(-mx.inf, dtype=dtype))
        from gmlx.cache.kv_cache import create_causal_mask

        win_mask = create_causal_mask(
            real_q, offset=row_len - real_q, window_size=window
        )
        if row_mask.dtype == mx.bool_:
            return row_mask & win_mask
        return mx.where(win_mask, row_mask, mx.array(-mx.inf, dtype=dtype))
    if row_mask is None and real_q > 1:
        # Caller passed mask=None (non-causal) with q_len > 1: enforce only
        # the left sliding-window bound without injecting causal masking.
        off = row_len - real_q
        linds = mx.arange(off, off + real_q)[:, None]
        rinds = mx.arange(row_len)[None, :]
        return linds < (rinds + window)
    from gmlx.cache.kv_cache import create_causal_mask

    return create_causal_mask(
        real_q, offset=row_len - real_q, window_size=window
    )


def _per_row_fallback_attention(
    queries: mx.array,
    rows: list[Any],
    cache: Any,
    scale: float,
    mask: Any,
    sinks: mx.array | None,
    query_pads: list[int] | None,
    window: int,
    query_rpads: list[int] | None = None,
) -> mx.array:
    """Exact per-row attention fallback for prefill chunks, left/right-padded
    chunks, unsupported shapes, or arbitrary custom masks."""
    b_size, _hq, q_len, _d = queries.shape
    is_batch = bool(getattr(cache, "is_paged_batch", False))
    shadow_pads = list(getattr(cache, "_pads", ())) if is_batch else [0] * b_size
    shadow_idx = int(getattr(cache, "_idx", 0)) if is_batch else 0
    is_row_ends_decode = bool(
        is_batch
        and getattr(cache, "_row_ends", None) is not None
        and q_len == 1
    )
    is_std_mask = _is_standard_causal_mask(mask, q_len, cache)
    last_step_dense_kv = (
        getattr(cache, "_last_step_dense_kv", None) if is_batch else None
    )
    outs: list[mx.array] = []
    for b in range(b_size):
        row_c = rows[b]
        row_off = int(row_c.offset)
        pad = int(query_pads[b]) if query_pads is not None and b < len(query_pads) else 0
        pad = min(max(pad, 0), q_len)
        rpad = (
            int(query_rpads[b])
            if query_rpads is not None and b < len(query_rpads)
            else 0
        )
        rpad = min(max(rpad, 0), max(0, q_len - pad))
        real_q = q_len - pad - rpad
        if row_off <= 0 or real_q <= 0:
            outs.append(mx.zeros((1, queries.shape[1], q_len, queries.shape[3]), dtype=queries.dtype))
            continue
        if (
            getattr(row_c, "_dense_fallback", False)
            and last_step_dense_kv is not None
            and b in last_step_dense_kv
        ):
            k_b, v_b = last_step_dense_kv[b]
            if int(v_b.shape[-1]) == 0:
                v_b = k_b
            w_cap = int(getattr(row_c, "max_size", 0) or 0)
            if w_cap > 0:
                need_cap = max(0, w_cap - 1) + max(1, int(real_q))
                if int(k_b.shape[2]) > need_cap:
                    k_b = k_b[..., -need_cap:, :]
                    v_b = v_b[..., -need_cap:, :]
        else:
            k_b, v_b = _row_kv_for_fallback(row_c, real_q)
        row_len = int(k_b.shape[2])
        if k_b.dtype != queries.dtype:
            k_b = k_b.astype(queries.dtype)
        if v_b.dtype != queries.dtype:
            v_b = v_b.astype(queries.dtype)
        q_b = queries[b : b + 1, :, pad : pad + real_q, :]
        if isinstance(mask, mx.array) and not is_std_mask:
            r_pad = int(shadow_pads[b]) if b < len(shadow_pads) else 0
            row_mask: Any = _slice_custom_row_mask(
                mask,
                b,
                pad,
                real_q,
                row_len,
                row_off,
                r_pad,
                shadow_idx,
                rpad=rpad,
                is_row_ends_decode=is_row_ends_decode,
            )
            if (
                isinstance(row_mask, mx.array)
                and int(row_mask.shape[-1]) < row_len
                and (rpad > 0 or getattr(row_c, "_dense_fallback", False))
            ):
                # Align trailing key width when right-padding or dense fallback
                # produced a wider key slice than the custom mask.
                mw = int(row_mask.shape[-1])
                k_b = k_b[..., row_len - mw :, :]
                v_b = v_b[..., row_len - mw :, :]
                row_len = mw
        elif mask is None:
            row_mask = None
        elif real_q == 1:
            row_mask = None
        else:
            row_mask = "causal"
        row_mask = _combine_row_mask_with_window(
            row_mask,
            real_q,
            row_len,
            window,
            queries.dtype,
            is_window_cache=bool(getattr(cache, "is_paged_window", False)),
        )
        out_b = mx.fast.scaled_dot_product_attention(
            q_b, k_b, v_b, scale=scale, mask=row_mask, sinks=sinks
        )
        if pad > 0 or rpad > 0:
            parts: list[mx.array] = []
            if pad > 0:
                parts.append(
                    mx.zeros(
                        (1, out_b.shape[1], pad, out_b.shape[3]),
                        dtype=out_b.dtype,
                    )
                )
            parts.append(out_b)
            if rpad > 0:
                parts.append(
                    mx.zeros(
                        (1, out_b.shape[1], rpad, out_b.shape[3]),
                        dtype=out_b.dtype,
                    )
                )
            out_b = mx.concatenate(parts, axis=2)
        outs.append(out_b)
    if len(outs) == 1:
        return outs[0]
    return mx.concatenate(outs, axis=0)


_pool_tg_limits: dict[tuple[Any, ...], int] = {}
_pool_fa_ok_cache: dict[tuple[Any, ...], bool] = {}
_pool_tg_lock = __import__("threading").Lock()


def _pool_tg_threads(gqa: int, q_len: int) -> int:
    return 32 * gqa * ((q_len + 1) // 2)


def _pool_extent_class(n_extents: int) -> int:
    if n_extents <= 1:
        return 1
    if n_extents <= 4:
        return 4
    return 16


def _pool_default_tile_c(d: int, q_len: int, b_size: int, is_kv8: bool) -> int:
    default_tile = 32 if d <= 128 else (16 if d == 256 else 8)
    if d == 128 and q_len == 1 and b_size == 1 and not is_kv8:
        return 16
    return default_tile


def _parse_pipeline_limit(msg: str) -> int | None:
    import re

    m = re.search(r"pipeline limit\s*\((\d+)\)", msg)
    return int(m.group(1)) if m is not None else None


def _fa_pool_tile_rows(n_rows: int) -> int:
    """Bucket query rows to the exact FA verify pool kernel tile (NAX wm in
    1..4 and ALU bq in 32, 48, 64)."""
    nr = int(n_rows)
    if nr <= 16:
        return 16
    if nr <= 32:
        return 32
    if nr <= 48:
        return 48
    return 64


def _fa_pool_ok(
    kq: Any,
    dtype: Any,
    d: int,
    *,
    n_extents: int = 1,
    n_rows: int = 2,
    has_window: bool = False,
    q_chunks: int = 1,
) -> bool:
    """Probe sdpa_fa_verify_pool once per (device, kq, dtype, head_dim,
    ext_class, tile_rows, has_window, q_chunks)."""
    if not hasattr(kq, "sdpa_fa_verify_pool"):
        return False
    dev_type = mx.default_device().type
    if dev_type == mx.DeviceType.cpu:
        return True
    ext_class = _pool_extent_class(int(n_extents))
    tile_rows = _fa_pool_tile_rows(n_rows)
    has_win = bool(has_window)
    qc = max(1, int(q_chunks))
    nax_env = (
        os.environ.get("KQ_DISABLE_NAX", ""),
        os.environ.get("KQ_FA_VERIFY_NAX", ""),
        os.environ.get("KQ_FA_VERIFY_NAX_WN", ""),
    )
    key = (
        dev_type,
        id(kq),
        dtype,
        int(d),
        ext_class,
        tile_rows,
        has_win,
        qc,
        nax_env,
    )
    with _pool_tg_lock:
        cached = _pool_fa_ok_cache.get(key)
    if cached is not None:
        return cached
    probed = _probe_fa_pool_ok(
        kq,
        dtype,
        int(d),
        ext_class,
        tile_rows=tile_rows,
        has_window=has_win,
        q_chunks=qc,
    )
    if probed is None:
        return False
    with _pool_tg_lock:
        _pool_fa_ok_cache[key] = probed
    return probed


def _probe_fa_pool_ok(
    kq: Any,
    dtype: Any,
    d: int,
    ext_class: int,
    *,
    tile_rows: int = 16,
    has_window: bool = False,
    q_chunks: int = 1,
) -> bool | None:
    from gmlx.cache.page_pool import (
        REGION_ALIGN_BYTES,
        _align_up,
        _stream_region_bytes,
    )
    from gmlx.eval_guard import guard

    streams = [kq.KVStream(1, d, 1, dtype), kq.KVStream(1, d, 1, dtype)]
    page_rows = 32
    offs_one: list[int] = []
    cur = 0
    for s in streams:
        offs_one.append(cur)
        cur += _stream_region_bytes(s, 1, page_rows)
    tot = _align_up(cur, REGION_ALIGN_BYTES)
    n_ext = 1 if ext_class <= 1 else (4 if ext_class <= 4 else 5)
    slabs = [mx.zeros((tot // 8,), dtype=mx.uint64) for _ in range(n_ext)]
    extent_pages = [1] * n_ext
    offs = offs_one * n_ext
    table = mx.zeros((1, 1), dtype=mx.int32)
    params = mx.array([0, 8], dtype=mx.int32)
    ref = kq.KVPoolRef(
        slabs, extent_pages, offs, table, page_rows, streams, params, 0, 1
    )
    qc = max(1, int(q_chunks))
    probe_rows = max(2, int(tile_rows))
    qf = mx.zeros((1, qc, probe_rows, d), dtype=dtype)
    win = 4 if has_window else 0
    try:
        guard.eval(
            kq.sdpa_fa_verify_pool(
                qf, ref, 1.0, 2, window=win, max_kv_len=8
            ),
            site="paged-sdpa-fa-probe",
            owner="scratch",
        )
    except Exception as exc:
        msg = str(exc).lower()
        if "threadgroup" in msg or "pipeline" in msg or "unsupported" in msg:
            return False
        return None
    return True


def _pool_tg_ok(
    kq: Any,
    dtype: Any,
    d: int,
    gqa: int,
    q_len: int,
    *,
    is_kv8: bool,
    b_size: int = 1,
    n_extents: int = 1,
) -> bool:
    """Probe the sdpa_decode_gqa_pool threadgroup cap once per pipeline
    variant (device, kq, dtype, head_dim, tile_c, qL > 1, is_kv8, ext_class)."""
    dev_type = mx.default_device().type
    if dev_type == mx.cpu:
        return True
    need = _pool_tg_threads(gqa, q_len)
    d_i = int(d)
    multi = bool(q_len > 1)
    tile_c = _pool_default_tile_c(d_i, int(q_len), int(b_size), bool(is_kv8))
    ext_class = _pool_extent_class(int(n_extents))
    key = (dev_type, id(kq), dtype, d_i, tile_c, multi, bool(is_kv8), ext_class)
    with _pool_tg_lock:
        cached = _pool_tg_limits.get(key)
    if cached is not None:
        return need <= cached
    probed = _probe_pool_tg_limit(
        kq,
        dtype,
        d_i,
        4 if multi else 1,
        is_kv8=bool(is_kv8),
        tile_c=tile_c,
        ext_class=ext_class,
    )
    if probed is None:
        # Transient / mx.compile failure: avoid poisoning cache and fall back
        # safely to per-row attention until an eager probe succeeds.
        return False
    with _pool_tg_lock:
        _pool_tg_limits[key] = probed
    return need <= probed


def _probe_pool_tg_limit(
    kq: Any,
    dtype: Any,
    d: int,
    ql: int,
    *,
    is_kv8: bool,
    tile_c: int = 0,
    ext_class: int = 1,
) -> int | None:
    from gmlx.cache.page_pool import (
        REGION_ALIGN_BYTES,
        _align_up,
        _stream_region_bytes,
    )
    from gmlx.eval_guard import guard

    if not hasattr(kq, "sdpa_decode_gqa_pool"):
        return 0
    if is_kv8:
        gs = 64
        packed_w = d * 8 // 32
        sc_w = d // gs
        streams = [
            kq.KVStream(1, packed_w, 1, mx.uint32),
            kq.KVStream(1, sc_w, 1, dtype),
            kq.KVStream(1, sc_w, 1, dtype),
            kq.KVStream(1, packed_w, 1, mx.uint32),
            kq.KVStream(1, sc_w, 1, dtype),
            kq.KVStream(1, sc_w, 1, dtype),
        ]
    else:
        streams = [kq.KVStream(1, d, 1, dtype), kq.KVStream(1, d, 1, dtype)]
    page_rows = 32
    offs_one: list[int] = []
    cur = 0
    for s in streams:
        offs_one.append(cur)
        cur += _stream_region_bytes(s, 1, page_rows)
    tot = _align_up(cur, REGION_ALIGN_BYTES)
    n_ext = 1 if ext_class <= 1 else (4 if ext_class <= 4 else 5)
    slabs = [mx.zeros((tot // 8,), dtype=mx.uint64) for _ in range(n_ext)]
    extent_pages = [1] * n_ext
    offs = offs_one * n_ext
    b_probe = 2 if (d == 128 and ql == 1 and not is_kv8 and tile_c == 32) else 1
    table = mx.zeros((b_probe, 1), dtype=mx.int32)
    params = mx.array(
        list(range(b_probe)) + [8] * b_probe, dtype=mx.int32
    )
    ref = kq.KVPoolRef(
        slabs, extent_pages, offs, table, page_rows, streams, params, 0, b_probe
    )
    for gqa in (16, 12, 8, 6, 4, 3, 2, 1):
        if gqa * ((ql + 1) // 2) > 32:
            continue
        q = mx.zeros((b_probe, gqa, ql, d), dtype=dtype)
        try:
            guard.eval(
                kq.sdpa_decode_gqa_pool(q, ref, 1.0, max_kv_len=8),
                site="paged-sdpa-tg-probe",
                owner="scratch",
            )
        except Exception as exc:
            msg = str(exc)
            parsed = _parse_pipeline_limit(msg)
            if parsed is not None:
                return parsed
            if "threadgroup" in msg.lower() or "pipeline" in msg.lower():
                continue
            return None
        return _pool_tg_threads(gqa, ql)
    return 0


def paged_attention(
    queries: mx.array,
    cache: Any,
    scale: float,
    mask: Any = None,
    sinks: mx.array | None = None,
    *,
    window: int = 0,
) -> mx.array:
    """Attention over a ``PagedBatchKVCache`` or split-row ``PagedKVCache``.

    Dispatches ``kq.sdpa_decode_gqa_pool`` (decode and narrow/sink verify) or
    ``kq.sdpa_fa_verify_pool`` (wider batched speculative verify with single-
    dispatch ``q_chunks``), passing an explicit hard ``max_kv_len``. Falls back
    to exact per-row attention for prefill chunks, left/right-padded chunks,
    custom array masks, or unsupported head dims/dtypes.
    """
    if window <= 0:
        window = int(getattr(cache, "window_size", 0) or 0)
    is_batch = bool(getattr(cache, "is_paged_batch", False))
    rows = list(cache.rows) if is_batch else [cache]
    b_size, hq, q_len, d = queries.shape
    raw_query_pads = getattr(cache, "_last_step_query_pads", None) if is_batch else None
    raw_query_rpads = (
        getattr(cache, "_last_step_query_right_pads", None) if is_batch else None
    )
    last_step_len = int(getattr(cache, "_last_step_len", 0)) if is_batch else 0
    if raw_query_pads is not None and last_step_len > q_len > 0:
        # Gemma-4 keep_last: cache updated with all last_step_len columns while
        # queries carry only the trailing q_len columns.
        shift = last_step_len - q_len
        query_pads: list[int] | None = [max(0, int(p) - shift) for p in raw_query_pads]
    else:
        query_pads = list(raw_query_pads) if raw_query_pads is not None else None
    query_rpads = list(raw_query_rpads) if raw_query_rpads is not None else None
    has_qpad = bool(query_pads and any(p > 0 for p in query_pads))
    has_qrpad = bool(query_rpads and any(r > 0 for r in query_rpads))

    # Any dense-fallback row, active query left/right-padding, or unmasked
    # page-alignment zero-pad ([start_pos, valid_start_pos)) uses exact
    # per-row fallback (which clips every row at valid_start_pos).
    has_unmasked_pad = any(
        not getattr(r, "_dense_fallback", False)
        and int(getattr(r, "valid_start_pos", r.lease.valid_start_pos))
        > int(r.lease.start_pos)
        and (
            window <= 0
            or (
                int(r.offset)
                - int(getattr(r, "valid_start_pos", r.lease.valid_start_pos))
            )
            < window + max(0, q_len - 1)
            or int(r.local_len) <= window
        )
        for r in rows
    )
    if (
        len(rows) != b_size
        or has_qpad
        or has_qrpad
        or has_unmasked_pad
        or any(getattr(r, "_dense_fallback", False) for r in rows)
    ):
        return _per_row_fallback_attention(
            queries, rows, cache, scale, mask, sinks, query_pads, window, query_rpads
        )

    pool = cache.pool
    li = int(cache.layer_idx)
    streams = pool.layer_streams(li)
    lengths = [int(r.local_len) for r in rows]
    leases = [r.lease for r in rows]

    # 6-stream uniform affine kv8 (8-bit, group_size=64) pool decode/narrow verify.
    if streams is not None and len(streams) == 6:
        bits = int(getattr(cache, "bits", 0) or 0)
        gs = int(getattr(cache, "group_size", 0) or 0)
        n_kv_heads = int(streams[0].heads)
        if (
            bits == 8
            and gs == 64
            and window <= 0
            and d in _POOL_HEAD_DIMS
            and queries.dtype in _POOL_DTYPES
            and streams[0].dtype == mx.uint32
            and streams[3].dtype == mx.uint32
            and streams[0].width == d // 4
            and streams[3].width == d // 4
            and streams[1].width == d // 64
            and streams[2].width == d // 64
            and streams[4].width == d // 64
            and streams[5].width == d // 64
            and streams[1].dtype == queries.dtype
            and streams[2].dtype == queries.dtype
            and streams[4].dtype == queries.dtype
            and streams[5].dtype == queries.dtype
            and all(int(s.heads) == n_kv_heads and int(s.tokens_per_row) == 1 for s in streams)
            and n_kv_heads > 0
            and hq % n_kv_heads == 0
            and not any(length < q_len for length in lengths)
            and _is_standard_causal_mask(mask, q_len, cache)
        ):
            gqa = hq // n_kv_heads
            kq = pool._kq
            n_ext_live = max(
                (
                    i + 1
                    for i, ext in enumerate(getattr(pool, "_extents", ()))
                    if ext is not None
                ),
                default=1,
            )
            if (
                1 <= q_len <= 4
                and gqa <= 16
                and (q_len == 1 or gqa * ((q_len + 1) // 2) <= 32)
                and hasattr(kq, "sdpa_decode_gqa_pool")
                and _pool_tg_ok(
                    kq,
                    queries.dtype,
                    d,
                    gqa,
                    q_len,
                    is_kv8=True,
                    b_size=b_size,
                    n_extents=n_ext_live,
                )
            ):
                ref, max_kv_len = pool.make_sdpa_pool_ref(leases, li, lengths)
                return kq.sdpa_decode_gqa_pool(
                    queries,
                    ref,
                    float(scale),
                    sinks=sinks,
                    max_kv_len=max(1, max_kv_len),
                )
        return _per_row_fallback_attention(
            queries, rows, cache, scale, mask, sinks, query_pads, window
        )

    # Check 1-stream (K == V MLA), 2-stream (dense/window), or 3/5-stream (MSA/QSA/Nemochonk)
    # pool kernel eligibility.
    if streams is None or len(streams) not in (1, 2, 3, 5):
        return _per_row_fallback_attention(
            queries, rows, cache, scale, mask, sinks, query_pads, window, query_rpads
        )
    k_si = 0
    v_si = 0 if len(streams) == 1 else 1
    if (
        d not in _POOL_HEAD_DIMS
        or queries.dtype not in _POOL_DTYPES
        or streams[k_si].dtype != queries.dtype
        or streams[v_si].dtype != queries.dtype
        or streams[k_si].width != d
        or streams[v_si].width != d
        or streams[k_si].heads != streams[v_si].heads
        or hq % streams[k_si].heads != 0
        or any(length < q_len for length in lengths)
        or not _is_standard_causal_mask(mask, q_len, cache)
    ):
        return _per_row_fallback_attention(
            queries, rows, cache, scale, mask, sinks, query_pads, window, query_rpads
        )

    n_kv_heads = int(streams[k_si].heads)
    gqa = hq // n_kv_heads
    kq = pool._kq
    max_fa_rows = 32 if d == 512 else 64
    pre_wrap = (window <= 0) or all(length <= window for length in lengths)

    # Decode (qL == 1) and narrow pre-wrap verify: sdpa_decode_gqa_pool handles
    # sinks and gqa <= 16 when no key falls outside the sliding window.
    n_ext_live = max(
        (
            i + 1
            for i, ext in enumerate(getattr(pool, "_extents", ()))
            if ext is not None
        ),
        default=1,
    )
    can_decode_pool = (
        pre_wrap
        and 1 <= q_len <= 4
        and gqa <= 16
        and (q_len == 1 or gqa * ((q_len + 1) // 2) <= 32)
        and hasattr(kq, "sdpa_decode_gqa_pool")
        and _pool_tg_ok(
            kq,
            queries.dtype,
            d,
            gqa,
            q_len,
            is_kv8=False,
            b_size=b_size,
            n_extents=n_ext_live,
        )
    )
    if q_len == 1 and can_decode_pool:
        ref, max_kv_len = pool.make_sdpa_pool_ref(leases, li, lengths)
        return kq.sdpa_decode_gqa_pool(
            queries,
            ref,
            float(scale),
            sinks=sinks,
            max_kv_len=max(1, max_kv_len),
            k_stream_idx=k_si,
            v_stream_idx=v_si,
        )

    # Narrow verify (qL 2..4, gqa*qL < 18, no window) or sinks present:
    # dispatch decode_gqa_pool directly without probing sdpa_fa_verify_pool.
    if q_len >= 2 and can_decode_pool and (sinks is not None or gqa * q_len < 18):
        ref, max_kv_len = pool.make_sdpa_pool_ref(leases, li, lengths)
        return kq.sdpa_decode_gqa_pool(
            queries,
            ref,
            float(scale),
            sinks=sinks,
            max_kv_len=max(1, max_kv_len),
            k_stream_idx=k_si,
            v_stream_idx=v_si,
        )

    fa_cand = (
        _fa_pool_chunks(gqa, q_len, max_fa_rows)
        if (sinks is None and 1 <= q_len <= max_fa_rows)
        else None
    )
    fa_chunks = None
    if fa_cand is not None:
        n_rows_cand = (gqa // fa_cand) * q_len
        eff_max_kv = max(1, max(lengths, default=0))
        if _fa_pool_ok(
            kq,
            queries.dtype,
            d,
            n_extents=n_ext_live,
            n_rows=n_rows_cand,
            has_window=int(window) > 0 and int(window) < eff_max_kv,
            q_chunks=fa_cand,
        ):
            fa_chunks = fa_cand

    # Wider speculative verify (or decode with gqa > 16 / window > 0): sdpa_fa_verify_pool.
    if fa_chunks is not None:
        ref, max_kv_len = pool.make_sdpa_pool_ref(leases, li, lengths)
        n_rows = (gqa // fa_chunks) * q_len
        q_fold = mx.contiguous(
            queries.reshape(b_size, n_kv_heads * fa_chunks, n_rows, d)
        )
        out = kq.sdpa_fa_verify_pool(
            q_fold,
            ref,
            float(scale),
            q_len,
            window=int(window),
            max_kv_len=max(1, max_kv_len),
            k_stream_idx=k_si,
            v_stream_idx=v_si,
        )
        return out.reshape(b_size, hq, q_len, d)

    # Fallback to decode_gqa_pool for qL >= 2 when FA verify is unavailable or
    # declined by the pipeline probe.
    if q_len >= 2 and can_decode_pool:
        ref, max_kv_len = pool.make_sdpa_pool_ref(leases, li, lengths)
        return kq.sdpa_decode_gqa_pool(
            queries,
            ref,
            float(scale),
            sinks=sinks,
            max_kv_len=max(1, max_kv_len),
            k_stream_idx=k_si,
            v_stream_idx=v_si,
        )

    return _per_row_fallback_attention(
        queries, rows, cache, scale, mask, sinks, query_pads, window, query_rpads
    )
