# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Parametrized lifecycle and dispatch contract tests across all paged KV families.

Verifies the single-mode paged cache contract, CacheFamilySpec registry
invariants, write-fence dependency propagation, LayerCacheMeta policy flag
preservation, boundary OOM containment, and APC block-tier harvest gating
across every paged single-row and batched cache family.
"""

from __future__ import annotations

import types
from typing import Any

import mlx.core as mx
import pytest

from gmlx.cache.family_registry import (
    all_family_specs,
    apc_capability_for,
    capture_exact_span_item,
    ckpt_layout_tag,
    copied_bytes_for_cache,
    demote_paged_to_dense,
    family_spec_for,
    is_block_tier_eligible,
    materialize_span_to_dense,
    non_paged_bytes_for_cache,
    paged_family_specs,
    promote_single_to_batch,
    restore_exact_span_item,
)
from gmlx.cache.kv_append import depends_keys
from gmlx.cache.kv_cache import (
    ArraysCache,
    BatchKVCache,
    BatchQuantizedKVCache,
    BatchRotatingKVCache,
    BufferedRotatingKVCache,
    CacheList,
    KVCache,
    QuantizedKVCache,
    RotatingKVCache,
    release_prompt_cache,
)
from gmlx.cache.kvarn_cache import BatchKVarNKVCache, KVarNKVCache
from gmlx.cache.page_pool import (
    LayerPageSpan,
    PagePool,
    PagePoolOutOfMemoryError,
)
from gmlx.cache.paged_base import LayerCacheMeta
from gmlx.cache.paged_kv import (
    PagedBatchKVCache,
    PagedBatchWindowKVCache,
    PagedKVCache,
    PagedWindowKVCache,
    ingest_dense_stack_for_paged_batch,
    kq_has_paged_batch_ops,
    kq_has_paged_kvarn_ops,
    mark_explicit_commit,
    paged_no_grow,
    prepare_paged_capacity,
)
from gmlx.cache.paged_kvarn import (
    PagedBatchKVarNKVCache,
    PagedKVarNKVCache,
)
from gmlx.cache.paged_latent import (
    PagedBatchNemochonkAttnCache,
    PagedHyV4FlashKVCache,
    PagedHyV4KVCache,
    PagedMSAKVCache,
    PagedNemochonkAttnCache,
)
from gmlx.cache.paged_qsa import (
    PagedBatchQSAKVCache,
    PagedQSAKVCache,
    kq_has_paged_qsa_ops,
)
from gmlx.cache.paged_quant import (
    PagedBatchQuantizedKVCache,
    PagedQuantizedKVCache,
)
from gmlx.models.hy_v4.model import HyV4KVCache
from gmlx.models.hy_v4_flash.model import HyV4FlashKVCache
from gmlx.models.minimax_m3 import MSAKVCache
from gmlx.models.nemochonk.cache import NemochonkAttnCache
from gmlx.models.qwen4_exp.model import QSAKVCache
from gmlx.serve.tick_guard import is_allocator_refusal, is_memory_error

ALL_PAGED_FAMILIES: tuple[str, ...] = (
    "kv",
    "window",
    "quant",
    "kvarn",
    "hy_v4",
    "hy_v4_flash",
    "msa",
    "nemochonk",
    "qsa",
)

ALL_PAGED_BATCH_FAMILIES: tuple[str, ...] = (
    "kv",
    "window",
    "quant",
    "kvarn",
    "nemochonk",
    "qsa",
)

_REMOVED_FALLBACK_ATTRS: tuple[str, ...] = (
    "_dense_fallback",
    "_dense",
    "_switch_lease_to_dense",
    "_switch_batch_to_dense",
    "_fall_back_dense",
    "_last_step_dense_kv",
    "_new_dense_fallback",
)


def _skip_if_unavailable(family: str) -> None:
    if family == "kvarn":
        if (
            mx.default_device().type != mx.DeviceType.gpu
            or not mx.metal.is_available()
            or not kq_has_paged_kvarn_ops()
        ):
            pytest.skip("KVarN paged ops require Metal GPU")
    if family == "qsa" and not kq_has_paged_qsa_ops():
        pytest.skip("QSA paged ops unavailable")


def _make_pool_for(family: str, *, num_layers: int = 2) -> PagePool:
    if family == "kv":
        return PagePool(
            num_layers=num_layers,
            page_size=128,
            context_length=1024,
            budget_bytes=32 << 20,
            pool_kind="dense",
        )
    if family == "window":
        return PagePool(
            num_layers=num_layers,
            page_size=128,
            context_length=1024,
            budget_bytes=32 << 20,
            pool_kind="window",
        )
    if family == "quant":
        return PagePool(
            num_layers=num_layers,
            page_size=128,
            context_length=1024,
            budget_bytes=32 << 20,
            pool_kind="dense",
            kv_quant_config={"scheme": "uniform", "bits": 8, "group_size": 64},
        )
    if family == "kvarn":
        return PagePool(
            num_layers=num_layers,
            page_size=128,
            context_length=1024,
            budget_bytes=64 << 20,
            pool_kind="kvarn",
        )
    if family in ("hy_v4", "hy_v4_flash", "msa", "nemochonk"):
        return PagePool(
            num_layers=num_layers,
            page_size=128,
            context_length=1024,
            budget_bytes=32 << 20,
            pool_kind="dense",
            allow_latent=True,
        )
    if family == "qsa":
        return PagePool(
            num_layers=num_layers,
            page_size=128,
            context_length=1024,
            budget_bytes=32 << 20,
            pool_kind="qsa",
        )
    raise ValueError(f"unknown family {family!r}")


def _make_single(
    family: str,
    pool: PagePool,
    *,
    lease: Any = None,
    layer_idx: int = 0,
    template: Any = None,
) -> Any:
    if lease is None:
        lease = (
            pool.create_lease(window_size=64)
            if family == "window"
            else pool.create_lease()
        )
    if family == "kv":
        return PagedKVCache.create(pool, lease, layer_idx, template=template)
    if family == "window":
        return PagedWindowKVCache.create(
            pool, lease, layer_idx, max_size=64, template=template
        )
    if family == "quant":
        return PagedQuantizedKVCache.create(
            pool, lease, layer_idx, group_size=64, bits=8, template=template
        )
    if family == "kvarn":
        return PagedKVarNKVCache.create(
            pool,
            lease,
            layer_idx,
            k_bits=6,
            v_bits=6,
            tail_tokens=128,
            sink_tokens=128,
            template=template,
        )
    if family == "hy_v4":
        return PagedHyV4KVCache.create(pool, lease, layer_idx, template=template)
    if family == "hy_v4_flash":
        return PagedHyV4FlashKVCache.create(
            pool, lease, layer_idx, template=template
        )
    if family == "msa":
        return PagedMSAKVCache.create(pool, lease, layer_idx, template=template)
    if family == "nemochonk":
        return PagedNemochonkAttnCache.create(
            pool, lease, layer_idx, template=template
        )
    if family == "qsa":
        return PagedQSAKVCache.create(
            pool, lease, layer_idx, ratio=4, template=template
        )
    raise ValueError(f"unknown family {family!r}")


def _make_dense_template(family: str) -> Any:
    if family == "kv":
        return KVCache()
    if family == "window":
        return RotatingKVCache(max_size=64, keep=0)
    if family == "quant":
        return QuantizedKVCache(group_size=64, bits=8)
    if family == "kvarn":
        return KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128, sink_tokens=128)
    if family == "hy_v4":
        return HyV4KVCache()
    if family == "hy_v4_flash":
        return HyV4FlashKVCache()
    if family == "msa":
        return MSAKVCache()
    if family == "nemochonk":
        return NemochonkAttnCache()
    if family == "qsa":
        return QSAKVCache(ratio=4)
    raise ValueError(f"unknown family {family!r}")


def _append_single(family: str, cache: Any, n: int, *, seed: int = 1) -> None:
    mx.random.seed(seed)
    if family in ("hy_v4", "hy_v4_flash"):
        k = mx.random.normal((1, 1, n, 32)).astype(mx.float16)
        v = mx.zeros((1, 1, n, 0), dtype=mx.float16)
        mx.eval(k, v)
        cache.update_and_fetch(k, v)
        return
    if family == "msa":
        k = mx.random.normal((1, 2, n, 32)).astype(mx.float16)
        v = mx.random.normal((1, 2, n, 32)).astype(mx.float16)
        ik = mx.random.normal((1, 1, n, 16)).astype(mx.float16)
        mx.eval(k, v, ik)
        cache.update_and_fetch_msa(k, v, ik)
        return
    if family == "nemochonk":
        k = mx.random.normal((1, 2, n, 32)).astype(mx.float16)
        v = mx.random.normal((1, 2, n, 32)).astype(mx.float16)
        ik = mx.random.normal((1, n, 16)).astype(mx.float16)
        mx.eval(k, v, ik)
        cache.append(k, v, ik)
        return
    if family == "qsa":
        k = mx.random.normal((1, 2, n, 32)).astype(mx.float16)
        v = mx.random.normal((1, 2, n, 32)).astype(mx.float16)
        ik = mx.random.normal((1, n, 16)).astype(mx.float16)
        mx.eval(k, v, ik)
        cache.append_qsa(k, v, ik)
        return
    dim = 128 if family == "kvarn" else 64
    k = mx.random.normal((1, 2, n, dim)).astype(mx.float16)
    v = mx.random.normal((1, 2, n, dim)).astype(mx.float16)
    mx.eval(k, v)
    cache.update_and_fetch(k, v)


def _initial_len(family: str) -> int:
    return 300 if family == "kvarn" else 16


def _make_batch(
    family: str, pool: PagePool, n_rows: int = 2, *, layer_idx: int = 0
) -> Any:
    if family == "kvarn":
        leases = [pool.create_lease() for _ in range(n_rows)]
        return PagedBatchKVarNKVCache(
            pool,
            layer_idx,
            leases,
            [0] * n_rows,
            k_bits=6,
            v_bits=6,
            tail_tokens=128,
            sink_tokens=128,
        )
    rows = [_make_single(family, pool, layer_idx=layer_idx) for _ in range(n_rows)]
    if family == "kv":
        return PagedBatchKVCache(pool, layer_idx, rows)
    if family == "window":
        return PagedBatchWindowKVCache(pool, layer_idx, rows, max_size=64)
    if family == "quant":
        return PagedBatchQuantizedKVCache(
            pool, layer_idx, rows, group_size=64, bits=8
        )
    if family == "nemochonk":
        return PagedBatchNemochonkAttnCache(pool, layer_idx, rows)
    if family == "qsa":
        return PagedBatchQSAKVCache(pool, layer_idx, rows)
    raise ValueError(f"unknown batch family {family!r}")


def _append_batch(family: str, batch: Any, n: int, *, seed: int = 7) -> None:
    mx.random.seed(seed)
    b = len(batch.leases) if family == "kvarn" else len(batch.rows)
    if family == "nemochonk":
        k = mx.random.normal((b, 2, n, 32)).astype(mx.float16)
        v = mx.random.normal((b, 2, n, 32)).astype(mx.float16)
        ik = mx.random.normal((b, n, 16)).astype(mx.float16)
        mx.eval(k, v, ik)
        batch.append_batch(k, v, ik)
        return
    if family == "qsa":
        k = mx.random.normal((b, 2, n, 32)).astype(mx.float16)
        v = mx.random.normal((b, 2, n, 32)).astype(mx.float16)
        ik = mx.random.normal((b, n, 16)).astype(mx.float16)
        mx.eval(k, v, ik)
        ok = batch.append_batch_qsa(k, v, ik)
        assert ok is True
        return
    dim = 128 if family == "kvarn" else 64
    k = mx.random.normal((b, 2, n, dim)).astype(mx.float16)
    v = mx.random.normal((b, 2, n, dim)).astype(mx.float16)
    mx.eval(k, v)
    batch.update_and_fetch(k, v)


# ---- 1. Single-mode invariant and OOM propagation --------------------------


@pytest.mark.parametrize("family", ALL_PAGED_FAMILIES)
def test_single_mode_invariant_and_oom_propagation(family: str, monkeypatch):
    """Every paged family is strictly single-mode: zero fallback proxy attrs,
    post-eviction pool OOM propagates PagePoolOutOfMemoryError recognized by
    tick_guard, prior tokens stay intact, and teardown leaks zero pages."""
    _skip_if_unavailable(family)
    pool = _make_pool_for(family, num_layers=1)
    try:
        cache = _make_single(family, pool)
        assert cache.is_paged is True
        assert cache.is_active_paged is True
        assert cache.is_pooled is True
        for attr in _REMOVED_FALLBACK_ATTRS:
            assert not hasattr(cache, attr), f"{type(cache).__name__} still has {attr}"

        n0 = _initial_len(family)
        _append_single(family, cache, n0, seed=101)
        arrs = cache.pool_eval_arrays()
        if arrs:
            mx.eval(*arrs)
        assert int(cache.offset) == n0
        assert cache.lease.admitted is True

        # Force post-eviction OOM on growth beyond current reservation.
        monkeypatch.setattr(
            pool,
            "ensure_capacity",
            lambda *a, **kw: (_ for _ in ()).throw(
                PagePoolOutOfMemoryError("forced pool oom")
            ),
        )
        cap = int(cache.lease.capacity_rows)
        grow_n = (
            max(128, cap - int(cache.n_sealed) * 128 + 128)
            if family == "kvarn"
            else max(16, cap - n0 + 16)
        )
        with pytest.raises(PagePoolOutOfMemoryError) as exc_info:
            _append_single(family, cache, grow_n, seed=102)
        assert is_memory_error(exc_info.value) is True
        assert is_allocator_refusal(exc_info.value) is True
        assert cache.is_active_paged is True
        assert int(cache.offset) == n0

        release_prompt_cache([cache])
        pool.drain()
        assert pool.live_page_count() == 0
        assert pool.pool_unclosed_leases == 0
    finally:
        pool.close()


# ---- 2. CacheFamilySpec registry consistency and zero-alloc copied_bytes ---


@pytest.mark.parametrize("family", ALL_PAGED_FAMILIES)
def test_family_registry_dispatch_and_accounting(family: str):
    """CacheFamilySpec resolves every paged and dense family consistently,
    and non_paged_bytes_for_cache / demote_paged_to_dense agree with the spec."""
    _skip_if_unavailable(family)
    pool = _make_pool_for(family, num_layers=1)
    try:
        cache = _make_single(family, pool)
        dense_tmpl = _make_dense_template(family)
        spec_p = family_spec_for(cache)
        spec_d = family_spec_for(dense_tmpl)
        assert spec_p is not None and spec_p.family == family
        assert spec_d is spec_p
        assert spec_p in paged_family_specs()
        assert spec_p in all_family_specs()
        assert apc_capability_for(cache) == spec_p.apc_capability
        assert is_block_tier_eligible(cache) is spec_p.block_eligible

        n0 = _initial_len(family)
        _append_single(family, cache, n0, seed=201)
        arrs = cache.pool_eval_arrays()
        if arrs:
            mx.eval(*arrs)

        np_bytes = non_paged_bytes_for_cache(cache)
        if family == "kvarn":
            assert np_bytes == float(cache.side_nbytes)
            assert np_bytes > 0.0
        else:
            assert np_bytes == 0.0

        tag = ckpt_layout_tag(cache)
        if spec_p.supports_ckpt_tier:
            assert tag is not None
        else:
            assert tag is None

        demoted = demote_paged_to_dense(cache)
        assert not getattr(demoted, "is_paged", False)
        assert type(demoted) is type(dense_tmpl)
        assert int(demoted.offset) == n0

        release_prompt_cache([cache])
        pool.drain()
        assert pool.live_page_count() == 0
        assert pool.pool_unclosed_leases == 0
    finally:
        pool.close()


def test_copied_bytes_for_cache_matches_clone_and_rejects_custom_override():
    """Zero-alloc copied_bytes_for_cache matches actual clone byte counts for
    registered dense families and returns None on custom snapshot overrides."""
    from gmlx._vendor.mlx_vlm.apc_adapters import clone_cache_entry

    def _arr_bytes(obj: Any) -> int:
        if isinstance(obj, mx.array):
            return int(obj.nbytes)
        if isinstance(obj, (list, tuple)):
            return sum(_arr_bytes(x) for x in obj)
        if isinstance(obj, dict):
            return sum(_arr_bytes(v) for v in obj.values())
        return 0

    def _cache_bytes(c: Any) -> int:
        if isinstance(c, CacheList):
            return sum(_cache_bytes(x) for x in c.caches)
        if isinstance(c, ArraysCache):
            return _arr_bytes((c.cache, c.left_padding, c.lengths))
        if isinstance(c, MSAKVCache):
            return _arr_bytes((c.keys, c.values, c.ik))
        return _arr_bytes((getattr(c, "keys", None), getattr(c, "values", None)))

    k = mx.ones((1, 2, 16, 64), dtype=mx.float16)
    v = mx.ones((1, 2, 16, 64), dtype=mx.float16)
    ik = mx.ones((1, 1, 16, 16), dtype=mx.float16)
    k_lat = mx.ones((1, 1, 16, 32), dtype=mx.float16)
    v_lat = mx.zeros((1, 1, 16, 0), dtype=mx.float16)
    mx.eval(k, v, ik, k_lat, v_lat)

    kv = KVCache()
    kv.update_and_fetch(k, v)
    rot = RotatingKVCache(max_size=32, keep=0)
    rot.update_and_fetch(k, v)
    buf = BufferedRotatingKVCache(max_size=32, keep=0)
    buf.update_and_fetch(k, v)
    qc = QuantizedKVCache(group_size=64, bits=8)
    qc.update_and_fetch(k, v)
    arr = ArraysCache(size=1)
    arr.cache[0] = mx.ones((1, 8), dtype=mx.float16)
    h4 = HyV4KVCache()
    h4.update_and_fetch(k_lat, v_lat)
    h4f = HyV4FlashKVCache()
    h4f.update_and_fetch(k_lat, v_lat)
    msa = MSAKVCache()
    msa.update_and_fetch_msa(k, v, ik)
    bkv = BatchKVCache([0])
    bkv.update_and_fetch(k, v)
    brot = BatchRotatingKVCache(max_size=32, left_padding=[0])
    brot.update_and_fetch(k, v)
    bq = BatchQuantizedKVCache([0], group_size=64, bits=8)
    bq.update_and_fetch(k, v)
    cl = CacheList(kv, arr)

    for c in (kv, rot, buf, qc, arr, h4, h4f, msa, bkv, brot, bq, cl):
        booked = copied_bytes_for_cache(c)
        assert booked is not None and booked > 0, type(c).__name__
        evals: list[Any] = []
        cloned = clone_cache_entry(c, min_capacity_tokens=None, eval_targets=evals)
        if evals:
            mx.eval(*evals)
        assert cloned is not None, type(c).__name__
        assert booked == _cache_bytes(cloned), type(c).__name__

    class _CustomKV(KVCache):
        def prefix_cache_snapshot(self):
            return super().prefix_cache_snapshot()

    custom = _CustomKV()
    custom.update_and_fetch(k, v)
    assert copied_bytes_for_cache(custom) is None


# ---- 3. Single-row lifecycle: trim, rollback CoW, cursor, split-run deps ---


@pytest.mark.parametrize("family", ALL_PAGED_FAMILIES)
def test_single_row_lifecycle_trim_rollback_cursor_and_split_deps(
    family: str, monkeypatch
):
    """Append, commit, snapshot/restore cursor (single-run and split-run),
    rollback CoW preserving captured spans, and clean zero-leak teardown."""
    _skip_if_unavailable(family)
    monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
    pool = _make_pool_for(family, num_layers=1)
    try:
        cache = _make_single(family, pool)
        mark_explicit_commit([cache], True)
        n0 = _initial_len(family)
        _append_single(family, cache, n0, seed=301)
        arrs = cache.pool_eval_arrays()
        if arrs:
            mx.eval(*arrs)
        cache.commit()

        # Single-run cursor snapshot + restore + trim + CoW append.
        snap = cache.snapshot_cursor()
        _append_single(family, cache, 4, seed=302)
        assert int(cache.offset) == n0 + 4
        cache.restore_cursor(snap)
        assert int(cache.offset) == n0

        # Capture span before trim + re-append; span must stay untouched and NaN-free.
        span_len = int(cache.n_sealed) * 128 if family == "kvarn" else n0
        span = pool.capture_span(cache.lease, span_len, retire=False)
        assert span is not None
        before_streams, _ = span.materialize_streams(0)
        mx.eval(*before_streams)
        before_snap = [mx.contiguous(mx.array(a)) for a in before_streams]
        mx.eval(*before_snap)

        trim_n = 160 if family == "kvarn" else 4
        assert int(cache.trim(trim_n)) == trim_n
        assert int(cache.offset) == n0 - trim_n
        _append_single(family, cache, trim_n, seed=303)
        assert int(cache.offset) == n0
        arrs2 = cache.pool_eval_arrays()
        if arrs2:
            mx.eval(*arrs2)

        after_streams, _ = span.materialize_streams(0)
        mx.eval(*after_streams)
        assert len(after_streams) == len(before_snap)
        for b_arr, a_arr in zip(before_snap, after_streams):
            assert b_arr.shape == a_arr.shape
            if a_arr.dtype in (mx.float16, mx.bfloat16, mx.float32):
                assert bool(mx.all(mx.isfinite(a_arr)).item())
            assert bool(mx.array_equal(b_arr, a_arr).item())

        # Split-run snapshot_cursor + note_extra_deps + restore_cursor cleans
        # aborted _last_write_deps without leaving stale entries.
        lease = cache.lease
        lease.single_run = False
        lease.extent_id = -1
        snap_sp = cache.snapshot_cursor()
        dep = mx.add(mx.ones((1, 2), dtype=mx.float32), mx.ones((1, 2), dtype=mx.float32))
        cache.note_extra_deps([dep])
        cache.restore_cursor(snap_sp)
        hk = lease._holder_key
        for bucket in pool._last_write_deps.values():
            assert hk not in bucket or all(a is not dep for a in bucket[hk])

        span.release()
        release_prompt_cache([cache])
        pool.drain()
        assert pool.live_page_count() == 0
        assert pool.pool_unclosed_leases == 0
    finally:
        pool.close()


# ---- 4. Batch write fences, extend, filter, merge, and QSA direct replay ---


@pytest.mark.parametrize("family", ALL_PAGED_BATCH_FAMILIES)
def test_batch_write_fences_extend_filter_and_dense_merge(family: str, monkeypatch):
    """Write fences flow through depends_keys -> pool_eval_arrays -> extend ->
    non-empty filter, clear on empty filter, and dense fallback merge submits
    pending deps via async_eval without releasing caller leases."""
    _skip_if_unavailable(family)
    if not kq_has_paged_batch_ops():
        pytest.skip("paged batch ops unavailable")
    pool = _make_pool_for(family, num_layers=1)
    try:
        h = mx.ones((1, 2), dtype=mx.float32)
        b_a = _make_batch(family, pool, n_rows=1)
        b_b = _make_batch(family, pool, n_rows=1)
        depends_keys(b_b, h)
        assert any(a is h for a in b_b.pool_eval_arrays())

        b_a.extend(b_b)
        assert any(a is h for a in b_a.pool_eval_arrays())

        # Non-empty filter keeps queued dep on unallocated survivor; empty clears.
        b_a.filter([0])
        assert any(a is h for a in b_a.pool_eval_arrays())
        b_a.filter([])
        assert not any(a is h for a in b_a.pool_eval_arrays())
        release_prompt_cache([b_a])

        # Dense fallback merge (paged row + dense row) preserves pending dep
        # (submitted via mx.async_eval) without releasing caller's paged lease.
        h_m = mx.ones((1, 2), dtype=mx.float32)
        r_p = _make_single(family, pool)
        r_d = _make_dense_template(family)
        depends_keys(r_p, h_m)
        lease_p = r_p.lease
        seen_evals: list[Any] = []
        orig_async = mx.async_eval

        def _spy_async(*args, **kw):
            seen_evals.extend(args)
            return orig_async(*args, **kw)

        monkeypatch.setattr(mx, "async_eval", _spy_async)
        merged = type(r_p).merge([r_p, r_d])
        monkeypatch.setattr(mx, "async_eval", orig_async)
        assert not getattr(merged, "is_paged", False)
        assert any(a is h_m for a in seen_evals)
        assert lease_p.released is False
        release_prompt_cache([r_p])
        assert lease_p.released is True

        # Active batch append + release leaks zero pages.
        b_live = _make_batch(family, pool, n_rows=2)
        _append_batch(family, b_live, 8, seed=401)
        ev = b_live.pool_eval_arrays()
        if ev:
            mx.eval(*ev)
        release_prompt_cache([b_live])
        pool.drain()
        assert pool.live_page_count() == 0
        assert pool.pool_unclosed_leases == 0
    finally:
        pool.close()


def test_qsa_whole_paged_state_declines_direct_replay_with_extra_deps():
    """qsa_whole.paged_state declines direct replay while _extra_deps is non-empty
    so pending write fences are never bypassed."""
    _skip_if_unavailable("qsa")
    from gmlx.models.qwen4_exp.qsa_whole import paged_state

    pool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=4096,
        budget_bytes=32 << 20,
        pool_kind="qsa",
    )
    attn_stub = types.SimpleNamespace(
        ratio=4,
        indexer=types.SimpleNamespace(block_topk=512),
    )
    try:
        qc = PagedQSAKVCache.create(pool, pool.create_lease(), 0, ratio=4)
        k = mx.ones((1, 1, 2060, 8), dtype=mx.float16)
        v = mx.ones((1, 1, 2060, 8), dtype=mx.float16)
        ik = mx.ones((1, 2060, 4), dtype=mx.float16)
        mx.eval(k, v, ik)
        qc.append_qsa(k, v, ik)
        qc._n_blocks = 2060 // 4
        mx.eval(*qc.pool_eval_arrays())
        assert paged_state(attn_stub, qc, 1) is not None

        h = mx.ones((1, 2), dtype=mx.float32)
        object.__getattribute__(qc, "_extra_deps").append(h)
        assert paged_state(attn_stub, qc, 1) is None

        # Next append drains _extra_deps, restoring direct replay eligibility.
        qc.append_qsa(k[:, :, :4, :], v[:, :, :4, :], ik[:, :4, :])
        qc._n_blocks = 2064 // 4
        mx.eval(*qc.pool_eval_arrays())
        assert object.__getattribute__(qc, "_extra_deps") == []
        assert paged_state(attn_stub, qc, 1) is not None

        release_prompt_cache([qc])
        pool.drain()
        assert pool.live_page_count() == 0
        assert pool.pool_unclosed_leases == 0
    finally:
        pool.close()


# ---- 5. LayerCacheMeta policy flag propagation and zero vars() pollution ---


@pytest.mark.parametrize("family", ALL_PAGED_FAMILIES)
def test_policy_flags_survive_lifecycle_transitions(family: str):
    """Per-layer policy flags propagate across wrap, batch promotion,
    detached dense copy, exact span capture/restore/materialize, and
    default-False metadata never pollutes plain dense cache vars()."""
    _skip_if_unavailable(family)
    pool = _make_pool_for(family, num_layers=1)
    try:
        tmpl = _make_dense_template(family)
        tmpl.kv_quant_unsupported = True
        tmpl.kv_policy_exempt = True
        tmpl._kvarn_refused = True
        tmpl.preserve_auxiliary_kv_state = True
        tmpl.dense_lift = True

        if family == "kv":
            # Dense wrap_prompt_cache skips templates carrying _kvarn_refused=True;
            # verify that refusal, then construct directly via create() so all 5
            # flags are exercised across every PagedKVCache lifecycle transition.
            declined = pool.wrap_prompt_cache([tmpl])
            assert declined[0] is tmpl
            c = PagedKVCache.create(pool, pool.create_lease(), 0, template=tmpl)
        else:
            wrapped = pool.wrap_prompt_cache([tmpl])
            c = wrapped[0]
        assert getattr(c, "is_paged", False) is True
        for flag in (
            "kv_quant_unsupported",
            "kv_policy_exempt",
            "_kvarn_refused",
            "preserve_auxiliary_kv_state",
            "dense_lift",
        ):
            assert getattr(c, flag, False) is True, flag

        n0 = _initial_len(family)
        _append_single(family, c, n0, seed=501)
        arrs = c.pool_eval_arrays()
        if arrs:
            mx.eval(*arrs)

        # Detached dense copy keeps policy flags permitted for its target class
        # (plain/rotating/quantized KV targets exclude aux-only flags).
        from gmlx.cache.kv_cache import (
            _AUX_ONLY_POLICY_FLAGS,
            _PLAIN_KV_POLICY_FLAGS,
            _is_plain_kv_or_quant_target,
        )

        all_5_flags = (
            "kv_quant_unsupported",
            "kv_policy_exempt",
            "_kvarn_refused",
            "preserve_auxiliary_kv_state",
            "dense_lift",
        )
        dense_cp = c._detached_dense_copy()
        expected_dense_flags = (
            _PLAIN_KV_POLICY_FLAGS
            if _is_plain_kv_or_quant_target(dense_cp)
            else all_5_flags
        )
        for flag in expected_dense_flags:
            assert getattr(dense_cp, flag, False) is True, flag
        if _is_plain_kv_or_quant_target(dense_cp):
            for flag in _AUX_ONLY_POLICY_FLAGS:
                assert getattr(dense_cp, flag, False) is False, flag

        # L0 span capture preserves family kind and all 5 policy flags.
        l0_sp = c.capture_l0_span()
        assert l0_sp is not None
        if family in ("hy_v4", "hy_v4_flash", "msa", "nemochonk", "qsa"):
            assert getattr(l0_sp, "kind", "") == family
        for s_attr in (
            "kv_quant_unsupported",
            "kv_policy_exempt",
            "kvarn_refused",
            "preserve_auxiliary_kv_state",
            "dense_lift",
        ):
            assert getattr(l0_sp, s_attr, False) is True, s_attr
        l0_sp.release()

        # Exact span capture -> materialize_span_to_dense & restore_exact_span_item.
        span_len = int(c.n_sealed) * 128 if family == "kvarn" else n0
        sp = pool.capture_span(c.lease, span_len, retire=False)
        assert sp is not None
        captured = capture_exact_span_item(
            c,
            {id(pool): sp},
            clone_fn=lambda x: x,
            retire=False,
            target_len=n0,
        )
        assert captured is not None
        mat_dense, mat_evals = materialize_span_to_dense(captured, eval_copy=True)
        if mat_evals:
            mx.eval(*mat_evals)
        expected_mat_flags = (
            _PLAIN_KV_POLICY_FLAGS
            if _is_plain_kv_or_quant_target(mat_dense)
            else all_5_flags
        )
        for flag in expected_mat_flags:
            assert getattr(mat_dense, flag, False) is True, flag
        if _is_plain_kv_or_quant_target(mat_dense):
            for flag in _AUX_ONLY_POLICY_FLAGS:
                assert getattr(mat_dense, flag, False) is False, flag

        restored_leases: list[Any] = []

        def _lease_for(p: PagePool, _s: Any, w_sz: int) -> Any:
            ls = p.create_lease(window_size=w_sz)
            restored_leases.append(ls)
            return ls

        restored = restore_exact_span_item(
            captured,
            _lease_for,
            target_len=n0,
            clone_fn=lambda x: x,
        )
        assert restored is not None
        for flag in all_5_flags:
            assert getattr(restored, flag, False) is True, flag

        # Promote single -> 1-row batch -> extract / to_dense_batch.
        # Plain KVCache/BatchKVCache targets drop aux-only flags cleanly so
        # promotion succeeds while keeping plain-KV policy flags intact.
        batched = promote_single_to_batch(c)
        check_flags = (
            _PLAIN_KV_POLICY_FLAGS
            if _is_plain_kv_or_quant_target(batched)
            else all_5_flags
        )
        for flag in check_flags:
            assert getattr(batched, flag, False) is True, flag
        if _is_plain_kv_or_quant_target(batched):
            for flag in _AUX_ONLY_POLICY_FLAGS:
                assert getattr(batched, flag, False) is False, flag
        if hasattr(batched, "to_dense_batch"):
            db = batched.to_dense_batch()
            db_flags = (
                _PLAIN_KV_POLICY_FLAGS
                if _is_plain_kv_or_quant_target(db)
                else check_flags
            )
            for flag in db_flags:
                assert getattr(db, flag, False) is True, flag
            if _is_plain_kv_or_quant_target(db):
                for flag in _AUX_ONLY_POLICY_FLAGS:
                    assert getattr(db, flag, False) is False, flag
        if hasattr(batched, "extract"):
            ex0 = batched.extract(0)
            ex_flags = (
                _PLAIN_KV_POLICY_FLAGS
                if _is_plain_kv_or_quant_target(ex0)
                else check_flags
            )
            for flag in ex_flags:
                assert getattr(ex0, flag, False) is True, flag
            if _is_plain_kv_or_quant_target(ex0):
                for flag in _AUX_ONLY_POLICY_FLAGS:
                    assert getattr(ex0, flag, False) is False, flag

        if isinstance(captured, LayerPageSpan) or getattr(
            captured, "is_kvarn_span", False
        ):
            captured.release()
        sp.release()
        release_prompt_cache([batched, c, restored])
        pool.drain()
        assert pool.live_page_count() == 0
        assert pool.pool_unclosed_leases == 0
    finally:
        pool.close()


def test_dense_extract_to_batch_cache_and_zero_vars_pollution():
    """Dense Batch* extract/_row_view, ar._make_cache (to_batch_cache), and
    kvarn_convert_batch_stack preserve policy flags, while default-False
    LayerCacheMeta leaves stock dense vars() untouched."""
    from gmlx._vendor.mlx_vlm.generate.ar import _make_cache
    from gmlx.cache.kvarn_serve import kvarn_convert_batch_stack

    k = mx.ones((2, 2, 8, 64), dtype=mx.float16)
    v = mx.ones((2, 2, 8, 64), dtype=mx.float16)
    mx.eval(k, v)

    # 1. Default-False meta adds zero keys to stock dense caches.
    for cls, args in (
        (KVCache, ()),
        (RotatingKVCache, (32,)),
        (QuantizedKVCache, (64, 8)),
    ):
        fresh = cls(*args)
        before_keys = set(vars(fresh).keys())
        LayerCacheMeta.from_cache(fresh).apply_to(fresh)
        assert set(vars(fresh).keys()) == before_keys

    # 2. Dense batch extract / _row_view preserve policy flags.
    bk = BatchKVCache([0, 0])
    bk.update_and_fetch(k, v)
    bk.kv_policy_exempt = True
    bk.kv_quant_unsupported = True
    rv0 = bk._row_view(0)
    assert getattr(rv0, "kv_policy_exempt", False) is True
    assert getattr(rv0, "kv_quant_unsupported", False) is True

    br = BatchRotatingKVCache(32, [0, 0])
    br.update_and_fetch(k, v)
    br.kv_policy_exempt = True
    ex_r = br.extract(0)
    assert getattr(ex_r, "kv_policy_exempt", False) is True

    bq = BatchQuantizedKVCache([0, 0], group_size=64, bits=8)
    bq.update_and_fetch(k, v)
    bq.kv_policy_exempt = True
    ex_q = bq.extract(0)
    assert getattr(ex_q, "kv_policy_exempt", False) is True

    # 3. ar._make_cache (to_batch_cache) preserves policy flags on KVCache / RotatingKVCache.
    def _make_stub_stack():
        sk = KVCache()
        sk.kv_policy_exempt = True
        sk.kv_quant_unsupported = True
        sr = RotatingKVCache(max_size=32, keep=0)
        sr.kv_policy_exempt = True
        return [sk, sr]

    stub_model = types.SimpleNamespace(make_cache=_make_stub_stack)
    bc_list = _make_cache(stub_model, [0, 4])
    assert getattr(bc_list[0], "kv_policy_exempt", False) is True
    assert getattr(bc_list[0], "kv_quant_unsupported", False) is True
    assert getattr(bc_list[1], "kv_policy_exempt", False) is True

    # 4. kvarn_convert_batch_stack preserves policy flags on untouched & converted layers.
    bk_plain = BatchKVCache([0])
    bk_plain.kv_policy_exempt = True
    bk_refused = BatchKVCache([0])
    bk_refused.kv_quant_unsupported = True
    policy = types.SimpleNamespace(
        per_layer=(
            types.SimpleNamespace(quantize=True),
            types.SimpleNamespace(quantize=False),
        )
    )
    conv = [bk_plain, bk_refused]
    n_conv = kvarn_convert_batch_stack(conv, policy, [0], 6, 6, 128)
    assert n_conv == 1
    assert isinstance(conv[0], BatchKVarNKVCache)
    assert getattr(conv[0], "kv_policy_exempt", False) is True
    assert conv[1] is bk_refused
    assert getattr(conv[1], "kv_quant_unsupported", False) is True


# ---- 6. Boundary OOM returns real dense caches -----------------------------


def test_boundary_oom_returns_real_dense_caches(monkeypatch):
    """Disk restore and dense-batch ingest catch PagePoolOutOfMemoryError at
    boundaries and return real dense caches (or None for ingest) with zero
    leaked leases or pages."""
    from gmlx._vendor.mlx_vlm.apc import make_warm_kv_cache_from_layers

    dp = _make_pool_for("kv", num_layers=1)
    try:
        k = mx.ones((1, 2, 16, 64), dtype=mx.float16)
        v = mx.ones((1, 2, 16, 64), dtype=mx.float16)
        mx.eval(k, v)

        # Disk restore OOM returns real dense KVCache.
        monkeypatch.setattr(
            dp,
            "admit_lease",
            lambda *a, **kw: (_ for _ in ()).throw(
                PagePoolOutOfMemoryError("disk boundary oom")
            ),
        )
        warm = make_warm_kv_cache_from_layers([k], [v], 16, kv_pool=dp)
        assert len(warm) == 1
        assert type(warm[0]) is KVCache
        assert not getattr(warm[0], "is_paged", False)
        assert warm[0].offset == 16
        dp.drain()
        assert dp.live_page_count() == 0
        assert dp.pool_unclosed_leases == 0

        # ingest_dense_stack_for_paged_batch OOM returns None cleanly.
        tmpl = PagedBatchKVCache(dp, 0, [PagedKVCache.create(dp, dp.create_lease(), 0)])
        dense_b = BatchKVCache([0])
        dense_b.update_and_fetch(k, v)
        ing = ingest_dense_stack_for_paged_batch([tmpl], [dense_b])
        assert ing is None
        release_prompt_cache([tmpl])
        dp.drain()
        assert dp.live_page_count() == 0
        assert dp.pool_unclosed_leases == 0
    finally:
        dp.close()

    # Up-front static incompatibility keeps real dense caches without leaking leases.
    wp = _make_pool_for("window", num_layers=2)
    try:
        w_keep = RotatingKVCache(max_size=64, keep=4)
        w_ok = RotatingKVCache(max_size=64, keep=0)
        wrapped = wp.wrap_prompt_cache([w_keep, w_ok])
        assert wrapped[0] is w_keep and type(wrapped[0]) is RotatingKVCache
        assert isinstance(wrapped[1], PagedWindowKVCache)
        release_prompt_cache(wrapped)
        wp.drain()
        assert wp.pool_unclosed_leases == 0
    finally:
        wp.close()


# ---- 7. APC lone harvest rejects every non-block-eligible family -----------


def test_lone_harvest_rejects_all_non_block_eligible_families(monkeypatch):
    """install_apc_lone_harvest uses is_block_tier_eligible and rejects
    window, qsa, msa, hy_v4, hy_v4_flash, nemochonk, kvarn, CacheList, and
    preserve_auxiliary_kv_state caches while accepting plain/quantized KV."""
    from gmlx._vendor.mlx_vlm import apc as _apc
    from gmlx.cache.apc_manager import GmlxAPCManager
    from gmlx.serve.patches.apc import install_apc_lone_harvest

    monkeypatch.setattr(
        _apc,
        "harvest_blocks_from_batch_cache",
        _apc.harvest_blocks_from_batch_cache,
    )
    monkeypatch.setattr(
        _apc,
        "_kq_lone_harvest",
        getattr(_apc, "_kq_lone_harvest", False),
        raising=False,
    )
    install_apc_lone_harvest()

    mgr = GmlxAPCManager(num_blocks=16, block_size=16)
    toks = list(range(1, 17))
    k = mx.ones((1, 2, 16, 64), dtype=mx.float16)
    v = mx.ones((1, 2, 16, 64), dtype=mx.float16)
    ik4 = mx.ones((1, 1, 16, 16), dtype=mx.float16)
    ik3 = mx.ones((1, 16, 16), dtype=mx.float16)
    k_lat = mx.ones((1, 1, 16, 32), dtype=mx.float16)
    v_lat = mx.zeros((1, 1, 16, 0), dtype=mx.float16)
    mx.eval(k, v, ik4, ik3, k_lat, v_lat)

    # Non-block-eligible caches must all return [] without error.
    non_eligible: list[Any] = []
    rot = RotatingKVCache(max_size=32, keep=0)
    rot.update_and_fetch(k, v)
    non_eligible.append(rot)

    qsa = QSAKVCache(ratio=4)
    qsa.append_qsa(k[:, :, :, :32], v[:, :, :, :32], ik3)
    non_eligible.append(qsa)

    msa = MSAKVCache()
    msa.update_and_fetch_msa(k[:, :, :, :32], v[:, :, :, :32], ik4)
    non_eligible.append(msa)

    h4 = HyV4KVCache()
    h4.update_and_fetch(k_lat, v_lat)
    non_eligible.append(h4)

    h4f = HyV4FlashKVCache()
    h4f.update_and_fetch(k_lat, v_lat)
    non_eligible.append(h4f)

    nc = NemochonkAttnCache()
    nc.append(k[:, :, :, :32], v[:, :, :, :32], ik3)
    non_eligible.append(nc)

    kv_aux = KVCache()
    kv_aux.update_and_fetch(k, v)
    kv_aux.preserve_auxiliary_kv_state = True
    non_eligible.append(kv_aux)

    kv_plain = KVCache()
    kv_plain.update_and_fetch(k, v)
    non_eligible.append(CacheList(kv_plain, ArraysCache(size=1)))

    non_eligible.append(KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128))

    for entry in non_eligible:
        assert is_block_tier_eligible(entry) is False, type(entry).__name__
        assert (
            _apc.harvest_blocks_from_batch_cache(mgr, [entry], toks) == []
        ), type(entry).__name__

    # Plain KVCache IS block-tier eligible and harvests 1 block.
    assert is_block_tier_eligible(kv_plain) is True
    blks = _apc.harvest_blocks_from_batch_cache(mgr, [kv_plain], toks)
    assert len(blks) == 1
    mgr.release(blks)
    mgr.clear()


# ---- 8. Transactional OOM, bind_layer Metal OOM, registry & merge parity ---


def test_transactional_deps_and_qpad_on_oom(monkeypatch):
    """Failed appends on single-row and left-padded batched paged caches
    preserve queued _extra_deps and leave _query_left_pad and row offsets
    unmodified."""
    dp = _make_pool_for("kv", num_layers=1)
    try:
        # 1. Single-row OOM preserves _extra_deps.
        ls0 = dp.create_lease()
        c0 = PagedKVCache.create(dp, ls0, 0)
        dep = mx.array([1.0], dtype=mx.float16)
        c0.note_extra_deps([dep])
        orig_admit = dp.admit_lease
        monkeypatch.setattr(
            dp,
            "admit_lease",
            lambda *a, **kw: (_ for _ in ()).throw(
                PagePoolOutOfMemoryError("single oom")
            ),
        )
        k = mx.ones((1, 2, 8, 64), dtype=mx.float16)
        v = mx.ones((1, 2, 8, 64), dtype=mx.float16)
        with pytest.raises(PagePoolOutOfMemoryError):
            c0.update_and_fetch(k, v)
        assert len(c0._extra_deps) == 1
        assert c0.offset == 0

        # 2. Left-padded multi-row batch OOM on row 1 leaves row 0 and
        # _query_left_pad untouched and preserves batch _extra_deps.
        monkeypatch.setattr(dp, "admit_lease", orig_admit)
        r0 = PagedKVCache.create(dp, dp.create_lease(), 0)
        r1 = PagedKVCache.create(dp, dp.create_lease(), 0)
        bc = PagedBatchKVCache(dp, 0, [r0, r1], left_padding=[0, 2])
        bc.note_extra_deps([dep])
        calls = {"n": 0}

        def _fail_second_row(lease, *a, **kw):
            calls["n"] += 1
            if calls["n"] >= 2:
                raise PagePoolOutOfMemoryError("row1 oom")
            return orig_admit(lease, *a, **kw)

        monkeypatch.setattr(dp, "admit_lease", _fail_second_row)
        kb = mx.ones((2, 2, 6, 64), dtype=mx.float16)
        vb = mx.ones((2, 2, 6, 64), dtype=mx.float16)
        with pytest.raises(PagePoolOutOfMemoryError):
            bc.update_and_fetch(kb, vb)
        assert list(bc._query_left_pad) == [0, 2]
        assert r0.offset == 0 and r1.offset == 0
        assert bc._idx == 0
        assert len(bc._extra_deps) == 1

        # 3. Demoting to dense preserves and submits pending _extra_deps cleanly.
        monkeypatch.setattr(dp, "admit_lease", orig_admit)
        evaled_dep: list[Any] = []
        orig_async = mx.async_eval

        def _spy_async_d(*args, **kw):
            evaled_dep.extend(args)
            return orig_async(*args, **kw)

        monkeypatch.setattr(mx, "async_eval", _spy_async_d)
        dense_b = bc.to_dense_batch()
        monkeypatch.setattr(mx, "async_eval", orig_async)
        assert isinstance(dense_b, BatchKVCache)
        assert not hasattr(dense_b, "_extra_deps")
        assert any(a is dep for a in evaled_dep)

        release_prompt_cache([c0, bc])
        dp.drain()
        assert dp.live_page_count() == 0
        assert dp.pool_unclosed_leases == 0
    finally:
        dp.close()


def test_bind_layer_wraps_metal_oom_but_not_faults(monkeypatch):
    """PagePool.bind_layer wraps Metal allocator RuntimeErrors into
    PagePoolOutOfMemoryError (so boundary disk restores fall back to dense)
    while leaving non-memory command-buffer faults as RuntimeError."""
    from gmlx._vendor.mlx_vlm.apc import make_warm_kv_cache_from_layers

    dp = _make_pool_for("kv", num_layers=2)
    try:
        # Allocate one extent on layer 0 so binding layer 1 allocates a slab.
        ls = dp.create_lease()
        c0 = PagedKVCache.create(dp, ls, 0)
        k = mx.ones((1, 2, 8, 64), dtype=mx.float16)
        v = mx.ones((1, 2, 8, 64), dtype=mx.float16)
        mx.eval(k, v)
        c0.update_and_fetch(k, v)
        mx.eval(*c0.pool_eval_arrays())

        def _metal_oom(_ext, _li):
            raise RuntimeError("[metal::malloc] Attempting to allocate 1024 bytes")

        monkeypatch.setattr(dp, "_alloc_extent_layer_slab", _metal_oom)
        s = dp._kq.KVStream(2, 64, 1, mx.float16)
        with pytest.raises(PagePoolOutOfMemoryError):
            dp.bind_layer(1, [s, s])
        assert dp.layer_streams(1) is None

        # Non-memory GPU fault stays RuntimeError.
        def _gpu_fault(_ext, _li):
            raise RuntimeError("Command buffer execution failed: timeout")

        monkeypatch.setattr(dp, "_alloc_extent_layer_slab", _gpu_fault)
        with pytest.raises(RuntimeError, match="Command buffer execution failed"):
            dp.bind_layer(1, [s, s])
        assert dp.layer_streams(1) is None

        # Disk warm restore catches Metal bind OOM and returns real dense caches.
        monkeypatch.setattr(dp, "_alloc_extent_layer_slab", _metal_oom)
        warm = make_warm_kv_cache_from_layers([k, k], [v, v], 8, kv_pool=dp)
        assert len(warm) == 2
        assert all(type(x) is KVCache for x in warm)
        assert all(x.offset == 8 for x in warm)

        release_prompt_cache([c0])
        dp.drain()
        assert dp.live_page_count() == 0
        assert dp.pool_unclosed_leases == 0
    finally:
        dp.close()


def test_registry_batch_kv_parity_window_span_and_copied_bytes():
    """Verify GMLX_KV_PAGED=0 parity for BatchKVCache block eligibility,
    window span fallback when max_size==0, nested exact_entry_is_paged,
    zero-offset QuantizedKVCache promotion, and SwitchRouter/RingSliding
    exact copied_bytes."""
    from gmlx._vendor.mlx_vlm.apc_adapters import apc_block_eligible
    from gmlx._vendor.mlx_vlm.models.unlimited_ocr.language import (
        RingSlidingKVCache,
    )
    from gmlx.cache.family_registry import (
        exact_entry_is_paged,
        family_spec_for_span,
        is_block_harvest_eligible,
        is_exact_trimmable_span,
    )
    from gmlx.models.granite_switch.model import (
        SwitchRouterBatchCache,
        SwitchRouterCache,
    )

    bk = BatchKVCache([0])
    assert is_block_tier_eligible(bk) is False
    assert apc_block_eligible(bk) is False
    assert is_block_harvest_eligible(bk) is True

    # Zero-offset QuantizedKVCache promotion does not attach stale keys.
    qc_empty = QuantizedKVCache(group_size=64, bits=8)
    k = mx.ones((1, 2, 8, 64), dtype=mx.float16)
    v = mx.ones((1, 2, 8, 64), dtype=mx.float16)
    qc_empty.update_and_fetch(k, v)
    qc_empty.trim(8)
    assert qc_empty.offset == 0 and qc_empty.keys is not None
    bq_empty = promote_single_to_batch(qc_empty)
    assert isinstance(bq_empty, BatchQuantizedKVCache)
    assert bq_empty.keys is None and bq_empty._idx == 0

    # Window LayerPageSpan with default max_size=0 resolves to "window".
    wp = _make_pool_for("window", num_layers=1)
    try:
        ls = wp.create_lease(window_size=32)
        pw = PagedWindowKVCache.create(wp, ls, 0, max_size=32)
        k40 = mx.ones((1, 2, 40, 64), dtype=mx.float16)
        v40 = mx.ones((1, 2, 40, 64), dtype=mx.float16)
        pw.update_and_fetch(k40, v40)
        mx.eval(*pw.pool_eval_arrays())
        sp = wp.capture_span(ls, 40, retire=False)
        assert sp is not None
        lps = LayerPageSpan(sp, 0)  # default max_size=0
        spec = family_spec_for_span(lps)
        assert spec is not None and spec.family == "window"
        assert is_exact_trimmable_span(lps, entry_len=40) is False

        # Nested CacheList / tuple detection in exact_entry_is_paged.
        nested_entry = types.SimpleNamespace(
            prompt_cache=[CacheList(CacheList(lps))]
        )
        assert exact_entry_is_paged(nested_entry) is True
        tuple_entry = types.SimpleNamespace(prompt_cache=[(KVCache(), (lps,))])
        assert exact_entry_is_paged(tuple_entry) is True

        lps.release()
        release_prompt_cache([pw])
        wp.drain()
        assert wp.pool_unclosed_leases == 0
    finally:
        wp.close()

    # SwitchRouterCache, SwitchRouterBatchCache, RingSlidingKVCache exact copied_bytes.
    sr = SwitchRouterCache()
    sr.update_and_fetch(
        mx.ones((1, 1, 8, 1), dtype=mx.float32),
        mx.ones((1, 1, 8, 1), dtype=mx.float32),
    )
    assert copied_bytes_for_cache(sr) == 8 * 4 * 2

    srb1 = SwitchRouterBatchCache([0])
    srb1.update_and_fetch(
        mx.ones((1, 1, 8, 1), dtype=mx.float32),
        mx.ones((1, 1, 8, 1), dtype=mx.float32),
    )
    assert copied_bytes_for_cache(srb1) == 8 * 4 * 2

    srb2 = SwitchRouterBatchCache([0, 0])
    srb2.update_and_fetch(
        mx.ones((2, 1, 8, 1), dtype=mx.float32),
        mx.ones((2, 1, 8, 1), dtype=mx.float32),
    )
    assert copied_bytes_for_cache(srb2) is None

    rs = RingSlidingKVCache(window_size=32)
    rs.update_and_fetch(k, v)
    assert copied_bytes_for_cache(rs) == 8 * 2 * 64 * 2 * 2


def test_kvarn_batch_row_error_unwind_and_multi_batch_merge(monkeypatch):
    """kvarn_batch_row releases its own lease on non-OOM ValueError, and
    PagedBatchKVarNKVCache.merge handles multi-entry batch merges cleanly."""
    _skip_if_unavailable("kvarn")
    from gmlx.cache.kvarn_cache import kvarn_batch_row

    kp = _make_pool_for("kvarn", num_layers=1)
    try:
        ls_a = kp.create_lease()
        pk_a = PagedKVarNKVCache.create(kp, ls_a, 0, k_bits=6, v_bits=6, tail_tokens=128)
        pb_a = PagedBatchKVarNKVCache.merge([pk_a])

        # Non-OOM ValueError (head dim not multiple of 128) must release row_lease.
        created: list[Any] = []
        orig_create = kp.create_lease

        def _track_create(*a, **kw):
            ls = orig_create(*a, **kw)
            created.append(ls)
            return ls

        monkeypatch.setattr(kp, "create_lease", _track_create)
        bad_kv = KVCache()
        bad_kv.update_and_fetch(
            mx.ones((1, 2, 4, 64), dtype=mx.float16),
            mx.ones((1, 2, 4, 64), dtype=mx.float16),
        )
        with pytest.raises(ValueError):
            kvarn_batch_row(pb_a, bad_kv)
        assert len(created) == 1 and created[0].released is True
        assert kp.is_layer_refused(0) is True
        monkeypatch.setattr(kp, "create_lease", orig_create)
        kp.drain()
        assert kp.pool_unclosed_leases == 0

        # wrap_batch_prompt_cache skips the refused layer on kp and preserves
        # policy flags on a fresh unrefused pool kp2.
        bk_tmpl = BatchKVarNKVCache([0], k_bits=6, v_bits=6, tail_tokens=128)
        bk_tmpl.kv_policy_exempt = True
        bk_tmpl.kv_quant_unsupported = True
        assert type(kp.wrap_batch_prompt_cache([bk_tmpl], [0])[0]) is BatchKVarNKVCache

        kp2 = _make_pool_for("kvarn", num_layers=1)
        try:
            wrapped_k = kp2.wrap_batch_prompt_cache([bk_tmpl], [0])
            assert isinstance(wrapped_k[0], PagedBatchKVarNKVCache)
            assert getattr(wrapped_k[0], "kv_policy_exempt", False) is True
            assert getattr(wrapped_k[0], "kv_quant_unsupported", False) is True

            # row_cache zero-copy view preserves pending batch deps.
            dep_rc = mx.ones((1,), dtype=mx.float16)
            wrapped_k[0].note_extra_deps([dep_rc])
            rc0 = wrapped_k[0].row_cache(0)
            assert any(a is dep_rc for a in rc0.pool_eval_arrays())
            release_prompt_cache(wrapped_k)
            kp2.drain()
        finally:
            kp2.close()

        # Multi-entry merge containing PagedBatchKVarNKVCache falls back to
        # dense BatchKVarNKVCache cleanly without writing unread _extra_deps
        # and without clearing deps on live caller caches.
        ls_b = kp.create_lease()
        pk_b = PagedKVarNKVCache.create(kp, ls_b, 0, k_bits=6, v_bits=6, tail_tokens=128)
        pb_b = PagedBatchKVarNKVCache.merge([pk_b])
        dep = mx.array([1.0], dtype=mx.float16)
        pb_a.note_extra_deps([dep])
        merged = PagedBatchKVarNKVCache.merge([pb_a, pb_b])
        assert type(merged) is BatchKVarNKVCache
        assert len(merged.ends) == 2
        assert not hasattr(merged, "_extra_deps")
        assert any(a is dep for a in pb_a.pool_eval_arrays())

        release_prompt_cache([pb_a, pb_b])
        kp.drain()
        assert kp.live_page_count() == 0
        assert kp.pool_unclosed_leases == 0
    finally:
        kp.close()


def test_allocate_extent_fault_propagation_and_split_unwind(monkeypatch):
    """Non-memory GPU command-buffer faults in _allocate_extent propagate
    without evicting or reclassifying to PagePoolOutOfMemoryError, and
    _alloc_split_pages quarantines any claimed pages on fault."""
    dp = _make_pool_for("kv", num_layers=1)
    try:
        s = dp._kq.KVStream(2, 64, 1, mx.float16)
        dp.bind_layer(0, [s, s])
        evict_calls = {"n": 0}
        dp.register_evict_callback(
            lambda _b: evict_calls.__setitem__("n", evict_calls["n"] + 1) or 0
        )

        # Allocate first extent with 2 free pages, claim 1, then inject a
        # command-buffer timeout when _alloc_split_pages tries a new extent.
        ls0 = dp.create_lease()
        dp.admit_lease(ls0, dp.page_size)
        assert dp.live_page_count() >= 1

        def _gpu_fault(_ext, _li):
            raise RuntimeError("Command buffer execution failed: timeout")

        monkeypatch.setattr(dp, "_alloc_extent_layer_slab", _gpu_fault)

        with pytest.raises(RuntimeError, match="Command buffer execution failed"):
            dp._allocate_extent(2, allow_floor=True)
        assert evict_calls["n"] == 0

        # Claim remaining free pages in extent 0 + require extra extent -> fault
        # must quarantine the picked pages instead of leaking them.
        live_before = dp.live_page_count()
        with dp._lock:
            free_in_ext0 = sum(
                length for _, length in dp._extents[0].free_runs()
            )
        with pytest.raises(RuntimeError, match="Command buffer execution failed"):
            with dp._lock:
                dp._alloc_split_pages(free_in_ext0 + 2)
        dp.drain()
        assert dp.live_page_count() == live_before
        assert evict_calls["n"] == 0

        ls0.release()
        dp.drain()
        assert dp.live_page_count() == 0
    finally:
        dp.close()


def test_ingest_and_kvarn_batch_row_handle_context_length_value_error():
    """Dense-to-paged batch admission catches ValueError (such as offset
    exceeding pool.context_length) cleanly and falls back without leaking."""
    dp = PagePool(
        num_layers=1, page_size=128, context_length=128, pool_kind="dense"
    )
    try:
        tmpl = PagedBatchKVCache(
            dp, 0, [PagedKVCache.create(dp, dp.create_lease(), 0)]
        )
        dense_long = BatchKVCache([0])
        k256 = mx.ones((1, 2, 256, 64), dtype=mx.float16)
        v256 = mx.ones((1, 2, 256, 64), dtype=mx.float16)
        mx.eval(k256, v256)
        dense_long.update_and_fetch(k256, v256)
        assert ingest_dense_stack_for_paged_batch([tmpl], [dense_long]) is None
        release_prompt_cache([tmpl])
        dp.drain()
        assert dp.live_page_count() == 0
        assert dp.pool_unclosed_leases == 0
    finally:
        dp.close()


def test_batch_write_fences_qsa_cow_flags_order_and_tuples(monkeypatch):
    """Cover PagedBatchWindowKVCache.extract deps, QSA/Nemochonk extend dep
    order, QSA VLM backfill & block CoW pre-prepare + mixed pending has_pos,
    wrap_batch_prompt_cache flags, walk_paged_leases order, RingSliding wrap
    copied_bytes, and tuple exact-tier span round-trip."""
    from gmlx._vendor.mlx_vlm.models.unlimited_ocr.language import (
        RingSlidingKVCache,
    )
    from gmlx.cache.apc_manager import _iter_cache_leaves
    from gmlx.cache.paged_base import (
        attach_or_eval_deps,
        iter_paged_caches,
        walk_paged_leases,
    )

    # 1. walk_paged_leases & iter_paged_caches preserve forward order.
    dp = _make_pool_for("kv", num_layers=2)
    try:
        l0 = dp.create_lease()
        l1 = dp.create_lease()
        c0 = PagedKVCache.create(dp, l0, 0)
        c1 = PagedKVCache.create(dp, l1, 1)
        assert walk_paged_leases([c0, c1]) == [l0, l1]
        assert iter_paged_caches([c0, c1]) == [c0, c1]
        # attach_or_eval_deps safely handles a paged cache with eval_now=True.
        attach_or_eval_deps(c0, [mx.ones((1,), dtype=mx.float16)], eval_now=True)
        assert len(c0._extra_deps) == 1
        release_prompt_cache([c0, c1])
        dp.drain()
    finally:
        dp.close()

    # 2. PagedBatchWindowKVCache.extract / _row_view preserve and submit batch deps.
    wp = _make_pool_for("window", num_layers=1)
    try:
        pw0 = PagedWindowKVCache.create(
            wp, wp.create_lease(window_size=32), 0, max_size=32
        )
        pbw = PagedBatchWindowKVCache(wp, 0, [pw0], max_size=32)
        dep_w = mx.ones((1,), dtype=mx.float16)
        pbw.note_extra_deps([dep_w])
        seen_w: list[Any] = []
        orig_async_w = mx.async_eval

        def _spy_async_w(*args, **kw):
            seen_w.extend(args)
            return orig_async_w(*args, **kw)

        monkeypatch.setattr(mx, "async_eval", _spy_async_w)
        try:
            ex = pbw.extract(0)
            assert any(a is dep_w for a in seen_w)
            seen_w.clear()
            rv = pbw._row_view(0)
            assert any(a is dep_w for a in seen_w)
        finally:
            monkeypatch.setattr(mx, "async_eval", orig_async_w)
        assert isinstance(ex, RotatingKVCache) and isinstance(rv, RotatingKVCache)
        release_prompt_cache([pbw])
        wp.drain()
    finally:
        wp.close()

    # 3. PagedBatchNemochonkAttnCache.extend & PagedBatchQSAKVCache.extend
    # keep other._extra_deps on self._extra_deps when other has an unadmitted row.
    npool = _make_pool_for("nemochonk", num_layers=1)
    try:
        n_adm = PagedNemochonkAttnCache.create(npool, npool.create_lease(), 0)
        _append_single("nemochonk", n_adm, 8, seed=701)
        mx.eval(*n_adm.pool_eval_arrays())
        n_unadm = PagedNemochonkAttnCache.create(npool, npool.create_lease(), 0)
        bn_a = PagedBatchNemochonkAttnCache(npool, 0, [n_adm])
        bn_b = PagedBatchNemochonkAttnCache(npool, 0, [n_unadm])
        dep_n = mx.ones((1,), dtype=mx.float16)
        bn_b.note_extra_deps([dep_n])
        bn_a.extend(bn_b)
        assert any(a is dep_n for a in bn_a._extra_deps)
        release_prompt_cache([bn_a])
        npool.drain()
    finally:
        npool.close()

    # 4. QSA: extend dep order, wrap_batch_prompt_cache outer flags, and
    # _prepare_row_for_append stream-4 backfill CoW + mixed pending has_pos.
    if kq_has_paged_qsa_ops():
        qpool = _make_pool_for("qsa", num_layers=2)
        try:
            # wrap_batch_prompt_cache preserves outer BatchQSAKVCache flags.
            from gmlx.models.qwen4_exp.model import BatchQSAKVCache

            bq_dense = BatchQSAKVCache([QSAKVCache(4), QSAKVCache(4)])
            bq_dense.kv_policy_exempt = True
            wrapped_q = qpool.wrap_batch_prompt_cache([bq_dense], [0, 0])
            assert isinstance(wrapped_q[0], PagedBatchQSAKVCache)
            assert getattr(wrapped_q[0], "kv_policy_exempt", False) is True
            assert all(
                getattr(r, "kv_policy_exempt", False) is True for r in wrapped_q[0].rows
            )
            release_prompt_cache(wrapped_q)

            # extend dep order with unadmitted row.
            q_adm = PagedQSAKVCache.create(qpool, qpool.create_lease(), 0, ratio=4)
            _append_single("qsa", q_adm, 8, seed=702)
            mx.eval(*q_adm.pool_eval_arrays())
            q_unadm = PagedQSAKVCache.create(qpool, qpool.create_lease(), 0, ratio=4)
            bq_a = PagedBatchQSAKVCache(qpool, 0, [q_adm])
            bq_b = PagedBatchQSAKVCache(qpool, 0, [q_unadm])
            dep_q = mx.ones((1,), dtype=mx.float16)
            bq_b.note_extra_deps([dep_q])
            bq_a.extend(bq_b)
            assert any(a is dep_q for a in bq_a._extra_deps)

            # Stream-4 backfill CoW triggered inside _prepare_row_for_append.
            sp_q = qpool.capture_span(q_adm.lease, 8, retire=False)
            assert sp_q is not None
            assert qpool.would_overwrite_shared(q_adm.lease, 0, 8) is True
            pages_before = list(q_adm.lease.pages)
            k_q = mx.ones((1, 2, 4, 32), dtype=mx.float16)
            v_q = mx.ones((1, 2, 4, 32), dtype=mx.float16)
            ik_q = mx.ones((1, 4, 16), dtype=mx.float16)
            q_adm._prepare_row_for_append(
                k_q, v_q, ik_q, mx.default_stream(mx.default_device()), need_pos=True
            )
            assert list(q_adm.lease.pages) != pages_before

            # Mixed pending has_pos across siblings preserves _has_pos on append_qsa.
            ls_m = qpool.create_lease()
            qm0 = PagedQSAKVCache.create(qpool, ls_m, 0, ratio=4)
            qm1 = PagedQSAKVCache.create(qpool, ls_m, 1, ratio=4)
            qm0.set_pending_span(sp_q, 8, has_pos=False)
            qm1.set_pending_span(sp_q, 8, has_pos=True)
            qm0.append_qsa(k_q, v_q, ik_q, pos=None)
            assert qm0._has_pos is True

            sp_q.release()
            release_prompt_cache([bq_a, qm0, qm1])
            qpool.drain()
            assert qpool.live_page_count() == 0
        finally:
            qpool.close()

    # 5. RingSlidingKVCache wrapped copied_bytes caps at prefill_length + window_size.
    rs = RingSlidingKVCache(window_size=4)
    k6 = mx.ones((1, 2, 6, 32), dtype=mx.float16)
    v6 = mx.ones((1, 2, 6, 32), dtype=mx.float16)
    rs.update_and_fetch(k6, v6)
    for _ in range(8):
        rs.update_and_fetch(
            mx.ones((1, 2, 1, 32), dtype=mx.float16),
            mx.ones((1, 2, 1, 32), dtype=mx.float16),
        )
    assert rs.offset == 14
    assert copied_bytes_for_cache(rs) == (6 + 4) * 2 * 32 * 2 * 2

    # 6. Tuple-composite exact-tier span capture/materialize/restore & _iter_cache_leaves.
    dp2 = _make_pool_for("kv", num_layers=1)
    try:
        ls_t = dp2.create_lease()
        pt = PagedKVCache.create(dp2, ls_t, 0)
        _append_single("kv", pt, 8, seed=703)
        mx.eval(*pt.pool_eval_arrays())
        sp_t = dp2.capture_span(ls_t, 8, retire=False)
        assert sp_t is not None
        tup_cap = capture_exact_span_item(
            (pt, ArraysCache(size=1)),
            {id(dp2): sp_t},
            clone_fn=lambda x: x,
            retire=False,
        )
        assert isinstance(tup_cap, tuple) and isinstance(tup_cap[0], LayerPageSpan)
        leaves = list(_iter_cache_leaves([tup_cap]))
        assert tup_cap[0] in leaves
        mat_t, mat_ev = materialize_span_to_dense(tup_cap, eval_copy=True)
        if mat_ev:
            mx.eval(*mat_ev)
        assert isinstance(mat_t, tuple) and type(mat_t[0]) is KVCache
        rest_t = restore_exact_span_item(
            tup_cap,
            lambda p, _s, w: p.create_lease(window_size=w),
            clone_fn=lambda x: x,
        )
        assert isinstance(rest_t, tuple) and isinstance(rest_t[0], PagedKVCache)
        tup_cap[0].release()
        sp_t.release()
        release_prompt_cache([pt, rest_t])
        dp2.drain()
        assert dp2.live_page_count() == 0
    finally:
        dp2.close()


def test_admitted_split_deps_qsa_lift_and_spec_kv_quant_metadata(monkeypatch):
    """Admitted paged caches preserve _split_deps across dense demotion after
    trim-to-0; _reconcile_paged_extend_pair QSA lift and spec kv_quant lifts
    preserve pending write fences and policy flags; copy_template_flags keeps
    _layer_meta synchronized."""
    import gmlx.cache.paged_base as _pbase
    from gmlx.cache.paged_base import copy_template_flags
    from gmlx.cache.paged_kv import _reconcile_paged_extend_pair
    from gmlx.spec.kv_quant import dequantize_exact_row, dequantize_lift_cache

    evaled: list[Any] = []
    orig_mx = _pbase.mx

    class _SpyEvalMx:
        def __getattr__(self, name):
            return getattr(orig_mx, name)

        def async_eval(self, *args):
            evaled.extend(args)
            return orig_mx.async_eval(*args)

    # 1. Admitted PagedKVCache trimmed to 0 preserves _split_deps on _detached_dense_copy.
    dp = _make_pool_for("kv", num_layers=1)
    try:
        c = PagedKVCache.create(dp, dp.create_lease(), 0)
        _append_single("kv", c, 8, seed=801)
        mx.eval(*c.pool_eval_arrays())
        c.trim(8)
        assert c.offset == 0 and c.lease.admitted is True
        dep_sp = mx.ones((1,), dtype=mx.float16)
        c.note_extra_deps([dep_sp])
        assert any(a is dep_sp for a in c._split_deps)
        assert c._extra_deps == []

        monkeypatch.setattr(_pbase, "mx", _SpyEvalMx())
        dense_c = c._detached_dense_copy()
        monkeypatch.setattr(_pbase, "mx", orig_mx)
        assert type(dense_c) is KVCache
        assert any(a is dep_sp for a in evaled)

        # copy_template_flags updates _layer_meta as well as instance attrs.
        tmpl = KVCache()
        tmpl.kv_policy_exempt = True
        copy_template_flags(c, tmpl)
        assert c.layer_meta.kv_policy_exempt is True

        release_prompt_cache([c])
        dp.drain()
    finally:
        dp.close()

    # 2. _reconcile_paged_extend_pair QSA lift preserves batch deps and flags
    # (including cold padded _merge_qsa_rows_to_batch_kv).
    if kq_has_paged_qsa_ops():
        qp = _make_pool_for("qsa", num_layers=1)
        try:
            qr = PagedQSAKVCache.create(qp, qp.create_lease(), 0, ratio=4)
            qr.kv_policy_exempt = True
            qb = PagedBatchQSAKVCache(qp, 0, [qr], prefill_left_pad=[4])
            qb.dense_lift = True
            dep_q = mx.ones((1,), dtype=mx.float16)
            qb.note_extra_deps([dep_q])
            evaled.clear()
            monkeypatch.setattr(_pbase, "mx", _SpyEvalMx())
            out_a, out_b, demoted = _reconcile_paged_extend_pair(qb, BatchKVCache([0]))
            monkeypatch.setattr(_pbase, "mx", orig_mx)
            assert type(out_a) is BatchKVCache
            assert getattr(out_a, "kv_policy_exempt", False) is True
            assert getattr(out_a, "kv_quant_unsupported", False) is True
            assert any(a is dep_q for a in evaled)
            assert qb in demoted
            release_prompt_cache(demoted)
            qp.drain()
        finally:
            qp.close()

    # 3. Spec kv_quant lift/recovery and QuantizedKVCache.prefix_cache_merge
    # preserve pending deps and policy flags on paged quantized caches.
    q8p = _make_pool_for("quant", num_layers=1)
    try:
        pq = PagedQuantizedKVCache.create(
            q8p, q8p.create_lease(), 0, group_size=64, bits=8
        )
        pq.kv_policy_exempt = True
        dep_q8 = mx.ones((1,), dtype=mx.float16)
        pq.note_extra_deps([dep_q8])
        evaled.clear()
        monkeypatch.setattr(_pbase, "mx", _SpyEvalMx())
        lifted = dequantize_lift_cache(pq)
        assert getattr(lifted, "kv_policy_exempt", False) is True
        assert any(a is dep_q8 for a in evaled)

        evaled.clear()
        rec = dequantize_exact_row([pq])[0]
        assert type(rec) is KVCache
        assert getattr(rec, "kv_policy_exempt", False) is True
        assert any(a is dep_q8 for a in evaled)

        evaled.clear()
        orig_async_q = mx.async_eval

        def _spy_async_q(*args, **kw):
            evaled.extend(args)
            return orig_async_q(*args, **kw)

        monkeypatch.setattr(mx, "async_eval", _spy_async_q)
        try:
            pm = QuantizedKVCache(group_size=64, bits=8).prefix_cache_merge([pq], [0])
        finally:
            monkeypatch.setattr(mx, "async_eval", orig_async_q)
            monkeypatch.setattr(_pbase, "mx", orig_mx)
        assert isinstance(pm, BatchQuantizedKVCache)
        assert getattr(pm, "kv_policy_exempt", False) is True
        assert any(a is dep_q8 for a in evaled)

        release_prompt_cache([pq])
        q8p.drain()
        assert q8p.live_page_count() == 0
    finally:
        q8p.close()


def test_command_buffer_oom_propagates_without_conversion_or_eviction(monkeypatch):
    """GPU command-buffer OOMs (kIOGPUCommandBufferCallbackErrorOutOfMemory)
    must remain raw RuntimeError rather than converting to
    PagePoolOutOfMemoryError or triggering cache eviction."""
    from gmlx.cache.page_pool import _is_allocator_oom

    cb_oom = RuntimeError(
        "Command buffer execution failed "
        "(kIOGPUCommandBufferCallbackErrorOutOfMemory)"
    )
    assert _is_allocator_oom(cb_oom) is False
    assert _is_allocator_oom(RuntimeError("kIOGPUCommandBufferCallbackErrorOutOfMemory")) is False
    assert _is_allocator_oom(RuntimeError("Command buffer execution failed: Insufficient Memory")) is False
    assert _is_allocator_oom(RuntimeError("[metal::malloc] Attempting to allocate 4096 bytes")) is True

    dp = _make_pool_for("kv", num_layers=2)
    try:
        s = dp._kq.KVStream(2, 64, 1, mx.float16)
        dp.bind_layer(0, [s, s])
        evict_calls = {"n": 0}
        dp.register_evict_callback(
            lambda _b: evict_calls.__setitem__("n", evict_calls["n"] + 1) or 0
        )

        ls0 = dp.create_lease()
        dp.admit_lease(ls0, dp.page_size)

        def _cb_oom_alloc(_ext, _li):
            raise RuntimeError(
                "Command buffer execution failed "
                "(kIOGPUCommandBufferCallbackErrorOutOfMemory)"
            )

        monkeypatch.setattr(dp, "_alloc_extent_layer_slab", _cb_oom_alloc)
        with pytest.raises(RuntimeError, match="kIOGPUCommandBufferCallbackErrorOutOfMemory"):
            dp.bind_layer(1, [s, s])
        assert dp.layer_streams(1) is None
        assert evict_calls["n"] == 0

        with pytest.raises(RuntimeError, match="kIOGPUCommandBufferCallbackErrorOutOfMemory"):
            dp._allocate_extent(2, allow_floor=True)
        assert evict_calls["n"] == 0

        ls0.release()
        dp.drain()
        assert dp.live_page_count() == 0
    finally:
        dp.close()


def test_batched_left_pad_prefill_and_filter_preserve_write_fences():
    """Per-row batched prefill preserves pending _extra_deps and _batch_deps
    across skipped left-padded cold rows and all-skipped chunks; non-empty
    filter() retains _batch_deps across all paged batch cache families;
    Qwen4Exp left-padded _attend_rows forwards deps onto skipped rows."""
    from gmlx.models.qwen4_exp.model import Attention, ModelArgs

    # 1. PagedBatchKVCache: all-skipped chunk keeps _extra_deps + _batch_deps;
    # partially skipped chunk forwards deps to skipped row before filter([0]);
    # non-empty filter retains _batch_deps.
    dp = _make_pool_for("kv", num_layers=1)
    try:
        r0 = PagedKVCache.create(dp, dp.create_lease(), 0)
        r1 = PagedKVCache.create(dp, dp.create_lease(), 0)
        pb = PagedBatchKVCache(dp, 0, [r0, r1], left_padding=[8, 4])
        dep_e = mx.ones((1,), dtype=mx.float16)
        dep_b = mx.ones((1,), dtype=mx.float16)
        pb.note_extra_deps([dep_e])
        object.__setattr__(pb, "_batch_deps", [dep_b])

        # Chunk of 4 tokens: row 0 skipped (pad 8->4), row 1 skipped (pad 4->0).
        k4 = mx.ones((2, 2, 4, 64), dtype=mx.float16)
        v4 = mx.ones((2, 2, 4, 64), dtype=mx.float16)
        pb.update_and_fetch(k4, v4)
        assert any(a is dep_e for a in pb._extra_deps)
        assert any(a is dep_b for a in pb._batch_deps)

        # Next chunk of 4 tokens: row 0 still skipped (pad 4->0), row 1 writes.
        pb.update_and_fetch(k4, v4)
        assert pb._extra_deps == []
        assert pb._batch_deps == []
        assert any(a is dep_e for a in r0._extra_deps)
        assert any(a is dep_b for a in r0._extra_deps)

        # Non-empty filter retains _batch_deps; empty filter clears it.
        dep_f = mx.ones((1,), dtype=mx.float16)
        object.__setattr__(pb, "_batch_deps", [dep_f])
        pb.filter([0])
        assert any(a is dep_f for a in pb._batch_deps)
        assert any(a is dep_f for a in pb.pool_eval_arrays())
        # Surviving skipped row 0 still holds dep_e and dep_b in pool_eval_arrays().
        assert any(a is dep_e for a in pb.pool_eval_arrays())
        assert any(a is dep_b for a in pb.pool_eval_arrays())

        # Fast path A consumes _batch_deps cleanly when unpadded B == 1 writes.
        pb.update_and_fetch(
            mx.ones((1, 2, 2, 64), dtype=mx.float16),
            mx.ones((1, 2, 2, 64), dtype=mx.float16),
        )
        assert pb._batch_deps == []

        object.__setattr__(pb, "_batch_deps", [dep_f])
        pb.filter([])
        assert pb._batch_deps == []
        release_prompt_cache([pb])
        dp.drain()
    finally:
        dp.close()

    # 2. PagedBatchWindowKVCache: partially skipped chunk + non-empty filter.
    wp = _make_pool_for("window", num_layers=1)
    try:
        w0 = PagedWindowKVCache.create(
            wp, wp.create_lease(window_size=32), 0, max_size=32
        )
        w1 = PagedWindowKVCache.create(
            wp, wp.create_lease(window_size=32), 0, max_size=32
        )
        pbw = PagedBatchWindowKVCache(
            wp, 0, [w0, w1], max_size=32, left_padding=[8, 0]
        )
        dep_we = mx.ones((1,), dtype=mx.float16)
        dep_wb = mx.ones((1,), dtype=mx.float16)
        pbw.note_extra_deps([dep_we])
        object.__setattr__(pbw, "_batch_deps", [dep_wb])
        pbw.update_and_fetch(
            mx.ones((2, 2, 4, 64), dtype=mx.float16),
            mx.ones((2, 2, 4, 64), dtype=mx.float16),
        )
        assert any(a is dep_we for a in w0._extra_deps)
        assert any(a is dep_wb for a in w0._extra_deps)
        dep_wf = mx.ones((1,), dtype=mx.float16)
        object.__setattr__(pbw, "_batch_deps", [dep_wf])
        pbw.filter([0])
        assert any(a is dep_wf for a in pbw._batch_deps)
        pbw.filter([])
        assert pbw._batch_deps == []
        release_prompt_cache([pbw])
        wp.drain()
    finally:
        wp.close()

    # 3. PagedBatchQuantizedKVCache: partially skipped chunk + non-empty filter.
    qp = _make_pool_for("quant", num_layers=1)
    try:
        q0 = PagedQuantizedKVCache.create(
            qp, qp.create_lease(), 0, group_size=64, bits=8
        )
        q1 = PagedQuantizedKVCache.create(
            qp, qp.create_lease(), 0, group_size=64, bits=8
        )
        pbq = PagedBatchQuantizedKVCache(
            qp, 0, [q0, q1], left_padding=[8, 0], group_size=64, bits=8
        )
        dep_qe = mx.ones((1,), dtype=mx.float16)
        dep_qb = mx.ones((1,), dtype=mx.float16)
        pbq.note_extra_deps([dep_qe])
        object.__setattr__(pbq, "_batch_deps", [dep_qb])
        pbq.update_and_fetch(
            mx.ones((2, 2, 4, 64), dtype=mx.float16),
            mx.ones((2, 2, 4, 64), dtype=mx.float16),
        )
        assert any(a is dep_qe for a in q0._extra_deps)
        assert any(a is dep_qb for a in q0._extra_deps)
        dep_qf = mx.ones((1,), dtype=mx.float16)
        object.__setattr__(pbq, "_batch_deps", [dep_qf])
        pbq.filter([0])
        assert any(a is dep_qf for a in pbq._batch_deps)
        pbq.filter([])
        assert pbq._batch_deps == []
        release_prompt_cache([pbq])
        qp.drain()
    finally:
        qp.close()

    # 4. PagedBatchQSAKVCache: non-empty filter + Attention._attend_rows left-pad
    # forwards deps onto skipped row 0.
    if kq_has_paged_qsa_ops():
        qsa_pool = _make_pool_for("qsa", num_layers=1)
        try:
            qs0 = PagedQSAKVCache.create(qsa_pool, qsa_pool.create_lease(), 0, ratio=4)
            qs1 = PagedQSAKVCache.create(qsa_pool, qsa_pool.create_lease(), 0, ratio=4)
            bqs = PagedBatchQSAKVCache(
                qsa_pool, 0, [qs0, qs1], prefill_left_pad=[8, 0]
            )
            dep_s1 = mx.ones((1,), dtype=mx.float16)
            dep_s2 = mx.ones((1,), dtype=mx.float16)
            bqs.note_extra_deps([dep_s1])
            bqs._batch_deps = [dep_s2]

            args = ModelArgs(
                hidden_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
                indexer_budget=256,
                compress_ratios=[4],
                layer_types=["full_attention"],
            )
            attn = Attention(args, 0)
            attn.set_dtype(mx.float16)
            x_in = mx.ones((2, 4, 64), dtype=mx.float16)
            out = attn(x_in, mask=None, cache=bqs)
            assert out.shape == (2, 4, 64)
            assert bqs._extra_deps == []
            assert bqs._batch_deps == []
            assert any(a is dep_s1 for a in qs0._extra_deps)
            assert any(a is dep_s2 for a in qs0._extra_deps)

            dep_sf = mx.ones((1,), dtype=mx.float16)
            bqs._batch_deps = [dep_sf]
            bqs.filter([0])
            assert any(a is dep_sf for a in bqs._batch_deps)
            assert any(a is dep_sf for a in bqs.pool_eval_arrays())
            bqs.filter([])
            assert bqs._batch_deps == []
            release_prompt_cache([bqs])
            qsa_pool.drain()
        finally:
            qsa_pool.close()

    # 5. PagedBatchNemochonkAttnCache: non-empty filter retains _batch_deps.
    npool = _make_pool_for("nemochonk", num_layers=1)
    try:
        n0 = PagedNemochonkAttnCache.create(npool, npool.create_lease(), 0)
        n1 = PagedNemochonkAttnCache.create(npool, npool.create_lease(), 0)
        bn = PagedBatchNemochonkAttnCache(npool, 0, [n0, n1])
        dep_nf = mx.ones((1,), dtype=mx.float16)
        bn._batch_deps = [dep_nf]
        bn.filter([0])
        assert any(a is dep_nf for a in bn._batch_deps)
        assert any(a is dep_nf for a in bn.pool_eval_arrays())
        bn.filter([])
        assert bn._batch_deps == []
        release_prompt_cache([bn])
        npool.drain()
    finally:
        npool.close()


def test_copied_bytes_for_cache_skips_paged_quant_and_float_bits():
    """copied_bytes_for_cache stays zero-alloc on paged quantized caches
    (without admitting pending spans), skips float-bit quantized caches, and
    does not fall through to dequantize_for_apc when prefix_cache_snapshot exists."""
    qp = _make_pool_for("quant", num_layers=1)
    try:
        src = PagedQuantizedKVCache.create(
            qp, qp.create_lease(), 0, group_size=64, bits=8
        )
        _append_single("quant", src, 8, seed=901)
        mx.eval(*src.pool_eval_arrays())
        sp = qp.capture_span(src.lease, 8, retire=False)
        assert sp is not None

        pending_pq = PagedQuantizedKVCache.create(
            qp, qp.create_lease(), 0, group_size=64, bits=8
        )
        pending_pq.set_pending_span(sp, 8)
        assert pending_pq.lease.admitted is False
        assert copied_bytes_for_cache(pending_pq) is None
        assert pending_pq.lease.admitted is False

        sp.release()
        release_prompt_cache([src, pending_pq])
        qp.drain()
    finally:
        qp.close()

    # Float-bit quantized cache (such as TurboQuant) must return None instead
    # of over-estimating via integer bit-packing formula.
    float_bit_cache = types.SimpleNamespace(
        bits=3.5,
        group_size=32,
        offset=16,
        keys=(
            mx.zeros((1, 2, 16, 4), dtype=mx.uint32),
            mx.zeros((1, 2, 16, 2), dtype=mx.float16),
            mx.zeros((1, 2, 16, 2), dtype=mx.float16),
        ),
        values=(
            mx.zeros((1, 2, 16, 4), dtype=mx.uint32),
            mx.zeros((1, 2, 16, 2), dtype=mx.float16),
            mx.zeros((1, 2, 16, 2), dtype=mx.float16),
        ),
    )
    assert copied_bytes_for_cache(float_bit_cache) is None

    # Quantized cache exposing prefix_cache_snapshot must not fall through to
    # dequantize_for_apc branch inside copied_bytes_for_cache.
    snap_only_q = types.SimpleNamespace(
        bits=3.5,
        group_size=32,
        offset=16,
        keys=float_bit_cache.keys,
        values=float_bit_cache.values,
        prefix_cache_snapshot=lambda: {},
        dequantize_for_apc=lambda: (_ for _ in ()).throw(AssertionError("called")),
    )
    assert copied_bytes_for_cache(snap_only_q) is None


def test_kvarn_batch_run_views_survive_merge_extend_filter_and_row_cache(monkeypatch):
    """PagedKVarNKVCache.prefix_cache_merge rejects mismatched prefix_lens;
    PagedBatchKVarNKVCache.merge gates on supports_paged_view; and lazy
    _run_views slab writes are preserved across filter, extend, row_cache,
    extract, to_dense_batch, and merge."""
    _skip_if_unavailable("kvarn")
    import gmlx.cache.paged_base as _pbase

    kp = _make_pool_for("kvarn", num_layers=1)
    try:
        # 1. prefix_cache_merge rejects len(prefix_lens) != 1.
        pk_pm = PagedKVarNKVCache.create(
            kp, kp.create_lease(), 0, k_bits=6, v_bits=6, tail_tokens=128
        )
        assert pk_pm.prefix_cache_merge([pk_pm], []) is None
        assert pk_pm.prefix_cache_merge([pk_pm], [0, 0]) is None
        release_prompt_cache([pk_pm])

        # 2. supports_paged_view=False falls back to dense BatchKVarNKVCache.
        kp_nopv = _make_pool_for("kvarn", num_layers=1)
        kp_nopv.supports_paged_view = False
        try:
            pk_np = PagedKVarNKVCache.create(
                kp_nopv, kp_nopv.create_lease(), 0, k_bits=6, v_bits=6, tail_tokens=128
            )
            merged_np = PagedBatchKVarNKVCache.merge([pk_np])
            assert type(merged_np) is BatchKVarNKVCache
            release_prompt_cache([pk_np])
            kp_nopv.drain()
        finally:
            kp_nopv.close()

        # 3. Single-row PagedKVarNKVCache._run_views transferred on merge().
        rv_s = mx.ones((1,), dtype=mx.float16)
        pk0 = PagedKVarNKVCache.create(
            kp, kp.create_lease(), 0, k_bits=6, v_bits=6, tail_tokens=128
        )
        object.__setattr__(pk0, "_run_views", (rv_s,))
        pb_m = PagedBatchKVarNKVCache.merge([pk0])
        assert isinstance(pb_m, PagedBatchKVarNKVCache)
        assert any(a is rv_s for a in pb_m._batch_deps)
        assert object.__getattribute__(pk0, "_run_views") is None

        # 4. PagedBatchKVarNKVCache._run_views preserved across filter([0]),
        # extend(), row_cache(0), extract(0), and to_dense_batch().
        rv_b1 = mx.ones((1,), dtype=mx.float16)
        pb_m._run_views = (rv_b1,)
        pb_m.filter([0])
        assert pb_m._run_views is None
        assert any(a is rv_b1 for a in pb_m._batch_deps)

        rv_b2 = mx.ones((1,), dtype=mx.float16)
        pb_other = PagedBatchKVarNKVCache.merge(
            [
                PagedKVarNKVCache.create(
                    kp, kp.create_lease(), 0, k_bits=6, v_bits=6, tail_tokens=128
                )
            ]
        )
        pb_other._run_views = (rv_b2,)
        pb_m.extend(pb_other)
        assert pb_other._run_views is None
        assert any(a is rv_b2 for a in pb_m._batch_deps)

        rv_b3 = mx.ones((1,), dtype=mx.float16)
        pb_m._run_views = (rv_b3,)
        rc0 = pb_m.row_cache(0)
        assert any(a is rv_b3 for a in rc0.pool_eval_arrays())

        evaled: list[Any] = []
        orig_mx = _pbase.mx

        class _SpyEvalMx:
            def __getattr__(self, name):
                return getattr(orig_mx, name)

            def async_eval(self, *args):
                evaled.extend(args)
                return orig_mx.async_eval(*args)

        monkeypatch.setattr(_pbase, "mx", _SpyEvalMx())
        ex0 = pb_m.extract(0)
        assert type(ex0) is KVarNKVCache
        assert any(a is rv_b3 for a in evaled)
        evaled.clear()
        db = pb_m.to_dense_batch()
        assert type(db) is BatchKVarNKVCache
        assert any(a is rv_b3 for a in evaled)
        monkeypatch.setattr(_pbase, "mx", orig_mx)

        release_prompt_cache([pb_m])
        kp.drain()
        assert kp.live_page_count() == 0
    finally:
        kp.close()


def test_dense_batch_merge_and_spec_lift_preserve_all_policy_flags_and_requant_fences(
    monkeypatch,
):
    """BatchKVCache.merge, BatchRotatingKVCache.merge, and
    lift_host_cache_stack preserve all TEMPLATE_POLICY_FLAGS; and
    PagedQuantizedKVCache.to_quantized re-quantization attaches pending write
    fences and submits mx.async_eval."""
    import gmlx.cache.paged_base as _pbase
    import gmlx.cache.paged_quant as _pquant
    from gmlx.cache.paged_base import TEMPLATE_POLICY_FLAGS
    from gmlx.spec.kv_quant import lift_host_cache_stack

    # 1. BatchKVCache.merge and BatchRotatingKVCache.merge preserve plain-KV
    # policy flags and keep aux-only flags off plain KV batches.
    from gmlx.cache.kv_cache import (
        _AUX_ONLY_POLICY_FLAGS,
        _PLAIN_KV_POLICY_FLAGS,
    )

    k0, k1 = KVCache(), KVCache()
    for flag in _PLAIN_KV_POLICY_FLAGS:
        setattr(k0, flag, True)
    bk = BatchKVCache.merge([k0, k1])
    for flag in _PLAIN_KV_POLICY_FLAGS:
        assert getattr(bk, flag, False) is True, f"BatchKVCache.merge dropped {flag}"
    for flag in _AUX_ONLY_POLICY_FLAGS:
        assert getattr(bk, flag, False) is False

    r0, r1 = RotatingKVCache(max_size=16), RotatingKVCache(max_size=16)
    for flag in _PLAIN_KV_POLICY_FLAGS:
        setattr(r0, flag, True)
    br = BatchRotatingKVCache.merge([r0, r1])
    for flag in _PLAIN_KV_POLICY_FLAGS:
        assert (
            getattr(br, flag, False) is True
        ), f"BatchRotatingKVCache.merge dropped {flag}"
    for flag in _AUX_ONLY_POLICY_FLAGS:
        assert getattr(br, flag, False) is False

    # 2. lift_host_cache_stack preserves plain-KV policy flags including _kvarn_refused.
    qc = QuantizedKVCache(group_size=64, bits=8)
    for flag in _PLAIN_KV_POLICY_FLAGS:
        setattr(qc, flag, True)
    lifted_stack = lift_host_cache_stack([qc])
    for flag in _PLAIN_KV_POLICY_FLAGS:
        assert (
            getattr(lifted_stack[0], flag, False) is True
        ), f"lift_host_cache_stack dropped {flag}"
    for flag in _AUX_ONLY_POLICY_FLAGS:
        assert getattr(lifted_stack[0], flag, False) is False
    del TEMPLATE_POLICY_FLAGS

    # 3. PagedQuantizedKVCache.to_quantized attaches pending deps and calls async_eval.
    qp = _make_pool_for("quant", num_layers=1)
    try:
        pq = PagedQuantizedKVCache.create(
            qp, qp.create_lease(), 0, group_size=64, bits=8
        )
        _append_single("quant", pq, 8, seed=905)
        mx.eval(*pq.pool_eval_arrays())
        dep_rq = mx.ones((1,), dtype=mx.float16)
        pq.note_extra_deps([dep_rq])

        eval_calls: list[Any] = []
        orig_pq_mx = _pquant.mx

        class _SpyPQMx:
            def __getattr__(self, name):
                return getattr(orig_pq_mx, name)

            def async_eval(self, *args):
                eval_calls.extend(args)
                return orig_pq_mx.async_eval(*args)

        monkeypatch.setattr(_pquant, "mx", _SpyPQMx())
        q4 = pq.to_quantized(group_size=64, bits=4)
        monkeypatch.setattr(_pquant, "mx", orig_pq_mx)
        assert type(q4) is QuantizedKVCache
        assert q4.bits == 4 and q4.offset == 8
        assert q4.keys is not None and len(eval_calls) >= 6

        # Empty PagedQuantizedKVCache.to_quantized also flushes pending deps.
        pq_e = PagedQuantizedKVCache.create(
            qp, qp.create_lease(), 0, group_size=64, bits=8
        )
        dep_e = mx.ones((1,), dtype=mx.float16)
        pq_e.note_extra_deps([dep_e])
        base_evals: list[Any] = []
        orig_pb_mx = _pbase.mx

        class _SpyPBMx:
            def __getattr__(self, name):
                return getattr(orig_pb_mx, name)

            def async_eval(self, *args):
                base_evals.extend(args)
                return orig_pb_mx.async_eval(*args)

        monkeypatch.setattr(_pbase, "mx", _SpyPBMx())
        q4_e = pq_e.to_quantized(group_size=64, bits=4)
        monkeypatch.setattr(_pbase, "mx", orig_pb_mx)
        assert type(q4_e) is QuantizedKVCache and q4_e.offset == 0
        assert any(a is dep_e for a in base_evals)

        release_prompt_cache([pq, pq_e])
        qp.drain()
        assert qp.live_page_count() == 0
    finally:
        qp.close()


def test_dense_copy_attaches_fences_before_async_eval_and_qsa_block_preprepare(
    monkeypatch,
):
    """extract(), to_dense_batch(), and PagedWindowKVCache._detached_dense_copy()
    attach pending write fences BEFORE submitting mx.async_eval;
    append_batch_qsa(check_blocks=True) pre-prepares stream-3 CoW before
    advancing row offsets; and PagedBatchQSAKVCache.merge respects wrapper
    dense_lift while capture_exact_span_item preserves _pending_qsa_has_pos."""
    import gmlx.cache.paged_kv as _pkv
    import gmlx.cache.paged_latent as _plat
    import gmlx.cache.paged_qsa as _pqsa
    import gmlx.cache.paged_quant as _pquant
    from gmlx.models.nemochonk.cache import BatchNemochonkAttnCache
    from gmlx.models.qwen4_exp.model import BatchQSAKVCache

    # 1. PagedBatchKVCache.extract / to_dense_batch and
    # PagedWindowKVCache._detached_dense_copy submit async_eval only ONCE,
    # AFTER attaching unadmitted _extra_deps onto dense keys.
    dp = _make_pool_for("kv", num_layers=1)
    try:
        src = PagedKVCache.create(dp, dp.create_lease(), 0)
        _append_single("kv", src, 8, seed=910)
        mx.eval(*src.pool_eval_arrays())
        sp = dp.capture_span(src.lease, 8, retire=False)
        assert sp is not None
        p_row = PagedKVCache.create(dp, dp.create_lease(), 0)
        p_row.set_pending_span(sp, 8)
        pb = PagedBatchKVCache(dp, 0, [p_row])
        dep = mx.ones((1,), dtype=mx.float16)
        pb.note_extra_deps([dep])

        calls: list[int] = []
        orig_kv_mx = _pkv.mx

        class _CountEvalMx:
            def __getattr__(self, name):
                return getattr(orig_kv_mx, name)

            def async_eval(self, *args):
                calls.append(len(args))
                return orig_kv_mx.async_eval(*args)

        monkeypatch.setattr(_pkv, "mx", _CountEvalMx())
        ex = pb.extract(0)
        assert type(ex) is KVCache and ex.offset == 8
        assert len(calls) == 1
        calls.clear()
        db = pb.to_dense_batch()
        assert type(db) is BatchKVCache and db._idx == 8
        assert len(calls) == 1
        monkeypatch.setattr(_pkv, "mx", orig_kv_mx)

        sp.release()
        release_prompt_cache([src, pb])
        dp.drain()
    finally:
        dp.close()

    wp = _make_pool_for("window", num_layers=1)
    try:
        wsrc = PagedWindowKVCache.create(
            wp, wp.create_lease(window_size=32), 0, max_size=32
        )
        _append_single("window", wsrc, 8, seed=911)
        mx.eval(*wsrc.pool_eval_arrays())
        wsp = wp.capture_span(wsrc.lease, 8, retire=False)
        assert wsp is not None
        pw = PagedWindowKVCache.create(
            wp, wp.create_lease(window_size=32), 0, max_size=32
        )
        pw.set_pending_span(wsp, 8)
        pw.note_extra_deps([mx.ones((1,), dtype=mx.float16)])

        wcalls: list[int] = []
        orig_kv_mx = _pkv.mx

        class _CountWinMx:
            def __getattr__(self, name):
                return getattr(orig_kv_mx, name)

            def async_eval(self, *args):
                wcalls.append(len(args))
                return orig_kv_mx.async_eval(*args)

        monkeypatch.setattr(_pkv, "mx", _CountWinMx())
        wd = pw._detached_dense_copy()
        assert isinstance(wd, RotatingKVCache) and wd.offset == 8
        assert len(wcalls) == 1
        monkeypatch.setattr(_pkv, "mx", orig_kv_mx)

        wsp.release()
        release_prompt_cache([wsrc, pw])
        wp.drain()
    finally:
        wp.close()

    # 2. PagedBatchQuantizedKVCache.extract / to_dense_batch submit async_eval once.
    q8p = _make_pool_for("quant", num_layers=1)
    try:
        qsrc = PagedQuantizedKVCache.create(
            q8p, q8p.create_lease(), 0, group_size=64, bits=8
        )
        _append_single("quant", qsrc, 8, seed=912)
        mx.eval(*qsrc.pool_eval_arrays())
        qsp = q8p.capture_span(qsrc.lease, 8, retire=False)
        assert qsp is not None
        pq = PagedQuantizedKVCache.create(
            q8p, q8p.create_lease(), 0, group_size=64, bits=8
        )
        pq.set_pending_span(qsp, 8)
        pbq = PagedBatchQuantizedKVCache(q8p, 0, [pq], group_size=64, bits=8)
        pbq.note_extra_deps([mx.ones((1,), dtype=mx.float16)])

        qcalls: list[int] = []
        orig_q_mx = _pquant.mx

        class _CountQMx:
            def __getattr__(self, name):
                return getattr(orig_q_mx, name)

            def async_eval(self, *args):
                qcalls.append(len(args))
                return orig_q_mx.async_eval(*args)

        monkeypatch.setattr(_pquant, "mx", _CountQMx())
        exq = pbq.extract(0)
        assert type(exq) is QuantizedKVCache and exq.offset == 8
        assert len(qcalls) == 1
        qcalls.clear()
        dbq = pbq.to_dense_batch()
        assert type(dbq) is BatchQuantizedKVCache and dbq._idx == 8
        assert len(qcalls) == 1
        monkeypatch.setattr(_pquant, "mx", orig_q_mx)

        qsp.release()
        release_prompt_cache([qsrc, pbq])
        q8p.drain()
    finally:
        q8p.close()

    # 3. PagedBatchNemochonkAttnCache.extract / to_dense_batch submit async_eval once.
    npool = _make_pool_for("nemochonk", num_layers=1)
    try:
        nsrc = PagedNemochonkAttnCache.create(npool, npool.create_lease(), 0)
        _append_single("nemochonk", nsrc, 8, seed=913)
        mx.eval(*nsrc.pool_eval_arrays())
        nsp = npool.capture_span(nsrc.lease, 8, retire=False)
        assert nsp is not None
        pn = PagedNemochonkAttnCache.create(npool, npool.create_lease(), 0)
        pn.set_pending_span(nsp, 8)
        pbn = PagedBatchNemochonkAttnCache(npool, 0, [pn])
        pbn.note_extra_deps([mx.ones((1,), dtype=mx.float16)])

        ncalls: list[int] = []
        orig_n_mx = _plat.mx

        class _CountNMx:
            def __getattr__(self, name):
                return getattr(orig_n_mx, name)

            def async_eval(self, *args):
                ncalls.append(len(args))
                return orig_n_mx.async_eval(*args)

        monkeypatch.setattr(_plat, "mx", _CountNMx())
        exn = pbn.extract(0)
        assert type(exn) is NemochonkAttnCache and exn.offset == 8
        assert len(ncalls) == 1
        ncalls.clear()
        dbn = pbn.to_dense_batch()
        assert type(dbn) is BatchNemochonkAttnCache and dbn.rows[0].offset == 8
        assert len(ncalls) == 1
        monkeypatch.setattr(_plat, "mx", orig_n_mx)

        nsp.release()
        release_prompt_cache([nsrc, pbn])
        npool.drain()
    finally:
        npool.close()

    # 4. QSA: append_batch_qsa(check_blocks=True) pre-prepares stream-3 CoW
    # before mutating offsets; wrapper-only dense_lift triggers lift in merge();
    # extract/to_dense_batch fence deps and submit async_eval once;
    # capture_exact_span_item falls back to lease._pending_qsa_has_pos.
    if kq_has_paged_qsa_ops():
        qpool = _make_pool_for("qsa", num_layers=1)
        try:
            q0 = PagedQSAKVCache.create(qpool, qpool.create_lease(), 0, ratio=4)
            _append_single("qsa", q0, 7, seed=914)
            mx.eval(*q0.pool_eval_arrays())
            sp_q = qpool.capture_span(q0.lease, 7, retire=False)
            assert sp_q is not None

            # Pending span extract/to_dense_batch wire dep and submit async_eval once.
            q_pend = PagedQSAKVCache.create(qpool, qpool.create_lease(), 0, ratio=4)
            q_pend.set_pending_span(sp_q, 7)
            bq_p = PagedBatchQSAKVCache(qpool, 0, [q_pend])
            dep_qp = mx.ones((1,), dtype=mx.float16)
            bq_p.note_extra_deps([dep_qp])
            qsa_calls: list[int] = []
            qsa_dep_wired: list[Any] = []
            orig_qs_mx = _pqsa.mx
            orig_depends = mx.depends

            class _CountQsaMx:
                def __getattr__(self, name):
                    return getattr(orig_qs_mx, name)

                def async_eval(self, *args):
                    qsa_calls.append(len(args))
                    return orig_qs_mx.async_eval(*args)

            def _spy_dep_q(arr, deps):
                qsa_dep_wired.extend(deps if isinstance(deps, (list, tuple)) else [deps])
                return orig_depends(arr, deps)

            monkeypatch.setattr(_pqsa, "mx", _CountQsaMx())
            monkeypatch.setattr(mx, "depends", _spy_dep_q)
            try:
                ex_qs = bq_p.extract(0)
                assert type(ex_qs) is QSAKVCache and ex_qs.offset == 7
                assert len(qsa_calls) == 1
                assert any(a is dep_qp for a in qsa_dep_wired)
                qsa_calls.clear()
                qsa_dep_wired.clear()
                db_qs = bq_p.to_dense_batch()
                assert type(db_qs) is BatchQSAKVCache and db_qs.rows[0].offset == 7
                assert len(qsa_calls) == 1
                assert any(a is dep_qp for a in qsa_dep_wired)
            finally:
                monkeypatch.setattr(_pqsa, "mx", orig_qs_mx)
                monkeypatch.setattr(mx, "depends", orig_depends)

            # Wrapper-only dense_lift on 1-element PagedBatchQSAKVCache.merge lifts to BatchKVCache.
            bq_p.dense_lift = True
            lifted_qs = PagedBatchQSAKVCache.merge([bq_p])
            assert type(lifted_qs) is BatchKVCache

            # check_blocks=True on append_batch_qsa pre-prepares stream-3 CoW on OOM
            # before advancing q0.offset.
            bq_live = PagedBatchQSAKVCache(qpool, 0, [q0])
            orig_ensure = qpool.ensure_capacity

            def _oom_on_cow(*a, **kw):
                if kw.get("force_move"):
                    raise PagePoolOutOfMemoryError("injected block cow oom")
                return orig_ensure(*a, **kw)

            monkeypatch.setattr(qpool, "ensure_capacity", _oom_on_cow)
            k1 = mx.ones((1, 2, 1, 32), dtype=mx.float16)
            v1 = mx.ones((1, 2, 1, 32), dtype=mx.float16)
            ik1 = mx.ones((1, 1, 16), dtype=mx.float16)
            with pytest.raises(PagePoolOutOfMemoryError, match="injected block cow oom"):
                bq_live.append_batch_qsa(k1, v1, ik1, check_blocks=True)
            assert q0.offset == 7
            monkeypatch.setattr(qpool, "ensure_capacity", orig_ensure)

            # capture_exact_span_item reads lease._pending_qsa_has_pos fallback.
            q_pos = PagedQSAKVCache.create(qpool, qpool.create_lease(), 0, ratio=4)
            q_pos.lease._pending_qsa_has_pos = True
            cap_q = capture_exact_span_item(
                q_pos, {id(qpool): sp_q}, clone_fn=lambda x: x, retire=False
            )
            assert isinstance(cap_q, LayerPageSpan) and cap_q.has_pos is True
            cap_q.release()

            sp_q.release()
            release_prompt_cache([bq_p, bq_live, q_pos])
            qpool.drain()
            assert qpool.live_page_count() == 0
        finally:
            qpool.close()

    # 5. is_block_tier_eligible rejects unregistered PagedKVCache subclasses
    # declaring is_paged_window = True.
    class _CustomPagedWindow(PagedKVCache):
        is_paged_window = True

    cw = types.SimpleNamespace(is_paged=True, is_paged_window=True)
    assert is_block_tier_eligible(cw) is False
    cw_sub = object.__new__(_CustomPagedWindow)
    assert is_block_tier_eligible(cw_sub) is False


def test_row_cache_dequant_apc_markers_and_kvarn_qsa_whole_guards(
    monkeypatch, tmp_path
):
    """PagedRowBatchBase.row_cache forwards pending batch fences and policy
    flags; dequantize_for_apc and _materialize_padded_kv fence & async_eval
    outputs; all 5 TEMPLATE_POLICY_FLAGS survive APC exact clones, disk
    exact shards, QSAKVCache.merge, and PagedRowBatchBase.extract;
    qsa_whole.paged_state bails on _split_deps; and kvarn_batch_row releases
    its lease when merge returns dense."""
    import gmlx._vendor.mlx_vlm.apc as _apc
    import gmlx.cache.paged_kv as _pkv
    import gmlx.cache.paged_quant as _pquant
    from gmlx.cache.paged_base import TEMPLATE_POLICY_FLAGS
    from gmlx.models.qwen4_exp import qsa_whole

    # 1. PagedRowBatchBase.row_cache is read-only for admitted rows (does not
    # forward _batch_deps, bump _slab_write_seq, clear _run_views, or stamp
    # batch policy flags onto the row) while forwarding unadmitted _extra_deps
    # once; extract() preserves batch-level policy flags.
    dp = _make_pool_for("kv", num_layers=1)
    try:
        r0 = PagedKVCache.create(dp, dp.create_lease(), 0)
        r1 = PagedKVCache.create(dp, dp.create_lease(), 0)
        pb = PagedBatchKVCache(dp, 0, [r0, r1])
        pb.kv_policy_exempt = True
        pb._kvarn_refused = True
        dep_e = mx.ones((1,), dtype=mx.float16)
        dep_b = mx.ones((1,), dtype=mx.float16)
        pb.note_extra_deps([dep_e])
        object.__setattr__(pb, "_batch_deps", [dep_b])

        rc0 = pb.row_cache(0)
        assert rc0 is r0
        assert getattr(rc0, "kv_policy_exempt", False) is False
        assert getattr(rc0, "_kvarn_refused", False) is False
        assert any(a is dep_e for a in rc0._extra_deps)
        assert not any(a is dep_b for a in rc0.pool_eval_arrays())
        n_before = len(rc0._extra_deps)
        assert pb.row_cache(0) is r0
        assert len(rc0._extra_deps) == n_before

        # Admitted single-run row: row_cache() never bumps _slab_write_seq or
        # clears _run_k/_run_v.
        r_adm = PagedKVCache.create(dp, dp.create_lease(), 0)
        _append_single("kv", r_adm, 8, seed=919)
        mx.eval(*r_adm.pool_eval_arrays())
        pb_adm = PagedBatchKVCache(dp, 0, [r_adm])
        object.__setattr__(pb_adm, "_batch_deps", [dep_b])
        seq_before = dp._slab_write_seq
        rk_before = object.__getattribute__(r_adm, "_run_k")
        assert pb_adm.row_cache(0) is r_adm
        assert dp._slab_write_seq == seq_before
        assert object.__getattribute__(r_adm, "_run_k") is rk_before

        # extract() preserves batch-level policy flags across all row-batch families.
        ex0 = pb.extract(0)
        assert getattr(ex0, "kv_policy_exempt", False) is True
        assert getattr(ex0, "_kvarn_refused", False) is True

        # Filtering batch to row 0 preserves dep_e on rc0 and dep_b on pb.
        pb.filter([0])
        assert any(a is dep_e for a in rc0.pool_eval_arrays())
        assert any(a is dep_b for a in pb._batch_deps)
        release_prompt_cache([pb, pb_adm])
        dp.drain()
    finally:
        dp.close()

    # 2. PagedQuantizedKVCache.dequantize_for_apc and
    # PagedBatchQuantizedKVCache.dequantize_for_apc fence pending deps and
    # submit mx.async_eval on the dequantized outputs; _materialize_padded_kv
    # fences pending deps before mx.async_eval.
    qp = _make_pool_for("quant", num_layers=1)
    try:
        pq = PagedQuantizedKVCache.create(
            qp, qp.create_lease(), 0, group_size=64, bits=8
        )
        _append_single("quant", pq, 8, seed=920)
        mx.eval(*pq.pool_eval_arrays())
        dep_q = mx.ones((1,), dtype=mx.float16)
        pq.note_extra_deps([dep_q])

        q_evals: list[int] = []
        orig_q_mx = _pquant.mx

        class _SpyQMx:
            def __getattr__(self, name):
                return getattr(orig_q_mx, name)

            def async_eval(self, *args):
                q_evals.append(len(args))
                return orig_q_mx.async_eval(*args)

        monkeypatch.setattr(_pquant, "mx", _SpyQMx())
        dk, dv = pq.dequantize_for_apc()
        assert dk is not None and dv is not None and dk.shape[2] == 8
        assert len(q_evals) == 1

        pbq = PagedBatchQuantizedKVCache(qp, 0, [pq], group_size=64, bits=8)
        pbq.note_extra_deps([mx.ones((1,), dtype=mx.float16)])
        q_evals.clear()
        bdk, bdv = pbq.dequantize_for_apc()
        assert bdk is not None and bdv is not None and bdk.shape[2] == 8
        assert len(q_evals) == 1
        monkeypatch.setattr(_pquant, "mx", orig_q_mx)

        # PagedBatchWindowKVCache.to_dense_batch submits async_eval once.
        wp = _make_pool_for("window", num_layers=1)
        try:
            w0 = PagedWindowKVCache.create(
                wp, wp.create_lease(window_size=32), 0, max_size=32
            )
            _append_single("window", w0, 8, seed=921)
            mx.eval(*w0.pool_eval_arrays())
            pbw = PagedBatchWindowKVCache(wp, 0, [w0], max_size=32)
            pbw.kv_policy_exempt = True
            pbw.note_extra_deps([mx.ones((1,), dtype=mx.float16)])
            w_evals: list[int] = []
            orig_kv_mx = _pkv.mx

            class _SpyKVMx:
                def __getattr__(self, name):
                    return getattr(orig_kv_mx, name)

                def async_eval(self, *args):
                    w_evals.append(len(args))
                    return orig_kv_mx.async_eval(*args)

            monkeypatch.setattr(_pkv, "mx", _SpyKVMx())
            dw = pbw.to_dense_batch()
            assert isinstance(dw, BatchRotatingKVCache)
            assert len(w_evals) == 1
            monkeypatch.setattr(_pkv, "mx", orig_kv_mx)
            ew = pbw.extract(0)
            assert getattr(ew, "kv_policy_exempt", False) is True
            release_prompt_cache([pbw])
            wp.drain()
        finally:
            wp.close()

        release_prompt_cache([pbq])
        qp.drain()
    finally:
        qp.close()

    # 3. Plain-KV policy flags survive APC exact clone and DiskBlockStore exact
    # save/load while aux-only flags stay off plain KVCache; all 5 flags survive
    # on QSAKVCache, NemochonkAttnCache, and CacheList.
    from gmlx.cache.kv_cache import (
        _AUX_ONLY_POLICY_FLAGS,
        _PLAIN_KV_POLICY_FLAGS,
    )

    kv_marked = KVCache()
    kv_marked.update_and_fetch(
        mx.ones((1, 2, 8, 64), dtype=mx.float16),
        mx.ones((1, 2, 8, 64), dtype=mx.float16),
    )
    for flag in _PLAIN_KV_POLICY_FLAGS:
        setattr(kv_marked, flag, True)
    cloned = _apc._clone_prompt_cache_for_apc([kv_marked])
    assert cloned is not None
    for flag in _PLAIN_KV_POLICY_FLAGS:
        assert getattr(cloned[0], flag, False) is True
    for flag in _AUX_ONLY_POLICY_FLAGS:
        assert getattr(cloned[0], flag, False) is False

    store = _apc.DiskBlockStore(str(tmp_path / "exact_flags"), max_bytes=16 << 20)
    assert store.save_exact_cache(
        12345, tuple(range(1, 9)), 0, [kv_marked], synchronous=True
    )
    loaded = store.load_exact_cache(12345)
    assert loaded is not None and len(loaded[2]) == 1
    for flag in _PLAIN_KV_POLICY_FLAGS:
        assert getattr(loaded[2][0], flag, False) is True
    for flag in _AUX_ONLY_POLICY_FLAGS:
        assert getattr(loaded[2][0], flag, False) is False

    qsa_m = QSAKVCache(4)
    qsa_m.append_qsa(
        mx.ones((1, 2, 4, 32), dtype=mx.float16),
        mx.ones((1, 2, 4, 32), dtype=mx.float16),
        mx.ones((1, 4, 16), dtype=mx.float16),
    )
    qsa_m.dense_lift = True
    qsa_m.kv_policy_exempt = True
    qsa_merged = QSAKVCache.merge([qsa_m], [4])
    assert isinstance(qsa_merged, QSAKVCache)
    assert getattr(qsa_merged, "dense_lift", False) is True
    assert getattr(qsa_merged, "kv_policy_exempt", False) is True

    cl_batch = CacheList(BatchKVCache([0]))
    cl_batch.kv_policy_exempt = True
    cl_batch.dense_lift = True
    ext_cl = _apc.extract_prompt_cache_from_batch([cl_batch], 0, lazy=True)
    assert ext_cl is not None and isinstance(ext_cl[0], CacheList)
    assert getattr(ext_cl[0], "kv_policy_exempt", False) is True
    assert getattr(ext_cl[0], "dense_lift", False) is True

    # 4. qsa_whole.paged_state bails when admitted PagedQSAKVCache has _split_deps.
    if kq_has_paged_qsa_ops():
        qpool = _make_pool_for("qsa", num_layers=1)
        try:
            q_row = PagedQSAKVCache.create(qpool, qpool.create_lease(), 0, ratio=4)
            _append_single("qsa", q_row, 8, seed=922)
            mx.eval(*q_row.pool_eval_arrays())
            q_row.note_extra_deps([mx.ones((1,), dtype=mx.float16)])
            assert q_row._split_deps
            assert qsa_whole.paged_state(types.SimpleNamespace(), q_row, 1) is None
            release_prompt_cache([q_row])
            qpool.drain()
        finally:
            qpool.close()

    # 5. kvarn_batch_row checks supports_paged_view before creating or writing
    # any lease when falling back to dense.
    if mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu and kq_has_paged_kvarn_ops():
        from gmlx.cache.kvarn_cache import kvarn_batch_row

        kp = _make_pool_for("kvarn", num_layers=1)
        try:
            pb_k = PagedBatchKVarNKVCache.merge(
                [
                    PagedKVarNKVCache.create(
                        kp, kp.create_lease(), 0, k_bits=6, v_bits=6, tail_tokens=128
                    )
                ]
            )
            kp.supports_paged_view = False
            created_ls: list[Any] = []
            orig_create = kp.create_lease

            def _track_ls(*a, **kw):
                ls = orig_create(*a, **kw)
                created_ls.append(ls)
                return ls

            monkeypatch.setattr(kp, "create_lease", _track_ls)
            out_k = kvarn_batch_row(
                pb_k, KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
            )
            assert type(out_k) is BatchKVarNKVCache
            assert len(created_ls) == 0
            # Caller-supplied lease is also left unadmitted/untouched.
            caller_ls = orig_create()
            out_k2 = kvarn_batch_row(
                pb_k,
                KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128),
                lease=caller_ls,
            )
            assert type(out_k2) is BatchKVarNKVCache
            assert caller_ls.admitted is False and caller_ls.released is False
            caller_ls.release()
            monkeypatch.setattr(kp, "create_lease", orig_create)
            release_prompt_cache([pb_k])
            kp.drain()
            assert kp.pool_unclosed_leases == 0
        finally:
            kp.close()

    # 6. PagedHyV4FlashKVCache.merge wires parent batch deps and defers
    # mx.async_eval until AFTER attaching them when falling back to BatchKVCache.
    import gmlx.cache.paged_latent as _plat

    hp = _make_pool_for("hy_v4_flash", num_layers=1)
    try:
        hf0 = PagedHyV4FlashKVCache.create(hp, hp.create_lease(), 0)
        _append_single("hy_v4_flash", hf0, 8, seed=923)
        mx.eval(*hf0.pool_eval_arrays())
        pb_hf = PagedBatchKVCache(hp, 0, [hf0])
        dep_hf = mx.ones((1,), dtype=mx.float16)
        object.__setattr__(pb_hf, "_batch_deps", [dep_hf])

        dense_hf = BatchKVCache([0])
        k_d = mx.ones((1, 1, 8, 32), dtype=mx.float16)
        v_d = mx.zeros((1, 1, 8, 0), dtype=mx.float16)
        dense_hf.update_and_fetch(k_d, v_d)

        lat_calls: list[int] = []
        kv_calls: list[int] = []
        hf_wired: list[Any] = []
        orig_lat_mx = _plat.mx
        orig_kv_mx = _pkv.mx
        orig_dep_hf = mx.depends

        class _SpyLatMx:
            def __getattr__(self, name):
                return getattr(orig_lat_mx, name)

            def async_eval(self, *args):
                lat_calls.append(len(args))
                return orig_lat_mx.async_eval(*args)

        class _SpyKvMx2:
            def __getattr__(self, name):
                return getattr(orig_kv_mx, name)

            def async_eval(self, *args):
                kv_calls.append(len(args))
                return orig_kv_mx.async_eval(*args)

        def _spy_dep_hf(arr, deps):
            hf_wired.extend(deps if isinstance(deps, (list, tuple)) else [deps])
            return orig_dep_hf(arr, deps)

        monkeypatch.setattr(_plat, "mx", _SpyLatMx())
        monkeypatch.setattr(_pkv, "mx", _SpyKvMx2())
        monkeypatch.setattr(mx, "depends", _spy_dep_hf)
        try:
            merged_hf = PagedHyV4FlashKVCache.merge([pb_hf, dense_hf])
        finally:
            monkeypatch.setattr(_plat, "mx", orig_lat_mx)
            monkeypatch.setattr(_pkv, "mx", orig_kv_mx)
            monkeypatch.setattr(mx, "depends", orig_dep_hf)
        assert type(merged_hf) is BatchKVCache
        assert len(kv_calls) == 0
        assert len(lat_calls) == 1
        assert any(a is dep_hf for a in hf_wired)
        release_prompt_cache([pb_hf])
        hp.drain()
    finally:
        hp.close()

    # 7. QSA and Nemochonk disk exact-shard installers and BatchKVarNKVCache
    # merge/extend/extract preserve all 5 TEMPLATE_POLICY_FLAGS without leaking
    # global installer hooks out of the test.
    from gmlx.cache.apc_qsa import install_qsa_apc_support
    from gmlx.models.nemochonk.cache import install_nemochonk_apc_support

    monkeypatch.setattr(
        _apc.DiskBlockStore,
        "_snapshot_exact_cache_entry",
        _apc.DiskBlockStore._snapshot_exact_cache_entry,
    )
    monkeypatch.setattr(
        _apc.DiskBlockStore,
        "_load_exact_cache_entry",
        _apc.DiskBlockStore._load_exact_cache_entry,
    )
    monkeypatch.setattr(
        _apc, "_kq_qsa_apc", getattr(_apc, "_kq_qsa_apc", False), raising=False
    )
    monkeypatch.setattr(
        _apc,
        "_kq_nemochonk_apc",
        getattr(_apc, "_kq_nemochonk_apc", False),
        raising=False,
    )

    install_qsa_apc_support()
    install_nemochonk_apc_support()
    for tag, c_inst in (
        ("qsa", QSAKVCache(4)),
        ("nemo", NemochonkAttnCache()),
    ):
        for flag in TEMPLATE_POLICY_FLAGS:
            if not getattr(type(c_inst), flag, False):
                setattr(c_inst, flag, True)
        h_val = 22345 if tag == "qsa" else 22346
        assert store.save_exact_cache(
            h_val, tuple(range(1, 5)), 0, [c_inst], synchronous=True
        )
        got = store.load_exact_cache(h_val)
        assert got is not None and len(got[2]) == 1
        for flag in TEMPLATE_POLICY_FLAGS:
            assert getattr(got[2][0], flag, False) is True
        # Class-level preserve_auxiliary_kv_state is not shadowed on instance.
        assert "preserve_auxiliary_kv_state" not in vars(got[2][0])

    kv_a = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
    kv_b = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
    for flag in TEMPLATE_POLICY_FLAGS:
        setattr(kv_b, flag, True)
    bk_a = BatchKVarNKVCache.merge([kv_a])
    bk_b = BatchKVarNKVCache.merge([kv_b])
    for flag in TEMPLATE_POLICY_FLAGS:
        assert getattr(bk_b, flag, False) is True
    bk_a.extend(bk_b)
    for flag in TEMPLATE_POLICY_FLAGS:
        assert getattr(bk_a, flag, False) is True
    ex_k = bk_a.extract(1)
    for flag in TEMPLATE_POLICY_FLAGS:
        assert getattr(ex_k, flag, False) is True


def test_hybrid_qsa_dense_lift_default_path_never_stamps_plain_kv():
    """Lifting QSAKVCache(dense_lift=True) into BatchKVCache and extracting
    into KVCache must never stamp preserve_auxiliary_kv_state or dense_lift
    onto plain KV targets so subsequent merge and prefix_cache_merge succeed."""
    import gmlx._vendor.mlx_vlm.apc_adapters as _adapters

    q0 = QSAKVCache(4)
    q1 = QSAKVCache(4)
    q0.dense_lift = True
    q1.dense_lift = True
    q0.kv_policy_exempt = True
    k0 = mx.ones((1, 2, 6, 32), dtype=mx.float16)
    v0 = mx.ones((1, 2, 6, 32), dtype=mx.float16) * 2.0
    ik0 = mx.ones((1, 6, 16), dtype=mx.float16)
    q0.append_qsa(k0, v0, ik0)
    q1.append_qsa(k0 * 3.0, v0 * 3.0, ik0)

    bkv = QSAKVCache.merge([q0, q1])
    assert type(bkv) is BatchKVCache
    assert getattr(bkv, "kv_policy_exempt", False) is True
    assert getattr(bkv, "preserve_auxiliary_kv_state", False) is False
    assert getattr(bkv, "dense_lift", False) is False

    e0 = bkv.extract(0)
    e1 = bkv.extract(1)
    assert type(e0) is KVCache and type(e1) is KVCache
    assert getattr(e0, "kv_policy_exempt", False) is True
    assert getattr(e0, "preserve_auxiliary_kv_state", False) is False
    assert getattr(e0, "dense_lift", False) is False

    # Re-merging extracted KVCaches and prefix_cache_merge must succeed cleanly.
    remerged = KVCache.merge([e0, e1])
    assert type(remerged) is BatchKVCache
    assert remerged.keys is not None and int(remerged.keys.shape[0]) == 2
    pref_merged = e0.prefix_cache_merge([e0, e1], [4, 6])
    assert type(pref_merged) is BatchKVCache
    assert getattr(pref_merged, "preserve_auxiliary_kv_state", False) is False

    # clone_cache_entry keeps aux-only flags off plain KVCache even if source had them.
    evals: list[mx.array] = []
    cloned_e0 = _adapters.clone_cache_entry(
        bkv.extract(0), min_capacity_tokens=0, eval_targets=evals
    )
    assert type(cloned_e0) is KVCache
    assert getattr(cloned_e0, "preserve_auxiliary_kv_state", False) is False
    assert getattr(cloned_e0, "dense_lift", False) is False


def test_overlength_context_limit_routing_and_tick_guard_isolation(monkeypatch):
    """Over-length requests raise PagePoolContextLimitError (subclassing both
    PagePoolOutOfMemoryError and ValueError), route dense up front in
    PromptProcessingBatch, isolate only the over-length uid in tick_guard
    without killing sibling rows, and detach paged warm caches on replay."""
    from gmlx._vendor.mlx_vlm.generate import ar as _ar
    from gmlx.cache.kv_cache import CacheList
    from gmlx.cache.page_pool import PagePoolContextLimitError
    from gmlx.serve import tick_guard as _tg

    # 1. Hierarchy & direct PagePool raise.
    assert issubclass(PagePoolContextLimitError, PagePoolOutOfMemoryError)
    assert issubclass(PagePoolContextLimitError, ValueError)
    dp = PagePool(
        num_layers=1,
        page_size=128,
        context_length=256,
        budget_bytes=4 << 20,
        pool_kind="dense",
    )
    try:
        ls = dp.create_lease()
        with pytest.raises(PagePoolContextLimitError, match="exceeds PagePool context_length"):
            dp.admit_lease(ls, 300)
        assert _tg.is_memory_error(PagePoolContextLimitError("over")) is True
        assert _tg._is_paged_context_limit(PagePoolContextLimitError("over")) is True
        ls.release()

        # 2. _pool_allows_prompt_lens routes over-length prompts dense up front.
        assert _ar._pool_allows_prompt_lens(dp, [240], [16]) is True
        assert _ar._pool_allows_prompt_lens(dp, [256], [1]) is True
        assert _ar._pool_allows_prompt_lens(dp, [256], [4]) is False
        assert _ar._pool_allows_prompt_lens(dp, [257], [1]) is False

        # 3. _detach_paged_cache_entry handles single-row, batch, and CacheList.
        r_cl = PagedKVCache.create(dp, dp.create_lease(), 0)
        _append_single("kv", r_cl, 8, seed=940)
        mx.eval(*r_cl.pool_eval_arrays())
        cl_wrap = CacheList(r_cl)
        cl_wrap.kv_policy_exempt = True
        assert _ar._has_paged_cache_entry([cl_wrap]) is True
        det_cl = _ar._detach_paged_cache_entry(cl_wrap)
        assert isinstance(det_cl, CacheList) and type(det_cl.caches[0]) is KVCache
        assert getattr(det_cl, "kv_policy_exempt", False) is True
        assert det_cl.caches[0].offset == 8
        release_prompt_cache([cl_wrap])

        # 4. tick_guard._contain isolates ONLY the over-length uid (101) on a
        # 2-row batch [101 (len 256), 102 (len 32)], leaving 102 untouched.
        filtered: list[list[int]] = []

        class _FakeGenBatch:
            def __init__(self):
                self.uids = [101, 102]
                self._all_uids = [101, 102]
                self.prompt_cache = []

            def __len__(self):
                return len(self.uids)

            def filter(self, keep):
                self.uids = [self.uids[i] for i in keep]
                self._all_uids = list(self.uids)
                filtered.append(list(self.uids))

        def _make_fake_gen():
            gb = _FakeGenBatch()

            def _remove(uid):
                if uid not in gb.uids:
                    return False
                gb.filter([i for i, u in enumerate(gb.uids) if u != uid])
                return True

            return types.SimpleNamespace(
                kv_pool=dp,
                model=None,
                apc_manager=None,
                _generation_batch=gb,
                _prompt_batch=None,
                _unprocessed_sequences=[],
                remove=_remove,
                _kq_empty_generation_batch=lambda: gb.filter([]),
            )

        gen = _make_fake_gen()
        st = _tg._state(gen)
        st.ledger[101] = _tg._Row([1] * 256, 32, None, None, None)
        st.ledger[102] = _tg._Row([2] * 32, 32, None, None, None)

        err_ctx = PagePoolContextLimitError("requested 257 exceeds PagePool context_length=256")
        _tg._contain(gen, st, err_ctx)
        assert 101 in gen._kq_dense_only_uids
        assert 102 not in gen._kq_dense_only_uids
        assert 101 not in st.rebuilt and 102 not in st.rebuilt
        assert gen._generation_batch.uids == [102]
        assert [q[0] for q in gen._unprocessed_sequences] == [101]
        assert st.fail_streak == 0

        # Repeat PagePoolContextLimitError on already dense-only uid fails it
        # permanently instead of looping.
        failed_uids: list[int] = []
        monkeypatch.setattr(_tg, "_row_failed_callbacks", [lambda u, info: failed_uids.append(u)])
        gen._generation_batch.uids = [101]
        gen._generation_batch._all_uids = [101]
        _tg._contain(gen, st, err_ctx)
        assert failed_uids == [101]
        assert 101 not in gen._kq_dense_only_uids

        # _kq_broken path marks only the over-length uid dense-only without
        # consuming st.rebuilt on either row.
        gen2 = _make_fake_gen()
        st2 = _tg._state(gen2)
        st2.ledger[101] = _tg._Row([1] * 256, 32, None, None, None)
        st2.ledger[102] = _tg._Row([2] * 32, 32, None, None, None)
        err_broken = PagePoolContextLimitError("broken context limit")
        _tg.mark_broken(err_broken, [101, 102])
        _tg._contain(gen2, st2, err_broken)
        assert gen2._kq_dense_only_uids == {101}
        assert st2.rebuilt == set()
        assert sorted(q[0] for q in gen2._unprocessed_sequences) == [101, 102]

        _tg.forget(gen2, 101)
        assert 101 not in gen2._kq_dense_only_uids
        dp.drain()
        assert dp.live_page_count() == 0
    finally:
        dp.close()


def test_prepare_paged_capacity_clamps_near_context_limit():
    """prepare_paged_capacity clamps lookahead extra_rows to max_pages_per_row
    * page_size when room remains, and raises PagePoolContextLimitError once
    the row is already at the table ceiling."""
    from gmlx.cache.page_pool import PagePoolContextLimitError

    dp = PagePool(
        num_layers=1,
        page_size=128,
        context_length=256,
        budget_bytes=4 << 20,
        pool_kind="dense",
    )
    try:
        c = PagedKVCache.create(dp, dp.create_lease(), 0)
        _append_single("kv", c, 250, seed=941)
        mx.eval(*c.pool_eval_arrays())
        # 6 tokens of room left; lookahead of 16 clamps cleanly to 256.
        prepare_paged_capacity([c], 16)
        assert c.lease.capacity_rows == 256
        # Exceeding context_length inside paged_no_grow still raises
        # PagePoolContextLimitError (classified as context-limit by tick_guard).
        from gmlx.serve import tick_guard as _tg

        with paged_no_grow([c]):
            with pytest.raises(
                PagePoolContextLimitError, match="paged_no_grow"
            ) as exc_info:
                _append_single("kv", c, 7, seed=943)
            assert _tg._is_paged_context_limit(exc_info.value) is True
            _append_single("kv", c, 6, seed=942)
        assert c.offset == 256
        # Unadmitted over-length admit_lease inside paged_no_grow also raises
        # PagePoolContextLimitError matching paged_no_grow.
        c_unadm = PagedKVCache.create(dp, dp.create_lease(), 0)
        with paged_no_grow([c_unadm]):
            with pytest.raises(
                PagePoolContextLimitError, match="paged_no_grow"
            ):
                dp.admit_lease(c_unadm.lease, 300)
        # At 256 (0 tokens left), prepare_paged_capacity raises PagePoolContextLimitError.
        with pytest.raises(PagePoolContextLimitError):
            prepare_paged_capacity([c], 4)
        release_prompt_cache([c, c_unadm])
        dp.drain()
        assert dp.live_page_count() == 0
    finally:
        dp.close()


def test_full_pool_pending_span_reads_and_quant_trim_clamp():
    """Reading .keys, .values, and _detached_dense_copy() on unadmitted
    pending spans performs zero allocations and succeeds on a 100% full pool
    (even inside paged_no_grow); PagedQuantizedKVCache clamps pending reads
    to its trimmed offset."""
    # 1. Dense pool full (exact 2-page budget, 1 span uses both 128-row pages).
    two_pages_bytes = 2 * (2 * 2 * 128 * 64 * 2)
    dp = PagePool(
        num_layers=1,
        page_size=128,
        context_length=256,
        budget_bytes=two_pages_bytes,
        pool_kind="dense",
    )
    try:
        src = PagedKVCache.create(dp, dp.create_lease(), 0)
        k256 = mx.arange(256, dtype=mx.float16).reshape(1, 1, 256, 1) * mx.ones(
            (1, 2, 256, 64), dtype=mx.float16
        )
        v256 = k256 + 1.0
        src.update_and_fetch(k256, v256)
        mx.eval(*src.pool_eval_arrays())
        sp = dp.capture_span(src.lease, 256, retire=False)
        assert sp is not None
        # Fill remaining pages in the initial extent until admit_lease raises OOM.
        fillers_d: list[Any] = []
        while True:
            fl = dp.create_lease()
            try:
                dp.admit_lease(fl, 128)
                fillers_d.append(fl)
            except PagePoolOutOfMemoryError:
                fl.release()
                break

        pend = PagedKVCache.create(dp, dp.create_lease(), 0)
        pend.set_pending_span(sp, 256)
        with paged_no_grow([pend]):
            rk, rv = pend.keys, pend.values
            assert rk is not None and rv is not None
            assert bool(mx.array_equal(rk, k256).item())
            assert bool(mx.array_equal(rv, v256).item())
            det = pend._detached_dense_copy()
            assert det.offset == 256 and bool(mx.array_equal(det.keys, k256).item())
        assert pend.lease.admitted is False
        # Partial trim before admission clamps readback to trimmed length.
        assert pend.trim(56) == 56
        rk_t = pend.keys
        assert rk_t is not None and int(rk_t.shape[2]) == 200
        assert bool(mx.array_equal(rk_t, k256[..., :200, :]).item())
        assert pend.lease.admitted is False
        sp.release()
        for fl in fillers_d:
            fl.release()
        release_prompt_cache([src, pend])
        dp.drain()
    finally:
        dp.close()

    # 2. Window pool full: pending-span read and _detached_dense_copy succeed
    # zero-alloc inside paged_no_grow.
    wp = PagePool(
        num_layers=1,
        page_size=128,
        context_length=256,
        budget_bytes=two_pages_bytes,
        pool_kind="window",
    )
    try:
        wsrc = PagedWindowKVCache.create(
            wp, wp.create_lease(window_size=32), 0, max_size=32
        )
        kw = mx.arange(160, dtype=mx.float16).reshape(1, 1, 160, 1) * mx.ones(
            (1, 2, 160, 64), dtype=mx.float16
        )
        vw = kw + 2.0
        wsrc.update_and_fetch(kw, vw)
        mx.eval(*wsrc.pool_eval_arrays())
        wsp = wp.capture_span(wsrc.lease, 160, retire=False)
        assert wsp is not None
        fillers_w: list[Any] = []
        while True:
            flw = wp.create_lease(window_size=32)
            try:
                wp.admit_lease(flw, 128)
                fillers_w.append(flw)
            except PagePoolOutOfMemoryError:
                flw.release()
                break

        wpend = PagedWindowKVCache.create(
            wp, wp.create_lease(window_size=32), 0, max_size=32
        )
        wpend.set_pending_span(wsp, int(wsp.window_offset))
        with paged_no_grow([wpend]):
            wdet = wpend._detached_dense_copy()
            assert wdet.offset == 160 and wdet.keys is not None
            assert int(wdet.keys.shape[2]) == 32
            assert bool(mx.array_equal(wdet.keys, kw[..., 128:160, :]).item())
        assert wpend.lease.admitted is False
        wsp.release()
        for flw in fillers_w:
            flw.release()
        release_prompt_cache([wsrc, wpend])
        wp.drain()
    finally:
        wp.close()

    # 3. PagedQuantizedKVCache pending read clamps to trimmed offset and returns
    # (None, None) once trimmed to 0.
    qp = _make_pool_for("quant", num_layers=1)
    try:
        qsrc = PagedQuantizedKVCache.create(
            qp, qp.create_lease(), 0, group_size=64, bits=8
        )
        _append_single("quant", qsrc, 16, seed=945)
        mx.eval(*qsrc.pool_eval_arrays())
        qsp = qp.capture_span(qsrc.lease, 16, retire=False)
        assert qsp is not None
        qpend = PagedQuantizedKVCache.create(
            qp, qp.create_lease(), 0, group_size=64, bits=8
        )
        qpend.set_pending_span(qsp, 16)
        assert qpend.trim(4) == 4
        qkt, qvt = qpend._read_kv_tuples()
        assert qkt is not None and qvt is not None and int(qkt[0].shape[2]) == 12
        assert qpend.trim(12) == 12
        assert qpend._read_kv_tuples() == (None, None)
        assert qpend.lease.admitted is False
        qsp.release()
        release_prompt_cache([qsrc, qpend])
        qp.drain()
    finally:
        qp.close()


def test_refuse_layer_marks_unsupported_layout_and_skips_rewrap():
    """Static layout refusal calls pool.refuse_layer(layer_idx) so subsequent
    wrap_prompt_cache leaves the incompatible layer dense while wrapping
    compatible sibling layers; bad batch dimension B!=1 does not refuse."""
    dp = _make_pool_for("kv", num_layers=2)
    try:
        c0 = PagedKVCache.create(dp, dp.create_lease(), 0)
        # B=2 caller error does NOT refuse layer 0.
        with pytest.raises(ValueError):
            c0.update_and_fetch(
                mx.ones((2, 2, 4, 64), dtype=mx.float16),
                mx.ones((2, 2, 4, 64), dtype=mx.float16),
            )
        assert dp.is_layer_refused(0) is False

        # Mismatched K/V head_dim on B=1 non-latent pool refuses layer 0.
        with pytest.raises(ValueError):
            c0.update_and_fetch(
                mx.ones((1, 2, 4, 64), dtype=mx.float16),
                mx.ones((1, 2, 4, 32), dtype=mx.float16),
            )
        assert dp.is_layer_refused(0) is True
        assert dp.pool_bind_refusals == 1
        release_prompt_cache([c0])

        wrapped = dp.wrap_prompt_cache([KVCache(), KVCache()])
        assert type(wrapped[0]) is KVCache
        assert isinstance(wrapped[1], PagedKVCache)
        release_prompt_cache(wrapped)
        dp.drain()
    finally:
        dp.close()

    # Quantized pool refuses unsupported head_dim (not divisible by group_size).
    qp = _make_pool_for("quant", num_layers=1)
    try:
        qc = PagedQuantizedKVCache.create(
            qp, qp.create_lease(), 0, group_size=64, bits=8
        )
        with pytest.raises(ValueError):
            qc.update_and_fetch(
                mx.ones((1, 2, 4, 48), dtype=mx.float16),
                mx.ones((1, 2, 4, 48), dtype=mx.float16),
            )
        assert qp.is_layer_refused(0) is True
        release_prompt_cache([qc])
        qp.drain()
    finally:
        qp.close()


def test_kvarn_sealing_deps_quant_single_run_deps_per_row_quant_and_qsa_extend(
    monkeypatch,
):
    """Covers write-fence propagation across KVarN unallocated sealing prefill,
    all 6 quantized single-run streams, per-row quant single-quantize +
    pending_len valid_ends resolution, and PagedBatchQSAKVCache.extend
    wrapper dense_lift rejection."""
    # 1. PagedQuantizedKVCache single_run fences ALL 6 streams in update_and_fetch
    # and restore_quantized_kv; per-row PagedBatchQuantizedKVCache quantizes
    # only once per row when bound and resolves pending_len for valid_ends.
    qp = _make_pool_for("quant", num_layers=2)
    try:
        ls = qp.create_lease()
        q0 = PagedQuantizedKVCache.create(qp, ls, 0, group_size=64, bits=8)
        dep1 = mx.ones((1,), dtype=mx.float16)
        q0.note_extra_deps([dep1])
        dep_hits: list[int] = []
        orig_dep = mx.depends

        def _count_dep(arr, deps):
            if any(d is dep1 for d in (deps if isinstance(deps, (list, tuple)) else [deps])):
                dep_hits.append(1)
            return orig_dep(arr, deps)

        monkeypatch.setattr(mx, "depends", _count_dep)
        try:
            q0.update_and_fetch(
                mx.ones((1, 2, 4, 64), dtype=mx.float16),
                mx.ones((1, 2, 4, 64), dtype=mx.float16),
            )
        finally:
            monkeypatch.setattr(mx, "depends", orig_dep)
        assert len(dep_hits) == 6
        mx.eval(*q0.pool_eval_arrays())

        # Per-row PagedBatchQuantizedKVCache: bound layer quantizes only once
        # per row (not twice for prepare + update_and_fetch).
        pbq = PagedBatchQuantizedKVCache(
            qp,
            0,
            [
                PagedQuantizedKVCache.create(qp, qp.create_lease(), 0, group_size=64, bits=8),
                PagedQuantizedKVCache.create(qp, qp.create_lease(), 0, group_size=64, bits=8),
            ],
            left_padding=[2, 0],
            group_size=64,
            bits=8,
        )
        quant_calls = {"n": 0}
        orig_quantize = mx.quantize

        def _count_quant(*a, **kw):
            quant_calls["n"] += 1
            return orig_quantize(*a, **kw)

        monkeypatch.setattr(mx, "quantize", _count_quant)
        try:
            pbq.update_and_fetch(
                mx.ones((2, 2, 4, 64), dtype=mx.float16),
                mx.ones((2, 2, 4, 64), dtype=mx.float16),
            )
        finally:
            monkeypatch.setattr(mx, "quantize", orig_quantize)
        # 2 rows * (K + V) = 4 mx.quantize calls (would be 8 with double quantize).
        assert quant_calls["n"] == 4

        # Unattached pending_len resolves properly against _valid_ends.
        sp_q = qp.capture_span(ls, 4, retire=False)
        assert sp_q is not None
        ls_p = qp.create_lease()
        pa0 = PagedQuantizedKVCache.create(qp, ls_p, 0, group_size=64, bits=8)
        pa1 = PagedQuantizedKVCache.create(qp, ls_p, 1, group_size=64, bits=8)
        pa0.set_pending_span(sp_q, 4)
        # Layer 1 is unattached (pa1.offset == 0, ls_p.pending_len == 4).
        pbq_v = PagedBatchQuantizedKVCache(qp, 1, [pa1], group_size=64, bits=8)
        object.__setattr__(pbq_v, "_valid_ends", [6])
        pbq_v.update_and_fetch(
            mx.ones((1, 2, 4, 64), dtype=mx.float16),
            mx.ones((1, 2, 4, 64), dtype=mx.float16),
        )
        assert pa1.offset == 6
        sp_q.release()
        release_prompt_cache([q0, pbq, pa0, pbq_v])
        qp.drain()
    finally:
        qp.close()

    # 2. PagedBatchQSAKVCache.extend rejects wrapper-level dense_lift on self or other.
    if kq_has_paged_qsa_ops():
        qpool = _make_pool_for("qsa", num_layers=1)
        try:
            qa = PagedBatchQSAKVCache(
                qpool, 0, [PagedQSAKVCache.create(qpool, qpool.create_lease(), 0, ratio=4)]
            )
            qb = PagedBatchQSAKVCache(
                qpool, 0, [PagedQSAKVCache.create(qpool, qpool.create_lease(), 0, ratio=4)]
            )
            qa.dense_lift = True
            with pytest.raises(ValueError, match="dense_lift"):
                qa.extend(qb)
            qa.dense_lift = False
            qb.dense_lift = True
            with pytest.raises(ValueError, match="dense_lift"):
                qa.extend(qb)
            release_prompt_cache([qa, qb])
            qpool.drain()
        finally:
            qpool.close()

    # 3. Unallocated PagedBatchKVarNKVCache sealing prefill preserves pending
    # deps on BOTH stage_k and keys.
    if mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu and kq_has_paged_kvarn_ops():
        kp = _make_pool_for("kvarn", num_layers=1)
        try:
            pb_k = PagedBatchKVarNKVCache(
                kp, 0, [kp.create_lease()], [0], k_bits=6, v_bits=6, tail_tokens=128
            )
            dep_k = mx.ones((1,), dtype=mx.float16)
            pb_k.note_extra_deps([dep_k])
            k_big = mx.ones((1, 2, 260, 128), dtype=mx.float16)
            v_big = mx.ones((1, 2, 260, 128), dtype=mx.float16)
            wired_targets: list[Any] = []
            orig_dep_k = mx.depends

            def _spy_dep_k(arr, deps):
                if any(d is dep_k for d in (deps if isinstance(deps, (list, tuple)) else [deps])):
                    wired_targets.append(arr)
                return orig_dep_k(arr, deps)

            monkeypatch.setattr(mx, "depends", _spy_dep_k)
            try:
                pb_k.update_and_fetch(k_big, v_big)
            finally:
                monkeypatch.setattr(mx, "depends", orig_dep_k)
            assert any(a is k_big for a in wired_targets)
            assert any(a is v_big for a in wired_targets)
            assert (
                sum(
                    1
                    for a in wired_targets
                    if a.shape == pb_k.stage_k.shape
                    and a is not k_big
                    and a is not v_big
                )
                >= 2
            )
            mx.eval(*pb_k.pool_eval_arrays())
            release_prompt_cache([pb_k])
            kp.drain()
        finally:
            kp.close()


def test_overlength_force_dense_row_batch_detach_tick_guard_and_fences(
    monkeypatch,
):
    """RowBatchCache detach handles holds_row_caches containers; over-length
    PromptProcessingBatch stamps _kq_force_dense and blocks re-ingestion,
    L1 paged installs, and kvarn re-wrapping; tick_guard isolates combined
    prefill+decode, fails repeat culprits on strike 2 without burning sibling
    rebuilt state, preserves removed culprits on _STAYS, and clears dense-only
    on budget-done rows; detached dense copies and hy_v4._one_row_entry
    preserve all-stream and batch fences."""
    from gmlx._vendor.mlx_vlm.generate import ar as _ar
    from gmlx.cache.kv_cache import CacheList
    from gmlx.cache.page_pool import PagePoolContextLimitError
    from gmlx.cache.paged_kv import ingest_dense_stack_for_paged_batch
    from gmlx.cache.paged_latent import PagedHyV4KVCache, PagedMSAKVCache
    from gmlx.models.hy_v4.model import (
        BatchHyV4KVCache,
        HyV4KVCache,
        _one_row_entry,
    )
    from gmlx.models.minimax_m3 import BatchMSAKVCache, MSAKVCache
    from gmlx.serve import tick_guard as _tg

    # 1. _has_paged_cache_entry & _detach_paged_cache_entry handle
    # holds_row_caches containers (BatchMSAKVCache, BatchHyV4KVCache).
    mp = _make_pool_for("msa", num_layers=1)
    try:
        pm = PagedMSAKVCache.create(mp, mp.create_lease(), 0)
        _append_single("msa", pm, 6, seed=961)
        mx.eval(*pm.pool_eval_arrays())
        bm = BatchMSAKVCache([pm])
        bm.kv_policy_exempt = True
        assert _ar._has_paged_cache_entry([bm]) is True
        det_m = _ar._detach_paged_cache_entry(bm)
        assert type(det_m) is BatchMSAKVCache
        assert len(det_m.rows) == 1 and type(det_m.rows[0]) is MSAKVCache
        assert det_m.rows[0].offset == 6
        assert getattr(det_m, "kv_policy_exempt", False) is True
        release_prompt_cache([bm], exclude=[det_m])
        mp.drain()
        assert mp.live_page_count() == 0
    finally:
        mp.close()

    hp = _make_pool_for("hy_v4", num_layers=1)
    try:
        ph = PagedHyV4KVCache.create(hp, hp.create_lease(), 0)
        _append_single("hy_v4", ph, 6, seed=962)
        mx.eval(*ph.pool_eval_arrays())
        bh = BatchHyV4KVCache([ph])
        assert _ar._has_paged_cache_entry([bh]) is True
        det_h = _ar._detach_paged_cache_entry(bh)
        assert type(det_h) is BatchHyV4KVCache
        assert len(det_h.rows) == 1 and type(det_h.rows[0]) is HyV4KVCache
        assert det_h.rows[0].offset == 6
        release_prompt_cache([bh], exclude=[det_h])
        hp.drain()
        assert hp.live_page_count() == 0
    finally:
        hp.close()

    # 2. Over-length PromptProcessingBatch stores _kv_pool=None, sets
    # _kq_force_dense=True, stamps prompt_cache, detaches paged caches passed
    # to set_prompt_cache, and blocks ingest_dense_stack_for_paged_batch.
    dp = PagePool(
        num_layers=1,
        page_size=128,
        context_length=256,
        budget_bytes=4 << 20,
        pool_kind="dense",
    )
    try:
        class _TinyModel:
            layers = [object()]

            def make_cache(self):
                return [KVCache()]

        ppb = _ar.PromptProcessingBatch(
            model=_TinyModel(),
            uids=[1],
            input_ids=[[1] * 260],
            max_tokens=[16],
            inputs_embeds=None,
            prompt_kwargs={},
            kv_pool=dp,
        )
        assert ppb._kv_pool is None
        assert ppb._kq_force_dense is True
        assert type(ppb.prompt_cache[0]) is KVCache
        assert getattr(ppb.prompt_cache[0], "_kq_force_dense", False) is True

        # set_prompt_cache on a forced-dense batch detaches paged caches and
        # keeps _kq_force_dense stamped.
        p_warm = PagedKVCache.create(dp, dp.create_lease(), 0)
        _append_single("kv", p_warm, 8, seed=963)
        mx.eval(*p_warm.pool_eval_arrays())
        ppb.set_prompt_cache([p_warm])
        assert type(ppb.prompt_cache[0]) is KVCache
        assert ppb.prompt_cache[0].offset == 8
        assert getattr(ppb.prompt_cache[0], "_kq_force_dense", False) is True
        dp.drain()
        assert dp.live_page_count() == 0

        # ingest_dense_stack_for_paged_batch refuses _kq_force_dense stacks
        # even when their offset fits inside the pool.
        live_p = PagedKVCache.create(dp, dp.create_lease(), 0)
        _append_single("kv", live_p, 8, seed=964)
        mx.eval(*live_p.pool_eval_arrays())
        assert (
            ingest_dense_stack_for_paged_batch([live_p], ppb.prompt_cache)
            is None
        )
        cl_fd = CacheList(ppb.prompt_cache[0])
        assert (
            ingest_dense_stack_for_paged_batch([CacheList(live_p)], [cl_fd])
            is None
        )

        # _l1_lookup_and_arm_store detaches a paged L1 warm hit onto dense and
        # keeps _kq_force_dense stamped when the batch is forced dense.
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.spec import ckpt as _ckpt

        mgr = GmlxAPCManager(num_blocks=32, block_size=16)
        mgr.kv_pool = dp
        src_l1 = PagedKVCache.create(dp, dp.create_lease(), 0)
        _append_single("kv", src_l1, 32, seed=965)
        mx.eval(*src_l1.pool_eval_arrays())
        mgr.store_exact_cache([1] * 32, [src_l1], extra_hash=0)
        release_prompt_cache([src_l1])
        dp.drain()
        pages_after_store = dp.live_page_count()

        ppb_l1 = _ar.PromptProcessingBatch(
            model=_TinyModel(),
            uids=[2],
            input_ids=[[1] * 260],
            max_tokens=[16],
            inputs_embeds=None,
            prompt_kwargs={},
            kv_pool=dp,
        )
        ppb_l1._mtp_full_input_ids = mx.array([[1] * 260], dtype=mx.int32)
        ppb_l1._apc_meta = [{"full_input_ids": [1] * 260, "extra_hash": 0}]
        _ckpt._bind_l1_view()
        got_l1 = _ckpt._l1_lookup_and_arm_store(ppb_l1, mgr, "exact", 0)
        assert got_l1 == 32
        assert _ar._has_paged_cache_entry(ppb_l1.prompt_cache) is False
        assert type(ppb_l1.prompt_cache[0]) is BatchKVCache
        assert int(ppb_l1.prompt_cache[0].offset[0].item()) == 32
        assert getattr(ppb_l1.prompt_cache[0], "_kq_force_dense", False) is True
        dp.drain()
        assert dp.live_page_count() == pages_after_store
        mgr.clear()
        dp.drain()

        # 3. _detached_dense_copy fences BOTH keys and values when _extra_deps
        # are queued.
        dep_kv = mx.ones((1,), dtype=mx.float16)
        live_p.note_extra_deps([dep_kv])
        dep_targets: list[Any] = []
        orig_dep = mx.depends

        def _spy_dep(arr, deps):
            if any(
                d is dep_kv
                for d in (deps if isinstance(deps, (list, tuple)) else [deps])
            ):
                dep_targets.append(arr)
            return orig_dep(arr, deps)

        monkeypatch.setattr(mx, "depends", _spy_dep)
        try:
            det_kv = live_p._detached_dense_copy()
        finally:
            monkeypatch.setattr(mx, "depends", orig_dep)
        assert det_kv.offset == 8
        assert len(dep_targets) >= 2

        # 4. hy_v4._one_row_entry transfers _batch_deps and _extra_deps onto
        # an admitted 1-row PagedBatchKVCache child and clears the wrapper.
        pb_one = PagedBatchKVCache(dp, 0, [live_p])
        dep_b1 = mx.ones((1,), dtype=mx.float16)
        dep_e1 = mx.ones((1,), dtype=mx.float16)
        object.__setattr__(pb_one, "_batch_deps", [dep_b1])
        object.__setattr__(pb_one, "_extra_deps", [dep_e1])
        unwrapped = _one_row_entry(pb_one, KVCache())
        assert unwrapped is live_p
        assert pb_one._batch_deps == [] and pb_one._extra_deps == []
        ev_arrs = unwrapped.pool_eval_arrays()
        assert any(a is dep_b1 for a in ev_arrs)
        assert any(a is dep_e1 for a in ev_arrs)
        release_prompt_cache([live_p])
        dp.drain()

        # 5. tick_guard._contain:
        # (a) combined _kq_prefill_broken + _kq_broken picks only the over-length
        # uid (101), not the short prefill uid (102).
        class _FakeGenBatch:
            def __init__(self, uids):
                self.uids = list(uids)
                self._all_uids = list(uids)
                self.prompt_cache = []

            def __len__(self):
                return len(self.uids)

            def filter(self, keep):
                self.uids = [self.uids[i] for i in keep]
                self._all_uids = list(self.uids)

        def _make_gen(uids, *, stays_uids=()):
            gb = _FakeGenBatch(uids)

            def _remove(uid):
                if uid in stays_uids:
                    raise PagePoolOutOfMemoryError("refused")
                if uid not in gb.uids:
                    return False
                gb.filter([i for i, u in enumerate(gb.uids) if u != uid])
                return True

            return types.SimpleNamespace(
                kv_pool=dp,
                model=None,
                apc_manager=None,
                _generation_batch=gb,
                _prompt_batch=None,
                _unprocessed_sequences=[],
                remove=_remove,
                _kq_empty_generation_batch=lambda: gb.filter([]),
            )

        gen_comb = _make_gen([101])
        st_comb = _tg._state(gen_comb)
        st_comb.ledger[101] = _tg._Row([1] * 256, 32, None, None, None)
        st_comb.ledger[102] = _tg._Row([2] * 32, 32, None, None, None)
        err_comb = PagePoolContextLimitError("combined prefill + decode")
        _tg.mark_broken(err_comb, [101])
        err_comb._kq_prefill_broken = [102]
        _tg._contain(gen_comb, st_comb, err_comb)
        assert gen_comb._kq_dense_only_uids == {101}
        assert st_comb.rebuilt == set()
        assert sorted(q[0] for q in gen_comb._unprocessed_sequences) == [
            101,
            102,
        ]

        # (b) When an already dense-only long row (101, len 260) shares a batch
        # with an offending paged row (102, len 252 hitting lookahead > 256),
        # _pick_context_limit_uids picks 102 instead of killing innocent 101.
        gen_pref = _make_gen([101, 102])
        st_pref = _tg._state(gen_pref)
        st_pref.ledger[101] = _tg._Row([1] * 260, 32, None, None, None)
        st_pref.ledger[102] = _tg._Row([2] * 252, 32, None, None, None)
        _tg._mark_dense_only(gen_pref, [101])
        _tg._contain(gen_pref, st_pref, PagePoolContextLimitError("verify overshoot"))
        assert gen_pref._kq_dense_only_uids == {101, 102}
        assert 101 in st_pref.ledger and 102 in st_pref.ledger
        assert [q[0] for q in gen_pref._unprocessed_sequences] == [102]

        # (c) Strike 2 on _kq_broken when all candidates are already dense-only
        # fails the largest culprit immediately without adding sibling 102 to
        # st.rebuilt.
        gen_rep = _make_gen([101, 102])
        st_rep = _tg._state(gen_rep)
        st_rep.ledger[101] = _tg._Row([1] * 256, 32, None, None, None)
        st_rep.ledger[102] = _tg._Row([2] * 32, 32, None, None, None)
        _tg._mark_dense_only(gen_rep, [101, 102])
        failed_rep: list[int] = []
        monkeypatch.setattr(
            _tg, "_row_failed_callbacks", [lambda u, info: failed_rep.append(u)]
        )
        err_rep = PagePoolContextLimitError("repeat broken")
        _tg.mark_broken(err_rep, [101, 102])
        _tg._contain(gen_rep, st_rep, err_rep)
        assert failed_rep == [101]
        assert 101 not in st_rep.ledger
        assert st_rep.rebuilt == set()
        assert [q[0] for q in gen_rep._unprocessed_sequences] == [102]

        # (d) Multi-culprit unmarked ctx_limit where culprit #2 returns _STAYS
        # requeues BOTH culprit #1 (already removed) and culprit #2 + sibling.
        gen_stays = _make_gen([101, 102, 103], stays_uids=(103,))
        st_stays = _tg._state(gen_stays)
        st_stays.ledger[101] = _tg._Row([1] * 256, 32, None, None, None)
        st_stays.ledger[102] = _tg._Row([2] * 32, 32, None, None, None)
        st_stays.ledger[103] = _tg._Row([3] * 260, 32, None, None, None)
        _tg._contain(gen_stays, st_stays, PagePoolContextLimitError("unmarked"))
        assert gen_stays._kq_dense_only_uids == {101, 103}
        assert sorted(q[0] for q in gen_stays._unprocessed_sequences) == [
            101,
            102,
            103,
        ]
        assert st_stays.rebuilt == set()

        # (e) Budget-completed rows clear _kq_dense_only_uids in _requeue and
        # _build_pause_entry.
        gen_done = _make_gen([])
        st_done = _tg._state(gen_done)
        r_done_1 = _tg._Row([1] * 16, 2, None, None, None)
        r_done_1.committed.extend([10, 11])
        r_done_2 = _tg._Row([2] * 16, 2, None, None, None)
        r_done_2.committed.extend([20, 21])
        st_done.ledger[201] = r_done_1
        st_done.ledger[202] = r_done_2
        _tg._mark_dense_only(gen_done, [201, 202])
        assert _tg._requeue(gen_done, st_done, [201]) == []
        assert 201 not in gen_done._kq_dense_only_uids
        assert _tg._build_pause_entry(gen_done, st_done, 202) is None
        assert 202 not in gen_done._kq_dense_only_uids

        dp.drain()
        assert dp.live_page_count() == 0
    finally:
        dp.close()

    # 6. kvarn_serve.ensure_ppb_kvarn respects _kv_pool=None / _kq_force_dense
    # and preserves _kq_force_dense on converted dense KVarNKVCache entries.
    if (
        mx.metal.is_available()
        and mx.default_device().type == mx.DeviceType.gpu
        and kq_has_paged_kvarn_ops()
    ):
        from gmlx.cache import kvarn_serve as _ks
        from kvarn_testlib import Args as _KVarNArgs

        kp = _make_pool_for("kvarn", num_layers=1)
        try:
            class _FakeKVarNModel:
                layers = [object()]
                args = _KVarNArgs(head_dim=128)

                def make_cache(self):
                    return [KVCache()]

            k_batch = _ar.PromptProcessingBatch(
                model=_FakeKVarNModel(),
                uids=[9],
                input_ids=[[1] * 260],
                max_tokens=[16],
                inputs_embeds=None,
                prompt_kwargs={},
                kv_quant_scheme="kvarn",
                kv_pool=kp,
                force_dense=True,
            )
            assert k_batch._kv_pool is None and k_batch._kq_force_dense is True
            converted = _ks.ensure_ppb_kvarn(
                k_batch,
                {"kv_quant_scheme": "kvarn", "kv_pool": kp},
                ckpt_active=True,
            )
            assert converted is True
            assert type(k_batch.prompt_cache[0]) is KVarNKVCache
            assert (
                getattr(k_batch.prompt_cache[0], "_kq_force_dense", False)
                is True
            )
            kp.drain()
            assert kp.live_page_count() == 0
            assert kp.pool_unclosed_leases == 0
        finally:
            kp.close()


def test_prefill_victim_drop_kvarn_qsa_nemochonk_fences_and_force_dense_extend(
    monkeypatch,
):
    """Covers:
    - tick_guard strike-2 prefill victim left out and failed on decode _DROPPED,
    - KVarN note_extra_deps / filter / to_dense_batch / _detached_dense_copy
      fencing across all 10 streams and 128-boundary seals,
    - PagedQSAKVCache._detached_dense_copy fencing out.pos on admitted &
      pending-span VLM rows,
    - kvarn_batch_row and 1-layer PagedBatch*.extend refusing _kq_force_dense,
    - qwen35 _extract_row_cache and take_row_cache batch-dep forwarding,
    - PagedBatchNemochonkAttnCache per-row fallback fencing keys/values/ik,
    - ckpt._maybe_detach_force_dense_warm detaching paged L1 warm caches.
    """
    from gmlx.cache.kv_cache import BatchQuantizedKVCache, BatchRotatingKVCache
    from gmlx.cache.page_pool import PagePoolContextLimitError
    from gmlx.models.qwen35 import language as _q35_lang
    from gmlx.models.qwen35 import owned as _q35_owned
    from gmlx.serve import tick_guard as _tg
    from gmlx.spec import ckpt as _ckpt

    # 1. tick_guard: strike-2 prefill fail_victim is left out of _drop_engine
    # and failed permanently when removing a decode row hits a command buffer
    # failure (_DROPPED).
    dp = PagePool(
        num_layers=1,
        page_size=128,
        context_length=256,
        budget_bytes=4 << 20,
        pool_kind="dense",
    )
    try:
        class _DropBatch:
            def __init__(self, uids):
                self.uids = list(uids)
                self._all_uids = list(uids)
                self.prompt_cache = []

            def __len__(self):
                return len(self.uids)

            def filter(self, keep):
                self.uids = [self.uids[i] for i in keep]
                self._all_uids = list(self.uids)

        gb = _DropBatch([102])

        def _remove_cb_fail(uid):
            raise RuntimeError(
                "Command buffer execution failed: Insufficient Memory"
            )

        gen_cb = types.SimpleNamespace(
            kv_pool=dp,
            model=None,
            apc_manager=None,
            _generation_batch=gb,
            _prompt_batch=None,
            _unprocessed_sequences=[],
            remove=_remove_cb_fail,
            _kq_empty_generation_batch=lambda: gb.filter([]),
        )
        st_cb = _tg._state(gen_cb)
        st_cb.ledger[101] = _tg._Row([1] * 260, 32, None, None, None)
        st_cb.ledger[102] = _tg._Row([2] * 32, 32, None, None, None)
        _tg._mark_dense_only(gen_cb, [101, 102])
        failed_cb: list[int] = []
        monkeypatch.setattr(
            _tg, "_row_failed_callbacks", [lambda u, info: failed_cb.append(u)]
        )
        err_cb = PagePoolContextLimitError("strike-2 prefill victim")
        _tg.mark_broken(err_cb, [102])
        err_cb._kq_prefill_broken = [101]
        _tg._contain(gen_cb, st_cb, err_cb)
        assert failed_cb == [101]
        assert 101 not in st_cb.ledger
        assert [q[0] for q in gen_cb._unprocessed_sequences] == [102]

        # 2. 1-layer PagedBatchKVCache.extend refuses _kq_force_dense partner;
        # qwen35 _extract_row_cache forwards _batch_deps to each row without
        # clearing for sibling rows; take_row_cache leaves deps intact on OOB.
        r0 = PagedKVCache.create(dp, dp.create_lease(), 0)
        r1 = PagedKVCache.create(dp, dp.create_lease(), 0)
        _append_single("kv", r0, 4, seed=971)
        _append_single("kv", r1, 4, seed=972)
        mx.eval(*r0.pool_eval_arrays(), *r1.pool_eval_arrays())
        pb = PagedBatchKVCache(dp, 0, [r0, r1])
        fd_bkv = BatchKVCache([0])
        fd_bkv._kq_force_dense = True
        with pytest.raises(TypeError, match="_kq_force_dense"):
            pb.extend(fd_bkv)

        dep_q35 = mx.ones((1,), dtype=mx.float16)
        object.__setattr__(pb, "_batch_deps", [dep_q35])
        with pytest.raises(IndexError):
            pb.take_row_cache(5, clear_batch_deps=True)
        assert pb._batch_deps == [dep_q35]
        rc_a = _q35_lang._extract_row_cache(pb, 0)
        rc_b = _q35_owned._extract_row_cache(pb, 1)
        assert rc_a is r0 and rc_b is r1
        assert any(a is dep_q35 for a in r0.pool_eval_arrays())
        assert any(a is dep_q35 for a in r1.pool_eval_arrays())
        assert pb._batch_deps == [dep_q35]

        # _maybe_detach_force_dense_warm detaches paged warm caches when
        # batch._kv_pool is None and manager.kv_pool is set.
        p_warm = PagedKVCache.create(dp, dp.create_lease(), 0)
        _append_single("kv", p_warm, 4, seed=973)
        mx.eval(*p_warm.pool_eval_arrays())
        fake_batch = types.SimpleNamespace(
            _kv_pool=None, _kq_force_dense=False, prompt_cache=[KVCache()]
        )
        fake_mgr = types.SimpleNamespace(kv_pool=dp)
        det_w = _ckpt._maybe_detach_force_dense_warm(
            fake_batch, fake_mgr, [p_warm]
        )
        assert type(det_w[0]) is KVCache and det_w[0].offset == 4
        assert getattr(det_w[0], "_kq_force_dense", False) is True

        # Mid-detach failure in _maybe_detach_force_dense_warm and
        # PromptProcessingBatch.set_prompt_cache releases all source leases.
        from gmlx._vendor.mlx_vlm.generate import ar as _ar_mod

        p_fail1 = PagedKVCache.create(dp, dp.create_lease(), 0)
        _append_single("kv", p_fail1, 4, seed=974)
        mx.eval(*p_fail1.pool_eval_arrays())
        orig_det = _ar_mod._detach_paged_cache_entry

        def _boom_det(_c):
            raise RuntimeError("injected detach OOM")

        monkeypatch.setattr(_ar_mod, "_detach_paged_cache_entry", _boom_det)
        try:
            with pytest.raises(RuntimeError, match="injected detach OOM"):
                _ckpt._maybe_detach_force_dense_warm(
                    fake_batch, fake_mgr, [p_fail1]
                )
            p_fail2 = PagedKVCache.create(dp, dp.create_lease(), 0)
            _append_single("kv", p_fail2, 4, seed=975)
            mx.eval(*p_fail2.pool_eval_arrays())
            ppb_fail = _ar_mod.PromptProcessingBatch(
                model=types.SimpleNamespace(
                    layers=[object()], make_cache=lambda: [KVCache()]
                ),
                uids=[99],
                input_ids=[[1] * 260],
                max_tokens=[16],
                inputs_embeds=None,
                prompt_kwargs={},
                kv_pool=dp,
            )
            with pytest.raises(RuntimeError, match="injected detach OOM"):
                ppb_fail.set_prompt_cache([p_fail2])
        finally:
            monkeypatch.setattr(_ar_mod, "_detach_paged_cache_entry", orig_det)
        assert p_fail1.lease.released is True
        assert p_fail2.lease.released is True

        release_prompt_cache([pb])
        dp.drain()
        assert dp.live_page_count() == 0
        assert dp.pool_unclosed_leases == 0
    finally:
        dp.close()

    # 3. 1-layer PagedBatchWindowKVCache.extend and
    # PagedBatchQuantizedKVCache.extend refuse _kq_force_dense partners.
    wp = _make_pool_for("window", num_layers=1)
    try:
        pbw = PagedBatchWindowKVCache(
            wp,
            0,
            [PagedWindowKVCache.create(wp, wp.create_lease(window_size=32), 0, max_size=32)],
            max_size=32,
        )
        fd_br = BatchRotatingKVCache(32, [0])
        fd_br._kq_force_dense = True
        with pytest.raises(TypeError, match="_kq_force_dense"):
            pbw.extend(fd_br)
        release_prompt_cache([pbw])
        wp.drain()
    finally:
        wp.close()

    qp = _make_pool_for("quant", num_layers=1)
    try:
        pbq = PagedBatchQuantizedKVCache(
            qp,
            0,
            [PagedQuantizedKVCache.create(qp, qp.create_lease(), 0, group_size=64, bits=8)],
            group_size=64,
            bits=8,
        )
        fd_bq = BatchQuantizedKVCache([0], group_size=64, bits=8)
        fd_bq._kq_force_dense = True
        with pytest.raises(TypeError, match="_kq_force_dense"):
            pbq.extend(fd_bq)
        release_prompt_cache([pbq])
        qp.drain()
    finally:
        qp.close()

    # 4. PagedQSAKVCache._detached_dense_copy fences out.pos (4 arrays total)
    # on both admitted and unadmitted pending-span VLM rows.
    if kq_has_paged_qsa_ops():
        qpool = _make_pool_for("qsa", num_layers=1)
        try:
            q_vlm = PagedQSAKVCache.create(qpool, qpool.create_lease(), 0, ratio=4)
            pos4 = mx.arange(4, dtype=mx.int32).reshape(1, 1, 4) * mx.ones(
                (3, 1, 4), dtype=mx.int32
            )
            q_vlm.append_qsa(
                mx.ones((1, 2, 4, 32), dtype=mx.float16),
                mx.ones((1, 2, 4, 32), dtype=mx.float16),
                mx.ones((1, 4, 16), dtype=mx.float16),
                pos=pos4,
            )
            mx.eval(*q_vlm.pool_eval_arrays())
            sp_vlm = qpool.capture_span(q_vlm.lease, 4, retire=False)
            assert sp_vlm is not None
            dep_q1 = mx.ones((1,), dtype=mx.float16)
            q_vlm.note_extra_deps([dep_q1])
            fenced_adm: list[Any] = []
            orig_dep = mx.depends

            def _spy_q1(arr, deps):
                if any(
                    d is dep_q1
                    for d in (deps if isinstance(deps, (list, tuple)) else [deps])
                ):
                    fenced_adm.append(arr)
                return orig_dep(arr, deps)

            monkeypatch.setattr(mx, "depends", _spy_q1)
            try:
                det_adm = q_vlm._detached_dense_copy()
            finally:
                monkeypatch.setattr(mx, "depends", orig_dep)
            assert det_adm.pos is not None
            assert len(fenced_adm) >= 4
            assert any(
                a.shape == det_adm.pos.shape and a.dtype == mx.int32
                for a in fenced_adm
            )

            q_pend = PagedQSAKVCache.create(qpool, qpool.create_lease(), 0, ratio=4)
            q_pend.set_pending_span(sp_vlm, 4, has_pos=True)
            dep_q2 = mx.ones((1,), dtype=mx.float16)
            q_pend.note_extra_deps([dep_q2])
            fenced_pend: list[Any] = []

            def _spy_q2(arr, deps):
                if any(
                    d is dep_q2
                    for d in (deps if isinstance(deps, (list, tuple)) else [deps])
                ):
                    fenced_pend.append(arr)
                return orig_dep(arr, deps)

            monkeypatch.setattr(mx, "depends", _spy_q2)
            try:
                det_pend = q_pend._detached_dense_copy()
            finally:
                monkeypatch.setattr(mx, "depends", orig_dep)
            assert det_pend.pos is not None
            assert len(fenced_pend) >= 4
            assert any(
                a.shape == det_pend.pos.shape and a.dtype == mx.int32
                for a in fenced_pend
            )
            # Text -> VLM transition (prev > 0, _has_pos=False -> pos is not None)
            # fences the [0, prev) identity-pos backfill written by _write_pos_range.
            q_t2v = PagedQSAKVCache.create(qpool, qpool.create_lease(), 0, ratio=4)
            q_t2v.append_qsa(
                mx.ones((1, 2, 4, 32), dtype=mx.float16),
                mx.ones((1, 2, 4, 32), dtype=mx.float16),
                mx.ones((1, 4, 16), dtype=mx.float16),
            )
            mx.eval(*q_t2v.pool_eval_arrays())
            assert q_t2v._has_pos is False
            dep_bf = mx.ones((1,), dtype=mx.float16)
            object.__getattribute__(q_t2v, "_extra_deps").append(dep_bf)
            fenced_bf: list[Any] = []

            def _spy_bf(arr, deps):
                if any(
                    d is dep_bf
                    for d in (deps if isinstance(deps, (list, tuple)) else [deps])
                ):
                    fenced_bf.append(arr)
                return orig_dep(arr, deps)

            monkeypatch.setattr(mx, "depends", _spy_bf)
            try:
                q_t2v.append_qsa(
                    mx.ones((1, 2, 2, 32), dtype=mx.float16),
                    mx.ones((1, 2, 2, 32), dtype=mx.float16),
                    mx.ones((1, 2, 16), dtype=mx.float16),
                    pos=mx.arange(4, 6, dtype=mx.int32).reshape(1, 1, 2)
                    * mx.ones((3, 1, 2), dtype=mx.int32),
                )
            finally:
                monkeypatch.setattr(mx, "depends", orig_dep)
            assert any(
                a.dtype == mx.int32 and int(a.shape[2]) == 4 for a in fenced_bf
            )
            assert any(
                a.dtype == mx.int32 and int(a.shape[2]) == 2 for a in fenced_bf
            )
            # Unattached sibling layer on a pending-span VLM lease exposes
            # _pending_qsa_has_pos on row.lease (not row), which qwen4_exp
            # _attend_rows inspects before forwarding prev_deps on text steps.
            qpool2 = _make_pool_for("qsa", num_layers=2)
            try:
                src_l = qpool2.create_lease()
                q_s0 = PagedQSAKVCache.create(qpool2, src_l, 0, ratio=4)
                q_s1 = PagedQSAKVCache.create(qpool2, src_l, 1, ratio=4)
                for qs in (q_s0, q_s1):
                    qs.append_qsa(
                        mx.ones((1, 2, 4, 32), dtype=mx.float16),
                        mx.ones((1, 2, 4, 32), dtype=mx.float16),
                        mx.ones((1, 4, 16), dtype=mx.float16),
                        pos=pos4,
                    )
                mx.eval(*q_s0.pool_eval_arrays(), *q_s1.pool_eval_arrays())
                sp2 = qpool2.capture_span(src_l, 4, retire=False)
                assert sp2 is not None
                pend_l = qpool2.create_lease()
                q_p0 = PagedQSAKVCache.create(qpool2, pend_l, 0, ratio=4)
                q_p1 = PagedQSAKVCache.create(qpool2, pend_l, 1, ratio=4)
                q_p0.set_pending_span(sp2, 4, has_pos=True)
                assert q_p1._has_pos is False
                assert getattr(q_p1, "_pending_qsa_has_pos", False) is False
                assert getattr(q_p1.lease, "_pending_qsa_has_pos", False) is True
                sp2.release()
                release_prompt_cache([q_s0, q_s1, q_p0, q_p1])
                qpool2.drain()
            finally:
                qpool2.close()

            sp_vlm.release()
            release_prompt_cache([q_vlm, q_pend, q_t2v])
            qpool.drain()
        finally:
            qpool.close()

    # 5. PagedBatchNemochonkAttnCache per-row fallback fences keys, values, ik.
    npool = _make_pool_for("nemochonk", num_layers=1)
    try:
        from gmlx.cache.paged_latent import (
            PagedBatchNemochonkAttnCache,
            PagedNemochonkAttnCache,
        )

        nr = PagedNemochonkAttnCache.create(npool, npool.create_lease(), 0)
        pbn = PagedBatchNemochonkAttnCache(npool, 0, [nr])
        dep_n = mx.ones((1,), dtype=mx.float16)
        pbn.note_extra_deps([dep_n])
        import gmlx.cache.paged_latent as _plat

        monkeypatch.setattr(_plat, "kq_has_paged_batch_ops", lambda *a, **k: False)
        fenced_n: list[Any] = []
        orig_dep = mx.depends

        def _spy_n(arr, deps):
            if any(
                d is dep_n
                for d in (deps if isinstance(deps, (list, tuple)) else [deps])
            ):
                fenced_n.append(arr)
            return orig_dep(arr, deps)

        k_n = mx.ones((1, 2, 4, 32), dtype=mx.float16)
        v_n = mx.ones((1, 2, 4, 32), dtype=mx.float16)
        ik_n = mx.ones((1, 4, 16), dtype=mx.float16)
        monkeypatch.setattr(mx, "depends", _spy_n)
        try:
            pbn.append_batch(k_n, v_n, ik_n)
        finally:
            monkeypatch.setattr(mx, "depends", orig_dep)
        assert any(a is k_n for a in fenced_n)
        assert any(a is v_n for a in fenced_n)
        assert any(a is ik_n for a in fenced_n)
        release_prompt_cache([pbn])
        npool.drain()
    finally:
        npool.close()

    # 6. KVarN: note_extra_deps on offset=128 fences 128-token seal,
    # _detached_dense_copy and to_dense_batch fence all 10 streams, and
    # kvarn_batch_row refuses to re-ingest _kq_force_dense caches.
    if (
        mx.metal.is_available()
        and mx.default_device().type == mx.DeviceType.gpu
        and kq_has_paged_kvarn_ops()
    ):
        from gmlx.cache.kvarn_cache import kvarn_batch_row

        kp = _make_pool_for("kvarn", num_layers=1)
        try:
            pk = PagedKVarNKVCache.create(
                kp, kp.create_lease(), 0, k_bits=6, v_bits=6, tail_tokens=128
            )
            k128 = mx.ones((1, 2, 128, 128), dtype=mx.float16)
            v128 = mx.ones((1, 2, 128, 128), dtype=mx.float16)
            pk.update_and_fetch(k128, v128)
            mx.eval(*pk.pool_eval_arrays())
            assert pk.offset == 128 and pk.n_sealed == 0 and pk.lease.admitted is False

            dep_s = mx.ones((1,), dtype=mx.float16)
            pk.note_extra_deps([dep_s])
            assert any(a is dep_s for a in pk._extra_deps)
            fenced_seal: list[Any] = []
            orig_dep = mx.depends

            def _spy_seal(arr, deps):
                if any(
                    d is dep_s
                    for d in (deps if isinstance(deps, (list, tuple)) else [deps])
                ):
                    fenced_seal.append(arr)
                return orig_dep(arr, deps)

            monkeypatch.setattr(mx, "depends", _spy_seal)
            try:
                pk.update_and_fetch(k128, v128)
            finally:
                monkeypatch.setattr(mx, "depends", orig_dep)
            assert any(a is k128 for a in fenced_seal)
            assert any(a is v128 for a in fenced_seal)
            mx.eval(*pk.pool_eval_arrays())
            assert pk.n_sealed == 1

            # _detached_dense_copy fences all 10 KVarN streams (6 side + 4 record).
            dep_det = mx.ones((1,), dtype=mx.float16)
            pk.note_extra_deps([dep_det])
            fenced_det: list[Any] = []

            def _spy_det(arr, deps):
                if any(
                    d is dep_det
                    for d in (deps if isinstance(deps, (list, tuple)) else [deps])
                ):
                    fenced_det.append(arr)
                return orig_dep(arr, deps)

            monkeypatch.setattr(mx, "depends", _spy_det)
            try:
                det_k = pk._detached_dense_copy()
            finally:
                monkeypatch.setattr(mx, "depends", orig_dep)
            assert det_k.n_sealed == 1 and len(fenced_det) >= 10
            assert sum(1 for a in fenced_det if a.dtype == mx.uint32) == 2
            assert sum(1 for a in fenced_det if a.ndim == 5) == 2

            # PagedBatchKVarNKVCache.to_dense_batch fences all 10 streams.
            pbk = PagedBatchKVarNKVCache.merge([pk])
            dep_bk = mx.ones((1,), dtype=mx.float16)
            pbk.note_extra_deps([dep_bk])
            assert any(a is dep_bk for a in pbk._batch_deps)
            fenced_bk: list[Any] = []

            def _spy_bk(arr, deps):
                if any(
                    d is dep_bk
                    for d in (deps if isinstance(deps, (list, tuple)) else [deps])
                ):
                    fenced_bk.append(arr)
                return orig_dep(arr, deps)

            monkeypatch.setattr(mx, "depends", _spy_bk)
            try:
                det_bk = pbk.to_dense_batch()
            finally:
                monkeypatch.setattr(mx, "depends", orig_dep)
            assert type(det_bk) is BatchKVarNKVCache and len(fenced_bk) >= 10
            assert sum(1 for a in fenced_bk if a.dtype == mx.uint32) == 2
            assert sum(1 for a in fenced_bk if a.ndim == 5) == 2

            # kvarn_batch_row refuses to re-ingest _kq_force_dense row into 1-layer pool.
            fd_k = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
            fd_k._kq_force_dense = True
            created_ls: list[Any] = []
            orig_create = kp.create_lease

            def _track_ls(*a, **kw):
                ls = orig_create(*a, **kw)
                created_ls.append(ls)
                return ls

            monkeypatch.setattr(kp, "create_lease", _track_ls)
            out_fd = kvarn_batch_row(pbk, fd_k)
            monkeypatch.setattr(kp, "create_lease", orig_create)
            assert type(out_fd) is BatchKVarNKVCache
            assert getattr(out_fd, "_kq_force_dense", False) is True
            assert len(created_ls) == 0

            # restore_kvarn_span fences all 6 side buffers with queued _extra_deps.
            kspan = pk.capture_kvarn_span(retire=False)
            assert kspan is not None
            pk_rest = PagedKVarNKVCache.create(
                kp, kp.create_lease(), 0, k_bits=6, v_bits=6, tail_tokens=128
            )
            dep_rk = mx.ones((1,), dtype=mx.float16)
            pk_rest.note_extra_deps([dep_rk])
            fenced_rk: list[Any] = []

            def _spy_rk(arr, deps):
                if any(
                    d is dep_rk
                    for d in (deps if isinstance(deps, (list, tuple)) else [deps])
                ):
                    fenced_rk.append(arr)
                return orig_dep(arr, deps)

            monkeypatch.setattr(mx, "depends", _spy_rk)
            try:
                pk_rest.restore_kvarn_span(kspan)
            finally:
                monkeypatch.setattr(mx, "depends", orig_dep)
            assert len(fenced_rk) == 6
            kspan.release()

            # kvarn_batch_row hitting PagePoolContextLimitError stamps _kq_force_dense.
            from gmlx.cache.page_pool import PagePoolContextLimitError as _CtxErr

            def _raise_ctx(*_a, **_kw):
                raise _CtxErr("over context limit")

            monkeypatch.setattr(
                PagedKVarNKVCache, "restore_dense_kvarn", _raise_ctx
            )
            out_ctx = kvarn_batch_row(
                pbk, KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
            )
            assert type(out_ctx) is BatchKVarNKVCache
            assert getattr(out_ctx, "_kq_force_dense", False) is True

            release_prompt_cache([pbk, pk_rest])
            kp.drain()
            assert kp.live_page_count() == 0
            assert kp.pool_unclosed_leases == 0
        finally:
            kp.close()

    # 7. promote_single_to_batch and lift_host_cache_stack preserve
    # _kq_force_dense, and KVarNRotatingKVCache does not route to
    # BatchKVarNKVCache.merge.
    from gmlx.cache.family_registry import promote_single_to_batch
    from gmlx.cache.kv_cache import CacheList, QuantizedKVCache
    from gmlx.cache.kvarn_cache import KVarNRotatingKVCache

    kv_fd = KVCache()
    kv_fd._kq_force_dense = True
    assert getattr(promote_single_to_batch(kv_fd), "_kq_force_dense", False) is True
    q_fd = QuantizedKVCache(group_size=64, bits=8)
    q_fd._kq_force_dense = True
    assert getattr(promote_single_to_batch(q_fd), "_kq_force_dense", False) is True
    cl_fd_s = CacheList(kv_fd)
    cl_fd_s._kq_force_dense = True
    assert getattr(promote_single_to_batch(cl_fd_s), "_kq_force_dense", False) is True
    krot = KVarNRotatingKVCache(max_size=512, k_bits=6, v_bits=6, tail_tokens=128)
    assert promote_single_to_batch(krot) is krot

    from gmlx.spec.kv_quant import (
        dequantize_lift_cache,
        kvarn_lift_cache,
        lift_host_cache_stack,
        lift_single_cache,
    )

    assert getattr(dequantize_lift_cache(q_fd), "_kq_force_dense", False) is True
    assert getattr(lift_single_cache(kv_fd), "_kq_force_dense", False) is True
    kvn_fd = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
    kvn_fd._kq_force_dense = True
    assert getattr(kvarn_lift_cache(kvn_fd), "_kq_force_dense", False) is True
    lifted_cl = lift_host_cache_stack([cl_fd_s])[0]
    assert getattr(lifted_cl, "_kq_force_dense", False) is True

    # 8. Sliding-window admit_lease subtracts pending_span.window_start_pos so
    # warm hits with absolute need_rows > context_length (but local rows within
    # context_length) admit cleanly; unsynced pending sibling detaches full
    # prefix instead of empty.
    from gmlx._vendor.mlx_vlm.generate import ar as _ar_det

    wp_lim = PagePool(
        num_layers=1,
        page_size=128,
        context_length=256,
        budget_bytes=4 << 20,
        pool_kind="window",
    )
    try:
        wsrc = PagedWindowKVCache.create(
            wp_lim, wp_lim.create_lease(window_size=64), 0, max_size=64
        )
        for step_len in (128, 96, 96):
            kw = mx.ones((1, 2, step_len, 64), dtype=mx.float16)
            vw = mx.ones((1, 2, step_len, 64), dtype=mx.float16)
            wsrc.update_and_fetch(kw, vw)
            mx.eval(*wsrc.pool_eval_arrays())
        wsp = wp_lim.capture_span(wsrc.lease, 320, retire=False)
        assert wsp is not None and int(wsp.window_start_pos) > 0
        # Attach pending_span directly (dropped_pages == 0, start_pos == 0)
        # and admit at need_rows=324 (> context_length=256) where local rows fit.
        w_ls = wp_lim.create_lease(window_size=64)
        w_ls.pending_span = wsp
        w_ls.pending_len = int(wsp.window_offset)
        wsp.pin()
        wp_lim.admit_lease(w_ls, 324)
        assert w_ls.admitted is True
        wsp.release()
        w_ls.release()
        release_prompt_cache([wsrc])
        wp_lim.drain()
        assert wp_lim.live_page_count() == 0
    finally:
        wp_lim.close()

    dp2 = _make_pool_for("kv", num_layers=2)
    try:
        ls_s = dp2.create_lease()
        s0 = PagedKVCache.create(dp2, ls_s, 0)
        s1 = PagedKVCache.create(dp2, ls_s, 1)
        _append_single("kv", s0, 16, seed=981)
        _append_single("kv", s1, 16, seed=982)
        mx.eval(*s0.pool_eval_arrays(), *s1.pool_eval_arrays())
        sp2 = dp2.capture_span(ls_s, 16, retire=False)
        assert sp2 is not None
        ls_p = dp2.create_lease()
        p0 = PagedKVCache.create(dp2, ls_p, 0)
        p1 = PagedKVCache.create(dp2, ls_p, 1)
        p0.set_pending_span(sp2, 16)
        # Layer 1 has not synced its pending offset yet; both direct detach and
        # _detach_paged_cache_entry must preserve the 16-token prefix.
        assert p1.offset == 0
        det_p1 = _ar_det._detach_paged_cache_entry(p1)
        assert type(det_p1) is KVCache and det_p1.offset == 16
        assert det_p1.keys is not None and int(det_p1.keys.shape[2]) == 16
        sp2.release()
        release_prompt_cache([s0, s1, p0, p1])
        dp2.drain()
        assert dp2.live_page_count() == 0
    finally:
        dp2.close()


def test_structural_capacity_limit_vs_metal_oom_containment(monkeypatch):
    """Structural PagePool limits (16-extent exhaustion and max_rows table
    exhaustion) raise PagePoolCapacityLimitError so tick_guard isolates and
    replays dense without touching st.rebuilt, while genuine Metal allocator
    refusals still raise plain PagePoolOutOfMemoryError on the standard
    tick_guard OOM path."""
    from gmlx.cache.page_pool import (
        MAX_EXTENTS,
        PagePoolCapacityLimitError,
        PagePoolContextLimitError,
    )
    from gmlx.memory import policy as _policy
    from gmlx.serve import tick_guard as _tg

    # 1. Exception hierarchy and tick_guard classification.
    assert issubclass(PagePoolCapacityLimitError, PagePoolOutOfMemoryError)
    assert not issubclass(PagePoolCapacityLimitError, ValueError)
    assert issubclass(PagePoolContextLimitError, PagePoolCapacityLimitError)
    assert issubclass(PagePoolContextLimitError, ValueError)

    cap_err = PagePoolCapacityLimitError("16 extents full")
    ctx_err = PagePoolContextLimitError("over context")
    oom_err = PagePoolOutOfMemoryError("metal alloc refused")
    assert _tg.is_memory_error(cap_err) is True
    assert _tg.is_allocator_refusal(cap_err) is True
    assert _tg._is_paged_capacity_limit(cap_err) is True
    assert _tg._is_paged_context_limit(cap_err) is False
    assert _tg._is_paged_capacity_limit(ctx_err) is True
    assert _tg._is_paged_context_limit(ctx_err) is True
    assert _tg._is_paged_capacity_limit(oom_err) is False
    assert _tg._is_paged_context_limit(oom_err) is False

    # 2. 16-extent exhaustion raises PagePoolCapacityLimitError, and
    # _allocate_extent recovers empty extent slots before declaring exhaustion.
    bpp = 2 * 2 * 128 * 32 * 2
    dp_ext = PagePool(
        num_layers=1,
        page_size=128,
        context_length=4096,
        budget_bytes=bpp,
        pool_kind="dense",
    )
    held_ext: list[PagedKVCache] = []
    try:
        for idx in range(MAX_EXTENTS):
            with dp_ext._lock:
                ext = dp_ext._allocate_extent(1, allow_floor=True)
                assert ext is not None
                pids = dp_ext._claim_run(ext.extent_id, 0, 1)
                c = PagedKVCache.create(dp_ext, dp_ext.create_lease(), 0)
                dp_ext._bind_lease_pages(c.lease, pids, True, offset=0, committed=0)
            _append_single("kv", c, 16, seed=9900 + idx)
            mx.eval(*c.pool_eval_arrays())
            held_ext.append(c)

        ls_17 = dp_ext.create_lease()
        with pytest.raises(PagePoolCapacityLimitError) as exc_17:
            dp_ext.admit_lease(ls_17, 128)
        assert not isinstance(exc_17.value, PagePoolContextLimitError)
        assert _tg._is_paged_capacity_limit(exc_17.value) is True
        ls_17.release()

        # Releasing one row and draining its page leaves an empty extent slot
        # that _allocate_extent must drop automatically on a 2-page admission.
        freed = held_ext.pop()
        release_prompt_cache([freed])
        dp_ext.drain()
        assert all(e is not None for e in dp_ext._extents)
        ls_2p = dp_ext.create_lease()
        dp_ext.admit_lease(ls_2p, 256)
        assert ls_2p.admitted is True and len(ls_2p.pages) >= 2
        ls_2p.release()
        release_prompt_cache(held_ext)
        dp_ext.drain()
        assert dp_ext.live_page_count() == 0
    finally:
        dp_ext.close()

    # 3. Genuine Metal allocator refusal with free extent slots raises plain
    # PagePoolOutOfMemoryError (NOT PagePoolCapacityLimitError).
    dp_oom = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        budget_bytes=4 << 20,
        pool_kind="dense",
    )
    try:
        s_oom = dp_oom._kq.KVStream(2, 32, 1, mx.float16)
        dp_oom.bind_layer(0, [s_oom, s_oom])

        def _metal_refuse(_ext, _li):
            raise RuntimeError(
                "[metal::malloc] Attempting to allocate 1024 bytes"
            )

        monkeypatch.setattr(dp_oom, "_alloc_extent_layer_slab", _metal_refuse)
        ls_oom = dp_oom.create_lease()
        with pytest.raises(PagePoolOutOfMemoryError) as exc_oom:
            dp_oom.admit_lease(ls_oom, 128)
        assert not isinstance(exc_oom.value, PagePoolCapacityLimitError)
        assert _tg._is_paged_capacity_limit(exc_oom.value) is False
        ls_oom.release()
    finally:
        dp_oom.close()

    # 4. Table-row (max_rows) exhaustion raises PagePoolCapacityLimitError.
    dp_rows = PagePool(
        num_layers=1,
        page_size=128,
        context_length=256,
        max_rows=2,
        budget_bytes=4 << 20,
        pool_kind="dense",
    )
    try:
        ls_a = dp_rows.create_lease()
        ls_b = dp_rows.create_lease()
        dp_rows.admit_lease(ls_a, 128)
        dp_rows.admit_lease(ls_b, 128)
        ls_c = dp_rows.create_lease()
        with pytest.raises(PagePoolCapacityLimitError) as exc_row:
            dp_rows.admit_lease(ls_c, 128)
        assert not isinstance(exc_row.value, PagePoolContextLimitError)
        assert _tg._is_paged_capacity_limit(exc_row.value) is True
        ls_c.release()
        ls_b.release()
        ls_a.release()
        dp_rows.drain()
        assert dp_rows.live_page_count() == 0
    finally:
        dp_rows.close()

    # 5. tick_guard._contain: PagePoolCapacityLimitError prefers incoming
    # prefill rows over decode rows, isolates the largest non-dense-only row
    # when decode fails, and fails on strike 2; plain PagePoolOutOfMemoryError
    # stays on the standard tick_guard OOM path without marking dense-only.
    on_oom_calls: list[int] = []
    monkeypatch.setattr(
        _policy, "on_oom", lambda _g: on_oom_calls.append(1) or 0
    )

    class _FakeGenBatch:
        def __init__(self, uids):
            self.uids = list(uids)
            self._all_uids = list(uids)
            self.prompt_cache = []

        def __len__(self):
            return len(self.uids)

        def filter(self, keep):
            self.uids = [self.uids[i] for i in keep]
            self._all_uids = list(self.uids)

    def _make_gen(decode_uids, prefill_uids=None):
        gb = _FakeGenBatch(decode_uids)
        pb = (
            types.SimpleNamespace(
                uids=list(prefill_uids),
                prompt_cache=[],
                _release_apc_meta_blocks=lambda: None,
            )
            if prefill_uids is not None
            else None
        )

        def _remove(uid):
            if uid not in gb.uids:
                return False
            gb.filter([i for i, u in enumerate(gb.uids) if u != uid])
            return True

        return types.SimpleNamespace(
            kv_pool=None,
            model=None,
            apc_manager=None,
            _generation_batch=gb,
            _prompt_batch=pb,
            _unprocessed_sequences=[],
            remove=_remove,
            _kq_empty_generation_batch=lambda: gb.filter([]),
        )

    # 5a. Prefill + decode broken on capacity limit -> marks prefill uid (202)
    # dense-only rather than decode uid (201), skips global on_oom (pool
    # already evicted its own idle pages), and keeps st.rebuilt empty.
    gen_pd = _make_gen([201], prefill_uids=[202])
    st_pd = _tg._state(gen_pd)
    st_pd.ledger[201] = _tg._Row([1] * 120, 32, None, None, None)
    st_pd.ledger[202] = _tg._Row([2] * 32, 32, None, None, None)
    err_pd = PagePoolCapacityLimitError("exhausted 16 extents")
    _tg.mark_broken(err_pd, [201])
    _tg.mark_prefill_broken(err_pd, [202])
    on_oom_calls.clear()
    _tg._contain(gen_pd, st_pd, err_pd)
    assert len(on_oom_calls) == 0
    assert gen_pd._kq_dense_only_uids == {202}
    assert st_pd.rebuilt == set()
    assert st_pd.fail_streak == 0
    assert sorted(q[0] for q in gen_pd._unprocessed_sequences) == [201, 202]

    # 5b. Unmarked decode capacity limit -> isolates largest live row (101),
    # leaves 102 running paged; repeat strike 2 on already dense-only 101 fails it.
    gen_dec = _make_gen([101, 102])
    st_dec = _tg._state(gen_dec)
    st_dec.ledger[101] = _tg._Row([1] * 120, 32, None, None, None)
    st_dec.ledger[102] = _tg._Row([2] * 32, 32, None, None, None)
    _tg._contain(gen_dec, st_dec, PagePoolCapacityLimitError("16 extents"))
    assert gen_dec._kq_dense_only_uids == {101}
    assert gen_dec._generation_batch.uids == [102]
    assert [q[0] for q in gen_dec._unprocessed_sequences] == [101]
    assert st_dec.rebuilt == set()
    assert st_dec.fail_streak == 0

    failed_cap: list[int] = []
    monkeypatch.setattr(
        _tg, "_row_failed_callbacks", [lambda u, _info: failed_cap.append(u)]
    )
    gen_dec._generation_batch.uids = [101]
    gen_dec._generation_batch._all_uids = [101]
    _tg._contain(gen_dec, st_dec, PagePoolCapacityLimitError("16 extents"))
    assert failed_cap == [101]
    assert 101 not in gen_dec._kq_dense_only_uids

    # 5c. Plain PagePoolOutOfMemoryError (real Metal OOM) runs on_oom and never
    # marks _kq_dense_only_uids; strike 1 keeps batch for retry and strike 2
    # rebuilds victim 101 on st.rebuilt.
    gen_real = _make_gen([101, 102])
    st_real = _tg._state(gen_real)
    st_real.ledger[101] = _tg._Row([1] * 120, 32, None, None, None)
    st_real.ledger[102] = _tg._Row([2] * 32, 32, None, None, None)
    on_oom_calls.clear()
    _tg._contain(gen_real, st_real, PagePoolOutOfMemoryError("metal OOM"))
    assert len(on_oom_calls) == 1
    assert not getattr(gen_real, "_kq_dense_only_uids", None)
    assert st_real.fail_streak == 1
    assert gen_real._generation_batch.uids == [101, 102]
    _tg._contain(gen_real, st_real, PagePoolOutOfMemoryError("metal OOM"))
    assert not getattr(gen_real, "_kq_dense_only_uids", None)
    assert 101 in st_real.rebuilt
    assert gen_real._generation_batch.uids == [102]

    # 6. paged_no_grow preserves PagePoolCapacityLimitError, and
    # kvarn_batch_row stamps _kq_force_dense and releases its lease cleanly.
    dp_ng = _make_pool_for("kv", num_layers=1)
    try:
        s_ng = dp_ng._kq.KVStream(2, 32, 1, mx.float16)
        dp_ng.bind_layer(0, [s_ng, s_ng])
        ls_ng = dp_ng.create_lease()
        c_ng = PagedKVCache.create(dp_ng, ls_ng, 0)

        def _raise_cap(*_a, **_kw):
            raise PagePoolCapacityLimitError("table rows full")

        monkeypatch.setattr(dp_ng, "admit_lease", _raise_cap)
        ls_ng.no_grow = 1
        with pytest.raises(PagePoolCapacityLimitError, match="paged_no_grow"):
            c_ng.update_and_fetch(
                mx.ones((1, 2, 4, 32), dtype=mx.float16),
                mx.ones((1, 2, 4, 32), dtype=mx.float16),
            )
        ls_ng.no_grow = 0
        release_prompt_cache([c_ng])
        dp_ng.drain()
        assert dp_ng.pool_unclosed_leases == 0
    finally:
        dp_ng.close()

    if kq_has_paged_kvarn_ops():
        kp_cap = _make_pool_for("kvarn", num_layers=1)
        try:
            from gmlx.cache.kvarn_cache import (
                BatchKVarNKVCache,
                KVarNKVCache,
                kvarn_batch_row,
            )

            pk_seed = PagedKVarNKVCache.create(
                kp_cap, kp_cap.create_lease(), 0, k_bits=6, v_bits=6, tail_tokens=128
            )
            pbk_cap = PagedBatchKVarNKVCache.merge([pk_seed])

            def _raise_cap_k(*_a, **_kw):
                raise PagePoolCapacityLimitError("16 extents full")

            monkeypatch.setattr(
                PagedKVarNKVCache, "restore_dense_kvarn", _raise_cap_k
            )
            out_cap = kvarn_batch_row(
                pbk_cap, KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
            )
            assert type(out_cap) is BatchKVarNKVCache
            assert getattr(out_cap, "_kq_force_dense", False) is True
            release_prompt_cache([pbk_cap])
            kp_cap.drain()
            assert kp_cap.pool_unclosed_leases == 0
        finally:
            kp_cap.close()
