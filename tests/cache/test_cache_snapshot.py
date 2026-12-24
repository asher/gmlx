"""CPU tests for row_snapshot / retirement_store (owned MTP APC retirement).

row_snapshot must be the round-trip inverse of the batch cache classes' merge():
merge([snap_0, .., snap_{B-1}]) reconstructs the batched cache (modulo
left-padding), so a per-row snapshot restores a single-row decode faithfully.
retirement_store must round-trip through a real APCManager's exact tier.

Model-free; run with KQUANT_FORCE_CPU=1 to stay off the GPU.
"""

import mlx.core as mx
import pytest

from gmlx.cache import kv_cache as _cache
from gmlx.cache.snapshot import (
    retirement_store,
    row_snapshot,
)

# Runtime-origin cache classes: these fixtures stand in for caches the
# mlx-vlm generate stack builds, which are vlm-origin.
ArraysCache = _cache.ArraysCache
BatchKVCache = _cache.BatchKVCache
BatchRotatingKVCache = _cache.BatchRotatingKVCache
CacheList = _cache.CacheList
KVCache = _cache.KVCache
RotatingKVCache = _cache.RotatingKVCache

H, D = 2, 8  # kv heads, head dim -- small, deterministic


def _kv_row(length, salt):
    """A single-row KVCache holding `length` distinct known tokens."""
    c = KVCache()
    keys = (mx.arange(length * H * D).reshape(1, H, length, D) + salt).astype(
        mx.float32)
    values = keys + 1000.0
    c.update_and_fetch(keys, values)
    mx.eval(c.keys, c.values)
    return c


def _rot_row(max_size, length, salt, single_step=True):
    """A single-row RotatingKVCache fed `length` tokens (wraps if > max_size)."""
    c = RotatingKVCache(max_size)
    if single_step:
        for t in range(length):
            k = (mx.arange(H * D).reshape(1, H, 1, D) + salt + t * 7).astype(
                mx.float32)
            c.update_and_fetch(k, k + 1000.0)
    else:
        k = (mx.arange(length * H * D).reshape(1, H, length, D) + salt).astype(
            mx.float32)
        c.update_and_fetch(k, k + 1000.0)
    mx.eval(c.keys, c.values)
    return c


def _arrays_row(salt):
    """A single-row ArraysCache with one recurrent state tensor."""
    c = ArraysCache(1)
    c[0] = (mx.arange(1 * H * D).reshape(1, H, D) + salt).astype(mx.float32)
    mx.eval(c[0])
    return c


# --------------------------------------------------------------------------
# row_snapshot: inverse of merge
# --------------------------------------------------------------------------

def test_row_snapshot_batch_kv_merge_inverse():
    rows = [_kv_row(5, 0), _kv_row(2, 100), _kv_row(7, 200)]
    merged = BatchKVCache.merge(rows)
    mx.eval(merged.keys, merged.values)
    for i, orig in enumerate(rows):
        snap = row_snapshot([merged], i)
        assert snap is not None
        s = snap[0]
        assert s.offset == orig.offset, i
        assert s.keys.shape[2] == orig.offset, i
        assert mx.array_equal(s.keys, orig.keys[..., : orig.offset, :]), i
        assert mx.array_equal(s.values, orig.values[..., : orig.offset, :]), i


def test_row_snapshot_batch_rotating_unwrapped_inverse():
    # length < max_size -> no rotation; content recovered exactly.
    rows = [_rot_row(64, 5, 0), _rot_row(64, 3, 100)]
    merged = BatchRotatingKVCache.merge(rows)
    mx.eval(merged.keys, merged.values)
    for i, orig in enumerate(rows):
        snap = row_snapshot([merged], i)
        assert snap is not None
        s = snap[0]
        assert s.offset == orig.offset, i
        assert s.keys.shape[2] == orig.size(), i
        assert mx.array_equal(
            s.keys, orig._temporal_order(orig.keys)[..., -orig.size():, :]), i


def test_row_snapshot_batch_rotating_wrapped_window():
    # length > max_size: the retained window is what sliding attention re-reads.
    max_size = 8
    rows = [_rot_row(max_size, 20, 0), _rot_row(max_size, 12, 100)]
    merged = BatchRotatingKVCache.merge(rows)
    mx.eval(merged.keys, merged.values)
    for i, orig in enumerate(rows):
        snap = row_snapshot([merged], i)
        assert snap is not None
        s = snap[0]
        # true position preserved; window bounded by max_size
        assert s.offset == orig.offset, i
        assert s.keys.shape[2] == orig.size() == max_size, i


def test_row_snapshot_arrays_merge_inverse():
    rows = [_arrays_row(0), _arrays_row(100), _arrays_row(200)]
    merged = ArraysCache.merge(rows)
    mx.eval(*[c for c in merged.cache if c is not None])
    for i, orig in enumerate(rows):
        snap = row_snapshot([merged], i)
        assert snap is not None
        assert mx.array_equal(snap[0][0], orig[0]), i


def test_row_snapshot_cachelist_hybrid():
    # A hybrid layer stack: one attention row + one recurrent row per request.
    kv_rows = [_kv_row(4, 0), _kv_row(6, 100)]
    ar_rows = [_arrays_row(10), _arrays_row(110)]
    lists = [CacheList(kv_rows[i], ar_rows[i]) for i in range(2)]
    merged = CacheList.merge(lists)
    for i in range(2):
        snap = row_snapshot([merged], i)
        assert snap is not None
        cl = snap[0]
        assert mx.array_equal(cl.caches[0].keys, kv_rows[i].keys[
            ..., : kv_rows[i].offset, :]), i
        assert mx.array_equal(cl.caches[1][0], ar_rows[i][0]), i


def test_row_snapshot_empty_row_returns_none():
    # A row with no content (offset 0) must not be stored.
    empty = _kv_row(0, 0) if False else KVCache()  # keys stays None
    full = _kv_row(3, 0)
    merged = BatchKVCache.merge([empty, full])
    mx.eval(merged.keys, merged.values)
    assert row_snapshot([merged], 0) is None
    assert row_snapshot([merged], 1) is not None


def test_row_snapshot_single_row_clone_is_decoupled():
    # B=1 caches have no extract(); row_snapshot must clone, not alias.
    c = _kv_row(4, 0)
    snap = row_snapshot([c], 0)
    assert snap is not None
    before = snap[0].keys
    # mutate the live cache; the snapshot must not change
    c.update_and_fetch(
        mx.ones((1, H, 1, D), dtype=mx.float32),
        mx.ones((1, H, 1, D), dtype=mx.float32))
    mx.eval(c.keys, before)
    assert snap[0].keys.shape[2] == 4
    assert mx.array_equal(snap[0].keys, before)


def test_row_snapshot_empty_cache_list_input():
    assert row_snapshot([], 0) is None


def test_row_snapshot_single_row_rotating_wrapped_faithful():
    # B=1 rot caches route through _clone_row_faithful: exact-tier stores
    # are same-stream resumes (next turn of the same conversation), so
    # the ring copies bitwise (buffer order and _idx preserved), never
    # the canonical temporal reorder. Reordering holds the same window
    # but permutes fp16 summation order, which MoE routing amplifies
    # into visible logit swings on the restored arm.
    max_size = 8
    c = _rot_row(max_size, 20, 0)
    snap = row_snapshot([c], 0)
    assert snap is not None
    s = snap[0]
    assert type(s) is RotatingKVCache
    assert s.offset == 20
    assert s._idx == c._idx
    assert s.keys.shape == c.keys.shape
    assert mx.array_equal(s.keys, c.keys).item()
    assert mx.array_equal(s.values, c.values).item()


def test_row_snapshot_buffered_rotating_clones_the_window():
    # The spec path swaps rot layers to BufferedRotatingKVCache, a linear
    # temporal buffer with rollback slack. Its canonical window is also its
    # faithful state, so the exact tier stores it as the plain
    # RotatingKVCache a restore expects (offset kept, trailing window,
    # ring pointer at the end) instead of declining the whole row.
    Buffered = getattr(_cache, "BufferedRotatingKVCache", None)
    if Buffered is None:
        pytest.skip("no BufferedRotatingKVCache in the runtime cache module")
    src = _rot_row(8, 20, 0)
    buffered = Buffered.from_cache(src, buffer_size=4)
    for t in range(20, 23):                       # grow past from_cache
        k = (mx.arange(H * D).reshape(1, H, 1, D) + t * 7).astype(mx.float32)
        buffered.update_and_fetch(k, k + 1000.0)
    snap = row_snapshot([_kv_row(4, 0), buffered], 0)
    assert snap is not None
    s = snap[1]
    assert isinstance(s, RotatingKVCache) and not isinstance(s, Buffered)
    assert s.offset == buffered.offset == 23
    assert s._idx == 8 and s.keys.shape[2] == 8
    idx = buffered._idx
    assert mx.array_equal(s.keys, buffered.keys[..., idx - 8:idx, :]).item()
    assert mx.array_equal(s.values, buffered.values[..., idx - 8:idx, :]).item()
    # the round-trip: an exact store keyed on the row's tokens succeeds
    mgr = _manager()
    try:
        seq = list(range(1, 24))
        assert retirement_store(mgr, "exact", seq, [_kv_row(23, 0), buffered]) == 23
    finally:
        mgr.close()


# --------------------------------------------------------------------------
# retirement_store: round-trip through a real APCManager exact tier
# --------------------------------------------------------------------------

def _manager():
    from gmlx._vendor.mlx_vlm.apc import APCManager
    m = APCManager(num_blocks=256, block_size=16)
    # 0.6.15 declines exact stores under APC_EXACT_MIN_TOKENS (default 16);
    # these tests use short sequences on purpose.
    m.exact_cache_min_tokens = 1
    return m


def test_retirement_store_exact_round_trip():
    mgr = _manager()
    try:
        seq = list(range(1, 40))  # >= 2 tokens
        cache = [_kv_row(len(seq), 0), _kv_row(len(seq), 50)]
        ok = retirement_store(mgr, "exact", seq, cache)
        assert ok == len(seq)
        snap, prefix_len = mgr.lookup_exact_cache(seq + [999])
        assert prefix_len == len(seq)
        assert snap is not None and len(snap) == 2
        # restored buffer is padded to capacity; compare the valid window
        assert snap[0].offset == cache[0].offset
        assert mx.array_equal(
            snap[0].keys[..., : snap[0].offset, :],
            cache[0].keys[..., : cache[0].offset, :])
    finally:
        mgr.close()


def test_retirement_store_batched_row_exact():
    mgr = _manager()
    try:
        seq = list(range(1, 20))
        rows = [_kv_row(len(seq), 0), _kv_row(len(seq), 500)]
        merged = BatchKVCache.merge(rows)
        mx.eval(merged.keys, merged.values)
        assert retirement_store(mgr, "exact", seq, [merged], row=1) == len(seq)
        snap, prefix_len = mgr.lookup_exact_cache(seq + [7])
        assert prefix_len == len(seq)
        assert snap[0].offset == rows[1].offset
        assert mx.array_equal(
            snap[0].keys[..., : snap[0].offset, :],
            rows[1].keys[..., : rows[1].offset, :])
    finally:
        mgr.close()


_XH, _XL, _XD, _XLAYERS = 8, 200, 64, 4   # 400 KB per K or V array
_XW = 64                                   # a sliding layer's window


def _x_row(salt):
    c = KVCache()
    k = mx.random.normal((1, _XH, _XL, _XD), key=mx.random.key(salt))
    c.update_and_fetch(k, k + 1.0)
    mx.eval(c.keys, c.values)
    return c


def _x_rot(salt):
    c = RotatingKVCache(_XW)
    k = mx.random.normal((1, _XH, _XL, _XD), key=mx.random.key(salt))
    c.update_and_fetch(k, k + 1.0)
    mx.eval(c.keys, c.values)
    return c


def _x_window(c, name):
    """The tokens a stored row keeps of ``c``: a sliding layer's window in
    temporal order, else every token."""
    a = getattr(c, name)
    if isinstance(c, RotatingKVCache):
        return c._temporal_order(a)[..., -c.size():, :]
    return a[..., :c.offset, :]


@pytest.mark.parametrize("kind",
                         ["single row", "batch row", "truncated", "rotating"])
def test_an_exact_retirement_copies_the_row_once_after_the_room(
        kind, monkeypatch):
    """An exact retirement holds one copy of the row, made after the store
    makes room: the tier's entries plus that copy stay within memory_max,
    and the tier keeps the entries it kept before. The rotating row puts a
    sliding layer beside the KV layers, as Gemma-style models do."""
    from gmlx._vendor.mlx_vlm.apc import _cache_nbytes

    row = 1 if kind in ("batch row", "rotating") else 0
    make = [_x_row] * _XLAYERS
    if kind == "rotating":
        make[-1] = _x_rot
    rows = [mk(10 * i) for i, mk in enumerate(make)]
    live = rows
    if row:
        live = [(BatchRotatingKVCache if mk is _x_rot else BatchKVCache)
                .merge([mk(10 * i + 1), r])
                for i, (mk, r) in enumerate(zip(make, rows))]
        mx.eval(*[a for c in live for a in (c.keys, c.values)])
    max_len = _XL // 2 if kind == "truncated" else None
    n = max_len or _XL
    entry = sum(2 * _XH * (_XW if mk is _x_rot else n) * _XD * 4
                for mk in make)
    mgr = _manager()
    mgr._exact_cache_max = 3
    mgr.memory_reserve_bytes = 0
    mgr.memory_max_bytes = entry * 5 // 2      # room for two and a half
    try:
        mx.synchronize()
        floor = mx.get_active_memory()         # the live row, empty tier
        for first in (1000, 2000):
            assert retirement_store(mgr, "exact", range(first, first + _XL),
                                    live, row=row, max_len=max_len) == n
        real_eval, evals = mx.eval, []

        def spy(*a, **k):
            held = sum(_cache_nbytes(e.prompt_cache)
                       for e in mgr._exact_cache.values())
            mx.synchronize()
            before = mx.get_active_memory()
            out = real_eval(*a, **k)
            mx.synchronize()
            evals.append((mx.get_active_memory() - before, held))
            return out

        monkeypatch.setattr(mx, "eval", spy)
        mx.synchronize()
        mx.reset_peak_memory()
        assert retirement_store(mgr, "exact", range(3000, 3000 + _XL), live,
                                row=row, max_len=max_len) == n
        mx.synchronize()
        peak = mx.get_peak_memory() - floor
        monkeypatch.undo()
        copies = [(got, held) for got, held in evals if got > entry // 2]
        assert len(copies) == 1 and copies[0][0] < entry * 3 // 2, evals
        assert copies[0][1] + entry <= mgr.memory_max_bytes
        assert peak <= mgr.memory_max_bytes, (peak, entry)
        kept = list(mgr._exact_cache.values())
        assert [e.token_ids[0] for e in kept] == [2000, 3000]
        assert _cache_nbytes(kept[-1].prompt_cache) == entry
        for got, want in zip(kept[-1].prompt_cache, rows):
            assert got.offset == n
            for name in ("keys", "values"):
                w = _x_window(want, name)[..., :n, :]
                g = getattr(got, name)[..., :w.shape[2], :]
                assert mx.array_equal(g, w).item(), name
    finally:
        mgr.close()


def test_a_failed_exact_retirement_copy_drains_before_the_store_declines(
        monkeypatch):
    """The copy an exact retirement makes reads the live batch cache, whose
    other rows outlive a failure there: the failed copy drains through the
    eval guard before the retirement declines, and the row stays whole."""
    import gmlx.eval_guard as eg

    seq = list(range(1, 20))
    merged = BatchKVCache.merge([_kv_row(len(seq), 0), _kv_row(len(seq), 500)])
    mx.eval(merged.keys, merged.values)
    drained = []

    def fail(*a, **k):
        raise RuntimeError("[metal::malloc] simulated")

    mgr = _manager()
    try:
        monkeypatch.delenv("GMLX_EVAL_GUARD", raising=False)
        monkeypatch.setattr(eg, "_drain", drained.append)
        monkeypatch.setattr(mx, "eval", fail)
        assert retirement_store(mgr, "exact", seq, [merged], row=1) == 0
        monkeypatch.undo()
        assert drained == ["exact-retirement"]
        snap, prefix_len = mgr.lookup_exact_cache(seq + [7])
        assert prefix_len == 0 and snap is None
        assert retirement_store(mgr, "exact", seq, [merged], row=1) == len(seq)
    finally:
        mgr.close()


def test_retirement_store_guards():
    mgr = _manager()
    try:
        cache = [_kv_row(4, 0)]
        assert retirement_store(None, "exact", [1, 2, 3], cache) == 0
        assert retirement_store(mgr, "exact", [1], cache) == 0
        assert retirement_store(mgr, "exact", None, cache) == 0
    finally:
        mgr.close()


def test_retirement_store_incomplete_snapshot_skipped():
    mgr = _manager()
    try:
        seq = list(range(1, 10))
        merged = BatchKVCache.merge([KVCache(), _kv_row(len(seq), 0)])
        mx.eval(merged.keys, merged.values)
        # row 0 has no content -> store must decline, not raise
        assert retirement_store(mgr, "exact", seq, [merged], row=0) == 0
        snap, prefix_len = mgr.lookup_exact_cache(seq + [1])
        assert prefix_len == 0 and snap is None
    finally:
        mgr.close()


# --------------------------------------------------------------------------
# _retire_b1: the owned B=1 finish-seam wiring (offset guard, stash consume)
# --------------------------------------------------------------------------

# The retire context is stashed on the request's FIRST CACHE ENTRY (not the
# model: lazy generator close races with the next request's prefill), then
# popped into a generator local BEFORE target-cache buffering can swap
# rotating entries out from under the attr.

def _fake_model(manager):
    import types
    m = types.SimpleNamespace()
    m._kq_apc_manager = manager
    return m


def _ctx(full_ids):
    return {"full_ids": full_ids, "extra_hash": 0, "mode": "exact"}


def test_pop_retire_ctx_detaches_from_first_entry():
    from gmlx.spec.speculative import _pop_retire_ctx
    cache = [_kv_row(4, 0)]
    cache[0]._kq_apc_retire = _ctx([1, 2])
    ctx = _pop_retire_ctx(cache)
    assert ctx == _ctx([1, 2])
    assert cache[0]._kq_apc_retire is None  # consumed
    # the popped ctx survives the entry being swapped out (the
    # BufferedRotatingKVCache replacement scenario on rotating archs)
    cache[0] = _kv_row(4, 99)
    assert ctx["full_ids"] == [1, 2]
    # no stash / empty list -> None
    assert _pop_retire_ctx(cache) is None
    assert _pop_retire_ctx([]) is None


def test_retire_b1_stores_on_offset_match():
    from gmlx.spec.speculative import _retire_b1
    mgr = _manager()
    try:
        full_ids = list(range(1, 10))
        generated = [50, 51, 52]  # includes the first bonus as generated[0]
        seq = full_ids + generated
        cache = [_kv_row(len(seq), 0)]  # offset == len(seq): clean
        _retire_b1(_fake_model(mgr), cache, generated, _ctx(full_ids))
        snap, prefix_len = mgr.lookup_exact_cache(seq + [7])
        assert prefix_len == len(seq)
        assert snap is not None
    finally:
        mgr.close()


def test_retire_b1_pending_token_stores_all_but_last():
    # Round-boundary invariant: the newest sampled token's KV pends the next
    # verify, so offset == len(seq) - 1 is a clean finish -> store seq[:-1].
    from gmlx.spec.speculative import _retire_b1
    mgr = _manager()
    try:
        full_ids = list(range(1, 10))
        generated = [50, 51, 52]
        seq = full_ids + generated
        cache = [_kv_row(len(seq) - 1, 0)]
        _retire_b1(_fake_model(mgr), cache, generated, _ctx(full_ids))
        snap, prefix_len = mgr.lookup_exact_cache(seq)
        assert prefix_len == len(seq) - 1
        assert snap is not None
    finally:
        mgr.close()


def test_retire_b1_skips_on_offset_mismatch():
    from gmlx.spec.speculative import _retire_b1
    mgr = _manager()
    try:
        full_ids = list(range(1, 10))
        generated = [50, 51, 52]
        seq = full_ids + generated
        # MORE than len(seq) (stale rejected-draft KV tail) and more than one
        # short (hidden trim) must both skip; only len(seq)/len(seq)-1 store.
        for bad_len in (len(seq) + 4, len(seq) - 2):
            cache = [_kv_row(bad_len, 0)]
            _retire_b1(_fake_model(mgr), cache, generated, _ctx(full_ids))
            snap, prefix_len = mgr.lookup_exact_cache(seq + [7])
            assert prefix_len == 0 and snap is None  # nothing stored
    finally:
        mgr.close()


@pytest.mark.parametrize("shorter", [False, True])
def test_retire_b1_sidecar_only_beside_a_full_length_record(monkeypatch,
                                                           shorter):
    """A ckpt retirement can store a grid prefix or an older decode
    snapshot. The drafter sidecar keys the full sequence, so it is stored
    only when the target record covers it too."""
    import types

    import gmlx.cache.snapshot as cs
    from gmlx.spec.speculative import _retire_b1
    full_ids = list(range(1, 10))
    generated = [50, 51, 52]
    seq = full_ids + generated
    keyed = []
    monkeypatch.setenv("GMLX_APC_RETIRE_LCP", "0")
    monkeypatch.setattr(cs, "retirement_store",
                        lambda *a, **k: len(seq) - 4 if shorter else len(seq))
    monkeypatch.setattr(cs, "drafter_sidecar_store",
                        lambda man, drafter, ids, n, h: keyed.append(n) or True)
    _retire_b1(_fake_model(object()), [_kv_row(len(seq), 0)], generated,
               {"full_ids": full_ids, "extra_hash": 0, "mode": "ckpt"},
               drafter=types.SimpleNamespace(_kq_head_covered=True))
    assert keyed == ([] if shorter else [len(seq)])


def test_retire_b1_noop_without_manager_or_context():
    from gmlx.spec.speculative import _retire_b1
    cache = [_kv_row(6, 0)]
    # no retire context
    mgr = _manager()
    try:
        _retire_b1(_fake_model(mgr), cache, [1, 2, 3], None)  # must not raise
    finally:
        mgr.close()
    # retire context present but manager None
    _retire_b1(_fake_model(None), cache, [3], _ctx([1, 2]))
    # empty cache list with a context: offset 0 mismatch, no-op
    _retire_b1(_fake_model(None), [], [3], _ctx([1, 2]))


# --------------------------------------------------------------------------
# _retire_batch_row: the B>1 finish-seam wiring (block mode only)
# --------------------------------------------------------------------------


def test_retire_batch_row_block_mode_harvests():
    from gmlx.spec.speculative import _retire_batch_row
    mgr = _manager()
    try:
        block = 16
        full_ids = list(range(1, 40))
        gen_row = [100 + i for i in range(30)]
        seq = full_ids + gen_row
        position = len(seq) - 1  # round-boundary invariant
        rows = [_kv_row(position, 0), _kv_row(position, 500)]
        merged = BatchKVCache.merge(rows)
        mx.eval(merged.keys, merged.values)
        ctx = {"full_ids": full_ids, "extra_hash": 0, "mode": "block"}
        _retire_batch_row(_fake_model(mgr), [merged], 1, ctx, gen_row,
                          position)
        # full blocks of the stored prefix are now in the pool
        n_blocks = (len(seq) - 1) // block
        blocks, matched = mgr.lookup_prefix(seq, extra_hash=0)
        try:
            assert matched == n_blocks * block
        finally:
            if blocks:
                mgr.release(blocks)
    finally:
        mgr.close()


def test_retire_batch_row_exact_mode_stores_the_row(monkeypatch):
    # Exact-mode retirement of a batch row (DeepSeek-V4-class stacks under
    # a drafter): the round-boundary state (position == len(seq) - 1, the
    # newest token's KV pending) stores everything but that token; a
    # position that disagrees with the token count stores nothing.
    from gmlx.spec.speculative import _retire_batch_row
    monkeypatch.setenv("GMLX_APC_RETIRE_LCP", "0")
    mgr = _manager()
    try:
        full_ids = list(range(1, 20))
        gen_row = [50, 51, 52]
        seq = full_ids + gen_row
        cache = [_kv_row(len(seq) - 1, 0)]
        ctx = {"full_ids": full_ids, "extra_hash": 0, "mode": "exact"}
        _retire_batch_row(_fake_model(mgr), cache, 0, ctx, gen_row,
                          len(seq) - 1)
        snap, prefix_len = mgr.lookup_exact_cache(seq)
        assert prefix_len == len(seq) - 1 and snap is not None
        # stale tail: the row's KV covers neither len(seq) nor len(seq) - 1
        mgr2 = _manager()
        try:
            _retire_batch_row(_fake_model(mgr2), [_kv_row(len(seq) - 3, 0)],
                              0, dict(ctx), gen_row, len(seq) - 3)
            snap, prefix_len = mgr2.lookup_exact_cache(seq)
            assert prefix_len == 0 and snap is None
        finally:
            mgr2.close()
    finally:
        mgr.close()


def test_row_kv_len_reads_per_row_offsets():
    from gmlx._vendor.mlx_vlm.models.cache import BatchKVCache
    from gmlx.cache.snapshot import row_kv_len
    batch = BatchKVCache.merge([_kv_row(5, 0), _kv_row(3, 1)])
    assert row_kv_len([batch], 0) == 5
    assert row_kv_len([batch], 1) == 3
    assert row_kv_len([_kv_row(7, 0)], 0) == 7
    assert row_kv_len([], 0) is None


def test_retire_batch_row_exact_keys_on_the_row_kv(monkeypatch):
    # position lags the cache by the verify input: the row holds len(seq)
    # tokens of KV, so the whole sequence is the key (not seq[:-1]).
    from gmlx.spec.speculative import _retire_batch_row
    monkeypatch.setenv("GMLX_APC_RETIRE_LCP", "0")
    mgr = _manager()
    try:
        full_ids = list(range(1, 20))
        gen_row = [50, 51, 52]
        seq = full_ids + gen_row
        ctx = {"full_ids": full_ids, "extra_hash": 0, "mode": "exact"}
        _retire_batch_row(_fake_model(mgr), [_kv_row(len(seq), 0)], 0, ctx,
                          gen_row, len(seq) - 1)
        snap, prefix_len = mgr.lookup_exact_cache(seq + [99])
        assert prefix_len == len(seq) and snap is not None
    finally:
        mgr.close()


def test_retirement_store_exact_refuses_a_row_that_does_not_cover_the_key():
    # The row holds 10 tokens of KV; a 12-token key must not be stored.
    mgr = _manager()
    try:
        assert retirement_store(mgr, "exact", list(range(12)), [_kv_row(10, 0)]) == 0
        assert retirement_store(mgr, "exact", list(range(10)), [_kv_row(10, 0)]) == 10
    finally:
        mgr.close()


def test_retire_batch_row_short_position_skips():
    from gmlx.spec.speculative import _retire_batch_row
    mgr = _manager()
    try:
        full_ids = list(range(1, 40))
        gen_row = [50, 51, 52]
        seq = full_ids + gen_row
        cache = [_kv_row(20, 0)]
        ctx = {"full_ids": full_ids, "extra_hash": 0, "mode": "block"}
        # position lags the token count (hidden trim): must skip, not store
        _retire_batch_row(_fake_model(mgr), cache, 0, ctx, gen_row, 20)
        blocks, matched = mgr.lookup_prefix(seq, extra_hash=0)
        try:
            assert matched == 0
        finally:
            if blocks:
                mgr.release(blocks)
    finally:
        mgr.close()


# --------------------------------------------------------------------------
# drafter-KV sidecar: store/lookup round-trip, exact-length gate, salt
# isolation, coverage guards
# --------------------------------------------------------------------------

from gmlx.cache.snapshot import (  # noqa: E402
    drafter_sidecar_lookup,
    drafter_sidecar_store,
)


class _FakeDrafter:
    supports_kv_sidecar = True

    def __init__(self, caches):
        self._caches = list(caches)

    def export_kv(self):
        return self._caches

    def restore_kv(self, caches):
        self._caches = list(caches)


@pytest.mark.parametrize("kind", ["plain", "one-row-batch", "left-padded"])
def test_sidecar_store_lookup_round_trip(kind):
    from gmlx.cache.snapshot import _sidecar_index

    mgr = _manager()
    try:
        ids = list(range(1, 13))  # 12 prompt tokens
        plain = _kv_row(12, 0)  # head offset == prompt len
        if kind == "plain":
            head = plain
        elif kind == "one-row-batch":
            head = BatchKVCache.merge([plain])
        else:
            # A 1-row BatchKVCache with 4 leading left-pad columns before the
            # 12 real tokens (offset == 12, _idx == 16).
            head = BatchKVCache([4])
            pad = mx.zeros((1, H, 4, D), dtype=mx.float32)
            head.update_and_fetch(
                mx.concatenate([pad, plain.keys[..., :12, :]], axis=2),
                mx.concatenate([pad, plain.values[..., :12, :]], axis=2),
            )
            mx.eval(head.keys, head.values)
            assert int(head.left_padding[0].item()) == 4
        drafter = _FakeDrafter([head])
        assert drafter_sidecar_store(mgr, drafter, ids, 10, extra_hash=0)
        # continuation prompt hits at exactly the stored prefix
        cont = ids + [200, 201, 202]
        side = drafter_sidecar_lookup(mgr, cont, 10, extra_hash=0)
        assert side is not None and len(side) == 1
        assert side[0].offset == 10  # stored prefix
        assert mx.array_equal(side[0].keys, plain.keys[..., :10, :])
        assert mx.array_equal(side[0].values, plain.values[..., :10, :])
        # The index holds only the rows stored, not the full head buffer.
        (held,) = _sidecar_index(mgr).values()
        assert held[0].keys.shape[2] == 10
        assert held[0].values.shape[2] == 10
        # Live drafter cache untouched by the store.
        assert int(head.offset) == 12 and head.keys.shape[2] >= 12
        # Storing all 12 rows (excess == 0) also stores exact 12-row buffers.
        assert drafter_sidecar_store(mgr, drafter, ids, 12, extra_hash=0)
        side_full = drafter_sidecar_lookup(mgr, cont, 12, extra_hash=0)
        assert side_full is not None and side_full[0].offset == 12
        assert mx.array_equal(side_full[0].keys, plain.keys[..., :12, :])
        assert mx.array_equal(side_full[0].values, plain.values[..., :12, :])
        assert side_full[0].keys.shape[2] == 12
        assert side_full[0].values.shape[2] == 12
    finally:
        mgr.close()


def test_sidecar_lookup_exact_length_gate():
    # A near-miss sidecar is worse than a cold start (positional hole), so
    # only an exact-length match may be returned.
    mgr = _manager()
    try:
        ids = list(range(1, 13))
        drafter = _FakeDrafter([_kv_row(12, 0)])
        assert drafter_sidecar_store(mgr, drafter, ids, 10, extra_hash=0)
        cont = ids + [200, 201]
        assert drafter_sidecar_lookup(mgr, cont, 9, extra_hash=0) is None
        assert drafter_sidecar_lookup(mgr, cont, 11, extra_hash=0) is None
        assert drafter_sidecar_lookup(mgr, cont, 10, extra_hash=0) is not None
    finally:
        mgr.close()


def test_sidecar_salt_isolation():
    # Sidecar entries must never surface as real full-cache exact entries,
    # and a real entry must never satisfy a sidecar probe.
    mgr = _manager()
    try:
        ids = list(range(1, 13))
        drafter = _FakeDrafter([_kv_row(12, 0)])
        assert drafter_sidecar_store(mgr, drafter, ids, 10, extra_hash=0)
        snap, plen = mgr.lookup_exact_cache(ids + [7], extra_hash=0)
        assert plen == 0 and snap is None  # unsalted probe misses the sidecar
        assert mgr.store_exact_cache(ids[:11], [_kv_row(11, 500)],
                                     extra_hash=0)
        # real entry at 11 does not satisfy a sidecar probe at 11
        assert drafter_sidecar_lookup(mgr, ids + [7], 11, extra_hash=0) is None
    finally:
        mgr.close()


def test_sidecar_store_does_not_evict_real_exact_entries():
    # THE eviction regression: the manager's exact LRU defaults to 2 slots
    # (APC_EXACT_CACHE_ENTRIES); a request stores 2-3 sidecars, which used to
    # push the multi-GB real entries they accompany out of the LRU and turn
    # every follow-up L1 lookup into a miss. Sidecars live in their own index.
    mgr = _manager()
    try:
        ids = list(range(1, 30))
        assert mgr.store_exact_cache(ids, [_kv_row(len(ids), 0)],
                                     extra_hash=0)
        drafter = _FakeDrafter([_kv_row(len(ids), 100)])
        for store_len in (20, 24, 28):
            assert drafter_sidecar_store(mgr, drafter, ids, store_len)
        snap, plen = mgr.lookup_exact_cache(ids + [99], extra_hash=0)
        assert plen == len(ids) and snap is not None, (
            "sidecar stores evicted the real exact entry")
    finally:
        mgr.close()


def test_sidecar_index_capacity_lru():
    import gmlx.cache.snapshot as cs
    mgr = _manager()
    old = cs._SIDECAR_ENTRIES
    cs._SIDECAR_ENTRIES = 2
    try:
        ids = list(range(1, 31))
        drafter = _FakeDrafter([_kv_row(30, 0)])
        for store_len in (10, 20, 28):
            assert drafter_sidecar_store(mgr, drafter, ids, store_len)
        probe = ids + [99]
        assert drafter_sidecar_lookup(mgr, probe, 10) is None  # oldest out
        assert drafter_sidecar_lookup(mgr, probe, 20) is not None
        assert drafter_sidecar_lookup(mgr, probe, 28) is not None
    finally:
        cs._SIDECAR_ENTRIES = old
        mgr.close()


def test_sidecar_disk_restart(tmp_path):
    # Sidecars persist on the salted disk tier: a fresh manager over the same
    # directory (empty memory index) must serve the sidecar, and the loaded
    # entry must not satisfy an unsalted real-entry probe.
    from gmlx._vendor.mlx_vlm.apc import APCManager, DiskBlockStore

    ids = list(range(1, 25))
    drafter = _FakeDrafter([_kv_row(24, 0)])
    mgr1 = APCManager(num_blocks=64, block_size=16,
                      disk=DiskBlockStore(tmp_path / "apc", namespace="t"))
    mgr1.exact_cache_min_tokens = 1
    try:
        assert drafter_sidecar_store(mgr1, drafter, ids, 20)
    finally:
        mgr1.close()  # joins the disk writer; flushes pending shards

    mgr2 = APCManager(num_blocks=64, block_size=16,
                      disk=DiskBlockStore(tmp_path / "apc", namespace="t"))
    mgr2.exact_cache_min_tokens = 1
    try:
        probe = ids + [99]
        side = drafter_sidecar_lookup(mgr2, probe, 20)
        assert side is not None and side[0].offset == 20
        assert mx.array_equal(side[0].keys[..., :20, :],
                              drafter._caches[0].keys[..., :20, :])
        # exact-length gate holds on the disk path too
        assert drafter_sidecar_lookup(mgr2, probe, 19) is None
        # real-entry probe never sees the salted sidecar shard
        snap, plen = mgr2.lookup_exact_cache(probe, extra_hash=0)
        assert plen == 0 and snap is None
    finally:
        mgr2.close()


# One sidecar of 10 rows: K and V of float32 across H heads of D.
_SIDE_BYTES = 2 * H * 10 * D * 4
_SIDE_IDS = {"a": list(range(1, 13)), "b": list(range(101, 113)),
             "c": list(range(201, 213))}


def _side_keys(mgr):
    from gmlx.cache.snapshot import _sidecar_index
    return [k[0][0] for k in _sidecar_index(mgr)]


@pytest.mark.parametrize("entries, budget, new, kept", [
    (12, 2 * _SIDE_BYTES + _SIDE_BYTES // 2, "c", ["b", "c"]),
    (2, 1 << 30, "c", ["b", "c"]),
    (2, 2 * _SIDE_BYTES + _SIDE_BYTES // 2, "a", ["b", "a"]),
], ids=["bytes-full", "count-full", "same-key"])
def test_a_sidecar_store_materializes_within_the_index_bounds(
        monkeypatch, entries, budget, new, kept):
    """The least recently used sidecars make room before the new one
    materializes, so the index and the copy fit both bounds together. The
    sidecars kept are the ones insert-then-trim kept."""
    import gmlx.cache.snapshot as cs
    from gmlx.cache.snapshot import _caches_nbytes, _sidecar_index

    monkeypatch.setattr(cs, "_SIDECAR_ENTRIES", entries)
    monkeypatch.setattr(cs, "_SIDECAR_BUDGET_BYTES", budget)
    mgr = _manager()
    try:
        for name in ("a", "b"):
            drafter = _FakeDrafter([_kv_row(12, ord(name))])
            assert drafter_sidecar_store(mgr, drafter, _SIDE_IDS[name], 10)
        drafter = _FakeDrafter([_kv_row(12, 7)])
        idx = _sidecar_index(mgr)
        seen = []
        real = mx.eval

        def spy(*arrays):
            seen.append((len(idx), sum(_caches_nbytes(v)
                                       for v in idx.values())))
            real(*arrays)

        monkeypatch.setattr(mx, "eval", spy)
        assert drafter_sidecar_store(mgr, drafter, _SIDE_IDS[new], 10)
        monkeypatch.setattr(mx, "eval", real)
        assert len(seen) == 1
        held_n, held_bytes = seen[0]
        assert held_n + 1 <= entries
        assert held_bytes + _SIDE_BYTES <= budget
        assert _side_keys(mgr) == [_SIDE_IDS[k][0] for k in kept]
    finally:
        mgr.close()


def test_a_sidecar_loaded_from_disk_keeps_the_index_within_its_budget(
        tmp_path, monkeypatch):
    """A sidecar the memory budget evicted still serves from disk. Its
    load enters the index within the byte budget, as a store does, rather
    than past it until the next store."""
    import gmlx.cache.snapshot as cs
    from gmlx._vendor.mlx_vlm.apc import APCManager, DiskBlockStore
    from gmlx.cache.snapshot import _caches_nbytes, _sidecar_index
    from test_ckpt_tier import drain_disk

    budget = 2 * _SIDE_BYTES + _SIDE_BYTES // 2
    monkeypatch.setattr(cs, "_SIDECAR_BUDGET_BYTES", budget)
    mgr = APCManager(num_blocks=64, block_size=16,
                     disk=DiskBlockStore(tmp_path / "apc", namespace="t"))
    try:
        for name in ("a", "b", "c"):
            drafter = _FakeDrafter([_kv_row(12, ord(name))])
            assert drafter_sidecar_store(mgr, drafter, _SIDE_IDS[name], 10)
        drain_disk(mgr.disk)
        assert _side_keys(mgr) == [101, 201]     # a left memory, not disk
        side = drafter_sidecar_lookup(mgr, _SIDE_IDS["a"] + [99], 10)
        assert side is not None and side[0].offset == 10
        idx = _sidecar_index(mgr)
        assert sum(_caches_nbytes(v) for v in idx.values()) <= budget
        assert _side_keys(mgr) == [201, 1]
    finally:
        mgr.close()


def test_sidecar_budget_counts_backing_buffers_and_disk_load_has_no_spare(
        tmp_path, monkeypatch):
    """1) A non-plain cache whose trim() leaves backing rows behind must be
    priced by its backing buffer bytes so multi-entry eviction holds the byte
    budget (not just trimmed state). 2) A disk lookup for a much longer
    continuation prompt caches zero spare rows in the sidecar index."""
    import gmlx.cache.snapshot as cs
    from gmlx._vendor.mlx_vlm.apc import APCManager, DiskBlockStore
    from gmlx.cache.snapshot import _sidecar_index
    from test_ckpt_tier import drain_disk

    class _TrimLeavesSlackCache(KVCache):
        # Subclass so _first_rows returns None and trim() keeps backing rows.
        pass

    def _slack_row(length, salt):
        c = _TrimLeavesSlackCache()
        k = (mx.arange(length * H * D).reshape(1, H, length, D) + salt).astype(
            mx.float32)
        c.update_and_fetch(k, k + 1000.0)
        mx.eval(c.keys, c.values)
        return c

    # Each 40-row cache trimmed to 10 rows holds 40 backing rows = 4 * _SIDE_BYTES.
    backing_entry_bytes = 4 * _SIDE_BYTES
    # Budget allows one entry of 40 backing rows, not two. State-only pricing
    # (10 rows each) would fit both and hold 2x over budget.
    monkeypatch.setattr(cs, "_SIDECAR_BUDGET_BYTES",
                        backing_entry_bytes + _SIDE_BYTES)
    mgr = _manager()
    try:
        ids_a = list(range(1, 45))
        ids_b = list(range(201, 245))
        assert drafter_sidecar_store(mgr, _FakeDrafter([_slack_row(40, 1)]),
                                     ids_a, 10)
        assert drafter_sidecar_store(mgr, _FakeDrafter([_slack_row(40, 2)]),
                                     ids_b, 10)
        idx = _sidecar_index(mgr)
        actual = sum(c.keys.nbytes + c.values.nbytes
                     for v in idx.values() for c in v)
        assert len(idx) == 1 and actual <= backing_entry_bytes + _SIDE_BYTES
    finally:
        mgr.close()

    # Disk restore with a 400-token continuation for a 20-token prefix must
    # cache exact 20-row buffers (zero spare rows) in the sidecar index.
    mgr_disk = APCManager(num_blocks=64, block_size=16,
                          disk=DiskBlockStore(tmp_path / "apc", namespace="s"))
    try:
        ids = list(range(1, 25))
        assert drafter_sidecar_store(mgr_disk, _FakeDrafter([_kv_row(24, 9)]),
                                     ids, 20)
        drain_disk(mgr_disk.disk)
        _sidecar_index(mgr_disk).clear()
        long_cont = ids + list(range(1000, 1380))
        side = drafter_sidecar_lookup(mgr_disk, long_cont, 20)
        assert side is not None and side[0].offset == 20
        (held,) = _sidecar_index(mgr_disk).values()
        assert held[0].keys.shape[2] == 20
        assert held[0].values.shape[2] == 20
    finally:
        mgr_disk.close()


def test_sidecar_store_guards():
    mgr = _manager()
    try:
        ids = list(range(1, 13))
        good = _FakeDrafter([_kv_row(12, 0)])
        assert drafter_sidecar_store(None, good, ids, 10) is False
        assert drafter_sidecar_store(mgr, None, ids, 10) is False
        assert drafter_sidecar_store(mgr, good, ids, 0) is False
        # missing capability flag
        plain = _FakeDrafter([_kv_row(12, 0)])
        plain.supports_kv_sidecar = False
        assert drafter_sidecar_store(mgr, plain, ids, 10) is False
        # head KV covers fewer rows than the store length: unfaithful, skip
        short = _FakeDrafter([_kv_row(8, 0)])
        assert drafter_sidecar_store(mgr, short, ids, 10) is False
        assert drafter_sidecar_lookup(mgr, ids + [7], 10) is None
    finally:
        mgr.close()


def test_pop_drafter_warm_detaches_from_first_entry():
    from gmlx.spec.speculative import _pop_drafter_warm
    cache = [_kv_row(4, 0)]
    side = [_kv_row(3, 50)]
    cache[0]._kq_apc_drafter_warm = side
    warm = _pop_drafter_warm(cache)
    assert warm is side
    assert cache[0]._kq_apc_drafter_warm is None  # consumed
    assert _pop_drafter_warm(cache) is None
    assert _pop_drafter_warm([]) is None


def test_sidecar_post_prefill_covered_stores_both_keys():
    from gmlx.spec.speculative import _sidecar_post_prefill
    mgr = _manager()
    try:
        full_ids = list(range(1, 13))  # 12 prompt tokens
        drafter = _FakeDrafter([_kv_row(12, 0)])
        ctx = {"full_ids": full_ids, "extra_hash": 0,
               "checkpoint_len": 9, "manager": mgr}
        _sidecar_post_prefill(drafter, ctx)
        assert drafter._kq_head_covered is True
        cont = full_ids + [200, 201]
        assert drafter_sidecar_lookup(mgr, cont, 9) is not None
        assert drafter_sidecar_lookup(mgr, cont, 12) is not None
    finally:
        mgr.close()


def test_sidecar_post_prefill_uncovered_head_skipped():
    # Suffix-only seeded head (offset < prompt len): rows sit at the wrong
    # positions; storing it would poison future turns. Flag stays False so
    # the retirement-time sidecar is skipped too.
    from gmlx.spec.speculative import _sidecar_post_prefill
    mgr = _manager()
    try:
        full_ids = list(range(1, 13))
        drafter = _FakeDrafter([_kv_row(7, 0)])  # 12-token prompt, 7 rows
        ctx = {"full_ids": full_ids, "extra_hash": 0,
               "checkpoint_len": 9, "manager": mgr}
        _sidecar_post_prefill(drafter, ctx)
        assert drafter._kq_head_covered is False
        assert drafter_sidecar_lookup(mgr, full_ids + [7], 9) is None
        # no ctx / no capability: silently a no-op
        _sidecar_post_prefill(drafter, None)
        plain = _FakeDrafter([_kv_row(12, 0)])
        plain.supports_kv_sidecar = False
        _sidecar_post_prefill(plain, ctx)
        assert not hasattr(plain, "_kq_head_covered") or (
            plain._kq_head_covered is False)
    finally:
        mgr.close()


def test_sidecar_post_prefill_ckpt_keys_mirror_landed_stores():
    """Spec-path mirror invariant: the ckpt key set derives from the
    live apc_meta at consumption time -- the p=N store lands AFTER
    sidecar_ctx is built, so a frozen copy would orphan the full-prompt
    key. Keys: deepest landed prefill boundary + N iff its store landed."""
    from gmlx.spec.speculative import _sidecar_post_prefill
    mgr = _manager()
    try:
        full_ids = list(range(1, 13))          # n=12
        meta = {"ckpt_last_stored": 11, "ckpt_stored_boundaries": [8, 11]}
        ctx = {"full_ids": full_ids, "extra_hash": 0, "checkpoint_len": 11,
               "manager": mgr, "mode": "ckpt", "apc_meta": meta}
        # The ordering trap: p=N lands between ctx build and consumption.
        meta["ckpt_stored_boundaries"].append(12)
        drafter = _FakeDrafter([_kv_row(12, 0)])
        _sidecar_post_prefill(drafter, ctx)
        cont = full_ids + [200]
        assert drafter_sidecar_lookup(mgr, cont, 11) is not None
        assert drafter_sidecar_lookup(mgr, cont, 12) is not None
        assert drafter_sidecar_lookup(mgr, cont, 8) is None
    finally:
        mgr.close()


def test_sidecar_post_prefill_keys_landed_turn_boundary():
    """Turn 2 adopts the target at p_stable and the sidecar lookup
    demands an exact-length entry there: every landed turn boundary gets
    a key, or the drafter head starts cold on exactly the turn the
    boundary exists for. Armed-but-declined bounds stay unkeyed."""
    from gmlx.spec.speculative import _sidecar_post_prefill
    mgr = _manager()
    try:
        full_ids = list(range(1, 13))
        meta = {"ckpt_last_stored": 11,
                "ckpt_stored_boundaries": [8, 11],
                "ckpt_p_stable_bounds": [6, 8]}
        ctx = {"full_ids": full_ids, "extra_hash": 0, "checkpoint_len": 11,
               "manager": mgr, "mode": "ckpt", "apc_meta": meta}
        drafter = _FakeDrafter([_kv_row(12, 0)])
        _sidecar_post_prefill(drafter, ctx)
        cont = full_ids + [200]
        assert drafter_sidecar_lookup(mgr, cont, 8) is not None
        assert drafter_sidecar_lookup(mgr, cont, 11) is not None
        assert drafter_sidecar_lookup(mgr, cont, 6) is None
        assert drafter_sidecar_lookup(mgr, cont, 12) is None
    finally:
        mgr.close()


@pytest.mark.parametrize("stored,restored", [([4, 11], 4), ([4, 9, 11], 9)])
def test_sidecar_post_prefill_keys_the_record_the_next_turn_restores(
        stored, restored):
    """A schedule with no turn record that lands records below p_stable
    (9), maybe at it, and past it (REPLAY=0): the next turn restores the
    deepest landed record at or below p_stable, so its drafter head needs
    a key there too."""
    from gmlx.spec.speculative import _sidecar_post_prefill
    mgr = _manager()
    try:
        full_ids = list(range(1, 13))
        meta = {"ckpt_last_stored": 11, "ckpt_stored_boundaries": stored,
                "ckpt_p_stable_bounds": [], "ckpt_p_stable": 9}
        ctx = {"full_ids": full_ids, "extra_hash": 0, "checkpoint_len": 4,
               "manager": mgr, "mode": "ckpt", "apc_meta": meta}
        drafter = _FakeDrafter([_kv_row(12, 0)])
        _sidecar_post_prefill(drafter, ctx)
        nxt = full_ids[:9] + [200, 201]
        assert drafter_sidecar_lookup(mgr, nxt, restored) is not None
        assert drafter_sidecar_lookup(mgr, full_ids + [200], 11) is not None
    finally:
        mgr.close()


def test_sidecar_post_prefill_ckpt_no_orphan_full_key():
    """Drop-branch mirror: when the p=N store did not land there is no
    target record at N, and a sidecar key there would only burn slots."""
    from gmlx.spec.speculative import _sidecar_post_prefill
    mgr = _manager()
    try:
        full_ids = list(range(1, 13))
        meta = {"ckpt_last_stored": 11, "ckpt_stored_boundaries": [11]}
        ctx = {"full_ids": full_ids, "extra_hash": 0, "checkpoint_len": 11,
               "manager": mgr, "mode": "ckpt", "apc_meta": meta}
        drafter = _FakeDrafter([_kv_row(12, 0)])
        _sidecar_post_prefill(drafter, ctx)
        cont = full_ids + [200]
        assert drafter_sidecar_lookup(mgr, cont, 11) is not None
        assert drafter_sidecar_lookup(mgr, cont, 12) is None
    finally:
        mgr.close()


def test_retire_b1_stores_sidecar_when_covered():
    from gmlx.spec.speculative import _retire_b1
    mgr = _manager()
    try:
        full_ids = list(range(1, 10))
        generated = [50, 51, 52]
        seq = full_ids + generated
        cache = [_kv_row(len(seq) - 1, 0)]  # pending-token state -> seq[:-1]
        # head faithfully covers the whole sequence
        drafter = _FakeDrafter([_kv_row(len(seq), 300)])
        drafter._kq_head_covered = True
        _retire_b1(_fake_model(mgr), cache, generated, _ctx(full_ids),
                   drafter=drafter)
        stored_len = len(seq) - 1
        snap, plen = mgr.lookup_exact_cache(seq)
        assert plen == stored_len  # target entry present
        side = drafter_sidecar_lookup(mgr, seq, stored_len)
        assert side is not None
        assert side[0].offset == stored_len
    finally:
        mgr.close()


def test_retire_b1_skips_sidecar_when_uncovered():
    from gmlx.spec.speculative import _retire_b1
    mgr = _manager()
    try:
        full_ids = list(range(1, 10))
        generated = [50, 51, 52]
        seq = full_ids + generated
        cache = [_kv_row(len(seq) - 1, 0)]
        drafter = _FakeDrafter([_kv_row(len(seq), 300)])
        drafter._kq_head_covered = False  # suffix-only seeded head
        _retire_b1(_fake_model(mgr), cache, generated, _ctx(full_ids),
                   drafter=drafter)
        stored_len = len(seq) - 1
        snap, plen = mgr.lookup_exact_cache(seq)
        assert plen == stored_len  # target retirement unaffected
        assert drafter_sidecar_lookup(mgr, seq, stored_len) is None
    finally:
        mgr.close()


def test_retire_b1_sidecar_requires_request_nonce():
    # A lazy (GC-time) retirement can observe a drafter reseeded by a later
    # request; the sidecar store must be skipped unless the drafter's nonce
    # is this request's own sidecar_ctx object. Target retirement unaffected.
    from gmlx.spec.speculative import _retire_b1
    mgr = _manager()
    try:
        full_ids = list(range(1, 10))
        generated = [50, 51, 52]
        seq = full_ids + generated
        stored_len = len(seq) - 1
        ctx = {"full_ids": full_ids}
        drafter = _FakeDrafter([_kv_row(len(seq), 300)])
        drafter._kq_head_covered = True
        drafter._kq_head_request = {"full_ids": full_ids}  # reseeded since
        _retire_b1(_fake_model(mgr), [_kv_row(stored_len, 0)], generated,
                   _ctx(full_ids), drafter=drafter, sidecar_ctx=ctx)
        snap, plen = mgr.lookup_exact_cache(seq)
        assert plen == stored_len  # target retirement unaffected
        assert drafter_sidecar_lookup(mgr, seq, stored_len) is None
        drafter._kq_head_request = ctx  # this request's own context object
        _retire_b1(_fake_model(mgr), [_kv_row(stored_len, 0)], generated,
                   _ctx(full_ids), drafter=drafter, sidecar_ctx=ctx)
        assert drafter_sidecar_lookup(mgr, seq, stored_len) is not None
    finally:
        mgr.close()


def test_owned_server_rounds_releases_request_state_on_finish(monkeypatch):
    # The server abandons finished generators (close fires only at GC), so
    # the wrapper stays suspended at its final yield. Its locals must not
    # pin the request state: at 32k depth the KV + captured hidden held
    # there is ~1.6 GB per request until process exit. On the terminal
    # token the wrapper nulls its heavy locals, so dropping the caller's
    # refs frees them immediately -- no gc pass, no close() needed.
    import weakref
    from types import SimpleNamespace
    import gmlx.spec.speculative as spec

    def fake_rounds(model, drafter, lm, prompt_cache, **kwargs):
        for t in (11, 12, 13):
            yield t

    monkeypatch.setattr(spec, "_owned_decode_rounds", fake_rounds)

    class _Shared:
        pass

    drafter = _FakeDrafter([_kv_row(4, 300)])
    drafter.config = SimpleNamespace(block_size=4)
    entry = _kv_row(4, 0)
    shared = _Shared()
    ref_entry = weakref.ref(entry)
    ref_shared = weakref.ref(shared)

    gen = spec.owned_server_rounds(
        object(), drafter, [entry], mx.zeros((1, 4, D)),
        first_bonus=7, max_tokens=4, sampler=None,
        shared_kv_states=shared, prompt_tokens=[1, 2, 3],
        greedy_sampling=True)
    got = [next(gen)[0][0] for _ in range(3)]
    assert got == [11, 12, 13]

    del entry, shared, drafter  # generator deliberately NOT closed
    assert ref_entry() is None, (
        "abandoned finished generator still pins the request cache")
    assert ref_shared() is None, (
        "abandoned finished generator still pins the prefill shared-KV")
    gen.close()


def test_held_state_and_clone_preserve_arrays_cache_pooled(monkeypatch):
    from gmlx.cache import kv_cache as kvc
    from gmlx.cache.kv_cache import ArraysCache
    from gmlx.cache.snapshot import _clone_single_row, _held_state

    monkeypatch.setattr(kvc, "_arrays_pool_enabled", lambda: True)
    pooled = ArraysCache(size=2, pooled=True)
    pooled[0] = mx.zeros((1, 2, 4))
    pooled[1] = mx.zeros((1, 2, 4, 4))
    mx.eval(pooled[0], pooled[1])

    targets = []
    held = _held_state(pooled, targets)
    assert held._pooled is True
    cloned = _clone_single_row(held)
    assert cloned is not None and cloned._pooled is True

    plain = ArraysCache(size=2, pooled=False)
    plain[0] = mx.zeros((1, 2, 4))
    plain[1] = mx.zeros((1, 2, 4, 4))
    mx.eval(plain[0], plain[1])
    held_plain = _held_state(plain, [])
    assert held_plain._pooled is False
    cloned_plain = _clone_single_row(held_plain)
    assert cloned_plain is not None and cloned_plain._pooled is False

    # When pooling is disabled, _held_state and _clone_single_row do not re-enable it.
    monkeypatch.setattr(kvc, "_arrays_pool_enabled", lambda: False)
    held_off = _held_state(pooled, [])
    assert held_off._pooled is False
    cloned_off = _clone_single_row(held)
    assert cloned_off is not None and cloned_off._pooled is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
