"""Fixed-slot pool mode for ArraysCache (GMLX_ARRAYS_CACHE_POOL)."""

from __future__ import annotations

import mlx.core as mx
import mlx_kquant as kq
import numpy as np
import pytest

from gmlx.cache import kv_cache as kvc
from gmlx.cache.kv_append import eval_cache
from gmlx.cache.kv_cache import ArraysCache

pytestmark = pytest.mark.skipif(
    not (hasattr(kq, "slot_write") and hasattr(kq, "gdn_decode_slotted")),
    reason="needs a kq build with slot_write and gdn_decode_slotted",
)


@pytest.fixture(autouse=True)
def _enable_pool(monkeypatch):
    monkeypatch.setenv("GMLX_ARRAYS_CACHE_POOL", "1")
    monkeypatch.setattr(kvc, "_ARRAYS_POOL_OK", None)
    yield
    monkeypatch.setattr(kvc, "_ARRAYS_POOL_OK", None)


def _make_pair(size: int, b: int, seed: int):
    mx.random.seed(seed)
    c_ref = ArraysCache(size=size, pooled=False)
    c_pool = ArraysCache(size=size, pooled=True)
    for e in range(size):
        shape = (b, 3, 16) if e == 0 else ((b, 4, 8, 8) if e == 1 else (b, 2, 6))
        dt = mx.float32 if e == 1 else mx.bfloat16
        a = mx.random.normal(shape).astype(dt)
        c_ref[e] = a
        c_pool[e] = mx.array(a)
    mx.eval([c_ref[e] for e in range(size)], [c_pool[e] for e in range(size)])
    return c_ref, c_pool


def _assert_equal(c_ref: ArraysCache, c_pool: ArraysCache) -> None:
    assert c_ref.batch_size == c_pool.batch_size
    assert len(c_ref.cache) == len(c_pool.cache)
    for e in range(len(c_ref.cache)):
        a, b = c_ref[e], c_pool[e]
        if a is None:
            assert b is None
        else:
            assert b is not None
            assert a.shape == b.shape and a.dtype == b.dtype
            np.testing.assert_array_equal(
                np.array(a.astype(mx.float32)),
                np.array(b.astype(mx.float32)),
            )


def test_unpooled_default_dict_stays_stock():
    plain = ArraysCache(size=2)
    assert not plain._pooled
    assert not plain.is_pooled
    assert "_pooled" not in plain.__dict__
    assert "_pool" not in plain.__dict__


def test_env_disable_turns_off_pooling(monkeypatch):
    monkeypatch.setenv("GMLX_ARRAYS_CACHE_POOL", "0")
    monkeypatch.setattr(kvc, "_ARRAYS_POOL_OK", None)
    c = ArraysCache(size=2, pooled=True)
    assert not c._pooled
    c2 = ArraysCache(size=2, pooled=True)
    c[0] = mx.ones((1, 3, 8), dtype=mx.bfloat16)
    c2[0] = mx.zeros((1, 3, 8), dtype=mx.bfloat16)
    c.extend(c2)
    assert not c.is_pooled


def test_extend_filter_recycle_and_grow_past_initial_cap():
    # Include 4 slots (2 pooled GDN slots + 2 unpooled PLE slots).
    c_ref, c_pool = _make_pair(4, 1, seed=1)
    assert not c_pool.is_pooled

    # Extend up to 8 rows (stays at initial cap 8), then grow to 16.
    for step in range(2, 9):
        r_new, p_new = _make_pair(4, 1, seed=step)
        c_ref.extend(r_new)
        c_pool.extend(p_new)
    eval_cache(c_pool)
    assert c_pool.is_pooled
    assert c_pool._pool_cap == 8
    _assert_equal(c_ref, c_pool)

    for step in range(9, 17):
        r_new, p_new = _make_pair(4, 1, seed=step)
        c_ref.extend(r_new)
        c_pool.extend(p_new)
    eval_cache(c_pool)
    assert c_pool.is_pooled
    assert c_pool._pool_cap == 16
    assert c_pool.slotted_gdn() is not None
    _assert_equal(c_ref, c_pool)

    # Filter out 6 rows (including negative index) -> frees 6 slots in place.
    keep_idx = mx.array([0, 2, 3, 5, 6, 8, 9, 11, 13, -1], dtype=mx.int32)
    c_ref.filter(keep_idx)
    c_pool.filter(keep_idx)
    assert c_pool.is_pooled
    assert c_pool._pool_cap == 16
    assert len(c_pool._free) == 6
    _assert_equal(c_ref, c_pool)

    # Recycle freed slots via extend, then grow past 16 -> cap 32.
    for step in range(20, 30):
        r_new, p_new = _make_pair(4, 1, seed=step)
        c_ref.extend(r_new)
        c_pool.extend(p_new)
    eval_cache(c_pool)
    assert c_pool.is_pooled
    assert c_pool.batch_size == 20
    assert c_pool._pool_cap == 32
    _assert_equal(c_ref, c_pool)


def test_duplicate_filter_indices_unpool_safely():
    c_ref, c_pool = _make_pair(2, 2, seed=7)
    r2, p2 = _make_pair(2, 1, seed=8)
    c_ref.extend(r2)
    c_pool.extend(p2)
    assert c_pool.is_pooled

    dup = mx.array([0, 0, 2], dtype=mx.int32)
    c_ref.filter(dup)
    c_pool.filter(dup)
    assert not c_pool.is_pooled
    _assert_equal(c_ref, c_pool)


def test_setitem_extract_commit_slotted_and_unpool_hooks():
    c_ref, c_pool = _make_pair(2, 1, seed=10)
    r2, p2 = _make_pair(2, 2, seed=11)
    c_ref.extend(r2)
    c_pool.extend(p2)
    assert c_pool.is_pooled

    # commit_slotted_gdn swaps both conv and state ping-pong buffers.
    conv_in, conv_alt, state_in, state_alt, slots_arr = c_pool.slotted_gdn()
    assert slots_arr.tolist() == [0, 1, 2]
    new_conv = conv_alt + 1
    new_state = state_alt + 2
    c_pool.commit_slotted_gdn(new_conv, new_state)
    assert c_pool._pool[0] is new_conv
    assert c_pool._conv_alt is conv_in
    assert c_pool._pool[1] is new_state
    assert c_pool._state_alt is state_in

    # extract returns single-row cache and rejects out-of-range indices.
    ex = c_pool.extract(1)
    assert ex.batch_size == 1
    assert ex[0].shape == (1, 3, 16)
    with pytest.raises(IndexError):
        c_pool.extract(-9)
    with pytest.raises(IndexError):
        c_pool.extract(3)
    assert c_pool.nbytes > 0
    assert not c_pool.empty()
    prof = c_pool.memory_profile(10)
    assert prof.fixed_bytes == c_pool.nbytes and prof.bytes_per_token == 0.0

    # __setitem__ with mismatched batch size unpools cleanly.
    c_pool[0] = mx.zeros((5, 3, 16), dtype=mx.bfloat16)
    assert not c_pool.is_pooled
    assert c_pool[0].shape == (5, 3, 16)


def test_speculation_and_snapshot_unpool_cleanly():
    _, c_pool = _make_pair(2, 1, seed=21)
    _, p2 = _make_pair(2, 1, seed=22)
    c_pool.extend(p2)
    assert c_pool.is_pooled
    snap = c_pool.prefix_cache_snapshot()
    assert not c_pool.is_pooled
    assert snap["state"][0].shape[0] == 2

    _, c_pool2 = _make_pair(2, 1, seed=23)
    _, p3 = _make_pair(2, 1, seed=24)
    c_pool2.extend(p3)
    assert c_pool2.is_pooled
    c_pool2.start_speculation(4)
    assert not c_pool2.is_pooled
    assert c_pool2.is_speculating


def test_extract_isolation_under_slot_mutation():
    _, c_pool = _make_pair(2, 1, seed=31)
    _, p2 = _make_pair(2, 2, seed=32)
    c_pool.extend(p2)
    assert c_pool.is_pooled
    eval_cache(c_pool)

    ex = c_pool.extract(1)
    mx.eval(ex[0], ex[1])
    snap0 = np.array(ex[0].astype(mx.float32)).copy()
    snap1 = np.array(ex[1].astype(mx.float32)).copy()

    # Overwrite row 1 in-place via __setitem__ and slot recycling; ex must not change.
    c_pool[0] = mx.full((3, 3, 16), 9.0, dtype=mx.bfloat16)
    c_pool[1] = mx.full((3, 4, 8, 8), -7.0, dtype=mx.float32)
    c_pool.filter(mx.array([0, 2], dtype=mx.int32))
    _, p3 = _make_pair(2, 1, seed=33)
    c_pool.extend(p3)
    eval_cache(c_pool)
    mx.eval(ex[0], ex[1])

    np.testing.assert_array_equal(np.array(ex[0].astype(mx.float32)), snap0)
    np.testing.assert_array_equal(np.array(ex[1].astype(mx.float32)), snap1)


def test_unpooled_extend_with_pooled_other_preserves_state():
    r_a, _ = _make_pair(2, 1, seed=41)
    r_b, p_b = _make_pair(2, 1, seed=42)
    r_c, p_c = _make_pair(2, 1, seed=43)
    r_b.extend(r_c)
    p_b.extend(p_c)
    assert p_b.is_pooled

    r_ref = ArraysCache(size=2, pooled=False)
    r_ref[0], r_ref[1] = mx.array(r_a[0]), mx.array(r_a[1])
    r_ref.extend(r_b)
    r_a.extend(p_b)
    _assert_equal(r_ref, r_a)


def test_negative_indices_and_slices_on_4slot_pooled_cache():
    c_ref, c_pool = _make_pair(4, 1, seed=51)
    r2, p2 = _make_pair(4, 2, seed=52)
    c_ref.extend(r2)
    c_pool.extend(p2)
    assert c_pool.is_pooled

    for neg in (-1, -2, -3, -4):
        np.testing.assert_array_equal(
            np.array(c_pool[neg].astype(mx.float32)),
            np.array(c_ref[neg].astype(mx.float32)),
        )
    with pytest.raises(IndexError):
        _ = c_pool[-5]

    sl_pool = c_pool[:2]
    sl_ref = c_ref[:2]
    assert c_pool.is_pooled and len(sl_pool) == 2
    for a, b in zip(sl_pool, sl_ref, strict=True):
        np.testing.assert_array_equal(
            np.array(a.astype(mx.float32)), np.array(b.astype(mx.float32))
        )

    # Setting slot -1 writes PLE slot 3 without touching GDN state pool[1].
    st1_before = np.array(c_pool[1].astype(mx.float32)).copy()
    new_ple = mx.full((3, 2, 6), 5.0, dtype=mx.bfloat16)
    c_pool[-1] = new_ple
    c_ref[-1] = new_ple
    assert c_pool.is_pooled
    np.testing.assert_array_equal(np.array(c_pool[1].astype(mx.float32)), st1_before)
    _assert_equal(c_ref, c_pool)
