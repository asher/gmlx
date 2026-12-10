"""A rotating batch cache's row offsets and left padding move on the host
beside the arrays the model reads.

The stock cache moved them with an add and a subtract on the GPU every
step and tied both to the keys with a depends. The owned cache keeps a host
copy, hands the model new constant arrays, and drops the copy on any other
write. These checks run one sequence of updates on the owned class and on
its stock twin and compare the arrays after each, and check that the host
copy follows a write from outside, one in place included.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

import gmlx.cache.kv_cache as owned
from gmlx.cache.host_rows import host_row
from stock_twin import stock_twin

H, D = 2, 8


def _kv(B, S, seed):
    k = mx.random.normal((B, H, S, D), key=mx.random.key(seed))
    return k, k + 1


def _rows(c, names):
    return {n: getattr(c, n).tolist() for n in names}


def _check(own, stock, names):
    assert _rows(own, names) == _rows(stock, names)
    for n in names:
        assert list(host_row(own, n)) == getattr(own, n).tolist()


def _make(cls):
    return cls(6, [2, 0])


def test_updates_move_the_rows_as_the_stock_cache_does():
    own_cls = owned.BatchRotatingKVCache
    names = ("offset", "left_padding")
    make = _make
    caches = [make(own_cls), make(stock_twin(own_cls))]
    seed = iter(range(1000))

    def both(fn):
        for c in caches:
            fn(c)
        _check(caches[0], caches[1], names)

    both(lambda c: c.prepare(left_padding=[1, 0]))
    kv = _kv(2, 5, next(seed))
    both(lambda c: c.update_and_fetch(*kv))  # prefill, width 5
    for _ in range(9):  # decode past the window, so a ring rotates
        kv = _kv(2, 1, next(seed))
        both(lambda c: c.update_and_fetch(*kv))
    both(lambda c: c.filter(mx.array([1])))
    others = [make(own_cls), make(stock_twin(own_cls))]
    kv = _kv(2, 4, next(seed))
    for o in others:
        o.update_and_fetch(*kv)
    for c, o in zip(caches, others):
        c.extend(o)
    _check(caches[0], caches[1], names)
    kv = _kv(3, 1, next(seed))
    both(lambda c: c.update_and_fetch(*kv))


@pytest.mark.parametrize("name", ["offset", "left_padding"])
def test_a_write_from_outside_drops_the_host_copy(name):
    c = _make(owned.BatchRotatingKVCache)
    c.update_and_fetch(*_kv(2, 3, 0))
    before = host_row(c, name)
    arr = getattr(c, name)
    # In place: the same array object, a new value.
    if name == "offset":
        c.offset -= 1
    else:
        c.left_padding -= 1
    assert getattr(c, name) is arr
    assert host_row(c, name) == tuple(x - 1 for x in before)
    setattr(c, name, mx.array([7, 9]))
    assert host_row(c, name) == (7, 9)
    # A restore of the attribute dict, as a rollback transaction does.
    saved = dict(c.__dict__)
    c.update_and_fetch(*_kv(2, 1, 1))
    c.__dict__.clear()
    c.__dict__.update(saved)
    assert host_row(c, name) == (7, 9)


def test_the_host_copies_stay_out_of_the_cache_s_attributes():
    c = owned.BatchRotatingKVCache(6, [1, 0])
    c.update_and_fetch(*_kv(2, 2, 0))
    host_row(c, "offset")
    assert set(vars(c)) == set(vars(stock_twin(owned.BatchRotatingKVCache)(
        6, [1, 0])))
