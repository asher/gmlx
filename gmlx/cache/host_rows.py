"""Per-row int arrays of a batch cache kept on the host beside the arrays.

A rotating batch cache holds each row's offset and left padding in int
arrays the model reads, the rope's offsets among them. Stock moved them
with an add and a subtract every decode step and tied both to the keys
with a depends, so each window layer's step waited on two small kernels:
about 3% of a Flint decode step at 4k context. HostRow keeps a copy of the
values on the host: the cache's own updates move the copy and hand the
model a new constant array, and any other write drops the copy, which the
next host read takes back from the array once.

The copies live in a table beside the caches, not in their instance dicts,
so a cache's attributes stay the ones stock gives it.
"""

from __future__ import annotations

import weakref

import mlx.core as mx

# cache -> {attribute: (the array, its values as a tuple of ints)}.
_HELD: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _held(cache) -> dict:
    held = _HELD.get(cache)
    if held is None:
        held = _HELD[cache] = {}
    return held


class HostRow:
    """A batch cache attribute that holds a per-row int array: the array
    sits in the instance dict under the attribute's name, and every write
    through the attribute, one in place included, drops the host copy."""

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, obj, owner=None):
        if obj is None:
            return self
        try:
            return obj.__dict__[self.name]
        except KeyError:
            raise AttributeError(self.name) from None

    def __set__(self, obj, value):
        obj.__dict__[self.name] = value
        held = _HELD.get(obj)
        if held is not None:
            held.pop(self.name, None)


def host_row(cache, name) -> tuple:
    """The values of ``cache.<name>`` as a tuple of ints, read back from
    the array only after a write that did not keep them."""
    arr = getattr(cache, name)
    held = _held(cache)
    got = held.get(name)
    if got is None or got[0] is not arr:
        vals = arr.tolist() if isinstance(arr, mx.array) else arr
        got = held[name] = (arr, tuple(int(x) for x in vals))
    return got[1]


def set_host_row(cache, name, values) -> None:
    """Set ``cache.<name>`` to a new int32 array of ``values``, kept on the
    host beside it."""
    values = tuple(int(x) for x in values)
    arr = mx.array(values, dtype=mx.int32)
    cache.__dict__[name] = arr
    _held(cache)[name] = (arr, values)


def shift_host_row(cache, name, n) -> None:
    """``cache.<name> += n`` on the host."""
    set_host_row(cache, name, (x + n for x in host_row(cache, name)))


def int_rows(values):
    """``values`` (a list, tuple or array of ints) as a list of ints, or
    None for any other shape."""
    if isinstance(values, mx.array):
        if values.ndim != 1:
            return None
        values = values.tolist()
    try:
        return [int(x) for x in values]
    except TypeError:
        return None


def sub_rows(cache, name, values, arr) -> None:
    """``cache.<name> -= values`` per row: on the host when ``values`` are
    host ints (``int_rows``), else with ``arr`` on the array."""
    if values is not None:
        have = host_row(cache, name)
        if len(values) == len(have):
            set_host_row(cache, name, (x - y for x, y in zip(have, values)))
            return
    setattr(cache, name, getattr(cache, name) - arr)
