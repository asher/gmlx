# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""A decode batch's cache on a layer whose rows carry their own state.

A KVCache subclass that holds state a plain KVCache row lacks (an indexer
key stream, or an indexer cache beside the latent) cannot merge into a
padded ``BatchKVCache``: the merge keeps keys and values and drops the
rest, and the layer then attends without it. Such a class merges into a
``RowBatchCache`` instead, which holds one single-row layer entry per batch
row, in batch order. The model's attention runs its single-row path on
each row (``rows``), so every row keeps its state and computes exactly what
it computes alone.

A row is a single-row cache or a whole single-row ``CacheList`` entry (a
latent cache with the indexer cache and any position walk beside it). A
join, a leave or a filter moves rows in the list and copies no array, and
no row is padded. ``left_padding`` is all zeros: it marks the cache as
batched for the admission lift, and no row has any.

The rows sit on ``rows``, not ``caches``: readers that walk a CacheList's
members would take one row's offset for the layer's, and the admission
lift would find a member without ``left_padding`` and merge the cache
again. ``eval_cache``, the memory trace and the snapshot tick walk
``rows`` through ``holds_row_caches``.

A prompt batch never takes more than one row of such a model
(``gmlx.cache.apc_pooling.refuses_prompt_batch``), so ``prepare`` refuses
right padding instead of guessing at a padded form of the row state.
"""

from __future__ import annotations

import copy

import mlx.core as mx

from .kv_cache import ArraysCache, _BaseCache


def row_offset(row) -> int:
    """A row's position: its own offset, or its first member's for a
    CacheList entry (the latent cache leads every such entry)."""
    inner = getattr(row, "caches", None)
    return int((inner[0] if inner else row).offset)


def copy_row(row):
    """A single-row copy of ``row`` on new handles, for a row that leaves
    the batch with its state (a retirement the prefix cache stores).

    A cache list copies member by member, an ArraysCache array by array.
    A KV row is rebuilt from its state to its offset, so the copy carries
    none of the append's ownership marks (``kv_append``) and its first
    write cannot land in the live row's buffer."""
    from .kv_cache import CacheList

    inner = getattr(row, "caches", None)
    if inner is not None:
        return CacheList(*(copy_row(m) for m in inner))
    if isinstance(row, ArraysCache):
        out = copy.copy(row)
        out.cache = [None if a is None else mx.contiguous(a)
                     for a in row.cache]
        return out
    if getattr(row, "is_paged", False):
        det = getattr(row, "_detached_dense_copy", None)
        if callable(det):
            return det()
    out = type(row)()
    if row.offset:
        from .kv_append import release_ring

        release_ring(row)
        out.state = tuple(None if a is None else mx.contiguous(a)
                          for a in row.state)
    return out


def _held_arrays(c) -> list:
    """Every array ``c`` holds, as held (no fold, no slice), once each: the
    append keeps a second handle on a cache's buffers (``kv_append``)."""
    inner = getattr(c, "caches", None)
    if isinstance(inner, (tuple, list)):
        return [a for m in inner for a in _held_arrays(m)]
    pool_fn = getattr(c, "pool_eval_arrays", None)
    if callable(pool_fn):
        return list(pool_fn())
    out, seen = [], set()
    for v in (getattr(c, "__dict__", None) or {}).values():
        for a in (v if isinstance(v, (tuple, list)) else (v,)):
            if isinstance(a, mx.array) and id(a) not in seen:
                seen.add(id(a))
                out.append(a)
    return out


class RowBatchCache(_BaseCache):
    """One single-row layer entry per batch row (module docstring).

    A model's class subclasses this, so its attention can tell the batch
    form from a single row by type."""

    kv_quant_unsupported = True
    preserve_auxiliary_kv_state = True
    holds_row_caches = True

    def __init__(self, rows=()):
        self.rows = list(rows)

    @property
    def left_padding(self):
        return mx.zeros((len(self.rows),), mx.int32)

    @property
    def offset(self):
        return mx.array([row_offset(r) for r in self.rows], mx.int32)

    @classmethod
    def merge(cls, caches):
        """Single rows and batches joined, in order, with no copy."""
        rows = []
        for c in caches:
            rows.extend(c.rows if isinstance(c, RowBatchCache) else [c])
        return cls(rows)

    def extend(self, other):
        if isinstance(other, RowBatchCache):
            self.rows.extend(other.rows)
            other.rows.clear()
        else:
            self.rows.append(other)

    def filter(self, batch_indices):
        keep_raw = (batch_indices.tolist() if isinstance(batch_indices, mx.array)
                    else list(batch_indices))
        n = len(self.rows)
        keep = [int(i) + n if int(i) < 0 else int(i) for i in keep_raw]
        keep_set = set(keep)
        dropped = [r for idx, r in enumerate(self.rows) if idx not in keep_set]
        self.rows = [self.rows[i] for i in keep]
        if dropped:
            from .kv_cache import release_prompt_cache

            release_prompt_cache(dropped, exclude=self.rows)

    def row_cache(self, idx):
        """Return live row entry ``idx`` without copying (for zero-copy
        paged retirement and inspection)."""
        return self.rows[int(idx)]

    def extract(self, idx):
        return copy_row(self.rows[idx])

    def is_single_row(self):
        return len(self.rows) == 1

    def prepare(self, lengths=None, right_padding=None, **kwargs):
        if right_padding is not None and any(int(p) for p in right_padding):
            raise ValueError(
                f"{type(self).__name__} keeps one cache per row and cannot "
                "right-pad a prompt batch")

    def finalize(self):
        pass

    def is_trimmable(self):
        return all(r.is_trimmable() for r in self.rows)

    def trim(self, n):
        """Every row by the same ``n`` (no batched path rolls rows back by
        different counts)."""
        n = min([n] + [row_offset(r) for r in self.rows])
        for r in self.rows:
            r.trim(n)
        return n

    def make_mask(self, N, return_array=False, window_size=None, **kwargs):
        # Each row's attention builds its own mask.
        return None if N == 1 else "causal"

    @property
    def state(self):
        """Every row's arrays as they are held, with no slice: what the
        batch evaluates before it changes."""
        return [_held_arrays(r) for r in self.rows]

    def size(self):
        return max((r.size() for r in self.rows), default=0)

    def empty(self):
        return all(r.empty() for r in self.rows)

    @property
    def nbytes(self):
        return sum(r.nbytes for r in self.rows)

    def to_quantized(self, group_size: int = 64, bits: int = 4):
        raise NotImplementedError(
            f"{type(self).__name__} cannot quantize: its rows carry state "
            "with no quantized form")
