"""Exact top-k ids over a large vocabulary without a full-width sort."""

from __future__ import annotations

import math

HIER_ROW = 128      # vocab ids reduced to one max per row of this width
HIER_MIN_V = 8192   # below this width a flat argpartition is already cheap


def row_max_128(lp):
    """Per-128-column max over ``lp`` [B, V], returning [B, ceil(V / 128)].

    Avoids copying ``lp`` when V is a multiple of 128 or gcd(V, 128) >= 16 by
    reducing over that factor in a zero-copy reshape, then folding the smaller
    result into 128-column groups (plus the partial tail).
    """
    import mlx.core as mx

    b, v = lp.shape
    if v < HIER_ROW:
        return lp.max(axis=1, keepdims=True)
    if v % HIER_ROW == 0:
        return lp.reshape(b, v // HIER_ROW, HIER_ROW).max(axis=2)
    g = math.gcd(v, HIER_ROW)
    if g >= 16:
        step = HIER_ROW // g
        r = lp.reshape(b, v // g, g).max(axis=2)
        n_full = (v // g) // step
        rm_full = r[:, :n_full * step].reshape(b, n_full, step).max(axis=2)
        rm_tail = r[:, n_full * step:].max(axis=1, keepdims=True)
        return mx.concatenate([rm_full, rm_tail], axis=1)
    n_full = v // HIER_ROW
    rm_full = lp[:, :n_full * HIER_ROW].reshape(b, n_full, HIER_ROW).max(axis=2)
    rm_tail = lp[:, n_full * HIER_ROW:].max(axis=1, keepdims=True)
    return mx.concatenate([rm_full, rm_tail], axis=1)


def topk_ids(lp, k: int):
    """Top-k vocab ids of each row of ``lp`` [B, V] (f32/f16/bf16), hierarchically.

    ``mx.argpartition`` over a 200k vocab is a full-width sort on the GPU.
    Reshape each row to rows of ``HIER_ROW``, reduce those to their max (one
    bandwidth-bound pass), argpartition the ~V/128 maxes, then argpartition
    the k*128 surviving candidates. Exact: a value in the global top-k
    bounds its row's max from below, so fewer than k rows can outrank that
    row, and every top-k value's row survives the row cut. Only the order of
    ties at the k-th value can differ from the flat argpartition. The ids
    come back in no particular order.

    A width that is not a multiple of ``HIER_ROW`` is padded. The pad has
    to rank below every vocab id, -inf ones included, since a row with
    fewer than k finite values (a structured-output mask) still takes k
    ids. So the selection reads -inf as the lowest finite value, and only
    the pad is -inf.
    """
    import mlx.core as mx

    b, v = lp.shape
    n_rows = (v + HIER_ROW - 1) // HIER_ROW
    if n_rows * HIER_ROW == v:
        rows = lp.reshape(b, n_rows, HIER_ROW)
        top_rows = mx.argpartition(
            -rows.max(axis=2), kth=k - 1, axis=-1)[:, :k]         # [B, k]
        cand = mx.take_along_axis(
            rows, top_rows[:, :, None], axis=1).reshape(b, -1)    # [B, k*128]
        loc = mx.argpartition(-cand, kth=k - 1, axis=-1)[:, :k]   # [B, k]
        return (mx.take_along_axis(top_rows, loc // HIER_ROW, axis=-1)
                * HIER_ROW + (loc % HIER_ROW))
    # Avoid copying the full [B, V] tensor to pad the partial tail row: compute
    # row maxes directly from the full rows and tail slice, then gather only
    # the k * HIER_ROW candidate slots and mask out-of-range ids to -inf.
    row_max = row_max_128(lp)                                     # [B, n_rows]
    top_rows = mx.argpartition(-row_max, kth=k - 1, axis=-1)[:, :k]  # [B, k]
    cand_ids = (top_rows[:, :, None] * HIER_ROW
                + mx.arange(HIER_ROW, dtype=top_rows.dtype)).reshape(b, -1)
    cand = mx.take_along_axis(lp, mx.minimum(cand_ids, v - 1), axis=-1)
    cand = mx.where(
        cand_ids < v,
        mx.maximum(cand, mx.finfo(lp.dtype).min),
        mx.array(-float("inf"), dtype=lp.dtype),
    )
    loc = mx.argpartition(-cand, kth=k - 1, axis=-1)[:, :k]       # [B, k]
    return mx.take_along_axis(cand_ids, loc, axis=-1)
