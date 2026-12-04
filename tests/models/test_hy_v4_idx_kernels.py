#!/usr/bin/env python3
"""The kq indexer selection route against the ops argpartition path.

The two agree on the keys that matter and part only at the score
threshold, so the gate is an overlap floor over visible keys, at chunks on
and off the kernels' tile, plus the shape guards that must decline the
route.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from gmlx.models.hy_v4 import idx_kernels

H = 32
HD = 128
TOPK = 2048


def _ops_scores(q, k, w, mask):
    scores = mx.maximum(q @ k.swapaxes(-1, -2), 0)
    scores = (scores * w.swapaxes(-1, -2)[..., None]).sum(axis=1,
                                                          keepdims=True)
    if mask is not None:
        scores = mx.where(mask, scores, -float("inf"))
    return scores


def _ops(q, k, w, mask, topk):
    scores = _ops_scores(q, k, w, mask)
    return mx.argpartition(scores, kth=-topk, axis=-1)[..., -topk:]


def _threshold_misses(kernel, scores, length, offset):
    """Per sampled row past topk visible keys, how far the kernel's lowest
    pick sits under the ops path's topk-th score, over the row's score
    range. Ties and bf16 head sums only move picks along the threshold."""
    picked = np.array(kernel).astype(np.int64)[0, 0]
    rows = np.array(scores.astype(mx.float32))[0, 0]
    out = []
    for m in range(0, length, max(1, length // 8)):
        visible = offset + m + 1
        if visible <= TOPK:
            continue
        row = rows[m, :visible]
        kth = np.partition(row, -TOPK)[-TOPK]
        out.append(max(0.0, kth - row[picked[m]].min())
                   / max(1e-6, float(row.max() - row.min())))
    return out


def _inputs(length, keys, offset):
    mx.random.seed(11)
    q = (mx.random.normal((1, H, length, HD)) * 0.5).astype(mx.bfloat16)
    k = (mx.random.normal((1, 1, keys, HD)) * 0.5).astype(mx.bfloat16)
    w = (mx.random.normal((1, length, H)) * 0.5).astype(mx.float32)
    mask = None
    if length > 1:
        rows = mx.arange(offset, offset + length)[:, None]
        mask = mx.arange(keys)[None, :] <= rows
    mx.eval(q, k, w, *([mask] if mask is not None else []))
    return q, k, w, mask


def _visible_overlap(kernel, ops, length, keys, offset):
    """Agreement over the keys each row may actually attend to.

    Rows whose causal prefix is shorter than ``topk`` are padded out with
    arbitrary masked indices by both paths, and attention drops those, so
    counting them would compare noise.
    """
    a = np.array(kernel).astype(np.int64)[0, 0]
    b = np.array(ops).astype(np.int64)[0, 0]
    out = []
    for m in range(0, length, max(1, length // 8)):
        last = offset + m
        pa = {int(i) for i in a[m] if i <= last}
        pb = {int(i) for i in b[m] if i <= last}
        out.append(len(pa & pb) / min(last + 1, TOPK))
    return out


def _route_or_skip():
    if not (idx_kernels._HAVE and idx_kernels._enabled()
            and mx.default_device() == mx.gpu):
        pytest.skip("kq indexer route unavailable on this device")


@pytest.mark.parametrize("length,keys,offset", [
    (64, 4160, 4096),   # a chunked prefill step past the selection boundary
    (1, 4160, 4159),    # decode
    (1, 4163, 4162),    # decode at a key count off the chunk tile
    (4, 4163, 4159),    # a verify block
    (8, 2052, 2044),    # a verify block whose first rows see under topk keys
    (100, 4196, 4096),  # a prompt's tail chunk, off the tile
    (63, 2111, 2048),   # a tail one row short of the tile
    (130, 4227, 4097),  # a chunk after a prefix-cache hit at an odd offset
    (2100, 2100, 0),    # a first chunk off the tile
])
def test_the_kernel_selects_what_argpartition_selects(length, keys, offset):
    _route_or_skip()
    q, k, w, mask = _inputs(length, keys, offset)
    sel = idx_kernels.select(q, k, w, TOPK, offset, mask)
    assert sel is not None
    ops = _ops(q, k, w, mask, TOPK)
    mx.eval(sel, ops)
    assert sel.shape == ops.shape
    overlap = _visible_overlap(sel, ops, length, keys, offset)
    assert min(overlap) > 0.99, f"selection diverged: {min(overlap):.4f}"
    misses = _threshold_misses(sel, _ops_scores(q, k, w, mask), length,
                               offset)
    assert max(misses, default=0.0) < 1e-2, f"picks under the threshold: {misses}"


@pytest.mark.parametrize("length", [2112, 2100])
def test_rows_inside_the_causal_prefix_select_every_visible_key(length):
    # A first chunk: the rows that see under topk keys take all of them.
    _route_or_skip()
    q, k, w, mask = _inputs(length, length, 0)
    sel = idx_kernels.select(q, k, w, TOPK, 0, mask)
    assert sel is not None
    mx.eval(sel)
    picked = np.array(sel).astype(np.int64)[0, 0]
    for m in range(min(sel.shape[2], TOPK)):
        assert {int(i) for i in picked[m] if i <= m} == set(range(m + 1))


@pytest.mark.parametrize("topk", [0, 1024, 4096])
def test_unsupported_topk_widths_decline(topk):
    q, k, w, mask = _inputs(64, 4160, 4096)
    assert idx_kernels.select(q, k, w, topk, 4096, mask) is None


def test_keys_that_do_not_end_at_the_chunk_decline():
    # The top-k reads each row's causal prefix from the key count.
    q, k, w, mask = _inputs(64, 4160, 4096)
    assert idx_kernels.select(q, k[:, :, :4130], w, TOPK, 4096, None) is None


def test_fewer_keys_than_topk_declines():
    # The caller returns None before this point, but the route must not
    # depend on that: a radix select over too few rows has no answer.
    q, k, w, _ = _inputs(64, 1024, 0)
    assert idx_kernels.select(q, k, w, TOPK, 0, None) is None


def test_a_mask_the_kernel_cannot_rebuild_declines():
    q, k, w, mask = _inputs(64, 4160, 4096)
    assert idx_kernels.select(q, k, w, TOPK, 4096, mask[:, :16]) is None


def test_the_env_flag_returns_the_ops_path(monkeypatch):
    q, k, w, mask = _inputs(64, 4160, 4096)
    monkeypatch.setenv("GMLX_HY4_IDX_KERNEL", "0")
    assert idx_kernels.select(q, k, w, TOPK, 4096, mask) is None
