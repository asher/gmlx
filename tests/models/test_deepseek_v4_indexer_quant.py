#!/usr/bin/env python3
"""Quantized-operand indexer scoring (indexer_q) integration wiring.

The prefill indexer arm can score on the QAT codes+scales directly
(int8 tensor-op MMA in mlx-kquant) instead of the round-tripped fp16
operands. Losslessness rests on a precondition -- pool rows are FP4-grid
fixed points -- certified once per process and guarded by permanent
disarm. These tests pin the gmlx wiring: selection equality vs the fp16
kernel arm, the grid certificate, off-grid disarm, and the kill switch.

Selection equality is asserted as (a) bit-equal score tensors between the
two arms -- the lossless contract -- and (b) equal selected-score
multisets. Raw index sets are NOT compared: dsa_topk_indices breaks exact
score ties nondeterministically across allocations (same artifact family
as the parity-test logit-tie gotcha), and synthetic on-grid data ties
freely at the k boundary.
Metal-only; skipped when the ops are absent."""

from __future__ import annotations

import os

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import pytest

import gmlx.models.deepseek_v4.model as md

kq = pytest.importorskip("mlx_kquant")

_SYMS = md._DSA_SYMS["indexer_q"]
pytestmark = [
    pytest.mark.skipif(
        not all(hasattr(kq, s) for s in _SYMS),
        reason="mlx-kquant lacks indexer_q ops",
    ),
    pytest.mark.skipif(
        # Metal present is not enough: KQUANT_FORCE_CPU pins the default
        # device to CPU, where the indexer_q ops have no implementation.
        not mx.metal.is_available() or bool(os.environ.get("KQUANT_FORCE_CPU")),
        reason="requires Metal (indexer_q ops are GPU-only)",
    ),
]

# dsa_indexer_scores_q throws from eval_gpu on non-NAX devices (m3/m4-class
# GPUs), so the quant-arm integration tests can only run where the kernel
# can. The probe-gate tests below run everywhere.
_HAS_NAX = bool(getattr(kq, "nax_available", lambda: False)())
_needs_nax = pytest.mark.skipif(
    not _HAS_NAX,
    reason="indexer_q kernel requires tensor-op (NAX) hardware",
)

H, D, HID, L, P = 64, 128, 256, 64, 4096


@pytest.fixture(autouse=True)
def _fresh_dsa_state(monkeypatch):
    monkeypatch.setattr(
        md, "_dsa_state", {k: None for k in md._dsa_state}
    )
    monkeypatch.setattr(md, "_pool_grid_certified", False)
    monkeypatch.delenv("GMLX_DSA_INDEXER_Q", raising=False)


def _indexer_stub():
    idx = md.Indexer.__new__(md.Indexer)
    idx.n_heads = H
    idx.head_dim = D
    idx.index_topk = 512
    idx.scale = D ** -0.5
    idx.weights_proj = nn.Linear(HID, H, bias=False)
    idx.weights_proj.weight = idx.weights_proj.weight.astype(mx.float16)
    return idx


def _topk_score_spy(monkeypatch):
    """Record the score tensor each _kernel_topk arm hands to topk."""
    import mlx_kquant as kq

    seen = []
    orig = kq.dsa_topk_indices

    def spy(scores, k, **kw):
        mx.eval(scores)
        seen.append(np.array(scores.astype(mx.float32)))
        return orig(scores, k, **kw)

    monkeypatch.setattr(kq, "dsa_topk_indices", spy)
    return seen


def _selection_equivalent(scores, sel_a, sel_b):
    """Same scores + same selected-score multiset per row == equivalent
    selection up to exact ties."""
    s = scores[0, 0]
    a = np.sort(np.take_along_axis(s, np.array(sel_a)[0].astype(int), -1), -1)
    b = np.sort(np.take_along_axis(s, np.array(sel_b)[0].astype(int), -1), -1)
    return bool((a == b).all())


def _operands(seed=7, on_grid=True):
    mx.random.seed(seed)
    x = mx.random.normal((1, L, HID)).astype(mx.float16)
    q_raw = mx.random.normal((1, H, L, D)).astype(mx.float16)
    q = md._indexer_qat_roundtrip(q_raw)
    q_quant = kq.dsa_indexer_qat_quant(q_raw)
    pooled = mx.random.normal((1, P, D)).astype(mx.float16)
    if on_grid:
        pooled = md._fp4_e2m1_roundtrip(pooled)
    mx.eval(x, q, pooled, *q_quant)
    return x, q, q_quant, pooled


@_needs_nax
def test_quant_arm_matches_fp16_arm(monkeypatch):
    idx = _indexer_stub()
    x, q, q_quant, pooled = _operands()
    seen = _topk_score_spy(monkeypatch)
    got_q = idx._kernel_topk(x, q, pooled, None, 512, 1 << 20,
                             q_quant=q_quant)
    assert got_q is not None
    assert md._dsa_state["indexer_q"] is True
    assert md._pool_grid_certified is True

    monkeypatch.setitem(md._dsa_state, "indexer_q", False)
    got_f = idx._kernel_topk(x, q, pooled, None, 512, 1 << 20,
                             q_quant=None)
    assert got_f is not None
    s_quant, s_f16 = seen
    assert (s_quant == s_f16).all()  # the lossless contract, bit-level
    assert _selection_equivalent(s_f16, got_q, got_f)


@_needs_nax
def test_offgrid_pool_disarms_and_falls_back(monkeypatch, capsys):
    idx = _indexer_stub()
    x, q, q_quant, pooled = _operands(on_grid=False)
    seen = _topk_score_spy(monkeypatch)
    got = idx._kernel_topk(x, q, pooled, None, 512, 1 << 20,
                           q_quant=q_quant)
    assert got is not None  # fp16 kernel arm answered
    assert md._dsa_state["indexer_q"] is False
    assert md._pool_grid_certified is False
    assert "indexer_q" in capsys.readouterr().err

    got_f = idx._kernel_topk(x, q, pooled, None, 512, 1 << 20,
                             q_quant=None)
    s_a, s_b = seen
    assert (s_a == s_b).all()
    assert _selection_equivalent(s_a, got, got_f)


def test_grid_certificate_memoizes_success_only(monkeypatch):
    rows = md._fp4_e2m1_roundtrip(
        mx.random.normal((1, 512, D)).astype(mx.float16)
    )
    assert md._pool_rows_on_grid(rows) is True
    assert md._pool_grid_certified is True

    monkeypatch.setattr(md, "_pool_grid_certified", False)
    off = mx.random.normal((1, 512, D)).astype(mx.float16)
    assert md._pool_rows_on_grid(off) is False
    assert md._pool_grid_certified is False


def test_kill_switch_disables_probe(monkeypatch):
    monkeypatch.setenv("GMLX_DSA_INDEXER_Q", "0")
    assert md._dsa_probe("indexer_q") is False


def test_probe_refuses_indexer_q_without_nax(monkeypatch):
    # The m3-class crash: dsa_indexer_scores_q throws from eval_gpu, after
    # the graph-build try/except has returned, so arming on symbols alone
    # crashes the first prefill whose pool crosses the kernel threshold.
    monkeypatch.setattr(kq, "nax_available", lambda: False)
    assert md._dsa_probe("indexer_q") is False


def test_probe_arms_indexer_q_with_nax(monkeypatch):
    monkeypatch.setattr(kq, "nax_available", lambda: True)
    assert md._dsa_probe("indexer_q") is True


def test_probe_treats_missing_nax_symbol_as_no(monkeypatch):
    monkeypatch.delattr(kq, "nax_available", raising=False)
    assert md._dsa_probe("indexer_q") is False


def test_probe_nax_gate_leaves_fp16_paths_alone(monkeypatch):
    monkeypatch.setattr(kq, "nax_available", lambda: False)
    assert md._dsa_probe("indexer") is True


@_needs_nax
def test_unaligned_width_pads_quant_operands(monkeypatch):
    idx = _indexer_stub()
    mx.random.seed(11)
    l_odd = 96  # not a 64 multiple -> pad_l = 32
    x = mx.random.normal((1, l_odd, HID)).astype(mx.float16)
    q_raw = mx.random.normal((1, H, l_odd, D)).astype(mx.float16)
    q = md._indexer_qat_roundtrip(q_raw)
    q_quant = kq.dsa_indexer_qat_quant(q_raw)
    pooled = md._fp4_e2m1_roundtrip(
        mx.random.normal((1, P - 32, D)).astype(mx.float16)
    )  # unaligned P too
    seen = _topk_score_spy(monkeypatch)
    got_q = idx._kernel_topk(x, q, pooled, None, 512, 1 << 20,
                             q_quant=q_quant)
    assert got_q is not None and md._dsa_state["indexer_q"] is True
    monkeypatch.setitem(md._dsa_state, "indexer_q", False)
    got_f = idx._kernel_topk(x, q, pooled, None, 512, 1 << 20,
                             q_quant=None)
    s_quant, s_f16 = seen
    assert s_quant.shape == s_f16.shape == (1, 1, l_odd, P - 32)
    assert (s_quant == s_f16).all()
    assert _selection_equivalent(s_f16, got_q, got_f)


def test_warm_compiles_all_armed_groups():
    n = md.warm_kernel_pipelines()
    # qat + scores/topk chain + decode (+ quant chain on NAX hardware)
    assert n >= 3
    assert md._dsa_state["indexer"] is True
    # The probe hardware-gates indexer_q: armed on NAX, refused otherwise.
    assert md._dsa_state["indexer_q"] is _HAS_NAX
    assert md._pool_grid_certified is False  # warm never certifies


def test_warm_kill_switch(monkeypatch):
    monkeypatch.setenv("GMLX_DSA_WARM", "0")
    assert md.warm_kernel_pipelines() == 0
    assert md._dsa_state["indexer"] is None  # not even probed


def test_warm_swallows_failures_without_disarming(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("warm failure")

    monkeypatch.setattr(kq, "dsa_indexer_scores", boom)
    monkeypatch.setattr(kq, "dsa_indexer_scores_q", boom)
    n = md.warm_kernel_pipelines()  # must not raise
    assert md._dsa_state["indexer"] is True
    assert md._dsa_state["indexer_q"] is _HAS_NAX
    assert n >= 1  # qat and decode still warmed


def test_prefill_arm_scores_a_narrowed_batch_pool_dense(monkeypatch):
    """A verify-width step of a batch whose widest row left scores the
    pool's dense buffer, not the narrowed prefix the kernel would copy
    whole, and hands top-k the scores the narrowed pool gives."""
    from gmlx.models.deepseek_v4.cache import (
        DS4BatchPoolingCache,
        DS4PoolingCache,
        dense_pool_keys,
    )

    idx = _indexer_stub()
    mx.random.seed(31)
    rows = []
    for n in (2100, 2048, 2000):
        c = DS4PoolingCache(4, lookback=False)
        c.pooled = mx.random.normal((1, n, D)).astype(mx.float16)
        rows.append(c)
    Lv = 6
    x = mx.random.normal((2, Lv, HID)).astype(mx.float16)
    q = mx.random.normal((2, H, Lv, D)).astype(mx.float16)
    offset = mx.array([8192, 8000])

    real = kq.dsa_indexer_scores
    widths = []

    def spy(qq, keys, *a, **kw):
        widths.append(keys.shape[2])
        return real(qq, keys, *a, **kw)

    monkeypatch.setattr(kq, "dsa_indexer_scores", spy)
    seen = _topk_score_spy(monkeypatch)
    for compact in (False, True):
        batch = DS4BatchPoolingCache.merge(rows)
        batch.filter(mx.array([1, 2], dtype=mx.int32))
        assert batch.size() == 2048 and batch.buffer.shape[1] == 2100
        if compact:
            batch.pooled = mx.contiguous(batch.pooled)
        pooled = batch.pooled
        widths.clear()
        top = idx._kernel_topk(
            x, q, pooled, batch.make_mask(Lv, offset), 512, offset,
            dense=dense_pool_keys(batch, pooled))
        assert top is not None
        mx.eval(top)
        assert widths == [2048 if compact else 2112]
    assert len(seen) == 2
    np.testing.assert_array_equal(seen[0], seen[1])
