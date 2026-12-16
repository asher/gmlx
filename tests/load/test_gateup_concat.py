#!/usr/bin/env python3
"""Prefill gate+up concat parity. install_fused_moe_glu stamps _kq_gate_up
(one KQuantSwitchLinear over the concatenated [gate; up] wire bytes) and the
sorted-prefill branch routes through it; the output must be bit-exact vs the
stock two-gather path, because the concat only changes which rows one gather
touches, never any row's accumulation."""
from __future__ import annotations

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import pytest

from gguf import quants
from gguf.constants import GGMLQuantizationType as GT
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU

import gmlx.load.modules as modules

# A Mac of 16 GB, as most users run (tests/host_box.py).
pytestmark = pytest.mark.host_gb(16)

DIM, HID, E = 256, 256, 8


class _Holder(nn.Module):
    def __init__(self, glu):
        super().__init__()
        self.experts = glu


def _q8_wire(rng, rows, cols):
    wf = rng.standard_normal((rows, cols), dtype=np.float32)
    return quants.quantize(wf, GT.Q8_0).astype(np.uint8)


def _wire(rng, rows, cols, codec):
    if codec == "q8_0":
        return _q8_wire(rng, rows, cols)
    import mlx_kquant as kq
    w, _ = kq.quantize(mx.array(
        rng.standard_normal((rows, cols), dtype=np.float32)), codec)
    return np.array(w)


def _write_wire(rng, model, codec="q8_0"):
    for proj, cols in (("gate_proj", DIM), ("up_proj", DIM),
                       ("down_proj", HID)):
        leaf = getattr(model.experts, proj)
        rows = leaf.weight.shape[1]
        wire = np.stack(
            [_wire(rng, rows, cols, codec) for _ in range(E)], 0)
        assert wire.shape == tuple(leaf.weight.shape)
        leaf.weight = mx.array(wire)


def _build(rng, weights_after_install=False, codec="q8_0"):
    import mlx_kquant as kq
    if not hasattr(kq, "moe_glu_gather_kq"):
        pytest.skip("mlx_kquant without fused MoE kernels")
    model = _Holder(SwitchGLU(DIM, HID, E))
    model.eval()  # training=True would skip the concat path entirely
    meta = {f"experts.{p}.weight": codec
            for p in ("gate_proj", "up_proj", "down_proj")}
    modules.install_kquant_modules(model, meta)
    if weights_after_install:
        # loader order: module install first, weight update afterwards
        assert modules.install_fused_moe_glu(model) == 1
        _write_wire(rng, model, codec)
    else:
        _write_wire(rng, model, codec)
        assert modules.install_fused_moe_glu(model) == 1
    return model


def _prefill_inputs(rng, tokens, k=4):
    x = mx.array(rng.standard_normal((1, tokens, DIM)).astype(np.float16))
    inds = mx.array(rng.integers(0, E, (1, tokens, k)).astype(np.uint32))
    return x, inds


@pytest.mark.parametrize("tokens", [16, 150])
@pytest.mark.parametrize("weights_after_install", [False, True])
def test_concat_prefill_matches_stock(tokens, weights_after_install,
                                      monkeypatch):
    rng = np.random.default_rng(7)
    model = _build(rng, weights_after_install=weights_after_install)
    # install only stamps the pending flag; the concat is built from the
    # live wire bytes on the first sorted-prefill call (the loader writes
    # weights after module install, so an eager build would freeze the
    # ctor placeholders)
    assert getattr(model.experts, "_kq_gate_up", None) is None
    assert model.experts._kq_gate_up_pending
    x, inds = _prefill_inputs(rng, tokens)  # tokens*4 >= 64: sorted prefill
    y_concat = model.experts(x, inds)
    mx.eval(y_concat)
    gu = model.experts._kq_gate_up
    assert gu is not None and not model.experts._kq_gate_up_pending
    assert gu.weight.shape == (E, 2 * HID, model.experts.gate_proj.weight.shape[2])
    monkeypatch.setattr(modules, "_GATEUP_CONCAT_ENABLED", False)
    y_stock = model.experts(x, inds)
    mx.eval(y_stock)
    assert y_concat.dtype == y_stock.dtype
    assert np.array_equal(np.array(y_concat), np.array(y_stock)), (
        np.abs(np.array(y_concat, np.float32)
               - np.array(y_stock, np.float32)).max())


def test_concat_bypassed_under_weight_swap():
    """A feeder swap binds a staging slot's bytes (arena: slot order, ids
    are slot ids) through swapped_weights; the sorted-prefill call must
    gather from the bound weights, never from the resident concat, and
    must not build the concat from the slot. Outputs under the swap equal
    the unswapped call with expert ids, and the concat serves again once
    the originals are restored."""
    from gmlx.stream.feeder_common import swapped_weights
    rng = np.random.default_rng(5)
    model = _build(rng)
    glu = model.experts
    entry = {k: (glu,) for k in ("gate", "up", "down")}
    perm = rng.permutation(E)
    inv = np.argsort(perm)
    views = {k: getattr(glu, f"{k}_proj").weight[mx.array(perm)]
             for k in ("gate", "up", "down")}
    mx.eval(*views.values())
    x, inds = _prefill_inputs(rng, 64)  # 256 routed rows: sorted prefill
    slot_ids = mx.array(inv.astype(np.uint32))[inds]
    # swap before any concat exists: nothing is built from the slot
    with swapped_weights(entry, views):
        assert glu._kq_weights_swapped
        y_swap_first = glu(x, slot_ids)
        mx.eval(y_swap_first)
    assert not glu._kq_weights_swapped
    assert getattr(glu, "_kq_gate_up", None) is None
    assert glu._kq_gate_up_pending
    y_ref = glu(x, inds)  # builds the concat in expert order
    mx.eval(y_ref)
    assert glu._kq_gate_up is not None
    assert np.array_equal(np.array(y_swap_first), np.array(y_ref))
    with swapped_weights(entry, views):
        y_swap = glu(x, slot_ids)
        mx.eval(y_swap)
    assert np.array_equal(np.array(y_swap), np.array(y_ref))
    y_after = glu(x, inds)
    mx.eval(y_after)
    assert np.array_equal(np.array(y_after), np.array(y_ref))

def test_concat_skipped_when_disabled(monkeypatch):
    monkeypatch.setattr(modules, "_GATEUP_CONCAT_ENABLED", False)
    model = _build(np.random.default_rng(7))
    assert getattr(model.experts, "_kq_gate_up", None) is None
    assert not getattr(model.experts, "_kq_gate_up_pending", False)


def test_decode_width_ignores_concat():
    rng = np.random.default_rng(7)
    model = _build(rng)
    x, inds = _prefill_inputs(rng, 4)  # 16 routed rows < 64: decode widths
    y = model.experts(x, inds)
    mx.eval(y)
    assert y.shape == (1, 4, 4, DIM)


def _prefill_rows(rng, tokens):
    x, inds = _prefill_inputs(rng, tokens)
    return x, inds


@pytest.mark.parametrize("fits", [True, False])
def test_concat_build_honors_headroom(monkeypatch, fits):
    """The copy is built at the first sorted-prefill call only when live
    memory plus the copy leaves the headroom under the memory ceiling;
    otherwise the module drops its pending stamp and the stock two-gather
    path serves the call (same outputs, no resident copy)."""
    rng = np.random.default_rng(11)
    model = _build(rng)
    assert getattr(model.experts, "_kq_gate_up_pending", False)
    cost = (model.experts.gate_proj.weight.nbytes
            + model.experts.up_proj.weight.nbytes)
    room = 1e9
    monkeypatch.setattr(modules, "_GATEUP_CONCAT_HEADROOM_GB", room / 1e9)
    monkeypatch.setattr(modules, "_GATEUP_SKIP_LOGGED", False)
    slack = 1e6 if fits else -1e6
    monkeypatch.setattr(
        modules, "_memory_ceiling_bytes",
        lambda: mx.get_active_memory() + cost + room + slack)
    x, inds = _prefill_rows(rng, 64)
    y = model.experts(x, inds)
    mx.eval(y)
    built = getattr(model.experts, "_kq_gate_up", None) is not None
    assert built == fits
    assert not getattr(model.experts, "_kq_gate_up_pending", False)


def test_concat_headroom_check_off_when_zero(monkeypatch):
    rng = np.random.default_rng(11)
    model = _build(rng)
    monkeypatch.setattr(modules, "_GATEUP_CONCAT_HEADROOM_GB", 0.0)
    monkeypatch.setattr(modules, "_memory_ceiling_bytes", lambda: 1.0)
    x, inds = _prefill_rows(rng, 64)
    mx.eval(model.experts(x, inds))
    assert getattr(model.experts, "_kq_gate_up", None) is not None


@pytest.mark.parametrize("concat", [True, False])
@pytest.mark.parametrize("tokens", [16, 150])
def test_prefill_mix_matches_eager(tokens, concat, monkeypatch):
    """With routing scores, the sorted-prefill path returns the mixed
    [B, T, N] through kq.gather_mix on both the gate+up concat path and
    the stock two-gather path; it matches the eager unsort, score
    multiply and sum over slots."""
    import mlx_kquant as kq
    if not hasattr(kq, "gather_mix"):
        pytest.skip("mlx_kquant without gather_mix")
    monkeypatch.setattr(modules, "_GATEUP_CONCAT_ENABLED", concat)
    rng = np.random.default_rng(11)
    model = _build(rng)
    x, inds = _prefill_inputs(rng, tokens)
    scores = mx.array(rng.random((1, tokens, 4)).astype(np.float16))
    y_fused = model.experts(x, inds, scores)
    mx.eval(y_fused)
    assert y_fused.shape == (1, tokens, DIM)
    monkeypatch.setattr(modules, "_MIX_PREFILL_ENABLED", False)
    y_eager = model.experts(x, inds, scores)
    mx.eval(y_eager)
    assert y_eager.shape == y_fused.shape and y_eager.dtype == y_fused.dtype
    a = np.array(y_fused, np.float32)
    b = np.array(y_eager, np.float32)
    assert np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-9) < 5e-3


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("concat", [True, False])
def test_prefill_row_map_matches_the_sorted_copy(concat, batch, monkeypatch):
    """Where mlx-kquant reads the rows through the sort's row map, the
    sorted prefill writes the bits of the path that builds the sorted copy
    of the activations, on the gate+up concat and on the two gathers."""
    from mlx_kquant.nn import KQuantSwitchLinear
    if not getattr(KQuantSwitchLinear, "takes_x_rows", False):
        pytest.skip("mlx_kquant without x_rows")
    monkeypatch.setattr(modules, "_GATEUP_CONCAT_ENABLED", concat)
    rng = np.random.default_rng(13)
    model = _build(rng)
    x = mx.array(rng.standard_normal((batch, 150, DIM)).astype(np.float16))
    inds = mx.array(rng.integers(0, E, (batch, 150, 4)).astype(np.uint32))
    scores = mx.array(rng.random((batch, 150, 4)).astype(np.float16))
    mapped = []
    real = KQuantSwitchLinear._sorted_expert_gemm

    def spy(self, x, indices, x_rows=None, tile_maps=None):
        mapped.append(x_rows is not None)
        return real(self, x, indices, x_rows, tile_maps=tile_maps)

    monkeypatch.setattr(KQuantSwitchLinear, "_sorted_expert_gemm", spy)
    y_map = model.experts(x, inds, scores)
    mx.eval(y_map)
    # gate and up read through the map (one concat gather or two); the down
    # gather's input is already sorted
    assert mapped == ([True, False] if concat else [True, True, False])
    monkeypatch.setattr(modules, "_ROW_MAP_ENABLED", False)
    mapped.clear()
    y_copy = model.experts(x, inds, scores)
    mx.eval(y_copy)
    assert not any(mapped)
    assert y_map.shape == y_copy.shape == (batch, 150, DIM)
    assert mx.array_equal(y_map, y_copy).item()


@pytest.mark.parametrize("concat", [True, False])
@pytest.mark.parametrize("codec,mapped", [
    ("q8_0", True), ("q4_1", True), ("q4_k", False), ("q6_k", False)])
def test_the_sorted_copy_is_the_default_on_q4_k_and_q6_k(
        codec, mapped, concat, monkeypatch):
    """Unset, the sorted prefill builds the sorted copy for q4_k and q6_k
    experts, where it measured faster, and reads the other codecs through
    the row map; GMLX_MOE_ROW_MAP=1 maps every codec and 0 copies for
    every codec. Every way writes the same bits."""
    from mlx_kquant.nn import KQuantSwitchLinear
    if not getattr(KQuantSwitchLinear, "takes_x_rows", False):
        pytest.skip("mlx_kquant without x_rows")
    monkeypatch.setattr(modules, "_GATEUP_CONCAT_ENABLED", concat)
    monkeypatch.setattr(modules, "_ROW_MAP_ENABLED", None)
    rng = np.random.default_rng(17)
    model = _build(rng, codec=codec)
    x = mx.array(rng.standard_normal((1, 150, DIM)).astype(np.float16))
    inds = mx.array(rng.integers(0, E, (1, 150, 4)).astype(np.uint32))
    scores = mx.array(rng.random((1, 150, 4)).astype(np.float16))
    seen = []
    real = KQuantSwitchLinear._sorted_expert_gemm

    def spy(self, x, indices, x_rows=None, tile_maps=None):
        seen.append(x_rows is not None)
        return real(self, x, indices, x_rows, tile_maps=tile_maps)

    monkeypatch.setattr(KQuantSwitchLinear, "_sorted_expert_gemm", spy)
    gates = 1 if concat else 2
    outs = []
    for lever, want in ((None, mapped), (True, True), (False, False)):
        monkeypatch.setattr(modules, "_ROW_MAP_ENABLED", lever)
        seen.clear()
        outs.append(model.experts(x, inds, scores))
        mx.eval(outs[-1])
        assert seen == [want] * gates + [False], (lever, seen)
    assert all(mx.array_equal(outs[0], y).item() for y in outs[1:])
