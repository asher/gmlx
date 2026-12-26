"""The MoE router's lane form (gmlx.load.router_one): the kernel
of router_one with each logit summed in another order, on bfloat16 rows.

- A logit is the float32 sum the module states: lane l of 32 adds the
  products of columns l * 4 + 128 * i in turn, then the lanes meet in a
  shuffle-down tree. Half-float products are exact in float32, so numpy
  gives the same bits.
- The picks and scores are kq.moe_router_topk's on those logits.
- Each logit is within a stated bound of the exact dot product, and so is
  kq's float32 router's: the two differ by rounding only.
- Up to 16 rows take it, each row with the sums, picks and scores it has
  alone.
- Rows that are not bfloat16 values, or other widths, keep kq's form, and
  so does a Qwen4 block under GMLX_Q4_ROUTER_F32.
Run on an Apple M5 Ultra (tensor-op units).
"""
from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest

import gmlx.load.modules as mods
import gmlx.load.router_one as ro
import gmlx.models.qwen4_exp.model as q4

if os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available():
    pytest.skip("the kernel needs a real GPU and a GPU default device",
                allow_module_level=True)

import mlx_kquant as kq  # noqa: E402

if not hasattr(kq, "moe_router_matmul_topk"):
    pytest.skip("needs kq's moe_router_matmul_topk", allow_module_level=True)


@pytest.fixture(autouse=True)
def _mma(monkeypatch):
    """kq's MMA form on any GPU, the levers read afresh."""
    monkeypatch.setenv("KQ_SKINNY_MMA", "1")
    monkeypatch.delenv("GMLX_ROUTER_ONE", raising=False)
    ro._mma.cache_clear()
    ro._on.cache_clear()
    yield
    ro._mma.cache_clear()
    ro._on.cache_clear()


def _rows(E, K, dt, seed):
    """One row as a norm leaves it and router rows of bfloat16 values at
    a trained router's scale, the shared gate's row last."""
    mx.random.seed(seed)
    x = mx.random.normal((1, K)).astype(dt)
    w = (mx.random.normal((E + 1, K)) * 0.02).astype(mx.bfloat16)
    return x, w.astype(mx.float32)


def _lane_sums(x, w):
    """The stated order in numpy float32: [E + 1] logits."""
    xa = np.array(x.astype(mx.float32))[0]
    wa = np.array(w)
    K = xa.size
    lanes = np.zeros((wa.shape[0], 32), np.float32)
    for i in range(K // 128):
        for tn in range(4):
            c = np.arange(32) * 4 + i * 128 + tn
            lanes += wa[:, c] * xa[c]
    for sn in (16, 8, 4, 2, 1):
        lanes[:, :32 - sn] += lanes[:, sn:].copy()
    return lanes[:, 0]


def _ulps(a, b):
    return mx.abs(a.view(mx.int32) - b.view(mx.int32)).max().item()


@pytest.mark.parametrize("E,R,K,dt,norm", [
    (256, 8, 2048, mx.bfloat16, True),
    (256, 8, 2048, mx.bfloat16, False),
    (256, 4, 2048, mx.float16, True),
    (64, 8, 1024, mx.bfloat16, True),
    (1024, 16, 2048, mx.bfloat16, True),
    (500, 10, 4096, mx.bfloat16, False),
])
def test_the_logits_sum_in_the_lane_order_and_route_as_the_op(E, R, K, dt, norm):
    for seed in range(6):
        x, w = _rows(E, K, dt, seed)
        w16 = ro.lane_rows(w)
        assert w16 is not None and w16.dtype == mx.bfloat16
        assert ro.takes_lane(x, w16, R)
        inds, sc, lg = ro._call_lane(1, E + 1, K, R, norm, x.dtype, x, w16)
        want = mx.array(_lane_sums(x, w))
        assert mx.array_equal(lg, want).item()
        ki, ks = kq.moe_router_topk(want[None], R, norm)
        assert mx.array_equal(inds, ki).item()
        assert _ulps(sc, ks) == 0


@pytest.mark.parametrize("M", [2, 3, 7, 16])
@pytest.mark.parametrize("E,R,K,dt,norm", [
    (256, 8, 2048, mx.bfloat16, True),
    (500, 10, 1024, mx.bfloat16, True),
    (256, 8, 2048, mx.float16, False),
])
def test_each_of_several_rows_routes_as_it_does_alone(M, E, R, K, dt, norm):
    """A batch row or a verify window's row has the logits, picks and
    scores of the row alone."""
    _, w = _rows(E, K, dt, 0)
    w16 = ro.lane_rows(w)
    xs = [_rows(E, K, dt, 200 + i)[0] for i in range(M)]
    x = mx.concatenate(xs)
    assert ro.takes_lane(x, w16, R)
    inds, sc, lg = ro._call_lane(M, E + 1, K, R, norm, x.dtype, x, w16)
    gi, gs = ro.router_topk_lane(x, w16, R, norm)
    assert mx.array_equal(gi, inds).item() and _ulps(gs, sc) == 0
    for m, xr in enumerate(xs):
        want = mx.array(_lane_sums(xr, w))
        assert mx.array_equal(lg.reshape(M, E + 1)[m], want).item()
        ai, asc = ro.router_topk_lane(xr, w16, R, norm)
        assert mx.array_equal(inds[m:m + 1], ai).item()
        assert _ulps(sc[m:m + 1], asc) == 0


def test_the_lane_logits_and_kq_s_are_within_rounding_of_the_dot_product():
    """Each float32 sum of n terms is within n * 2^-24 * sum(|w x|) of the
    exact value: 69 additions a lane logit (64 in a lane, 5 in the tree),
    taken as 2048 for both forms."""
    for seed in range(8):
        x, w = _rows(256, 2048, mx.bfloat16, 40 + seed)
        lane = np.array(ro._call_lane(1, 257, 2048, 8, True, x.dtype, x,
                                      ro.lane_rows(w))[2]).astype(np.float64)
        skinny = np.array(kq.skinny_matmul(x, w))[0].astype(np.float64)
        xa = np.array(x.astype(mx.float32)).astype(np.float64)[0]
        wa = np.array(w).astype(np.float64)
        exact = wa @ xa
        bound = 2048 * 2.0 ** -24 * (np.abs(wa) @ np.abs(xa))
        assert (np.abs(lane - exact) <= bound).all()
        assert (np.abs(skinny - exact) <= bound).all()
        assert np.abs(lane - exact).max() > 0 or np.abs(skinny - exact).max() > 0


def test_a_compiled_call_repeated_keeps_its_bits():
    _, w = _rows(256, 2048, mx.bfloat16, 0)
    w16 = ro.lane_rows(w)
    for seed in range(6):
        x, _ = _rows(256, 2048, mx.bfloat16, 100 + seed)
        inds, sc = ro.router_topk_lane(x, w16, 8, True)
        ki, ks = kq.moe_router_topk(mx.array(_lane_sums(x, w))[None], 8, True)
        assert mx.array_equal(inds, ki).item()
        assert _ulps(sc, ks) == 0


def test_calls_in_flight_at_once_count_apart():
    s2 = mx.new_thread_local_stream(mx.gpu)
    rows = [_rows(256, 2048, mx.bfloat16, seed) for seed in range(8)]
    outs = []
    for i, (x, w) in enumerate(rows):
        with mx.stream(s2 if i % 2 else mx.default_stream(mx.gpu)):
            outs.append(ro._call_lane(1, 257, 2048, 8, True, x.dtype, x,
                                      ro.lane_rows(w)))
    mx.eval(outs)
    for (x, w), (inds, sc, _) in zip(rows, outs):
        ki, ks = kq.moe_router_topk(mx.array(_lane_sums(x, w))[None], 8, True)
        assert mx.array_equal(inds, ki).item()
        assert _ulps(sc, ks) == 0


def test_rows_and_calls_the_lane_form_does_not_take(monkeypatch):
    x, w = _rows(256, 2048, mx.bfloat16, 0)
    w16 = ro.lane_rows(w)
    assert ro.takes_lane(x, w16, 8)
    assert ro.lane_rows(w + 1e-5) is None          # not bfloat16 values
    assert ro.lane_rows(_rows(256, 2056, mx.bfloat16, 0)[1]) is None
    assert ro.lane_rows(w16) is None                # the float32 rows only
    assert ro.takes_lane(mx.concatenate([x] * 32), w16, 8)
    assert not ro.takes_lane(mx.concatenate([x] * 33), w16, 8)
    assert not ro.takes_lane(x.astype(mx.float32), w16, 8)
    assert not ro.takes_lane(x, w16, 17)
    monkeypatch.setenv("GMLX_ROUTER_ONE", "0")
    ro._on.cache_clear()
    assert ro.lane_rows(w) is None
    assert not ro.takes_lane(x, w16, 8)


def test_the_fused_router_takes_the_lane_form_with_lane_rows(
        monkeypatch):
    seen_kq = []
    real_kq = kq.moe_router_matmul_topk

    def spy_kq(*a, **kw):
        seen_kq.append((a[0].shape[0], a[1].dtype))
        return real_kq(*a, **kw)

    seen_ro = []
    real_ro = ro.router_topk_lane

    def spy_ro(*a):
        seen_ro.append(a[0].shape[0])
        return real_ro(*a)

    monkeypatch.setattr(kq, "moe_router_matmul_topk", spy_kq)
    monkeypatch.setattr(ro, "router_topk_lane", spy_ro)
    x, w = _rows(256, 2048, mx.bfloat16, 0)
    w16 = ro.lane_rows(w)
    got = mods._router_topk(kq, x, w, 8, True, True, rc16=w16)
    ki, ks = kq.moe_router_topk(mx.array(_lane_sums(x, w))[None], 8, True)
    assert mx.array_equal(got[0], ki).item() and _ulps(got[1], ks) == 0
    assert seen_kq == [(1, mx.bfloat16)] and seen_ro == []
    # Two rows take it too, each row as alone.
    x2 = mx.concatenate([x, x])
    g = mods._router_topk(kq, x2, w, 8, True, True, rc16=w16)
    assert mx.array_equal(g[0][1:], ki).item() and _ulps(g[1][1:], ks) == 0
    assert seen_kq == [(1, mx.bfloat16), (2, mx.bfloat16)] and seen_ro == []
    # Past 32 rows or with no lane rows: kq's float32 bits. A block that does
    # not opt in routes as it does without lane rows.
    x33 = mx.concatenate([x] * 33)
    for xs, r16 in ((x33, w16), (x, None)):
        g = mods._router_topk(kq, xs, w, 8, True, True, rc16=r16)
        k = mods._router_topk(kq, xs, w, 8, True, True)
        assert mx.array_equal(g[0], k[0]).item() and _ulps(g[1], k[1]) == 0
    g = mods._router_topk(kq, x, w, 8, True, False, rc16=w16)
    k = mods._router_topk(kq, x, w, 8, True, False)
    assert mx.array_equal(g[0], k[0]).item() and _ulps(g[1], k[1]) == 0


D, N, E, TOP = 256, 128, 16, 4


def _block(seed=3):
    """A Qwen4 block as a file loads it: bfloat16 stacks and a float32
    router whose rows are bfloat16 values."""
    args = q4.ModelArgs(hidden_size=D, num_hidden_layers=1, num_experts=E,
                        num_experts_per_tok=TOP, moe_intermediate_size=N,
                        shared_expert_intermediate_size=N)
    mx.random.seed(seed)
    b = q4.SparseMoeBlock(args)
    b.set_dtype(mx.bfloat16)
    b.gate.weight = (b.gate.weight * 8.0).astype(mx.bfloat16).astype(mx.float32)
    b.shared_expert_gate.weight = b.shared_expert_gate.weight.astype(
        mx.bfloat16).astype(mx.float32)
    b.eval()
    mx.eval(b.parameters())
    return b


def _routed(monkeypatch, b, x):
    """The block's output and the router calls it made: (rows, lane)."""
    seen = []
    real = mods._router_topk

    def spy(kqm, xf, rc, top_k, norm, mm=False, rc16=None):
        seen.append((xf.shape[0], rc16 is not None))
        return real(kqm, xf, rc, top_k, norm, mm, rc16=rc16)

    monkeypatch.setattr(mods, "_router_topk", spy)
    y = b(x)
    mx.eval(y)
    monkeypatch.setattr(mods, "_router_topk", real)
    return y, seen


def _spy_lane(monkeypatch):
    """Spy on kq.moe_router_matmul_topk when called with a half-float weight.
    Returns a list of (xf, rc16, (inds, sc))."""
    calls = []
    real = kq.moe_router_matmul_topk

    def spy(xf, w, *a, **kw):
        out = real(xf, w, *a, **kw)
        if w.dtype in (mx.float16, mx.bfloat16):
            calls.append((xf, w, out))
        return out

    monkeypatch.setattr(kq, "moe_router_matmul_topk", spy)
    return calls


def test_a_qwen4_block_routes_one_row_in_the_lane_form_and_the_lever_keeps_kq_s(
        monkeypatch):
    mx.random.seed(9)
    x = mx.random.normal((1, 1, D)).astype(mx.bfloat16)
    ran = _spy_lane(monkeypatch)
    y, seen = _routed(monkeypatch, _block(), x)
    assert seen == [(1, True)] and [c[0].shape[0] for c in ran] == [1]
    monkeypatch.setattr(q4, "_ROUTER_F32", True)
    y32, seen32 = _routed(monkeypatch, _block(), x)
    assert seen32 == [(1, False)] and [c[0].shape[0] for c in ran] == [1]
    # The two routes differ by logit rounding: the same experts here, and
    # outputs a half-float step apart at most.
    a = np.array(y.astype(mx.float32)).astype(np.float64)
    c = np.array(y32.astype(mx.float32)).astype(np.float64)
    assert np.linalg.norm(a - c) <= 1e-2 * np.linalg.norm(c)


def test_a_qwen4_block_whose_rows_are_not_bfloat16_values_keeps_kq_s_form(
        monkeypatch):
    b = _block()
    b.gate.weight = b.gate.weight + 1e-5
    mx.eval(b.gate.weight)
    mx.random.seed(9)
    x = mx.random.normal((1, 1, D)).astype(mx.bfloat16)
    _, seen = _routed(monkeypatch, b, x)
    assert seen == [(1, False)]


def _kq_block(seed=5, exact=True):
    """A Qwen4 block as a k-quant file loads it: q8_0 expert stacks behind
    the fused block, a float32 router of bfloat16 values."""
    from types import SimpleNamespace

    import mlx.nn as nn
    from mlx_kquant.nn import KQuantSwitchLinear

    class _Layer(nn.Module):
        def __init__(self, block):
            super().__init__()
            self.mlp = block

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    b = q4.SparseMoeBlock(SimpleNamespace(
        hidden_size=D, moe_intermediate_size=N,
        shared_expert_intermediate_size=N, norm_topk_prob=True,
        num_experts=E, num_experts_per_tok=TOP))
    for name, (o, i) in (("gate_proj", (N, D)), ("up_proj", (N, D)),
                         ("down_proj", (D, N))):
        leaf = KQuantSwitchLinear(E, o, i, False, "q8_0")
        w = mx.array((rng.standard_normal((E, o, i)) * 0.05).astype(np.float32))
        leaf.weight, leaf.scales = kq.quantize(w, "q8_0")
        setattr(b.switch_mlp, name, leaf)
    b.shared_expert.set_dtype(mx.bfloat16)
    b.gate.weight = (b.gate.weight * 8.0).astype(mx.bfloat16).astype(mx.float32)
    b.shared_expert_gate.weight = b.shared_expert_gate.weight.astype(
        mx.bfloat16).astype(mx.float32)
    if not exact:
        b.gate.weight = b.gate.weight + 1e-5
    b.eval()
    layer = _Layer(b)
    mods.install_fused_moe_glu(layer)
    mx.eval(layer.parameters())
    assert type(layer.mlp).__name__ == "_FusedKQuantMoeBlock"
    return layer.mlp


def test_a_k_quant_qwen4_block_routes_one_row_in_the_lane_form(monkeypatch):
    mx.random.seed(11)
    x = mx.random.normal((1, 1, D)).astype(mx.bfloat16)
    picks = _spy_lane(monkeypatch)
    b = _kq_block()
    y, seen = _routed(monkeypatch, b, x)
    assert seen == [(1, True)] and len(picks) == 1
    xf, rc16, (inds, sc) = picks[0]
    ki, ks = kq.moe_router_topk(
        mx.array(_lane_sums(xf, rc16.astype(mx.float32)))[None], TOP, True)
    assert mx.array_equal(inds, ki).item() and _ulps(sc, ks) == 0
    # The lane rows are made once for the block's router rows.
    _, again = _routed(monkeypatch, b, x)
    assert again == [(1, True)] and picks[1][1] is rc16
    # The lever: kq's sums, an output a logit rounding away at most.
    monkeypatch.setattr(q4.SparseMoeBlock, "kq_router_lane", False)
    y32, seen32 = _routed(monkeypatch, _kq_block(), x)
    assert seen32 == [(1, False)] and len(picks) == 2
    a = np.array(y.astype(mx.float32)).astype(np.float64)
    c = np.array(y32.astype(mx.float32)).astype(np.float64)
    assert np.linalg.norm(a - c) <= 1e-2 * np.linalg.norm(c)


def test_a_k_quant_qwen4_block_keeps_kq_s_form_off_the_lane_case(monkeypatch):
    mx.random.seed(11)
    x = mx.random.normal((1, 1, D)).astype(mx.bfloat16)
    _, seen = _routed(monkeypatch, _kq_block(exact=False), x)
    assert seen == [(1, False)]


@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float32])
def test_a_k_quant_qwen4_block_routes_a_row_the_same_alone_and_in_a_batch(
        monkeypatch, dt):
    """In a call of up to 16 rows (concurrent requests, a drafter's verify
    window) a request decodes with the experts it has alone. float32 is the
    hyper-connection stream's dtype, which the block casts before it
    routes."""
    picks = _spy_lane(monkeypatch)
    b = _kq_block()
    mx.random.seed(13)
    x = mx.random.normal((1, 5, D)).astype(mx.bfloat16).astype(dt)
    y = b(x)
    mx.eval(y)
    assert len(picks) == 1 and picks[0][2][0].shape == (5, TOP)
    for m in range(5):
        ym = b(x[:, m:m + 1])
        mx.eval(ym)
        ai, asc = picks[-1][2]
        assert mx.array_equal(picks[0][2][0][m:m + 1], ai).item()
        assert _ulps(picks[0][2][1][m:m + 1], asc) == 0
    assert len(picks) == 6


def test_the_flag_read_at_import_keeps_kq_s_form_on_both_blocks():
    import subprocess
    import sys

    code = ("import gmlx.models.qwen4_exp.model as q4;"
            "print(q4._ROUTER_F32, q4.SparseMoeBlock.kq_router_lane)")
    for val, want in (("1", "True False"), ("0", "False True")):
        r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True,
                           env={**os.environ, "GMLX_Q4_ROUTER_F32": val})
        assert r.returncode == 0, r.stderr
        assert r.stdout.split("\n")[-2] == want, r.stdout


@pytest.mark.parametrize("rows,lane", [(32, True), (33, False)])
def test_the_blocks_pass_lane_rows_through_32_rows(monkeypatch, rows, lane):
    """Both blocks take the lane form through 32 rows a call and kq's or
    the stock router past it."""
    ran = _spy_lane(monkeypatch)
    mx.random.seed(17)
    x = mx.random.normal((1, rows, D)).astype(mx.bfloat16)
    for b in (_kq_block(), _block()):
        ran.clear()
        y = b(x)
        mx.eval(y)
        got = [c[0].shape[0] for c in ran]
        assert got == ([rows] if lane else []), (type(b).__name__, got)


def test_a_plain_qwen4_block_routes_a_row_the_same_alone_and_in_a_batch(
        monkeypatch):
    picks = _spy_lane(monkeypatch)
    b = _block()
    mx.random.seed(19)
    x = mx.random.normal((1, 5, D)).astype(mx.bfloat16)
    mx.eval(b(x))
    assert len(picks) == 1 and picks[0][2][0].shape == (5, TOP)
    for m in range(5):
        mx.eval(b(x[:, m:m + 1]))
        ai, asc = picks[-1][2]
        assert mx.array_equal(picks[0][2][0][m:m + 1], ai).item()
        assert _ulps(picks[0][2][1][m:m + 1], asc) == 0


def test_dropping_the_fused_wires_drops_the_lane_rows():
    b = _kq_block()
    mx.random.seed(11)
    mx.eval(b(mx.random.normal((1, 1, D)).astype(mx.bfloat16)))
    assert vars(b).get("_kq_router_cat16") is not None
    assert "_kq_router_cat16" in mods._FUSED_WIRE_SLOTS
