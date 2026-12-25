"""The fused MoE router of one row as one kernel (gmlx.load.router_one)
gives the bits of kq's moe_router_matmul_topk, the op it copies:

- the logits are kq.skinny_matmul's (the MMA form, forced on any GPU by
  kq's KQ_SKINNY_MMA), the indices the op's, and the scores the op's:
  the softmax (norm off), the renormalized scores and the shared gate,
  each 0 ulps apart (Qwen4's router: E 256, top 8, bfloat16 rows of
  2048; and the list and threshold paths of other widths);
- experts tied at the k-th place go as the op sends them;
- calls in flight at once, and a compiled call repeated, each count on
  their own counter;
- a call the kernel does not take keeps the op, and the fused block
  routes only one row of a block that opts in through it.
Run on an Apple M5 Ultra (tensor-op units).
"""
from __future__ import annotations

import os

import mlx.core as mx
import pytest

import gmlx.load.modules as mods
import gmlx.load.router_one as ro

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


def _rows(E, K, dt, seed, M=1):
    """Activations as a norm leaves them and a router weight at a trained
    router's scale, the shared gate's row last."""
    mx.random.seed(seed)
    x = mx.random.normal((M, K)).astype(dt)
    w = mx.random.normal((E + 1, K)) * 0.02
    return x, w


def _parts(x, w, R, norm):
    """The uncompiled kernel's (indices, scores, logits)."""
    return ro._call(x.shape[0], w.shape[0], x.shape[1], R, norm, x.dtype, x, w)


def _ulps(a, b):
    """Ulps between float32 arrays of positive values."""
    return mx.abs(a.view(mx.int32) - b.view(mx.int32)).max().item()


def _check(x, w, R, norm):
    inds, sc, lg = _parts(x, w, R, norm)
    ki, ks = kq.moe_router_matmul_topk(x, w, R, norm)
    kl = kq.skinny_matmul(x, w)
    mx.eval(inds, sc, lg, ki, ks, kl)
    assert mx.array_equal(lg.reshape(kl.shape), kl).item()
    assert mx.array_equal(inds, ki).item()
    if not norm:
        assert mx.array_equal(sc[:, :R], ks[:, :R]).item()
    assert _ulps(sc, ks) == 0
    return inds, sc


@pytest.mark.parametrize("E,R,K,dt,norm", [
    (256, 8, 2048, mx.bfloat16, True),
    (256, 8, 2048, mx.bfloat16, False),
    (256, 4, 2048, mx.bfloat16, True),
    (128, 1, 1032, mx.float16, True),
    (512, 10, 4096, mx.float32, False),
    (1024, 16, 2048, mx.bfloat16, True),
    (64, 8, 2048, mx.bfloat16, True),
])
def test_each_width_gives_the_op_s_bits(E, R, K, dt, norm):
    for seed in range(8):
        x, w = _rows(E, K, dt, seed)
        assert ro.takes(x, w, R)
        _check(x, w, R, norm)


@pytest.mark.parametrize("R", [4, 8])
def test_experts_tied_at_the_kth_place_go_as_the_op_sends_them(R):
    """Twelve experts share one row, so the k-th place is a tie among
    them; the shared gate stays its own."""
    for seed in range(4):
        x, w = _rows(256, 2048, mx.bfloat16, seed)
        same = mx.array([3, 40, 41, 77, 100, 128, 129, 130, 200, 201, 254, 255])
        top = mx.argmax(kq.skinny_matmul(x, w)[0, :256]).item()
        w[same] = mx.broadcast_to(w[top], (same.size, w.shape[1]))
        inds, _ = _check(x, w, R, True)
        assert set(inds[0].tolist()) <= set(same.tolist()) | {top}


def test_calls_in_flight_at_once_count_apart():
    """Eight calls in one eval, every other one on a second stream."""
    s2 = mx.new_thread_local_stream(mx.gpu)
    rows = [_rows(256, 2048, mx.bfloat16, seed) for seed in range(8)]
    outs = []
    for i, (x, w) in enumerate(rows):
        with mx.stream(s2 if i % 2 else mx.default_stream(mx.gpu)):
            outs.append(_parts(x, w, 8, True))
    mx.eval(outs)
    for (x, w), (inds, sc, _) in zip(rows, outs):
        ki, ks = kq.moe_router_matmul_topk(x, w, 8, True)
        assert mx.array_equal(inds, ki).item()
        assert _ulps(sc, ks) == 0


def test_a_compiled_call_repeated_keeps_the_op_s_bits():
    _, w = _rows(256, 2048, mx.bfloat16, 0)
    for seed in range(6):
        x, _ = _rows(256, 2048, mx.bfloat16, 100 + seed)
        inds, sc = ro.router_topk(x, w, 8, True)
        ki, ks = kq.moe_router_matmul_topk(x, w, 8, True)
        assert mx.array_equal(inds, ki).item()
        assert _ulps(sc, ks) == 0


def test_calls_the_kernel_does_not_take(monkeypatch):
    x, w = _rows(256, 2048, mx.bfloat16, 0)
    assert ro.takes(x, w, 8)
    x2, _ = _rows(256, 2048, mx.bfloat16, 0, M=2)
    assert not ro.takes(x2, w, 8)
    x3, w3 = _rows(256, 2052, mx.bfloat16, 0)
    assert not ro.takes(x3, w3, 8)
    x4, w4 = _rows(1025, 2048, mx.bfloat16, 0)
    assert not ro.takes(x4, w4, 8)
    assert not ro.takes(x, w, 17)
    assert not ro.takes(x, w.astype(mx.float16), 8)
    for name, val in (("KQ_SKINNY_MMA", "0"), ("GMLX_ROUTER_ONE", "0")):
        with monkeypatch.context() as mp:
            mp.setenv(name, val)
            ro._mma.cache_clear()
            ro._on.cache_clear()
            assert not ro.takes(x, w, 8)
    ro._mma.cache_clear()
    ro._on.cache_clear()
    assert ro.takes(x, w, 8)


def test_the_fused_block_routes_one_row_through_the_kernel(monkeypatch):
    """_router_topk routes one-row and two-row float32 router calls directly
    through kq.moe_router_matmul_topk (without router_one) when mm=True, and
    keeps kq.moe_router_topk when mm=False."""
    seen_kq = []
    seen_ro = []
    real_kq = kq.moe_router_matmul_topk
    real_ro = ro.router_topk

    def spy_kq(xf, w, *a, **kw):
        seen_kq.append(xf.shape[0])
        return real_kq(xf, w, *a, **kw)

    def spy_ro(*a):
        seen_ro.append(a[0].shape[0])
        return real_ro(*a)

    monkeypatch.setattr(kq, "moe_router_matmul_topk", spy_kq)
    monkeypatch.setattr(ro, "router_topk", spy_ro)
    x, w = _rows(256, 2048, mx.bfloat16, 0)
    x2, _ = _rows(256, 2048, mx.bfloat16, 0, M=2)
    got = mods._router_topk(kq, x, w, 8, True, True)
    want = real_kq(x, w, 8, True)
    assert mx.array_equal(got[0], want[0]).item()
    assert seen_kq == [1] and seen_ro == []
    mods._router_topk(kq, x2, w, 8, True, True)
    mods._router_topk(kq, x, w, 8, True, False)
    assert seen_kq == [1, 2] and seen_ro == []
