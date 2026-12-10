"""Hy4-flash's engram kernels against the ops they replace, bit for bit:
the lookup rows' norm (one dispatch) and the write to the streams after
the projection (one dispatch a token)."""
from __future__ import annotations

import os
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from gmlx.models.hy_v4_flash import engram_kernels
from gmlx.models.hy_v4_flash.model import Engram

HC = 4


@pytest.fixture(autouse=True)
def _on_gpu():
    if (os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available()
            or engram_kernels._write_kernel() is None):
        pytest.skip("needs the GPU")
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(prev)


def _engram(d, heads, hd, dtype=mx.bfloat16, seed=3):
    mx.random.seed(seed)
    cfg = SimpleNamespace(hidden_size=d, hc_mult=HC, engram_max_ngram_size=3,
                          engram_n_heads=heads, engram_head_dim=hd)
    e = Engram(cfg)
    k = e.n_cols * hd
    e.wkv.weight = (mx.random.normal((d * (HC + 1), k)) * k ** -0.5).astype(
        dtype)
    e.kv_bias = mx.random.normal((HC + 1, d)) * 0.1
    e.gate_weight = mx.random.uniform(0.5, 1.5, (HC, d))
    # A stream whose dot is 0: the gate takes the positive root.
    e.gate_weight[1] = 0
    e.lookup_norm = mx.random.uniform(0.5, 1.5, (e.n_cols, hd))
    e.pre_gamma = mx.random.uniform(0.5, 1.5, (d,))
    e.hc_scale = mx.random.normal((HC, d)) * 0.1
    mx.eval(e.parameters())
    e.eval()
    return e


def _inputs(e, rows_n, dtype=mx.bfloat16, seed=4):
    mx.random.seed(seed)
    d, hd = e.hidden_size, e.head_dim
    h = (mx.random.normal((1, rows_n, HC, d)) * 2).astype(dtype)
    # The rows as the in-memory table gives them: one slot of a gather.
    every = mx.random.normal((1, rows_n, 3, e.n_cols, hd)).astype(dtype)
    rows = every[:, :, 1]
    live = mx.arange(rows_n)[None] % 3 != 2
    return h, rows, live


def _u(a) -> np.ndarray:
    return np.array(a.view(mx.uint16 if a.dtype in (mx.bfloat16, mx.float16)
                           else mx.uint32))


def _ops(monkeypatch, fn):
    monkeypatch.setenv("GMLX_HY4_ENGRAM_KERNELS", "0")
    try:
        return fn()
    finally:
        monkeypatch.delenv("GMLX_HY4_ENGRAM_KERNELS")


def _spy(monkeypatch):
    took = []
    for name in ("lookup", "write"):
        real = getattr(engram_kernels, name)

        def spy(*a, _real=real, _name=name):
            out = _real(*a)
            took.append((_name, out is not None))
            return out
        monkeypatch.setattr(engram_kernels, name, spy)
    return took


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("d,heads,hd,rows_n", [
    *((3072, 8, 96, n) for n in (1, 2, 3, 6, 33, 512, 2048)),
    (2000, 2, 30, 5), (4096, 4, 64, 3), (1028, 4, 128, 2)])
def test_the_engram_gives_the_ops_bits(monkeypatch, dtype, d, heads, hd,
                                       rows_n):
    # The deployed width at a decode step, verify widths, a short prefill
    # chunk, 512 rows and a whole default prefill chunk (2048); a width
    # whose last thread holds part of a run of four, the widest one
    # threadgroup takes and the narrowest past 1024; head widths of whole
    # and partial runs; live and masked tokens.
    e = _engram(d, heads, hd, dtype)
    h, rows, live = _inputs(e, rows_n, dtype)
    took = _spy(monkeypatch)
    got = e(h, rows, live)
    mx.eval(got)
    assert took == [("lookup", True), ("write", True)]
    want = _ops(monkeypatch, lambda: e(h, rows, live))
    assert got.shape == want.shape and got.dtype == want.dtype == dtype
    np.testing.assert_array_equal(_u(got), _u(want))
    # The masked tokens keep their streams.
    keep = ~np.array(live)[0]
    np.testing.assert_array_equal(_u(got)[0][keep], _u(h)[0][keep])


def test_the_lookup_gives_the_ops_bits():
    # Float32 table rows as well as 16-bit ones, against the ops' norm.
    mx.random.seed(2)
    for dtype in (mx.bfloat16, mx.float32):
        every = mx.random.normal((2, 3, 2, 6, 40)).astype(dtype)
        rows = every[:, :, 0]
        scale = mx.random.uniform(0.5, 1.5, (6, 40))
        got = engram_kernels.lookup(rows, scale, 1.1920929e-07)
        want = (mx.fast.rms_norm(rows.astype(mx.float32), None, 1.1920929e-07)
                * scale).reshape(2, 3, -1).astype(dtype)
        assert got is not None and got.dtype == dtype
        np.testing.assert_array_equal(_u(got), _u(want))


def test_the_engram_takes_the_ops_off_its_terms(monkeypatch):
    # The switch; a module in training; a width the two sums lay out
    # apart (1024); 16-bit parameters; float32 streams.
    e = _engram(3072, 8, 96)
    h, rows, live = _inputs(e, 2)
    took = _spy(monkeypatch)
    monkeypatch.setenv("GMLX_HY4_ENGRAM_KERNELS", "0")
    e(h, rows, live)
    monkeypatch.delenv("GMLX_HY4_ENGRAM_KERNELS")
    assert took == [("lookup", False), ("write", False)]
    e.train()
    e(h, rows, live)
    assert took[2:] == []
    e.eval()
    del took[:]
    narrow = _engram(1024, 8, 96)
    narrow(*_inputs(narrow, 2))
    assert took == [("lookup", True), ("write", False)]
    del took[:]
    e.kv_bias = e.kv_bias.astype(mx.bfloat16)
    e(h, rows, live)
    e.kv_bias = e.kv_bias.astype(mx.float32)
    e(h.astype(mx.float32), rows, live)
    assert took == [("lookup", True), ("write", False)] * 2
