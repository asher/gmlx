"""Step kernels that put head_dim / 32 entries on each of 32 lanes drop the
rest of a head dim off a multiple of 32 from their output and state, and
have no lanes at all below 32. Their dispatchers send such a dim to the ops:
the gated delta updates of the copied mlx-lm and mlx-vlm and of the owned
qwen35 (plain, with states, state replay), and the copied wkv7 time mixing
of mlx-lm and mlx-vlm. A dim on the lanes keeps its kernel."""
from __future__ import annotations

import importlib
import os
import types

import mlx.core as mx
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("KQUANT_FORCE_CPU") == "1" or not mx.metal.is_available()
    or mx.default_device() != mx.gpu, reason="the step kernels run on the GPU only")

_GDN = ("gmlx._vendor.mlx_lm.models.gated_delta",
        "gmlx._vendor.mlx_vlm.models.gated_delta",
        "gmlx.models.qwen35.gated_delta")
_WKV = ("gmlx._vendor.mlx_lm.models.rwkv7",
        "gmlx._vendor.mlx_vlm.models.rwkv7.language")
B, T, Hk, Hv, Dv = 2, 3, 2, 4, 32


def _a(r, shape, s=1.0):
    return mx.array((r.standard_normal(shape) * s).astype(np.float32))


def _gdn(dk, seed=0):
    r = np.random.default_rng(seed)
    q = _a(r, (B, T, Hk, dk), dk ** -0.5)
    k = _a(r, (B, T, Hk, dk), dk ** -0.5)
    v = _a(r, (B, T, Hv, Dv))
    a, b = _a(r, (B, T, Hv)), _a(r, (B, T, Hv))
    A_log, dt_bias = _a(r, (Hv,), 0.3), _a(r, (Hv,), 0.3)
    state = _a(r, (B, Hv, Dv, dk), 0.1)
    return q, k, v, a, b, A_log, dt_bias, state


def _spy(monkeypatch, mod, name):
    calls = []
    orig = getattr(mod, name)

    def spy(*args, **kw):
        calls.append(1)
        return orig(*args, **kw)

    monkeypatch.setattr(mod, name, spy)
    return calls


def _close(got, want):
    for x, y in zip(got, want, strict=True):
        np.testing.assert_allclose(np.array(x), np.array(y), rtol=1e-5, atol=1e-6)


def _updates(mod):
    """Each update the module has, as a call taking the _gdn inputs and the
    kernel switch, with the kernel global it reaches."""
    out = [("update", "gated_delta_kernel",
            lambda q, k, v, a, b, A, dt, s, **kw:
                mod.gated_delta_update(q, k, v, a, b, A, dt, s, **kw)[:2])]
    if hasattr(mod, "gated_delta_update_with_states"):
        out.append(("with states", "_gated_delta_with_states_kernel",
                    lambda q, k, v, a, b, A, dt, s, **kw:
                        mod.gated_delta_update_with_states(
                            q, k, v, a, b, A, dt, s, **kw)))
        steps = mx.array([T, 2], dtype=mx.int32)
        out.append(("state replay", "_gated_delta_state_kernel",
                    lambda q, k, v, a, b, A, dt, s, **kw:
                        [mod.gated_delta_state_update(
                            k, v, a, b, A, dt, s, steps, **kw)]))
    return out


@pytest.mark.parametrize("dk", [16, 48])
@pytest.mark.parametrize("copy", _GDN)
def test_a_gated_delta_key_dim_off_the_lanes_takes_the_ops(copy, dk, monkeypatch):
    """At 48 the kernel drops 16 of each key's entries (output off by about
    half its size, the state by all of it); at 16 it does not compile. The
    update takes the ops instead, the same values use_kernel=False gives."""
    mod = importlib.import_module(copy)
    for label, kernel, update in _updates(mod):
        calls = _spy(monkeypatch, mod, kernel)
        x = _gdn(dk)
        got = update(*x)
        want = update(*x, use_kernel=False)
        mx.eval(got, want)
        assert calls == [], label
        _close(got, want)


@pytest.mark.parametrize("copy", _GDN)
def test_a_gated_delta_key_dim_on_the_lanes_keeps_the_kernel(copy, monkeypatch):
    mod = importlib.import_module(copy)
    for label, kernel, update in _updates(mod):
        calls = _spy(monkeypatch, mod, kernel)
        x = _gdn(64)
        got = update(*x)
        want = update(*x, use_kernel=False)
        mx.eval(got, want)
        assert calls == [1], label
        # The chunked scan behind qwen35's use_kernel=False runs its matmuls
        # at TF32 on the GPU, about 1e-3 apart.
        for g, w in zip(got, want, strict=True):
            np.testing.assert_allclose(np.array(g), np.array(w), rtol=1e-2, atol=1e-2)


def _wkv(d, seed=0):
    r = np.random.default_rng(seed)
    H = 2
    rr, kk = _a(r, (B, T, H, d), d ** -0.5), _a(r, (B, T, H, d), d ** -0.5)
    vv = _a(r, (B, T, H, d))
    w = mx.exp(-mx.abs(_a(r, (B, T, H, d), 0.5)))
    aa = _a(r, (B, T, H, d), d ** -0.5)
    return rr, w, kk, vv, aa, -0.5 * aa, _a(r, (B, H, d, d), 0.1)


def _wkv_ops(mod, rr, w, kk, vv, aa, bb, state):
    ys = []
    for t in range(T):
        y, state = mod._wkv7_step_ops(rr[:, t], w[:, t], kk[:, t], vv[:, t],
                                      aa[:, t], bb[:, t], state)
        ys.append(y)
    return mx.stack(ys, axis=1), state


@pytest.mark.parametrize("d", [16, 48])
@pytest.mark.parametrize("copy", _WKV)
def test_a_wkv7_head_dim_off_the_lanes_takes_the_step_ops(copy, d, monkeypatch):
    """At 48 the kernel drops a third of each head from the output and the
    state; at 16 it does not compile. The time mixing runs the step ops."""
    mod = importlib.import_module(copy)
    calls = _spy(monkeypatch, mod, "wkv7_kernel")
    x = _wkv(d)
    me = types.SimpleNamespace(num_heads=2, head_dim=d)
    y, state = mod.Rwkv7TimeMixing._wkv7(me, *x)
    ry, rstate = _wkv_ops(mod, *x)
    mx.eval(y, state, ry, rstate)
    assert calls == []
    _close((y.reshape(ry.shape), state), (ry, rstate))


@pytest.mark.parametrize("copy", _WKV)
def test_a_wkv7_head_dim_on_the_lanes_keeps_the_kernel(copy, monkeypatch):
    mod = importlib.import_module(copy)
    calls = _spy(monkeypatch, mod, "wkv7_kernel")
    x = _wkv(64)
    me = types.SimpleNamespace(num_heads=2, head_dim=64)
    y, state = mod.Rwkv7TimeMixing._wkv7(me, *x)
    ry, rstate = _wkv_ops(mod, *x)
    mx.eval(y, state, ry, rstate)
    assert calls == [1]
    # The step ops run their matmuls at TF32 on the GPU: about 1e-3 apart.
    np.testing.assert_allclose(np.array(y.reshape(ry.shape)), np.array(ry),
                               rtol=1e-2, atol=1e-2)
