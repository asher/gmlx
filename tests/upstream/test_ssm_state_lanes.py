"""The copied mlx-lm and mlx-vlm SSM one-step update on the GPU. Its kernel
gives each of 32 lanes state_size / 32 state entries, so a state size off
a multiple of 32 left the rest out of the output and the new state. Those
sizes take the scan; multiples of 32 keep the kernel."""
from __future__ import annotations

import importlib
import os

import mlx.core as mx
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("KQUANT_FORCE_CPU") == "1" or not mx.metal.is_available()
    or mx.default_device() != mx.gpu, reason="the SSM update kernel runs on the GPU only")

_COPIES = ("gmlx._vendor.mlx_lm.models.ssm", "gmlx._vendor.mlx_vlm.models.ssm")


def _step(ds, seed=1):
    r = np.random.default_rng(seed)
    b, h, dh, g = 2, 4, 16, 2

    def a(*shape, s=0.5):
        return mx.array((r.standard_normal(shape) * s).astype(np.float32))

    # x, A_log, B, C, D, dt, dt_bias, state
    return (a(b, 1, h, dh), mx.log(mx.arange(1, h + 1, dtype=mx.float32)),
            a(b, 1, g, ds), a(b, 1, g, ds), mx.ones((h,)), a(b, 1, h, s=1.0),
            mx.ones((h,)), a(b, h, dh, ds))


@pytest.mark.parametrize("copy", _COPIES)
@pytest.mark.parametrize("ds", [8, 16, 48])
def test_a_state_off_the_lanes_matches_the_scan(copy, ds):
    ssm = importlib.import_module(copy)
    args = _step(ds)
    y, state = ssm.ssm_update(*args)
    ry, rstate = ssm.ssm_attn(*args)
    mx.eval(y, state, ry, rstate)
    np.testing.assert_allclose(np.array(y), np.array(ry), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(state), np.array(rstate), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("copy", _COPIES)
def test_a_state_on_the_lanes_keeps_the_kernel(copy, monkeypatch):
    ssm = importlib.import_module(copy)
    calls = []
    kernel = ssm.ssm_update_kernel
    monkeypatch.setattr(ssm, "ssm_update_kernel",
                        lambda *a, **k: calls.append(1) or kernel(*a, **k))
    args = _step(128)
    y, _ = ssm.ssm_update(*args)
    ry, _ = ssm.ssm_attn(*args)
    mx.eval(y, ry)
    assert calls == [1]
    np.testing.assert_allclose(np.array(y), np.array(ry), rtol=1e-4, atol=1e-4)
