"""Fused Metal kernel for DeepSeek-V4.1 engram write."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from gmlx.models.deepseek_v41 import engram_kernels
from gmlx.models.deepseek_v41.model import Engram, ModelArgs


def _make_engram(hidden_size: int, hc_mult: int, folded: bool) -> Engram:
    cfg = ModelArgs(
        hidden_size=hidden_size,
        hc_mult=hc_mult,
        engram_max_ngram_size=2,
        engram_n_heads=2,
        engram_head_dim=16,
        engram_folded_gate=folded,
    )
    eng = Engram(cfg, table_rows=None)
    rng = np.random.default_rng(7)
    if folded:
        eng.gate_weight = mx.array(
            rng.standard_normal((hc_mult, hidden_size)).astype(np.float32)
        )
    else:
        eng.q_weight = mx.array(
            rng.standard_normal((hc_mult, hidden_size)).astype(np.float32)
        )
        eng.k_weight = mx.array(
            rng.standard_normal((hc_mult, hidden_size)).astype(np.float32)
        )
    eng.eval()
    return eng


def _ops_write(eng: Engram, h: mx.array, kv: mx.array, token_mask=None):
    B, L = h.shape[0], h.shape[1]
    split = eng.hc_mult * eng.hidden_size
    key = kv[..., :split].astype(mx.float32).reshape(
        B, L, eng.hc_mult, eng.hidden_size
    )
    value = kv[..., split:].astype(mx.float32)
    if "gate_weight" in eng:
        weight = eng.gate_weight.astype(mx.float32)
    else:
        weight = (eng.q_weight.astype(mx.float32)
                  * eng.k_weight.astype(mx.float32))
    hf = h.astype(mx.float32)
    rstd = mx.rsqrt(mx.mean(mx.square(hf), axis=-1) + eng.eps) * mx.rsqrt(
        mx.mean(mx.square(key), axis=-1) + eng.eps
    )
    dot = (hf * weight * key).sum(axis=-1) * rstd * (eng.hidden_size ** -0.5)
    mag = mx.sqrt(mx.maximum(mx.abs(dot), eng.clamp_value))
    gate = mx.sigmoid(mx.where(dot < 0, -mag, mag))
    if token_mask is not None:
        gate = mx.where(token_mask[..., None], gate, mx.zeros_like(gate))
    return (hf + gate[..., None] * value[:, :, None, :]).astype(h.dtype)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("folded", [True, False])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("hidden_size", [5120, 303])
def test_engram_write_kernel_matches_ops(dtype, folded, masked, hidden_size):
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("Metal GPU required")
    hc = 4
    B, L = 2, 5
    eng = _make_engram(hidden_size, hc, folded)
    rng = np.random.default_rng(13)
    h = mx.array(rng.standard_normal((B, L, hc, hidden_size)).astype(np.float32)).astype(dtype)
    kv = mx.array(rng.standard_normal((B, L, (hc + 1) * hidden_size)).astype(np.float32)).astype(dtype)
    mask = mx.array([[True, False, True, False, True],
                     [False, True, True, False, False]]) if masked else None
    mx.eval(h, kv)

    got = engram_kernels.write(eng, h, kv, mask)
    assert got is not None
    want = _ops_write(eng, h, kv, mask)
    mx.eval(got, want)
    diff = np.max(np.abs(np.array(got.astype(mx.float32))
                         - np.array(want.astype(mx.float32))))
    tol = 2e-2 if dtype == mx.bfloat16 else 3e-3
    assert diff <= tol, f"max diff {diff} > {tol}"
    if masked:
        # Masked tokens must be untouched bit-for-bit.
        m_np = np.array(mask)
        assert np.array_equal(
            np.array(got.astype(mx.float32))[~m_np],
            np.array(h.astype(mx.float32))[~m_np],
        )


def test_engram_write_kernel_fallbacks(monkeypatch):
    eng = _make_engram(256, 4, True)
    h = mx.zeros((1, 2, 4, 256), dtype=mx.bfloat16)
    kv = mx.zeros((1, 2, 5 * 256), dtype=mx.bfloat16)

    monkeypatch.setenv("GMLX_DS41_ENGRAM_KERNELS", "0")
    assert engram_kernels.write(eng, h, kv) is None
    monkeypatch.delenv("GMLX_DS41_ENGRAM_KERNELS", raising=False)

    eng.train(True)
    assert engram_kernels.write(eng, h, kv) is None
    eng.train(False)

    assert engram_kernels.write(eng, h.astype(mx.float32), kv.astype(mx.float32)) is None
    assert engram_kernels.write(eng, h[:, :0], kv[:, :0]) is None
