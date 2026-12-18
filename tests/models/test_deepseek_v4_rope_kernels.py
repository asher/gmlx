"""Fused tail-RoPE + transpose kernels and prefill HC front_wide kernel."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from gmlx.models.deepseek_v4 import rope_kernels
from gmlx.models.deepseek_v4.hyper_connection import HyperConnection
from gmlx.models.deepseek_v4.model import DeepseekV4RoPE
from gmlx.models.deepseek_v41.model import ModelArgs


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("B,L,H,D,o_groups", [
    (1, 37, 64, 512, 8),
    (2, 19, 32, 128, 4),
])
def test_rope_transpose_kernels_match_stock(dtype, B, L, H, D, o_groups):
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("Metal GPU required")
    rope = DeepseekV4RoPE(64, 160000.0)
    rng = np.random.default_rng(11)
    xq = mx.array(rng.standard_normal((B, L, H, D)).astype(np.float32)).astype(dtype)
    xo = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32)).astype(dtype)
    off = 123 if B == 1 else mx.array([17, 4096], dtype=mx.int32)
    mx.eval(xq, xo)

    q_ref = rope(xq.transpose(0, 2, 1, 3), off)
    q_got = rope_kernels.transpose_rope_q(xq, rope, off)
    assert q_got is not None
    o_ref = (rope(xo, off, inverse=True)
             .reshape(B, o_groups, -1, L, D)
             .transpose(0, 1, 3, 2, 4).flatten(-2))
    o_got = rope_kernels.inv_rope_group_transpose(xo, rope, off, o_groups)
    assert o_got is not None
    mx.eval(q_ref, q_got, o_ref, o_got)

    tol = 2e-2 if dtype == mx.bfloat16 else 4e-3
    assert np.max(np.abs(np.array(q_ref.astype(mx.float32))
                         - np.array(q_got.astype(mx.float32)))) <= tol
    assert np.max(np.abs(np.array(o_ref.astype(mx.float32))
                         - np.array(o_got.astype(mx.float32)))) <= tol
    # NOPE prefix must be bit-identical.
    nope = D - 64
    assert np.array_equal(
        np.array(q_ref[..., :nope].astype(mx.float32)),
        np.array(q_got[..., :nope].astype(mx.float32)),
    )


def test_rope_kernels_fallbacks(monkeypatch):
    rope = DeepseekV4RoPE(64, 160000.0)
    x_small = mx.zeros((1, 1, 64, 512), dtype=mx.bfloat16)
    x_wide = mx.zeros((1, 6, 64, 512), dtype=mx.bfloat16)
    assert rope_kernels.transpose_rope_q(x_small, rope, 0) is None
    assert rope_kernels.transpose_rope_q(x_wide, rope, 0, training=True) is None
    monkeypatch.setenv("GMLX_DS4_ROPE_KERNELS", "0")
    assert rope_kernels.transpose_rope_q(x_wide, rope, 0) is None
    assert rope_kernels.inv_rope_group_transpose(
        x_wide.transpose(0, 2, 1, 3), rope, 0, 8) is None


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("B,L", [(1, 64), (1, 37), (2, 19)])
def test_hc_front_wide_fused_matches_f32_ref(dtype, B, L):
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("Metal GPU required")
    cfg = ModelArgs(hidden_size=256, hc_mult=4)
    hc = HyperConnection(cfg)
    rng = np.random.default_rng(19)
    hc.fn = mx.array(rng.standard_normal(hc.fn.shape).astype(np.float32))
    hc.eval()
    x = mx.array(rng.standard_normal((B, L, 4, 256)).astype(np.float32)).astype(dtype)
    mx.eval(x, hc.fn)

    m_got, s_got = hc.front_wide(x)
    y_np = np.array(x.astype(mx.float32)).reshape(B * L, -1).astype(np.float64)
    fn_np = np.array(hc.fn).astype(np.float64)
    m_ref = (y_np @ fn_np.T).reshape(B, L, -1)
    s_ref = (y_np ** 2).sum(axis=-1).reshape(B, L, 1)
    mx.eval(m_got, s_got)

    assert np.allclose(np.array(m_got), m_ref, rtol=1e-4, atol=1e-3)
    assert np.allclose(np.array(s_got), s_ref, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("do_qat", [False, True])
@pytest.mark.parametrize("B,L", [(1, 1), (1, 5), (4, 1)])
def test_qa_kv_norm_rope_qat_matches_stock(dtype, do_qat, B, L):
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("Metal GPU required")
    rope = DeepseekV4RoPE(64, 160000.0)
    qa_rows, head_dim, eps = 256, 128, 1e-6
    rng = np.random.default_rng(29 + B * 7 + L)
    qa_kv = mx.array(rng.standard_normal((B, L, qa_rows + head_dim)).astype(np.float32)).astype(dtype)
    qw = mx.array(rng.uniform(0.5, 1.5, size=(qa_rows,)).astype(np.float32)).astype(dtype)
    kvw = mx.array(rng.uniform(0.5, 1.5, size=(head_dim,)).astype(np.float32)).astype(dtype)
    off = 123 if B == 1 else mx.array([17, 512, 4096, 8192], dtype=mx.int32)
    mx.eval(qa_kv, qw, kvw)

    pair = rope_kernels.qa_kv_norm_rope_qat(
        qa_kv, qw, kvw, eps, rope, off, do_qat=do_qat, training=False
    )
    assert pair is not None
    q_got, kv_got = pair

    q_ref = mx.fast.rms_norm(qa_kv[..., :qa_rows], qw, eps)
    kv_ref = rope(
        mx.fast.rms_norm(qa_kv[..., qa_rows:], kvw, eps).reshape(B, 1, L, head_dim),
        off,
    )
    if do_qat:
        from gmlx.models.deepseek_v41 import model as v41

        kv_ref = v41._kv_qat(kv_ref)
    mx.eval(q_got, kv_got, q_ref, kv_ref)

    # q_residual uses identical T(float(x) * rsqrt(...)) * w[d] rounding -> bit-exact.
    assert np.array_equal(
        np.array(q_got.astype(mx.float32)),
        np.array(q_ref.astype(mx.float32)),
    )
    tol = 2e-2 if dtype == mx.bfloat16 else 4e-3
    assert np.max(
        np.abs(np.array(kv_got.astype(mx.float32)) - np.array(kv_ref.astype(mx.float32)))
    ) <= tol


def test_qa_kv_norm_rope_qat_fallbacks(monkeypatch):
    rope = DeepseekV4RoPE(64, 160000.0)
    qa_kv = mx.zeros((1, 1, 256 + 128), dtype=mx.bfloat16)
    qw = mx.ones((256,), dtype=mx.bfloat16)
    kvw = mx.ones((128,), dtype=mx.bfloat16)
    # Dtype mismatch on weights declines cleanly.
    assert rope_kernels.qa_kv_norm_rope_qat(
        qa_kv, qw.astype(mx.float32), kvw, 1e-6, rope, 0
    ) is None
    assert rope_kernels.qa_kv_norm_rope_qat(
        qa_kv, qw, kvw.astype(mx.float32), 1e-6, rope, 0
    ) is None
    # None weight declines cleanly.
    assert rope_kernels.qa_kv_norm_rope_qat(qa_kv, qw, None, 1e-6, rope, 0) is None
    # Training mode declines cleanly.
    assert rope_kernels.qa_kv_norm_rope_qat(
        qa_kv, qw, kvw, 1e-6, rope, 0, training=True
    ) is None
    # Env toggle disables cleanly.
    monkeypatch.setenv("GMLX_DS4_ROPE_KERNELS", "0")
    assert rope_kernels.qa_kv_norm_rope_qat(qa_kv, qw, kvw, 1e-6, rope, 0) is None


@pytest.mark.parametrize("B,L", [(2, 1), (4, 1), (8, 1), (2, 7)])
def test_inv_rope_group_transpose_group_first(B, L):
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("Metal GPU required")
    rope = DeepseekV4RoPE(64, 160000.0)
    H, D, o_groups = 16, 128, 4
    rng = np.random.default_rng(37 + B * 5 + L)
    xo = mx.array(rng.standard_normal((B, H, L, D)).astype(np.float32)).astype(mx.bfloat16)
    off = mx.arange(B, dtype=mx.int32) * 31
    mx.eval(xo)

    got = rope_kernels.inv_rope_group_transpose(
        xo, rope, off, o_groups, group_first=True
    )
    assert got is not None
    ref = (
        rope(xo, off, inverse=True)
        .reshape(B, o_groups, -1, L, D)
        .transpose(1, 0, 3, 2, 4)
        .reshape(o_groups, B * L, -1)
    )
    mx.eval(got, ref)
    assert got.shape == ref.shape
    assert np.max(
        np.abs(np.array(got.astype(mx.float32)) - np.array(ref.astype(mx.float32)))
    ) <= 2e-2
    # B == 1 declines group_first cleanly.
    assert rope_kernels.inv_rope_group_transpose(
        xo[:1], rope, 0, o_groups, group_first=True
    ) is None
