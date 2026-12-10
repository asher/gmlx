"""The half-float vocabulary head of qwen4exp reads a float32 row without a
float32 copy of itself."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest
from helpers import _real_apple_gpu

import gmlx.models.qwen4_exp.model as q4

gpu_only = pytest.mark.skipif(
    not _real_apple_gpu(), reason="the row kernels are Metal only")


def _head_model(dtype=mx.bfloat16, bias=False):
    """A head beside a backbone, as the text model and the vision
    wrapper's language model hold them."""
    m = nn.Module()
    m.model = q4.Qwen4ExpModel.__new__(q4.Qwen4ExpModel)
    nn.Module.__init__(m.model)
    m.lm_head = nn.Linear(128, 48, bias=bias)
    m.set_dtype(dtype)
    return m


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_a_half_float_head_reads_float32_rows(dtype):
    m = _head_model(dtype)
    assert q4._f32_row_linears(m) == 1
    assert type(m.lm_head) is q4._F32RowLinear
    assert q4._f32_row_linears(m) == 0


@pytest.mark.parametrize("case", [
    "float32", "bias", "lever", "rows_lever", "other_owner"])
def test_other_heads_stay_as_they_are(monkeypatch, case):
    m = _head_model(mx.float32 if case == "float32" else mx.bfloat16,
                    bias=case == "bias")
    if case == "lever":
        monkeypatch.setenv("GMLX_Q4_F32_HEAD", "0")
    if case == "rows_lever":
        monkeypatch.setenv("GMLX_Q4_F32_SKINNY", "0")
    if case == "other_owner":
        holder = nn.Module()
        holder.lm_head = m.lm_head
        m = holder
    assert q4._f32_row_linears(m) == 0
    assert type(m.lm_head) is nn.Linear


@gpu_only
@pytest.mark.parametrize("rows", [1, 2, 16])
def test_the_swapped_head_computes_the_float32_product(rows):
    m = _head_model()
    mx.random.seed(1)
    x = mx.random.normal((1, rows, 128))
    want = x @ m.lm_head.weight.astype(mx.float32).T
    q4._f32_row_linears(m)
    got = m.lm_head(x)
    assert got.dtype == mx.float32
    if rows == 1:
        assert mx.array_equal(got, want).item()
    else:
        assert mx.allclose(got, want, rtol=1e-4, atol=1e-4).item()
