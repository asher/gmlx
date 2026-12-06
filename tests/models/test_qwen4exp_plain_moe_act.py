"""The plain qwen4exp MoE block on bfloat16 expert stacks computes a
float32 row in bfloat16, and tells the mixer so."""
from __future__ import annotations

import mlx.core as mx
import pytest
from helpers import _real_apple_gpu

import gmlx.models.qwen4_exp.model as q4
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchLinear

D = 64

gpu_only = pytest.mark.skipif(
    not _real_apple_gpu(), reason="the CPU gathers take float32 only")


def _block(dtype, seed=3):
    args = q4.ModelArgs(hidden_size=D, num_hidden_layers=1,
                        num_experts=16, num_experts_per_tok=4,
                        moe_intermediate_size=32,
                        shared_expert_intermediate_size=48)
    mx.random.seed(seed)
    b = q4.SparseMoeBlock(args)
    b.set_dtype(dtype)
    mx.eval(b.parameters())
    return b


def _rows(rows, seed=5):
    mx.random.seed(seed)
    return mx.random.normal((1, rows, D))


def _gather_inputs(monkeypatch, block, x):
    """The block's output and the dtype of every gather's row."""
    seen = []
    real = mx.gather_mm

    def spy(a, b, *args, **kw):
        seen.append((a.dtype, b.dtype))
        return real(a, b, *args, **kw)

    monkeypatch.setattr(mx, "gather_mm", spy)
    y = block(x)
    mx.eval(y)
    monkeypatch.setattr(mx, "gather_mm", real)
    return y, seen


class _Layer:
    def __init__(self, mlp):
        self.mlp = mlp


@gpu_only
@pytest.mark.parametrize("rows", [1, 4, 9])
def test_a_float32_row_is_computed_in_bfloat16(monkeypatch, rows):
    b = _block(mx.bfloat16)
    assert b.kq_f32_act == mx.bfloat16
    x = _rows(rows)
    y, seen = _gather_inputs(monkeypatch, b, x)
    assert len(seen) == 3
    assert all(a == mx.bfloat16 and w == mx.bfloat16 for a, w in seen)
    assert y.dtype == mx.bfloat16
    ref = b(x.astype(mx.bfloat16))
    assert mx.array_equal(y, ref).item()
    # It stays close to the float32 row on the same weights.
    monkeypatch.setattr(q4.SparseMoeBlock, "_plain_f32_act", lambda self: None)
    wide = b(x)
    assert wide.dtype == mx.float32
    err = mx.abs(y.astype(mx.float32) - wide).max().item()
    assert err < 0.05 * mx.abs(wide).max().item()


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
def test_other_stacks_read_the_float32_row(monkeypatch, dtype):
    b = _block(dtype)
    assert b.kq_f32_act is None
    y, seen = _gather_inputs(monkeypatch, b, _rows(4))
    assert seen[0][0] == mx.float32
    assert y.dtype == mx.float32
    assert not q4._mixed_row_readers_cast(_Layer(b), "ffn")


@gpu_only
@pytest.mark.parametrize("which", ["gate_proj", "up_proj", "down_proj"])
def test_every_stack_must_be_a_plain_bfloat16_one(monkeypatch, which):
    b = _block(mx.bfloat16)
    lin = getattr(b.switch_mlp, which)
    lin.weight = lin.weight.astype(mx.float32)
    assert b.kq_f32_act is None
    _, seen = _gather_inputs(monkeypatch, b, _rows(2))
    assert seen[0][0] == mx.float32

    class Wrapped(SwitchLinear):
        pass

    b = _block(mx.bfloat16)
    getattr(b.switch_mlp, which).__class__ = Wrapped
    assert b.kq_f32_act is None
    _, seen = _gather_inputs(monkeypatch, b, _rows(2))
    assert seen[0][0] == mx.float32


@gpu_only
def test_the_mixer_is_told_the_block_casts():
    assert q4._mixed_row_readers_cast(_Layer(_block(mx.bfloat16)), "ffn")
    assert not q4._mixed_row_readers_cast(_Layer(_block(mx.float32)), "ffn")


@gpu_only
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_a_half_row_is_read_as_it_is(monkeypatch, dtype):
    _, seen = _gather_inputs(monkeypatch, _block(mx.bfloat16),
                             _rows(4).astype(dtype))
    assert seen[0][0] == dtype


def test_a_cpu_default_device_reads_the_float32_row(monkeypatch):
    b = _block(mx.bfloat16)
    was = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        assert b.kq_f32_act is None
        assert not q4._mixed_row_readers_cast(_Layer(b), "ffn")
        y, seen = _gather_inputs(monkeypatch, b, _rows(4))
        assert seen[0][0] == mx.float32
        assert y.dtype == mx.float32
    finally:
        mx.set_default_device(was)


@gpu_only
@pytest.mark.parametrize("rows", [1, 4])
def test_streamed_experts_read_the_float32_row(monkeypatch, rows):
    """Expert streaming runs decode rows on the CPU stream under a GPU
    default device."""
    from gmlx.stream.expert_streaming import install_expert_streaming

    class _Holder:
        pass

    b = _block(mx.bfloat16)
    b.eval()
    assert b.kq_f32_act == mx.bfloat16
    layer, model = _Holder(), _Holder()
    layer.modules = lambda: [b.switch_mlp]
    model.layers = [layer]
    model.parameters = lambda: {"glu": b.switch_mlp.parameters()}
    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": 1024})
    real_set_wired = mx.set_wired_limit
    try:
        install_expert_streaming(model)
        assert getattr(b.switch_mlp, "_kq_cpu_only", False)
        # Checked before the call: a bfloat16 row here does not return.
        assert b.kq_f32_act is None
        assert not q4._mixed_row_readers_cast(_Layer(b), "ffn")
        y = b(_rows(rows))
        mx.eval(y)
        assert y.dtype == mx.float32
    finally:
        mx.set_wired_limit = real_set_wired
