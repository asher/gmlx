"""The plain qwen4exp MoE block on half-float expert stacks runs up to 16
rows through two kernels behind the kq router."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from helpers import _real_apple_gpu

import gmlx.models.qwen4_exp.model as q4
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchLinear

gpu_only = pytest.mark.skipif(
    not _real_apple_gpu(), reason="the block kernels are Metal only")

D, N, E, TOP = 256, 128, 16, 4


def _block(dtype=mx.bfloat16, seed=3, hidden=D, inter=N, shared=N):
    """A block as an all-float file loads it: half-float expert stacks and
    shared expert, a float32 router."""
    args = q4.ModelArgs(hidden_size=hidden, num_hidden_layers=1,
                        num_experts=E, num_experts_per_tok=TOP,
                        moe_intermediate_size=inter,
                        shared_expert_intermediate_size=shared)
    mx.random.seed(seed)
    b = q4.SparseMoeBlock(args)
    b.set_dtype(dtype)
    b.gate.weight = b.gate.weight.astype(mx.float32) * 8.0
    b.eval()
    mx.eval(b.parameters())
    return b


def _rows(shape, dtype=mx.bfloat16, seed=5):
    mx.random.seed(seed)
    return mx.random.normal(shape).astype(dtype)


def _f32(a):
    return np.array(a.astype(mx.float32)).astype(np.float64)


def _reference(b, x):
    """The block in float64 on the values the kernels read."""
    xs = _f32(x).reshape(-1, x.shape[-1])
    gw, sg = _f32(b.gate.weight), _f32(b.shared_expert_gate.weight)
    sw, se = b.switch_mlp, b.shared_expert
    wg, wu, wd = (_f32(p.weight) for p in (sw.gate_proj, sw.up_proj,
                                           sw.down_proj))
    sg_w, su_w, sd_w = (_f32(p.weight) for p in (se.gate_proj, se.up_proj,
                                                 se.down_proj))

    def silu(v):
        return v / (1.0 + np.exp(-v))

    out = []
    for r in xs:
        logits = gw @ r
        p = np.exp(logits - logits.max())
        p /= p.sum()
        picks = np.argsort(-p)[:TOP]
        sc = p[picks] / p[picks].sum()
        y = sum(s * (wd[e] @ (silu(wg[e] @ r) * (wu[e] @ r)))
                for e, s in zip(picks, sc))
        gate = 1.0 / (1.0 + np.exp(-(sg @ r)[0]))
        y = y + gate * (sd_w @ (silu(sg_w @ r) * (su_w @ r)))
        out.append(y)
    return np.stack(out).reshape(*x.shape[:-1], -1)


def _run(monkeypatch, block, x):
    """The block's output and how it ran: gathers and kernel calls."""
    seen = {"gather": 0, "kern": 0}
    real_gather, real_kernels = mx.gather_mm, q4._plain_moe_kernels

    def gather(*a, **kw):
        seen["gather"] += 1
        return real_gather(*a, **kw)

    def kernels():
        def wrap(k):
            def call(**kw):
                seen["kern"] += 1
                return k(**kw)
            return call
        return tuple(wrap(k) for k in real_kernels())

    monkeypatch.setattr(mx, "gather_mm", gather)
    monkeypatch.setattr(q4, "_plain_moe_kernels", kernels)
    y = block(x)
    mx.eval(y)
    monkeypatch.setattr(mx, "gather_mm", real_gather)
    monkeypatch.setattr(q4, "_plain_moe_kernels", real_kernels)
    return y, seen


def _rel(y, ref):
    return float(np.linalg.norm(_f32(y) - ref) / np.linalg.norm(ref))


@gpu_only
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("shape", [(1, 1, D), (2, 1, D), (8, 1, D),
                                   (16, 1, D), (1, 6, D), (4, 3, D)])
def test_the_kernels_compute_the_block(monkeypatch, dtype, shape):
    b = _block(dtype)
    x = _rows(shape, dtype)
    y, seen = _run(monkeypatch, b, x)
    assert seen == {"gather": 0, "kern": 2}
    assert y.shape == shape and y.dtype == dtype
    ref = _reference(b, x)
    assert _rel(y, ref) < 6e-3
    monkeypatch.setattr(q4, "_PLAIN_MOE_KERN_ROWS", 0)
    stock, seen = _run(monkeypatch, b, x)
    assert seen == {"gather": 3, "kern": 0}
    # One round at each write: no further from the float product than the
    # stock ops, which round every intermediate.
    assert _rel(y, ref) <= _rel(stock, ref) * 1.05


@gpu_only
def test_a_float32_row_on_bfloat16_stacks_takes_the_kernels(monkeypatch):
    """The block casts the hyper-connection row at its entry."""
    b = _block(mx.bfloat16)
    x = _rows((1, 1, D), mx.float32)
    y, seen = _run(monkeypatch, b, x)
    assert seen == {"gather": 0, "kern": 2}
    assert y.dtype == mx.bfloat16
    assert _rel(y, _reference(b, x.astype(mx.bfloat16))) < 6e-3


def _bias(b):
    sw = b.switch_mlp
    sw.gate_proj.bias = mx.zeros((E, N), dtype=mx.bfloat16)


def _f32_stack(b):
    sw = b.switch_mlp
    sw.down_proj.weight = sw.down_proj.weight.astype(mx.float32)


def _all_f32(b):
    sw, se = b.switch_mlp, b.shared_expert
    for p in (sw.gate_proj, sw.up_proj, sw.down_proj, se.gate_proj,
              se.up_proj, se.down_proj):
        p.weight = p.weight.astype(mx.float32)


def _mixed_half(b):
    se = b.shared_expert
    se.up_proj.weight = se.up_proj.weight.astype(mx.float16)


def _subclass(b):
    class Sub(SwitchLinear):
        pass
    b.switch_mlp.up_proj.__class__ = Sub


def _wrapped_shared(b):
    class Wrapper(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def __call__(self, x):
            return self.base(x)
    b.shared_expert.down_proj = Wrapper(b.shared_expert.down_proj)


def _shared_bias(b):
    b.shared_expert.gate_proj.bias = mx.zeros((N,), dtype=mx.bfloat16)


def _half_router(b):
    b.gate.weight = b.gate.weight.astype(mx.bfloat16)


def _train(b):
    b.train()


def _wrapped_container(b):
    """A container that owns its forward, as expert streaming does."""
    sw = b.switch_mlp

    class Owned(type(sw)):
        def __call__(self, x, indices):
            return super().__call__(x, indices)
    sw.__class__ = Owned



@gpu_only
@pytest.mark.parametrize("change", [
    _bias, _f32_stack, _all_f32, _mixed_half, _subclass, _wrapped_shared,
    _shared_bias, _half_router, _train, _wrapped_container])
def test_the_kernels_decline_a_block_they_do_not_read(monkeypatch, change):
    b = _block()
    x = _rows((2, 1, D))
    _, seen = _run(monkeypatch, b, x)
    assert seen["kern"] == 2
    change(b)
    y, seen = _run(monkeypatch, b, x)
    assert seen == {"gather": 3, "kern": 0}
    assert y.shape == x.shape


def _install_streaming(b):
    """Expert streaming over the block's container, experts in memory:
    what a load that streams only its tables installs."""
    from gmlx.stream.expert_streaming import install_expert_streaming

    class _Holder:
        pass

    layer, model = _Holder(), _Holder()
    layer.modules = lambda: [b.switch_mlp]
    model.layers = [layer]
    model.parameters = lambda: {"glu": b.switch_mlp.parameters()}
    install_expert_streaming(model)
    sw = b.switch_mlp
    assert vars(type(sw)).get("_kq_offload_base") is not None
    assert not getattr(sw, "_kq_cpu_only", False)


@gpu_only
@pytest.mark.parametrize("shape", [(1, 1, D), (8, 1, D)])
def test_the_kernels_run_behind_a_streaming_container_with_experts_in_memory(
        monkeypatch, shape):
    b = _block()
    x = _rows(shape)
    base, seen = _run(monkeypatch, b, x)
    assert seen == {"gather": 0, "kern": 2}
    _install_streaming(b)
    y, seen = _run(monkeypatch, b, x)
    assert seen == {"gather": 0, "kern": 2}
    assert np.array_equal(_f32(y), _f32(base))


@gpu_only
def test_the_kernels_leave_a_call_the_streaming_container_stages(monkeypatch):
    """The container says per call whether it only hands the call on."""
    b = _block()
    x = _rows((2, 1, D))
    _install_streaming(b)
    sw = b.switch_mlp
    asked = []

    def staged(n_tokens):
        asked.append(n_tokens)
        return False

    object.__setattr__(sw, "_kq_plain_call", staged)
    y, seen = _run(monkeypatch, b, x)
    assert asked == [2]
    assert seen == {"gather": 3, "kern": 0}
    assert y.shape == x.shape


@gpu_only
def test_an_expert_lora_is_applied_at_decode_rows(monkeypatch):
    """The adapter's container owns the forward: its delta reaches the
    output where the kernels would otherwise run."""
    from types import SimpleNamespace

    from gmlx.load.modules import _install_expert_lora

    class Model(nn.Module):
        def __init__(self, mlp):
            super().__init__()
            self.mlp = mlp

    b = _block()
    x = _rows((2, 1, D))
    base, _ = _run(monkeypatch, b, x)
    mx.random.seed(7)
    r = 4
    lm = SimpleNamespace(
        a=mx.random.normal((E, r, N)) * 0.1,
        b=mx.random.normal((E, D, r)) * 0.1,
        scale=1.0, transform="passthrough")
    _install_expert_lora(Model(b), {"mlp.switch_mlp.down_proj": lm}, slot=0)
    y, seen = _run(monkeypatch, b, x)
    assert seen["kern"] == 0
    assert _rel(y, _f32(base)) > 1e-2


@gpu_only
@pytest.mark.parametrize("kw", [
    {"hidden": 192}, {"inter": 96, "shared": 96}, {"shared": 256}])
def test_the_kernels_decline_other_widths(monkeypatch, kw):
    """Whole 128-input steps, and a shared expert of the stacks' width."""
    b = _block(**kw)
    x = _rows((2, 1, kw.get("hidden", D)))
    _, seen = _run(monkeypatch, b, x)
    assert seen == {"gather": 3, "kern": 0}


@gpu_only
def test_the_kernels_stop_at_their_rows(monkeypatch):
    b = _block()
    assert q4._PLAIN_MOE_KERN_ROWS == 16
    _, seen = _run(monkeypatch, b, _rows((16, 1, D)))
    assert seen["kern"] == 2
    _, seen = _run(monkeypatch, b, _rows((17, 1, D)))
    assert seen == {"gather": 3, "kern": 0}
    monkeypatch.setattr(q4, "_PLAIN_MOE_KERN_ROWS", 4)
    _, seen = _run(monkeypatch, b, _rows((1, 5, D)))
    assert seen["kern"] == 0
    _, seen = _run(monkeypatch, b, _rows((4, 1, D)))
    assert seen["kern"] == 2


@gpu_only
def test_a_float32_row_on_float16_stacks_keeps_the_stock_ops(monkeypatch):
    b = _block(mx.float16)
    _, seen = _run(monkeypatch, b, _rows((1, 1, D), mx.float32))
    assert seen["kern"] == 0


def test_a_cpu_default_device_keeps_the_stock_ops():
    b = _block()
    x = _rows((2, 1, D))
    was = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        assert q4._plain_moe_kern(b, x) is None
    finally:
        mx.set_default_device(was)
    if _real_apple_gpu():
        assert q4._plain_moe_kern(b, x) is not None


@gpu_only
def test_replaced_weights_are_read(monkeypatch):
    """The plan is kept while the weights are the same arrays."""
    b = _block()
    x = _rows((2, 1, D))
    y0, _ = _run(monkeypatch, b, x)
    assert "_plain_kern" in b.__dict__
    sw = b.switch_mlp
    sw.down_proj.weight = (sw.down_proj.weight * 2).astype(mx.bfloat16)
    b.shared_expert.down_proj.weight = (
        b.shared_expert.down_proj.weight * 2).astype(mx.bfloat16)
    mx.eval(b.parameters())
    y1, seen = _run(monkeypatch, b, x)
    assert seen["kern"] == 2
    assert _rel(y1, _reference(b, x)) < 6e-3
    assert _rel(y1, 2 * _f32(y0)) < 1e-2
    b.gate.weight = -b.gate.weight
    y2, _ = _run(monkeypatch, b, x)
    assert _rel(y2, _reference(b, x)) < 6e-3
