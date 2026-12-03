"""A qwen3-next-shaped MoE block whose shared expert cannot ride the expert
gathers: the fused block class fuses the router alone. The result must
match the block's own forward, with the same experts picked. Real kq
kernels on the GPU."""
from __future__ import annotations

import os
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import gmlx.load.modules as modules

if os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available():
    pytest.skip("the fused MoE kernels need a real GPU and a GPU default device",
                allow_module_level=True)

D, INTER, E, K = 256, 256, 64, 6


class _Shell(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.mlp = block


def _block(seed=0, cls=None, k=K):
    """A qwen4exp block (or another block class of the same shape): fp32
    router, q8_0 expert stacks, bf16 shared expert (not quantized, so it
    cannot be folded into the gathers)."""
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantSwitchLinear

    from gmlx.models.qwen4_exp.model import SparseMoeBlock

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    block = (cls or SparseMoeBlock)(SimpleNamespace(
        hidden_size=D, moe_intermediate_size=INTER,
        shared_expert_intermediate_size=INTER, norm_topk_prob=True,
        num_experts=E, num_experts_per_tok=k))
    for name, (o, i) in (("gate_proj", (INTER, D)), ("up_proj", (INTER, D)),
                         ("down_proj", (D, INTER))):
        leaf = KQuantSwitchLinear(E, o, i, False, "q8_0")
        w = mx.array((rng.standard_normal((E, o, i)) * 0.05).astype(np.float32))
        leaf.weight, leaf.scales = kq.quantize(w, "q8_0")
        setattr(block.switch_mlp, name, leaf)
    block.shared_expert.set_dtype(mx.bfloat16)
    block.shared_expert_gate.set_dtype(mx.bfloat16)
    block.eval()
    shell = _Shell(block)
    stock = type(block)
    modules.install_fused_moe_glu(shell)
    mx.eval(shell.parameters())
    return shell.mlp, stock


def _x(t, seed=1):
    mx.random.seed(seed)
    return (mx.random.normal((1, t, D)) * 0.5).astype(mx.bfloat16)


@pytest.fixture
def calls(monkeypatch):
    """Counts kq.moe_router_topk calls and keeps the experts it picked."""
    import mlx_kquant as kq

    seen = []
    real = kq.moe_router_topk

    def spy(*a, **kw):
        out = real(*a, **kw)
        seen.append(out[0])
        return out

    monkeypatch.setattr(kq, "moe_router_topk", spy)
    return seen


def _stock_picks(block, x):
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    return np.sort(np.array(mx.argpartition(gates, kth=-K, axis=-1)[..., -K:]), -1)


def test_install_puts_the_block_in_router_only_mode():
    block, stock = _block()
    assert type(block).__name__ == "_FusedKQuantMoeBlock"
    assert block._kq_shexp_fold is False
    assert stock.__name__ == "SparseMoeBlock"


@pytest.mark.parametrize("t", [1, 4, 10])
def test_router_only_matches_the_stock_forward(calls, t):
    block, stock = _block()
    x = _x(t)
    got = block(x)
    want = stock.__call__(block, x)
    mx.eval(got, want)
    assert len(calls) == 1
    assert got.dtype == x.dtype and got.shape == x.shape
    picked = np.sort(np.array(calls[0]).reshape(1, t, K), -1)
    assert np.array_equal(picked, _stock_picks(block, x))
    g = np.array(got.astype(mx.float32))
    w = np.array(want.astype(mx.float32))
    # one bf16 rounding of the mix and of the shared-gate product
    assert np.abs(g - w).max() <= 2e-2 * np.abs(w).max()


@pytest.fixture
def skinny_calls(monkeypatch):
    """Counts kq.skinny_matmul calls."""
    import mlx_kquant as kq

    seen = []
    real = kq.skinny_matmul

    def spy(*a, **kw):
        seen.append(a[0].shape)
        return real(*a, **kw)

    monkeypatch.setattr(kq, "skinny_matmul", spy)
    return seen


@pytest.mark.parametrize("t", [1, 2, 4])
def test_router_matvec_takes_the_skinny_kernel_past_width_one(calls, skinny_calls, t):
    """Widths 2..16 route the f32 router through kq.skinny_matmul and pick
    the same experts as the stock forward; width 1 keeps the matvec.
    GMLX_KQ_SKINNY=0 keeps the matmul at every width."""
    block, _stock = _block()
    x = _x(t)
    mx.eval(block(x))
    assert len(calls) == 1
    assert skinny_calls == ([(t, D)] if t > 1 else [])
    picked = np.sort(np.array(calls[0]).reshape(1, t, K), -1)
    assert np.array_equal(picked, _stock_picks(block, x))


def test_router_skinny_env_off_keeps_the_matmul(calls, skinny_calls, monkeypatch):
    monkeypatch.setattr(modules, "_FUSED_MOE_SKINNY_ROUTER", False)
    block, _stock = _block()
    x = _x(4)
    mx.eval(block(x))
    assert len(calls) == 1 and skinny_calls == []
    picked = np.sort(np.array(calls[0]).reshape(1, 4, K), -1)
    assert np.array_equal(picked, _stock_picks(block, x))


@pytest.mark.parametrize("t", [1, 4])
def test_float32_input_takes_the_fused_block(calls, t, monkeypatch):
    """A float32 residual (the hyper-connection models) runs the fused
    block on bf16 and returns bf16, within a bf16 rounding of the stock
    float32 forward, with the same experts picked."""
    block, stock = _block()
    x = _x(t).astype(mx.float32)
    got = block(x)
    with monkeypatch.context() as m:  # the stock forward, unfused experts
        m.setattr(modules, "_FUSED_MOE_ENABLED", False)
        want = stock.__call__(block, x)
    mx.eval(got, want)
    assert len(calls) == 1
    assert got.dtype == mx.bfloat16 and got.shape == x.shape
    assert want.dtype == mx.float32
    picked = np.sort(np.array(calls[0]).reshape(1, t, K), -1)
    assert np.array_equal(picked, _stock_picks(block, x))
    g = np.array(got.astype(mx.float32))
    w = np.array(want)
    assert np.abs(g - w).max() <= 2e-2 * np.abs(w).max()


@pytest.mark.parametrize("t", [1, 4])
def test_float32_input_takes_the_fused_experts(t, monkeypatch):
    """The expert member alone (the path of a block the router-only or
    stock forward calls) takes float32 input through the fused gathers
    on bf16, within a bf16 rounding of the stock gathers' result (also
    bf16: the kq gathers round their output to the weights' half)."""
    block, _ = _block()
    glu = block.switch_mlp
    assert type(glu).__name__ == "_FusedKQuantSwitchGLU"
    x = _x(t).astype(mx.float32)
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    inds = mx.argpartition(gates, kth=-K, axis=-1)[..., -K:]
    got = glu(x, inds)
    with monkeypatch.context() as m:
        m.setattr(modules, "_FUSED_MOE_ENABLED", False)
        want = glu(x, inds)
    mx.eval(got, want)
    assert got.dtype == mx.bfloat16 and got.shape == want.shape
    g = np.array(got.astype(mx.float32))
    w = np.array(want.astype(mx.float32))
    assert np.abs(g - w).max() <= 2e-2 * np.abs(w).max()


def test_verify_width_takes_the_fused_block(calls):
    # 11 * K >= 64 is past the default bound, but a qwen4exp verify of up
    # to kq_block_rows rows runs fused.
    block, _ = _block()
    assert 11 <= block.kq_block_rows
    mx.eval(block(_x(11)))
    assert calls


@pytest.fixture
def router_seen(monkeypatch):
    """kq.moe_router_topk's logits and picks, a call each."""
    import mlx_kquant as kq

    seen = []
    real = kq.moe_router_topk

    def spy(logits, *a, **kw):
        out = real(logits, *a, **kw)
        seen.append((logits, out[0]))
        return out

    monkeypatch.setattr(kq, "moe_router_topk", spy)
    return seen


@pytest.mark.parametrize("t", [24, 40])
def test_a_row_past_16_routes_as_it_does_alone(router_seen, skinny_calls, t):
    """A fused call past 16 rows (a decode batch wider than 16) gives each
    row the router logits and experts it gets alone. The router matmul
    there was TF32, 7.7e-4 off the row alone; 16-row skinny chunks keep
    it f32."""
    seen = router_seen
    block, _ = _block()
    block.kq_block_rows = t  # a decode batch of t rows runs fused
    x = _x(t)
    mx.eval(block(x))
    assert skinny_calls == [(min(16, t - i), D) for i in range(0, t, 16)]
    assert len(seen) == 1
    wide = np.array(seen[0][0])
    picks = np.sort(np.array(seen[0][1]), -1)
    for i in range(t):
        seen.clear()
        mx.eval(block(x[:, i:i + 1]))
        assert np.abs(wide[i] - np.array(seen[0][0])[0]).max() < 1e-5, i
        assert np.array_equal(picks[i], np.sort(np.array(seen[0][1])[0])), i


def test_past_the_chunk_bound_the_router_keeps_the_matmul(router_seen, skinny_calls):
    # Past _ROUTER_F32_MAX_ROWS the chunks' weight rereads cost more than
    # one GEMM: a fused call that wide keeps the matmul.
    t = modules._ROUTER_F32_MAX_ROWS + 8
    block, _ = _block()
    block.kq_block_rows = t
    mx.eval(block(_x(t)))
    assert len(router_seen) == 1 and skinny_calls == []


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_a_batch_on_the_stock_route_routes_each_row_as_alone(
        router_seen, monkeypatch, dtype):
    """A decode batch of 8 rows on a top-8 qwen3-next block leaves the
    fused route (8 x 8 gathered rows is not under 64) for the block's own
    forward, whose router ran as one TF32 GEMM. Each row now gets the
    router logits and experts it gets alone, where the fused route runs
    its f32 GEMV. A float32 input (a hyper-connection model's residual)
    reaches the router rounded to the fused route's half, as alone."""
    from gmlx._vendor.mlx_lm.models.qwen3_next import Qwen3NextSparseMoeBlock

    block, _ = _block(cls=Qwen3NextSparseMoeBlock, k=8)
    gate_logits = []
    gate_cls = type(block.gate)
    real = gate_cls.__call__

    def spy(self, x):
        y = real(self, x)
        if y.shape[-1] == E:
            gate_logits.append(y)
        return y

    monkeypatch.setattr(gate_cls, "__call__", spy)
    t = 8
    mx.random.seed(1)
    # Float32 values a bf16 does not hold, as a hyper-connection residual.
    x = (mx.random.normal((1, t, D)) * 0.5).astype(dtype)
    mx.eval(block(x))
    assert router_seen == [] and len(gate_logits) == 1  # the stock route
    wide = np.array(gate_logits[0]).reshape(t, E)

    def top8(logits):
        return np.sort(np.argsort(-logits)[:8])

    for i in range(t):
        router_seen.clear()
        mx.eval(block(x[:, i:i + 1]))
        alone = np.array(router_seen[0][0])[0, :E]  # the fused route
        assert np.abs(wide[i] - alone).max() < 1e-5, i
        assert np.array_equal(top8(wide[i]), top8(alone)), i


def test_wide_call_takes_the_stock_forward(calls):
    block, stock = _block()
    x = _x(block.kq_block_rows + 1)  # past the verify widths: a prefill
    got = block(x)
    want = stock.__call__(block, x)
    mx.eval(got, want)
    assert calls == []
    assert mx.array_equal(got, want).item()


def test_router_env_off_takes_the_stock_forward(calls, monkeypatch):
    block, stock = _block()
    monkeypatch.setattr(modules, "_FUSED_MOE_ROUTER_ENABLED", False)
    x = _x(1)
    got = block(x)
    want = stock.__call__(block, x)
    mx.eval(got, want)
    assert calls == []
    assert mx.array_equal(got, want).item()


def test_control_fallback_keeps_the_activation_dtype():
    """The expert-controls forward on a block with an fp32 router returns
    the activation dtype."""
    from gmlx.stream.moe_experts import qwen3_next_moe_forward

    block, _ = _block()
    assert block.gate.weight.dtype == mx.float32
    x = _x(12)
    assert qwen3_next_moe_forward(block, x).dtype == x.dtype
