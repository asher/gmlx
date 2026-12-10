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
    router, q8_0 expert stacks, and a narrower bf16 shared expert whose
    width does not match the expert stacks (so it cannot ride the gathers)."""
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantSwitchLinear

    from gmlx.models.qwen4_exp.model import SparseMoeBlock

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    block = (cls or SparseMoeBlock)(SimpleNamespace(
        hidden_size=D, moe_intermediate_size=INTER,
        shared_expert_intermediate_size=INTER // 2, norm_topk_prob=True,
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


_ROUTER_OPS = ("moe_router_topk", "moe_router_matmul_topk")


def _with_copy(monkeypatch, name, wrap):
    """Wrap kq's router op ``name`` with ``wrap(real, name)``; for
    moe_router_matmul_topk also gmlx's one-kernel copy of it
    (router_one.router_topk, the op's bits), which takes one row in its
    place and counts as the op."""
    import mlx_kquant as kq

    import gmlx.load.router_one as ro

    real = getattr(kq, name, None)
    if real is None:
        return
    monkeypatch.setattr(kq, name, wrap(real, name))
    if name == "moe_router_matmul_topk":
        monkeypatch.setattr(ro, "router_topk", wrap(ro.router_topk, name))


@pytest.fixture
def calls(monkeypatch):
    """Counts the router calls (the router on logits, and the one that
    computes them) and keeps the experts each picked."""
    import functools

    seen = []

    def wrap(real, name):
        @functools.wraps(real)
        def spy(*a, **kw):
            out = real(*a, **kw)
            seen.append(out[0])
            return out
        return spy

    for name in _ROUTER_OPS:
        _with_copy(monkeypatch, name, wrap)
    return seen


@pytest.fixture
def router_ops(monkeypatch):
    """The kq router and skinny_matmul calls of a forward, by name."""
    import functools

    seen = []

    def wrap(real, name):
        @functools.wraps(real)
        def spy(*a, **kw):
            seen.append(name)
            return real(*a, **kw)
        return spy

    for name in (*_ROUTER_OPS, "skinny_matmul"):
        _with_copy(monkeypatch, name, wrap)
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


_HAS_ROUTER_MM = pytest.mark.skipif(
    "not hasattr(__import__('mlx_kquant'), 'moe_router_matmul_topk')",
    reason="mlx-kquant without moe_router_matmul_topk")


@_HAS_ROUTER_MM
@pytest.mark.parametrize("t", [1, 2, 4, 10])
def test_the_qwen4_router_is_one_op_at_every_fused_width(calls, router_ops,
                                                         t):
    """The block class opts in (kq_router_mm), so the router computes its
    logits inside the op at 1 to 16 rows and picks the stock forward's
    experts."""
    block, _stock = _block()
    x = _x(t)
    mx.eval(block(x))
    assert router_ops == ["moe_router_matmul_topk"]
    picked = np.sort(np.array(calls[0]).reshape(1, t, K), -1)
    assert np.array_equal(picked, _stock_picks(block, x))


@_HAS_ROUTER_MM
def test_a_row_routes_the_same_alone_and_in_a_batch():
    """The one-op router gives a row the picks and scores it gets alone,
    whatever rows run beside it: one request routes the same way alone
    and next to concurrent ones."""
    import mlx_kquant as kq

    block, _stock = _block()
    xf = _x(8)[0]
    rc = block._kq_router()
    assert rc is not None
    wide = modules._router_topk(kq, xf, rc, K, True, True)
    rows = [modules._router_topk(kq, xf[i:i + 1], rc, K, True, True)
            for i in range(8)]
    mx.eval(wide, rows)
    for i, (inds, sc) in enumerate(rows):
        assert mx.array_equal(inds[0], wide[0][i]).item()
        assert mx.array_equal(sc[0], wide[1][i]).item()


@pytest.mark.parametrize("off", ["lever", "class"])
@pytest.mark.parametrize("t", [1, 4])
def test_the_router_stays_two_ops_without_the_opt_in(calls, router_ops, t, off,
                                                     monkeypatch):
    """GMLX_KQ_ROUTER_MM=0, or a block class that does not opt in, keeps
    the router on logits: MLX's matvec at one row and kq.skinny_matmul at
    2 to 16."""
    block, _stock = _block()
    if off == "lever":
        monkeypatch.setattr(modules, "_FUSED_MOE_ROUTER_MM", False)
    else:
        monkeypatch.setattr(type(block), "kq_router_mm", False,
                            raising=False)
    x = _x(t)
    mx.eval(block(x))
    want = ["moe_router_topk"] if t == 1 else ["skinny_matmul",
                                               "moe_router_topk"]
    assert router_ops == want
    picked = np.sort(np.array(calls[0]).reshape(1, t, K), -1)
    assert np.array_equal(picked, _stock_picks(block, x))


def test_router_skinny_env_off_keeps_the_matmul(calls, router_ops, monkeypatch):
    monkeypatch.setattr(modules, "_FUSED_MOE_SKINNY_ROUTER", False)
    block, _stock = _block()
    x = _x(4)
    mx.eval(block(x))
    assert router_ops == ["moe_router_topk"]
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


@pytest.mark.parametrize("t", [1, 4, 16])
def test_a_float32_row_and_its_bfloat16_cast_give_the_same_bits(t):
    """The block computes a float32 input in the dtype it names
    (kq_f32_act), so a mixer may hand it that row."""
    block, _ = _block()
    assert block.kq_f32_act == mx.bfloat16
    x = _x(t).astype(mx.float32) * 1.001
    got, want = block(x.astype(mx.bfloat16)), block(x)
    mx.eval(got, want)
    assert got.dtype == want.dtype == mx.bfloat16
    assert mx.array_equal(got, want).item()


def test_verify_width_takes_the_fused_block(calls):
    # 11 * K >= 64 is past the default bound, but a qwen4exp verify of up
    # to kq_block_rows rows runs fused.
    block, _ = _block()
    assert 11 <= block.kq_block_rows
    mx.eval(block(_x(11)))
    assert calls


@pytest.fixture
def router_seen(monkeypatch):
    """The router's logits, picks and scores, a call each. The one-op
    router (kq.moe_router_matmul_topk, or gmlx's copy) computes its logits
    inside: None."""
    import mlx_kquant as kq

    seen = []
    real = kq.moe_router_topk

    def spy(logits, *a, **kw):
        out = real(logits, *a, **kw)
        seen.append((logits, out[0], out[1]))
        return out

    monkeypatch.setattr(kq, "moe_router_topk", spy)

    def wrap(real_mm, name):
        def spy_mm(*a, **kw):
            out = real_mm(*a, **kw)
            seen.append((None, out[0], out[1]))
            return out
        return spy_mm

    _with_copy(monkeypatch, "moe_router_matmul_topk", wrap)
    return seen


@pytest.fixture
def skinny_calls(monkeypatch):
    """The input shape of each kq.skinny_matmul call."""
    import mlx_kquant as kq

    seen = []
    real = kq.skinny_matmul

    def spy(*a, **kw):
        seen.append(a[0].shape)
        return real(*a, **kw)

    monkeypatch.setattr(kq, "skinny_matmul", spy)
    return seen


@pytest.mark.parametrize("t", [24, 40])
def test_a_row_past_16_routes_as_it_does_alone(router_seen, skinny_calls, t):
    """A fused call past 16 rows (a decode batch wider than 16) gives each
    row the router logits, experts and scores it gets alone. The router
    matmul there was TF32, 7.7e-4 off the row alone; 16-row skinny chunks
    keep it f32. A row alone on the one-op router (kq_router_mm) shows no
    logits: its experts and scores are held to the wide call's."""
    seen = router_seen
    block, _ = _block()
    block.kq_block_rows = t  # a decode batch of t rows runs fused
    x = _x(t)
    mx.eval(block(x))
    assert skinny_calls == [(min(16, t - i), D) for i in range(0, t, 16)]
    assert len(seen) == 1 and seen[0][0] is not None
    wide = np.array(seen[0][0])
    order = np.argsort(np.array(seen[0][1]), -1)
    picks = np.take_along_axis(np.array(seen[0][1]), order, -1)
    scores = np.array(seen[0][2].astype(mx.float32))
    for i in range(t):
        seen.clear()
        mx.eval(block(x[:, i:i + 1]))
        assert len(seen) == 1, i
        logits, inds, sc = seen[0]
        if logits is not None:
            assert np.abs(wide[i] - np.array(logits)[0]).max() < 1e-5, i
        o = np.argsort(np.array(inds)[0])
        assert np.array_equal(picks[i], np.array(inds)[0][o]), i
        alone = np.array(sc.astype(mx.float32))[0]
        assert np.abs(scores[i][:K][order[i]] - alone[:K][o]).max() < 1e-5, i
        assert np.abs(scores[i][K:] - alone[K:]).max() < 1e-5, i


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


@_HAS_ROUTER_MM
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
@pytest.mark.parametrize("t", [17, 24, 40, 64])
def test_a_qwen4_row_routes_as_alone_in_a_batch_on_the_stock_route(
        router_seen, monkeypatch, dtype, t):
    """At the production bound (kq_block_rows 16) a qwen4exp decode batch
    of 17 to 64 rows runs the block's own forward: the router gate's
    16-row skinny chunks, then softmax and top-k. A row alone runs the
    one-op router (kq.moe_router_matmul_topk). The row gets the same
    experts and scores both ways."""
    block, _ = _block()
    assert block.kq_block_rows == 16 and t > block.kq_block_rows
    gate_logits = []
    gate_cls = type(block.gate)
    real = gate_cls.__call__

    def spy(self, x):
        y = real(self, x)
        if y.shape[-1] == E:
            gate_logits.append(y)
        return y

    monkeypatch.setattr(gate_cls, "__call__", spy)
    mx.random.seed(100)
    x = (mx.random.normal((1, t, D)) * 0.5).astype(dtype)
    mx.eval(block(x))
    assert router_seen == [] and len(gate_logits) == 1  # the stock route
    # The stock forward's routing on the logits it ran.
    gates = mx.softmax(gate_logits[0].reshape(t, E), axis=-1, precise=True)
    inds = mx.argpartition(gates, kth=-K, axis=-1)[..., -K:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    scores = scores / scores.sum(axis=-1, keepdims=True)
    inds = np.array(inds)
    scores = np.array(scores.astype(mx.float32))
    for i in range(t):
        router_seen.clear()
        mx.eval(block(x[:, i:i + 1]))
        assert len(router_seen) == 1 and router_seen[0][0] is None, i
        a_inds = np.array(router_seen[0][1])[0]
        a_scores = np.array(router_seen[0][2].astype(mx.float32))[0, :K]
        oa, ow = np.argsort(a_inds), np.argsort(inds[i])
        assert np.array_equal(a_inds[oa], inds[i][ow]), i
        assert np.abs(a_scores[oa] - scores[i][ow]).max() < 1e-6, i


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
