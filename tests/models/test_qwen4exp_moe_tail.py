"""A router-only MoE block's tail and the hyper-connection combine after it
run as one kernel with the bits of the block's ops and the combine.

``_mlp_combine`` asks the block for its unmixed parts and mixes them into
the combine; any other block, path or input keeps
``_hc_combine(h, mlp(mixed), inject)``.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from helpers import _real_apple_gpu

import gmlx.load.modules as modules
import gmlx.models.qwen4_exp.model as M

gpu_only = pytest.mark.skipif(
    not _real_apple_gpu(), reason="needs a real Apple GPU")

HC = 4


def _parts(rows, k, D, dt, seed):
    """Routed outputs, mix weights (a zeroed slot gives signed zeros), the
    shared expert's output, h and inject as decode hands them over."""
    mx.random.seed(seed)
    y = (mx.random.normal((*rows, k, D)) * 0.4).astype(dt)
    sc = mx.softmax(mx.random.normal((*rows, k + 1)) * 2, axis=-1)
    sc = mx.where(mx.arange(k + 1) == 1, 0.0, sc)
    sh = (mx.random.normal((*rows, D)) * 0.4).astype(dt)
    h = mx.random.normal((*rows, HC, D))
    inj = mx.random.normal((*rows, HC))
    return y, sc, sh, h, inj


@gpu_only
@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [(1, 1), (2, 1), (4, 1), (8, 1), (16, 1),
                                  (1, 5), (2, 4), (3, 3)])
@pytest.mark.parametrize("k,D", [(8, 2048), (6, 256)])
def test_the_tail_kernel_has_the_bits_of_the_ops(rows, k, D, dt):
    y, sc, sh, h, inj = _parts(rows, k, D, dt, seed=sum(rows) * 7 + k)
    got = M._moe_tail_kern(h, y, sc, sh, inj)
    assert got is not None and got.dtype == mx.float32
    want = M._hc_combine(h, M._moe_tail_ops(y, sc, sh), inj, kern=True)
    assert mx.array_equal(got, want).item(), (rows, k, D, dt)


@gpu_only
@pytest.mark.parametrize("bad", ["h_half", "inject_half", "sh_dtype",
                                 "sh_rows", "sc_width", "h_rows", "float32_y",
                                 "cpu"])
def test_the_kernel_declines_inputs_off_its_guard(bad):
    y, sc, sh, h, inj = _parts((2, 1), 8, 256, mx.bfloat16, seed=3)
    assert M._moe_tail_kern(h, y, sc, sh, inj) is not None
    if bad == "h_half":
        h = h.astype(mx.bfloat16)
    elif bad == "inject_half":
        inj = inj.astype(mx.bfloat16)
    elif bad == "sh_dtype":
        sh = sh.astype(mx.float16)
    elif bad == "sh_rows":
        sh = sh[:1]
    elif bad == "sc_width":
        sc = sc[..., :8]
    elif bad == "h_rows":
        h = h[:1]
        inj = inj[:1]
    elif bad == "float32_y":
        y = y.astype(mx.float32)
        sh = sh.astype(mx.float32)
    if bad == "cpu":
        with _cpu_default():
            assert M._moe_tail_kern(h, y, sc, sh, inj) is None
        return
    assert M._moe_tail_kern(h, y, sc, sh, inj) is None


class _cpu_default:
    def __enter__(self):
        self.dev = mx.default_device()
        mx.set_default_device(mx.cpu)

    def __exit__(self, *exc):
        mx.set_default_device(self.dev)


# A real router-only block: q8_0 experts, a narrower bf16 shared expert
# that cannot ride the gathers.
D, INTER, E, K = 256, 256, 32, 8


class _Layer(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.mlp = block


def _layer(seed=0):
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantSwitchLinear

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    block = M.SparseMoeBlock(SimpleNamespace(
        hidden_size=D, moe_intermediate_size=INTER,
        shared_expert_intermediate_size=INTER // 2, norm_topk_prob=True,
        num_experts=E, num_experts_per_tok=K))
    for name, (o, i) in (("gate_proj", (INTER, D)), ("up_proj", (INTER, D)),
                         ("down_proj", (D, INTER))):
        leaf = KQuantSwitchLinear(E, o, i, False, "q8_0")
        w = mx.array((rng.standard_normal((E, o, i)) * 0.05).astype(np.float32))
        leaf.weight, leaf.scales = kq.quantize(w, "q8_0")
        setattr(block.switch_mlp, name, leaf)
    block.shared_expert.set_dtype(mx.bfloat16)
    block.shared_expert_gate.set_dtype(mx.bfloat16)
    block.eval()
    layer = _Layer(block)
    modules.install_fused_moe_glu(layer)
    mx.eval(layer.parameters())
    assert type(layer.mlp).__name__ == "_FusedKQuantMoeBlock"
    return layer


def _hx(B, T, seed=1):
    mx.random.seed(seed)
    x = (mx.random.normal((B, T, D)) * 0.5).astype(mx.bfloat16)
    return mx.random.normal((B, T, HC, D)), x, mx.random.normal((B, T, HC))


@pytest.fixture
def kern_calls(monkeypatch):
    seen = []
    real = M._moe_tail_kern
    # no width takes the kernel that folds the down gather in too
    # (test_qwen4exp_moe_down_tail.py)
    monkeypatch.setattr(M, "_MOE_DOWN_TAIL_ROWS", (1, 0))

    def spy(*a):
        out = real(*a)
        seen.append(out is not None)
        return out

    monkeypatch.setattr(M, "_moe_tail_kern", spy)
    return seen


@gpu_only
@pytest.mark.parametrize("B,T", [(1, 1), (2, 1), (4, 1), (8, 1), (1, 4),
                                 (2, 3)])
def test_a_router_only_block_and_its_combine_keep_their_bits(kern_calls, B,
                                                             T):
    layer = _layer()
    h, x, inj = _hx(B, T)
    got = M._mlp_combine(layer, h, x, inj, kern=True)
    want = M._hc_combine(h, layer.mlp(x), inj, kern=True)
    assert kern_calls == [True]
    assert mx.array_equal(got, want).item()


@gpu_only
def test_the_parts_mix_to_the_blocks_output():
    layer = _layer()
    _, x, _ = _hx(2, 3)
    parts = layer.mlp.kq_tail_parts(x)
    assert isinstance(parts, tuple) and len(parts) == 3
    y, sc, sh = parts
    assert y.shape == (2, 3, K, D) and sc.shape == (6, K + 1)
    assert sh.shape == x.shape
    assert mx.array_equal(M._moe_tail_ops(y, sc, sh), layer.mlp(x)).item()


@gpu_only
def test_a_wide_forward_gives_the_blocks_output(kern_calls):
    """Past the fused widths the block runs its stock forward: the parts
    call hands back its output and the combine takes it as is."""
    layer = _layer()
    h, x, inj = _hx(1, 24)
    r = layer.mlp.kq_tail_parts(x)
    assert not isinstance(r, tuple)
    assert mx.array_equal(r, layer.mlp(x)).item()
    got = M._mlp_combine(layer, h, x, inj, kern=True)
    assert kern_calls == []
    assert mx.array_equal(
        got, M._hc_combine(h, layer.mlp(x), inj, kern=True)).item()


@gpu_only
def test_without_the_kernel_the_ops_keep_the_bits(monkeypatch):
    layer = _layer()
    h, x, inj = _hx(4, 1)
    want = M._hc_combine(h, layer.mlp(x), inj, kern=True)
    monkeypatch.setattr(M, "_moe_tail_kernel", lambda: None)
    got = M._mlp_combine(layer, h, x, inj, kern=True)
    assert mx.array_equal(got, want).item()


def test_the_lever_turns_the_kernel_off(monkeypatch):
    M._moe_tail_kernel.cache_clear()
    monkeypatch.setenv("GMLX_Q4_MOE_TAIL", "0")
    try:
        assert M._moe_tail_kernel() is None
    finally:
        M._moe_tail_kernel.cache_clear()


class _Plain(nn.Module):
    """An mlp with no parts seam, counting its calls."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return x * 2


def test_an_mlp_without_the_seam_is_called_and_combined():
    layer = _Layer(_Plain())
    h, x, inj = _hx(1, 2)
    got = M._mlp_combine(layer, h, x, inj, kern=True)
    assert layer.mlp.calls == 1
    assert mx.array_equal(
        got, M._hc_combine(h, x * 2, inj, kern=True)).item()


def test_kern_off_calls_the_block_not_the_seam():
    """The training path (kern False) keeps the block's own forward."""

    class _Seam(_Plain):
        def kq_tail_parts(self, x):
            raise AssertionError("seam used with kern off")

    layer = _Layer(_Seam())
    h, x, inj = _hx(1, 1)
    M._mlp_combine(layer, h, x, inj, kern=False)
    assert layer.mlp.calls == 1
