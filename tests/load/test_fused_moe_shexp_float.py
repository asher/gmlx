"""Half-float (bf16 and f16) shared-expert MoE folding in both Regime 3
(_FusedKQuantMoeBlock) and Regime 3b (_FusedKQuantSwitchGLU)."""
from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from helpers import _real_apple_gpu

import gmlx.load.modules as modules
import gmlx.models.qwen4_exp.model as q4

gpu_only = pytest.mark.skipif(
    not _real_apple_gpu(), reason="needs a real Apple GPU")

D, INTER, E, K = 256, 256, 32, 8


class _Shell(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.mlp = block


def _has_shexp_float():
    try:
        import mlx_kquant as kq
    except ImportError:
        return False
    gf = getattr(kq, "shexp_glu_combo_has_kernel", None)
    mf = getattr(kq, "shexp_mix_combo_has_kernel", None)
    if gf is None or mf is None:
        return False
    try:
        return bool(gf("q8_0", "bf16", "bf16") and mf("q8_0", "bf16"))
    except (TypeError, ValueError):
        return False


def _make_qwen4_block(codec="q8_0", se_dtype=mx.bfloat16, preload=False,
                      se_inter=INTER, bias=False, seed=0):
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantSwitchLinear

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    block = q4.SparseMoeBlock(SimpleNamespace(
        hidden_size=D, moe_intermediate_size=INTER,
        shared_expert_intermediate_size=se_inter, norm_topk_prob=True,
        num_experts=E, num_experts_per_tok=K))
    for name, (o, i) in (("gate_proj", (INTER, D)), ("up_proj", (INTER, D)),
                         ("down_proj", (D, INTER))):
        leaf = KQuantSwitchLinear(E, o, i, False, codec)
        w = mx.array((rng.standard_normal((E, o, i)) * 0.05).astype(np.float32))
        leaf.weight, leaf.scales = kq.quantize(w, codec)
        setattr(block.switch_mlp, name, leaf)
    if bias:
        block.shared_expert.down_proj = nn.Linear(se_inter, D, bias=True)
    if not preload and se_dtype is not None:
        block.shared_expert.set_dtype(se_dtype)
    block.shared_expert_gate.set_dtype(mx.bfloat16)
    block.eval()
    shell = _Shell(block)
    stock = type(block)
    modules.install_fused_moe_glu(shell)
    if preload and se_dtype is not None:
        shell.mlp.shared_expert.set_dtype(se_dtype)
        for p in (shell.mlp.shared_expert.gate_proj,
                  shell.mlp.shared_expert.up_proj,
                  shell.mlp.shared_expert.down_proj):
            if type(p) is nn.Linear and "bias" not in p:
                p.__class__ = q4._F32RowLinear
    mx.eval(shell.parameters())
    return shell, stock


def _spy_fold(monkeypatch):
    import mlx_kquant as kq

    seen = []
    real = kq.moe_glu_gather_shexp_kq

    def spy(*a, **kw):
        seen.append(kw.get("shexp_kquant_type"))
        return real(*a, **kw)

    monkeypatch.setattr(kq, "moe_glu_gather_shexp_kq", spy)
    return seen


@gpu_only
@pytest.mark.parametrize("codec", ["q8_0", "q4_k"])
@pytest.mark.parametrize("dtype,tag", [(mx.bfloat16, "bf16"), (mx.float16, "f16")])
@pytest.mark.parametrize("preload", [False, True], ids=["postload", "preload"])
def test_regime3_half_float_shexp_folds_and_matches_stock(
        monkeypatch, codec, dtype, tag, preload):
    if not _has_shexp_float():
        pytest.skip("mlx-kquant build lacks half-float shared-expert kernels")
    shell, stock = _make_qwen4_block(codec=codec, se_dtype=dtype, preload=preload)
    assert type(shell.mlp).__name__ == "_FusedKQuantMoeBlock"
    assert getattr(shell.mlp, "_kq_shexp_fold", True) is True
    seen = _spy_fold(monkeypatch)
    for t in (1, 4, 8, 16):
        seen.clear()
        mx.random.seed(t + 10)
        x = (mx.random.normal((1, t, D)) * 0.5).astype(dtype)
        got = shell.mlp(x)
        want = stock.__call__(shell.mlp, x)
        mx.eval(got, want)
        assert seen == [tag], (codec, tag, preload, t)
        g = np.array(got.astype(mx.float32))
        w = np.array(want.astype(mx.float32))
        assert np.abs(g - w).max() <= 3e-2 * np.abs(w).max(), (codec, tag, t)


@gpu_only
def test_regime3_float32_shexp_falls_back_at_forward(monkeypatch):
    """Install runs before load_weights while weights are float32; if a
    model keeps float32 shared weights, forward falls back to router_only."""
    if not _has_shexp_float():
        pytest.skip("mlx-kquant build lacks half-float shared-expert kernels")
    shell, stock = _make_qwen4_block(se_dtype=mx.float32, preload=False)
    assert type(shell.mlp).__name__ == "_FusedKQuantMoeBlock"
    seen = _spy_fold(monkeypatch)
    x = (mx.random.normal((1, 4, D)) * 0.5).astype(mx.bfloat16)
    got = shell.mlp(x)
    want = stock.__call__(shell.mlp, x)
    mx.eval(got, want)
    assert seen == []
    g = np.array(got.astype(mx.float32))
    w = np.array(want.astype(mx.float32))
    assert np.abs(g - w).max() <= 2e-2 * np.abs(w).max()


@gpu_only
@pytest.mark.parametrize("why", ["bias", "width", "lora", "old_kq"])
def test_regime3_guards_decline_ineligible_shexp(monkeypatch, why):
    if not _has_shexp_float():
        pytest.skip("mlx-kquant build lacks half-float shared-expert kernels")
    import mlx_kquant as kq

    if why == "old_kq":
        monkeypatch.setattr(kq, "shexp_glu_combo_has_kernel",
                            lambda *a, **kw: False)
        shell, _ = _make_qwen4_block()
        assert shell.mlp._kq_shexp_fold is False
        return
    if why == "bias":
        shell, _ = _make_qwen4_block(bias=True)
        assert shell.mlp._kq_shexp_fold is False
        return
    if why == "width":
        shell, _ = _make_qwen4_block(se_inter=INTER // 2)
        assert shell.mlp._kq_shexp_fold is False
        return
    shell, stock = _make_qwen4_block()
    assert getattr(shell.mlp, "_kq_shexp_fold", True) is True
    object.__setattr__(shell.mlp.shared_expert.gate_proj, "_kq_lora", object())
    seen = _spy_fold(monkeypatch)
    x = (mx.random.normal((1, 4, D)) * 0.5).astype(mx.bfloat16)
    got = shell.mlp(x)
    want = stock.__call__(shell.mlp, x)
    mx.eval(got, want)
    assert seen == []
    g = np.array(got.astype(mx.float32))
    w = np.array(want.astype(mx.float32))
    assert np.abs(g - w).max() <= 2e-2 * np.abs(w).max()


@gpu_only
def test_qwen4exp_prepare_runtime_skips_fold_for_tail_widths(monkeypatch):
    """On qwen4exp q8_0 + bf16 blocks, prepare_runtime keeps 1..8 rows on
    the HC-fusing tail kernels and folds 9..16 rows."""
    if not _has_shexp_float():
        pytest.skip("mlx-kquant build lacks half-float shared-expert kernels")
    shell, _ = _make_qwen4_block(codec="q8_0", se_dtype=mx.bfloat16)
    q4.prepare_runtime(shell)
    assert shell.mlp._kq_fold_skip_t == (1, 2, 3, 4, 5, 6, 7, 8)
    seen = _spy_fold(monkeypatch)
    for t in (1, 4, 8):
        seen.clear()
        x = (mx.random.normal((1, t, D)) * 0.5).astype(mx.bfloat16)
        r = shell.mlp.kq_down_tail_parts(x) if t >= 2 else shell.mlp.kq_tail_parts(x)
        assert isinstance(r, tuple)
        assert seen == []
    for t in (9, 16):
        seen.clear()
        x = (mx.random.normal((1, t, D)) * 0.5).astype(mx.bfloat16)
        r = shell.mlp.kq_down_tail_parts(x)
        assert not isinstance(r, tuple)
        assert seen == ["bf16"]


def test_regime3_cpu_device_falls_back_cleanly():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        shell, stock = _make_qwen4_block(codec="q8_0", se_dtype=mx.bfloat16)
        x = (mx.random.normal((1, 2, D)) * 0.5).astype(mx.bfloat16)
        got = shell.mlp(x)
        want = stock.__call__(shell.mlp, x)
        mx.eval(got, want)
        assert mx.allclose(got, want, atol=1e-2, rtol=1e-2).item()
    finally:
        mx.set_default_device(prev)


@gpu_only
@pytest.mark.parametrize("k_slots", [1, 2])
@pytest.mark.parametrize("dtype,tag", [(mx.bfloat16, "bf16"), (mx.float16, "f16")])
def test_regime3b_half_float_shexp_folds_with_multi_slot_and_split_off(
        monkeypatch, k_slots, dtype, tag):
    """Regime 3b folds half-float shared experts (k=1 and k=2) even when
    GMLX_FUSED_MOE_SHEXP_SPLIT=0, and falls back if weights stay float32."""
    if not _has_shexp_float():
        pytest.skip("mlx-kquant build lacks half-float shared-expert kernels")
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantSwitchLinear
    from gmlx.models.hy_v3.model import MoE

    monkeypatch.setenv("GMLX_FUSED_MOE_SHEXP_SPLIT", "0")
    mx.random.seed(k_slots * 17)
    rng = np.random.default_rng(k_slots * 17)
    block = MoE(SimpleNamespace(
        hidden_size=D, expert_hidden_dim=INTER, num_experts=E,
        num_experts_per_tok=4, num_shared_experts=k_slots, route_norm=True,
        router_scaling_factor=1.5, enable_moe_fp32_combine=False))
    for name, (o, i) in (("gate_proj", (INTER, D)), ("up_proj", (INTER, D)),
                         ("down_proj", (D, INTER))):
        leaf = KQuantSwitchLinear(E, o, i, False, "q8_0")
        w = mx.array((rng.standard_normal((E, o, i)) * 0.05).astype(np.float32))
        leaf.weight, leaf.scales = kq.quantize(w, "q8_0")
        setattr(block.switch_mlp, name, leaf)
    block.shared_mlp.set_dtype(dtype)
    block.eval()
    shell = _Shell(block)
    modules.install_fused_moe_glu(shell)
    assert modules.install_hyv3_shexp_fold(shell) == 1
    mx.eval(shell.parameters())
    assert getattr(block.switch_mlp, "_kq_shexp_mod", None) is block.shared_mlp

    seen = _spy_fold(monkeypatch)
    for t in (1, 4):
        seen.clear()
        x = (mx.random.normal((1, t, D)) * 0.5).astype(dtype)
        got = block(x)
        with monkeypatch.context() as mp:
            mp.setattr(modules, "_FUSED_MOE_ENABLED", False)
            want = block(x)
        mx.eval(got, want)
        assert seen == [tag]
        g = np.array(got.astype(mx.float32))
        w = np.array(want.astype(mx.float32))
        assert np.abs(g - w).max() <= 3e-2 * np.abs(w).max()

    # Live float32 weight falls back cleanly instead of invoking the fold.
    block.shared_mlp.set_dtype(mx.float32)
    seen.clear()
    x = (mx.random.normal((1, 2, D)) * 0.5).astype(dtype)
    got = block(x)
    with monkeypatch.context() as mp:
        mp.setattr(modules, "_FUSED_MOE_ENABLED", False)
        want = block(x)
    mx.eval(got, want)
    assert seen == []
    g = np.array(got.astype(mx.float32))
    w = np.array(want.astype(mx.float32))
    assert np.abs(g - w).max() <= 2e-2 * np.abs(w).max()
