"""A sorted prefill of the Qwen4 MoE block unsorts its routed rows,
weighs them and sums them in one kernel, with the bits of the three ops,
and its gathers read each token's row through the sort's row map.

``SparseMoeBlock.__call__`` asks the fused SwitchGLU for the mixed rows
(``kq_prefill_mixed``); any other width, member or input keeps the ops.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from helpers import _real_apple_gpu

import gmlx.load.expert_store as es
import gmlx.load.modules as modules
import gmlx.models.qwen4_exp.model as M

pytestmark = pytest.mark.skipif(
    not _real_apple_gpu(), reason="needs a real Apple GPU")


class _Layer(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.mlp = block


def _layer(D=256, inter=256, E=32, k=8, seed=0, dtype=mx.bfloat16):
    """A real router-only block: q8_0 experts, a float shared expert."""
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantSwitchLinear

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    block = M.SparseMoeBlock(SimpleNamespace(
        hidden_size=D, moe_intermediate_size=inter,
        shared_expert_intermediate_size=inter, norm_topk_prob=True,
        num_experts=E, num_experts_per_tok=k))
    for name, (o, i) in (("gate_proj", (inter, D)), ("up_proj", (inter, D)),
                         ("down_proj", (D, inter))):
        leaf = KQuantSwitchLinear(E, o, i, False, "q8_0")
        w = mx.array((rng.standard_normal((E * o, i)) * 0.05).astype(
            np.float32))
        wq, sq = kq.quantize(w, "q8_0")
        leaf.weight, leaf.scales = wq.reshape(E, o, -1), sq
        setattr(block.switch_mlp, name, leaf)
    block.shared_expert.set_dtype(dtype)
    block.shared_expert_gate.set_dtype(dtype)
    block.eval()
    layer = _Layer(block)
    modules.install_fused_moe_glu(layer)
    mx.eval(layer.parameters())
    assert type(layer.mlp).__name__ == "_FusedKQuantMoeBlock"
    assert type(layer.mlp.switch_mlp).__name__ == "_FusedKQuantSwitchGLU"
    return layer


def _x(B, T, D=256, seed=1, dtype=mx.bfloat16):
    mx.random.seed(seed)
    return (mx.random.normal((B, T, D)) * 0.5).astype(dtype)


@pytest.fixture
def combines(monkeypatch):
    calls = []
    real = es.wide_combine
    monkeypatch.setattr(
        es, "wide_combine", lambda *a: calls.append(a[0].shape) or real(*a))
    return calls


def _ops(layer, x, monkeypatch):
    """The block with the three ops."""
    with monkeypatch.context() as mp:
        mp.setattr(modules, "_MIX_BITS_ENABLED", False)
        out = layer.mlp(x)
        mx.eval(out)
    return out


@pytest.mark.parametrize("B,T", [(1, 17), (1, 64), (1, 300), (2, 41),
                                 (1, 1031)])
@pytest.mark.parametrize("concat", [True, False])
@pytest.mark.parametrize("row_map", [True, False])
def test_a_sorted_prefill_has_the_bits_of_the_ops(monkeypatch, combines, B, T,
                                                  concat, row_map):
    monkeypatch.setattr(modules, "_GATEUP_CONCAT_ENABLED", concat)
    monkeypatch.setattr(modules, "_ROW_MAP_ENABLED", row_map)
    layer = _layer()
    x = _x(B, T)
    got = layer.mlp(x)
    mx.eval(got)
    assert combines == [(B * T * 8, 256)]
    want = _ops(layer, x, monkeypatch)
    assert combines == [(B * T * 8, 256)]
    assert got.dtype == want.dtype == mx.bfloat16 and got.shape == want.shape
    assert mx.array_equal(got, want).item()


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_the_35b_shapes_keep_their_bits(monkeypatch, combines, dtype):
    """2048 wide, 512 inside, top 8, a prefill chunk's worth of tokens."""
    layer = _layer(D=2048, inter=512, E=48, k=8, seed=3, dtype=dtype)
    x = _x(1, 2048, D=2048, seed=4, dtype=dtype)
    got = layer.mlp(x)
    mx.eval(got)
    assert combines == [(2048 * 8, 2048)]
    assert mx.array_equal(got, _ops(layer, x, monkeypatch)).item()
    # Tokens differ and the mix weighs: a kernel that read one row or
    # dropped the scores would not have the ops' bits.
    assert not mx.array_equal(got[0, 0], got[0, 1]).item()


def test_each_token_gets_what_it_gets_in_a_smaller_prefill(monkeypatch):
    layer = _layer()
    x = _x(1, 200)
    whole = layer.mlp(x)
    part = layer.mlp(x[:, 40:120])
    assert mx.array_equal(whole[:, 40:120], part).item()


def _route(layer, x):
    """The ids and the mix weights the block hands its experts."""
    b = layer.mlp
    gates = mx.softmax(b.gate(x), axis=-1, precise=True)
    k = b.top_k
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    scores = (scores / scores.sum(axis=-1, keepdims=True)).astype(x.dtype)
    return inds, scores


def test_the_mixed_rows_are_the_members_rows_mixed():
    layer = _layer()
    x = _x(1, 90)
    inds, scores = _route(layer, x)
    sw = layer.mlp.switch_mlp
    got = sw.kq_prefill_mixed(x, inds, scores)
    assert got is not None and got.shape == (1, 90, 256)
    want = (sw(x, inds) * scores[..., None]).sum(axis=-2)
    assert mx.array_equal(got, want).item()


_FLAGS = {
    "arena_rows": ("_kq_arena_rows", True),
    "token_split": ("_kq_in_split", True),
    "scores_sink": ("_kq_scores_sink", True),
    "shared_stamp": ("_kq_shexp_mod", object()),
    "wide_store": ("_kq_wide_store", object()),
}


@pytest.mark.parametrize("why", sorted(_FLAGS) + [
    "fused_width", "unsorted_width", "arena_rows_unfused", "float32_scores",
    "float16_scores", "float32_rows", "float32_both", "float32_member_rows",
    "scores_shape",
    "training", "cpu", "lever", "own_forward"])
def test_the_member_declines_what_another_form_runs(monkeypatch, why):
    layer = _layer()
    sw = layer.mlp.switch_mlp
    x = _x(1, 90)
    inds, scores = _route(layer, x)
    assert sw.kq_prefill_mixed(x, inds, scores) is not None
    if why in _FLAGS:
        object.__setattr__(sw, *_FLAGS[why])
    elif why == "fused_width":
        # 80 pairs: sorted by the stock member, fused by this one.
        x, inds, scores = x[:, :10], inds[:, :10], scores[:, :10]
    elif why == "unsorted_width":
        # 32 pairs past the fused bound: the stock member does not sort.
        object.__setattr__(sw, "_kq_fused_pairs", 8)
        x, inds, scores = x[:, :4], inds[:, :4], scores[:, :4]
    elif why == "arena_rows_unfused":
        monkeypatch.setattr(modules, "_FUSED_MOE_ENABLED", False)
        assert sw.kq_prefill_mixed(x, inds, scores) is not None
        object.__setattr__(sw, "_kq_arena_rows", True)
    elif why in ("float32_both", "float32_member_rows"):
        # Members that hand back float32 rows. With float32 inputs only
        # the scores' dtype stands between them and the kernel; with
        # 16-bit inputs only the routed rows' dtype does.
        leaf = type(sw.down_proj)
        real = leaf.__call__
        monkeypatch.setattr(
            leaf, "__call__",
            lambda self, *a, **k: real(self, *a, **k).astype(mx.float32))
        if why == "float32_both":
            x, scores = x.astype(mx.float32), scores.astype(mx.float32)
    elif why == "float32_scores":
        scores = scores.astype(mx.float32)
    elif why == "float16_scores":
        scores = scores.astype(mx.float16)
    elif why == "float32_rows":
        x = x.astype(mx.float32)
    elif why == "scores_shape":
        scores = scores[..., :-1]
    elif why == "training":
        sw.train()
    elif why == "cpu":
        monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    elif why == "lever":
        monkeypatch.setattr(modules, "_MIX_BITS_ENABLED", False)
    elif why == "own_forward":
        base = type(sw)
        sub = type("_Own", (base,), {"__call__": lambda self, *a, **k:
                                     base.__call__(self, *a, **k)})
        object.__setattr__(sw, "__class__", sub)
    assert sw.kq_prefill_mixed(x, inds, scores) is None


def test_a_block_of_another_member_keeps_the_ops(combines):
    """A stock SwitchGLU (no k-quant experts) has no such call."""
    mx.random.seed(0)
    block = M.SparseMoeBlock(SimpleNamespace(
        hidden_size=64, moe_intermediate_size=64,
        shared_expert_intermediate_size=64, norm_topk_prob=True,
        num_experts=8, num_experts_per_tok=2))
    block.eval()
    assert not hasattr(block.switch_mlp, "kq_prefill_mixed")
    out = block(mx.random.normal((1, 70, 64)))
    mx.eval(out)
    assert combines == [] and out.shape == (1, 70, 64)


def _placed(layer):
    """The install of a load that keeps its experts in memory, such as
    one that streams its lookup table alone: the expert module in the
    stream wrapper, every width routed to the GPU."""
    from gmlx.stream.expert_streaming import install_expert_streaming

    n, _ = install_expert_streaming(SimpleNamespace(layers=[layer]))
    sw = layer.mlp.switch_mlp
    assert n == 1
    assert type(sw).__name__ == "_FusedKQuantSwitchGLU_CPUOffload"
    assert sw._kq_gpu_tokens_default == 1
    assert not getattr(sw, "_kq_cpu_only", False)
    return sw


@pytest.mark.parametrize("B,T", [(1, 300), (2, 41)])
def test_a_wrapper_that_streams_nothing_keeps_the_kernel(monkeypatch,
                                                         combines, B, T):
    layer = _layer()
    x = _x(B, T)
    want = layer.mlp(x)
    mx.eval(want)
    assert combines == [(B * T * 8, 256)]
    sw = _placed(layer)
    got = layer.mlp(x)
    mx.eval(got)
    assert combines == [(B * T * 8, 256)] * 2
    assert mx.array_equal(got, want).item()
    assert mx.array_equal(got, _ops(layer, x, monkeypatch)).item()
    # the wrapper's own call still gives the member's rows
    inds, scores = _route(layer, x)
    rows = (sw(x, inds) * scores[..., None]).sum(axis=-2)
    assert mx.array_equal(sw.kq_prefill_mixed(x, inds, scores), rows).item()


@pytest.mark.parametrize("why", [
    "cpu_only", "gpu_tokens_off", "below_gpu_tokens", "prefetcher", "feeder",
    "decode_feeder", "phase_stats", "unmapped_stacks", "own_forward_under",
    "own_forward_over"])
def test_a_wrapper_with_work_of_its_own_keeps_its_call(monkeypatch, why):
    import gmlx.stream.expert_streaming as xs
    from gmlx.stream.stack_unmap import STAMP

    layer = _layer()
    x = _x(1, 90)
    inds, scores = _route(layer, x)
    if why == "own_forward_under":
        sw = layer.mlp.switch_mlp
        base = type(sw)
        object.__setattr__(sw, "__class__", type(
            "_Own", (base,),
            {"__call__": lambda self, *a, **k: base.__call__(self, *a, **k)}))
        sw = layer.mlp.switch_mlp
        n, _ = xs.install_expert_streaming(SimpleNamespace(layers=[layer]))
        assert n == 1 and type(sw).__name__ == "_Own_CPUOffload"
        assert sw._kq_plain_call(90)
        assert sw.kq_prefill_mixed(x, inds, scores) is None
        return
    sw = _placed(layer)
    assert sw.kq_prefill_mixed(x, inds, scores) is not None
    if why == "cpu_only":
        object.__setattr__(sw, "_kq_cpu_only", True)
    elif why == "gpu_tokens_off":
        monkeypatch.setenv("GMLX_STREAM_GPU_TOKENS", "0")
    elif why == "below_gpu_tokens":
        monkeypatch.setenv("GMLX_STREAM_GPU_TOKENS", "90")
        assert sw.kq_prefill_mixed(x, inds, scores) is not None
        monkeypatch.setenv("GMLX_STREAM_GPU_TOKENS", "91")
    elif why == "prefetcher":
        object.__setattr__(sw, "_kq_prefetcher", object())
    elif why == "feeder":
        object.__setattr__(sw, "_kq_feeder", object())
    elif why == "decode_feeder":
        object.__setattr__(sw, "_kq_decode_feeder", object())
    elif why == "phase_stats":
        monkeypatch.setattr(xs, "_PHASE", {})
    elif why == "unmapped_stacks":
        object.__setattr__(sw, STAMP, {})
    elif why == "own_forward_over":
        wrap = type(sw)
        object.__setattr__(sw, "__class__", type(
            "_Over", (wrap,),
            {"__call__": lambda self, *a, **k: wrap.__call__(self, *a, **k)}))
    assert sw.kq_prefill_mixed(x, inds, scores) is None
