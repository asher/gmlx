"""A router-only MoE block's routed down gather, its tail and the
hyper-connection combine after it run as one kernel, and the shared
expert's silu and product as one compiled op, with the bits of kq's down
gather, the tail kernel and the ops.

``_mlp_combine`` asks the block for the GLU rows and the down stack where
the member can hand them over, at 2 to 8 rows; any other block, path,
width or input keeps the tail kernel over the block's routed outputs.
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


def _stack(E, N, K, seed=0, codec="q8_0"):
    import mlx_kquant as kq

    rng = np.random.default_rng(seed)
    w = mx.array((rng.standard_normal((E * N, K)) * 0.05).astype(np.float32))
    return kq.quantize(w, codec)[0].reshape(E, N, -1)


def _case(rows, K, D, k, E, dt, seed=0, hc=HC):
    """GLU rows, ids, mix weights with a zeroed slot, the shared expert's
    output, h and inject."""
    rng = np.random.default_rng(seed)
    n = int(np.prod(rows))
    hx = mx.array((rng.standard_normal((n, k, K)) * 1.5).astype(
        np.float32)).astype(dt)
    idx = mx.array(rng.integers(0, E, size=(n, k)).astype(np.uint32))
    sc = rng.random((*rows, k + 1)).astype(np.float32)
    sc[..., 1] = 0.0
    sh = mx.array((rng.standard_normal((*rows, D)) * 0.4).astype(
        np.float32)).astype(dt)
    h = mx.array((3 * rng.standard_normal((*rows, hc, D))).astype(np.float32))
    inj = mx.array(rng.standard_normal((*rows, hc)).astype(np.float32))
    return h, hx, _stack(E, D, K, seed), idx, mx.array(sc), sh, inj


def _two_kernels(h, hx, wd, idx, sc, sh, inj):
    """kq's down gather, then the tail kernel."""
    import mlx_kquant as kq

    rows = h.shape[:-2]
    n, k, _ = hx.shape
    y = kq.gather_qmv_kq(hx, wd, "q8_0", idx).reshape(n, k, -1)
    return M._moe_tail_kern(h, y.reshape(*rows, k, y.shape[-1]), sc, sh, inj)


@gpu_only
@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [(1, 1), (2, 1), (4, 1), (8, 1), (16, 1),
                                  (1, 3), (2, 2), (5, 1)])
@pytest.mark.parametrize("K,D,k,E", [(512, 2048, 8, 64), (256, 512, 4, 16),
                                     (1024, 256, 8, 16), (768, 1032, 6, 8)])
def test_the_kernel_has_the_bits_of_the_gather_and_the_tail(rows, K, D, k, E,
                                                            dt):
    args = _case(rows, K, D, k, E, dt, seed=sum(rows) + K)
    want = _two_kernels(*args)
    got = M._moe_down_tail_kern(*args)
    assert want is not None and got is not None
    assert got.shape == want.shape and got.dtype == mx.float32
    assert mx.array_equal(got, want).item(), (rows, K, D, k, dt)


@gpu_only
def test_signed_ids_read_as_the_unsigned_ones():
    args = list(_case((2, 1), 512, 256, 8, 16, mx.bfloat16, seed=5))
    want = M._moe_down_tail_kern(*args)
    args[3] = args[3].astype(mx.int32)
    assert mx.array_equal(M._moe_down_tail_kern(*args), want).item()


@gpu_only
def test_each_row_gets_what_it_gets_alone():
    h, hx, wd, idx, sc, sh, inj = _case((4, 1), 512, 256, 8, 16, mx.bfloat16,
                                        seed=7)
    got = M._moe_down_tail_kern(h, hx, wd, idx, sc, sh, inj)
    for i in range(4):
        s = slice(i, i + 1)
        alone = M._moe_down_tail_kern(h[s], hx[s], wd, idx[s], sc[s], sh[s],
                                      inj[s])
        assert mx.array_equal(alone, got[s]).item(), i


_BAD = {
    "h_half": ("h", lambda a: a.astype(mx.bfloat16)),
    "h_flat": ("h", lambda a: a.reshape(-1)),
    "inject_half": ("inject", lambda a: a.astype(mx.bfloat16)),
    "inject_shape": ("inject", lambda a: a[..., :-1]),
    "float32_rows": ("hx", lambda a: a.astype(mx.float32)),
    "sh_dtype": ("sh", lambda a: a.astype(mx.float16)),
    "sh_width": ("sh", lambda a: a[..., :-8]),
    "too_few_rows": ("hx", lambda a: a[:1]),
    "flat_rows": ("hx", lambda a: a.reshape(-1)),
    "ids_width": ("idx", lambda a: a[:, :-1]),
    "ids_int64": ("idx", lambda a: a.astype(mx.int64)),
    "ids_flat": ("idx", lambda a: a.reshape(-1)),
    "short_K": ("hx", lambda a: a[..., :-32]),
    "stack_dtype": ("wd", lambda a: a.astype(mx.int8)),
    "stack_bytes": ("wd", lambda a: a.reshape(-1)[:-1]),
    "sc_width": ("sc", lambda a: a[..., :-1]),
    "sc_half": ("sc", lambda a: a.astype(mx.bfloat16)),
}


@gpu_only
@pytest.mark.parametrize("bad", sorted(_BAD) + [
    "cpu", "odd_D", "small_K", "zero_K", "K_288", "float32_rows_and_sh",
    "one_row_short", "one_row_over"])
def test_the_kernel_declines_inputs_off_its_guard(bad):
    names = ["h", "hx", "wd", "idx", "sc", "sh", "inject"]
    if bad == "odd_D":
        args = list(_case((2, 1), 512, 252, 8, 16, mx.bfloat16, seed=3))
    elif bad == "small_K":
        args = list(_case((2, 1), 128, 256, 8, 16, mx.bfloat16, seed=3))
    elif bad == "K_288":
        # whole q8_0 blocks, a stack that matches, not whole lane passes
        args = list(_case((2, 1), 288, 256, 8, 16, mx.bfloat16, seed=3))
    elif bad == "zero_K":
        args = list(_case((2, 1), 512, 256, 8, 16, mx.bfloat16, seed=3))
        args[1] = args[1][..., :0]
    elif bad == "float32_rows_and_sh":
        args = list(_case((2, 1), 512, 256, 8, 16, mx.bfloat16, seed=3))
        args[1] = args[1].astype(mx.float32)
        args[5] = args[5].astype(mx.float32)
    elif bad in ("one_row_short", "one_row_over"):
        # GLU rows and ids that agree with each other, not with h
        n = 1 if bad == "one_row_short" else 3
        args = list(_case((2, 1), 512, 256, 8, 16, mx.bfloat16, seed=3))
        o = list(_case((n, 1), 512, 256, 8, 16, mx.bfloat16, seed=3))
        args[1], args[3] = o[1], o[3]
    else:
        args = list(_case((2, 1), 512, 256, 8, 16, mx.bfloat16, seed=3))
        assert M._moe_down_tail_kern(*args) is not None
    if bad == "cpu":
        with _cpu_default():
            assert M._moe_down_tail_kern(*args) is None
        return
    if bad in _BAD:
        name, f = _BAD[bad]
        i = names.index(name)
        args[i] = f(args[i])
    assert M._moe_down_tail_kern(*args) is None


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


def _layer(seed=0, down="q8_0"):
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
        codec = down if name == "down_proj" else "q8_0"
        leaf = KQuantSwitchLinear(E, o, i, False, codec)
        w = mx.array((rng.standard_normal((E, o, i)) * 0.05).astype(np.float32))
        leaf.weight, leaf.scales = kq.quantize(w, codec)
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
    seen = {"down_tail": [], "tail": []}
    real_dt, real_t = M._moe_down_tail_kern, M._moe_tail_kern

    def spy_dt(*a):
        out = real_dt(*a)
        seen["down_tail"].append(out is not None)
        return out

    def spy_t(*a):
        out = real_t(*a)
        seen["tail"].append(out is not None)
        return out

    monkeypatch.setattr(M, "_moe_down_tail_kern", spy_dt)
    monkeypatch.setattr(M, "_moe_tail_kern", spy_t)
    return seen


def _reference(layer, h, x, inj):
    """The block's own forward, then the combine."""
    return M._hc_combine(h, layer.mlp(x), inj, kern=True)


@gpu_only
@pytest.mark.parametrize("B,T", [(2, 1), (3, 1), (4, 1), (1, 2), (1, 4),
                                 (2, 2), (5, 1), (8, 1), (1, 5), (1, 8),
                                 (2, 3), (2, 4), (9, 1), (16, 1), (1, 9),
                                 (3, 3)])
def test_a_router_only_block_and_its_combine_keep_their_bits(kern_calls, B,
                                                             T):
    layer = _layer()
    h, x, inj = _hx(B, T)
    got = M._mlp_combine(layer, h, x, inj, kern=True)
    assert kern_calls == {"down_tail": [True], "tail": []}
    assert mx.array_equal(got, _reference(layer, h, x, inj)).item()


@gpu_only
@pytest.mark.parametrize("B,T", [(1, 1), (33, 1), (1, 33), (7, 5)])
def test_one_row_and_past_thirty_two_rows_stay_two_kernels(
        kern_calls, monkeypatch, B, T):
    layer = _layer()
    h, x, inj = _hx(B, T)
    got = M._mlp_combine(layer, h, x, inj, kern=True)
    if B * T == 1:
        assert kern_calls == {"down_tail": [], "tail": [True]}
        # the same call through the one kernel has the same bits
        monkeypatch.setattr(M, "_MOE_DOWN_TAIL_ROWS", (1, 1))
        one = M._mlp_combine(layer, h, x, inj, kern=True)
        assert kern_calls == {"down_tail": [True], "tail": [True]}
        assert mx.array_equal(one, got).item()
    else:
        assert kern_calls == {"down_tail": [], "tail": []}
        assert mx.array_equal(got, _reference(layer, h, x, inj)).item()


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
    return sw


@gpu_only
@pytest.mark.parametrize("B,T", [(2, 1), (4, 1), (1, 4)])
def test_a_wrapper_that_streams_nothing_hands_the_gather_over(kern_calls, B,
                                                              T):
    layer = _layer()
    h, x, inj = _hx(B, T)
    want = _reference(layer, h, x, inj)
    _placed(layer)
    got = M._mlp_combine(layer, h, x, inj, kern=True)
    assert kern_calls == {"down_tail": [True], "tail": []}
    assert mx.array_equal(got, want).item()
    assert mx.array_equal(got, _reference(layer, h, x, inj)).item()


@gpu_only
@pytest.mark.parametrize("why", [
    "cpu_only", "gpu_tokens_off", "below_gpu_tokens", "prefetcher", "feeder",
    "decode_feeder", "phase_stats", "unmapped_stacks", "own_forward_over",
    "scores_sink"])
def test_a_wrapper_with_work_of_its_own_keeps_its_call(kern_calls,
                                                       monkeypatch, why):
    import gmlx.stream.expert_streaming as xs
    from gmlx.stream.stack_unmap import STAMP

    layer = _layer()
    h, x, inj = _hx(2, 1)
    want = _reference(layer, h, x, inj)
    ids = mx.zeros((2, 1, K), dtype=mx.uint32)
    if why == "scores_sink":
        sw = layer.mlp.switch_mlp
        assert sw.kq_h_down(x, ids) is not None
        object.__setattr__(sw, "_kq_scores_sink", True)
        assert sw.kq_h_down(x, ids) is None
        return
    sw = _placed(layer)
    assert sw.kq_h_down(x, ids) is not None
    if why == "cpu_only":
        object.__setattr__(sw, "_kq_cpu_only", True)
    elif why == "gpu_tokens_off":
        monkeypatch.setenv("GMLX_STREAM_GPU_TOKENS", "0")
    elif why == "below_gpu_tokens":
        monkeypatch.setenv("GMLX_STREAM_GPU_TOKENS", "2")
        assert sw.kq_h_down(x, ids) is not None
        monkeypatch.setenv("GMLX_STREAM_GPU_TOKENS", "3")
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
    assert sw.kq_h_down(x, ids) is None
    if why in ("own_forward_over",):
        got = M._mlp_combine(layer, h, x, inj, kern=True)
        assert kern_calls == {"down_tail": [], "tail": [True]}
        assert mx.array_equal(got, want).item()


@gpu_only
def test_the_parts_are_the_blocks_parts():
    layer = _layer()
    _, x, _ = _hx(2, 3)
    parts = layer.mlp.kq_down_tail_parts(x)
    assert isinstance(parts, tuple) and len(parts) == 6
    hx, wd, idx, ydown, sc, sh = parts
    y3, sc3, sh3 = layer.mlp.kq_tail_parts(x)
    assert hx.shape == (6, K, INTER)
    assert idx.shape == hx.shape[:2]
    assert wd is layer.mlp.switch_mlp.down_proj.weight
    assert mx.array_equal(ydown(), y3).item()
    assert mx.array_equal(sc, sc3).item() and mx.array_equal(sh, sh3).item()


@gpu_only
def test_a_wide_forward_gives_the_blocks_output(kern_calls):
    layer = _layer()
    h, x, inj = _hx(1, 40)
    r = layer.mlp.kq_down_tail_parts(x)
    assert not isinstance(r, tuple)
    assert mx.array_equal(r, layer.mlp(x)).item()
    got = M._mlp_combine(layer, h, x, inj, kern=True)
    assert kern_calls == {"down_tail": [], "tail": []}
    assert mx.array_equal(got, _reference(layer, h, x, inj)).item()


@gpu_only
def test_a_declined_kernel_runs_the_gather_and_the_tail(kern_calls,
                                                        monkeypatch):
    layer = _layer()
    h, x, inj = _hx(4, 1)
    want = _reference(layer, h, x, inj)
    monkeypatch.setattr(M, "_moe_down_tail_kern", lambda *a: None)
    got = M._mlp_combine(layer, h, x, inj, kern=True)
    assert kern_calls["tail"] == [True]
    assert mx.array_equal(got, want).item()


@gpu_only
@pytest.mark.parametrize("why", ["codec", "bias", "out_scale", "lora",
                                 "swapped", "arena_rows"])
def test_a_down_stack_the_kernel_does_not_read_keeps_the_tail(kern_calls,
                                                              why):
    layer = _layer(down="q6_k" if why == "codec" else "q8_0")
    down = layer.mlp.switch_mlp.down_proj
    if why == "bias":
        down.bias = mx.zeros((E, D))
    elif why == "out_scale":
        object.__setattr__(down, "out_scale", mx.ones((D,)))
    elif why == "lora":
        object.__setattr__(down, "_kq_lora", object())
    elif why == "swapped":
        object.__setattr__(layer.mlp.switch_mlp, "_kq_weights_swapped", True)
    elif why == "arena_rows":
        # short calls padded to the row floor: the member's own kernels
        object.__setattr__(layer.mlp.switch_mlp, "_kq_arena_rows", True)
    h, x, inj = _hx(2, 1)
    assert layer.mlp.switch_mlp.kq_h_down(
        x, mx.zeros((2, 1, K), dtype=mx.uint32)) is None
    if why in ("bias", "out_scale", "lora"):
        # the hand-over is declined; the stub is not a forward (kq has no
        # biased q8_0 gather)
        return
    r = layer.mlp.kq_down_tail_parts(x)
    assert isinstance(r, tuple) and len(r) == 3
    got = M._mlp_combine(layer, h, x, inj, kern=True)
    assert kern_calls == {"down_tail": [], "tail": [True]}
    assert mx.array_equal(got, _reference(layer, h, x, inj)).item()


@gpu_only
def test_a_call_off_the_fused_gathers_is_not_handed_over():
    layer = _layer()
    sw = layer.mlp.switch_mlp
    _, x, _ = _hx(1, 40)
    # 320 row and expert pairs: the member's sorted path
    assert sw.kq_h_down(x, mx.zeros((1, 40, K), dtype=mx.uint32)) is None
    _, x, _ = _hx(2, 1)
    ids = mx.zeros((2, 1, K), dtype=mx.uint32)
    assert sw.kq_h_down(x, ids) is not None
    sw.train()
    assert sw.kq_h_down(x, ids) is None


@gpu_only
def test_float32_rows_are_handed_over_as_the_member_reads_them():
    layer = _layer()
    sw = layer.mlp.switch_mlp
    mx.random.seed(4)
    x = mx.random.normal((2, 1, D)) * 0.5
    ids = mx.array(np.arange(2 * K, dtype=np.uint32).reshape(2, 1, K))
    hx, wd, idx, ydown = sw.kq_h_down(x, ids)
    assert hx.dtype == mx.bfloat16 and hx.shape == (2, K, INTER)
    assert mx.array_equal(ydown(), sw(x, ids)).item()
    assert mx.array_equal(ydown(), sw(x.astype(mx.bfloat16), ids)).item()


@gpu_only
def test_the_lever_keeps_the_tail_kernel(kern_calls, monkeypatch):
    layer = _layer()
    h, x, inj = _hx(2, 1)
    want = M._mlp_combine(layer, h, x, inj, kern=True)
    assert kern_calls == {"down_tail": [True], "tail": []}
    M._moe_down_tail_kernel.cache_clear()
    monkeypatch.setenv("GMLX_Q4_MOE_DOWN_TAIL", "0")
    try:
        assert M._moe_down_tail_kernel() is None
        got = M._mlp_combine(layer, h, x, inj, kern=True)
    finally:
        M._moe_down_tail_kernel.cache_clear()
    assert kern_calls == {"down_tail": [True], "tail": [True]}
    assert mx.array_equal(got, want).item()


def test_kern_off_calls_the_block_not_the_seam():
    class _Seam(nn.Module):
        calls = 0

        def __call__(self, x):
            type(self).calls += 1
            return x * 2

        def kq_tail_parts(self, x):
            raise AssertionError("seam used with kern off")

        def kq_down_tail_parts(self, x):
            raise AssertionError("seam used with kern off")

    layer = _Layer(_Seam())
    h, x, inj = _hx(1, 1)
    M._mlp_combine(layer, h, x, inj, kern=False)
    assert _Seam.calls == 1


@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("shape", [(1, 1, 640), (8, 1, 640), (1, 5, 640),
                                   (3, 1, 4096), (2, 2, 7)])
def test_the_compiled_silu_product_has_the_bits_of_the_ops(shape, dt):
    rng = np.random.default_rng(sum(shape))
    for scale in (1.0, 4.0, 13.0):
        g = mx.array((rng.standard_normal(shape) * scale).astype(
            np.float32)).astype(dt)
        u = mx.array(rng.standard_normal(shape).astype(np.float32)).astype(dt)
        got, want = M._silu_mul(g, u), nn.silu(g) * u
        assert got.dtype == want.dtype
        assert mx.array_equal(got, want).item(), (shape, dt, scale)


@pytest.fixture
def silu_calls(monkeypatch):
    real, calls = M._silu_mul, []

    def spy(g, u):
        calls.append(g.shape)
        return real(g, u)

    monkeypatch.setattr(M, "_silu_mul", spy)
    return calls


def _mlp():
    mx.random.seed(2)
    mlp = M.MLP(256, 640)
    mlp.set_dtype(mx.bfloat16)
    mlp.eval()
    return mlp


@pytest.mark.parametrize("shape,one", [
    ((1, 1, 256), True), ((4, 1, 256), True), ((1, 4, 256), True),
    ((2, 2, 256), True), ((5, 1, 256), False), ((1, 5, 256), False),
    ((2, 3, 256), False), ((1, 300, 256), False)])
def test_the_shared_expert_compiles_its_product_through_four_rows(
        silu_calls, shape, one):
    mlp = _mlp()
    x = (mx.random.normal(shape) * 0.5).astype(mx.bfloat16)
    got = mlp(x)
    assert silu_calls == ([(*shape[:-1], 640)] if one else [])
    g, u = mlp.gate_proj(x), mlp.up_proj(x)
    assert mx.array_equal(got, mlp.down_proj(nn.silu(g) * u)).item()


def test_a_training_shared_expert_keeps_the_ops(silu_calls):
    mlp = _mlp()
    x = (mx.random.normal((2, 1, 256)) * 0.5).astype(mx.bfloat16)
    mlp.train()
    want = mlp(x)
    assert silu_calls == []
    mlp.eval()
    assert mx.array_equal(mlp(x), want).item()
    assert silu_calls == [(2, 1, 640)]


def test_the_shared_expert_keeps_its_bits_with_the_lever_off(monkeypatch,
                                                             silu_calls):
    mlp = _mlp()
    x = (mx.random.normal((2, 2, 256)) * 0.5).astype(mx.bfloat16)
    want = mlp(x)
    assert silu_calls == [(2, 2, 640)]
    M._silu_mul_lever.cache_clear()
    monkeypatch.setenv("GMLX_Q4_SILU_MUL", "0")
    try:
        assert not M._silu_mul_lever()
        got = mlp(x)
    finally:
        M._silu_mul_lever.cache_clear()
    assert silu_calls == [(2, 2, 640)]
    assert mx.array_equal(got, want).item()
