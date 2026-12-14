"""CPU work beside GPU engines names the CPU stream on each op. A ``with
mx.stream(mx.cpu)`` scope sets MLX's default device, which is one for the
whole process, so while a streamed model's CPU expert forward, the feeder's
zero-copy check or the vision tower's attention check held one, a GPU
engine on another thread built its ops on the CPU. The forwards built op
by op give the bits the scope gave."""
from __future__ import annotations

import os
import threading

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import gmlx.stream.expert_streaming as es
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU, SwitchMLP
from helpers import _real_apple_gpu

gpu_only = pytest.mark.skipif(
    not _real_apple_gpu(), reason="a GPU default device to keep")

D, INTER, E, TOPK = 256, 256, 8, 2


class _Holder:
    pass


def _streamed(monkeypatch, glu):
    """``glu`` under a forced streamed install: every call takes the CPU
    forward with no feeder."""
    import importlib

    layer = _Holder()
    layer.modules = lambda: [glu]
    model = _Holder()
    model.layers = [layer]
    model.parameters = lambda: {"glu": glu.parameters()}
    mlg = importlib.import_module("gmlx._vendor.mlx_lm.generate")
    monkeypatch.setattr(mx, "set_wired_limit", mx.set_wired_limit)
    monkeypatch.setattr(mlg, "wired_limit", mlg.wired_limit)
    assert es.install_expert_streaming(model, force_stream=True)[0] == 1
    assert glu._kq_cpu_only
    return glu


def _kq_stacks(glu, codec="q4_k"):
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantSwitchLinear

    for i, (name, (o, k)) in enumerate((
            ("gate_proj", (INTER, D)), ("up_proj", (INTER, D)),
            ("down_proj", (D, INTER)))):
        p = KQuantSwitchLinear(E, o, k, False, codec)
        w = kq.quantize(mx.random.normal((E * o, k), key=mx.random.key(11 + i)) * 0.05,
                        codec)[0]
        p.weight = w.reshape(E, o, w.shape[-1])
        mx.eval(p.weight)
        setattr(glu, name, p)
    return glu


def _glu(kind):
    mx.random.seed(5)
    if kind in ("affine", "vlm-affine"):
        cls = SwitchGLU
        if kind == "vlm-affine":
            from gmlx._vendor.mlx_vlm.models.switch_layers import SwitchGLU as cls
        glu = cls(D, INTER, E, bias=True)
        for p in ("gate_proj", "up_proj", "down_proj"):
            setattr(glu, p, getattr(glu, p).to_quantized(group_size=64, bits=4))
    elif kind == "kquant":
        glu = _kq_stacks(SwitchGLU(D, INTER, E))
    elif kind == "fused":
        # The fused kquant forward the load installs. q8_0 stacks take the
        # sorted row map at sorting widths.
        import gmlx.load.modules as modules

        glu = _kq_stacks(SwitchGLU(D, INTER, E), "q8_0")
        glu.__class__ = modules._make_fused_kquant(SwitchGLU, modules._FusedMoeCaps())
        object.__setattr__(glu, "_kq_glu_act", "silu")
    elif kind == "mlp-gelu-precise":
        # SwitchMLP's own activation, which has no CPU-stream form here.
        glu = SwitchMLP(D, INTER, E)
        for p in ("fc1", "fc2"):
            setattr(glu, p, getattr(glu, p).to_quantized(group_size=64, bits=4))
    elif kind == "half":
        glu = SwitchGLU(D, INTER, E, bias=True)
        glu.set_dtype(mx.float16)
    elif kind == "mlp-relu2":
        glu = SwitchMLP(D, INTER, E, activation=nn.ReLU2())
        for p in ("fc1", "fc2"):
            setattr(glu, p, getattr(glu, p).to_quantized(group_size=64, bits=4))
    else:
        glu = SwitchMLP(D, INTER, E, activation=nn.GELU(), bias=True)
        glu.set_dtype(mx.bfloat16)
    mx.eval(glu.parameters())
    glu.eval()
    return glu


def _inputs(rows, kind="affine"):
    """``rows`` routed rows: one sequence of them, or for mlx-vlm's SwitchGLU,
    whose own short sequences take a per-position loop, a batch of rows
    of one token each. With the routing scores for the fused forward."""
    rng = np.random.default_rng(rows)
    x = mx.array(rng.standard_normal((1, rows, D)).astype(np.float32)).astype(
        mx.float16)
    ids = np.stack([rng.permutation(E)[:TOPK] for _ in range(rows)])
    inds = mx.array(ids[None].astype(np.uint32))
    scores = mx.array(rng.uniform(size=(1, rows, TOPK)).astype(np.float32)).astype(
        mx.float16)
    if kind.startswith("vlm"):
        x, inds = x.reshape(rows, 1, D), inds.reshape(rows, 1, TOPK)
    if kind == "mlp-gelu":
        x = x.astype(mx.bfloat16)
    return x, inds, (scores,) if kind == "fused" else ()


KINDS = ["affine", "kquant", "fused", "vlm-affine", "half", "mlp-relu2", "mlp-gelu",
         "mlp-gelu-precise"]


# Rows of two experts each: under the sort, at its width (64 pairs) and
# past it, and past the 512 rows from which a K-quant stack's sorted call
# loops over its expert segments.
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("rows", [1, 3, 32, 64, 300])
def test_the_cpu_expert_forward_gives_the_bits_of_the_cpu_scope(monkeypatch, kind,
                                                                rows):
    glu = _glu(kind)
    x, inds, scores = _inputs(rows, kind)
    want = []
    if kind in ("half", "mlp-gelu"):
        # The half stacks took their own forward in the scope already.
        _streamed(monkeypatch, glu)
        with mx.stream(mx.cpu):
            body = es._switch_mlp_cpu if kind == "mlp-gelu" else es._switch_glu_cpu
            want = body(glu, x, inds, glu.activation)
            mx.eval(want)
    else:
        with mx.stream(mx.cpu):
            want = glu(x, inds, *scores)
            mx.eval(want)
        _streamed(monkeypatch, glu)
    built = []
    real = es._stock_cpu_forward

    def spy(*a, **k):
        y = real(*a, **k)
        built.append(y is not None)
        return y

    monkeypatch.setattr(es, "_stock_cpu_forward", spy)
    got = glu(x, inds, *scores)
    mx.eval(got)
    assert built == [True]
    assert got.dtype == want.dtype and mx.array_equal(got, want)


def _device_beside(monkeypatch, target, name, run, times=4):
    """The default device the main thread reads each time ``run``, on
    another thread, calls ``target.name``: the other thread waits there
    while it is read."""
    real = getattr(target, name)
    at, back = threading.Event(), threading.Event()
    worker = []

    def hook(*a, **k):
        if worker and threading.get_ident() == worker[0]:
            at.set()
            assert back.wait(30)
            back.clear()
        return real(*a, **k)

    monkeypatch.setattr(target, name, hook)
    failed = []

    def work():
        worker.append(threading.get_ident())
        try:
            for _ in range(times):
                run()
        except BaseException as exc:  # noqa: BLE001
            failed.append(exc)

    seen = []
    t = threading.Thread(target=work)
    t.start()
    while t.is_alive():
        if at.wait(0.05):
            at.clear()
            seen.append(mx.default_device())
            back.set()
    t.join()
    assert not failed, failed
    assert seen
    return seen


@gpu_only
@pytest.mark.parametrize("kind, rows", [
    ("kquant", 1), ("half", 1), ("kquant", 32), ("affine", 32), ("fused", 32),
    ("mlp-gelu-precise", 1)])
def test_a_gpu_thread_beside_a_streamed_cpu_expert_forward_keeps_the_gpu(monkeypatch,
                                                                          kind, rows):
    """At 32 rows of two experts, the 64 pairs of a batched decode of 8
    rows at top 8, the forward sorts the rows by expert."""
    glu = _streamed(monkeypatch, _glu(kind))
    x, inds, scores = _inputs(rows, kind)
    mx.eval(x, inds, scores)
    # Each form of the forward sorts with argsort, and expands x first
    # where it does not sort.
    seen = _device_beside(monkeypatch, mx, "argsort" if rows > 1 else "expand_dims",
                          lambda: mx.eval(glu(x, inds, *scores)))
    assert all(d == mx.gpu for d in seen), seen


@gpu_only
def test_a_gpu_thread_beside_the_zero_copy_check_keeps_the_gpu(monkeypatch, tmp_path):
    import gmlx.stream.feeder_common as fc

    raw = np.arange(4 * 8 * 64, dtype=np.uint16).astype(np.uint8)
    path = str(tmp_path / "stack.bin")
    with open(path, "wb") as f:
        f.write(raw.tobytes())

    class _Proj:
        weight = mx.array(raw.reshape(4, 8, 64))

    class _Mod:
        up_proj = _Proj()

    fd = os.open(path, os.O_RDONLY)
    try:
        seen = _device_beside(
            monkeypatch, fc.np, "array",
            lambda: fc.verify_zero_copy(0, [("up", _Mod(), path, 0, 8 * 64)],
                                        {path: fd}))
    finally:
        os.close(fd)
    assert all(d == mx.gpu for d in seen), seen


@gpu_only
def test_a_gpu_thread_beside_the_tower_attention_check_keeps_the_gpu(monkeypatch):
    from gmlx.image import vision_tap

    def run():
        monkeypatch.setattr(vision_tap, "_SDPA_EXACT", {})
        # A head size no other test traces: the compiled forms call the
        # attention when they trace, once for each.
        vision_tap.sdpa_exact(96)

    seen = _device_beside(monkeypatch, mx.fast, "scaled_dot_product_attention", run,
                          times=1)
    assert all(d == mx.gpu for d in seen), seen


def test_the_tower_attention_check_reads_the_cpu_as_the_scope_did():
    from gmlx._vendor.mlx_vlm.models.base import ensure_fused_sdpa
    from gmlx.image.vision_tap import _fused_sdpa_on_cpu

    for d in (64, 72, 112):
        q, k, v = (mx.random.normal((1, 2, 128, d), key=mx.random.key(i))
                   for i in range(3))
        with mx.stream(mx.cpu):
            want = ensure_fused_sdpa(q, k, v, d ** -0.5)
            mx.eval(want)
        got = _fused_sdpa_on_cpu(q, k, v, d ** -0.5)
        assert mx.array_equal(got, want)
