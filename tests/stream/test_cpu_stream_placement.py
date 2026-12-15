"""CPU work beside GPU engines names the CPU stream on each op. A ``with
mx.stream(mx.cpu)`` scope sets MLX's default device, which is one for the
whole process, so while a streamed model's CPU expert forward, the feeder's
zero-copy check or the vision tower's attention check held one, a GPU
engine on another thread built its ops on the CPU. The forwards built op
by op give the bits the scope gave."""
from __future__ import annotations

import contextlib
import functools
import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import gmlx.stream.expert_streaming as es
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU, SwitchMLP
from helpers import _real_apple_gpu
from helpers import device_beside as _device_beside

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


@functools.cache
def _kq_weights(codec="q4_k"):
    """Quantized K-quant weights cached once per codec and reused by fresh
    KQuantSwitchLinear shells."""
    import mlx_kquant as kq

    out = []
    for i, (name, (o, k)) in enumerate((
            ("gate_proj", (INTER, D)), ("up_proj", (INTER, D)),
            ("down_proj", (D, INTER)))):
        w = kq.quantize(mx.random.normal((E * o, k), key=mx.random.key(11 + i)) * 0.05,
                        codec)[0]
        w = w.reshape(E, o, w.shape[-1])
        mx.eval(w)
        out.append((name, o, k, w))
    return tuple(out)


def _kq_stacks(glu, codec="q4_k"):
    from mlx_kquant.nn import KQuantSwitchLinear

    for name, o, k, w in _kq_weights(codec):
        p = KQuantSwitchLinear(E, o, k, False, codec)
        p.weight = w
        setattr(glu, name, p)
    return glu


def _fused(codec="q8_0", act="silu", activation=None):
    """The fused kquant SwitchGLU the load installs. q8_0 stacks take the
    sorted row map at sorting widths."""
    import gmlx.load.modules as modules

    kw = {} if activation is None else {"activation": activation}
    glu = _kq_stacks(SwitchGLU(D, INTER, E, **kw), codec)
    glu.__class__ = modules._make_fused_kquant(SwitchGLU, modules._FusedMoeCaps())
    object.__setattr__(glu, "_kq_glu_act", act)
    return glu


def _act(kind):
    """The activation of each streamed MoE family, at its shipped
    parameters; a ``-vlm`` kind takes the mlx-vlm copy's class."""
    import importlib

    vlm = kind.endswith("-vlm")
    if kind.startswith("limited"):
        mod = ("gmlx._vendor.mlx_vlm.models.deepseek_v4.language" if vlm
               else "gmlx.models.deepseek_v4.model")
        # 10 in deepseek-v4 and glm5-next GGUFs, 0 where a hy-v4 config
        # sets none.
        return importlib.import_module(mod).LimitedSwiGLU(
            0.0 if kind == "limited-0" else 10.0)
    if kind == "swiglu-oai":
        from gmlx.models.minimax_m3 import SwiGLUOAI

        return SwiGLUOAI(1.702, 7.0)
    if kind.startswith("geglu"):
        mod = ("gmlx._vendor.mlx_vlm.models.gemma4_text.language" if vlm
               else "gmlx.models.gemma4.language")
        return importlib.import_module(mod).GeGLU()
    if kind.startswith("situ"):
        from gmlx.models.kimi_k3 import SituActivation

        # A linear beta of 0 leaves the up branch as it is.
        return SituActivation(4.0, 0.0 if kind == "situ-0" else 25.0)
    mod = ("gmlx._vendor.mlx_vlm.models.gpt_oss.language" if vlm
           else "gmlx._vendor.mlx_lm.models.gpt_oss")
    return importlib.import_module(mod).SwiGLU()


def _routed(glu):
    """``glu``, an mlx-vlm SwitchGLU, as the load leaves it: block routing
    swaps the class of one off mlx-vlm's quantized stacks."""
    import gmlx.load.modules as modules

    holder = nn.Module()
    holder.glu = glu
    assert modules.install_switch_glu_block_routing(holder) == 1
    assert type(glu).__name__ == "_BlockRoutedSwitchGLU"
    return glu


@functools.cache
def _pi8_weights():
    out = []
    for i, (name, (o, k)) in enumerate((
            ("gate_proj", (INTER, D)), ("up_proj", (INTER, D)),
            ("down_proj", (D, INTER)))):
        w = mx.random.normal((E, o, k), key=mx.random.key(51 + i)) * 0.05
        sc = mx.max(mx.abs(w), axis=-1) / 127
        q = mx.clip(mx.round(w / sc[..., None]), -127, 127).astype(mx.int8)
        mx.eval(q, sc)
        out.append((name, o, k, q, sc))
    return tuple(out)


def _pi8_stacks(glu):
    """``glu`` on planar int8 stacks, per-channel float32 scales."""
    from gmlx.load.planar_int8 import KQuantInt8SwitchLinear

    for name, o, k, q, sc in _pi8_weights():
        p = KQuantInt8SwitchLinear(E, o, k, False, qscale_shape=(E, o),
                                   qscale_dtype=mx.float32)
        p.weight = q
        p.qscale = sc
        setattr(glu, name, p)
    return glu


@functools.cache
def _lora_weights(slots):
    out = []
    for s in range(slots):
        a_t = mx.random.normal((E, INTER, 4), key=mx.random.key(21 + s)) * 0.05
        b_t = mx.random.normal((E, 4, D), key=mx.random.key(31 + s)) * 0.05
        mx.eval(a_t, b_t)
        out.append((a_t, b_t, s))
    return tuple(out)


def _lora(glu, slots=1):
    """``glu`` carrying expert LoRA stamps on its down stack, one a slot,
    on gmlx's expert LoRA SwitchGLU."""
    import gmlx.load.modules as modules

    los = [modules.ExpertLoRA(a_t, b_t, 2.0, s) for a_t, b_t, s in _lora_weights(slots)]
    object.__setattr__(glu.down_proj, "_kq_lora", los[0])
    object.__setattr__(glu.down_proj, "_kq_lora_extra", los[1:])
    glu.__class__ = modules._make_lora_switch_glu(type(glu))
    return glu


@functools.cache
def _nativefp_weights():
    out = []
    for i, (name, (o, k)) in enumerate((
            ("gate_proj", (INTER, D)), ("up_proj", (INTER, D)),
            ("down_proj", (D, INTER)))):
        w, sc = mx.quantize(
            mx.random.normal((E, o, k), key=mx.random.key(11 + i)) * 0.05,
            group_size=32, bits=4, mode="mxfp4")
        b = mx.random.normal((E, o), key=mx.random.key(41 + i)) * 0.1
        mx.eval(w, sc, b)
        out.append((name, o, k, w, sc, b))
    return tuple(out)


@functools.cache
def _affine_weights(mlp, bias):
    """Affine 4-bit stacks from fixed keys, drawn as SwitchLinear draws its
    weights, with its zero bias, and no draw from the global key."""
    names = ("fc1", "fc2") if mlp else ("gate_proj", "up_proj", "down_proj")
    out = []
    for i, name in enumerate(names):
        o, k = (D, INTER) if name in ("down_proj", "fc2") else (INTER, D)
        scale = (1 / k) ** 0.5
        w = mx.random.uniform(-scale, scale, (E, o, k), key=mx.random.key(61 + i))
        q, sc, bs = mx.quantize(w, group_size=64, bits=4)
        b = mx.zeros((E, o)) if bias else None
        mx.eval(q, sc, bs, *([b] if b is not None else []))
        out.append((name, q, sc, bs, b))
    return tuple(out)


def _apply_affine(glu, mlp, bias):
    cls = type(getattr(glu, "fc1" if mlp else "gate_proj"))
    qcls = getattr(__import__(cls.__module__, fromlist=["QuantizedSwitchLinear"]),
                   "QuantizedSwitchLinear")
    for name, w, sc, bs, b in _affine_weights(mlp, bias):
        o, k = (D, INTER) if name in ("down_proj", "fc2") else (INTER, D)
        q = qcls(k, o, E, bias=b is not None, group_size=64, bits=4)
        q.weight, q.scales, q.biases = w, sc, bs
        if b is not None:
            q.bias = b
        setattr(glu, name, q)
    return glu


def _half(glu, names, dtype):
    """``glu`` with the named stacks unquantized in ``dtype``, with biases,
    as a load leaves a BF16/F16 expert tensor beside quantized ones."""
    import importlib

    cls = importlib.import_module(type(glu).__module__).SwitchLinear
    for i, name in enumerate(names):
        o, k = (D, INTER) if name in ("down_proj", "fc2") else (INTER, D)
        p = cls(k, o, E)
        p.bias = mx.random.normal((E, o), key=mx.random.key(61 + i)) * 0.1
        p.set_dtype(dtype)
        setattr(glu, name, p)
    return glu


def _mixed(kind):
    """Expert stacks of two precisions: K-quant gate/up beside a BF16 down,
    F16 gate/up beside a K-quant down, on mlx-vlm's SwitchGLU, and a
    SwitchMLP with either of fc1 and fc2 BF16."""
    if kind.startswith("mlp-"):
        glu = SwitchMLP(D, INTER, E)
        kq_glu = _kq_stacks(SwitchGLU(D, INTER, E))
        glu.fc1, glu.fc2 = kq_glu.up_proj, kq_glu.down_proj
        return _half(glu, [kind[-3:]], mx.bfloat16)
    cls = SwitchGLU
    if kind == "mixed-vlm":
        from gmlx._vendor.mlx_vlm.models.switch_layers import SwitchGLU as cls
    glu = _kq_stacks(cls(D, INTER, E))
    if kind == "mixed-gate":
        return _half(glu, ["gate_proj", "up_proj"], mx.float16)
    glu = _half(glu, ["down_proj"], mx.bfloat16)
    if kind == "mixed-f32-bias":
        # A float32 bias promotes the stack's BF16 output to float32.
        glu.down_proj.bias = glu.down_proj.bias.astype(mx.float32)
    return glu


def _glu(kind):
    mx.random.seed(5)
    if kind in MIXED_KINDS:
        glu = _mixed(kind)
    elif kind == "lora-mixed":
        glu = _lora(_mixed("mixed-down"))
    elif kind in _KQ_ACT_KINDS:
        if kind == "limited":
            glu = _fused(activation=_act(kind), act="silu_limit")
        else:
            glu = _kq_stacks(SwitchGLU(D, INTER, E, activation=_act(kind)))
    elif kind in ("mlp-gelu-tanh", "mlp-gelu-fast"):
        glu = _apply_affine(
            SwitchMLP(D, INTER, E, activation=nn.GELU(approx=kind[9:])),
            mlp=True, bias=False)
    elif kind == "routed-kquant":
        from gmlx._vendor.mlx_vlm.models.switch_layers import SwitchGLU as cls

        glu = _routed(_kq_stacks(cls(D, INTER, E)))
    elif kind == "routed-half":
        from gmlx._vendor.mlx_vlm.models.switch_layers import SwitchGLU as cls

        glu = cls(D, INTER, E, bias=True)
        glu.set_dtype(mx.float16)
        glu = _routed(glu)
    elif kind.startswith("planar"):
        glu = _pi8_stacks(SwitchGLU(D, INTER, E))
        if kind == "planar":
            # The load's planar int8 SwitchGLU fusion.
            from gmlx.load.planar_int8 import install_planar_int8_moe_fusion

            holder = nn.Module()
            holder.glu = glu
            assert install_planar_int8_moe_fusion(holder) == 1
    elif kind.startswith("lora"):
        glu = _lora(_fused() if kind != "lora-kquant" else _kq_stacks(
            SwitchGLU(D, INTER, E)), 2 if kind == "lora-two" else 1)
    elif kind == "nativefp-packed":
        # gpt-oss on mxfp4 stacks under GMLX_NATIVE_FP=packed: the fused
        # native-FP SwitchGLU.
        import gmlx.load.modules as modules

        glu = SwitchGLU(D, INTER, E, bias=True, activation=_act("gpt-oss"))
        for name, o, k, w, sc, b in _nativefp_weights():
            p = modules.NativeFPSwitchLinear(E, o, k, True, "mxfp4")
            p.weight, p.scales, p.bias = w, sc, b
            setattr(glu, name, p)
        glu.__class__ = modules._make_fused_nativefp(SwitchGLU, modules._FusedMoeCaps())
        object.__setattr__(glu, "_kq_glu_alpha", 1.702)
        object.__setattr__(glu, "_kq_glu_limit", 7.0)
    elif kind in ("affine", "vlm-affine"):
        cls = SwitchGLU
        if kind == "vlm-affine":
            from gmlx._vendor.mlx_vlm.models.switch_layers import SwitchGLU as cls
        glu = _apply_affine(cls(D, INTER, E, bias=True), mlp=False, bias=True)
    elif kind == "kquant":
        glu = _kq_stacks(SwitchGLU(D, INTER, E))
    elif kind == "fused":
        glu = _fused()
    elif kind == "mlp-gelu-precise":
        # SwitchMLP's own activation, nn.GELU(approx="precise").
        glu = _apply_affine(SwitchMLP(D, INTER, E), mlp=True, bias=False)
    elif kind in ("half", "half-vlm"):
        cls = SwitchGLU
        if kind == "half-vlm":
            from gmlx._vendor.mlx_vlm.models.switch_layers import SwitchGLU as cls
        glu = cls(D, INTER, E, bias=True)
        glu.set_dtype(mx.float16)
    elif kind == "mlp-relu2":
        glu = _apply_affine(SwitchMLP(D, INTER, E, activation=nn.ReLU2()),
                            mlp=True, bias=False)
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
    if kind in ("mlp-gelu", "mixed-f32-bias"):
        x = x.astype(mx.bfloat16)
    if kind in ACT_KINDS or kind.startswith("mlp-gelu-"):
        # bfloat16 as the models run, and wide enough that the clamps of
        # the activations bind.
        x = (x * 16).astype(mx.bfloat16)
        scores = scores.astype(mx.bfloat16)
    fused = kind in ("fused", "limited") or (
        kind.startswith("lora") and kind not in ("lora-kquant", "lora-mixed"))
    return x, inds, (scores,) if fused else ()


# The activations of the streamed MoE families: deepseek-v4, glm5-next and
# hy-v4 (LimitedSwiGLU), minimax-m3, gemma4, kimi-k3 and gpt-oss.
ACT_KINDS = ["limited", "limited-0", "swiglu-oai", "geglu", "situ", "situ-0",
             "gpt-oss", "limited-vlm", "geglu-vlm", "gpt-oss-vlm", "nativefp-packed"]
_KQ_ACT_KINDS = ACT_KINDS[:-1]
# gmlx's expert LoRA SwitchGLU: on the fused stacks with the scale 1 of no
# published rows, a published scale, two adapters, every slot off, and on
# plain K-quant stacks.
LORA_KINDS = ["lora", "lora-rows", "lora-two", "lora-off", "lora-kquant"]
# The wrappers the load puts on a SwitchGLU: block routing on mlx-vlm's
# off its quantized stacks, and the planar int8 fusion (and its stacks).
LOAD_KINDS = ["routed-kquant", "routed-half", "planar", "planar-leaf"]
# A BF16/F16 expert tensor beside quantized ones of the same MoE layer; on
# mlx-vlm's SwitchGLU, its short sequences take its per-position decode.
# lora-mixed: the expert LoRA SwitchGLU on the first.
MIXED_KINDS = ["mixed-down", "mixed-gate", "mixed-vlm", "mlp-half-fc1",
               "mlp-half-fc2", "mixed-f32-bias"]
KINDS = ["affine", "kquant", "fused", "vlm-affine", "half", "half-vlm", "mlp-relu2",
         "mlp-gelu", "mlp-gelu-precise", "mlp-gelu-tanh", "mlp-gelu-fast",
         *ACT_KINDS, *LORA_KINDS, *LOAD_KINDS, *MIXED_KINDS, "lora-mixed"]


@contextlib.contextmanager
def _upcast(glu):
    """``glu`` with each BF16/F16 stack the stock one at float32, its
    output back in the dtype the stack gives: the math of the CPU scope,
    whose gather_mm is float32-only, on those stacks."""
    from gmlx._vendor.mlx_lm.models.switch_layers import SwitchLinear
    from gmlx._vendor.mlx_vlm.models import switch_layers as vlm_sl

    saved = {}
    for name in ("gate_proj", "up_proj", "down_proj", "fc1", "fc2"):
        p = glu.get(name)
        if (type(p) not in (SwitchLinear, vlm_sl.SwitchLinear)
                or p.weight.dtype not in (mx.bfloat16, mx.float16)):
            continue
        dt, bdt = p.weight.dtype, p.bias.dtype

        class _Up(type(p)):
            def __call__(self, x, indices, sorted_indices=False, dt=dt, bdt=bdt):
                out = x.dtype if x.dtype == dt else mx.float32
                out = out if bdt == out else mx.float32
                return super().__call__(x.astype(mx.float32), indices,
                                        sorted_indices=sorted_indices).astype(out)

        q = _Up(1, 1, 1)
        q.weight = p.weight.astype(mx.float32)
        q.bias = p.bias.astype(mx.float32)
        for stamp in ("_kq_lora", "_kq_lora_extra"):
            if stamp in p.__dict__:
                object.__setattr__(q, stamp, p.__dict__[stamp])
        saved[name] = p
        setattr(glu, name, q)
    try:
        yield glu
    finally:
        for name, p in saved.items():
            setattr(glu, name, p)


@contextlib.contextmanager
def _published(kind):
    """The adapter rows a LoRA kind's forward runs under."""
    from gmlx import lora_rows

    scales = {"lora-rows": (0.5,), "lora-two": (0.5, 2.0), "lora-off": (0.0,)}
    if kind not in scales:
        yield
        return
    lora_rows.configure("rows", len(scales[kind]))
    try:
        lora_rows.publish_tuple(scales[kind], 1)
        yield
    finally:
        lora_rows.configure("static")


# Rows of two experts each: under the sort, a batched decode of 8 pairs,
# the sort's width (64 pairs) and past it, and past the 512 rows from which
# a K-quant stack's sorted call loops over its expert segments. Each
# KQuantSwitchLinear container form is covered at 300 rows; the other
# activation-only K-quant kinds share the same stack path.
_BASE_ROWS = (1, 3, 4, 32, 64)
_SEGMENT_KINDS = frozenset({
    "kquant", "fused", "limited", "routed-kquant",
    *LORA_KINDS, *MIXED_KINDS, "lora-mixed",
})
_FORWARD_CASES = [
    pytest.param(kind, rows, id=f"{rows}-{kind}")
    for kind in KINDS
    for rows in (*_BASE_ROWS, *((300,) if kind in _SEGMENT_KINDS else ()))
]


@pytest.mark.parametrize("kind, rows", _FORWARD_CASES)
def test_the_cpu_expert_forward_gives_the_bits_of_the_cpu_scope(monkeypatch, kind,
                                                                rows):
    glu = _glu(kind)
    x, inds, scores = _inputs(rows, kind)
    want = []
    if kind in ("half", "half-vlm", "routed-half", "mlp-gelu"):
        # The half stacks took their own forward in the scope already, but
        # mlx-vlm's, which failed there: MLX's CPU gather_mm is float32-only.
        _streamed(monkeypatch, glu)
        with mx.stream(mx.cpu):
            body = es._switch_mlp_cpu if kind == "mlp-gelu" else es._switch_glu_cpu
            want = body(glu, x, inds, glu.activation)
            mx.eval(want)
    else:
        with _published(kind), _upcast(glu), mx.stream(mx.cpu):
            want = glu(x, inds, *scores)
            mx.eval(want)
        _streamed(monkeypatch, glu)
    built, scoped = [], []
    real = es._stock_cpu_forward

    def spy(*a, **k):
        y = real(*a, **k)
        built.append(y is not None)
        return y

    monkeypatch.setattr(es, "_stock_cpu_forward", spy)
    real_scope = es._in_cpu_scope
    monkeypatch.setattr(es, "_in_cpu_scope",
                        lambda fn, *a, **k: scoped.append(fn) or real_scope(fn, *a, **k))
    with _published(kind):
        got = glu(x, inds, *scores)
        mx.eval(got)
    # The LoRA forward with every slot off is its base's forward.
    assert built == [True] * (2 if kind == "lora-off" else 1)
    assert not scoped
    assert got.dtype == want.dtype and mx.array_equal(got, want)


@pytest.mark.parametrize("base", ["lm", "vlm", "vlm-routed"])
@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize("rows", [1, 4, 32, 300])
def test_a_streamed_expert_lora_on_half_stacks_runs_at_float32(monkeypatch, rows, on,
                                                               base):
    """MLX's CPU gather_mm is float32-only: on BF16 stacks the forward
    upcasts the routed slices, as the stock SwitchGLU at float32 does."""
    from mlx.utils import tree_map

    cls = SwitchGLU
    if base != "lm":
        from gmlx._vendor.mlx_vlm.models.switch_layers import SwitchGLU as cls
    mx.random.seed(5)
    ref = cls(D, INTER, E, bias=True)
    glu = cls(D, INTER, E, bias=True)
    glu.update(tree_map(lambda a: a.astype(mx.bfloat16), ref.parameters()))
    ref.update(tree_map(lambda a: a.astype(mx.float32), glu.parameters()))
    mx.eval(ref.parameters(), glu.parameters())
    ref.eval()
    if base == "vlm-routed":
        glu = _routed(glu)
    glu = _lora(glu.eval())
    for name in ("_kq_lora", "_kq_lora_extra"):
        object.__setattr__(ref.down_proj, name, glu.down_proj.__dict__[name])
    ref.__class__ = type(glu)
    x, inds, _ = _inputs(rows, "mlp-gelu")
    kind = "lora" if on else "lora-off"
    with _published(kind), mx.stream(mx.cpu):
        want = ref(x.astype(mx.float32), inds).astype(x.dtype)
        mx.eval(want)
    _streamed(monkeypatch, glu)
    with _published(kind):
        got = glu(x, inds)
        mx.eval(got)
    assert got.dtype == want.dtype and mx.array_equal(got, want)


@pytest.mark.parametrize("rows", [1, 32])
def test_the_lora_forward_on_half_stacks_mixes_the_scores_as_its_module_does(rows):
    """The scores a fused base takes reach the CPU form of the expert LoRA
    SwitchGLU: on BF16 stacks it mixes them into the upcast forward's
    result, as the module mixes them into its stock branch's."""
    from mlx.utils import tree_map

    import gmlx.load.modules as modules

    mx.random.seed(5)
    ref = SwitchGLU(D, INTER, E, bias=True)
    glu = SwitchGLU(D, INTER, E, bias=True)
    glu.update(tree_map(lambda a: a.astype(mx.bfloat16), ref.parameters()))
    ref.update(tree_map(lambda a: a.astype(mx.float32), glu.parameters()))
    mx.eval(ref.parameters(), glu.parameters())
    glu = _lora(glu.eval())
    for name in ("_kq_lora", "_kq_lora_extra"):
        object.__setattr__(ref.down_proj, name, glu.down_proj.__dict__[name])
    ref.__class__ = type(glu)
    ref.eval()
    x, inds, _ = _inputs(rows, "mlp-gelu")
    scores = mx.random.uniform(shape=inds.shape, key=mx.random.key(3)).astype(
        mx.bfloat16)
    with mx.stream(mx.cpu):
        y = ref(x.astype(mx.float32), inds).astype(x.dtype)
        want = (y * scores[..., None].astype(y.dtype)).sum(-2)
        got = es._lora_glu_cpu(glu, x, inds, type(glu), (scores,),
                               modules.switch_mlp_types())
        mx.eval(want, got)
    assert got.dtype == want.dtype and mx.array_equal(got, want)


@pytest.mark.parametrize("swap", ["setattr", "update_modules"])
def test_a_stack_set_on_a_streamed_glu_takes_the_form_of_its_stacks(monkeypatch, swap):
    """The read of which stacks are BF16/F16 is the container's, taken at
    its first forward. A stack set on it later (an adapter's, a
    re-publish's) drops the read, so the next forward takes the form of
    the stacks it then has."""
    glu = _streamed(monkeypatch, _glu("kquant"))
    x, inds, _ = _inputs(4, "kquant")
    mx.eval(glu(x, inds))
    assert glu.__dict__["_kq_half"] == 0
    leaf = _mixed("mixed-down").down_proj
    if swap == "setattr":
        glu.down_proj = leaf
    else:
        glu.update_modules({"down_proj": leaf})
    assert "_kq_half" not in glu.__dict__
    halves, scoped = [], []
    real_half, real_scope = es._half_proj_cpu, es._in_cpu_scope
    monkeypatch.setattr(es, "_half_proj_cpu",
                        lambda p, *a: halves.append(p) or real_half(p, *a))
    monkeypatch.setattr(es, "_in_cpu_scope",
                        lambda fn, *a, **k: scoped.append(fn) or real_scope(fn, *a, **k))
    mx.eval(glu(x, inds))
    assert glu.__dict__["_kq_half"] == 1
    assert halves == [leaf] and not scoped


def _capture_glu(kind):
    """A SwitchGLU for an expert site capture: BF16 or F16 stacks, with an
    expert LoRA or without, K-quant stacks beside a BF16 down stack, or
    K-quant stacks, each with an expert LoRA."""
    if kind.endswith("half-bf16"):
        glu = _glu("half")
        glu.set_dtype(mx.bfloat16)
    else:
        glu = _glu({"lora-half": "half", "lora-kq": "kquant"}.get(kind, kind))
    if kind.startswith("lora") and kind != "lora-mixed":
        glu = _lora(glu)
    mx.eval(glu.parameters())
    return glu


@contextlib.contextmanager
def _capture_adapter(strength=2.0):
    """The adapter scope ``gmlx capture --adapter`` runs its forwards in."""
    from gmlx import lora_rows

    reg = lora_rows.UidRegistry()
    reg.register(0, (strength,))
    lora_rows.configure("rows", 1)
    try:
        with lora_rows.bind(reg), lora_rows.published([0]):
            yield
    finally:
        lora_rows.configure("static")


@pytest.mark.parametrize("kind", ["lora-mixed", "lora-half-bf16", "lora-half"])
@pytest.mark.parametrize("rows", [3, 32])
def test_a_capture_of_a_streamed_expert_lora_runs_on_the_cpu_stream(monkeypatch, kind,
                                                                    rows):
    """An expert site capture with an expert LoRA on a streamed model, on
    BF16/F16 stacks at BF16 activations: the forward runs on the CPU
    stream with no scope, gives the bits and dtype of the forward with no
    capture, and the rows it records out of the down stack hold the
    adapter's delta, as the adapter's forward gives that site."""
    from gmlx.tune.capture import ExpertSite, site_capture

    glu = _capture_glu(kind)
    x, inds, _ = _inputs(rows, "kquant")
    x = x.astype(mx.bfloat16)
    # The h the down stack takes, from the module's own stacks: at float32
    # on the half stacks, as the CPU forward computes it there.
    half = kind != "lora-mixed"
    with _upcast(glu), mx.stream(mx.cpu):
        xe = mx.expand_dims(x.astype(mx.float32) if half else x, (-2, -3))
        h_ref = glu.activation(glu.up_proj(xe, inds), glu.gate_proj(xe, inds))
        mx.eval(h_ref)
    _streamed(monkeypatch, glu)
    offload_base = type(glu)._kq_offload_base
    orig_base_call, orig_lora = offload_base.__call__, es._lora_glu_cpu
    scoped = []
    real_scope = es._in_cpu_scope
    monkeypatch.setattr(es, "_in_cpu_scope",
                        lambda fn, *a, **k: scoped.append(fn) or real_scope(fn, *a, **k))
    site = "blk.0.ffn_down_exps"
    with _capture_adapter():
        want = glu(x, inds)
        mx.eval(want)
        with site_capture({site: ExpertSite(glu, glu.down_proj, E)}, rows) as srec:
            srec.begin(rows)
            got = glu(x, inds)
            mx.eval(got)
            hx, hy, eids = (np.array(a) for a in srec.expert_rows[site])
    assert not scoped
    assert got.dtype == want.dtype == mx.bfloat16 and mx.array_equal(got, want)
    assert offload_base.__call__ is orig_base_call and es._lora_glu_cpu is orig_lora
    np.testing.assert_array_equal(eids, np.array(inds).reshape(-1))
    # The mixed form's down stack gives BF16 rows; the half form's, float32.
    np.testing.assert_allclose(
        hx, np.array(h_ref.astype(mx.float32)).reshape(hx.shape), rtol=1e-6, atol=1e-6)
    tol = 1e-5 if half else 5e-3
    down, lo = glu.down_proj, glu.down_proj._kq_lora
    w = np.array(down.weight.astype(mx.float32), dtype=np.float64)
    b = np.array(down.bias.astype(mx.float32), dtype=np.float64)
    a_t = np.array(lo.a_t, dtype=np.float64)
    b_t = np.array(lo.b_t, dtype=np.float64)
    for j, e in enumerate(eids):
        h = hx[j].astype(np.float64)
        base = h @ w[e].T + b[e]
        delta = lo.scale * 2.0 * ((h @ a_t[e]) @ b_t[e])
        assert np.linalg.norm(delta) > 0.1 * np.linalg.norm(base)
        rel = np.linalg.norm(hy[j] - base - delta) / np.linalg.norm(base + delta)
        assert rel < tol, f"row {j}: rel err {rel:.2e}"


def _op_devices(monkeypatch):
    """The device of each take and gather_mm built from here on, by name."""
    devices = []
    for name in ("take", "gather_mm"):
        def spy(*a, _real=getattr(mx, name), _name=name, **k):
            s = k.get("stream")
            dev = mx.default_device() if s is None else getattr(s, "device", s)
            devices.append((_name, dev))
            return _real(*a, **k)
        monkeypatch.setattr(mx, name, spy)
    return devices


@pytest.mark.parametrize("kind", ["half-bf16", "lora-half-bf16", "lora-mixed", "lora-kq"])
def test_an_expert_site_capture_of_a_streamed_model_reads_its_stacks_on_the_cpu(
        monkeypatch, kind):
    """The capture's summary of a streamed model's CPU expert forward, its
    LoRA delta included, takes and gathers on the CPU stream, as the
    forward does: with no stream named, a take would read the whole
    file-backed stack on the GPU."""
    from gmlx.tune.capture import ExpertSite, site_capture

    glu = _capture_glu(kind)
    x, inds, _ = _inputs(3, "kquant")
    x = x.astype(mx.bfloat16)
    _streamed(monkeypatch, glu)
    devices = _op_devices(monkeypatch)
    with _capture_adapter(), \
            site_capture({"blk.0.ffn_down_exps": ExpertSite(glu, glu.down_proj, E)},
                         3) as srec:
        srec.begin(3)
        mx.eval(glu(x, inds))
        assert srec.expert_rows["blk.0.ffn_down_exps"][1].shape == (3 * TOPK, D)
    assert {n for n, _ in devices} >= {"take", "gather_mm"}
    assert [(n, d) for n, d in devices if d != mx.cpu] == []


@pytest.mark.parametrize("kind", ["half-vlm", "routed-half"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [3, 32])
def test_a_capture_of_a_streamed_vlm_glu_on_half_stacks_runs_on_the_cpu_stream(
        monkeypatch, kind, dtype, rows):
    """An expert site capture of a streamed mlx-vlm SwitchGLU, plain or
    block-routed as the load leaves it, on BF16/F16 stacks: under the
    capture's wrap the forward takes its CPU form, where the CPU scope
    ran into MLX's float32-only CPU gather_mm. It gives the bits of the
    forward with no capture and, within half precision, those of the
    module on the GPU; the rows it records once are the module's, and
    its takes and gathers run on the CPU."""
    from gmlx._vendor.mlx_vlm.models.switch_layers import SwitchGLU as VlmGLU
    from gmlx.tune.capture import ExpertSite, site_capture

    mx.random.seed(5)
    glu = VlmGLU(D, INTER, E, bias=True)
    glu.set_dtype(dtype)
    if kind == "routed-half":
        glu = _routed(glu)
    mx.eval(glu.parameters())
    glu.eval()
    x, inds, _ = _inputs(rows, "kquant")
    x = x.astype(dtype)
    with _upcast(glu), mx.stream(mx.cpu):
        xe = mx.expand_dims(x.astype(mx.float32), (-2, -3))
        h_ref = glu.activation(glu.up_proj(xe, inds), glu.gate_proj(xe, inds))
        mx.eval(h_ref)
    on_gpu = None
    if _real_apple_gpu() and not os.environ.get("KQUANT_FORCE_CPU"):
        with mx.stream(mx.gpu):
            on_gpu = glu(x, inds)
            mx.eval(on_gpu)
    _streamed(monkeypatch, glu)
    want = glu(x, inds)
    mx.eval(want)
    scoped = []
    real_scope = es._in_cpu_scope
    monkeypatch.setattr(es, "_in_cpu_scope",
                        lambda fn, *a, **k: scoped.append(fn) or real_scope(fn, *a, **k))
    devices = _op_devices(monkeypatch)
    site = "blk.0.ffn_down_exps"
    with site_capture({site: ExpertSite(glu, glu.down_proj, E)}, rows) as srec:
        srec.begin(rows)
        got = glu(x, inds)
        mx.eval(got)
        hx, hy, eids = (np.array(a) for a in srec.expert_rows[site])
    assert not scoped
    assert [(n, d) for n, d in devices if d != mx.cpu] == []
    assert got.dtype == want.dtype == dtype and mx.array_equal(got, want)
    if on_gpu is not None:
        np.testing.assert_allclose(np.array(got.astype(mx.float32)),
                                   np.array(on_gpu.astype(mx.float32)),
                                   rtol=3e-2, atol=3e-2)
    assert hx.shape == (rows * TOPK, INTER) and hy.shape == (rows * TOPK, D)
    np.testing.assert_array_equal(eids, np.array(inds).reshape(-1))
    np.testing.assert_allclose(
        hx, np.array(h_ref).reshape(hx.shape), rtol=1e-6, atol=1e-6)
    w = np.array(glu.down_proj.weight.astype(mx.float32), dtype=np.float64)
    b = np.array(glu.down_proj.bias.astype(mx.float32), dtype=np.float64)
    for j, e in enumerate(eids):
        ref = hx[j].astype(np.float64) @ w[e].T + b[e]
        rel = np.linalg.norm(hy[j] - ref) / np.linalg.norm(ref)
        assert rel < 1e-5, f"row {j}: rel err {rel:.2e}"


@pytest.mark.parametrize("case, rows", [
    ("vlm-decode", 2), ("vlm-decode", 8), ("plain-site", 3), ("plain-site", 32)])
def test_a_capture_of_a_streamed_expert_lora_at_strength_0_records_its_rows_once(
        monkeypatch, case, rows):
    """An expert LoRA at strength 0 whose base has no CPU form for the
    call: mlx-vlm's per-position decode on quantized stacks, or a base
    whose class a plain site of the same capture wraps. The forward runs
    under the CPU scope as with no capture, and the capture records the
    site's rows once, the module's own."""
    from gmlx.tune.capture import ExpertSite, site_capture

    base = "vlm-affine" if case == "vlm-decode" else "kquant"
    glu = _glu(base)
    x, inds, _ = _inputs(rows, "kquant")
    with mx.stream(mx.cpu):
        xe = mx.expand_dims(x, (-2, -3))
        h_ref = glu.activation(glu.up_proj(xe, inds), glu.gate_proj(xe, inds))
        y_ref = glu.down_proj(h_ref, inds)
        mx.eval(h_ref, y_ref)
    glu = _streamed(monkeypatch, _lora(glu))
    site = "blk.0.ffn_down_exps"
    sites = {site: ExpertSite(glu, glu.down_proj, E)}
    if case == "plain-site":
        plain = _streamed(monkeypatch, _glu(base))
        sites["blk.1.ffn_down_exps"] = ExpertSite(plain, plain.down_proj, E)
    with _capture_adapter(0.0):
        want = glu(x, inds)
        mx.eval(want)
        with site_capture(sites, rows) as srec:
            srec.begin(rows)
            got = glu(x, inds)
            mx.eval(got)
            hx, hy, eids = (np.array(a) for a in srec.expert_rows[site])
    assert got.dtype == want.dtype and mx.array_equal(got, want)
    assert hx.shape == (rows * TOPK, INTER) and hy.shape == (rows * TOPK, D)
    np.testing.assert_array_equal(eids, np.array(inds).reshape(-1))
    np.testing.assert_array_equal(hx, np.array(h_ref.astype(mx.float32)).reshape(hx.shape))
    np.testing.assert_array_equal(hy, np.array(y_ref.astype(mx.float32)).reshape(hy.shape))


def test_a_capture_of_a_streamed_expert_lora_at_strength_0_on_half_stacks_beside_a_plain_site(
        monkeypatch):
    """An expert LoRA at strength 0 on mlx-lm's SwitchGLU on BF16 stacks,
    beside a plain site of the same class, whose wrap the capture puts on
    SwitchGLU's forward: the LoRA forward's base still takes its CPU
    form, and the rows recorded are the module's."""
    from gmlx.tune.capture import ExpertSite, site_capture

    glu = _capture_glu("lora-half-bf16")
    x, inds, _ = _inputs(3, "kquant")
    x = x.astype(mx.bfloat16)
    with _upcast(glu), mx.stream(mx.cpu):
        xe = mx.expand_dims(x.astype(mx.float32), (-2, -3))
        h_ref = glu.activation(glu.up_proj(xe, inds), glu.gate_proj(xe, inds))
        mx.eval(h_ref)
    _streamed(monkeypatch, glu)
    plain = _streamed(monkeypatch, _capture_glu("half-bf16"))
    scoped = []
    real_scope = es._in_cpu_scope
    monkeypatch.setattr(es, "_in_cpu_scope",
                        lambda fn, *a, **k: scoped.append(fn) or real_scope(fn, *a, **k))
    site = "blk.0.ffn_down_exps"
    sites = {site: ExpertSite(glu, glu.down_proj, E),
             "blk.1.ffn_down_exps": ExpertSite(plain, plain.down_proj, E)}
    with _capture_adapter(0.0):
        want = glu(x, inds)
        mx.eval(want)
        with site_capture(sites, 3) as srec:
            srec.begin(3)
            got = glu(x, inds)
            mx.eval(got)
            hx, hy, eids = (np.array(a) for a in srec.expert_rows[site])
    assert not scoped
    assert got.dtype == want.dtype == mx.bfloat16 and mx.array_equal(got, want)
    np.testing.assert_array_equal(eids, np.array(inds).reshape(-1))
    np.testing.assert_allclose(
        hx, np.array(h_ref).reshape(hx.shape), rtol=1e-6, atol=1e-6)
    w = np.array(glu.down_proj.weight.astype(mx.float32), dtype=np.float64)
    b = np.array(glu.down_proj.bias.astype(mx.float32), dtype=np.float64)
    for j, e in enumerate(eids):
        ref = hx[j].astype(np.float64) @ w[e].T + b[e]
        rel = np.linalg.norm(hy[j] - ref) / np.linalg.norm(ref)
        assert rel < 1e-5, f"row {j}: rel err {rel:.2e}"


def test_a_streamed_vlm_glu_in_training_takes_its_body_and_not_its_decode(monkeypatch):
    """mlx-vlm's SwitchGLU runs a short sequence position by position only
    out of training. A streamed one on stacks of two precisions in training
    takes its body, as the module does, and gives the module's bits."""
    glu = _glu("mixed-vlm")
    b, t, k = 8, 8, 2
    rng = np.random.default_rng(88)
    x = mx.array(rng.standard_normal((b, t, D)).astype(np.float32)).astype(mx.bfloat16)
    ids = np.stack([rng.permutation(E)[:k] for _ in range(b * t)]).reshape(b, t, k)
    inds = mx.array(ids.astype(np.uint32))
    glu.train()
    with _upcast(glu), mx.stream(mx.cpu):
        want = glu(x, inds)
        mx.eval(want)
    _streamed(monkeypatch, glu)
    glu.train()
    per_position = []
    real = es._mixed_body_cpu
    monkeypatch.setattr(es, "_mixed_body_cpu",
                        lambda *a: per_position.append(a[-1]) or real(*a))
    got = glu(x, inds)
    mx.eval(got)
    assert per_position == [False]
    assert got.dtype == want.dtype and mx.array_equal(got, want)


def test_the_stock_forwards_read_under_a_capture_wrap_are_the_stock_ones(monkeypatch):
    """A capture wraps SwitchGLU's forward on the class. The CPU forwards
    that first read the stock forwards under that wrap still name the
    stock ones once it is gone, so a streamed model's next forward runs
    on the CPU stream and not under the CPU scope."""
    from gmlx.upstream.patching import link

    stock = SwitchGLU.__call__

    def captured(self, *a, **k):
        return stock(self, *a, **k)

    es._cpu_kinds.cache_clear()
    try:
        with monkeypatch.context() as m:
            m.setattr(SwitchGLU, "__call__", link(captured, stock, "_capture_flag"))
            kinds = es._cpu_kinds()
        assert kinds[5] is SwitchGLU.__call__ is stock
    finally:
        es._cpu_kinds.cache_clear()


def test_each_activation_form_names_a_class_of_its_module():
    import importlib

    for (mod, name), form in es._GLU_FORMS.items():
        cls = getattr(importlib.import_module(mod), name)
        assert isinstance(cls, type) and issubclass(cls, nn.Module), (mod, name)


@gpu_only
@pytest.mark.parametrize("kind, rows", [
    ("kquant", 1), ("half", 1), ("kquant", 32), ("affine", 32), ("fused", 32),
    ("mlp-gelu-precise", 1), ("routed-kquant", 1), ("routed-kquant", 32),
    ("routed-half", 1), ("planar", 1), ("planar", 32), ("planar-leaf", 1),
    ("mixed-down", 1), ("mixed-gate", 32), ("mixed-vlm", 3), ("mlp-half-fc1", 32),
    ("mlp-half-fc2", 1), ("lora-mixed", 32)])
def test_a_gpu_thread_beside_a_streamed_cpu_expert_forward_keeps_the_gpu(monkeypatch,
                                                                          kind, rows):
    """At 32 rows of two experts, the 64 pairs of a batched decode of 8
    rows at top 8, the forward sorts the rows by expert."""
    import mlx_kquant as kq

    glu = _streamed(monkeypatch, _glu(kind))
    x, inds, scores = _inputs(rows, kind)
    mx.eval(x, inds, scores)
    # Each form of the forward sorts with argsort, and expands x first
    # where it does not sort. A planar int8 stack dequantizes its rows.
    # A BF16/F16 stack beside quantized ones gathers its upcast slices.
    target, name = ((kq, "planar_int8_dequantize") if kind.startswith("planar")
                    else (mx, "gather_mm") if "mixed" in kind or "half-fc" in kind
                    else (mx, "argsort" if rows > 1 else "expand_dims"))
    seen = _device_beside(monkeypatch, target, name,
                          lambda: mx.eval(glu(x, inds, *scores)))
    assert all(d == mx.gpu for d in seen), seen


def _act_sites(kind):
    """Where each forward runs ``kind``'s activation or adapter delta: the
    module's own function, which runs under a CPU scope where it runs, and
    the CPU-stream form, where this tree has one."""
    if kind.startswith("lora"):
        return [("gmlx.load.modules", "expert_delta")]
    if kind == "nativefp-packed":
        kind = "gpt-oss"
    return {
        "limited": [("gmlx.models.deepseek_v4.model", "_limited_swiglu"),
                    ("gmlx.stream.expert_streaming", "_limited_swiglu_on_cpu")],
        "swiglu-oai": [("gmlx.models.minimax_m3", "swiglu_oai"),
                       ("gmlx.stream.expert_streaming", "_swiglu_oai_on_cpu")],
        "geglu": [("gmlx.models.gemma4.language", "geglu"),
                  ("gmlx.stream.expert_streaming", "_geglu_on_cpu")],
        "situ": [("gmlx.models.kimi_k3", "_situ"),
                 ("gmlx.stream.expert_streaming", "_situ_on_cpu")],
        "gpt-oss": [("gmlx._vendor.mlx_lm.models.gpt_oss", "swiglu"),
                    ("gmlx.stream.expert_streaming", "_oai_swiglu_on_cpu")],
        "mlp-gelu-tanh": [("mlx.nn.layers.activations", "gelu_approx"),
                          ("gmlx.stream.expert_streaming", "_gelu_approx_on_cpu")],
        "mlp-gelu-fast": [("mlx.nn.layers.activations", "gelu_fast_approx"),
                          ("gmlx.stream.expert_streaming", "_gelu_fast_on_cpu")],
    }[kind]


@gpu_only
@pytest.mark.parametrize("kind", ["limited", "swiglu-oai", "geglu", "situ", "gpt-oss",
                                  "nativefp-packed", "mlp-gelu-tanh", "mlp-gelu-fast",
                                  "lora", "lora-rows", "lora-kquant"])
@pytest.mark.parametrize("rows", [1, 32])
def test_a_gpu_thread_beside_a_streamed_activation_or_adapter_keeps_the_gpu(
        monkeypatch, kind, rows):
    import importlib

    glu = _streamed(monkeypatch, _glu(kind))
    x, inds, scores = _inputs(rows, kind)
    mx.eval(x, inds, scores)
    sites = [(importlib.import_module(m), n) for m, n in _act_sites(kind)]
    sites = [(m, n) for m, n in sites if hasattr(m, n)]

    def run():
        with _published(kind):
            mx.eval(glu(x, inds, *scores))

    seen = _device_beside(monkeypatch, sites, None, run)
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
