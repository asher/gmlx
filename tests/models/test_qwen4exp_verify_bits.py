"""Verify bits pinned to the uncast conv state. The fused GDN verify casts
its conv state only for a wide call's 16-bit rows (_verify_conv_state).
Every other verify, and the plain steps after it, runs the bits it runs
with no cast at all: on both layouts a file stores (bf16 projections, as
UD-Q8_K_XL; q8_0 GDN and attention projections, whose rows are bf16 off
float32 inputs, as Q4_K_S), on a third whose GDN b and a are q8_0 too and
whose hc mixers take the one op (lowrank 32), which narrows a GDN's
inputs to bf16 off float32 streams, and on both 16-bit defaults. The served
sequence: prompts short and long, then verifies of 3 and 4 tokens, each
rolled back to its accept, some followed by a plain step."""

from __future__ import annotations

import functools

import mlx.core as mx
import mlx.nn as nn
import pytest

from helpers import _real_apple_gpu
from test_qwen4exp_mtp import _args, _served_batch

import gmlx.models.qwen4_exp.model as q4
import gmlx.upstream.gdn_patches as gp
from gmlx.models.qwen4_exp.mtp import Qwen4ExpSpecLM

pytestmark = pytest.mark.skipif(
    not _real_apple_gpu(), reason="the hc prefill kernels are Metal only")

# (block, kept, a plain step after)
NARROW = [(3, 2, False), (3, 1, True), (3, 3, False), (3, 2, True),
          (3, 1, False), (3, 3, True), (3, 2, False)]
NARROW_B2 = [(3, 2, False), (4, 1, True), (3, 3, False), (4, 2, True),
             (3, 1, False)]
WIDE = [(3, 2, True), (3, 1, False), (3, 3, True), (3, 2, False)]
CASES = {
    "c1-short": ((5,), NARROW),
    "c1-eight": ((8,), NARROW),
    "c1-long": ((20,), NARROW),
    "b2-short": ((5, 6), NARROW_B2),
    "b2-long": ((20, 17), NARROW_B2),
    "b4-wide": ((40, 33, 28, 36), WIDE),
    "b4-wide-short": ((9, 5, 7, 6), WIDE),
}


def _kq(lin):
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantLinear

    w = lin.weight.astype(mx.float32)
    out = KQuantLinear(w.shape[1], w.shape[0], bias=False, codec="q8_0")
    out.weight = kq.quantize(w, "q8_0")[0]
    return out


@functools.lru_cache(maxsize=None)
def _lm(layout: str, default: str):
    args = _args()
    if layout == "q4n":
        args.hc_lowrank = 32
    m = Qwen4ExpSpecLM(args)
    mx.random.seed(0)
    m.load_weights([(k, (mx.random.normal(v.shape) * 0.1).astype(v.dtype))
                    for k, v in nn.utils.tree_flatten(m.parameters())],
                   strict=False)
    m.set_dtype(getattr(mx, default))
    for layer in m.model.layers:
        for hc in (layer.hc_attn, layer.hc_ffn):
            hc.inject.weight = hc.inject.weight.astype(mx.float32)
    if layout in ("q4", "q4n"):
        for layer in m.model.layers:
            if layer.is_linear:
                g = layer.linear_attn
                g.in_proj_qkv = _kq(g.in_proj_qkv)
                g.in_proj_z = _kq(g.in_proj_z)
                g.out_proj = _kq(g.out_proj)
                if layout == "q4n":
                    g.in_proj_b = _kq(g.in_proj_b)
                    g.in_proj_a = _kq(g.in_proj_a)
                else:
                    g.in_proj_b.weight = g.in_proj_b.weight.astype(mx.float32)
                    g.in_proj_a.weight = g.in_proj_a.weight.astype(mx.float32)
            else:
                a = layer.self_attn
                for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    if n in a:
                        setattr(a, n, _kq(getattr(a, n)))
    m.eval()
    mx.eval(m.parameters())
    q4.prepare_runtime(m)
    if layout == "q4n":
        assert all(layer.hc_attn._readers_cast() for layer in m.model.layers)
    return m


def _serve(lm, lengths, rounds):
    """The hidden of every verify and the logits of every plain step, in
    order; the dtypes of each verify's hidden and of the GDN conv states it
    leaves."""
    V = lm.args.vocab_size
    mx.random.seed(5)
    prompts = [mx.random.randint(3, V, (1, n)) for n in lengths]
    if len(prompts) == 1:
        cache = lm.make_cache()
        mx.eval(lm(prompts[0], cache=cache).logits)
    else:
        cache = _served_batch(lm, prompts)
    B = len(lengths)
    out, dtypes = [], []
    for S, keep, step in rounds:
        hid, _, sink = lm.speculative_verify_hidden(
            mx.random.randint(3, V, (B, S)), cache)
        mx.eval(hid)
        out.append(hid)
        dtypes.append((hid.dtype, {c[0].dtype for layer, c in
                                   zip(lm.model.layers, cache) if layer.is_linear}))
        if keep < S:
            lm.rollback_speculative_cache(cache, sink, keep - 1, S)
        if step:
            lg = lm(mx.random.randint(3, V, (B, 1)), cache=cache).logits
            mx.eval(lg)
            out.append(lg)
    return out, dtypes


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("default", ["bfloat16", "float16"])
@pytest.mark.parametrize("layout", ["q8", "q4", "q4n"])
def test_verify_bits_match_the_uncast_state(monkeypatch, layout, default, case):
    lm = _lm(layout, default)
    lengths, rounds = CASES[case]
    got, dtypes = _serve(lm, lengths, rounds)
    if case.startswith("b4-wide"):
        # 12-row verifies on 16-bit rows: the GDN conv runs in their dtype,
        # and after long prompts every stream does. Short prompts' float32
        # QSA keys widen the streams after their attention.
        dt = getattr(mx, default)
        assert {d for _, conv in dtypes for d in conv} == {dt}
        if case == "b4-wide":
            assert {h for h, _ in dtypes} == {dt}
        return
    monkeypatch.setattr(gp, "_verify_conv_state",
                        lambda state, inputs, qkv, stream_dtype=None: state)
    ref, _ = _serve(lm, lengths, rounds)
    assert len(got) == len(ref)
    for a, b in zip(got, ref):
        assert a.dtype == b.dtype
        assert mx.array_equal(a, b).item()
