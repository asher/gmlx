"""The gated-delta decode step over several threadgroups a value head has
the bits of the form that runs one threadgroup a head.

The one-threadgroup form is built here from the template the spread form
is cut from (``_gdn_decode_src``) and launched as the decode body launched
it. Both forms run on the same inputs, the spread one several times on
one set of counters, so a counter that drifted off 0 mod P would show.
"""

from __future__ import annotations

import os

import mlx.core as mx
import pytest

import gmlx.upstream.gdn_patches as gp

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="Metal kernels")

_ONE_TG = {}


def _one_tg(replay, split):
    k = _ONE_TG.get((replay, split))
    if k is None:
        k = _ONE_TG[(replay, split)] = mx.fast.metal_kernel(
            name="test_gdn_decode_one_tg" + ("_split" if split else "")
            + ("_replay" if replay else ""),
            input_names=(gp._GDN_SPLIT_INPUTS if split else gp._GDN_JOINED_INPUTS)
            + (gp._GDN_REPLAY_INPUTS if replay else []),
            output_names=["y", "state_out"] + (["conv_out"] if split else []),
            source=gp._gdn_decode_src(replay, split))
    return k


def _inputs(B, hk, hv, D, replay, split, seed, dt):
    mx.random.seed(seed)
    K = 4
    cd = 2 * hk * D + hv * D
    r = mx.random.normal
    win = ([r((B, K - 1, cd)).astype(dt), r((B, 1, cd)).astype(dt)]
           if split else [r((B, K, cd)).astype(dt)])
    ins = win + [r((K, cd)) * 0.5, r((B, 1, hv)), r((B, 1, hv)), r((hv,)) * 0.1,
                 r((hv,)) * 0.1, r((B, hv, D, D)) * 0.05,
                 r((B, 1, hv, D)).astype(dt), r((D,)) * 0.2 + 1]
    if replay:
        rk = r((B, 4, hv, D))
        ins += [r((B, 4, hv, D)) * 0.05, rk / mx.sqrt((rk * rk).sum(-1, keepdims=True)),
                mx.random.uniform(0.8, 1.0, (B, 4, hv)),
                mx.array([3, 0, 4, 1][:B], dtype=mx.int32)]
    return ins, cd


def _run(kernel, ins, B, hk, hv, D, cd, split, tiled, P, S, SG, cnt=None):
    dt = ins[0].dtype
    tm = [("InT", dt), ("StT", mx.float32), ("Dk", D), ("Dv", D),
          ("Hk", hk), ("Hv", hv), ("K_size", 4), ("SG", S), ("TILED", tiled),
          ("CONV_BF16", 1), ("GATE_SIGMOID", 1)]
    shapes = [(B, 1, hv, D), (B, hv, D, D)] + ([(B, 3, cd)] if split else [])
    dts = [dt, mx.float32] + ([dt] if split else [])
    if cnt is not None:
        ins = ins + [cnt]
        tm += [("P", P), ("NG", SG), ("GS", D // SG)]
        shapes.append((B * hv * D,))
        dts.append(mx.float32)
    out = kernel(inputs=ins, template=tm, grid=(32, S, B * hv * P),
                 threadgroup=(32, S, 1), output_shapes=shapes, output_dtypes=dts)
    return out[:3] if split else out[:2]


@pytest.mark.parametrize("dt", (mx.bfloat16, mx.float32), ids=("bf16", "f32"))
@pytest.mark.parametrize("parts", (1, 2, 8))
@pytest.mark.parametrize("B", (1, 3))
@pytest.mark.parametrize("replay", (False, True), ids=("step", "replay"))
@pytest.mark.parametrize("split", (False, True), ids=("joined", "split"))
@pytest.mark.parametrize("hk,hv,D,tiled", ((16, 32, 128, 1), (2, 6, 32, 0)),
                         ids=("128x32h", "32x6h"))
def test_spread_decode_has_the_bits_of_one_threadgroup_a_head(
        monkeypatch, hk, hv, D, tiled, split, replay, B, parts, dt):
    monkeypatch.setenv("GMLX_GDN_DECODE_PARTS", str(parts))
    gp.gdn_decode_parts.cache_clear()
    try:
        SG = gp.gdn_sg(B)
        P, S = gp._gdn_decode_launch(D, SG)
    finally:
        gp.gdn_decode_parts.cache_clear()
    assert P <= parts
    spread = (gp._gdn_split_decode_kernels[int(replay)] if split else
              gp._gdn_fused_decode_replay_kernel if replay else gp._gdn_fused_decode_kernel)
    class Layer:
        pass

    cnt = gp._gdn_decode_counts(Layer(), B * hv)
    for seed in range(3):
        ins, cd = _inputs(B, hk, hv, D, replay, split, seed, dt)
        want = _run(_one_tg(replay, split), ins, B, hk, hv, D, cd, split, tiled, 1, SG, SG)
        for _ in range(2):
            got = _run(spread, ins, B, hk, hv, D, cd, split, tiled, P, S, SG, cnt)
            mx.eval(got, want)
            for g, w in zip(got, want, strict=True):
                assert g.dtype == w.dtype and mx.array_equal(g, w).item()
    used = cnt[:B * hv]
    assert (used % P == 0).all().item() and int(used.sum().item()) == 6 * P * B * hv


def test_launch_takes_eight_simdgroups_of_two_rows_at_128(monkeypatch):
    monkeypatch.delenv("GMLX_GDN_DECODE_PARTS", raising=False)
    gp.gdn_decode_parts.cache_clear()
    try:
        assert gp._gdn_decode_launch(128, 16) == (8, 8)
        assert gp._gdn_decode_launch(32, 16) == (4, 8)
        assert gp._gdn_decode_launch(24, 8) == (1, 8)
    finally:
        gp.gdn_decode_parts.cache_clear()


def test_counters_grow_without_a_copy():
    class M:
        pass

    m = M()
    a = gp._gdn_decode_counts(m, 32)
    assert gp._gdn_decode_counts(m, 16) is a
    b = gp._gdn_decode_counts(m, 64)
    assert b is not a and b.size == 64 and not b.any().item()
    # metal_kernel binds an input of fewer than 8 values in constant memory.
    assert gp._gdn_decode_counts(M(), 6).size == 8
