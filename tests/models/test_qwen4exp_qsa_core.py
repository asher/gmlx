"""QSA decode attention read in place from the cache segments
(qsa_core): the two kernels must give the bits of sdpa over the gathered
float32 rows, decline what they do not read, and serve the float32 decode
row of the attention module."""
from __future__ import annotations

import functools
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

import gmlx.models.qwen4_exp.model as q4
import gmlx.models.qwen4_exp.qsa_core as qc
from gmlx.models.qwen4_exp.model import Attention, ModelArgs, QSAKVCache

if os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available():
    pytest.skip("the kernels need a real GPU and a GPU default device",
                allow_module_level=True)
if qc._two_pass_blocks(8, 2052) is None:
    pytest.skip("MLX's vector sdpa is one pass on this GPU: the gathered "
                "path stays", allow_module_level=True)


def _case(dtype=mx.bfloat16, L=1, K=512, R=4, Hkv=2, G=8, D=256, offset=9000,
          tail_rows=37, slack=11, seed=0, B=1):
    """A cache of ``offset + L`` rows in two segments and L queries a
    batch row, each with its own K blocks and its tail block. The last
    query's rows end at the cache's last row."""
    rng = np.random.default_rng(seed)
    H = Hkv * G
    tl = max(tail_rows, 1)
    bl = offset + L - tl

    def seg(rows):
        return mx.array(rng.standard_normal(
            (B, Hkv, rows, D)).astype(np.float32)).astype(dtype)

    kb, vb, kt, vt = seg(bl + slack), seg(bl + slack), seg(tl + 3), seg(tl + 3)
    q = mx.array((2.0 * rng.standard_normal(
        (B * L, H, 1, D))).astype(np.float32))
    sel = np.stack([np.stack([rng.permutation(offset // R)[:K]
                              for _ in range(L)]) for _ in range(B)])
    tail = q4._gather_tail_host(offset, L, R)
    ok = np.array([[j < (offset + i + 1) % R for j in range(R)]
                   for i in range(L)])
    bias = np.concatenate([np.ones((B, L, K * R), dtype=bool),
                           np.broadcast_to(ok[None], (B, L, R))], axis=-1)
    args = [q, kb, kt, vb, vt, mx.array(sel.astype(np.int32)), tail,
            mx.array(bias), bl, D ** -0.5]
    mx.eval(args[:8])
    return args


def _gathered(q, kb, kt, vb, vt, sel, tail, bias, bl, scale):
    """sdpa over a float32 copy of the rows, as Attention._gathered_attention
    makes it."""
    B, Hkv, _, D = kb.shape
    L, R = tail.shape
    K = sel.shape[2]
    W = K * R + R
    idx = mx.concatenate(
        [(sel[..., None] * R + mx.arange(R, dtype=mx.int32)).reshape(B, L, -1),
         mx.broadcast_to(tail[None], (B, L, R))], axis=-1)
    flat = mx.broadcast_to(idx.reshape(B, 1, L * W, 1), (B, Hkv, L * W, 1))
    out = []
    for base, top in ((kb, kt), (vb, vt)):
        rows = mx.concatenate([base[:, :, :bl], top], axis=2)
        rows = mx.take_along_axis(rows.astype(mx.float32), flat, axis=2)
        rows = rows.reshape(B, Hkv, L, W, D).transpose(0, 2, 1, 3, 4)
        out.append(rows.reshape(B * L, Hkv, W, D))
    return mx.fast.scaled_dot_product_attention(
        q, out[0], out[1], scale=scale, mask=bias.reshape(B * L, 1, 1, W))


def _same(a, b):
    return (a is not None and a.shape == b.shape and a.dtype == b.dtype
            and mx.array_equal(a, b).item())


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("L", [1, 3, 8])
@pytest.mark.parametrize("offset", [9000, 9001, 9002, 9003, 30000])
def test_the_kernels_give_the_bits_of_the_gathered_sdpa(dtype, L, offset):
    args = _case(dtype=dtype, L=L, offset=offset, seed=offset + L)
    assert _same(qc.qsa_core_attend(*args), _gathered(*args))


@pytest.mark.parametrize("shape", [
    dict(Hkv=1, G=8), dict(Hkv=4, G=4), dict(Hkv=2, G=1), dict(Hkv=2, G=2),
    dict(Hkv=1, G=16), dict(D=128, K=256, R=8), dict(D=128, K=512, R=2),
    dict(K=300, R=4), dict(B=2), dict(B=2, L=2),
])
def test_other_head_layouts_and_block_shapes(shape):
    args = _case(seed=3, **shape)
    assert _same(qc.qsa_core_attend(*args), _gathered(*args))


@pytest.mark.parametrize("tail_rows", [1, 2, 5, 600, 1024])
def test_rows_in_either_segment(tail_rows):
    """The boundary between the base and the tail segment falls inside a
    block, inside the tail block and among the selected blocks."""
    args = _case(L=2, offset=9002, tail_rows=tail_rows, seed=tail_rows)
    assert _same(qc.qsa_core_attend(*args), _gathered(*args))


def test_each_query_gets_what_it_gets_alone():
    args = _case(L=3, offset=9001, seed=7)
    q, kb, kt, vb, vt, sel, tail, bias, bl, scale = args
    got = qc.qsa_core_attend(*args)
    for i in range(3):
        # query i alone, over the cache as it stood at its own step
        alone = qc.qsa_core_attend(
            q[i:i + 1], kb, kt, vb, vt, sel[:, i:i + 1], tail[i:i + 1],
            bias[:, i:i + 1], bl, scale)
        assert _same(alone, got[i:i + 1])


def test_a_masked_tail_row_is_not_read():
    """The tail rows past the query repeat its last row under a false
    mask: changing the mask changes the result, so the mask is read."""
    args = _case(offset=9001, seed=9)
    ref = qc.qsa_core_attend(*args)
    bias = np.array(args[7])
    assert not bias[0, 0, -1] and bias[0, 0, -3]
    bias[0, 0, -1] = True
    args[7] = mx.array(bias)
    assert not mx.array_equal(qc.qsa_core_attend(*args), ref).item()
    assert _same(qc.qsa_core_attend(*args), _gathered(*args))


# A child per override: MLX reads MLX_SDPA_BLOCKS from the environment
# once, at its first sdpa, as the kernels do, and a later change of the
# variable moves neither. An mx.config update or scoped update moves both.
_OVERRIDE_CHILD = r"""
import os
import sys

import mlx.core as mx

sys.path.insert(0, sys.argv[1])
import test_qwen4exp_qsa_core as t


def check(step):
    args = t._case(seed=11)
    if not t._same(t.qc.qsa_core_attend(*args), t._gathered(*args)):
        sys.exit(f"{step}: MLX_SDPA_BLOCKS={mx.config.get('MLX_SDPA_BLOCKS', 0)}")


check("environment")
os.environ["MLX_SDPA_BLOCKS"] = "96"
check("environment changed")
mx.config.update("MLX_SDPA_BLOCKS", 160)
check("update")
with mx.config.scoped_update(MLX_SDPA_BLOCKS=96):
    check("scoped update")
check("scope left")
"""


@pytest.mark.parametrize("blocks", ["64", "200"])
def test_the_mlx_block_override_is_followed(blocks):
    env = {**os.environ, "MLX_SDPA_BLOCKS": blocks}
    r = subprocess.run(
        [sys.executable, "-c", _OVERRIDE_CHILD, str(Path(__file__).parent)],
        env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]


def test_inputs_the_kernels_do_not_read_are_declined(monkeypatch):
    def declined(**change):
        args = _case(seed=1)
        names = ["q", "kb", "kt", "vb", "vt", "sel", "tail", "bias"]
        for k, f in change.items():
            i = names.index(k)
            args[i] = f(args[i])
        return qc.qsa_core_attend(*args) is None

    assert not declined()
    assert declined(q=lambda a: a.astype(mx.bfloat16))
    assert declined(q=lambda a: mx.concatenate([a, a], axis=2))
    assert declined(sel=lambda a: a.astype(mx.int64))
    assert declined(tail=lambda a: a.astype(mx.int64))
    assert declined(bias=lambda a: a.astype(mx.float32))
    assert declined(bias=lambda a: a[..., :-1])
    assert declined(kt=lambda a: None)
    assert declined(kt=lambda a: a.astype(mx.float16))
    assert declined(vb=lambda a: a.astype(mx.float16))
    assert declined(vb=lambda a: a[:, :, :-1])
    assert declined(vt=lambda a: a[:, :, :-1])
    assert declined(kb=lambda a: a.astype(mx.float32),
                    kt=lambda a: a.astype(mx.float32),
                    vb=lambda a: a.astype(mx.float32),
                    vt=lambda a: a.astype(mx.float32))
    # too few keys for MLX's two passes, a head dim MLX does not split so
    assert qc.qsa_core_attend(*_case(K=128, R=4)) is None
    assert qc.qsa_core_attend(*_case(D=64)) is None
    assert qc.qsa_core_attend(*_case(Hkv=1, G=32, D=128)) is None
    monkeypatch.setattr(qc, "_arch", "g")
    assert declined()


def test_a_cpu_default_device_is_declined():
    args = _case(seed=2)
    mx.set_default_device(mx.cpu)
    try:
        assert qc.qsa_core_attend(*args) is None
    finally:
        mx.set_default_device(mx.gpu)


def test_the_lever_keeps_the_gathered_path(monkeypatch):
    monkeypatch.setenv("GMLX_Q4_QSA_CORE", "0")
    assert qc.qsa_core_attend(*_case(seed=2)) is None


def _layer():
    args = ModelArgs(hidden_size=128, num_hidden_layers=1,
                     num_attention_heads=16, num_key_value_heads=2,
                     head_dim=256, indexer_budget=2048,
                     compress_ratios=[4], layer_types=["full_attention"])
    mx.random.seed(13)
    layer = Attention(args, 0)
    layer.set_dtype(mx.bfloat16)
    for lin in (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj,
                layer.indexer.q_proj, layer.indexer.k_proj):
        lin.weight = (mx.random.normal(lin.weight.shape) * 0.05).astype(
            mx.bfloat16)
    return layer


def _decode(layer, widths, monkeypatch, core: bool, cap=8):
    """A 16-bit prefill past the sparse boundary, then float32 decode and
    verify-width steps with rollbacks, on a tail of ``cap`` rows."""
    monkeypatch.setenv("GMLX_Q4_KV_TAIL", str(cap))
    monkeypatch.setenv("GMLX_Q4_QSA_CORE", "1" if core else "0")
    mx.random.seed(31)
    cache = QSAKVCache(ratio=4)
    layer(mx.random.normal((1, 2301, 128)).astype(mx.bfloat16), mask=None,
          cache=cache)
    outs = []
    for w in widths:
        outs.append(layer(mx.random.normal((1, w, 128)), mask=None,
                          cache=cache))
        mx.eval(outs[-1])
        if w > 1:
            cache.trim(w - 1)
    return outs


def test_the_attention_module_takes_the_kernels_with_the_gathered_output(
        monkeypatch):
    if q4._kq_score() is None or q4._kq_topk() is None:
        pytest.skip("kq indexer kernels unavailable")
    layer = _layer()
    widths = [1, 1, 3, 1, 4, 1, 1, 2, 1, 8, 1, 1, 1, 1, 1, 1, 1, 1]
    real, calls = qc.qsa_core_attend, []

    @functools.wraps(real)
    def spy(*args, **kw):
        out = real(*args, **kw)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(qc, "qsa_core_attend", spy)
    got = _decode(layer, widths, monkeypatch, True)
    assert len(calls) == len(widths) and all(calls)
    calls.clear()
    ref = _decode(layer, widths, monkeypatch, False)
    assert len(calls) == len(widths) and not any(calls)
    for a, b in zip(got, ref):
        assert a.dtype == mx.float32 and mx.array_equal(a, b).item()
