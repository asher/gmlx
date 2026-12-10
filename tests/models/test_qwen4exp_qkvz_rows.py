"""A qwen4exp GDN layer's one-row in_proj_qkv and in_proj_z run as one
k-quant call on the file's merged attn_qkv_gate rows, which both members
view: no copy, the bits of the two calls, in each codec the join takes.
Other row counts and codecs keep the two calls. The merged tensor goes
through the load's own split. A float32 row's 16-bit copy (the mixer's)
is read in place of the row's cast."""
from __future__ import annotations

import os
import sys

import mlx.core as mx
import mlx.nn as nn
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "load"))
from test_config_synth import _QWEN4EXP_SHAPES, _qwen4exp_meta  # noqa: E402

import gmlx.models.qwen4_exp.model as q4  # noqa: E402
import gmlx.upstream.gdn_patches as gp  # noqa: E402
from gmlx.load import gguf_layout  # noqa: E402
from gmlx.load.config_synth import synthesize_config  # noqa: E402
from gmlx.load.loader import fp32_keep_for  # noqa: E402

if os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available():
    pytest.skip("the decode kernels need a real GPU and a GPU default device",
                allow_module_level=True)

import mlx_kquant as kq  # noqa: E402
from mlx_kquant.nn import KQuantLinear  # noqa: E402

PROMPT = [3, 17, 5, 22, 9, 30, 11, 4]
FORCED = [7, 19, 2, 25]


def _merged_load(gdns, codec="q8_0"):
    """Each GDN layer's two members as the load leaves them: an
    attn_qkv_gate tensor a layer in ``codec``, split by
    gguf_layout.split_shared_input. Returns the merged arrays by layer."""
    arrays, kmeta = {}, {}
    D = gdns[0].hidden_size
    n_z = gdns[0].in_proj_z.weight.shape[0]
    for li, g in enumerate(gdns):
        rows = g.in_proj_qkv.weight.shape[0] + n_z
        name = f"blk.{li}.attn_qkv_gate.weight"
        arrays[name] = kq.quantize(mx.random.normal((rows, D)) * 0.05, codec)[0]
        arrays[f"blk.{li}.attn_qkv_gate.scales"] = mx.zeros((1,), dtype=mx.uint8)
        kmeta[name] = codec
    mx.eval(arrays)
    meta = {"qwen4exp.ssm.inner_size": n_z}
    gguf_layout.split_shared_input(arrays, kmeta, meta, {}, "qwen4exp")
    merged = {}
    for li, g in enumerate(gdns):
        for attr, part in (("in_proj_qkv", "attn_qkv"), ("in_proj_z", "attn_gate")):
            lin = KQuantLinear(D, getattr(g, attr).weight.shape[0], False, codec)
            lin.weight = arrays[f"blk.{li}.{part}.weight"]
            setattr(g, attr, lin)
        merged[id(g)] = gguf_layout._JOINED_ROWS[id(g.in_proj_qkv.weight)][0]
    return merged


def _model(monkeypatch, rows_on=True, codec="q8_0"):
    if not rows_on:
        monkeypatch.setenv("GMLX_Q4_QKVZ_ROWS", "0")
    else:
        monkeypatch.delenv("GMLX_Q4_QKVZ_ROWS", raising=False)
    q4.ensure_registered()
    meta = _qwen4exp_meta(True, True)
    meta["qwen4exp.embedding_length"] = 256
    meta["qwen4exp.hyper_connection.low_rank"] = 32
    m = q4.Model(q4.ModelArgs.from_dict(synthesize_config(meta, _QWEN4EXP_SHAPES)))
    mx.random.seed(0)
    m.load_weights([(k, (mx.random.normal(v.shape) * 0.1).astype(v.dtype))
                    for k, v in nn.utils.tree_flatten(m.parameters())],
                   strict=False)
    keep = fp32_keep_for("qwen4_exp")
    m.load_weights([
        (k, v.astype(mx.float32 if any(t in k for t in keep) else mx.bfloat16))
        for k, v in nn.utils.tree_flatten(m.parameters())], strict=False)
    for layer in m.layers:
        for hc in (layer.hc_attn, layer.hc_ffn):
            hc.norm.weight = 1.0 + hc.norm.weight
    m.eval()
    gdns = [mod for mod in m.modules() if isinstance(mod, q4.GatedDeltaNet)]
    mx.random.seed(1)
    gguf_layout.clear_joined_rows()
    merged = _merged_load(gdns, codec)
    mx.eval(m.parameters())
    counts = q4.prepare_runtime(m)
    assert gguf_layout._JOINED_ROWS == {}
    return m, gdns, merged, counts


def _decode(m):
    cache = m.make_cache()
    mx.eval(m(mx.array([PROMPT]), cache=cache), [c.state for c in cache])
    out = []
    for t in FORCED:
        lg = m(mx.array([[t]]), cache=cache)[0, -1]
        mx.eval(lg, [c.state for c in cache])
        out.append(lg)
    return mx.stack(out)


def _spy(monkeypatch):
    seen = {"one": 0, "declined": 0}
    real = gp._qkvz_one_row

    def spy(gdn, inputs, x16=None):
        r = real(gdn, inputs, x16)
        seen["one" if r is not None else "declined"] += 1
        return r

    monkeypatch.setattr(gp, "_qkvz_one_row", spy)
    return seen


@pytest.mark.parametrize("codec", sorted(q4._QKVZ_CODECS))
def test_a_one_row_step_runs_one_call_on_the_files_rows(monkeypatch, codec):
    m, gdns, merged, counts = _model(monkeypatch, codec=codec)
    assert counts["gdn_fused"] == len(gdns) > 0
    assert counts["gdn_qkvz_rows"] == len(gdns)
    for g in gdns:
        fused = g.__dict__["_qkvz_rows"][0]
        # The file's merged array itself: no copy.
        assert fused.weight is merged[id(g)]
    seen = _spy(monkeypatch)
    got = _decode(m)
    assert seen["one"] == len(gdns) * len(FORCED)
    with monkeypatch.context() as mp:
        mp.setattr(gp, "_qkvz_one_row", lambda gdn, inputs, x16=None: None)
        want = _decode(m)
    assert mx.array_equal(got, want).item()


def test_the_lever_and_other_rows_keep_the_two_calls(monkeypatch):
    m, gdns, _merged, counts = _model(monkeypatch, rows_on=False)
    assert "gdn_qkvz_rows" not in counts
    assert all("_qkvz_rows" not in g.__dict__ for g in gdns)
    m, gdns, _merged, _ = _model(monkeypatch)
    g = gdns[0]
    x9 = mx.random.normal((1, 9, g.hidden_size)).astype(mx.bfloat16)
    assert gp._qkvz_one_row(g, x9) is None
    for rows in (1, 2, 8):
        xr = x9[:, :rows]
        qkv, z = gp._qkvz_one_row(g, xr)
        assert mx.array_equal(qkv, g.in_proj_qkv(xr)).item()
        assert mx.array_equal(z, g.in_proj_z(xr)).item()


def test_a_codec_outside_the_checked_ones_keeps_the_two_calls(monkeypatch):
    m, gdns, _merged, counts = _model(monkeypatch, codec="q4_0")
    assert "gdn_qkvz_rows" not in counts
    assert all("_qkvz_rows" not in g.__dict__ for g in gdns)


def test_a_replaced_member_takes_the_two_calls(monkeypatch):
    m, gdns, _merged, _ = _model(monkeypatch)
    g = gdns[0]
    x = mx.random.normal((1, 1, g.hidden_size)).astype(mx.bfloat16)
    old = g.in_proj_z
    lin = KQuantLinear(g.hidden_size, old.weight.shape[0], False, "q8_0")
    lin.weight = mx.array(old.weight)
    g.in_proj_z = lin                       # an adapter's wrapper, say
    assert gp._qkvz_one_row(g, x) is None
    g.in_proj_z = old
    old.weight = mx.array(old.weight)       # a rebound weight
    assert gp._qkvz_one_row(g, x) is None


def test_the_call_reads_the_16_bit_copy_of_a_float32_row(monkeypatch):
    m, gdns, _merged, _ = _model(monkeypatch)
    g = gdns[0]
    x = mx.random.normal((1, 1, g.hidden_size))
    want = gp._qkvz_one_row(g, x)
    rows = g.__dict__["_qkvz_rows"]
    fed = []

    class Rec(nn.Module):
        def __call__(self, a):
            fed.append(a)
            return rows[0](a)

    monkeypatch.setitem(g.__dict__, "_qkvz_rows", (Rec(),) + rows[1:])
    x16 = x.astype(mx.bfloat16)
    got = gp._qkvz_one_row(g, x, x16)
    assert fed[-1] is x16
    assert all(mx.array_equal(a, b).item() and a.dtype == b.dtype
               for a, b in zip(got, want))
    # A copy that does not stand for the row is not read.
    for bad in (x16.astype(mx.float16), mx.zeros((1, 2, g.hidden_size),
                                                 mx.bfloat16)):
        gp._qkvz_one_row(g, x, bad)
        assert fed[-1] is x


def _merged_load_float(gdns, dtype):
    """Each GDN layer's two members as the load leaves a half-float
    attn_qkv_gate tensor after gguf_layout.split_shared_input."""
    arrays, kmeta = {}, {}
    D = gdns[0].hidden_size
    n_z = gdns[0].in_proj_z.weight.shape[0]
    for li, g in enumerate(gdns):
        rows = g.in_proj_qkv.weight.shape[0] + n_z
        name = f"blk.{li}.attn_qkv_gate.weight"
        arrays[name] = (mx.random.normal((rows, D)) * 0.05).astype(dtype)
    mx.eval(arrays)
    meta = {"qwen4exp.ssm.inner_size": n_z}
    gguf_layout.split_shared_input(arrays, kmeta, meta, {}, "qwen4exp")
    merged = {}
    for li, g in enumerate(gdns):
        for attr, part in (("in_proj_qkv", "attn_qkv"), ("in_proj_z", "attn_gate")):
            lin = nn.Linear(D, getattr(g, attr).weight.shape[0], bias=False)
            lin.weight = arrays[f"blk.{li}.{part}.weight"]
            lin.eval()
            setattr(g, attr, lin)
        merged[id(g)] = gguf_layout._JOINED_ROWS[id(g.in_proj_qkv.weight)][0]
    return merged


def _float_model(monkeypatch, dtype, rows_on=True):
    if not rows_on:
        monkeypatch.setenv("GMLX_Q4_QKVZ_ROWS", "0")
    else:
        monkeypatch.delenv("GMLX_Q4_QKVZ_ROWS", raising=False)
    q4.ensure_registered()
    meta = _qwen4exp_meta(True, True)
    meta["qwen4exp.embedding_length"] = 256
    meta["qwen4exp.hyper_connection.low_rank"] = 32
    m = q4.Model(q4.ModelArgs.from_dict(synthesize_config(meta, _QWEN4EXP_SHAPES)))
    mx.random.seed(0)
    m.load_weights([(k, (mx.random.normal(v.shape) * 0.1).astype(v.dtype))
                    for k, v in nn.utils.tree_flatten(m.parameters())],
                   strict=False)
    keep = fp32_keep_for("qwen4_exp")
    m.load_weights([
        (k, v.astype(mx.float32 if any(t in k for t in keep) else dtype))
        for k, v in nn.utils.tree_flatten(m.parameters())], strict=False)
    for layer in m.layers:
        for hc in (layer.hc_attn, layer.hc_ffn):
            hc.norm.weight = 1.0 + hc.norm.weight
    m.eval()
    gdns = [mod for mod in m.modules() if isinstance(mod, q4.GatedDeltaNet)]
    mx.random.seed(1)
    gguf_layout.clear_joined_rows()
    merged = _merged_load_float(gdns, dtype)
    mx.eval(m.parameters())
    counts = q4.prepare_runtime(m)
    assert gguf_layout._JOINED_ROWS == {}
    return m, gdns, merged, counts


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_half_float_qkvz_join_runs_one_call_zero_copy(monkeypatch, dtype):
    m, gdns, merged, counts = _float_model(monkeypatch, dtype)
    assert counts["gdn_qkvz_rows"] == len(gdns) > 0
    for g in gdns:
        fused = g.__dict__["_qkvz_rows"][0]
        assert fused.weight is merged[id(g)]
        assert type(fused) is q4._F32RowLinear
    seen = _spy(monkeypatch)
    got = _decode(m)
    assert seen["one"] == len(gdns) * len(FORCED)
    with monkeypatch.context() as mp:
        mp.setattr(gp, "_qkvz_one_row", lambda gdn, inputs, x16=None: None)
        want = _decode(m)
    assert mx.array_equal(got, want).item()
    g = gdns[0]
    x9 = mx.random.normal((1, 9, g.hidden_size)).astype(dtype)
    assert gp._qkvz_one_row(g, x9) is None
    for rows in (1, 4, 8):
        xr = x9[:, :rows]
        qkv, z = gp._qkvz_one_row(g, xr)
        assert mx.allclose(qkv, g.in_proj_qkv(xr), atol=1e-2, rtol=1e-2).item()
        assert mx.allclose(z, g.in_proj_z(xr), atol=1e-2, rtol=1e-2).item()


def test_half_float_qkvz_join_keeps_float32_input_and_guards(monkeypatch):
    _, gdns, _, counts = _float_model(monkeypatch, mx.bfloat16, rows_on=False)
    assert "gdn_qkvz_rows" not in counts
    _, gdns, _, _ = _float_model(monkeypatch, mx.bfloat16, rows_on=True)
    g = gdns[0]
    x = mx.random.normal((1, 1, g.hidden_size))
    x16 = x.astype(mx.bfloat16)
    rows = g.__dict__["_qkvz_rows"]
    fed = []

    class Rec(nn.Module):
        def __call__(self, a):
            fed.append(a)
            return rows[0](a)

    monkeypatch.setitem(g.__dict__, "_qkvz_rows", (Rec(),) + rows[1:])
    gp._qkvz_one_row(g, x, x16)
    assert fed[-1] is x
    monkeypatch.setitem(g.__dict__, "_qkvz_rows", rows)
    old = g.in_proj_z
    g.in_proj_z = nn.Linear(g.hidden_size, old.weight.shape[0], bias=False)
    assert gp._qkvz_one_row(g, x) is None
    g.in_proj_z = old
    old.weight = mx.array(old.weight)
    assert gp._qkvz_one_row(g, x) is None
