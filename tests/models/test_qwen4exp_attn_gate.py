"""A Qwen4 attention layer's output gate: the sigmoid reads the gate where
it sits in q_proj's rows (Attention._project_view), so the step has no
copy of the gate before it.

- the layer's outputs and cache states equal those of the reshaped gate
  (the call before this change) over a prefill, one-row steps, a verify
  block and a batch cache, in bfloat16 and float32;
- a one-row step's sigmoid reads the split of q_proj's rows, and no
  reshape copy feeds it;
- _project still gives its readers the gate as [B, L, H * D].
Run on an Apple M5 Ultra.
"""

from __future__ import annotations

import io
import re

import mlx.core as mx
import pytest

from helpers import _real_apple_gpu

import gmlx.models.qwen4_exp.model as q4
from gmlx.models.qwen4_exp.model import Attention, ModelArgs

pytestmark = pytest.mark.skipif(
    not _real_apple_gpu(), reason="needs a real Apple GPU")


def _layer(dtype, ratio=0):
    args = ModelArgs(hidden_size=512, num_hidden_layers=1,
                     num_attention_heads=16, num_key_value_heads=2,
                     head_dim=256, partial_rotary_factor=0.25,
                     compress_ratios=[ratio], layer_types=["full_attention"])
    mx.random.seed(21)
    layer = Attention(args, 0)
    layer.set_dtype(dtype)
    for lin in (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj):
        lin.weight = (mx.random.normal(lin.weight.shape) * 0.05).astype(dtype)
    for norm in (layer.q_norm, layer.k_norm):
        norm.weight = mx.random.uniform(0.3, 2.0, norm.weight.shape).astype(dtype)
    layer.eval()
    mx.eval(layer.parameters())
    return layer


def _reshaped_gate_call(self, x, mask=None, cache=None, positions=None):
    """Attention.__call__ as it was: the gate reshaped, then the sigmoid."""
    B, L, _ = x.shape
    q, gate, k, v, ik = self._project(x)
    if isinstance(cache, q4.BatchQSAKVCache):
        out = self._attend_rows(x, q, k, v, ik, cache, positions)
    else:
        out = self._attend(x, q, k, v, ik, mask, cache, positions)
    out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
    return self.o_proj(out * mx.sigmoid(gate))


def _bits(a):
    return a.view(mx.uint32 if a.dtype == mx.float32 else mx.uint16)


def _same(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype
            and mx.array_equal(_bits(a), _bits(b)).item())


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
@pytest.mark.parametrize("ratio", [0, 4])
def test_steps_keep_the_layer_and_its_cache(monkeypatch, dtype, ratio):
    """A prefill, one-row steps and a 4-row verify block, then two rows
    on a batch cache: outputs and cache states equal the reshaped gate's."""

    def run():
        layer = _layer(dtype, ratio=ratio)
        cache = q4.QSAKVCache(ratio) if ratio else q4.KVCache()
        mx.random.seed(9)
        outs = [layer(mx.random.normal((1, 37, 512)).astype(dtype),
                      mask="causal", cache=cache)]
        for L in (1, 1, 4, 1):
            x = mx.random.normal((1, L, 512)).astype(dtype)
            outs.append(layer(x, mask="causal" if L > 1 else None,
                              cache=cache))
            mx.eval(outs[-1], cache.state)
        outs += [s for s in cache.state if s is not None]
        if ratio:
            batch = q4.BatchQSAKVCache([q4.QSAKVCache(ratio),
                                        q4.QSAKVCache(ratio)])
            outs.append(layer(mx.random.normal((2, 1, 512)).astype(dtype),
                              cache=batch))
        return outs

    got = run()
    with monkeypatch.context() as mp:
        mp.setattr(Attention, "__call__", _reshaped_gate_call)
        want = run()
    assert len(got) == len(want)
    assert all(_same(a, b) for a, b in zip(got, want))


def test_the_sigmoid_reads_the_gate_in_place():
    layer = _layer(mx.bfloat16)
    cache = q4.KVCache()
    mx.eval(layer(mx.random.normal((1, 7, 512)).astype(mx.bfloat16),
                  mask="causal", cache=cache), cache.state)
    x = mx.random.normal((1, 1, 512)).astype(mx.bfloat16)
    mx.eval(x)
    f = io.StringIO()
    mx.export_to_dot(f, layer(x, cache=cache))
    dot = f.getvalue()
    labels = dict(re.findall(r'\{ (\d+) \[label ="([^"]+)"', dot))
    made = {a: p for p, a in re.findall(r'^(\d+) -> "([^"]+)"', dot, re.M)}
    feeds = re.findall(r'^"([^"]+)" -> (\d+)', dot, re.M)
    sig = [p for p, n in labels.items() if n == "Sigmoid"]
    assert len(sig) == 1
    assert [labels[made[a]] for a, p in feeds if p == sig[0]] == ["Split"]


def test_project_keeps_the_gate_rows():
    layer = _layer(mx.bfloat16)
    x = mx.random.normal((2, 3, 512)).astype(mx.bfloat16)
    q, gate, k, v, ik = layer._project(x)
    _, view, _, _, _ = layer._project_view(x)
    assert gate.shape == (2, 3, 16 * 256) and view.shape == (2, 3, 16, 256)
    assert _same(gate, view.reshape(2, 3, -1))
