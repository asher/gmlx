"""Gemma 2 builds its attention scores by hand for the logit softcap. A
quantized KV cache returns its packed state, which failed in the score
matmul. Below the prefill width the scores and the output read that state
in place through quantized_matmul, with the softcap between them; from it
up the state is dequantized once and the softcap body runs on it, by the
switch the other families' quantized attention reads."""
from __future__ import annotations

import importlib
import types

import mlx.core as mx
import pytest
from mlx.utils import tree_map

HIDDEN = 64
CONFIG = dict(model_type="gemma2", hidden_size=HIDDEN, num_hidden_layers=2,
              intermediate_size=128, num_attention_heads=8, head_dim=32,
              rms_norm_eps=1e-6, vocab_size=97, num_key_value_heads=4,
              query_pre_attn_scalar=32.0)


def _model():
    from gmlx._vendor.mlx_lm.models import gemma2

    mx.random.seed(0)
    model = gemma2.Model(gemma2.ModelArgs(**CONFIG))
    model.set_dtype(mx.float32)
    model.update(tree_map(lambda p: p * 3.0, model.parameters()))
    mx.eval(model.parameters())
    return model


class _Dequantized:
    """The reference: a quantized cache whose fetch hands its state back
    dequantized, so the softcap body runs on dense keys and values."""

    def __init__(self, inner):
        self.inner = inner

    @property
    def offset(self):
        return self.inner.offset

    def update_and_fetch(self, keys, values):
        qk, qv = self.inner.update_and_fetch(keys, values)
        c = self.inner
        return tuple(mx.dequantize(*(mx.contiguous(t) for t in q),
                                   group_size=c.group_size, bits=c.bits)
                     for q in (qk, qv))


def _counted(monkeypatch, fn):
    """``fn()`` and its calls of mx.dequantize and mx.quantized_matmul."""
    calls = {"dequantize": 0, "quantized_matmul": 0}
    with monkeypatch.context() as m:
        for name in calls:
            def spy(*a, _real=getattr(mx, name), _name=name, **k):
                calls[_name] += 1
                return _real(*a, **k)
            m.setattr(mx, name, spy)
        out = fn()
    return out, calls


def _causal(n):
    return mx.tril(mx.ones((n, n), dtype=mx.bool_))[None, None]


# The prefill route dequantizes the keys and the values once.
ROUTE = {"dequantize": 2, "quantized_matmul": 0}
# The packed path: the scores and the output, each one read in place.
PACKED = {"dequantize": 0, "quantized_matmul": 2}


@pytest.mark.parametrize("width", [8, 12])
@pytest.mark.parametrize("bits", [4, 8])
def test_a_prefill_over_a_quantized_cache_equals_the_dequantized_reference(
        bits, width, monkeypatch):
    from gmlx._vendor.mlx_lm.models.cache import QuantizedKVCache

    attn = _model().model.layers[0].self_attn
    mx.random.seed(1)
    x = mx.random.normal((1, width, HIDDEN))
    ref = _Dequantized(QuantizedKVCache(group_size=32, bits=bits))
    want = attn(x, _causal(width), ref)
    got, calls = _counted(monkeypatch, lambda: attn(
        x, _causal(width), QuantizedKVCache(group_size=32, bits=bits)))
    assert calls == ROUTE
    assert mx.array_equal(got, want)


@pytest.mark.parametrize("bits", [4, 8])
def test_a_decode_step_reads_the_packed_state_in_place(bits, monkeypatch):
    from gmlx._vendor.mlx_lm.models.cache import KVCache, QuantizedKVCache

    attn = _model().model.layers[0].self_attn
    mx.random.seed(1)
    x = mx.random.normal((1, 10, HIDDEN))
    plain, packed = KVCache(), QuantizedKVCache(group_size=32, bits=bits)
    for step, mask, route in ((x[:, :9], _causal(9), ROUTE), (x[:, 9:], None, PACKED)):
        want = attn(step, mask, plain)
        got, calls = _counted(monkeypatch, lambda: attn(step, mask, packed))
        assert calls == route
        assert got.shape == want.shape
        # The gap to the plain cache is the codec's rounding alone.
        gap = float(mx.abs(got - want).max() / mx.abs(want).max())
        assert gap < (0.02 if bits == 8 else 0.2), (bits, gap)


def test_gmlx_kv8_prefill_flash_0_keeps_the_packed_path_at_prefill_widths(monkeypatch):
    from gmlx._vendor.mlx_lm.models.cache import QuantizedKVCache

    attn = _model().model.layers[0].self_attn
    mx.random.seed(1)
    x = mx.random.normal((1, 9, HIDDEN))

    def run():
        return attn(x, _causal(9), QuantizedKVCache(group_size=32, bits=8))

    on, calls_on = _counted(monkeypatch, run)
    monkeypatch.setenv("GMLX_KV8_PREFILL_FLASH", "0")
    off, calls_off = _counted(monkeypatch, run)
    assert (calls_on, calls_off) == (ROUTE, PACKED)
    gap = float(mx.abs(off - on).max() / mx.abs(on).max())
    assert gap < 0.02, gap


def _engine(lm, prompts, **kv):
    from gmlx._vendor.mlx_vlm.utils import StoppingCriteria

    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    proc = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
        stopping_criteria=StoppingCriteria([], None)))
    gen = ar.BatchGenerator(lm, proc, sampler=lambda x: mx.argmax(x, axis=-1), **kv)
    out: dict = {}
    try:
        uids = gen.insert(prompts, [6] * len(prompts), prompt_kwargs=[
            {"inputs_embeds": lm.input_embeds(mx.array([p]))} for p in prompts])
        while gen.has_work:
            _p, resp = gen.next()
            for r in resp:
                out.setdefault(r.uid, []).append(int(r.token))
    finally:
        gen.close()
    return [out[u] for u in uids]


@pytest.mark.parametrize("rows", [1, 2])
def test_the_serve_engine_decodes_gemma_2_on_an_8_bit_cache_as_on_a_plain_one(rows):
    from gmlx.models.vlm_text_only import Model as TextModel

    lm = TextModel(_model(), {}).language_model
    prompts = [[5, 9, 30, 41, 7, 60, 12, 3, 8], [14, 27, 4]][:rows]
    want = _engine(lm, prompts)
    got = _engine(lm, prompts, kv_bits=8, kv_group_size=32, quantized_kv_start=0)
    assert [len(r) for r in got] == [6] * rows
    assert got == want
