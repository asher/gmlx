"""Gemma 2 builds its attention scores by hand for the logit softcap. A
quantized KV cache returns its packed state, which failed in the score
matmul. The scores and the output now read that state in place through
quantized_matmul, with the softcap between them, and nothing is
dequantized."""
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


@pytest.mark.parametrize("bits", [4, 8])
def test_attention_over_a_quantized_cache_reads_its_packed_state_in_place(
        bits, monkeypatch):
    from gmlx._vendor.mlx_lm.models.cache import KVCache, QuantizedKVCache

    attn = _model().model.layers[0].self_attn
    mx.random.seed(1)
    x = mx.random.normal((1, 7, HIDDEN))
    plain, packed = KVCache(), QuantizedKVCache(group_size=32, bits=bits)
    causal = mx.tril(mx.ones((6, 6), dtype=mx.bool_))[None, None]
    for step, mask in ((x[:, :6], causal), (x[:, 6:], None)):
        want = attn(step, mask, plain)
        calls = {"dequantize": 0, "quantized_matmul": 0}
        for name in calls:
            def spy(*a, _real=getattr(mx, name), _name=name, **k):
                calls[_name] += 1
                return _real(*a, **k)
            monkeypatch.setattr(mx, name, spy)
        got = attn(step, mask, packed)
        monkeypatch.undo()
        # The scores and the output, each one read of the packed state.
        assert calls == {"dequantize": 0, "quantized_matmul": 2}
        assert got.shape == want.shape
        # The gap to the plain cache is the codec's rounding alone.
        gap = float(mx.abs(got - want).max() / mx.abs(want).max())
        assert gap < (0.02 if bits == 8 else 0.2), (bits, gap)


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
