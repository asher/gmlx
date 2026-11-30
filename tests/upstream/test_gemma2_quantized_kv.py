"""Gemma 2 builds its attention scores by hand for the logit softcap, so it
needs the keys and values as arrays. A quantized KV cache returns its packed
state, which failed in the score matmul; it is dequantized first."""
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
def test_attention_over_a_quantized_cache_reads_its_dequantized_state(bits):
    from gmlx._vendor.mlx_lm.models.cache import KVCache, QuantizedKVCache

    attn = _model().model.layers[0].self_attn
    mx.random.seed(1)
    x = mx.random.normal((1, 7, HIDDEN))
    plain, packed = KVCache(), QuantizedKVCache(group_size=32, bits=bits)
    causal = mx.tril(mx.ones((6, 6), dtype=mx.bool_))[None, None]
    for step, mask in ((x[:, :6], causal), (x[:, 6:], None)):
        want = attn(step, mask, plain)
        got = attn(step, mask, packed)
        assert got.shape == want.shape
        # The gap to the plain cache is the codec's rounding alone.
        gap = float(mx.abs(got - want).max() / mx.abs(want).max())
        assert gap < (0.02 if bits == 8 else 0.2), (bits, gap)


def test_the_serve_engine_decodes_gemma_2_on_a_quantized_cache():
    from gmlx._vendor.mlx_vlm.utils import StoppingCriteria
    from gmlx.models.vlm_text_only import Model as TextModel

    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    lm = TextModel(_model(), {}).language_model
    proc = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
        stopping_criteria=StoppingCriteria([], None)))
    gen = ar.BatchGenerator(lm, proc, sampler=lambda x: mx.argmax(x, axis=-1),
                            kv_bits=8, kv_group_size=32, quantized_kv_start=0)
    prompts = [[5, 9, 30, 41, 7, 60, 12, 3, 8], [14, 27, 4]]
    out: dict = {}
    try:
        uids = gen.insert(prompts, [6, 6], prompt_kwargs=[
            {"inputs_embeds": lm.input_embeds(mx.array([p]))} for p in prompts])
        while gen.has_work:
            _p, resp = gen.next()
            for r in resp:
                out.setdefault(r.uid, []).append(int(r.token))
    finally:
        gen.close()
    assert [len(out[u]) for u in uids] == [6, 6]
