"""Gemma 2 builds its attention scores by hand for the logit softcap. With
more query heads than KV heads the scores are (B, n_kv, repeats, L, S), and a
batch's (B, 1, L, S) mask must line up with the batch axis, not the KV heads.
Misaligned, a batch of 2 or 3 rows on Gemma 2 2B's head ratio (8 heads, 4 KV
heads) failed to broadcast and a batch of 4 ran each row on another row's
mask."""
from __future__ import annotations

import importlib
import types

import mlx.core as mx
import pytest
from f32_exact import f32_exact
from mlx.utils import tree_map

HIDDEN = 64
CONFIG = dict(model_type="gemma2", hidden_size=HIDDEN, num_hidden_layers=2,
              intermediate_size=128, num_attention_heads=8, head_dim=16,
              rms_norm_eps=1e-6, vocab_size=97, num_key_value_heads=4,
              query_pre_attn_scalar=16.0)
PADS = [0, 2, 4, 1]
PROMPTS = [[5, 9, 30, 41, 7, 60, 12, 3, 8], [14, 27, 4],
           [3, 8, 22, 17, 50, 2], [33, 2, 50, 17, 22, 9, 1]]


def _attention(copy: str):
    if copy == "lm":
        from gmlx._vendor.mlx_lm.models import gemma2 as m
        args = m.ModelArgs(**CONFIG)
    else:
        from gmlx._vendor.mlx_vlm.models.gemma2 import config as c
        from gmlx._vendor.mlx_vlm.models.gemma2 import language as m
        args = c.ModelConfig(**CONFIG)
    mx.random.seed(0)
    attn = m.Attention(args)
    attn.set_dtype(mx.float32)
    mx.eval(attn.parameters())
    return attn


@f32_exact
@pytest.mark.parametrize("rows", [2, 3, 4])
@pytest.mark.parametrize("copy", ["lm", "vlm"])
def test_each_row_of_a_left_padded_batch_attends_on_its_own_mask(copy, rows):
    attn = _attention(copy)
    n = 6
    pads = mx.array(PADS[:rows])
    mx.random.seed(1)
    x = mx.random.normal((rows, n, HIDDEN))
    causal = mx.tril(mx.ones((n, n), dtype=mx.bool_))
    keep = mx.arange(n)[None, :] >= pads[:, None]
    mask = causal[None, None] & keep[:, None, None, :]
    got = attn(x, mask)
    for i, p in enumerate(PADS[:rows]):
        alone = attn(x[i:i + 1], mask[i:i + 1])
        assert mx.allclose(got[i, p:], alone[0, p:], atol=1e-5), (copy, rows, i)


def _engine_model():
    from gmlx._vendor.mlx_lm.models import gemma2
    from gmlx.models.vlm_text_only import Model as TextModel

    mx.random.seed(0)
    model = gemma2.Model(gemma2.ModelArgs(**CONFIG))
    model.set_dtype(mx.float32)
    # Wider weights than the default init, so greedy decode does not settle
    # on one token and a wrong mask shows in the ids.
    model.update(tree_map(lambda p: p * 3.0, model.parameters()))
    mx.eval(model.parameters())
    return TextModel(model, {}).language_model


def _serve(lm, prompts, late=None, n=6):
    """Greedy rows through the serve engine; ``late`` joins after 3 steps."""
    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    from gmlx._vendor.mlx_vlm.utils import StoppingCriteria

    proc = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
        stopping_criteria=StoppingCriteria([], None)))
    gen = ar.BatchGenerator(lm, proc, sampler=lambda x: mx.argmax(x, axis=-1),
                            completion_batch_size=8)

    def kw(ps):
        return [{"inputs_embeds": lm.input_embeds(mx.array([p]))} for p in ps]
    out: dict = {}
    try:
        uids = list(gen.insert(prompts, [n] * len(prompts),
                               prompt_kwargs=kw(prompts)))
        steps = 0
        while gen.has_work or (late is not None and len(uids) == len(prompts)):
            _p, resp = gen.next()
            for r in resp:
                out.setdefault(r.uid, []).append(int(r.token))
            steps += 1
            if late is not None and len(uids) == len(prompts) and steps >= 3:
                uids += list(gen.insert([late], [n], prompt_kwargs=kw([late])))
            assert steps < 200
    finally:
        gen.close()
    return [out.get(u, []) for u in uids]


def test_concurrent_requests_on_the_serve_engine_decode_as_each_alone():
    lm = _engine_model()
    alone = [_serve(lm, [p])[0] for p in PROMPTS]
    for rows in (2, 3, 4):
        assert _serve(lm, PROMPTS[:rows]) == alone[:rows], rows
    assert _serve(lm, PROMPTS[:2], late=PROMPTS[2]) == alone[:3]
