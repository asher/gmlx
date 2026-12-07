"""A Gemma-4 request decoded as a one-row batch runs the global layers'
attention as the request alone does, on a tiny random model.

The serve decodes a prefix-cache hit, and a request left alone when the
others in its batch finish, on batch caches. The model asked those caches
for a mask array at decode, so the head_dim-512 global layers left kq's
GQA decode for stock SDPA, which materializes the scores, while the request
alone takes the kernel. A decode step over unpadded rows now takes no mask.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from gmlx._vendor.mlx_vlm.generate import ar
from gmlx.models.gemma4 import language as lang

from gemma4_probes import tiny


@pytest.mark.skipif(mx.default_device() != mx.gpu,
                    reason="kq's GQA decode is Metal-only")
@pytest.mark.parametrize("path", ["prefix_hit", "filter"])
def test_a_one_row_batch_decodes_as_the_request_alone(monkeypatch, path):
    import mlx_kquant as kq

    from gmlx.upstream import attn_hd512

    if not (attn_hd512._HAS_GQA_DECODE and attn_hd512.install_hd512_sdpa()):
        pytest.skip("this kquant build has no GQA decode kernel")
    monkeypatch.setattr(attn_hd512, "_GQA_MIN_KV_512", 16)
    calls = []
    real = kq.sdpa_decode_gqa

    def spy(*a, **kw):
        if a[0].shape[-1] == 512:
            calls.append(a[1].shape[0])
        return real(*a, **kw)

    monkeypatch.setattr(kq, "sdpa_decode_gqa", spy)
    lm = tiny(lang, global_head_dim=512, num_attention_heads=8,
              num_key_value_heads=2, num_global_key_value_heads=2,
              sliding_window=8)
    lm.set_dtype(mx.bfloat16)
    n_global = sum(t == "full_attention" for t in lm.config.layer_types)
    assert n_global
    rng = np.random.default_rng(2)
    vocab = lm.config.vocab_size
    prompt = mx.array([rng.integers(1, vocab, 30).tolist()])
    solo = lm.make_cache()
    lm(prompt, cache=solo)
    if path == "prefix_hit":
        batch = ar._make_cache(lm, [0])
        lm(prompt, cache=batch)
    else:
        longer = mx.array([rng.integers(1, vocab, 40).tolist()])
        mine, other = lm.make_cache(), lm.make_cache()
        lm(prompt, cache=mine)
        lm(longer, cache=other)
        batch = [a.merge([a, b]) for a, b in zip(mine, other)]
        for c in batch:
            c.filter(mx.array([0]))
    for t in rng.integers(1, vocab, 6).tolist():
        calls.clear()
        alone = lm(mx.array([[t]]), cache=solo).logits
        batched = lm(mx.array([[t]]), cache=batch).logits
        mx.eval(alone, batched)
        assert calls == [1] * (2 * n_global)
        np.testing.assert_array_equal(np.array(batched.astype(mx.float32)),
                                      np.array(alone.astype(mx.float32)))
