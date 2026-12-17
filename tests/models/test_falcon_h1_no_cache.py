"""A Falcon-H1 forward with no cache, as training and scoring run one,
runs every layer and gives the logits of a forward on fresh caches."""
from __future__ import annotations

import mlx.core as mx

from gmlx._vendor.mlx_lm.models import falcon_h1
from gmlx.load.loader import build_model

_CONFIG = {"model_type": "falcon_h1", "hidden_size": 32, "num_hidden_layers": 4,
           "intermediate_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
           "head_dim": 8, "rms_norm_eps": 1e-5, "vocab_size": 64,
           "max_position_embeddings": 128, "rope_theta": 10000.0,
           "tie_word_embeddings": False, "mamba_d_ssm": 32, "mamba_n_heads": 4,
           "mamba_d_head": 8, "mamba_d_state": 8, "mamba_chunk_size": 4, "mamba_d_conv": 4}


def test_a_forward_with_no_cache_runs_every_layer(monkeypatch):
    mx.random.seed(3)
    model, _ = build_model(_CONFIG)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    assert isinstance(model.model, falcon_h1.FalconH1Model)
    ran = []
    cls = type(model.model.layers[0])
    real = cls.__call__

    def counted(self, *a, **kw):
        ran.append(self)
        return real(self, *a, **kw)
    monkeypatch.setattr(cls, "__call__", counted)
    prompt = mx.array([[5, 9, 30, 41, 7, 60, 12]])
    got = model(prompt)
    assert [id(x) for x in ran] == [id(x) for x in model.model.layers]
    want = model(prompt, cache=model.make_cache())
    mx.eval(got, want)
    assert mx.allclose(got, want, atol=1e-5).item()
