"""Parity and shape tests for gmlx.tune.head RL logprob primitives."""

from __future__ import annotations

import os
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from f32_exact import f32_exact

from gmlx.tune.head import (
    HeadSpec,
    chunked_token_logprobs,
    chunked_token_logprobs_vjp,
    h_dim,
    head_spec_from_model,
    linear_head,
    trunk_hidden,
)

_GPU = (
    os.environ.get("KQUANT_FORCE_CPU") != "1"
    and mx.metal.is_available()
    and mx.default_device() == mx.gpu
)


def _naive_logp_and_ent(hidden, head: HeadSpec, next_ids, *, temperature=1.0, want_entropy=False):
    params = head.current()

    def fn(h):
        z = head.fn(params, h).astype(mx.float32)
        if head.softcap:
            z = head.softcap * mx.tanh(z / head.softcap)
        z = z * (1.0 / float(temperature))
        logZ = mx.logsumexp(z, axis=-1, keepdims=True)
        log_q = z - logZ
        lp = mx.take_along_axis(log_q, next_ids[:, None], axis=-1)[:, 0]
        if want_entropy:
            q = mx.exp(log_q)
            ent = -mx.sum(q * log_q, axis=-1)
            return lp, ent
        return (lp,)

    return fn


@f32_exact
@pytest.mark.parametrize("softcap", [None, 30.0])
@pytest.mark.parametrize("temperature", [1.0, 0.7, 1.8])
@pytest.mark.parametrize("scale", [1.0, 0.5])
@pytest.mark.parametrize("want_entropy", [False, True])
def test_chunked_token_logprobs_and_vjp_f32_parity(softcap, temperature, scale, want_entropy):
    rng = np.random.default_rng(7)
    N, d, V = 13, 16, 48
    h = mx.array(rng.standard_normal((N, d)).astype(np.float32) * 0.6)
    W = mx.array(rng.standard_normal((V, d)).astype(np.float32) * 0.5)
    nxt = mx.array(rng.integers(0, V, N).astype(np.int32))
    d_logp = mx.array(rng.standard_normal(N).astype(np.float32))
    d_ent = mx.array(rng.standard_normal(N).astype(np.float32)) if want_entropy else None
    head = linear_head(W, softcap=softcap, scale=scale)

    logp, ent = chunked_token_logprobs(
        h, head, nxt, C=5, temperature=temperature, want_entropy=want_entropy
    )
    dh = chunked_token_logprobs_vjp(
        h,
        head,
        nxt,
        d_logp=d_logp,
        d_entropy=d_ent,
        C=5,
        temperature=temperature,
    )

    fn = _naive_logp_and_ent(h, head, nxt, temperature=temperature, want_entropy=want_entropy)
    if want_entropy:
        (ref_lp, ref_ent), (ref_dh,) = mx.vjp(fn, [h], [d_logp, d_ent])
        mx.eval(ref_lp, ref_ent, ref_dh)
        assert ent is not None
        np.testing.assert_allclose(np.array(ent), np.array(ref_ent), atol=1e-4, rtol=1e-4)
    else:
        (ref_lp,), (ref_dh,) = mx.vjp(fn, [h], [d_logp])
        mx.eval(ref_lp, ref_dh)
        assert ent is None

    np.testing.assert_allclose(np.array(logp), np.array(ref_lp), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.array(dh), np.array(ref_dh), atol=1e-4, rtol=1e-4)


def test_chunked_token_logprobs_zero_length():
    h = mx.zeros((0, 8), dtype=mx.float32)
    W = mx.zeros((16, 8), dtype=mx.float32)
    nxt = mx.zeros((0,), dtype=mx.int32)
    d_lp = mx.zeros((0,), dtype=mx.float32)
    head = linear_head(W)

    lp, ent = chunked_token_logprobs(h, head, nxt, want_entropy=False)
    assert lp.shape == (0,) and ent is None
    lp2, ent2 = chunked_token_logprobs(h, head, nxt, want_entropy=True)
    assert lp2.shape == (0,) and ent2 is not None and ent2.shape == (0,)
    dh = chunked_token_logprobs_vjp(h, head, nxt, d_logp=d_lp)
    assert dh.shape == (0, 8)


@pytest.mark.skipif(not _GPU, reason="K-quant and Hadamard head fixtures require Metal GPU")
@pytest.mark.parametrize("name", ["muse_glimmer", "qwen3_5_hadamard", "qwen3_moe"])
def test_chunked_token_logprobs_vjp_kquant_gpu(name):
    from tiny_train_archs import build

    model, _cfg, _case = build(name)
    model.train()
    inner = getattr(model, "language_model", model)
    head = head_spec_from_model(inner)
    params = head.current()
    d = int(head.dense_weight(params).shape[1])
    rng = np.random.default_rng(19)
    h = mx.array(rng.standard_normal((11, d)).astype(np.float32) * 0.4)
    nxt = mx.array(rng.integers(0, head.V, 11).astype(np.int32))
    d_lp = mx.array(rng.standard_normal(11).astype(np.float32))
    d_ent = mx.array(rng.standard_normal(11).astype(np.float32))

    logp, ent = chunked_token_logprobs(
        h, head, nxt, C=4, temperature=1.3, want_entropy=True, params=params
    )
    dh = chunked_token_logprobs_vjp(
        h, head, nxt, d_logp=d_lp, d_entropy=d_ent, C=4, temperature=1.3, params=params
    )
    fn = _naive_logp_and_ent(h, head, nxt, temperature=1.3, want_entropy=True)
    (ref_lp, ref_ent), (want,) = mx.vjp(fn, [h], [d_lp, d_ent])
    mx.eval(logp, ent, ref_lp, ref_ent, dh, want)
    assert ent is not None
    assert float(mx.abs(logp - ref_lp).max()) < 2e-2
    assert float(mx.abs(ent - ref_ent).max()) < 2e-2
    rel = float(mx.abs(dh - want).max() / mx.maximum(mx.abs(want).max(), 1e-12))
    assert rel < 2e-2


def test_backbone_and_nested_language_model_head_helpers():
    class _Backbone(nn.Module):
        def __init__(self, vocab, dims):
            super().__init__()
            self.embeddings = nn.Embedding(vocab, dims)

        def __call__(self, inputs):
            return self.embeddings(inputs)

    class _BackboneModel(nn.Module):
        def __init__(self, tied: bool):
            super().__init__()
            self.args = SimpleNamespace(hidden_size=12, tie_word_embeddings=tied)
            self.backbone = _Backbone(20, 12)
            self.lm_head = None if tied else nn.Linear(12, 20, bias=False)

    ids = mx.array([[1, 2, 3]], dtype=mx.int32)
    for tied in (False, True):
        mdl = _BackboneModel(tied)
        assert h_dim(mdl) == 12
        hs = trunk_hidden(mdl, ids)
        assert hs.shape == (1, 3, 12)
        spec = head_spec_from_model(mdl)
        assert spec.V == 20
        z = spec.fn(spec.current(), hs[0])
        assert z.shape == (3, 20)


def test_qwen35_language_model_head_helpers():
    from gmlx.load.loader import build_model
    from tiny_train_archs import _conv_weights_at_full_fan_in

    mx.random.seed(0)
    w, _ = build_model(
        dict(
            model_type="qwen3_5",
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            rms_norm_eps=1e-6,
            vocab_size=48,
            max_position_embeddings=256,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            tie_word_embeddings=False,
            full_attention_interval=2,
            rope_parameters={
                "type": "default",
                "mrope_section": [2, 1, 1],
                "rope_theta": 1e4,
                "partial_rotary_factor": 0.25,
            },
        )
    )
    _conv_weights_at_full_fan_in(w, seed=0)
    mx.eval(w.parameters())
    inner = getattr(w, "language_model", w)
    assert h_dim(inner) == 64
    spec = head_spec_from_model(inner)
    assert spec.V == 48
    ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    h = trunk_hidden(inner, ids)
    assert h.shape == (1, 4, 64)
