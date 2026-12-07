#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""DeepSeek-V4 decode on a one-row batch against the request alone, on the
tiny synthesized config. No GGUF and no download."""

from __future__ import annotations

import numpy as np
import pytest

import mlx.core as mx

import gmlx.models.deepseek_v4.model as v4m

from test_deepseek_v4_mtp import _randomize_zero_params, _tiny_config

_DENSE = ("_dense_sinks_attention_c", "_dense_sinks_attention_masked_c")


def _logits(out):
    return getattr(out, "logits", out)


def test_a_one_row_batch_takes_the_window_attention_of_the_request_alone(
        monkeypatch):
    # The serve decodes one request as a one-row batch. The model asked its
    # window cache for a mask array at every width, so the batch's full
    # window took the masked compiled attention while the request alone,
    # whose cache gives no mask at decode, took the unmasked one. A decode
    # step now takes the mask its cache makes.
    cfg = _tiny_config()
    model = v4m.Model(v4m.ModelArgs.from_dict(cfg))
    mx.eval(model.parameters())
    mx.random.seed(0)
    _randomize_zero_params(model)
    model.eval()
    seen = []
    for name in _DENSE:
        real = getattr(v4m, name)

        def spy(*a, _real=real, _name=name, **kw):
            seen.append(_name)
            return _real(*a, **kw)

        monkeypatch.setattr(v4m, name, spy)
    window = cfg["sliding_window"]
    rng = np.random.default_rng(1)
    prompt = mx.array([rng.integers(1, cfg["vocab_size"], window + 6).tolist()])
    solo = model.make_cache()
    model(prompt, cache=solo)
    batch = model.make_cache()
    model(prompt, cache=batch)
    batch = [c.merge([c]) for c in batch]
    for t in rng.integers(1, cfg["vocab_size"], 4).tolist():
        seen.clear()
        alone = _logits(model(mx.array([[t]]), cache=solo))
        mx.eval(alone)
        solo_routes = list(seen)
        seen.clear()
        batched = _logits(model(mx.array([[t]]), cache=batch))
        mx.eval(batched)
        assert solo_routes and seen == solo_routes
        np.testing.assert_array_equal(np.array(batched.astype(mx.float32)),
                                      np.array(alone.astype(mx.float32)))


@pytest.mark.parametrize("shape, skinny", [
    ((1, 1, 64), 0), ((1, 64), 0), ((2, 1, 64), 1), ((1, 4, 64), 1),
    ((20, 1, 64), 1)])
def test_a_lone_row_mixes_through_the_gemv_and_rows_through_skinny(
        monkeypatch, shape, skinny):
    # A lone decode row keeps MLX's float32 GEMV, as a request alone ran
    # its head and stream mix before batch rows moved to the skinny kernel.
    import os

    import mlx_kquant as kq

    from gmlx.models.deepseek_v4 import hyper_connection as hc

    if (not mx.metal.is_available() or os.environ.get("KQUANT_FORCE_CPU")
            or not hasattr(kq, "skinny_matmul")):
        pytest.skip("the skinny kernel runs on the GPU only")
    monkeypatch.setattr(hc, "_KQ_SKINNY", {"ok": None})
    monkeypatch.delenv("GMLX_KQ_SKINNY", raising=False)
    calls = []
    real = kq.skinny_matmul
    monkeypatch.setattr(kq, "skinny_matmul",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        mx.random.seed(3)
        z = mx.random.normal(shape)
        fn = mx.random.normal((4, shape[-1]))
        got = hc.mix_matmul(z, fn)
        mx.eval(got)
        assert len(calls) == skinny
        if not skinny:
            assert mx.array_equal(got, z @ fn.T).item()
    finally:
        mx.set_default_device(prev)
