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


@pytest.mark.parametrize("lengths", [(30, 17), (520, 140)],
                         ids=["ratio4-dense", "ratio128"])
def test_rows_of_different_pooled_lengths_decode_in_a_batch_as_alone(lengths):
    # Two prompts prefilled alone and merged, each longer than the window,
    # so the batch's window mask is None at decode. The shorter row holds
    # fewer pooled entries; its zero-filled pooled columns must stay masked.
    cfg = _tiny_config()
    mx.random.seed(0)
    model = v4m.Model(v4m.ModelArgs.from_dict(cfg))
    mx.eval(model.parameters())
    _randomize_zero_params(model)
    model.eval()
    rng = np.random.default_rng(2)
    prompts = [rng.integers(1, cfg["vocab_size"], n).tolist() for n in lengths]
    toks = rng.integers(1, cfg["vocab_size"], len(prompts)).tolist()
    caches, alone = [], []
    for p, t in zip(prompts, toks):
        c = model.make_cache()
        model(mx.array([p]), cache=c)
        caches.append(c)
        solo = model.make_cache()
        model(mx.array([p]), cache=solo)
        alone.append(_logits(model(mx.array([[t]]), cache=solo)))
    import importlib

    from gmlx.cache.kv_cache import CacheList

    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    batch = ar._extend_cache(caches[0], caches[1])
    assert any(isinstance(c, CacheList) and c[1].make_mask(1) is not None
               for c in batch)
    got = _logits(model(mx.array([[t] for t in toks]), cache=batch))
    for i, want in enumerate(alone):
        np.testing.assert_allclose(np.array(got[i].astype(mx.float32)),
                                   np.array(want[0].astype(mx.float32)),
                                   atol=2e-2, rtol=0)


def test_every_row_of_a_ragged_batch_decodes_as_alone_on_the_dense_fallback():
    # Rows whose ratio-4 pools complete windows on different steps, all at
    # or under index_topk so the sparse layer attends every pooled entry.
    # A shorter row completing a window once widened the pool past every
    # row's pools, so even the widest row read an empty column and rows of
    # equal pools were masked.
    from functools import reduce
    import importlib

    from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache

    cfg = _tiny_config()
    cfg["index_topk"] = 32
    mx.random.seed(0)
    model = v4m.Model(v4m.ModelArgs.from_dict(cfg))
    mx.eval(model.parameters())
    _randomize_zero_params(model)
    model.eval()
    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    rng = np.random.default_rng(3)
    lengths, steps = (43, 99, 100), 6
    prompts = [rng.integers(1, cfg["vocab_size"], n).tolist() for n in lengths]
    forced = rng.integers(1, cfg["vocab_size"], (steps, len(lengths))).tolist()
    alone = []
    for i, p in enumerate(prompts):
        c = model.make_cache()
        model(mx.array([p]), cache=c)
        alone.append([_logits(model(mx.array([[forced[s][i]]]), cache=c))[0, -1]
                      for s in range(steps)])
    caches = []
    for p in prompts:
        c = model.make_cache()
        model(mx.array([p]), cache=c)
        caches.append(c)
    batch = reduce(ar._extend_cache, caches)
    pools = [c[1] for c in batch
             if isinstance(getattr(c, "caches", None), (list, tuple))
             and isinstance(c[1], DS4BatchPoolingCache) and c[1].ratio == 4]
    assert pools
    for s in range(steps):
        got = _logits(model(mx.array([[t] for t in forced[s]]), cache=batch))
        for pc in pools:
            assert pc.pooled.shape[1] == max(pc._pool_lengths)
        for i in range(len(lengths)):
            np.testing.assert_allclose(
                np.array(got[i, -1].astype(mx.float32)),
                np.array(alone[i][s].astype(mx.float32)), atol=2e-2, rtol=0)


def test_rows_left_after_the_widest_finishes_decode_on_their_own_route(
        monkeypatch):
    # The widest row holds more pools than index_topk and leaves the batch
    # first. The pool kept its width, so the rows left, each under
    # index_topk alone, were sent down the sparse top-k route and stayed
    # masked for the rest of the batch.
    from functools import reduce
    import importlib

    from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache

    cfg = _tiny_config()
    cfg["index_topk"] = 32
    mx.random.seed(0)
    model = v4m.Model(v4m.ModelArgs.from_dict(cfg))
    mx.eval(model.parameters())
    _randomize_zero_params(model)
    model.eval()
    sparse = []
    for name in ("_sparse_gathered_attention_c", "_sparse_gathered_attention",
                 "_sparse_pooled_attention"):
        real = getattr(v4m, name)

        def spy(*a, _real=real, **kw):
            sparse.append(a[0].shape[0])
            return _real(*a, **kw)

        monkeypatch.setattr(v4m, name, spy)
    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    rng = np.random.default_rng(4)
    lengths, steps = (43, 99, 160), 4
    prompts = [rng.integers(1, cfg["vocab_size"], n).tolist() for n in lengths]
    forced = rng.integers(1, cfg["vocab_size"], (steps, len(lengths))).tolist()
    keep = [0, 1]
    alone = []
    for i in keep:
        c = model.make_cache()
        model(mx.array([prompts[i]]), cache=c)
        alone.append([_logits(model(mx.array([[forced[s][i]]]), cache=c))[0, -1]
                      for s in range(steps)])
    assert not sparse
    caches = []
    for p in prompts:
        c = model.make_cache()
        model(mx.array([p]), cache=c)
        caches.append(c)
    batch = reduce(ar._extend_cache, caches)
    pools = [c[1] for c in batch
             if isinstance(getattr(c, "caches", None), (list, tuple))
             and isinstance(c[1], DS4BatchPoolingCache) and c[1].ratio == 4]
    assert pools
    mx.eval(_logits(model(mx.array([[t] for t in forced[0]]), cache=batch)))
    assert max(pools[0]._pool_lengths) > cfg["index_topk"]
    for c in batch:
        c.filter(mx.array(keep))
    for s in range(1, steps):
        sparse.clear()
        got = _logits(model(mx.array([[forced[s][i]] for i in keep]),
                            cache=batch))
        mx.eval(got)
        assert not sparse
        for pc in pools:
            assert pc.pooled.shape[1] == max(pc._pool_lengths)
        for j in range(len(keep)):
            np.testing.assert_allclose(
                np.array(got[j, -1].astype(mx.float32)),
                np.array(alone[j][s].astype(mx.float32)), atol=2e-2, rtol=0)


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
