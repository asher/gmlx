"""Hy4-flash's attention takes one row's positions, and a batched step
failed every request in flight. The serve engine admits a request on it
only when no other decodes: one that arrives during another's decode
waits for it, and both decode as each alone."""

import importlib
from types import SimpleNamespace

import mlx.core as mx
import pytest


def _hy_v4_flash():
    """Hy4-flash as the server wraps a text model."""
    from test_hy_v4_flash_model import _model

    from gmlx.models.vlm_text_only import Model as TextModel
    from gmlx.serve.bridge_vlm import _ensure_text_embedding_probe

    model = _model()
    wrapped = TextModel(model, {})
    _ensure_text_embedding_probe(wrapped, model)
    lm = wrapped.language_model
    return lm, lm.input_embeds


def _hy_v4_flash_vision():
    from test_hy_v4_flash_vl import _container

    vl = _container()
    return vl.language_model, lambda ids: vl.get_input_embeddings(ids).inputs_embeds


def _serve(lm, embed, first, second=None):
    """Greedy (token, logprob) per request; ``second`` arrives once the
    first has decoded two steps."""
    from gmlx._vendor.mlx_vlm.utils import StoppingCriteria

    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    proc = SimpleNamespace(tokenizer=SimpleNamespace(
        stopping_criteria=StoppingCriteria([], None)))
    # The widths the serve engine runs, where a request joins while
    # another decodes.
    gen = ar.BatchGenerator(lm, proc, sampler=lambda x: mx.argmax(x, axis=-1),
                            completion_batch_size=8, prefill_batch_size=1)

    def insert(prompt, n):
        kw = [{"inputs_embeds": embed(mx.array([prompt]))}]
        return list(gen.insert([prompt], [n], prompt_kwargs=kw))

    out = {}
    try:
        uids = insert(*first)
        steps = 0
        while gen.has_work:
            _p, resp = gen.next()
            for r in resp:
                out.setdefault(r.uid, []).append((int(r.token), float(r.token_logprob)))
            steps += 1
            if second is not None and steps == 2:
                uids += insert(*second)
            assert steps < 100
    finally:
        gen.close()
    return [out.get(u, []) for u in uids]


@pytest.mark.parametrize("make", [_hy_v4_flash, _hy_v4_flash_vision],
                         ids=["hy_v4_flash", "hy_v4_flash_vision"])
def test_a_request_that_arrives_during_a_decode_waits_and_both_decode_as_alone(
        monkeypatch, make):
    from gmlx.cache.apc_pooling import (
        install_batched_cachelist_admission,
        install_one_row_decode_gate,
    )

    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    monkeypatch.setattr(ar, "_extend_cache", ar._extend_cache)
    monkeypatch.setattr(ar.BatchGenerator, "__init__", ar.BatchGenerator.__init__)
    monkeypatch.delenv("GMLX_BATCHED_CACHELIST_ADMISSION", raising=False)
    install_batched_cachelist_admission()
    install_one_row_decode_gate()
    lm, embed = make()
    first, second = ([5, 9, 3, 11, 7, 2, 12, 3, 8], 6), ([14, 27, 4, 25, 9], 4)
    got = _serve(lm, embed, first, second)
    want = _serve(lm, embed, first) + _serve(lm, embed, second)
    assert [len(r) for r in got] == [6, 4]
    for g, w in zip(got, want):
        assert [t for t, _ in g] == [t for t, _ in w]
        assert all(abs(a - b) < 1e-4 for (_, a), (_, b) in zip(g, w))
