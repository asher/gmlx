"""A Hy4-flash request that arrives while another decodes joins its decode
batch, text and vision alike, and each decodes as it does alone."""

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
    """Greedy (token, logprob) per request, ``second`` arriving once the
    first has decoded two steps, and the widest decode batch."""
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

    out, widest = {}, 0
    try:
        uids = insert(*first)
        steps = 0
        while gen.has_work:
            _p, resp = gen.next()
            for r in resp:
                out.setdefault(r.uid, []).append((int(r.token), float(r.token_logprob)))
            if gen._generation_batch is not None:
                widest = max(widest, len(gen._generation_batch.uids))
            steps += 1
            if second is not None and steps == 2:
                uids += insert(*second)
            assert steps < 100
    finally:
        gen.close()
    return [out.get(u, []) for u in uids], widest


@pytest.mark.parametrize("make", [_hy_v4_flash, _hy_v4_flash_vision],
                         ids=["hy_v4_flash", "hy_v4_flash_vision"])
def test_a_request_that_arrives_during_a_decode_joins_it_and_both_decode_as_alone(
        monkeypatch, make):
    from gmlx.cache.apc_pooling import (
        install_batched_cachelist_admission,
        install_pooled_prefill_batch_gate,
    )
    from gmlx.spec import engine

    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    monkeypatch.setattr(ar, "_extend_cache", ar._extend_cache)
    monkeypatch.setattr(ar.BatchGenerator, "__init__", ar.BatchGenerator.__init__)
    monkeypatch.delenv("GMLX_BATCHED_CACHELIST_ADMISSION", raising=False)
    # The generator gates the serve installs.
    engine._install_apc_manager_stash()
    install_batched_cachelist_admission()
    install_pooled_prefill_batch_gate()
    lm, embed = make()
    first, second = ([5, 9, 3, 11, 7, 2, 12, 3, 8], 6), ([14, 27, 4, 25, 9], 4)
    got, widest = _serve(lm, embed, first, second)
    want = _serve(lm, embed, first)[0] + _serve(lm, embed, second)[0]
    # The tokens: on the GPU a float32 batch's GEMM runs at TF32, so the
    # log-probabilities of the batched steps move about 2e-3.
    # test_hy_v4_flash_model.test_a_batched_request_decodes_as_it_does_alone
    # bounds them at the loader's types.
    assert widest == 2 and [len(r) for r in got] == [6, 4]
    assert [[t for t, _ in g] for g in got] == [[t for t, _ in w] for w in want]
