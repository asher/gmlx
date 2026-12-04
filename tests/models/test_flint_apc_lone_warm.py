"""An exact-tier APC hit on a cache class with no merge of its own, through
the serve's batch generator, on a tiny random Flint.

The prompt batch merged a hit's single-row snapshot into batch caches, and a
class the merge does not know (Hy4's MLA cache, a KVCache subclass) gave
back nothing: the hit was counted, then the request prefilled cold with no
word. A lone warm request now prefills its suffix on the hit's own
single-row caches, as a lone fresh request prefills on the model's. Hits a
prompt batch of several rows still cannot merge are counted and logged.
"""

from __future__ import annotations

import importlib
import logging
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from gmlx.cache.kv_cache import KVCache
from helpers import generation_streams_on_cpu, production_dtypes
from test_flint import Model, _randomize, _tiny_args

N = 4


class Unmerged(KVCache):
    """A KVCache subclass with no merge of its own, as Hy4's MLA cache."""


def _lm(monkeypatch):
    from gmlx.models.vlm_text_only import TextOnlyModel
    from gmlx.serve.bridge_vlm import _ensure_text_embedding_probe

    model = production_dtypes(_randomize(Model(_tiny_args(sliding_window=8)),
                                         seed=7))
    wrap = TextOnlyModel(model)
    _ensure_text_embedding_probe(wrap, model)
    lm = wrap.language_model
    real = type(lm).make_cache

    def make_cache(self):
        out = real(self)
        for c in out:
            if type(c) is KVCache:
                c.__class__ = Unmerged
        return out

    monkeypatch.setattr(type(lm), "make_cache", make_cache)
    return lm


def _serve(monkeypatch, lm, manager, prompts, width=None):
    """Prefill tokens the model ran, and the tokens each request decoded,
    with ``prompts`` inserted together. ``width`` admits that many rows to
    one prompt batch, past the checkpoint tier's gate of one."""
    from gmlx._vendor.mlx_vlm.utils import StoppingCriteria
    from gmlx.spec import engine

    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    if mx.default_device() == mx.cpu:
        generation_streams_on_cpu(monkeypatch)
    engine._install_apc_manager_stash()
    ran = []
    real_call = type(lm).__call__

    def call(self, *a, **kw):
        x = kw.get("inputs_embeds")
        if x is None and a:
            x = a[0]
        if x is not None and x.ndim >= 2 and x.shape[1] > 1:
            ran.append(int(x.shape[1]))
        return real_call(self, *a, **kw)

    monkeypatch.setattr(type(lm), "__call__", call)
    proc = SimpleNamespace(tokenizer=SimpleNamespace(
        stopping_criteria=StoppingCriteria([], None)))
    gen = ar.BatchGenerator(lm, proc, max_tokens=N, apc_manager=manager,
                            sampler=lambda x: mx.argmax(x, axis=-1))
    if width is not None:
        gen._kq_ckpt_tier = False
        gen.prefill_batch_size = width
    toks = {}
    try:
        # The server's text request salt (0), not a hash of the embeddings:
        # a later turn's longer prompt finds the earlier turn's entry.
        uids = gen.insert(prompts, [N] * len(prompts), prompt_kwargs=[
            {"inputs_embeds": lm.input_embeds(mx.array([p])),
             "_apc_semantic_hash": 0} for p in prompts])
        while gen.has_work:
            _, responses = gen.next()
            for r in responses:
                if r.uid in uids:
                    toks.setdefault(r.uid, []).append(int(r.token))
    finally:
        gen.close()
        monkeypatch.setattr(type(lm), "__call__", real_call)
    return sum(ran), [toks.get(u, []) for u in uids]


def _manager():
    from gmlx.cache.apc_manager import GmlxAPCManager

    return GmlxAPCManager(num_blocks=64, block_size=16)


def test_a_lone_warm_request_prefills_only_its_suffix(monkeypatch):
    lm = _lm(monkeypatch)
    prompt = np.random.default_rng(1).integers(1, 48, 80).tolist()
    manager = _manager()
    cold, _ = _serve(monkeypatch, lm, manager, [prompt])
    assert manager.stats_snapshot()["exact_stores"] > 0
    warm, out = _serve(monkeypatch, lm, manager, [prompt])
    snap = manager.stats_snapshot()
    assert snap["exact_hits"] == 1 and snap["hits_dropped"] == 0
    assert cold >= len(prompt) - 1
    assert 0 < warm < len(prompt) - 32
    assert len(out[0]) >= N


def test_hits_a_batch_cannot_merge_are_counted_and_logged(monkeypatch, caplog):
    lm = _lm(monkeypatch)
    rng = np.random.default_rng(2)
    prompt = rng.integers(1, 48, 80).tolist()
    manager = _manager()
    other = rng.integers(1, 48, 80).tolist()
    _serve(monkeypatch, lm, manager, [prompt])
    _serve(monkeypatch, lm, manager, [other])
    before = manager.stats_snapshot()["exact_hits"]
    with caplog.at_level(logging.INFO):
        ran, out = _serve(monkeypatch, lm, manager, [prompt, other], width=2)
    snap = manager.stats_snapshot()
    hits = snap["exact_hits"] - before
    assert hits >= 1
    assert snap["hits_dropped"] == hits and snap["hit_tokens_dropped"] > 0
    assert ran >= len(prompt) - 1  # both rows prefill whole, side by side
    assert any("APC hit dropped" in r.getMessage() and "Unmerged" in r.getMessage()
               for r in caplog.records)
    assert all(len(t) >= N for t in out)
