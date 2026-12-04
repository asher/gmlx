"""An exact-tier APC hit for Hy4-flash with its DFly2 drafter, through the
serve's batch generator, on a tiny random target.

Hy4's layer caches refuse batching and have no merge, and the owned MTP
ladder merged its hit into batch caches: the merge gave back nothing, so
the hit was never restored and the request prefilled whole. The stock
admission looked the same request up first and logged that hit dropped.
The ladder now restores the hit's single-stream clone on the cold batch of
one row, whose caches are of the same classes, and the stock admission
leaves the request to it.
"""
from __future__ import annotations

import importlib
import logging
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from helpers import generation_streams_on_cpu

N_GEN = 12
STEP = 8
BLOCK = 16
PROMPT_LEN = 45
# The exact tier stores and restores the prompt less the manager's guard
# of 16 tokens. The cold turn's prefill stops there to store it, so both
# turns prefill the rest as one chunk, up to the token the decode takes.
PREFIX = PROMPT_LEN - 16


@pytest.fixture(autouse=True)
def _on_cpu(monkeypatch):
    # Exact fp32, the generators' and the rounds' streams too.
    generation_streams_on_cpu(monkeypatch)
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


def _serve(monkeypatch):
    """The loader's and the serve's installs, as the serve runs them."""
    from gmlx.cache.apc_pooling import (
        install_batched_cachelist_admission,
        install_pooling_apc_support,
    )
    from gmlx.spec import engine
    from gmlx.spec.admission import install_continuous_batch_admission
    from gmlx.spec.engine import install_owned_spec_engine
    from gmlx.spec.mtp_prefill import install_full_prompt_mtp_prefill

    for v in ("GMLX_DECODE_BATCH", "GMLX_BATCHED_CACHELIST_ADMISSION",
              "GMLX_MTP_PREEMPT", "GMLX_MTP_RESUME", "GMLX_MTP_WIDTH_CAP",
              "MLX_VLM_GGUF_SPEC_WIDTH_CAP"):
        monkeypatch.delenv(v, raising=False)
    install_full_prompt_mtp_prefill()
    install_owned_spec_engine()
    install_continuous_batch_admission()
    install_pooling_apc_support()
    engine._install_apc_manager_stash()
    install_batched_cachelist_admission()


def _arm(prompt):
    """The target and a drafter that drafts the plain greedy tokens but at
    a few steps, so rounds accept in part and whole."""
    import test_hy_v4_flash_dfly2 as t
    from gmlx.spec.mtp_load import _stamp_mtp_width_cap

    lm = t._lm(seed=t.GREEDY_SEED)
    target = t._target(lm)
    drafter = t._drafter(lm.args, cls=t._OracleDrafter)
    drafter._script, _ = t._greedy_reference(lm, mx.array([prompt]), N_GEN)
    drafter._prompt_len = len(prompt)
    drafter._miss = frozenset({2, 7})
    drafter.bind(target)
    _stamp_mtp_width_cap(drafter, "hy_v4_flash", target=target,
                         hard_limit=1, log=lambda *x: None)
    return lm, target, drafter


def _latents(cache):
    """Each layer's latent cache, the HyV4FlashKVCache of its own prefill."""
    from gmlx.models.hy_v4_flash.model import split_cache

    return [split_cache(c)[0] for c in cache]


def _turn(monkeypatch, arm, manager, prompt):
    """One request through the serve's batch generator with the drafter,
    the first level of the prefix cache emptied, so a hit is the shared
    cache's: its tokens, each block the drafter's model drafts and each
    accept length, and each prefill forward as (its latent caches'
    classes, offsets, and keys up to the offset after it)."""
    import gmlx.spec.speculative as spec
    from gmlx._vendor.mlx_vlm.utils import StoppingCriteria
    from gmlx.models.hy_v4_flash.dfly2 import HyV4FlashDFly2Drafter

    lm, target, drafter = arm
    for m in (lm, target):
        if hasattr(m, "_spec_prefix_cache"):
            del m._spec_prefix_cache
    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    forwards, drafts, accepts = [], [], []
    record = spec._record_speculative_round

    def rspy(draft_model, accepted, draft_count):
        accepts.append(accepted)
        return record(draft_model, accepted, draft_count)
    call = type(lm).__call__

    def spy(self, x, *args, **kw):
        out = call(self, x, *args, **kw)
        cache = kw.get("cache")
        if (self is lm and x is not None and x.shape[1] > 1 and cache
                and not drafts):
            lat = _latents(cache)
            forwards.append((
                [type(c).__name__ for c in lat],
                [int(c.offset) for c in lat],
                [np.array(c.keys[..., :int(c.offset), :]) for c in lat]))
        return out

    draft = HyV4FlashDFly2Drafter.draft_block

    def dspy(self, *args, **kw):
        out = draft(self, *args, **kw)
        drafts.append(out)
        return out

    monkeypatch.setattr(type(lm), "__call__", spy)
    monkeypatch.setattr(HyV4FlashDFly2Drafter, "draft_block", dspy)
    monkeypatch.setattr(spec, "_record_speculative_round", rspy)
    proc = SimpleNamespace(tokenizer=SimpleNamespace(
        stopping_criteria=StoppingCriteria([], None)))
    gen = ar.BatchGenerator(target, proc,
                            sampler=lambda x: mx.argmax(x, axis=-1),
                            draft_model=drafter, draft_kind="mtp",
                            greedy_sampling=True, max_tokens=N_GEN,
                            prefill_step_size=STEP, apc_manager=manager)
    toks = []
    try:
        emb = target.get_input_embeddings(
            input_ids=mx.array([prompt])).inputs_embeds
        # The server's text request salt (0), not a hash of the embeddings.
        uid, = gen.insert([prompt], [N_GEN], prompt_kwargs=[
            {"inputs_embeds": emb, "_apc_semantic_hash": 0}])
        while gen.has_work:
            for r in gen.next()[1]:
                if r.uid == uid and r.token is not None:
                    toks.append(int(r.token))
    finally:
        gen.close()
        monkeypatch.setattr(type(lm), "__call__", call)
        monkeypatch.setattr(HyV4FlashDFly2Drafter, "draft_block", draft)
        monkeypatch.setattr(spec, "_record_speculative_round", record)
    return SimpleNamespace(
        toks=toks, drafts=[np.array(d).tolist() for d in drafts],
        accepts=accepts, forwards=forwards)


def _manager():
    from gmlx.cache.apc_manager import GmlxAPCManager

    return GmlxAPCManager(num_blocks=64, block_size=BLOCK)


def _two_turns(monkeypatch, caplog):
    _serve(monkeypatch)
    prompt = np.random.default_rng(4).integers(3, 30, PROMPT_LEN).tolist()
    arm = _arm(prompt)
    manager = _manager()
    cold = _turn(monkeypatch, arm, manager, prompt)
    before = manager.stats_snapshot()
    with caplog.at_level(logging.INFO):
        warm = _turn(monkeypatch, arm, manager, prompt)
    return arm, cold, warm, before, manager.stats_snapshot()


def _hits(caplog):
    return [r.getMessage() for r in caplog.records
            if "APC L1 hit" in r.getMessage()]


def test_an_exact_hit_restores_the_single_stream_caches(monkeypatch, caplog):
    # Without the fix the merge gave back nothing: no hit, and the warm
    # turn prefilled from the first token.
    arm, cold, warm, _, _ = _two_turns(monkeypatch, caplog)
    own = [type(c).__name__ for c in _latents(arm[0].make_cache())]
    hits = _hits(caplog)
    assert hits == [f"APC L1 hit: prefix={PREFIX} "
                    f"suffix={PROMPT_LEN - PREFIX} tier=exact"], hits
    assert all(f[0] == own for f in cold.forwards + warm.forwards), (
        own, [f[0] for f in warm.forwards])
    assert "HyV4FlashKVCache" in own


def test_a_warm_turn_counts_and_logs_no_dropped_hit(monkeypatch, caplog):
    # Without the fix the stock admission looked the request up, could not
    # merge the hit into batch caches, and counted and logged it dropped.
    _, _, _, before, after = _two_turns(monkeypatch, caplog)
    assert after["hits_dropped"] == before["hits_dropped"] == 0
    assert after["hit_tokens_dropped"] == 0
    assert not [r for r in caplog.records
                if "APC hit dropped" in r.getMessage()]
    assert after["exact_hits"] == before["exact_hits"] + 1


def test_a_warm_turn_decodes_as_the_cold_turn_does(monkeypatch, caplog):
    _, cold, warm, _, _ = _two_turns(monkeypatch, caplog)
    assert _hits(caplog)
    # Both turns' prefill chunks end at the same tokens past the prefix.
    ends = [f[1][0] for f in cold.forwards]
    first = warm.forwards[0]
    assert PREFIX in ends
    assert [f[1][0] for f in warm.forwards] == [e for e in ends
                                                if e > PREFIX]
    # The restored clone grows in place at the first suffix write: its
    # offset moves past the prefix, and the keys it reads past the prefix
    # are the cold turn's.
    ref = cold.forwards[ends.index(first[1][0])]
    assert first[1] == ref[1] and first[1][0] == PROMPT_LEN - 1
    for got, want in zip(first[2], ref[2]):
        assert got.shape == want.shape
        np.testing.assert_array_equal(got, want)
    assert len(cold.toks) == N_GEN
    assert len(set(cold.accepts)) > 1, cold.accepts
    assert warm.toks == cold.toks
    assert warm.drafts == cold.drafts
    assert warm.accepts == cold.accepts


def _flint():
    from test_flint import Model, _randomize, _tiny_args

    return _randomize(Model(_tiny_args()), seed=7)


@pytest.mark.parametrize("target,kind,want", [
    ("hy_v4_flash", "mtp", True),
    ("hy_v4_flash", None, False),
    ("flint", "mtp", False),
])
def test_only_a_lone_spec_request_on_caches_that_refuse_batching_skips_the_stock_lookup(
        monkeypatch, target, kind, want):
    # A target whose caches batch keeps the stock admission's exact tier.
    import test_hy_v4_flash_dfly2 as t

    _serve(monkeypatch)
    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    model = t._lm() if target == "hy_v4_flash" else _flint()
    gen = SimpleNamespace(model=model, draft_kind=kind,
                          draft_model=object() if kind else None)
    seq = (0, [1, 2, 3], 4, {}, None, None)
    assert ar.BatchGenerator._kq_owned_ladder_restores(gen, [seq]) is want
    if want:
        assert not ar.BatchGenerator._kq_owned_ladder_restores(
            gen, [seq, seq])
