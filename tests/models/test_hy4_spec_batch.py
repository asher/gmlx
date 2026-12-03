"""Hy4 and Hy4-flash speculation beside a decode batch, on tiny random
targets: a second request that joins a speculating one, or arrives with
it, decodes beside it armless, and the row left once the other finishes
arms its drafter again. The DFly2 tap read a batch cache's offset as one
int, and the resume ran a verify of several tokens on a decode batch of
one row, which takes one token a row. Each request's tokens are its
plain greedy tokens alone, up to a step whose top two logits sit within
the tie tolerance (the verify forward and the decode step round
differently there).

A batch drained to one row re-lays its cache as the caches of one
sequence (``one_row_cache``): the row's keys, window, pools, token history
and image walk as its own, so a verify of several tokens reads what it
reads after the row's own prefill."""
from __future__ import annotations

import importlib
import random
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

GREEDY_TIE_TOL = 1e-2


@pytest.fixture(autouse=True)
def _on_cpu(monkeypatch):
    # Exact fp32. The rounds run on the engine's stream and the batch
    # generator's prefill and plain steps on its own, which the modules
    # made on the default device when they were imported (the GPU).
    import gmlx.spec.speculative as spec
    from gmlx._vendor.mlx_vlm.generate import ar

    monkeypatch.setattr(spec, "generation_stream", mx.cpu)
    monkeypatch.setattr(ar, "generation_stream", mx.cpu)
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


# --- targets and drafters ---------------------------------------------------

def _flash_dfly2():
    import test_hy_v4_flash_dfly2 as t

    lm = t._lm(seed=t.GREEDY_SEED)
    return lm, t._target(lm), t._drafter(lm.args), "hy_v4_flash", 1


def _flash_mtp():
    import test_hy_v4_flash_mtp as t

    lm = t._lm()
    return lm, t._target(lm), t._drafter(lm.args), "hy_v4_flash", None


def _hy4_dfly2():
    import test_hy_v4_dfly2 as t

    lm = t._lm(seed=t.GREEDY_SEED)
    return lm, t._target(lm), t._drafter(lm.args), "hy_v4", 1


ARCHS = {"hy_v4_flash_dfly2": _flash_dfly2, "hy_v4_flash_mtp": _flash_mtp,
         "hy_v4_dfly2": _hy4_dfly2}


def _plain(lm, prompt, n):
    """Greedy tokens alone and each step's top-2 margin."""
    cache = lm.make_cache()
    i, out = 0, None
    while i < len(prompt):
        out = lm(mx.array([prompt[i:i + 8]]), cache=cache)
        i += 8
    toks, gaps = [], []
    logits = out.logits[0, -1]
    for _ in range(n):
        srt = mx.sort(logits)
        toks.append(int(mx.argmax(logits).item()))
        gaps.append(float((srt[-1] - srt[-2]).item()))
        logits = lm(mx.array([[toks[-1]]]), cache=cache).logits[0, -1]
    return toks, gaps


def _same_up_to_a_tie(got, want, gaps):
    """``got`` is ``want``, or leaves it first at a near tie."""
    for i, (g, w) in enumerate(zip(got, want)):
        if g != w:
            assert gaps[i] < GREEDY_TIE_TOL, (i, gaps[i], got, want)
            return
    assert len(got) == len(want), (got, want)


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


def _requests(monkeypatch, arch, prompts, ns, join_at):
    """Each request's tokens through the serve's batch generator with the
    drafter, the second arriving once the first has ``join_at`` tokens
    out (0: with it); the widest decode batch; and whether a draft ran
    after the last forward of two rows."""
    import gmlx.spec.speculative as spec
    from gmlx._vendor.mlx_vlm.utils import StoppingCriteria
    from gmlx.spec.mtp_load import _stamp_mtp_width_cap

    _serve(monkeypatch)
    # A row resumes speculation with this much budget left; the tiny
    # requests are shorter than the serve's 32.
    monkeypatch.setattr(spec, "_RESUME_MIN_REMAINING", 4)
    lm, target, drafter, family, hard = ARCHS[arch]()
    if callable(getattr(drafter, "bind", None)):
        drafter.bind(target)
    else:
        drafter.reset(target)
    _stamp_mtp_width_cap(drafter, family, target=target, hard_limit=hard,
                         log=lambda *x: None)
    events = []
    call = type(lm).__call__

    def spy(self, x, *args, **kw):
        if self is lm and x is not None:
            events.append(("fwd", int(x.shape[0])))
        return call(self, x, *args, **kw)

    monkeypatch.setattr(type(lm), "__call__", spy)
    draft = type(drafter).draft_block

    def dspy(self, *args, **kw):
        events.append(("draft",))
        return draft(self, *args, **kw)

    monkeypatch.setattr(type(drafter), "draft_block", dspy)
    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    proc = SimpleNamespace(tokenizer=SimpleNamespace(
        stopping_criteria=StoppingCriteria([], None)))
    gen = ar.BatchGenerator(target, proc,
                            sampler=lambda x: mx.argmax(x, axis=-1),
                            draft_model=drafter, draft_kind="mtp",
                            greedy_sampling=True, max_tokens=max(ns),
                            prefill_step_size=8)
    uids, out, widest = [], {}, 0

    def insert(i):
        emb = target.get_input_embeddings(
            input_ids=mx.array([prompts[i]])).inputs_embeds
        uids.extend(gen.insert([prompts[i]], [ns[i]],
                               prompt_kwargs=[{"inputs_embeds": emb}]))
    try:
        for i in ([0] if join_at else range(len(prompts))):
            insert(i)
        while gen.has_work:
            for r in gen.next()[1]:
                if r.token is not None:
                    out.setdefault(r.uid, []).append(int(r.token))
            g = gen._generation_batch
            if g is not None:
                widest = max(widest, len(getattr(g, "uids", []) or []))
            if (join_at and len(uids) == 1
                    and len(out.get(uids[0], [])) >= join_at):
                insert(1)
    finally:
        gen.close()
    two = [k for k, e in enumerate(events) if e[0] == "fwd" and e[1] == 2]
    resumed = bool(two) and any(e[0] == "draft" for e in events[two[-1]:])
    return [out.get(u, [])[:n] for u, n in zip(uids, ns)], widest, resumed, lm


def _prompts(vocab, first, second, seed=5):
    rng = random.Random(seed)
    hi = min(vocab - 1, 30)
    return ([rng.randrange(3, hi) for _ in range(first)],
            [rng.randrange(3, hi) for _ in range(second)])


# (first prompt, second prompt, tokens of each): the first request's row
# is the longer at the join (no left padding) or the shorter (padded),
# and the second finishes first, so the first resumes.
_SHAPES = {"first-longer": (21, 13, (24, 10)),
           "first-padded": (5, 13, (24, 10))}


@pytest.mark.parametrize("shape", sorted(_SHAPES))
@pytest.mark.parametrize("join_at", [3, 0], ids=["join", "together"])
@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_a_request_beside_a_speculating_one_decodes_and_the_survivor_resumes(
        monkeypatch, arch, join_at, shape):
    # Without the fixes: DFly2's tap took int() of a batch cache's
    # offset array at the first step of two rows, and Hy4-flash MTP ran
    # a verify of three tokens on the batch of one row it resumed on.
    first, second, ns = _SHAPES[shape]
    vocab = 97 if arch.startswith("hy_v4_flash") else 32
    prompts = _prompts(vocab, first, second)
    texts, widest, resumed, lm = _requests(
        monkeypatch, arch, list(prompts), ns, join_at)
    assert widest == 2
    assert resumed
    for got, p, n in zip(texts, prompts, ns):
        want, gaps = _plain(lm, p, n)
        _same_up_to_a_tie(got, want, gaps)


# --- the re-layout ----------------------------------------------------------

def _flash_lm():
    import test_hy_v4_flash_mtp as t

    return t._lm()


def _hy4_lm():
    import test_hy_v4_dfly2 as t

    return t._lm()


def _prefill(lm, ids, cache, emb=None):
    lm(mx.array([ids]), cache=cache, inputs_embeds=emb)
    return cache


def _leaves(cache):
    out = []
    for c in cache:
        inner = getattr(c, "caches", None)
        out.extend(inner if inner is not None else [c])
    return out


@pytest.mark.parametrize("keep", [0, 1])
@pytest.mark.parametrize("family", ["hy_v4_flash", "hy_v4"])
def test_a_batch_drained_to_one_row_verifies_as_the_row_alone(family, keep):
    # The row left in a decode batch takes a verify of three tokens on its
    # re-laid cache and gives the logits of the row alone. Row 0 is the
    # longer (no left padding), row 1 the shorter. The batch step takes
    # one token a row, so a verify on the batch's own caches raised.
    from gmlx._vendor.mlx_vlm.generate.ar import _extend_cache

    lm = _flash_lm() if family == "hy_v4_flash" else _hy4_lm()
    vocab = 97 if family == "hy_v4_flash" else 32
    rng = np.random.default_rng(3)
    # Past the window (6) and the selection width (8, 4) at the join.
    prompts = ([int(t) for t in rng.integers(3, vocab - 2, 23)],
               [int(t) for t in rng.integers(3, vocab - 2, 9)])
    steps = [[int(t) for t in rng.integers(3, vocab - 2, 5)]
             for _ in prompts]
    verify = [int(t) for t in rng.integers(3, vocab - 2, 3)]

    alone = _prefill(lm, prompts[keep], lm.make_cache())
    for t in steps[keep]:
        lm(mx.array([[t]]), cache=alone)
    want = lm(mx.array([verify]), cache=alone).logits

    cache = _extend_cache(_prefill(lm, prompts[0], lm.make_cache()),
                          _prefill(lm, prompts[1], lm.make_cache()))
    for i in range(len(steps[0])):
        lm(mx.array([[steps[0][i]], [steps[1][i]]]), cache=cache)
    keep_rows = mx.array([keep], dtype=mx.int32)
    for c in cache:
        c.filter(keep_rows)
    lm.one_row_cache(cache)
    assert ([type(c) for c in _leaves(cache)]
            == [type(c) for c in _leaves(lm.make_cache())])
    got = lm(mx.array([verify]), cache=cache).logits
    assert mx.allclose(got, want, atol=1e-5, rtol=1e-5).item()


@pytest.mark.parametrize("image_first", [True, False])
def test_a_row_past_an_image_relays_its_walk(image_first):
    # The image row of a batch drained to it keeps its walk: its verify of
    # three tokens reads the rope positions it reads alone.
    from gmlx._vendor.mlx_vlm.generate.ar import _extend_cache
    from gmlx.models.hy_v4_flash import positions as rp
    from test_hy_v4_flash_vl import PAD, _container, _prompt

    model = _container()
    lm = model.language_model
    rows, cols = 3, 4
    img = _prompt(rows, cols, lead=5, tail=1)
    txt = [int(t) for t in np.random.default_rng(4).integers(3, PAD, 11)]
    mx.random.seed(1)
    pv = mx.random.normal((2 * rows * 2 * cols, 3 * 2 * 2))
    emb = model.get_input_embeddings(
        mx.array([img]), pv,
        image_patch_grid=[[2 * rows, 2 * cols]]).inputs_embeds
    mx.eval(emb)
    steps = [(7 * i + 3) % 80 + 3 for i in range(4)]
    other = [(5 * i + 11) % 80 + 3 for i in range(4)]
    verify = [17, 41, 8]

    alone = _prefill(lm, img, model.make_cache(), emb)
    for t in steps:
        lm(mx.array([[t]]), cache=alone)
    want = lm(mx.array([verify]), cache=alone).logits

    pair = [(img, emb, steps), (txt, None, other)]
    if not image_first:
        pair.reverse()
    cache = _extend_cache(_prefill(lm, pair[0][0], model.make_cache(),
                                   pair[0][1]),
                          _prefill(lm, pair[1][0], model.make_cache(),
                                   pair[1][1]))
    for i in range(len(steps)):
        lm(mx.array([[pair[0][2][i]], [pair[1][2][i]]]), cache=cache)
    keep = mx.array([0 if image_first else 1], dtype=mx.int32)
    for c in cache:
        c.filter(keep)
    lm.one_row_cache(cache)
    assert rp.active(lm.model._history_slot(cache))
    got = lm(mx.array([verify]), cache=cache).logits
    assert mx.allclose(got, want, atol=1e-5, rtol=1e-5).item()
