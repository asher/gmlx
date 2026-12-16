"""GMLX_SPEC_VERIFY_ONE_SUBMIT: the verify graph carries its command buffer
boundaries and one async_eval submits it under lifted caps. Tokens, target
cache, drafter ring and RNG are those of the stock caps, through full rounds
and a stop inside a round, alone and with the early draft."""

import mlx.core as mx
import pytest

import gmlx.spec.verify_submit as vs

from test_dflash2_drafter import SEED
from test_early_draft import _plain_rounds, _run, _same  # noqa: F401

kq = pytest.importorskip("mlx_kquant")
# The context the round loop enters, before a test wraps it.
_NOW = vs.now

pytestmark = pytest.mark.skipif(
    not hasattr(kq, "cb_commit_mark") or mx.default_device() != mx.gpu,
    reason="kq build without cb_commit_mark, or no Metal")


def _one(monkeypatch, on, early=False, **kw):
    """A round loop walk on the tiny qwen3_5 target. Its module is given the
    hook slot so the lever engages; its layers never call the hook, so this
    covers the submit under lifted caps (the whole verify in one buffer).
    The marks are covered on the qwen4_exp model below."""
    import sys
    from test_dflash2_drafter import _target
    mod = sys.modules[type(_target()).__module__]
    monkeypatch.setattr(mod, "_VERIFY_LAYER_HOOK", None, raising=False)
    monkeypatch.setattr(vs, "_ON", on)
    monkeypatch.setattr(vs, "_MARKS", frozenset({1, 2}))
    return _run(monkeypatch, early, **kw)


def _sampler():
    mx.random.seed(SEED)
    return lambda logits: mx.random.categorical(logits * 1.0)


@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("sampled", [False, True])
def test_same_tokens_and_state(monkeypatch, early, sampled):
    caps = kq.get_cb_caps()
    want = _one(monkeypatch, False, early,
                sampler=_sampler() if sampled else None)
    subs = vs._state["submits"]
    got = _one(monkeypatch, True, early,
               sampler=_sampler() if sampled else None)
    _same(want, got)
    assert vs._state["submits"] > subs         # one submit per verify
    assert kq.get_cb_caps() == caps            # caps put back


@pytest.mark.parametrize("fused", [False, True])
def test_marks_on_the_qwen4_exp_verify(monkeypatch, fused):
    """The layer hook puts the marks in a qwen4_exp verify; hiddens and cache
    states equal the unmarked ones, plain and with the fused records."""
    import numpy as np
    import gmlx.models.qwen4_exp.model as q4
    from test_qwen4exp_gdn_verify_v2 import _lm
    if fused and not hasattr(kq, "fuse_graph"):
        pytest.skip("kq build without fuse_graph")
    monkeypatch.setattr(q4, "_VERIFY_BLOCKED", False)
    monkeypatch.setattr(q4, "_VERIFY_FUSED_QSA", True)
    monkeypatch.setattr(q4, "_VERIFY_FUSED", fused)
    monkeypatch.setattr(vs, "_ON", True)
    monkeypatch.setattr(vs, "_MARKS", frozenset({1, 2}))
    kq.env_cache(fused)
    caps = kq.get_cb_caps()
    rounds = [(4, 4)] * 4 + [(4, 2)] * 3 + [(3, 3), (3, 1), (4, 4)]

    def walk(marked):
        lm, args = _lm(True)
        assert vs.enabled(lm)
        mx.random.seed(5)
        cache = lm.make_cache()
        mx.eval(lm(mx.random.randint(0, args.vocab_size, (1, 9)),
                   cache=cache).logits)
        out = []
        for S, kept in rounds:
            block = mx.random.randint(0, args.vocab_size, (1, S))
            if marked:
                with vs.marks(lm):
                    hid, _, sink = lm.speculative_verify_hidden(block, cache)
                assert q4._VERIFY_LAYER_HOOK is None
                vs.submit(hid)
            else:
                hid, _, sink = lm.speculative_verify_hidden(block, cache)
            lm.rollback_speculative_cache(cache, sink, kept - 1, S)
            mx.eval(hid, [c.state for c in cache])
            out.append(np.array(hid.astype(mx.float32)))
        out.extend(np.array(a.astype(mx.float32))
                   for c in cache for a in c.state if isinstance(a, mx.array))
        return out

    try:
        want = walk(False)
        made, n = vs._state["made"], kq.cb_commit_marks()
        got = walk(True)
    finally:
        kq.env_cache(False)
    assert vs._state["made"] - made == 2 * len(rounds)
    assert kq.cb_commit_marks() - n == 2 * len(rounds)
    assert kq.get_cb_caps() == caps
    assert len(want) == len(got)
    for x, y in zip(want, got):
        assert x.shape == y.shape and np.array_equal(x, y)


@pytest.mark.parametrize("family", ["hy_v4", "hy_v4_flash"])
def test_marks_on_the_hy4_verify(monkeypatch, family):
    """The layer hook puts the marks in a Hy4 or Hy4-flash verify, ahead
    of the first layer and of a layer that reads the last one's pending
    output; hiddens and cache states equal the unmarked ones."""
    import importlib

    import numpy as np
    from mlx.utils import tree_flatten

    hf = importlib.import_module(f"gmlx.models.{family}.model")
    _lm = importlib.import_module(f"test_{family}_dfly2")._lm
    monkeypatch.setattr(vs, "_ON", True)
    monkeypatch.setattr(vs, "_MARKS", frozenset({0, 2}))
    caps = kq.get_cb_caps()
    widths = (6, 3, 2, 6, 1)

    def walk(marked):
        lm = _lm()
        # The slot is taken only where the drafter asks for it.
        assert vs.enabled(lm, True) and not vs.enabled(lm)
        mx.random.seed(5)
        cache = lm.make_cache()
        vocab = lm.args.vocab_size
        mx.eval(lm(mx.random.randint(0, vocab, (1, 9)), cache=cache).logits)
        out = []
        for S in widths:
            block = mx.random.randint(0, vocab, (1, S))
            if marked:
                with vs.marks(lm):
                    hid = lm(block, cache=cache,
                             return_hidden=True).hidden_states[-1]
                assert hf._VERIFY_LAYER_HOOK is None
                vs.submit(hid)
            else:
                hid = lm(block, cache=cache,
                         return_hidden=True).hidden_states[-1]
            mx.eval(hid, [c.state for c in cache])
            out.append(np.array(hid.astype(mx.float32)))
        out.extend(np.array(a.astype(mx.float32))
                   for _, a in tree_flatten([c.state for c in cache])
                   if isinstance(a, mx.array))
        return out

    want = walk(False)
    made, n = vs._state["made"], kq.cb_commit_marks()
    got = walk(True)
    assert vs._state["made"] - made == 2 * len(widths)
    assert kq.cb_commit_marks() - n == 2 * len(widths)
    assert kq.get_cb_caps() == caps
    assert len(want) == len(got)
    for x, y in zip(want, got):
        assert x.shape == y.shape and np.array_equal(x, y)


@pytest.mark.parametrize("stop", [1, 2, 4, 7])
@pytest.mark.parametrize("early", [False, True])
def test_a_stop_inside_a_round(monkeypatch, stop, early):
    want = _one(monkeypatch, False, False, stop_after=stop)
    got = _one(monkeypatch, True, early, stop_after=stop)
    _same(want, got)


def test_a_job_hold_keeps_the_stock_caps(monkeypatch):
    from gmlx.serve import cb_phase
    caps = kq.get_cb_caps()
    seen = []
    for name in ("set_cb_caps", "set_thread_cb_caps"):
        real = getattr(kq, name)
        monkeypatch.setattr(
            vs._kq(), name,
            lambda *a, real=real: (seen.append(a), real(*a))[1])
    monkeypatch.setattr(cb_phase._tl, "holds", 1)
    want = _one(monkeypatch, False)
    plain = vs._state["plain"]
    got = _one(monkeypatch, True)
    _same(want, got)
    assert vs._state["plain"] > plain and not seen
    assert kq.get_cb_caps() == caps


def test_the_lever_is_on_by_default_and_needs_the_slot(monkeypatch):
    import os
    assert os.environ.get("GMLX_SPEC_VERIFY_ONE_SUBMIT") is None and vs._ON

    class NoSlot:
        pass

    assert not vs.enabled(NoSlot())
    assert vs._parse_marks("1, 12,x,") == frozenset({1, 12})


def test_the_marks_are_the_switch_s_then_the_drafter_s(monkeypatch):
    monkeypatch.setattr(vs, "_MARKS", None)
    assert vs.marks_for() == frozenset({1, 12})
    assert vs.marks_for(frozenset({1, 2, 4})) == frozenset({1, 2, 4})
    monkeypatch.setattr(vs, "_MARKS", frozenset({3}))
    assert vs.marks_for(frozenset({1, 2, 4})) == frozenset({3})


def test_the_round_submits_resolve_per_model_and_drafter(monkeypatch):
    """With the switches unset, the Hy4 and Hy4-flash DFly2 drafters put
    the verify in one submission at their marks, with the draft and the
    block drafted behind that verify as one buffer each. Hy4-flash's
    verify waits for the row cut; Hy4's goes ahead of it as before (2 on
    the confidence cut, else 1 with the one submission). Every other
    pairing resolves as before: Hy4-flash or Hy4 with a drafter that does
    not ask, qwen4_exp with a drafter without levers. The two DFly2
    drafters also stream their verify (GMLX_SPEC_VERIFY_STREAM); 1 streams
    it on every model that goes as one submission, and those are the
    models listed here; 0 streams none."""
    import pathlib

    import gmlx
    import gmlx.spec.speculative as sp
    from test_hy_v4_dfly2 import _drafter as hy4_drafter
    from test_hy_v4_dfly2 import _lm as hy4_lm
    from test_hy_v4_flash_dfly2 import _drafter as flash_drafter
    from test_hy_v4_flash_dfly2 import _lm as flash_lm
    from test_qwen4exp_gdn_verify_v2 import _lm as q4_lm

    # The model modules with the verify's layer hook: a new one is pinned
    # below before it goes in one submission.
    models = pathlib.Path(gmlx.__file__).parent / "models"
    slots = sorted(p.parent.name for p in models.glob("*/model.py")
                   if "\n_VERIFY_LAYER_HOOK = None" in p.read_text())
    assert slots == ["deepseek_v41", "hy_v4", "hy_v4_flash", "qwen4_exp"]

    monkeypatch.setattr(vs, "_ON", True)
    monkeypatch.setattr(vs, "_MARKS", None)
    for name in ("_VERIFY_AHEAD", "_DRAFT_ONE_BUFFER", "_BEHIND_ONE_BUFFER",
                 "_VERIFY_STREAM"):
        monkeypatch.setattr(sp, name, -1)
    monkeypatch.setattr(sp, "_ROUND_GATE", 0.0)

    def resolve(lm, drafter):
        one, marks, ahead = sp._verify_submit_settings(lm, drafter)
        levers = getattr(drafter, "round_levers", frozenset())
        return ((one, marks, ahead) + sp._draft_submits(levers, one)
                + (sp._verify_stream(levers, one),))

    class Plain:
        pass

    flash = flash_lm()
    assert resolve(flash, flash_drafter(flash.args)) == (
        True, frozenset({1, 2, 4, 8, 16, 32}), 0, True, True, True)
    # With a confidence cut (full Hy4's ahead_draft, which alone resolves
    # to 2), the drafter's verify_ahead 0 still holds the verify for the
    # cut. The Hy4-flash drafter loads no confidence head today.
    from gmlx.models.hy_v4_flash.dfly2 import HyV4FlashDFly2Drafter

    conf = type("Conf", (HyV4FlashDFly2Drafter,), {"draft_rows_cost": True})
    drafter = flash_drafter(flash.args, cls=conf)
    assert "ahead_draft" in drafter.round_levers
    assert resolve(flash, drafter) == (
        True, frozenset({1, 2, 4, 8, 16, 32}), 0, True, True, True)
    assert resolve(flash, Plain()) == (
        False, frozenset({1, 12}), 0, False, False, False)
    hy4 = hy4_lm()
    drafter = hy4_drafter(hy4.args)
    assert "ahead_draft" not in drafter.round_levers
    hy4_marks = frozenset({1, 2, 4, 8, 16, 32, 64})
    assert resolve(hy4, drafter) == (True, hy4_marks, 1, True, True, True)
    from gmlx.models.hy_v4.dfly2 import HyV4DFly2Drafter

    conf = type("Conf", (HyV4DFly2Drafter,), {"draft_rows_cost": True})
    drafter = hy4_drafter(hy4.args, cls=conf)
    assert "ahead_draft" in drafter.round_levers
    assert resolve(hy4, drafter) == (True, hy4_marks, 2, True, True, True)
    assert resolve(hy4, Plain()) == (
        False, frozenset({1, 12}), 0, False, False, False)
    q4, _ = q4_lm(True)
    assert resolve(q4, Plain()) == (
        True, frozenset({1, 12}), 1, False, False, False)
    from test_deepseek_v41_dspark import _drafter_cfg, _target_args
    from gmlx.models.deepseek_v41.dspark import DeepseekV41DSparkDrafter
    from gmlx.models.deepseek_v41.mtp import DeepseekV41SpecLM

    v41_args = _target_args()
    v41_lm = DeepseekV41SpecLM(v41_args)
    v41_drf = DeepseekV41DSparkDrafter(_drafter_cfg(v41_args))
    assert resolve(v41_lm, v41_drf) == (
        True, frozenset({1, 2, 4, 8, 16, 32}), 1, True, True, True)
    assert resolve(v41_lm, Plain()) == (
        False, frozenset({1, 12}), 0, False, False, False)

    pairs = [(flash, flash_drafter(flash.args)), (hy4, hy4_drafter(hy4.args)),
             (v41_lm, v41_drf), (q4, Plain()), (flash, Plain()), (hy4, Plain()),
             (v41_lm, Plain())]
    for value, want in (("1", [True, True, True, True, False, False, False]),
                        ("0", [False] * 7)):
        monkeypatch.setattr(sp, "_VERIFY_STREAM", int(value))
        assert [resolve(lm, d)[-1] for lm, d in pairs] == want, value


def test_overlapping_marks_put_the_hook_back(monkeypatch):
    # Two engines of one model module build verifies on two threads at
    # once: the hook stays while either builds and goes when both are out.
    import sys
    import types

    mod = types.ModuleType("_fake_verify_module")
    mod._VERIFY_LAYER_HOOK = None
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    lm = type("LM", (), {"__module__": mod.__name__})()
    a, b = vs.marks(lm), vs.marks(lm)
    a.__enter__()
    hook = mod._VERIFY_LAYER_HOOK
    assert hook is not None
    b.__enter__()
    a.__exit__(None, None, None)
    assert mod._VERIFY_LAYER_HOOK is hook
    b.__exit__(None, None, None)
    assert mod._VERIFY_LAYER_HOOK is None


def _behind_run(monkeypatch, behind, floor, sampled, real, clear=None,
                settle=None):
    """Counted DFly2 rounds on the tiny Hy4-flash target behind a verify in
    one submission, the next block one buffer (``behind``) or cut into the
    stock buffers. ``real`` is cb_phase.one_buffer as imported, which the
    run wraps to note the caps each one-buffer submit of the draft ran
    under. ``clear`` (a bool) clears the cache every 8 tokens, in the next
    round with its work in flight (True) or at the round's end, starts the
    rounds with the clear a served prompt's last chunk leaves for the GPU's
    next work (gmlx.gen.deferred_clear) pending, and notes
    each round's clear booking and each clear in order: ("book", due, held,
    the cache bytes with the GPU idle, active plus cache bytes) and ("end",
    held after) around a booking, ("clear", the cache bytes before it,
    active plus cache bytes) for a clear. ``settle``: "run", after the
    first round's booking another request's prefill chunk runs the
    deferred clear (gmlx.gen.deferred_clear.run); "settled", after the
    second due booking other code clears the cache and settles it
    (deferred_clear.settled), with no clear noted. Returns the tokens,
    the drafter's lengths, the target's cache states, the round counters,
    those caps and those notes."""
    import contextlib

    import numpy as np
    from mlx.utils import tree_flatten

    import gmlx.models.hy_v4_flash.model as hf
    import gmlx.serve.cb_phase as cbp
    import gmlx.spec.speculative as sp
    from gmlx.gen import deferred_clear as dc
    from test_hy_v4_flash_dfly2 import (BLOCK, GREEDY_SEED, N_GEN,
                                        PREFILL_CHUNK, _drafter, _lm,
                                        _prompt, _sampler, _target)
    monkeypatch.setattr(hf, "_VERIFY_LAYER_HOOK", None, raising=False)
    monkeypatch.setattr(vs, "_ON", True)
    monkeypatch.setattr(vs, "_MARKS", frozenset({1, 2}))
    monkeypatch.setattr(sp, "_ACCEPT_COUNTED", True)
    monkeypatch.setattr(sp, "_BEHIND_ONE_BUFFER", -1 if behind else 0)
    # Verifies built at the last cut's width, so a cut that keeps another
    # count rebuilds under the marks (cut_miss).
    monkeypatch.setattr(sp, "_CUT_PREDICT", 1)
    stats = dict.fromkeys(sp._assume_stats, 0)
    monkeypatch.setattr(sp, "_assume_stats", stats)
    seen = []

    @contextlib.contextmanager
    def spy():
        with real():
            seen.append(tuple(kq.get_cb_caps()))
            yield

    monkeypatch.setattr(cbp, "one_buffer", spy)
    notes = []
    if clear is not None:
        book, clear_now = sp._book_clear, dc.clear_now

        def held_bytes():
            return mx.get_active_memory() + mx.get_cache_memory()

        def book_spy(held, due):
            mx.synchronize(sp.generation_stream)
            mx.synchronize()
            notes.append(("book", due, held is not None,
                          mx.get_cache_memory(), held_bytes()))
            out = book(held, due)
            notes.append(("end", out is not None))
            if settle == "run" and sum(n[0] == "end" for n in notes) == 1:
                dc.run()
            elif settle == "settled" and due and sum(
                    n[0] == "book" and n[1] for n in notes) == 2:
                mx.clear_cache()
                dc.settled()
            return out

        monkeypatch.setattr(sp, "_CLEAR_TOKENS", 8)
        # On is the default; GMLX_SPEC_CLEAR_IN_FLIGHT=0 turns it off.
        monkeypatch.setattr(sp, "_CLEAR_IN_FLIGHT", None)
        if clear:
            monkeypatch.delenv("GMLX_SPEC_CLEAR_IN_FLIGHT", raising=False)
        else:
            monkeypatch.setenv("GMLX_SPEC_CLEAR_IN_FLIGHT", "0")
        monkeypatch.setattr(sp, "_KEEP_BUFFERS", False)
        monkeypatch.setattr(sp, "_book_clear", book_spy)
        monkeypatch.setattr(dc, "clear_now", lambda: (
            notes.append(("clear", mx.get_cache_memory(), held_bytes())),
            clear_now()))
    lm = _lm(seed=GREEDY_SEED)
    assert vs.enabled(lm, True)                 # the drafter asks for it
    drafter = _drafter(lm.args)
    drafter.row_floor = floor
    prompt = _prompt(lm)
    target = _target(lm)
    drafter.reset(target)
    cache = lm.make_cache()
    mx.random.seed(17)
    submits = vs._state["submits"]
    it = sp.stream_speculative(
        target, drafter, prompt, prompt_cache=cache, max_tokens=N_GEN,
        sampler=_sampler() if sampled else None, draft_block_size=BLOCK,
        prefill_chunk=PREFILL_CHUNK)
    toks = [next(it)]                           # the prefill's token
    if clear is not None:
        monkeypatch.setattr(dc, "_ENABLED", True)
        dc.at_chunk_end()
    toks.extend(it)
    assert vs._state["submits"] > submits      # the verify went in one
    states = [np.array(a.astype(mx.float32))
              for _, a in tree_flatten([c.state for c in cache])
              if isinstance(a, mx.array)]
    return (toks, list(drafter.accept_lens), list(drafter.draft_lens),
            states, stats, seen, notes)


@pytest.mark.parametrize("floor", [0.0, 0.05])
@pytest.mark.parametrize("sampled", [False, True])
def test_a_counted_block_behind_one_submit_goes_as_one_buffer(
        monkeypatch, floor, sampled):
    """Behind a verify in one submission, the counted round's next block
    goes to the GPU as one buffer (GMLX_SPEC_BEHIND_ONE_BUFFER): each such
    submit runs under the lifted caps, and the tokens, the drafter's
    lengths and the target's cache states equal those of the block cut into
    the stock buffers, greedy and sampled, at a row floor of 0 and above."""
    import numpy as np

    from gmlx.serve import cb_phase
    from test_hy_v4_flash_dfly2 import BLOCK

    caps = kq.get_cb_caps()
    real = cb_phase.one_buffer
    toks, acc, lens, want, stats, plain, _ = _behind_run(
        monkeypatch, False, floor, sampled, real)
    toks2, acc2, lens2, got, stats2, lifted, _ = _behind_run(
        monkeypatch, True, floor, sampled, real)
    assert stats["counted"] > 0 and stats2["counted"] == stats["counted"]
    # Above a floor of 0, cuts the counted round missed: their verifies
    # rebuilt under the marks. At 0 the cut keeps every row.
    assert (stats2["cut_miss"] > 0) == (floor > 0)
    assert stats2["cut_miss"] == stats["cut_miss"]
    assert min(acc) < BLOCK - 1                 # rounds with rejected rows
    # One more one-buffer submit for each counted block, every one of them
    # under the lifted caps; the plain order's first blocks take theirs in
    # both runs.
    assert len(lifted) - len(plain) == stats2["counted"]
    assert all(c == cb_phase._WHOLE for c in lifted)
    assert kq.get_cb_caps() == caps
    assert (toks2, acc2, lens2) == (toks, acc, lens)
    assert len(want) == len(got)
    for x, y in zip(want, got):
        assert x.shape == y.shape and np.array_equal(x, y)


def _stream_run(monkeypatch, family, stream, sampled):
    """Counted DFly2 rounds on the tiny Hy4 or Hy4-flash target, the
    verify in one submission at marks 1 and 2, at a row floor whose cuts
    miss, the verifies submitted at once streamed at their marks
    (GMLX_SPEC_VERIFY_STREAM) or not. Returns the tokens, the drafter's
    lengths, the target's cache states, the round counters, the stream
    flag of each verify built to be submitted at once, and the streamed
    marks."""
    import importlib

    import numpy as np
    from mlx.utils import tree_flatten

    import gmlx.spec.speculative as sp
    from test_hy_v4_flash_dfly2 import _sampler

    t = importlib.import_module(f"test_{family}_dfly2")
    model = importlib.import_module(f"gmlx.models.{family}.model")
    monkeypatch.setattr(model, "_VERIFY_LAYER_HOOK", None, raising=False)
    monkeypatch.setattr(vs, "_ON", True)
    monkeypatch.setattr(vs, "_MARKS", frozenset({1, 2}))
    monkeypatch.setattr(sp, "_ACCEPT_COUNTED", True)
    monkeypatch.setattr(sp, "_VERIFY_STREAM", 1 if stream else 0)
    stats = dict.fromkeys(sp._assume_stats, 0)
    monkeypatch.setattr(sp, "_assume_stats", stats)
    built = []
    monkeypatch.setattr(vs, "now", lambda stream=False: (
        built.append(stream), _NOW(stream))[1])
    lm = t._lm(seed=t.GREEDY_SEED)
    drafter = t._drafter(lm.args)
    drafter.row_floor = 0.05
    target = t._target(lm)
    drafter.reset(target)
    cache = lm.make_cache()
    mx.random.seed(17)
    streamed = vs._state["streamed"]
    toks = list(sp.stream_speculative(
        target, drafter, t._prompt(lm), prompt_cache=cache,
        max_tokens=t.N_GEN, sampler=_sampler() if sampled else None,
        draft_block_size=t.BLOCK, prefill_chunk=t.PREFILL_CHUNK))
    states = [np.array(a.astype(mx.float32))
              for _, a in tree_flatten([c.state for c in cache])
              if isinstance(a, mx.array)]
    return (toks, list(drafter.accept_lens), list(drafter.draft_lens),
            states, stats, built, vs._state["streamed"] - streamed)


@pytest.mark.parametrize("family", ["hy_v4", "hy_v4_flash"])
@pytest.mark.parametrize("sampled", [False, True])
def test_a_streamed_verify_keeps_the_rounds(monkeypatch, family, sampled):
    """GMLX_SPEC_VERIFY_STREAM: each verify the round submits at once (the
    rebuild after a missed cut, a round with no cut pending) goes to the
    GPU at both its marks as it is built, and no other verify does. The
    tokens, the drafter's lengths, the round counters and the target's
    cache states equal those of the verify in one submit at the end,
    greedy and sampled, on Hy4 and Hy4-flash."""
    import numpy as np

    caps = kq.get_cb_caps()
    toks, acc, lens, want, stats, built, n = _stream_run(
        monkeypatch, family, False, sampled)
    toks2, acc2, lens2, got, stats2, built2, n2 = _stream_run(
        monkeypatch, family, True, sampled)
    assert n == 0 and not any(built)
    assert len(built2) == len(built) and all(built2)
    assert n2 == 2 * len(built2) > 0
    assert stats2 == stats and stats["counted"] > 0
    assert kq.get_cb_caps() == caps
    assert (toks2, acc2, lens2) == (toks, acc, lens)
    assert len(want) == len(got)
    for x, y in zip(want, got):
        assert x.shape == y.shape and np.array_equal(x, y)


def _clear_rounds(notes):
    """The clears before the first round, and per round: due, held on
    entry, held on leaving, the idle cache bytes at its booking, the clears
    inside its booking and those after it (before the next booking, or at
    the end of the request)."""
    pre, rounds, inside = 0, [], False
    for n in notes:
        if n[0] == "book":
            rounds.append({"due": n[1], "held": n[2], "cache": n[3],
                           "inside": 0, "after": 0})
            inside = True
        elif n[0] == "end":
            rounds[-1]["out"] = n[1]
            inside = False
        elif not rounds:
            pre += 1
        else:
            rounds[-1]["inside" if inside else "after"] += 1
    return pre, rounds


@pytest.mark.parametrize("behind", [False, True])
@pytest.mark.parametrize("sampled", [False, True])
def test_a_clear_in_flight_keeps_the_count_and_the_cache_bound(
        monkeypatch, behind, sampled):
    """GMLX_SPEC_CLEAR_IN_FLIGHT: a clear booked at a round's end runs in
    the next round with that round's work on the GPU (before the block
    drafted behind the verify, in the stock buffers or as one buffer), or at
    the end of the request; the first round's, which settles the clear the
    prefill left, too. The same rounds book a clear as with the clear
    at the round's end, the run clears as often, tokens and cache states are
    the same, and neither the allocator's cache nor the memory in use plus
    the cache passes its peak with the clear at the round's end plus one
    round's working set."""
    import gc

    import numpy as np

    from gmlx.serve import cb_phase

    real = cb_phase.one_buffer
    gc.collect()
    toks, acc, lens, want, _, _, at_end = _behind_run(
        monkeypatch, behind, 0.05, sampled, real, clear=False)
    # The second run spies on the stock booking and clear, not on the
    # first run's spies, and starts with the first run's arrays freed.
    monkeypatch.undo()
    gc.collect()
    toks2, acc2, lens2, got, stats, _, in_flight = _behind_run(
        monkeypatch, behind, 0.05, sampled, real, clear=True)
    # At a row floor of 0.05 some cuts miss: those verifies are rebuilt
    # under the marks between the clear's spots.
    assert stats["cut_miss"] > 0
    assert (toks2, acc2, lens2) == (toks, acc, lens)
    for x, y in zip(want, got):
        assert x.shape == y.shape and np.array_equal(x, y)
    pre, a = _clear_rounds(at_end)
    pre2, b = _clear_rounds(in_flight)
    # The first round settles the clear the prefill left: inside its booking
    # at the round's end, held for the second round in flight.
    assert a[0]["due"] and a[0]["inside"] == 1 and not a[0]["out"]
    assert b[0]["due"] and b[0]["out"] and not b[0]["inside"]
    assert [r["due"] for r in b] == [r["due"] for r in a]
    assert sum(r["due"] for r in a) >= 2
    assert pre2 == pre
    assert (sum(r["inside"] + r["after"] for r in b)
            == sum(r["inside"] + r["after"] for r in a))
    # At the round's end: each due round clears inside its booking.
    assert all(r["inside"] == r["due"] and not r["after"] and not r["out"]
               for r in a)
    # In flight: a held clear runs once, after its round's booking or
    # inside the next one's; no round clears with none held or due.
    windows = 0
    for i, r in enumerate(b):
        held_next = i + 1 < len(b) and b[i + 1]["held"]
        assert r["after"] + int(held_next) == int(r["out"])
        assert r["inside"] == int(r["held"] or (r["due"] and not r["out"]))
        windows += bool(r["after"]) and i + 1 < len(b)
    assert windows >= 1
    # The cache's peak, read at each booking with the GPU idle and before
    # each clear. In flight, the older cache stays until the clear's spot
    # in the next round, which by then has freed part of its own working
    # set, and a buffer it took from the older cache can be larger than a
    # fresh one (MLX reuses a cached buffer up to min(2x, size + 2 pages)).
    # One round's working set: with the clear at the round's end, the round
    # after a due one starts from an empty cache, so its booking reads the
    # buffers that round freed.
    def peak(notes, at):
        return max(n[at] for n in notes if n[0] in ("book", "clear"))

    work = max(a[i + 1]["cache"] for i in range(len(a) - 1) if a[i]["due"])
    assert work > 0
    assert peak(in_flight, -2) <= peak(at_end, -2) + work, (
        peak(in_flight, -2), peak(at_end, -2), work)
    # The memory in use plus the cache at the same points, with the same
    # bound (MLX's own peak leaves the cache out).
    assert peak(in_flight, -1) <= peak(at_end, -1) + work, (
        peak(in_flight, -1), peak(at_end, -1), work)


@pytest.mark.parametrize("value", [None, "1", "0"])
def test_the_clear_in_flight_is_on_by_default_and_0_turns_it_off(
        monkeypatch, value):
    # A due clear is held for the next round unless the switch is 0, which
    # clears at the round's end.
    import gmlx.spec.speculative as sp
    from gmlx.gen import deferred_clear as dc

    monkeypatch.setattr(sp, "_CLEAR_IN_FLIGHT", None)
    if value is None:
        monkeypatch.delenv("GMLX_SPEC_CLEAR_IN_FLIGHT", raising=False)
    else:
        monkeypatch.setenv("GMLX_SPEC_CLEAR_IN_FLIGHT", value)
    cleared = []
    monkeypatch.setattr(dc, "clear_now", lambda: cleared.append(1))
    held = sp._book_clear(None, True)
    assert (held is None, len(cleared)) == (
        (True, 1) if value == "0" else (False, 0))


@pytest.mark.parametrize("settle", ["run", "settled"])
@pytest.mark.parametrize("behind", [False, True])
def test_a_held_clear_another_prefill_settled_is_dropped(monkeypatch,
                                                         behind, settle):
    """GMLX_SPEC_CLEAR_IN_FLIGHT: a clear that runs after a round's booking
    and before the round after it settles the one the round held, and the
    next round does not clear again. "run": another request's prefill chunk
    runs the deferred clear after the first round's booking, and the run
    clears as often as with the clear at the round's end, where the first
    round settled it already. "settled": other code clears the cache and
    settles it (deferred_clear.settled) after the second due booking, a
    clear the notes do not count, so the run clears once less than with
    the clear at the round's end."""
    from gmlx.serve import cb_phase

    real = cb_phase.one_buffer
    *_, at_end = _behind_run(monkeypatch, behind, 0.0, False, real,
                             clear=False, settle=settle)
    monkeypatch.undo()
    *_, in_flight = _behind_run(monkeypatch, behind, 0.0, False, real,
                                clear=True, settle=settle)
    _, a = _clear_rounds(at_end)
    _, b = _clear_rounds(in_flight)
    total_a = sum(r["inside"] + r["after"] for r in a)
    total_b = sum(r["inside"] + r["after"] for r in b)
    if settle == "run":
        assert a[0]["inside"] == 1 and not a[0]["after"]
        assert b[0]["out"] and b[0]["after"] == 1 and not b[1]["held"]
        assert total_b == total_a
        return
    k = [i for i, r in enumerate(b) if r["due"]][1]
    assert [r["due"] for r in b] == [r["due"] for r in a]
    assert a[k]["inside"] == 1 and not a[k]["after"]
    assert b[k]["out"] and not b[k]["after"]
    assert k + 1 == len(b) or not b[k + 1]["held"]
    assert total_b == total_a - 1
