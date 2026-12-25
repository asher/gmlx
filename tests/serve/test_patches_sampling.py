#!/usr/bin/env python3
"""Sampling-profile injection, MTP thinking-budget transport, XTC, and the
batch sampler - carved from test_server_patches.py. CPU-only."""
from __future__ import annotations

import importlib
import types

import pytest

pytest.importorskip("gmlx._vendor.mlx_vlm")

import gmlx.serve.patches as sp  # noqa: E402
from gmlx.serve.patches import _common as sp_common  # noqa: E402
from gmlx.serve.patches import sampling as sp_sampling  # noqa: E402
import gmlx.serve.bridge_vlm as serving  # noqa: E402
import mlx.core as mx  # noqa: E402

_APP = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
_UTILS = importlib.import_module("gmlx._vendor.mlx_vlm.utils")
_PKG = importlib.import_module("gmlx._vendor.mlx_vlm.server")

from test_server_patches import _FakeThinkTok, _spec  # noqa: E402


# 1. sampling injection (pure)
def test_inject_overrides_unset_keeps_client_set():
    args = types.SimpleNamespace(temperature=0.7, top_p=0.95, top_k=5, max_tokens=512)
    request = types.SimpleNamespace(model_fields_set={"top_k"})   # client set top_k
    spec = _spec(temperature=0.2, top_p=0.9, top_k=99, max_tokens=2048)
    sp_sampling._inject_profile_sampling(args, request, spec)
    assert args.temperature == 0.2       # injected (unset)
    assert args.top_p == 0.9             # injected (unset)
    assert args.top_k == 5               # kept (client set)
    assert args.max_tokens == 2048       # injected (unset)


def test_inject_max_tokens_alias_respects_max_output_tokens():
    args = types.SimpleNamespace(max_tokens=512)
    request = types.SimpleNamespace(model_fields_set={"max_output_tokens"})
    sp_sampling._inject_profile_sampling(args, request, _spec(max_tokens=2048))
    assert args.max_tokens == 512        # responses API set it -> not overridden


# 1b. ignore-eos: forced-length decode
def test_install_ignore_eos_suppresses_stop():
    crit = _UTILS.StoppingCriteria([7, 8])
    assert crit(7) is True               # baseline: 7 is an eos id -> stop
    sp.install_ignore_eos()
    assert crit(7) is False              # patched: EOS never stops decode
    assert crit(8) is False
    assert crit(123) is False
    sp.install_ignore_eos()              # idempotent
    assert crit(7) is False


def test_inject_noop_without_spec_or_sampling():
    args = types.SimpleNamespace(temperature=0.7)
    request = types.SimpleNamespace(model_fields_set=set())
    sp_sampling._inject_profile_sampling(args, request, None)
    sp_sampling._inject_profile_sampling(args, request, _spec())          # empty sampling
    assert args.temperature == 0.7


def test_inject_skips_unknown_arg_attr():
    args = types.SimpleNamespace(temperature=0.7)               # no top_p attr
    request = types.SimpleNamespace(model_fields_set=set())
    sp_sampling._inject_profile_sampling(args, request, _spec(top_p=0.5))
    assert not hasattr(args, "top_p")


def test_inject_thinking_budget_from_profile():
    # off by default: GenerationArguments.thinking_budget is None; a profile/model
    # value seeds it when the client didn't ask.
    args = types.SimpleNamespace(thinking_budget=None)
    request = types.SimpleNamespace(model_fields_set=set())
    sp_sampling._inject_profile_sampling(args, request, _spec(thinking_budget=1024))
    assert args.thinking_budget == 1024


def test_inject_thinking_budget_request_wins():
    args = types.SimpleNamespace(thinking_budget=256)           # client sent 256
    request = types.SimpleNamespace(model_fields_set={"thinking_budget"})
    sp_sampling._inject_profile_sampling(args, request, _spec(thinking_budget=1024))
    assert args.thinking_budget == 256                          # not clobbered


def test_inject_thinking_budget_off_by_default():
    args = types.SimpleNamespace(thinking_budget=None)
    request = types.SimpleNamespace(model_fields_set=set())
    sp_sampling._inject_profile_sampling(args, request, _spec(temperature=0.2))  # no budget
    assert args.thinking_budget is None                         # stays off


# 1c. server thinking_budget on MTP models (mtp_thinking)
from gmlx.serve.patches import mtp_thinking as sp_mtp  # noqa: E402


@pytest.fixture
def _mtp_seams():
    """Force the owned-prefill class flag on (install-order precondition) and
    snapshot the three methods mtp_thinking wraps."""
    from gmlx.spec.engine import _FULL_PREFILL_FLAG
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    cls = gen.ResponseGenerator
    had_flag = getattr(ar.PromptProcessingBatch, _FULL_PREFILL_FLAG, False)
    setattr(ar.PromptProcessingBatch, _FULL_PREFILL_FLAG, True)
    saved = (cls.generate, cls._make_thinking_budget_criteria,
             ar.PromptProcessingBatch.generate, ar.BatchGenerator._next)
    yield gen, ar
    (cls.generate, cls._make_thinking_budget_criteria,
     ar.PromptProcessingBatch.generate, ar.BatchGenerator._next) = saved
    if not had_flag:
        delattr(ar.PromptProcessingBatch, _FULL_PREFILL_FLAG)


def _mtp_self():
    return types.SimpleNamespace(
        draft_model=object(), draft_kind="mtp",
        tokenizer=_FakeThinkTok(),
        _thinking_token_ids=lambda args: (99, 100))


def _budget_args(**kw):
    base = dict(thinking_budget=6, enable_thinking=False, seed=None,
                temperature=1.0, thinking_start_token=None,
                thinking_end_token=None)
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_mtp_thinking_install_refuses_without_owned_prefill():
    from gmlx.spec.engine import _FULL_PREFILL_FLAG
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    had_flag = getattr(ar.PromptProcessingBatch, _FULL_PREFILL_FLAG, False)
    if had_flag:
        delattr(ar.PromptProcessingBatch, _FULL_PREFILL_FLAG)
    before = gen.ResponseGenerator.generate
    try:
        sp_mtp.install_mtp_thinking_budget()
        assert gen.ResponseGenerator.generate is before   # refused, unbound
    finally:
        if had_flag:
            setattr(ar.PromptProcessingBatch, _FULL_PREFILL_FLAG, True)


def test_mtp_thinking_defers_budget_only_for_mtp(_mtp_seams):
    gen, _ar = _mtp_seams
    cls = gen.ResponseGenerator
    seen = []

    def stub(self, prompt, images=None, audio=None, args=None, videos=None):
        seen.append(args.thinking_budget if args is not None else None)
        return "gen"

    cls.generate = stub
    sp_mtp.install_mtp_thinking_budget()
    args = _budget_args()
    assert cls.generate(_mtp_self(), "p", args=args) == "gen"
    assert seen[-1] is None                              # moved aside
    assert getattr(args, sp_mtp._DEFERRED_ATTR) == 6
    # A client budget on a stock drafter: untouched, so the upstream raise
    # still fires there as a backstop.
    eagle = types.SimpleNamespace(draft_model=object(), draft_kind="eagle")
    args2 = _budget_args(_kq_budget_field="thinking_budget")
    cls.generate(eagle, "p", args=args2)
    assert seen[-1] == 6 and not hasattr(args2, sp_mtp._DEFERRED_ATTR)
    # Plain model and args=None: untouched.
    plain = types.SimpleNamespace(draft_model=None, draft_kind=None)
    args3 = _budget_args()
    cls.generate(plain, "p", args=args3)
    assert seen[-1] == 6
    cls.generate(_mtp_self(), "p")                       # args=None tolerated


def test_defer_drops_config_budget_on_separate_drafter(_mtp_seams, caplog):
    gen, _ar = _mtp_seams
    cls = gen.ResponseGenerator
    seen = []

    def stub(self, prompt, images=None, audio=None, args=None, videos=None):
        seen.append(args.thinking_budget)
        return "gen"

    cls.generate = stub
    sp_mtp.install_mtp_thinking_budget()
    eagle = types.SimpleNamespace(draft_model=object(), draft_kind="eagle3")
    args = _budget_args(_kq_budget_field=None)
    with caplog.at_level("WARNING", logger=sp_mtp.__name__):
        assert cls.generate(eagle, "p", args=args) == "gen"
    assert seen[-1] is None and args.thinking_budget is None
    assert [r.message for r in caplog.records] == [
        "thinking_budget ignored: this model's drafter cannot run a "
        "thinking budget"]
    # A kind with no drafter loaded is no drafter.
    args = _budget_args()
    cls.generate(types.SimpleNamespace(draft_model=None, draft_kind="eagle3"),
                 "p", args=args)
    assert seen[-1] == 6


def test_mtp_thinking_criteria_restores_even_on_early_out(_mtp_seams):
    gen, _ar = _mtp_seams
    cls = gen.ResponseGenerator
    cls._make_thinking_budget_criteria = lambda self, args, input_ids: None
    sp_mtp.install_mtp_thinking_budget()
    make = cls._make_thinking_budget_criteria
    args = _budget_args(thinking_budget=None)
    setattr(args, sp_mtp._DEFERRED_ATTR, 6)
    crit = make(_mtp_self(), args, [1, 2, 3])
    assert args.thinking_budget == 6                     # restored
    assert not hasattr(args, sp_mtp._DEFERRED_ATTR)
    # Delegate returned None: the hook rides a duck-shaped carrier that the
    # plain batch loop can call without raising.
    hook = crit._kq_mtp_hook
    assert hook is not None and hook.budget == 6
    assert crit(5) is None and crit.pop_forced_token_id() is None
    # Prompt ending inside an open think block seeds the hook in-thinking.
    args_open = _budget_args(thinking_budget=None)
    setattr(args_open, sp_mtp._DEFERRED_ATTR, 6)
    assert make(_mtp_self(), args_open, [1, 2, 99])._kq_mtp_hook.in_thinking


def test_mtp_thinking_criteria_restores_on_raise(_mtp_seams):
    gen, _ar = _mtp_seams
    cls = gen.ResponseGenerator

    def boom(self, args, input_ids):
        raise RuntimeError("delegate failed")

    cls._make_thinking_budget_criteria = boom
    sp_mtp.install_mtp_thinking_budget()
    args = _budget_args(thinking_budget=None)
    setattr(args, sp_mtp._DEFERRED_ATTR, 6)
    with pytest.raises(RuntimeError):
        cls._make_thinking_budget_criteria(_mtp_self(), args, [1])
    assert args.thinking_budget == 6                     # not stranded


def test_mtp_thinking_full_chain_with_tbfix(_mtp_seams):
    # Runtime chain mtp -> tbfix: one call restores the deferred budget,
    # builds the armed criteria, and attaches the rounds hook to it. A
    # seeded request needs nothing more: its seed rides its row settings.
    gen, ar = _mtp_seams
    cls = gen.ResponseGenerator
    sp.install_thinking_budget_fix()
    sp_mtp.install_mtp_thinking_budget()
    args = _budget_args(thinking_budget=None, seed=11)
    setattr(args, sp_mtp._DEFERRED_ATTR, 6)
    crit = cls._make_thinking_budget_criteria(_mtp_self(), args, [1, 2])
    assert args.thinking_budget == 6
    assert crit is not None and crit.in_thinking is False   # tbfix armed
    assert crit._kq_mtp_hook is not None and crit._kq_mtp_hook.budget == 6


def test_mtp_thinking_transport_stash_and_batch_drop(_mtp_seams):
    _gen, ar = _mtp_seams
    ar.PromptProcessingBatch.generate = \
        lambda self, sampler, *a, **k: self._out
    sp_mtp.install_mtp_thinking_budget()
    wrapper = ar.PromptProcessingBatch.generate
    hook = object()
    crit = types.SimpleNamespace(_kq_mtp_hook=hook)
    cache_entry = types.SimpleNamespace()
    batch = types.SimpleNamespace(prompt_cache=[cache_entry], uids=["u"])
    me = types.SimpleNamespace(
        draft_model=object(), draft_kind="mtp", uids=["u"],
        thinking_budget_criteria=[crit], _out=batch)
    assert wrapper(me, None) is batch
    assert cache_entry._kq_mtp_thinking_hook is hook     # B==1 stash
    assert batch._kq_close_hook is hook
    # B>1: dropped, nothing stashed.
    c2 = types.SimpleNamespace()
    batch2 = types.SimpleNamespace(prompt_cache=[c2], uids=["u", "v"])
    me2 = types.SimpleNamespace(
        draft_model=object(), draft_kind="mtp", uids=["u", "v"],
        thinking_budget_criteria=[crit, crit], _out=batch2)
    wrapper(me2, None)
    assert not hasattr(c2, "_kq_mtp_thinking_hook")
    assert batch2._kq_close_hook is None
    assert crit._kq_mtp_hook is None                     # detached
    # Criteria/rows mismatch: dropped, not indexed blindly.
    crit = types.SimpleNamespace(_kq_mtp_hook=hook)
    c3 = types.SimpleNamespace()
    batch3 = types.SimpleNamespace(prompt_cache=[c3], uids=["u"])
    me3 = types.SimpleNamespace(
        draft_model=object(), draft_kind="mtp", uids=["u"],
        thinking_budget_criteria=[crit, crit], _out=batch3)
    wrapper(me3, None)
    assert not hasattr(c3, "_kq_mtp_thinking_hook")
    # Non-MTP batch: untouched.
    crit = types.SimpleNamespace(_kq_mtp_hook=hook)
    c4 = types.SimpleNamespace()
    batch4 = types.SimpleNamespace(prompt_cache=[c4], uids=["u"])
    me4 = types.SimpleNamespace(
        draft_model=None, draft_kind=None, uids=["u"],
        thinking_budget_criteria=[crit], _out=batch4)
    wrapper(me4, None)
    assert not hasattr(c4, "_kq_mtp_thinking_hook")
    assert not hasattr(batch4, "_kq_close_hook")
    assert crit._kq_mtp_hook is hook


def _first_token_site(record):
    """PromptProcessingBatch.generate up to its first token: each row's
    criteria is asked for a forced first id, as ar.py asks it."""

    def generate(self, sampler, *a, **k):
        spec = self.draft_model is not None and self.draft_kind is not None
        for c in self.thinking_budget_criteria:
            ask = getattr(c, "first_forced_token_id", None)
            record.append(ask(spec) if ask is not None else None)
        return self._out

    return generate


def _chain_criteria(cls, ids=(1, 99), budget=0):
    """The criteria the installed chain builds for an MTP request whose
    prompt opens the block, with the budget already spent."""
    args = _budget_args(thinking_budget=None)
    setattr(args, sp_mtp._DEFERRED_ATTR, budget)
    return cls._make_thinking_budget_criteria(_mtp_self(), args,
                                              mx.array([list(ids)]))


def _prompt_batch(crits, *, mtp=True):
    out = types.SimpleNamespace(prompt_cache=[types.SimpleNamespace()],
                                uids=[f"u{i}" for i in range(len(crits))])
    return types.SimpleNamespace(
        draft_model=object() if mtp else None, draft_kind="mtp" if mtp else None,
        uids=list(out.uids), thinking_budget_criteria=list(crits), _out=out)


@pytest.fixture
def _first_token(_mtp_seams):
    gen, ar = _mtp_seams
    sp.install_thinking_budget_fix()
    record = []
    ar.PromptProcessingBatch.generate = _first_token_site(record)
    sp_mtp.install_mtp_thinking_budget()
    return gen.ResponseGenerator, ar, record


def test_mtp_one_row_takes_the_first_token_from_the_hook(_first_token):
    cls, ar, record = _first_token
    crit = _chain_criteria(cls)
    hook = crit._kq_mtp_hook
    close = list(hook.forced_ids)
    ppb = _prompt_batch([crit])
    batch = ar.PromptProcessingBatch.generate(ppb, None)
    assert record == [close[0]]
    assert hook._held == close[1:] and hook.closing()
    assert batch.prompt_cache[0]._kq_mtp_thinking_hook is hook
    assert batch._kq_close_hook is hook


def test_plain_batch_takes_the_first_token_from_the_criteria(_first_token):
    cls, ar, record = _first_token
    crit = _chain_criteria(cls)
    hook = crit._kq_mtp_hook
    ar.PromptProcessingBatch.generate(_prompt_batch([crit], mtp=False), None)
    assert record == [10]                                # the bare close's NL
    assert not hook._spent and not hook._held


def test_two_mtp_rows_force_no_first_token(_first_token, caplog):
    cls, ar, record = _first_token
    crits = [_chain_criteria(cls), _chain_criteria(cls)]
    hooks = [c._kq_mtp_hook for c in crits]
    with caplog.at_level("WARNING", logger=sp_mtp.__name__):
        batch = ar.PromptProcessingBatch.generate(_prompt_batch(crits), None)
    assert record == [None, None]
    assert all(c._kq_mtp_hook is None for c in crits)
    assert all(not h._spent for h in hooks)
    assert batch._kq_close_hook is None
    assert "2 rows" in caplog.text


def test_mtp_row_without_a_hook_forces_nothing(_mtp_seams):
    gen, ar = _mtp_seams
    sp.install_thinking_budget_fix()
    crit = gen.ResponseGenerator._make_thinking_budget_criteria(
        _mtp_self(), _budget_args(thinking_budget=0), mx.array([[1, 99]]))
    assert crit.first_forced_token_id(True) is None
    assert crit.first_forced_token_id(False) == 10


def _spec_batch(ar, uid, **kw):
    return ar.SpeculativeGenerationBatch(
        model=types.SimpleNamespace(), draft_model=object(), draft_kind="mtp",
        uids=[uid], first_tokens=mx.array([5]),
        prompt_cache=[types.SimpleNamespace()], sampler=None,
        stop_criteria=lambda tok: False, max_tokens=[4],
        hidden=mx.zeros((1, 2, 4)), shared_kv_states=None,
        prompt_tokens=None, **kw)


@pytest.mark.parametrize("host", ["none", "active", "queued"])
def test_mtp_row_behind_a_busy_host_forces_nothing(_first_token, monkeypatch,
                                                  host):
    from gmlx.spec.admission import install_continuous_batch_admission

    cls, ar, record = _first_token
    install_continuous_batch_admission()
    if host == "none":
        gen_batch = None
    elif host == "active":
        gen_batch = _spec_batch(ar, 0)
    else:
        # No active row and one queued request: len() promotes it.
        gen_batch = _spec_batch(ar, 0)
        gen_batch._finished = [True]
        gen_batch._pending_injections = [_spec_batch(ar, 1)]
    crit = _chain_criteria(cls)
    hook = crit._kq_mtp_hook
    ppb = _prompt_batch([crit])

    def step(self, **kw):
        return ar.PromptProcessingBatch.generate(ppb, None)

    monkeypatch.setattr(ar.BatchGenerator, "_next", step)
    sp_mtp.install_mtp_thinking_budget()
    ar.BatchGenerator._next(types.SimpleNamespace(_generation_batch=gen_batch))
    if host == "none":
        assert record == [hook.forced_ids[0]]
        return
    assert record == [None]
    assert not hook._held and not hook._spent
    assert ppb._out.prompt_cache[0]._kq_mtp_thinking_hook is hook


def test_mtp_thinking_flags_carry_through_preflight(_mtp_seams):
    # The defer wrap carries earlier flags forward and stamps its own, so a
    # later mem_preflight re-install must see its flag and not double-wrap.
    from gmlx.memory import policy as mp
    gen, _ar = _mtp_seams
    cls = gen.ResponseGenerator

    def stub(self, prompt, images=None, audio=None, args=None, videos=None):
        return "gen"

    stub.__dict__[mp._PREFLIGHT_INSTALLED_FLAG] = True             # preflight installed
    cls.generate = stub
    sp_mtp.install_mtp_thinking_budget()
    wrapped = cls.generate
    assert wrapped is not stub
    assert getattr(wrapped, mp._PREFLIGHT_INSTALLED_FLAG, False)   # carried forward
    mp.install_memory_preflight()
    assert cls.generate is wrapped                       # no double wrap
    sp_mtp._install_defer(cls)
    assert cls.generate is wrapped                       # own re-install no-ops


# 7. XTC sampling injection
def test_attach_xtc_noop_without_request_or_profile():
    args = types.SimpleNamespace(logits_processors=None)
    request = types.SimpleNamespace(model_fields_set=set())
    sp_sampling._attach_xtc(args, request, None)
    assert args.logits_processors is None


def test_attach_xtc_appends_processor_from_request_extras():
    args = types.SimpleNamespace(logits_processors=None)
    request = types.SimpleNamespace(xtc_probability=1.0, xtc_threshold=0.2)
    sp_sampling._attach_xtc(args, request, None)
    assert args.logits_processors is not None and len(args.logits_processors) == 1
    # functional: prob=1.0 always triggers; threshold 0.2 with probs ~[.6,.3,.1]
    # masks the top token, so argmax moves to the runner-up.
    import math

    import mlx.core as mx
    logits = mx.log(mx.array([[0.6, 0.3, 0.1]]))
    out = args.logits_processors[0](mx.array([0]), logits)
    assert int(mx.argmax(out, axis=-1).item()) == 1
    assert math.isinf(float(out[0, 0].item()))


def test_attach_xtc_profile_fallback_and_request_precedence():
    spec = _spec(xtc_probability=1.0, xtc_threshold=0.3)
    token = serving.set_active_spec(spec)
    try:
        args = types.SimpleNamespace(logits_processors=None)
        sp_sampling._attach_xtc(args, types.SimpleNamespace(), None)
        assert args.logits_processors and len(args.logits_processors) == 1
        # an explicit client 0.0 wins over the profile and disables XTC
        args2 = types.SimpleNamespace(logits_processors=None)
        sp_sampling._attach_xtc(args2, types.SimpleNamespace(xtc_probability=0.0), None)
        assert args2.logits_processors is None
    finally:
        serving.reset_active_spec(token)


def test_attach_xtc_string_zero_disables():
    # extra="allow" preserves raw JSON types: a client's "0" (string) is truthy,
    # but must still disable XTC after coercion - the live bug this pins down.
    for raw in ("0", "0.0", 0, 0.0):
        args = types.SimpleNamespace(logits_processors=None)
        sp_sampling._attach_xtc(args, types.SimpleNamespace(xtc_probability=raw), None)
        assert args.logits_processors is None, f"xtc_probability={raw!r}"


def test_attach_xtc_string_prob_attaches():
    args = types.SimpleNamespace(logits_processors=None)
    request = types.SimpleNamespace(xtc_probability="0.5", xtc_threshold="0.2")
    sp_sampling._attach_xtc(args, request, None)
    assert args.logits_processors is not None and len(args.logits_processors) == 1


def test_attach_xtc_garbage_prob_rejects_400():
    # matches the neighboring coercion behavior (_sampling_float): typed 400,
    # never a 500 out of the handler, and args stay untouched.
    from fastapi import HTTPException
    args = types.SimpleNamespace(logits_processors=None)
    request = types.SimpleNamespace(xtc_probability="lots")
    with pytest.raises(HTTPException) as ei:
        sp_sampling._attach_xtc(args, request, None)
    assert ei.value.status_code == 400
    assert args.logits_processors is None


def test_xtc_special_tokens_dedup_and_defensive():
    class _Tok:
        eos_token_id = 7

        def encode(self, s, add_special_tokens=True):
            return [7]

    assert sp_sampling._xtc_special_tokens(types.SimpleNamespace(tokenizer=_Tok())) == [7]
    assert sp_sampling._xtc_special_tokens(None) == []

    class _IntEosTok(_Tok):
        # regression (live server): TokenizersBackend exposes eos_token_ids as
        # a bare int - iterating it raised "'int' object is not iterable"
        eos_token_ids = 9

    assert sp_sampling._xtc_special_tokens(
        types.SimpleNamespace(tokenizer=_IntEosTok())) == [7, 9]


def test_xtc_newline_probe_failure_warns_once_keeps_eos(monkeypatch, caplog):
    class _BadEncodeTok:
        eos_token_id = 7

        def encode(self, s, add_special_tokens=True):
            raise RuntimeError("tokenizer shape miss")

    monkeypatch.setattr(sp_sampling, "_NEWLINE_PROBE_WARNED", False)
    proc = types.SimpleNamespace(tokenizer=_BadEncodeTok())
    with caplog.at_level("WARNING", logger="gmlx.serve.patches.sampling"):
        assert sp_sampling._xtc_special_tokens(proc) == [7]   # EOS survives
        assert sp_sampling._xtc_special_tokens(proc) == [7]
    warns = [r for r in caplog.records if "XTC newline probe" in r.message]
    assert len(warns) == 1


def test_install_xtc_wraps_and_stacks_with_profile_injection():
    sp.install_gen_args_profile_injection()
    sp.install_xtc_sampling()
    fn = _APP._build_gen_args
    assert getattr(fn, sp_common._PATCH_FLAG, False)      # carried forward
    assert getattr(fn, sp_sampling._XTC_FLAG, False)
    sp.install_xtc_sampling()                      # idempotent
    assert _APP._build_gen_args is fn


# 6b. max_completion_tokens on chat requests
_SCHEMAS = importlib.import_module("gmlx._vendor.mlx_vlm.server.schemas")


def _chat(**kw):
    return _SCHEMAS.ChatRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], **kw)


def test_client_max_tokens_accepts_positive_ints_only():
    assert sp_sampling.client_max_tokens(64) == 64
    for bad in (0, -1, True, False, 5.0, "5", None):
        assert sp_sampling.client_max_tokens(bad) is None


def test_max_completion_tokens_sets_max_tokens():
    args = types.SimpleNamespace(max_tokens=512)
    sp_sampling._apply_max_completion_tokens(
        args, _chat(max_completion_tokens=64), None)
    assert args.max_tokens == 64


def test_max_completion_tokens_wins_over_max_tokens():
    args = types.SimpleNamespace(max_tokens=100)
    sp_sampling._apply_max_completion_tokens(
        args, _chat(max_tokens=100, max_completion_tokens=50), None)
    assert args.max_tokens == 50


def test_max_completion_tokens_invalid_warns_and_keeps(caplog):
    for bad in (0, True, "64"):
        args = types.SimpleNamespace(max_tokens=512)
        with caplog.at_level("WARNING", logger=sp_sampling.__name__):
            sp_sampling._apply_max_completion_tokens(
                args, _chat(max_completion_tokens=bad), None)
        assert args.max_tokens == 512
    assert sum("max_completion_tokens" in r.message
               for r in caplog.records) == 3


def test_max_completion_tokens_ignored_off_chat():
    """Only the chat dialect declares the alias: an Anthropic request that
    happens to carry it keeps its own max_tokens."""
    req = _SCHEMAS.AnthropicRequest(
        model="m", max_tokens=100,
        messages=[{"role": "user", "content": "hi"}],
        max_completion_tokens=5)
    args = types.SimpleNamespace(max_tokens=100)
    sp_sampling._apply_max_completion_tokens(args, req, None)
    assert args.max_tokens == 100


def test_max_completion_tokens_beats_profile_on_real_gen_args():
    """Over the real seam, installed in the server's order: the alias runs
    after profile injection, so the client cap beats the profile's."""
    sp.install_gen_args_profile_injection()
    sp.install_max_completion_tokens()
    fn = _APP._build_gen_args
    assert getattr(fn, sp_common._PATCH_FLAG, False)      # carried forward
    assert getattr(fn, sp_sampling._MAX_COMPLETION_FLAG, False)
    sp.install_max_completion_tokens()                    # idempotent
    assert _APP._build_gen_args is fn
    tok = serving.set_active_spec(_spec(max_tokens=2048))
    try:
        capped = _APP._build_gen_args(_chat(max_completion_tokens=64))
        profiled = _APP._build_gen_args(_chat())
    finally:
        serving.reset_active_spec(tok)
    assert capped.max_tokens == 64
    assert profiled.max_tokens == 2048


# 7a2. top_k / min_p aware batch sampler (the historical dropped-top_k bug class)
def _kept_ids(sampler, probs):
    """Vocab ids surviving the sampler's filter for one row of probs, plus the
    masked [1, k] logits (sorted desc by prob)."""
    import mlx.core as mx
    logits = mx.log(mx.array([probs]))
    masked, part, order = sampler._filtered(logits)
    kept = []
    for j in range(masked.shape[-1]):
        if float(masked[0, j].item()) != float("-inf"):
            kept.append(int(part[0, int(order[0, j].item())].item()))
    return kept, masked


def test_fast_sampler_hierarchical_topk_matches_flat():
    # Large vocabs route _filtered's top-k through the hierarchical id
    # selector; the surviving id SET must equal the flat argpartition's
    # (order within the set is re-sorted downstream either way).
    import mlx.core as mx
    for v, seed in ((201088, 0), (200005, 1), (131072, 2)):
        lp = mx.random.normal((1, v), key=mx.random.key(seed))
        lp = lp.astype(mx.float32)
        mx.eval(lp)
        hier = set(sp_sampling._topk_ids(lp, 20)[0].tolist())
        flat = set(mx.argpartition(-lp, kth=19, axis=-1)[:, :20][0].tolist())
        assert hier == flat


def test_fast_sampler_hierarchical_topk_takes_every_row():
    # A verify block samples several rows at once; each row's top-k set
    # must equal the flat argpartition's, so no row falls back to a
    # full-vocab sort.
    import mlx.core as mx
    lp = mx.random.normal((5, 150001), key=mx.random.key(3)).astype(mx.float32)
    mx.eval(lp)
    hier = sp_sampling._topk_ids(lp, 20)
    flat = mx.argpartition(-lp, kth=19, axis=-1)[:, :20]
    for r in range(5):
        assert set(hier[r].tolist()) == set(flat[r].tolist())



@pytest.mark.parametrize("k", [20, 64])
def test_topk_ids_stays_inside_a_padded_vocab_on_a_masked_row(k):
    # A vocab that is not a multiple of 128 is padded with -inf. A row
    # with fewer than k finite values ties those pads with its own -inf
    # entries, and every id it returns must still be a vocab id.
    import mlx.core as mx
    import numpy as np
    for v in (8200, 9000):
        row = np.full(v, -np.inf, dtype=np.float32)
        live = [v - 30, v - 15, v - 1]
        row[live] = [2.0, 1.0, 0.5]
        ids = sp_sampling._topk_ids(mx.array(row[None]), k)[0].tolist()
        assert max(ids) < v
        assert len(set(ids)) == k
        assert set(live) <= set(ids)


def test_masked_sampler_draws_only_vocab_ids():
    # The sampler gathers the logits at the top-k ids, so a pad id would
    # read past the vocab and could be drawn.
    import mlx.core as mx
    import numpy as np
    v = 9000
    row = np.full(v, -np.inf, dtype=np.float32)
    row[[8970, 8985, 8999]] = [2.0, 1.0, 0.5]
    sampler = sp_sampling._FastPositionedSampler(temperature=1.0, top_k=64)
    x = mx.array(row[None])
    mx.random.seed(0)
    draws = {sampler(x).item() for _ in range(64)}
    assert draws <= {8970, 8985, 8999}

def test_fast_sampler_masking():
    S = sp_sampling._FastPositionedSampler
    probs = [0.4, 0.3, 0.2, 0.1]
    # top_k=2: exactly the two most probable survive
    kept, _ = _kept_ids(S(temperature=1.0, top_k=2), probs)
    assert kept == [0, 1]
    # top_p=0.5: nucleus keeps ids 0,1 (mass-before 0.0 and 0.4 < 0.5)
    kept, _ = _kept_ids(S(temperature=1.0, top_p=0.5), probs)
    assert kept == [0, 1]
    # min_p=0.6: threshold 0.4*0.6=0.24 -> 0.3 stays, 0.2 pruned
    kept, _ = _kept_ids(S(temperature=1.0, min_p=0.6), probs)
    assert kept == [0, 1]
    # llama.cpp order: top_k FIRST, top_p over the k renormalized survivors.
    # [0.36, 0.34, 0.30] @ top_k=2 renorms to [0.514, 0.486]; top_p=0.45 then
    # drops the runner-up (mass-before 0.514 > 0.45). Vocab-order top_p would
    # have kept it (0.36 < 0.45).
    kept, _ = _kept_ids(S(temperature=1.0, top_k=2, top_p=0.45),
                        [0.36, 0.34, 0.30])
    assert kept == [0]
    # the argmax can never be filtered away (_MIN_KEEP)
    kept, _ = _kept_ids(S(temperature=1.0, top_p=1e-9), probs)
    assert kept == [0]
    # temperature scales the surviving logits (applied last)
    import math
    _, masked = _kept_ids(S(temperature=0.5, top_k=2), probs)
    assert math.isclose(float(masked[0, 0].item()), math.log(0.4) / 0.5,
                        rel_tol=1e-5)


def test_fast_sampler_call_shapes_and_determinism():
    import mlx.core as mx
    s = sp_sampling._FastPositionedSampler(temperature=0.7, top_k=1)
    logits = mx.log(mx.array([[0.1, 0.2, 0.6, 0.1]]))
    # top_k=1 leaves a single candidate -> always the argmax id
    assert int(s(logits).item()) == 2
    # a drafter's [B, 1, V] block keeps its leading shape
    assert s(logits[:, None, :]).shape == (1, 1)


def test_fast_sampler_install_lands():
    """Identity check on the REAL upstream class: an mlx-vlm rename of
    ResponseGenerator._make_sampler must fail here, not silently no-op."""
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    cls = gen.ResponseGenerator
    original = cls._make_sampler
    try:
        sp.install_fast_sampler()
        patched = cls._make_sampler
        assert patched is not original                      # actually swapped
        assert getattr(patched, sp_sampling._FAST_SAMPLER_FLAG, False)
        sp.install_fast_sampler()                           # idempotent
        assert cls._make_sampler is patched
        me = types.SimpleNamespace()
        # greedy keeps the batch engine's argmax fast path
        assert patched(me, types.SimpleNamespace(temperature=0)) is None
        s = patched(me, types.SimpleNamespace(temperature=0.6, top_p=0.9,
                                              top_k=40, min_p=0.05, seed=3))
        assert isinstance(s, sp_sampling._FastPositionedSampler)
        assert (s.top_k, s.min_p, s.seed) == (40, 0.05, 3)
    finally:
        cls._make_sampler = original


# 6c. thinking-budget fields and llama-server's names for them
_RUNTIME = importlib.import_module("gmlx._vendor.mlx_vlm.server.runtime").runtime


@pytest.fixture
def budget_seam(monkeypatch):
    """The gen-args seam with the budget transform, installed in the
    server's order. Call it with a request and an optional profile."""
    monkeypatch.delenv("MLX_VLM_THINKING_BUDGET", raising=False)
    monkeypatch.setattr(_RUNTIME, "response_generator", None)
    sp.install_gen_args_profile_injection()
    sp.install_max_completion_tokens()
    sp.install_thinking_budget_fields()

    def build(request, spec=None, *, route=False):
        tok = serving.set_active_spec(spec)
        rtok = sp_sampling._generation_route.set(route)
        try:
            return _APP._build_gen_args(request)
        finally:
            sp_sampling._generation_route.reset(rtok)
            serving.reset_active_spec(tok)
    return build


def _refused(build, request, spec=None, **kw):
    with pytest.raises(sp_common.refusal_type()) as e:
        build(request, spec, **kw)
    assert e.value.status_code == 400
    return str(e.value)


def _anthropic(**kw):
    return _SCHEMAS.AnthropicRequest(
        model="m", max_tokens=64, messages=[{"role": "user", "content": "hi"}],
        **kw)


def _completion(**kw):
    from gmlx.serve.patches.completions import CompletionRequest
    return CompletionRequest(model="m", prompt="hi", **kw)


def test_reasoning_budget_tokens_sets_thinking_budget(budget_seam):
    args = budget_seam(_chat(reasoning_budget_tokens=32))
    assert args.thinking_budget == 32
    assert args._kq_budget_field == "reasoning_budget_tokens"
    args = budget_seam(_completion(reasoning_budget_tokens=0))
    assert args.thinking_budget == 0


def test_both_budget_names_is_400(budget_seam):
    msg = _refused(budget_seam, _chat(thinking_budget=8,
                                      reasoning_budget_tokens=8))
    assert msg == "Set thinking_budget or reasoning_budget_tokens, not both."
    # A null under one name is no value, so it does not conflict.
    args = budget_seam(_chat(thinking_budget=None, reasoning_budget_tokens=8))
    assert args.thinking_budget == 8


def test_both_message_names_is_400(budget_seam):
    msg = _refused(budget_seam, _chat(thinking_budget_message="a",
                                      reasoning_budget_message=""))
    assert msg == ("Set thinking_budget_message or reasoning_budget_message, "
                   "not both.")
    args = budget_seam(_chat(thinking_budget_message=None,
                             reasoning_budget_message="Stop."))
    assert args.thinking_budget_message == "Stop."


def test_anthropic_budget_tokens_conflict_names_thinking_budget_tokens(
        budget_seam):
    anthropic = importlib.import_module("gmlx._vendor.mlx_vlm.server.anthropic")
    req = anthropic._anthropic_request_with_derived_fields(_anthropic(
        thinking={"type": "enabled", "budget_tokens": 64},
        reasoning_budget_tokens=32))
    assert _refused(budget_seam, req) == (
        "Set thinking.budget_tokens or reasoning_budget_tokens, not both.")
    req = anthropic._anthropic_request_with_derived_fields(_anthropic(
        thinking={"type": "enabled", "budget_tokens": -2}))
    assert _refused(budget_seam, req) == (
        "thinking.budget_tokens must be an integer of -1 or more.")


def test_anthropic_explicit_thinking_budget_keeps_its_name(budget_seam,
                                                           monkeypatch):
    """thinking.budget_tokens is named only when the budget came from it."""
    anthropic = importlib.import_module("gmlx._vendor.mlx_vlm.server.anthropic")

    def req(budget):
        return anthropic._anthropic_request_with_derived_fields(_anthropic(
            thinking={"type": "enabled", "budget_tokens": 2048},
            thinking_budget=budget))

    assert _refused(budget_seam, req(-2)) == (
        "thinking_budget must be an integer of -1 or more.")
    _drafter(monkeypatch, object(), "eagle3")
    assert "Remove thinking_budget," in _refused(budget_seam, req(8),
                                                 route=True)


def test_alias_blocks_profile_budget(budget_seam):
    args = budget_seam(_chat(reasoning_budget_tokens=32),
                       _spec(thinking_budget=1024))
    assert args.thinking_budget == 32
    assert budget_seam(_chat(), _spec(thinking_budget=1024)).thinking_budget == 1024


def test_profile_message_fills_an_unset_message(budget_seam):
    args = budget_seam(_chat(), _spec(thinking_budget_message="Answer."))
    assert args.thinking_budget_message == "Answer."
    args = budget_seam(_chat(reasoning_budget_message="Go."),
                       _spec(thinking_budget_message="Answer."))
    assert args.thinking_budget_message == "Go."


def test_empty_alias_message_blocks_profile_message(budget_seam):
    args = budget_seam(_chat(reasoning_budget_message=""),
                       _spec(thinking_budget_message="Answer."))
    assert args.thinking_budget_message == ""


@pytest.mark.parametrize("field", ["thinking_budget_message",
                                   "reasoning_budget_message"])
def test_null_message_blocks_profile_message(budget_seam, field):
    args = budget_seam(_chat(**{field: None}),
                       _spec(thinking_budget_message="Answer."))
    assert args.thinking_budget_message is None


def test_upsampler_style_null_message_blocks_profile_message(budget_seam):
    req = _chat(thinking_budget=None, thinking_budget_message=None)
    args = budget_seam(req, _spec(thinking_budget=64,
                                  thinking_budget_message="Answer."))
    assert args.thinking_budget is None
    assert args.thinking_budget_message is None


def test_null_alias_budget_is_no_budget(budget_seam):
    args = budget_seam(_chat(reasoning_budget_tokens=None),
                       _spec(thinking_budget=1024))
    assert args.thinking_budget is None
    assert args._kq_budget_field is None


@pytest.mark.parametrize("field", ["thinking_budget", "reasoning_budget_tokens"])
def test_client_minus_one_takes_profile_budget(budget_seam, field):
    args = budget_seam(_chat(**{field: -1}), _spec(thinking_budget=96))
    assert args.thinking_budget == 96
    assert args._kq_budget_field is None  # not the client's budget


def test_client_minus_one_takes_env_budget(budget_seam, monkeypatch):
    monkeypatch.setenv("MLX_VLM_THINKING_BUDGET", "48")
    assert budget_seam(_chat(reasoning_budget_tokens=-1)).thinking_budget == 48
    monkeypatch.delenv("MLX_VLM_THINKING_BUDGET")
    assert budget_seam(_chat(reasoning_budget_tokens=-1)).thinking_budget is None


def test_profile_minus_one_is_no_budget(budget_seam, monkeypatch):
    assert budget_seam(_chat(), _spec(thinking_budget=-1)).thinking_budget is None
    monkeypatch.setenv("MLX_VLM_THINKING_BUDGET", "-1")
    assert budget_seam(_chat()).thinking_budget is None


@pytest.mark.parametrize("value", [True, 2.0, "5", -2])
def test_alias_budget_types_are_400(budget_seam, value):
    assert _refused(budget_seam, _chat(reasoning_budget_tokens=value)) == (
        "reasoning_budget_tokens must be an integer of -1 or more.")


@pytest.mark.parametrize("value", [True, 2.0, "5", -2])
def test_completions_budget_types_are_400(budget_seam, value):
    assert _refused(budget_seam, _completion(thinking_budget=value)) == (
        "thinking_budget must be an integer of -1 or more.")


def test_declared_budget_below_minus_one_is_400(budget_seam):
    assert _refused(budget_seam, _chat(thinking_budget=-2)) == (
        "thinking_budget must be an integer of -1 or more.")
    # The declared field keeps the schema's coercion.
    assert budget_seam(_chat(thinking_budget=2.0)).thinking_budget == 2


@pytest.mark.parametrize("field", ["thinking_budget_message",
                                   "reasoning_budget_message"])
@pytest.mark.parametrize("value", [5, ["a"], True])
def test_message_types_are_400(budget_seam, field, value):
    assert _refused(budget_seam, _chat(**{field: value})) == (
        f"{field} must be a string.")


def _drafter(monkeypatch, draft_model, kind):
    rg = types.SimpleNamespace(draft_model=draft_model, draft_kind=kind)
    monkeypatch.setattr(_RUNTIME, "response_generator", rg)


def test_budget_on_separate_drafter_is_400(budget_seam, monkeypatch):
    _drafter(monkeypatch, object(), "eagle3")
    assert _refused(budget_seam, _chat(reasoning_budget_tokens=16),
                    route=True) == (
        "This model cannot run a thinking budget while it speculates with "
        "draft kind 'eagle3'. Remove reasoning_budget_tokens, or serve the "
        "model without the drafter.")
    assert "Remove thinking_budget," in _refused(
        budget_seam, _chat(thinking_budget=0), route=True)


def test_budget_on_mtp_kind_drafter_does_not_refuse(budget_seam, monkeypatch):
    _drafter(monkeypatch, object(), "mtp")
    args = budget_seam(_chat(reasoning_budget_tokens=16), route=True)
    assert args.thinking_budget == 16


def test_kind_without_drafter_does_not_refuse(budget_seam, monkeypatch):
    _drafter(monkeypatch, None, "eagle3")
    args = budget_seam(_chat(reasoning_budget_tokens=16), route=True)
    assert args.thinking_budget == 16


def test_count_with_budget_on_separate_drafter_does_not_refuse(
        budget_seam, monkeypatch):
    _drafter(monkeypatch, object(), "eagle3")
    args = budget_seam(_chat(reasoning_budget_tokens=16), route=False)
    assert args.thinking_budget == 16


def test_minus_one_on_separate_drafter_does_not_refuse(budget_seam,
                                                      monkeypatch):
    _drafter(monkeypatch, object(), "eagle3")
    args = budget_seam(_chat(reasoning_budget_tokens=-1),
                       _spec(thinking_budget=64), route=True)
    assert args.thinking_budget == 64 and args._kq_budget_field is None


def test_budget_route_marks_generation_routes_only():
    seen = {}

    async def stub(request):
        seen["route"] = sp_sampling._generation_route.get()

    app = _APP.app
    sp_common._remove_routes(app, "/v1/chat/completions",
                             "/v1/messages/count_tokens")
    app.add_api_route("/v1/chat/completions", stub, methods=["POST"])
    app.add_api_route("/v1/messages/count_tokens", stub, methods=["POST"])
    sp.install_thinking_budget_route()
    sp.install_thinking_budget_route()   # idempotent
    import asyncio
    chat = sp_common._find_route(app, "/v1/chat/completions", "POST")
    count = sp_common._find_route(app, "/v1/messages/count_tokens", "POST")
    asyncio.run(chat.endpoint(request=None))
    assert seen["route"] is True
    asyncio.run(count.endpoint(request=None))
    assert seen["route"] is False
    assert sp_sampling._generation_route.get() is False


def test_a_rewind_reaches_the_mtp_hook(_first_token):
    """A requeued MTP row rewinds its criteria and the hook it carries.
    The first id went out and was never observed, so the replay owes the
    second."""
    cls, ar, record = _first_token
    crit = _chain_criteria(cls)
    hook = crit._kq_mtp_hook
    close = list(hook.forced_ids)
    ar.PromptProcessingBatch.generate(_prompt_batch([crit]), None)
    assert record == [close[0]]
    crit.rewind([close[0]])
    assert hook._own == len(close) - 1
    assert hook.take_first() == close[1]
    crit._kq_mtp_hook = None          # dropped since: read at call time
    crit.rewind([])


def test_a_hook_carrier_forwards_rewind():
    seen = []
    carrier = sp_mtp._HookCarrier()
    carrier.rewind([1])               # no hook: nothing to do
    carrier._kq_mtp_hook = types.SimpleNamespace(rewind=seen.append)
    carrier.rewind([1, 2])
    assert seen == [[1, 2]]


def test_a_criteria_row_mismatch_names_itself(_first_token, caplog):
    cls, ar, record = _first_token
    crit = _chain_criteria(cls)
    hook = crit._kq_mtp_hook
    ppb = _prompt_batch([crit, crit])
    ppb.uids = ["u0"]
    with caplog.at_level("WARNING", logger=sp_mtp.__name__):
        ar.PromptProcessingBatch.generate(ppb, None)
    assert "the MTP prompt batch has 2 criteria for 1 row(s)" in caplog.text
    assert "batch together" not in caplog.text
    assert hook.done


def test_a_dropped_hook_that_owes_a_close_says_so(_first_token, caplog):
    cls, ar, record = _first_token
    crits = [_chain_criteria(cls), _chain_criteria(cls)]
    hooks = [c._kq_mtp_hook for c in crits]
    assert hooks[0].take_forced()          # its close is in flight
    with caplog.at_level("WARNING"):
        ar.PromptProcessingBatch.generate(_prompt_batch(crits), None)
    assert caplog.text.count("in the middle of its forced close") == 1
    assert all(h.done and not h.closing() for h in hooks)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("B,k", [(1, 1), (1, 20), (4, 8)])
def test_topk_filter_kernel_parity_and_sparse_row0(monkeypatch, dtype, B, k):
    """Fused Metal top-k/top-p/min-p filter matches the Python reference,
    including when fewer than K blocks hold finite logits and row 0 is live."""
    if not mx.metal.is_available() or mx.default_device().type != mx.DeviceType.gpu:
        pytest.skip("fused top-k filter kernel requires Metal GPU")
    import numpy as np
    from gmlx.gen import sampling as gs
    from gmlx.serve.patches import sampling as ps

    V = 8192
    rng = np.random.default_rng(101 + B + k)
    logits = mx.array(
        (rng.standard_normal((B, V)) * 2.0).astype(np.float32)
    ).astype(dtype)
    sampler = ps._FastPositionedSampler(
        temperature=0.6, top_p=0.9, min_p=0.05, top_k=k
    )
    masked_gpu, ids_gpu, order_gpu = sampler._filtered(logits)
    assert order_gpu is None
    mx.eval(masked_gpu, ids_gpu)

    with monkeypatch.context() as mp:
        mp.setattr(gs, "_topk_filter_kernel", lambda: None)
        masked_ref, part_ref, order_ref = sampler._filtered(logits)
        ids_ref = (
            mx.take_along_axis(part_ref, order_ref, axis=-1)
            if order_ref is not None else part_ref
        )
        mx.eval(masked_ref, ids_ref)

    np.testing.assert_array_equal(np.array(ids_gpu), np.array(ids_ref))
    np.testing.assert_allclose(
        np.array(masked_gpu), np.array(masked_ref), rtol=1e-4, atol=1e-4
    )

    # Fewer than K blocks have finite logits, with live tokens in row 0
    # ([0..127]): row 0 must never be duplicated in the candidate set.
    if k >= 8:
        sparse = np.full((B, V), -np.inf, dtype=np.float32)
        for row in range(B):
            sparse[row, 3] = 5.0
            sparse[row, 17] = 4.2
            sparse[row, 512 + row] = 3.8
        sl = mx.array(sparse).astype(dtype)
        m_g, i_g, _ = sampler._filtered(sl)
        mx.eval(m_g, i_g)
        ids_np = np.array(i_g)
        m_np = np.array(m_g)
        for row in range(B):
            live = [int(ids_np[row, j]) for j in range(k) if np.isfinite(m_np[row, j])]
            assert live == [3, 17, 512 + row]
            assert len(set(live)) == len(live)

    # Mutating sampler params invalidates cached kernel parameters.
    sampler.temperature = 1.2
    m_gpu2, _, _ = sampler._filtered(logits)
    with monkeypatch.context() as mp:
        mp.setattr(gs, "_topk_filter_kernel", lambda: None)
        m_ref2, _, _ = sampler._filtered(logits)
    mx.eval(m_gpu2, m_ref2)
    np.testing.assert_allclose(
        np.array(m_gpu2), np.array(m_ref2), rtol=1e-4, atol=1e-4
    )


def test_minp_sample_kernel_parity_and_guards(monkeypatch):
    import math
    import os
    import numpy as np
    import helpers
    from gmlx.gen import sampling as gs
    from gmlx.serve.patches import sampling as ps

    if os.environ.get("KQUANT_FORCE_CPU") == "1" or not helpers._real_apple_gpu():
        pytest.skip("Real Apple GPU required for fused min_p sampler")

    V = 8192
    lp_np = np.full((1, 1, V), -20.0, dtype=np.float32)
    lp_np[0, 0, [17, 1024, 4097, 7000]] = [4.0, 3.0, 2.0, -2.0]
    lp = mx.array(lp_np, dtype=mx.bfloat16)
    mx.eval(lp)

    n_draw = 1500
    lp_batch = mx.repeat(lp.reshape(1, V), n_draw, axis=0)
    mx.eval(lp_batch)
    for temp in (1.0, 0.6):
        sampler = ps._FastPositionedSampler(
            temperature=temp, top_p=1.0, min_p=0.05, top_k=0
        )
        mx.random.seed(500 + int(temp * 100))
        draws = sampler(lp_batch).tolist()
        counts = {}
        for t in draws:
            counts[t] = counts.get(t, 0) + 1
        assert 7000 not in counts
        exps = {17: math.exp(4.0 / temp), 1024: math.exp(3.0 / temp), 4097: math.exp(2.0 / temp)}
        z = sum(exps.values())
        for k, ev in exps.items():
            assert abs(counts.get(k, 0) / n_draw - ev / z) < 0.04

    # All -inf row returns 0 without NaN.
    all_neg = mx.full((1, 1, V), -float("inf"), dtype=mx.float32)
    assert int(sampler(all_neg).item()) == 0

    # top_p < 1.0 bypasses _minp_sample_kernel.
    called = {"minp": False}
    orig_k = gs._minp_sample_kernel

    def _spy():
        called["minp"] = True
        return orig_k()

    monkeypatch.setattr(gs, "_minp_sample_kernel", _spy)
    s_topp = ps._FastPositionedSampler(temperature=1.0, top_p=0.95, min_p=0.05, top_k=0)
    mx.eval(s_topp(lp))
    assert called["minp"] is False

    # min_p=1.0 keeps only argmax (17).
    s_one = ps._FastPositionedSampler(temperature=1.0, top_p=1.0, min_p=1.0, top_k=0)
    assert int(s_one(lp).item()) == 17

    # Float16, float32, batch > 1, and V % 128 != 0 with V % 4 == 0.
    for dt in (mx.float16, mx.float32):
        lpb = mx.repeat(lp.astype(dt), 2, axis=0)
        out_b = s_one(lpb)
        mx.eval(out_b)
        assert out_b.shape == (2, 1) and out_b.tolist() == [[17], [17]]
    lp_un = mx.array(np.full((1, 1, 8196), -20.0, dtype=np.float32), dtype=mx.bfloat16)
    lp_un[0, 0, 8195] = 6.0
    assert int(s_one(lp_un).item()) == 8195

    # Guard bypasses: b == 0 (filtered and unfiltered), V % 4 != 0, top_k > 0, V < 8192, tiny temperature.
    s_plain = ps._FastPositionedSampler(temperature=1.0, top_p=1.0, min_p=0.0, top_k=0)
    for args_lp, s_g in (
        (mx.zeros((0, 1, V), dtype=mx.bfloat16), s_one),
        (mx.zeros((0, 1, V), dtype=mx.bfloat16), s_plain),
        (mx.zeros((1, 1, 8194), dtype=mx.bfloat16), s_one),
        (lp, ps._FastPositionedSampler(temperature=1.0, top_p=1.0, min_p=0.05, top_k=4)),
        (mx.zeros((1, 1, 4096), dtype=mx.bfloat16), s_one),
        (lp, ps._FastPositionedSampler(temperature=1e-40, top_p=1.0, min_p=0.05, top_k=0)),
    ):
        called["minp"] = False
        out_g = s_g(args_lp)
        mx.eval(out_g)
        assert out_g.shape == args_lp.shape[:-1]
        assert called["minp"] is False

    # CPU device bypass.
    called["minp"] = False
    prev_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        mx.eval(s_one(lp))
        assert called["minp"] is False
    finally:
        mx.set_default_device(prev_dev)
