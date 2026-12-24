"""Plain GenerationBatch emits token 1 on the prefill tick when alone.

Every case compares tokens, logprobs, top-k logprobs and finish reasons
against a reference run whose ``_kq_first_now`` returns no early tokens.
"""

from __future__ import annotations

import contextlib
import sys
import types

import pytest

import mlx.core as mx

from gmlx._vendor.mlx_vlm.generate import ar
from gmlx.upstream.patching import root

MEM = "[metal::malloc] Attempting to allocate 1 bytes (test)"
A = [3, 9, 4, 7]
B = [5, 6, 2]
FORCED = 17


def _make_rig(monkeypatch, *, stop_ids=()):
    from gmlx._vendor.mlx_lm.models import llama
    from gmlx._vendor.mlx_vlm.utils import StoppingCriteria
    from gmlx.models.vlm_text_only import TextOnlyModel
    from gmlx.serve.replay_prompt import embed_text

    monkeypatch.setenv("GMLX_PREFILL_DECAY", "0")
    monkeypatch.setenv("GMLX_CB_PHASE", "0")
    monkeypatch.setenv("GMLX_TICK_GUARD", "0")
    monkeypatch.setattr(ar.BatchGenerator, "_next", root(ar.BatchGenerator._next))

    mx.random.seed(0)
    model = TextOnlyModel(
        llama.Model(
            llama.ModelArgs(
                model_type="llama",
                hidden_size=32,
                num_hidden_layers=2,
                intermediate_size=64,
                num_attention_heads=4,
                num_key_value_heads=2,
                rms_norm_eps=1e-5,
                vocab_size=64,
            )
        )
    )
    mx.eval(model.parameters())
    lm = model.language_model
    calls: list[tuple] = []
    forward = type(lm).__call__

    def counting(self, inputs, *a, **k):
        calls.append(tuple(inputs.shape))
        return forward(self, inputs, *a, **k)

    monkeypatch.setattr(type(lm), "__call__", counting)
    proc = types.SimpleNamespace(
        tokenizer=types.SimpleNamespace(
            stopping_criteria=StoppingCriteria(list(stop_ids), None)
        )
    )

    def make():
        gen = ar.BatchGenerator(
            lm,
            proc,
            logprobs_cap=3,
            prefill_step_size=None,
            prefill_batch_size=8,
            completion_batch_size=32,
        )
        gen._kq_embed_text = lambda ids, rs: embed_text(model, ids, rs)
        return gen

    return make, lm, calls


@contextlib.contextmanager
def _no_early_emit(monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(ar.BatchGenerator, "_kq_first_now", lambda self, alone: [])
        yield


def _view(out):
    return {
        uid: [(r.token, r.token_logprob, r.top_logprobs, r.finish_reason) for r in rs]
        for uid, rs in out.items()
    }


def _assert_close(got, ref, *, abs_tol=5e-3):
    assert set(got) == set(ref)
    for uid in ref:
        g_rows, r_rows = got[uid], ref[uid]
        assert len(g_rows) == len(r_rows)
        for g, r in zip(g_rows, r_rows):
            assert g.token == r.token
            assert g.finish_reason == r.finish_reason
            assert g.token_logprob == pytest.approx(r.token_logprob, abs=abs_tol)
            assert [t for t, _ in g.top_logprobs] == [t for t, _ in r.top_logprobs]
            for (_, glp), (_, rlp) in zip(g.top_logprobs, r.top_logprobs):
                assert glp == pytest.approx(rlp, abs=abs_tol)


def _drive(make, lm, rows, *, early=True, monkeypatch=None):
    """Drive ``rows`` = list of (tick, prompt, max_tokens, kwargs_dict)."""
    from gmlx.serve.row_sampling import RowSettings

    out: dict[int, list] = {}
    tick_resps: list[list] = []
    ctx = contextlib.nullcontext() if early else _no_early_emit(monkeypatch)
    with ctx:
        gen = make()
        try:
            t = 0
            while t < 40 and (t == 0 or gen.has_work or any(r[0] > t for r in rows)):
                due = [r for r in rows if r[0] == t]
                if due:
                    prompts = [r[1] for r in due]
                    max_toks = [r[2] for r in due]
                    extra = [r[3] for r in due]
                    p_kw = [
                        {"inputs_embeds": lm.input_embeds(mx.array([p]))}
                        for p in prompts
                    ]
                    rs = [
                        e.get("row_settings", RowSettings(logprobs=True, top_k=3))
                        for e in extra
                    ]
                    lps = [e.get("logits_processors") for e in extra]
                    crit = [e.get("criteria") for e in extra]
                    gen.insert(
                        prompts,
                        max_toks,
                        prompt_kwargs=p_kw,
                        row_settings=rs,
                        logits_processors=lps if any(lps) else None,
                        thinking_budget_criteria=crit if any(crit) else None,
                    )
                _, resps = gen.next()
                tick_resps.append(resps)
                for r in resps:
                    out.setdefault(r.uid, []).append(r)
                t += 1
        finally:
            gen.close()
    return out, tick_resps


@pytest.mark.parametrize("max_tokens", [1, 2, 3])
def test_short_replies_emit_token_one_on_prefill_tick(monkeypatch, max_tokens):
    make, lm, calls = _make_rig(monkeypatch)
    ref, ref_ticks = _drive(
        make, lm, [(0, A, max_tokens, {})], early=False, monkeypatch=monkeypatch
    )
    assert ref_ticks[0] == []
    calls.clear()

    got, got_ticks = _drive(make, lm, [(0, A, max_tokens, {})], early=True)
    assert len(got_ticks[0]) == 1
    assert _view(got) == _view(ref)
    if max_tokens == 1:
        assert len(calls) == 1
        assert got_ticks[0][0].finish_reason == "length"


def test_stop_token_on_first_token_finishes_on_prefill_tick(monkeypatch):
    make, lm, calls = _make_rig(monkeypatch)
    probe, _ = _drive(make, lm, [(0, A, 1, {})], early=True)
    first_tok = probe[0][0].token

    make_stop, lm_stop, calls_stop = _make_rig(monkeypatch, stop_ids=[first_tok])
    ref, _ = _drive(
        make_stop, lm_stop, [(0, A, 4, {})], early=False, monkeypatch=monkeypatch
    )
    calls_stop.clear()
    got, got_ticks = _drive(make_stop, lm_stop, [(0, A, 4, {})], early=True)
    assert len(calls_stop) == 1
    assert len(got_ticks[0]) == 1
    assert got_ticks[0][0].finish_reason == "stop"
    assert _view(got) == _view(ref)


class _RecordingProcessor:
    """Non-lazy processor mimicking a grammar: records context and bans repeats."""

    def __init__(self):
        self.seen: list[list[int]] = []

    def __call__(self, tokens, logits):
        hist = tokens.tolist()
        self.seen.append(hist)
        out = logits
        if hist:
            last = hist[-1]
            mask = mx.arange(logits.shape[-1])[None, :] == last
            out = mx.where(mask, mx.array(-1e9, dtype=logits.dtype), out)
        return out


@pytest.mark.parametrize("max_tokens", [1, 2, 5])
def test_non_lazy_logits_processor_matches_stock(monkeypatch, max_tokens):
    make, lm, _ = _make_rig(monkeypatch)
    p_ref = _RecordingProcessor()
    ref, _ = _drive(
        make,
        lm,
        [(0, A, max_tokens, {"logits_processors": [p_ref]})],
        early=False,
        monkeypatch=monkeypatch,
    )
    p_got = _RecordingProcessor()
    got, got_ticks = _drive(
        make,
        lm,
        [(0, A, max_tokens, {"logits_processors": [p_got]})],
        early=True,
    )
    assert len(got_ticks[0]) == 1
    assert _view(got) == _view(ref)
    assert p_got.seen == p_ref.seen


def test_lazy_output_penalty_matches_stock(monkeypatch):
    from gmlx.gen.penalties import OutputPenalty

    make, lm, _ = _make_rig(monkeypatch)
    pen_ref = OutputPenalty(0.8, frequency=True)
    ref, _ = _drive(
        make,
        lm,
        [(0, A, 5, {"logits_processors": [pen_ref]})],
        early=False,
        monkeypatch=monkeypatch,
    )
    pen_got = OutputPenalty(0.8, frequency=True)
    got, got_ticks = _drive(
        make,
        lm,
        [(0, A, 5, {"logits_processors": [pen_got]})],
        early=True,
    )
    assert len(got_ticks[0]) == 1
    assert _view(got) == _view(ref)


def test_seeded_stochastic_sampling_matches_stock(monkeypatch):
    from gmlx.serve.patches.sampling import _FastPositionedSampler
    from gmlx.serve.row_sampling import RowSettings

    make, lm, _ = _make_rig(monkeypatch)
    rs_ref = RowSettings(
        sampler=_FastPositionedSampler(temperature=0.9, top_p=0.9),
        seed=42,
        key=("t0.9",),
        logprobs=True,
        top_k=3,
    )
    ref, _ = _drive(
        make,
        lm,
        [(0, A, 5, {"row_settings": rs_ref})],
        early=False,
        monkeypatch=monkeypatch,
    )
    rs_got = RowSettings(
        sampler=_FastPositionedSampler(temperature=0.9, top_p=0.9),
        seed=42,
        key=("t0.9",),
        logprobs=True,
        top_k=3,
    )
    got, got_ticks = _drive(
        make,
        lm,
        [(0, A, 5, {"row_settings": rs_got})],
        early=True,
    )
    assert len(got_ticks[0]) == 1
    assert _view(got) == _view(ref)


class _ForceSecond:
    def __init__(self, forced_id: int = FORCED):
        self.n = 0
        self.forced_id = forced_id
        self.pending = None

    def __call__(self, tok):
        self.n += 1
        self.pending = self.forced_id if self.n == 1 else None
        return self.pending

    def pop_forced_token_id(self):
        out, self.pending = self.pending, None
        return out


@pytest.mark.parametrize("max_tokens", [2, 4])
def test_thinking_budget_forces_token_two_after_prefill_emit(monkeypatch, max_tokens):
    make, lm, _ = _make_rig(monkeypatch)
    ref, _ = _drive(
        make,
        lm,
        [(0, A, max_tokens, {"criteria": _ForceSecond()})],
        early=False,
        monkeypatch=monkeypatch,
    )
    got, got_ticks = _drive(
        make,
        lm,
        [(0, A, max_tokens, {"criteria": _ForceSecond()})],
        early=True,
    )
    assert len(got_ticks[0]) == 1
    assert got[0][1].token == FORCED
    assert _view(got) == _view(ref)


def test_multi_row_prefill_with_one_finishing_and_one_forced(monkeypatch):
    make, lm, _ = _make_rig(monkeypatch)
    rows_ref = [
        (0, A, 1, {}),
        (0, B, 3, {"criteria": _ForceSecond()}),
    ]
    rows_got = [
        (0, A, 1, {}),
        (0, B, 3, {"criteria": _ForceSecond()}),
    ]
    ref, _ = _drive(make, lm, rows_ref, early=False, monkeypatch=monkeypatch)
    got, got_ticks = _drive(make, lm, rows_got, early=True)
    assert len(got_ticks[0]) == 2
    assert got[1][1].token == FORCED
    # Row 0 leaves on tick 0, so row 1 decodes at B=1 instead of B=2 (TF32 kernel diff).
    _assert_close(got, ref)


def test_joining_active_batch_does_not_emit_early(monkeypatch):
    make, lm, _ = _make_rig(monkeypatch)
    rows = [(0, A, 5, {}), (2, B, 3, {})]
    ref, _ = _drive(make, lm, rows, early=False, monkeypatch=monkeypatch)
    got, got_ticks = _drive(make, lm, rows, early=True)
    assert [r.uid for r in got_ticks[0]] == [0]
    # On tick 2, row 1 joins row 0 (not alone) and must not emit on tick 2.
    assert 1 not in [r.uid for r in got_ticks[2]]
    _assert_close(got, ref)


class _FailFirstEmit:
    def __init__(self, real):
        self._real = real
        self.armed = False
        self.fired = 0

    def __getattr__(self, name):
        fn = getattr(self._real, name)
        if name != "eval":
            return fn

        def call(*a, **k):
            if (
                sys._getframe(1).f_code.co_name == "_emit"
                and self.armed
                and not self.fired
            ):
                self.fired += 1
                raise RuntimeError(MEM)
            return fn(*a, **k)

        return call


@pytest.mark.parametrize("max_tokens", [1, 3])
def test_owed_fault_recovery_on_prefill_emit(monkeypatch, max_tokens):
    from gmlx.serve.row_sampling import RowSettings

    make, lm, calls = _make_rig(monkeypatch)
    ref, _ = _drive(
        make, lm, [(0, A, max_tokens, {})], early=False, monkeypatch=monkeypatch
    )
    proxy = _FailFirstEmit(ar.mx)
    monkeypatch.setattr(ar, "mx", proxy)
    calls.clear()

    gen = make()
    try:
        gen.insert(
            [A],
            max_tokens,
            prompt_kwargs=[{"inputs_embeds": lm.input_embeds(mx.array([A]))}],
            row_settings=[RowSettings(logprobs=True, top_k=3)],
        )
        proxy.armed = True
        with pytest.raises(RuntimeError, match="malloc"):
            gen.next()
        assert proxy.fired == 1
        gb = gen._generation_batch
        assert gb._kq_owed is not None
        assert (gb._kq_pending_inputs is not None) == (max_tokens > 1)

        out = []
        while gen.has_work:
            _, resps = gen.next()
            out.extend(resps)
        assert _view({0: out}) == _view(ref)
        if max_tokens == 1:
            assert len(calls) == 1
    finally:
        gen.close()


def test_owed_tick_zero_followed_by_arrival_under_lora_rows_and_cb_phase(monkeypatch):
    """Tick-0 emit refusal followed by a tick-1 arrival primes token 2 inside
    extend() with lora_rows published and cb_phase flipped to decode."""
    import gmlx.lora_rows as lora_rows
    import gmlx.serve.cb_phase as cb_phase
    from gmlx.serve.row_sampling import RowSettings

    make, lm, _ = _make_rig(monkeypatch)
    proxy = _FailFirstEmit(ar.mx)
    monkeypatch.setattr(ar, "mx", proxy)

    seen_published: list[list[int]] = []
    seen_flips: list[str] = []

    @contextlib.contextmanager
    def spy_published(uids):
        seen_published.append(list(uids))
        yield

    monkeypatch.setattr(lora_rows, "published", spy_published)
    monkeypatch.setattr(cb_phase, "flip", lambda phase, model=None: seen_flips.append(phase))

    gen = make()
    try:
        (ua,) = gen.insert(
            [A],
            3,
            prompt_kwargs=[{"inputs_embeds": lm.input_embeds(mx.array([A]))}],
            row_settings=[RowSettings(logprobs=True, top_k=3)],
        )
        proxy.armed = True
        with pytest.raises(RuntimeError, match="malloc"):
            gen.next()
        assert gen._generation_batch._kq_owed is not None
        assert gen._generation_batch._kq_pending_inputs is not None

        # Newcomer arrives before tick 1: tick 1 replays owed tok1_A, then
        # prefill_arm extends gb with row B, calling _prime_pending inside extend().
        (ub,) = gen.insert(
            [B],
            2,
            prompt_kwargs=[{"inputs_embeds": lm.input_embeds(mx.array([B]))}],
            row_settings=[RowSettings(logprobs=True, top_k=3)],
        )
        seen_published.clear()
        seen_flips.clear()
        _, tick1 = gen.next()
        assert [r.uid for r in tick1] == [ua]
        assert seen_published == [[ua]]
        assert "decode" in seen_flips

        out = {ua: list(tick1)}
        while gen.has_work:
            _, resps = gen.next()
            for r in resps:
                out.setdefault(r.uid, []).append(r)
        assert len(out[ua]) == 3 and len(out[ub]) == 2
    finally:
        gen.close()


def test_post_forward_failure_in_prime_pending_marks_batch_broken(monkeypatch):
    """A failure in top_logprobs after _forward_and_sample inside _prime_pending
    still calls _mark_broken so tick_guard rebuilds instead of crashing on None."""
    from gmlx.serve.row_sampling import RowSettings

    make, lm, _ = _make_rig(monkeypatch)
    gen = make()
    try:
        (ua,) = gen.insert(
            [A],
            3,
            prompt_kwargs=[{"inputs_embeds": lm.input_embeds(mx.array([A]))}],
            row_settings=[RowSettings(logprobs=True, top_k=3)],
        )
        _, first = gen.next()
        assert len(first) == 1
        assert gen._generation_batch._kq_pending_inputs is not None

        def boom(*a, **k):
            raise RuntimeError(MEM)

        monkeypatch.setattr(ar, "top_logprobs", boom)
        with pytest.raises(RuntimeError, match="malloc") as err:
            gen.next()
        assert getattr(err.value, "_kq_broken", None) == [ua]
    finally:
        gen.close()


def test_single_chunk_plain_prompt_defers_clear_and_1tok_multichunk_clears_once(
    monkeypatch,
):
    """A single-chunk plain prompt defers mx.clear_cache() past token 1 into
    the first decode step; a multi-chunk 1-token reply clears exactly once."""
    from gmlx.gen import deferred_clear

    clears = []
    monkeypatch.setattr(deferred_clear, "_ENABLED", True)
    monkeypatch.setattr(deferred_clear, "_pending", False)
    monkeypatch.setattr(deferred_clear, "can_defer", lambda: True)
    monkeypatch.setattr(mx, "clear_cache", lambda: clears.append("clear"))

    make, lm, _ = _make_rig(monkeypatch)
    # 1. Single-chunk plain prompt (prefill_step_size=64 > len(A)):
    #    token 1 emits with zero clears and leaves deferred_clear pending.
    gen = make()
    gen.prefill_step_size = 64
    try:
        gen.insert(
            [A],
            3,
            prompt_kwargs=[{"inputs_embeds": lm.input_embeds(mx.array([A]))}],
        )
        _, first = gen.next()
        assert len(first) == 1
        assert clears == []
        assert deferred_clear.pending()
        # Next tick submits decode and flushes the deferred clear once.
        _, second = gen.next()
        assert len(second) == 1
        assert clears == ["clear"]
        assert not deferred_clear.pending()
    finally:
        gen.close()

    # 2. Multi-chunk 1-token plain reply: must clear once, not twice.
    clears.clear()
    monkeypatch.setattr(deferred_clear, "_pending", False)
    gen2 = make()
    gen2.prefill_step_size = 2
    try:
        gen2.insert(
            [A],
            1,
            prompt_kwargs=[{"inputs_embeds": lm.input_embeds(mx.array([A]))}],
        )
        while gen2.has_work:
            _, resps = gen2.next()
            if resps:
                break
        assert len(resps) == 1
        assert clears == ["clear"]
        assert not deferred_clear.pending()
    finally:
        gen2.close()
