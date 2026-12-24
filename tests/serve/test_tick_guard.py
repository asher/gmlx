"""Engine-tick OOM containment: ledger, retry, retire-requeue, red exit."""

from gmlx.memory import policy as _mem_policy
import types

import pytest

from gmlx._vendor.mlx_vlm.generate import ar

import gmlx.eval_guard as eg
import gmlx.serve.tick_guard as tg
from gmlx.cluster.errors import ClusterRemoteError, Status, remote_error


class FakeGB:
    def __init__(self, uids, num_tokens):
        self.uids = list(uids)
        self._all_uids = list(uids)
        self._num_tokens = list(num_tokens)

    def __len__(self):
        return len(self.uids)


class FakeGen:
    def __init__(self, pending, gb):
        self._unprocessed_sequences = list(pending)
        self._generation_batch = gb
        self.removed = []

    def remove(self, uid):
        self.removed.append(uid)
        if uid in self._generation_batch.uids:
            self._generation_batch.uids.remove(uid)
            return True
        return False

    def _kq_empty_generation_batch(self):
        self._generation_batch = FakeGB([], [])


def resp(uid, token, finish=None):
    return types.SimpleNamespace(uid=uid, token=token,
                                 finish_reason=finish)


MEM_ERR = RuntimeError(
    "[metal::malloc] Attempting to allocate 103918075904 bytes")

OOM_ERR = RuntimeError(
    "[METAL] Command buffer execution failed: Insufficient Memory "
    "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory).")

TIMEOUT_ERR = RuntimeError(
    "[METAL] Command buffer execution failed: Caused GPU Timeout Error "
    "(00000002:kIOGPUCommandBufferCallbackErrorTimeout).")

PAGE_FAULT_ERR = RuntimeError(
    "[METAL] Command buffer execution failed: Caused GPU Page Fault Error "
    "(00000003:kIOGPUCommandBufferCallbackErrorPageFault).")

# A split model's follower ran out of memory running its layers.
PEER_OOM_ERR = remote_error(
    Status.E_MEMORY, "beta: FORWARD: [metal::malloc] Attempting to allocate 1 bytes",
    peer="beta")


@pytest.fixture
def wrapped(monkeypatch):
    """Install the guard over a scripted _next; yields (gen, script)."""
    monkeypatch.delenv("GMLX_TICK_GUARD", raising=False)
    script = []

    def scripted_next(self, **kw):
        step = script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step

    monkeypatch.setattr(ar.BatchGenerator, "_next", scripted_next)
    drains = []
    monkeypatch.setattr(eg, "drain_for", lambda site: drains.append(site))
    assert tg.install_tick_guard() is True
    pending = [(7, [1, 2, 3], 16, {}, None, None),
               (8, [4, 5, 6, 9, 9, 9], 16, {}, None, None)]
    gen = FakeGen(pending, FakeGB([], []))
    return gen, script, drains


def tick(gen, **kw):
    return ar.BatchGenerator._next(gen, **kw)


def test_ledger_harvests_prompts_and_committed_tokens(wrapped):
    gen, script, _ = wrapped
    script.append(([], [resp(7, 11), resp(8, 21)]))
    script.append(([], [resp(7, 12), resp(8, 22, finish="stop")]))
    tick(gen)
    tick(gen)
    st = gen._kq_tick_guard
    assert st.ledger[7].prompt_ids == [1, 2, 3]
    assert st.ledger[7].committed == [11, 12]
    assert 8 not in st.ledger  # finished rows leave the ledger
    assert st.fail_streak == 0


def test_first_failure_drains_reclaims_and_retries(wrapped, monkeypatch):
    gen, script, drains = wrapped
    cleared = []
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: cleared.append(1))
    script.append(MEM_ERR)
    script.append(([], [resp(7, 11)]))
    assert tick(gen) == ([], [])  # contained: empty tick
    assert drains == ["engine-tick"] and cleared == [1]
    assert gen.removed == []      # no shed on first failure
    tick(gen)
    assert gen._kq_tick_guard.fail_streak == 0  # success resets


def test_repeat_failure_retires_largest_and_requeues_same_uid(
        wrapped, monkeypatch):
    gen, script, _ = wrapped
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    # both rows decoding; row 8 is larger (prompt 6 + 5 emitted)
    gen._generation_batch = FakeGB([7, 8], [3, 5])
    script.append(([], [resp(7, 11), resp(8, 21)]))
    tick(gen)
    script.append(MEM_ERR)
    script.append(MEM_ERR)
    tick(gen)
    assert gen.removed == []
    tick(gen)
    assert gen.removed == [8]
    uid, replay, remaining, kw, lp, tc = gen._unprocessed_sequences[0]
    assert uid == 8
    assert replay == [4, 5, 6, 9, 9, 9, 21]  # prompt + delivered
    assert remaining == 15                    # 16 - 1 delivered
    assert 8 in gen._kq_tick_guard.rebuilt


def test_third_strike_fails_row_permanently(wrapped, monkeypatch):
    gen, script, _ = wrapped
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append((uid, info))])
    gen._generation_batch = FakeGB([8], [2])
    gen._kq_tick_guard = st = tg._TickState()
    st.rebuilt.add(8)
    script.append(([], [resp(8, 21)]))
    tick(gen)
    script.extend([MEM_ERR, MEM_ERR])
    tick(gen)
    tick(gen)
    assert gen.removed == [8]
    assert failed and failed[0][0] == 8
    assert failed[0][1]["delivered"] == 1
    assert 8 not in st.ledger


def test_non_memory_errors_propagate(wrapped):
    gen, script, drains = wrapped
    script.append(RuntimeError("unrelated explosion"))
    with pytest.raises(RuntimeError, match="unrelated"):
        tick(gen)
    assert drains == []


def test_inject_throw_is_contained(wrapped, monkeypatch):
    gen, script, drains = wrapped
    monkeypatch.setenv("GMLX_OOM_INJECT", "throw@2")
    tg._INJECT_FIRED.clear()
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    script.append(([], [resp(7, 11)]))
    tick(gen)                              # tick 1: normal
    assert tick(gen) == ([], [])           # tick 2: synthetic, contained
    assert drains == ["engine-tick"]
    script.append(([], [resp(7, 12)]))
    tick(gen)                              # fires once; tick 3 normal
    assert gen._kq_tick_guard.fail_streak == 0


def test_kill_switch(monkeypatch):
    monkeypatch.setenv("GMLX_TICK_GUARD", "0")
    orig = ar.BatchGenerator._next
    assert tg.install_tick_guard() is False
    assert ar.BatchGenerator._next is orig


def test_classifier_separates_memory_from_gpu_faults():
    """Only the allocator's own words are a memory error. A timeout or a
    page fault says the submitted work was wrong, not that the box is
    full, so the ladder that sheds a row must not see them."""
    for e in (MEM_ERR, OOM_ERR):
        assert tg.is_memory_error(e) and not tg.is_gpu_fault(e), e
    for e in (TIMEOUT_ERR, PAGE_FAULT_ERR):
        assert tg.is_gpu_fault(e) and not tg.is_memory_error(e), e
    other = RuntimeError("shapes do not match")
    assert not tg.is_memory_error(other) and not tg.is_gpu_fault(other)


def test_gpu_fault_is_contained_once_then_propagates(wrapped, monkeypatch):
    """One retry covers a driver hiccup. A second fault propagates with
    the Metal error rather than shedding a row, because reclaiming
    buffers cannot fix a fault in the work itself."""
    gen, script, drains = wrapped
    cleared = []
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: cleared.append(1))
    script.append(TIMEOUT_ERR)
    assert tick(gen) == ([], [])
    assert drains == ["engine-tick"] and cleared == [1]
    assert gen.removed == []

    script.append(TIMEOUT_ERR)
    with pytest.raises(RuntimeError, match="Timeout"):
        tick(gen)
    assert gen.removed == []          # never sheds a row on a fault
    assert drains == ["engine-tick"]  # no second reclaim


def test_gpu_fault_streak_resets_on_a_good_tick(wrapped, monkeypatch):
    gen, script, _ = wrapped
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    script.append(PAGE_FAULT_ERR)
    tick(gen)
    script.append(([], [resp(7, 11)]))
    tick(gen)
    assert gen._kq_tick_guard.fault_streak == 0
    script.append(PAGE_FAULT_ERR)
    assert tick(gen) == ([], [])      # contained again after recovery


def test_metal_oom_climbs_the_memory_ladder(wrapped, monkeypatch):
    """The OOM that arrives as a command buffer failure counts as a memory
    strike. Its outputs are not valid, so every row is requeued, and no
    victim is picked on top."""
    gen, script, drains = wrapped
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    gen._generation_batch = FakeGB([7, 8], [4, 40])
    script.append(OOM_ERR)
    tick(gen)
    st = gen._kq_tick_guard
    assert st.fail_streak == 1 and drains == ["engine-tick"]
    assert gen.removed == []
    assert [e[0] for e in gen._unprocessed_sequences[:2]] == [7, 8]


def test_a_rebuilt_row_penalizes_its_delivered_tokens(wrapped, monkeypatch):
    from gmlx._vendor.mlx_lm.sample_utils import make_logits_processors

    gen, script, _ = wrapped
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    procs = make_logits_processors(presence_penalty=1.5)
    gen._unprocessed_sequences[1] = (8, [4, 5, 6], 16, {}, procs, None)
    gen._generation_batch = FakeGB([7, 8], [1, 3])
    # The decode loop drives the row's processors as it delivers 21, 22.
    for history in ([4, 5, 6], [4, 5, 6, 21], [4, 5, 6, 21, 22]):
        procs[0](tg.mx.array(history), tg.mx.zeros((1, 32)))
    script.append(([], [resp(7, 11), resp(8, 21)]))
    script.append(([], [resp(8, 22)]))
    script.extend([MEM_ERR, MEM_ERR])
    for _ in range(4):
        tick(gen)
    uid, replay, _rem, _kw, lp, _tc = gen._unprocessed_sequences[0]
    assert uid == 8 and replay == [4, 5, 6, 21, 22]
    assert lp[0] is not procs[0]
    # An APC hit prefills only the uncached tail, so the replay's first
    # call sees just that.
    out = lp[0](tg.mx.array([22]), tg.mx.zeros((1, 32))).reshape(-1)
    assert {t: -v for t, v in enumerate(out.tolist()) if v} == {
        21: 1.5, 22: 1.5}


def test_a_rebuilt_row_keeps_its_row_settings(monkeypatch):
    """A row the guard retires and requeues keeps its uid, so it keeps its
    sampler and logprob settings: a greedy logprob row comes back greedy,
    with logprobs, in a generator whose default row samples."""
    import mlx.core as mx

    from gmlx._vendor.mlx_lm.models import llama
    from gmlx._vendor.mlx_vlm.utils import StoppingCriteria
    from gmlx.models.vlm_text_only import TextOnlyModel
    from gmlx.serve.patches.sampling import _FastPositionedSampler
    from gmlx.serve.replay_prompt import embed_text
    from gmlx.serve.row_sampling import RowSettings

    monkeypatch.setenv("GMLX_PREFILL_DECAY", "0")
    monkeypatch.setenv("GMLX_CB_PHASE", "0")
    mx.random.seed(0)
    model = TextOnlyModel(llama.Model(llama.ModelArgs(
        model_type="llama", hidden_size=32, num_hidden_layers=2,
        intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
        rms_norm_eps=1e-5, vocab_size=64)))
    lm = model.language_model
    proc = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
        stopping_criteria=StoppingCriteria([], None)))
    gen = ar.BatchGenerator(lm, proc, sampler=_FastPositionedSampler(temperature=8.0),
                            greedy_sampling=False, prefill_step_size=None,
                            logprobs_cap=3)
    prompt = [3, 9, 4, 7]
    rs = RowSettings(logprobs=True, top_k=3)
    (uid,) = gen.insert([prompt], 8, prompt_kwargs=[
        {"inputs_embeds": lm.input_embeds(mx.array([prompt]))}], row_settings=[rs])
    st = tg._state(gen)
    tg._harvest_pending(gen, st)
    delivered = []
    for _ in range(3):
        delivered += [r.token for r in gen.next()[1]]
    st.ledger[uid].committed = list(delivered)
    gen._kq_embed_text = lambda ids, settings: embed_text(model, ids, settings)
    tg._rebuild_row(gen, st, uid)
    assert gen._row_settings[uid] is rs
    out = []
    while gen.has_work:
        out += gen.next()[1]
    gen.close()
    assert out and all(r.uid == uid for r in out)
    for r in out:
        assert r.token_logprob is not None and len(r.top_logprobs) == 3
        assert r.token == r.top_logprobs[0][0]          # greedy


def test_a_rebuilt_adapted_row_keeps_its_scales(monkeypatch, engine_seams):
    """In rows mode a row the guard retires and requeues keeps its uid, so
    its RowLora stays in the generator's store and each forward after the
    rebuild publishes the row's own strengths. The delivered tokens are
    embedded at those strengths too."""
    import mlx.core as mx
    import numpy as np

    from gmlx import lora_rows
    from gmlx._vendor.mlx_lm.models import llama
    from gmlx._vendor.mlx_vlm.utils import StoppingCriteria
    from gmlx.models.vlm_text_only import TextOnlyModel
    from gmlx.serve.lora_request import RowLora
    from gmlx.serve.replay_prompt import embed_text
    from gmlx.serve.row_sampling import RowSettings

    monkeypatch.setenv("GMLX_PREFILL_DECAY", "0")
    monkeypatch.setenv("GMLX_CB_PHASE", "0")
    mx.random.seed(0)
    model = TextOnlyModel(llama.Model(llama.ModelArgs(
        model_type="llama", hidden_size=32, num_hidden_layers=2,
        intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
        rms_norm_eps=1e-5, vocab_size=64)))
    lm = model.language_model
    seen = []
    forward = type(lm).__call__

    def recording(self, *a, **kw):
        seen.append(lora_rows.row_scales(0).tolist())
        return forward(self, *a, **kw)

    monkeypatch.setattr(type(lm), "__call__", recording)
    seams = engine_seams.snapshot()
    lora_rows.install_row_channel()
    lora_rows.configure("rows", 1)
    try:
        proc = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
            stopping_criteria=StoppingCriteria([], None)))
        gen = ar.BatchGenerator(lm, proc, prefill_step_size=None)
        prompt = [3, 9, 4, 7]
        lora = RowLora((0.75,), np.asarray((0.75,), np.float32), 5, "m")
        (uid,) = gen.insert([prompt], 8, prompt_kwargs=[
            {"inputs_embeds": lm.input_embeds(mx.array([prompt]))}],
            row_settings=[RowSettings(lora=lora)])
        st = tg._state(gen)
        tg._harvest_pending(gen, st)
        delivered = []
        for _ in range(3):
            delivered += [r.token for r in gen.next()[1]]
        st.ledger[uid].committed = list(delivered)
        embedded = []
        outer = model.get_input_embeddings

        def recording_embed(ids, pixel_values=None, **kw):
            embedded.append(lora_rows.row_scales(0).tolist())
            return outer(ids, pixel_values, **kw)

        model.get_input_embeddings = recording_embed
        gen._kq_embed_text = lambda ids, rs: embed_text(model, ids, rs)
        tg._rebuild_row(gen, st, uid)
        assert embedded == [[0.75]]
        assert gen._row_settings[uid].lora is lora
        seen.clear()
        while gen.has_work:
            gen.next()
        gen.close()
        assert seen and all(row == [0.75] for row in seen)
    finally:
        lora_rows.configure("static", 1)
        engine_seams.restore(seams)


def test_resumed_processors_resume_every_processor_that_can():
    """A grammar processor and its thinking wrapper resume from the
    delivered tokens, as the penalties do; any other processor is kept."""
    from gmlx._vendor.mlx_vlm.structured import (
        LLGuidanceLogitsProcessor,
        ThinkingAwareLogitsProcessor,
    )

    seen = []

    class _Resumable:
        def __init__(self, name):
            self.name = name

        def resumed(self, committed):
            seen.append((self.name, list(committed)))
            return self.name + "'"

    def plain(tokens, logits):
        return logits

    assert hasattr(LLGuidanceLogitsProcessor, "resumed")
    assert hasattr(ThinkingAwareLogitsProcessor, "resumed")
    lp = [_Resumable("grammar"), plain, _Resumable("wrapper")]
    out = tg._resumed_processors(lp, [5, 6])
    assert out == ["grammar'", plain, "wrapper'"]
    assert seen == [("grammar", [5, 6]), ("wrapper", [5, 6])]


def _salvaged(err, *responses):
    # A fresh error of the same kind, so no salvage outlives its test.
    e = (remote_error(err.status, err.message, peer=err.peer)
         if isinstance(err, ClusterRemoteError) else RuntimeError(str(err)))
    e._kq_salvage = list(responses)
    return e


def test_a_contained_refusal_delivers_its_salvage(wrapped, monkeypatch):
    """What the failed tick computed goes out: the guard returns it and
    the ledger holds it, and a salvaged finish closes the row."""
    gen, script, drains = wrapped
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    gen._generation_batch = FakeGB([7, 8], [1, 1])
    script.append(([], [resp(7, 11), resp(8, 21)]))
    tick(gen)
    salvage = [resp(7, 12), resp(8, 22, finish="stop")]
    script.append(_salvaged(MEM_ERR, *salvage))
    assert tick(gen) == ([], salvage)
    st = gen._kq_tick_guard
    assert st.ledger[7].committed == [11, 12]
    assert 8 not in st.ledger
    assert drains == ["engine-tick"] and st.fail_streak == 1


def test_a_command_buffer_oom_sends_no_salvage(wrapped, monkeypatch):
    """A command buffer that ran out of memory spoiled its outputs, so
    nothing it computed goes out."""
    gen, script, _ = wrapped
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    script.append(_salvaged(OOM_ERR, resp(7, 11)))
    assert tick(gen) == ([], [])
    assert gen._kq_tick_guard.ledger[7].committed == []


def test_salvage_is_harvested_before_a_rebuild(wrapped, monkeypatch):
    """A row rebuilt on the strike that salvaged its token replays it."""
    gen, script, _ = wrapped
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    gen._generation_batch = FakeGB([7, 8], [3, 5])
    script.append(([], [resp(7, 11), resp(8, 21)]))
    tick(gen)
    script.append(MEM_ERR)
    tick(gen)
    script.append(_salvaged(MEM_ERR, resp(8, 22)))
    _, out = tick(gen)
    assert [r.token for r in out] == [22] and gen.removed == [8]
    uid, replay, remaining, *_ = gen._unprocessed_sequences[0]
    assert uid == 8 and replay == [4, 5, 6, 9, 9, 9, 21, 22]
    assert remaining == 14


def test_salvage_rides_the_exception_ahead_of_inner_frames():
    e = RuntimeError(MEM_ERR)
    tg.salvage(e, [1, 2])
    tg.salvage(e, [0], ahead=True)
    tg.salvage(e, [])
    assert e._kq_salvage == [0, 1, 2]


class _Rewinding:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def rewind(self, delivered):
        self.calls.append(list(delivered))
        if self.fail:
            raise RuntimeError("rewind broke")


def _ledger(st, uid, prompt, committed, *, max_tokens=16, lp=None, tc=None):
    row = tg._Row(prompt, max_tokens, {"k": uid}, lp, tc)
    row.committed = list(committed)
    st.ledger[uid] = row
    return row


def test_requeue_rebuilds_rows_from_the_ledger_in_order():
    """The helper every requeue goes through: rewind, resumed processors,
    the rebuilt set, and the group at the head of the queue in order."""
    from gmlx.gen.penalties import OutputPenalty

    gen = FakeGen([(99, [0], 4, {}, None, None)], FakeGB([], []))
    st = tg._TickState()
    tc = _Rewinding()
    pen = OutputPenalty(1.5)
    _ledger(st, 7, [1, 2], [11, 12], lp=[pen], tc=tc)
    _ledger(st, 8, [3], [], tc=_Rewinding())
    _ledger(st, 9, [4], [41, 42], max_tokens=2)       # budget spent
    done = tg._requeue(gen, st, [7, 5, 9, 8])          # 5 has no entry
    assert done == [7, 8]
    assert [e[0] for e in gen._unprocessed_sequences] == [7, 8, 99]
    uid, replay, remaining, kw, lp, crit = gen._unprocessed_sequences[0]
    assert (replay, remaining, kw, crit) == ([1, 2, 11, 12], 14, {"k": 7}, tc)
    assert lp[0] is not pen and isinstance(lp[0], OutputPenalty)
    assert tc.calls == [[11, 12]]
    assert st.ledger[8].tc.calls == [[]]
    assert st.rebuilt == {7, 8}
    assert 9 not in st.ledger


def test_forget_drops_the_entry_and_the_rebuilt_mark():
    gen = FakeGen([], FakeGB([], []))
    tg.forget(gen, 7)                       # no tick-guard state: a no-op
    assert not hasattr(gen, "_kq_tick_guard")
    st = tg._state(gen)
    _ledger(st, 7, [1, 2], [11])
    _ledger(st, 8, [3], [])
    st.rebuilt.update({7, 8})
    tg.forget(gen, 7)
    tg.forget(gen, 99)                      # an unknown uid is fine
    assert set(st.ledger) == {8}
    assert st.rebuilt == {8}


@pytest.mark.parametrize("tc", [object(), _Rewinding(fail=True)],
                         ids=["no-rewind", "rewind-raises"])
def test_rebuild_row_requeues_whatever_its_criteria_does(tc):
    gen = FakeGen([], FakeGB([8], [2]))
    st = tg._TickState()
    _ledger(st, 8, [3, 4], [5], tc=tc)
    tg._rebuild_row(gen, st, 8)
    assert gen.removed == [8]
    assert gen._unprocessed_sequences[0][:3] == (8, [3, 4, 5], 15)


def test_rebuild_row_rewinds_the_criteria_to_the_delivered_tokens(
        wrapped, monkeypatch):
    gen, script, _ = wrapped
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    tc = _Rewinding()
    gen._unprocessed_sequences[1] = (8, [4, 5, 6], 16, {}, None, tc)
    gen._generation_batch = FakeGB([7, 8], [1, 3])
    script.append(([], [resp(7, 11), resp(8, 21)]))
    script.extend([MEM_ERR, MEM_ERR])
    for _ in range(3):
        tick(gen)
    assert gen.removed == [8] and tc.calls == [[21]]


def _closing_hook():
    from gmlx.gen.thinking_budget import MTPFinishThinking

    hook = MTPFinishThinking(end_seq=(9,), skip_ids=[], reclose_ids=[9],
                             forced_ids=[5, 6, 9], budget=0, start_seq=(8,),
                             start_in_thinking=True)
    assert hook.take_first() == 5 and hook.closing()
    return hook


def test_mid_close_reads_the_criteria_and_the_hook():
    plain = types.SimpleNamespace(closing=lambda: True)
    assert tg.mid_close(tg._Row([1], 4, {}, None, plain))
    hook = _closing_hook()
    carrier = types.SimpleNamespace(_kq_mtp_hook=hook)
    assert tg.mid_close(tg._Row([1], 4, {}, None, carrier))
    hook.stand_down()
    assert not tg.mid_close(tg._Row([1], 4, {}, None, carrier))
    assert not tg.mid_close(tg._Row([1], 4, {}, None, None))
    assert not tg.mid_close(tg._Row([1], 4, {}, None, object()))


# Replays through a real generator: the delivered tokens reach the KV.

_PROMPTS = [[3, 9, 4, 7], [5, 1, 8, 2, 6, 11, 13]]


def _replay_engine(monkeypatch, apc=None):
    import mlx.core as mx

    from gmlx._vendor.mlx_lm.models import llama
    from gmlx._vendor.mlx_vlm.utils import StoppingCriteria
    from gmlx.models.vlm_text_only import TextOnlyModel
    from gmlx.serve.replay_prompt import embed_text

    monkeypatch.setenv("GMLX_PREFILL_DECAY", "0")
    monkeypatch.setenv("GMLX_CB_PHASE", "0")
    mx.random.seed(0)
    model = TextOnlyModel(llama.Model(llama.ModelArgs(
        model_type="llama", hidden_size=32, num_hidden_layers=2,
        intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
        rms_norm_eps=1e-5, vocab_size=64)))
    proc = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
        stopping_criteria=StoppingCriteria([], None)))
    gen = ar.BatchGenerator(model.language_model, proc,
                            sampler=lambda lp: mx.argmax(lp, axis=-1),
                            prefill_step_size=None, apc_manager=apc)
    gen._kq_embed_text = lambda ids, rs: embed_text(model, ids, rs)

    def kwargs(ids):
        feats = model.get_input_embeddings(mx.array([ids]), None).to_dict()
        out = {k: v for k, v in feats.items() if v is not None}
        if apc is not None:
            out["_apc_semantic_hash"] = 0
        return out
    return gen, kwargs


def _replay_run(monkeypatch, prompts, *, retire_at=(), stagger=False,
                apc=None, how="rebuild"):
    """Drive the rows to the end. At each tick in ``retire_at`` every row
    is retired and requeued, through ``_rebuild_row`` one by one or through
    ``_requeue`` as a group. Returns each row's tokens."""
    gen, kwargs = _replay_engine(monkeypatch, apc)
    first = prompts[:1] if stagger else prompts
    uids = gen.insert([list(p) for p in first], 12,
                      prompt_kwargs=[kwargs(p) for p in first])
    st = tg._state(gen)
    tg._harvest_pending(gen, st)
    got = {u: [] for u in uids}
    ticks = 0
    try:
        while gen.has_work:
            if stagger and ticks == 1:
                (u2,) = gen.insert([list(prompts[1])], 12,
                                   prompt_kwargs=[kwargs(prompts[1])])
                tg._harvest_pending(gen, st)
                uids.append(u2)
                got[u2] = []
            out = gen.next()[1]
            tg._harvest_responses(st, out)
            for r in out:
                got[r.uid].append(r.token)
            ticks += 1
            if ticks in retire_at:
                live = [u for u in uids if u in st.ledger]
                if how == "rebuild":
                    for u in live:
                        tg._rebuild_row(gen, st, u)
                else:
                    for u in live:
                        gen.remove(u)
                    assert tg._requeue(gen, st, live) == live
    finally:
        gen.close()
    return got


def test_a_rebuilt_row_resumes_where_it_stopped(monkeypatch):
    ref = _replay_run(monkeypatch, _PROMPTS[:1])
    assert _replay_run(monkeypatch, _PROMPTS[:1], retire_at=(4,)) == ref


def test_rows_with_different_growth_requeue_together(monkeypatch):
    ref = _replay_run(monkeypatch, _PROMPTS, stagger=True)
    got = _replay_run(monkeypatch, _PROMPTS, stagger=True, retire_at=(4,),
                      how="group")
    assert got == ref


def test_a_row_requeued_twice_extends_from_its_prompt(monkeypatch):
    ref = _replay_run(monkeypatch, _PROMPTS[:1])
    assert _replay_run(monkeypatch, _PROMPTS[:1], retire_at=(4, 8)) == ref


def test_a_replay_that_hits_its_stored_prompt_resumes(monkeypatch):
    """The prompt is in APC after its prefill, so the replay's lookup hits
    it, and the suffix it prefills is the delivered tokens."""
    from gmlx._vendor.mlx_vlm.apc import APCManager

    monkeypatch.setenv("APC_EXACT_MIN_TOKENS", "1")
    prompt = [list(range(3, 23))]
    ref = _replay_run(monkeypatch, prompt,
                      apc=APCManager(num_blocks=64, block_size=4))
    apc = APCManager(num_blocks=64, block_size=4)
    picks = []
    orig = ar.BatchGenerator._apc_pick_for

    def pick(self, seq):
        out = orig(self, seq)
        picks.append(out["prefix_len"] if out else 0)
        return out

    monkeypatch.setattr(ar.BatchGenerator, "_apc_pick_for", pick)
    assert _replay_run(monkeypatch, prompt, apc=apc, retire_at=(4,)) == ref
    assert 20 in picks


class _Embedder:
    def __init__(self, fail_for=()):
        self.fail_for = set(fail_for)
        self.calls = []

    def __call__(self, ids, settings):
        import mlx.core as mx

        self.calls.append(list(ids))
        if ids[0] in self.fail_for:
            raise RuntimeError("embed broke")
        return {"inputs_embeds": mx.zeros((1, len(ids), 4))}


def _embeds_row(st, uid, prompt, committed):
    import mlx.core as mx

    row = _ledger(st, uid, prompt, committed)
    row.kwargs = {"inputs_embeds": mx.zeros((1, len(prompt), 4))}
    return row


@pytest.mark.parametrize("embedder", [None, _Embedder(fail_for=[11])],
                         ids=["no-embedder", "embedder-raises"])
def test_a_row_that_cannot_replay_fails_alone(monkeypatch, embedder):
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append((uid, info))])
    gen = FakeGen([], FakeGB([], []))
    if embedder is not None:
        gen._kq_embed_text = embedder
    st = tg._TickState()
    _embeds_row(st, 7, [1, 2], [11])
    _ledger(st, 8, [3], [])                          # nothing delivered
    _embeds_row(st, 9, [4, 5], [21, 22])
    done = tg._requeue(gen, st, [7, 8, 9])
    assert [f[0] for f in failed] == ([7, 9] if embedder is None else [7])
    assert "replay unsupported" in failed[0][1]["error"]
    assert done == [u for u in (7, 8, 9) if u not in {f[0] for f in failed}]
    assert [e[0] for e in gen._unprocessed_sequences] == done
    assert gen.removed == []
    assert all(u not in st.ledger for u, _ in failed)
    if embedder is not None:
        e9 = gen._unprocessed_sequences[-1]
        assert e9[0] == 9 and e9[3]["inputs_embeds"].shape == (1, 4, 4)


def test_requeue_evaluates_nothing(monkeypatch):
    """The replay kwargs are a graph: the requeue runs no eval."""
    import mlx.core as mx

    gen = FakeGen([], FakeGB([], []))

    def lazy(ids, settings):
        return {"inputs_embeds": mx.ones((1, len(ids), 4)) * 2}

    gen._kq_embed_text = lazy
    st = tg._TickState()
    row = _embeds_row(st, 7, [1, 2, 3], [11, 12])
    row.kwargs["position_ids"] = mx.arange(3)[None]
    evals = []
    monkeypatch.setattr(mx, "eval", lambda *a, **k: evals.append(a))
    monkeypatch.setattr(mx, "async_eval", lambda *a, **k: evals.append(a))
    assert tg._requeue(gen, st, [7]) == [7]
    assert evals == []


def test_a_requeue_that_raises_fails_the_row(monkeypatch):
    """Whatever escapes the requeue after the remove fails the row through
    the callbacks: the governor would drop it with no word."""
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    gen = FakeGen([], FakeGB([7], [1]))
    st = tg._TickState()
    _ledger(st, 7, [1, 2], [11])
    orig = tg._requeue

    def splice_then_raise(gen, st, uids):
        orig(gen, st, uids)
        raise RuntimeError("after the splice")

    monkeypatch.setattr(tg, "_requeue", splice_then_raise)
    tg._rebuild_row(gen, st, 7)
    assert gen.removed == [7] and failed == [7]
    assert gen._unprocessed_sequences == []
    assert 7 not in st.ledger and 7 not in st.rebuilt


def _broken(err, *, decode=(), prefill=None, meta=None):
    e = RuntimeError(str(err))
    if decode:
        tg.mark_broken(e, decode)
    if prefill is not None:
        tg.mark_prefill_broken(e, prefill, apc_meta=meta)
    return e


def _admitted(gen, script, *responses):
    """One good tick that harvests the queue into the ledger, then the
    queue empties as an admission would."""
    script.append(([], list(responses)))
    tick(gen)
    gen._unprocessed_sequences = []


def _queue(gen):
    return [(e[0], e[1], e[2]) for e in gen._unprocessed_sequences]


def test_broken_decode_rows_are_rebuilt_on_the_first_strike(
        wrapped, monkeypatch):
    gen, script, _ = wrapped
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    gen._generation_batch = FakeGB([7, 8], [1, 1])
    tc = _Rewinding()
    _admitted(gen, script, resp(7, 11), resp(8, 21))
    gen._kq_tick_guard.ledger[8].tc = tc
    script.append(_broken(MEM_ERR, decode=[7, 8]))
    assert tick(gen) == ([], [])
    st = gen._kq_tick_guard
    assert gen.removed == [7, 8]
    assert _queue(gen) == [(7, [1, 2, 3, 11], 15),
                           (8, [4, 5, 6, 9, 9, 9, 21], 15)]
    assert tc.calls == [[21]]
    assert st.rebuilt == {7, 8} and st.fail_streak == 1


def test_a_strike_that_rebuilt_rows_picks_no_victim(wrapped, monkeypatch):
    gen, script, _ = wrapped
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    gen._generation_batch = FakeGB([7, 8], [1, 5])
    _admitted(gen, script, resp(7, 11), resp(8, 21))
    script.append(MEM_ERR)
    tick(gen)
    script.append(_broken(MEM_ERR, decode=[7]))
    tick(gen)
    st = gen._kq_tick_guard
    assert gen.removed == [7]           # row 8 is larger, and kept
    assert st.fail_streak == 2
    assert [e[0] for e in gen._unprocessed_sequences] == [7]


def test_the_group_rule_fails_one_row_per_repeat(wrapped, monkeypatch):
    """Rows 7 and 8 were rebuilt before: only the larger fails, by prompt
    plus delivered. A one-row group rebuilt before fails that row."""
    gen, script, _ = wrapped
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    gen._unprocessed_sequences.append((9, [7] * 20, 16, {}, None, None))
    gen._generation_batch = FakeGB([7, 8, 9], [1, 1, 1])
    _admitted(gen, script, resp(7, 11), resp(8, 21), resp(9, 31))
    st = gen._kq_tick_guard
    st.ledger[7].committed += [12] * 4      # 3 + 5 = 8 against 6 + 1 = 7
    st.rebuilt |= {7, 8}
    script.append(_broken(MEM_ERR, decode=[7, 8, 9]))
    tick(gen)
    assert failed == [7]
    assert gen.removed == [7, 8, 9]         # the failed row is not removed twice
    assert [e[0] for e in gen._unprocessed_sequences] == [8, 9]
    assert 7 not in st.ledger

    gen._unprocessed_sequences = []
    gen._generation_batch = FakeGB([8], [1])
    script.append(_broken(MEM_ERR, decode=[8]))
    tick(gen)
    assert failed == [7, 8] and gen._unprocessed_sequences == []


class _PromptBatch:
    def __init__(self, uids):
        self.uids = list(uids)
        self._apc_harvest_enabled = True
        self._apc_meta = [{"apc_blocks": [1]}]
        self.released = 0

    def _release_apc_meta_blocks(self):
        self.released += 1


class _Apc:
    def __init__(self):
        self.released = []

    def release(self, blocks):
        self.released.append(list(blocks))


def test_broken_prompt_batch_rows_drop_the_batch_and_requeue(
        wrapped, monkeypatch):
    gen, script, _ = wrapped
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    _admitted(gen, script)
    tcs = {u: _Rewinding() for u in (7, 8)}
    for u, tc in tcs.items():
        gen._kq_tick_guard.ledger[u].tc = tc
    pb = gen._prompt_batch = _PromptBatch([8, 7])
    script.append(_broken(MEM_ERR, prefill=[8, 7]))
    tick(gen)
    assert gen._prompt_batch is None
    assert pb.released == 1 and pb._apc_meta == []
    assert not pb._apc_harvest_enabled
    assert _queue(gen) == [(8, [4, 5, 6, 9, 9, 9], 16), (7, [1, 2, 3], 16)]
    assert tcs[7].calls == [[]] and tcs[8].calls == [[]]
    assert gen.removed == []


def test_rows_taken_for_an_unbuilt_prompt_batch_release_their_blocks(
        wrapped, monkeypatch):
    gen, script, _ = wrapped
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    _admitted(gen, script)
    gen._prompt_batch = None
    gen.apc_manager = _Apc()
    meta = [{"apc_blocks": [3, 4]}, None]
    script.append(_broken(MEM_ERR, prefill=[7, 8], meta=meta))
    tick(gen)
    assert gen.apc_manager.released == [[3, 4]]
    assert [e[0] for e in gen._unprocessed_sequences] == [7, 8]


def test_a_half_extended_decode_batch_is_dropped_whole(wrapped, monkeypatch):
    """extend threw after it began to change the batch: no filter can run
    on it, so it is swapped for an empty one and every row requeues."""
    gen, script, _ = wrapped
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    gb = gen._generation_batch = FakeGB([7], [1])
    _admitted(gen, script, resp(7, 11))
    gb.uids.append(8)
    gb._kq_extending = True
    empty = FakeGB([], [])
    gen._kq_empty_generation_batch = (
        lambda: setattr(gen, "_generation_batch", empty))
    gen._prompt_batch = _PromptBatch([])
    script.append(_broken(MEM_ERR, decode=[7], prefill=[8]))
    tick(gen)
    assert gen._generation_batch is empty and gen.removed == []
    assert gen._prompt_batch is None
    assert _queue(gen) == [(7, [1, 2, 3, 11], 15),
                           (8, [4, 5, 6, 9, 9, 9], 16)]


# A command buffer failure: nothing the engine holds is valid.


class _Spoiled(FakeGB):
    """A decode batch whose state a failed buffer spoiled: evaluating or
    filtering it is the bug."""

    def _eval_pending_state(self):
        raise AssertionError("evaluated a spoiled batch")

    def filter(self, keep):
        raise AssertionError("filtered a spoiled batch")


def _droppable(gen, seen):
    from gmlx.cache import snapshot

    def empty():
        seen.append(snapshot._RETIRE_BLOCKED[0])
        gen._generation_batch = FakeGB([], [])
    gen._kq_empty_generation_batch = empty


@pytest.mark.parametrize("err", [OOM_ERR, TIMEOUT_ERR, PEER_OOM_ERR],
                         ids=["cb-oom", "gpu-fault", "peer-oom"])
def test_a_command_buffer_failure_requeues_every_row(wrapped, monkeypatch, err):
    gen, script, drains = wrapped
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    gen._generation_batch = FakeGB([7], [1])
    _admitted(gen, script, resp(7, 11))
    gen._generation_batch = _Spoiled([7], [2])
    pb = gen._prompt_batch = _PromptBatch([8])
    seen = []
    _droppable(gen, seen)
    script.append(_salvaged(err, resp(7, 12)))
    assert tick(gen) == ([], [])
    st = gen._kq_tick_guard
    assert st.ledger[7].committed == [11]           # the salvage is dropped
    assert gen.removed == [] and seen == [1]        # blocked while dropping
    assert gen._prompt_batch is None and pb.released == 1
    assert _queue(gen) == [(7, [1, 2, 3, 11], 15),
                           (8, [4, 5, 6, 9, 9, 9], 16)]
    assert st.rebuilt == {7, 8}
    from gmlx.cache import snapshot
    assert snapshot._RETIRE_BLOCKED[0] == 0
    if err is TIMEOUT_ERR:
        # A second fault still propagates.
        script.append(TIMEOUT_ERR)
        with pytest.raises(RuntimeError):
            tick(gen)
    else:
        assert st.fail_streak == 1


def test_two_command_buffer_ooms_fail_only_the_largest_rebuilt_row(
        wrapped, monkeypatch):
    gen, script, _ = wrapped
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    gen._generation_batch = FakeGB([7, 8], [1, 1])
    _admitted(gen, script, resp(7, 11), resp(8, 21))
    _droppable(gen, [])
    script.append(OOM_ERR)
    tick(gen)
    assert [e[0] for e in gen._unprocessed_sequences] == [7, 8]
    # Both replay, deliver a token each, and the second failure comes.
    gen._unprocessed_sequences = []
    gen._generation_batch = FakeGB([7, 8], [2, 2])
    script.append(([], [resp(7, 12), resp(8, 22)]))
    tick(gen)
    script.append(OOM_ERR)
    tick(gen)
    assert failed == [8]                    # 6 + 2 against 3 + 2
    assert _queue(gen) == [(7, [1, 2, 3, 11, 12], 14)]
    gen._unprocessed_sequences = []
    gen._generation_batch = FakeGB([7], [3])
    script.append(([], [resp(7, 13, finish="stop")]))
    tick(gen)
    assert 7 not in gen._kq_tick_guard.ledger


def test_retirement_stores_wait_out_the_block():
    from gmlx.cache import snapshot

    calls = []

    class _Manager:
        def __getattr__(self, name):
            calls.append(name)
            raise AttributeError(name)

    with snapshot.retirement_blocked():
        with snapshot.retirement_blocked():
            assert snapshot.retirement_store(
                _Manager(), "exact", [1, 2, 3], []) == 0
        assert snapshot._RETIRE_BLOCKED[0] == 1
    assert snapshot._RETIRE_BLOCKED[0] == 0 and calls == []


@pytest.mark.parametrize("failed", [True, False], ids=["fail", "retire"])
def test_a_failed_row_leaves_no_retirement_record(failed):
    """A row failed for good never replays, so its removal stores nothing:
    a record would copy its memory back into the pool the failure was
    meant to free. A row the governor retires and requeues keeps its
    record, which its replay restores from."""
    import mlx.core as mx

    from gmlx._vendor.mlx_vlm.apc import APCManager
    from gmlx._vendor.mlx_vlm.generate.ar import GenerationBatch
    from gmlx.cache.snapshot import ckpt_lookup
    from gmlx.spec import ckpt
    from test_ckpt_plain_path import _batched_hybrid_cache

    ckpt._install_plain_ckpt_decode()
    man = APCManager(num_blocks=64, block_size=16)
    full = list(range(700, 724))
    toks = list(range(970, 986))                # row 1: 24 + 16 = 40
    gb = GenerationBatch.empty(model=None, sampler=None, stop_criteria=None)
    gb.uids = [7, 8]
    gb.max_tokens = [64, 64]
    gb._num_tokens = [0, 0]
    gb.prompt_cache = _batched_hybrid_cache([48, 40], 48)
    gb._kq_apc_retire_rows = {8: {
        "full_ids": full, "extra_hash": 0, "mode": "ckpt", "manager": man,
        "render_ctx": None, "snap_ok": True, "gen": list(toks)}}
    class _Gen:
        remove = ar.BatchGenerator.remove
        _kq_remove = ar.BatchGenerator._kq_remove

    gen = _Gen()
    gen._stream = mx.default_stream(mx.default_device())
    gen._unprocessed_sequences, gen._prompt_batch = [], None
    gen._generation_batch = gb
    st = tg._state(gen)
    st.ledger[8] = tg._Row(full, 64, {}, None, None)
    st.ledger[8].committed = list(toks)
    if failed:
        assert tg._fail_row_permanently(gen, st, 8, "governor red")
    else:
        assert tg._rebuild_row(gen, st, 8)
        assert [q[0] for q in gen._unprocessed_sequences] == [8]
    assert gb.uids == [7] and gb._kq_apc_retire_rows == {}
    got = ckpt_lookup(man, full + toks + [1], extra_hash=0)[1]
    used = man.stats_snapshot()["pool_used"]
    assert (got, used == 0) == ((0, True) if failed else (40, False))


# Injection sites (GMLX_OOM_INJECT, never set in production).


def _inject(monkeypatch, directives):
    monkeypatch.setenv("GMLX_OOM_INJECT", directives)
    monkeypatch.setattr(tg, "_INJECT_FIRED", set())
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)


def test_a_decode_throw_fires_on_the_first_decoding_tick_from_n(
        wrapped, monkeypatch):
    gen, script, _ = wrapped
    _inject(monkeypatch, "throw@2:decode")
    gen._generation_batch = FakeGB([7], [1])
    script.extend([([], [resp(7, 11)]), ([], []), ([], [resp(7, 12)]),
                   ([], [resp(7, 13)])])
    tick(gen)                                   # tick 1: before N
    assert tick(gen) == ([], [])                # tick 2 decoded nothing
    # Tick 3 decodes: the refusal comes after it, and the guard delivers
    # what the tick computed.
    assert [r.token for r in tick(gen)[1]] == [12]
    st = gen._kq_tick_guard
    assert st.fail_streak == 1 and st.injected == {("throw", 2, "decode")}
    assert [r.token for r in tick(gen)[1]] == [13]    # once
    assert st.ledger[7].committed == [11, 12, 13]


def test_a_decode_cbfail_runs_the_command_buffer_path(wrapped, monkeypatch):
    gen, script, _ = wrapped
    _inject(monkeypatch, "cbfail@2:decode")
    gen._generation_batch = FakeGB([7], [1])
    _droppable(gen, [])
    script.extend([([], [resp(7, 11)]), ([], [resp(7, 12)])])
    tick(gen)
    assert tick(gen) == ([], [])                # the tick's token is dropped
    st = gen._kq_tick_guard
    assert st.ledger[7].committed == [11]
    assert _queue(gen)[0] == (7, [1, 2, 3, 11], 15)
    assert gen.removed == []


def test_a_bare_throw_keeps_its_tick_start_meaning(wrapped, monkeypatch):
    gen, script, _ = wrapped
    _inject(monkeypatch, "throw@2,cbfail@9:decode")
    script.append(([], [resp(7, 11)]))
    tick(gen)
    assert tick(gen) == ([], [])                # nothing ran
    assert script == []
    assert gen._kq_tick_guard.injected == {("throw", 2, "")}


def test_a_prefill_throw_comes_after_a_chunk_ran(monkeypatch):
    """The prefill site raises as prompt_step returns, while the batch
    still holds its rows. After generate the rows have left the batch, so
    a throw there would lose them."""
    _inject(monkeypatch, "throw@3:prefill,cbfail@5:prefill")
    calls = []

    class _Batch:
        def prompt_step(self):
            calls.append("step")

        def generate(self):
            calls.append("generate")
            return ["first"]

    tg._install_store_owner(_Batch)
    b = _Batch()
    monkeypatch.setattr(tg, "_INJECT_TICK", [2])
    b.prompt_step()
    tg._INJECT_TICK[0] = 3
    assert b.generate() == ["first"]            # never at generate
    with pytest.raises(RuntimeError, match="metal::malloc"):
        b.prompt_step()
    assert calls == ["step", "generate", "step"]    # the chunk ran first
    b.prompt_step()                             # once
    tg._INJECT_TICK[0] = 6
    with pytest.raises(RuntimeError) as e:
        b.prompt_step()
    assert tg.is_command_buffer_failure(e.value)


def test_a_round_failure_raises_inside_the_rounds_generator(monkeypatch):
    _inject(monkeypatch, "cbfail@2:round")
    closed = []

    def rounds():
        try:
            while True:
                yield [1], None
        finally:
            closed.append(True)

    inner = rounds()
    next(inner)
    gb = types.SimpleNamespace(_rounds_iter=inner)
    gen = types.SimpleNamespace(_generation_batch=gb)
    st = tg._TickState()
    st.ticks = 1
    tg._maybe_inject(gen, st)
    assert gb._rounds_iter is inner             # before N
    st.ticks = 2
    tg._maybe_inject(gen, st)
    with pytest.raises(RuntimeError) as e:
        next(gb._rounds_iter)
    assert tg.is_command_buffer_failure(e.value)
    assert closed == [True]                     # its finally ran, as a real one
    # Each directive fires once per process, whatever the tick counter.
    gb._rounds_iter = rounds()
    st2 = tg._TickState()
    st2.ticks = 5
    tg._maybe_inject(gen, st2)
    assert not isinstance(gb._rounds_iter, tg._FailingRound)


def test_the_governor_leaves_the_guards_directives_alone(monkeypatch, caplog):
    from gmlx.serve import governor

    monkeypatch.setenv("GMLX_OOM_INJECT",
                       "throw@30:decode,cbfail@120:round,kill@9,red@4")
    monkeypatch.setattr(_mem_policy, "_inject_memo", ("", ()))
    assert governor._inject_directives() == (("red", 4),)
    assert "unparsable" not in caplog.text
