"""Tests for pause/resume, admission starvation barrier, and stream keepalive."""

from __future__ import annotations

import asyncio
import queue
from types import SimpleNamespace

from gmlx._vendor.mlx_vlm.generate import ar
from gmlx._vendor.mlx_vlm.server.generation import _AsyncBridgeQueue, _TokenIterator
from gmlx.memory import policy
from gmlx.serve import admit_gate, tick_guard as tg

GB = 10**9


class _FakeBatch:
    def __init__(self, uids: list[int], removed: list[int]):
        self.uids = uids
        self.prompt_cache: list = []
        self._removed = removed

    def __len__(self) -> int:
        return len(self.uids)

    def remove(self, idx: int) -> None:
        if 0 <= idx < len(self.uids):
            self._removed.append(self.uids.pop(idx))


def _make_gen(rows: int = 3):
    uids = list(range(rows))
    removed: list[int] = []
    batch = _FakeBatch(list(uids), removed)
    def _gen_remove(uid: int) -> bool:
        if uid in batch.uids:
            batch.uids.remove(uid)
            removed.append(uid)
            return True
        return False

    gen = SimpleNamespace(
        _generation_batch=batch,
        _prompt_batch=None,
        _unprocessed_sequences=[],
        completion_batch_size=8,
        prefill_batch_size=8,
        removed=removed,
        remove=_gen_remove,
    )
    st = tg._state(gen)
    for u in uids:
        st.ledger[u] = tg._Row([10 + u, 20 + u, 30 + u], 64, {}, None, None)
        st.ledger[u].committed = [100 + u]
    return gen, st


def test_pause_picks_newest_by_admitted_seq_and_skips_speech_and_unreplayable(monkeypatch):
    """Pause picks highest admitted_seq, skips speech and unreplayable rows
    without removing or failing them, and leaves st.rebuilt untouched."""
    gen, st = _make_gen(rows=4)
    # Row 3 is speech -> must be skipped.
    monkeypatch.setattr(tg, "speaks", lambda g, u: u == 3)
    # Row 2 has inputs_embeds without _kq_embed_text -> unreplayable, must be skipped.
    st.ledger[2].kwargs = {"inputs_embeds": object()}

    assert tg.can_pause(gen, st, 3) is False
    assert tg.can_pause(gen, st, 2) is False
    assert tg.can_pause(gen, st, 1) is True
    assert tg.can_pause(gen, st, 0) is True

    # Newest pauseable is row 1 (admitted_seq > row 0).
    assert tg.pick_newest_pauseable(gen, st) == 1
    uid = tg.pause_newest(gen)
    assert uid == 1
    assert tg.is_paused(1)
    assert tg.paused_count() == 1
    assert tg.has_paused(gen) is True
    # Paused row is NOT marked rebuilt (preserves OOM retry strike).
    assert 1 not in st.rebuilt
    # Row 2 and 3 remain untouched in the batch.
    assert set(gen._generation_batch.uids) == {0, 2, 3}
    assert tg.paused_stats()["skipped_speech_total"] >= 1


def test_fifo_resume_and_solo_anti_deadlock():
    """Paused rows resume oldest-first when room returns, and when nothing else
    is running the anti-deadlock rule reclaims and resumes the oldest row alone."""
    gen, st = _make_gen(rows=3)
    assert tg.pause_newest(gen) == 2
    assert tg.pause_newest(gen) == 1
    assert [r[0] for r in st.paused] == [2, 1]

    # Not enough room while row 0 is still running -> stays paused.
    assert tg.maybe_resume_paused(gen, 0.5 * GB, 2.0 * GB) == 0
    assert tg.paused_count() == 2

    # Room returns -> FIFO resumes uid=2 first and marks it in st.resumed_uids.
    resumed = tg.maybe_resume_paused(gen, 5.0 * GB, 2.0 * GB)
    assert resumed == 1
    assert tg.is_resumed(gen, 2) is True
    assert not tg.is_paused(2)
    assert gen._unprocessed_sequences[0][0] == 2
    # Replay entry starts from prompt + delivered tokens.
    assert gen._unprocessed_sequences[0][1] == [12, 22, 32, 102]
    assert gen._unprocessed_sequences[0][2] == 63  # max_tokens - len(delivered)

    # Clear remaining running rows and unprocessed queue to test solo anti-deadlock.
    gen._generation_batch.uids.clear()
    gen._unprocessed_sequences.clear()
    reclaimed: list[float] = []
    resumed2 = tg.maybe_resume_paused(
        gen,
        0.1 * GB,
        2.0 * GB,
        reclaim_solo_fn=lambda n: reclaimed.append(n),
    )
    assert resumed2 == 1
    assert gen._unprocessed_sequences[0][0] == 1
    assert reclaimed == [2.0 * GB]
    assert tg.paused_count() == 0


def test_forget_prunes_paused_and_resumed_uids():
    """Client disconnect/cancellation prunes paused rows cleanly."""
    gen, st = _make_gen(rows=2)
    assert tg.pause_newest(gen) == 1
    assert tg.paused_count() == 1
    tg.forget(gen, 1)
    assert tg.paused_count() == 0
    assert not tg.is_paused(1)
    assert list(st.paused) == []


def test_paused_barrier_overrides_defer_max_s_while_allowing_resumed_rows(monkeypatch):
    """While any row is paused, new arrivals are held even past GMLX_ADMIT_DEFER_MAX_S,
    while a row resumed from st.paused passes through."""
    monkeypatch.setenv("GMLX_ADMIT_DEFER_MAX_S", "0")
    gen, st = _make_gen(rows=2)
    assert tg.pause_newest(gen) == 1
    # New arrival uid=99 waiting well past defer cap is still held.
    gen._unprocessed_sequences = [(99, [1, 2], 10, {})]
    gen._kq_admit_deferred_s = {99: 999.0}
    assert policy.paused_barrier_holds(gen, (99,)) is True
    assert admit_gate._should_decline(gen) is True

    # Resumed row passes through the barrier even while another row is paused.
    st.resumed_uids.add(1)
    assert policy.paused_barrier_holds(gen, (1,)) is False


def test_batch_generator_has_work_counts_paused_rows():
    """BatchGenerator.has_work stays True while st.paused holds paused rows."""
    bg = object.__new__(ar.BatchGenerator)
    bg._unprocessed_sequences = []
    bg._prompt_batch = None
    bg._generation_batch = []
    bg._wire_stack = None
    assert bg.has_work is False

    st = tg._state(bg)
    st.paused.append((7, (7, [1, 2], 10, {}), 0.0, 0.0))
    assert bg.has_work is True
    st.paused.clear()
    assert bg.has_work is False


def test_token_iterator_loops_while_paused_and_drains_late_item(monkeypatch):
    """Both __next__ and anext keep waiting on queue timeout while paused and
    deliver a late item that arrived right as the timeout fired."""
    rq: queue.Queue = queue.Queue()
    paused_state = [True]
    monkeypatch.setattr(tg, "is_paused", lambda uid, gen=None: paused_state[0])

    it = _TokenIterator(
        rqueue=rq,
        uid=42,
        cancel_fn=lambda _u: None,
        queue_timeout=0.02,
    )

    # First timeout sees is_paused=True, loops; second puts a token and unpauses.
    orig_get = rq.get
    calls = [0]

    def scripted_get(block=True, timeout=None):
        if not block:
            return orig_get(block=False)
        calls[0] += 1
        if calls[0] == 1:
            raise queue.Empty
        if calls[0] == 2:
            paused_state[0] = False
            rq.put("token-a")
            raise queue.Empty  # simulate race: item lands right as timeout fires
        return orig_get(block=block, timeout=timeout)

    monkeypatch.setattr(rq, "get", scripted_get)
    assert next(it) == "token-a"
    assert calls[0] == 2

    # Async anext path also loops while paused and delivers once resumed.
    rq2 = _AsyncBridgeQueue()
    async_checks = [0]

    def scripted_paused_async(uid: int, gen=None) -> bool:
        async_checks[0] += 1
        if async_checks[0] == 1:
            rq2.put("token-async")
            return True
        return False

    monkeypatch.setattr(tg, "is_paused", scripted_paused_async)
    it2 = _TokenIterator(
        rqueue=rq2,
        uid=43,
        cancel_fn=lambda _u: None,
        queue_timeout=0.005,
    )

    assert asyncio.run(it2.anext()) == "token-async"
    assert async_checks[0] == 1


def test_solo_paused_row_resumes_despite_blocked_new_arrival_and_no_piggyback(monkeypatch):
    """A new arrival blocked behind the paused barrier does not deadlock a solo
    paused row, and a mixed queue [resumed, new] admits only the resumed row."""
    gen, st = _make_gen(rows=2)
    assert tg.pause_newest(gen) == 1
    # Row 0 finishes; a new arrival uid=99 arrives and sits behind the barrier.
    gen._generation_batch.uids.clear()
    gen._unprocessed_sequences = [(99, [5, 6], 10, {})]

    reclaimed: list[float] = []
    resumed = tg.maybe_resume_paused(
        gen,
        0.1 * GB,
        2.0 * GB,
        reclaim_solo_fn=lambda n: reclaimed.append(n),
    )
    assert resumed == 1
    assert gen._unprocessed_sequences[0][0] == 1
    assert tg.is_resumed(gen, 1) is True
    assert reclaimed == [2.0 * GB]

    # With another row still paused, mixed [resumed=1, new=99] blocks full batch
    # admission and flags resumed-only admission in admit_gate.
    st.paused.append((88, (88, [7, 8], 10, {}), 0.0, 0.0))
    tg._pause_mark(gen, 88, count_pause=False)
    assert policy.paused_barrier_holds(gen, (1, 99)) is True
    assert admit_gate._should_decline(gen) is False
    assert getattr(gen, "_kq_admit_resumed_only", False) is True

    # Verify _resumed_only_next shows only resumed uid=1 to orig_next and keeps 99 stashed.
    seen_pending: list[list[int]] = []

    def fake_orig(g, **kw):
        seen_pending.append([s[0] for s in g._unprocessed_sequences])
        g._unprocessed_sequences.clear()
        return ([], [])

    admit_gate._resumed_only_next(gen, fake_orig, {})
    assert seen_pending == [[1]]
    assert [s[0] for s in gen._unprocessed_sequences] == [99]


def test_pause_newest_records_victim_kv_bytes(monkeypatch):
    """pause_newest measures victim KV bytes so st.paused stores a non-zero
    estimate instead of 0.0 (preventing immediate pause/resume thrash)."""
    gen, st = _make_gen(rows=2)
    live = [4.0 * GB]
    orig_remove = gen.remove

    def remove_and_drop(uid):
        ok = orig_remove(uid)
        if ok:
            live[0] -= 1.5 * GB
        return ok

    gen.remove = remove_and_drop
    monkeypatch.setattr(policy, "live_cache_bytes", lambda g: live[0])

    uid = tg.pause_newest(gen)
    assert uid == 1
    assert st.paused[0][3] == 1.5 * GB
    # With only 1.0 GB free (< 1.5 GB est_kv), row 1 stays paused instead of thrashing.
    assert tg.maybe_resume_paused(gen, 1.0 * GB, 0.0) == 0


def test_contain_calls_on_oom_before_retry(monkeypatch):
    """tick_guard._contain invokes memory.policy.on_oom on GPU OOM errors."""
    gen, st = _make_gen(rows=2)
    called: list = []
    monkeypatch.setattr(policy, "on_oom", lambda g: called.append(g) or {})
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    tg._contain(gen, st, RuntimeError("[metal::malloc] Attempting to allocate 1 bytes"))
    assert called == [gen]


def test_mid_tick_pause_preserves_harvested_token_and_prunes_finished_row():
    """A row paused mid-tick before _harvest_responses still replays its
    emitted token on resume, and a row that finished that tick is pruned."""
    gen, st = _make_gen(rows=3)
    # Pause row 2 mid-tick (before _harvest_responses delivers token 999).
    assert tg.pause_newest(gen) == 2
    assert tg.pause_newest(gen) == 1
    assert tg.paused_count() == 2

    # Tick ends: row 2 emitted token 999; row 1 finished on that tick.
    tg._harvest_responses(
        st,
        [
            SimpleNamespace(uid=2, token=999, finish_reason=None),
            SimpleNamespace(uid=1, token=888, finish_reason="stop"),
        ],
        gen,
    )
    # Finished row 1 is pruned immediately from st.paused and _PAUSED_UIDS.
    assert not tg.is_paused(1)
    assert tg.paused_count() == 1

    # Resuming row 2 builds replay entry including harvested token 999.
    assert tg.maybe_resume_paused(gen, 10.0 * GB, 0.0) == 1
    replayed_ids = gen._unprocessed_sequences[0][1]
    assert replayed_ids[-1] == 999
    assert gen._unprocessed_sequences[0][2] == 62  # 64 - 2 committed tokens


def test_solo_resume_skips_reclaim_when_room_already_fits():
    """Solo anti-deadlock does not destroy caches when room already covers need."""
    gen, _st = _make_gen(rows=1)
    assert tg.pause_newest(gen, est_kv_bytes=1.0 * GB) == 0
    gen._generation_batch.uids.clear()
    reclaimed: list[float] = []
    assert (
        tg.maybe_resume_paused(
            gen,
            10.0 * GB,
            1.0 * GB,
            reclaim_solo_fn=lambda n: reclaimed.append(n),
        )
        == 1
    )
    assert reclaimed == []


def test_resumed_only_admit_does_not_project_blocked_new_arrivals(monkeypatch):
    """When a resumed row and a blocked new arrival share the queue with live
    decode rows, admit_gate lets the resumed row through without running
    project_admission on the blocked new arrival."""
    gen, st = _make_gen(rows=3)
    assert tg.pause_newest(gen) == 2
    assert tg.pause_newest(gen) == 1
    # Resume uid=2 while uid=1 stays paused and row 0 stays decoding.
    assert tg.maybe_resume_paused(gen, 10.0 * GB, 0.0) == 1
    gen._unprocessed_sequences.append((99, [1, 2, 3], 10, {}))

    monkeypatch.setattr(
        policy,
        "project_admission",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not project blocked arrivals")),
    )
    assert admit_gate._should_decline(gen) is False
    assert getattr(gen, "_kq_admit_resumed_only", False) is True


def test_multi_row_prefill_fail_pauses_newer_rows_and_retries_oldest_solo(monkeypatch):
    """On a multi-row prompt batch out of room at min_step, tick_guard pauses
    newer prompt rows and retries the oldest prompt row alone."""
    gen, st = _make_gen(rows=0)
    st.ledger[10] = tg._Row([1, 2, 3], 16, {}, None, None)
    st.ledger[11] = tg._Row([4, 5, 6], 16, {}, None, None)
    gen._prompt_batch = SimpleNamespace(uids=[10, 11], prefill_step_size=256)
    monkeypatch.setattr(tg, "_drop_prompt_batch", lambda g, e: setattr(g, "_prompt_batch", None))

    failed: list = []
    monkeypatch.setattr(tg, "_row_failed_callbacks", [lambda u, info: failed.append(u)])

    err = RuntimeError("out of room at min_step")
    err._kq_prefill_broken = [10, 11]
    err._kq_prefill_fail = True
    assert tg._rebuild_broken(gen, st, err) is True
    assert failed == []
    assert tg.is_paused(11)
    assert not tg.is_paused(10)
    assert tg.is_resumed(gen, 10)
    assert gen._unprocessed_sequences[0][0] == 10


def test_resumed_rows_reserve_kv_and_do_not_overcommit_on_consecutive_ticks():
    """Two 10 GB paused replies into 12 GB free resume only one while its
    prefill is still pending."""
    gen, _st = _make_gen(rows=3)
    assert tg.pause_newest(gen, est_kv_bytes=10 * GB) == 2
    assert tg.pause_newest(gen, est_kv_bytes=10 * GB) == 1
    assert tg.maybe_resume_paused(gen, 12 * GB, 0.0) == 1
    assert tg.maybe_resume_paused(gen, 12 * GB, 0.0) == 0
    assert [s[0] for s in gen._unprocessed_sequences] == [2]
    assert tg.paused_count() == 1


def test_multi_row_prefill_fail_solo_retry_blocks_re_merge_and_caps_retries(monkeypatch):
    """After splitting a failing 2-row prompt batch, the paused prompt stays
    parked while the solo retry is pending, and repeat splits fail cleanly."""
    gen, st = _make_gen(rows=0)
    for u in (10, 11):
        st.ledger[u] = tg._Row([1, 2, 3], 16, {}, None, None)
    monkeypatch.setattr(tg, "_drop_prompt_batch", lambda g, e: setattr(g, "_prompt_batch", None))

    # Round 1: splits [10, 11] -> retries 10 solo, pauses 11; next tick does NOT resume 11.
    gen._prompt_batch = SimpleNamespace(uids=[10, 11], prefill_step_size=256)
    e1 = RuntimeError("oom")
    e1._kq_prefill_broken = [10, 11]
    e1._kq_prefill_fail = True
    tg._rebuild_broken(gen, st, e1)
    assert tg.maybe_resume_paused(gen, 8 * GB, 0.0) == 0
    assert [s[0] for s in gen._unprocessed_sequences] == [10]
    assert tg.is_paused(11, gen=gen) is True

    # Round 2: if [10, 11] collide again, retry strike cap permanently fails 11.
    gen._unprocessed_sequences.clear()
    gen._prompt_batch = SimpleNamespace(uids=[10, 11], prefill_step_size=256)
    e2 = RuntimeError("oom")
    e2._kq_prefill_broken = [10, 11]
    e2._kq_prefill_fail = True
    tg._rebuild_broken(gen, st, e2)
    assert 11 not in st.ledger
    assert [s[0] for s in gen._unprocessed_sequences] == [10]


def test_multi_row_prefill_fail_respects_can_pause_for_speech_rows(monkeypatch):
    """Multi-row _kq_prefill_fail never pauses an unreplayable speaking row into
    st.paused; it fails the unreplayable row and retries the replayable row solo."""
    gen, st = _make_gen(rows=0)
    st.ledger[10] = tg._Row([1, 2, 3], 16, {}, None, None)
    st.ledger[11] = tg._Row([4, 5, 6], 16, {}, None, None)
    monkeypatch.setattr(tg, "speaks", lambda g, u: u == 11)
    monkeypatch.setattr(tg, "_drop_prompt_batch", lambda g, e: setattr(g, "_prompt_batch", None))

    gen._prompt_batch = SimpleNamespace(uids=[10, 11], prefill_step_size=256)
    err = RuntimeError("oom")
    err._kq_prefill_broken = [10, 11]
    err._kq_prefill_fail = True
    tg._rebuild_broken(gen, st, err)
    # Speaking row 11 cannot replay after drop -> failed cleanly (never paused);
    # replayable row 10 retries solo.
    assert not tg.is_paused(11, gen=gen)
    assert 11 not in st.ledger
    assert not tg.is_paused(10, gen=gen)
    assert gen._unprocessed_sequences[0][0] == 10


def test_paused_tracking_scoped_per_engine_and_clears_on_engine_gc():
    """Two engines with identical uids never collide on forget/is_paused, and
    GC of an engine immediately clears its paused entries and barrier."""
    import gc

    gen_a, _ = _make_gen(rows=3)
    gen_b, _ = _make_gen(rows=3)
    assert tg.pause_newest(gen_a, est_kv_bytes=1 * GB) == 2
    assert tg.is_paused(2, gen=gen_a) is True
    assert tg.is_paused(2, gen=gen_b) is False

    assert tg.pause_newest(gen_b, est_kv_bytes=1 * GB) == 2
    assert tg.paused_count() == 2
    tg.forget(gen_a, 2)
    assert tg.has_paused(gen_b) is True
    assert tg.is_paused(2, gen=gen_b) is True
    assert tg.is_paused(2, gen=gen_a) is False
    assert tg.paused_count() == 1

    # Dropping engine B clears paused count, barrier, and readiness immediately.
    del gen_b
    gc.collect()
    gen_c, _ = _make_gen(rows=0)
    assert tg.paused_count() == 0
    assert policy.paused_barrier_holds(gen_c, [50]) is False
    assert policy.readiness_pressure() == (False, "none")


def test_gc_of_generator_while_holding_pause_lock_never_deadlocks():
    """Collecting a BatchGenerator (or paused weakref) while the same thread
    holds _PAUSED_LOCK must never acquire _PAUSED_LOCK or deadlock."""
    import gc

    policy.install_governor()
    bg = object.__new__(ar.BatchGenerator)
    bg._unprocessed_sequences = []
    bg._prompt_batch = None
    bg._generation_batch = None
    bg._wire_stack = None
    tg._pause_mark(bg, 7)

    # Create a cyclic BatchGenerator so gc.collect() runs BatchGenerator.__del__
    # (_collected) directly while this thread holds _PAUSED_LOCK.
    cyc = object.__new__(ar.BatchGenerator)
    cyc._wire_stack = None
    cyc._self_cycle = cyc
    del bg, cyc

    with tg._PAUSED_LOCK:
        gc.collect()

    assert tg.paused_count() == 0
