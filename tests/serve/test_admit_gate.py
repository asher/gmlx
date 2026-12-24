"""Admission headroom gate: decision rules, stash nesting, projection."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from gmlx._vendor.mlx_vlm.generate import ar

import gmlx.serve.admit_gate as ag
import gmlx.serve.batch_sched as batch_sched
import gmlx.serve.memory as sm


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


class FakeKV:
    def __init__(self, rows=1, length=256, offset=100, window=None):
        self.keys = mx.zeros((rows, 4, length, 8), dtype=mx.float16)
        self.values = mx.zeros((rows, 4, length, 8), dtype=mx.float16)
        self.offset = offset
        if window is not None:
            self.max_size = window


class FakeBatch:
    def __init__(self, uids, prompt_cache):
        self.uids = list(uids)
        self.prompt_cache = prompt_cache

    def __len__(self):
        return len(self.uids)


class FakeModel:
    config = SimpleNamespace(num_attention_heads=4, model_type="faketype")


def _pending(uid, prompt_toks=300, max_toks=200):
    return (uid, [0] * prompt_toks, max_toks, {}, None, None)


class FakeGen:
    completion_batch_size = 32
    prefill_batch_size = 1
    model = FakeModel()

    def __init__(self, rows=1, pending=(1,)):
        cache = [FakeKV(rows=max(rows, 1))] if rows else []
        self._generation_batch = FakeBatch(range(100, 100 + rows), cache)
        self._prompt_batch = None
        self._unprocessed_sequences = [_pending(u) for u in pending]
        self._prompt_time_counter = 0.0
        self.admitted = []
        self.ticks = 0


def _fake_next(self, **kw):
    self.ticks += 1
    if self._unprocessed_sequences and self._prompt_batch is None:
        n = min(self.prefill_batch_size, len(self._unprocessed_sequences))
        for s in self._unprocessed_sequences[:n]:
            self.admitted.append(s[0])
        self._unprocessed_sequences = self._unprocessed_sequences[n:]
    return [], []


@pytest.fixture
def gated(monkeypatch):
    monkeypatch.setattr(ar.BatchGenerator, "_next", _fake_next)
    clock = _Clock()
    monkeypatch.setattr(ag, "time", SimpleNamespace(perf_counter=clock))
    ag.install_admit_headroom_gate()
    yield ar.BatchGenerator._next, clock


def _always_decline(monkeypatch, projected=100e9, headroom=10e9):
    monkeypatch.setattr(
        sm, "project_admission",
        lambda gen, cands: (projected, headroom, "kv 90.0"))


def test_kill_switch_skips_install(monkeypatch):
    monkeypatch.setenv("GMLX_ADMIT_HEADROOM", "0")
    monkeypatch.setattr(ar.BatchGenerator, "_next", _fake_next)
    ag.install_admit_headroom_gate()
    assert ar.BatchGenerator._next is _fake_next


def test_no_projection_admits(gated):
    wrapped, _ = gated
    g = FakeGen(rows=1)
    # fresh model: rates measurable but headroom probe may fail off-device;
    # decision errors must degrade to admission
    wrapped(g)
    assert g.admitted == [1]


def test_decline_hides_pending_and_merges_arrivals(gated, monkeypatch):
    wrapped, clock = gated
    _always_decline(monkeypatch)
    g = FakeGen(rows=1, pending=(1, 2))
    pending = g._unprocessed_sequences

    orig_fake = _fake_next

    def _next_with_arrival(self, **kw):
        self._unprocessed_sequences.append(_pending(3))
        return orig_fake(self, **kw)

    monkeypatch.setattr(ar.BatchGenerator, "_next", _next_with_arrival,
                        raising=False)
    # re-wrap: the fixture installed over _fake_next; call the wrapper we got
    for _ in range(3):
        clock.advance(0.05)
        wrapped(g)
    assert g.admitted == []  # never formed a batch
    assert g._unprocessed_sequences is pending
    assert [s[0] for s in pending[:2]] == [1, 2]  # order preserved
    assert 1 in g._kq_admit_deferred_s


def test_never_declines_idle_server(gated, monkeypatch):
    wrapped, _ = gated
    _always_decline(monkeypatch)
    g = FakeGen(rows=0)
    wrapped(g)
    assert g.admitted == [1]


def test_an_idle_server_prices_the_lone_join_it_admits(gated, monkeypatch):
    # With no row decoding the gate admits without a decision, and still
    # stamps the join's projection, which the governor charges a deep
    # lone prefill with. A batch that has finished leaves its live bytes
    # and depth behind, and the join is priced its whole KV all the same.
    import gmlx.gen.prefill_decay as pd

    wrapped, _ = gated
    monkeypatch.setattr(pd, "headroom_bytes", lambda: 10e9)
    # 100 KB per row token over an 80000-token prompt and 2000 more to
    # write, 82176 tokens on the block grid: 8.2 GB of KV in the stamp.
    rate, kv = 100e3, 100e3 * 82176
    stamps = []
    for left in ({}, {"_kq_admit_live_bytes": 20e9,
                      "_kq_admit_live_depth": 100000}):
        g = FakeGen(rows=0, pending=())
        g._unprocessed_sequences = [_pending(1, 80000, 2000)]
        g._kq_admit_kv_rates = {"FakeKV": {"rate": rate, "window": None}}
        vars(g).update(left)
        wrapped(g)
        assert g.admitted == [1]
        stamps.append(g._kq_admit_last_projection)
    assert stamps[0][2] == (1,) and stamps[0][1] >= kv
    assert stamps[1][1:] == stamps[0][1:]


def test_never_declines_with_prompt_batch_live(gated, monkeypatch):
    wrapped, _ = gated
    calls = []
    monkeypatch.setattr(sm, "project_admission",
                        lambda gen, cands: calls.append(1) or None)
    g = FakeGen(rows=1)
    g._prompt_batch = object()
    wrapped(g)
    # decision never consulted: formation impossible this tick
    assert calls == []


def test_defer_ceiling_admits_loudly(gated, monkeypatch, caplog):
    wrapped, clock = gated
    _always_decline(monkeypatch)
    monkeypatch.setenv("GMLX_ADMIT_DEFER_MAX_S", "1")
    g = FakeGen(rows=1)
    with caplog.at_level("WARNING"):
        for _ in range(5):
            clock.advance(0.6)
            wrapped(g)
    assert g.admitted == [1]
    assert any("defer ceiling" in r.message for r in caplog.records)


def test_decision_failure_degrades_to_admission(gated, monkeypatch):
    wrapped, _ = gated

    def _boom(gen, cands):
        raise RuntimeError("probe broke")

    monkeypatch.setattr(sm, "project_admission", _boom)
    g = FakeGen(rows=1)
    wrapped(g)
    assert g.admitted == [1]


def test_gate_outside_pacer_composes(monkeypatch):
    """8.6: both wrappers installed, mid-call arrival survives the nested
    stashes, and a declined tick starves the pacer of prefill work."""
    monkeypatch.setenv("GMLX_DECODE_PREFILL_RATIO", "1.0")

    def _next_with_arrival(self, **kw):
        self._unprocessed_sequences.append(_pending(9))
        return _fake_next(self, **kw)

    monkeypatch.setattr(ar.BatchGenerator, "_next", _next_with_arrival)
    clock = _Clock()
    monkeypatch.setattr(batch_sched, "time",
                        SimpleNamespace(perf_counter=clock))
    monkeypatch.setattr(ag, "time", SimpleNamespace(perf_counter=clock))
    batch_sched.install_decode_priority_sched()
    ag.install_admit_headroom_gate()
    _always_decline(monkeypatch)
    wrapped = ar.BatchGenerator._next
    g = FakeGen(rows=1, pending=(1,))
    pending = g._unprocessed_sequences
    for _ in range(3):
        clock.advance(0.05)
        wrapped(g)
    # The gated candidate is never admitted; a mid-call arrival lands in
    # the stash-tick's temp list and may be admitted by the stock body
    # that same tick (the same race exists un-gated) but is never lost.
    assert g.admitted == [9, 9, 9]
    assert g._unprocessed_sequences is pending
    assert [s[0] for s in pending] == [1]  # candidate kept its position


def _held_then_green(monkeypatch, bands):
    """Both wrappers over a stock body whose tick is 0.5 s of decode. The
    last chunk took 3 s and just ran, so the pacer owes 3 s of decode
    before the next. ``bands`` gives the governor band tick by tick: a
    hold while yellow, and a join that fits while green."""
    import gmlx.serve.governor as gov

    monkeypatch.setenv("GMLX_DECODE_PREFILL_RATIO", "1.0")
    clock = _Clock()

    def _decode_tick(self, **kw):
        clock.advance(0.5)
        return _fake_next(self, **kw)

    monkeypatch.setattr(ar.BatchGenerator, "_next", _decode_tick)
    monkeypatch.setattr(batch_sched, "time",
                        SimpleNamespace(perf_counter=clock))
    monkeypatch.setattr(ag, "time", SimpleNamespace(perf_counter=clock))
    batch_sched.install_decode_priority_sched()
    ag.install_admit_headroom_gate()
    band = iter(bands)
    monkeypatch.setattr(gov, "admission_hold_reason",
                        lambda gen: next(band) or None)
    monkeypatch.setattr(ag, "_evict_shortfall", lambda *a: False)
    monkeypatch.setattr(ag, "_evict_shortfall_held", lambda *a: False)
    _always_decline(monkeypatch, projected=1e9, headroom=10e9)
    g = FakeGen(rows=1)
    g._kq_last_chunk_time = 3.0
    g._kq_decode_since_chunk = 0.0
    return ar.BatchGenerator._next, g


def test_a_join_held_past_what_the_pacer_owes_is_taken_when_the_band_clears(
        monkeypatch, caplog):
    """The governed rung: a join held 4 s in yellow, then one green tick
    before the band turns back. The decode the hold ran pays the 3 s the
    pacer owed, so the green tick takes the join. Without it the pacer
    held the join that tick, the band turned back and held it again."""
    yellow = "governor yellow"
    wrapped, g = _held_then_green(monkeypatch, [yellow] * 8 + [""]
                                  + [yellow] * 20)
    with caplog.at_level("INFO", logger=ag._log.name):
        for _ in range(9):
            wrapped(g)
    assert g.admitted == [1]
    admits = [r.message for r in caplog.records if "admitting" in r.message]
    assert admits == ["[admit] admitting uid=[1] after 3.0s deferred"]


def test_the_admitting_line_is_logged_once_on_the_tick_that_takes_the_join(
        monkeypatch, caplog):
    """A join held 1 s, under the 3 s of decode the pacer owes: the pacer
    holds it for the rest. The admitting line comes once, on the tick the
    join is taken, not on every tick the gate lets it through."""
    yellow = "governor yellow"
    wrapped, g = _held_then_green(monkeypatch, [yellow] * 2 + [""] * 20)
    taken_at = None
    with caplog.at_level("INFO", logger=ag._log.name):
        for tick in range(1, 13):
            wrapped(g)
            if g.admitted and taken_at is None:
                taken_at = tick
                lines = sum("admitting" in r.message for r in caplog.records)
    assert g.admitted == [1]
    # 1 s of held decode and 4 paced ticks of 0.5 s pay the 3 s.
    assert taken_at == 7
    assert lines == 1
    assert sum("admitting" in r.message for r in caplog.records) == 1


def test_update_kv_rates_and_projection(monkeypatch):
    import gmlx.gen.prefill_decay as pd

    monkeypatch.setenv("GMLX_ADMIT_RESERVE_GB", "2")
    g = FakeGen(rows=1)
    kv = g._generation_batch.prompt_cache[0]
    per_tok = (kv.keys.nbytes + kv.values.nbytes) / kv.offset  # min(100,256)
    sm.update_kv_rates(g)
    rates = g._kq_admit_kv_rates
    assert rates["FakeKV"]["rate"] == pytest.approx(per_tok)
    assert g._kq_admit_live_depth == 100

    monkeypatch.setattr(pd, "headroom_bytes", lambda: 10e9)
    out = sm.project_admission(g, [_pending(2, 300, 200)])
    assert out is not None
    projected, head, parts = out
    assert head == 10e9
    # padded form: width 2, depth round_block(500) = 512
    kv_total = per_tok * 2 * 512
    kv_new = kv_total - (kv.keys.nbytes + kv.values.nbytes)
    assert projected == pytest.approx(
        kv_new + pd.score_transient_bytes(g.model, None, 500)
        + sm.admit_reserve_bytes(0), rel=0.05)
    assert "kv" in parts and "reserve" in parts
    # The governor's charge for it names the join it priced.
    assert g._kq_admit_last_projection[1:] == (projected, (2,))


class FakeBatchKV(FakeKV):
    """A batch class: an int ``_idx`` watermark, ``offset`` a per-row vector."""

    def __init__(self, rows=2, length=256, idx=100):
        super().__init__(rows=rows, length=length, offset=idx)
        self._idx = idx
        self.offset = mx.full((rows,), idx, dtype=mx.int32)


class FakeAcctKV:
    """A cache that owns its accounting; its arrays' time axis (a ring of
    1280 rows) is not its token count."""

    def __init__(self, per_token=1000.0, depth=300, row_bytes=5000.0):
        self.acct = (per_token, depth, row_bytes)
        self.keys = mx.zeros((2, 4, 1280, 8), dtype=mx.float16)
        self.offset = mx.zeros((2,), dtype=mx.int32)

    def admit_bytes(self):
        return self.acct


def test_update_kv_rates_reads_the_batch_watermark():
    g = FakeGen(rows=2)
    kv = FakeBatchKV(rows=2, idx=100)
    g._generation_batch.prompt_cache = [kv]
    sm.update_kv_rates(g)
    per_tok = (kv.keys.nbytes + kv.values.nbytes) / 100 / 2
    # the walk also counts the offset vector's few bytes
    assert g._kq_admit_kv_rates["FakeBatchKV"]["rate"] == pytest.approx(
        per_tok, rel=1e-3)
    assert g._kq_admit_live_depth == 100
    assert g._kq_admit_live_bytes == pytest.approx(
        kv.keys.nbytes + kv.values.nbytes, rel=1e-3)
    assert g._kq_admit_spec_row_const == 0


def test_update_kv_rates_counts_a_decoding_cache_once():
    # A decode step appends in place and keeps a second handle on the
    # cache's buffers. The walk counts them once, or the gate and the
    # governor price the KV of every row decoding twice.
    from gmlx.cache.kv_cache import BatchKVCache, KVCache

    row = KVCache()
    prompt = mx.zeros((1, 4, 1000, 8), dtype=mx.float16)
    row.update_and_fetch(prompt, prompt)
    kv = BatchKVCache.merge([row])
    step = mx.zeros((1, 4, 1, 8), dtype=mx.float16)
    kv.update_and_fetch(step, step)
    g = FakeGen(rows=1)
    g._generation_batch.prompt_cache = [kv]
    sm.update_kv_rates(g)
    held = sum(a.nbytes for a in (kv.keys, kv.values, kv.offset,
                                  kv.left_padding))
    assert g._kq_admit_live_bytes == held
    assert g._kq_admit_kv_rates["BatchKVCache"]["rate"] == held / 1001


def test_update_kv_rates_takes_the_cache_accounting(monkeypatch, caplog):
    import gmlx.gen.prefill_decay as pd

    g = FakeGen(rows=2)
    kv = FakeAcctKV()
    g._generation_batch.prompt_cache = [kv]
    sm.update_kv_rates(g)
    assert g._kq_admit_kv_rates["FakeAcctKV"]["rate"] == pytest.approx(500.0)
    assert g._kq_admit_live_depth == 300
    assert g._kq_admit_spec_row_const == pytest.approx(2500.0)
    assert g._kq_admit_live_bytes == pytest.approx(1000.0 * 300 + 5000.0)
    # the model reproduces the measurement at the live width: no rescale
    monkeypatch.setattr(pd, "headroom_bytes", lambda: 10e9)
    with caplog.at_level("WARNING", logger=sm._log.name):
        out = sm.project_admission(g, [_pending(2, 300, 200)])
    assert out is not None
    assert "projection rescaled" not in caplog.text


class FakeStateCache:
    """Offset-less constant-size state (GDN/conv), ArraysCache-shaped."""

    def __init__(self, rows=1):
        self.cache = [mx.zeros((rows, 4, 128, 32), dtype=mx.float16)]


def test_state_cache_is_row_const_not_rate(monkeypatch):
    import gmlx.gen.prefill_decay as pd

    monkeypatch.setenv("GMLX_ADMIT_RESERVE_GB", "2")
    g = FakeGen(rows=1)
    kv = g._generation_batch.prompt_cache[0]
    state = FakeStateCache(rows=1)
    g._generation_batch.prompt_cache.append(state)
    sm.update_kv_rates(g)
    assert "FakeStateCache" not in g._kq_admit_kv_rates
    state_bytes = state.cache[0].nbytes
    assert g._kq_admit_spec_row_const == pytest.approx(state_bytes)
    assert g._kq_admit_live_depth == 100

    monkeypatch.setattr(pd, "headroom_bytes", lambda: 10e9)
    per_tok = (kv.keys.nbytes + kv.values.nbytes) / kv.offset
    projected, head, parts = sm.project_admission(g, [_pending(2, 300, 200)])
    kv_total = per_tok * 2 * 512 + state_bytes * 2
    kv_new = kv_total - (kv.keys.nbytes + kv.values.nbytes + state_bytes)
    assert projected == pytest.approx(
        kv_new + pd.score_transient_bytes(g.model, None, 500)
        + sm.admit_reserve_bytes(0), rel=0.05)


class FakeRotKV(FakeKV):
    pass


class FakeQuantKV:
    """Quantized storage: (data, scales, biases) tuples, offset-bearing."""

    def __init__(self, rows=1, length=256, offset=100):
        self.keys = (mx.zeros((rows, 4, length, 8), dtype=mx.uint32),
                     mx.zeros((rows, 4, length, 1), dtype=mx.float16),
                     mx.zeros((rows, 4, length, 1), dtype=mx.float16))
        self.values = (mx.zeros((rows, 4, length, 8), dtype=mx.uint32),
                       mx.zeros((rows, 4, length, 1), dtype=mx.float16),
                       mx.zeros((rows, 4, length, 1), dtype=mx.float16))
        self.offset = offset


def _zoo_gen():
    g = FakeGen(rows=1)
    g._generation_batch.prompt_cache = [
        FakeKV(offset=100),
        FakeRotKV(offset=100, window=128),
        FakeQuantKV(offset=100),
        FakeStateCache(),
    ]
    return g


def test_cache_zoo_rates_and_consistency(monkeypatch, caplog):
    import gmlx.gen.prefill_decay as pd

    monkeypatch.setenv("GMLX_ADMIT_RESERVE_GB", "2")
    g = _zoo_gen()
    sm.update_kv_rates(g)
    rates = g._kq_admit_kv_rates
    assert set(rates) == {"FakeKV", "FakeRotKV", "FakeQuantKV"}
    assert rates["FakeRotKV"]["window"] == 128
    assert g._kq_admit_spec_row_const > 0  # state cache landed here

    monkeypatch.setattr(pd, "headroom_bytes", lambda: 10e9)
    with caplog.at_level("WARNING"):
        out = sm.project_admission(g, [_pending(2, 300, 200)])
    assert out is not None
    assert "projection rescaled" not in caplog.text


def test_poisoned_rate_is_rescaled(monkeypatch, caplog):
    import gmlx.gen.prefill_decay as pd

    monkeypatch.setenv("GMLX_ADMIT_RESERVE_GB", "2")
    g = FakeGen(rows=1)
    kv = g._generation_batch.prompt_cache[0]
    honest_per_tok = (kv.keys.nbytes + kv.values.nbytes) / kv.offset
    # Poison the live kind: the EWMA merge keeps only kinds present in
    # the fresh walk, so the bad rate must ride an existing kind.
    g._kq_admit_kv_rates = {"FakeKV": {"rate": 1e9, "window": None}}
    monkeypatch.setattr(pd, "headroom_bytes", lambda: 10e9)
    with caplog.at_level("WARNING"):
        projected, head, parts = sm.project_admission(
            g, [_pending(2, 300, 200)])
    assert "projection rescaled" in caplog.text
    honest_kv_new = honest_per_tok * 2 * 512 - (kv.keys.nbytes
                                                + kv.values.nbytes)
    assert projected < 10 * (honest_kv_new
                             + pd.score_transient_bytes(g.model, None, 500)
                             + sm.admit_reserve_bytes(0))


def test_understated_rate_is_rescaled_up(monkeypatch, caplog):
    import gmlx.gen.prefill_decay as pd

    monkeypatch.setenv("GMLX_ADMIT_RESERVE_GB", "2")
    g = FakeGen(rows=1)
    kv = g._generation_batch.prompt_cache[0]
    honest_per_tok = (kv.keys.nbytes + kv.values.nbytes) / kv.offset
    g._kq_admit_kv_rates = {"FakeKV": {"rate": honest_per_tok * 1e-3,
                                       "window": None}}
    monkeypatch.setattr(pd, "headroom_bytes", lambda: 10e9)
    with caplog.at_level("WARNING"):
        projected, head, parts = sm.project_admission(
            g, [_pending(2, 300, 200)])
    assert "projection rescaled" in caplog.text
    live = kv.keys.nbytes + kv.values.nbytes
    # rescale restores the honest scale: kv_total ~= live * depth growth
    assert projected >= 0.5 * (honest_per_tok * 2 * 512 - live)


def _spec_gen(rows=1):
    g = FakeGen(rows=rows)
    b = g._generation_batch
    b.hidden = mx.zeros((rows, 16, 8))            # row const
    b.first_tokens = mx.zeros((rows,), dtype=mx.int32)
    b.shared_kv_states = [mx.zeros((rows, 4, 64))]  # depth scaled
    g.draft_model = SimpleNamespace(_cache=[FakeKV(rows=rows, offset=100)])
    return g


def test_spec_state_bytes_split():
    g = _spec_gen()
    depth_scaled, row_const = sm.spec_state_bytes(g)
    dkv = g.draft_model._cache[0]
    assert depth_scaled == (g._generation_batch.shared_kv_states[0].nbytes
                            + dkv.keys.nbytes + dkv.values.nbytes)
    assert row_const == (g._generation_batch.hidden.nbytes
                         + g._generation_batch.first_tokens.nbytes)
    plain = FakeGen(rows=1)
    assert sm.spec_state_bytes(plain) == (0.0, 0.0)


def _shared_view_gen():
    """A spec batch whose shared KV views its cache's buffers, as a target's
    last full-attention layer hands its K and V to the drafter."""
    g = _spec_gen()
    kv = g._generation_batch.prompt_cache[0]
    g._generation_batch.shared_kv_states = {
        "full_attention": (kv.keys[..., :50, :], kv.values[..., :50, :])}
    return g


def _ids_by_object(*groups):
    """A stand-in for mlx_kquant.buffer_id: the arrays of a group share
    one id, and any other array has none yet."""
    ids = {id(a): n for n, group in enumerate(groups) for a in group}
    return lambda a: ids.get(id(a))


def test_spec_state_skips_shared_kv_a_cache_holds(monkeypatch):
    import mlx_kquant as kq

    g = _shared_view_gen()
    kv = g._generation_batch.prompt_cache[0]
    k_view, v_view = g._generation_batch.shared_kv_states["full_attention"]
    dkv = g.draft_model._cache[0]
    drafter = dkv.keys.nbytes + dkv.values.nbytes
    views = k_view.nbytes + v_view.nbytes
    monkeypatch.setattr(kq, "buffer_id", _ids_by_object(
        (kv.keys, k_view), (kv.values, v_view)), raising=False)
    assert sm.spec_state_bytes(g)[0] == drafter
    # A view kq cannot place yet counts in full.
    monkeypatch.setattr(kq, "buffer_id", _ids_by_object(
        (kv.keys,), (kv.values,)), raising=False)
    assert sm.spec_state_bytes(g)[0] == drafter + views
    # So does every view with a release that has no buffer_id.
    monkeypatch.delattr(kq, "buffer_id", raising=False)
    assert sm.spec_state_bytes(g)[0] == drafter + views
    # And a view of memory the cache counts fewer bytes of than the view.
    kv.keys = kv.keys[..., :10, :]
    monkeypatch.setattr(kq, "buffer_id", _ids_by_object(
        (kv.keys, k_view), (kv.values, v_view)), raising=False)
    assert sm.spec_state_bytes(g)[0] == drafter + k_view.nbytes


def test_join_prices_the_shared_kv_the_cache_holds(monkeypatch):
    # The live bytes leave out the snapshot's views of the cache, and a
    # join is still priced for them: it copies the snapshot out.
    import gmlx.gen.prefill_decay as pd
    import mlx_kquant as kq

    monkeypatch.setenv("GMLX_ADMIT_RESERVE_GB", "2")
    monkeypatch.setattr(pd, "headroom_bytes", lambda: 10e9)
    monkeypatch.delattr(kq, "buffer_id", raising=False)
    full = _shared_view_gen()
    p_full = sm.project_admission(full, [_pending(2, 300, 200)])[0]
    g = _shared_view_gen()
    kv = g._generation_batch.prompt_cache[0]
    k_view, v_view = g._generation_batch.shared_kv_states["full_attention"]
    views = k_view.nbytes + v_view.nbytes
    monkeypatch.setattr(kq, "buffer_id", _ids_by_object(
        (kv.keys, k_view), (kv.values, v_view)), raising=False)
    p = sm.project_admission(g, [_pending(2, 300, 200)])[0]
    assert g._kq_admit_spec_shared == views
    assert g._kq_admit_live_bytes == full._kq_admit_live_bytes - views
    assert g._kq_admit_kv_rates["_spec_state"]["rate"] == pytest.approx(
        full._kq_admit_kv_rates["_spec_state"]["rate"])
    assert p - p_full == pytest.approx(views)


def test_spec_state_shared_kv_on_kq_buffer_ids():
    import mlx_kquant as kq

    if not hasattr(kq, "buffer_id"):
        pytest.skip("the installed mlx-kquant has no buffer_id")
    g = _shared_view_gen()
    kv = g._generation_batch.prompt_cache[0]
    k_view, v_view = g._generation_batch.shared_kv_states["full_attention"]
    dkv = g.draft_model._cache[0]
    drafter = dkv.keys.nbytes + dkv.values.nbytes
    mx.eval(kv.keys, kv.values, k_view, v_view)
    assert sm.spec_state_bytes(g)[0] == drafter
    # A cache that moved to new memory leaves the views holding the old
    # buffer, which the cache walk no longer counts.
    kv.keys = kv.keys + 0
    kv.values = kv.values + 0
    mx.eval(kv.keys, kv.values)
    assert sm.spec_state_bytes(g)[0] == drafter + k_view.nbytes + v_view.nbytes


def test_update_kv_rates_folds_spec_state():
    g = _spec_gen()
    sm.update_kv_rates(g)
    rates = g._kq_admit_kv_rates
    depth_scaled, row_const = sm.spec_state_bytes(g)
    assert rates["_spec_state"]["rate"] == pytest.approx(
        depth_scaled / 100)  # live depth 100, one row
    assert rates["_spec_state"]["window"] is None
    kv = g._generation_batch.prompt_cache[0]
    assert g._kq_admit_live_bytes == pytest.approx(
        kv.keys.nbytes + kv.values.nbytes + depth_scaled + row_const)
    assert g._kq_admit_spec_row_const == pytest.approx(row_const)
    plain = FakeGen(rows=1)
    sm.update_kv_rates(plain)
    assert "_spec_state" not in plain._kq_admit_kv_rates
    assert plain._kq_admit_spec_row_const == 0.0


def test_projection_prices_spec_growth(monkeypatch):
    import gmlx.gen.prefill_decay as pd

    monkeypatch.setenv("GMLX_ADMIT_RESERVE_GB", "2")
    monkeypatch.setattr(pd, "headroom_bytes", lambda: 10e9)
    plain, spec = FakeGen(rows=1), _spec_gen()
    p_plain = sm.project_admission(plain, [_pending(2, 300, 200)])[0]
    p_spec = sm.project_admission(spec, [_pending(2, 300, 200)])[0]
    depth_scaled, row_const = sm.spec_state_bytes(spec)
    # spec projects extra: rate x width x depth + const x width - live spec
    extra = (depth_scaled / 100) * 2 * 512 + row_const * 2 \
        - (depth_scaled + row_const)
    assert p_spec - p_plain == pytest.approx(extra, rel=0.01)


def test_reserve_geometry_derived_after_walk(monkeypatch):
    import gmlx.memory.ceiling as mem_ceiling

    monkeypatch.delenv("GMLX_ADMIT_RESERVE_GB", raising=False)
    monkeypatch.setattr(mem_ceiling, "wired_limit_mb", lambda: 0)
    g = FakeGen(rows=1)
    sm.update_kv_rates(g)
    kv = g._generation_batch.prompt_cache[0]
    cache_bytes = kv.keys.nbytes + kv.values.nbytes
    geom = cache_bytes + g._kq_admit_live_bytes / (1 * 1)
    # Default macOS wired limit (tight=False): geometry/step without the 1 GB floor.
    assert sm.admit_reserve_bytes(120e9, g) == pytest.approx(geom)
    assert sm.admit_reserve_bytes(120e9, FakeGen(rows=1)) == 0.0
    # Tight raised limit (tight=True): legacy 1 GB floor and 5% pre-walk constant.
    assert sm.admit_reserve_bytes(120e9, g, tight=True) == pytest.approx(
        max(1e9, geom))
    assert sm.admit_reserve_bytes(120e9, FakeGen(rows=1), tight=True) == \
        pytest.approx(max(2e9, 0.05 * 120e9))
    # env still wins
    monkeypatch.setenv("GMLX_ADMIT_RESERVE_GB", "3")
    assert sm.admit_reserve_bytes(120e9, g) == 3e9
    assert sm.admit_reserve_bytes(120e9, g, tight=True) == 3e9


class _AcctKV:
    """A cache that reports its own bytes, as the kvarn classes do."""

    def __init__(self, per_token, depth):
        self.per_token, self.depth = per_token, depth

    def admit_bytes(self):
        return self.per_token, self.depth, 0.0


def test_reserve_priced_from_the_header_is_what_the_walk_measures(monkeypatch):
    """A streamed install prices the room's reserve before any batch
    exists: the header's per-layer KV costs, at a batch of 8 rows at 32k
    tokens, give the reserve the walk measures on that batch."""
    monkeypatch.delenv("GMLX_ADMIT_RESERVE_GB", raising=False)
    from gmlx.serve.mem_preflight import FixedRows

    rows, depth = 8, 32768
    layer_bpt = [2048.0, 2048.0, 8192.0]
    state = 4e6
    g = FakeGen(rows=rows)
    cache = [_AcctKV(b * rows, depth) for b in layer_bpt]
    state_cache = SimpleNamespace(admit_bytes=lambda: (0.0, 0, state * rows))
    g._generation_batch = FakeBatch(range(rows), cache + [state_cache])
    sm.update_kv_rates(g)
    walked = sm.admit_reserve_bytes(120e9, g)
    costs = [(None, b) for b in layer_bpt] + [(FixedRows(1), state)]
    assert walked > 2e9
    assert sm.priced_admit_reserve_bytes(costs, depth, rows) == \
        pytest.approx(walked)
    # Near-zero KV, as on DeepSeek V4.1, takes the walk's 1 GB floor, not
    # the 5% of the working set that stands in before a walk.
    assert sm.priced_admit_reserve_bytes([(None, 8.0)] * 40, depth, rows) == 1e9
    monkeypatch.setenv("GMLX_ADMIT_RESERVE_GB", "3")
    assert sm.priced_admit_reserve_bytes(costs, depth, rows) == 3e9


def test_cache_release_gate_arms_syncs_and_restores(monkeypatch):
    calls = []
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 777)
    monkeypatch.setattr(mx, "set_cache_limit",
                        lambda n: calls.append(("limit", n)) or 999)
    monkeypatch.setattr(mx, "synchronize",
                        lambda *a: calls.append(("sync", a)))
    with sm.cache_release_gate():
        calls.append(("body",))
    assert calls == [("limit", 777), ("body",), ("sync", ()),
                     ("limit", 999)]


def test_projection_window_caps_rotating_kinds(monkeypatch):
    import gmlx.gen.prefill_decay as pd

    monkeypatch.setenv("GMLX_ADMIT_RESERVE_GB", "2")
    g = FakeGen(rows=1)
    g._generation_batch.prompt_cache = [
        FakeKV(offset=100, window=128)]
    monkeypatch.setattr(pd, "headroom_bytes", lambda: 10e9)
    out = sm.project_admission(g, [_pending(2, 5000, 1000)])
    projected, _, _ = out
    kv = g._generation_batch.prompt_cache[0]
    per_tok = (kv.keys.nbytes + kv.values.nbytes) / 100
    # capped at round_block(128) = 256, never the 6144-token depth
    kv_new = per_tok * 2 * 256 - (kv.keys.nbytes + kv.values.nbytes)
    transient = pd.score_transient_bytes(g.model, None, 6000)
    assert projected == pytest.approx(
        kv_new + transient + sm.admit_reserve_bytes(0), rel=0.05)


class FakeGridKV(FakeKV):
    """A cache that grows on the capacity grid, as the gmlx KV caches do."""

    _kv_grid = True


def test_a_join_on_the_grid_is_priced_at_the_grid_point(monkeypatch):
    """A row 80000 tokens deep holds the grid point 80384. A join that
    takes the batch to 83000 tokens grows both rows to the next grid
    point, 88576, not to 83200, the block past it."""
    import gmlx.gen.prefill_decay as pd
    from gmlx.cache.kv_append import grid_capacity

    monkeypatch.setenv("GMLX_ADMIT_RESERVE_GB", "2")
    monkeypatch.setattr(pd, "headroom_bytes", lambda: 10e9)
    monkeypatch.setattr(pd, "score_transient_bytes", lambda *a, **k: 0.0)
    g = FakeGen(rows=1)
    kv = FakeGridKV(length=80384, offset=80000)
    g._generation_batch.prompt_cache = [kv]
    live = kv.keys.nbytes + kv.values.nbytes
    assert grid_capacity(83000, 256) == 88576

    projected, _, _ = sm.project_admission(g, [_pending(2, 82000, 1000)])

    kv_new = live / 80384 * 2 * 88576 - live
    assert projected - 2e9 == pytest.approx(kv_new, rel=1e-3)


class _LayerKV:
    """One attention layer that reports its bytes: ``per_token`` for the
    whole batch at ``depth``."""

    def __init__(self, per_token, depth):
        self.per_token, self.depth = per_token, depth

    def admit_bytes(self):
        return self.per_token, self.depth, 0.0


@pytest.mark.parametrize("rows, depth, prompt, gen",
                         [(1, 80000, 40000, 1000), (3, 40000, 1000, 80000)],
                         ids=["the-join", "the-final-depth"])
def test_a_join_reserves_its_own_caches_or_one_layer_at_the_final_depth(
        monkeypatch, rows, depth, prompt, gen):
    """16 layers of 16 KiB a row token. Beside a row 80000 deep, a join
    with a 40000 token prompt holds its own 16 layers at that prompt
    beside one live layer until the join returns: about 12 GB. Beside
    three rows 40000 deep, a short join that may write 80000 tokens takes
    the batch to that depth, where one layer at the joined width is held
    twice by a regrow: about 5 GB. The reserve held one live layer and
    one row of it, under 3 GB in both."""
    import gmlx.gen.prefill_decay as pd

    monkeypatch.delenv("GMLX_ADMIT_RESERVE_GB", raising=False)
    monkeypatch.setattr(pd, "headroom_bytes", lambda: 200e9)
    monkeypatch.setattr(pd, "score_transient_bytes", lambda *a, **k: 0.0)
    bpt, layers = 16384.0, 16
    g = FakeGen(rows=rows)
    g._generation_batch = FakeBatch(
        range(rows), [_LayerKV(bpt * rows, depth) for _ in range(layers)])
    live = layers * bpt * rows * depth

    projected, _, parts = sm.project_admission(
        g, [_pending(2, prompt, gen)])

    width, final = rows + 1, sm._round_block(max(depth, prompt + gen))
    kv_new = layers * bpt * width * final - live
    held_join = layers * bpt * sm._round_block(prompt) + bpt * rows * depth
    held_later = width * bpt * final
    want = held_join if rows == 1 else held_later
    assert want == max(held_join, held_later)
    assert projected - kv_new == pytest.approx(want, rel=1e-6)
    assert f"reserve {want / 1e9:.1f}" in parts


def test_empty_batch_projection_none():
    g = FakeGen(rows=0)
    g._generation_batch.prompt_cache = []
    assert sm.project_admission(g, [_pending(1)]) is None


def test_defer_ceiling_admits_one_row_per_tick(gated, monkeypatch):
    # past the ceiling the gate admits blind by design, but one row per
    # tick: the stock body must never form a full blind prompt batch
    wrapped, clock = gated
    _always_decline(monkeypatch)
    monkeypatch.setenv("GMLX_ADMIT_DEFER_MAX_S", "1")
    g = FakeGen(rows=1, pending=(1, 2, 3, 4, 5))
    g.prefill_batch_size = 4
    per_tick = []
    for _ in range(12):
        clock.advance(0.6)
        before = len(g.admitted)
        wrapped(g)
        per_tick.append(len(g.admitted) - before)
        assert not getattr(g, "_kq_admit_ceiling_tick", False)  # cleared
    assert max(per_tick) == 1
    assert g.admitted == [1, 2, 3, 4, 5]  # FCFS survives the trims
    # the final row admits through the stock path (nothing left to trim),
    # which rebinds the list; the trimmed ticks preserved identity
    assert g._unprocessed_sequences == []


def test_one_row_next_restore_semantics():
    g = FakeGen(rows=1, pending=(1, 2, 3))
    pending = g._unprocessed_sequences

    def consume_with_arrival(self, **kw):
        # stock body consumed the head; a handler-thread insert landed in
        # the temp list mid-call
        self._unprocessed_sequences = [_pending(9)]
        return "r"

    assert ag._one_row_next(g, consume_with_arrival, {}) == "r"
    assert g._unprocessed_sequences is pending
    assert [s[0] for s in pending] == [2, 3, 9]  # arrival at the tail

    def untouched(self, **kw):
        return "r2"

    assert ag._one_row_next(g, untouched, {}) == "r2"
    assert [s[0] for s in pending] == [2, 3, 9]  # unconsumed head kept


def test_fresh_model_projects_from_boot_rates(monkeypatch):
    import gmlx.gen.prefill_decay as pd
    import gmlx.serve.capacity as cap

    monkeypatch.setenv("GMLX_ADMIT_RESERVE_GB", "2")
    g = FakeGen(rows=0)
    monkeypatch.setattr(pd, "headroom_bytes", lambda: 10e9)
    monkeypatch.setattr(cap, "_TABLE", None)
    assert sm.project_admission(g, [_pending(2, 300, 200)]) is None
    monkeypatch.setattr(g.model, "_kq_boot_kv_costs", [(None, 1000.0)],
                        raising=False)
    out = sm.project_admission(g, [_pending(2, 300, 200)])
    assert out is not None
    projected, head, parts = out
    assert head == 10e9
    assert projected == pytest.approx(
        1000.0 * 512 + pd.score_transient_bytes(g.model, None, 500)
        + sm.admit_reserve_bytes(0), rel=0.05)
    assert "kv" in parts


def _pooled_gen(monkeypatch, projected_blocks, band=None, fits_ws=False):
    """A decoding row, a waiting request, and a prompt cache pool of two
    finished prompts: 32 idle blocks released first, then 4. The budget
    has room for 2 blocks, and each evicted block gives its bytes back."""
    import time

    from gmlx._vendor.mlx_vlm import apc
    from gmlx.cache.apc_manager import GmlxAPCManager

    import gmlx.gen.prefill_decay as pd
    import gmlx.serve.governor as gov

    monkeypatch.delenv("GMLX_GOVERNOR", raising=False)
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: 100 << 30)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 0)
    monkeypatch.setattr(pd, "streamed_tracked_bytes", lambda: 0.0)
    m = GmlxAPCManager(num_blocks=64, block_size=16)
    for start, n in ((0, 512), (1000, 64)):
        k = mx.zeros((1, 2, n, 16), mx.float16)
        m.release(m.store_kv_blocks(
            list(range(start, start + n)), [k, k], [k, k]))
    assert len(m.hash_table) == 36
    full = m.resident_bytes()
    block = full // 36

    def head():
        return 2 * block + full - m.resident_bytes()

    monkeypatch.setattr(gov, "_headroom_and_ws",
                        lambda margin: (head(), 100e9))
    def project(gen, cands):
        # Stamped for the governor's charge, as the real projection is.
        gen._kq_admit_last_projection = (
            time.perf_counter(), projected_blocks * block)
        return (projected_blocks * block,
                head() + (1e9 if fits_ws else 0), "kv")

    monkeypatch.setattr(sm, "project_admission", project)
    monkeypatch.setitem(gov._STATS, "shortfall_evictions", 0)
    g = FakeGen(rows=1)
    g.apc_manager = m
    g._kq_admit_kv_rates = {"k": {"rate": 1.0, "window": None}}
    if band is not None:
        gov._state(g).band = band
    return g, m, block


def _cold_first(m):
    out, b = [], m._free_head
    while b is not None:
        if b.block_hash is not None:
            out.append(b.block_hash)
        b = b.next
    return out


@pytest.mark.parametrize("band, fits_ws", [(0, False), (0, True), (1, False)],
                         ids=["would-defer", "fits-the-working-set",
                              "held-in-yellow"])
def test_a_join_over_budget_evicts_its_shortfall_and_admits_at_once(
        gated, monkeypatch, band, fits_ws):
    """A join 5 blocks over the budget, with a pool that holds 36. The
    gate takes the shortfall from the pool's coldest blocks and admits on
    the same tick: no deferral, and the rest of the pool stays. Without
    the eviction the join defers, or it is admitted over the governed
    budget and every join after it is held."""
    import gmlx.serve.governor as gov

    wrapped, _ = gated
    g, m, block = _pooled_gen(monkeypatch, 7, band=band, fits_ws=fits_ws)
    cold = _cold_first(m)
    full = m.resident_bytes()

    wrapped(g)

    assert g.admitted == [1]
    assert not getattr(g, "_kq_admit_deferred_s", None)
    gone = [h for h in cold if h not in m.hash_table]
    assert gone == cold[:6]
    # The shortfall is 5 blocks and 16 bytes, the slack 512 bytes: one
    # more block covers both.
    assert full - m.resident_bytes() == 6 * block
    assert gov._STATS["shortfall_evictions"] == 1


@pytest.mark.parametrize("projected_blocks, band", [(50, 0), (7, 2)],
                         ids=["pool-short", "orange"])
def test_a_shortfall_the_pool_cannot_give_leaves_it_whole_and_defers(
        gated, monkeypatch, projected_blocks, band):
    """A join the pool cannot cover takes nothing from it, and neither
    does a join under an orange hold, where the governor's own rung owns
    the pool. The join defers as before."""
    wrapped, clock = gated
    g, m, _ = _pooled_gen(monkeypatch, projected_blocks, band=band)
    for _ in range(3):
        clock.advance(0.05)
        wrapped(g)
    assert g.admitted == []
    assert 1 in g._kq_admit_deferred_s
    assert len(m.hash_table) == 36


def _with_prefix_layer(monkeypatch, g, m, block, entry_blocks):
    """Give the generator's model a drafter prefix layer of one entry per
    ``entry_blocks`` (its size in pool blocks), stored oldest first, and
    hand the headroom what the layer frees beside what the pool frees."""
    from gmlx.cache.prefix_cache import SpecPrefixCache

    import gmlx.serve.governor as gov

    layer = SpecPrefixCache(max_entries=8, max_bytes=1 << 40)
    for i, n in enumerate(entry_blocks):
        layer.store(mx.arange(i * 100, i * 100 + 64)[None], [],
                    mx.zeros((1, n * block // 4), mx.float32))
    monkeypatch.setattr(g.model, "_spec_prefix_cache", layer, raising=False)
    full, held = m.resident_bytes(), layer.governor_bytes()
    monkeypatch.setattr(gov, "_headroom_and_ws", lambda margin: (
        2 * block + full - m.resident_bytes() + held - layer.governor_bytes(),
        100e9))
    return layer


def _layer_holds(layer, start) -> bool:
    return layer.lookup(mx.arange(start, start + 65)[None]) is not None


@pytest.mark.parametrize(
    "projected_blocks, entry_blocks, admitted, pool_left, layer_left",
    [(7, (8, 8, 8), [1], 30, (0, 100, 200)),
     (50, (8, 8, 8), [1], 0, (0,)),
     (50, (4, 4), [], 36, (0, 100))],
    ids=["pool-covers", "layer-gives-the-rest", "both-short"])
def test_a_join_takes_what_the_pool_cannot_give_from_the_prefix_layer(
        gated, monkeypatch, projected_blocks, entry_blocks, admitted,
        pool_left, layer_left):
    """On a drafter server the drafter's prefix layer is evictable room
    beside the pool. A join the pool covers takes nothing from the layer.
    A join 48 blocks over the budget, with 36 in the pool and three
    8-block entries in the layer, takes the pool and then the layer's
    least recently used entries and is admitted at once; the entry used
    last stays. Without the layer it would wait out the deferral and its
    handoff. When the two cannot cover it, neither is touched."""
    wrapped, clock = gated
    g, m, block = _pooled_gen(monkeypatch, projected_blocks, band=0)
    layer = _with_prefix_layer(monkeypatch, g, m, block, entry_blocks)
    assert _layer_holds(layer, 0)           # the first turn is used again

    for _ in range(1 if admitted else 3):
        clock.advance(0.05)
        wrapped(g)

    assert g.admitted == admitted
    assert len(m.hash_table) == pool_left
    assert len(layer) == len(layer_left)
    assert all(_layer_holds(layer, s) for s in layer_left)


def test_a_join_still_held_in_yellow_keeps_its_projection_stamp(
        gated, monkeypatch):
    """Under a yellow hold the gate projects only to price an eviction. A
    join the pool cannot cover stays held with the stamp of its last
    projection, so the governor's charge for it runs out as it did. A join
    the eviction admits takes the new stamp, as any admitted join does."""
    wrapped, _ = gated
    g, _, block = _pooled_gen(monkeypatch, 50, band=1)
    old = g._kq_admit_last_projection = (1.5, 3.0 * block)
    wrapped(g)
    assert g.admitted == []
    assert g._kq_admit_last_projection is old

    g, _, block = _pooled_gen(monkeypatch, 7, band=1)
    g._kq_admit_last_projection = (1.5, 3.0 * block)
    wrapped(g)
    assert g.admitted == [1]
    assert g._kq_admit_last_projection[1] == 7 * block


def _split_join(monkeypatch, g, block, here_blocks, peer_blocks, peer_room,
                fits_ws=False):
    """Have the projection price the join as a split model's: this Mac's
    pair against the pool's governed room, as in ``_pooled_gen`` (with
    ``fits_ws`` a working set 1 GB past it), and the tightest follower,
    beta, at ``peer_blocks`` against ``peer_room``."""
    import time

    import gmlx.serve.governor as gov

    def project(gen, cands):
        gen._kq_admit_last_projection = (time.perf_counter(),
                                         here_blocks * block)
        head, _ = gov._headroom_and_ws(0.05)
        out = sm.Projection((here_blocks * block,
                             head + (1e9 if fits_ws else 0), "kv"))
        out.peer = (peer_blocks * block, peer_room * block,
                    "kv 0.0 + transient 0.0 on beta")
        return out

    monkeypatch.setattr(sm, "project_admission", project)


@pytest.mark.parametrize("band", [0, 1], ids=["green", "held-in-yellow"])
def test_a_short_follower_defers_a_join_and_evicts_nothing_here(
        gated, monkeypatch, band):
    """A split model's join whose tightest follower has no room for its
    share defers, and this Mac's pool stays whole, though the pool could
    cover this Mac's own shortfall: nothing evicted here gives the
    follower room. The deferral names the follower and its price."""
    import gmlx.serve.governor as gov

    wrapped, clock = gated
    g, m, block = _pooled_gen(monkeypatch, 7, band=band)
    _split_join(monkeypatch, g, block, 7, 12, 5)
    for _ in range(3):
        clock.advance(0.05)
        wrapped(g)
    assert g.admitted == []
    assert len(m.hash_table) == 36
    assert gov._STATS["shortfall_evictions"] == 0
    if band == 0:
        assert ag.admit_stats()["last_defer_reason"].endswith(
            "(kv 0.0 + transient 0.0 on beta) > headroom 0.0 GB")


def test_a_follower_with_room_leaves_the_governor_this_macs_join(
        gated, monkeypatch):
    """When the tightest follower has room, the governor's cover prices
    this Mac's own join: one 7 blocks over 2 of governed room takes its
    shortfall from the pool, never the follower's larger figure."""
    wrapped, _ = gated
    g, m, block = _pooled_gen(monkeypatch, 7, band=0)
    _split_join(monkeypatch, g, block, 7, 20, 30)
    full = m.resident_bytes()
    wrapped(g)
    assert g.admitted == [1]
    assert full - m.resident_bytes() == 6 * block


@pytest.mark.parametrize(
    "here_blocks, fits_ws, sheds",
    [(1, False, False), (7, False, True), (7, True, True)],
    ids=["fits-here", "short-here", "governed-short-here"])
def test_past_the_ceiling_a_short_follower_sheds_nothing_here(
        gated, monkeypatch, here_blocks, fits_ws, sheds):
    """Past the defer ceiling a join a short follower held is admitted one
    row, as any; the handoff sheds this Mac's caches only when this Mac's
    own join is short too, over its working set or, inside it, over the
    governed budget."""
    import gmlx.serve.governor as gov

    wrapped, clock = gated
    monkeypatch.setenv("GMLX_ADMIT_DEFER_MAX_S", "1")
    g, m, block = _pooled_gen(monkeypatch, 50, band=0)
    _split_join(monkeypatch, g, block, here_blocks, 12, 5, fits_ws)
    shed = []
    monkeypatch.setattr(gov, "make_room_for_admission", shed.append)
    for _ in range(5):
        clock.advance(0.6)
        wrapped(g)
    assert g.admitted == [1]
    assert (shed == [g]) is sheds
    assert len(m.hash_table) == 36


def test_partial_free_slots_admit_without_starving():
    """When 0 < free < prefill_batch_size (e.g. 9/16 active with pbs=8),
    ar.BatchGenerator, admit_gate and governor admit up to free slots instead
    of starving pending requests until prefill_batch_size slots open."""
    from types import SimpleNamespace

    from gmlx._vendor.mlx_vlm.generate import ar
    from gmlx.serve import admit_gate, governor

    class _GenBatch:
        def __init__(self, n: int):
            self.uids = list(range(n))

        def __len__(self) -> int:
            return len(self.uids)

    gen = SimpleNamespace(
        completion_batch_size=16,
        prefill_batch_size=8,
        _prompt_batch=None,
        _generation_batch=_GenBatch(9),
        _unprocessed_sequences=[
            (100 + i, [1, 2, 3], 4, {}, None, None) for i in range(10)
        ],
    )
    assert admit_gate._candidate_uids(gen) == [100 + i for i in range(7)]
    assert governor._prompt_may_step(gen) is True

    # Exercise ar.BatchGenerator._prefill_arm directly with a minimal fake
    # (would skip admission before the # gmlx: fix).
    seen = []

    class _MinGen(ar.BatchGenerator):
        def __init__(self):
            self.completion_batch_size = 16
            self.prefill_batch_size = 8
            self.prefill_step_size = 2048
            self._prompt_batch = None
            self._generation_batch = _GenBatch(9)
            self._unprocessed_sequences = [
                (200 + i, [1, 2, 3], 4, {}, None, None) for i in range(10)
            ]
            self.apc_manager = None
            self.compute_logprobs = False
            self.top_logprobs_k = 0
            self.sampler = None
            self.tokenizer = SimpleNamespace(stopping_criteria=[])
            self._prompt_tokens_counter = 0
            self._prompt_time_counter = 0.0
            self._wire_stack = None

        def _build_mixed_prompt_batch(self, seqs):
            seen.extend(s[0] for s in seqs)
            raise RuntimeError("stop-after-admit")

    mg = _MinGen()
    with pytest.raises(RuntimeError, match="stop-after-admit"):
        mg._prefill_arm([], [])
    assert seen == [200 + i for i in range(7)]


def test_batch_rotating_cache_depth_ignores_wrapped_cursor():
    """After a BatchRotatingKVCache rotates, _idx wraps to 1 while _offset
    holds the monotonic token count. _cache_depth must read _offset so a
    rotated ring never inflates its rate by max_size or collapses live_depth."""
    from gmlx.cache.kv_cache import BatchRotatingKVCache

    c = BatchRotatingKVCache(max_size=128, left_padding=[0])
    k128 = mx.zeros((1, 1, 128, 64), dtype=mx.bfloat16)
    v128 = mx.zeros((1, 1, 128, 0), dtype=mx.bfloat16)
    c.update_and_fetch(k128, v128)
    # Single-token decode triggers rotation: _idx wraps 128 -> 0 -> 1.
    c.update_and_fetch(
        mx.zeros((1, 1, 1, 64), dtype=mx.bfloat16),
        mx.zeros((1, 1, 1, 0), dtype=mx.bfloat16),
    )
    assert c._idx == 1
    assert c._offset == 129
    assert sm._cache_depth(c) == 129

    g = FakeGen(rows=1)
    g._generation_batch.prompt_cache = [c]
    sm.update_kv_rates(g)
    assert g._kq_admit_live_depth == 129
    rate = g._kq_admit_kv_rates["BatchRotatingKVCache"]["rate"]
    # Exact per-token ring rate (nbytes / 128), not 128x inflated (nbytes / 1).
    expected = sum(a.nbytes for a in sm._cache_arrays(c)) / 128.0
    assert rate == pytest.approx(expected, rel=1e-3)


def test_spec_state_treats_windowed_drafter_cache_as_row_const(monkeypatch):
    """Fixed-window drafter ring caches (BufferedRotatingKVCache / _BatchRingCache
    with max_size > 0) charge as per-row constants while non-windowed drafter
    caches stay depth-scaled."""
    import gmlx.gen.prefill_decay as pd
    from gmlx.cache.kv_cache import (
        BatchRotatingKVCache,
        BufferedRotatingKVCache,
        KVCache,
    )
    from gmlx.models.deepseek_v41.dspark import _BatchRingCache

    monkeypatch.setenv("GMLX_ADMIT_RESERVE_GB", "1")
    monkeypatch.setattr(pd, "headroom_bytes", lambda: 50e9)

    # Target ring cache that just rotated (_idx == 1, _offset == 129).
    rot = BatchRotatingKVCache(max_size=128, left_padding=[0])
    rot.update_and_fetch(
        mx.zeros((1, 1, 128, 512), dtype=mx.bfloat16),
        mx.zeros((1, 1, 128, 0), dtype=mx.bfloat16),
    )
    rot.update_and_fetch(
        mx.zeros((1, 1, 1, 512), dtype=mx.bfloat16),
        mx.zeros((1, 1, 1, 0), dtype=mx.bfloat16),
    )

    def _ring():
        dc = BufferedRotatingKVCache(max_size=128, buffer_size=128)
        dc.update_and_fetch(
            mx.zeros((1, 1, 128, 512), dtype=mx.bfloat16),
            mx.zeros((1, 1, 128, 0), dtype=mx.bfloat16),
        )
        return dc

    # 3-stage sliding-window drafter ring (B=1).
    dcache = [_ring() for _ in range(3)]
    dbytes = sum(a.nbytes for c in dcache for a in sm._cache_arrays(c))

    g = FakeGen(rows=1)
    g._generation_batch.prompt_cache = [rot]
    g.draft_model = SimpleNamespace(_cache=dcache)

    depth_scaled, row_const = sm.spec_state_bytes(g)
    assert depth_scaled == 0.0
    assert row_const == pytest.approx(dbytes)

    # Batched _BatchRingCache (B=2) flattens its per-row rings into row_const
    # alongside a non-windowed KVCache that remains depth-scaled.
    batch_ring = _BatchRingCache([_ring(), _ring()])
    unbounded = KVCache()
    unbounded.update_and_fetch(
        mx.zeros((1, 1, 16, 64), dtype=mx.bfloat16),
        mx.zeros((1, 1, 16, 64), dtype=mx.bfloat16),
    )
    ubytes = sum(a.nbytes for a in sm._cache_arrays(unbounded))
    g.draft_model = SimpleNamespace(_cache=[batch_ring, unbounded])
    ds2, rc2 = sm.spec_state_bytes(g)
    assert ds2 == pytest.approx(ubytes)
    assert rc2 == pytest.approx(2 * (dbytes / 3))

    g.draft_model = SimpleNamespace(_cache=dcache)
    proj, _, parts = sm.project_admission(g, [_pending(2, 72565, 256)])
    assert "_spec_state" not in g._kq_admit_kv_rates
    # Windowed target + windowed drafter at 72k must project ~0.0 GB KV +
    # 1.0 GB reserve (+ score transient), never tens of GB of drafter KV.
    assert parts.startswith("kv 0.0 + ")
    assert parts.endswith("+ reserve 1.0")
    assert proj < 3e9


def test_ds4_pooling_caches_admit_bytes_and_deep_join(monkeypatch):
    """DS4PoolingCache (fp16, FP4, quantized, empty/trimmed) and
    DS4BatchPoolingCache (including post-filter padded width) report raw-token
    rates and exact allocated totals via admit_bytes()."""
    import gmlx.gen.prefill_decay as pd
    from gmlx.cache.kv_cache import BatchRotatingKVCache, BufferedRotatingKVCache, CacheList
    from gmlx.models.deepseek_v4.cache import (
        DS4BatchPoolingCache,
        DS4PoolingCache,
        PackedPool,
    )

    monkeypatch.delenv("GMLX_ADMIT_RESERVE_GB", raising=False)
    monkeypatch.setattr(pd, "headroom_bytes", lambda: 50e9)

    def _fill_pool(ratio, n_pools, dim=64, fp4=False, q8=False):
        c = DS4PoolingCache(ratio, batch_prefill=True)
        if fp4:
            c.pack_fp4()
            c.append_pooled(PackedPool(
                mx.zeros((1, n_pools, dim // 2), dtype=mx.uint8),
                mx.zeros((1, n_pools, dim // 16), dtype=mx.uint8),
            ))
            return c
        if q8:
            c.quantize_storage(group_size=32, bits=8)
        c.append_pooled(mx.zeros((1, n_pools, dim), dtype=mx.float16))
        return c

    # Empty, remainder-only, and trimmed-to-0 pooling caches report zero rate.
    empty = DS4PoolingCache(2, batch_prefill=True)
    assert empty.admit_bytes() == (0.0, 0, 0.0)
    rem = DS4PoolingCache(2, batch_prefill=True)
    rem.accumulate_windows(
        mx.zeros((1, 1, 64), dtype=mx.float16),
        mx.zeros((1, 1, 8), dtype=mx.float16),
        offset=0,
    )
    rem_pt, rem_dp, rem_rb = rem.admit_bytes()
    assert (rem_pt, rem_dp) == (0.0, 0)
    assert rem_rb == pytest.approx(
        sum(a.nbytes for a in sm._cache_arrays(rem))
    )
    trimmed = DS4PoolingCache(2, batch_prefill=True)
    trimmed.accumulate_windows(
        mx.zeros((1, 4, 64), dtype=mx.float16),
        mx.zeros((1, 4, 8), dtype=mx.float16),
        offset=0,
    )
    trimmed.append_pooled(mx.zeros((1, 2, 64), dtype=mx.float16))
    assert trimmed.trim(4) == 4
    tr_pt, tr_dp, tr_rb = trimmed.admit_bytes()
    assert (tr_pt, tr_dp) == (0.0, 0)
    assert tr_rb == pytest.approx(
        sum(a.nbytes for a in sm._cache_arrays(trimmed))
    )

    # Exact per-raw-token rates across fp16, FP4 (codes + scales), and q8.
    expected_rates = [
        ({}, 64 * 2 / 2.0),
        ({"fp4": True}, (64 // 2 + 64 // 16) / 2.0),
        # group_size=32, bits=8: 64 bytes payload + 2 groups * (2B scale + 2B bias)
        ({"q8": True}, (64 + 2 * 4) / 2.0),
    ]
    for kw, exp_rate in expected_rates:
        pc = _fill_pool(ratio=2, n_pools=300, dim=64, **kw)
        per_tok, depth, row_b = pc.admit_bytes()
        raw_total = sum(a.nbytes for a in sm._cache_arrays(pc))
        assert depth == 600
        assert per_tok == pytest.approx(exp_rate)
        assert per_tok * depth + row_b == pytest.approx(raw_total)

    # Post-filter batch cache keeps its padded buffer width self._n as depth
    # so retained columns do not spill into constant slack.
    p_long = _fill_pool(ratio=2, n_pools=2000, dim=64)
    p_short = _fill_pool(ratio=2, n_pools=100, dim=64)
    b_filt = DS4BatchPoolingCache.merge([p_long, p_short])
    b_filt.filter([1])
    f_pt, f_dp, f_rb = b_filt.admit_bytes()
    assert f_dp == 4000
    assert f_pt == pytest.approx(64 * 2 / 2.0)
    assert f_pt * f_dp + f_rb == pytest.approx(
        sum(a.nbytes for a in sm._cache_arrays(b_filt))
    )

    # Batch merge reproduces the real APC-hit stack: BatchRotatingKVCache
    # (wrapped _idx=1) + DS4BatchPoolingCache + windowed DSpark drafter.
    p_lat = _fill_pool(ratio=2, n_pools=500, dim=64)
    p_idx = _fill_pool(ratio=1, n_pools=1000, dim=32)
    b_lat = DS4BatchPoolingCache.merge([p_lat])
    b_idx = DS4BatchPoolingCache.merge([p_idx])

    for bc, exp_depth, exp_rate in (
        (b_lat, 1000, 64 * 2 / 2.0),
        (b_idx, 1000, 32 * 2 / 1.0),
    ):
        pt, dp, rb = bc.admit_bytes()
        assert dp == exp_depth
        assert pt == pytest.approx(exp_rate)
        assert pt * dp + rb == pytest.approx(
            sum(a.nbytes for a in sm._cache_arrays(bc))
        )

    rot = BatchRotatingKVCache(max_size=128, left_padding=[0])
    rot.update_and_fetch(
        mx.zeros((1, 1, 128, 64), dtype=mx.bfloat16),
        mx.zeros((1, 1, 128, 0), dtype=mx.bfloat16),
    )
    rot.update_and_fetch(
        mx.zeros((1, 1, 1, 64), dtype=mx.bfloat16),
        mx.zeros((1, 1, 1, 0), dtype=mx.bfloat16),
    )
    dc = BufferedRotatingKVCache(max_size=128, buffer_size=128)
    dc.update_and_fetch(
        mx.zeros((1, 1, 128, 64), dtype=mx.bfloat16),
        mx.zeros((1, 1, 128, 0), dtype=mx.bfloat16),
    )

    g = FakeGen(rows=1)
    g._generation_batch.prompt_cache = [CacheList(rot, b_lat, b_idx)]
    g.draft_model = SimpleNamespace(_cache=[dc])
    proj, head, parts = sm.project_admission(g, [_pending(2, 72565, 256)])
    assert g._kq_admit_live_depth == 1000
    assert g._kq_admit_kv_rates["DS4BatchPoolingCache"]["rate"] == pytest.approx(
        64 * 2 / 2.0 + 32 * 2 / 1.0
    )
    assert proj < head
    # Projected KV growth for 2 rows at 72.8k is ~19 MB (<0.1 GB), reserve 1.0 GB.
    assert parts.startswith("kv 0.0 + ")
    assert parts.endswith("+ reserve 1.0")
    assert proj < 3e9
