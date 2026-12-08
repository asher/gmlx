"""Batch park policy: a batch of two or more rows speculates while its
rounds beat the plain step of its width, and parks while they do not."""

import pytest

import gmlx.spec.speculative as spec
from gmlx.spec.speculative import _BatchPark

from test_mtp_preempt_resume import (VOCAB, _ArmableDrafter, _drive_armless,
                                     _VerifyEchoLM)


@pytest.fixture(autouse=True)
def _park(monkeypatch):
    for var in ("GMLX_MTP_WIDTH_CAP", "MLX_VLM_GGUF_SPEC_WIDTH_CAP",
                "GMLX_MTP_RESUME"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(spec, "_PLAIN_STEP_MS", {})
    monkeypatch.setattr(spec, "_PARK_NEVER", {})
    monkeypatch.setattr(spec, "_PARK_ON", True)
    monkeypatch.setattr(spec, "_PARK_WINDOW", 3)
    monkeypatch.setattr(spec, "_PARK_PROBE", 4)
    monkeypatch.setattr(spec, "_PARK_COOLDOWN", 4)
    monkeypatch.setattr(spec, "_PARK_MARGIN", 0.02)
    monkeypatch.setattr(spec, "_PARK_WARMUP", 0)
    spec._width_cap_memo = ("", None)
    spec._width_cap_logged.clear()
    yield
    spec._width_cap_memo = ("", None)
    spec._width_cap_logged.clear()


def test_a_window_that_loses_parks_and_the_cooldown_doubles():
    lm = object()
    p = _BatchPark(lm)
    spec._PLAIN_STEP_MS[(id(lm), 2)] = [10.0]
    # 2 tokens a row in 25 ms: 0.08 tok/ms against 0.1 plain.
    assert p.spec_round(2, 25.0, 2.0) is None
    assert p.spec_round(2, 25.0, 2.0) is None
    assert p.spec_round(2, 25.0, 2.0) == pytest.approx(0.08)
    assert (p.left, p.cool) == (4, 8)
    for _ in range(4):
        assert not p.ready()
        p.plain_round(2, 10.0)
    assert p.ready()
    for _ in range(3):
        lost = p.spec_round(2, 25.0, 2.0)
    assert lost is not None and (p.left, p.cool) == (8, 16)
    # A winning window (0.12 tok/ms) resets the cooldown.
    p.left = 0
    for _ in range(3):
        assert p.spec_round(2, 25.0, 3.0) is None
    assert p.cool == 4


def test_the_rounds_after_an_arm_count_in_no_window(monkeypatch):
    """The first rounds after the batch arms, and again after it re-arms,
    draft below the rounds that follow: no window counts them."""
    monkeypatch.setattr(spec, "_PARK_WARMUP", 2)
    lm = object()
    p = _BatchPark(lm)
    spec._PLAIN_STEP_MS[(id(lm), 2)] = [10.0]
    # Two warm-up rounds at 0.04 tok/ms, then a window at 0.12: no park.
    for _ in range(2):
        assert p.spec_round(2, 25.0, 1.0) is None
    for _ in range(3):
        assert p.spec_round(2, 25.0, 3.0) is None
    assert p.ready() and p.cool == 4
    # A losing window parks; after the re-arm two rounds count in none.
    for _ in range(3):
        lost = p.spec_round(2, 25.0, 2.0)
    assert lost == pytest.approx(0.08)
    p.rearm()
    for _ in range(2):
        assert p.spec_round(2, 25.0, 0.5) is None
    for _ in range(2):
        assert p.spec_round(2, 25.0, 3.0) is None
    assert p.spec_round(2, 25.0, 3.0) is None
    assert p.ready()


def test_a_slow_round_in_a_window_does_not_decide_it():
    """A round that holds a joining prompt's prefill: the window's rate
    reads the median round."""
    lm = object()
    p = _BatchPark(lm)
    spec._PLAIN_STEP_MS[(id(lm), 2)] = [10.0]
    # 3 tokens a row in 25 ms: 0.12 tok/ms against 0.1 plain.
    for ms in (25.0, 2000.0):
        assert p.spec_round(2, ms, 3.0) is None
    assert p.spec_round(2, 25.0, 3.0) is None
    assert p.ready()


def test_a_width_without_a_plain_step_probes_one():
    lm = object()
    p = _BatchPark(lm)
    p.spec_round(4, 20.0, 2.0)
    p.spec_round(3, 20.0, 2.0)          # a new width starts a new window
    p.spec_round(3, 20.0, 2.0)
    assert p.spec_round(3, 20.0, 2.0) == pytest.approx(0.1)
    assert p.left == 4 and p.pending == pytest.approx(0.1)
    # The first steps after the switch are not measured.
    for ms in (50.0, 50.0, 8.0, 9.0):
        p.plain_round(3, ms)
    assert spec._plain_step_ms((id(lm), 3)) == pytest.approx(8.5)
    # 0.1 tok/ms against an 8.5 ms step (0.118): the probe's window lost.
    assert p.left == 4 and p.cool == 8 and p.pending is None
    p2 = _BatchPark(lm)
    for _ in range(2):
        p2.spec_round(3, 20.0, 4.0)
    assert p2.spec_round(3, 20.0, 4.0) is None      # 0.2 tok/ms wins
    # The median: a batch's last step, slow with its retirement, does not
    # move it.
    p2.left, p2.skip = 1, 0
    p2.plain_round(3, 400.0)
    assert spec._plain_step_ms((id(lm), 3)) == pytest.approx(9.0)


def test_a_targets_plain_steps_go_with_it():
    """A model loaded later, at the id of one gone, starts with no plain
    step: a target's steps are dropped when it is collected."""
    import gc

    class LM:
        pass

    lm = LM()
    key = id(lm)
    p = _BatchPark(lm)
    p.plain_round(2, 10.0)
    assert spec._plain_step_ms((key, 2)) == pytest.approx(10.0)
    del p, lm
    gc.collect()
    assert not any(k[0] == key for k in spec._PLAIN_STEP_MS)
    assert key not in spec._PLAIN_OWNERS


def test_a_drafter_without_a_measured_width_never_parks():
    lm = _VerifyEchoLM()
    spec._PLAIN_STEP_MS[(id(lm), 2)] = [1e-6]
    d = _ArmableDrafter(cap=0)
    _drive_armless(d, B=2, max_tokens=60, lm=lm, rounds=16)
    assert lm.plain_widths == []


def test_one_row_never_parks():
    p = _BatchPark(object())
    for _ in range(10):
        assert p.spec_round(1, 100.0, 1.0) is None
    assert p.ready()


@pytest.mark.parametrize("plain_ms, parks", [(1e-6, True), (1e6, False)])
def test_the_loop_parks_a_losing_batch_and_rearms_after(plain_ms, parks):
    """An uncapped batch of two: three speculative rounds against a plain
    step it cannot beat park it; plain rounds run the cooldown, then a
    capture round re-arms it. Against a plain step it beats it never parks.
    Every row's stream stays the echo chain through the switches."""
    lm = _VerifyEchoLM()
    spec._PLAIN_STEP_MS[(id(lm), 2)] = [plain_ms]
    d = _ArmableDrafter(cap=0)
    d.batch_park = True
    out, lm, _ = _drive_armless(d, B=2, max_tokens=60, lm=lm, rounds=16)
    rows = [[t[r] for t, _ in out] for r in range(2)]
    for r, seq in enumerate(rows):
        assert seq == list(range(r + 2, r + 2 + len(seq))), r
    if not parks:
        assert lm.plain_widths == []
        assert d.prefill_calls == [(2, 1, 8)]
        return
    # arm, three rounds, park: plain steps, then a second arm.
    # The cooldown's 4 steps, the last one's dispatched lookahead consumed.
    assert len(lm.plain_widths) >= 5 and set(lm.plain_widths) == {2}
    assert len(d.prefill_calls) == 2
    assert spec._plain_step_ms((id(lm), 2)) > plain_ms


def test_a_parked_batch_left_with_one_row_rearms(monkeypatch):
    """Row 0 finishes while the batch is parked for a long cooldown: the row
    left alone re-arms through a capture round, not plain to its end."""
    monkeypatch.setattr(spec, "_PARK_COOLDOWN", 1000)
    lm = _VerifyEchoLM()
    spec._PLAIN_STEP_MS[(id(lm), 2)] = [1e-6]
    d = _ArmableDrafter(cap=0)
    d.batch_park = True

    def finish_row0(orig, tok):
        return orig == 0 and len(lm.plain_widths) >= 2

    out, lm, _ = _drive_armless(d, B=2, max_tokens=60, lm=lm,
                                stop_check=finish_row0)
    seq = [t[1] for t, _ in out if t[1] is not None]
    assert seq == [(3 + i) % VOCAB for i in range(len(seq))]
    assert set(lm.plain_widths) == {2}
    assert len(d.prefill_calls) == 2 and d.prefill_calls[1][0] == 1
    assert lm.verify_widths[-1] == 1


class _Kept(_BatchPark):
    """The loop's park, kept for the test to read."""

    seen: list = []

    def __init__(self, lm):
        super().__init__(lm)
        _Kept.seen.append(self)


def test_a_probe_cut_short_by_a_lone_row_is_dropped(monkeypatch):
    """No plain step known: the first window parks for a probe; row 0
    finishes in it and the row left re-arms. The probe's window must not
    judge a later park of another batch shape."""
    monkeypatch.setattr(spec, "_PARK_PROBE", 8)
    monkeypatch.setattr(spec, "_BatchPark", _Kept)
    _Kept.seen = []
    lm = _VerifyEchoLM()
    d = _ArmableDrafter(cap=0)
    d.batch_park = True

    def finish_row0(orig, tok):
        return orig == 0 and len(lm.plain_widths) >= 3

    _drive_armless(d, B=2, max_tokens=60, lm=lm, stop_check=finish_row0)
    assert len(d.prefill_calls) == 2           # the lone row re-armed
    (park,) = _Kept.seen
    assert park.pending is None and park.ready()


def test_a_probe_judges_only_its_own_width():
    lm = object()
    p = _BatchPark(lm)
    for _ in range(3):
        p.spec_round(3, 20.0, 1.0)
    assert p.pending is not None
    p.plain_round(4, 8.0)                       # a row joined mid-probe
    assert p.pending is None
    p.spec_round(2, 20.0, 1.0)
    p.rearm()
    assert (p.rounds, p.pending, p.left) == ([], None, 0)


def test_a_speculative_round_ends_a_probe(monkeypatch):
    """A probe cut short, then the batch speculates again at the same
    width: the old probe must not park the batch again at the end of a
    later cooldown."""
    monkeypatch.setattr(spec, "_PLAIN_STEP_MS", {})
    monkeypatch.setattr(spec, "_PARK_WINDOW", 3)
    monkeypatch.setattr(spec, "_PARK_PROBE", 6)
    monkeypatch.setattr(spec, "_PARK_COOLDOWN", 4)
    p = _BatchPark(object())
    for _ in range(3):
        p.spec_round(2, 25.0, 2.0)
    for _ in range(5):
        p.plain_round(2, 10.0)
    assert p.pending is not None and p.left == 1
    for _ in range(3):
        assert p.spec_round(2, 25.0, 5.0) is None
    for _ in range(3):
        lost = p.spec_round(2, 25.0, 2.0)
    assert lost is not None and p.left == 4
    for _ in range(4):
        p.plain_round(2, 10.0)
    assert p.ready(), (p.left, p.cool)


def test_parks_log_one_line_a_width(monkeypatch):
    """Many parks of one batch width: one log entry, whatever each
    window's rate."""
    lm = _VerifyEchoLM()
    spec._PLAIN_STEP_MS[(id(lm), 2)] = [1e-6]
    d = _ArmableDrafter(cap=0)
    d.batch_park = True
    monkeypatch.setattr(spec, "_PARK_COOLDOWN", 2)
    monkeypatch.setattr(spec, "_RESUME_MIN_REMAINING", 0)
    lines = []
    monkeypatch.setattr(spec, "_round_log_note",
                        lambda msg: lines.append(msg))
    _drive_armless(d, B=2, max_tokens=120, lm=lm)
    windows = [m for m in lines if m.startswith("park window")]
    assert len(windows) >= 3
    parks = [m for m in spec._width_cap_logged if "park:" in m]
    assert len(parks) == 1, parks


def test_a_window_that_ends_as_a_row_finishes_parks_no_lone_row():
    """The window's last round is the one row 0 finishes in: the row left
    keeps speculating, with no park and no second arm."""
    lm = _VerifyEchoLM()
    spec._PLAIN_STEP_MS[(id(lm), 2)] = [1e-6]
    d = _ArmableDrafter(cap=0)
    d.batch_park = True

    def finish_row0(orig, tok):
        # arm round emits 2, the window's three rounds 3, 4 and 5
        return orig == 0 and tok == 5

    out, lm, _ = _drive_armless(d, B=2, max_tokens=40, lm=lm,
                                stop_check=finish_row0)
    assert [t[0] for t, _ in out[:4]] == [2, 3, 4, 5]
    assert lm.plain_widths == []
    assert len(d.prefill_calls) == 1


def test_a_parked_batch_rearms_with_resume_off(monkeypatch):
    """GMLX_MTP_RESUME=0 keeps a batch past the cap plain; a park still
    ends after its cooldown."""
    monkeypatch.setenv("GMLX_MTP_RESUME", "0")
    lm = _VerifyEchoLM()
    spec._PLAIN_STEP_MS[(id(lm), 2)] = [1e-6]
    d = _ArmableDrafter(cap=0)
    d.batch_park = True
    _drive_armless(d, B=2, max_tokens=60, lm=lm, rounds=16)
    assert set(lm.plain_widths) == {2}
    assert len(d.prefill_calls) >= 2


# Served rounds of 2 tokens a row and the plain step of their width, by
# file class (FX, M5 Max): 8 rows on UD-Q8_K_XL (BF16 projections), 8 rows
# on Q4_K_S (k-quant ones), 7 rows on UD-Q8_K_XL.
CLASSES = {
    "bf16-8": (8, 31.6, 15.62, True),
    "kquant-8": (8, 20.7, 12.23, False),
    "bf16-7": (7, 26.2, 14.83, False),
}


@pytest.mark.parametrize("tokens", [1.83, 2.0])
@pytest.mark.parametrize("cls", list(CLASSES))
def test_a_width_no_acceptance_wins_decodes_plain_for_the_process(cls,
                                                                  tokens):
    """A window whose median round takes longer than the 2 plain steps its
    rows emit at most loses whatever its drafts accept: on UD-Q8_K_XL 8
    rows decode plain for the process, this batch and every later one.
    On Q4_K_S, and at 7 rows, the window's acceptance decides."""
    width, round_ms, plain_ms, never = CLASSES[cls]
    lm = object()
    spec._PLAIN_STEP_MS[(id(lm), width)] = [plain_ms]
    p = _BatchPark(lm)
    for _ in range(2):
        assert p.spec_round(width, round_ms, tokens, 2) is None
    lost = p.spec_round(width, round_ms, tokens, 2)
    assert (lost is not None) == never
    assert p.never(width) == never
    later = _BatchPark(lm)
    assert later.never(width) == never and later.ready(width) != never
    assert not later.never(width - 1) and later.ready(width - 1)
    if never:
        # The cooldown runs out; the width stays plain.
        for _ in range(p.left):
            p.plain_round(width, plain_ms)
        assert p.left <= 0 and not p.ready(width)


def test_a_probe_finds_a_width_no_acceptance_wins():
    """No plain step known: the window parks for a probe, and the probe's
    steps show the round lost at any acceptance."""
    lm = object()
    p = _BatchPark(lm)
    for _ in range(3):
        p.spec_round(8, 31.6, 2.0, 2)
    assert p.pending is not None and not p.never(8)
    for _ in range(p.left):
        p.plain_round(8, 15.62)
    assert p.never(8) and not p.ready(8)


def test_a_block_of_one_is_never_judged_by_its_bound():
    """A round with no drafts emits one token a row whatever it costs: its
    window's acceptance decides."""
    lm = object()
    spec._PLAIN_STEP_MS[(id(lm), 2)] = [1e-6]
    p = _BatchPark(lm)
    for _ in range(3):
        lost = p.spec_round(2, 25.0, 1.0, 1)
    assert lost is not None and not p.never(2)


class _EchoDrafter(_ArmableDrafter):
    """Drafts the echo target's next token, so every draft is accepted:
    rounds of 2 tokens a row."""

    def draft_block(self, b, hidden, kv, n, sampler, dtype, **kw):
        self.draft_calls.append(int(b.shape[0]))
        return ((b + 1) % VOCAB)[:, None].astype(dtype)


class _CaptureEchoLM(_VerifyEchoLM):
    """Echo target with plain step capture: a parked batch's steps would
    come with their capture (counted apart from plain steps)."""

    plain_step_capture = True

    def __init__(self):
        super().__init__()
        self.capture_widths = []

    def __call__(self, x, cache=None, return_hidden=False,
                 return_shared_kv=False, **kw):
        out = super().__call__(x, cache, return_hidden=return_hidden,
                               return_shared_kv=return_shared_kv, **kw)
        if return_hidden and not return_shared_kv:
            self.verify_widths.pop()
            self.capture_widths.append(int(x.shape[0]))
        return out


def test_the_loop_runs_a_width_no_acceptance_wins_plain(monkeypatch):
    """A batch of two whose rounds of 2 tokens a row lose to 2 plain steps
    decodes plain to its end after its window, as a batch over the cap
    does: no re-arm, no capture with its steps. The next batch of two on
    the target forms plain and never arms. Every row stays the echo
    chain."""
    monkeypatch.setattr(spec, "_PARK_COOLDOWN", 2)
    monkeypatch.setattr(spec, "_RESUME_MIN_REMAINING", 0)
    lm = _CaptureEchoLM()
    spec._PLAIN_STEP_MS[(id(lm), 2)] = [1e-6]
    d = _EchoDrafter(cap=0)
    d.batch_park = True
    out, lm, _ = _drive_armless(d, B=2, max_tokens=60, lm=lm)
    for r in range(2):
        seq = [t[r] for t, _ in out if t[r] is not None]
        assert seq == [(r + 2 + i) % VOCAB for i in range(len(seq))], r
    assert [m["round_len"] for _, m in out[1:7]] == [2] * 6
    assert spec._park_never(lm, 2)
    assert len(d.prefill_calls) == 1
    assert len(lm.plain_widths) > 10 and set(lm.plain_widths) == {2}
    assert lm.capture_widths == []
    spec._width_cap_logged.clear()
    d2 = _EchoDrafter(cap=0)
    d2.batch_park = True
    lm.plain_widths.clear()
    lm.verify_widths.clear()
    out, _, _ = _drive_armless(d2, B=2, max_tokens=20, lm=lm)
    assert d2.prefill_calls == [] and d2.draft_calls == []
    assert lm.verify_widths == [] and lm.capture_widths == []
    assert set(lm.plain_widths) == {2}
    assert any("at formation" in m for m in spec._width_cap_logged)


def test_a_row_joining_into_a_width_no_acceptance_wins_trips_first():
    """A batch of three speculates; a row joins into four rows, a width
    no acceptance wins on the target: the batch trips to plain decode
    before the join pays a seed, and the joined row streams with the
    others."""
    from test_mtp_width_cap import (_drive, _FakeCache, _FakeLM,
                                    _queue_injection, _StrictDrafter)
    from types import SimpleNamespace

    d = _StrictDrafter(cap=8)
    d.batch_park = True
    model = SimpleNamespace()
    lm = _FakeLM()
    spec._PARK_NEVER[(spec._plain_key(lm), 4)] = (31.6, 2, 15.62)
    _queue_injection(model, lm)
    out, _, _ = _drive(d, B=3, max_tokens=4, model=model, lm=lm,
                       prompt_cache=[_FakeCache(width=3)])
    assert d.shared_kv_calls == 1         # armed at formation (3 rows)
    assert d.forward_calls == []          # then never drafted or seeded
    assert out and all(meta["round_len"] == 1 for _, meta in out)
    assert len(out[0][0]) == 4
    assert any("park: B=4" in m for m in spec._width_cap_logged)
