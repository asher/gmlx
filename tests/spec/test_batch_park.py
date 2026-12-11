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
    monkeypatch.setattr(spec, "_PARK_NEVER_LEN", {})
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
    spec._PARK_NEVER[(key, 8)] = [10**9, 31.6, 2, 15.62]
    assert spec._plain_step_ms((key, 2)) == pytest.approx(10.0)
    del p, lm
    gc.collect()
    assert not any(k[0] == key for k in spec._PLAIN_STEP_MS)
    assert not any(k[0] == key for k in spec._PARK_NEVER)
    assert key not in spec._PLAIN_OWNERS


def test_a_target_gone_while_another_worker_books_steps():
    """A target's steps and verdicts are dropped by a weakref callback, on
    whichever thread lets it go, while another model's worker books its
    own: the drop takes every entry of its target and raises nothing."""
    import sys
    import threading
    gone, other = -1, -2
    for w in range(20000):
        spec._PLAIN_STEP_MS[(gone, w)] = [1.0]
        spec._PARK_NEVER[(gone, w)] = [1, 31.6, 2, 15.62]
    stop = threading.Event()

    def worker():
        i = 0
        while not stop.is_set():
            spec._PLAIN_STEP_MS[(other, i)] = [1.0]
            spec._PARK_NEVER[(other, i)] = [1, 31.6, 2, 15.62]
            i += 1

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    t = threading.Thread(target=worker)
    t.start()
    try:
        spec._plain_target_gone(gone)
    finally:
        stop.set()
        t.join()
        sys.setswitchinterval(interval)
    assert not any(k[0] == gone for k in spec._PLAIN_STEP_MS)
    assert not any(k[0] == gone for k in spec._PARK_NEVER)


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
def test_the_loop_parks_a_losing_batch_and_rearms_after(plain_ms, parks,
                                                        monkeypatch):
    """An uncapped batch of two: three speculative rounds against a plain
    step it cannot beat park it; plain rounds run the cooldown, then a
    capture round re-arms it. Against a plain step it beats it never parks.
    Every row's stream stays the echo chain through the switches. Parked
    steps book a served step's time: the fake target's take next to none,
    so under a slow host (coverage) none would count as quiet."""
    monkeypatch.setattr(spec, "_BatchPark", _PlainClocked)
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
    rows decode plain for the process, this batch and every later one,
    once the batch's own parked steps show it. On Q4_K_S, and at 7 rows,
    the window's acceptance decides."""
    width, round_ms, plain_ms, never = CLASSES[cls]
    lm = object()
    spec._PLAIN_STEP_MS[(id(lm), width)] = [plain_ms]
    p = _BatchPark(lm)
    for _ in range(2):
        assert p.spec_round(width, round_ms, tokens, 2) is None
    lost = p.spec_round(width, round_ms, tokens, 2)
    assert (lost is not None) == never
    assert not p.never(width)
    for _ in range(spec._PARK_PROBE):
        p.plain_round(width, plain_ms)
    assert p.never(width) == never
    later = _BatchPark(lm)
    assert later.never(width) == never and later.ready(width) != never
    assert not later.never(width - 1) and later.ready(width - 1)
    if never:
        # The cooldown runs out; the width stays plain.
        for _ in range(p.left):
            p.plain_round(width, plain_ms)
        assert p.left <= 0 and not p.ready(width)


def test_a_width_is_judged_by_the_batchs_own_parked_steps():
    """The process's plain step of the width was measured at another depth
    (5 ms). The batch's own steps after the window take 20 ms: 2 of them
    beat its 31.6 ms round, so the width is not one no acceptance wins,
    though the window parks the batch against the stale step."""
    lm = object()
    spec._PLAIN_STEP_MS[(id(lm), 8)] = [5.0] * 15
    p = _BatchPark(lm)
    for _ in range(3):
        lost = p.spec_round(8, 31.6, 2.0, 2)
    assert lost is not None and not p.never(8)
    for _ in range(spec._PARK_PROBE):
        p.plain_round(8, 20.0)
    assert not p.never(8)
    # The same window against its own 15.62 ms steps: no acceptance wins.
    p.left = 0
    p.rearm()
    for _ in range(3):
        p.spec_round(8, 31.6, 2.0, 2)
    for _ in range(spec._PARK_PROBE):
        p.plain_round(8, 15.62)
    assert p.never(8)


def test_host_work_before_rounds_times_no_bound():
    """Rounds whose wall time is mostly the host's (a queued prompt's
    prefill chunks before each) bound no width: their own time is 10 ms,
    under 2 plain steps, and only a window of quiet rounds is judged. A
    plain step after host work is not one of the batch's own either."""
    lm = object()
    spec._PLAIN_STEP_MS[(id(lm), 8)] = [15.62]
    p = _BatchPark(lm)
    for _ in range(3):
        lost = p.spec_round(8, 40.0, 2.0, 2, host=30.0)
    assert lost is not None
    for _ in range(spec._PARK_PROBE):
        p.plain_round(8, 15.62)
    assert not p.never(8)
    # A round's own time leaves out the host's work, however small: 31.0
    # ms of its own against 2 steps of 15.9 ms is no verdict.
    p.left = 0
    p.rearm()
    for _ in range(3):
        p.spec_round(8, 31.6, 2.0, 2, host=0.6)
    for _ in range(spec._PARK_PROBE):
        p.plain_round(8, 15.9)
    assert not p.never(8)
    # Quiet rounds, then parked steps timed after host work: too few of
    # the batch's own steps to judge by.
    p.left = 0
    p.rearm()
    for _ in range(3):
        p.spec_round(8, 31.6, 2.0, 2, host=0.01)
    for _ in range(spec._PARK_PROBE):
        p.plain_round(8, 25.0, host=20.0)
    assert not p.never(8)
    # One quiet step of the batch's own among them is too few.
    p.left = 0
    p.rearm()
    for _ in range(3):
        p.spec_round(8, 31.6, 2.0, 2)
    steps = [(25.0, 20.0)] * spec._PARK_SKIP + [(15.62, 0.0)]
    steps += [(25.0, 20.0)] * (spec._PARK_PROBE - len(steps))
    for ms, host in steps:
        p.plain_round(8, ms, host=host)
    assert not p.never(8)


@pytest.mark.parametrize("share, never", [(0.15, True), (0.25, False)])
def test_a_round_holding_its_consumers_work_times_its_own(share, never):
    """Served rounds hold up to 15% of their own time in the consumer's
    work at their yields: such a round is timed by its own 30 ms, against
    2 steps of 14 ms. A round holding 25% (a prefill chunk) is not."""
    lm = object()
    spec._PLAIN_STEP_MS[(id(lm), 8)] = [14.0]
    p = _BatchPark(lm)
    for _ in range(3):
        p.spec_round(8, 30.0 * (1 + share), 2.0, 2, host=30.0 * share)
    for _ in range(spec._PARK_PROBE):
        p.plain_round(8, 14.0 * (1 + share), host=14.0 * share)
    assert p.never(8) == never


def test_a_verdict_runs_out_and_the_width_is_judged_again():
    """A width no acceptance wins decodes plain for one cooldown of plain
    steps at that width, this batch's and later ones'; then a parked batch
    of that width may speculate again."""
    lm = object()
    spec._PLAIN_STEP_MS[(id(lm), 8)] = [15.62]
    p = _BatchPark(lm)
    for _ in range(3):
        p.spec_round(8, 31.6, 2.0, 2)
    for _ in range(spec._PARK_PROBE):
        p.plain_round(8, 15.62)
    assert p.never(8)
    later = _BatchPark(lm)
    for _ in range(spec._PARK_COOLDOWN - 1):
        later.plain_round(8, 15.62)
        later.plain_round(7, 14.83)       # another width counts nothing
    assert later.never(8) and not later.ready(8)
    later.plain_round(8, 15.62)
    assert not later.never(8) and later.ready(8)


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

    def batch_block_ceiling(self, block_size, rows):
        return 2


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


class _Clocked(_BatchPark):
    """The loop's park, booking served times (``spec_ms`` a speculative
    round, ``plain_ms`` a plain step, no host work) for the fake target's."""

    spec_ms, plain_ms = 31.6, 15.62

    def spec_round(self, width, ms, tokens, block=0, host=0.0):
        return super().spec_round(width, self.spec_ms, tokens, block, 0.0)

    def plain_round(self, width, ms, host=0.0):
        return super().plain_round(width, self.plain_ms, 0.0)


def test_the_loop_runs_a_width_no_acceptance_wins_plain(monkeypatch):
    """A batch of two whose rounds of 2 tokens a row lose to 2 plain steps
    decodes plain to its end after its window and the parked steps that
    judge it, as a batch over the cap does: no re-arm, no capture with its
    steps once judged. The next batch of two on the target forms plain and
    never arms. Every row stays the echo chain."""
    monkeypatch.setattr(spec, "_PARK_COOLDOWN", 2)
    monkeypatch.setattr(spec, "_RESUME_MIN_REMAINING", 0)
    monkeypatch.setattr(spec, "_BatchPark", _Clocked)
    lm = _CaptureEchoLM()
    spec._PLAIN_STEP_MS[(id(lm), 2)] = [1e-6]
    # The width was judged before: its next verdict outlasts both batches.
    spec._PARK_NEVER_LEN[(spec._plain_key(lm), 2)] = 10**6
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
    # The judging steps keep their capture, and the step dispatched
    # behind them; none after the verdict.
    assert len(lm.capture_widths) <= spec._PARK_PROBE + 1
    spec._width_cap_logged.clear()
    d2 = _EchoDrafter(cap=0)
    d2.batch_park = True
    lm.plain_widths.clear()
    lm.verify_widths.clear()
    lm.capture_widths.clear()
    out, _, _ = _drive_armless(d2, B=2, max_tokens=20, lm=lm)
    assert d2.prefill_calls == [] and d2.draft_calls == []
    assert lm.verify_widths == [] and lm.capture_widths == []
    assert set(lm.plain_widths) == {2}
    assert any("at formation" in m for m in spec._width_cap_logged)


class _PlainClocked(_BatchPark):
    """The loop's park, booking a served plain step (5 ms, no host work)
    for the fake target's; speculative rounds keep the loop's times."""

    def plain_round(self, width, ms, host=0.0):
        return super().plain_round(width, 5.0, 0.0)


def test_host_work_between_rounds_sets_no_verdict_in_the_loop(monkeypatch):
    """Every draft accepted: rounds of 2 tokens a row well under 2 plain
    steps of their own. Through the window the consumer spends 20 ms
    between yields (a queued prompt's prefill chunks), against a plain
    step of 5 ms: the window parks the batch, but no verdict is set, and
    the next batch of two arms. Time is the patched clock's, not the
    wall's."""
    from types import SimpleNamespace
    from test_mtp_preempt_resume import _FakeCache
    clock = _Clock()
    monkeypatch.setattr(spec, "time", clock)
    monkeypatch.setattr(spec, "_PARK_WINDOW", 12)
    monkeypatch.setattr(spec, "_PARK_PROBE", 12)
    monkeypatch.setattr(spec, "_PARK_COOLDOWN", 256)
    monkeypatch.setattr(spec, "_PARK_WARMUP", 4)
    monkeypatch.setattr(spec, "_BatchPark", _PlainClocked)
    lm = _VerifyEchoLM()
    spec._PLAIN_STEP_MS[(spec._plain_key(lm), 2)] = [5.0] * 15
    d = _EchoDrafter(cap=0)
    d.batch_park = True
    gen = spec._owned_decode_rounds_batch(
        SimpleNamespace(), d, lm, [_FakeCache(width=2)], hidden=None,
        b=[1, 2], shared_kv=None, seed_tokens=None, emitted=[1, 1],
        max_tokens=120, sampler=None, draft_block_size=None)
    for i, _ in enumerate(gen):
        if 3 <= i < 40:
            clock.now += 0.02
    assert lm.plain_widths, "the window did not park the batch"
    assert not spec._park_never(lm, 2)
    d2 = _EchoDrafter(cap=0)
    d2.batch_park = True
    lm.verify_widths.clear()
    _drive_armless(d2, B=2, max_tokens=20, lm=lm, rounds=4)
    assert d2.prefill_calls and 2 in lm.verify_widths


class _SpecClocked(_BatchPark):
    """The loop's park, booking a served speculative round (100 ms, no
    host work) for the fake target's; plain steps keep the loop's times."""

    def spec_round(self, width, ms, tokens, block=0, host=0.0):
        return super().spec_round(width, 100.0, tokens, block, 0.0)


def test_parked_steps_held_by_the_host_judge_nothing(monkeypatch):
    """The consumer holds every parked step 20 ms (a queued prompt's
    prefill chunks): no step times the plain step, so no window's bound
    is judged, though 2 such steps take less than its 100 ms round. Time
    is the patched clock's, not the wall's."""
    from types import SimpleNamespace
    from test_mtp_preempt_resume import _FakeCache
    clock = _Clock()
    monkeypatch.setattr(spec, "time", clock)
    monkeypatch.setattr(spec, "_BatchPark", _SpecClocked)
    monkeypatch.setattr(spec, "_RESUME_MIN_REMAINING", 0)
    lm = _VerifyEchoLM()
    spec._PLAIN_STEP_MS[(spec._plain_key(lm), 2)] = [10.0]
    d = _EchoDrafter(cap=0)
    d.batch_park = True
    gen = spec._owned_decode_rounds_batch(
        SimpleNamespace(), d, lm, [_FakeCache(width=2)], hidden=None,
        b=[1, 2], shared_kv=None, seed_tokens=None, emitted=[1, 1],
        max_tokens=30, sampler=None, draft_block_size=None)
    for _ in gen:
        if lm.plain_widths:
            clock.now += 0.02
    assert len(lm.plain_widths) >= spec._PARK_PROBE
    assert not spec._park_never(lm, 2)


def test_a_batch_shrinking_into_a_width_no_acceptance_wins_trips(
        monkeypatch):
    """A batch of three speculates; row 0 finishes, leaving 2 rows, a
    width no acceptance wins on the target: the 2 rows decode plain, with
    no further verify and no re-arm."""
    monkeypatch.setattr(spec, "_RESUME_MIN_REMAINING", 0)
    lm = _VerifyEchoLM()
    key = spec._plain_key(lm)
    spec._PLAIN_STEP_MS[(key, 3)] = [1e6]
    spec._PARK_NEVER[(key, 2)] = [10**9, 31.6, 2, 15.62]
    d = _EchoDrafter(cap=0)
    d.batch_park = True

    def finish_row0(orig, tok):
        return orig == 0 and len(lm.verify_widths) >= 4

    out, _, _ = _drive_armless(d, B=3, max_tokens=40, lm=lm,
                               stop_check=finish_row0)
    assert set(lm.verify_widths) == {3}
    assert 2 in lm.plain_widths and len(d.prefill_calls) == 1
    for r in (1, 2):
        seq = [t[r] for t, _ in out if t[r] is not None]
        assert seq == [(r + 2 + i) % VOCAB for i in range(len(seq))], r
    assert any("B=2" in m for m in spec._width_cap_logged)


def test_a_cap_gated_batch_draining_into_a_never_width_stays_plain(
        monkeypatch):
    """Cap 2: a batch of three forms gated by the cap, and 2 rows is a
    width no acceptance wins. Row 0 finishes: the 2 rows left stay plain,
    with no capture round and no drafter seed."""
    monkeypatch.setattr(spec, "_RESUME_MIN_REMAINING", 0)
    lm = _VerifyEchoLM()
    spec._PARK_NEVER[(spec._plain_key(lm), 2)] = [10**9, 31.6, 2, 15.62]
    d = _ArmableDrafter(cap=2)
    d.batch_park = True

    def finish_row0(orig, tok):
        return orig == 0 and len(lm.plain_widths) >= 3

    _drive_armless(d, B=3, max_tokens=40, lm=lm, stop_check=finish_row0)
    assert 2 in lm.plain_widths
    assert d.prefill_calls == [] and lm.verify_widths == []


class _ShortEchoDrafter(_EchoDrafter):
    """Drafts 1 token a round, as Qwen4's ladder does on low-confidence
    rows, where its width allows blocks of 3."""

    def batch_block_ceiling(self, block_size, rows):
        return 3


class _Clocked21(_Clocked):
    spec_ms, plain_ms = 21.0, 10.0


def test_a_width_is_bounded_by_the_block_its_rows_can_emit(monkeypatch):
    """Four rows of 2 tokens a round at 21 ms against a 10 ms plain step:
    the window parks the batch, but the drafter emits blocks of 3 at that
    width, which win unless a round costs 29.4 ms. No verdict, and the
    batch speculates again after its cooldown."""
    monkeypatch.setattr(spec, "_RESUME_MIN_REMAINING", 0)
    monkeypatch.setattr(spec, "_BatchPark", _Clocked21)
    lm = _VerifyEchoLM()
    spec._PLAIN_STEP_MS[(spec._plain_key(lm), 4)] = [10.0]
    d = _ShortEchoDrafter(cap=0)
    d.batch_park = True
    _drive_armless(d, B=4, max_tokens=40, lm=lm)
    assert 4 in lm.plain_widths
    assert not spec._park_never(lm, 4)
    assert len(d.prefill_calls) >= 2


class _BareEchoDrafter(_EchoDrafter):
    """Declares no ceiling: the blocks its rows can emit are unknown."""

    batch_block_ceiling = None


def test_a_drafter_that_declares_no_ceiling_bounds_no_width(monkeypatch):
    """Rounds of 2 tokens a row at 31.6 ms against 15.62 ms plain steps,
    on a drafter that does not say how many tokens its rows can emit: the
    window parks the batch, but no width verdict is set."""
    monkeypatch.setattr(spec, "_RESUME_MIN_REMAINING", 0)
    monkeypatch.setattr(spec, "_BatchPark", _Clocked)
    lm = _VerifyEchoLM()
    spec._PLAIN_STEP_MS[(spec._plain_key(lm), 2)] = [15.62]
    d = _BareEchoDrafter(cap=0)
    d.batch_park = True
    _drive_armless(d, B=2, max_tokens=40, lm=lm)
    assert 2 in lm.plain_widths
    assert not spec._park_never(lm, 2)


@pytest.mark.parametrize("rows, ladder, ceiling", [
    (2, "0.5:2,0:1", 3), (4, "0.5:2,0:1", 3), (5, "0.5:2,0:1", 3),
    (6, "0.5:2,0:1", 2), (8, "0.5:2,0:1", 2),
    (2, "", 4), (4, "", 4), (5, "", 3), (8, "", 2),
    (2, "0.5:2", 4), (4, "0.9:1,0.2:2", 4)])
def test_qwen4_mtp_rows_emit_at_most_their_ceiling(rows, ladder, ceiling):
    """Blocks of 4 within a 16-row verify, and the ladder's most drafts
    where every confidence takes a step of it."""
    from types import SimpleNamespace
    from gmlx.models.qwen4_exp import mtp as q4mtp
    steps = q4mtp._parse_ladder(ladder) if ladder else ()
    drafter = SimpleNamespace(_ladder=steps)
    assert q4mtp.Qwen4ExpMTPDrafter.batch_block_ceiling(
        drafter, 4, rows) == ceiling


@pytest.mark.parametrize("block, rows, ceiling", [
    (4, 2, 4), (4, 4, 4), (4, 5, 3), (4, 8, 2), (3, 2, 3), (8, 2, 4)])
def test_dflash2_rows_emit_their_whole_block(block, rows, ceiling):
    from gmlx.spec.dflash_drafter import DFlash2Drafter
    assert DFlash2Drafter.batch_block_ceiling(None, block, rows) == ceiling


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
    spec._PARK_NEVER[(spec._plain_key(lm), 4)] = [10**9, 31.6, 2, 15.62]
    _queue_injection(model, lm)
    out, _, _ = _drive(d, B=3, max_tokens=4, model=model, lm=lm,
                       prompt_cache=[_FakeCache(width=3)])
    assert d.shared_kv_calls == 1         # armed at formation (3 rows)
    assert d.forward_calls == []          # then never drafted or seeded
    assert out and all(meta["round_len"] == 1 for _, meta in out)
    assert len(out[0][0]) == 4
    assert any("park: B=4" in m for m in spec._width_cap_logged)


def _judged(p, plain_ms):
    """A window of 31.6 ms rounds of 2 tokens at 8 rows, then the parked
    steps that judge it, of ``plain_ms`` each."""
    p.left = 0
    p.rearm()
    for _ in range(3):
        p.spec_round(8, 31.6, 2.0, 2)
    for _ in range(spec._PARK_PROBE):
        p.plain_round(8, plain_ms)


def _run_out(p):
    """Plain steps at 8 rows until the width's verdict runs out."""
    steps = 0
    while p.never(8):
        p.plain_round(8, 15.62)
        steps += 1
    return steps


def test_a_first_verdict_is_short_and_doubles_when_judged_again():
    """Another model's worker can stretch a window's rounds unseen: a
    first verdict lasts one cooldown of plain steps. A width judged the
    same again after it runs out stays plain twice as long, up to the
    park's longest cooldown; a bound its steps beat, or a window that
    wins, starts it over."""
    lm = object()
    spec._PLAIN_STEP_MS[(id(lm), 8)] = [15.62]
    p = _BatchPark(lm)
    longest = spec._PARK_COOL_MAX * spec._PARK_COOLDOWN
    for steps in (4, 8, 16, 32, 64, 128, longest, longest):
        _judged(p, 15.62)
        assert p.never(8)
        assert _run_out(p) == steps
    # 2 steps of 20 ms beat the round: not a width no acceptance wins.
    _judged(p, 20.0)
    assert not p.never(8)
    for steps in (4, 8):
        _judged(p, 15.62)
        assert _run_out(p) == steps
    # A winning window (5 tokens a row in 31.6 ms) starts it over too.
    p.left = 0
    p.rearm()
    for _ in range(3):
        assert p.spec_round(8, 31.6, 5.0, 2) is None
    _judged(p, 15.62)
    assert _run_out(p) == 4
    # The doubling goes with its target.
    assert (id(lm), 8) in spec._PARK_NEVER_LEN
    spec._plain_target_gone(id(lm))
    assert not spec._PARK_NEVER_LEN


def test_a_parked_step_after_a_held_one_is_not_the_batchs_own(monkeypatch):
    """The consumer holds every other parked step 25 ms: the step after
    each finished its forward under the hold and takes 2 ms of wall time.
    Those are not plain steps to judge by: 2 steps of the one quiet 15 ms
    step beat the 25 ms round, and one step is too few for a verdict."""
    monkeypatch.setattr(spec, "_PARK_PROBE", 8)
    lm = object()
    spec._PLAIN_STEP_MS[(id(lm), 8)] = [15.0]
    p = _BatchPark(lm)
    for _ in range(3):
        lost = p.spec_round(8, 25.0, 1.0, 2)
    assert lost is not None
    steps = [(15.0, 0.0), (40.0, 25.0)] + [(2.0, 0.0), (40.0, 25.0)] * 2
    steps += [(2.0, 0.0), (15.0, 0.0)]
    assert len(steps) == spec._PARK_PROBE
    for ms, host in steps:
        p.plain_round(8, ms, host=host)
    assert p.bound is None and not p.never(8)
    # The same steps with none held: 2 steps of 2 ms lose to no round.
    p.left = 0
    p.rearm()
    for _ in range(3):
        p.spec_round(8, 25.0, 1.0, 2)
    for _ in range(spec._PARK_PROBE):
        p.plain_round(8, 2.0)
    assert p.never(8)


def test_a_cap_gated_batch_runs_a_verdict_down_and_rearms(monkeypatch):
    """Cap 2: a batch of three forms gated by the cap, and 2 rows is a
    width no acceptance wins for 6 more plain steps. Row 0 finishes: the
    2 rows left decode those steps plain, the verdict runs out, and the
    batch arms."""
    monkeypatch.setattr(spec, "_RESUME_MIN_REMAINING", 0)
    lm = _VerifyEchoLM()
    spec._PARK_NEVER[(spec._plain_key(lm), 2)] = [6, 31.6, 2, 15.62]
    d = _ArmableDrafter(cap=2)
    d.batch_park = True

    def finish_row0(orig, tok):
        return orig == 0 and len(lm.plain_widths) >= 3

    out, _, _ = _drive_armless(d, B=3, max_tokens=40, lm=lm,
                               stop_check=finish_row0)
    assert not spec._park_never(lm, 2)
    assert lm.plain_widths.count(2) >= 6
    assert d.prefill_calls[:1] == [(2, 1, 8)] and 2 in lm.verify_widths
    for r in (1, 2):
        seq = [t[r] for t, _ in out if t[r] is not None]
        assert seq == [(r + 2 + i) % VOCAB for i in range(len(seq))], r


def test_rounds_the_host_held_bound_no_width():
    """Rounds of 80 ms, 40 of them the host's work: their own 40 ms is
    more than 2 plain steps of 15.62 ms, but a round the host held does
    not time its own work. The window bounds nothing, and the quiet
    parked steps after it set no verdict."""
    lm = object()
    spec._PLAIN_STEP_MS[(id(lm), 8)] = [15.62]
    p = _BatchPark(lm)
    for _ in range(3):
        lost = p.spec_round(8, 80.0, 2.0, 2, host=40.0)
    assert lost is not None and p.bound is None
    for _ in range(spec._PARK_PROBE):
        p.plain_round(8, 15.62)
    assert not p.never(8)


class _FastPlainClocked(_BatchPark):
    """The loop's park, booking a served plain step (1 ms, no host work)
    for the fake target's; speculative rounds keep the loop's times."""

    def plain_round(self, width, ms, host=0.0):
        return super().plain_round(width, 1.0, 0.0)


class _Clock:
    """The loop's clock, read as time.perf_counter: each read takes 0.1
    ms, so a round's own time is a fixed count of reads, under 5 ms."""

    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        self.now += 1e-4
        return self.now


class _BusyModel:
    """A host whose drain before each round does 10 ms of work on the
    loop's clock (a queued prompt's prefill chunk), none of it at a
    yield."""

    def __init__(self, clock):
        self.clock = clock

    @property
    def _generator_injections(self):
        self.clock.now += 0.01
        return None


def test_host_work_before_a_round_sets_no_verdict_in_the_loop(monkeypatch):
    """Every draft accepted: rounds of 2 tokens a row well under 2 plain
    steps of their own. The host works 10 ms before each round, between
    the last round's end and this one's start, against a plain step of 1
    ms: the window parks the batch, but that work is not the round's, and
    no verdict is set. Time is the patched clock's, not the wall's."""
    clock = _Clock()
    monkeypatch.setattr(spec, "time", clock)
    monkeypatch.setattr(spec, "_BatchPark", _FastPlainClocked)
    lm = _VerifyEchoLM()
    spec._PLAIN_STEP_MS[(spec._plain_key(lm), 2)] = [1.0]
    d = _EchoDrafter(cap=0)
    d.batch_park = True
    lines = []
    monkeypatch.setattr(spec, "_round_log_note",
                        lambda msg: lines.append(msg))
    _drive_armless(d, B=2, max_tokens=40, lm=lm, model=_BusyModel(clock))
    assert len(lm.plain_widths) >= spec._PARK_PROBE
    # A first verdict would have run out by the batch's end: read the log.
    assert not [m for m in lines if m.startswith("park never")]


def test_steps_of_another_width_judge_no_bound(monkeypatch):
    """A window at 8 rows parks the batch and bounds the width; a row
    leaves, and the 7 rows' steps take 5 ms. They are not the plain step
    of 8 rows: back at 8, no verdict, though 2 such steps lose to no
    round."""
    monkeypatch.setattr(spec, "_PARK_PROBE", 6)
    lm = object()
    spec._PLAIN_STEP_MS[(id(lm), 8)] = [15.62]
    p = _BatchPark(lm)
    for _ in range(3):
        p.spec_round(8, 31.6, 2.0, 2)
    assert p.bound is not None
    for width, ms in ((8, 20.0), (8, 20.0), (7, 5.0), (7, 5.0), (7, 5.0),
                      (8, 20.0)):
        p.plain_round(width, ms)
    assert p.bound is None and not p.never(8)


def test_a_rearm_drops_the_bound_in_flight():
    """A window at 8 rows bounds the width; the batch is down to one row
    two steps later and re-arms. Steps of 8 rows after that, at another
    depth (5 ms), judge no bound of the window before."""
    lm = object()
    spec._PLAIN_STEP_MS[(id(lm), 8)] = [15.62]
    p = _BatchPark(lm)
    for _ in range(3):
        p.spec_round(8, 31.6, 2.0, 2)
    for _ in range(spec._PARK_SKIP):
        p.plain_round(8, 15.62)
    assert p.bound is not None
    p.rearm()
    assert p.bound is None
    for _ in range(spec._PARK_PROBE):
        p.plain_round(8, 5.0)
    assert not p.never(8)


def test_plain_round_ignores_host_spike():
    """A plain probe step with a large host pause (e.g. clear_cache or
    retirement) must not poison _PLAIN_STEP_MS."""
    lm = object()
    p = _BatchPark(lm)
    p.width = 8
    p.skip = 0
    p.plain_round(8, 10.5, host=0.4)
    p.plain_round(8, 41.0, host=29.2)
    p.plain_round(8, 16.0, host=0.5)  # step right after host spike: ignored
    p.plain_round(8, 10.7, host=0.4)
    assert spec._PLAIN_STEP_MS[(id(lm), 8)] == [10.5, 10.7]
