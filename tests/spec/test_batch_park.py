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
    monkeypatch.setattr(spec, "_PARK_ON", True)
    monkeypatch.setattr(spec, "_PARK_WINDOW", 3)
    monkeypatch.setattr(spec, "_PARK_PROBE", 4)
    monkeypatch.setattr(spec, "_PARK_COOLDOWN", 4)
    monkeypatch.setattr(spec, "_PARK_MARGIN", 0.02)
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
