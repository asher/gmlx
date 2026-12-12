"""Park ring: a parked batch keeps each plain step's capture and re-arms
its drafter from its last positions, not from one."""

import gc

import mlx.core as mx
import pytest

import gmlx.spec.speculative as spec
from gmlx.spec.park_ring import ParkRing

from test_batch_park import _Clocked, _park  # noqa: F401  (autouse fixture)
from test_mtp_preempt_resume import (VOCAB, _ArmableDrafter, _drive_armless,
                                     _VerifyEchoLM)
from test_mtp_width_cap import _FakeCache


class _CaptureLM(_VerifyEchoLM):
    """Echo target whose plain step returns the capture a verify returns.
    The capture at a position holds the token fed there, so a seed shows
    which positions it took."""

    plain_step_capture = True

    def __init__(self, width=8):
        super().__init__()
        self.width = width
        self.capture_widths = []

    def __call__(self, x, cache=None, return_hidden=False,
                 return_shared_kv=False, **kw):
        out = super().__call__(x, cache, return_hidden=return_hidden,
                               return_shared_kv=return_shared_kv, **kw)
        if return_hidden:
            B, S = x.shape
            out.hidden_states = [mx.broadcast_to(
                x.astype(mx.float32)[:, :, None], (B, S, self.width))]
            if not return_shared_kv:
                # A plain step with its capture, not a verify.
                self.verify_widths.pop()
                self.capture_widths.append(B)
        return out


class _SeedDrafter(_ArmableDrafter):
    """Records each seed's tokens, the token each capture holds, and the
    next tokens."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.seeds = []

    def prefill_from_target_hidden(self, tokens, hidden, next_tokens,
                                   sampler, dtype, **kw):
        super().prefill_from_target_hidden(tokens, hidden, next_tokens,
                                           sampler, dtype, **kw)
        self.seeds.append((tokens.tolist(), hidden[..., 0].tolist(),
                           next_tokens.tolist()))


class _Rings(ParkRing):
    """The loop's ring, kept for the test to read."""

    seen: list = []

    def __init__(self, size):
        super().__init__(size)
        _Rings.seen.append(self)
        self.rows = []
        self.peak = 0

    def write(self, tokens, capture):
        super().write(tokens, capture)
        self.rows.append(int(self.cap.shape[0]))
        self.peak = max(self.peak, self.nbytes())


@pytest.fixture
def parking(monkeypatch):
    """A drafter whose batch always loses to plain decode. The loop's park
    books served times (_Clocked): rounds of one token a row at 31.6 ms
    against 15.62 ms plain steps, so a slow host decides no window."""
    monkeypatch.setattr(spec, "_PARK_RING", 4)
    monkeypatch.setattr(spec, "_PARK_COOLDOWN", 6)
    monkeypatch.setattr(spec, "_RESUME_MIN_REMAINING", 0)
    monkeypatch.setattr(spec, "ParkRing", _Rings)
    monkeypatch.setattr(spec, "_BatchPark", _Clocked)
    _Rings.seen = []

    def make(lm):
        spec._PLAIN_STEP_MS[(id(lm), 2)] = [1e-6]
        spec._PLAIN_STEP_MS[(id(lm), 3)] = [1e-6]
        d = _SeedDrafter(cap=0)
        d.batch_park = True
        return d
    return make


def _chain(seq):
    return all(b == (a + 1) % VOCAB for a, b in zip(seq, seq[1:]))


def test_ring_keeps_the_last_positions_in_order():
    r = ParkRing(3)
    assert r.held() == 0 and r.arrays() == []
    for t in range(5):
        r.write(mx.array([t, 10 + t]), mx.array([[[t]], [[10 + t]]],
                                                dtype=mx.float32))
    assert r.held() == 3
    tok, cap = r.window(3)
    assert tok.tolist() == [[2, 3, 4], [12, 13, 14]]
    assert cap[..., 0].tolist() == [[2, 3, 4], [12, 13, 14]]
    assert r.window(2)[0].tolist() == [[3, 4], [13, 14]]
    r.keep_rows([1])
    assert r.window(3)[0].tolist() == [[12, 13, 14]] and r.fill == [3]
    # A row joins with two prompt positions: they end where the others do.
    r.add_row(mx.array([7, 8, 9]), mx.array([[8.0], [9.0]]))
    assert r.fill == [3, 2] and r.held() == 2
    assert r.window(2)[0].tolist() == [[13, 14], [8, 9]]
    assert r.window(2)[1][..., 0].tolist() == [[13, 14], [8, 9]]
    r.write(mx.array([15, 10]), mx.array([[[15]], [[10]]], dtype=mx.float32))
    assert r.window(3)[0].tolist() == [[13, 14, 15], [8, 9, 10]]
    r.add_row(None, None)
    assert r.held() == 0
    r.keep_rows([])
    assert r.cap is None and r.nbytes() == 0


def test_a_parked_batch_rearms_from_its_last_positions(parking):
    lm = _CaptureLM()
    d = parking(lm)
    out, lm, _ = _drive_armless(d, B=2, max_tokens=60, lm=lm, rounds=16)
    assert lm.plain_widths == [] and set(lm.capture_widths) == {2}
    assert len(d.seeds) >= 2
    toks, caps, nxt = d.seeds[1]
    for r in range(2):
        # Four parked positions and the capture round's own, in order,
        # each capture the one its token's step returned.
        assert len(toks[r]) == 5 and _chain(toks[r]), toks[r]
        assert caps[r] == toks[r]
        assert nxt[r] == (toks[r][-1] + 1) % VOCAB
    rows = [[t[r] for t, _ in out] for r in range(2)]
    for r, seq in enumerate(rows):
        assert seq == [(r + 2 + i) % VOCAB for i in range(len(seq))], r


def test_ring_off_rearms_from_one_position(parking, monkeypatch):
    monkeypatch.setattr(spec, "_PARK_RING", 0)
    lm = _CaptureLM()
    d = parking(lm)
    _drive_armless(d, B=2, max_tokens=60, lm=lm, rounds=16)
    assert lm.capture_widths == [] and set(lm.plain_widths) == {2}
    assert len(d.seeds) >= 2
    assert [len(t[0]) for t, _, _ in d.seeds[1:]] == [1] * (len(d.seeds) - 1)


def test_a_target_without_plain_capture_keeps_no_ring(parking):
    lm = _VerifyEchoLM()
    d = parking(lm)
    _drive_armless(d, B=2, max_tokens=60, lm=lm, rounds=16)
    assert set(lm.plain_widths) == {2} and _Rings.seen == []
    assert d.prefill_calls[1] == (2, 1, 8)


def test_each_park_seeds_only_its_own_positions(parking, monkeypatch):
    """A park shorter than the ring after a longer one: its re-arm must not
    reach back past the speculative rounds between them."""
    monkeypatch.setattr(spec, "_PARK_RING", 8)
    monkeypatch.setattr(spec, "_PARK_COOLDOWN", 10)
    lm = _CaptureLM()
    d = parking(lm)
    real_lose = spec._BatchPark._lose

    def lose(self, rate):
        # Second park: 3 steps where the cooldown would double.
        out = real_lose(self, rate)
        if len(d.seeds) >= 2:
            self.left = 3
        return out
    monkeypatch.setattr(spec._BatchPark, "_lose", lose)
    _drive_armless(d, B=2, max_tokens=120, lm=lm, rounds=40)
    assert len(d.seeds) >= 3
    lens = [len(t[0]) for t, _, _ in d.seeds[1:3]]
    assert lens[0] == 9 and lens[1] < 9, lens
    for toks, caps, _ in d.seeds[1:3]:
        for r in range(2):
            assert _chain(toks[r]) and caps[r] == toks[r]


def test_a_row_that_leaves_a_parked_batch_leaves_its_ring(parking):
    lm = _CaptureLM()
    d = parking(lm)

    def finish_row1(orig, tok):
        return orig == 1 and len(lm.capture_widths) >= 3

    _drive_armless(d, B=3, max_tokens=60, lm=lm, rounds=20,
                   stop_check=finish_row1)
    ring = _Rings.seen[0]
    assert 3 in ring.rows and 2 in ring.rows
    toks, caps, _ = d.seeds[1]
    assert len(toks) == 2
    # The rows kept are rows 0 and 2, each on its own chain.
    assert (toks[1][-1] - toks[0][-1]) % VOCAB == 2
    for r in range(2):
        assert len(toks[r]) == 5 and _chain(toks[r]) and caps[r] == toks[r]


def test_a_row_that_joins_a_parked_batch_brings_its_prompt(parking,
                                                          monkeypatch):
    monkeypatch.setattr(spec, "_PARK_RING", 8)
    lm = _CaptureLM()
    d = parking(lm)
    model = type("M", (), {})()
    prompt_cache = [_FakeCache(width=2)]
    gen = spec._owned_decode_rounds_batch(
        model, d, lm, prompt_cache, hidden=None, b=[1, 2], shared_kv=None,
        seed_tokens=None, emitted=[1, 1], max_tokens=80, sampler=None,
        draft_block_size=None)
    while len(lm.capture_widths) < 2:
        next(gen)
    prompt = mx.array([[20, 21, 22, 23, 24, 25]], dtype=mx.int32)
    model._generator_injections = [{
        "uids": ["j"],
        "prompt_cache": [_FakeCache(width=1, offset=6)],
        # The capture covers the prompt's last three positions.
        "hidden": mx.broadcast_to(
            prompt[:, -3:].astype(mx.float32)[:, :, None], (1, 3, 8)),
        "prompt_tokens": prompt,
        "first_tokens": mx.array([26], dtype=mx.int32),
        "first_tokens_list": [26],
        "shared_kv_states": None,
    }]
    while len(d.seeds) < 2:
        next(gen)
    gen.close()
    assert 3 in _Rings.seen[0].rows
    toks, caps, _ = d.seeds[1]
    assert len(toks) == 3
    j = toks[2]
    # The joined row's seed runs on from its prompt's captured tail.
    assert 25 in j and 26 in j and j[0] >= 23, j
    assert _chain(j) and caps[2] == j and len(toks[0]) == len(j)


def test_rings_do_not_grow_with_requests_served(parking, monkeypatch):
    """Batch after batch parks with a ring of a few MB that sheds each row
    as it finishes; once a batch ends, nothing of its ring is left."""
    monkeypatch.setattr(spec, "_PARK_RING", 64)
    monkeypatch.setattr(spec, "_PARK_COOLDOWN", 80)
    rows, peaks = [], []

    def batch():
        _Rings.seen = []
        lm = _CaptureLM(width=1 << 14)
        d = parking(lm)

        def finish(orig, tok):
            return len(lm.capture_widths) >= 40 + 5 * orig

        _drive_armless(d, B=3, max_tokens=200, lm=lm, stop_check=finish)
        (ring,) = _Rings.seen
        rows.append(sorted(set(ring.rows), reverse=True))
        peaks.append(ring.peak)
        _Rings.seen = []
        del ring
        gc.collect()
        mx.synchronize()
        return mx.get_active_memory()

    first = batch()
    after = [batch() for _ in range(6)]
    # 3 rows of 64 positions of 64 KB while all three ran, then 2; the row
    # left alone re-arms.
    assert rows == [[3, 2]] * 7
    assert min(peaks) >= 3 * 64 * (1 << 16)
    assert max(after) - first < 2 << 20, (first, after)
