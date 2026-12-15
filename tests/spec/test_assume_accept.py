"""Assumed accept: a round submits its commit and the next draft behind the
verify, before the walk is read, as if every draft were accepted. The tokens
are the ones the plain order emits, and a round that is not fully accepted,
or a consumer that stops inside a round, leaves the target cache, the drafter
ring and the RNG key as the plain order leaves them."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import gmlx.spec.speculative as sp

from test_dflash2_drafter import (N_GEN, SEED, _annotated, _drafter,
                                  _engine_reference, _target)
from test_early_draft import PROMPT, _plain_rounds, _rng_keys, _run as _early_run, _same  # noqa: F401


@pytest.fixture(autouse=True)
def _plain_round_levers(monkeypatch):
    """The round levers start in their off form: each test turns on the
    ones it compares against the plain order."""
    import gmlx.spec.dflash_drafter as dd

    monkeypatch.setattr(sp, "_ACCEPT_COUNTED", False)
    monkeypatch.setattr(sp, "_VERIFY_AHEAD", 0)
    monkeypatch.setattr(dd, "_COUNTED_SHORT", False)


MODES = [False, True, "sharp"]

# The prompt of the assumed rounds. The random pair accepts a whole block
# only where the target's chain repeats a token the drafter proposes. From
# PROMPT, the 64 greedy tokens never do on mlx 0.32.5, whose grouped Conv1d
# init draws the target's depthwise conv at another scale; from this prompt
# they do once (one hit, 60 misses, on the CPU and the GPU).
HIT_PROMPT = [[5, 4, 3, 2, 1]]


def _kw(monkeypatch, sampled):
    """Greedy, the serve sampler, or a near-greedy sampler and draft: a
    random target accepts a whole sampled block only when both are sharp."""
    if sampled == "sharp":
        monkeypatch.setattr(sp, "_STOCH_DRAFT", (1e-4,) + tuple(sp._STOCH_DRAFT[1:]))
        return {"sampler": _annotated(temp=1e-4)}
    return {"sampler": _annotated()} if sampled else {}


def _run(monkeypatch, on, **kw):
    monkeypatch.setattr(sp, "_ASSUME_ACCEPT", on)
    for k in sp._assume_stats:
        sp._assume_stats[k] = 0
    out = _early_run(monkeypatch, False, **kw)
    out["stats"] = dict(sp._assume_stats)
    return out


_BASELINE_CACHE: dict = {}
_DEFAULT_STOCH_DRAFT = sp._STOCH_DRAFT


def _cached_baseline(key, fn):
    """Cache an immutable reference walk per device in a clean monkeypatch
    scope, so parametrized variants do not recompute the same baseline."""
    full_key = (str(mx.default_device()), *key)
    if full_key not in _BASELINE_CACHE:
        import gmlx.spec.dflash_drafter as dd
        import test_early_draft

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(sp, "_ACCEPT_COUNTED", False)
            mp.setattr(sp, "_VERIFY_AHEAD", 0)
            mp.setattr(sp, "_VERIFY_PREBUILT", 0)
            mp.setattr(sp, "_AHEAD_PREDICT", 0)
            mp.setattr(sp, "_PREBUILT_LATE_ROWS", 0)
            mp.setattr(sp, "_prebuilt_seen", {})
            mp.setattr(sp, "_STOCH_DRAFT", _DEFAULT_STOCH_DRAFT)
            mp.setattr(dd, "_COUNTED_SHORT", False)
            mp.setattr(test_early_draft, "_target", _target)
            mp.setattr(test_early_draft, "_drafter", _drafter)
            _BASELINE_CACHE[full_key] = fn(mp)
    return _BASELINE_CACHE[full_key]


def _run_hits(monkeypatch, on, **kw):
    return _run(monkeypatch, on, prompt=HIT_PROMPT, **kw)


def _plain_hits(sampled, n=64):
    return _cached_baseline(
        ("hits0", sampled, n),
        lambda mp: _run_hits(mp, False, n=n, floor=0.5, **_kw(mp, sampled)),
    )


def test_greedy_rounds_emit_the_plain_chain_on_hits_and_misses(monkeypatch):
    lm = _target()
    ref = _engine_reference(lm, mx.array(HIT_PROMPT), N_GEN)
    plain = _run_hits(monkeypatch, False, floor=0.5)
    on = _run_hits(monkeypatch, True, floor=0.5)
    assert on["toks"][:N_GEN] == ref == plain["toks"][:N_GEN]
    _same(plain, on)
    assert not any(plain["stats"].values())
    assert on["stats"]["hit"] + on["stats"]["miss"] > 0


@pytest.mark.parametrize("sampled", MODES)
@pytest.mark.parametrize("n", [24, 64])
def test_long_runs_hit_and_miss_and_keep_the_plain_state(monkeypatch, sampled, n):
    plain = _plain_hits(sampled, n=n)
    kw = _kw(monkeypatch, sampled)
    on = _run_hits(monkeypatch, True, n=n, floor=0.5, **kw)
    _same(plain, on)
    if n == 64 and sampled is not True:
        assert on["stats"]["hit"] > 0 and on["stats"]["miss"] > 0


@pytest.mark.parametrize("sampled", MODES)
def test_a_hit_submits_the_next_draft_before_its_round_goes_out(monkeypatch, sampled):
    plain = _plain_hits(sampled, n=64)
    kw = _kw(monkeypatch, sampled)
    on = _run_hits(monkeypatch, True, n=64, floor=0.5, **kw)
    # One more draft call per miss and per redraft; a hit's draft started
    # with fewer tokens out than the plain order's.
    extra = on["stats"]["miss"] + on["stats"]["skip"]
    assert len(on["drafts"]) == len(plain["drafts"]) + extra
    assert on["drafts"] != plain["drafts"]


@pytest.mark.parametrize("sampled", MODES)
@pytest.mark.parametrize("stop_after", [
    1, 2, 3, 4, 5,
    *(pytest.param(s, marks=pytest.mark.nightly) for s in range(6, 13)),
])
def test_a_stop_inside_a_round_leaves_the_plain_order_state(
        monkeypatch, sampled, stop_after):
    kw = _kw(monkeypatch, sampled)
    plain = _run_hits(monkeypatch, False, stop_after=stop_after, n=64, floor=0.5, **kw)
    kw = _kw(monkeypatch, sampled)
    on = _run_hits(monkeypatch, True, stop_after=stop_after, n=64, floor=0.5, **kw)
    _same(plain, on)


@pytest.mark.parametrize("sampled", MODES)
def test_a_bonus_in_the_skipped_range_redrafts_the_block(monkeypatch, sampled):
    from gmlx.spec.dflash_drafter import DFlash2Drafter

    orig = DFlash2Drafter.note_bonus
    calls = []

    def note_bonus(self, token):
        orig(self, token)
        calls.append(token)
        return len(calls) % 2 == 0

    plain = _plain_hits(sampled, n=64)
    monkeypatch.setattr(DFlash2Drafter, "note_bonus", note_bonus)
    kw = _kw(monkeypatch, sampled)
    on = _run_hits(monkeypatch, True, n=64, floor=0.5, **kw)
    _same(plain, on)
    if sampled is not True:
        assert on["stats"]["skip"] > 0


def test_note_bonus_reports_a_token_in_the_skipped_range():
    lm = _target()
    from gmlx.spec import dflash_drafter as dd

    drafter = _drafter(lm)
    drafter.reset(lm)
    vocab = int(drafter.config.vocab_size)
    dd._open_ring(drafter._cache, vocab, [0])
    skip = drafter._head_skip()
    if skip is None:
        pytest.skip("vocabulary too small for a skipped range")
    assert drafter.note_bonus(0)
    assert not drafter.note_bonus(skip[0])


def _close(a, b, exact=True):
    """Same tokens, counters, target cache and RNG key; the ring equal to
    rounding (its rows come from another batch width or key order). Not
    ``exact``: the target cache equal to rounding too."""
    import numpy as np

    assert a["toks"] == b["toks"]
    assert a["counts"] == b["counts"]
    for key in ("target",) + _rng_keys(a, b):
        assert len(a[key]) == len(b[key])
        for x, y in zip(a[key], b[key]):
            assert x.shape == y.shape
            if key == "target" and not exact:
                assert np.allclose(x, y, rtol=1e-5, atol=1e-5)
            else:
                assert np.array_equal(x, y)
    assert len(a["ring"]) == len(b["ring"])
    for x, y in zip(a["ring"], b["ring"]):
        assert x.shape == y.shape and np.allclose(x, y, rtol=2e-2, atol=1e-2)
    assert (a["occ"] is None) == (b["occ"] is None)
    if a["occ"] is not None:
        assert np.array_equal(a["occ"], b["occ"])
    assert not a["pending"] and not b["pending"]


# --- counted: the accepted count read on the GPU, no assumption ---------------

class _RowLinear(nn.Linear):
    """A Linear that runs each row of its input on its own, so a row
    rounds the same at any batch width. On the GPU a float32 matmul of 2
    or more rows runs its GEMM at tf32, about 1e-3 from the same row
    alone."""

    def __call__(self, x):
        if x.ndim < 2 or x.shape[-2] == 1:
            return nn.Linear.__call__(self, x)
        return mx.concatenate([nn.Linear.__call__(self, x[..., i:i + 1, :])
                               for i in range(x.shape[-2])], axis=-2)


def _rows_alone(drafter):
    for _, m in drafter.named_modules():
        if type(m) is nn.Linear:
            m.__class__ = _RowLinear
    return drafter


def _run_counted(monkeypatch, on, window=8, causal=None, rows_alone=False,
                 **kw):
    """A short window, so the ring is full a few rounds in: the counted
    form reads a full window behind the live rows. ``rows_alone``: the
    drafter's Linears run one row at a time (``_RowLinear``)."""
    import test_early_draft

    def make(lm):
        drafter = _drafter(lm, window=window, is_causal=causal)
        return _rows_alone(drafter) if rows_alone else drafter

    monkeypatch.setattr(sp, "_ACCEPT_COUNTED", on)
    monkeypatch.setattr(test_early_draft, "_drafter", make)
    return _run(monkeypatch, False, **kw)


@pytest.mark.parametrize("sampled", MODES)
@pytest.mark.parametrize("stop_after", [None, 2, 13, 31])
def test_counted_rounds_on_a_ring_shorter_than_the_window(
        monkeypatch, sampled, stop_after):
    """A window the run never fills: without the lever no round is
    counted, with it rounds are, and tokens and state stay the plain
    order's, through a stop too."""
    import gmlx.spec.dflash_drafter as dd

    kw = dict(n=96, floor=0.5, window=4096)
    if stop_after is not None:
        kw["stop_after"] = stop_after
    plain = _run_counted(monkeypatch, False, **kw, **_kw(monkeypatch, sampled))
    off = _run_counted(monkeypatch, True, **kw, **_kw(monkeypatch, sampled))
    assert off["stats"]["counted"] == 0
    monkeypatch.setattr(dd, "_COUNTED_SHORT", True)
    on = _run_counted(monkeypatch, True, **kw, **_kw(monkeypatch, sampled))
    _close(plain, on)
    if stop_after is None:
        assert on["stats"]["counted"] > 0


@pytest.mark.parametrize("floor", [0.5, 0.0])
@pytest.mark.parametrize("sampled", MODES)
def test_counted_rounds_keep_the_plain_tokens_and_state(monkeypatch, sampled,
                                                         floor):
    """A row floor of 0 leaves no cut pending: its rounds are counted as a
    cut round's are."""
    plain = _run_counted(monkeypatch, False, n=96, floor=floor,
                         **_kw(monkeypatch, sampled))
    on = _run_counted(monkeypatch, True, n=96, floor=floor,
                      **_kw(monkeypatch, sampled))
    _close(plain, on)
    # Every round past the ring's fill is counted, whatever it accepted.
    assert on["stats"]["counted"] > 0
    assert on["stats"]["hit"] == 0


@pytest.mark.parametrize("window,sampled", [(8, m) for m in MODES]
                         + [(4096, False), (4096, "sharp")])
def test_counted_rounds_of_a_causal_drafter_keep_the_plain_tokens_and_state(
        monkeypatch, sampled, window):
    """A causal drafter (a block row sees the block rows up to its own)
    has its rounds counted on a full ring and on one shorter than the
    window, with the plain order's tokens and state. On the short ring the
    counted block is the plain one to rounding only (see
    test_a_counted_block_on_a_short_ring_is_the_plain_block_to_rounding),
    so only greedy and near-greedy draws are held to the plain tokens."""
    import gmlx.spec.dflash_drafter as dd

    monkeypatch.setattr(dd, "_COUNTED_SHORT", True)
    plain = _run_counted(monkeypatch, False, n=96, floor=0.5, window=window,
                         causal=True, **_kw(monkeypatch, sampled))
    on = _run_counted(monkeypatch, True, n=96, floor=0.5, window=window,
                      causal=True, **_kw(monkeypatch, sampled))
    _close(plain, on)
    assert on["stats"]["counted"] > 0


@pytest.mark.parametrize("causal", [True, False])
def test_counted_rounds_across_the_end_of_the_ring_buffer(monkeypatch, causal):
    """A buffer that ends a few rows past the window: a round whose block
    would run past its end is not counted, and the rounds keep the plain
    order's tokens and state. A causal drafter, and one with the row index
    forms off, read the ring only through the mask."""
    import gmlx.spec.dflash_drafter as dd

    monkeypatch.setattr(dd, "_RING_SLACK", 16)
    monkeypatch.setattr(dd, "_COUNTED_GATHER", False)
    real, ends = dd.DFlashAttention.ring_counted_ok, []

    def spy(self, cache, block, most, ahead=0):
        ok = real(self, cache, block, most, ahead)
        if not ok and int(cache._idx) + ahead + block > int(cache.keys.shape[2]):
            ends.append(int(cache._idx))
        return ok

    monkeypatch.setattr(dd.DFlashAttention, "ring_counted_ok", spy)
    kw = dict(n=320, floor=0.5, window=241, causal=causal)
    plain = _run_counted(monkeypatch, False, **kw)
    on = _run_counted(monkeypatch, True, **kw)
    _close(plain, on)
    assert on["stats"]["counted"] > 0 and ends


@pytest.mark.parametrize("sampled", MODES)
@pytest.mark.parametrize("stop_after", [
    1, 3, 8, 13, 31, 40,
    *(pytest.param(s, marks=pytest.mark.nightly) for s in (2, 5, 21, 30, 32, 33)),
])
def test_a_stop_inside_a_counted_round_leaves_the_plain_order_state(
        monkeypatch, sampled, stop_after):
    plain = _run_counted(monkeypatch, False, stop_after=stop_after, n=96,
                         floor=0.5, **_kw(monkeypatch, sampled))
    on = _run_counted(monkeypatch, True, stop_after=stop_after, n=96,
                      floor=0.5, **_kw(monkeypatch, sampled))
    _close(plain, on)


@pytest.mark.parametrize("stop_after", [None, 13])
def test_counted_rounds_read_in_place_keep_the_plain_tokens_and_state(
        monkeypatch, stop_after):
    """The in-place counted draft (kq key bounds) through the round loop,
    bf16 at head dim 128 on the GPU: commit ahead, counted draft, trim,
    redraft and a stop leave the plain order's tokens and state."""
    import dataclasses

    import gmlx.spec.dflash_drafter as dd
    import test_early_draft
    from gmlx.spec.dflash_drafter import DFlash2Drafter
    from test_dflash2_drafter import _config, _tcfg

    if not dd._in_place_ready():
        pytest.skip("kq.sdpa_fa_verify with key bounds needs the GPU and kq")
    calls = []
    real = dd._bounded_sdpa
    monkeypatch.setattr(dd, "_bounded_sdpa",
                        lambda *a: calls.append(1) or real(*a))

    def target():
        lm = _target()
        lm.set_dtype(mx.bfloat16)
        return lm

    def drafter(lm):
        d = DFlash2Drafter(dataclasses.replace(_config(_tcfg(), window=8),
                                               head_dim=128))
        d.set_dtype(mx.bfloat16)
        mx.eval(d.parameters())
        d.reset(lm)
        return d

    monkeypatch.setattr(test_early_draft, "_target", target)
    monkeypatch.setattr(test_early_draft, "_drafter", drafter)
    kw = dict(n=96, floor=0.5)
    if stop_after is not None:
        kw["stop_after"] = stop_after
    monkeypatch.setattr(sp, "_ACCEPT_COUNTED", False)
    plain = _run(monkeypatch, False, **kw)
    assert not calls
    monkeypatch.setattr(sp, "_ACCEPT_COUNTED", True)
    on = _run(monkeypatch, False, **kw)
    assert on["stats"]["counted"] > 0 and calls
    _close(plain, on)


@pytest.mark.parametrize("form", ["two_piece", "one_take", "masked"])
def test_a_counted_block_is_the_block_drafted_after_the_trim(monkeypatch, form):
    """The counted draft against the plain draft of the same ring, for
    every count of dead rows. Read by row index, in two pieces or (on the
    GPU, beside the in-place read) one take, it has the plain draft's keys
    in the plain order: the same bits. Only the one take writes the rows
    past the live end."""
    import numpy as np

    import gmlx.spec.dflash_drafter as dd
    from test_dflash2_drafter import BLOCK, CAPTURE

    monkeypatch.setattr(dd, "_COUNTED_GATHER", form != "masked")
    monkeypatch.setattr(dd, "_COUNTED_IN_PLACE", form == "one_take")
    if form == "one_take" and not dd._in_place_ready():
        pytest.skip("the one-take gather runs on the GPU beside kq key bounds")

    lm = _target()
    drafter = _drafter(lm, window=8)
    lm.set_dflash_capture(CAPTURE)
    drafter.reset(lm)
    hidden = int(drafter._hidden) * (1 + drafter._n_targets)
    window = int(drafter.config.sliding_window)
    mx.random.seed(3)
    drafter.append_context(drafter._captures(
        mx.random.normal((1, window + 3, hidden))))
    rows = mx.random.normal((1, BLOCK, hidden))
    block = mx.array([[5] + [int(drafter.config.mask_token_id)] * (BLOCK - 1)])
    most = BLOCK - 1
    mark = drafter.accept_mark(BLOCK)
    assert mark is not None and drafter.counted_ok(BLOCK, most, BLOCK)
    for dead in range(BLOCK):
        drafter.append_context(drafter._captures(rows))
        assert drafter.counted_ok(BLOCK, most)
        ring = drafter._cache[0]
        idx = int(ring._idx)
        past = np.array(ring.keys[..., idx:idx + BLOCK, :])
        got = drafter._draft_hidden(block, (mx.array(dead), most))
        mx.eval(got)
        written = not np.array_equal(
            past, np.array(drafter._cache[0].keys[..., idx:idx + BLOCK, :]))
        assert written == (form != "two_piece")
        kept = drafter.accept_trim(mark, dead)
        want = drafter._draft_hidden(block)
        g = np.array(got.astype(mx.float32))
        w = np.array(want.astype(mx.float32))
        if form != "masked":
            assert np.array_equal(g, w)
        else:
            # Same sums in another key order: equal to rounding.
            assert np.allclose(g, w, rtol=2e-3, atol=2e-4)
        drafter.accept_undo(kept)


@pytest.mark.parametrize("window,ctx", [(8, 11), (4096, 11)])
def test_a_causal_counted_block_is_the_block_drafted_after_the_trim(
        monkeypatch, window, ctx):
    """A causal drafter's counted draft, on a full ring (the masked form:
    the row index forms are for a block whose rows all see each other) and
    on one shorter than the window, against the plain draft of the same
    ring after the trim, for every count of dead rows: equal to
    rounding."""
    import numpy as np

    import gmlx.spec.dflash_drafter as dd
    from test_dflash2_drafter import BLOCK, CAPTURE

    monkeypatch.setattr(dd, "_COUNTED_SHORT", True)
    lm = _target()
    drafter = _drafter(lm, window=window, is_causal=True)
    assert all(layer.self_attn.is_causal for layer in drafter.layers)
    lm.set_dflash_capture(CAPTURE)
    drafter.reset(lm)
    hidden = int(drafter._hidden) * (1 + drafter._n_targets)
    mx.random.seed(3)
    drafter.append_context(drafter._captures(
        mx.random.normal((1, ctx, hidden))))
    rows = mx.random.normal((1, BLOCK, hidden))
    block = mx.array([[5] + [int(drafter.config.mask_token_id)] * (BLOCK - 1)])
    most = BLOCK - 1
    mark = drafter.accept_mark(BLOCK)
    assert mark is not None and drafter.counted_ok(BLOCK, most, BLOCK)
    for dead in range(BLOCK):
        drafter.append_context(drafter._captures(rows))
        got = drafter._draft_hidden(block, (mx.array(dead), most))
        mx.eval(got)
        kept = drafter.accept_trim(mark, dead)
        want = drafter._draft_hidden(block)
        assert np.allclose(np.array(got.astype(mx.float32)),
                           np.array(want.astype(mx.float32)),
                           rtol=2e-3, atol=2e-4), dead
        drafter.accept_undo(kept)


def test_a_causal_counted_block_is_not_the_block_every_row_sees():
    """The causal term is live: the plain draft of a causal drafter
    differs from the same weights drafting without it, so the test above
    tells the two masks apart."""
    import numpy as np

    from test_dflash2_drafter import BLOCK, CAPTURE

    lm = _target()
    lm.set_dflash_capture(CAPTURE)
    outs = []
    for causal in (True, False):
        mx.random.seed(11)
        drafter = _drafter(lm, window=8, is_causal=causal)
        hidden = int(drafter._hidden) * (1 + drafter._n_targets)
        mx.random.seed(3)
        drafter.append_context(drafter._captures(
            mx.random.normal((1, 11, hidden))))
        block = mx.array([[5] + [int(drafter.config.mask_token_id)] * (BLOCK - 1)])
        outs.append(np.array(drafter._draft_hidden(block).astype(mx.float32)))
    assert not np.allclose(outs[0], outs[1], rtol=2e-3, atol=2e-4)


@pytest.mark.parametrize("gather", [True, False])
def test_a_counted_block_read_in_place_is_the_plain_block_to_rounding(
        monkeypatch, gather):
    """The counted draft that reads the ring in place, its bounds on the
    GPU (GMLX_DFLASH_COUNTED_IN_PLACE, kq.sdpa_fa_verify), against the
    plain draft of the same ring, for every count of dead rows, at a head
    size and dtype the kq kernel takes. The keys split elsewhere: equal to
    rounding. GMLX_DFLASH_COUNTED_GATHER=0 takes the masked form in its
    place, also equal to rounding."""
    import dataclasses

    import numpy as np

    import gmlx.spec.dflash_drafter as dd
    from gmlx.spec.dflash_drafter import DFlash2Drafter
    from test_dflash2_drafter import BLOCK, CAPTURE, _config, _tcfg

    monkeypatch.setattr(dd, "_COUNTED_IN_PLACE", True)
    monkeypatch.setattr(dd, "_COUNTED_GATHER", gather)
    if not dd._in_place_ready():
        pytest.skip("kq.sdpa_fa_verify with key bounds needs the GPU and kq")
    calls = []
    real = dd._bounded_sdpa
    monkeypatch.setattr(dd, "_bounded_sdpa",
                        lambda *a: calls.append(1) or real(*a))
    lm = _target()
    lm.set_dtype(mx.bfloat16)
    cfg = dataclasses.replace(_config(_tcfg(), window=40), head_dim=128)
    drafter = DFlash2Drafter(cfg)
    drafter.set_dtype(mx.bfloat16)
    mx.eval(lm.parameters(), drafter.parameters())
    lm.set_dflash_capture(CAPTURE)
    drafter.reset(lm)
    hidden = int(drafter._hidden) * (1 + drafter._n_targets)
    mx.random.seed(3)
    drafter.append_context(drafter._captures(
        mx.random.normal((1, 43, hidden)).astype(mx.bfloat16)))
    rows = mx.random.normal((1, BLOCK, hidden)).astype(mx.bfloat16)
    block = mx.array([[5] + [int(drafter.config.mask_token_id)] * (BLOCK - 1)])
    most = BLOCK - 1
    mark = drafter.accept_mark(BLOCK)
    assert mark is not None and drafter.counted_ok(BLOCK, most, BLOCK)
    for dead in range(BLOCK):
        drafter.append_context(drafter._captures(rows))
        n = len(calls)
        got = drafter._draft_hidden(block, (mx.array(dead), most))
        mx.eval(got)
        assert (len(calls) > n) == gather
        kept = drafter.accept_trim(mark, dead)
        want = drafter._draft_hidden(block)
        assert np.allclose(np.array(got.astype(mx.float32)),
                           np.array(want.astype(mx.float32)),
                           rtol=2e-2, atol=2e-2)
        drafter.accept_undo(kept)


def test_a_counted_block_on_a_short_ring_is_the_plain_block_to_rounding(
        monkeypatch):
    """The masked form (GMLX_DFLASH_COUNTED_SHORT) against the plain draft
    of the same ring, for every count of dead rows."""
    import numpy as np

    import gmlx.spec.dflash_drafter as dd
    from test_dflash2_drafter import BLOCK, CAPTURE

    monkeypatch.setattr(dd, "_COUNTED_SHORT", True)
    lm = _target()
    drafter = _drafter(lm, window=4096)
    lm.set_dflash_capture(CAPTURE)
    drafter.reset(lm)
    hidden = int(drafter._hidden) * (1 + drafter._n_targets)
    mx.random.seed(3)
    drafter.append_context(drafter._captures(
        mx.random.normal((1, 11, hidden))))
    rows = mx.random.normal((1, BLOCK, hidden))
    block = mx.array([[5] + [int(drafter.config.mask_token_id)] * (BLOCK - 1)])
    most = BLOCK - 1
    mark = drafter.accept_mark(BLOCK)
    assert mark is not None and drafter.counted_ok(BLOCK, most, BLOCK)
    for dead in range(BLOCK):
        drafter.append_context(drafter._captures(rows))
        got = drafter._draft_hidden(block, (mx.array(dead), most))
        mx.eval(got)
        kept = drafter.accept_trim(mark, dead)
        want = drafter._draft_hidden(block)
        assert np.allclose(np.array(got.astype(mx.float32)),
                           np.array(want.astype(mx.float32)),
                           rtol=2e-3, atol=2e-4)
        drafter.accept_undo(kept)


# --- verify ahead of the row cut ------------------------------------------------

def _run_ahead(monkeypatch, level, counted=False, **kw):
    monkeypatch.setattr(sp, "_VERIFY_AHEAD", level)
    return _run_counted(monkeypatch, counted, **kw)


def _cut_exact():
    """On the CPU stream a verify ahead of a cut leaves the target cache
    equal to rounding, not to the bit. On mlx 0.32.5 the drift is 3.9e-6
    of its largest value from PROMPT, inside the bound _close keeps, and
    5.8e-6 from HIT_PROMPT, past it. The GPU keeps the bits."""
    return mx.default_device().type == mx.DeviceType.gpu


@pytest.mark.parametrize("sampled", MODES)
@pytest.mark.parametrize("counted", [False, True])
def test_a_verify_ahead_of_a_cut_that_keeps_every_row_is_the_plain_round(
        monkeypatch, sampled, counted):
    # A floor every path clears: the cut keeps the block, so the rounds are
    # the plain order's and the draws line up.
    plain = _cached_baseline(
        ("ahead0", sampled, 64, 1e-30, None),
        lambda mp: _run_ahead(mp, 0, n=64, floor=1e-30, **_kw(mp, sampled)),
    )
    for level in (1, 2):
        on = _run_ahead(monkeypatch, level, counted, n=64, floor=1e-30,
                        **_kw(monkeypatch, sampled))
        (_close if counted else _same)(plain, on)
        assert on["stats"]["ahead"] > 0 and on["stats"]["ahead_cut"] == 0


@pytest.mark.parametrize("counted", [False, True])
@pytest.mark.parametrize("stop_after", [
    None, 1, 4, 17, 30,
    pytest.param(9, marks=pytest.mark.nightly),
])
def test_greedy_rounds_ahead_of_the_cut_emit_the_plain_chain(
        monkeypatch, counted, stop_after):
    plain = _cached_baseline(
        ("ahead0", False, 64, 0.5, stop_after),
        lambda mp: _run_ahead(mp, 0, n=64, floor=0.5, stop_after=stop_after),
    )
    for level in (1, 2):
        on = _run_ahead(monkeypatch, level, counted, n=64, floor=0.5,
                        stop_after=stop_after)
        _close(plain, on, exact=_cut_exact())
        if stop_after is None:
            assert on["stats"]["ahead"] > 0


@pytest.mark.parametrize("sampled", [True, "sharp"])
def test_sampled_rounds_ahead_of_the_cut_run_whole_blocks(monkeypatch, sampled):
    on = _run_ahead(monkeypatch, 2, True, n=64, floor=0.5,
                    **_kw(monkeypatch, sampled))
    assert len(on["toks"]) >= 64 and on["stats"]["ahead"] > 0
    assert not on["pending"]


# --- the next verify built during this one --------------------------------------

def _run_prebuilt(monkeypatch, on, level, counted, **kw):
    monkeypatch.setattr(sp, "_VERIFY_PREBUILT", on)
    monkeypatch.setattr(sp, "_VERIFY_AHEAD", level)
    if counted:
        return _run_counted(monkeypatch, True, **kw)
    return _run(monkeypatch, True, **kw)


@pytest.mark.parametrize("sampled", MODES)
@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize("counted", [False, True])
@pytest.mark.parametrize("stop_after", [
    None, 3, 17, 41,
    pytest.param(9, marks=pytest.mark.nightly),
    pytest.param(30, marks=pytest.mark.nightly),
])
def test_a_verify_built_ahead_leaves_the_rounds_and_state_as_they_were(
        monkeypatch, sampled, level, counted, stop_after):
    """Same rounds with and without the build ahead: tokens, target cache,
    ring and RNG key, over hits, misses and a stop inside a round, with the
    full accept built or the three counts seen most. A random target never
    takes a whole block, so the builds that are taken up are those of the
    other counts."""
    monkeypatch.setattr(sp, "_prebuilt_seen", {})
    off = _run_prebuilt(monkeypatch, 0, level, counted, n=64, floor=0.5,
                        stop_after=stop_after, **_kw(monkeypatch, sampled))
    assert off["stats"]["prebuilt"] == 0
    for variants in (1, 3):
        monkeypatch.setattr(sp, "_prebuilt_seen", {})
        on = _run_prebuilt(monkeypatch, variants, level, counted, n=64, floor=0.5,
                           stop_after=stop_after, **_kw(monkeypatch, sampled))
        _same(off, on)
        if stop_after is None and level == 2 and counted and variants > 1:
            assert on["stats"]["prebuilt"] > 0
            assert on["stats"]["prebuilt_miss"] > 0


def _prebuilt3_baseline(sampled):
    return _cached_baseline(
        ("prebuilt3", sampled),
        lambda mp: _run_prebuilt(mp, 3, 2, True, n=64, floor=0.5,
                                 **_kw(mp, sampled)),
    )


@pytest.mark.parametrize("sampled", MODES)
def test_builds_ahead_that_hold_their_rows_leave_the_rounds_as_they_were(
        monkeypatch, sampled):
    """GMLX_SPEC_PREBUILT_LATE_ROWS: the model is told to hold the table
    rows around the builds for counts other than the full accept (1) or
    around every build (2), and never left holding; the rounds and the
    state are those of the lever off."""
    off = _prebuilt3_baseline(sampled)
    held: dict[int, list[bool]] = {1: [], 2: []}
    for late in (1, 2):
        calls = held[late]
        monkeypatch.setattr(type(_target()), "hold_verify_rows",
                            lambda self, on, calls=calls: calls.append(on),
                            raising=False)
        monkeypatch.setattr(sp, "_PREBUILT_LATE_ROWS", late)
        monkeypatch.setattr(sp, "_prebuilt_seen", {})
        on = _run_prebuilt(monkeypatch, 3, 2, True, n=64, floor=0.5,
                           **_kw(monkeypatch, sampled))
        _same(off, on)
        assert calls and calls[0::2] == [True] * (len(calls) // 2)
        assert calls[1::2] == [False] * (len(calls) // 2) and len(calls) % 2 == 0
    assert len(held[2]) > len(held[1])


@pytest.mark.parametrize("sampled", MODES)
def test_the_model_keeps_the_rows_of_the_builds_ahead_until_the_next_ones(
        monkeypatch, sampled):
    """keep_built_verify_rows: turned on before the builds ahead of a
    round, of up to three counts, and off once they are built, never left
    on; the round's own verifies are built while it is off. Never turned
    on with no build ahead. The rounds and the state are those of a model
    that does not offer it."""
    cls = type(_target())
    off = _prebuilt3_baseline(sampled)
    events: list = []
    inner = cls.speculative_verify_hidden

    def spy(self, *a, **k):
        events.append("build")
        return inner(self, *a, **k)

    monkeypatch.setattr(cls, "keep_built_verify_rows",
                        lambda self, on: events.append(bool(on)),
                        raising=False)
    monkeypatch.setattr(cls, "speculative_verify_hidden", spy)
    for prebuilt in (0, 3):
        events.clear()
        monkeypatch.setattr(sp, "_prebuilt_seen", {})
        on = _run_prebuilt(monkeypatch, prebuilt, 2, True, n=64, floor=0.5,
                           **_kw(monkeypatch, sampled))
        _same(off, on)
        if not prebuilt:
            assert "build" in events and True not in events
            continue
        assert on["stats"]["prebuilt"] > 0
        keeping, ahead, own = False, 0, 0
        for e in events:
            if e == "build":
                if keeping:
                    ahead += 1
                else:
                    own += 1
            elif e:
                assert not keeping and ahead == 0
                keeping = True
            else:
                assert keeping and 1 <= ahead <= 3
                keeping, ahead = False, 0
        assert not keeping and own > 0
        assert events.count(True) > 1


@pytest.mark.parametrize("sampled", MODES)
def test_only_the_rounds_own_verify_is_built_as_submitted_at_once(
        monkeypatch, sampled):
    """verify_submit.now: a build ahead for a count the round may not
    return can be dropped unevaluated and is not marked; the build of a
    round's own verify with no snapshot held is."""
    from gmlx.spec import verify_submit

    cls = type(_target())
    inner = cls.speculative_verify_hidden
    seen: list = []

    def spy(self, *a, **k):
        seen.append(verify_submit.is_now())
        return inner(self, *a, **k)

    monkeypatch.setattr(cls, "speculative_verify_hidden", spy)
    monkeypatch.setattr(sp, "_prebuilt_seen", {})
    on = _run_ahead(monkeypatch, 1, True, n=64, floor=0.5,
                    **_kw(monkeypatch, sampled))
    assert seen and not verify_submit.is_now()
    own = list(seen)
    if on["stats"]["ahead"] > 0:
        assert any(own)
    seen.clear()
    monkeypatch.setattr(sp, "_prebuilt_seen", {})
    _run_prebuilt(monkeypatch, 3, 2, True, n=64, floor=0.5,
                  **_kw(monkeypatch, sampled))
    # The builds ahead are there and are not marked.
    assert seen.count(False) > 0


# --- the verify ahead of the cut at the width the cut is expected to keep ---------

@pytest.mark.parametrize("counted", [False, True])
@pytest.mark.parametrize("prebuilt", [0, 3])
@pytest.mark.parametrize("stop_after", [
    None, 4, 30,
    pytest.param(17, marks=pytest.mark.nightly),
])
def test_greedy_rounds_at_a_predicted_width_emit_the_plain_chain(
        monkeypatch, counted, prebuilt, stop_after):
    import test_early_draft

    plain = _cached_baseline(
        ("ahead0", False, 64, 0.5, stop_after),
        lambda mp: _run_ahead(mp, 0, n=64, floor=0.5, stop_after=stop_after),
    )
    # Match the short sliding window (window=8) that _run_ahead uses, for
    # counted=False as well as counted=True.
    monkeypatch.setattr(test_early_draft, "_drafter",
                        lambda lm: _drafter(lm, window=8))
    for rows in (1, 2):
        monkeypatch.setattr(sp, "_AHEAD_PREDICT", rows)
        monkeypatch.setattr(sp, "_prebuilt_seen", {})
        on = _run_prebuilt(monkeypatch, prebuilt, 2, counted, n=64, floor=0.5,
                           stop_after=stop_after)
        _close(plain, on, exact=_cut_exact())
        if stop_after is None:
            assert on["stats"]["ahead"] > 0


@pytest.mark.parametrize("sampled", MODES)
@pytest.mark.parametrize("counted", [False, True])
@pytest.mark.parametrize("stop_after", [None, 9, 30])
def test_a_build_ahead_at_a_predicted_width_leaves_the_rounds_as_they_were(
        monkeypatch, sampled, counted, stop_after):
    """The verify built ahead takes the width the round would have run."""
    monkeypatch.setattr(sp, "_AHEAD_PREDICT", 1)
    monkeypatch.setattr(sp, "_prebuilt_seen", {})
    off = _run_prebuilt(monkeypatch, 0, 2, counted, n=64, floor=0.5,
                        stop_after=stop_after, **_kw(monkeypatch, sampled))
    on = _run_prebuilt(monkeypatch, 3, 2, counted, n=64, floor=0.5,
                       stop_after=stop_after, **_kw(monkeypatch, sampled))
    _same(off, on)


# --- context copy beside rounds that run ahead -----------------------------

def _early_stats(monkeypatch, early, **kw):
    monkeypatch.setattr(sp, "_ASSUME_ACCEPT", False)
    for k in sp._assume_stats:
        sp._assume_stats[k] = 0
    out = _early_run(monkeypatch, early, **kw)
    out["stats"] = dict(sp._assume_stats)
    return out


def _copy_pair(monkeypatch, lever, sampled, **kw):
    """The plain order's walk and ``lever``'s, each with every other round
    copying the greedy chain ahead. The counted lever commits a round's
    rows as one batch of the block's width and drops the dead ones, where
    the plain order commits only the kept rows, so its ring rows round
    apart and the drafter's proposal rows with them. A serve sampler's
    accept test reads those rows, and a draw within that rounding of its
    bound flips. Under that sampler both runs take their drafter's
    Linears one row at a time, and the ring is held to the bit."""
    kw["copy_every"] = 2
    alone = sampled is True
    pair = {
        "early": (lambda **k: _early_stats(monkeypatch, False, **k),
                  lambda **k: _early_stats(monkeypatch, True, **k)),
        "assume": (lambda **k: _run(monkeypatch, False, **k),
                   lambda **k: _run(monkeypatch, True, **k)),
        "counted": (lambda **k: _run_counted(monkeypatch, False,
                                             rows_alone=alone, **k),
                    lambda **k: _run_counted(monkeypatch, True,
                                             rows_alone=alone, **k)),
        "ahead": (lambda **k: _run_ahead(monkeypatch, 0, **k),
                  lambda **k: _run_ahead(monkeypatch, 2, True, **k)),
    }[lever]
    return [run(**kw, **_kw(monkeypatch, sampled)) for run in pair]


@pytest.mark.parametrize("sampled", MODES)
@pytest.mark.parametrize("lever", ["early", "assume", "counted", "ahead"])
@pytest.mark.parametrize("stop_after", [None, 9, 30])
def test_a_copy_takes_the_place_of_a_block_drafted_ahead(
        monkeypatch, sampled, lever, stop_after):
    """A copy found once the next block is drafted verifies in its place.
    Tokens, copy rounds and state are the plain order's, the RNG key
    included, and the rounds between copies still run ahead. A sampled
    round ahead of its cut draws other keys, so that lever runs greedy."""
    if lever == "ahead" and sampled:
        pytest.skip("rounds ahead of a sampled cut draw other keys")
    kw = dict(n=64, floor=0.5)
    if stop_after is not None:
        kw["stop_after"] = stop_after
    plain, on = _copy_pair(monkeypatch, lever, sampled, **kw)
    if lever in ("early", "assume"):
        _same(plain, on)
    else:
        _close(plain, on, exact=lever == "counted" or _cut_exact())
    if lever == "counted" and sampled is True:
        for x, y in zip(plain["ring"], on["ring"]):
            assert np.array_equal(x, y)
    assert on["copies"] == plain["copies"]
    if stop_after is not None:
        return
    assert plain["copies"]
    # The early lever keeps no stats: its drafts ahead show in the count.
    ran = {"early": True,
           "assume": on["stats"]["hit"] + on["stats"]["miss"] > 0,
           "counted": on["stats"]["counted"] > 0,
           "ahead": on["stats"]["ahead"] > 0}[lever]
    if sampled is not True:
        assert ran
    # Assumed accept drafts ahead only after a whole accept, which a random
    # target seldom gives; the others draft ahead after every round.
    if sampled is not True and lever != "assume":
        # Blocks drafted ahead that a copy replaced, past the redrafts.
        assert len(on["drafts"]) > (len(plain["drafts"]) + on["stats"]["miss"]
                                    + on["stats"]["skip"])


def _key_chain(n=8192):
    """Each key's place on the chain ``mx.random.seed(SEED)`` starts."""
    mx.random.seed(SEED)
    s, keys = mx.array(np.array(mx.random.state[0])), []
    for _ in range(n):
        keys.append(s)
        s = mx.random.split(s)[0]
    mx.eval(keys)
    return {np.array(k).tobytes(): i for i, k in enumerate(keys)}


@pytest.mark.parametrize("sampled", [True, "sharp"])
@pytest.mark.parametrize("lever", ["early", "counted"])
def test_a_copy_hands_out_no_key_the_caller_drew_between_rounds(
        monkeypatch, sampled, lever):
    """A caller that draws while a round's tokens go out, as another request
    on the thread can, keeps its keys: a copy in place of a block drafted
    ahead gives the block's draws back only when nothing drew since. The
    caller draws after every fifth token, so some rounds go out with no
    draw and give theirs back."""
    chain = _key_chain()
    seen, restored, n = [], [], [0]
    restore = sp._restore_rng_state

    def spy(state):
        restored.append((len(seen), chain.get(np.array(state[0]).tobytes())))
        restore(state)

    def consumer():
        n[0] += 1
        if n[0] % 5 == 0:
            seen.append(chain.get(np.array(mx.random.state[0]).tobytes()))
            mx.eval(mx.random.uniform())

    monkeypatch.setattr(sp, "_restore_rng_state", spy)
    kw = dict(n=64, floor=0.5, copy_every=2, consumer=consumer,
              **_kw(monkeypatch, sampled))
    out = (_early_stats(monkeypatch, True, **kw) if lever == "early"
           else _run_counted(monkeypatch, True, **kw))
    assert out["copies"] and seen and None not in seen
    assert restored
    for drawn, place in restored:
        assert place is not None
        assert all(place > k for k in seen[:drawn])
