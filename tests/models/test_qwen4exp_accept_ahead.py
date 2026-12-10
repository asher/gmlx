"""Accept ahead: a B=1 round's accept forward runs behind the verify over
every row, on the tokens the round emits (Qwen4ExpMTPDrafter.accept_ahead).
The accept that follows keeps the rows the walk accepted and leaves the
head as the plain accept leaves it; an accept for other rows, a stop and
the next draft take it back; the round loop emits the same tokens."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

import gmlx.models.qwen4_exp.model as q4
import gmlx.spec.speculative as sp
from gmlx.models.qwen4_exp.mtp import (
    Qwen4ExpMTPConfig,
    Qwen4ExpMTPDrafter,
    Qwen4ExpSpecLM,
)
from gmlx.spec.mtp_drafter import QwenMTPDrafter

from test_qwen4exp_mtp import (
    _args,
    _assert_states_close,
    _cache_state,
    _randomize,
    _Wrap,
)

PROMPT = 7
BLOCK = 4
BONUS = 7


def _first_pick(logits):
    """A sampler that is not the greedy kwarg: the accept picks its seed
    from the logits the accept ahead left."""
    return mx.argmax(logits, axis=-1)


class _Round:
    """A target and its drafter after a prefill, one drafted block of three
    and that block's verify: where a round's accept starts."""

    def __init__(self, monkeypatch, ladder="0:3"):
        monkeypatch.setenv("GMLX_Q4_MTP_LADDER", ladder)
        monkeypatch.setenv("GMLX_Q4_MTP_STREAK_CAP", "0")
        args = _args()
        self.args = args
        lm = Qwen4ExpSpecLM(args)
        _randomize(lm, seed=2)
        d = Qwen4ExpMTPDrafter(Qwen4ExpMTPConfig(text=args, block_size=BLOCK))
        _randomize(d, seed=3)
        d.reset(_Wrap(lm))
        mx.random.seed(17)
        prompt = mx.random.randint(0, args.vocab_size, (1, PROMPT))
        cache = lm.make_cache()
        out = lm(prompt, cache=cache, return_hidden=True)
        first = int(mx.argmax(out.logits[:, -1, :], axis=-1).item())
        d.prefill_from_target_hidden(
            prompt, out.hidden_states[-1], first, None, greedy=True)
        self.draft = d.draft_block(
            first, out.hidden_states[-1][:, -1:], None, BLOCK, None,
            greedy=True)
        mx.eval(self.draft)
        self.drafts = self.draft.tolist()[0]
        block = mx.concatenate(
            [mx.array([[first]], dtype=self.draft.dtype), self.draft], axis=1)
        self.hidden, _, _ = lm.speculative_verify_hidden(block, cache)
        mx.eval(self.hidden)
        self.lm, self.d = lm, d
        self.rows = len(self.drafts) + 1

    def emit(self, k, bonus=BONUS):
        """What a walk that accepts ``k`` drafts emits at each row: the
        accepted drafts, the bonus, then tokens no draft matches."""
        v = self.args.vocab_size
        toks = self.drafts[:k] + [bonus] + [
            (t + 1) % v for t in self.drafts[k:]]
        return mx.array(toks[:self.rows], dtype=mx.int32)

    def new(self, k, bonus=BONUS):
        return self.drafts[:k] + [bonus]

    def ahead(self, k, greedy=True, bonus=BONUS):
        emit = self.emit(k, bonus)
        self.d.accept_ahead(emit, self.hidden, self.draft,
                            None if greedy else _first_pick,
                            greedy=greedy)
        mx.eval(emit)       # the walk's read
        return emit

    def accept(self, k, greedy=True, new=None, hidden=None):
        self.d.accept_verified_tokens(
            self.hidden if hidden is None else hidden, self.draft, k,
            self.new(k) if new is None else new,
            None if greedy else _first_pick, greedy=greedy)

    def next_block(self, greedy=True):
        nxt = self.d.draft_block(
            BONUS, self.hidden[:, -1:], None, BLOCK,
            None if greedy else _first_pick, greedy=greedy)
        mx.eval(nxt)
        return nxt.tolist()


@pytest.fixture
def calls(monkeypatch):
    """How many accepts ran the plain forward, and how many kept an accept
    ahead."""
    seen = {"plain": 0, "kept": 0}
    plain = QwenMTPDrafter.accept_verified_tokens
    kept = Qwen4ExpMTPDrafter._accept_from_ahead

    def spy_plain(self, *a, **kw):
        seen["plain"] += 1
        return plain(self, *a, **kw)

    def spy_kept(self, *a, **kw):
        ok = kept(self, *a, **kw)
        seen["kept"] += ok
        return ok

    monkeypatch.setattr(QwenMTPDrafter, "accept_verified_tokens", spy_plain)
    monkeypatch.setattr(Qwen4ExpMTPDrafter, "_accept_from_ahead", spy_kept)
    return seen


def _seed(d):
    """The seed an accept left: token, confidence, hidden."""
    tok = d._seed_token.tolist()
    conf = d._seed_conf
    if conf is not None:
        conf = float(conf.reshape(-1)[0].item())
    return tok, conf, np.array(d._seed_hidden.astype(mx.float32))


# The head's rows at two forward widths differ in their last bits.
TOL = 2e-3


def _same_head(got: _Round, ref: _Round, greedy=True):
    """The head of ``got`` is where the plain accept left ``ref``'s: the
    seed, the cache rows, and the block it drafts next."""
    assert got.d._cache[0].offset == ref.d._cache[0].offset
    assert got.d._round_appended == ref.d._round_appended == 0
    gt, gc, gh = _seed(got.d)
    rt, rc, rh = _seed(ref.d)
    assert gt == rt
    assert (gc is None) == (rc is None)
    if gc is not None:
        assert abs(gc - rc) < TOL
    assert gh.shape == rh.shape and np.abs(gh - rh).max() < TOL
    assert got.next_block(greedy) == ref.next_block(greedy)
    assert got.d._cache[0].offset == ref.d._cache[0].offset
    _assert_states_close(_cache_state(got.d._cache),
                         _cache_state(ref.d._cache), TOL)


@pytest.mark.parametrize("greedy", [True, False])
@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_the_accept_keeps_the_rows_the_walk_accepted(monkeypatch, calls, k,
                                                     greedy):
    ref = _Round(monkeypatch)
    ref.accept(k, greedy)
    assert calls == {"plain": 1, "kept": 0}
    got = _Round(monkeypatch)
    base = got.d._cache[0].offset
    assert got.d._round_appended == 2 and base == PROMPT + 2
    got.ahead(k, greedy)
    # the rollouts leave the head, every row of the verify joins it
    assert got.d._cache[0].offset == PROMPT + got.rows
    assert got.d._round_appended == 0
    picks, confs = got.d._ahead[6], got.d._ahead[7]
    got.accept(k, greedy)
    if greedy:
        # the seed is row k's pick and confidence, and the rows differ
        confs = confs.tolist()
        assert len(set(confs)) == got.rows
        assert got.d._seed_conf.tolist() == [confs[k]]
        assert got.d._seed_token.tolist() == [[picks.tolist()[0][k]]]
    else:
        assert picks is None and confs is None
    assert calls == {"plain": 1, "kept": 1}
    assert got.d._ahead is None
    assert got.d._cache[0].offset == PROMPT + k + 1
    # a greedy seed was read from arrays the ahead forward evaluated: the
    # engine has nothing to submit and the draft nothing to wait for
    assert got.d._seed_ready is greedy
    assert (got.d.draft_eval_state() == []) is greedy
    # the seed is arrays of the plain accept's types either way
    assert got.d._seed_token.dtype == ref.d._seed_token.dtype
    assert got.d._seed_token.shape == ref.d._seed_token.shape
    assert got.d._seed_conf.dtype == ref.d._seed_conf.dtype
    assert got.d._seed_conf.shape == ref.d._seed_conf.shape
    _same_head(got, ref, greedy)
    assert got.d._seed_ready is False


@pytest.mark.parametrize("ahead", [True, False])
def test_a_draft_waits_for_a_seed_only_when_it_is_not_read(monkeypatch,
                                                           ahead):
    """A seed read from the accept ahead's arrays is evaluated: the draft
    built on it does not stop for the GPU. The plain accept's seed is
    waited for, as it was."""
    got = _Round(monkeypatch)
    if ahead:
        got.ahead(1)
    got.accept(1)
    waits = []
    real = mx.eval
    monkeypatch.setattr(mx, "eval", lambda *a: waits.append(len(a))
                        or real(*a))
    nxt = got.d.draft_block(BONUS, got.hidden[:, -1:], None, BLOCK, None,
                            greedy=True)
    assert waits == ([] if ahead else [2])
    monkeypatch.setattr(mx, "eval", real)
    assert nxt.shape == (1, 3)


def test_a_fixed_block_takes_its_seed_from_the_accept_ahead(monkeypatch,
                                                            calls):
    """No ladder: the seed carries no confidence and the base draft runs."""
    ref = _Round(monkeypatch, ladder="0")
    ref.accept(2)
    got = _Round(monkeypatch, ladder="0")
    got.ahead(2)
    got.accept(2)
    assert calls == {"plain": 1, "kept": 1}
    assert got.d._seed_conf is None and ref.d._seed_conf is None
    _same_head(got, ref)


@pytest.mark.parametrize("case", ["other_verify", "other_bonus",
                                  "other_prefix", "no_bonus"])
def test_an_accept_for_other_rows_runs_the_plain_forward(monkeypatch, calls,
                                                         case):
    k = 2
    ref, got = _Round(monkeypatch), _Round(monkeypatch)
    new = hidden = None
    if case == "other_verify":
        # the hidden of another verify, though its values are the same
        hidden = lambda r: r.hidden + 0
        got.ahead(k)
    elif case == "other_bonus":
        # the walk emitted another token at the accepted row
        got.ahead(k, bonus=BONUS + 1)
    elif case == "other_prefix":
        # a row the walk kept held another token than the ahead ran, the
        # accepted row the same one
        emit = got.emit(k).tolist()
        emit[0] = (emit[0] + 1) % got.args.vocab_size
        emit = mx.array(emit, dtype=mx.int32)
        got.d.accept_ahead(emit, got.hidden, got.draft, None, greedy=True)
        mx.eval(emit)
    else:
        # the round closed on an accepted draft: no bonus joins the head
        new = []
        got.ahead(k)
    got.d._seed_ready = True        # of a seed no draft consumed
    for r in (ref, got):
        r.accept(k, new=new, hidden=None if hidden is None else hidden(r))
    assert calls == {"plain": 2, "kept": 0}
    assert got.d._ahead is None
    assert got.d._cache[0].offset == PROMPT + (k if case == "no_bonus"
                                               else k + 1)
    assert got.d._seed_ready is False
    _same_head(got, ref)


@pytest.mark.parametrize("case", ["packed_hidden", "two_rows", "short_emit",
                                  "short_hidden", "batch_cache", "pending"])
def test_inputs_the_accept_ahead_does_not_take(monkeypatch, calls, case):
    ref, got = _Round(monkeypatch), _Round(monkeypatch)
    d, emit, hidden = got.d, got.emit(1), got.hidden
    if case == "packed_hidden":
        # a DFlash capture's hidden is [out | captures], three axes
        hidden = hidden.reshape(1, got.rows, -1)
    elif case == "two_rows":
        hidden = mx.concatenate([hidden, hidden], axis=0)
    elif case == "short_emit":
        emit = emit[:-1]
    elif case == "short_hidden":
        hidden = hidden[:, :-1]
    elif case == "batch_cache":
        d._batch_cache()
    else:
        # one already runs for this round: the second is not a second
        # forward
        got.ahead(1)
    held, offset = d._ahead, d._cache[0].offset
    d.accept_ahead(emit, hidden, got.draft, None, greedy=True)
    assert d._ahead is held and d._cache[0].offset == offset
    if case == "pending":
        assert held is not None and offset == PROMPT + got.rows
    else:
        # nothing ran: the rollouts are still the accept's to trim
        assert held is None and d._round_appended == 2
    if case == "batch_cache":
        return
    ref.accept(1)
    got.accept(1)
    assert calls["kept"] == (case == "pending")
    _same_head(got, ref)


def test_a_dropped_accept_ahead_leaves_the_head_as_it_was(monkeypatch, calls):
    ref, got = _Round(monkeypatch), _Round(monkeypatch)
    got.ahead(1)
    assert got.d._cache[0].offset == PROMPT + got.rows
    got.d.accept_ahead_drop()
    assert got.d._ahead is None and got.d._cache[0].offset == PROMPT
    got.d.accept_ahead_drop()       # nothing pending: nothing to trim
    assert got.d._cache[0].offset == PROMPT
    ref.accept(3)
    got.accept(3)
    assert calls == {"plain": 2, "kept": 0}
    _same_head(got, ref)


def test_a_draft_takes_back_an_accept_ahead_no_accept_followed(monkeypatch):
    got = _Round(monkeypatch)
    got.ahead(1)
    got.d._seed_ready = True        # a seed flag no draft consumed
    got.next_block()
    assert got.d._ahead is None and got.d._seed_ready is False
    # the block's rollouts over the prompt rows alone
    assert got.d._cache[0].offset == PROMPT + got.d._round_appended


def test_a_reset_forgets_an_accept_ahead(monkeypatch):
    got = _Round(monkeypatch)
    got.ahead(1)
    got.d._seed_ready = True
    got.d.reset(_Wrap(got.lm))
    assert got.d._ahead is None and got.d._seed_ready is False
    assert got.d._cache[0].offset == 0


def test_the_engine_state_of_one_row_does_not_fold_the_tail(monkeypatch):
    """The arrays the engine submits after an accept are the cache's own,
    tail and base apart: the state would fold them, and the fold waits for
    the GPU. A batch of rows keeps its state."""
    got = _Round(monkeypatch)
    got.accept(2)
    c = got.d._cache[0]
    assert c._tl > 0
    folds = []
    monkeypatch.setattr(q4.QSAKVCache, "_fold",
                        lambda self: folds.append(self._tl))
    state = got.d.draft_eval_state()
    assert folds == []
    ids = {id(a) for a in state}
    assert {id(a) for a in c.lazy_arrays()} <= ids
    assert id(c._kt) in ids and id(c._kb) in ids and id(c._it) in ids
    assert id(got.d._seed_token) in ids and id(got.d._seed_conf) in ids
    # a batch of rows: the base's state, whatever its cache makes of it
    base = []
    real = QwenMTPDrafter.draft_eval_state
    monkeypatch.setattr(QwenMTPDrafter, "draft_eval_state",
                        lambda self: base.append(1) or real(self))
    got.d.draft_eval_state()
    assert base == []
    got.d._batch_cache()
    got.d.draft_eval_state()
    assert base == [1]


def test_the_draft_count_reads_one_row_or_the_mean_of_a_batch(monkeypatch):
    got = _Round(monkeypatch, ladder="0.9:5,0.5:3,0:1")
    d = got.d
    assert d._draft_count(mx.array([0.95]), 6) == 5
    assert d._draft_count(mx.array([0.7]), 6) == 3
    assert d._draft_count(mx.array([0.2]), 6) == 1
    assert d._draft_count(mx.array([0.95, 0.5]), 6) == 3
    assert d._draft_count(mx.array([0.95, 0.95]), 6) == 5


@pytest.mark.parametrize("ahead", [True, False])
def test_a_row_joins_a_round_whose_seed_was_read_ahead(monkeypatch, ahead):
    """A second row joins the speculating one before its next draft: the
    seed read from an accept ahead joins the new row's as the plain
    accept's does, and the batch's seed is submitted and waited for."""
    got = _Round(monkeypatch, ladder="0:2")
    if ahead:
        got.ahead(1)
    got.accept(1)
    d, args = got.d, got.args
    assert d._seed_ready is ahead
    mx.random.seed(23)
    prompt = mx.random.randint(0, args.vocab_size, (1, 8))
    out = got.lm(prompt, cache=got.lm.make_cache(), return_hidden=True)
    first = mx.argmax(out.logits[:, -1, :], axis=-1).astype(mx.int32)
    d.inject_rows(prompt, out.hidden_states[-1], first, None, greedy=True)
    assert d._seed_ready is False
    assert d._seed_token.shape == (2, 1) and d._seed_conf.shape == (2,)
    assert d._seed_token.dtype == mx.uint32
    assert d._seed_conf.dtype == mx.float32
    assert len(d.draft_eval_state()) > 2
    waits = []
    real = mx.eval
    monkeypatch.setattr(mx, "eval", lambda *a: waits.append(len(a))
                        or real(*a))
    block = d.draft_block(first, out.hidden_states[-1][:, -1:], None, BLOCK,
                          None, greedy=True)
    monkeypatch.setattr(mx, "eval", real)
    assert waits == [2] and block.shape == (2, 2)
    mx.eval(block)
    d.filter_batch([1])
    assert d._seed_token is None and len(d._cache[0].rows) == 1



def test_a_parked_row_joins_a_round_whose_seed_was_read_ahead(monkeypatch):
    """A parked row joins the speculating one through its row context: the
    joined seed is no longer the one read ahead, so the next draft waits
    for it."""
    got = _Round(monkeypatch, ladder="0:2")
    got.ahead(1)
    got.accept(1)
    d, args = got.d, got.args
    assert d._seed_ready is True
    mx.random.seed(29)
    prompt = mx.random.randint(0, args.vocab_size, (1, 8))
    out = got.lm(prompt, cache=got.lm.make_cache(), return_hidden=True)
    first = mx.argmax(out.logits[:, -1, :], axis=-1).astype(mx.int32)
    ctx = d.row_context_open(prompt, out.hidden_states[-1], first)
    d.row_context_extend(ctx, None, greedy=True)
    assert d._seed_ready is False
    assert d._seed_token.shape[0] == 2
    waits = []
    real = mx.eval
    monkeypatch.setattr(mx, "eval", lambda *a: waits.append(len(a))
                        or real(*a))
    block = d.draft_block(first, out.hidden_states[-1][:, -1:], None, BLOCK,
                          None, greedy=True)
    monkeypatch.setattr(mx, "eval", real)
    assert waits == [2] and block.shape[0] == 2

# --- the round loop ----------------------------------------------------------

@pytest.fixture
def plain_rounds(monkeypatch):
    monkeypatch.setattr(sp, "_ROUND_GATE", 0.0)
    monkeypatch.setattr(sp, "_ROUND_GATE_AUTO", False)
    monkeypatch.setattr(sp, "_ROUND_PROFILE", False)
    monkeypatch.setattr(sp, "_ONE_STREAM", True)
    for name in ("_PQ_LOG", "_TOP2_LOG"):
        monkeypatch.setattr(sp, name, False)
    monkeypatch.setenv("GMLX_Q4_MTP_LADDER", "0:3")
    monkeypatch.setenv("GMLX_Q4_MTP_STREAK_CAP", "0")


def _stream() -> str:
    return str(mx.default_stream(mx.default_device()))


def _sampler():
    from gmlx._vendor.mlx_lm.sample_utils import make_sampler

    s = make_sampler(temp=1.0, top_p=0.95, top_k=20)
    sp.annotate_sampling_params(s, temp=1.0, top_p=0.95, top_k=20, min_p=0.0)
    return s


def _decode(monkeypatch, ahead, *, sampler=None, n_gen=40, stop_after=None,
            stoch=True, preempt=False):
    """One speculative decode of the tiny model through the round loop:
    the tokens, the target's cache arrays, the head's rows and how many
    accepts kept an accept ahead."""
    monkeypatch.setattr(sp, "_ACCEPT_AHEAD", ahead)
    monkeypatch.setattr(sp, "_STOCH_ACCEPT", stoch)
    args = _args()
    lm = Qwen4ExpSpecLM(args)
    _randomize(lm, seed=2)
    drafter = Qwen4ExpMTPDrafter(Qwen4ExpMTPConfig(text=args,
                                                   block_size=BLOCK))
    _randomize(drafter, seed=3)
    drafter.reset(_Wrap(lm))
    seen = {"ahead": 0, "kept": 0, "plain": 0, "dropped": 0, "sent": 0,
            "stream": 0}
    submitted = set()
    real_async = mx.async_eval
    with mx.stream(sp.generation_stream):
        round_stream = _stream()
    # On the CPU the generation stream is the default one: the stream
    # check below then holds trivially.
    if mx.default_device() == mx.gpu:
        assert round_stream != _stream()

    def spy_async(*a):
        submitted.update(id(x) for x in a if isinstance(x, mx.array))
        return real_async(*a)

    monkeypatch.setattr(mx, "async_eval", spy_async)

    def spy_ahead(emit, *a, _f=drafter.accept_ahead, **kw):
        seen["ahead"] += 1
        # the walk's tokens are out before the drafter builds on them, and
        # the forward is built on the round's stream
        seen["sent"] += id(emit) in submitted
        seen["stream"] += _stream() == round_stream
        return _f(emit, *a, **kw)

    def spy_drop(_f=drafter.accept_ahead_drop):
        seen["dropped"] += drafter._ahead is not None
        return _f()

    monkeypatch.setattr(drafter, "accept_ahead", spy_ahead)
    monkeypatch.setattr(drafter, "accept_ahead_drop", spy_drop)
    if preempt:
        # the server's preempt of a lone row, with no hand-over slot
        object.__setattr__(lm, "_kq_preempt_capture", [])
    kept = Qwen4ExpMTPDrafter._accept_from_ahead
    plain = QwenMTPDrafter.accept_verified_tokens

    def spy_kept(self, *a, **kw):
        ok = kept(self, *a, **kw)
        seen["kept"] += ok and self is drafter
        return ok

    def spy_plain(self, *a, **kw):
        seen["plain"] += self is drafter
        return plain(self, *a, **kw)

    monkeypatch.setattr(Qwen4ExpMTPDrafter, "_accept_from_ahead", spy_kept)
    monkeypatch.setattr(QwenMTPDrafter, "accept_verified_tokens", spy_plain)
    mx.random.seed(11)
    prompt = mx.random.randint(0, args.vocab_size, (1, PROMPT))
    cache = lm.make_cache()
    gen = sp.stream_speculative(
        lm, drafter, prompt, prompt_cache=cache, max_tokens=n_gen,
        sampler=sampler, draft_block_size=BLOCK)
    toks = []
    for t in gen:
        toks.append(t)
        if stop_after is not None and len(toks) >= stop_after:
            gen.close()
            break
    return {
        "toks": toks,
        "target": [np.array(a.astype(mx.float32)) for c in cache
                   for a in c.state if isinstance(a, mx.array)],
        # less the rollouts the next accept trims
        "head": int(drafter._cache[0].offset) - drafter._round_appended,
        "pending": drafter._ahead,
        "seen": seen,
    }


def _same_decode(on, off):
    assert on["toks"] == off["toks"] and len(on["toks"]) > 0
    assert on["head"] == off["head"]
    assert on["pending"] is None and off["pending"] is None
    assert len(on["target"]) == len(off["target"])
    for a, b in zip(on["target"], off["target"]):
        assert a.shape == b.shape and np.array_equal(a, b)


@pytest.mark.parametrize("walk", ["greedy", "stochastic", "coupled"])
def test_the_round_loop_emits_the_same_tokens(monkeypatch, plain_rounds,
                                              walk):
    kw = {} if walk == "greedy" else {"sampler": _sampler(),
                                      "stoch": walk == "stochastic"}
    off = _decode(monkeypatch, False, **kw)
    on = _decode(monkeypatch, True, **kw)
    _same_decode(on, off)
    assert off["seen"]["ahead"] == 0 and off["seen"]["kept"] == 0
    assert off["seen"]["plain"] > 3
    # every round but the last ran ahead and its accept kept the rows; the
    # last round closes on the budget
    assert on["seen"]["ahead"] > 3
    assert on["seen"]["kept"] >= on["seen"]["ahead"] - 1
    assert on["seen"]["plain"] <= 2
    assert on["seen"]["sent"] == on["seen"]["stream"] == on["seen"]["ahead"]
    assert on["seen"]["dropped"] == 0


@pytest.mark.parametrize("stop_after", [2, 3, 4, 5, 8])
def test_a_stop_inside_a_round_leaves_the_head_as_the_plain_order(
        monkeypatch, plain_rounds, stop_after):
    off = _decode(monkeypatch, False, stop_after=stop_after)
    on = _decode(monkeypatch, True, stop_after=stop_after)
    _same_decode(on, off)
    assert on["seen"]["ahead"] >= 1


@pytest.mark.parametrize("stop_after", [2, 3, 4])
def test_a_preempt_with_no_hand_over_takes_the_accept_ahead_back(
        monkeypatch, plain_rounds, stop_after):
    """A preempted round keeps its tokens for the rebuilt batch and runs no
    accept: the loop takes the accept ahead back as it closes."""
    off = _decode(monkeypatch, False, stop_after=stop_after, preempt=True)
    on = _decode(monkeypatch, True, stop_after=stop_after, preempt=True)
    _same_decode(on, off)
    assert on["seen"]["dropped"] == 1 and off["seen"]["dropped"] == 0
