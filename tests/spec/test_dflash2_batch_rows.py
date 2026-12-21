"""DFlash 2 at B > 1: one ring a row, every row drafted in one forward.

A row of the batch drafts and commits as the same row alone, and the
batched round loop on a tiny qwen4exp target emits each row's own greedy
tokens through ragged accepts, a finished row and a row that joins.
"""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import gmlx.spec.dflash_drafter as dd
import gmlx.spec.speculative as spec
from gmlx.load.config_synth import synthesize_config
from gmlx.models.qwen4_exp.model import ModelArgs, ensure_registered
from gmlx.models.qwen4_exp.mtp import Qwen4ExpSpecLM
from gmlx.spec.dflash_drafter import DFlash2Drafter, DFlashConfig
from gmlx.spec.mtp_load import (_QWEN4_MTP_BATCH_CAP,
                                _dflash2_width_family,
                                _stamp_dflash2_width_cap,
                                _stamp_qwen4exp_mtp_width_cap)
from test_config_synth import _QWEN4EXP_SHAPES, _qwen4exp_meta

CAPTURE = (1, 2)
BLOCK = 4


# tokenizer.ggml.pre of a Qwen4 file and of a Qwen3.8-Flash-Next one, which
# share the arch and model_type.
QWEN4, FLASH_NEXT = "qwen4", "qwen35"


def _config(pre=QWEN4):
    meta = _qwen4exp_meta(True, True)
    meta["tokenizer.ggml.pre"] = pre
    return synthesize_config(meta, _QWEN4EXP_SHAPES)


def _target(pre=QWEN4):
    ensure_registered()
    lm = Qwen4ExpSpecLM(ModelArgs.from_dict(_config(pre)))
    mx.random.seed(0)
    flat = [(k, (mx.random.normal(v.shape) * 0.1).astype(v.dtype))
            for k, v in nn.utils.tree_flatten(lm.parameters())]
    lm.load_weights(flat, strict=False)
    lm.eval()
    mx.eval(lm.parameters())
    lm.set_dflash_capture(CAPTURE)
    return lm


def _drafter(lm, block_size=BLOCK):
    args = lm.model.args
    cfg = DFlashConfig(
        hidden_size=args.hidden_size, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, rms_norm_eps=1e-6, vocab_size=args.vocab_size,
        max_position_embeddings=1024, rope_theta=10000.0,
        block_size=block_size, native_block_size=None, mask_token_id=7,
        target_layer_ids=list(CAPTURE),
        num_target_layers=len(lm.model.layers),
        layer_types=["sliding_attention"] * 2, sliding_window=64,
        is_causal=None, conv_kernel_size=2, conv_group_size=16,
        selector_rank=8, selector_top_k=4)
    mx.random.seed(1)
    d = DFlash2Drafter(cfg)
    flat = [(k, (mx.random.normal(v.shape) * 0.5).astype(v.dtype))
            for k, v in nn.utils.tree_flatten(d.parameters())]
    d.load_weights(flat, strict=False)
    mx.eval(d.parameters())
    d.reset(lm)
    return d


def _packed(lm, n, seed):
    mx.random.seed(seed)
    return mx.random.normal((1, n, lm.model.args.hidden_size * (1 + len(CAPTURE))))


def _ring_keys(ring):
    return [tuple(np.array(a) for a in c.state[:2]) for c in ring]


def test_a_batch_row_drafts_and_commits_as_the_row_alone():
    lm = _target()
    d = _drafter(lm)
    vocab = lm.model.args.vocab_size
    rng = np.random.default_rng(2)
    lens = (12, 5, 9)
    ids = [mx.array([rng.integers(0, vocab, n).tolist()]) for n in lens]
    hid = [_packed(lm, n, 10 + i) for i, n in enumerate(lens)]
    bonus = [3, 11, 20]
    acc = [2, 0, 1]
    verify = mx.concatenate([_packed(lm, BLOCK, 20 + i) for i in range(3)])
    new = [[5, 6, 9], [13], [17, 4]]

    # One row on the live ring, two more join: the batch's rings.
    d.prefill_from_target_hidden(ids[0], hid[0], bonus[0], None)
    for r in (1, 2):
        d.inject_rows(ids[r], hid[r], mx.array([bonus[r]]), None)
    first = d.draft_block(mx.array(bonus), None, None, BLOCK, None,
                          greedy=True)
    assert first.shape == (3, BLOCK - 1)
    d.accept_verified_tokens_batch(verify, first, acc, new, None, greedy=True)
    second = d.draft_block(mx.array([t[-1] for t in new]), None, None, BLOCK,
                           None, greedy=True)
    mx.eval(first, second)
    batch_rings = [_ring_keys(ring) for ring in d._rows]

    for r in range(3):
        d.reset(lm)
        d.row_floor = 0.0
        d.prefill_from_target_hidden(ids[r], hid[r], bonus[r], None)
        a = d.draft_block(bonus[r], None, None, BLOCK, None, greedy=True)
        d.accept_verified_tokens(verify[r:r + 1], a, acc[r], new[r], None,
                                 greedy=True)
        b = d.draft_block(new[r][-1], None, None, BLOCK, None, greedy=True)
        mx.eval(a, b)
        assert np.array(a)[0].tolist() == np.array(first)[r].tolist(), r
        assert np.array(b)[0].tolist() == np.array(second)[r].tolist(), r
        # The batch's fc and K/V matmuls take all rows at once, a float32
        # matmul at another width: equal to its rounding.
        for (kb, vb), (ka, va) in zip(batch_rings[r], _ring_keys(d._cache)):
            assert kb.shape == ka.shape
            for b_, a_ in ((kb, ka), (vb, va)):
                assert np.abs(b_ - a_).max() < 4e-3 * max(1.0, np.abs(a_).max())


def test_rows_filter_keep_their_rings_and_a_batch_holds_the_row_budget(
        monkeypatch):
    lm = _target()
    d = _drafter(lm, block_size=8)
    d.reset(lm, left_padding=[0] * 4)
    d.prefill_from_target_hidden(
        mx.zeros((4, 6), dtype=mx.int32),
        mx.concatenate([_packed(lm, 6, 30 + i) for i in range(4)]),
        mx.array([1, 2, 3, 4]), None)
    rings = list(d._rows)
    assert len(rings) == 4 and len({id(r) for r in rings}) == 4
    assert dd._BATCH_BLOCK == 4
    monkeypatch.setattr(dd, "_BATCH_ROWS", 16)
    out = d.draft_block(mx.array([1, 2, 3, 4]), None, None, 8, None,
                        greedy=True)
    assert out.shape == (4, 3)
    d.filter_batch(mx.array([3, 1]))
    assert d._rows == [rings[3], rings[1]]
    out = d.draft_block(mx.array([1, 2]), None, None, 8, None, greedy=True)
    assert out.shape == (2, 3)
    monkeypatch.setattr(dd, "_BATCH_BLOCK", 8)
    out = d.draft_block(mx.array([1, 2]), None, None, 8, None, greedy=True)
    assert out.shape == (2, 7)
    monkeypatch.setattr(dd, "_BATCH_ROWS", 4)
    out = d.draft_block(mx.array([1, 2]), None, None, 8, None, greedy=True)
    assert out.shape == (2, 1)
    d.reset(lm)
    assert d._rows is None
    d.filter_batch(mx.array([0]))
    assert d._rows is None


def _quiet(*a, **k):
    pass


def test_the_qwen4_dflash2_drafter_stamps_its_batch_width(monkeypatch):
    lm = _target()
    d = _drafter(lm)
    monkeypatch.delenv("MLX_VLM_GGUF_SPEC_WIDTH_CAP", raising=False)
    family = _dflash2_width_family(_config())
    _stamp_dflash2_width_cap(d, family, target=lm, log=_quiet)
    assert (d.mtp_width_cap, d.mtp_width_limit) == (4, 8)
    assert spec._mtp_width_cap(d, lm) == 4 and d.batch_park
    # A model's speculative_width_cap widens it up to the drafter's 8 rows.
    for raw, cap in (("4", 4), ("12", 8), ("0", 8)):
        monkeypatch.setenv("MLX_VLM_GGUF_SPEC_WIDTH_CAP", raw)
        _stamp_dflash2_width_cap(d, family, target=lm, log=_quiet)
        assert d.mtp_width_cap == cap, raw
    monkeypatch.delenv("MLX_VLM_GGUF_SPEC_WIDTH_CAP")
    # Another family's DFlash 2 drafter drafts one row.
    _stamp_dflash2_width_cap(d, "qwen3_5_moe", target=lm, log=_quiet)
    assert (d.mtp_width_cap, d.mtp_width_limit) == (1, 1)
    assert not d.batch_park
    # The native head: the routed-expert cap of 1 gives way to the measured
    # one.
    _stamp_qwen4exp_mtp_width_cap(d, _config(), target=lm, log=_quiet)
    assert d.mtp_width_cap == _QWEN4_MTP_BATCH_CAP == 8 and d.batch_park


@pytest.mark.parametrize("width", ["", "4"])
def test_flash_next_keeps_one_request_with_either_drafter(monkeypatch, width):
    """Qwen3.8-Flash-Next shares Qwen4's model_type, not its measured
    widths: its MTP head and DFlash 2 drafter speculate for one request,
    which no setting raises."""
    lm = _target(FLASH_NEXT)
    d = _drafter(lm)
    monkeypatch.setenv("MLX_VLM_GGUF_SPEC_WIDTH_CAP", width)
    cfg = _config(FLASH_NEXT)
    _stamp_dflash2_width_cap(d, _dflash2_width_family(cfg), target=lm,
                             log=_quiet)
    assert (d.mtp_width_cap, d.mtp_width_limit) == (1, 1)
    assert spec._mtp_width_cap(d, lm) == 1 and not d.batch_park
    _stamp_qwen4exp_mtp_width_cap(d, cfg, target=lm, log=_quiet)
    assert (d.mtp_width_cap, d.mtp_width_limit) == (1, 1)
    assert spec._mtp_width_cap(d, lm) == 1 and not d.batch_park
    # A VLM config nests the text config.
    assert _dflash2_width_family({"model_type": "qwen4_exp",
                                  "text_config": _config()}) == "qwen4"
    assert _dflash2_width_family({"model_type": "qwen4_exp",
                                  "text_config": cfg}) == "qwen4_exp"


def _alone(lm, prompt, n, pick=None):
    def take(logits):
        x = logits[0, -1:]
        return int((pick(x) if pick else mx.argmax(x, axis=-1)).item())

    c = lm.make_cache()
    t = take(lm(mx.array([prompt]), cache=c).logits)
    out = [t]
    while len(out) < n:
        t = take(lm(mx.array([[t]]), cache=c).logits)
        out.append(t)
    return out


@pytest.mark.parametrize("oracle", [False, True])
def test_the_batched_loop_emits_each_rows_greedy_tokens(monkeypatch, oracle):
    """Two rows armed from a capture, a third joins with its prompt capture;
    every row emits its own greedy tokens. ``oracle`` drafts the reference
    tokens for row 0 and one right token for the others, so the rounds
    accept unevenly; the drafter still runs its batched forward."""
    lm = _target()
    d = _drafter(lm)
    d.mtp_width_cap, d.mtp_width_limit = 8, 8
    vocab = lm.model.args.vocab_size
    rng = np.random.default_rng(4)
    prompts = [rng.integers(1, vocab, n).tolist() for n in (11, 6, 8)]
    budget = (14, 14, 14)
    refs = [_alone(lm, p, n) for p, n in zip(prompts, budget)]
    hist = [[], [], []]
    order = [0, 1]
    seen_rows = []
    real = DFlash2Drafter._draft_rows

    def draft_rows(self, last_bonus, block_size, token_dtype):
        out = real(self, last_bonus, block_size, token_dtype)
        seen_rows.append(len(self._rows))
        if not oracle:
            return out
        n = int(out.shape[1])
        rows = []
        for j, o in enumerate(order):
            ref = refs[o][len(hist[o]):] + [0] * (n + 1)
            want = ref[:n] if o == 0 else ref[:1] + [(ref[1] + 1) % vocab] * (n - 1)
            rows.append(want)
        return mx.array(rows, dtype=out.dtype)

    monkeypatch.setattr(DFlash2Drafter, "_draft_rows", draft_rows)
    singles, bonus = [], []
    for p in prompts[:2]:
        c = lm.make_cache()
        bonus.append(int(mx.argmax(lm(mx.array([p]), cache=c).logits[0, -1]).item()))
        singles.append(c)
    cache = [layer[0].merge(list(layer)) for layer in zip(*singles)]
    joining = lm.make_cache()
    _, jh = lm._spec_forward(mx.array([prompts[2]]), joining)
    jb = int(mx.argmax(lm.speculative_logits_from_hidden(jh)[0, -1]).item())
    for r in (0, 1):
        hist[r].append(bonus[r])
    model = SimpleNamespace(language_model=lm)
    gen = spec._owned_decode_rounds_batch(
        model, d, lm, cache, hidden=None, b=bonus, shared_kv=None,
        seed_tokens=None, emitted=[1, 1], max_tokens=max(budget),
        sampler=None, draft_block_size=None)
    rounds = 0
    for tokens, meta in gen:
        for o, t in enumerate(tokens):
            if t is not None:
                hist[o].append(int(t))
        if meta["round_pos"] == meta["round_len"] - 1:
            rounds += 1
            for o in list(order):
                if len(hist[o]) >= budget[o]:
                    order.remove(o)
            if rounds == 2:
                model._generator_injections = [{
                    "uids": [None], "prompt_cache": joining,
                    "prompt_tokens": mx.array([prompts[2]]), "hidden": jh,
                    "first_tokens": mx.array([jb]), "first_tokens_list": [jb],
                    "max_tokens": [budget[2]]}]
                hist[2].append(jb)
                order.append(2)
    for o in range(3):
        assert hist[o][:budget[o]] == refs[o], o
    assert max(seen_rows) == 3 and min(seen_rows) >= 1


@pytest.mark.parametrize("pre, rows", [(QWEN4, 4), (QWEN4, 5), (FLASH_NEXT, 2)])
def test_a_qwen4_dflash2_batch_of_three_decodes_plain(monkeypatch, pre, rows):
    """At the loader's width cap a Qwen4 DFlash 2 batch of 4 speculates and
    a batch of 5 decodes plain, as a Qwen3.8-Flash-Next batch of 2 does;
    each row emits its own greedy tokens."""
    lm = _target(pre)
    d = _drafter(lm)
    monkeypatch.delenv("MLX_VLM_GGUF_SPEC_WIDTH_CAP", raising=False)
    _stamp_dflash2_width_cap(d, _dflash2_width_family(_config(pre)),
                             target=lm, log=_quiet)
    drafted = []
    real = DFlash2Drafter._draft_rows

    def draft_rows(self, *a, **k):
        drafted.append(len(self._rows))
        return real(self, *a, **k)

    monkeypatch.setattr(DFlash2Drafter, "_draft_rows", draft_rows)
    vocab = lm.model.args.vocab_size
    rng = np.random.default_rng(5)
    prompts = [rng.integers(1, vocab, n).tolist()
               for n in (11, 6, 8, 9, 7)][:rows]
    n = 12
    refs = [_alone(lm, p, n) for p in prompts]
    singles, bonus = [], []
    for p in prompts:
        c = lm.make_cache()
        bonus.append(int(mx.argmax(lm(mx.array([p]), cache=c).logits[0, -1]).item()))
        singles.append(c)
    cache = [layer[0].merge(list(layer)) for layer in zip(*singles)]
    hist = [[t] for t in bonus]
    gen = spec._owned_decode_rounds_batch(
        SimpleNamespace(language_model=lm), d, lm, cache, hidden=None,
        b=bonus, shared_kv=None, seed_tokens=None, emitted=[1] * rows,
        max_tokens=n, sampler=None, draft_block_size=None)
    for tokens, _ in gen:
        for o, t in enumerate(tokens):
            if t is not None:
                hist[o].append(int(t))
    assert hist == refs
    if rows == 4 and pre == QWEN4:
        assert drafted and drafted[0] == 4 and set(drafted) <= {1, 2, 3, 4}
    else:
        assert drafted == []


def test_cap_tap_uses_attn_mix_only_on_qwen4(monkeypatch):
    monkeypatch.delenv("GMLX_Q4_CAP_ATTN_MIX", raising=False)
    for pre, want_mix in ((QWEN4, True), (FLASH_NEXT, False)):
        mdl = _target(pre).model
        h = mx.random.normal((1, 2, mdl.hc, mdl.args.hidden_size))
        got_mid = mdl._cap_tap(h, 0)
        want_mid = mdl.layers[1].hc_attn(h)[0] if want_mix else h.mean(axis=2)
        last = len(mdl.layers) - 1
        got_last = mdl._cap_tap(h, last)
        want_last = mdl.hc_head(h) if want_mix else h.mean(axis=2)
        mx.eval(got_mid, want_mid, got_last, want_last)
        assert mx.array_equal(got_mid, want_mid), pre
        assert mx.array_equal(got_last, want_last), pre
    monkeypatch.setenv("GMLX_Q4_CAP_ATTN_MIX", "0")
    mdl = _target(QWEN4).model
    h = mx.random.normal((1, 2, mdl.hc, mdl.args.hidden_size))
    got = mdl._cap_tap(h, 0)
    want = h.mean(axis=2)
    mx.eval(got, want)
    assert mx.array_equal(got, want)


def test_the_live_ring_filters_to_its_row_or_to_none():
    """One row on the live ring: keeping it is a no-op, an empty keep drops
    it, and a row that joins next opens the batch alone. A batch's rings
    leave no live ring beside them."""
    lm = _target()
    d = _drafter(lm)
    vocab = lm.model.args.vocab_size
    rng = np.random.default_rng(6)
    ids = [mx.array([rng.integers(0, vocab, n).tolist()]) for n in (9, 7)]
    d.prefill_from_target_hidden(ids[0], _packed(lm, 9, 40), 3, None)
    ring = d._cache
    d.filter_batch(mx.array([0]))
    assert d._rows is None and d._cache is ring
    d.filter_batch(mx.array([], dtype=mx.int32))
    assert d._rows == [] and d._cache == []
    d.inject_rows(ids[1], _packed(lm, 7, 41), mx.array([5]), None)
    assert len(d._rows) == 1 and d._rows[0] is not ring
    out = d.draft_block(mx.array([5]), None, None, BLOCK, None, greedy=True)
    assert out.shape == (1, BLOCK - 1)
    d.reset(lm, left_padding=[0, 0])
    assert len(d._rows) == 2 and d._cache == []


def test_a_lone_row_that_finishes_hands_the_drafter_to_a_joining_row():
    """A row decoding alone on the live ring (a preempted scalar row
    rebuilt into the batch loop) finishes in the round a request's
    injection is queued: the joining row decodes its own greedy tokens."""
    lm = _target()
    d = _drafter(lm)
    d.mtp_width_cap, d.mtp_width_limit = 8, 8
    vocab = lm.model.args.vocab_size
    rng = np.random.default_rng(4)
    prompts = [rng.integers(1, vocab, n).tolist() for n in (11, 8)]
    budget = (6, 10)
    refs = [_alone(lm, p, n) for p, n in zip(prompts, budget)]
    c = lm.make_cache()
    b0 = int(mx.argmax(lm(mx.array([prompts[0]]), cache=c).logits[0, -1]).item())
    cache = [layer.merge([layer]) for layer in c]
    joining = lm.make_cache()
    _, jh = lm._spec_forward(mx.array([prompts[1]]), joining)
    jb = int(mx.argmax(lm.speculative_logits_from_hidden(jh)[0, -1]).item())
    model = SimpleNamespace(language_model=lm)
    gen = spec._owned_decode_rounds_batch(
        model, d, lm, cache, hidden=None, b=[b0], shared_kv=None,
        seed_tokens=None, emitted=[1], max_tokens=budget[0],
        sampler=None, draft_block_size=None)
    hist = [[b0], []]
    for tokens, meta in gen:
        for o, t in enumerate(tokens):
            if t is not None:
                hist[o].append(int(t))
        if not hist[1] and len(hist[0]) >= budget[0]:
            model._generator_injections = [{
                "uids": [None], "prompt_cache": joining,
                "prompt_tokens": mx.array([prompts[1]]), "hidden": jh,
                "first_tokens": mx.array([jb]), "first_tokens_list": [jb],
                "max_tokens": [budget[1]]}]
            hist[1].append(jb)
    assert hist[0] == refs[0]
    assert hist[1] == refs[1]


def test_rows_with_their_own_budgets_finish_mid_block(monkeypatch):
    """Every draft right, so each round would take a whole block: a row
    whose budget ends inside a block stops there, the others go on, and a
    row that joins with a budget of its own does the same."""
    lm = _target()
    d = _drafter(lm)
    d.mtp_width_cap, d.mtp_width_limit = 8, 8
    vocab = lm.model.args.vocab_size
    rng = np.random.default_rng(5)
    prompts = [rng.integers(1, vocab, n).tolist() for n in (10, 7, 9)]
    # Row 1 starts with 4 tokens out of 14, so 11 in all: after the arm
    # round's one and two blocks of 4, its last block holds 1. The joining
    # row takes 7: 4, then 2 of a block.
    total = (14, 11, 7)
    refs = [_alone(lm, p, n + 8) for p, n in zip(prompts, total)]
    hist = [[], [], []]
    order = [0, 1]
    real = DFlash2Drafter._draft_rows

    def draft_rows(self, last_bonus, block_size, token_dtype):
        out = real(self, last_bonus, block_size, token_dtype)
        n = int(out.shape[1])
        return mx.array([refs[o][len(hist[o]):len(hist[o]) + n]
                         for o in order], dtype=out.dtype)

    monkeypatch.setattr(DFlash2Drafter, "_draft_rows", draft_rows)
    singles, bonus = [], []
    for p in prompts[:2]:
        c = lm.make_cache()
        bonus.append(int(mx.argmax(lm(mx.array([p]), cache=c).logits[0, -1]).item()))
        singles.append(c)
    cache = [layer[0].merge(list(layer)) for layer in zip(*singles)]
    joining = lm.make_cache()
    _, jh = lm._spec_forward(mx.array([prompts[2]]), joining)
    jb = int(mx.argmax(lm.speculative_logits_from_hidden(jh)[0, -1]).item())
    for r in (0, 1):
        hist[r].append(bonus[r])
    model = SimpleNamespace(language_model=lm)
    gen = spec._owned_decode_rounds_batch(
        model, d, lm, cache, hidden=None, b=bonus, shared_kv=None,
        seed_tokens=None, emitted=[1, 4], max_tokens=total[0],
        sampler=None, draft_block_size=None)
    rounds = 0
    for tokens, meta in gen:
        for o, t in enumerate(tokens):
            if t is not None:
                hist[o].append(int(t))
        if meta["round_pos"] == meta["round_len"] - 1:
            rounds += 1
            order = [o for o in order if len(hist[o]) < total[o]]
            if rounds == 2:
                model._generator_injections = [{
                    "uids": [None], "prompt_cache": joining,
                    "prompt_tokens": mx.array([prompts[2]]), "hidden": jh,
                    "first_tokens": mx.array([jb]), "first_tokens_list": [jb],
                    "max_tokens": [total[2]]}]
                hist[2].append(jb)
                order.append(2)
    assert hist[0] == refs[0][:14]
    assert hist[1] == refs[1][:11]
    assert hist[2] == refs[2][:7]


def test_rows_draw_through_their_own_samplers_as_alone():
    """A row whose sampler never takes the argmax beside a greedy row, on
    one DFlash2 drafter: each row draws through its own sampler key and
    emits what it emits decoding alone with that sampler."""
    from gmlx.serve.row_sampling import RowSettings

    lm = _target()
    d = _drafter(lm)
    d.mtp_width_cap, d.mtp_width_limit = 8, 8
    vocab = lm.model.args.vocab_size

    def shift(lp):
        return ((mx.argmax(lp, axis=-1) + 1) % vocab).astype(mx.int32)

    rng = np.random.default_rng(7)
    prompts = [rng.integers(1, vocab, n).tolist() for n in (10, 7)]
    refs = [_alone(lm, prompts[0], 14, pick=shift), _alone(lm, prompts[1], 14)]
    assert refs[0] != _alone(lm, prompts[0], 14)
    singles = []
    for p in prompts:
        c = lm.make_cache()
        lm(mx.array([p]), cache=c)
        singles.append(c)
    cache = [layer[0].merge(list(layer)) for layer in zip(*singles)]
    uids = [31, 32]
    model = SimpleNamespace(language_model=lm, _kq_row_uids=list(uids))
    gen = spec._owned_decode_rounds_batch(
        model, d, lm, cache, hidden=None, b=[r[0] for r in refs],
        shared_kv=None, seed_tokens=None, emitted=[1, 1], max_tokens=14,
        sampler=None, draft_block_size=None,
        row_settings={31: RowSettings(sampler=shift, key=("shift",)),
                      32: RowSettings()},
        default_row=RowSettings(), uids=list(uids))
    hist = [[r[0]] for r in refs]
    for tokens, meta in gen:
        for o, t in enumerate(tokens):
            if t is not None:
                hist[o].append(int(t))
    assert hist == refs


@pytest.mark.parametrize("pad", ["left", "ragged"])
def test_rows_apart_refuse_a_padded_batch(pad):
    """A batch formed with padding columns would seed each row's cache with
    them: a left-padded cache, or a capture wider than a row's cache (a
    ragged cache beside a padded prefill). Drafters that keep rows apart
    refuse it."""
    from test_mtp_preempt_resume import _ArmableDrafter, _VerifyEchoLM
    from test_mtp_width_cap import _FakeCache

    d = _ArmableDrafter(cap=0)
    d.keeps_rows_apart = True
    c = _FakeCache(width=2)
    if pad == "left":
        c.left_padding = mx.array([0, 3])
    else:
        c.offset = mx.array([4, 2])
    gen = spec._owned_decode_rounds_batch(
        SimpleNamespace(), d, _VerifyEchoLM(), [c],
        hidden=mx.zeros((2, 4, 8)), b=[1, 2], shared_kv=None,
        seed_tokens=None, emitted=[1, 1], max_tokens=8, sampler=None,
        draft_block_size=None)
    with pytest.raises(NotImplementedError, match="padded batch"):
        next(gen)


def test_sparse_q_row_matches_dense_in_stoch_walk():
    """SparseQRow produces identical acceptance and bonus tokens to dense
    draft probabilities in both _stoch_walk_graph and _stoch_walk_graph_cand."""
    from gmlx.serve.patches import sampling as ps
    from gmlx.spec.dflash_drafter import SparseQRow

    rng = np.random.default_rng(77)
    L, V, K = 4, 64, 8
    draft_ids = mx.array(rng.integers(0, V, size=(L,), dtype=np.int32))
    raw_q = rng.uniform(0.01, 1.0, size=(L, K)).astype(np.float32)
    raw_q /= raw_q.sum(axis=-1, keepdims=True)
    cands = np.zeros((L, K), dtype=np.int32)
    dense_q = np.zeros((L, V), dtype=np.float32)
    for j in range(L):
        pool = [int(draft_ids[j].item())]
        for x in rng.permutation(V):
            if int(x) not in pool:
                pool.append(int(x))
                if len(pool) == K:
                    break
        cands[j] = pool
        dense_q[j, cands[j]] = raw_q[j]
    sparse = [
        SparseQRow(mx.array(raw_q[j]), mx.array(cands[j]), V) for j in range(L)
    ]
    dense = [mx.array(dense_q[j]) for j in range(L)]

    p_logits = mx.array(rng.standard_normal((L + 1, V)).astype(np.float32))
    mx.eval(draft_ids, dense, [s.ids for s in sparse], [s.probs for s in sparse], p_logits)

    for j in range(L):
        np.testing.assert_allclose(
            np.array(sparse[j].to_dense()), dense_q[j], rtol=1e-6, atol=1e-6
        )

    # Full-vocab walk (plain temperature sampler, no _filtered) with and without cut.
    plain_sampler = SimpleNamespace(
        gmlx_sampling_params={
            "temp": 0.8, "top_p": 1.0, "min_p": 0.0, "top_k": 0
        }
    )
    cut_tok = mx.array(int(draft_ids[0].item()), dtype=mx.int32)
    for use_cut in (False, True):
        c_d = (cut_tok, dense[0]) if use_cut else None
        c_s = (cut_tok, sparse[0]) if use_cut else None
        mx.random.seed(9)
        r1 = spec._stoch_walk_graph(plain_sampler, p_logits, draft_ids, dense, cut=c_d)
        mx.eval(*r1)
        mx.random.seed(9)
        r2 = spec._stoch_walk_graph(plain_sampler, p_logits, draft_ids, sparse, cut=c_s)
        mx.eval(*r2)
        for a, b in zip(r1, r2):
            assert mx.array_equal(a, b).item()

    # Candidate-space walk (_FastPositionedSampler with top_k).
    fast_sampler = ps._FastPositionedSampler(temperature=0.8, top_p=0.95, min_p=0.0, top_k=K)
    for use_cut in (False, True):
        c_d = (cut_tok, dense[0]) if use_cut else None
        c_s = (cut_tok, sparse[0]) if use_cut else None
        mx.random.seed(11)
        c1 = spec._stoch_walk_graph_cand(fast_sampler, p_logits, draft_ids, dense, cut=c_d)
        mx.eval(*c1)
        mx.random.seed(11)
        c2 = spec._stoch_walk_graph_cand(fast_sampler, p_logits, draft_ids, sparse, cut=c_s)
        mx.eval(*c2)
        for a, b in zip(c1, c2):
            assert mx.array_equal(a, b).item()


def test_dflash2_decoder_layer_fused_pair_invalidation_and_fallback(monkeypatch):
    """DFlash2DecoderLayer._fused_pair matches eager draft(), invalidates on
    weight swap, and falls back cleanly when fuse_graph raises."""
    if not mx.metal.is_available() or mx.default_device().type != mx.DeviceType.gpu:
        pytest.skip("fuse_graph requires Metal GPU")
    import mlx_kquant as kq
    from gmlx.spec import dflash_drafter as dd

    lm = _target()
    d = _drafter(lm)
    layer = d.layers[0]
    layer.eval()
    D = d.config.hidden_size
    rope = d.rope
    cap = mx.random.normal((1, 4, D * len(d.config.target_layer_ids))).astype(mx.bfloat16)

    def make_cache():
        cs = d.make_cache()
        d.append_context(cap, cache=cs)
        return cs[0]

    h1 = mx.random.normal((1, 4, D)).astype(mx.bfloat16)
    h2 = mx.random.normal((1, 4, D)).astype(mx.bfloat16)
    mx.eval(h1, h2, cap)

    # Eager reference.
    with monkeypatch.context() as mp:
        mp.setattr(dd, "_FUSE_GRAPH", False)
        ref = layer.draft(h2, rope, make_cache())
        mx.eval(ref)

    # Call 1 (warmup) -> Call 2 (record) -> Call 3 (replay).
    with monkeypatch.context() as mp:
        mp.setattr(dd, "_FUSE_GRAPH", True)
        _ = layer.draft(h1, rope, make_cache())
        _ = layer.draft(h1, rope, make_cache())
        got = layer.draft(h2, rope, make_cache())
        mx.eval(got)
        np.testing.assert_allclose(
            np.array(got.astype(mx.float32)),
            np.array(ref.astype(mx.float32)),
            rtol=1e-3, atol=1e-3,
        )
        assert "_fuse_recs" in layer.__dict__
        old_table = layer.__dict__["_fuse_recs"][1]
        assert any(isinstance(v, tuple) for v in old_table.values())

        # Weight swap on a non-q/o/gate/down leaf (e.g. input_layernorm) invalidates.
        layer.input_layernorm.weight = layer.input_layernorm.weight * 1.0
        mx.eval(layer.input_layernorm.weight)
        _ = layer.draft(h2, rope, make_cache())
        assert layer.__dict__["_fuse_recs"][1] is not old_table

        # Fallback when kq.fuse_graph raises.
        def boom(*a, **k):
            raise TypeError("direct not supported")

        mp.setattr(kq, "fuse_graph", boom)
        layer.input_layernorm.weight = layer.input_layernorm.weight * 1.0
        _ = layer.draft(h2, rope, make_cache())  # warmup
        out_fb = layer.draft(h2, rope, make_cache())  # tries record, falls back
        mx.eval(out_fb)
        np.testing.assert_allclose(
            np.array(out_fb.astype(mx.float32)),
            np.array(ref.astype(mx.float32)),
            rtol=1e-3, atol=1e-3,
        )
