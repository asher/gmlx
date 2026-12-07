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
from gmlx.spec.mtp_load import (_DFLASH2_BATCH_CAP, _QWEN4_MTP_BATCH_CAP,
                                _stamp_mtp_width_cap)
from test_config_synth import _QWEN4EXP_SHAPES, _qwen4exp_meta

CAPTURE = (1, 2)
BLOCK = 4


def _target():
    ensure_registered()
    cfg = synthesize_config(_qwen4exp_meta(True, True), _QWEN4EXP_SHAPES)
    lm = Qwen4ExpSpecLM(ModelArgs.from_dict(cfg))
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


def test_the_qwen4_dflash2_drafter_stamps_its_batch_width():
    lm = _target()
    d = _drafter(lm)
    assert _DFLASH2_BATCH_CAP["qwen4_exp"] == 8
    _stamp_mtp_width_cap(d, "qwen4_exp", target=lm, hard_limit=8,
                         measured_cap=8, log=lambda *a, **k: None)
    assert (d.mtp_width_cap, d.mtp_width_limit) == (8, 8)
    assert spec._mtp_width_cap(d, lm) == 8 and d.batch_park
    _stamp_mtp_width_cap(d, "qwen4_exp", target=lm, hard_limit=1,
                         log=lambda *a, **k: None)
    assert (d.mtp_width_cap, d.mtp_width_limit) == (1, 1)
    assert not d.batch_park
    # The native head: the routed-expert cap of 1 gives way to the measured
    # one.
    _stamp_mtp_width_cap(d, "qwen4_exp", target=lm, log=lambda *a, **k: None)
    assert d.mtp_width_cap == 1
    _stamp_mtp_width_cap(d, "qwen4_exp", target=lm,
                         measured_cap=_QWEN4_MTP_BATCH_CAP,
                         log=lambda *a, **k: None)
    assert d.mtp_width_cap == _QWEN4_MTP_BATCH_CAP == 8


def _alone(lm, prompt, n):
    c = lm.make_cache()
    t = int(mx.argmax(lm(mx.array([prompt]), cache=c).logits[0, -1]).item())
    out = [t]
    while len(out) < n:
        t = int(mx.argmax(lm(mx.array([[t]]), cache=c).logits[0, -1]).item())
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
