"""Hy4-flash decode batch at the deployed attention and indexer widths
against each row decoded alone.

The model is the records test's small bf16 stack with the released
indexer's shape: 16 heads of 128 and a 2048-key budget in pools of 4, so a
511-wide select. Teacher-forced, as tests/models/test_qwen4exp_batch_decode
judges a batch: each row prefills alone, as the serve prefills it, then the
same forced tokens go into each row alone and into the batch of the rows'
merged caches, and the log-probabilities are compared per position. The
bound is twice the fixture's own noise, the row alone with its prefill
chunks changed. An off-by-one in a row's pad shift is the control: it
must move a row past the bound, or the comparison has no power.

Layer by layer, each row's attention on the batch step's projections is
held to the call of the row alone on its own cache, where an off-by-one
in the window columns shows too.
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from test_hy_v4_flash_records import VOCAB, _model

from gmlx._vendor.mlx_lm.generate import _merge_caches
from gmlx.models.hy_v4_flash import model as hm
from gmlx.models.hy_v4_flash import row_kernels

TOPK, KPOOL = 2048, 4
# Two rows past the key budget at different left pads, whose picks bind,
# and one below it, which reads its whole context.
ROWS = (TOPK + 152, TOPK + 42, 1500)
STEPS = 6
ALT_CHUNK = 1024


def _logprobs(out):
    return nn.log_softmax(out.astype(mx.float32), axis=-1)


def _prefill(m, prompt, chunk=None):
    """A row alone: the prompt to n-1 in chunks of ``chunk`` (one chunk by
    default), then the last column alone, as the serve prefills."""
    cache = m.make_cache()
    head = prompt[:-1]
    step = chunk or len(head)
    for a in range(0, len(head), step):
        mx.eval(m(mx.array([head[a:a + step]]), cache=cache),
                [c.state for c in cache])
    mx.eval(m(mx.array([prompt[-1:]]), cache=cache), [c.state for c in cache])
    return cache


def _alone(m, prompt, forced, chunk=None):
    """[steps, vocab] log-probabilities of one row decoding ``forced``."""
    cache = _prefill(m, prompt, chunk)
    out = []
    for t in forced:
        lp = _logprobs(m(mx.array([[t]]), cache=cache)[0, -1])
        mx.eval(lp, [c.state for c in cache])
        out.append(lp)
    return mx.stack(out)


def _batched(m, prompts, forced):
    """[rows, steps, vocab] log-probabilities of the rows decoding
    ``forced`` together after each prefilled alone."""
    batch = _merge_caches([_prefill(m, p) for p in prompts])
    out = []
    for step in zip(*forced):
        lp = _logprobs(m(mx.array([[t] for t in step]), cache=batch)[:, -1])
        mx.eval(lp, [c.state for c in batch])
        out.append(lp)
    return mx.stack(out, axis=1)


def _gap(ref, got) -> float:
    return float(mx.abs(ref - got).max())


def _spies(monkeypatch):
    """Record each batch step's rows and binds, and the row kernel and
    sparse decode calls of more than one row."""
    seen = {"steps": [], "binds": [], "kv": [], "q": [], "decode": []}
    step = hm.HyV4FlashAttention._batch_step

    def batch_step(self, x, qr, q_flat, compressed, kv_cache, pool_cache,
                   rows, pos):
        seen["steps"].append((self.window, tuple(rows[0]), tuple(rows[1])))
        return step(self, x, qr, q_flat, compressed, kv_cache, pool_cache,
                    rows, pos)
    monkeypatch.setattr(hm.HyV4FlashAttention, "_batch_step", batch_step)

    select = hm.HyV4FlashIndexer.select_rows

    def select_rows(self, *a, **kw):
        sel, binds = select(self, *a, **kw)
        seen["binds"].append(tuple(binds))
        return sel, binds
    monkeypatch.setattr(hm.HyV4FlashIndexer, "select_rows", select_rows)

    for name, key in (("kv_row", "kv"), ("q_row", "q")):
        real = getattr(row_kernels, name)

        def spy(first, *a, _real=real, _key=key, **kw):
            if first.shape[0] > 1:
                seen[_key].append(kw.get("rows", False))
            return _real(first, *a, **kw)
        monkeypatch.setattr(row_kernels, name, spy)

    kernel = hm._kq_tail_kernel("sdpa_sparse_decode")
    tail = hm._kq_tail_kernel

    def decode(q, win, pool, idx, scale, **kw):
        if q.shape[0] > 1:
            mask = kw.get("win_mask")
            seen["decode"].append(
                (None if mask is None else tuple(mask.shape),
                 int(idx.shape[-1])))
        return kernel(q, win, pool, idx, scale, **kw)
    monkeypatch.setattr(
        hm, "_kq_tail_kernel",
        lambda name: decode if name == "sdpa_sparse_decode" else tail(name))
    return seen


def _plant(monkeypatch, where):
    """An off-by-one: each row's window from one column late, or its picks
    shifted one column past its pad."""
    if where == "mask":
        real = hm._batch_window_mask

        def mask(lo, n, starts, ends):
            return real(lo, n, tuple(s + 1 for s in starts), ends)
        monkeypatch.setattr(hm, "_batch_window_mask", mask)
    else:
        real = hm._batch_groups

        def groups(positions, binds, pads, r):
            return real(positions, binds, tuple(d + 1 for d in pads), r)
        monkeypatch.setattr(hm, "_batch_groups", groups)


@pytest.fixture(scope="module")
def model():
    m = _model(index_n_heads=16, index_head_dim=128, index_topk=TOPK,
               index_kpool=KPOOL)
    indexers = [layer.self_attn.indexer for layer in m.model.layers
                if layer.self_attn.indexer is not None]
    assert indexers and all(i.select_k == 511 and i.kq_route
                            for i in indexers)
    # Each MoE layer picks the same experts for every token. On random
    # weights a batch's rounding of the projections flips a near tie in
    # the router, and one flip moves the row's logits by more than an
    # off-by-one in the attention does. Routing in a batch has its own
    # tests (test_hy_v4_flash_model.py).
    for layer in m.model.layers:
        gate = getattr(layer.mlp, "gate", None)
        if isinstance(gate, hm.HyV4FlashMoEGate):
            n = gate.e_score_correction_bias.shape[0]
            gate.e_score_correction_bias = mx.where(
                mx.arange(n) < gate.top_k, 8.0, 0.0).astype(mx.float32)
    return m


@pytest.fixture(scope="module")
def inputs():
    rng = np.random.default_rng(3)
    prompts = [[int(t) for t in rng.integers(0, VOCAB - 1, n)] for n in ROWS]
    forced = [[int(t) for t in rng.integers(0, VOCAB - 1, STEPS)]
              for _ in ROWS]
    return prompts, forced


@pytest.fixture(scope="module")
def noise(model, inputs):
    """Per row: the row alone, and the bound, twice the largest move of a
    row alone whose prefill chunks change. No batch runs here, so a fault
    in the batch step cannot widen the bound."""
    prompts, forced = inputs
    alone = [_alone(model, p, f) for p, f in zip(prompts, forced)]
    chunk = [_gap(a, _alone(model, p, f, chunk=ALT_CHUNK))
             for a, p, f in zip(alone, prompts, forced)]
    print(f"\n[hy4-flash batch] chunk {chunk}")
    assert max(chunk) > 0, chunk
    return alone, 2 * max(chunk)


def test_a_batch_row_at_deployed_widths_decodes_as_the_row_alone(
        monkeypatch, model, inputs, noise):
    prompts, forced = inputs
    alone, bound = noise
    seen = _spies(monkeypatch)
    batch = _batched(model, prompts, forced)
    gaps = [_gap(a, b) for a, b in zip(alone, batch)]
    print(f"[hy4-flash batch] bound {bound} batch {gaps}")
    assert max(gaps) <= bound, (gaps, bound)

    # The rows sit at three left pads in the full layers, and two of
    # them bind.
    full = [pads for window, _, pads in seen["steps"] if not window]
    assert full and all(len(set(pads)) == len(ROWS) for pads in full)
    assert seen["binds"] and all(b == (True, True, False)
                                 for b in seen["binds"])
    # Every batch step took the row kernels for its rows, and kq's sparse
    # decode with each row's window mask; the indexed layers read the
    # picked pools.
    n = len(seen["steps"])
    assert seen["kv"] == seen["q"] == [True] * n
    assert len(seen["decode"]) == n
    assert all(mask == (len(ROWS), 1, mask[2])
               for mask, _ in seen["decode"])
    assert sum(width == 511 * KPOOL for _, width in seen["decode"]) == len(
        seen["binds"])


def test_an_off_by_one_in_a_row_s_pad_shift_moves_it_past_the_bound(
        monkeypatch, model, inputs, noise):
    # The control: picks read one column past each row's pad.
    prompts, forced = inputs
    alone, bound = noise
    _plant(monkeypatch, "pads")
    batch = _batched(model, prompts, forced)
    gaps = [_gap(a, b) for a, b in zip(alone, batch)]
    print(f"[hy4-flash batch] pads plant: bound {bound} batch {gaps}")
    assert max(gaps) > bound, (gaps, bound)


def test_a_batch_on_the_ops_attention_decodes_as_its_rows_alone(
        monkeypatch, model, inputs):
    # GMLX_HY4_SPARSE_KQ=0: the batch step builds its key and query rows
    # and its attention on the ops, as each row alone does. The bound is
    # the ops' own noise, as above.
    monkeypatch.setenv("GMLX_HY4_SPARSE_KQ", "0")
    prompts, forced = inputs
    alone = [_alone(model, p, f) for p, f in zip(prompts, forced)]
    bound = 2 * max(_gap(a, _alone(model, p, f, chunk=ALT_CHUNK))
                    for a, p, f in zip(alone, prompts, forced))
    seen = _spies(monkeypatch)
    batch = _batched(model, prompts, forced)
    gaps = [_gap(a, b) for a, b in zip(alone, batch)]
    print(f"[hy4-flash batch] ops: bound {bound} batch {gaps}")
    assert 0 < bound and max(gaps) <= bound, (gaps, bound)
    assert seen["steps"] and seen["binds"]
    assert seen["kv"] == seen["q"] == seen["decode"] == []


def _ulp(a: mx.array) -> float:
    """The bf16 spacing at ``a``'s largest magnitude."""
    return 2.0 ** (np.floor(np.log2(float(mx.abs(a).max()))) - 7)


@pytest.mark.parametrize("where", [None, "mask", "pads"])
def test_a_batch_row_s_attention_is_the_row_s_call_alone(
        monkeypatch, model, inputs, where):
    # Layer by layer, on the batch step's own projections: each row's
    # attention against the call of that row alone on its own cache. The
    # sparse decode reads the batch's widest window under each row's
    # mask, where the row alone reads its own, and sums in another
    # order: a row stays within two bf16 steps of the output's largest
    # entry. A row's window one column late, or its picks one column
    # past its pad, moves a full layer past that.
    prompts, forced = inputs
    layers = {id(layer.self_attn): i
              for i, layer in enumerate(model.model.layers)}
    shadow = [_prefill(model, p) for p in prompts]
    batch = _merge_caches([_prefill(model, p) for p in prompts])
    if where:
        _plant(monkeypatch, where)
    step = hm.HyV4FlashAttention._batch_step
    pairs = []

    def batch_step(self, x, qr, q_flat, compressed, kv_cache, pool_cache,
                   rows, pos):
        out = step(self, x, qr, q_flat, compressed, kv_cache, pool_cache,
                   rows, pos)
        for b in range(x.shape[0]):
            cache = shadow[b][layers[id(self)]]
            at = hm.split_cache(cache)[0].offset
            kv, q_rows = self.rows(q_flat[b:b + 1], compressed[b:b + 1], at)
            alone = self.unembed_out(self.middle(
                x[b:b + 1], cache, qr[b:b + 1], kv, q_rows))
            pairs.append((self.window, out[b:b + 1], alone))
        return out
    monkeypatch.setattr(hm.HyV4FlashAttention, "_batch_step", batch_step)
    for tokens in zip(*forced):
        out = model(mx.array([[t] for t in tokens]), cache=batch)
        mx.eval(out, [c.state for c in batch],
                [c.state for row in shadow for c in row])
    assert len(pairs) == STEPS * len(ROWS) * len(model.model.layers)
    steps = [(w, float(mx.abs(a.astype(mx.float32)
                              - b.astype(mx.float32)).max()) / _ulp(b))
             for w, a, b in pairs]
    full = max(d for w, d in steps if not w)
    print(f"[hy4-flash batch] {where}: largest gap of the full layers "
          f"{full}, of the rolling {max(d for w, d in steps if w)} "
          "bf16 steps")
    if where is None:
        assert max(d for _, d in steps) <= 2, steps
    else:
        assert full > 2, steps


def test_a_batch_call_of_two_tokens_a_row_is_refused_before_it_moves_a_row():
    # A batch takes one token a row. The refusal comes before the engram
    # history or a row's position moves: the next step decodes as on a
    # batch that saw no refused call.
    m = _model()
    rng = np.random.default_rng(4)
    prompts = [[int(t) for t in rng.integers(0, VOCAB - 1, n)]
               for n in (12, 9)]
    batch = _merge_caches([_prefill(m, p) for p in prompts])
    fresh = _merge_caches([_prefill(m, p) for p in prompts])
    slot = m.model._history_slot(batch)
    history = np.array(slot[0])
    with pytest.raises(hm.BatchWidthError):
        m(mx.array([[1, 2], [3, 4]]), cache=batch)
    assert np.array_equal(np.array(slot[0]), history)
    step = mx.array([[5], [6]])
    got, want = m(step, cache=batch), m(step, cache=fresh)
    mx.eval(got, want)
    assert mx.array_equal(got, want)
