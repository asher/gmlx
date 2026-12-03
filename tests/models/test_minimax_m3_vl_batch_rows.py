"""mlx-vlm's minimax_m3_vl with several rows in one batch cache: each row
writes the text it writes alone. A shorter row is left padded, and its
sparse blocks start at its first token, as they do when it runs alone."""

from __future__ import annotations

import mlx.core as mx
import pytest
from test_kv_bits_batch_build import _build, _vendored_minimax


def _prompt(row, n):
    return [(row * 7 + 3 * j) % 98 + 1 for j in range(n)]


def _alone(lm, prompt, steps=6):
    cache = lm.make_cache()
    logits = lm(mx.array([prompt]), cache=cache).logits
    out = []
    for _ in range(steps):
        tok = mx.argmax(logits[:, -1, :], axis=-1)
        out.append(int(tok.item()))
        logits = lm(tok[:, None], cache=cache).logits
    return out


def _batch_cache(lm, left_padding, scheme):
    cache = _build(lm.make_cache(), left_padding, kv_bits=None)
    if scheme == "kvarn":
        from gmlx.cache.kvarn_cache import ensure_registered
        from gmlx.cache.kvarn_serve import (_serve_widths_and_tail,
                                            kvarn_batch_policy,
                                            kvarn_convert_batch_stack)

        ensure_registered()
        k_bits, v_bits, tail = _serve_widths_and_tail(lm)
        policy = kvarn_batch_policy(lm, cache, k_bits, v_bits, tail)
        assert kvarn_convert_batch_stack(cache, policy, left_padding, k_bits,
                                         v_bits, tail) == 1
        assert type(cache[0]).__name__ == "BatchKVarNKVCache"
    return cache


def _together(lm, cache, prompts, chunk=None, steps=6):
    width = max(len(p) for p in prompts)
    x = mx.array([[0] * (width - len(p)) + p for p in prompts])
    chunk = chunk or width
    for start in range(0, width, chunk):
        logits = lm(x[:, start:start + chunk], cache=cache).logits
    out = []
    for _ in range(steps):
        tok = mx.argmax(logits[:, -1, :], axis=-1)
        out.append(tok)
        logits = lm(tok[:, None], cache=cache).logits
    return mx.stack(out, axis=1).tolist()


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("length", [12, 16])
def test_a_short_prompt_batch_attends_causally(head_dim, length):
    """At most block_size * topk keys (16 here, 2048 in MiniMax-M3) the
    sparse layers select no blocks and attend densely. A batch passes its
    positions, so their mask took no causal part, and each row attended
    to the later tokens of its own prompt."""
    lm = _vendored_minimax(head_dim=head_dim)
    prompts = [_prompt(0, length), _prompt(1, length)]
    alone = [_alone(lm, p) for p in prompts]
    cache = _build(lm.make_cache(), [0, 0], kv_bits=None)
    assert _together(lm, cache, prompts) == alone


_SCHEMES = [
    pytest.param(64, "fp16", id="hd64-fp16"),
    pytest.param(128, "fp16", id="hd128-fp16"),
    pytest.param(128, "kvarn", id="hd128-kvarn",
                 marks=pytest.mark.needs_kvarn_ops),
]


@pytest.mark.parametrize("head_dim,scheme", _SCHEMES)
@pytest.mark.parametrize("lengths", [(45, 48), (40, 48), (48, 48)],
                         ids=["pad3", "pad8", "pad0"])
@pytest.mark.parametrize("chunk", [None, 13], ids=["whole", "chunk13"])
def test_padded_rows_decode_as_each_row_alone(head_dim, scheme, lengths,
                                              chunk, monkeypatch):
    """A padding of 3 splits an index block of 8, which moved every block
    of the row and changed its text from the first token. Chunks of 13 end
    inside a block of both rows. kvarn takes head dim 128 only."""
    monkeypatch.setenv("KV_BITS", "6")
    lm = _vendored_minimax(head_dim=head_dim)
    prompts = [_prompt(0, lengths[0]), _prompt(1, lengths[1])]
    alone = [_alone(lm, p) for p in prompts]
    pad = [max(lengths) - n for n in lengths]
    cache = _batch_cache(lm, pad, scheme)
    assert _together(lm, cache, prompts, chunk) == alone


def test_a_padded_row_on_the_compact_sparse_route(monkeypatch):
    """Past 256 keys a masked decode gathers the selected blocks' keys
    (selected 16 keys, the gather route of _sparse_decode_attention), and
    a padded row's blocks start past its padding there too."""
    from gmlx._vendor.mlx_vlm.models.minimax_m3_vl import language as vl

    lm = _vendored_minimax(head_dim=128)
    prompts = [_prompt(0, 297), _prompt(1, 300)]
    alone = [_alone(lm, p, steps=4) for p in prompts]
    gathered = []
    orig = vl.MiniMaxAttention._sparse_decode_attention

    def spy(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        gathered.append(out is not None)
        return out

    monkeypatch.setattr(vl.MiniMaxAttention, "_sparse_decode_attention", spy)
    got = _together(lm, _batch_cache(lm, [3, 0], "fp16"), prompts, steps=4)
    assert any(gathered)
    assert got == alone


def _joined(lm, prompt_a, ahead, prompt_b, scheme, how, steps=6):
    """Row A prefills and decodes ``ahead`` steps, row B prefills, then B
    joins A and both decode together. ``extend`` joins two batch caches
    of one row (as under --kv-bits); ``merge`` joins two single-row caches
    (as plain serve does)."""
    if how == "extend":
        ca, cb = _batch_cache(lm, [0], scheme), _batch_cache(lm, [0], scheme)
    else:
        ca, cb = lm.make_cache(), lm.make_cache()
    logits = lm(mx.array([prompt_a]), cache=ca).logits
    out_a = []
    for _ in range(ahead):
        tok = int(mx.argmax(logits[0, -1]).item())
        out_a.append(tok)
        logits = lm(mx.array([[tok]]), cache=ca).logits
    logits_b = lm(mx.array([prompt_b]), cache=cb).logits
    if how == "extend":
        for a, b in zip(ca, cb):
            a.extend(b)
        cache = ca
    else:
        cache = [type(a).merge([a, b]) for a, b in zip(ca, cb)]
    ta = int(mx.argmax(logits[0, -1]).item())
    tb = int(mx.argmax(logits_b[0, -1]).item())
    out_b = []
    for _ in range(steps - ahead):
        out_a.append(ta)
        out_b.append(tb)
        logits = lm(mx.array([[ta], [tb]]), cache=cache).logits
        ta = int(mx.argmax(logits[0, -1]).item())
        tb = int(mx.argmax(logits[1, -1]).item())
    return out_a, out_b, cache[1].left_padding.tolist()


_JOINS = [
    pytest.param(64, "fp16", "extend", id="hd64-fp16-extend"),
    pytest.param(128, "fp16", "extend", id="hd128-fp16-extend"),
    pytest.param(128, "kvarn", "extend", id="hd128-kvarn-extend",
                 marks=pytest.mark.needs_kvarn_ops),
    pytest.param(128, "fp16", "merge", id="hd128-fp16-merge"),
]


@pytest.mark.parametrize("head_dim,scheme,how", _JOINS)
@pytest.mark.parametrize("a_len,ahead,b_len,pads", [
    (48, 0, 45, [0, 3]),
    (48, 2, 46, [0, 4]),
    (45, 1, 48, [2, 0]),
    (48, 0, 40, [0, 8]),
], ids=["b-pad3", "b-pad4-after-2", "a-pad2-after-1", "b-pad8"])
def test_a_joined_row_decodes_as_it_does_alone(head_dim, scheme, how, a_len,
                                               ahead, b_len, pads,
                                               monkeypatch):
    """A request that joins a decode batch: the batch's first step took
    its positions from the input ids, 0 on every row, so both rows wrote
    other text from then on; and a joining row's padding that splits a
    block moved its blocks."""
    monkeypatch.setenv("KV_BITS", "6")
    lm = _vendored_minimax(head_dim=head_dim)
    prompt_a, prompt_b = _prompt(0, a_len), _prompt(1, b_len)
    want_a, want_b = _alone(lm, prompt_a), _alone(lm, prompt_b)
    got_a, got_b, got_pads = _joined(lm, prompt_a, ahead, prompt_b, scheme,
                                     how)
    assert got_pads == pads
    assert got_a == want_a
    assert got_b == want_b[:len(got_b)]


@pytest.mark.parametrize("head_dim", [64, 128])
def test_a_prompt_batch_after_another_takes_its_own_positions(head_dim):
    """The first prompt batch left its rope state on the model, and the
    next one took its positions from that state without its padding, so
    its padded row wrote other text."""
    lm = _vendored_minimax(head_dim=head_dim)
    earlier = [_prompt(2, 30), _prompt(3, 30)]
    _together(lm, _batch_cache(lm, [0, 0], "fp16"), earlier, steps=1)
    prompts = [_prompt(0, 45), _prompt(1, 48)]
    alone = [_alone(lm, p) for p in prompts]
    assert _together(lm, _batch_cache(lm, [3, 0], "fp16"), prompts) == alone
