"""Hy4-flash DFly2 on a tiny random target: greedy decode against plain
decode, the context the target's selection gives the drafter, the rollback
of a six-row verify, the draft after a rollback, and the load from a
``dflash`` GGUF."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from gmlx.models.hy_v4_flash.dfly2 import (
    HyV4FlashDFly2Config,
    HyV4FlashDFly2Drafter,
    remap_flash_dfly2_arrays,
)
from gmlx.models.hy_v4_flash.model import split_cache
from gmlx.models.hy_v4_flash.mtp import HyV4FlashSpecLM
from test_hy_v4_flash_model import _args

PREFILL_CHUNK = 8
N_GEN = 24
BLOCK = 6
MASK = 31
# Non-window layers with an indexer, as the released file reads 33, 37
# and 41. Layer 1 also holds the token history.
READS = (1, 4)
# A verify forward runs six rows where plain decode runs one, and the two
# round differently. A step whose top two logits are closer than this can
# flip, which is a tie and not a lost token. The greedy tests use weights
# (GREEDY_SEED) whose every step clears it on both prompts.
GREEDY_TIE_TOL = 1e-2
GREEDY_SEED = 2


@pytest.fixture(autouse=True)
def _on_cpu(monkeypatch):
    # Exact fp32, as test_hy_v4_flash_model.py. The rounds run on the
    # engine's stream, which a module imported first may have made on the
    # GPU.
    import gmlx.spec.speculative as spec

    monkeypatch.setattr(spec, "generation_stream", mx.cpu)
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


def _randomize(module, seed, scale):
    mx.random.seed(seed)
    params = dict(tree_flatten(module.parameters()))
    module.load_weights(
        [(k, mx.random.normal(v.shape, scale=scale).astype(v.dtype))
         for k, v in params.items()])
    mx.eval(module.parameters())


def _lm(seed=7, scale=0.5, **over):
    lm = HyV4FlashSpecLM(_args(**over))
    _randomize(lm, seed, scale)
    return lm


def _config(args):
    return HyV4FlashDFly2Config(
        text=args, kv_layers=READS, index_layers=READS, mask_token_id=MASK,
        num_heads=2, top_k=args.index_topk, n_routed_experts=8,
        num_experts_per_tok=2, moe_intermediate_size=16, moe_latent_size=16,
        routed_scaling_factor=2.0, correction_size=24)


def _drafter(args, cls=HyV4FlashDFly2Drafter, seed=3):
    drafter = cls(_config(args))
    _randomize(drafter, seed, 0.3)
    return drafter


def _target(lm):
    from gmlx.load.mtp_target import MTPTextTarget

    return MTPTextTarget(lm, {"model_type": "hy_v4_flash"})


def _prefill(lm, prompt, cache):
    i, out = 0, None
    while i < prompt.shape[1]:
        out = lm(prompt[:, i:i + PREFILL_CHUNK], cache=cache,
                 return_hidden=True)
        i += PREFILL_CHUNK
    return out


def _greedy_reference(lm, prompt, n_gen):
    """Plain greedy decode: the tokens and each step's top-2 margin."""
    cache = lm.make_cache()
    logits = _prefill(lm, prompt, cache).logits

    def step(row):
        srt = mx.sort(row)
        return int(mx.argmax(row).item()), float((srt[-1] - srt[-2]).item())

    tok, gap = step(logits[0, -1])
    out, gaps = [tok], [gap]
    for _ in range(n_gen - 1):
        logits = lm(mx.array([[tok]], dtype=mx.int32), cache=cache).logits
        tok, gap = step(logits[0, -1])
        out.append(tok)
        gaps.append(gap)
    return out, gaps


def _spec_decode(lm, drafter, prompt, n_gen, block=BLOCK, sampler=None):
    from gmlx.spec.speculative import stream_speculative

    target = _target(lm)
    drafter.reset(target)
    return list(stream_speculative(
        target, drafter, prompt, prompt_cache=lm.make_cache(),
        max_tokens=n_gen, sampler=sampler, draft_block_size=block,
        prefill_chunk=PREFILL_CHUNK))


def _sampler(temp=0.9):
    """The serve sampler at the spec settings, annotated so the walk
    accepts stochastically."""
    from gmlx._vendor.mlx_lm.sample_utils import make_sampler
    from gmlx.spec.speculative import annotate_sampling_params

    sampler = make_sampler(temp=temp, top_p=1.0)
    annotate_sampling_params(sampler, temp=temp, top_p=1.0, top_k=0,
                             min_p=0.0)
    return sampler


def _counted_run(monkeypatch, on):
    """Turns the counted round on or off (GMLX_SPEC_ACCEPT_COUNTED) and
    returns the engine's fresh round counters."""
    import gmlx.spec.speculative as sp

    monkeypatch.setattr(sp, "_ACCEPT_COUNTED", on)
    stats = dict.fromkeys(sp._assume_stats, 0)
    monkeypatch.setattr(sp, "_assume_stats", stats)
    return stats


def _refusals(drafter):
    """The counted_ok calls ``drafter`` refused."""
    refused = []
    ok = drafter.counted_ok

    def counted_ok(*a):
        return ok(*a) or refused.append(a)

    object.__setattr__(drafter, "counted_ok", counted_ok)
    return refused


class _OracleDrafter(HyV4FlashDFly2Drafter):
    """Drafts a known continuation, so every draft is accepted, but for
    the script positions in ``_miss``, which it gets wrong."""

    def __init__(self, config):
        super().__init__(config)
        self._script = []
        self._miss = frozenset()
        self._prompt_len = 0

    def draft_block(self, last_bonus, hidden, cache, block_size, sampler,
                    token_dtype=mx.int32, greedy=False, stash=None, **kw):
        tok = super().draft_block(last_bonus, hidden, cache, block_size,
                                  sampler, token_dtype, greedy, stash, **kw)
        n = int(tok.shape[1])
        # A counted block is drafted before the rollback of its dead rows.
        counted = kw.get("counted")
        dead = int(counted[0].item()) if counted is not None else 0
        pos = self._anchor() - dead - self._prompt_len + 1
        window = self._script[pos:pos + n]
        if len(window) == n:
            vocab = int(self.config.text.vocab_size)
            tok = mx.array(
                [[(int(t) + (pos + i in self._miss)) % vocab
                  for i, t in enumerate(window)]], dtype=token_dtype)
        return tok


def _prompt(lm, n=41, seed=11):
    mx.random.seed(seed)
    return mx.random.randint(0, lm.args.vocab_size, (1, n)).astype(mx.int32)


# 3 tokens start inside the key budget of 8 and cross it in decode; 41
# select from the start.
@pytest.mark.parametrize("prompt_len", [3, 41])
@pytest.mark.parametrize("block", [3, BLOCK])
def test_greedy_dfly2_decode_gives_the_plain_tokens_through_rejections(
        prompt_len, block):
    lm = _lm(seed=GREEDY_SEED)
    drafter = _drafter(lm.args)
    prompt = _prompt(lm, prompt_len)

    ref, gaps = _greedy_reference(lm, prompt, N_GEN)
    spec = _spec_decode(lm, drafter, prompt, N_GEN, block)

    assert min(gaps) > GREEDY_TIE_TOL
    assert spec == ref
    assert any(a == 0 for a in drafter.accept_lens)


def test_greedy_dfly2_decode_gives_the_plain_tokens_as_drafts_hold_in_part():
    lm = _lm(seed=GREEDY_SEED)
    prompt = _prompt(lm)
    ref, _ = _greedy_reference(lm, prompt, N_GEN)
    oracle = _drafter(lm.args, cls=_OracleDrafter)
    oracle._script = ref
    oracle._prompt_len = prompt.shape[1]
    oracle._miss = frozenset({3, 4, 11, 19})
    spec = _spec_decode(lm, oracle, prompt, N_GEN)

    assert spec == ref
    accepts = list(oracle.accept_lens)
    assert BLOCK - 1 in accepts
    assert len(set(accepts)) >= 3


def test_a_row_floor_cuts_blocks_and_keeps_the_greedy_tokens():
    lm = _lm(seed=GREEDY_SEED)
    drafter = _drafter(lm.args)
    drafter.row_floor = 0.05
    prompt = _prompt(lm)
    ref, _ = _greedy_reference(lm, prompt, N_GEN)

    assert _spec_decode(lm, drafter, prompt, N_GEN) == ref
    assert 1 <= min(drafter.draft_lens) < BLOCK - 1


@pytest.mark.parametrize("predict", [None, 1])
def test_a_cut_round_s_verify_waits_for_the_cut_unless_turned_on(
        monkeypatch, predict):
    # Hy4-flash leaves out full Hy4's cut_predict: a verify after a cut
    # round waits for the cut. GMLX_SPEC_CUT_PREDICT=1 builds it at the
    # last cut's width, as full Hy4 does by default.
    import gmlx.spec.speculative as sp

    if predict is not None:
        monkeypatch.setattr(sp, "_CUT_PREDICT", predict)
    monkeypatch.setattr(sp, "_assume_stats",
                        dict.fromkeys(sp._assume_stats, 0))
    lm = _lm(seed=GREEDY_SEED)
    drafter = _drafter(lm.args)
    drafter.row_floor = 0.05
    assert "cut_predict" not in drafter.round_levers
    prompt = _prompt(lm)
    ref, _ = _greedy_reference(lm, prompt, N_GEN)
    assert _spec_decode(lm, drafter, prompt, N_GEN) == ref
    built = sp._assume_stats["cut_hit"] + sp._assume_stats["cut_miss"]
    assert (built > 0) == (predict == 1)


@pytest.mark.parametrize("floor", [0.0, 0.05])
@pytest.mark.parametrize("prompt_len", [3, 41])
@pytest.mark.parametrize("on", [True, False])
def test_counted_rounds_give_the_plain_tokens_through_rejections(
        monkeypatch, on, prompt_len, floor):
    # The next block is drafted before the walk is read, at the anchor the
    # accepted count leaves, with the cut deferred or none. Its kill switch
    # drafts after the rollback. Both emit the plain greedy tokens.
    stats = _counted_run(monkeypatch, on)
    lm = _lm(seed=GREEDY_SEED)
    drafter = _drafter(lm.args)
    drafter.row_floor = floor
    refused = _refusals(drafter)
    prompt = _prompt(lm, prompt_len)
    ref, _ = _greedy_reference(lm, prompt, N_GEN)

    assert _spec_decode(lm, drafter, prompt, N_GEN) == ref
    assert any(a == 0 for a in drafter.accept_lens)
    assert (stats["counted"] > 0) == on and not refused
    if floor:
        assert 1 <= min(drafter.draft_lens) < BLOCK - 1


@pytest.mark.parametrize("floor", [0.0, 0.05])
def test_a_counted_block_drafts_from_the_plain_order_s_inputs(monkeypatch,
                                                               floor):
    # Greedy rounds run alike in both orders, so each block takes the same
    # anchor token, anchor position and target hidden row: a counted block
    # before the rollback, the plain one after it.
    lm = _lm(seed=GREEDY_SEED)
    prompt = _prompt(lm)
    runs = []
    for on in (False, True):
        stats = _counted_run(monkeypatch, on)
        drafter = _drafter(lm.args)
        drafter.row_floor = floor
        seen = []
        draft = drafter.draft_block

        def draft_block(bonus, hidden, *a, _draft=draft, _seen=seen,
                        _drafter=drafter, **kw):
            counted = kw.get("counted")
            dead = int(counted[0].item()) if counted is not None else 0
            _seen.append((int(mx.array(bonus).reshape(-1)[0].item()),
                          _drafter._anchor() - dead,
                          np.array(hidden.astype(mx.float32)).reshape(-1)))
            return _draft(bonus, hidden, *a, **kw)

        object.__setattr__(drafter, "draft_block", draft_block)
        _spec_decode(lm, drafter, prompt, N_GEN)
        runs.append((seen, stats["counted"], list(drafter.accept_lens)))
    (plain, none, accepts), (counted, some, _) = runs
    assert none == 0 and some > 0 and min(accepts) < BLOCK - 1
    assert len(counted) == len(plain)
    for i, (want, got) in enumerate(zip(plain, counted)):
        assert got[:2] == want[:2], f"round {i}"
        assert np.array_equal(got[2], want[2]), f"round {i}"


@pytest.mark.parametrize("floor", [0.0, 0.05])
def test_sampled_counted_rounds_draw_what_the_kill_switch_draws(
        monkeypatch, floor):
    # Same seed, same tokens: the counted order draws the walk's numbers
    # and then the next block's, as the plain order does, so the sampled
    # output keeps its distribution.
    lm = _lm(seed=GREEDY_SEED)
    prompt = _prompt(lm)
    runs = []
    for on in (False, True):
        stats = _counted_run(monkeypatch, on)
        drafter = _drafter(lm.args)
        drafter.row_floor = floor
        mx.random.seed(17)
        toks = _spec_decode(lm, drafter, prompt, N_GEN, sampler=_sampler())
        runs.append((toks, stats["counted"], list(drafter.accept_lens)))
    (plain, none, accepts), (counted, some, _) = runs
    assert counted == plain
    assert none == 0 and some > 0
    assert min(accepts) < BLOCK - 1


@pytest.mark.parametrize("floor", [0.0, 0.05])
def test_counted_rounds_write_the_read_layers_keys_in_place(monkeypatch,
                                                             floor):
    # A counted block takes the keys of the layers it reads (33, 37 and 41
    # in the released file) before the rollback. It is evaluated before
    # the next verify writes them, so that write still takes the buffer
    # and no round copies a whole layer.
    stats = _counted_run(monkeypatch, True)
    lm = _lm(seed=GREEDY_SEED)
    drafter = _drafter(lm.args)
    drafter.row_floor = floor
    seen = {layer: [] for layer in READS}
    draft = drafter.draft_block

    def draft_block(*a, **kw):
        for layer in READS:
            keys = split_cache(drafter._entry(layer))[0].keys
            view = np.asarray(keys)
            seen[layer].append((keys.shape[2],
                                view.__array_interface__["data"][0]))
            del view, keys
        return draft(*a, **kw)

    object.__setattr__(drafter, "draft_block", draft_block)
    _spec_decode(lm, drafter, _prompt(lm), N_GEN)
    assert stats["counted"] > 0 and min(drafter.accept_lens) < BLOCK - 1
    for layer, rows in seen.items():
        for i, ((cap, at), (cap_next, at_next)) in enumerate(
                zip(rows, rows[1:])):
            if cap == cap_next:
                assert at == at_next, f"layer {layer} copied in round {i + 1}"


@pytest.mark.parametrize("anchor", [9, 12, 13, 16, 30])
def test_the_context_is_the_keys_the_target_row_before_the_anchor_reads(
        anchor):
    # Picked pools before the row's group, one the row cannot see yet, and
    # the group up to the row: the target's own key set for that query.
    lm = _lm()
    attn = lm.model.layers[READS[-1]].self_attn
    drafter = _drafter(lm.args)
    r = lm.args.index_kpool
    sel = mx.array([0, 1, (anchor - 1) // r, (anchor - 1) // r + 1],
                   dtype=mx.int32)
    pos, keep = drafter._keys(sel, anchor)
    ref_pos, ref_keep = attn._sparse_keys(sel[None], anchor - 1, 1)

    def kept(p, k):
        return sorted(int(x) for x in np.array(p)[np.array(k)])

    assert kept(pos, keep) == kept(ref_pos[0], ref_keep[0])
    assert pos.shape[0] == (sel.shape[0] + 1) * r


def test_the_drafter_reads_the_selection_of_the_row_before_the_anchor():
    lm = _lm()
    drafter = _drafter(lm.args)
    drafter.bind(_target(lm))
    prompt = _prompt(lm, 20)
    cache = lm.make_cache()
    _prefill(lm, prompt, cache)
    # The last chunk ran rows 16..19; the anchor row's predecessor is 19.
    for layer in READS:
        sel = lm.model.layers[layer].self_attn.last_sel
        assert sel.shape[1] == 4
        assert np.array_equal(np.array(drafter._picked(layer, 20)),
                              np.array(sel[0, -1]))
        assert drafter._picked(layer, 15) is None


@pytest.mark.parametrize("accepted", [0, 2, 5])
@pytest.mark.parametrize("prompt_len", [3, 9, 14])
def test_a_rejected_six_row_verify_leaves_the_caches_of_the_accepted_prefix(
        prompt_len, accepted):
    lm = _lm()
    vocab = lm.args.vocab_size
    mx.random.seed(1)
    prompt = mx.random.randint(0, vocab, (1, prompt_len))
    block = mx.random.randint(0, vocab, (1, BLOCK))
    nxt = mx.random.randint(0, vocab, (1, 2))

    cache_a = lm.make_cache()
    lm(prompt, cache=cache_a)
    hidden, _, sink = lm.speculative_verify_hidden(block, cache_a)
    assert hidden.shape[1] == BLOCK
    lm.rollback_speculative_cache(cache_a, sink, accepted, BLOCK)
    logits_a = lm(nxt, cache=cache_a).logits

    cache_b = lm.make_cache()
    lm(mx.concatenate([prompt, block[:, :accepted + 1]], axis=1),
       cache=cache_b)
    logits_b = lm(nxt, cache=cache_b).logits

    assert float(mx.abs(logits_a - logits_b).max()) < 2e-3


def _cache_view(cache):
    """What a read of the caches depends on, leaf by leaf: each layer's
    rows up to its watermark, the pools' groups and open rows, the token
    history."""
    from gmlx.cache.kv_cache import ArraysCache
    from gmlx.models.deepseek_v4.cache import DS4PoolingCache

    view = []
    for entry in cache:
        for leaf in getattr(entry, "caches", None) or (entry,):
            if isinstance(leaf, DS4PoolingCache):
                rem = leaf.remainder
                view += [type(leaf).__name__, rem, leaf._plen]
                if leaf._plen:
                    view.append(leaf.pooled_rows)
                if rem:
                    view += [leaf.buf_kv[:, :rem], leaf.buf_gate[:, :rem]]
            elif isinstance(leaf, ArraysCache):
                view += [x for x in leaf.state if x is not None]
            else:
                n = getattr(leaf, "_idx", leaf.offset)
                view += [type(leaf).__name__, int(leaf.offset), int(n),
                         leaf.keys[..., :n, :], leaf.values[..., :n, :]]
    return view


def _views_equal(a, b):
    return len(a) == len(b) and all(
        x == y if not isinstance(x, mx.array) else
        isinstance(y, mx.array) and x.shape == y.shape
        and bool(mx.array_equal(x, y).item())
        for x, y in zip(a, b))


@pytest.mark.parametrize("width", [2, 3, BLOCK])
@pytest.mark.parametrize("prompt_len", [9, 14])
def test_a_second_rollback_of_one_verify_lands_where_one_rollback_does(
        prompt_len, width):
    # A counted round rolls back to the walk's count; a stop inside the
    # block then rolls back again, to the delivered rows, with the width
    # the first left. Window, latent, pool and token history land where one
    # rollback to that count lands, bit for bit, and so does the next call.
    from types import SimpleNamespace

    from gmlx.spec.helpers import _buffer_mtp_target_cache

    lm = _lm()
    assert lm.speculative_rollback_repeatable
    vocab = lm.args.vocab_size
    mx.random.seed(1)
    prompt = mx.random.randint(0, vocab, (1, prompt_len))
    block = mx.random.randint(0, vocab, (1, width))
    nxt = mx.random.randint(0, vocab, (1, 3))
    drafter = SimpleNamespace(config=SimpleNamespace(block_size=BLOCK))

    def run(counts):
        cache = lm.make_cache()
        _prefill(lm, prompt, cache)
        # The window layers as the rounds hold them.
        _buffer_mtp_target_cache(cache, drafter, BLOCK)
        _, _, sink = lm.speculative_verify_hidden(block, cache)
        w = width
        for kept in counts:
            lm.rollback_speculative_cache(cache, sink, kept, w)
            w = kept + 1
        view = _cache_view(cache)
        return view, [lm(nxt, cache=cache).logits,
                      lm(nxt[:, :1], cache=cache).logits]

    once = {kept: run([kept]) for kept in range(width - 1)}
    for first in range(width):
        for kept in range(first):
            view, logits = run([first, kept])
            where = f"rollback to {first} then {kept} of {width}"
            assert _views_equal(view, once[kept][0]), where
            for got, ref in zip(logits, once[kept][1]):
                assert bool(mx.array_equal(got, ref).item()), where


@pytest.mark.parametrize("accepted", [0, 2, 5])
def test_a_draft_after_a_rollback_reads_what_a_fresh_prefill_gives(accepted):
    # The anchor's context comes from the verify block's selections, at the
    # row the rollback left last; the correction reads the last layer's.
    lm = _lm()
    target = _target(lm)
    vocab, width = lm.args.vocab_size, lm.args.hidden_size
    prompt = _prompt(lm, 20)
    mx.random.seed(4)
    block = mx.random.randint(0, vocab, (1, BLOCK)).astype(mx.int32)
    h_prev = mx.random.normal((1, 1, width))
    anchor_tok = mx.array([5], dtype=mx.int32)

    def draft_rows(drafter):
        anchor = drafter._anchor()
        assert all(drafter._picked(i, anchor) is not None for i in READS)
        ctxs = [drafter._context(i, anchor) for i in range(len(READS))]
        h = drafter.block_hidden(anchor_tok, h_prev, ctxs, anchor)
        rows, _, _ = drafter.chain(h, anchor_tok, BLOCK - 1,
                                   lambda r: mx.argmax(r, axis=-1))
        return anchor, h, rows

    a = _drafter(lm.args)
    a.bind(target)
    cache_a = lm.make_cache()
    _prefill(lm, prompt, cache_a)
    _, _, sink = lm.speculative_verify_hidden(block, cache_a)
    lm.rollback_speculative_cache(cache_a, sink, accepted, BLOCK)
    anchor_a, h_a, rows_a = draft_rows(a)

    b = _drafter(lm.args)
    b.bind(target)
    cache_b = lm.make_cache()
    _prefill(lm, mx.concatenate([prompt, block[:, :accepted + 1]], axis=1),
             cache_b)
    anchor_b, h_b, rows_b = draft_rows(b)

    assert anchor_a == anchor_b == prompt.shape[1] + accepted + 1
    assert float(mx.abs(h_a - h_b).max()) < 1e-4
    assert float(mx.abs(rows_a - rows_b).max()) < 1e-3


def _np_rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def _np_rope(x, pos, theta):
    """Rotation of the interleaved pairs (2i, 2i + 1) of ``x`` at ``pos``."""
    freqs = theta ** (-np.arange(0, x.shape[-1], 2) / x.shape[-1])
    c, s = np.cos(pos * freqs), np.sin(pos * freqs)
    out = np.empty_like(x)
    out[..., 0::2] = x[..., 0::2] * c - x[..., 1::2] * s
    out[..., 1::2] = x[..., 0::2] * s + x[..., 1::2] * c
    return out


def _np_softmax_read(s, sink, vals):
    """Rows of ``s`` [K] read over ``vals`` [K, R], a sink in the sum."""
    m = max(s.max(), sink)
    w = np.exp(s - m)
    return (w @ vals) / (w.sum() + np.exp(sink - m))


def _np_corrected_rows(drafter, h, anchor, picks, ctx, offset, theta):
    """The corrected rows 1..n of a block, written out in NumPy from the
    paper's attentive correction: each row ``h + swiglu(c) + attn(c)``
    with ``c = [hidden_norm(h_j); embed_norm(E(prev))]``; the attention
    an absorbed MLA read of the last draft layer's context with a sink,
    plus, through a per-head ``tanh(w . c + a[j])`` gate, a read of the
    block's slots 0..j with their own sink and a bias by distance back.
    Slot 0's key comes from the anchor, as slot 1's does."""
    p = {k: np.array(v.astype(mx.float32))
         for k, v in tree_flatten(drafter.correction.parameters())}
    a = drafter.correction.attn
    eps = drafter.config.text.rms_norm_eps
    heads, nope, rope, rank = a.num_heads, a.nope, a.rope_dim, a.rank
    scale = (nope + rope) ** -0.5
    lat_c, pe_c, bias_c = (np.array(x.astype(mx.float32)).reshape(
        -1, x.shape[-1]) if x.ndim > 1 else np.array(x) for x in ctx)
    embed = np.array(drafter._embed(
        mx.arange(drafter.config.text.vocab_size)[None])[0].astype(mx.float32))
    hn = _np_rms(h, p["hidden_norm.weight"], eps)

    def c_of(j, tok):
        return np.concatenate(
            [hn[j], _np_rms(embed[tok], p["embed_norm.weight"], eps)])

    def key(c, pos):
        kv = p["attn.kv_in.weight"] @ c
        return (_np_rms(kv[:rank], p["attn.kv_a_layernorm.weight"], eps),
                _np_rope(kv[rank:], pos, theta))

    prev = [anchor, anchor] + list(picks[:-1])
    keys = [key(c_of(0, anchor), offset)]
    rows = []
    for j in range(1, len(picks) + 1):
        c = c_of(j, prev[j])
        keys.append(key(c, offset + j))
        q = p["attn.q_b_proj.weight"] @ _np_rms(
            p["attn.q_in.weight"] @ c, p["attn.q_a_layernorm.weight"], eps)
        q = q.reshape(heads, nope + rope)
        b_lat = np.stack([k[0] for k in keys])
        b_pe = np.stack([k[1] for k in keys])
        o = []
        for hh in range(heads):
            qa = p["attn.embed_q.weight"][hh] @ q[hh, :nope]
            qp = _np_rope(q[hh, nope:], offset + j, theta)
            s = (lat_c @ qa + pe_c @ qp) * scale + bias_c
            read = _np_softmax_read(s, p["attn.sinks"][hh], lat_c)
            s = ((b_lat @ qa + b_pe @ qp) * scale
                 + p["attn.block_rel_bias"][hh, j - np.arange(j + 1)])
            gate = np.tanh(p["attn.block_gate.weight"][hh] @ c
                           + p["attn.block_gate_bias"][hh, j])
            read = read + gate * _np_softmax_read(
                s, p["attn.block_sinks"][hh], b_lat)
            o.append(p["attn.unembed_out.weight"][hh] @ read)
        attn = p["attn.o_proj.weight"] @ np.concatenate(o)
        g = p["gate_proj.weight"] @ c
        ffn = p["down_proj.weight"] @ (
            g / (1 + np.exp(-g)) * (p["up_proj.weight"] @ c))
        rows.append(h[j] + ffn + attn)
    return np.stack(rows)


def test_a_drafter_let_go_leaves_its_target_as_it_found_it():
    """The target's tap holds the drafter weakly. A drafter let go takes
    its tap and the kept selections with it, unless another drafter bound
    the target since; a bind per request keeps the one tap."""
    import gc
    import weakref

    lm = _lm()
    target = _target(lm)
    inner = lm.model
    attns = [inner.layers[i].self_attn for i in READS]
    drafter = _drafter(lm.args)
    drafter.bind(target)
    tap = inner.layer_tap
    drafter.bind(target)
    assert inner.layer_tap is tap and tap.drafter() is drafter
    assert all(a.keep_sel for a in attns)
    gone = weakref.ref(drafter)
    del drafter
    gc.collect()
    assert gone() is None
    assert inner.layer_tap is None
    assert not any(a.keep_sel for a in attns)
    assert all("last_sel" not in vars(a) for a in attns)

    # Another drafter bound since: the first one's release leaves it.
    first, second = _drafter(lm.args), _drafter(lm.args, seed=4)
    first.bind(target)
    second.bind(target)
    del first
    gc.collect()
    assert inner.layer_tap.drafter() is second
    assert all(a.keep_sel for a in attns)


def test_a_drafter_that_outlives_its_target_pins_none_of_its_attention():
    """The release's hold on the target's attention modules is weak: a
    drafter kept past its target (a stash, a fixture) lets them go."""
    import gc
    import weakref

    lm = _lm()
    drafter = _drafter(lm.args)
    drafter.bind(_target(lm))
    attns = [weakref.ref(lm.model.layers[i].self_attn) for i in READS]
    del lm
    gc.collect()
    assert all(a() is None for a in attns)
    assert drafter is not None


def test_the_corrected_rows_are_the_dense_attentive_correction():
    lm = _lm()
    drafter = _drafter(lm.args)
    drafter.bind(_target(lm))
    args, H = lm.args, lm.args.hidden_size
    rank, rope = args.kv_lora_rank, args.qk_rope_head_dim
    mx.random.seed(5)
    K, offset = 12, 37
    ctxs = []
    for _ in READS:
        keep = mx.random.uniform(shape=(K,)) < 0.75
        ctxs.append((mx.random.normal((1, 1, K, rank)),
                     mx.random.normal((1, 1, K, rope)),
                     mx.where(keep, 0.0, -1e30).astype(mx.float32)))
    anchor, picks = 5, [9, 2, 30, 17, 11]
    h_prev = mx.random.normal((1, 1, H))
    h = drafter.block_hidden(mx.array([anchor], dtype=mx.int32), h_prev,
                             ctxs, offset)
    object.__setattr__(drafter, "_lm_head_fn", lambda x: x)
    it = iter(picks)
    rows, toks, _ = drafter.chain(
        h, mx.array([anchor], dtype=mx.int32), BLOCK - 1,
        lambda r: mx.array([next(it)], dtype=mx.int32))
    assert toks.tolist() == picks

    want = _np_corrected_rows(drafter, np.array(h[0]), anchor, picks,
                              ctxs[-1], offset, args.rope_theta)
    got = np.array(rows)
    assert np.abs(got - want).max() / np.abs(want).max() < 1e-4


@pytest.mark.parametrize("prompt_len,accepted", [(5, None), (20, None),
                                                 (17, 2), (22, 0)])
def test_the_context_keeps_the_keys_the_target_row_before_the_anchor_reads(
        prompt_len, accepted):
    # Every cached row carries its position, rows the rollback left past
    # the anchor included, so the context's kept rows name themselves.
    lm = _lm()
    drafter = _drafter(lm.args)
    drafter.bind(_target(lm))
    cache = lm.make_cache()
    _prefill(lm, _prompt(lm, prompt_len), cache)
    if accepted is not None:
        mx.random.seed(4)
        block = mx.random.randint(0, lm.args.vocab_size, (1, BLOCK))
        _, _, sink = lm.speculative_verify_hidden(block, cache)
        lm.rollback_speculative_cache(cache, sink, accepted, BLOCK)
    anchor = drafter._anchor()
    assert anchor == prompt_len + (0 if accepted is None else accepted + 1)
    top_k, r = drafter.config.top_k, lm.args.index_kpool
    for i, (kv_layer, index_layer) in enumerate(zip(
            drafter.config.kv_layers, drafter.config.index_layers)):
        kv, _ = split_cache(drafter._entry(kv_layer))
        rows = kv.keys.shape[2]
        assert rows > anchor
        kv.keys = mx.concatenate(
            [mx.arange(rows, dtype=kv.keys.dtype).reshape(1, 1, rows, 1),
             kv.keys[..., 1:]], axis=-1)
        lat, _, bias = drafter._context(i, anchor)
        kept = sorted(int(x) for x in
                      np.array(lat[0, 0, :, 0])[np.array(bias) == 0])
        sel = drafter._picked(index_layer, anchor)
        if anchor <= top_k:
            assert sel is None
            want = list(range(anchor))
        else:
            attn = lm.model.layers[index_layer].self_attn
            tok, keep = attn._sparse_keys(sel[None], anchor - 1, 1)
            want = sorted(int(x) for x in np.array(tok[0])[np.array(keep[0])])
            group = (anchor - 1) // r
            assert want == sorted(
                [p * r + k for p in np.array(sel).tolist() if p < group
                 for k in range(r)] + list(range(group * r, anchor)))
        assert kept == want


def test_the_correction_reads_the_context_cast_once_a_round():
    lm = _lm()
    drafter = _drafter(lm.args)
    drafter.bind(_target(lm))
    args = lm.args
    mx.random.seed(6)
    ctxs = [(mx.random.normal((1, 1, 8, args.kv_lora_rank)).astype(mx.bfloat16),
             mx.random.normal((1, 1, 8, args.qk_rope_head_dim)).astype(
                 mx.bfloat16),
             mx.zeros((8,), dtype=mx.float32)) for _ in READS]
    drafter.block_hidden(mx.array([3], dtype=mx.int32),
                         mx.random.normal((1, 1, args.hidden_size)), ctxs, 20)
    (lat, pe, bias), offset = drafter._round
    assert offset == 20 and lat.dtype == pe.dtype == mx.float32
    assert mx.array_equal(lat, ctxs[-1][0].astype(mx.float32)).item()
    assert mx.array_equal(pe, ctxs[-1][1].astype(mx.float32)).item()
    assert bias is ctxs[-1][2]


def _file_arrays(args, config, seed=9):
    """Random tensors under the GGUF's names, in numpy order."""
    H, heads = args.hidden_size, config.num_heads
    nope, rope, v = args.qk_nope_head_dim, args.qk_rope_head_dim, args.v_head_dim
    rank, qr = args.kv_lora_rank, args.q_lora_rank
    E, inter = config.n_routed_experts, config.moe_intermediate_size
    lat, corr = config.moe_latent_size, config.correction_size
    slots = 16
    shapes = {
        "output_norm.weight": (H,),
        "fusion.enorm.weight": (H,),
        "fusion.hnorm.weight": (H,),
        "fusion.eh_proj.weight": (H, 2 * H),
        "fusion.gate.weight": (H,),
        "corr.hidden_norm.weight": (H,),
        "corr.embed_norm.weight": (H,),
        "corr.ffn_gate.weight": (corr, 2 * H),
        "corr.ffn_up.weight": (corr, 2 * H),
        "corr.ffn_down.weight": (H, corr),
        "corr.attn_q_a.weight": (qr, 2 * H),
        "corr.attn_q_a_norm.weight": (qr,),
        "corr.attn_q_b.weight": (heads * (nope + rope), qr),
        "corr.attn_kv.weight": (rank + rope, 2 * H),
        "corr.attn_kv_a_norm.weight": (rank,),
        "corr.attn_kv_b.weight": (heads * (nope + v), rank),
        "corr.attn_output.weight": (H, heads * v),
        "corr.attn_sinks.weight": (heads,),
        "corr.block_sinks.weight": (heads,),
        "corr.block_rel_bias.weight": (heads, slots),
        "corr.block_gate.weight": (heads, 2 * H),
        "corr.block_gate_bias.weight": (heads, slots),
    }
    for i in range(len(config.kv_layers)):
        shapes.update({f"blk.{i}.{k}": s for k, s in {
            "attn_norm.weight": (H,),
            "attn_q_a.weight": (qr, H),
            "attn_q_a_norm.weight": (qr,),
            "attn_q_b.weight": (heads * (nope + rope), qr),
            "attn_kv_a_mqa.weight": (rank + rope, H),
            "attn_kv_a_norm.weight": (rank,),
            "attn_kv_b.weight": (heads * (nope + v), rank),
            "attn_sinks.weight": (heads,),
            "attn_gate.weight": (heads * v, H),
            "attn_output.weight": (H, heads * v),
            "post_attention_norm.weight": (H,),
            "ffn_norm.weight": (H,),
            "ffn_combine_norm.weight": (H,),
            "ffn_gate_inp.weight": (E, H),
            "exp_probs_b.bias": (E,),
            "ffn_gate_exps.weight": (E, inter, lat),
            "ffn_up_exps.weight": (E, inter, lat),
            "ffn_down_exps.weight": (E, lat, inter),
            "ffn_routed_down.weight": (lat, H),
            "ffn_routed_up.weight": (H, lat),
            "ffn_gate_shexp.weight": (inter, H),
            "ffn_up_shexp.weight": (inter, H),
            "ffn_down_shexp.weight": (H, inter),
        }.items()})
    rng = np.random.default_rng(seed)
    return {k: rng.normal(scale=0.3, size=s).astype(np.float32)
            for k, s in shapes.items()}


def test_the_remap_fills_every_drafter_parameter_and_refuses_strangers():
    args = _args()
    config = _config(args)
    arrays = {k: mx.array(v) for k, v in _file_arrays(args, config).items()}
    out, meta = remap_flash_dfly2_arrays(
        arrays, {}, args=args, n_layers=len(READS),
        num_heads=config.num_heads)
    want = dict(tree_flatten(HyV4FlashDFly2Drafter(config).parameters()))
    assert set(out) == set(want) and not meta
    assert all(out[k].shape == want[k].shape for k in want)
    # The value half of kv_b is the second part of each head's rows.
    nope = args.qk_nope_head_dim
    kv_b = np.array(arrays["corr.attn_kv_b.weight"]).reshape(
        config.num_heads, -1, args.kv_lora_rank)
    assert np.array_equal(np.array(out["correction.attn.unembed_out.weight"]),
                          kv_b[:, nope:])
    assert np.array_equal(np.array(out["correction.attn.embed_q.weight"]),
                          kv_b[:, :nope].swapaxes(1, 2))

    with pytest.raises(RuntimeError, match="unexpected tensor"):
        remap_flash_dfly2_arrays(
            {**arrays, "blk.0.attn_q_norm.weight": mx.zeros(4)}, {},
            args=args, n_layers=len(READS), num_heads=config.num_heads)


def _write_dflash(path, args, config, arrays, q8=(), extra=None):
    import gguf

    w = gguf.GGUFWriter(str(path), "dflash")
    pre = "dflash."
    for key, value in (extra or {}).items():
        w.add_uint32(pre + key, value)
    w.add_uint32(pre + "block_count", len(config.kv_layers))
    w.add_uint32(pre + "embedding_length", args.hidden_size)
    w.add_uint32(pre + "attention.head_count", config.num_heads)
    w.add_uint32(pre + "attention.q_lora_rank", args.q_lora_rank)
    w.add_uint32(pre + "attention.kv_lora_rank", args.kv_lora_rank)
    w.add_uint32(pre + "rope.dimension_count", args.qk_rope_head_dim)
    w.add_uint32(pre + "expert_count", config.n_routed_experts)
    w.add_uint32(pre + "expert_used_count", config.num_experts_per_tok)
    w.add_uint32(pre + "expert_feed_forward_length",
                 config.moe_intermediate_size)
    w.add_uint32(pre + "expert_latent_length", config.moe_latent_size)
    w.add_uint32(pre + "expert_shared_count", 1)
    w.add_float32(pre + "expert_weights_scale", config.routed_scaling_factor)
    w.add_array(pre + "swiglu_clamp_exp", [10.0] * len(config.kv_layers))
    w.add_string(pre + "kind", "dfly2")
    w.add_uint32(pre + "block_size", BLOCK)
    w.add_bool(pre + "attention.causal", False)
    w.add_array(pre + "target_kv_layers", list(config.kv_layers))
    w.add_array(pre + "target_index_layers", list(config.index_layers))
    w.add_uint32(pre + "attention.indexer.top_k", config.top_k)
    w.add_bool(pre + "sample_from_anchor", False)
    w.add_bool(pre + "has_confidence_head", False)
    w.add_uint32("tokenizer.ggml.mask_token_id", MASK)
    for name, arr in arrays.items():
        if name in q8:
            qt = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quants.quantize(arr, qt), raw_dtype=qt)
        else:
            w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_the_loader_builds_binds_and_drafts_from_a_dflash_gguf(
        tmp_path, monkeypatch):
    import gguf

    from gmlx.load.arch_table import dflash_container
    from gmlx.load.dtypes import activation_dtype
    from gmlx.models.hy_v4_flash import row_kernels
    from gmlx.spec.mtp_load import (
        _assistant_kind,
        _dflash2_row_floor,
        _load_assistant_drafter,
    )

    # The drafter's gate widths are built at load, for the target's rows.
    warmed = []
    monkeypatch.setattr(row_kernels, "warm_router_rows",
                        lambda model, dtype: warmed.append((model, dtype)))

    # A latent of 32 lets kv_b go out as Q8_0 rows, as the released file's.
    lm = _lm(kv_lora_rank=32)
    args = lm.args
    config = _config(args)
    arrays = _file_arrays(args, config)
    q8 = ("blk.0.attn_kv_b.weight", "corr.attn_kv_b.weight")
    path = tmp_path / "Hy4-flash-DFly2.gguf"
    _write_dflash(path, args, config, arrays, q8=q8)
    assert dflash_container(arrays) == "dfly2"

    target = _target(lm)
    text_config = {"model_type": "hy_v4_flash", **{
        k: getattr(args, k) for k in args.__dataclass_fields__}}
    assert _assistant_kind("hy_v4_flash", str(path)) == "dflash"
    drafter = _load_assistant_drafter(
        str(path), target, text_config, zero_copy=False,
        log=lambda *a, **k: None)
    assert isinstance(drafter, HyV4FlashDFly2Drafter)
    assert warmed == [(drafter, activation_dtype("hy_v4_flash"))]
    assert drafter.config.kv_layers == READS
    assert drafter.config.num_heads == config.num_heads
    assert drafter.config.correction_size == config.correction_size
    assert drafter.config.moe_latent_size == config.moe_latent_size
    assert drafter.config.causal and not drafter.config.confidence_head
    assert lm.model.layer_tap.drafter() is drafter
    assert all(lm.model.layers[i].self_attn.keep_sel for i in READS)
    assert drafter.mtp_width_limit == 1
    assert drafter.row_floor == _dflash2_row_floor("hy_v4_flash") > 0

    # The quantized kv_b splits as its dequantized rows.
    qt = gguf.GGMLQuantizationType.Q8_0
    kv_b = gguf.quants.dequantize(
        gguf.quants.quantize(arrays["corr.attn_kv_b.weight"], qt), qt)
    kv_b = kv_b.reshape(config.num_heads, -1, args.kv_lora_rank)
    got = np.array(drafter.correction.attn.unembed_out.weight.astype(
        mx.float32))
    assert np.abs(got - kv_b[:, args.qk_nope_head_dim:]).max() < 1e-2

    cache = lm.make_cache()
    _prefill(lm, _prompt(lm, 9), cache)
    drafter.reset(target)
    # A random drafter's picks fall under any row floor: the cut is off so
    # the whole block drafts.
    drafter.row_floor = 0.0
    toks = drafter.draft_block(3, mx.zeros((1, args.hidden_size)), None,
                               BLOCK, None, greedy=True)
    assert toks.shape == (1, BLOCK - 1)

    with pytest.raises(ValueError, match="Hy4-flash target"):
        _load_assistant_drafter(
            str(path), target, {**text_config, "model_type": "qwen3"},
            zero_copy=False, log=lambda *a, **k: None)


def _load_file(tmp_path, lm, arrays, extra=None, q8=()):
    from gmlx.spec.mtp_load import _load_assistant_drafter

    args = lm.args
    path = tmp_path / "Hy4-flash-DFly2.gguf"
    _write_dflash(path, args, _config(args), arrays, q8=q8, extra=extra)
    text_config = {"model_type": "hy_v4_flash", **{
        k: getattr(args, k) for k in args.__dataclass_fields__}}
    return _load_assistant_drafter(str(path), _target(lm), text_config,
                                   zero_copy=False, log=lambda *a, **k: None)


def test_the_loader_refuses_a_file_that_does_not_fill_the_drafter(tmp_path):
    # Without the correction's key projection or block gate the drafter
    # would draft from its random init, and a misshapen tensor from
    # whatever the load made of it, with nothing said.
    lm = _lm(kv_lora_rank=32)
    arrays = _file_arrays(lm.args, _config(lm.args))
    del arrays["corr.attn_kv.weight"], arrays["corr.block_gate.weight"]
    # Both of layer 0's absorbed projections come from its kv_b, which the
    # message names once.
    del arrays["blk.0.attn_kv_b.weight"]
    arrays["blk.0.attn_gate.weight"] = arrays["blk.0.attn_gate.weight"][:-1]
    # A quantized tensor is checked by the file's own shape: one of the
    # right shape passes, one a row long fails.
    up = "blk.1.ffn_up_shexp.weight"
    arrays[up] = np.concatenate([arrays[up], arrays[up][:1]])
    q8 = ("blk.1.attn_kv_b.weight", "blk.0.ffn_gate_shexp.weight", up)
    with pytest.raises(ValueError) as err:
        _load_file(tmp_path, lm, arrays, q8=q8)
    msg = str(err.value)
    assert ("missing corr.block_gate.weight, corr.attn_kv.weight, "
            "blk.0.attn_kv_b.weight;") in msg
    assert msg.count("blk.0.attn_kv_b.weight") == 1
    inter, H = _config(lm.args).moe_intermediate_size, lm.args.hidden_size
    assert ("misshapen blk.0.attn_gate.weight" in msg
            and f"{up} [{inter + 1}, {H}] where the drafter takes "
                f"[{inter}, {H}]" in msg)
    assert "ffn_gate_shexp" not in msg
    # The file as written loads.
    _file = {k: v for k, v in _file_arrays(
        lm.args, _config(lm.args)).items()}
    assert isinstance(_load_file(tmp_path, lm, _file, q8=q8[:2]),
                      HyV4FlashDFly2Drafter)


@pytest.mark.parametrize("model_type", [
    None, 3, "hy_v4", np.str_("hy_v4"), np.array("hy_v4_flash")])
def test_the_loader_refuses_a_target_that_is_not_hy4_flash(model_type):
    """A target config whose model type is not Hy4-flash's name, or no
    name at all, is refused before the file is read."""
    from gmlx.spec.mtp_load import _load_hy_v4_flash_dfly2_drafter

    with pytest.raises(ValueError,
                       match="drives a Hy4-flash target, not"):
        _load_hy_v4_flash_dfly2_drafter(
            "d.gguf", None, {"model_type": model_type}, arrays={},
            kquant_meta={}, meta={})


def test_the_loader_refuses_mla_lengths_other_than_the_target_s(tmp_path):
    lm = _lm()
    args = lm.args
    arrays = _file_arrays(args, _config(args))
    key = args.qk_nope_head_dim + args.qk_rope_head_dim
    with pytest.raises(ValueError, match=(
            rf"dflash.attention.key_length_mla {key + 4} != target {key}")):
        _load_file(tmp_path, lm, arrays,
                   extra={"attention.key_length_mla": key + 4})
    # A file that does not record them fails on its kv_b, by shape.
    name = "corr.attn_kv_b.weight"
    arrays[name] = np.concatenate(
        [arrays[name], arrays[name][:_config(args).num_heads]])
    with pytest.raises(ValueError, match=r"corr\.attn_kv_b\.weight is .* "
                       r"the target's MLA takes"):
        _load_file(tmp_path, lm, arrays)
