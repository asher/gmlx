"""Hy4 DFly2 on a tiny random target: greedy decode against plain decode,
the rollback of a rejected verify, the draft's context after a rollback,
the rope order of a NeoX target, and the load from a GGUF."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from gmlx.models.hy_v4.dfly2 import (
    DFly2Attention,
    HyV4DFly2Config,
    HyV4DFly2Drafter,
    remap_dfly2_arrays,
    rope_rows_split,
)
from gmlx.models.hy_v4.mtp import HyV4SpecLM
from test_hy_v4_model import _args

PREFILL_CHUNK = 8
N_GEN = 24
BLOCK = 7
MASK = 31
# Layer 1 shares layer 0's selection; layer 2 owns an indexer.
READS = (1, 2)
# A verify forward runs seven rows where plain decode runs one, and the two
# round differently. A step whose top two logits are closer than this can
# flip, which is a tie and not a lost token. The greedy tests use weights
# (GREEDY_SEED) whose every step clears it on both prompts.
GREEDY_TIE_TOL = 1e-2
GREEDY_SEED = 28


@pytest.fixture(autouse=True)
def _on_cpu(monkeypatch):
    # The rounds run on the engine's stream, which a module imported
    # first may have made on the GPU.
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
    lm = HyV4SpecLM(_args(**over))
    _randomize(lm, seed, scale)
    return lm


def _config(args):
    return HyV4DFly2Config(
        text=args, kv_layers=READS, index_layers=READS, mask_token_id=MASK,
        top_k=args.index_topk, intermediate_size=32, correction_size=24)


def _drafter(args, cls=HyV4DFly2Drafter, seed=3):
    drafter = cls(_config(args))
    _randomize(drafter, seed, 0.3)
    return drafter


def _target(lm):
    from gmlx.load.mtp_target import MTPTextTarget

    return MTPTextTarget(lm, {"model_type": "hy_v4"})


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


class _OracleDrafter(HyV4DFly2Drafter):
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
        # The anchor sits at the cache offset, less the dead rows of a
        # counted block drafted before their rollback; the engine drew the
        # first generated token itself, at the prompt's end.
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


# 3 tokens start inside the indexer's budget of 4 and cross it in decode;
# 41 select from the start.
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
    # A random drafter against a random target: its drafts are rejected.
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
    # Rounds that keep all six drafts and rounds cut short by a miss.
    assert BLOCK - 1 in accepts
    assert len(set(accepts)) >= 3


CUT_FLOOR = 0.05


def test_a_row_floor_cuts_blocks_and_keeps_the_greedy_tokens():
    lm = _lm(seed=GREEDY_SEED)
    drafter = _drafter(lm.args)
    drafter.row_floor = CUT_FLOOR
    prompt = _prompt(lm)
    ref, _ = _greedy_reference(lm, prompt, N_GEN)

    assert _spec_decode(lm, drafter, prompt, N_GEN) == ref
    assert 1 <= min(drafter.draft_lens) < BLOCK - 1


def test_a_deferred_cut_keeps_the_stash_of_the_kept_drafts_and_the_next_one():
    from gmlx.spec.drafter_protocol import DraftStash

    lm = _lm(seed=GREEDY_SEED)
    drafter = _drafter(lm.args)
    drafter.row_floor = CUT_FLOOR
    drafter.reset(_target(lm))
    cache = lm.make_cache()
    out = _prefill(lm, _prompt(lm), cache)
    hidden = out.hidden_states[-1][:, -1]
    bonus = int(mx.argmax(out.logits[0, -1]).item())

    def draft(**kw):
        mx.random.seed(5)
        stash = DraftStash(q=[])
        return drafter.draft_block(bonus, hidden, cache, BLOCK, None,
                                   stash=stash, **kw), stash

    cut, cut_stash = draft()
    block, stash = draft(defer_cut=True)
    assert block.shape == (1, BLOCK - 1) and len(stash.q) == BLOCK - 1
    n = drafter.pending_row_cut()
    q = list(stash.q)
    drafter.apply_row_cut(n)

    assert n < BLOCK - 1 and not drafter.row_cut_pending
    assert np.array_equal(np.array(block[:, :n]), np.array(cut))
    assert len(stash.q) == len(cut_stash.q) == n
    assert stash.cut[0] == int(block[0, n].item()) and stash.cut[1] is q[n]
    assert cut_stash.cut[0] == stash.cut[0]


def _first_block(lm, drafter):
    """The greedy block ``drafter`` drafts after a prefill, cut as it cuts."""
    drafter.reset(_target(lm))
    cache = lm.make_cache()
    out = _prefill(lm, _prompt(lm), cache)
    bonus = int(mx.argmax(out.logits[0, -1]).item())
    return drafter.draft_block(bonus, out.hidden_states[-1][:, -1], cache,
                               BLOCK, None, greedy=True)


def test_the_confidence_head_cuts_where_its_product_falls_under_its_floor():
    import dataclasses
    import math

    lm = _lm(seed=GREEDY_SEED)
    drafter = _drafter(lm.args)
    drafter.row_floor = CUT_FLOOR
    # Every corrected row holds with chance 0.8: 0.8, 0.64 and 0.512 clear
    # 0.5, and 0.41 does not.
    drafter.confidence.weight = mx.zeros_like(drafter.confidence.weight)
    drafter.confidence.bias = mx.array([math.log(0.8 / 0.2)])
    drafter.conf_floor = 0.5
    assert _first_block(lm, drafter).shape == (1, 3)

    # With no head, the row floor cuts as it does with the head's floor off.
    drafter.conf_floor = 0.0
    pick_cut = _first_block(lm, drafter)
    bare = HyV4DFly2Drafter(dataclasses.replace(
        _config(lm.args), confidence_head=False))
    bare.load_weights([(k, v) for k, v in tree_flatten(drafter.parameters())
                       if not k.startswith("confidence.")])
    bare.row_floor, bare.conf_floor = CUT_FLOOR, 0.5
    assert "confidence" not in bare
    assert pick_cut.shape[1] != 3
    assert np.array_equal(np.array(_first_block(lm, bare)), np.array(pick_cut))


@pytest.mark.parametrize("levers", [
    {},
    {"_VERIFY_AHEAD": 1, "_AHEAD_DRAFT": 0},
    {"_VERIFY_AHEAD": 1, "_AHEAD_DRAFT": 0, "_CUT_PREDICT": 0},
])
def test_the_round_levers_keep_the_greedy_tokens_under_the_confidence_cut(
        monkeypatch, levers):
    """The drafter's own levers: the verify ahead of the cut at the last
    cut's width with the drafter drafting only the rows it runs. With
    those off, the verify is built during the draft at the last cut's
    width, and with CUT_PREDICT off it waits for a cut that kept fewer
    rows."""
    import gmlx.spec.speculative as sp

    for name, value in levers.items():
        monkeypatch.setattr(sp, name, value)
    monkeypatch.setattr(sp, "_assume_stats",
                        dict.fromkeys(sp._assume_stats, 0))
    lm = _lm(seed=GREEDY_SEED)
    drafter = _drafter(lm.args)
    drafter.conf_floor = CUT_FLOOR
    assert "ahead_draft" in drafter.round_levers
    chained = []
    chain = drafter.chain

    def counted(h, anchor, n, *rest):
        chained.append(n)
        return chain(h, anchor, n, *rest)

    object.__setattr__(drafter, "chain", counted)
    prompt = _prompt(lm)
    ref, _ = _greedy_reference(lm, prompt, N_GEN)

    assert _spec_decode(lm, drafter, prompt, N_GEN) == ref
    lens = list(drafter.draft_lens)
    assert 1 <= min(lens) < max(lens)
    # Hy4's drafter builds the verify at the last cut's width by default.
    assert "cut_predict" in drafter.round_levers
    if not levers:
        # The first round drafts the whole block; each later one drafts the
        # rows its verify runs, a row more after a cut the probe let grow.
        assert chained[0] == BLOCK - 1 and chained[1:] == lens[1:]
    else:
        assert chained.count(BLOCK - 1) > len(chained) // 2
    if levers and levers.get("_CUT_PREDICT") != 0:
        # Verifies built at the last cut's width: one the cut kept, and
        # one it rebuilt at another.
        assert sp._assume_stats["cut_hit"] > 0
        assert sp._assume_stats["cut_miss"] > 0
    elif levers:
        # With it off, the verify waits for a cut that kept fewer rows.
        assert sp._assume_stats["cut_hit"] == sp._assume_stats["cut_miss"] == 0


def _counted_run(monkeypatch, on):
    """Turns the counted round on or off (GMLX_SPEC_ACCEPT_COUNTED) and
    returns the engine's fresh round counters."""
    import gmlx.spec.speculative as sp

    monkeypatch.setattr(sp, "_ACCEPT_COUNTED", on)
    stats = dict.fromkeys(sp._assume_stats, 0)
    monkeypatch.setattr(sp, "_assume_stats", stats)
    return stats


@pytest.mark.parametrize("cut", ["none", "row", "confidence"])
@pytest.mark.parametrize("on", [True, False])
def test_counted_rounds_give_the_plain_tokens_through_rejections(
        monkeypatch, on, cut):
    # The next block is drafted before the walk is read, at the anchor the
    # accepted count leaves. Under the confidence cut it drafts the rows
    # the verify ahead of the cut is expected to run, as the plain order
    # does. Its kill switch drafts after the rollback. Both emit the plain
    # greedy tokens.
    stats = _counted_run(monkeypatch, on)
    lm = _lm(seed=GREEDY_SEED)
    drafter = _drafter(lm.args)
    if cut == "row":
        drafter.row_floor = CUT_FLOOR
    elif cut == "confidence":
        drafter.conf_floor = CUT_FLOOR
    refused = []
    ok = drafter.counted_ok
    object.__setattr__(drafter, "counted_ok",
                       lambda *a: ok(*a) or refused.append(a))
    chained = []
    chain = drafter.chain

    def counted_chain(h, anchor, n, *rest):
        chained.append(n)
        return chain(h, anchor, n, *rest)

    object.__setattr__(drafter, "chain", counted_chain)
    prompt = _prompt(lm)
    ref, _ = _greedy_reference(lm, prompt, N_GEN)

    assert _spec_decode(lm, drafter, prompt, N_GEN) == ref
    assert any(a == 0 for a in drafter.accept_lens)
    assert (stats["counted"] > 0) == on and not refused
    lens = list(drafter.draft_lens)
    # Every verify runs rows its block drafted.
    assert len(chained) == len(lens)
    assert all(n >= k for n, k in zip(chained, lens))
    if cut != "none":
        assert 1 <= min(lens) < BLOCK - 1


def test_sampled_counted_rounds_draw_what_the_kill_switch_draws(monkeypatch):
    # Same seed, same tokens under the confidence cut the file ships with:
    # the counted order draws the walk's numbers and then the next
    # block's, as the plain order does.
    from gmlx._vendor.mlx_lm.sample_utils import make_sampler
    from gmlx.spec.speculative import annotate_sampling_params

    lm = _lm(seed=GREEDY_SEED)
    prompt = _prompt(lm)
    runs = []
    for on in (False, True):
        stats = _counted_run(monkeypatch, on)
        drafter = _drafter(lm.args)
        drafter.conf_floor = CUT_FLOOR
        sampler = make_sampler(temp=0.9, top_p=1.0)
        annotate_sampling_params(sampler, temp=0.9, top_p=1.0, top_k=0,
                                 min_p=0.0)
        mx.random.seed(17)
        toks = _spec_decode(lm, drafter, prompt, N_GEN, sampler=sampler)
        runs.append((toks, stats["counted"]))
    (plain, none), (counted, some) = runs
    assert counted == plain
    assert none == 0 and some > 0


@pytest.mark.parametrize("width", [2, 3, BLOCK])
@pytest.mark.parametrize("prompt_len", [3, 9])
def test_a_second_rollback_of_one_verify_lands_where_one_rollback_does(
        prompt_len, width):
    # A counted round rolls back to the walk's count; a stop inside the
    # block then rolls back again, to the delivered rows, with the width
    # the first left. The caches land where one rollback to that count
    # lands, bit for bit, and so does the next call.
    lm = _lm()
    assert lm.speculative_rollback_repeatable
    vocab = lm.args.vocab_size
    mx.random.seed(1)
    prompt = mx.random.randint(0, vocab, (1, prompt_len))
    block = mx.random.randint(0, vocab, (1, width))
    nxt = mx.random.randint(0, vocab, (1, 3))

    def run(counts):
        cache = lm.make_cache()
        lm(prompt, cache=cache)
        lm.speculative_verify_hidden(block, cache)
        w = width
        for kept in counts:
            lm.rollback_speculative_cache(cache, None, kept, w)
            w = kept + 1
        view = []
        for entry in cache:
            for leaf in getattr(entry, "caches", None) or (entry,):
                n = int(leaf.offset)
                view += [n] + [x[..., :n, :] for x in (leaf.keys, leaf.values)
                               if x is not None]
        return view, [lm(nxt, cache=cache).logits,
                      lm(nxt[:, :1], cache=cache).logits]

    once = {kept: run([kept]) for kept in range(width - 1)}
    for first in range(width):
        for kept in range(first):
            view, logits = run([first, kept])
            where = f"rollback to {first} then {kept} of {width}"
            want = once[kept][0]
            assert len(view) == len(want), where
            for got, ref in zip(view, want):
                assert (got == ref if isinstance(got, int)
                        else bool(mx.array_equal(got, ref).item())), where
            for got, ref in zip(logits, once[kept][1]):
                assert bool(mx.array_equal(got, ref).item()), where


@pytest.mark.parametrize("accepted", [0, 3, 6])
@pytest.mark.parametrize("prompt_len", [3, 9])
def test_a_rejected_verify_leaves_the_caches_of_the_accepted_prefix(
        prompt_len, accepted):
    lm = _lm()
    vocab = lm.args.vocab_size
    mx.random.seed(1)
    prompt = mx.random.randint(0, vocab, (1, prompt_len))
    block = mx.random.randint(0, vocab, (1, BLOCK))
    nxt = mx.random.randint(0, vocab, (1, 2))

    cache_a = lm.make_cache()
    lm(prompt, cache=cache_a)
    hidden, _, _ = lm.speculative_verify_hidden(block, cache_a)
    assert hidden.shape[1] == BLOCK
    lm.rollback_speculative_cache(cache_a, None, accepted, BLOCK)
    logits_a = lm(nxt, cache=cache_a).logits

    cache_b = lm.make_cache()
    lm(mx.concatenate([prompt, block[:, :accepted + 1]], axis=1),
       cache=cache_b)
    logits_b = lm(nxt, cache=cache_b).logits

    assert float(mx.abs(logits_a - logits_b).max()) < 2e-3


@pytest.mark.parametrize("accepted", [0, 2, 5])
def test_a_draft_after_a_rollback_reads_what_a_fresh_prefill_gives(accepted):
    # The context of the anchor's row comes from the verify block's
    # selections, at the row the rollback left last.
    lm = _lm()
    target = _target(lm)
    vocab, width = lm.args.vocab_size, lm.args.hidden_size
    prompt = _prompt(lm, 20)
    mx.random.seed(4)
    block = mx.random.randint(0, vocab, (1, BLOCK)).astype(mx.int32)
    h_prev = mx.random.normal((1, 1, width))
    anchor_tok = mx.array([5], dtype=mx.int32)

    def hidden_at_anchor(drafter):
        anchor = drafter._anchor()
        ctxs = [drafter._context(i, anchor) for i in range(len(READS))]
        assert all(int((c[2] == 0).sum()) == lm.args.index_topk
                   for c in ctxs)
        return anchor, drafter.block_hidden(anchor_tok, h_prev, ctxs, anchor)

    a = _drafter(lm.args)
    a.bind(target)
    cache_a = lm.make_cache()
    _prefill(lm, prompt, cache_a)
    lm.speculative_verify_hidden(block, cache_a)
    lm.rollback_speculative_cache(cache_a, None, accepted, BLOCK)
    anchor_a, h_a = hidden_at_anchor(a)

    b = _drafter(lm.args)
    b.bind(target)
    cache_b = lm.make_cache()
    _prefill(lm, mx.concatenate([prompt, block[:, :accepted + 1]], axis=1),
             cache_b)
    anchor_b, h_b = hidden_at_anchor(b)

    assert anchor_a == anchor_b == prompt.shape[1] + accepted + 1
    assert float(mx.abs(h_a - h_b).max()) < 1e-4


def _file_arrays(args, config, seed=9):
    """Random tensors under the GGUF's names, in the interleaved rope
    order the file stores."""
    H, heads = args.hidden_size, args.num_attention_heads
    nope, rope, v = args.qk_nope_head_dim, args.qk_rope_head_dim, args.v_head_dim
    rank, qr = args.kv_lora_rank, args.q_lora_rank
    inter, corr = config.intermediate_size, config.correction_size
    shapes = {
        "final_norm.weight": (H,),
        "mtp_fusion.enorm.weight": (H,),
        "mtp_fusion.hnorm.weight": (H,),
        "mtp_fusion.eh_proj.weight": (H, 2 * H),
        "mtp_fusion.gate": (H,),
        "hidden_correction.hidden_norm.weight": (H,),
        "hidden_correction.embed_norm.weight": (H,),
        "hidden_correction.gate_proj.weight": (corr, 2 * H),
        "hidden_correction.up_proj.weight": (corr, 2 * H),
        "hidden_correction.down_proj.weight": (H, corr),
        "confidence_head.proj.weight": (1, H),
        "confidence_head.proj.bias": (1,),
    }
    for i in range(len(config.kv_layers)):
        shapes.update({
            f"{i}.input_layernorm.weight": (H,),
            f"{i}.post_attention_layernorm.weight": (H,),
            f"{i}.mlp.gate_proj.weight": (inter, H),
            f"{i}.mlp.up_proj.weight": (inter, H),
            f"{i}.mlp.down_proj.weight": (H, inter),
            f"{i}.self_attn.q_a_proj.weight": (qr, H),
            f"{i}.self_attn.q_a_layernorm.weight": (qr,),
            f"{i}.self_attn.q_b_proj.weight": (heads * (nope + rope), qr),
            f"{i}.self_attn.kv_a_proj_with_mqa.weight": (rank + rope, H),
            f"{i}.self_attn.kv_a_layernorm.weight": (rank,),
            f"{i}.self_attn.kv_b_proj.weight": (heads * (nope + v), rank),
            f"{i}.self_attn.linear_gate.weight": (heads * v, H),
            f"{i}.self_attn.o_proj.weight": (H, heads * v),
            f"{i}.self_attn.learnable_sink_param": (heads,),
        })
    rng = np.random.default_rng(seed)
    return {f"model.dfly_layers.{k}": mx.array(
        rng.normal(scale=0.3, size=s).astype(np.float32))
        for k, s in shapes.items()}


def test_the_remap_fills_every_drafter_parameter_and_refuses_strangers():
    args = _args()
    config = _config(args)
    arrays = _file_arrays(args, config)
    out, _ = remap_dfly2_arrays(arrays, {}, args=args, n_layers=len(READS),
                                split_rope=False)
    want = dict(tree_flatten(HyV4DFly2Drafter(config).parameters()))
    assert set(out) == set(want)
    assert all(out[k].shape == want[k].shape for k in want)

    with pytest.raises(RuntimeError, match="unexpected tensor"):
        remap_dfly2_arrays(
            {**arrays, "model.dfly_layers.markov_head.weight": mx.zeros(4)},
            {}, args=args, n_layers=len(READS), split_rope=False)


def test_a_neox_target_attends_as_the_file_s_interleaved_order():
    # The VL target rotates NeoX halves and caches its rope rows that way:
    # the remapped drafter over that cache gives the file's own math over
    # an interleaved cache.
    out = {}
    for split in (False, True):
        args = _args(rope_traditional=not split)
        config = _config(args)
        arrays = _file_arrays(args, config)
        weights, _ = remap_dfly2_arrays(
            arrays, {}, args=args, n_layers=len(READS), split_rope=split)
        attn = DFly2Attention(args)
        attn.load_weights([(k[len("layers.0.self_attn."):], v)
                           for k, v in weights.items()
                           if k.startswith("layers.0.self_attn.")])
        from gmlx.models.hy_v4.model import HyV4Attention

        rope = HyV4Attention(args, 0).rope
        mx.random.seed(2)
        k, r = 6, args.qk_rope_head_dim
        x = mx.random.normal((1, BLOCK, args.hidden_size))
        c_lat = mx.random.normal((1, 1, k, args.kv_lora_rank))
        c_pe = mx.random.normal((1, 1, k, r))
        if split:
            c_pe = c_pe[..., rope_rows_split(r)]
        bias = mx.array([0.0, 0.0, -1e30, 0.0, 0.0, 0.0])
        causal = mx.triu(mx.full((BLOCK, BLOCK), -1e30), k=1)
        out[split] = attn(x, (c_lat, c_pe, bias), rope, 13, causal)
    assert float(mx.abs(out[True] - out[False]).max()) < 1e-4


def _write_gguf(path, args, arrays):
    import gguf

    w = gguf.GGUFWriter(str(path), "hy_v4_dfly2")
    pre = "hy_v4_dfly2."
    w.add_uint32(pre + "block_count", len(READS))
    w.add_uint32(pre + "embedding_length", args.hidden_size)
    w.add_uint32(pre + "mask_token_id", MASK)
    w.add_uint32(pre + "block_size", BLOCK)
    w.add_uint32(pre + "target_index_top_k", args.index_topk)
    w.add_array(pre + "target_kv_layers", list(READS))
    w.add_array(pre + "target_index_layers", list(READS))
    for name, arr in arrays.items():
        w.add_tensor(name, np.array(arr))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


@pytest.mark.parametrize("head", [True, False])
def test_the_loader_builds_binds_and_drafts_from_a_gguf(tmp_path, head):
    from gmlx.spec.mtp_load import (
        _assistant_kind,
        _dflash2_row_floor,
        _dfly2_conf_floor,
        _load_assistant_drafter,
    )

    lm = _lm()
    args = lm.args
    config = _config(args)
    path = tmp_path / "Hy4-DFly2.gguf"
    arrays = _file_arrays(args, config)
    _write_gguf(path, args, {k: v for k, v in arrays.items()
                             if head or "confidence_head" not in k})

    target = _target(lm)
    text_config = {"model_type": "hy_v4", **{
        k: getattr(args, k) for k in args.__dataclass_fields__}}
    assert _assistant_kind("hy_v4", str(path)) == "hy_v4_dfly2"
    drafter = _load_assistant_drafter(
        str(path), target, text_config, zero_copy=False,
        log=lambda *a, **k: None)
    assert isinstance(drafter, HyV4DFly2Drafter)
    assert drafter.config.kv_layers == READS
    assert drafter.config.intermediate_size == config.intermediate_size
    assert drafter.config.correction_size == config.correction_size
    assert lm.model.layer_tap == drafter._tap
    assert drafter.mtp_width_limit == 1
    assert drafter.row_floor == _dflash2_row_floor("hy_v4") > 0
    # A file with the confidence head cuts on it; one without keeps the
    # row floor.
    assert drafter.config.confidence_head is head
    assert drafter.conf_floor == (_dfly2_conf_floor("hy_v4") if head else 0)
    assert _dfly2_conf_floor("hy_v4") > 0

    cache = lm.make_cache()
    _prefill(lm, _prompt(lm, 9), cache)
    drafter.reset(target)
    toks = drafter.draft_block(3, mx.zeros((1, args.hidden_size)), None,
                               BLOCK, None, greedy=True, defer_cut=True)
    assert toks.shape == (1, BLOCK - 1) and drafter.row_cut_pending


def test_the_loader_refuses_a_file_that_does_not_fill_the_drafter(tmp_path):
    # A missing tensor would load as the drafter's random init and a
    # misshapen one as whatever the load made of it; either drafts tokens
    # the target rejects, with nothing said.
    from gmlx.spec.mtp_load import _load_assistant_drafter

    lm = _lm()
    args = lm.args
    arrays = _file_arrays(args, _config(args))
    del arrays["model.dfly_layers.hidden_correction.up_proj.weight"]
    gate = "model.dfly_layers.0.self_attn.linear_gate.weight"
    arrays[gate] = mx.concatenate([arrays[gate], arrays[gate][:1]])
    path = tmp_path / "Hy4-DFly2.gguf"
    _write_gguf(path, args, arrays)
    text_config = {"model_type": "hy_v4", **{
        k: getattr(args, k) for k in args.__dataclass_fields__}}
    with pytest.raises(ValueError) as err:
        _load_assistant_drafter(str(path), _target(lm), text_config,
                                zero_copy=False, log=lambda *a, **k: None)
    msg = str(err.value)
    assert "missing correction.up_proj.weight" in msg
    assert f"misshapen {gate}" in msg


def test_a_kv_b_of_other_mla_lengths_names_the_shapes():
    args = _args()
    arrays = _file_arrays(args, _config(args))
    name = "model.dfly_layers.1.self_attn.kv_b_proj.weight"
    arrays[name] = arrays[name][:-args.num_attention_heads]
    with pytest.raises(ValueError, match=r"kv_b_proj\.weight is .* the "
                       r"target's MLA takes"):
        remap_dfly2_arrays(arrays, {}, args=args, n_layers=len(READS),
                           split_rope=False)
