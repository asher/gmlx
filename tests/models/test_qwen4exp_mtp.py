"""qwen4exp MTP: verify-sink rollback parity, drafter forward, remap."""

import mlx.core as mx
import mlx.nn as nn
import pytest

from gmlx.load.config_synth import synthesize_config
from gmlx.models.qwen4_exp.model import Model, ModelArgs, ensure_registered
from gmlx.models.qwen4_exp.mtp import (
    MTP_ARCH,
    QWEN4EXP_NEXTN_MAP,
    Qwen4ExpMTPConfig,
    Qwen4ExpMTPDrafter,
    Qwen4ExpSpecLM,
    remap_qwen4exp_mtp_arrays,
)
from test_config_synth import _QWEN4EXP_SHAPES, _qwen4exp_meta


def _args(**over):
    ensure_registered()
    cfg = synthesize_config(_qwen4exp_meta(True, True), _QWEN4EXP_SHAPES)
    cfg.update(over)
    return ModelArgs.from_dict(cfg)


def _randomize(module, seed=0):
    mx.random.seed(seed)
    flat = {}
    for k, v in nn.utils.tree_flatten(module.parameters()):
        flat[k] = (mx.random.normal(v.shape) * 0.1).astype(v.dtype)
    module.load_weights(list(flat.items()), strict=False)
    mx.eval(module.parameters())


def _cache_state(caches):
    out = []
    for c in caches:
        st = c.state
        out.append([None if a is None else a for a in
                    (st if isinstance(st, (list, tuple)) else [st])])
    return out


def _assert_states_close(a, b, atol):
    assert len(a) == len(b)
    for ca, cb in zip(a, b):
        assert len(ca) == len(cb)
        for x, y in zip(ca, cb):
            if x is None or y is None:
                assert x is None and y is None
                continue
            assert x.shape == y.shape, (x.shape, y.shape)
            if x.dtype in (mx.int32, mx.int64, mx.uint64):
                assert mx.array_equal(x, y)
            else:
                assert mx.abs(x.astype(mx.float32) - y.astype(mx.float32)).max() < atol


@pytest.mark.parametrize("prompt_len", [3, 9])
def test_verify_rollback_matches_prefix_forward(prompt_len):
    """A verify block of 4 followed by rollback to 2 accepted (3 kept)
    leaves every cache leaf (GDN conv/scan, PLE history/conv, QSA K/V/ik)
    equal to a clean forward over prompt + the 3 kept tokens, and the next
    decode step's logits agree."""
    args = _args()
    lm = Qwen4ExpSpecLM(args)
    _randomize(lm)
    vocab = args.vocab_size
    mx.random.seed(1)
    prompt = mx.random.randint(0, vocab, (1, prompt_len))
    block = mx.random.randint(0, vocab, (1, 4))
    nxt = mx.random.randint(0, vocab, (1, 1))

    # Speculative path: prefill, verify 4, rollback to accepted=2.
    cache_a = lm.make_cache()
    out = lm(prompt, cache=cache_a, return_hidden=True)
    assert out.hidden_states[-1].shape == (1, prompt_len, args.hc_count, args.hidden_size)
    streams, _, sink = lm.speculative_verify_hidden(block, cache_a)
    assert streams.shape[1] == 4
    assert any(e["kind"] == "gdn" for e in sink)
    assert any(e["kind"] == "ple" for e in sink)
    lm.rollback_speculative_cache(cache_a, sink, 2, 4)
    logits_a = lm(nxt, cache=cache_a).logits
    mx.eval(logits_a)

    # Reference: one forward over prompt + the 3 kept tokens.
    cache_b = lm.make_cache()
    lm(mx.concatenate([prompt, block[:, :3]], axis=1), cache=cache_b)
    logits_b = lm(nxt, cache=cache_b).logits
    mx.eval(logits_b)

    for ca, cb in zip(cache_a, cache_b):
        assert ca.offset == cb.offset if hasattr(ca, "offset") else True
    _assert_states_close(_cache_state(cache_a), _cache_state(cache_b), 2e-4)
    assert mx.abs(logits_a - logits_b).max() < 2e-3



def _served_batch(lm, prompts):
    """Each row prefilled alone, then the rows merged layer by layer, as
    the server builds a decode batch."""
    per = []
    for p in prompts:
        c = lm.make_cache()
        lm(p, cache=c)
        per.append(c)
    return [per[0][i].merge([c[i] for c in per]) for i in range(len(per[0]))]


@pytest.mark.parametrize("accepted", [[2, 0], [0, 3], [1, 1]])
def test_a_batch_rolls_each_row_back_to_its_own_accept(accepted):
    """A batch of two rows of different lengths verifies a block of 4 and
    rolls each row back to its own accept count. Each row then decodes
    the logits it decodes after the same verify and rollback on its own,
    and its QSA rows keep their own offsets."""
    from gmlx.models.qwen4_exp.model import BatchQSAKVCache

    args = _args()
    lm = Qwen4ExpSpecLM(args)
    _randomize(lm)
    vocab = args.vocab_size
    mx.random.seed(3)
    prompts = [mx.random.randint(0, vocab, (1, n)) for n in (9, 5)]
    block = mx.random.randint(0, vocab, (2, 4))
    nxt = mx.random.randint(0, vocab, (2, 1))

    cache = _served_batch(lm, prompts)
    _, _, sink = lm.speculative_verify_hidden(block, cache)
    lm.rollback_speculative_cache(cache, sink, accepted, 4)
    qsa = [c for c in cache if isinstance(c, BatchQSAKVCache)]
    assert qsa
    for c in qsa:
        assert [r.offset for r in c.rows] == [
            p.shape[1] + a + 1 for p, a in zip(prompts, accepted)]
    batch = lm(nxt, cache=cache).logits
    mx.eval(batch)
    for r, (p, a) in enumerate(zip(prompts, accepted)):
        own = lm.make_cache()
        lm(p, cache=own)
        _, _, s1 = lm.speculative_verify_hidden(block[r:r + 1], own)
        lm.rollback_speculative_cache(own, s1, a, 4)
        ref = lm(nxt[r:r + 1], cache=own).logits
        mx.eval(ref)
        assert mx.abs(batch[r:r + 1] - ref).max().item() < 2e-3, r


def test_a_batch_verify_submits_its_layers_in_groups_with_the_same_bits(
        monkeypatch):
    """A verify of two rows submits every GMLX_Q4_VERIFY_PIPELINE layers as
    it builds them, with the drafter taps built so far; its hidden, the
    rollback and the next step have the bits of the verify built whole. A
    one-row verify submits nothing."""
    from gmlx.models.qwen4_exp import model as q4

    args = _args()
    lm = Qwen4ExpSpecLM(args)
    _randomize(lm)
    lm.eval()
    vocab = args.vocab_size
    n = len(lm.model.layers)
    mx.random.seed(5)
    prompts = [mx.random.randint(0, vocab, (1, k)) for k in (9, 5)]
    block = mx.random.randint(0, vocab, (2, 4))
    nxt = mx.random.randint(0, vocab, (2, 1))
    subs = []
    real = mx.async_eval
    monkeypatch.setattr(q4.mx, "async_eval",
                        lambda *a: subs.append(a) or real(*a))

    def run(every):
        monkeypatch.setenv("GMLX_Q4_VERIFY_PIPELINE", str(every))
        cache = _served_batch(lm, prompts)
        mx.eval([c.state for c in cache])
        del subs[:]
        hidden, _, sink = lm.speculative_verify_hidden(block, cache)
        got = len(subs)
        lm.rollback_speculative_cache(cache, sink, [2, 0], 4)
        out = lm(nxt, cache=cache).logits
        mx.eval(hidden, out)
        return hidden, out, got

    # The table rows of the PLE layer go out on their own either way.
    ref_h, ref_o, whole = run(0)
    for every in (1, 2):
        h, o, got = run(every)
        assert got - whole == (n - 1) // every
        assert mx.array_equal(h, ref_h).item()
        assert mx.array_equal(o, ref_o).item()

    def one_row():
        one = lm.make_cache()
        lm(prompts[0], cache=one)
        mx.eval([c.state for c in one])
        del subs[:]
        lm.speculative_verify_hidden(block[:1], one)
        return len(subs)

    monkeypatch.setenv("GMLX_Q4_VERIFY_PIPELINE", "1")
    on = one_row()
    monkeypatch.setenv("GMLX_Q4_VERIFY_PIPELINE", "0")
    assert on == one_row()


def test_a_preempted_row_verifies_and_rolls_back_on_its_lifted_caches():
    """The owned spec engine's preempt lifts a B=1 row through
    lift_single_cache, each layer by its class's merge: a QSA layer becomes
    a one-row BatchQSAKVCache and keeps the cascade stamp. Re-armed at B=1
    the row verifies a block of 3 on the lifted caches, rolls 2 back
    through the container's trim and decodes on, as the row on its own
    caches does."""
    from gmlx.models.qwen4_exp.model import BatchQSAKVCache, QSAKVCache
    from gmlx.spec.kv_quant import lift_single_cache

    args = _args()
    lm = Qwen4ExpSpecLM(args)
    _randomize(lm)
    vocab = args.vocab_size
    mx.random.seed(2)
    prompt = mx.random.randint(0, vocab, (1, 9))
    block = mx.random.randint(0, vocab, (1, 3))
    nxt = mx.random.randint(0, vocab, (1, 1))

    def prefilled():
        c = lm.make_cache()
        lm(prompt, cache=c)
        return c

    own, host = prefilled(), prefilled()
    qsa = [i for i, c in enumerate(host) if isinstance(c, QSAKVCache)]
    assert qsa
    stamp = object()
    for i in qsa:
        host[i]._gmlx_cascade = stamp
    lifted = [lift_single_cache(c) for c in host]
    for i in qsa:
        assert type(lifted[i]) is BatchQSAKVCache
        assert lifted[i]._gmlx_cascade is stamp
    out = []
    for cache in (own, lifted):
        streams, _, sink = lm.speculative_verify_hidden(block, cache)
        lm.rollback_speculative_cache(cache, sink, 0, 3)
        out.append((lm.speculative_logits_from_hidden(streams),
                    lm(nxt, cache=cache).logits))
    for i in qsa:
        assert int(own[i].offset) == lifted[i].rows[0].offset == 11
    for a, b in zip(*out):
        assert mx.array_equal(a, b).item()


def test_logits_from_hidden_matches_forward():
    args = _args()
    lm = Qwen4ExpSpecLM(args)
    _randomize(lm)
    ids = mx.random.randint(0, args.vocab_size, (1, 5))
    out = lm(ids, return_hidden=True)
    ref = lm(ids).logits
    got = lm.speculative_logits_from_hidden(out.hidden_states[-1])
    assert mx.abs(got - ref).max() < 1e-5
    assert mx.array_equal(lm.speculative_argmax_from_hidden(out.hidden_states[-1]),
                          mx.argmax(ref, axis=-1))


def test_skip_logits_still_returns_the_streams():
    args = _args()
    lm = Qwen4ExpSpecLM(args)
    _randomize(lm)
    ids = mx.random.randint(0, args.vocab_size, (1, 5))
    out = lm(ids, return_hidden=True, skip_logits=True)
    assert out.logits is None
    got = lm.speculative_logits_from_hidden(out.hidden_states[-1])
    assert mx.abs(got - lm(ids).logits).max() < 1e-5


def test_drafter_forward_and_seed_cycle(monkeypatch):
    monkeypatch.setenv("GMLX_Q4_MTP_LADDER", "0")  # the fixed block's cycle
    args = _args()
    target = Qwen4ExpSpecLM(args)
    _randomize(target, seed=2)
    drafter = Qwen4ExpMTPDrafter(Qwen4ExpMTPConfig(text=args, block_size=3))
    _randomize(drafter, seed=3)
    names = {k for k, _ in nn.utils.tree_flatten(drafter.parameters())}
    for want in ("fc_embedding.weight", "fc_hidden.weight",
                 "pre_fc_norm_hidden.weight", "hyper_connection_mixer.down.weight",
                 "layers.0.self_attn.indexer.q_proj.weight",
                 "layers.0.hc_attn.inject.weight",
                 "layers.0.mlp.switch_mlp.down_proj.weight"):
        assert want in names, want
    assert not any(".ple." in n or "linear_attn" in n for n in names)
    assert drafter.pre_fc_norm_hidden.weight.shape == (args.hc_count * args.hidden_size,)

    class _Wrap(nn.Module):
        def __init__(self, lm):
            super().__init__()
            self.language_model = lm

    drafter.reset(_Wrap(target))
    prompt = mx.random.randint(0, args.vocab_size, (1, 6))
    cache = target.make_cache()
    out = target(prompt, cache=cache, return_hidden=True)
    first = int(mx.argmax(out.logits[:, -1, :], axis=-1).item())
    drafter.prefill_from_target_hidden(
        prompt, out.hidden_states[-1], first, None, greedy=True)
    assert drafter._cache[0].offset == 6
    assert drafter._seed_hidden.shape == (1, 1, args.hc_count, args.hidden_size)
    draft = drafter.draft_block(first, out.hidden_states[-1][:, -1:], None, 3,
                                None, greedy=True)
    assert draft.shape == (1, 2)
    assert drafter._round_appended == 1
    # Accept one draft + a new bonus token: KV trims the rollout and re-adds.
    verify_h = mx.random.normal((1, 3, args.hc_count, args.hidden_size))
    drafter.accept_verified_tokens(verify_h, draft, 1, [int(draft[0, 0].item()), 7],
                                   None, greedy=True)
    assert drafter._cache[0].offset == 6 + 2
    assert drafter._seed_token is not None


@pytest.mark.parametrize("accepted", [[2, 0], [0, 3], [1, 1]])
def test_a_batch_accept_keeps_each_row_as_it_would_alone(monkeypatch, accepted):
    """The batched accept teacher-forces every row over the longest row and
    trims the rest: each row's head cache and next seed match the row run
    alone through the one-row accept."""
    monkeypatch.setenv("GMLX_Q4_MTP_LADDER", "0")
    args = _args()
    target = Qwen4ExpSpecLM(args)
    _randomize(target, seed=4)
    prompts = mx.random.randint(0, args.vocab_size, (2, 6))
    out = target(prompts, cache=target.make_cache(), return_hidden=True)
    hidden = out.hidden_states[-1]
    first = mx.argmax(out.logits[:, -1, :], axis=-1).astype(mx.int32)
    verify_h = mx.random.normal((2, 4, args.hc_count, args.hidden_size))

    class _Wrap(nn.Module):
        def __init__(self, lm):
            super().__init__()
            self.language_model = lm

    def drafter():
        d = Qwen4ExpMTPDrafter(Qwen4ExpMTPConfig(text=args, block_size=4))
        _randomize(d, seed=5)
        d.reset(_Wrap(target))
        return d

    def kept(draft, r):
        return [int(t) for t in draft[r, :accepted[r]].tolist()] + [11 + r]

    both = drafter()
    both.prefill_from_target_hidden(prompts, hidden, first, None, greedy=True)
    draft = both.draft_block(first, hidden[:, -1:], None, 4, None, greedy=True)
    assert draft.shape == (2, 3)
    both.accept_verified_tokens_batch(verify_h, draft, accepted,
                                      [kept(draft, r) for r in range(2)],
                                      None, greedy=True)
    for r in range(2):
        one = drafter()
        one.prefill_from_target_hidden(prompts[r:r + 1], hidden[r:r + 1],
                                       int(first[r].item()), None, greedy=True)
        d1 = one.draft_block(int(first[r].item()), hidden[r:r + 1, -1:], None,
                             4, None, greedy=True)
        assert d1.tolist()[0] == draft.tolist()[r]
        one.accept_verified_tokens(verify_h[r:r + 1], d1, accepted[r],
                                   kept(draft, r), None, greedy=True)
        row = both._cache[0].rows[r]
        assert row.offset == one._cache[0].offset == 6 + accepted[r] + 1
        assert int(both._seed_token[r].item()) == int(one._seed_token[0].item())
        assert mx.allclose(both._seed_hidden[r:r + 1], one._seed_hidden,
                           atol=2e-3).item()


def test_a_joining_row_continues_its_streamed_seed(monkeypatch):
    """A row that joins a batch with its prompt's head KV streamed at
    prefill continues that KV with the unstreamed tail: its cache and seed
    match the whole prompt seeded at once."""
    monkeypatch.setenv("GMLX_Q4_MTP_LADDER", "0")
    args = _args()
    target = Qwen4ExpSpecLM(args)
    _randomize(target, seed=6)
    prompts = mx.random.randint(0, args.vocab_size, (2, 8))
    out = target(prompts, cache=target.make_cache(), return_hidden=True)
    hidden = out.hidden_states[-1]
    first = mx.argmax(out.logits[:, -1, :], axis=-1).astype(mx.int32)

    class _Wrap(nn.Module):
        def __init__(self, lm):
            super().__init__()
            self.language_model = lm

    def drafter():
        d = Qwen4ExpMTPDrafter(Qwen4ExpMTPConfig(text=args, block_size=4))
        _randomize(d, seed=7)
        d.reset(_Wrap(target))
        return d

    whole = drafter()
    whole.prefill_from_target_hidden(prompts[1:], hidden[1:],
                                     int(first[1].item()), None, greedy=True)
    both = drafter()
    both.prefill_from_target_hidden(prompts[:1], hidden[:1],
                                    int(first[0].item()), None, greedy=True)
    kv = both.make_cache()
    both.seed_chunk(prompts[1:, 1:6], hidden[1:, :5], kv)
    both.inject_rows(prompts[1:], hidden[1:, 5:], first[1:], None,
                     greedy=True, seed_kv=kv)
    assert both._cache[0].rows[1].offset == whole._cache[0].offset == 8
    assert int(both._seed_token[1].item()) == int(whole._seed_token[0].item())
    assert mx.allclose(both._seed_hidden[1:], whole._seed_hidden,
                       atol=2e-3).item()


def test_draft_ladder_sets_the_round_length(monkeypatch):
    """The seed's confidence picks the draft count from the ladder, the
    accept cap trims it after a short round, and a shorter round is a
    prefix of the fixed block (the same picks, cut short)."""
    args = _args()
    target = Qwen4ExpSpecLM(args)
    _randomize(target, seed=2)
    prompt = mx.random.randint(0, args.vocab_size, (1, 6))
    cache = target.make_cache()
    out = target(prompt, cache=cache, return_hidden=True)
    first = int(mx.argmax(out.logits[:, -1, :], axis=-1).item())

    class _Wrap(nn.Module):
        def __init__(self, lm):
            super().__init__()
            self.language_model = lm

    def drafted(ladder, conf=None, last_round=(), streak_cap="0"):
        monkeypatch.setenv("GMLX_Q4_MTP_LADDER", ladder)
        monkeypatch.setenv("GMLX_Q4_MTP_STREAK_CAP", streak_cap)
        drafter = Qwen4ExpMTPDrafter(Qwen4ExpMTPConfig(text=args, block_size=6))
        _randomize(drafter, seed=3)
        drafter.reset(_Wrap(target))
        drafter.prefill_from_target_hidden(
            prompt, out.hidden_states[-1], first, None, greedy=True)
        assert (drafter._seed_conf is not None) == bool(ladder != "0")
        if conf is not None:
            drafter._seed_conf = mx.array([conf], dtype=mx.float32)
        drafter._last_round = last_round
        draft = drafter.draft_block(first, out.hidden_states[-1][:, -1:], None, 6,
                                    None, greedy=True)
        mx.eval(draft)
        return drafter, draft

    _, fixed = drafted("0")
    assert fixed.shape == (1, 5)
    ladder = "0.9:5,0.5:3,0:1"
    # The confidence is the seed's argmax probability; a malformed ladder
    # keeps the default one.
    logits = mx.random.normal((2, 1, args.vocab_size)) * 4
    probs = mx.softmax(logits.astype(mx.float32), axis=-1).max(axis=-1).reshape(-1)
    assert mx.allclose(Qwen4ExpMTPDrafter._conf(logits), probs, atol=1e-6)
    drafter, _ = drafted(ladder)
    assert drafter._ladder == ((0.9, 5), (0.5, 3), (0.0, 1))
    drafter, _ = drafted("0.9:5;0.5:3")
    assert drafter._ladder == ((0.9, 5), (0.5, 3), (0.0, 1))
    drafter, sure = drafted(ladder, conf=0.95)
    assert sure.shape == (1, 5) and drafter._round_appended == 4
    assert mx.array_equal(sure, fixed)
    drafter, mid = drafted(ladder, conf=0.7)
    assert mid.shape == (1, 3) and drafter._round_appended == 2
    assert mx.array_equal(mid, fixed[:, :3])
    drafter, doubt = drafted(ladder, conf=0.2)
    assert doubt.shape == (1, 1) and drafter._round_appended == 0
    assert mx.array_equal(doubt, fixed[:, :1])
    # The streak cap holds the long step back after a rejection.
    _, capped = drafted(ladder, conf=0.95, last_round=(5, 1), streak_cap="3")
    assert capped.shape == (1, 3)
    _, uncapped = drafted(ladder, conf=0.95, last_round=(5, 5), streak_cap="3")
    assert uncapped.shape == (1, 5)
    _, first = drafted(ladder, conf=0.95, last_round=(), streak_cap="3")
    assert first.shape == (1, 5)
    # The accept after a short round trims nothing, records the round and
    # re-seeds with a confidence.
    verify_h = mx.random.normal((1, 2, args.hc_count, args.hidden_size))
    drafter.accept_verified_tokens(verify_h, doubt, 0, [7], None, greedy=True)
    assert drafter._cache[0].offset == 6 + 1
    assert drafter._last_round == (1, 0)
    assert drafter._seed_conf is not None


def test_a_qwen4_head_takes_the_two_draft_ladder(monkeypatch):
    from gmlx.models.qwen4_exp import mtp

    monkeypatch.delenv("GMLX_Q4_MTP_LADDER", raising=False)
    flash = Qwen4ExpMTPDrafter(Qwen4ExpMTPConfig(text=_args()))
    qwen4 = Qwen4ExpMTPDrafter(
        Qwen4ExpMTPConfig(text=_args(tokenizer_pre="qwen4")))
    assert flash._ladder == mtp.draft_ladder() == (
        (0.9, 5), (0.5, 3), (0.0, 1))
    assert qwen4._ladder == ((0.9, 3), (0.5, 2), (0.0, 1))


def test_default_block_follows_the_ladder(monkeypatch):
    from gmlx.models.qwen4_exp import mtp

    monkeypatch.delenv("GMLX_Q4_MTP_LADDER", raising=False)
    assert mtp.default_block_size() == mtp.BLOCK_LADDER
    monkeypatch.setenv("GMLX_Q4_MTP_LADDER", "0")
    assert mtp.default_block_size() == mtp.BLOCK_FIXED
    assert mtp.draft_ladder() == ()
    monkeypatch.setenv("GMLX_Q4_MTP_LADDER", "0:2,0.8:4")
    assert mtp.draft_ladder() == ((0.8, 4), (0.0, 2))
    assert mtp.default_block_size() == 5


class _Wrap(nn.Module):
    def __init__(self, lm):
        super().__init__()
        self.language_model = lm


def test_fused_eh_proj_matches_split_projections():
    """The llama.cpp sidecar joins fc_embedding and fc_hidden into one
    eh_proj over [enorm(e), hnorm(h)], embedding half first. With the same
    weights the two forms draft the same streams."""
    args = _args()
    target = Qwen4ExpSpecLM(args)
    _randomize(target, seed=2)
    split = Qwen4ExpMTPDrafter(Qwen4ExpMTPConfig(text=args))
    _randomize(split, seed=3)
    fused = Qwen4ExpMTPDrafter(Qwen4ExpMTPConfig(text=args, fused_eh_proj=True))
    weights = [(k, v) for k, v in nn.utils.tree_flatten(split.parameters())
               if not k.startswith("fc_")]
    weights.append(("eh_proj.weight", mx.concatenate(
        [split.fc_embedding.weight, split.fc_hidden.weight], axis=1)))
    fused.load_weights(weights, strict=True)
    for d in (split, fused):
        d.reset(_Wrap(target))
    mx.random.seed(4)
    tokens = mx.random.randint(0, args.vocab_size, (1, 3))
    hidden = mx.random.normal((1, 3, args.hc_count, args.hidden_size))
    want = split._forward(tokens, hidden, cache=split.make_cache())
    got = fused._forward(tokens, hidden, cache=fused.make_cache())
    mx.eval(want, got)
    assert mx.abs(got - want).max() < 1e-4


# Every tensor of unsloth's mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf, with
# the block index written as {n}.
_SIDECAR_TENSORS = (
    "attn_k", "attn_k_norm", "attn_output", "attn_q", "attn_q_norm", "attn_v",
    "ffn_down_exps", "ffn_down_shexp", "ffn_gate_exps", "ffn_gate_inp",
    "ffn_gate_inp_shexp", "ffn_gate_shexp", "ffn_up_exps", "ffn_up_shexp",
    "hc_attn_down", "hc_attn_inject", "hc_attn_norm", "hc_attn_up",
    "hc_ffn_down", "hc_ffn_inject", "hc_ffn_norm", "hc_ffn_up",
    "indexer.k_norm", "indexer.k_proj", "indexer.q_norm", "indexer.q_proj",
    "nextn.eh_proj", "nextn.enorm", "nextn.hc_head_down", "nextn.hc_head_norm",
    "nextn.hc_head_up", "nextn.hnorm",
)


def test_sidecar_remap_covers_the_fused_drafter_tree():
    from gmlx.load.wire import remap_mtp_arrays

    args = _args()
    n = args.num_hidden_layers
    arrays = {f"blk.{n}.{t}.weight": mx.zeros((4,)) for t in _SIDECAR_TENSORS}
    # The self-contained sidecar also carries these, and the drafter binds
    # the target's instead.
    arrays["token_embd.weight"] = mx.zeros((4,))
    arrays["output.weight"] = mx.zeros((4,))
    w, _, stats = remap_mtp_arrays(
        arrays, {}, "qwen4exp", first_mtp_block=n,
        n_head=args.num_attention_heads, n_head_kv=args.num_key_value_heads,
        nextn_map=QWEN4EXP_NEXTN_MAP)
    drafter = Qwen4ExpMTPDrafter(Qwen4ExpMTPConfig(text=args, fused_eh_proj=True))
    names = {k for k, _ in nn.utils.tree_flatten(drafter.parameters())}
    assert set(w) == names
    assert stats["skipped"] == 0


_DENSE_SIDECAR_TENSORS = tuple(
    t for t in _SIDECAR_TENSORS if "exps" not in t and "shexp" not in t
    and t != "ffn_gate_inp") + ("ffn_gate", "ffn_up", "ffn_down")


def test_a_dense_head_remap_covers_the_drafter_tree():
    """A dense Qwen4 head: one SiLU GLU at the head's own width."""
    from gmlx.load.wire import remap_mtp_arrays

    args = _args(num_experts=0, num_experts_per_tok=0,
                 intermediate_size=[48] * 4, mtp_intermediate_size=96)
    n = args.num_hidden_layers
    arrays = {f"blk.{n}.{t}.weight": mx.zeros((4,))
              for t in _DENSE_SIDECAR_TENSORS}
    w, _, stats = remap_mtp_arrays(
        arrays, {}, "qwen4exp", first_mtp_block=n,
        n_head=args.num_attention_heads, n_head_kv=args.num_key_value_heads,
        nextn_map=QWEN4EXP_NEXTN_MAP)
    drafter = Qwen4ExpMTPDrafter(Qwen4ExpMTPConfig(text=args, fused_eh_proj=True))
    params = dict(nn.utils.tree_flatten(drafter.parameters()))
    assert set(w) == set(params)
    assert stats["skipped"] == 0
    assert params["layers.0.mlp.up_proj.weight"].shape == (96, args.hidden_size)


def test_the_trunk_skips_the_heads_stream_mixer():
    """The head's own stream mixer loads with the drafter: a strict trunk
    load of a Qwen4 file skips it rather than failing."""
    from gmlx.load.remap import RemapDecision, parse_gguf_name

    for leaf in ("norm", "down", "up"):
        d = parse_gguf_name("qwen4exp", f"blk.40.nextn.hc_head_{leaf}.weight")
        assert d.kind == RemapDecision.KIND_SKIP, leaf


def test_the_drafter_keeps_a_cache_a_row():
    from gmlx.models.qwen4_exp.model import BatchQSAKVCache, QSAKVCache

    args = _args()
    drafter = Qwen4ExpMTPDrafter(Qwen4ExpMTPConfig(text=args))
    one = drafter.make_cache([0])
    assert len(one) == 1 and type(one[0]) is QSAKVCache
    two = drafter.make_cache([0, 0])
    assert type(two[0]) is BatchQSAKVCache and len(two[0].rows) == 2
    with pytest.raises(NotImplementedError):
        drafter.make_cache([0, 3])


def test_remap_strips_prefix_and_threads_codecs():
    arrays = {
        "mtp.fc_hidden.weight": mx.zeros((4, 4)),
        "mtp.layers.0.mlp.switch_mlp.down_proj.weight": mx.zeros((2, 8), dtype=mx.uint8),
        "mtp.layers.0.mlp.switch_mlp.down_proj.scales": mx.zeros((1,), dtype=mx.uint8),
        "stray.weight": mx.zeros((1,)),
    }
    kq = {"mtp.layers.0.mlp.switch_mlp.down_proj.weight": "q8_0"}
    w, codecs, stats = remap_qwen4exp_mtp_arrays(arrays, kq)
    assert stats == {"mapped": 2, "kquant": 1, "skipped": 1}
    assert set(w) == {"fc_hidden.weight", "layers.0.mlp.switch_mlp.down_proj.weight",
                      "layers.0.mlp.switch_mlp.down_proj.scales"}
    assert codecs == {"layers.0.mlp.switch_mlp.down_proj.weight": "q8_0"}
    assert MTP_ARCH == "qwen4exp-mtp"


def test_arch_table_and_loader_rows():
    import gmlx.load.arch_table as arch_table
    from gmlx.load.mtp_target import _MTP_TARGET_HOOKS_BY_TYPE, _mtp_target_classes
    from gmlx.spec.mtp_load import _assistant_kind

    assert arch_table.drafter_arches("qwen4_exp") == (
        MTP_ARCH, "qwen4exp", "dflash")
    assert arch_table.drafter_serves(MTP_ARCH, "qwen4exp") is True
    assert arch_table.drafter_serves("qwen4exp", "qwen4exp") is True
    cls, build = _mtp_target_classes("qwen4_exp")
    assert cls is Qwen4ExpSpecLM
    for hook in _MTP_TARGET_HOOKS_BY_TYPE["qwen4_exp"]:
        assert hasattr(cls, hook), hook
    assert _assistant_kind("qwen4_exp", "/nonexistent.gguf") == "qwen4exp"
    lm = build(dict(synthesize_config(_qwen4exp_meta(True, True), _QWEN4EXP_SHAPES)))
    assert isinstance(lm, Model)


def test_default_lora_keys_train_through_the_hyper_connection_inject():
    """gmlx train wraps every Linear, the hyper-connection inject included,
    and the inject kernel reads a weight the wrapper does not have."""
    from mlx.utils import tree_flatten

    from gmlx.tune.indices import install_index_stop_gradient
    from gmlx.tune.lora import prepare_lora_student

    m = Model(_args())
    _randomize(m)
    prepare_lora_student(m, rank=4, scale=2.0, keys=None)
    m.train()
    restore = install_index_stop_gradient()
    try:
        ids = mx.array([[i % 30 + 1 for i in range(16)]])
        loss, g = nn.value_and_grad(m, lambda m, t: m(t).astype(mx.float32).sum())(m, ids)
        mx.eval(loss, g)
    finally:
        restore()
    assert any("inject.lora_a" in k for k, _ in tree_flatten(g))


@pytest.mark.parametrize("word", ["0", "off", "false", "no", ""])
def test_a_word_that_turns_off_one_verify_switch_turns_off_the_other(
        monkeypatch, word):
    # GMLX_SPEC_VERIFY_BOUND and GMLX_Q4_VERIFY_FUSED_WHOLE read the same
    # words, so the pair set to one word is off on both, never a bound
    # verify with split records.
    import mlx_kquant as kq

    import gmlx.models.qwen4_exp.model as q4
    from gmlx.models.qwen4_exp import verify_bound as vb

    monkeypatch.setattr(vb, "_kq_mod", [kq])
    monkeypatch.setenv("GMLX_SPEC_VERIFY_BOUND", word)
    monkeypatch.setenv("GMLX_Q4_VERIFY_FUSED_WHOLE", word)
    monkeypatch.setattr(vb, "_MODE", vb._read_mode())
    monkeypatch.setattr(q4, "_FUSED_WHOLE", None)
    assert (vb.on(), q4._fused_whole()) == (False, False)


def test_the_whole_forms_follow_a_bound_verify_kq_can_run(monkeypatch):
    # The bound verify is on by default and takes the whole forms with it.
    # A kq without bound sessions (the release before them) runs neither:
    # its verifies keep the split records.
    import mlx_kquant as kq

    import gmlx.models.qwen4_exp.model as q4
    from gmlx.models.qwen4_exp import verify_bound as vb

    monkeypatch.delenv("GMLX_Q4_VERIFY_FUSED_WHOLE", raising=False)
    monkeypatch.setattr(vb, "_MODE", 1)
    seen = {}
    for name, mod in (("with sessions", kq), ("without", False)):
        monkeypatch.setattr(vb, "_kq_mod", [mod])
        monkeypatch.setattr(q4, "_FUSED_WHOLE", None)
        seen[name] = q4._fused_whole()
    assert seen == {"with sessions": True, "without": False}


def _lora_every_layer(lm):
    """A LoRA on a linear of every layer, as an adapter install leaves the
    model (its recorded verify graphs dropped)."""
    from gmlx.load.modules import LoRAKQuantLinear
    from gmlx.models.qwen4_exp.model import invalidate_verify_compile

    mx.random.seed(7)
    for layer in lm.model.layers:
        name, m = next((n, m) for n, m in layer.named_modules()
                       if n and type(m) is nn.Linear)
        *path, key = name.split(".")
        parent = layer
        for p in path:
            parent = parent[int(p)] if isinstance(parent, list) else parent[p]
        out_d, in_d = m.weight.shape
        parent[key] = LoRAKQuantLinear(
            m, mx.random.normal((4, in_d)) * 0.01,
            mx.random.normal((out_d, 4)) * 0.01, 0.5)
    invalidate_verify_compile()


def test_an_adapter_installed_after_verifies_stops_their_sessions(monkeypatch):
    # A verify asks for a bound session only while a layer of the model
    # makes records, which a LoRA on every layer stops. The model answered
    # before the install; the install bumps the epoch, so the verifies after
    # it ask for none. The session is counted, not opened: any device or kq.
    import mlx_kquant as kq

    import gmlx.models.qwen4_exp.model as q4
    from gmlx.models.qwen4_exp import verify_bound as vb

    monkeypatch.setattr(q4, "_VERIFY_EPOCH", q4._VERIFY_EPOCH)
    monkeypatch.setattr(q4, "_VERIFY_FUSED", True)
    monkeypatch.setattr(q4, "_VERIFY_BLOCKED", False)
    monkeypatch.setattr(vb, "_MODE", 1)
    monkeypatch.setattr(vb, "_kq_mod", [kq])
    asked: list = []
    monkeypatch.setattr(vb, "begin", asked.append)
    args = _args()
    lm = Qwen4ExpSpecLM(args)
    _randomize(lm)
    mx.random.seed(1)
    cache = lm.make_cache()
    mx.eval(lm(mx.random.randint(0, args.vocab_size, (1, 6)), cache=cache).logits)

    def verifies(n):
        for _ in range(n):
            block = mx.random.randint(0, args.vocab_size, (1, 4))
            hidden, _, sink = lm.speculative_verify_hidden(block, cache)
            lm.rollback_speculative_cache(cache, sink, 1, 4)
            mx.eval(hidden)
        return len(asked)

    before = verifies(2)
    _lora_every_layer(lm)
    assert (before, verifies(2) - before) == (2, 0)


def test_qwen4_mtp_head_skip_and_fast_conf(monkeypatch):
    """Head-row skipping drops unused 128-token blocks while keeping exact
    argmax remapping, invalidates when a token lands in the skipped range,
    and fast _conf matches float32 softmax max."""
    args = _args()
    args.vocab_size = 512
    target = Qwen4ExpSpecLM(args)
    _randomize(target, seed=11)
    drafter = Qwen4ExpMTPDrafter(Qwen4ExpMTPConfig(text=args, block_size=3))
    _randomize(drafter, seed=12)

    class _Wrap(nn.Module):
        def __init__(self, lm):
            super().__init__()
            self.language_model = lm

    drafter.reset(_Wrap(target))
    # Prompt tokens all in block 0 ([0..127]): blocks 1..3 ([128..512)) skipped.
    prompt = mx.array([[1, 5, 17, 42]], dtype=mx.int32)
    drafter._init_occ(drafter._cache[0], prompt)
    skip = drafter._head_skip()
    assert skip == (128, 512), skip

    # Fast _conf matches reference softmax max.
    logits = mx.random.normal((2, 1, 512)).astype(mx.bfloat16)
    got_conf = drafter._conf(logits)
    ref_lp = logits.astype(mx.float32)
    ref_conf = mx.exp((ref_lp - mx.logsumexp(ref_lp, axis=-1, keepdims=True)).max(axis=-1)).reshape(-1)
    mx.eval(got_conf, ref_conf)
    assert mx.allclose(got_conf, ref_conf, atol=1e-6).item()

    # Seeing a token in [128..255] invalidates the cached skip.
    drafter._note_occ(drafter._cache[0], [200])
    skip2 = drafter._head_skip()
    assert skip2 == (256, 512), skip2

    # Remap restores full vocab IDs past lo.
    lo, hi = skip2
    toks = mx.array([[10, 255, 256]], dtype=mx.int32)
    remapped = drafter._remap_skip(toks, (lo, hi))
    mx.eval(remapped)
    assert remapped.tolist() == [[10, 255, 512]]
