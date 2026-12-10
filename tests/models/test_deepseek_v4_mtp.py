"""DeepSeek-V4-Flash MTP: drafter/SpecLM unit tests + tiny greedy-identity A/B.

The losslessness contract is drafter-independent (the verify walk emits the
target's own tokens), so the gates that matter are the CACHE paths:

- all-reject rounds: every round rolls back the verify write (2- or 3-wide;
  S=2/S=3), exercising the rotating-cache one-update undo log (the
  sliding-window caches rotate from the first decode step at prompt >
  window) and the DS4PoolingCache remainder/undo trim across its full 4-round
  phase cycle -- including trims whose confirmed-prefix replay re-completes
  a pool window (S=3 only);
- all-accept rounds (oracle drafter): no rollback -- every verify token stays
  in the cache, gating the accept path's cache state. The S=3 oracle also
  gates the draft-time rollout's snapshot/restore (a leaked rollout KV entry
  would desync the head from round 2 on).

All must be token-identical to a plain greedy decode over the SAME prefill
chunking (the V4 graph is numerically path-dependent between chunked and
single-shot prefill, so the A/B shares it).
"""

import mlx.core as mx
import mlx.utils as mu
import pytest

import gmlx.models.deepseek_v4.model as v4
from gmlx.load.config_synth import synthesize_config
from gmlx.models.deepseek_v4.mtp import (
    DeepseekV4MTPConfig,
    DeepseekV4MTPDrafter,
    DeepseekV4SpecLM,
)

from test_config_synth import _DEEPSEEK4_SHAPES, _deepseek4_meta

PREFILL_CHUNK = 8
N_GEN = 24


def _tiny_config() -> dict:
    v4.ensure_registered()
    return synthesize_config(_deepseek4_meta(), tensor_shapes=_DEEPSEEK4_SHAPES)


def _randomize_zero_params(mod) -> None:
    """Give zero-initialized params (router, sinks, hc tables) small random
    values so routing and logits aren't degenerate ties."""
    new = []
    for k, val in mu.tree_flatten(mod.parameters()):
        if (
            val.dtype in (mx.float32, mx.bfloat16, mx.float16)
            and float(mx.abs(val).sum()) == 0.0
        ):
            new.append((k, mx.random.normal(val.shape).astype(val.dtype) * 0.02))
        else:
            new.append((k, val))
    mod.update(mu.tree_unflatten(new))
    mx.eval(mod.parameters())


def _build_target(cfg):
    from gmlx.load.mtp_target import MTPTextTarget

    lm = DeepseekV4SpecLM(v4.ModelArgs.from_dict(cfg))
    mx.eval(lm.parameters())
    _randomize_zero_params(lm)
    return MTPTextTarget(lm, cfg), lm


def _build_drafter(cfg, cls=DeepseekV4MTPDrafter, block_size=2, **kw):
    args = v4.ModelArgs.from_dict(cfg)
    # __post_init__ truncates; the MTP layer's ratio is appended post-init,
    # exactly as mtp_load._load_deepseek4_mtp_drafter does.
    args.compress_ratios = list(args.compress_ratios) + [0]
    drafter = cls(DeepseekV4MTPConfig(text=args, block_size=block_size), **kw)
    # Pin the rollout confidence gates off so ambient GMLX_MTP_S3_TAU /
    # S4_TAU cannot flip draft widths under deterministic expectations; the
    # gated path has its own dedicated test.
    drafter._rollout_tau = 0.0
    drafter._rollout_tau2 = 0.0
    mx.eval(drafter.parameters())
    _randomize_zero_params(drafter)
    return drafter


def _greedy_reference(lm, prompt, n_gen):
    cache = lm.make_cache()
    i = 0
    while i < prompt.shape[1]:
        logits = lm(prompt[:, i : i + PREFILL_CHUNK], cache=cache).logits
        i += PREFILL_CHUNK
    tok = int(mx.argmax(logits[0, -1]).item())
    out = [tok]
    for _ in range(n_gen - 1):
        logits = lm(mx.array([[tok]], dtype=mx.int32), cache=cache).logits
        tok = int(mx.argmax(logits[0, -1]).item())
        out.append(tok)
    return out


def _spec_decode(target, lm, drafter, prompt, n_gen, block=2):
    from gmlx.spec.speculative import stream_speculative

    drafter.reset(target)
    return list(
        stream_speculative(
            target,
            drafter,
            prompt,
            prompt_cache=lm.make_cache(),
            max_tokens=n_gen,
            sampler=None,
            draft_block_size=block,
            prefill_chunk=PREFILL_CHUNK,
        )
    )


class _OracleDrafter(DeepseekV4MTPDrafter):
    """Drafts a known continuation -> every draft accepted (no rollback)."""

    def __init__(self, config, script=None):
        super().__init__(config)
        self._script = script or []
        self._pos = 0

    def reset(self, target_model, left_padding=None):
        out = super().reset(target_model, left_padding)
        self._pos = 1  # position 0 is the engine-sampled first token
        return out

    def draft_block(self, last_bonus, hidden, cache, block_size, sampler,
                    token_dtype=mx.int32, greedy=False):
        tok = super().draft_block(
            last_bonus, hidden, cache, block_size, sampler, token_dtype, greedy
        )
        n = int(tok.shape[1])
        window = self._script[self._pos : self._pos + n]
        if len(window) == n:
            tok = mx.array([[int(t) for t in window]], dtype=token_dtype)
        return tok

    def accept_verified_tokens(self, verify_hidden, draft_tokens, accepted,
                               new_tokens, sampler, token_dtype=mx.int32,
                               greedy=False):
        self._pos += int(accepted) + 1
        super().accept_verified_tokens(
            verify_hidden, draft_tokens, accepted, new_tokens, sampler,
            token_dtype, greedy,
        )


@pytest.mark.parametrize("block", [2, 3, 4])
def test_mtp_greedy_identity_reject_path(block):
    mx.random.seed(7)
    cfg = _tiny_config()
    target, lm = _build_target(cfg)
    drafter = _build_drafter(cfg, block_size=block)
    # Prompt > sliding_window so the rotating caches rotate from the first
    # decode round; 41 % 4 != 0 so the DS4PoolingCache remainder cycles through
    # the window-completion undo phase (at block 3 the 3-wide verify also
    # hits trims whose confirmed replay re-completes a window).
    prompt = mx.random.randint(0, cfg["vocab_size"], (1, 41)).astype(mx.int32)

    ref = _greedy_reference(lm, prompt, N_GEN)
    spec = _spec_decode(target, lm, drafter, prompt, N_GEN, block=block)

    assert spec == ref
    accepts = list(drafter.accept_lens)
    # A random drafter against a random target: rejections must dominate, so
    # the rollback path is genuinely exercised.
    assert any(a == 0 for a in accepts)


@pytest.mark.parametrize("block", [2, 3, 4])
def test_mtp_greedy_identity_accept_path(block):
    mx.random.seed(7)
    cfg = _tiny_config()
    target, lm = _build_target(cfg)
    prompt = mx.random.randint(0, cfg["vocab_size"], (1, 41)).astype(mx.int32)

    ref = _greedy_reference(lm, prompt, N_GEN)
    oracle = _build_drafter(cfg, cls=_OracleDrafter, block_size=block)
    oracle._script = ref
    spec = _spec_decode(target, lm, oracle, prompt, N_GEN, block=block)

    assert spec == ref
    accepts = list(oracle.accept_lens)
    full = block - 1
    assert sum(1 for a in accepts if a == full) >= len(accepts) - 1, (
        "oracle drafts must (near-)all be accepted (accept-path gate; the "
        "final round may be budget-clamped below the full draft width)"
    )


def test_rotating_undo_replay_is_bit_identical():
    # Cache-level gate for the one-update undo log: a rotated cache takes an
    # armed S=2 update, trims 1, and must equal a control cache that saw the
    # same stream with only the confirmed token.
    from gmlx.cache.kv_cache import RotatingKVCache, set_undo_armed

    mx.random.seed(3)

    def feed(cache, arrs):
        for a in arrs:
            cache.update_and_fetch(a, mx.zeros(a.shape[:2] + (a.shape[2], 0)))

    stream = [mx.random.normal((1, 1, 1, 4)) for _ in range(20)]
    confirmed = mx.random.normal((1, 1, 1, 4))
    rejected = mx.random.normal((1, 1, 1, 4))

    test_cache = RotatingKVCache(max_size=8)
    feed(test_cache, stream)
    assert test_cache._mtp_undo is None
    set_undo_armed(True)
    try:
        test_cache.update_and_fetch(
            mx.concatenate([confirmed, rejected], axis=2), mx.zeros((1, 1, 2, 0))
        )
    finally:
        set_undo_armed(False)
    assert test_cache.is_trimmable()
    assert test_cache.trim(1) == 1

    control = RotatingKVCache(max_size=8)
    feed(control, stream + [confirmed])

    assert control.offset == test_cache.offset
    assert control._idx == test_cache._idx
    assert mx.array_equal(control.keys, test_cache.keys)


def test_rotating_undo_unarmed_update_not_trimmable():
    from gmlx.cache.kv_cache import RotatingKVCache

    cache = RotatingKVCache(max_size=4)
    for _ in range(6):
        cache.update_and_fetch(mx.zeros((1, 1, 1, 4)), mx.zeros((1, 1, 1, 0)))
    # Rotated + unarmed S=2 update: stock semantics -- no phantom
    # trimmability, and trim is the stock trim.
    cache.update_and_fetch(mx.zeros((1, 1, 2, 4)), mx.zeros((1, 1, 2, 0)))
    assert not cache.is_trimmable()
    assert cache.trim(1) == 1
    assert cache.offset == 7


def test_pooling_cache_trim_through_completed_window():
    # trim(1) when the rejected token completed a pool window must restore
    # the pre-update state and replay the confirmed token exactly.
    from gmlx.models.deepseek_v4.cache import DS4PoolingCache

    mx.random.seed(5)
    ratio = 4
    tokens = [mx.random.normal((1, 1, 8)) for _ in range(3)]
    confirmed = mx.random.normal((1, 1, 8))
    rejected = mx.random.normal((1, 1, 8))
    gates = [mx.random.normal((1, 1, 2)) for _ in range(5)]

    test_cache = DS4PoolingCache(ratio)
    for t, g in zip(tokens, gates[:3]):
        test_cache.accumulate_windows(t, g, 0)
    # S=2 verify-sized update completes the window (3 + 2 crosses ratio 4).
    r_kv, _, _ = test_cache.accumulate_windows(
        mx.concatenate([confirmed, rejected], axis=1),
        mx.concatenate([gates[3], gates[4]], axis=1),
        0,
    )
    # window emitted (would be poisoned); ratio-4 prepends the lookback rows
    assert r_kv.shape[1] == 2 * ratio
    assert test_cache.is_trimmable()
    assert test_cache.trim(1) == 1

    control = DS4PoolingCache(ratio)
    for t, g in zip(tokens + [confirmed], gates[:4]):
        control.accumulate_windows(t, g, 0)

    assert control.remainder == test_cache.remainder
    assert mx.array_equal(
        control.buf_kv[:, : control.remainder],
        test_cache.buf_kv[:, : test_cache.remainder],
    )
    assert (control.pooled is None) == (test_cache.pooled is None)


@pytest.mark.parametrize("block", [3, 4])
def test_mtp_greedy_identity_gated_rollout(block):
    # Confidence-gated rounds draft fewer tokens than requested; the
    # engine must rebind bs to the actual width or rollback trims valid
    # tokens (the exact corruption an impossible tau forces every round).
    mx.random.seed(7)
    cfg = _tiny_config()
    target, lm = _build_target(cfg)
    drafter = _build_drafter(cfg, block_size=block)
    drafter._rollout_tau = 2.0  # gate always fires -> 1 draft per round
    prompt = mx.random.randint(0, cfg["vocab_size"], (1, 41)).astype(mx.int32)

    ref = _greedy_reference(lm, prompt, N_GEN)
    spec = _spec_decode(target, lm, drafter, prompt, N_GEN, block=block)

    assert spec == ref
    assert all(d == 1 for d in drafter.draft_lens), (
        "every round must have gated down to the single seed draft"
    )


def test_rotating_undo_replay_3wide():
    # S=3 rounds write 3-wide verifies; trim(1) and trim(2) on a rotated
    # cache must each equal a control that saw only the confirmed prefix.
    from gmlx.cache.kv_cache import RotatingKVCache, set_undo_armed

    mx.random.seed(11)

    def feed(cache, arrs):
        for a in arrs:
            cache.update_and_fetch(a, mx.zeros(a.shape[:2] + (a.shape[2], 0)))

    stream = [mx.random.normal((1, 1, 1, 4)) for _ in range(20)]
    c0, c1, rej = (mx.random.normal((1, 1, 1, 4)) for _ in range(3))

    for n_trim, confirmed in ((1, [c0, c1]), (2, [c0])):
        test_cache = RotatingKVCache(max_size=8)
        feed(test_cache, stream)
        set_undo_armed(True)
        try:
            test_cache.update_and_fetch(
                mx.concatenate([c0, c1, rej], axis=2), mx.zeros((1, 1, 3, 0))
            )
        finally:
            set_undo_armed(False)
        assert test_cache.is_trimmable()
        assert test_cache.trim(n_trim) == n_trim

        control = RotatingKVCache(max_size=8)
        feed(control, stream)
        if len(confirmed) == 2:
            # trim(1)'s replay is a 2-wide concat update; mirror it.
            control.update_and_fetch(
                mx.concatenate(confirmed, axis=2), mx.zeros((1, 1, 2, 0))
            )
        else:
            feed(control, confirmed)

        assert control.offset == test_cache.offset
        assert control._idx == test_cache._idx
        assert mx.array_equal(control.keys, test_cache.keys)


def _stock_rotating_bodies(monkeypatch, cls):
    """Put the stock mlx-vlm bodies of the methods the undo log changes on
    the owned class ``cls``."""
    from stock_twin import stock_method

    for name in ("update_and_fetch", "is_trimmable", "trim"):
        monkeypatch.setattr(cls, name, stock_method(cls, name))


@pytest.mark.parametrize("body", ["owned", "stock"])
@pytest.mark.parametrize("n_trim", [1, 2, 3])
def test_batch_rotating_undo_replay_matches_control(monkeypatch, body, n_trim):
    # A batch whose sliding window is full: the update changes the offset
    # and left_padding arrays in place, so trim must restore their values
    # from before the verify write, then replay the confirmed prefix. The
    # stock bodies have no undo log: the full window is not trimmable.
    from gmlx.cache.kv_cache import BatchRotatingKVCache as cls
    from gmlx.cache.kv_cache import set_undo_armed

    if body == "stock":
        _stock_rotating_bodies(monkeypatch, cls)
    mx.random.seed(29)
    stream = [mx.random.normal((2, 1, 1, 4)) for _ in range(12)]
    block = mx.random.normal((2, 1, 3, 4))
    k = 3 - n_trim

    def feed(cache, arrs):
        for a in arrs:
            cache.update_and_fetch(a, a)

    test_cache = cls(max_size=8, left_padding=[2, 0])
    feed(test_cache, stream)
    set_undo_armed(True)
    try:
        test_cache.update_and_fetch(block, block)
    finally:
        set_undo_armed(False)
    if body == "stock":
        assert not test_cache.is_trimmable()
        return
    assert test_cache.is_trimmable()
    assert test_cache.trim(n_trim) == n_trim

    control = cls(max_size=8, left_padding=[2, 0])
    feed(control, stream)
    if k:
        feed(control, [block[..., :k, :]])

    where = f"trim({n_trim})"
    assert test_cache.offset.tolist() == control.offset.tolist(), where
    assert (test_cache.left_padding.tolist()
            == control.left_padding.tolist()), where
    assert test_cache._offset == control._offset, where
    assert test_cache._idx == control._idx, where
    assert test_cache.rotated == control.rotated, where
    assert mx.array_equal(test_cache.keys, control.keys), where


def _pool_px(r_kv, ratio):
    """Deterministic stand-in for the compressor: mean over each window."""
    B, usable, D = r_kv.shape
    return r_kv.reshape(B, usable // ratio, ratio, D).mean(axis=2)


def test_pooling_cache_trim_window_recompletion():
    # S=3 trims whose confirmed-prefix replay RE-completes a pool window:
    # the pooled row must come back from the post-append stash (the
    # compressor inputs are gone), bit-identical to a control that only
    # ever saw the confirmed tokens.
    from gmlx.models.deepseek_v4.cache import DS4PoolingCache

    mx.random.seed(13)
    ratio = 4
    D, G = 8, 2

    def run(pre_count, n_trim):
        pre = [mx.random.normal((1, 1, D)) for _ in range(pre_count)]
        pre_g = [mx.random.normal((1, 1, G)) for _ in range(pre_count)]
        upd = mx.random.normal((1, 3, D))
        upd_g = mx.random.normal((1, 3, G))

        test_cache = DS4PoolingCache(ratio)
        for t, g in zip(pre, pre_g):
            r_kv, _, _ = test_cache.accumulate_windows(t, g, 0)
            assert r_kv.shape[1] == 0
        r_kv, _, _ = test_cache.accumulate_windows(upd, upd_g, 0)
        if r_kv.shape[1] > 0:
            test_cache.update_and_fetch(_pool_px(r_kv, ratio))
        assert test_cache._can_trim(n_trim)
        assert test_cache.trim(n_trim) == n_trim

        control = DS4PoolingCache(ratio)
        k = 3 - n_trim
        for i in range(pre_count + k):
            t = pre[i] if i < pre_count else upd[:, i - pre_count : i - pre_count + 1]
            g = (
                pre_g[i]
                if i < pre_count
                else upd_g[:, i - pre_count : i - pre_count + 1]
            )
            r_kv, _, _ = control.accumulate_windows(t, g, 0)
            if r_kv.shape[1] > 0:
                control.update_and_fetch(_pool_px(r_kv, ratio))

        assert control.remainder == test_cache.remainder
        if control.remainder > 0:
            assert mx.array_equal(
                control.buf_kv[:, : control.remainder],
                test_cache.buf_kv[:, : test_cache.remainder],
            )
        if control.pooled is None:
            assert test_cache.pooled is None or test_cache.pooled.shape[1] == 0
        else:
            assert mx.array_equal(control.pooled, test_cache.pooled)

    # rem 2 + 3-wide (window completes): trim(1) replay re-completes it
    # (total 4), trim(2) replay stays in the buffer (total 3).
    run(2, 1)
    run(2, 2)
    # rem 3 + 3-wide: both trims re-complete a window (total 5 / 4) --
    # refused outright before the post-append pooled stash existed.
    run(3, 1)
    run(3, 2)


def _pool_feed(cache, kv, gate, lookback):
    """One update through the cache and the compressor stand-in, which
    drops the prepended lookback window's row as the real one does."""
    r_kv, _, _ = cache.accumulate_windows(kv, gate, 0)
    if lookback and r_kv.shape[1]:
        r_kv = r_kv[:, cache.ratio:]
    if r_kv.shape[1]:
        cache.update_and_fetch(_pool_px(r_kv, cache.ratio))


def _pool_view(cache):
    """Everything a read of the cache or its next update depends on."""
    rem, plen = cache.remainder, cache._plen
    view = [rem, plen]
    if plen:
        view.append(cache.pooled_rows)
    if rem:
        view += [cache.buf_kv[:, :rem], cache.buf_gate[:, :rem]]
    if cache._prev_kv is not None:
        view += [cache._prev_kv, cache._prev_gate]
    return view


def _same(a, b):
    return len(a) == len(b) and all(
        x == y if isinstance(x, int) else
        (x.shape == y.shape and mx.array_equal(x, y).item())
        for x, y in zip(a, b))


@pytest.mark.parametrize("lookback", [True, False])
@pytest.mark.parametrize("width", [2, 3, 6])
def test_pooling_cache_trims_of_one_update_add_up(lookback, width):
    # A speculative rollback, then a second one to a shorter prefix (a stop
    # inside the block after the rows were trimmed to the walk's count): the
    # two trims land where one trim of their sum lands, and where a cache
    # fed only the kept rows stands, at every remainder before the update.
    # A second trim past what the first left in the buffer took the undo
    # log the first had consumed, and was refused.
    from gmlx.models.deepseek_v4.cache import DS4PoolingCache

    ratio, D, G = 4, 8, 2
    mx.random.seed(23)
    for pre_count in range(2 * ratio):
        pre = mx.random.normal((1, pre_count, D))
        pre_g = mx.random.normal((1, pre_count, G))
        upd = mx.random.normal((1, width, D))
        upd_g = mx.random.normal((1, width, G))
        after = mx.random.normal((1, 5, D))
        after_g = mx.random.normal((1, 5, G))

        def fed(rows):
            c = DS4PoolingCache(ratio, lookback=lookback)
            for i in range(pre_count):
                _pool_feed(c, pre[:, i:i + 1], pre_g[:, i:i + 1], lookback)
            if rows:
                _pool_feed(c, upd[:, :rows], upd_g[:, :rows], lookback)
            return c

        for first in range(width):
            for second in range(1, width - first):
                kept = width - first - second
                where = (f"pre {pre_count} width {width} trims {first} then "
                         f"{second}")
                twice = fed(width)
                assert twice._can_trim(first), where
                assert twice.trim(first) == first, where
                assert twice._can_trim(second), where
                assert twice.trim(second) == second, where
                once = fed(width)
                assert once.trim(first + second) == first + second, where
                control = DS4PoolingCache(ratio, lookback=lookback)
                for i in range(pre_count):
                    _pool_feed(control, pre[:, i:i + 1], pre_g[:, i:i + 1],
                               lookback)
                for i in range(kept):
                    _pool_feed(control, upd[:, i:i + 1], upd_g[:, i:i + 1],
                               lookback)
                assert _same(_pool_view(twice), _pool_view(once)), where
                assert _same(_pool_view(twice), _pool_view(control)), where
                # The next verify lands on the same state: rows the trims
                # left above the watermark are never read.
                for c in (twice, control):
                    _pool_feed(c, after, after_g, lookback)
                assert _same(_pool_view(twice), _pool_view(control)), where


def test_draft_block_s3_rollout_restores_drafter_kv():
    # The block-3 rollout forward must leave no trace in the drafter KV:
    # the accept hook re-writes the position teacher-forced next round.
    mx.random.seed(17)
    cfg = _tiny_config()
    target, lm = _build_target(cfg)
    drafter = _build_drafter(cfg, block_size=3)
    drafter.reset(target)

    prompt = mx.random.randint(0, cfg["vocab_size"], (1, 12)).astype(mx.int32)
    cache = lm.make_cache()
    out = lm(prompt, cache=cache, return_hidden=True)
    hidden = out.hidden_states[-1]
    bonus = int(mx.argmax(out.logits[0, -1]).item())
    drafter.prefill_from_target_hidden(
        prompt, hidden, bonus, None, greedy=True
    )

    c0 = drafter._cache[0]
    keys0, values0 = c0.keys + 0, c0.values + 0
    offset0, idx0 = c0.offset, c0._idx

    toks = drafter.draft_block(None, None, None, 3, None, greedy=True)
    assert toks.shape == (1, 2)
    assert c0.offset == offset0
    assert c0._idx == idx0
    assert mx.array_equal(c0.keys, keys0)
    assert mx.array_equal(c0.values, values0)

    # Seed consumed: a second draft without an accept must fail loudly.
    with pytest.raises(RuntimeError, match="without a seed"):
        drafter.draft_block(None, None, None, 3, None, greedy=True)


def test_gemv_row_fusion_greedy_identity():
    # Row-concat fusion serves wq_a/wkv and compressor wkv/wgate from single
    # dispatches; each output row is an independent dot product, so a greedy
    # decode must be unchanged after install.
    mx.random.seed(7)
    cfg = _tiny_config()
    _target, lm = _build_target(cfg)
    prompt = mx.random.randint(0, cfg["vocab_size"], (1, 41)).astype(mx.int32)
    ref = _greedy_reference(lm, prompt, N_GEN)

    n = v4.install_gemv_row_fusion(lm)
    assert n > 0
    fused = _greedy_reference(lm, prompt, N_GEN)
    assert fused == ref


def test_default_drafter_block_size_is_4():
    cfg = _tiny_config()
    args = v4.ModelArgs.from_dict(cfg)
    args.compress_ratios = list(args.compress_ratios) + [0]
    assert DeepseekV4MTPConfig(text=args).block_size == 4


def test_speclm_hooks_match_loader_contract():
    from gmlx.load.mtp_target import _MTP_TARGET_HOOKS_BY_TYPE

    hooks = _MTP_TARGET_HOOKS_BY_TYPE["deepseek_v4"]
    for hook in hooks:
        assert hasattr(DeepseekV4SpecLM, hook), hook


def test_drafter_validates_and_rejects_batch():
    from gmlx.spec.drafter_protocol import validate_drafter

    cfg = _tiny_config()
    target, _lm = _build_target(cfg)
    drafter = _build_drafter(cfg)
    drafter.reset(target)
    validate_drafter(drafter)
    assert drafter.requires_owned_engine
    assert drafter.config.block_size == 2
    with pytest.raises(NotImplementedError):
        drafter.reset(target, left_padding=[0, 0])


def test_drafter_requires_extended_compress_ratios():
    cfg = _tiny_config()
    args = v4.ModelArgs.from_dict(cfg)  # post-init truncated, NOT extended
    with pytest.raises(ValueError, match="compress_ratios"):
        DeepseekV4MTPDrafter(DeepseekV4MTPConfig(text=args, block_size=2))


def test_mtp_remap_covers_closed_tensor_set():
    from mlx.utils import tree_flatten

    from gmlx.spec.mtp_load import (
        _DEEPSEEK4_MTP_MAP,
        _DEEPSEEK4_MTP_RAW,
        remap_deepseek4_mtp_arrays,
    )

    cfg = _tiny_config()
    drafter = _build_drafter(cfg)
    params = {k for k, _ in tree_flatten(drafter.parameters())}

    o_groups, o_lora = cfg["o_groups"], cfg["o_lora_rank"]
    arrays: dict = {}
    kquant_meta: dict = {}
    for base in _DEEPSEEK4_MTP_MAP:
        name = f"mtp.0.{base}.weight"
        if base == "attn_output_a":
            arrays[name] = mx.zeros((o_groups * o_lora, 8), dtype=mx.uint8)
            arrays[f"mtp.0.{base}.scales"] = mx.zeros(
                (o_groups * o_lora, 2), dtype=mx.uint8
            )
            kquant_meta[name] = "q8_0"
        else:
            arrays[name] = mx.zeros((4, 4))
    for base in _DEEPSEEK4_MTP_RAW:
        suffix = "" if base.endswith(".bias") else ".weight"
        arrays[f"mtp.0.{base}{suffix}"] = mx.zeros((4,))

    weights, meta, stats = remap_deepseek4_mtp_arrays(
        arrays, kquant_meta, o_groups=o_groups, o_lora_rank=o_lora
    )
    assert stats["mapped"] == len(_DEEPSEEK4_MTP_MAP) + len(_DEEPSEEK4_MTP_RAW)
    # Every remap target is a real drafter parameter.
    for key in weights:
        if key.endswith(".scales"):
            continue
        assert key in params, key
    # The wo_a reshape hit wire bytes and planar scales alike.
    assert weights["block.attn.wo_a.weight"].shape == (o_groups, o_lora, 8)
    assert weights["block.attn.wo_a.scales"].shape == (o_groups, o_lora, 2)
    assert meta["block.attn.wo_a.weight"] == "q8_0"

    # Inline-scales codecs (q8_0 in the real MTP GGUF) ship a size-1 .scales
    # placeholder; it must pass through un-reshaped (sanitize's ndim guard).
    w2, _, _ = remap_deepseek4_mtp_arrays(
        {
            "mtp.0.attn_output_a.weight": mx.zeros(
                (o_groups * o_lora, 8), dtype=mx.uint8
            ),
            "mtp.0.attn_output_a.scales": mx.zeros((1,)),
        },
        {"mtp.0.attn_output_a.weight": "q8_0"},
        o_groups=o_groups,
        o_lora_rank=o_lora,
    )
    assert w2["block.attn.wo_a.weight"].shape == (o_groups, o_lora, 8)
    assert w2["block.attn.wo_a.scales"].shape == (1,)

    with pytest.raises(RuntimeError, match="unknown tensor"):
        remap_deepseek4_mtp_arrays(
            {"mtp.0.mystery.weight": mx.zeros((2, 2))}, {},
            o_groups=o_groups, o_lora_rank=o_lora,
        )
    with pytest.raises(RuntimeError, match="non-mtp.0"):
        remap_deepseek4_mtp_arrays(
            {"blk.0.attn_q_a.weight": mx.zeros((2, 2))}, {},
            o_groups=o_groups, o_lora_rank=o_lora,
        )


def test_cacheless_forward_matches_cached():
    # The cache-less (training/eval) forward must apply the same causal
    # pooled-visibility mask the cached path gets from make_mask; without it
    # early positions attend to future pooled rows (maxdiff ~0.85 here).
    mx.random.seed(9)
    cfg = _tiny_config()
    _, lm = _build_target(cfg)
    prompt = mx.random.randint(0, cfg["vocab_size"], (1, 37)).astype(mx.int32)
    ref = lm(prompt, cache=lm.make_cache()).logits
    got = lm(prompt).logits
    assert got.shape == ref.shape
    assert mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max().item() < 1e-5


@pytest.mark.parametrize("capture", [None, (0,)])
def test_skip_logits_leaves_out_the_head(capture):
    # verify_forward(skip_logits=True) projects through
    # speculative_logits_from_hidden, with or without the DSpark capture.
    mx.random.seed(11)
    cfg = _tiny_config()
    _, lm = _build_target(cfg)
    lm._dspark_capture = capture
    prompt = mx.random.randint(0, cfg["vocab_size"], (1, 9)).astype(mx.int32)
    full = lm(prompt, cache=lm.make_cache(), return_hidden=True)
    bare = lm(prompt, cache=lm.make_cache(), return_hidden=True,
              skip_logits=True)
    assert bare.logits is None
    (h,) = bare.hidden_states
    assert mx.array_equal(h, full.hidden_states[0]).item()
    got = lm.speculative_logits_from_hidden(h)
    assert mx.abs(got - full.logits).max().item() < 1e-5
    assert lm(prompt, cache=lm.make_cache(), skip_logits=True).logits is None


def test_batch_pooling_cache_verify_sized_undo_armed():
    # Regression: the batch cache stashed its undo only for L <= 2, so a
    # block-4 verify write (L=4) cleared it and the first rejection past
    # the remainder buffer crashed rollback on every APC-restored (batch
    # lifted) request. Parity with the scalar cache: L <= 6.
    from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache

    mx.random.seed(19)
    b = DS4BatchPoolingCache(4, [0, 0])
    b.accumulate_windows(
        mx.random.normal((2, 1, 8)), mx.random.normal((2, 1, 2)), 0)
    b.accumulate_windows(
        mx.random.normal((2, 4, 8)), mx.random.normal((2, 4, 2)), 0)
    assert b._can_trim(2)
    assert b._can_trim(3)
    assert b.trim(2) == 2


def test_batch_pooling_cache_trim_window_recompletion():
    # Batch twin of test_pooling_cache_trim_window_recompletion, including
    # the per-row watermark move (pooled rows kept above the restored
    # watermark) and a ragged case where only one row re-completes.
    from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache

    mx.random.seed(23)
    ratio, B, D, G = 4, 2, 8, 2

    def feed(cache, kv, gate, raws, valid=None):
        L = kv.shape[1]
        if valid is not None:
            cache.prepare(lengths=valid)
        r_kv, _, _ = cache.accumulate_windows(kv, gate, 0)
        if valid is not None:
            cache.finalize()
        for i in range(B):
            vl = L if valid is None else valid[i]
            for j in range(vl):
                raws[i].append(kv[i, j])
        # Deterministic compressor stand-in fed from the raw history, so
        # control and test pooled rows are comparable bit-for-bit.
        new_counts = [
            len(raws[i]) // ratio - cache._pool_lengths[i] for i in range(B)]
        max_new = max(new_counts)
        if max_new > 0:
            px = mx.zeros((B, max_new, D))
            for i in range(B):
                pl = cache._pool_lengths[i]
                for j in range(new_counts[i]):
                    w = mx.stack(
                        raws[i][(pl + j) * ratio:(pl + j + 1) * ratio])
                    px[i, j] = w.mean(axis=0)
            cache.update_and_fetch(px)

    def check(control, test_cache):
        assert control.remainder == test_cache.remainder
        assert control._pool_lengths == test_cache._pool_lengths
        for i in range(B):
            r = control.remainder[i]
            if r > 0:
                assert mx.array_equal(
                    control.buf_kv[i, :r], test_cache.buf_kv[i, :r])
            pl = control._pool_lengths[i]
            if pl > 0:
                assert mx.array_equal(
                    control.pooled[i, :pl], test_cache.pooled[i, :pl])
        if control._prev_kv is not None:
            assert test_cache._prev_kv is not None
            for i in range(B):
                if control._pool_lengths[i] > 0:
                    assert mx.array_equal(
                        control._prev_kv[i], test_cache._prev_kv[i])

    def run(pre_count, upd_len, n_trim, ragged=False):
        pre = [(mx.random.normal((B, 1, D)), mx.random.normal((B, 1, G)))
               for _ in range(pre_count)]
        rag = (mx.random.normal((B, 2, D)), mx.random.normal((B, 2, G)))
        upd = mx.random.normal((B, upd_len, D))
        upd_g = mx.random.normal((B, upd_len, G))
        k = upd_len - n_trim

        test_cache = DS4BatchPoolingCache(ratio, [0] * B)
        raws = [[] for _ in range(B)]
        for kv, g in pre:
            feed(test_cache, kv, g, raws)
        if ragged:
            feed(test_cache, rag[0], rag[1], raws, valid=[2, 1])
        feed(test_cache, upd, upd_g, raws)
        assert test_cache._can_trim(n_trim)
        assert test_cache.trim(n_trim) == n_trim

        control = DS4BatchPoolingCache(ratio, [0] * B)
        raws_c = [[] for _ in range(B)]
        for kv, g in pre:
            feed(control, kv, g, raws_c)
        if ragged:
            feed(control, rag[0], rag[1], raws_c, valid=[2, 1])
        if k > 0:
            feed(control, upd[:, :k], upd_g[:, :k], raws_c)
        check(control, test_cache)

    # rem 2 + 3-wide: trim(1) re-completes (total 4), trim(2) stays in
    # the buffer (total 3).
    run(2, 3, 1)
    run(2, 3, 2)
    # rem 3 + 3-wide: both trims re-complete a window.
    run(3, 3, 1)
    run(3, 3, 2)
    # block-4 verify shapes (the live crash): rem 1 + 4-wide.
    run(1, 4, 2)
    run(3, 4, 2)
    run(3, 4, 3)
    # ragged remainders [r, r-1]: one row re-completes, the other stays
    # in its buffer -- the per-row branch split.
    run(2, 3, 1, ragged=True)
    run(3, 4, 2, ragged=True)
