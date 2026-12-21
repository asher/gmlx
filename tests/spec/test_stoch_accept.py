#!/usr/bin/env python3
"""Stochastic p/q acceptance walk (GMLX_MTP_STOCH_ACCEPT).

Pins the Leviathan properties that make the scheme lossless: the emitted
marginal equals the target's effective sampling distribution regardless of
the proposal q, per-position acceptance equals sum(min(p, q)), and the
target-distribution reconstruction matches the real serve sampler.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import mlx.core as mx  # noqa: E402

import gmlx.spec.speculative as sp  # noqa: E402
from gmlx.spec.speculative import (  # noqa: E402
    _pq_probs,
    _stoch_supported_sampler,
    _stoch_target_probs,
    _stochastic_walk,
    annotate_sampling_params,
    set_stoch_accept,
    use_owned_engine,
)


def _softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _annotated_sampler(temp=1.0, top_p=1.0, top_k=0, min_p=0.0):
    def s(logprobs):  # never called by the stochastic walk
        raise AssertionError("walk must not invoke the sampler directly")
    annotate_sampling_params(s, temp=temp, top_p=top_p, top_k=top_k, min_p=min_p)
    return s


def _fake_target(logits):
    lm = SimpleNamespace(
        speculative_logits_from_hidden=lambda hidden: mx.array(logits))
    verify = SimpleNamespace(target_tokens=None, hidden=mx.zeros((1, 1, 1)),
                             logits=None)
    return lm, verify


@pytest.mark.parametrize("env,want", [
    (None, (True, False)), ("1", (True, True)), ("0", (False, False))])
def test_stochastic_acceptance_is_on_unless_turned_off(monkeypatch, env, want):
    """On by default, but only an asked-for switch warns on a fallback and
    takes the Nemotron-H fast verify."""
    if env is None:
        monkeypatch.delenv("GMLX_MTP_STOCH_ACCEPT", raising=False)
    else:
        monkeypatch.setenv("GMLX_MTP_STOCH_ACCEPT", env)
    assert sp._stoch_env() == want


@pytest.mark.parametrize("explicit", [False, True])
def test_nemotron_greedy_stays_bit_exact_unless_stochastic_is_asked_for(
        monkeypatch, explicit):
    from gmlx.spec import mtp_load

    env = {}
    monkeypatch.setattr(sp, "_STOCH_ACCEPT", True)
    monkeypatch.setattr(sp, "_STOCH_EXPLICIT", explicit)
    mtp_load._nemotron_verify_route(env)
    assert (env.get("KQ_VERIFY_EXT") == "0") is not explicit


def test_set_stoch_accept_drives_owned_routing(monkeypatch):
    monkeypatch.setattr(sp, "_STOCH_ACCEPT", False)
    monkeypatch.setattr(sp, "_STOCH_EXPLICIT", False)
    plain = SimpleNamespace(requires_owned_engine=False)
    owned = SimpleNamespace(requires_owned_engine=True)
    assert not use_owned_engine(plain, 1.0)   # off: stock round
    assert use_owned_engine(owned, 0.0)       # drafter contract still routes
    set_stoch_accept(True)
    assert use_owned_engine(plain, 1.0)       # on routes sampled runs
    assert not use_owned_engine(plain, 0.0)   # greedy stays on the stock round
    assert sp.stoch_accept_explicit()
    set_stoch_accept(False)
    assert not use_owned_engine(plain, 1.0)
    assert not sp.stoch_accept_explicit()


def test_supported_sampler_detection():
    assert not _stoch_supported_sampler(None)
    assert _stoch_supported_sampler(_annotated_sampler())
    assert _stoch_supported_sampler(_annotated_sampler(min_p=0.05))
    assert not _stoch_supported_sampler(lambda lp: lp)  # opaque
    duck = SimpleNamespace(_filtered=lambda lp: None, temperature=1.0)
    assert _stoch_supported_sampler(duck)


def test_full_accept_emits_bonus():
    rng = np.random.default_rng(3)
    logits = rng.normal(0, 2, size=(3, 16)).astype(np.float32)
    lm, verify = _fake_target(logits)
    p = _softmax(logits)
    # q == p: min(1, p/q) accepts every position
    q_rows = [mx.array(p[0]), mx.array(p[1])]
    drafts = mx.array([[int(p[0].argmax()), int(p[1].argmax())]])
    acc, new = _stochastic_walk(
        lm, verify, drafts, _annotated_sampler(), 100, q_rows)
    assert acc == 2
    assert len(new) == 3  # both drafts + a bonus sampled from p[2]


def test_zero_p_draft_rejects_at_zero_and_budget_clamp():
    logits = np.full((3, 16), 0.0, dtype=np.float32)
    logits[0, 5] = 30.0  # p0 ~ one-hot on 5
    lm, verify = _fake_target(logits)
    q = np.zeros(16, dtype=np.float32)
    q[7] = 1.0  # proposal mass entirely on a token with p ~ 0
    drafts = mx.array([[7, 7]])
    acc, new = _stochastic_walk(
        lm, verify, drafts, _annotated_sampler(), 1, [mx.array(q), mx.array(q)])
    assert acc == 0
    assert len(new) == 1  # residual sample only, clamped to budget
    assert new[0] != 7    # residual max(p - q, 0) excludes the rejected token


def _mlx_at_least(want: tuple) -> bool:
    parts = []
    for p in mx.__version__.split(".")[:3]:
        digits = "".join(c for c in p if c.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts) >= want


@pytest.mark.skipif(
    mx.default_device().type == mx.DeviceType.cpu and _mlx_at_least((0, 32, 0)),
    reason="mlx 0.32.x CPU scheduler use-after-free: the 3000-trial loop "
    "segfaults or silently corrupts a gather (upstream bug, GPU unaffected)",
)
def test_acceptance_rate_and_output_marginal_match_theory():
    # Empirical: accept rate at pos 0 == sum(min(p, q)); the emitted first
    # token's marginal == p regardless of the (different) proposal q.
    mx.random.seed(11)
    rng = np.random.default_rng(11)
    v = 12
    logits = rng.normal(0, 1.5, size=(2, v)).astype(np.float32)
    q_logits = rng.normal(0, 1.5, size=v).astype(np.float32)  # mismatched q
    p = _softmax(logits)
    q = _softmax(q_logits[None])[0]
    lm, verify = _fake_target(logits)
    sampler = _annotated_sampler()

    trials = 3000
    drafts_np = rng.choice(v, size=trials, p=q)
    accepts = 0
    first_counts = np.zeros(v)
    for t in range(trials):
        acc, new = _stochastic_walk(
            lm, verify, mx.array([[int(drafts_np[t])]]), sampler, 100,
            [mx.array(q)])
        accepts += acc
        first_counts[new[0]] += 1

    accept_rate = accepts / trials
    expected = np.minimum(p[0], q).sum()
    assert abs(accept_rate - expected) < 0.03

    tv = 0.5 * np.abs(first_counts / trials - p[0]).sum()
    assert tv < 0.05, f"emitted marginal deviates from target p (TV={tv:.3f})"


def test_target_probs_matches_serve_fast_sampler():
    from gmlx.serve.patches.sampling import _FastPositionedSampler

    mx.random.seed(5)
    rng = np.random.default_rng(5)
    logits = rng.normal(0, 2.5, size=(1, 64)).astype(np.float32)
    sampler = _FastPositionedSampler(
        temperature=0.7, top_p=0.8, top_k=20, min_p=0.02)
    assert _stoch_supported_sampler(sampler)

    p = np.array(_stoch_target_probs(sampler, mx.array(logits)))[0]
    np.testing.assert_allclose(p.sum(), 1.0, atol=1e-5)

    lp = mx.array(logits) - mx.logsumexp(mx.array(logits), axis=-1, keepdims=True)
    draws = 4000
    counts = np.zeros(64)
    toks = np.array(mx.concatenate(
        [sampler(lp) for _ in range(draws)]))
    for t in toks:
        counts[t] += 1
    tv = 0.5 * np.abs(counts / draws - p).sum()
    assert tv < 0.05, f"reconstructed p deviates from serve sampler (TV={tv:.3f})"


def test_annotated_probs_match_pq_probs():
    rng = np.random.default_rng(9)
    logits = mx.array(rng.normal(0, 2, size=(3, 33)).astype(np.float32))
    s = _annotated_sampler(temp=0.7, top_p=0.8, top_k=10)
    got = np.array(_stoch_target_probs(s, logits))
    ref = np.array(_pq_probs(logits, 0.7, 10, 0.8))
    np.testing.assert_allclose(got, ref, atol=1e-6)

    s = _annotated_sampler(temp=1.0, top_p=0.95, min_p=0.05)
    got = np.array(_stoch_target_probs(s, logits))
    ref = np.array(_pq_probs(logits, 1.0, 0, 0.95, min_p=0.05))
    np.testing.assert_allclose(got, ref, atol=1e-6)


def test_stoch_draft_sampler_stashes_and_samples_from_sharp_q(monkeypatch):
    monkeypatch.setattr(sp, "_STOCH_DRAFT", (0.6, 4, 1.0))
    mx.random.seed(7)
    rng = np.random.default_rng(7)
    stash: list = []
    sampler = sp._stoch_draft_sampler(stash)
    logits = mx.array(rng.normal(0, 2, size=(1, 1, 32)).astype(np.float32))
    tok = sampler(logits)
    assert tok.shape == (1, 1)
    assert len(stash) == 1 and stash[0].shape == (32,)
    q = np.array(stash[0])
    np.testing.assert_allclose(q.sum(), 1.0, atol=1e-5)
    assert (q > 0).sum() == 4  # top-k truncated proposal
    assert q[int(tok.reshape(-1)[0].item())] > 0  # sampled inside the support


def _fast(**kw):
    from gmlx.serve.patches.sampling import _FastPositionedSampler

    return _FastPositionedSampler(**kw)


def test_candidate_walk_keeps_the_law_for_a_filtering_sampler():
    """The serve sampler's walk runs over its k survivors. Every position is
    an independent trial: acceptance is sum(min(p, q)), a rejection never
    re-emits the rejected draft unless the residual keeps it, and the
    emitted token's law is p."""
    mx.random.seed(2)
    rng = np.random.default_rng(2)
    v, n = 32, 20000
    row = rng.normal(0, 1.5, size=v).astype(np.float32)
    sampler = _fast(temperature=0.8, top_p=0.9, top_k=8)
    p = np.array(_stoch_target_probs(sampler, mx.array(row[None])))[0]
    q = _softmax(rng.normal(0, 1.5, size=v)[None])[0].astype(np.float32)
    drafts = rng.choice(v, size=n, p=q / q.sum())
    logits = mx.array(np.tile(row, (n + 1, 1)))
    q_rows = [mx.array(q)] * n
    acc, res, bonus = sp._stoch_walk_graph(
        sampler, logits, mx.array(drafts, dtype=mx.int32), q_rows)
    acc, res = np.array(acc), np.array(res)
    assert abs(acc.mean() - np.minimum(p, q).sum()) < 0.015
    emitted = np.where(acc, drafts, res)
    freq = np.bincount(emitted, minlength=v) / n
    assert 0.5 * np.abs(freq - p).sum() < 0.02
    assert p[int(np.array(bonus)[0])] > 0


def test_candidate_walk_point_mass_keeps_the_law():
    mx.random.seed(4)
    rng = np.random.default_rng(4)
    v, n = 32, 20000
    row = rng.normal(0, 1.5, size=v).astype(np.float32)
    sampler = _fast(temperature=1.0, top_k=6)
    p = np.array(_stoch_target_probs(sampler, mx.array(row[None])))[0]
    d = int(np.argsort(-p)[1])
    acc, res, _ = sp._stoch_walk_graph(
        sampler, mx.array(np.tile(row, (n + 1, 1))),
        mx.full((n,), d, dtype=mx.int32), None)
    acc, res = np.array(acc), np.array(res)
    assert abs(acc.mean() - p[d]) < 0.015 and not (res == d).any()
    freq = np.bincount(np.where(acc, d, res), minlength=v) / n
    assert 0.5 * np.abs(freq - p).sum() < 0.02


def test_walk_does_no_full_vocab_sort_for_a_filtering_sampler(monkeypatch):
    """A verify block's rows take the hierarchical top-k, and the walk
    after it works on k ids: no sort or partition spans the vocab."""
    widths = []
    for name in ("argpartition", "argsort", "sort"):
        orig = getattr(mx, name)

        def wrap(x, *a, _orig=orig, **k):
            widths.append(int(x.shape[-1]))
            return _orig(x, *a, **k)

        monkeypatch.setattr(mx, name, wrap)
    v = 16384
    logits = mx.random.normal((4, v), key=mx.random.key(1))
    q = mx.softmax(mx.random.normal((3, v), key=mx.random.key(2)), axis=-1)
    graph = sp._stoch_walk_graph(_fast(temperature=1.0, top_p=0.95, top_k=20),
                                 logits, mx.array([1, 2, 3], dtype=mx.int32),
                                 [q[i] for i in range(3)])
    mx.eval(*graph)
    assert not widths or max(widths) < v



def test_the_walk_on_a_masked_row_of_a_padded_vocab_emits_vocab_ids():
    """A width that is not a multiple of 128 is padded inside the top-k.
    A structured-output row with fewer than k finite logits must still
    walk, draw residuals and draw the bonus over vocab ids only."""
    v = 9000
    row = np.full(v, -np.inf, dtype=np.float32)
    live = [8970, 8985, 8999]
    row[live] = [2.0, 1.0, 0.5]
    logits = mx.array(np.tile(row, (3, 1)))
    mx.random.seed(0)
    out = []
    for _ in range(20):
        _, res, bonus = sp._stoch_walk_graph(
            _fast(temperature=1.0, top_k=64), logits,
            mx.array([8970, 8985], dtype=mx.int32), None)
        out += np.array(res).reshape(-1).tolist() + np.array(bonus).reshape(-1).tolist()
    assert set(out) <= set(live)


def test_sharp_draw_on_a_masked_row_of_a_padded_vocab():
    v = 9000
    row = np.full(v, -np.inf, dtype=np.float32)
    live = [8970, 8985, 8999]
    row[live] = [2.0, 1.0, 0.5]
    idx, q = sp._sharp_draw(mx.array(np.tile(row, (4, 1))), 1.0, 64, 1.0)
    assert set(np.array(idx).tolist()) <= set(live)
    q = np.array(q)
    assert q.shape == (4, v)
    np.testing.assert_allclose(q[:, live].sum(-1), 1.0, atol=1e-6)

@pytest.mark.parametrize("setting", [(0.6, 20, 0.95, 0.0), (1.0, 20, 0.3, 0.0),
                                     (0.8, 10, 1.0, 0.05), (1.0, 64, 0.9, 0.0)])
def test_sharp_draw_on_a_wide_row_is_the_pq_probs_proposal(setting):
    """Built on the top-k ids, the proposal equals _pq_probs on every id,
    and each draw lands where q is positive."""
    v = 16384
    rows = mx.random.normal((3, v), key=mx.random.key(4)) * 3
    idx, q = sp._sharp_draw(rows, *setting)
    ref = np.array(_pq_probs(rows, *setting[:3], min_p=setting[3]))
    q = np.array(q)
    np.testing.assert_allclose(q, ref, atol=1e-6)
    for i, t in enumerate(np.array(idx).tolist()):
        assert q[i, t] > 0


def test_sharp_draw_frequencies_follow_q():
    v, n = 8192, 4000
    rows = mx.broadcast_to(
        mx.random.normal((1, v), key=mx.random.key(6)) * 4, (n, v))
    mx.random.seed(3)
    idx, q = sp._sharp_draw(rows, 0.6, 20, 0.95)
    q0 = np.array(q[0])
    counts = np.bincount(np.array(idx), minlength=v) / n
    assert 0.5 * np.abs(counts - q0).sum() < 0.05


def test_draft_sampler_does_no_full_vocab_sort(monkeypatch):
    """The sharpened draft proposal at the default top_k takes the
    hierarchical top-k: no sort or partition spans the vocab."""
    widths = []
    for name in ("argpartition", "argsort", "sort"):
        orig = getattr(mx, name)

        def wrap(x, *a, _orig=orig, **k):
            widths.append(int(x.shape[-1]))
            return _orig(x, *a, **k)

        monkeypatch.setattr(mx, name, wrap)
    v = 16384
    stash: list = []
    tok = sp._stoch_draft_sampler(stash)(
        mx.random.normal((1, 1, v), key=mx.random.key(1)))
    mx.eval(tok, stash[0])
    assert widths and max(widths) < v
    assert stash[0].shape == (v,) and float(stash[0][int(tok.item())]) > 0


def test_stoch_draft_cfg_adaptive_and_env_override(monkeypatch):
    """_stoch_draft_cfg scales proposal sharpness across target temperatures,
    respects smaller target top_k caps, and honors explicit env overrides."""
    monkeypatch.delenv("GMLX_MTP_DRAFT_SHARP", raising=False)
    t_hi = SimpleNamespace(temperature=1.0, top_k=0)
    assert sp._stoch_draft_cfg(t_hi) == (0.85, 64, 0.95, 0.0)
    t_hi_k = SimpleNamespace(temperature=1.0, top_k=16)
    assert sp._stoch_draft_cfg(t_hi_k) == (0.85, 16, 0.95, 0.0)
    t_mid = SimpleNamespace(temperature=0.6, top_k=0)
    assert sp._stoch_draft_cfg(t_mid) == (pytest.approx(0.51), 20, 0.95, 0.0)
    t_lo = SimpleNamespace(temperature=0.25, top_k=0)
    assert sp._stoch_draft_cfg(t_lo) == (0.25, 20, 0.95, 0.0)

    monkeypatch.setenv("GMLX_MTP_DRAFT_SHARP", "0.5:12:0.9:0.05")
    assert sp._stoch_draft_cfg(t_hi) == (0.5, 12, 0.9, 0.05)


def test_stoch_walk_batch_preserves_target_distribution_per_row():
    """Batched Leviathan p/q walk preserves each row's exact target marginal
    and handles full accept, early rejection, and per-row budget clamps."""
    mx.random.seed(19)
    rng = np.random.default_rng(19)
    B, v = 2, 16
    logits_b = rng.normal(0, 1.6, size=(B, 3, v)).astype(np.float32)
    lm = SimpleNamespace(
        speculative_logits_from_hidden=lambda hidden: mx.array(logits_b)
    )
    verify = SimpleNamespace(
        target_tokens=None, hidden=mx.zeros((B, 3, 1)), logits=None
    )
    p = _softmax(logits_b)
    # Row 0 has q == p (full accept + bonus), row 1 puts mass on a low-p token.
    q_step0 = [mx.array(p[0, 0]), mx.array(np.eye(v, dtype=np.float32)[int(p[1, 0].argmin())])]
    q_step1 = [mx.array(p[0, 1]), mx.array(p[1, 1])]
    drafts = mx.array([
        [int(p[0, 0].argmax()), int(p[0, 1].argmax())],
        [int(p[1, 0].argmin()), int(p[1, 1].argmax())],
    ], dtype=mx.int32)
    acc, toks = sp._stoch_walk_batch(
        lm, verify, drafts, _annotated_sampler(), [10, 10], [q_step0, q_step1]
    )
    assert acc[0] == 2 and len(toks[0]) == 3
    assert len(toks[1]) == acc[1] + 1

    # Budget clamp: row 0 capped at 1 token, row 1 capped at 2.
    acc_c, toks_c = sp._stoch_walk_batch(
        lm, verify, drafts, _annotated_sampler(), [1, 2], [q_step0, q_step1]
    )
    assert len(toks_c[0]) == 1 and acc_c[0] == 2
    assert len(toks_c[1]) <= 2

    # Marginal distribution check over many draws with skewed proposal q != p.
    n = 1200
    row_logits = rng.normal(0, 1.2, size=(B, v)).astype(np.float32)
    p_row = _softmax(row_logits)
    q_row = _softmax(row_logits * 1.5)
    counts = np.zeros((B, v), dtype=np.int64)
    lm_s = SimpleNamespace(
        speculative_logits_from_hidden=lambda hidden: mx.array(
            np.stack([row_logits, row_logits], axis=1)
        )
    )
    verify_s = SimpleNamespace(
        target_tokens=None, hidden=mx.zeros((B, 2, 1)), logits=None
    )
    q_mx = [[mx.array(q_row[0]), mx.array(q_row[1])]]
    for _ in range(n):
        d0 = int(rng.choice(v, p=q_row[0]))
        d1 = int(rng.choice(v, p=q_row[1]))
        _, emitted = sp._stoch_walk_batch(
            lm_s, verify_s, mx.array([[d0], [d1]], dtype=mx.int32),
            _annotated_sampler(), [10, 10], q_mx
        )
        counts[0, emitted[0][0]] += 1
        counts[1, emitted[1][0]] += 1
    for i in range(B):
        freq = counts[i] / n
        assert 0.5 * np.abs(freq - p_row[i]).sum() < 0.05


@pytest.mark.parametrize("v", [8256, 8224, 8200])
def test_row_max_128_and_topk_ids_non_multiple_of_128(v):
    """Non-multiple-of-128 vocabs (gcd=64, 32, 8) compute exact per-128 row
    maxes and top-k ids without padding copies, including masked -inf rows."""
    from gmlx.spec import topk as kq_topk

    logits = mx.random.normal((4, v), key=mx.random.key(v)) * 3.0
    rm = np.array(kq_topk.row_max_128(logits))
    raw = np.array(logits)
    n_rows = (v + 127) // 128
    assert rm.shape == (4, n_rows)
    for r in range(n_rows):
        lo, hi = r * 128, min((r + 1) * 128, v)
        np.testing.assert_allclose(rm[:, r], raw[:, lo:hi].max(axis=1), atol=1e-6)

    ids = np.array(kq_topk.topk_ids(logits, 20))
    assert ids.shape == (4, 20)
    assert ids.min() >= 0 and ids.max() < v
    for b in range(4):
        got_vals = np.sort(raw[b, ids[b]])
        ref_vals = np.sort(raw[b])[-20:]
        np.testing.assert_allclose(got_vals, ref_vals, atol=1e-6)

    # Fewer than k finite entries (structured-output mask) in tail row.
    masked = np.full((2, v), -np.inf, dtype=np.float32)
    live = [v - 30, v - 10, v - 1]
    masked[:, live] = [3.0, 2.0, 1.0]
    m_ids = np.array(kq_topk.topk_ids(mx.array(masked), 20))
    assert m_ids.min() >= 0 and m_ids.max() < v
    for b in range(2):
        assert set(live) <= set(m_ids[b].tolist())


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_fast_positioned_sampler_filtered_non_multiple_of_128(dtype):
    """_FastPositionedSampler._filtered uses the fused Metal kernel on
    non-multiple-of-128 vocabs (e.g. V=8256, gcd=64) and matches reference
    top-k / top-p / min-p probabilities on both normal and -inf masked rows."""
    v = 8256
    logits = (mx.random.normal((4, v), key=mx.random.key(41)) * 2.5).astype(dtype)
    sampler = _fast(temperature=0.8, top_p=0.95, top_k=20, min_p=0.05)
    masked, part, order = sampler._filtered(logits)
    if mx.default_device().type == mx.DeviceType.gpu and mx.metal.is_available():
        assert order is None
    ids = part if order is None else mx.take_along_axis(part, order, axis=-1)
    pc = mx.softmax(masked, axis=-1)
    got = np.array(mx.put_along_axis(mx.zeros((4, v), dtype=mx.float32), ids, pc, axis=-1))

    # Reference over top-k candidates sorted descending (llama.cpp filter order).
    raw = np.array(logits.astype(mx.float32))
    ref = np.zeros_like(raw)
    for b in range(4):
        top = np.argsort(-raw[b])[:20]
        vals = raw[b, top]
        e = np.exp(vals - vals[0])
        pr = e / e.sum()
        keep = np.zeros(20, dtype=bool)
        keep[0] = True
        cum = 0.0
        for i in range(20):
            if i > 0 and cum < 0.95 and pr[i] >= pr[0] * 0.05:
                keep[i] = True
            cum += pr[i]
        m = np.where(keep, vals / 0.8, -np.inf)
        em = np.exp(m - m[0])
        ref[b, top] = em / em.sum()
    if dtype == mx.float32:
        np.testing.assert_allclose(got, ref, atol=2e-4)
    else:
        # bfloat16 can tie at the k-th boundary, so compare sorted probabilities.
        np.testing.assert_allclose(np.sort(got, axis=-1), np.sort(ref, axis=-1), atol=2e-4)

    # Masked tail row with token 0 finite and fewer than K finite entries.
    # Also exercises _stoch_target_probs with order=None and duplicate id=0 slots.
    m_np = np.full((2, v), -np.inf, dtype=np.float32)
    live = [0, v - 12, v - 1]
    m_np[:, live] = [2.0, 1.5, 0.5]
    m_arr = mx.array(m_np).astype(dtype)
    mm, mp, mo = sampler._filtered(m_arr)
    m_ids = mp if mo is None else mx.take_along_axis(mp, mo, axis=-1)
    m_pc = np.array(mx.softmax(mm, axis=-1))
    m_ids_np = np.array(m_ids)
    assert m_ids_np.min() >= 0 and m_ids_np.max() < v
    for b in range(2):
        pos = m_pc[b] > 0
        assert set(m_ids_np[b, pos].tolist()) <= set(live)
        np.testing.assert_allclose(m_pc[b, pos].sum(), 1.0, atol=1e-5)
    dense_p = np.array(sp._stoch_target_probs(sampler, m_arr))
    assert dense_p[:, 0].min() > 0.4
    np.testing.assert_allclose(dense_p[:, live].sum(axis=-1), 1.0, atol=1e-5)

    # n_rows > 2048 guard (V=262208 -> 2049 rows): falls back cleanly off the
    # 2048-slot Metal kernel without reading past rm_sh[2048].
    if dtype == mx.float32:
        big_v = 262208
        big = mx.random.normal((1, big_v), key=mx.random.key(44))
        _, _, big_order = sampler._filtered(big)
        assert big_order is not None


@pytest.mark.parametrize("v", [8256, 16384])
def test_annotated_sampler_uses_cand_walk_with_no_full_vocab_sort(v, monkeypatch):
    """Annotated make_sampler (gmlx chat / run) takes _stoch_walk_graph_cand
    on wide vocabs without any full-vocab sort and matches _pq_probs,
    including q_rows=None, cut, typical_eps, and dense fallback for top_k=0/65."""
    widths = []
    for name in ("argpartition", "argsort", "sort"):
        orig = getattr(mx, name)

        def wrap(x, *a, _orig=orig, **k):
            widths.append(int(x.shape[-1]))
            return _orig(x, *a, **k)

        monkeypatch.setattr(mx, name, wrap)
    logits = mx.random.normal((4, v), key=mx.random.key(42)) * 2.5
    s = _annotated_sampler(temp=1.0, top_p=0.95, top_k=20, min_p=0.02)
    ids, pc = sp._pq_cand(logits, 1.0, 20, 0.95, min_p=0.02)
    got_p = np.array(mx.put_along_axis(mx.zeros((4, v), dtype=mx.float32), ids, pc, axis=-1))
    from gmlx.spec.dflash_drafter import SparseQRow

    q_rows = [SparseQRow(pc[i], ids[i], v) for i in range(3)]
    drow = ids[:3, 0].astype(mx.int32)
    cut = (int(ids[3, 0].item()), SparseQRow(pc[3], ids[3], v))
    for qr, c, te in (
        (q_rows, None, 0.0),
        (None, None, 0.0),
        (q_rows, cut, 0.05),
    ):
        graph = sp._stoch_walk_graph(s, logits, drow, qr, cut=c, typical_eps=te)
        mx.eval(*graph)
    assert widths and max(widths) < v

    # Compare _pq_cand against full-vocab _pq_probs and verify accept-flag
    # parity between _stoch_walk_graph_cand and the dense walk, plus dense
    # fallback routing when top_k == 0 or top_k > 64.
    monkeypatch.undo()
    ref_p = np.array(_pq_probs(logits, 1.0, 20, 0.95, min_p=0.02))
    np.testing.assert_allclose(got_p, ref_p, atol=1e-5)

    for dt in (mx.bfloat16, mx.float16):
        lh = logits.astype(dt)
        ids_h, pc_h = sp._pq_cand(lh, 1.0, 20, 1.0, min_p=0.02)
        got_h = np.array(
            mx.put_along_axis(mx.zeros((4, v), dtype=mx.float32), ids_h, pc_h, axis=-1)
        )
        ref_h = np.array(_pq_probs(lh.astype(mx.float32), 1.0, 20, 1.0, min_p=0.02))
        # Exact tie-breaks at rank k in half precision can swap equal-logit ids.
        np.testing.assert_allclose(np.sort(got_h, axis=-1), np.sort(ref_h, axis=-1), atol=1e-5)
        lh_np = np.array(lh.astype(mx.float32))
        for r in range(4):
            diff = np.where(np.abs(got_h[r] - ref_h[r]) > 1e-5)[0]
            if len(diff):
                assert len(set(lh_np[r, diff].tolist())) == 1

    # Exact parity on deterministic typical acceptance + seeded random walk.
    orig_cand = sp._stoch_walk_graph_cand
    for te in (0.0, 0.05):
        mx.random.seed(123)
        cand_out = orig_cand(s, logits, drow, q_rows, cut=None, typical_eps=te)
        mx.eval(*cand_out)
        with monkeypatch.context() as mp:
            mp.setattr(sp, "_SHARP_CAND_MAX_K", 0)
            mx.random.seed(123)
            dense_out = sp._stoch_walk_graph(
                s, logits, drow, q_rows, cut=None, typical_eps=te
            )
            mx.eval(*dense_out)
        np.testing.assert_array_equal(np.array(cand_out[0]), np.array(dense_out[0]))

    cand_calls = 0

    def spy_cand(*a, **k):
        nonlocal cand_calls
        cand_calls += 1
        return orig_cand(*a, **k)

    monkeypatch.setattr(sp, "_stoch_walk_graph_cand", spy_cand)
    for k_wide in (0, 65):
        s_wide = _annotated_sampler(temp=1.0, top_p=0.95, top_k=k_wide)
        g_wide = sp._stoch_walk_graph(s_wide, logits, drow, q_rows)
        mx.eval(*g_wide)
    assert cand_calls == 0

    # Defensive v < HIER_ROW edge case for row_max_128.
    from gmlx.spec.topk import row_max_128

    for v_small in (1, 64, 77, 127):
        small = mx.random.normal((2, v_small), key=mx.random.key(45))
        np.testing.assert_allclose(
            np.array(row_max_128(small)),
            np.array(small.max(axis=1, keepdims=True)),
            atol=1e-6,
        )


def test_draw_rows_stashes_sparse_q_without_support(monkeypatch):
    """draw_rows with support=None and wide vocab stashes SparseQRow rather
    than scattering a dense [L, V] float32 buffer, matching _pq_probs."""
    from gmlx.spec.dflash_drafter import DraftStash, SparseQRow, draw_rows

    monkeypatch.delenv("GMLX_MTP_DRAFT_SHARP", raising=False)
    v = 8256
    rows = mx.random.normal((3, v), key=mx.random.key(43)) * 2.5
    s = _fast(temperature=1.0, top_p=0.95, top_k=20)
    stash = DraftStash(q=[])
    toks, idx = draw_rows(rows, None, vocab=v, greedy=False, sampler=s, stash=stash)
    mx.eval(toks, idx)
    assert len(stash.q) == 3
    assert all(isinstance(r, SparseQRow) for r in stash.q)
    assert all(r.probs.shape == (20,) and r.ids.shape == (20,) for r in stash.q)
    ref = np.array(_pq_probs(rows, *sp._stoch_draft_cfg(s)))
    for i, r in enumerate(stash.q):
        np.testing.assert_allclose(np.array(r.to_dense()), ref[i], atol=1e-5)
        assert float(r[int(toks[i].item())].item()) > 0
