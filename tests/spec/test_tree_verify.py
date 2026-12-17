# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Unit tests for lossless 2-branch micro-tree verification."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from gmlx._vendor.mlx_lm.sample_utils import make_sampler
from gmlx.cache.kv_cache import (
    ArraysCache,
    BatchKVCache,
    CacheList,
    KVCache,
    RotatingKVCache,
    TREE_UNDO_WIDTH,
    set_undo_armed,
)
from gmlx.models.deepseek_v4.cache import DS4PoolingCache
from gmlx.spec.speculative import annotate_sampling_params
from gmlx.spec.tree_verify import (
    TwoBranchTree,
    build_two_branch_tree,
    compact_tree_kv_cache,
    supports_tree_verify,
    tree_accept_greedy,
    tree_accept_stochastic,
    without_replacement_q,
)


def _rope_at_positions(x: mx.array, positions: mx.array, base: float = 10000.0) -> mx.array:
    """Apply standard NeoX RoPE with explicit [L] per-slot positions."""
    D = int(x.shape[-1])
    half = D // 2
    inv_freq = 1.0 / (base ** (mx.arange(0, half, dtype=mx.float32) / half))
    angles = positions.astype(mx.float32)[:, None] * inv_freq[None, :]  # [L, half]
    cos = mx.cos(angles)[None, None].astype(x.dtype)
    sin = mx.sin(angles)[None, None].astype(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


class _TinyAttnLM(nn.Module):
    """Minimal 2-layer pure-attention LM supporting custom tree masks and
    explicit per-slot RoPE positions."""

    def __init__(self, vocab: int = 32, dim: int = 32, heads: int = 4, window: int | None = None):
        super().__init__()
        self.vocab = vocab
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.window = window
        self.embed = nn.Embedding(vocab, dim)
        self.q_proj = [nn.Linear(dim, dim, bias=False) for _ in range(2)]
        self.k_proj = [nn.Linear(dim, dim, bias=False) for _ in range(2)]
        self.v_proj = [nn.Linear(dim, dim, bias=False) for _ in range(2)]
        self.o_proj = [nn.Linear(dim, dim, bias=False) for _ in range(2)]
        self.head = nn.Linear(dim, vocab, bias=False)

    def make_cache(self):
        if self.window is not None:
            return [RotatingKVCache(max_size=self.window) for _ in range(2)]
        return [KVCache() for _ in range(2)]

    def __call__(self, ids: mx.array, cache, mask: mx.array | None = None, positions: mx.array | None = None):
        B, L = ids.shape
        x = self.embed(ids)
        scale = self.head_dim**-0.5
        for i in range(2):
            c = cache[i]
            past = int(c.offset)
            pos = mx.arange(past, past + L, dtype=mx.int32) if positions is None else positions
            q = self.q_proj[i](x).reshape(B, L, self.heads, self.head_dim).transpose(0, 2, 1, 3)
            k = self.k_proj[i](x).reshape(B, L, self.heads, self.head_dim).transpose(0, 2, 1, 3)
            v = self.v_proj[i](x).reshape(B, L, self.heads, self.head_dim).transpose(0, 2, 1, 3)
            q = _rope_at_positions(q, pos)
            k = _rope_at_positions(k, pos)
            k, v = c.update_and_fetch(k, v)
            S = int(k.shape[2])
            if mask is None:
                # Standard causal (and optional sliding-window) mask
                koff = S - L
                rows = mx.arange(koff, S)[:, None]
                cols = mx.arange(S)[None]
                m = cols <= rows
                if self.window is not None:
                    m = m & (cols > rows - self.window)
                m = m.reshape(1, 1, L, S)
            else:
                # When RotatingKVCache trims to max_size + L - 1, slice tail S cols
                m = mask[..., -S:]
            scores = (q @ k.swapaxes(-1, -2)) * scale
            scores = mx.where(m, scores, mx.array(-1e9, dtype=scores.dtype))
            out = mx.softmax(scores.astype(mx.float32), axis=-1).astype(x.dtype) @ v
            out = out.transpose(0, 2, 1, 3).reshape(B, L, self.dim)
            x = x + self.o_proj[i](out)
        return self.head(x)


def test_supports_tree_verify_guards(monkeypatch):
    class _LM:
        pass

    lm = _LM()
    assert supports_tree_verify(lm, [KVCache(), KVCache()])
    assert supports_tree_verify(lm, [RotatingKVCache(max_size=16)])

    # Recurrent / pooling / batched / disabled guards must exclude tree verify.
    assert not supports_tree_verify(lm, [KVCache(), ArraysCache(2)])
    assert not supports_tree_verify(lm, [CacheList(RotatingKVCache(8), DS4PoolingCache(2))])
    assert not supports_tree_verify(lm, [BatchKVCache([0, 0])])

    lm.has_recurrent_layers = True
    assert not supports_tree_verify(lm, [KVCache()])
    lm.has_recurrent_layers = False
    lm._dspark_capture = (1, 2)
    assert not supports_tree_verify(lm, [KVCache()])
    lm._dspark_capture = None

    monkeypatch.setenv("GMLX_SPEC_TREE_VERIFY", "0")
    assert not supports_tree_verify(lm, [KVCache()])


def test_tree_mask_and_positions_isolation():
    assert TREE_UNDO_WIDTH >= 8
    tree = build_two_branch_tree([10, 11, 12, 13, 14], alt0=20, alt1=21)
    assert tree is not None
    assert tree.width == 8
    assert tree.tree_positions(100).tolist() == [100, 101, 102, 103, 104, 105, 101, 102]

    mask = tree.tree_mask(past_len=4, window_size=4)
    assert mask.shape == (1, 1, 8, 12)
    m = np.array(mask[0, 0])
    # Slot 0 (pos 4, window 4) sees past cols [1,2,3] + slot 0 (col 4)
    assert m[0].tolist() == [False, True, True, True, True] + [False] * 7
    # Slot 6 = alt0 (logical pos 5, window 4) sees past cols [2,3] + slot 0 (col 4) + alt0 (col 10)
    # Never sees main drafts cols 5..9.
    assert m[6, :5].tolist() == [False, False, True, True, True]
    assert not m[6, 5:10].any()
    assert m[6, 10] and not m[6, 11]
    # Slot 7 = alt1 (logical pos 6, window 4) sees past col [3] + slot 0 (col 4) + alt0 (10) + alt1 (11)
    assert m[7, :5].tolist() == [False, False, False, True, True]
    assert not m[7, 5:10].any()
    assert m[7, 10] and m[7, 11]


@pytest.mark.parametrize("window", [None, 6])
@pytest.mark.parametrize("scenario", ["main_accept", "alt0_rescue", "alt1_rescue", "both_reject"])
def test_tree_verify_greedy_and_kv_compaction_bit_exact(window, scenario):
    """Tree verify + KV compaction produces identical next-token logits to
    plain autoregressive decoding across KVCache and RotatingKVCache (wrapping
    past sliding_window)."""
    mx.random.seed(73)
    lm = _TinyAttnLM(vocab=32, dim=32, heads=4, window=window)
    lm.eval()

    prompt = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32)
    c_plain = lm.make_cache()
    c_tree = lm.make_cache()
    lg_p = lm(prompt, c_plain)
    lg_t = lm(prompt, c_tree)
    mx.eval(lg_p, lg_t)

    bonus = int(mx.argmax(lg_p[0, -1]).item())

    # Run plain ground-truth greedy 4 steps from bonus to know true target path.
    c_probe = lm.make_cache()
    _ = lm(prompt, c_probe)
    true_toks = []
    cur = bonus
    for _ in range(4):
        o = lm(mx.array([[cur]], dtype=mx.int32), c_probe)
        cur = int(mx.argmax(o[0, -1]).item())
        true_toks.append(cur)

    wrong0 = (true_toks[0] + 1) % 32
    wrong1 = (true_toks[1] + 2) % 32
    if scenario == "main_accept":
        tree = TwoBranchTree((true_toks[0], true_toks[1], 0), (wrong0, 1))
    elif scenario == "alt0_rescue":
        tree = TwoBranchTree((wrong0, 0, 1), (true_toks[0], wrong1))
    elif scenario == "alt1_rescue":
        tree = TwoBranchTree((wrong0, 0, 1), (true_toks[0], true_toks[1]))
    else:
        wrong_alt = (true_toks[0] + 3) % 32
        tree = TwoBranchTree((wrong0, 0, 1), (wrong_alt, 2))

    past_len = int(c_tree[0].offset)
    # RotatingKVCache after prompt of len 8 with window=6 holds 6 keys in buffer.
    key_past = min(past_len, window) if window is not None else past_len
    v_ids = tree.verify_tokens(bonus)
    mask = tree.tree_mask(key_past, window_size=window)
    pos = tree.tree_positions(past_len)

    set_undo_armed(True, max_width=TREE_UNDO_WIDTH)
    try:
        v_logits = lm(v_ids, c_tree, mask=mask, positions=pos)
        mx.eval(v_logits)
    finally:
        set_undo_armed(False)

    target_toks = mx.argmax(v_logits[0], axis=-1).tolist()
    emitted, keep_slots, used_alt = tree_accept_greedy(target_toks, tree, budget=8)
    assert emitted == true_toks[: len(emitted)]
    if scenario == "alt0_rescue":
        assert used_alt and len(emitted) == 2
    elif scenario == "alt1_rescue":
        assert used_alt and len(emitted) == 3
    elif scenario == "main_accept":
        assert not used_alt and len(emitted) == 3
    else:
        assert not used_alt and len(emitted) == 1

    # Compact tree cache and advance plain cache through the exact same committed tokens.
    compact_tree_kv_cache(c_tree, keep_slots, tree.width)
    committed = [bonus] + emitted[:-1]
    for tok in committed:
        _ = lm(mx.array([[tok]], dtype=mx.int32), c_plain)

    # Verify next-step logits from the new bonus token match plain decode.
    next_in = mx.array([[emitted[-1]]], dtype=mx.int32)
    next_p = lm(next_in, c_plain)
    next_t = lm(next_in, c_tree)
    mx.eval(next_p, next_t)
    diff = float(mx.abs(next_p - next_t).max().item())
    assert diff < 1e-4, f"window={window} scenario={scenario}: next logit diff {diff}"


@pytest.mark.parametrize("use_wor_q", [True, False])
def test_tree_accept_stochastic_preserves_exact_marginal(use_wor_q):
    """Monte Carlo verification that SpecInfer 2-branch tree rejection sampling
    preserves the exact target distribution p0 (both with without-replacement
    q1 and deterministic point-mass alt0) while rescuing rejections via alt0."""
    mx.random.seed(2026)
    V = 6
    target_logits = mx.array([1.2, 0.9, 0.3, -0.2, -0.7, -1.0], dtype=mx.float32)
    draft_logits = mx.array([0.85, 1.6, 0.2, -0.3, -0.8, -1.2], dtype=mx.float32)
    p0 = np.array(mx.softmax(target_logits, axis=-1))
    q0_arr = mx.softmax(draft_logits, axis=-1)
    q0 = np.array(q0_arr)

    sampler = make_sampler(temp=1.0, top_p=1.0)
    annotate_sampling_params(sampler, temp=1.0, top_p=1.0, top_k=0, min_p=0.0)

    # Dummy logits for slots 1..2 (we inspect first emitted token's marginal == p0)
    logits = mx.stack([target_logits, target_logits, target_logits], axis=0)
    rng = np.random.default_rng(7)
    counts = np.zeros(V, dtype=np.int64)
    rescues = 0
    trials = 1200

    for _ in range(trials):
        d0 = int(rng.choice(V, p=q0))
        if use_wor_q:
            q1_arr = without_replacement_q(q0_arr, d0)
            q1 = np.array(q1_arr)
            a0 = int(rng.choice(V, p=q1))
            alt_q0 = q1_arr
        else:
            # Deterministic runner-up != d0 (point-mass proposal)
            order = np.argsort(-q0)
            a0 = int(order[0] if order[0] != d0 else order[1])
            alt_q0 = None
        tree = TwoBranchTree((d0,), (a0,))
        emitted, _, used_alt = tree_accept_stochastic(
            sampler, logits, tree, [q0_arr], alt_q0=alt_q0, budget=2
        )
        counts[emitted[0]] += 1
        if used_alt:
            rescues += 1

    emp = counts / trials
    max_err = float(np.abs(emp - p0).max())
    # 4-sigma Monte Carlo bound at N=1200: ~0.058
    assert max_err < 0.06, f"use_wor_q={use_wor_q}: emp={emp} p0={p0} err={max_err:.4f}"
    assert rescues > 35, f"expected substantial alt0 rescues, got {rescues}"


def test_tree_verify_edge_guards():
    """Verify RotatingKVCache(keep>0) exclusion and without_replacement_q
    point-mass-on-0 fallback."""
    from types import SimpleNamespace

    lm = SimpleNamespace(has_recurrent_layers=False)
    assert not supports_tree_verify(lm, [RotatingKVCache(max_size=16, keep=4)])
    q_zero = mx.array([1.0, 0.0, 0.0, 0.0], dtype=mx.float32)
    q_rem = without_replacement_q(q_zero, 0)
    mx.eval(q_rem)
    assert float(q_rem[0].item()) == 0.0
    assert float(q_rem[1].item()) == 1.0


def test_dflash_draw_rows_uses_adaptive_stoch_draft_cfg(monkeypatch):
    """DFlash draw_rows delegates stochastic proposal sharpness to
    _stoch_draft_cfg(sampler) instead of a fixed global tuple."""
    from gmlx.spec import dflash_drafter, speculative

    seen = []
    orig = speculative._stoch_draft_cfg

    def _spy(sampler):
        cfg = orig(sampler)
        seen.append(cfg)
        return cfg

    monkeypatch.setattr(speculative, "_stoch_draft_cfg", _spy)
    sampler = make_sampler(temp=1.0, top_p=0.95)
    annotate_sampling_params(sampler, temp=1.0, top_p=0.95, top_k=0, min_p=0.0)
    stash = dflash_drafter.DraftStash(q=[])
    rows = mx.zeros((1, 8), dtype=mx.float32)
    dflash_drafter.draw_rows(rows, None, vocab=8, greedy=False, sampler=sampler, stash=stash)
    assert len(seen) == 1
    assert math.isclose(seen[0][0], 0.85, rel_tol=1e-6)
    assert seen[0][1] == 64
