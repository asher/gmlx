# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Tests for Tree-DFlash2, NemoChonk tree verify kernels, and tap_mode wiring."""

from __future__ import annotations

import os
import types

import mlx.core as mx
import mlx.nn as nn
import pytest

from gmlx.models.nemochonk.cache import NemochonkAttnCache
from gmlx.models.nemochonk.gdp_fused import gdp_decode_fused_block
from gmlx.models.nemochonk.gdp_tree import (
    gdp_par_fused_block,
    gdp_tree_fallback,
    gdp_tree_fused_block,
)
from gmlx.models.nemochonk.model import ModelArgs, NemochonkModel, NemochonkSparseMQA
from gmlx.models.nemochonk.mtp import (
    NemochonkSpecLM,
    build_tree_anc_mask,
    commit_tree_verify_sink,
)
from gmlx.spec.mtp_load import _wire_dflash_capture
from gmlx.spec.tree_dflash2 import (
    _tree_walk_numpy,
    build_best_first_tree,
    optimal_prefix_len,
    tree_dflash2_enabled,
    tree_dflash2_round,
    walk_verified_tree,
)
from tests import helpers


class _TinySelector(nn.Module):
    def __init__(self, hidden: int = 32, vocab: int = 128, rank: int = 16, top_k: int = 8):
        super().__init__()
        self.top_k = top_k
        object.__setattr__(self, "score_cap", 0.0)
        self.hidden_projection = nn.Linear(hidden, rank, bias=False)
        self.predecessor_codebook = nn.Embedding(vocab, rank)
        self.successor_codebook = nn.Embedding(vocab, rank)


class _QuantizedEmbed(nn.Module):
    """Non-nn.Embedding stand-in to exercise the gathered tree walk path."""

    def __init__(self, weight: mx.array):
        super().__init__()
        self.weight = weight

    def __call__(self, idx: mx.array) -> mx.array:
        return mx.take(self.weight, idx, axis=0)


def test_tree_walk_helpers_and_guards(monkeypatch):
    # optimal_prefix_len
    assert optimal_prefix_len([]) == 0
    assert optimal_prefix_len([0.9, 0.85, 0.8, 0.75]) >= 3
    assert optimal_prefix_len([0.05, 0.01, 0.001, 0.0001]) == 1

    # walk_verified_tree: root -> 2 -> 4 accepted, mismatch at 4
    v_toks = [10, 20, 30, 40, 50]
    v_pars = [-1, 0, 0, 1, 2]
    t_ids = [30, 99, 50, 99, 77]
    path, emitted = walk_verified_tree(v_toks, v_pars, t_ids)
    assert path == [0, 2, 4]
    assert emitted == [30, 50, 77]

    # build_tree_anc_mask
    mask = build_tree_anc_mask([-1, 0, 0, 1, 2])
    mx.eval(mask)
    rows = mask[0, 0].tolist()
    assert rows == [
        [True, False, False, False, False],
        [True, True, False, False, False],
        [True, False, True, False, False],
        [True, True, False, True, False],
        [True, False, True, False, True],
    ]

    # tree_dflash2_enabled guards
    lm = types.SimpleNamespace(supports_tree_verify=True)
    dr = types.SimpleNamespace(
        candidate_selector=object(),
        config=types.SimpleNamespace(block_size=16),
    )
    monkeypatch.setenv("GMLX_DFLASH2_TREE", "1")
    assert tree_dflash2_enabled(lm, dr) is True
    monkeypatch.setenv("GMLX_DFLASH2_TREE", "0")
    assert tree_dflash2_enabled(lm, dr) is False
    monkeypatch.setenv("GMLX_DFLASH2_TREE", "1")
    assert tree_dflash2_enabled(types.SimpleNamespace(supports_tree_verify=False), dr) is False
    assert tree_dflash2_enabled(lm, types.SimpleNamespace(config=dr.config)) is False
    assert (
        tree_dflash2_enabled(
            lm,
            types.SimpleNamespace(
                candidate_selector=object(),
                config=types.SimpleNamespace(block_size=3),
            ),
        )
        is False
    )


def test_build_best_first_tree_parity_and_round():
    mx.random.seed(11)
    sel = _TinySelector()
    sel.hidden_projection.weight = sel.hidden_projection.weight.astype(mx.bfloat16)
    sel.predecessor_codebook.weight = sel.predecessor_codebook.weight.astype(mx.bfloat16)
    sel.successor_codebook.weight = sel.successor_codebook.weight.astype(mx.bfloat16)
    dh = mx.random.normal((6, 32)).astype(mx.bfloat16)
    dl = mx.random.normal((6, 128)).astype(mx.bfloat16)
    anc = mx.array([5], dtype=mx.int32)
    mx.eval(sel.parameters(), dh, dl, anc)

    for skip in (None, (40, 64)):
        v_eff = 128 if skip is None else 128 - (skip[1] - skip[0])
        ls = dl[:, :v_eff]
        cols = mx.argpartition(ls, -8, axis=-1)[..., -8:]
        unary = mx.take_along_axis(ls, cols, axis=-1)
        cands = (
            cols
            if skip is None
            else (cols + (cols >= skip[0]).astype(cols.dtype) * (skip[1] - skip[0]))
        )
        hp = sel.hidden_projection(dh).astype(unary.dtype)
        ref_t, ref_p, ref_pr = _tree_walk_numpy(
            unary,
            hp,
            sel.successor_codebook(cands).astype(unary.dtype),
            sel.predecessor_codebook(anc).astype(unary.dtype),
            sel.predecessor_codebook(cands[:-1]).astype(unary.dtype),
            cands,
            5,
            4,
            2,
            0.001,
            1.0,
            0.0,
        )
        got_t, got_p, got_pr = build_best_first_tree(
            sel, dh, ls, anc, skip, max_nodes=5, root_branch=4, deep_branch=2, min_prob=0.001
        )
        assert got_t == ref_t
        assert got_p == ref_p
        assert max(abs(a - b) for a, b in zip(got_pr, ref_pr)) < 1e-4

        # Also exercise the gathered path (non-nn.Embedding codebooks).
        gsel = types.SimpleNamespace(
            top_k=8,
            score_cap=0.0,
            hidden_projection=sel.hidden_projection,
            predecessor_codebook=_QuantizedEmbed(sel.predecessor_codebook.weight),
            successor_codebook=_QuantizedEmbed(sel.successor_codebook.weight),
        )
        gt, gp, gpr = build_best_first_tree(
            gsel, dh, ls, anc, skip, max_nodes=5, root_branch=4, deep_branch=2, min_prob=0.001
        )
        assert gt == ref_t
        assert gp == ref_p
        assert max(abs(a - b) for a, b in zip(gpr, ref_pr)) < 1e-4

    # Exercise tree_dflash2_round end-to-end with a mock target and drafter.
    recorded = {}

    class _MockTarget:
        def speculative_verify_tree(self, v_inp, v_pars, cache):
            recorded["v_toks"] = v_inp[0].tolist()
            recorded["v_pars"] = list(v_pars)
            return mx.zeros((1, v_inp.shape[1], 32), dtype=mx.bfloat16), ["sink"]

        def speculative_argmax_from_hidden(self, vh):
            # Force accepting the first drafted child of root when present.
            vt = recorded["v_toks"]
            vp = recorded["v_pars"]
            out = [99] * len(vt)
            for i in range(1, len(vt)):
                if vp[i] == 0:
                    out[0] = vt[i]
                    break
            return mx.array([out], dtype=mx.int32)

        def speculative_logits_from_hidden(self, vh):
            ids = self.speculative_argmax_from_hidden(vh)[0]
            lg = mx.zeros((1, ids.shape[0], 128), dtype=mx.bfloat16)
            return lg + mx.eye(128, dtype=mx.bfloat16)[ids][None] * 10.0

        def commit_tree_verify(self, sink, path):
            recorded["path"] = list(path)

    class _MockDrafter:
        candidate_selector = sel
        config = types.SimpleNamespace(block_size=7)

        def _block_tokens(self, anchor, bs, dt):
            return mx.array([[int(anchor)] + [0] * (bs - 1)], dtype=dt)

        def _draft_hidden(self, blk):
            return mx.concatenate([dh[:1], dh], axis=0)[None]

        def _draft_logits(self, dh_in):
            return dl[None], None

        def _captures(self, path_h):
            return path_h

        def append_context(self, caps):
            recorded["ctx_len"] = int(caps.shape[1])

        def note_bonus(self, emitted):
            recorded["emitted"] = [int(emitted)] if isinstance(emitted, int) else list(emitted)

    emitted, nxt = tree_dflash2_round(
        _MockTarget(), _MockDrafter(), [], 5, max_nodes=5, root_branch=4, deep_branch=2, min_prob=0.001
    )
    assert len(emitted) == 2
    assert emitted[-1] == 99
    assert nxt == 99
    assert recorded["path"][0] == 0
    assert recorded["ctx_len"] == 2
    assert recorded["emitted"] == emitted

    # Exercise defer_commit, logprobs normalization (accepts_raw_logits=False), and logits_processors.
    seen_sampler = {}
    seen_hist = []

    def _logprob_sampler(scores):
        seen_sampler["dtype"] = scores.dtype
        seen_sampler["lse"] = float(mx.max(mx.abs(mx.logsumexp(scores, axis=-1))).item())
        return mx.argmax(scores, axis=-1).reshape(-1, 1)

    def _proc(hist, lr):
        seen_hist.append(hist.tolist())
        return lr

    em_d, _, commit_d = tree_dflash2_round(
        _MockTarget(),
        _MockDrafter(),
        [],
        5,
        sampler=_logprob_sampler,
        logits_processors=[_proc],
        prefix_tokens=[1, 2],
        temperature=1.0,
        max_nodes=5,
        root_branch=4,
        deep_branch=2,
        min_prob=0.001,
        defer_commit=True,
    )
    assert seen_sampler["dtype"] == mx.float32
    assert seen_sampler["lse"] < 1e-4
    assert seen_hist[0] == [1, 2, 5]
    commit_d(1)
    assert recorded["path"] == [0]
    assert recorded["ctx_len"] == 1
    assert recorded["emitted"] == em_d[:1]

    # Exercise custom optimal_prefix_len dict missing keys 2 and 16.
    assert optimal_prefix_len([0.5, 0.3], verify_costs={3: 10.0, 4: 12.0}) in (1, 2)

    # Exercise k=32 (strided TG=256) with non-saturated softcap=2.0 (exact parity)
    # and large-logit softcap=2.0 (all finite, no NaN -> -inf drop).
    sel32 = _TinySelector(hidden=32, vocab=128, rank=16, top_k=32)
    object.__setattr__(sel32, "score_cap", 2.0)
    sel32.hidden_projection.weight = sel.hidden_projection.weight
    sel32.predecessor_codebook.weight = sel.predecessor_codebook.weight
    sel32.successor_codebook.weight = sel.successor_codebook.weight
    cols32 = mx.argpartition(dl, -32, axis=-1)[..., -32:]
    u32 = mx.take_along_axis(dl, cols32, axis=-1)
    hp32 = sel32.hidden_projection(dh).astype(u32.dtype)
    r32_t, r32_p, r32_pr = _tree_walk_numpy(
        u32, hp32,
        sel32.successor_codebook(cols32).astype(u32.dtype),
        sel32.predecessor_codebook(anc).astype(u32.dtype),
        sel32.predecessor_codebook(cols32[:-1]).astype(u32.dtype),
        cols32, 5, 8, 4, 0.001, 1.0, 2.0,
    )
    g32_t, g32_p, g32_pr = build_best_first_tree(
        sel32, dh, dl, anc, None, max_nodes=5, root_branch=8, deep_branch=4, min_prob=0.001
    )
    assert g32_t == r32_t
    assert g32_p == r32_p
    assert max(abs(a - b) for a, b in zip(g32_pr, r32_pr)) < 1e-4

    dl_big = dl * 100.0
    gb_t, gb_p, gb_pr = build_best_first_tree(
        sel32, dh, dl_big, anc, None, max_nodes=5, root_branch=8, deep_branch=4, min_prob=0.001
    )
    assert len(gb_t) == 5
    assert all(p >= -1 for p in gb_p)
    assert all(pr > 0.0 for pr in gb_pr)


def test_wide_residual_readout_and_wire_tap_mode():
    args = ModelArgs(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=[0, 1],
        intermediate_size=64,
        moe_intermediate_size=0,
        vocab_size=64,
        head_dim=16,
        ssm_n_group=2,
        ssm_state_size=16,
        ssm_time_step_rank=2,
        ssm_inner_size=32,
        ssm_householder_count=3,
        ssm_conv_kernel=4,
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_top_k=8,
    )
    m = NemochonkModel(args)
    m.hc_head_read = mx.array([0.2, 0.3, 0.5], dtype=mx.float32)
    m.eval()
    x = mx.array([[1, 2, 3]], dtype=mx.int32)
    h_final, taps = m(x, capture_layers=(0, 1), capture_tap_mode="wide_residual_readout")
    mx.eval(h_final, *taps)
    assert len(taps) == 2
    assert taps[0].shape == (1, 3, 32)
    assert taps[1].shape == (1, 3, 32)
    # Final layer norm(tap) matches h_final when wide_residual_readout taps layer n_layers - 1.
    norm_tap = m.norm(taps[1].astype(mx.float32)).astype(h_final.dtype)
    mx.eval(norm_tap)
    assert mx.allclose(norm_tap.astype(mx.float32), h_final.astype(mx.float32), atol=1e-2).item()

    # _wire_dflash_capture forwards dflash.tap_mode from meta and rejects invalid values.
    lm = NemochonkSpecLM.__new__(NemochonkSpecLM)
    _wire_dflash_capture(lm, [0, 1], meta={"dflash.tap_mode": "wide_residual_readout"})
    assert lm._dflash_tap_mode == "wide_residual_readout"
    assert lm._dflash_capture == (0, 1)
    _wire_dflash_capture(lm, [0, 1], meta={})
    assert lm._dflash_tap_mode == "block_readout"
    with pytest.raises(ValueError, match="tap_mode"):
        lm.set_dflash_capture([0, 1], tap_mode="bad_mode")
    with pytest.raises(ValueError, match="capture_tap_mode"):
        m(x, capture_layers=(0,), capture_tap_mode="bad_mode")

    # _wire_dflash_capture supports targets whose set_dflash_capture takes no tap_mode.
    class _LegacyTarget:
        def __init__(self):
            self.ids = None

        def set_dflash_capture(self, layer_ids):
            self.ids = tuple(layer_ids)

    legacy = _LegacyTarget()
    _wire_dflash_capture(legacy, [0, 1], meta={"dflash.tap_mode": "block_readout"})
    assert legacy.ids == (0, 1)
    with pytest.raises(ValueError, match="does not support"):
        _wire_dflash_capture(legacy, [0, 1], meta={"dflash.tap_mode": "wide_residual_readout"})

    # speculative_verify_tree rejects invalid parents on host.
    with pytest.raises(ValueError, match="tree_parents"):
        lm.speculative_verify_tree(mx.array([[1, 2]], mx.int32), [-1, 1], [])
    with pytest.raises(ValueError, match="tree_parents"):
        lm.speculative_verify_tree(mx.array([[1, 2]], mx.int32), [-1, -2], [])


def test_gdp_par_and_tree_parity():
    if os.environ.get("KQUANT_FORCE_CPU") == "1" or not helpers._real_apple_gpu():
        pytest.skip("requires real Apple GPU")
    prev = mx.default_device()
    try:
        mx.set_default_device(mx.gpu)
        mx.random.seed(19)
        H, NT = 2, 6
        c_all = H * 128 + 3 * H * (128 + 64)
        xq = mx.random.normal((1, NT, H * 128)).astype(mx.bfloat16) * 0.2
        xk = mx.random.normal((1, NT, 3 * H * 128)).astype(mx.bfloat16) * 0.2
        xv = mx.random.normal((1, NT, 3 * H * 64)).astype(mx.bfloat16) * 0.2
        cs = mx.random.normal((1, 3, c_all)).astype(mx.bfloat16) * 0.1
        cw = mx.random.normal((c_all, 4, 1)).astype(mx.bfloat16) * 0.1
        alpha = mx.random.normal((1, NT, H)).astype(mx.bfloat16) * 0.1
        dt_bias = mx.zeros((H,), dtype=mx.float32)
        ssm_a = -mx.ones((H,), dtype=mx.float32)
        b_logit = mx.random.normal((1, NT, 3 * H)).astype(mx.bfloat16) * 0.1
        gate = mx.random.normal((1, NT, H * 64)).astype(mx.bfloat16) * 0.2
        ss = mx.random.normal((1, H, 64, 128)).astype(mx.float32) * 0.05
        sn = mx.ones((H * 64,), dtype=mx.bfloat16)
        mx.eval(xq, xk, xv, cs, cw, alpha, dt_bias, ssm_a, b_logit, gate, ss, sn)

        y_ref, c_ref, s_ref, m_ref = gdp_decode_fused_block(
            xq, xk, xv, cs, cw, alpha, dt_bias, ssm_a, b_logit, gate, ss, sn,
            decay_min=0.0, q_scale=128**-0.5, l2_eps=1e-6, norm_eps=1e-5, num_heads=H,
            qk_head_dim=128, v_head_dim=64, num_householder=3, conv_kernel=4,
        )
        y_par, c_par, s_par, m_par = gdp_par_fused_block(
            xq, xk, xv, cs, cw, alpha, dt_bias, ssm_a, b_logit, gate, ss, sn,
            decay_min=0.0, q_scale=128**-0.5, l2_eps=1e-6, norm_eps=1e-5, num_heads=H,
            save_mid=True,
        )
        mx.eval(y_ref, c_ref, s_ref, m_ref, y_par, c_par, s_par, m_par)
        assert mx.allclose(y_par.astype(mx.float32), y_ref.astype(mx.float32), atol=2e-2).item()
        assert mx.allclose(c_par.astype(mx.float32), c_ref.astype(mx.float32), atol=1e-3).item()
        assert mx.allclose(s_par, s_ref, atol=1e-3).item()
        assert m_par.shape == (NT, 1, H, 64, 128)
        assert mx.allclose(m_par[: NT - 1], m_ref, atol=1e-3).item()
        assert mx.allclose(m_par[NT - 1], s_par, atol=1e-3).item()

        parents = mx.array([-1, 0, 0, 1, 2, 4], dtype=mx.int32)
        y_tr, c_tr, s_tr = gdp_tree_fused_block(
            xq, xk, xv, cs, cw, alpha, dt_bias, ssm_a, b_logit, gate, ss, sn, parents,
            decay_min=0.0, q_scale=128**-0.5, l2_eps=1e-6, norm_eps=1e-5, num_heads=H,
        )
        y_fb, c_fb, s_fb = gdp_tree_fallback(
            xq, xk, xv, cs, cw, alpha, dt_bias, ssm_a, b_logit, gate, ss, sn, parents,
            decay_min=0.0, q_scale=128**-0.5, l2_eps=1e-6, norm_eps=1e-5, num_heads=H,
        )
        mx.eval(y_tr, c_tr, s_tr, y_fb, c_fb, s_fb)
        assert mx.allclose(y_tr.astype(mx.float32), y_fb.astype(mx.float32), atol=2e-2).item()
        assert mx.allclose(c_tr.astype(mx.float32), c_fb.astype(mx.float32), atol=1e-3).item()
        assert mx.allclose(s_tr, s_fb, atol=1e-3).item()

        # Also exercise NT=12 (k_step_t16 kernel) and gdp_par_fused_block validation.
        NT12 = 12
        xq12 = mx.random.normal((1, NT12, H * 128)).astype(mx.bfloat16) * 0.2
        xk12 = mx.random.normal((1, NT12, 3 * H * 128)).astype(mx.bfloat16) * 0.2
        xv12 = mx.random.normal((1, NT12, 3 * H * 64)).astype(mx.bfloat16) * 0.2
        a12 = mx.random.normal((1, NT12, H)).astype(mx.bfloat16) * 0.1
        b12 = mx.random.normal((1, NT12, 3 * H)).astype(mx.bfloat16) * 0.1
        g12 = mx.random.normal((1, NT12, H * 64)).astype(mx.bfloat16) * 0.2
        p12 = mx.array([-1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=mx.int32)
        mx.eval(xq12, xk12, xv12, a12, b12, g12, p12)
        y12, c12, s12 = gdp_tree_fused_block(
            xq12, xk12, xv12, cs, cw, a12, dt_bias, ssm_a, b12, g12, ss, sn, p12,
            decay_min=0.0, q_scale=128**-0.5, l2_eps=1e-6, norm_eps=1e-5, num_heads=H,
        )
        y12_fb, c12_fb, s12_fb = gdp_tree_fallback(
            xq12, xk12, xv12, cs, cw, a12, dt_bias, ssm_a, b12, g12, ss, sn, p12,
            decay_min=0.0, q_scale=128**-0.5, l2_eps=1e-6, norm_eps=1e-5, num_heads=H,
        )
        mx.eval(y12, c12, s12, y12_fb, c12_fb, s12_fb)
        assert mx.allclose(y12.astype(mx.float32), y12_fb.astype(mx.float32), atol=2e-2).item()
        assert mx.allclose(c12.astype(mx.float32), c12_fb.astype(mx.float32), atol=1e-3).item()
        assert mx.allclose(s12, s12_fb, atol=1e-3).item()

        with pytest.raises(ValueError, match="gdp_par_fused_block"):
            gdp_par_fused_block(
                mx.zeros((1, 17, H * 128), mx.bfloat16), xk, xv, cs, cw, alpha, dt_bias, ssm_a,
                b_logit, gate, ss, sn, decay_min=0.0, q_scale=128**-0.5, l2_eps=1e-6,
                norm_eps=1e-5, num_heads=H,
            )
    finally:
        mx.set_default_device(prev)


def test_sparse_mqa_tree_attend_and_commit():
    args = ModelArgs(
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=128,
        moe_intermediate_size=0,
        vocab_size=64,
        head_dim=32,
        indexer_n_heads=2,
        indexer_head_dim=32,
        indexer_top_k=16,
    )
    attn = NemochonkSparseMQA(args)
    attn.eval()
    for p_len in (0, 8, 24):
        c_tree = NemochonkAttnCache()
        c_path = NemochonkAttnCache()
        if p_len > 0:
            xp = mx.random.normal((1, p_len, 64), key=mx.random.key(p_len + 1), dtype=mx.bfloat16) * 0.2
            o1 = attn(xp, cache=c_tree)
            o2 = attn(xp, cache=c_path)
            mx.eval(o1, o2)
        parents = [-1, 0, 0, 1, 2]
        xt = mx.random.normal((1, 5, 64), key=mx.random.key(p_len + 50), dtype=mx.bfloat16) * 0.2
        anc = build_tree_anc_mask(parents)
        sink: list = []
        y_tree = attn(xt, cache=c_tree, tree_parents=mx.array(parents, mx.int32), tree_anc_mask=anc, ssm_verify_sink=sink)
        path = [0, 2, 4]
        commit_tree_verify_sink(sink, path)
        x_path = mx.take(xt, mx.array(path, dtype=mx.int32), axis=1)
        y_path = attn(x_path, cache=c_path)
        mx.eval(y_tree, y_path)
        y_tree_sel = mx.take(y_tree, mx.array(path, dtype=mx.int32), axis=1)
        mx.eval(y_tree_sel)
        if p_len <= args.indexer_top_k:
            assert mx.allclose(y_tree_sel.astype(mx.float32), y_path.astype(mx.float32), atol=2e-2).item()
        else:
            # In sparse mode _tree_attend keeps top_k prefix keys plus live tree ancestors.
            assert y_tree_sel.shape == y_path.shape
            assert bool(mx.all(mx.isfinite(y_tree_sel)).item())
            assert mx.allclose(y_tree_sel.astype(mx.float32), y_path.astype(mx.float32), atol=5e-2).item()
        assert c_tree.offset == c_path.offset == p_len + len(path)


def test_head_rows_kq_head_and_pi8_draft_head_patch(monkeypatch):
    import importlib.util
    from pathlib import Path

    import mlx_kquant as kq
    from gmlx.load.planar_int8 import KQuantInt8Linear
    from gmlx.spec.dflash_drafter import head_rows
    from gmlx.spec.mtp_load import _patch_draft_head_quantized, draft_head_codec

    # draft_head_codec accepts explicit codec aliases.
    monkeypatch.setenv("GMLX_DRAFT_HEAD", "q4_k")
    assert draft_head_codec() == "q4_k"
    monkeypatch.setenv("GMLX_DRAFT_HEAD", "q4_0")
    assert draft_head_codec() == "q4_0"

    # head_rows slices _kq_head closures without copying or slicing dummy scales.
    mx.random.seed(23)
    w_src = mx.random.normal((64, 256)).astype(mx.bfloat16) * 0.2
    x = mx.random.normal((1, 3, 256)).astype(mx.bfloat16) * 0.2
    for codec in ("q4_0", "q8_0", "q4_k"):
        wq, sc = kq.quantize(w_src, codec)
        mx.eval(wq, sc, x)

        def _kq_fn(h, _wq=wq, _sc=sc, _codec=codec):
            return kq.quantized_matmul(h, _wq, _sc, _codec, transpose=True)

        setattr(_kq_fn, "_kq_head", (wq, sc, codec))
        full = _kq_fn(x)
        for lo, hi in ((0, 16), (16, 40), (40, 64)):
            got = head_rows(_kq_fn, x, lo, hi)
            assert got is not None
            want = mx.concatenate([full[..., :lo], full[..., hi:]], axis=-1)
            mx.eval(got, want)
            assert mx.allclose(got.astype(mx.float32), want.astype(mx.float32), atol=2e-2).item()
        assert head_rows(_kq_fn, x, 0, 64) is None

    # _patch_draft_head_quantized skips KQuantInt8Linear for default="q8",
    # patches automatically for default="q4", honors GMLX_DRAFT_HEAD=f16, and
    # patches when explicit.
    wf = w_src.astype(mx.float32)
    qs = mx.maximum(mx.max(mx.abs(wf), axis=-1, keepdims=True) / 127.0, 1e-6)
    w8 = mx.clip(mx.round(wf / qs), -127.0, 127.0).astype(mx.int8)
    mx.eval(w8, qs)
    pi8_head = KQuantInt8Linear(256, 64)
    pi8_head.weight = w8
    pi8_head.qscale = qs.squeeze(-1)

    class _DummyDrafter:
        def __init__(self):
            self.lm_head = None

        def bind(self, target):
            self.lm_head = target.lm_head

    target = types.SimpleNamespace(lm_head=pi8_head)
    monkeypatch.delenv("GMLX_DRAFT_HEAD", raising=False)
    d_default = _DummyDrafter()
    _patch_draft_head_quantized(d_default, "lm_head")
    d_default.bind(target)
    assert d_default.lm_head is pi8_head

    d_auto_q4 = _DummyDrafter()
    _patch_draft_head_quantized(d_auto_q4, "lm_head", default="q4")
    d_auto_q4.bind(target)
    assert getattr(d_auto_q4.lm_head, "_kq_head", None) is not None
    assert d_auto_q4.lm_head._kq_head[2] == "q4_0"

    monkeypatch.setenv("GMLX_DRAFT_HEAD", "f16")
    d_f16 = _DummyDrafter()
    _patch_draft_head_quantized(d_f16, "lm_head", default="q4")
    d_f16.bind(target)
    assert d_f16.lm_head is pi8_head

    monkeypatch.setenv("GMLX_DRAFT_HEAD", "q4")
    d_q4 = _DummyDrafter()
    _patch_draft_head_quantized(d_q4, "lm_head")
    d_q4.bind(target)
    assert getattr(d_q4.lm_head, "_kq_head", None) is not None
    assert d_q4.lm_head._kq_head[2] == "q4_0"
    sliced = head_rows(d_q4.lm_head, x, 20, 44)
    assert sliced is not None
    assert sliced.shape == (1, 3, 40)

    # convert_dflash2.tensor_type keeps selector codebooks BF16 only when requested.
    script = Path(__file__).resolve().parents[2] / "scripts" / "convert_dflash2.py"
    spec = importlib.util.spec_from_file_location("convert_dflash2_test", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.tensor_type("selector_predecessor.weight", [128, 32], "q8_0", 5) == mod.Q.Q8_0
    assert (
        mod.tensor_type(
            "selector_predecessor.weight", [128, 32], "q8_0", 5, keep_selector_bf16=True
        )
        == mod.Q.BF16
    )
    assert (
        mod.tensor_type(
            "selector_successor.weight", [128, 32], "q4_0", 5, keep_selector_bf16=True
        )
        == mod.Q.BF16
    )
    assert (
        mod.tensor_type(
            "blk.0.attn_q.weight", [64, 64], "q4_0", 5, keep_selector_bf16=True
        )
        == mod.Q.Q4_0
    )


def test_sparse_tree_attend_parity_and_guards(monkeypatch):
    from gmlx.models.nemochonk.sparse_tree_attn import sparse_tree_attend

    args = ModelArgs(
        model_type="nemochonk",
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=256,
        v_head_dim=256,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_top_k=32,
    )
    L = 5
    par = [-1, 0, 0, 1, 2]
    anc = build_tree_anc_mask(par)
    q_bad = mx.zeros((1, 4, L, 64), dtype=mx.bfloat16)
    kl_bad = mx.zeros((1, 1, L, 64), dtype=mx.bfloat16)
    assert sparse_tree_attend(q_bad, None, None, None, None, 0, 0, kl_bad, kl_bad, anc, 0.125) is None

    if os.environ.get("KQUANT_FORCE_CPU") == "1" or not helpers._real_apple_gpu():
        q_cpu = mx.zeros((1, 4, L, 256), dtype=mx.bfloat16)
        kl_cpu = mx.zeros((1, 1, L, 256), dtype=mx.bfloat16)
        monkeypatch.setenv("GMLX_NEMOCHONK_FAST_TREE_ATTN", "1")
        assert sparse_tree_attend(q_cpu, None, None, None, None, 0, 0, kl_cpu, kl_cpu, anc, 0.0625) is None
        pytest.skip("requires real Apple GPU")

    prev = mx.default_device()
    try:
        mx.set_default_device(mx.gpu)
        m = NemochonkSparseMQA(args)
        m.set_dtype(mx.bfloat16)
        m.eval()
        for depth, tail in ((0, 0), (16, 0), (16, 5), (48, 5)):
            mx.random.seed(91 + depth + tail)
            c = NemochonkAttnCache()
            if depth > 0:
                c.append(
                    mx.random.normal((1, 1, depth, 256), dtype=mx.bfloat16) * 0.3,
                    mx.random.normal((1, 1, depth, 256), dtype=mx.bfloat16) * 0.3,
                    mx.random.normal((1, depth, 128), dtype=mx.bfloat16) * 0.3,
                )
            if tail > 0:
                c.append(
                    mx.random.normal((1, 1, tail, 256), dtype=mx.bfloat16) * 0.3,
                    mx.random.normal((1, 1, tail, 256), dtype=mx.bfloat16) * 0.3,
                    mx.random.normal((1, tail, 128), dtype=mx.bfloat16) * 0.3,
                )
            x = mx.random.normal((1, L, 256), dtype=mx.bfloat16) * 0.3
            q = mx.random.normal((1, 4, L, 256), dtype=mx.bfloat16) * 0.3
            kl = mx.random.normal((1, 1, L, 256), dtype=mx.bfloat16) * 0.3
            vl = mx.random.normal((1, 1, L, 256), dtype=mx.bfloat16) * 0.3
            ikl = mx.random.normal((1, L, 128), dtype=mx.bfloat16) * 0.3
            mx.eval(x, q, kl, vl, ikl)
            monkeypatch.setenv("GMLX_NEMOCHONK_FAST_TREE_ATTN", "0")
            ref = m._tree_attend(x, q, kl, vl, ikl, c, anc, None)
            monkeypatch.setenv("GMLX_NEMOCHONK_FAST_TREE_ATTN", "1")
            got = m._tree_attend(x, q, kl, vl, ikl, c, anc, None)
            mx.eval(ref, got)
            assert mx.allclose(ref.astype(mx.float32), got.astype(mx.float32), atol=2e-2).item()

        # Also test explicit sparse pages path directly over base + tail, including
        # negative and out-of-range page ids (skipped safely without OOB reads).
        kb, kt, vb, vt, bl, _ = c.kv_segments()
        pages = mx.array([[(i * 3) % (bl + c.tail_len) for i in range(16)] for _ in range(L)], dtype=mx.int32)[None]
        got_sp = sparse_tree_attend(q, kb, kt, vb, vt, bl, c.tail_len, kl, vl, anc, m.scale, pages=pages)
        assert got_sp is not None
        kp = mx.concatenate([kb[..., :bl, :], kt[..., : c.tail_len, :]], axis=2)[0, 0]
        vp = mx.concatenate([vb[..., :bl, :], vt[..., : c.tail_len, :]], axis=2)[0, 0]
        ks = mx.take(kp, pages[0].reshape(-1), axis=0).reshape(L, 1, 16, 256)
        vs = mx.take(vp, pages[0].reshape(-1), axis=0).reshape(L, 1, 16, 256)
        kc = mx.concatenate([ks, mx.broadcast_to(kl, (L, 1, L, 256))], axis=2)
        vc = mx.concatenate([vs, mx.broadcast_to(vl, (L, 1, L, 256))], axis=2)
        qb = q[0].transpose(1, 0, 2)[:, :, None, :]
        ok = mx.concatenate([mx.ones((L, 1, 1, 16), dtype=mx.bool_), anc[0, 0][:, None, None, :]], axis=-1)
        mk = mx.where(ok, mx.zeros(ok.shape, dtype=mx.bfloat16), mx.array(-float("inf"), dtype=mx.bfloat16))
        ref_sp = mx.fast.scaled_dot_product_attention(qb, kc, vc, scale=m.scale, mask=mk)[:, :, 0, :].transpose(1, 0, 2)[None]
        mx.eval(got_sp, ref_sp)
        assert mx.allclose(got_sp.astype(mx.float32), ref_sp.astype(mx.float32), atol=2e-2).item()

        bad_pg = mx.concatenate(
            [pages, mx.array([[[-1, bl + c.tail_len + 5]] * L], dtype=mx.int32)], axis=-1
        )
        got_oob = sparse_tree_attend(q, kb, kt, vb, vt, bl, c.tail_len, kl, vl, anc, m.scale, pages=bad_pg)
        assert got_oob is not None
        mx.eval(got_oob)
        assert mx.allclose(got_oob.astype(mx.float32), ref_sp.astype(mx.float32), atol=2e-2).item()

        # Sparse call on empty cache (bl=0, tl=0) skips all pages cleanly.
        empty_pg = mx.full((1, L, 4), 3, dtype=mx.int32)
        got_empty = sparse_tree_attend(q, None, None, None, None, 0, 0, kl, vl, anc, m.scale, pages=empty_pg)
        ref_empty = sparse_tree_attend(q, None, None, None, None, 0, 0, kl, vl, anc, m.scale)
        assert got_empty is not None and ref_empty is not None
        mx.eval(got_empty, ref_empty)
        assert mx.allclose(got_empty.astype(mx.float32), ref_empty.astype(mx.float32), atol=1e-4).item()

        # Cover NSG=8 (n_pref > 512), D=128, float16, and L=32.
        kb_big = mx.random.normal((1, 1, 520, 128), dtype=mx.float16) * 0.2
        vb_big = mx.random.normal((1, 1, 520, 128), dtype=mx.float16) * 0.2
        q_big = mx.random.normal((1, 2, 32, 128), dtype=mx.float16) * 0.2
        kl_big = mx.random.normal((1, 1, 32, 128), dtype=mx.float16) * 0.2
        vl_big = mx.random.normal((1, 1, 32, 128), dtype=mx.float16) * 0.2
        anc32 = build_tree_anc_mask([-1] + [i // 2 for i in range(31)])
        mx.eval(kb_big, vb_big, q_big, kl_big, vl_big, anc32)
        got_big = sparse_tree_attend(q_big, kb_big, None, vb_big, None, 520, 0, kl_big, vl_big, anc32, 128**-0.5)
        assert got_big is not None
        k_cat = mx.concatenate([kb_big, kl_big], axis=2)
        v_cat = mx.concatenate([vb_big, vl_big], axis=2)
        ok_big = mx.concatenate([mx.ones((1, 1, 32, 520), dtype=mx.bool_), anc32.astype(mx.bool_).reshape(1, 1, 32, 32)], axis=-1)
        m_big = mx.where(ok_big, mx.zeros(ok_big.shape, dtype=mx.float16), mx.array(-float("inf"), dtype=mx.float16))
        ref_big = mx.fast.scaled_dot_product_attention(q_big, k_cat, v_cat, scale=128**-0.5, mask=m_big)
        mx.eval(got_big, ref_big)
        assert mx.allclose(got_big.astype(mx.float32), ref_big.astype(mx.float32), atol=5e-3).item()

        # Shape, dtype, and limit guards return None.
        assert sparse_tree_attend(q, None, kb, vb, vt, bl, c.tail_len, kl, vl, anc, m.scale) is None
        assert sparse_tree_attend(q, kb, kt, vb, vt, bl, c.tail_len, kl.astype(mx.float16), vl, anc, m.scale) is None
        assert sparse_tree_attend(q.astype(mx.float32), kb.astype(mx.float32), None, vb.astype(mx.float32), None, bl, 0, kl.astype(mx.float32), vl.astype(mx.float32), anc, m.scale) is None
        assert sparse_tree_attend(mx.zeros((2, 4, L, 256), dtype=mx.bfloat16), None, None, None, None, 0, 0, kl, vl, anc, m.scale) is None
        assert sparse_tree_attend(q, kb, kt, vb, vt, bl, c.tail_len, kl, vl, anc[:, :, :1, :], m.scale) is None
        anc33 = build_tree_anc_mask([-1] + [i // 2 for i in range(32)])
        assert sparse_tree_attend(mx.zeros((1, 2, 33, 128), dtype=mx.float16), None, None, None, None, 0, 0, mx.zeros((1, 1, 33, 128), dtype=mx.float16), mx.zeros((1, 1, 33, 128), dtype=mx.float16), anc33, 0.1) is None

        # Verify opt-out env guard returns None.
        monkeypatch.setenv("GMLX_NEMOCHONK_FAST_TREE_ATTN", "0")
        assert sparse_tree_attend(q, kb, kt, vb, vt, bl, c.tail_len, kl, vl, anc, m.scale) is None
    finally:
        mx.set_default_device(prev)


def test_tree_walk_cb_gpu_zerosync_parity_and_guard(monkeypatch):
    from gmlx.models.nemochonk.mtp import NemochonkSpecHooks
    from gmlx.spec import tree_dflash2 as td

    # Host guards: mx.array tree_parents requires matching tree_anc_mask and int32 shape.
    with pytest.raises(ValueError, match="tree_anc_mask"):
        NemochonkSpecHooks().speculative_verify_tree(
            mx.zeros((1, 2), dtype=mx.int32),
            mx.array([-1, 0], dtype=mx.int32),
            [],
        )
    with pytest.raises(ValueError, match="int32"):
        NemochonkSpecHooks().speculative_verify_tree(
            mx.zeros((1, 2), dtype=mx.int32),
            mx.array([-1, 0], dtype=mx.float32),
            [],
            tree_anc_mask=mx.zeros((1, 1, 2, 2), dtype=mx.bool_),
        )
    with pytest.raises(ValueError, match="tree_anc_mask must have shape"):
        NemochonkSpecHooks().speculative_verify_tree(
            mx.zeros((1, 2), dtype=mx.int32),
            mx.array([-1, 0], dtype=mx.int32),
            [],
            tree_anc_mask=mx.zeros((1, 1, 3, 3), dtype=mx.bool_),
        )

    if os.environ.get("KQUANT_FORCE_CPU") == "1" or not helpers._real_apple_gpu():
        pytest.skip("requires real Apple GPU")

    prev = mx.default_device()
    try:
        mx.set_default_device(mx.gpu)
        V, K, R, L = 128, 16, 32, 8
        mx.random.seed(211)
        unary = mx.random.normal((L, K), dtype=mx.bfloat16)
        hp = mx.random.normal((L, R), dtype=mx.bfloat16) * 0.2
        cands = mx.tile(mx.arange(K, dtype=mx.int32)[None], (L, 1))
        pw = mx.random.normal((V, R), dtype=mx.bfloat16) * 0.1
        sw = mx.random.normal((V, R), dtype=mx.bfloat16) * 0.1
        anc_tok = mx.array([5], dtype=mx.int32)
        mx.eval(unary, hp, cands, pw, sw, anc_tok)

        for max_n in (3, 5, 7, 15):
            par = mx.array([float(max_n), 8.0, 4.0, 0.01, 1.0, 0.0, float(V)], dtype=mx.float32)
            ot, op, _, oc = td._tree_walk_cb_kernel()(
                inputs=[unary, hp, cands, pw, sw, anc_tok, par],
                template=[("T", mx.bfloat16), ("C", mx.bfloat16), ("L", L), ("K", K), ("R", R), ("TG", 256)],
                grid=(256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(max_n,), (max_n,), (max_n,), (1,)],
                output_dtypes=[mx.int32, mx.int32, mx.float32, mx.int32],
            )
            nt = max_n + 1
            ot2, op2, _, oc2, vt, vp, va = td._tree_walk_cb_gpu_kernel()(
                inputs=[unary, hp, cands, pw, sw, anc_tok, par],
                template=[("T", mx.bfloat16), ("C", mx.bfloat16), ("L", L), ("K", K), ("R", R), ("TG", 256)],
                grid=(256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(max_n,), (max_n,), (max_n,), (1,), (1, nt), (nt,), (1, 1, nt, nt)],
                output_dtypes=[mx.int32, mx.int32, mx.float32, mx.int32, mx.int32, mx.int32, mx.bool_],
            )
            mx.eval(ot, op, oc, ot2, op2, oc2, vt, vp, va)
            n = int(oc[0].item())
            assert int(oc2[0].item()) == n
            vt_ref = [5] + ot.tolist()[:n] + [5] * (max_n - n)
            vp_ref = [-1] + [p + 1 for p in op.tolist()[:n]] + [0] * (max_n - n)
            assert vt[0].tolist() == vt_ref
            assert vp.tolist() == vp_ref
            assert mx.array_equal(va, build_tree_anc_mask(vp_ref)).item()

        # Verify tree_dflash2_round ZEROSYNC=1 matches ZEROSYNC=0.
        class _Cfg:
            block_size = 8
            mask_token_id = 1

        class _Sel:
            top_k = K
            score_cap = 0.0
            hidden_projection = nn.Identity()
            predecessor_codebook = nn.Embedding(V, R)
            successor_codebook = nn.Embedding(V, R)

        sel = _Sel()
        sel.predecessor_codebook.weight = pw
        sel.successor_codebook.weight = sw
        dl = mx.full((1, L, V), -10.0, dtype=mx.bfloat16)
        dl[0, :, :K] = unary
        mx.eval(dl)

        class _Drafter:
            config = _Cfg()
            candidate_selector = sel

            def note_bonus(self, _):
                pass

            def _block_tokens(self, a, bs, dt):
                return mx.array([[a] + [1] * (bs - 1)], dtype=dt)

            def _draft_hidden(self, blk):
                return mx.concatenate([mx.zeros((1, 1, R), dtype=mx.bfloat16), hp[None]], axis=1)

            def _draft_logits(self, _dh):
                return dl, None

            def _captures(self, ph):
                return ph

            def append_context(self, _c):
                pass

        expect_zs = [False]

        class _Target:
            supports_gpu_tree_verify = True

            def speculative_verify_tree(self, v_inp, v_pars, _pc, tree_anc_mask=None):
                assert isinstance(v_pars, mx.array) is expect_zs[0]
                if tree_anc_mask is not None:
                    assert tree_anc_mask.shape[-2:] == (v_inp.shape[1], v_inp.shape[1])
                return v_inp.astype(mx.float32), []

            def speculative_argmax_from_hidden(self, vh):
                return (vh.astype(mx.int32) + 1) % V

            def speculative_logits_from_hidden(self, vh):
                ids = self.speculative_argmax_from_hidden(vh)[0]
                return mx.eye(V, dtype=mx.float32)[ids][None] * 10.0

            def commit_tree_verify(self, _sink, _path):
                pass

        monkeypatch.setenv("GMLX_DFLASH2_TREE_ZEROSYNC", "0")
        expect_zs[0] = False
        e0, a0 = td.tree_dflash2_round(_Target(), _Drafter(), [], 5, max_nodes=5, cal=100.0)
        monkeypatch.setenv("GMLX_DFLASH2_TREE_ZEROSYNC", "1")
        expect_zs[0] = True
        e1, a1 = td.tree_dflash2_round(_Target(), _Drafter(), [], 5, max_nodes=5, cal=100.0)
        assert (e0, a0) == (e1, a1)

        # Sampled, defer_commit partial, logits_processors fallback, and anchor >= vocab.
        mx.random.seed(7)
        s_fn = lambda scores: mx.argmax(scores, axis=-1).reshape(-1, 1)  # noqa: E731
        es, as_, cm = td.tree_dflash2_round(
            _Target(), _Drafter(), [], 5, max_nodes=5, sampler=s_fn, temperature=1.0, defer_commit=True
        )
        assert es == e1 and as_ == a1
        cm(1)

        class _SyncOnlyTarget(_Target):
            supports_gpu_tree_verify = False

        expect_zs[0] = False
        ep, ap = td.tree_dflash2_round(
            _SyncOnlyTarget(), _Drafter(), [], 5, max_nodes=5, cal=100.0
        )
        assert (ep, ap) == (e0, a0)

        el, al = td.tree_dflash2_round(
            _Target(), _Drafter(), [], 5, max_nodes=5, cal=100.0,
            logits_processors=[lambda _h, lr: lr],
        )
        assert (el, al) == (e0, a0)

        # Anchor >= vocab emits 0 tree nodes and verifies just the anchor row.
        expect_zs[0] = True
        ev, av = td.tree_dflash2_round(_Target(), _Drafter(), [], V + 5, max_nodes=5)
        assert len(ev) == 1 and av == ev[0]
    finally:
        mx.set_default_device(prev)


def test_owned_decode_rounds_tree_dflash2_and_context_copy(monkeypatch):
    import gmlx.spec.speculative as spec
    import gmlx.spec.tree_dflash2 as td
    from gmlx.cache.kv_cache import ArraysCache

    # Verify default max_nodes (5 under ZEROSYNC=1, 15 under ZEROSYNC=0) and bad env fallback.
    seen_max: list[int] = []

    def _fake_round(lm, drafter, pc, anchor, **kw):
        seen_max.append(kw["max_nodes"])
        def _cm(_nk):
            pass
        return [anchor + 1], anchor + 1, _cm

    monkeypatch.setattr(td, "tree_dflash2_round", _fake_round)
    monkeypatch.setattr(td, "tree_dflash2_enabled", lambda _lm, _dr: True)
    monkeypatch.setattr(spec, "copy_limit", lambda _lm: 8)
    monkeypatch.setattr(spec, "generation_stream", mx.cpu)

    class _FakeLM:
        supports_tree_verify = True
        spec_rollback_width = 8

        def __init__(self):
            self.rollbacks: list[tuple[int, int]] = []
            self.cache_obj = ArraysCache(size=2)
            self.cache_obj.offset = 10

        def speculative_verify_hidden(self, v_in, prompt_cache):
            t_len = int(v_in.shape[1])
            pre_off = self.cache_obj.offset
            self.cache_obj.offset = pre_off + t_len
            # Emit target token = input token + 1 for every row, matching the copy sequence.
            sink = [{"cache": self.cache_obj, "pre_offset": pre_off, "t_len": t_len}]
            return v_in.astype(mx.float32), None, sink

        def speculative_argmax_from_hidden(self, vh):
            return vh.astype(mx.int32) + 1

        def speculative_logits_from_hidden(self, vh):
            ids = self.speculative_argmax_from_hidden(vh)[0]
            return mx.eye(64, dtype=mx.float32)[ids][None] * 12.0

        def rollback_speculative_cache(self, _pc, sink, accepted, width):
            self.rollbacks.append((int(accepted), int(width)))
            keep = max(0, int(accepted) + 1)
            for e in sink:
                e["cache"].offset = e["pre_offset"] + keep

    class _FakeDrafter:
        config = types.SimpleNamespace(block_size=16)

        def __init__(self):
            self.bonus_notes: list = []
            self.appended: list[int] = []

        def reset(self, _model):
            pass

        def set_shared_kv(self, *_a, **_kw):
            pass

        def _captures(self, vh):
            return vh

        def append_context(self, cap):
            self.appended.append(int(cap.shape[1]))

        def note_bonus(self, tok):
            self.bonus_notes.append(tok)

    monkeypatch.delenv("GMLX_DFLASH2_TREE_MAX_NODES", raising=False)
    monkeypatch.setenv("GMLX_DFLASH2_COPY", "0")
    monkeypatch.setenv("GMLX_DFLASH2_TREE_ZEROSYNC", "1")
    lm0 = _FakeLM()
    dr0 = _FakeDrafter()
    out0 = list(
        spec._owned_decode_rounds(
            None,
            dr0,
            lm0,
            [lm0.cache_obj],
            hidden=mx.zeros((1, 1, 4)),
            b=10,
            shared_kv=None,
            seed_tokens=None,
            emitted=0,
            max_tokens=1,
            sampler=None,
            draft_block_size=None,
        )
    )
    assert out0 == [11] and seen_max == [5]

    seen_max.clear()
    monkeypatch.setenv("GMLX_DFLASH2_TREE_ZEROSYNC", "0")
    list(
        spec._owned_decode_rounds(
            None,
            dr0,
            lm0,
            [lm0.cache_obj],
            hidden=mx.zeros((1, 1, 4)),
            b=10,
            shared_kv=None,
            seed_tokens=None,
            emitted=0,
            max_tokens=1,
            sampler=None,
            draft_block_size=None,
        )
    )
    assert seen_max == [15]

    seen_max.clear()
    monkeypatch.setenv("GMLX_DFLASH2_TREE_MAX_NODES", "not-an-int")
    monkeypatch.setenv("GMLX_DFLASH2_TREE_ROOT", "bad")
    monkeypatch.setenv("GMLX_DFLASH2_TREE_DEEP", "bad")
    monkeypatch.setenv("GMLX_DFLASH2_TREE_MIN_PROB", "bad")
    monkeypatch.setenv("GMLX_DFLASH2_TREE_CAL", "bad")
    list(
        spec._owned_decode_rounds(
            None,
            dr0,
            lm0,
            [lm0.cache_obj],
            hidden=mx.zeros((1, 1, 4)),
            b=10,
            shared_kv=None,
            seed_tokens=None,
            emitted=0,
            max_tokens=1,
            sampler=None,
            draft_block_size=None,
        )
    )
    assert seen_max == [15]

    # Exercise GMLX_DFLASH2_COPY=1 with RollingSuffixCopy: copy verify (greedy + sampled),
    # partial yield rollback, and n_keep == 0 full rollback restoring cache.offset.
    monkeypatch.delenv("GMLX_DFLASH2_TREE_MAX_NODES", raising=False)
    monkeypatch.setenv("GMLX_DFLASH2_TREE_ZEROSYNC", "1")
    monkeypatch.setenv("GMLX_DFLASH2_COPY", "1")
    monkeypatch.setenv("GMLX_CONTEXT_COPY_ROLLING", "1")
    monkeypatch.setenv("GMLX_CONTEXT_COPY_KEY", "2")
    monkeypatch.setenv("GMLX_CONTEXT_COPY_MIN", "2")
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 2]

    # Greedy full copy accept + partial yield close after 2 tokens.
    lm1 = _FakeLM()
    dr1 = _FakeDrafter()
    gen = spec._owned_decode_rounds(
        None,
        dr1,
        lm1,
        [lm1.cache_obj],
        hidden=mx.zeros((1, 1, 4)),
        b=3,
        shared_kv=None,
        seed_tokens=None,
        emitted=0,
        max_tokens=6,
        sampler=None,
        draft_block_size=None,
        copy_prompt=prompt,
    )
    got = [next(gen), next(gen)]
    gen.close()
    assert got == [4, 5]
    assert lm1.rollbacks[-1][0] == 1
    assert lm1.cache_obj.offset == 12
    assert dr1.appended[-1] == 2

    # Sampled copy accept path.
    lm2 = _FakeLM()
    dr2 = _FakeDrafter()
    sampler_fn = lambda sc: mx.argmax(sc, axis=-1).reshape(-1, 1)  # noqa: E731
    got_s = list(
        spec._owned_decode_rounds(
            None,
            dr2,
            lm2,
            [lm2.cache_obj],
            hidden=mx.zeros((1, 1, 4)),
            b=3,
            shared_kv=None,
            seed_tokens=None,
            emitted=0,
            max_tokens=4,
            sampler=sampler_fn,
            draft_block_size=None,
            copy_prompt=prompt,
        )
    )
    assert got_s == [4, 5, 6, 7]
    assert dr2.appended[-1] == 4

    # n_keep == 0 full rollback when caller aborts before yielding.
    class _AbortCopy:
        rounds = 0
        copied = 0
        accepted = 0

        def extend(self, _toks):
            pass

        def propose(self, _lo, _hi):
            return [4, 5, 6]

        def record(self, _c, _a, _dt):
            self.rounds += 1

        def drafted(self, _n, _dt):
            pass

    monkeypatch.setattr(spec, "RollingSuffixCopy", lambda *_a, **_kw: _AbortCopy())
    lm4 = _FakeLM()
    dr4 = _FakeDrafter()
    start_off = lm4.cache_obj.offset
    orig_vh = lm4.speculative_verify_hidden

    def _vh_abort(v_in, pc):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        lm4.speculative_verify_hidden = _vh_abort
        next(
            spec._owned_decode_rounds(
                None,
                dr4,
                lm4,
                [lm4.cache_obj],
                hidden=mx.zeros((1, 1, 4)),
                b=3,
                shared_kv=None,
                seed_tokens=None,
                emitted=0,
                max_tokens=4,
                sampler=None,
                draft_block_size=None,
                copy_prompt=prompt,
            )
        )
    assert lm4.cache_obj.offset == start_off
    # Direct _t_commit(0) test via empty _t_toks slice (round_pos mutation aborts before yield).
    lm5 = _FakeLM()
    dr5 = _FakeDrafter()
    lm5.speculative_verify_hidden = orig_vh

    class _BoomPos(list):
        def __setitem__(self, idx, val):
            raise GeneratorExit()

    with pytest.raises(GeneratorExit):
        next(
            spec._owned_decode_rounds(
                None,
                dr5,
                lm5,
                [lm5.cache_obj],
                hidden=mx.zeros((1, 1, 4)),
                b=3,
                shared_kv=None,
                seed_tokens=None,
                emitted=0,
                max_tokens=4,
                sampler=None,
                draft_block_size=None,
                copy_prompt=prompt,
                round_pos=_BoomPos([0, 0]),
            )
        )
    assert lm5.rollbacks == [(-1, 4)]
    assert lm5.cache_obj.offset == 10
    assert dr5.appended == []
