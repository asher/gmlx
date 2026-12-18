# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Unit tests for opt-in-only Round 2 features (all strictly off by default):
- GMLX_DS41_INDEXER_KV_Q8: 8-bit quantized indexer key pool
- GMLX_SPEC_TYPICAL_ACCEPT: Medusa typical speculative acceptance
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from gmlx._vendor.mlx_lm.sample_utils import make_sampler
from gmlx.cache.kv_policy import arm_stack, resolve_kv_quant_policy
from gmlx.models.deepseek_v41.model import (
    Model as DS41LM,
    ModelArgs as DS41Args,
)
from gmlx.spec.mtp_load import _stamp_mtp_width_cap
from gmlx.spec.speculative import (
    _stoch_walk_graph,
    _typical_accept_eps,
    _typical_accept_mask,
    annotate_sampling_params,
    set_typical_accept,
    typical_accept_threshold,
)


def _mini_ds41_args() -> DS41Args:
    return DS41Args(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        n_shared_experts=1,
        n_routed_experts=8,
        num_experts_per_tok=4,
        q_lora_rank=32,
        o_lora_rank=32,
        o_groups=2,
        qk_rope_head_dim=8,
        head_dim=64,
        index_n_heads=4,
        index_head_dim=128,
        index_topk=16,
        sliding_window=8,
        compress_ratios=[0, 1],
        kv_source_layers=[1],
        index_key_layers=[1],
        index_source_layers=[1],
        hc_mult=2,
        hc_sinkhorn_iters=2,
    )


def test_optin_indexer_kv_q8_default_off_and_on(monkeypatch):
    """GMLX_DS41_INDEXER_KV_Q8 is off by default. When enabled, idx_pool
    quantizes to 8-bit group-32 storage, cuts footprint by ~44%, returns fp16
    rows on read, supports trim(), and preserves high top-k recall."""
    args = _mini_ds41_args()
    lm = DS41LM(args)

    # Default off
    monkeypatch.delenv("GMLX_DS41_INDEXER_KV_Q8", raising=False)
    c_off = lm.make_cache()
    idx_off = c_off[1][2]
    assert not idx_off.is_quantized

    # Opt-in on
    monkeypatch.setenv("GMLX_DS41_INDEXER_KV_Q8", "1")
    c_on = lm.make_cache()
    idx_on = c_on[1][2]
    assert idx_on.is_quantized

    rng = np.random.default_rng(42)
    P, D = 256, 128
    keys = mx.array((rng.standard_normal((1, P, D)) * 0.5).astype(np.float16))
    mx.eval(keys)

    fp16_out = idx_off.update_and_fetch(keys)
    q8_out = idx_on.update_and_fetch(keys)
    mx.eval(fp16_out, q8_out)
    assert q8_out.dtype == mx.float16
    assert q8_out.shape == fp16_out.shape

    # Storage footprint drops significantly vs FP16
    fp16_bytes = idx_off._pbuf[:, :P].nbytes
    q8_bytes = sum(t[:, :P].nbytes for t in idx_on._pbuf)
    assert q8_bytes < fp16_bytes * 0.65

    # Top-16 scoring recall against random queries stays >= 95%
    q = mx.array((rng.standard_normal((1, 8, D)) * 0.5).astype(np.float32))
    s_ref = np.array((q @ fp16_out.astype(mx.float32).swapaxes(-1, -2))[0])
    s_q8 = np.array((q @ q8_out.astype(mx.float32).swapaxes(-1, -2))[0])
    recalls = []
    for i in range(8):
        top_r = set(np.argsort(-s_ref[i])[:16].tolist())
        top_q = set(np.argsort(-s_q8[i])[:16].tolist())
        recalls.append(len(top_r & top_q) / 16.0)
    assert float(np.mean(recalls)) >= 0.95, f"low top-16 recall: {recalls}"

    # Rollback/trim works cleanly under quantized storage
    z = mx.zeros((1, 2, 0), dtype=mx.float16)
    idx_on.accumulate_windows(z, z, P)
    idx_on.update_and_fetch(keys[:, :2])
    assert idx_on.offset == P + 2
    assert idx_on.trim(2) == 2
    assert idx_on.offset == P


def test_optin_typical_accept_default_off_and_on(monkeypatch):
    """GMLX_SPEC_TYPICAL_ACCEPT is 0.0 (off) by default. When enabled, it
    accepts high-probability typical drafts even when standard rejection would
    reject, rejects zero-probability masked tokens, and ignores non-finite
    env strings."""
    monkeypatch.delenv("GMLX_SPEC_TYPICAL_ACCEPT", raising=False)
    assert _typical_accept_eps() == 0.0
    for bad in ("inf", "-inf", "nan", "-0.1", "bogus"):
        monkeypatch.setenv("GMLX_SPEC_TYPICAL_ACCEPT", bad)
        assert _typical_accept_eps() == 0.0
    monkeypatch.delenv("GMLX_SPEC_TYPICAL_ACCEPT", raising=False)

    # Zero-probability (grammar/top-k masked) token is never accepted even
    # when delta * exp(-H) underflows to 0.
    p_flat = mx.full((1, 4), 0.25, dtype=mx.float32)
    mask_zero = _typical_accept_mask(
        p_flat, mx.array([0.0], dtype=mx.float32), 1e-300
    )
    mx.eval(mask_zero)
    assert not bool(mask_zero[0].item())

    sampler = make_sampler(temp=1.0, top_p=1.0)
    annotate_sampling_params(sampler, temp=1.0, top_p=1.0, top_k=0, min_p=0.0)

    # Target favors tok 0 (p~0.55) and tok 1 (p~0.35), tiny mass on tok 3 (p~0.01)
    row = mx.array([2.0, 1.55, 0.2, -2.0], dtype=mx.float32)
    logits = mx.stack([row, row, row], axis=0)
    # Proposal puts q=1.0 on draft tokens [1, 3]:
    # standard p/q accepts tok 1 with prob ~0.35, tok 3 with prob ~0.01.
    draft_row = mx.array([1, 3], dtype=mx.int32)
    q_rows = [
        mx.array([0.0, 1.0, 0.0, 0.0], dtype=mx.float32),
        mx.array([0.0, 0.0, 0.0, 1.0], dtype=mx.float32),
    ]

    # Default off: standard rejection sampling (tok 1 accepted ~35% of trials)
    mx.random.seed(9)
    acc0_off = 0
    for _ in range(200):
        acc, _, _ = _stoch_walk_graph(sampler, logits, draft_row, q_rows)
        mx.eval(acc)
        acc0_off += int(acc[0].item())
    assert 40 < acc0_off < 110, f"expected ~70/200 accepts off, got {acc0_off}"

    # Opt-in on (eps=0.20): tok 1 (p~0.35 >= 0.20) is accepted on every trial,
    # while tok 3 (p~0.01 << tau) is almost always rejected.
    monkeypatch.setenv("GMLX_SPEC_TYPICAL_ACCEPT", "0.20")
    mx.random.seed(9)
    acc0_on = 0
    acc1_on = 0
    for _ in range(200):
        acc, _, _ = _stoch_walk_graph(sampler, logits, draft_row, q_rows)
        mx.eval(acc)
        acc0_on += int(acc[0].item())
        acc1_on += int(acc[1].item())
    assert acc0_on == 200, f"expected 200/200 typical accepts for tok 1, got {acc0_on}"
    assert acc1_on < 15, f"expected low-prob tok 3 mostly rejected, got {acc1_on}"


def test_indexer_kv_q8_stays_fp16_under_kv_bits_and_respects_optin(monkeypatch):
    """Unset, 0, off, and false keep idx_pool fp16 even under kv_bits;
    GMLX_DS41_INDEXER_KV_Q8=1 (or true/on) opts in to 8-bit group-32 and
    survives batch round-trip; malformed values warn and keep fp16."""
    args = _mini_ds41_args()
    lm = DS41LM(args)

    # Unset and false words keep fp16 even when load.kv_bits arms the stack
    for raw in (None, "0", "false", "off"):
        if raw is None:
            monkeypatch.delenv("GMLX_DS41_INDEXER_KV_Q8", raising=False)
        else:
            monkeypatch.setenv("GMLX_DS41_INDEXER_KV_Q8", raw)
        c = lm.make_cache()
        idx_c = c[1][2]
        assert not idx_c.is_quantized
        assert not idx_c.quantizable
        pol = resolve_kv_quant_policy(c, kv_bits=8, kv_group_size=64, mode="single")
        arm_stack(c, pol, hold=False)
        assert not idx_c.is_quantized

    # Malformed value warns and keeps fp16
    monkeypatch.setenv("GMLX_DS41_INDEXER_KV_Q8", "bogus")
    with pytest.warns(UserWarning, match="GMLX_DS41_INDEXER_KV_Q8"):
        c_bad = lm.make_cache()
    assert not c_bad[1][2].is_quantized

    # Explicit =1 / true arms 8-bit group-32 and preserves it across to_batch -> extract
    for raw in ("1", "true", "on"):
        monkeypatch.setenv("GMLX_DS41_INDEXER_KV_Q8", raw)
        c_q8 = lm.make_cache()
        idx_q8 = c_q8[1][2]
        assert idx_q8.is_quantized
        assert idx_q8.fixed_quant == (32, 8)
        bc = idx_q8.to_batch([0])
        extracted = bc.extract(0)
        assert extracted.is_quantized
        assert extracted._qbits == 8 and extracted._qgroup == 32
        assert extracted.fixed_quant == (32, 8)


def test_indexer_fixed_quant_batch_merge_extend_repack_and_apc(tmp_path):
    """DS4BatchPoolingCache merge/extend never drops the fixed_quant guard to
    allow arbitrary kv_bits (such as 4-bit), in-place repacking honors
    fixed_quant, and APC clone/disk round-trip preserves fixed_quant."""
    from gmlx.cache.apc_pooling import install_pooling_apc_support
    from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache, DS4PoolingCache

    # 1. In-place repacking when rows already landed honors fixed_quant=(32, 8)
    p = DS4PoolingCache(1, batch_prefill=True)
    p.fixed_quant = (32, 8)
    rows = mx.ones((1, 4, 128), dtype=mx.float16)
    p.append_pooled(rows)
    assert not p.is_quantized
    p.quantize_storage(group_size=64, bits=4)
    assert p.is_quantized and p._qbits == 8 and p._qgroup == 32

    # 2. Matching merge preserves fixed_quant and quantizable=True
    a = DS4PoolingCache(1, batch_prefill=True)
    b = DS4PoolingCache(1, batch_prefill=True)
    a.fixed_quant = (32, 8)
    b.fixed_quant = (32, 8)
    m_same = DS4BatchPoolingCache.merge([a, b])
    e0 = m_same.extract(0)
    assert e0.quantizable and e0.fixed_quant == (32, 8)

    # 3. Mismatched merge (e.g. Q8 idx_pool + legacy unquantized shard) disables
    # quantizable rather than exposing the pool to 4-bit quantization.
    legacy = DS4PoolingCache(1, batch_prefill=True)
    legacy.quantizable = True  # fixed_quant is None
    m_mix = DS4BatchPoolingCache.merge([p, legacy])
    e_mix = m_mix.extract(0)
    assert not e_mix.quantizable
    assert e_mix.fixed_quant is None

    # 4. Mismatched extend (active Q8 batch + legacy quantizable=False batch)
    # also disables quantizable and clears fixed_quant safely.
    b_q8 = p.to_batch([0])
    b_old = DS4PoolingCache(1, batch_prefill=True)
    b_old.quantizable = False
    b_q8.extend(b_old.to_batch([0]))
    e_ext = b_q8.extract(0)
    assert not e_ext.quantizable
    assert e_ext.fixed_quant is None

    # 5. APC clone_entry and snap/load round-trip preserve fixed_quant=(32, 8).
    install_pooling_apc_support()
    from helpers import apc_disk_restore

    from gmlx._vendor.mlx_vlm import apc

    p_fp16 = DS4PoolingCache(1, batch_prefill=True)
    p_fp16.fixed_quant = (32, 8)
    p_fp16.append_pooled(rows)
    ev: list = []
    cloned = apc._clone_cache_entry_for_apc(
        p_fp16, min_capacity_tokens=None, eval_targets=ev
    )
    if ev:
        mx.eval(*ev)
    assert cloned.fixed_quant == (32, 8)

    (loaded,) = apc_disk_restore(tmp_path, [p_fp16], [1, 2, 3, 4])
    assert loaded.fixed_quant == (32, 8)


def test_cli_overlay_and_chat_auto_server_for_typical_accept(monkeypatch):
    """CLI explicit --typical-accept wins over config typical_accept; unset
    CLI takes config typical_accept (including 0.0); chat _auto_server refuses
    to attach to a running server when --typical-accept is passed."""
    import argparse
    from gmlx.commands.cli import _apply_resolved_to_args, add_speculative_args
    from gmlx.config import ResolvedModel
    from gmlx.tui import chat as chat_mod

    ap = argparse.ArgumentParser()
    add_speculative_args(ap)

    rm_on = ResolvedModel(
        id="m", path="/m.gguf", sampling={}, load={}, cache={}, system=None,
        speculative=True, mmproj=None, draft_gguf=None, pin=False, ttl_s=None,
        typical_accept=0.15,
    )
    # Explicit CLI --typical-accept 0 wins over config 0.15
    ns_exp = ap.parse_args(["--typical-accept", "0"])
    _apply_resolved_to_args(ns_exp, rm_on, explicit={"typical_accept"})
    assert ns_exp.typical_accept == 0.0

    # Unset CLI inherits config 0.15 (or config 0.0 opt-out)
    ns_inh = ap.parse_args([])
    _apply_resolved_to_args(ns_inh, rm_on, explicit=set())
    assert ns_inh.typical_accept == 0.15

    rm_off = ResolvedModel(
        id="m", path="/m.gguf", sampling={}, load={}, cache={}, system=None,
        speculative=True, mmproj=None, draft_gguf=None, pin=False, ttl_s=None,
        typical_accept=0.0,
    )
    ns_off = ap.parse_args([])
    _apply_resolved_to_args(ns_off, rm_off, explicit=set())
    assert ns_off.typical_accept == 0.0

    # chat _auto_server declines auto-attach before probing any server when
    # --typical-accept is passed.
    import gmlx.serve.lifecycle as lifecycle_mod

    def _no_probe(*_a, **_kw):
        raise AssertionError("should not probe server when --typical-accept is set")

    monkeypatch.setattr(lifecycle_mod, "auto_target", _no_probe)
    chat_ap = chat_mod._build_parser("gmlx chat")
    chat_args = chat_ap.parse_args(["my-model", "--typical-accept", "0.15"])
    assert not chat_mod._auto_server(chat_args, chat_ap)


def test_typical_accept_precedence_and_drafter_stamp(monkeypatch):
    """Precedence: per-model drafter.typical_accept (including 0.0 opt-out) >
    set_typical_accept (CLI/server config) > GMLX_SPEC_TYPICAL_ACCEPT > 0.0."""
    try:
        set_typical_accept(None)
        monkeypatch.delenv("GMLX_SPEC_TYPICAL_ACCEPT", raising=False)
        assert typical_accept_threshold() == 0.0

        # Env applies when neither server nor model sets a value
        monkeypatch.setenv("GMLX_SPEC_TYPICAL_ACCEPT", "0.12")
        assert typical_accept_threshold() == 0.12

        # Server/CLI override wins over env (including explicit 0.0)
        set_typical_accept(0.15)
        assert typical_accept_threshold() == 0.15
        set_typical_accept(0.0)
        assert typical_accept_threshold() == 0.0

        # Per-model drafter stamp wins over server and env
        set_typical_accept(0.15)
        d_inherit = SimpleNamespace()
        monkeypatch.setenv("MLX_VLM_GGUF_TYPICAL_ACCEPT", "")
        _stamp_mtp_width_cap(d_inherit, "deepseek_v41")
        assert d_inherit.typical_accept is None
        assert typical_accept_threshold(d_inherit) == 0.15

        d_model = SimpleNamespace()
        monkeypatch.setenv("MLX_VLM_GGUF_TYPICAL_ACCEPT", "0.08")
        _stamp_mtp_width_cap(d_model, "deepseek_v41")
        assert d_model.typical_accept == 0.08
        assert typical_accept_threshold(d_model) == 0.08

        d_optout = SimpleNamespace()
        monkeypatch.setenv("MLX_VLM_GGUF_TYPICAL_ACCEPT", "0.0")
        _stamp_mtp_width_cap(d_optout, "deepseek_v41")
        assert d_optout.typical_accept == 0.0
        assert typical_accept_threshold(d_optout) == 0.0

        for bad in (True, -0.1, 1.5, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                set_typical_accept(bad)
    finally:
        set_typical_accept(None)


def test_malformed_spec_env_vars_warn_once(monkeypatch, caplog):
    """Malformed GMLX_SPEC_TYPICAL_ACCEPT and GMLX_MTP_DRAFT_SHARP each log
    one warning instead of silently dropping or flooding every round."""
    import logging

    import gmlx.spec.speculative as spec

    monkeypatch.setattr(spec, "_TYPICAL_ACCEPT_WARNED", set())
    monkeypatch.setattr(spec, "_STOCH_DRAFT_CACHE", {})

    with caplog.at_level(logging.WARNING, logger="gmlx.spec.speculative"):
        monkeypatch.setenv("GMLX_SPEC_TYPICAL_ACCEPT", "0")
        assert _typical_accept_eps() == 0.0
        assert not caplog.records

        monkeypatch.setenv("GMLX_SPEC_TYPICAL_ACCEPT", "1.5")
        assert _typical_accept_eps() == 0.0
        assert _typical_accept_eps() == 0.0
        typ_warns = [r for r in caplog.records if "GMLX_SPEC_TYPICAL_ACCEPT" in r.message]
        assert len(typ_warns) == 1

        monkeypatch.setenv("GMLX_MTP_DRAFT_SHARP", "0:20:0.95")
        cfg1 = spec._stoch_draft_cfg()
        cfg2 = spec._stoch_draft_cfg()
        assert cfg1 == cfg2 == spec._STOCH_DRAFT_DEFAULT
        sharp_warns = [r for r in caplog.records if "GMLX_MTP_DRAFT_SHARP" in r.message]
        assert len(sharp_warns) == 1
