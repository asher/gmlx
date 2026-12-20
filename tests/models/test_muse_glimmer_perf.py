# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Muse Glimmer fused ops, whole-layer bound replay, and batched DFlash-2 rollback."""

from __future__ import annotations

import os
import types

import mlx.core as mx
import pytest

from gmlx.cache.kv_append import mark_ring_own, ring_owned
from gmlx.cache.kv_cache import (
    BatchKVCache,
    BatchRotatingKVCache,
    BufferedRotatingKVCache,
    KVCache,
    MTP_UNDO_WIDTH,
)
from gmlx.models.kq_levers import gpu_stream_key
from gmlx.models.muse_glimmer import model as mg
from gmlx.models.muse_glimmer import records as mg_rec
from gmlx.models.muse_glimmer.model import ModelArgs
from gmlx.models.muse_glimmer.mtp import MuseGlimmerSpecLM
from tests.helpers import _real_apple_gpu

_CAPTURE = (1, 3)


def _gpu_available() -> bool:
    return (
        os.environ.get("KQUANT_FORCE_CPU", "0") != "1"
        and _real_apple_gpu()
        and mx.default_device().type == mx.DeviceType.gpu
    )


def _build_lm(seed: int = 17, sliding_window: int = 16, dtype=mx.bfloat16):
    mx.random.seed(seed)
    args = ModelArgs(
        model_type="muse_glimmer",
        hidden_size=256,
        num_hidden_layers=4,
        intermediate_size=512,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        rms_norm_eps=1e-6,
        vocab_size=128,
        max_position_embeddings=256,
        rope_theta=10000.0,
        sliding_window=sliding_window,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        tie_word_embeddings=False,
        final_logit_softcapping=30.0,
        output_multiplier=1.0,
    )
    lm = MuseGlimmerSpecLM(args)
    lm.set_dtype(dtype)
    lm.eval()
    mx.eval(lm.parameters())
    return lm, args


def _make_buffered_cache(args: ModelArgs):
    return [
        BufferedRotatingKVCache(args.sliding_window)
        if lt == "sliding_attention"
        else KVCache()
        for lt in args.layer_types
    ]


def _make_batch_cache(args: ModelArgs, left_padding):
    return [
        BatchRotatingKVCache(args.sliding_window, left_padding=list(left_padding))
        if lt == "sliding_attention"
        else BatchKVCache(left_padding=list(left_padding))
        for lt in args.layer_types
    ]


def _max_err(a: mx.array, b: mx.array) -> float:
    mx.eval(a, b)
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())


def _run_prefill_decode_verify(lm, args, prompt, dec_toks, verify_toks, use_kq, use_rec):
    prev_kq = mg._KQ_FUSED_ENV
    prev_rec = mg_rec._ON[0]
    try:
        mg._KQ_FUSED_ENV = use_kq
        mg_rec._ON[0] = use_rec
        mg_rec.invalidate()
        cache = _make_buffered_cache(args)
        lm.set_dflash_capture(_CAPTURE)
        out_p = lm(prompt, cache=cache, return_hidden=True)
        mx.eval(out_p.logits, out_p.hidden_states[0])
        outs = [out_p.logits]
        for t in dec_toks:
            o = lm(mx.array([[t]], dtype=mx.int32), cache=cache)
            mx.eval(o.logits)
            outs.append(o.logits)
        vh, _ = lm.speculative_verify_hidden(verify_toks, cache)
        vl = lm.speculative_logits_from_hidden(vh)
        mx.eval(vh, vl)
        outs.append(vl)
        return outs, vh
    finally:
        mg._KQ_FUSED_ENV = prev_kq
        mg_rec._ON[0] = prev_rec
        mg_rec.invalidate()


# --- fused ops & guards ------------------------------------------------------


def test_fused_ops_match_stock_decode_and_verify():
    lm, args = _build_lm(seed=19)
    prompt = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32)
    verify = mx.array([[11, 12, 13, 14]], dtype=mx.int32)
    ref_outs, ref_vh = _run_prefill_decode_verify(
        lm, args, prompt, [9, 10], verify, use_kq=False, use_rec=False
    )
    got_outs, got_vh = _run_prefill_decode_verify(
        lm, args, prompt, [9, 10], verify, use_kq=True, use_rec=False
    )
    for i, (r, g) in enumerate(zip(ref_outs, got_outs)):
        assert _max_err(r, g) < 5e-2, f"step {i} logits mismatch"
    # Unnormalized residual captures reach ~10 in bf16 (1 ULP = 0.0625).
    assert _max_err(ref_vh, got_vh) < 0.25


def test_missing_kq_capabilities_fallback(monkeypatch):
    """When running against an older mlx-kquant without direct qk_norm_rope or
    batched q_chunks sdpa_fa_verify, Muse Glimmer falls back cleanly."""
    lm, args = _build_lm(seed=23)
    prompt = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    verify = mx.array([[7, 8, 9, 10]], dtype=mx.int32)
    ref_outs, _ = _run_prefill_decode_verify(
        lm, args, prompt, [6], verify, use_kq=False, use_rec=False
    )
    monkeypatch.setattr(mg, "_kq_qk_norm_rope_direct", lambda: None)
    monkeypatch.setattr(mg, "_kq_sdpa_fa_verify_chunks", lambda: None)
    got_outs, _ = _run_prefill_decode_verify(
        lm, args, prompt, [6], verify, use_kq=True, use_rec=False
    )
    for r, g in zip(ref_outs, got_outs):
        assert _max_err(r, g) < 5e-2


def test_explicit_custom_mask_and_cacheless_non_causal_guards(monkeypatch):
    """_fa_verify_sdpa must never override an explicit array mask or a
    cacheless non-causal L>1 call."""
    called = []
    monkeypatch.setattr(
        mg, "_kq_sdpa_fa_verify_chunks", lambda: (lambda *a, **k: called.append(1))
    )
    monkeypatch.setattr(mg, "_on_gpu", lambda: True)
    q = mx.zeros((1, 8, 4, 64), dtype=mx.bfloat16)
    k = mx.zeros((1, 2, 4, 64), dtype=mx.bfloat16)
    v = mx.zeros((1, 2, 4, 64), dtype=mx.bfloat16)

    # Explicit array mask must bypass _fa_verify_sdpa.
    custom_mask = mx.zeros((1, 1, 4, 4), dtype=mx.bfloat16)
    assert mg._fa_verify_sdpa(q, k, v, None, 0.125, None, mask=custom_mask) is None
    # Cacheless L>1 with mask=None is non-causal; must not take causal verify.
    assert mg._fa_verify_sdpa(q, k, v, None, 0.125, None, mask=None) is None
    assert called == []


def test_shrunk_padded_single_row_preserves_mask_below_2048():
    """A 1-row BatchRotatingKVCache with leftover left_padding > 0 at kL < 2048
    must not drop its mask on B=1, qL=1 decode."""
    lm, args = _build_lm(seed=29, sliding_window=16, dtype=mx.bfloat16)
    # Prompt with 3 leading pad tokens; filter down to 1 row keeping left_padding=[3].
    bcache = _make_batch_cache(args, [0, 3])
    padded = mx.array(
        [[1, 2, 3, 4, 5, 6], [0, 0, 0, 10, 11, 12]], dtype=mx.int32
    )
    lm(padded, cache=bcache)
    for c in bcache:
        c.filter(mx.array([1], dtype=mx.int32))
    got = lm(mx.array([[13]], dtype=mx.int32), cache=bcache).logits[0, -1, :]

    scache = lm.make_cache()
    lm(mx.array([[10, 11, 12]], dtype=mx.int32), cache=scache)
    ref = lm(mx.array([[13]], dtype=mx.int32), cache=scache).logits[0, -1, :]
    assert _max_err(got, ref) < 5e-2


def test_training_mode_bypasses_inference_only_kq_ops():
    """In training mode, autograd through MuseGlimmerModel must stay on
    differentiable MLX ops without hitting inference-only kq kernels."""
    import mlx.nn as nn

    lm, _ = _build_lm(seed=33, sliding_window=16, dtype=mx.bfloat16)
    lm.train()
    x = mx.arange(1, 17, dtype=mx.int32)[None, :]

    def loss_fn(model):
        out = model(x)
        return mx.mean(out.logits.astype(mx.float32))

    val, grads = nn.value_and_grad(lm, loss_fn)(lm)
    mx.eval(val, grads)
    assert mx.isfinite(val).item()


# --- whole-layer records, bound replay & cross-stream protection -------------


def test_records_b1_decode_and_verify_parity():
    if not _gpu_available() or not mg_rec.enabled():
        pytest.skip("requires Metal GPU and mlx_kquant direct/bound replay ops")
    lm, args = _build_lm(seed=31)
    prompt = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)

    # Plain reference (records off).
    prev_rec = mg_rec._ON[0]
    try:
        mg_rec._ON[0] = False
        c_ref = lm.make_cache()
        lm(prompt, cache=c_ref)
        ref_dec = []
        for t in range(10, 17):
            o = lm(mx.array([[t]], dtype=mx.int32), cache=c_ref)
            mx.eval(o.logits)
            ref_dec.append(o.logits)

        # Recorded path (RotatingKVCache + KVCache B=1 decode).
        mg_rec._ON[0] = True
        mg_rec.invalidate()
        before_chains = mg_rec.STATS["bound_chains"]
        c_got = lm.make_cache()
        lm(prompt, cache=c_got)
        for idx, t in enumerate(range(10, 17)):
            o = lm(mx.array([[t]], dtype=mx.int32), cache=c_got)
            mx.eval(o.logits)
            assert _max_err(ref_dec[idx], o.logits) < 5e-2, f"decode step {idx}"
        st = mg_rec.stats(lm.model)
        assert st["states"].get("replay", 0) == 4
        assert st["refused"] == {}
        assert mg_rec.STATS["bound_chains"] > before_chains

        # B=1 verify L=4 with capture_layers on BufferedRotatingKVCache + KVCache.
        lm.set_dflash_capture(_CAPTURE)
        mg_rec._ON[0] = False
        cb_ref = _make_buffered_cache(args)
        lm(prompt, cache=cb_ref)
        ref_vh = []
        for s in range(5):
            toks = mx.array([[20 + s, 21 + s, 22 + s, 23 + s]], dtype=mx.int32)
            vh, _ = lm.speculative_verify_hidden(toks, cb_ref)
            mx.eval(vh)
            ref_vh.append(vh)

        mg_rec._ON[0] = True
        mg_rec.invalidate()
        before_chains = mg_rec.STATS["bound_chains"]
        cb_got = _make_buffered_cache(args)
        lm(prompt, cache=cb_got)
        for s in range(5):
            toks = mx.array([[20 + s, 21 + s, 22 + s, 23 + s]], dtype=mx.int32)
            vh, _ = lm.speculative_verify_hidden(toks, cb_got)
            mx.eval(vh)
            assert _max_err(ref_vh[s], vh) < 5e-2, f"verify step {s}"
        st_v = mg_rec.stats(lm.model)
        assert st_v["states"].get("replay", 0) == 4
        assert st_v["refused"] == {}
        assert mg_rec.STATS["bound_chains"] > before_chains
    finally:
        mg_rec._ON[0] = prev_rec
        mg_rec.invalidate()


def test_records_batch_padded_decode_and_cross_stream_isolation():
    """Record B=3 padded decode on default stream, then replay on a second GPU
    stream (mirroring gmlx.spec generation_stream). Must stay stream-isolated
    with zero rc=1 bound_call_chain refusals and tight parity vs eager."""
    if not _gpu_available() or not mg_rec.enabled():
        pytest.skip("requires Metal GPU and mlx_kquant direct/bound replay ops")
    import mlx_kquant as kq

    lm, args = _build_lm(seed=37)
    pads = [0, 2, 4]
    prompt = mx.array(
        [
            [1, 2, 3, 4, 5, 6, 7, 8],
            [0, 0, 9, 10, 11, 12, 13, 14],
            [0, 0, 0, 0, 15, 16, 17, 18],
        ],
        dtype=mx.int32,
    )
    steps = [mx.array([[20 + s], [30 + s], [40 + s]], dtype=mx.int32) for s in range(6)]

    prev_rec = mg_rec._ON[0]
    orig_cc = getattr(kq, "bound_call_chain", None)
    rc_non3 = []
    try:
        mg_rec._ON[0] = False
        c_ref = _make_batch_cache(args, pads)
        lm(prompt, cache=c_ref)
        ref_logits = []
        for x in steps:
            o = lm(x, cache=c_ref)
            mx.eval(o.logits)
            ref_logits.append(o.logits)

        mg_rec._ON[0] = True
        mg_rec.invalidate()
        if orig_cc is not None:
            def _spy(ctx, handles, carry, extras, occ, cb):
                done, rc, co, eo = orig_cc(ctx, handles, carry, extras, occ, cb)
                if rc not in (0, 3):
                    rc_non3.append((done, rc))
                return done, rc, co, eo

            kq.bound_call_chain = _spy

        # 1. Warm & replay on the default GPU stream.
        c_s0 = _make_batch_cache(args, pads)
        lm(prompt, cache=c_s0)
        for idx, x in enumerate(steps):
            o = lm(x, cache=c_s0)
            mx.eval(o.logits)
            assert _max_err(ref_logits[idx], o.logits) < 5e-2, f"s0 step {idx}"

        # 2. Run on a separate GPU stream without invalidating records.
        s2 = mx.new_stream(mx.gpu)
        with mx.stream(s2):
            c_s2 = _make_batch_cache(args, pads)
            lm(prompt, cache=c_s2)
            for idx, x in enumerate(steps):
                o = lm(x, cache=c_s2)
                mx.eval(o.logits)
                assert _max_err(ref_logits[idx], o.logits) < 5e-2, f"s2 step {idx}"
        assert rc_non3 == [], f"unexpected cross-stream bound_call_chain refusals: {rc_non3}"
        assert gpu_stream_key(3, 1, mx.bfloat16) != (3, 1, mx.bfloat16, repr(s2))
    finally:
        if orig_cc is not None:
            kq.bound_call_chain = orig_cc
        mg_rec._ON[0] = prev_rec
        mg_rec.invalidate()


def test_verify_bound_rc1_drains_session():
    """On rc == 1 (wrong stream/device) after bound work has been emitted,
    verify_bound.Session must flush and bound_wait before fallback."""
    from gmlx.models.qwen4_exp import verify_bound as vb

    events = []
    fake_kq = types.SimpleNamespace(
        bound_call=lambda sid, handle, ins: 1,
        bound_call_chain=lambda sid, hs, carry, ex, occ, cb: (1, 1, carry, [[]]),
        bound_commit=lambda sid: events.append(("commit", sid)),
        bound_wait=lambda sid: events.append(("wait", sid)),
        fused_call=lambda handle, ins: (events.append(("fused_call", handle)), ["ok"])[1],
    )

    s1 = vb.Session(fake_kq, 7)
    s1.open = True
    out = s1.call(99, [])
    assert out == ["ok"]
    assert s1.live is False
    assert events == [("commit", 7), ("wait", 7), ("fused_call", 99)]

    events.clear()
    s2 = vb.Session(fake_kq, 8)
    done, rc, _, _ = s2.call_chain([10, 11], ["c"], [[], []], [1, 1], [False, False])
    assert (done, rc) == (1, 1)
    assert s2.live is False
    assert events == [("commit", 8), ("wait", 8)]

    # Even with open=False and sent=False (prior pipelined decode in flight),
    # rc == 1 must still close and bound_wait.
    events.clear()
    s3 = vb.Session(fake_kq, 9)
    assert s3.call(55, []) == ["ok"]
    assert s3.live is False
    assert events == [("wait", 9), ("fused_call", 55)]


def test_records_invalidate_on_weight_swap_and_lora_bypass():
    if not _gpu_available() or not mg_rec.enabled():
        pytest.skip("requires Metal GPU and mlx_kquant direct/bound replay ops")
    lm, _ = _build_lm(seed=41)
    prompt = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    prev_rec = mg_rec._ON[0]
    try:
        mg_rec._ON[0] = True
        mg_rec.invalidate()
        c = lm.make_cache()
        lm(prompt, cache=c)
        for t in (5, 6, 7, 8):
            mx.eval(lm(mx.array([[t]], dtype=mx.int32), cache=c).logits)
        assert mg_rec.stats(lm.model)["records"] == 4

        # Swapping a weight array invalidates the table automatically.
        w_old = lm.model.layers[0].input_layernorm.weight
        lm.model.layers[0].input_layernorm.weight = w_old + mx.array(0.0, dtype=w_old.dtype)
        mx.eval(lm.model.layers[0].input_layernorm.weight)
        mx.eval(lm(mx.array([[9]], dtype=mx.int32), cache=c).logits)
        assert mg_rec.stats(lm.model)["records"] == 0

        # Installing a LoRA marker bypasses recording cleanly.
        object.__setattr__(lm.model.layers[0].self_attn.q_proj, "_kq_lora", object())
        mg_rec.invalidate()
        for t in (10, 11, 12):
            mx.eval(lm(mx.array([[t]], dtype=mx.int32), cache=c).logits)
        assert mg_rec.stats(lm.model)["records"] == 0
    finally:
        if hasattr(lm.model.layers[0].self_attn.q_proj, "_kq_lora"):
            delattr(lm.model.layers[0].self_attn.q_proj, "_kq_lora")
        mg_rec._ON[0] = prev_rec
        mg_rec.invalidate()


def test_buffered_rotating_state_setter_releases_ring_ownership():
    cache = BufferedRotatingKVCache(16)
    k = mx.zeros((1, 2, 4, 64), dtype=mx.bfloat16)
    v = mx.zeros((1, 2, 4, 64), dtype=mx.bfloat16)
    cache.update_and_fetch(k, v)
    mark_ring_own(cache, cache.keys, sealed=True)
    assert ring_owned(cache, cache.keys)
    snap = cache.state
    cache.state = snap
    assert not ring_owned(cache, cache.keys)


# --- batched ragged rollback & shrunk single-row rotating undo ---------------


@pytest.mark.parametrize("arm_row_ends", [False, True])
@pytest.mark.parametrize("past_window", [False, True])
def test_ragged_rollback_matches_solo_reference(arm_row_ends, past_window):
    """B=3 ragged rollback across BatchRotatingKVCache + BatchKVCache (both
    before and past the sliding window, with row_ends armed and unarmed) must
    produce the exact same next-token logits as three solo B=1 caches."""
    lm, args = _build_lm(seed=43, sliding_window=12, dtype=mx.float32)
    prompts = (
        [
            list(range(1, 17)),
            list(range(20, 34)),
            list(range(40, 52)),
        ]
        if past_window
        else [
            [1, 2, 3, 4, 5, 6],
            [7, 8, 9, 10],
            [11, 12, 13],
        ]
    )
    max_len = max(len(p) for p in prompts)
    pads = [max_len - len(p) for p in prompts]
    padded = mx.array([[0] * lp + p for lp, p in zip(pads, prompts)], dtype=mx.int32)

    bcache = _make_batch_cache(args, pads)
    if arm_row_ends:
        for c in bcache:
            if isinstance(c, BatchKVCache):
                c._row_ends_armed = True
    lm(padded, cache=bcache)

    # Verify block of 4 tokens, then ragged accept = [0, 2, 1] -> reject = [3, 1, 2].
    block = mx.array(
        [[60, 61, 62, 63], [70, 71, 72, 73], [80, 81, 82, 83]], dtype=mx.int32
    )
    accepted = [0, 2, 1]
    lm.speculative_verify_hidden(block, bcache)
    lm.rollback_speculative_cache(bcache, None, accepted, 4)

    # Check next-token logits after rollback match solo B=1 caches that only saw
    # prompt + block[:a + 1].
    next_tok = mx.array([[90], [91], [92]], dtype=mx.int32)
    got_logits = lm(next_tok, cache=bcache).logits[:, -1, :]
    mx.eval(got_logits)

    for r in range(3):
        scache = lm.make_cache()
        kept = prompts[r] + block[r, : accepted[r] + 1].tolist()
        lm(mx.array([kept], dtype=mx.int32), cache=scache)
        ref = lm(mx.array([[90 + r]], dtype=mx.int32), cache=scache).logits[0, -1, :]
        assert _max_err(got_logits[r], ref) < 5e-3, f"row {r} mismatch"


def test_shrunk_single_row_batch_rotating_rollback_past_mtp_undo_width():
    """When a batched DFlash-2 decode past sliding_window shrinks to B=1,
    prompt_cache still holds a 1-row BatchRotatingKVCache while B=1 verifies a
    block wider than MTP_UNDO_WIDTH=6. Verify rollback succeeds and matches."""
    lm, args = _build_lm(seed=47, sliding_window=12, dtype=mx.float32)
    prompt = list(range(1, 18))  # 17 > sliding_window=12 -> rotated!
    bcache = _make_batch_cache(args, [0])
    lm(mx.array([prompt], dtype=mx.int32), cache=bcache)

    block_size = MTP_UNDO_WIDTH + 4  # 10 > 6
    block = mx.array([list(range(50, 50 + block_size))], dtype=mx.int32)
    accepted = 2
    lm.speculative_verify_hidden(block, bcache)
    lm.rollback_speculative_cache(bcache, None, accepted, block_size)

    got = lm(mx.array([[99]], dtype=mx.int32), cache=bcache).logits[0, -1, :]

    scache = lm.make_cache()
    kept = prompt + block[0, : accepted + 1].tolist()
    lm(mx.array([kept], dtype=mx.int32), cache=scache)
    ref = lm(mx.array([[99]], dtype=mx.int32), cache=scache).logits[0, -1, :]
    assert _max_err(got, ref) < 1e-3


def test_ragged_rollback_two_phase_refusal_leaves_caches_untouched():
    lm, args = _build_lm(seed=53, sliding_window=8, dtype=mx.float32)
    prompt = mx.array([list(range(1, 13)), list(range(20, 32))], dtype=mx.int32)
    bcache = _make_batch_cache(args, [0, 0])
    lm(prompt, cache=bcache)
    # Without set_undo_armed, rotated BatchRotatingKVCache cannot roll back.
    kv_idx_before = bcache[3]._idx
    with pytest.raises(RuntimeError, match="untrimmable"):
        lm.rollback_speculative_cache(bcache, None, [0, 1], 4)
    assert bcache[3]._idx == kv_idx_before


def test_dflash2_stamp_respects_target_row_ends_rollback():
    from types import SimpleNamespace

    from gmlx.spec.mtp_load import _stamp_dflash2_width_cap

    off_drafter = SimpleNamespace()
    _stamp_dflash2_width_cap(
        off_drafter,
        "muse_glimmer",
        target=SimpleNamespace(row_ends_rollback=False),
        log=lambda *_: None,
    )
    assert not getattr(off_drafter, "row_ends_rollback", False)

    on_drafter = SimpleNamespace()
    _stamp_dflash2_width_cap(
        on_drafter,
        "muse_glimmer",
        target=SimpleNamespace(row_ends_rollback=True),
        log=lambda *_: None,
    )
    assert getattr(on_drafter, "row_ends_rollback", False) is True


def test_records_capture_layers_skips_out_of_range(monkeypatch):
    if not _gpu_available() or not mg_rec.enabled():
        pytest.skip("requires Metal GPU and mlx_kquant direct/bound replay ops")

    lm, _ = _build_lm(seed=59, sliding_window=12, dtype=mx.bfloat16)
    prompt = mx.array([list(range(1, 13))], dtype=mx.int32)
    c_rec = lm.make_cache()
    c_eag = lm.make_cache()
    lm(prompt, cache=c_rec)
    lm(prompt, cache=c_eag)
    tok = mx.array([[7]], dtype=mx.int32)
    # Warm records and check out-of-range capture index is skipped on both the
    # record/learn path and the bound_call_chain path, matching eager.
    before_chains = mg_rec.STATS["bound_chains"]
    for _ in range(6):
        h_r, caps_r = lm.model(tok, cache=c_rec, capture_layers=(0, 99))
        with monkeypatch.context() as mp:
            mp.setattr(mg_rec, "enabled", lambda: False)
            h_e, caps_e = lm.model(tok, cache=c_eag, capture_layers=(0, 99))
        mx.eval(h_r, *caps_r, h_e, *caps_e)
        assert len(caps_r) == len(caps_e) == 1
        assert _max_err(caps_r[0], caps_e[0]) < 2e-2
    assert mg_rec.STATS["bound_chains"] > before_chains


def test_normalize_strips_4d_ggml_padding_for_muse_glimmer():
    """Unsloth Muse Glimmer 1.5 Q8_0 GGUFs pad every tensor to 4 dims with
    trailing singletons; normalize must squeeze them for muse-glimmer."""
    from gmlx.load.gguf_layout import normalize

    arrays = {
        "blk.0.attn_norm.weight": mx.ones((1, 1, 1, 64), dtype=mx.float32),
        "blk.0.ffn_gate.weight": mx.zeros((1, 1, 128, 64), dtype=mx.uint8),
        "output.weight": mx.zeros((1, 1, 256, 64), dtype=mx.uint8),
    }
    shapes = {
        "blk.0.attn_norm.weight": [64, 1, 1, 1],
        "blk.0.ffn_gate.weight": [64, 128, 1, 1],
        "output.weight": [64, 256, 1, 1],
    }
    normalize(arrays, {}, {}, shapes, "muse-glimmer")
    assert arrays["blk.0.attn_norm.weight"].shape == (64,)
    assert arrays["blk.0.ffn_gate.weight"].shape == (128, 64)
    assert arrays["output.weight"].shape == (256, 64)
    assert shapes["blk.0.attn_norm.weight"] == [64]
    assert shapes["blk.0.ffn_gate.weight"] == [64, 128]
