"""DeepSeek-V4.1 recorded layers: decode steps and verify blocks through kq
records give the plain fused walk's bits, replay directly as Metal command
encoders on K-quant weights, capture DSpark hidden states without breaking
boundaries, and release handles cleanly on invalidation or model drop.
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from gmlx._vendor.mlx_lm.models.mla import MultiLinear
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchLinear
from gmlx.models.deepseek_v4.model import install_gemv_row_fusion
from gmlx.models.deepseek_v41 import records
from gmlx.models.deepseek_v41.model import Model, ModelArgs

_TABLE_ROWS = 3 * 2 * 7


def _args(**over) -> ModelArgs:
    base = dict(
        vocab_size=64,
        hidden_size=1024,
        moe_intermediate_size=256,
        num_hidden_layers=5,
        num_attention_heads=4,
        head_dim=512,
        q_lora_rank=256,
        qk_rope_head_dim=64,
        o_groups=2,
        o_lora_rank=256,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_shared_experts=1,
        index_n_heads=4,
        index_head_dim=128,
        index_topk=4,
        sliding_window=8,
        hc_mult=4,
        rms_norm_eps=1e-6,
        compress_ratios=[0, 0, 2, 2, 1],
        kv_source_layers=[2, 4],
        index_key_layers=[2, 4],
        index_source_layers=[2, 4],
        engram_layer_ids=[1],
        engram_table_rows=[_TABLE_ROWS],
        engram_max_ngram_size=4,
        engram_n_heads=2,
        engram_head_dim=8,
        engram_pad_id=2,
        engram_multipliers=[3, 5, 7, 11],
        engram_primes=[7] * 6,
        engram_offsets=[0, 7, 14, 21, 28, 35],
        engram_token_map=[(i * 7) % 11 for i in range(64)],
        rope_scaling={
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 64,
            "beta_fast": 32,
            "beta_slow": 1,
        },
    )
    base.update(over)
    return ModelArgs(**base)


def _model(dtype=mx.bfloat16, **over) -> Model:
    mx.random.seed(11)
    model = Model(_args(**over))
    params = dict(tree_flatten(model.parameters()))
    model.load_weights([
        (k, (mx.random.normal(v.shape) * 0.15).astype(v.dtype))
        for k, v in params.items()
    ])
    for _, m in model.named_modules():
        if isinstance(
            m, (nn.Linear, nn.RMSNorm, nn.Embedding, MultiLinear, SwitchLinear)
        ):
            m.update({
                k: v.astype(dtype)
                for k, v in m.items()
                if isinstance(v, mx.array)
            })
    mx.eval(model.parameters())
    model.eval()
    return model


def _kquant(model: Model, expert_codec: str = "q6_k") -> None:
    import mlx_kquant as kq

    from gmlx.load.modules import (
        install_fused_moe_glu,
        install_hyv3_shexp_fold,
        install_kquant_modules,
    )

    skip = (".engram.", ".compressor.", "indexer.weights_proj", "indexer.wk")
    old = {
        p: m
        for p, m in tree_flatten(
            model.leaf_modules(), is_leaf=nn.Module.is_module
        )
        if p.startswith("model.layers.")
        and not any(s in p for s in skip)
        and isinstance(m, (nn.Linear, MultiLinear, SwitchLinear))
    }
    meta = {
        f"{p}.weight": expert_codec if isinstance(m, SwitchLinear) else "q8_0"
        for p, m in old.items()
    }
    assert install_kquant_modules(model, meta, act_dtype=mx.bfloat16) == len(old)
    install_fused_moe_glu(model)
    install_hyv3_shexp_fold(model)
    weights = []
    for p, m in old.items():
        w = m.weight
        codec = meta[f"{p}.weight"]
        kw = (
            {"imatrix": mx.ones((w.shape[-1],), dtype=mx.float32)}
            if codec.startswith("iq")
            else {}
        )
        wire = kq.quantize(
            w.astype(mx.float32).reshape(-1, w.shape[-1]), codec, **kw
        )
        wire = wire[0] if isinstance(wire, (list, tuple)) else wire
        weights.append((f"{p}.weight", wire.reshape(*w.shape[:-1], -1)))
    model.load_weights(weights, strict=False)
    install_gemv_row_fusion(model)
    mx.eval(model.parameters())


def _bits(a: mx.array) -> np.ndarray:
    a = a.astype(mx.float32) if a.dtype == mx.bfloat16 else a
    return np.array(a)


def _ids(seed: int, n: int) -> list[int]:
    return [int(v) for v in np.random.default_rng(seed).integers(0, 63, n)]


def _decode(model: Model, ids: list[int], prompt: int, rows: int,
            capture_layers=None):
    cache = model.make_cache()
    out = model(mx.array([ids[:prompt]]), cache)
    mx.eval(out, [c.state for c in cache])
    outs, caps = [], []
    for a in range(prompt, len(ids), rows):
        toks = mx.array([ids[a : a + rows]])
        if capture_layers is not None:
            h, cap = model.model(toks, cache, capture_layers=capture_layers)
            mx.eval(h, cap, [c.state for c in cache])
            outs.append(_bits(h))
            caps.append([_bits(c) for c in cap])
        else:
            logits = model(toks, cache)
            mx.eval(logits, [c.state for c in cache])
            outs.append(_bits(logits))
    state = [
        _bits(a)
        for c in cache
        for a in tree_flatten(c.state)
        if isinstance(a, mx.array)
    ]
    return outs, caps, state


def _batch_decode(
    model: Model,
    prompts: list[list[int]],
    step_tokens: list[list[int]],
    rows: int = 1,
):
    """Prefill each sequence individually (staggered lengths -> distinct
    per-sequence offsets and pool lengths), merge into a batch cache, and
    decode ``rows`` tokens per step."""
    per_seq = []
    for p in prompts:
        c = model.make_cache()
        out = model(mx.array([p]), c)
        mx.eval(out, [x.state for x in c])
        per_seq.append(c)
    cache = [layer[0].merge(list(layer)) for layer in zip(*per_seq)]
    outs = []
    n_steps = len(step_tokens[0])
    for a in range(0, n_steps, rows):
        toks = mx.array([seq[a : a + rows] for seq in step_tokens])
        logits = model(toks, cache)
        mx.eval(logits, [c.state for c in cache])
        outs.append(_bits(logits))
    state = [
        _bits(a)
        for c in cache
        for a in tree_flatten(c.state)
        if isinstance(a, mx.array)
    ]
    return outs, state


def _need_gpu_records():
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("Metal GPU required for DeepSeek-V4.1 records")
    import mlx_kquant as kq

    if not (
        hasattr(kq, "fuse_graph")
        and hasattr(kq, "env_cache")
        and hasattr(kq, "hc_sinkhorn_collapse_lag")
    ):
        pytest.skip("mlx-kquant lacks direct graph or lagged HC primitives")


@pytest.fixture
def recs(monkeypatch):
    gc.collect()
    monkeypatch.setattr(records, "DIRECT_ONLY", [False])
    monkeypatch.setattr(records, "_ON", [False])
    monkeypatch.setattr(records, "_HELD", [0])
    monkeypatch.setattr(records, "_CHECKED", set())
    monkeypatch.setattr(records, "STATS", dict.fromkeys(records.STATS, 0))

    def on(flag: bool):
        records._ON[0] = flag
        records.invalidate()

    records.on = on
    yield records
    del records.on
    gc.collect()


@pytest.mark.parametrize("rows", [1, 5])
@pytest.mark.parametrize("capture_layers", [None, (2, 4)], ids=["plain", "cap"])
def test_recorded_steps_match_plain_bits(recs, rows, capture_layers):
    _need_gpu_records()
    model = _model()
    prompt = 16
    ids = _ids(3, prompt + 6 * rows)
    recs.on(False)
    plain = _decode(model, ids, prompt, rows, capture_layers=capture_layers)
    recs.on(True)
    got = _decode(model, ids, prompt, rows, capture_layers=capture_layers)
    assert recs.STATS["recorded"] > 0 and recs.STATS["replayed"] > 0
    assert recs._HELD[0] == recs.STATS["recorded"]
    for p, g in zip(plain[0], got[0]):
        assert np.isfinite(p).all()
        np.testing.assert_array_equal(p, g)
    for pc, gc_ in zip(plain[1], got[1]):
        for p, g in zip(pc, gc_):
            np.testing.assert_array_equal(p, g)
    for p, g in zip(plain[2], got[2]):
        np.testing.assert_array_equal(p, g)


@pytest.mark.parametrize("expert_codec", ["q6_k", "iq2_xxs"])
@pytest.mark.parametrize("rows", [1, 3, 5])
def test_kquant_stack_direct_replay(recs, monkeypatch, expert_codec, rows):
    _need_gpu_records()
    monkeypatch.setattr(records, "DIRECT_ONLY", [True])
    model = _model()
    _kquant(model, expert_codec=expert_codec)
    prompt = 16
    ids = _ids(7, prompt + 6 * rows)
    recs.on(False)
    plain = _decode(model, ids, prompt, rows, capture_layers=(2, 4))
    recs.on(True)
    got = _decode(model, ids, prompt, rows, capture_layers=(2, 4))
    st = recs.stats(model.model)
    assert st["recorded"] > 0 and st["built"] == 0, st
    assert st["replayed"] >= 4 * st["recorded"], st
    assert st["refused"] == {}, st
    assert st["states"] == {"replay": st["records"]}, st
    for p, g in zip(plain[0], got[0]):
        assert np.isfinite(p).all()
        np.testing.assert_array_equal(p, g)
    for pc, gc_ in zip(plain[1], got[1]):
        for p, g in zip(pc, gc_):
            np.testing.assert_array_equal(p, g)
    for p, g in zip(plain[2], got[2]):
        np.testing.assert_array_equal(p, g)


def test_records_release_on_invalidate_and_model_drop(recs):
    _need_gpu_records()
    model = _model()
    cache = model.make_cache()
    ids = _ids(13, 30)
    mx.eval(model(mx.array([ids[:16]]), cache), [c.state for c in cache])
    recs.on(True)
    for i in range(3):
        mx.eval(model(mx.array([[ids[16 + i]]]), cache))
    held = recs._HELD[0]
    assert held > 0
    recs.invalidate()
    mx.eval(model(mx.array([[ids[19]]]), cache))
    assert recs._HELD[0] == 0
    mx.eval(model(mx.array([[ids[20]]]), cache))
    assert recs._HELD[0] == held
    gc.disable()
    try:
        del model, cache
        assert recs._HELD[0] == 0
    finally:
        gc.enable()


def test_records_returns_none_on_cpu(recs):
    if mx.default_device() == mx.gpu:
        pytest.skip("CPU-only fallback test")
    model = _model(dtype=mx.float32)
    cache = model.make_cache()
    ids = _ids(5, 12)
    recs.on(True)
    out = model(mx.array([ids[:8]]), cache)
    out2 = model(mx.array([[ids[8]]]), cache)
    mx.eval(out, out2)
    assert recs._HELD[0] == 0
    assert np.isfinite(_bits(out2)).all()
    # Direct call to records.run on CPU must also return None even for bf16 h.
    h = mx.zeros((1, 1, 4, 1024), dtype=mx.bfloat16)
    pre = mx.zeros((1, 1, 4), dtype=mx.float32)
    assert recs.run(model.model, h, pre, None, cache, 0, None, None, {}, None, None) is None


@pytest.mark.parametrize("expert_codec", ["q6_k", "iq2_xxs"])
@pytest.mark.parametrize("B,rows", [(2, 1), (4, 1), (8, 1), (2, 2)])
def test_batch_kquant_direct_replay(recs, monkeypatch, expert_codec, B, rows):
    _need_gpu_records()
    monkeypatch.setattr(records, "DIRECT_ONLY", [True])
    model = _model()
    _kquant(model, expert_codec=expert_codec)
    prompts = [_ids(20 + b, 10 + 3 * b) for b in range(B)]
    step_tokens = [_ids(100 + b, 6 * rows) for b in range(B)]
    recs.on(False)
    plain_outs, plain_state = _batch_decode(model, prompts, step_tokens, rows=rows)
    recs.on(True)
    got_outs, got_state = _batch_decode(model, prompts, step_tokens, rows=rows)
    st = recs.stats(model.model)
    assert st["recorded"] > 0 and st["built"] == 0, st
    assert st["replayed"] >= 4 * st["recorded"], st
    assert st["refused"] == {}, st
    assert st["states"] == {"replay": st["records"]}, st
    for p, g in zip(plain_outs, got_outs):
        assert np.isfinite(p).all()
        np.testing.assert_array_equal(p, g)
    for p, g in zip(plain_state, got_state):
        np.testing.assert_array_equal(p, g)


def test_batch_records_declines_over_max_rows_and_bad_offset(recs):
    _need_gpu_records()
    model = _model()
    recs.on(True)
    cache = model.make_cache()
    # B * L = 9 > MAX_ROWS (8) must return None.
    h9 = mx.zeros((9, 1, 4, 1024), dtype=mx.bfloat16)
    pre9 = mx.zeros((9, 1, 4), dtype=mx.float32)
    assert (
        recs.run(
            model.model, h9, pre9, None, cache,
            mx.arange(9, dtype=mx.int32), None, None, {}, None, None,
        )
        is None
    )
    # Wrong offset length for B = 2 must return None.
    h2 = mx.zeros((2, 1, 4, 1024), dtype=mx.bfloat16)
    pre2 = mx.zeros((2, 1, 4), dtype=mx.float32)
    assert (
        recs.run(
            model.model, h2, pre2, None, cache,
            mx.arange(3, dtype=mx.int32), None, None, {}, None, None,
        )
        is None
    )
    assert recs._HELD[0] == 0


def test_batch_direct_check_in_subprocess():
    """Verify under KQ_FUSED_DIRECT_CHECK=1 (records twice and compares
    every Metal call) that B=4 with distinct per-sequence vector offsets
    replays with zero refusals and matches plain bits."""
    _need_gpu_records()
    code = """
import mlx.core as mx, numpy as np
from gmlx.models.deepseek_v41 import records
from tests.models.test_deepseek_v41_records import _model, _kquant, _ids, _batch_decode
records.DIRECT_ONLY[0] = True
model = _model()
_kquant(model, expert_codec="iq2_xxs")
prompts = [_ids(30 + b, 9 + 4 * b) for b in range(4)]
steps = [_ids(200 + b, 6) for b in range(4)]
records._ON[0] = False
records.invalidate()
plain, _ = _batch_decode(model, prompts, steps, rows=1)
records._ON[0] = True
records.invalidate()
got, _ = _batch_decode(model, prompts, steps, rows=1)
st = records.stats(model.model)
assert st["recorded"] > 0 and st["built"] == 0, st
assert st["refused"] == {}, st
assert st["states"] == {"replay": st["records"]}, st
for p, g in zip(plain, got):
    np.testing.assert_array_equal(p, g)
print("DIRECT_CHECK_OK", st["records"], st["replayed"])
"""
    env = dict(os.environ, KQ_FUSED_DIRECT_CHECK="1")
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "DIRECT_CHECK_OK" in res.stdout, res.stdout


def test_records_skips_indexer_front_when_pool_within_topk(recs):
    """When every kv-source pool stays within index_topk, recorded replay
    skips indexer.front and switches to indexing once pools cross topk."""
    _need_gpu_records()
    model = _model(index_topk=16)
    _kquant(model, expert_codec="q6_k")

    # Prompt of 6 tokens -> max 6 pooled rows (ratio-1 layer) <= index_topk=16:
    # records._need_indexer must be False, and plain vs recorded must match.
    ids_short = _ids(51, 11)
    recs.on(False)
    plain_s = _decode(model, ids_short, 6, 1)
    recs.on(True)
    got_s = _decode(model, ids_short, 6, 1)
    for p, g in zip(plain_s[0], got_s[0]):
        np.testing.assert_array_equal(p, g)
    keys_short = list(vars(model.model)["_ds41_records"][1].keys())
    assert any(k[-1] is False for k in keys_short), keys_short

    # Prompt of 24 tokens -> ratio-1 layer has 24 pooled rows > index_topk=16:
    # records._need_indexer flips True and still matches plain bit-for-bit.
    ids_long = _ids(53, 30)
    recs.on(False)
    plain_l = _decode(model, ids_long, 24, 1)
    recs.on(True)
    got_l = _decode(model, ids_long, 24, 1)
    for p, g in zip(plain_l[0], got_l[0]):
        np.testing.assert_array_equal(p, g)
    keys_all = list(vars(model.model)["_ds41_records"][1].keys())
    assert any(k[-1] is True for k in keys_all), keys_all


def test_whole_layer_replay_parity_and_unawaited_steps(recs, monkeypatch):
    """Whole-layer single-CB direct replay matches plain bit-for-bit across
    full ring wrap, back-to-back unevaluated steps (including step 1 -> step 2),
    verify L=4, and B=2."""
    _need_gpu_records()
    monkeypatch.setattr(records, "DIRECT_ONLY", [True])
    recs.on(True)
    if not records._whole_enabled():
        pytest.skip("mlx-kquant lacks kv_append for whole-layer replay")
    model = _model(index_topk=4, sliding_window=8)
    _kquant(model, expert_codec="q6_k")

    # 1. Single-row L=1 across full ring wrap + sparse top-k depth
    ids = _ids(61, 28)
    recs.on(False)
    plain, _, _ = _decode(model, ids, 16, 1)
    recs.on(True)
    ws0 = records.STATS["whole_steps"]
    got, _, _ = _decode(model, ids, 16, 1)
    assert records.STATS["whole_steps"] > ws0
    for p, g in zip(plain, got):
        np.testing.assert_array_equal(p, g)

    # 2. Back-to-back unevaluated L=1 steps (including unawaited step 1 -> step 2
    # transition from _update_in_place into whole-layer kv_append)
    ids_arr = mx.array([ids])

    def _run_unawaited(use_rec: bool):
        recs.on(use_rec)
        c = model.make_cache()
        mx.eval(model(ids_arr[:, :16], cache=c))
        # No mx.eval between step 1 (_update_in_place) and steps 2..4 (kv_append).
        y0 = model(ids_arr[:, 16:17], cache=c)
        y1 = model(ids_arr[:, 17:18], cache=c)
        y2 = model(ids_arr[:, 18:19], cache=c)
        y3 = model(ids_arr[:, 19:20], cache=c)
        mx.eval(y0, y1, y2, y3)
        return [_bits(a) for a in (y0, y1, y2, y3)]

    p_un = _run_unawaited(False)
    g_un = _run_unawaited(True)
    for p, g in zip(p_un, g_un):
        np.testing.assert_array_equal(p, g)

    # 3. Verify L=4 concat whole-layer path
    recs.on(False)
    plain_v, _, _ = _decode(model, ids, 16, 4)
    recs.on(True)
    ws1 = records.STATS["whole_steps"]
    got_v, _, _ = _decode(model, ids, 16, 4)
    assert records.STATS["whole_steps"] > ws1
    for p, g in zip(plain_v, got_v):
        np.testing.assert_array_equal(p, g)

    # 4. Batched B=2 L=1 whole-layer path
    p1, p2 = _ids(63, 16), _ids(67, 16)
    s1, s2 = _ids(73, 10), _ids(79, 10)
    recs.on(False)
    plain_b, _ = _batch_decode(model, [p1, p2], [s1, s2], rows=1)
    recs.on(True)
    ws2 = records.STATS["whole_steps"]
    got_b, _ = _batch_decode(model, [p1, p2], [s1, s2], rows=1)
    assert records.STATS["whole_steps"] > ws2
    for p, g in zip(plain_b, got_b):
        np.testing.assert_array_equal(p, g)
    st = records.stats(model.model)
    assert not st["refused"], st


def test_whole_layer_kv_append_preserves_prefix_cache_snapshot(
    recs, monkeypatch
):
    """Prefix-cache and APC canonical snapshots taken at full window depth
    stay untouched across subsequent whole-layer kv_append ring wraps."""
    _need_gpu_records()
    monkeypatch.setattr(records, "DIRECT_ONLY", [True])
    recs.on(True)
    if not records._whole_enabled():
        pytest.skip("mlx-kquant lacks kv_append for whole-layer replay")
    from gmlx.cache.prefix_cache import _restore_entry, _snapshot_entry
    from gmlx.cache.snapshot import _clone_rot_canonical

    model = _model(index_topk=4, sliding_window=8)
    _kquant(model, expert_codec="q6_k")
    ids = mx.array([_ids(71, 34)])

    recs.on(True)
    cache = model.make_cache()
    mx.eval(model(ids[:, :16], cache=cache))
    # Run 3 steps so whole-layer kv_append is active and owns the ring.
    for pos in range(16, 19):
        mx.eval(model(ids[:, pos : pos + 1], cache=cache))

    snaps = [_snapshot_entry(c) for c in cache]
    # Also take an APC canonical clone right at a full-window step.
    apc_eval: list = []
    apc_clones = [
        _clone_rot_canonical(c.caches[0] if hasattr(c, "caches") else c, apc_eval)
        for c in cache
    ]
    snap_ref = []
    for c in cache:
        sub = c.caches[0] if hasattr(c, "caches") else c
        ordered = sub._temporal_order(sub.keys)
        mx.eval(ordered)
        snap_ref.append(np.array(_bits(ordered), copy=True))

    # Continue decoding to _idx == max_size (pos=24 -> 8 steps after prefill=16)
    # so whole-layer kv_append is active again, then take an isolated APC
    # canonical clone without a preceding _snapshot_entry at the contiguous
    # _idx == max_size boundary, and wrap the entire ring again.
    ws_before = records.STATS["whole_steps"]
    for pos in range(19, 24):
        mx.eval(model(ids[:, pos : pos + 1], cache=cache))
    assert records.STATS["whole_steps"] > ws_before
    apc_eval2: list = []
    apc_clones2 = [
        _clone_rot_canonical(c.caches[0] if hasattr(c, "caches") else c, apc_eval2)
        for c in cache
    ]
    snap_ref2 = []
    for c in cache:
        sub = c.caches[0] if hasattr(c, "caches") else c
        ordered = sub._temporal_order(sub.keys)
        mx.eval(ordered)
        snap_ref2.append(np.array(_bits(ordered), copy=True))
    ws_before2 = records.STATS["whole_steps"]
    for pos in range(24, 34):
        mx.eval(model(ids[:, pos : pos + 1], cache=cache))
    assert records.STATS["whole_steps"] > ws_before2

    # Verify both prefix_cache and deferred APC canonical snapshots survived.
    restored = model.make_cache()
    for rc, s in zip(restored, snaps):
        _restore_entry(rc, s)
    if apc_eval:
        mx.eval(*apc_eval)
    if apc_eval2:
        mx.eval(*apc_eval2)
    for ref, rc, apc_c, ref2, apc_c2 in zip(
        snap_ref, restored, apc_clones, snap_ref2, apc_clones2
    ):
        sub = rc.caches[0] if hasattr(rc, "caches") else rc
        mx.eval(sub.keys)
        np.testing.assert_array_equal(_bits(sub.keys), ref)
        assert apc_c is not None and apc_c2 is not None
        np.testing.assert_array_equal(_bits(apc_c.keys), ref)
        np.testing.assert_array_equal(_bits(apc_c2.keys), ref2)

    # Verify continuing from the restored snapshot matches plain decode.
    out_res = model(ids[:, 19:20], cache=restored)
    mx.eval(out_res)
    recs.on(False)
    ref_cache = model.make_cache()
    mx.eval(model(ids[:, :16], cache=ref_cache))
    for pos in range(16, 19):
        mx.eval(model(ids[:, pos : pos + 1], cache=ref_cache))
    out_ref = model(ids[:, 19:20], cache=ref_cache)
    mx.eval(out_ref)
    np.testing.assert_array_equal(_bits(out_res), _bits(out_ref))


def test_streamed_model_declines_records_without_blocking_sibling(recs):
    """Streaming or swapping weights on one model releases and declines its
    own records while leaving a sibling resident V4.1 model on records."""
    _need_gpu_records()
    resident = _model()
    streamed = _model()
    ids = _ids(5, 22)
    recs.on(True)

    # Warm resident model onto records.
    _decode(resident, ids, 16, 1)
    assert recs.STATS["replayed"] > 0
    assert "_ds41_records" in vars(resident.model)

    # Streamed model (marked via _kq_cpu_only on switch_mlp, matching
    # expert_streaming.py) runs plain without touching the sibling resident
    # model's replay.
    streamed_sw = streamed.model.layers[0].ffn.switch_mlp
    resident_sw = resident.model.layers[0].ffn.switch_mlp
    streamed_sw._kq_cpu_only = True
    _decode(streamed, ids, 16, 1)
    assert "_ds41_records" not in vars(streamed.model)

    # _kq_cpu_only=False does not falsely disable records.
    resident_sw._kq_cpu_only = False
    replayed_before = recs.STATS["replayed"]
    _decode(resident, ids, 16, 1)
    assert recs.STATS["replayed"] > replayed_before

    # Non-plain _CPUOffload call on switch_mlp declines and releases records.
    resident_sw._kq_plain_call = lambda _n: False
    _decode(resident, ids, 16, 1)
    assert "_ds41_records" not in vars(resident.model)
    del resident_sw._kq_plain_call

    # Swapping weights on switch_mlp releases held records on the next call.
    _decode(resident, ids, 16, 1)
    assert "_ds41_records" in vars(resident.model)
    resident_sw._kq_weights_swapped = True
    _decode(resident, ids, 16, 1)
    assert "_ds41_records" not in vars(resident.model)


def test_layers_streamed_or_swapped_checks_switch_mlp():
    """Pure-Python guard test (runs in CPU CI): every streaming or weight-swap
    flag stamped on ffn.switch_mlp (where expert_streaming and feeder_common
    place them) disables records while a clean switch_mlp stays allowed."""
    from types import SimpleNamespace

    class _OffloadSwitch(nn.Module):
        def _kq_plain_call(self, n_tokens: int) -> bool:
            return n_tokens <= 2

    def _layers(sw=None):
        switch_mlp = nn.Module() if sw is None else sw
        ffn = SimpleNamespace(switch_mlp=switch_mlp)
        return [SimpleNamespace(ffn=ffn)], switch_mlp

    layers, sw = _layers()
    entries = records._stream_entries(layers)
    assert not records._layers_streamed_or_swapped(layers, 1)
    assert not records._stream_entries_blocked(entries, 1)

    for attr, val in (
        ("_kq_cpu_only", True),
        ("_kq_weights_swapped", True),
        ("_kq_feeder", object()),
        ("_kq_decode_feeder", object()),
        ("_kq_stacks_unmapped", {"gate": ("a.gguf", "g", (1,), None)}),
    ):
        object.__setattr__(sw, attr, val)
        assert records._layers_streamed_or_swapped(layers, 1), attr
        assert records._stream_entries_blocked(entries, 1), attr
        delattr(sw, attr)
        assert not records._layers_streamed_or_swapped(layers, 1), attr
        assert not records._stream_entries_blocked(entries, 1), attr

    # Dict-stored _kq_stacks_unmapped on an nn.Module is caught too.
    sw._kq_stacks_unmapped = {"gate": ("a.gguf", "g", (1,), None)}
    assert records._layers_streamed_or_swapped(layers, 1)
    assert records._stream_entries_blocked(entries, 1)
    del sw["_kq_stacks_unmapped"]
    assert not records._stream_entries_blocked(entries, 1)

    # False _kq_cpu_only / _kq_weights_swapped keep records enabled.
    sw._kq_cpu_only = False
    sw._kq_weights_swapped = False
    assert not records._layers_streamed_or_swapped(layers, 1)
    assert not records._stream_entries_blocked(entries, 1)

    # Subclass _kq_plain_call (matching _CPUOffload) gates by token count.
    off_layers, off_sw = _layers(_OffloadSwitch())
    off_entries = records._stream_entries(off_layers)
    assert not records._layers_streamed_or_swapped(off_layers, 2)
    assert not records._stream_entries_blocked(off_entries, 2)
    assert records._layers_streamed_or_swapped(off_layers, 4)
    assert records._stream_entries_blocked(off_entries, 4)

    # Instance _kq_plain_call shadows class method and restores it on delete.
    off_sw._kq_plain_call = lambda _n: True
    assert not records._stream_entries_blocked(off_entries, 4)
    shadow_entries = records._stream_entries(off_layers)
    assert not records._stream_entries_blocked(shadow_entries, 4)
    del off_sw._kq_plain_call
    assert records._stream_entries_blocked(off_entries, 4)
    assert records._stream_entries_blocked(shadow_entries, 4)

    # In-place __class__ wrap (matching expert_streaming.py) is detected on
    # cached entries without rebuilding them.
    wrap_layers, wrap_sw = _layers()
    wrap_entries = records._stream_entries(wrap_layers)
    assert not records._stream_entries_blocked(wrap_entries, 4)
    wrap_sw.__class__ = _OffloadSwitch
    assert not records._stream_entries_blocked(wrap_entries, 2)
    assert records._stream_entries_blocked(wrap_entries, 4)


def test_bound_call_chain_and_sdpa_rope_toggle_parity(recs, monkeypatch):
    """Bound sessions with bound_call_chain match plain bits on multi-layer
    whole-step runs, and GMLX_DS41_SDPA_ROPE=1 matches =0 within bf16 rounding
    across source, whole, and batched o_group_first paths (with clean fallback
    when kq lacks rope_freqs)."""
    _need_gpu_records()
    import mlx_kquant as kq

    monkeypatch.setattr(records, "DIRECT_ONLY", [True])
    model = _model(
        num_hidden_layers=6,
        compress_ratios=[0, 0, 2, 2, 2, 2],
        kv_source_layers=[2],
        index_key_layers=[2],
        index_source_layers=[2],
        engram_layer_ids=[],
        engram_table_rows=[],
        engram_multipliers=[],
        engram_primes=[],
        engram_offsets=[],
        engram_token_map=None,
    )
    _kquant(model, expert_codec="q6_k")

    # 1. Bound call chain parity against plain (consecutive whole layers 3, 4, 5).
    from gmlx.models.qwen4_exp import verify_bound as _vb

    monkeypatch.setattr(_vb, "_DECODE_MODE", 1)
    ids = _ids(71, 24)
    monkeypatch.setenv("GMLX_DS41_BOUND", "1")
    monkeypatch.setenv("GMLX_DS41_SDPA_ROPE", "1")
    recs.on(False)
    plain_b = _decode(model, ids, 16, 1)
    recs.on(True)
    got_b = _decode(model, ids, 16, 1)
    if records._whole_enabled() and hasattr(kq, "bound_call_chain"):
        assert recs.STATS["bound_steps"] > 0
        assert recs.STATS["bound_chains"] > 0
    for p, g in zip(plain_b[0], got_b[0]):
        np.testing.assert_array_equal(p, g)

    # 2. GMLX_DS41_SDPA_ROPE=0 vs =1 parity on L=1, L=4, and B=2 batch.
    for rows in (1, 4):
        ids_r = _ids(73 + rows, 16 + 4 * rows)
        monkeypatch.setenv("GMLX_DS41_SDPA_ROPE", "0")
        recs.on(True)
        ref_r = _decode(model, ids_r, 16, rows)
        monkeypatch.setenv("GMLX_DS41_SDPA_ROPE", "1")
        recs.on(True)
        got_r = _decode(model, ids_r, 16, rows)
        for p, g in zip(ref_r[0], got_r[0]):
            assert float(np.abs(p - g).max()) < 1e-2

    prompts = [_ids(81, 14), _ids(82, 18)]
    steps = [_ids(83, 6), _ids(84, 6)]
    monkeypatch.setenv("GMLX_DS41_SDPA_ROPE", "0")
    recs.on(True)
    ref_batch, _ = _batch_decode(model, prompts, steps, rows=1)
    monkeypatch.setenv("GMLX_DS41_SDPA_ROPE", "1")
    recs.on(True)
    got_batch, _ = _batch_decode(model, prompts, steps, rows=1)
    for p, g in zip(ref_batch, got_batch):
        assert float(np.abs(p - g).max()) < 1e-2

    # 3. Fallback when kq lacks rope_freqs docstring capability matches =0 bit-exact.
    ids_fb = _ids(74, 20)
    monkeypatch.setenv("GMLX_DS41_SDPA_ROPE", "0")
    recs.on(True)
    ref_fb = _decode(model, ids_fb, 16, 1)
    monkeypatch.setenv("GMLX_DS41_SDPA_ROPE", "1")
    monkeypatch.setattr(records, "_SDPA_ROPE_CAP", [False])
    assert not records._sdpa_rope_ok(model.model.layers[0], 1, 1)
    recs.on(True)
    fb_r = _decode(model, ids_fb, 16, 1)
    for p, g in zip(ref_fb[0], fb_r[0]):
        np.testing.assert_array_equal(p, g)


def test_whole_records_with_verify_hook_bit_parity(recs, monkeypatch):
    """Whole-layer records with _VERIFY_LAYER_HOOK set match hook-off and plain
    bits on L>1 verify steps."""
    _need_gpu_records()
    import mlx_kquant as kq
    from gmlx.models.deepseek_v41 import model as dm

    monkeypatch.setattr(records, "DIRECT_ONLY", [True])
    monkeypatch.setenv("GMLX_DS41_NAX_SPARSE_DECODE", "1")
    model = _model(
        num_hidden_layers=6,
        compress_ratios=[0, 0, 2, 2, 2, 2],
        kv_source_layers=[2],
        index_key_layers=[2],
        index_source_layers=[2],
        engram_layer_ids=[],
        engram_table_rows=[],
        engram_multipliers=[],
        engram_primes=[],
        engram_offsets=[],
        engram_token_map=None,
    )
    _kquant(model, expert_codec="q6_k")

    ids = _ids(91, 24)
    recs.on(False)
    plain = _decode(model, ids, 16, 4)

    ws0 = recs.STATS["whole_steps"]
    recs.on(True)
    no_hook = _decode(model, ids, 16, 4)
    if records._whole_enabled():
        assert recs.STATS["whole_steps"] > ws0

    called = []

    def _hook(li: int, arr: mx.array) -> mx.array:
        if li in (1, 4):
            called.append(li)
            if hasattr(kq, "cb_commit_mark"):
                return kq.cb_commit_mark(arr)
            mx.async_eval(arr)
        return arr

    monkeypatch.setattr(dm, "_VERIFY_LAYER_HOOK", _hook)
    ws1 = recs.STATS["whole_steps"]
    recs.on(True)
    with_hook = _decode(model, ids, 16, 4)
    assert len(called) > 0
    if records._whole_enabled():
        assert recs.STATS["whole_steps"] > ws1
    for p, nh, wh in zip(plain[0], no_hook[0], with_hook[0]):
        np.testing.assert_array_equal(p, wh)
        np.testing.assert_array_equal(nh, wh)


def test_whole_records_small_pool_bit_parity(recs, monkeypatch):
    """Whole-layer records cover the 1 <= plen <= index_topk padded-mask route
    (recording and replay) and match plain bits on L=1, L=4, and B=2 batches."""
    _need_gpu_records()
    monkeypatch.setattr(records, "DIRECT_ONLY", [True])
    monkeypatch.setenv("GMLX_DS41_NAX_SPARSE_DECODE", "1")
    model = _model(
        num_hidden_layers=4,
        compress_ratios=[0, 2, 2, 2],
        kv_source_layers=[1],
        index_key_layers=[1],
        index_source_layers=[1],
        index_topk=16,
        engram_layer_ids=[],
        engram_table_rows=[],
        engram_multipliers=[],
        engram_primes=[],
        engram_offsets=[],
        engram_token_map=None,
    )
    _kquant(model, expert_codec="q6_k")

    # Prompt of 10 tokens fills sliding_window=8 while 4 steps keep
    # plen <= 13 <= index_topk=16, exercising both recording and replay.
    for rows in (1, 4):
        ids = _ids(97 + rows, 10 + 4 * rows)
        recs.on(False)
        plain = _decode(model, ids, 10, rows)
        ws0 = recs.STATS["whole_steps"]
        rep0 = recs.STATS["replayed"]
        recs.on(True)
        got = _decode(model, ids, 10, rows)
        if records._whole_enabled():
            assert recs.STATS["whole_steps"] > ws0
            assert recs.STATS["replayed"] > rep0
        for p, g in zip(plain[0], got[0]):
            np.testing.assert_array_equal(p, g)

    # Unpadded B=2 batch with plen <= index_topk takes whole-layer records.
    prompts_eq = [_ids(103, 10), _ids(104, 10)]
    steps_b = [_ids(105, 4), _ids(106, 4)]
    recs.on(False)
    ref_eq, _ = _batch_decode(model, prompts_eq, steps_b, rows=1)
    ws_b = recs.STATS["whole_steps"]
    recs.on(True)
    got_eq, _ = _batch_decode(model, prompts_eq, steps_b, rows=1)
    if records._whole_enabled():
        assert recs.STATS["whole_steps"] > ws_b
    for p, g in zip(ref_eq, got_eq):
        np.testing.assert_array_equal(p, g)

    # Left-padded B=2 batch with plen <= index_topk also matches plain bits.
    prompts_pad = [_ids(107, 10), _ids(108, 14)]
    recs.on(False)
    ref_pad, _ = _batch_decode(model, prompts_pad, steps_b, rows=1)
    recs.on(True)
    got_pad, _ = _batch_decode(model, prompts_pad, steps_b, rows=1)
    for p, g in zip(ref_pad, got_pad):
        np.testing.assert_array_equal(p, g)


def test_ffn_in_fused_greedy_token_parity_and_window_l16_route(recs, monkeypatch):
    """GMLX_DS41_FFN_IN_FUSED=1 matches =0 logits and non-border greedy tokens
    on decode, and window-only attention keeps L=16 on _window_attention while
    L<16 takes fused decode RoPE."""
    _need_gpu_records()
    monkeypatch.setattr(records, "DIRECT_ONLY", [True])
    monkeypatch.setenv("GMLX_DS41_NAX_SPARSE_DECODE", "1")
    model = _model(
        num_hidden_layers=4,
        compress_ratios=[0, 2, 2, 2],
        kv_source_layers=[1],
        index_key_layers=[1],
        index_source_layers=[1],
        engram_layer_ids=[],
        engram_table_rows=[],
        engram_multipliers=[],
        engram_primes=[],
        engram_offsets=[],
        engram_token_map=None,
    )
    _kquant(model, expert_codec="q6_k")
    # Give each layer's top-2 experts a clear bias lead so 1-ULP bf16 rounding
    # across chips cannot flip a near-tie router pick over the 7-step chain.
    # Gate weights still govern the normalized expert weights.
    for idx, layer in enumerate(model.model.layers):
        bias = np.array(layer.ffn.gate.e_score_correction_bias, dtype=np.float32)
        bias[(2 * idx) % len(bias)] += 2.0
        bias[(2 * idx + 1) % len(bias)] += 2.0
        layer.ffn.gate.e_score_correction_bias = mx.array(bias)
    mx.eval(model.parameters())

    # Feed identical token sequence through =0 and =1 and check step logits +
    # top-1 agreement whenever the top-2 margin exceeds bf16 rounding.
    prompt = mx.array([_ids(111, 16)], dtype=mx.int32)
    monkeypatch.setenv("GMLX_DS41_FFN_IN_FUSED", "0")
    recs.on(True)
    c0 = model.make_cache()
    lg0 = [np.array(model(prompt, cache=c0)[0, -1].astype(mx.float32))]
    seq = [int(lg0[0].argmax())]
    for _ in range(7):
        step_lg = np.array(
            model(mx.array([[seq[-1]]], dtype=mx.int32), cache=c0)[0, -1].astype(
                mx.float32
            )
        )
        lg0.append(step_lg)
        seq.append(int(step_lg.argmax()))

    monkeypatch.setenv("GMLX_DS41_FFN_IN_FUSED", "1")
    recs.on(True)
    c1 = model.make_cache()
    lg1 = [np.array(model(prompt, cache=c1)[0, -1].astype(mx.float32))]
    for tok_id in seq[:-1]:
        lg1.append(
            np.array(
                model(mx.array([[tok_id]], dtype=mx.int32), cache=c1)[0, -1].astype(
                    mx.float32
                )
            )
        )
    for r, g in zip(lg0, lg1):
        np.testing.assert_allclose(g, r, rtol=1e-2, atol=2.5e-2)
        top2 = np.partition(r, -2)[-2:]
        if float(top2[1] - top2[0]) > 5e-2:
            assert int(r.argmax()) == int(g.argmax())

    # Window-only layer: L=16 must route through _window_attention (prefill
    # kernel), whereas L=15 takes the fused decode RoPE path when kq supports it.
    attn0 = model.model.layers[0].attn
    win_calls = [0]
    orig_win = attn0._window_attention

    def _spy_win(*a, **kw):
        win_calls[0] += 1
        return orig_win(*a, **kw)

    monkeypatch.setattr(attn0, "_window_attention", _spy_win)
    monkeypatch.setenv("GMLX_DS41_SDPA_ROPE", "1")
    recs.on(False)

    cache16 = model.make_cache()
    mx.eval(model(mx.array([_ids(112, 16)], dtype=mx.int32), cache=cache16))
    assert win_calls[0] == 1

    win_calls[0] = 0
    cache15 = model.make_cache()
    mx.eval(model(mx.array([_ids(113, 15)], dtype=mx.int32), cache=cache15))
    if records._sdpa_rope_ok(model.model.layers[0], 1, 15):
        assert win_calls[0] == 0
    else:
        assert win_calls[0] == 1
