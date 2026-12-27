"""Decode fusion tests: Gemma-4 fused router/Experts/SWA-attention +
RotatingKVCache sealed in-place kv_append, MTP shared-KV ring release,
and Qwen3 plain residual norm handoff."""
from __future__ import annotations

import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import gmlx.load.modules as modules
from gmlx.cache.kv_append import release_ring, ring_owned
from gmlx.cache.kv_cache import RotatingKVCache

if os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available():
    pytest.skip("fused GPU kernels require Metal", allow_module_level=True)

import mlx_kquant as kq  # noqa: E402


def _gemma4_text_model(codec: str = "q4_k", num_layers: int = 2):
    from mlx_kquant.nn import KQuantLinear, KQuantSwitchLinear

    from gmlx._vendor.mlx_vlm.models.gemma4.config import TextConfig
    from gmlx.models.gemma4.language import DecoderLayer

    cfg = TextConfig(
        model_type="gemma4_text",
        hidden_size=512,
        num_hidden_layers=num_layers,
        intermediate_size=512,
        num_attention_heads=4,
        head_dim=128,
        global_head_dim=128,
        num_key_value_heads=2,
        sliding_window=8,
        layer_types=["sliding_attention"] * num_layers,
        num_kv_shared_layers=0,
        enable_moe_block=True,
        num_experts=16,
        top_k_experts=4,
        moe_intermediate_size=256,
        vocab_size=256,
        rope_parameters={"sliding_attention": {"rope_theta": 10000.0}},
    )
    mx.random.seed(11)
    rng = np.random.default_rng(11)

    class _Shell(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [DecoderLayer(cfg, i) for i in range(num_layers)]

    shell = _Shell()
    for lay in shell.layers:
        lay.set_dtype(mx.bfloat16)
        lay.layer_scalar = mx.array([1.0], dtype=mx.bfloat16)
        # Quantize dense MLP gate/up/down and MoE experts.
        for name, (o, i) in (("gate_proj", (512, 512)), ("up_proj", (512, 512)),
                             ("down_proj", (512, 512))):
            lin = KQuantLinear(i, o, False, "q8_0")
            w = mx.array((rng.standard_normal((o, i)) * 0.04).astype(np.float32))
            lin.weight, lin.scales = kq.quantize(w, "q8_0")
            setattr(lay.mlp, name, lin)
        sw = lay.experts.switch_glu
        for name, (o, i) in (("gate_proj", (256, 512)), ("up_proj", (256, 512)),
                             ("down_proj", (512, 256))):
            lin = KQuantSwitchLinear(16, o, i, False, codec)
            w = mx.array((rng.standard_normal((16, o, i)) * 0.04).astype(np.float32))
            lin.weight, lin.scales = kq.quantize(w, codec)
            setattr(sw, name, lin)
    shell.eval()
    mx.eval(shell.parameters())
    return shell, cfg


@pytest.mark.parametrize("codec", ["q4_k", "q5_k", "q8_0"])
def test_gemma4_fused_router_experts_swa_and_rotating_kv(codec, monkeypatch):
    """Fused Gemma-4 decoder layers route half-weight routers through
    kq.moe_router_matmul_topk, fuse Experts GLU across codecs inside the
    wide-NX window, fuse SWA attention through kq.qk_norm_rope, and use
    sealed in-place kq.kv_append on RotatingKVCache without drifting from
    stock."""
    shell, cfg = _gemma4_text_model(codec=codec, num_layers=2)
    stock_classes = [
        (type(lay), type(lay.self_attn), type(lay.mlp), type(lay.router),
         type(lay.experts))
        for lay in shell.layers
    ]
    modules.install_fused_moe_glu(shell)

    assert type(shell.layers[0]).__name__ == "_FusedKQuantGemmaDecoderLayer"
    assert type(shell.layers[0].self_attn).__name__ == "_FusedKQuantGemmaAttention"
    assert type(shell.layers[0].mlp).__name__ == "_FusedKQuantGemmaMLP"
    assert type(shell.layers[0].router).__name__ == "_FusedKQuantGemmaRouter"
    assert type(shell.layers[0].experts).__name__ == "_FusedKQuantGemmaExperts"
    assert getattr(shell.layers[0], "_kq_next", None) is shell.layers[1]

    # Run prefill (6 tokens) + 6 decode tokens (wrapping sliding_window=8).
    mx.random.seed(23)
    xs = [mx.random.normal((1, 6, 512)).astype(mx.bfloat16)] + [
        mx.random.normal((1, 1, 512)).astype(mx.bfloat16) for _ in range(6)
    ]
    mx.eval(*xs)

    def run_fused():
        caches = [RotatingKVCache(max_size=cfg.sliding_window) for _ in shell.layers]
        trace = []
        kv_appends = []
        router_calls = []
        real_kva = kq.kv_append
        real_rmt = kq.moe_router_matmul_topk

        def spy_kva(*a, **kw):
            kv_appends.append(a[2])
            return real_kva(*a, **kw)

        def spy_rmt(*a, **kw):
            router_calls.append(a[0].shape)
            return real_rmt(*a, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(kq, "kv_append", spy_kva)
            mp.setattr(kq, "moe_router_matmul_topk", spy_rmt)
            for step_x in xs:
                h = step_x
                per = []
                for lay, c in zip(shell.layers, caches):
                    h_in = h
                    h, _, _ = lay(h_in, mask=None, cache=c)
                    per.append((h_in, h))
                mx.eval(*[out for _, out in per])
                trace.append(per)
        return trace, caches, kv_appends, router_calls

    def run_stock(fused_trace):
        caches = [RotatingKVCache(max_size=cfg.sliding_window) for _ in shell.layers]
        outs = []
        for per in fused_trace:
            step_outs = []
            for lay, c, (h_in, _) in zip(shell.layers, caches, per):
                # Run stock methods directly on the same weights.
                orig = stock_classes[lay.layer_idx]
                saved = (type(lay), type(lay.self_attn), type(lay.mlp),
                         type(lay.router), type(lay.experts))
                lay.__class__ = orig[0]
                lay.self_attn.__class__ = orig[1]
                lay.mlp.__class__ = orig[2]
                lay.router.__class__ = orig[3]
                lay.experts.__class__ = orig[4]
                try:
                    r, _, _ = lay(h_in, mask=None, cache=c)
                finally:
                    lay.__class__ = saved[0]
                    lay.self_attn.__class__ = saved[1]
                    lay.mlp.__class__ = saved[2]
                    lay.router.__class__ = saved[3]
                    lay.experts.__class__ = saved[4]
                step_outs.append(r)
            mx.eval(*step_outs)
            outs.append(step_outs)
        return outs

    # Compare each layer on the fused pass's own inputs, as in
    # test_expert_store.py. The float32 expert mix rounds slightly
    # differently from stock bfloat16 and can push the next layer across
    # a router top-k near-tie.
    fused_trace, got_caches, kva_calls, router_calls = run_fused()
    ref_outs = run_stock(fused_trace)

    # Half-weight router fusion actually ran through kq.moe_router_matmul_topk.
    assert len(router_calls) > 0

    # Ring ownership was sealed and rotating kv_append ran on decode steps,
    # including after wrapping max_size=8.
    assert len(kva_calls) > 0
    assert ring_owned(got_caches[0], got_caches[0].keys, got_caches[0].values)

    # Snapshot safety: release_ring prevents overwriting an old snapshot.
    snap_k = got_caches[0].keys
    snap_copy = np.array(snap_k.astype(mx.float32))
    release_ring(got_caches[0])
    assert not ring_owned(got_caches[0], got_caches[0].keys, got_caches[0].values)
    got_caches[0].update_and_fetch(
        mx.ones((1, 2, 1, 128), dtype=mx.bfloat16) * 9.0,
        mx.ones((1, 2, 1, 128), dtype=mx.bfloat16) * 9.0,
    )
    mx.eval(got_caches[0].keys, snap_k)
    assert np.array_equal(np.array(snap_k.astype(mx.float32)), snap_copy)

    # Output parity per layer across prefill + wrapped decode steps.
    for step_i, (step_got, step_ref) in enumerate(zip(fused_trace, ref_outs)):
        for layer_i, ((_, g), r) in enumerate(zip(step_got, step_ref)):
            ga = np.array(g.astype(mx.float32))
            ra = np.array(r.astype(mx.float32))
            rel = np.linalg.norm(ga - ra) / max(np.linalg.norm(ra), 1e-6)
            assert rel < 3e-2, f"step {step_i} layer {layer_i}: rel={rel:.6f}"


def test_gemma4_batch_rotating_kv_sealed_and_mlp_prefill_threshold(monkeypatch):
    """BatchRotatingKVCache takes in-place kq.kv_append when sealed (and
    respects release_ring); Gemma-4 dense MLP calls kq.quantized_matmul_glu
    only at >= 2048 rows; _gemma_router_pes_f32 caches and invalidates on
    weight reload."""
    from gmlx.cache.kv_append import seal_ring_own
    from gmlx.cache.kv_cache import BatchRotatingKVCache

    # 1. BatchRotatingKVCache sealed kv_append + release_ring safety.
    bc = BatchRotatingKVCache(max_size=8, left_padding=[0, 0])
    mx.random.seed(51)
    k4 = mx.random.normal((2, 2, 4, 64)).astype(mx.bfloat16)
    v4 = mx.random.normal((2, 2, 4, 64)).astype(mx.bfloat16)
    bc.update_and_fetch(k4, v4)
    seen_kva = []
    real_kva = kq.kv_append

    def spy_kva(*a, **kw):
        seen_kva.append(a[2])
        return real_kva(*a, **kw)

    monkeypatch.setattr(kq, "kv_append", spy_kva)
    for _ in range(6):
        k1 = mx.random.normal((2, 2, 1, 64)).astype(mx.bfloat16)
        v1 = mx.random.normal((2, 2, 1, 64)).astype(mx.bfloat16)
        ok, ov = bc.update_and_fetch(k1, v1)
        seal_ring_own(bc, ok + ov)
        mx.eval(ok, ov)
    assert len(seen_kva) >= 4
    assert ring_owned(bc, bc.keys, bc.values)
    snap = np.array(bc.keys.astype(mx.float32))
    snap_arr = bc.keys
    release_ring(bc)
    bc.update_and_fetch(
        mx.ones((2, 2, 1, 64), dtype=mx.bfloat16) * 7.0,
        mx.ones((2, 2, 1, 64), dtype=mx.bfloat16) * 7.0,
    )
    mx.eval(bc.keys, snap_arr)
    assert np.array_equal(np.array(snap_arr.astype(mx.float32)), snap)
    monkeypatch.undo()

    # 2. Gemma-4 dense MLP prefill threshold (>= 2048 rows only).
    shell, _ = _gemma4_text_model(codec="q4_k", num_layers=1)
    modules.install_fused_moe_glu(shell)
    mlp = shell.layers[0].mlp
    qmm_calls = []
    real_qmm = kq.quantized_matmul_glu

    def spy_qmm(*a, **kw):
        qmm_calls.append(a[0].shape)
        return real_qmm(*a, **kw)

    monkeypatch.setattr(kq, "quantized_matmul_glu", spy_qmm)
    mx.eval(mlp(mx.random.normal((1, 1024, 512)).astype(mx.bfloat16)))
    assert qmm_calls == []
    mx.eval(mlp(mx.random.normal((1, 2048, 512)).astype(mx.bfloat16)))
    assert qmm_calls == [(1, 2048, 512)]
    monkeypatch.undo()

    # 3. _gemma_router_pes_f32 caches and invalidates on reload.
    r = shell.layers[0].router
    r.per_expert_scale = mx.ones((16,), dtype=mx.bfloat16) * 1.5
    p1 = modules._gemma_router_pes_f32(r)
    p2 = modules._gemma_router_pes_f32(r)
    assert p1.dtype == mx.float32 and p1 is p2
    r.per_expert_scale = mx.ones((16,), dtype=mx.bfloat16) * 2.5
    p3 = modules._gemma_router_pes_f32(r)
    assert p3 is not p1 and float(p3[0].item()) == pytest.approx(2.5)


def test_qwen3_fused_plain_norm_handoff():
    """Qwen3 TransformerBlock fuses plain residual adds + next RMSNorm via
    kq.add_rmsnorm_norm(weight=None) bit-exact against stock (while keeping
    stock Attention to preserve batched V-projection overlap)."""
    from gmlx._vendor.mlx_lm.models.qwen3 import ModelArgs, TransformerBlock
    from gmlx.cache.kv_cache import KVCache

    args = ModelArgs(
        model_type="qwen3",
        hidden_size=512,
        num_hidden_layers=2,
        intermediate_size=1024,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=256,
        num_key_value_heads=2,
        head_dim=128,
        rope_theta=1000000.0,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
    )
    mx.random.seed(37)

    class _Shell(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [TransformerBlock(args) for _ in range(2)]

    shell = _Shell()
    shell.set_dtype(mx.bfloat16)
    shell.eval()
    mx.eval(shell.parameters())

    stock_blk = type(shell.layers[0])
    stock_attn = type(shell.layers[0].self_attn)
    modules.install_fused_moe_glu(shell)
    assert type(shell.layers[0]).__name__ == "_FusedKQuantQwen3Block"
    assert type(shell.layers[0].self_attn) is stock_attn
    assert getattr(shell.layers[0], "_kq_next", None) is shell.layers[1]

    mx.random.seed(41)
    xs = [mx.random.normal((1, 5, 512)).astype(mx.bfloat16)] + [
        mx.random.normal((1, 1, 512)).astype(mx.bfloat16) for _ in range(4)
    ]
    mx.eval(*xs)

    c_fused = [KVCache() for _ in shell.layers]
    c_stock = [KVCache() for _ in shell.layers]
    for step_x in xs:
        hf = step_x
        for lay, c in zip(shell.layers, c_fused):
            hf = lay(hf, mask=None, cache=c)
        hs = step_x
        for lay, c in zip(shell.layers, c_stock):
            saved = type(lay)
            lay.__class__ = stock_blk
            try:
                hs = lay(hs, mask=None, cache=c)
            finally:
                lay.__class__ = saved
        mx.eval(hf, hs)
        assert mx.array_equal(hf, hs).item()


def test_mtp_shared_kv_from_prompt_cache_releases_ring():
    """_mtp_shared_kv_from_prompt_cache releases rotating ring ownership so
    the next 1-token update cannot overwrite K/V already handed to a drafter."""
    from types import SimpleNamespace

    from gmlx.cache.kv_append import seal_ring_own
    from gmlx.spec.helpers import _mtp_shared_kv_from_prompt_cache

    mx.random.seed(67)
    rc = RotatingKVCache(max_size=8)
    k4 = mx.random.normal((1, 2, 4, 64)).astype(mx.bfloat16)
    v4 = mx.random.normal((1, 2, 4, 64)).astype(mx.bfloat16)
    rc.update_and_fetch(k4, v4)
    # Fill to max_size=8 via 1-token steps so the next append wraps and
    # writes slot 0 (overwriting handed_k in place if ring_own is not released).
    for _ in range(4):
        k1 = mx.random.normal((1, 2, 1, 64)).astype(mx.bfloat16)
        v1 = mx.random.normal((1, 2, 1, 64)).astype(mx.bfloat16)
        ok, ov = rc.update_and_fetch(k1, v1)
        seal_ring_own(rc, ok + ov)
        mx.eval(ok, ov)
    assert ring_owned(rc, rc.keys, rc.values)

    fake_lm = SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(layer_type="sliding_attention")])
    )
    shared = _mtp_shared_kv_from_prompt_cache(fake_lm, [rc])
    assert "sliding_attention" in shared
    assert not ring_owned(rc, rc.keys, rc.values)

    handed_k, handed_v = shared["sliding_attention"]
    snap_k = np.array(handed_k.astype(mx.float32))
    snap_v = np.array(handed_v.astype(mx.float32))

    # Next 1-token update must not mutate the handed-out K/V buffers.
    rc.update_and_fetch(
        mx.ones((1, 2, 1, 64), dtype=mx.bfloat16) * 11.0,
        mx.ones((1, 2, 1, 64), dtype=mx.bfloat16) * 11.0,
    )
    mx.eval(rc.keys, rc.values, handed_k, handed_v)
    assert np.array_equal(np.array(handed_k.astype(mx.float32)), snap_k)
    assert np.array_equal(np.array(handed_v.astype(mx.float32)), snap_v)
