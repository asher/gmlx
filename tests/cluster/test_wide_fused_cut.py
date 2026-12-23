"""On the GPU, at up to eight tokens, a wide layer of width 1024 hands its
last expand to the next layer, which folds it into its first collapse. A
segment applies that expand before its cut instead, and the split equals
the unsplit model bit for bit, caches included. A Hy4-Flash trunk folds
its last expand into the head's mix and the final norm; a split's end
takes the head's kernel on the streams the last segment returns."""
from __future__ import annotations

import mlx.core as mx
import pytest

from helpers import _real_apple_gpu

if not _real_apple_gpu():
    pytest.skip("the fused route needs a real GPU and a GPU default device",
                allow_module_level=True)

from mlx.utils import tree_flatten

import test_contract_conformance as conformance
import tiny_families
from gmlx.cluster import contract
from gmlx.load.loader import build_model


def _served(model):
    """bfloat16 but for the model's float32 pins, in eval mode, as a load
    runs it: the fused kernels run only so."""
    cast = model.cast_predicate
    model.load_weights([(k, v.astype(mx.bfloat16)
                         if cast(k) and mx.issubdtype(v.dtype, mx.floating) else v)
                        for k, v in tree_flatten(model.parameters())])
    model.eval()
    mx.eval(model.parameters())
    return model


def _fused(trunk, x) -> bool:
    layer = trunk.layers[0]
    if hasattr(layer.attn_hc, "m1_fused_ok"):
        return layer.attn_hc.m1_fused_ok(x)
    from gmlx.models.hy_v4 import ihc_kernels

    return ihc_kernels.eligible(x, trunk.args.hc_mult, layer.attn_hc._mixer())


@pytest.mark.parametrize("model_type", ["deepseek_v4", "deepseek_v41", "glm5_next", "hy_v4",
                                        "hy_v4_flash"])
def test_a_segment_applies_the_pending_expand_before_its_cut(model_type, monkeypatch):
    cfg = {**tiny_families.CONFIGS[model_type], "hidden_size": 1024}
    monkeypatch.setitem(tiny_families.CONFIGS, model_type, cfg)
    ref = _served(tiny_families.build(model_type))

    def copy(ref, model_type):
        model, _ = build_model(cfg)
        model.load_weights(tree_flatten(ref.parameters()))
        model.eval()
        mx.eval(model.parameters())
        return model

    monkeypatch.setattr(conformance, "copy", copy)
    adapter = contract.adapter_for(model_type)
    trunk = adapter.trunk_of(ref)
    assert _fused(trunk, mx.zeros((1, 1, 4, 1024), mx.bfloat16))
    spec = adapter.spec(trunk)
    for cuts in conformance._plans(spec):
        conformance._check_split(ref, adapter, model_type, cuts, spec.n_layers, batch=False)


def test_deepseek_v41_wide_prefill_chains_fused_handoff_within_segments(monkeypatch):
    """At prefill widths past the M=1 cutoff (wide_fused_ok), a split
    DeepSeek-V4.1 chains the FFN expand hand-off across each segment's layers
    through _wide_step(..., carry=...) just like the unsplit trunk."""
    from gmlx.models.deepseek_v4 import hyper_connection as hc_mod
    from gmlx.models.deepseek_v41 import model as ds41_mod

    cfg = {**tiny_families.CONFIGS["deepseek_v41"], "hidden_size": 1024}
    monkeypatch.setitem(tiny_families.CONFIGS, "deepseek_v41", cfg)
    ref = _served(tiny_families.build("deepseek_v41"))

    def copy(r, _mt):
        model, _ = build_model(cfg)
        model.load_weights(tree_flatten(r.parameters()))
        model.eval()
        mx.eval(model.parameters())
        return model

    monkeypatch.setattr(conformance, "copy", copy)
    adapter = contract.adapter_for("deepseek_v41")
    trunk = adapter.trunk_of(ref)
    probe = mx.zeros((1, 20, 4, 1024), mx.bfloat16)
    assert not trunk.layers[0].attn_hc.m1_fused_ok(probe)
    assert trunk.layers[0].attn_hc.wide_fused_ok(probe)

    seen_calls: list[tuple[int, bool, bool]] = []
    orig_wide_step = ds41_mod.DeepseekV41Block._wide_step

    def spy_wide_step(self, *args, carry=None, **kwargs):
        seen_calls.append((self.layer_idx, carry is not None,
                           bool(carry is not None and carry[0] is not None)))
        return orig_wide_step(self, *args, carry=carry, **kwargs)

    monkeypatch.setattr(ds41_mod.DeepseekV41Block, "_wide_step", spy_wide_step)

    prompt = mx.array([[(i * 5 + 3) % 60 for i in range(20)]])
    spec = adapter.spec(trunk)
    c_ref = ref.make_cache()
    want = ref(prompt, cache=c_ref)
    mx.eval(want)
    mma_on = hc_mod._wide_mma_ok(mx.bfloat16)

    for cuts in conformance._plans(spec):
        seen_calls.clear()
        owners, bounds, _ = conformance._segments(ref, adapter, "deepseek_v41",
                                                  cuts, spec.n_layers)
        conformance._install(adapter, owners, bounds)
        c_got = owners[0].make_cache()
        got = owners[0](prompt, cache=c_got)
        mx.eval(got)
        assert len(seen_calls) == spec.n_layers
        assert all(has_box for _, has_box, _ in seen_calls)
        # Segment [4, 6) has no engram on layer 5, so layer 5 always receives
        # layer 4's chained FFN expand hand-off across every valid cut plan.
        assert (5, True, True) in seen_calls
        assert got.dtype == want.dtype == mx.bfloat16
        if not mma_on:
            assert mx.array_equal(want, got)

    # Also verify real wide-MMA fused expand+front chaining across interior
    # layers when the GPU supports bf16 simdgroup MMA (segment [2, 6) chains
    # layers 2 -> 3 -> 4 -> 5; cut at engram layer 2 flushes identically to
    # the whole trunk so output is bit-equal).
    if not mma_on:
        return

    engram_cfg = {**cfg, "engram_layer_ids": [1, 2]}
    monkeypatch.setitem(tiny_families.CONFIGS, "deepseek_v41", engram_cfg)
    ref_e = _served(tiny_families.build("deepseek_v41"))

    def copy_e(r, _mt):
        model, _ = build_model(engram_cfg)
        model.load_weights(tree_flatten(r.parameters()))
        model.eval()
        mx.eval(model.parameters())
        return model

    monkeypatch.setattr(conformance, "copy", copy_e)
    kernels: list[str] = []
    orig_kern = hc_mod._kern

    def spy_kern(name):
        kernels.append(name)
        return orig_kern(name)

    monkeypatch.setattr(hc_mod, "_kern", spy_kern)
    want_e = ref_e(prompt, cache=ref_e.make_cache())
    mx.eval(want_e)
    owners_e, bounds_e, _ = conformance._segments(ref_e, adapter, "deepseek_v41",
                                                  (2,), spec.n_layers)
    conformance._install(adapter, owners_e, bounds_e)
    kernels.clear()
    seen_calls.clear()
    got_e = owners_e[0](prompt, cache=owners_e[0].make_cache())
    mx.eval(got_e)
    assert mx.array_equal(want_e, got_e)
    assert all((i, True, True) in seen_calls for i in (3, 4, 5))
    assert kernels.count("_hc_expand_lag_front_wide_kernel") == 9


@pytest.mark.parametrize("layer0_moe", [False, True], ids=["dense0", "moe0"])
def test_nemochonk_metal_hc_jit_split_matches_unsplit(layer0_moe, monkeypatch):
    """On Metal with D=256 and bfloat16 activations (fp32 HC/router pins),
    NemoChonk runs its fused Metal HC JIT kernels across every sublayer and
    layer boundary. Splitting at any cut (single or multi-cut, dense or MoE
    layer 0) matches the unsplit model bit for bit, caches included."""
    from gmlx.models.nemochonk import hc_kernels

    cfg = {
        **tiny_families.CONFIGS["nemochonk"],
        "hidden_size": 256,
        "intermediate_size": [0, 64, 0, 0] if layer0_moe else [64, 0, 0, 0],
        "moe_intermediate_size": [16, 0, 0, 16] if layer0_moe else [0, 16, 0, 16],
    }
    monkeypatch.setitem(tiny_families.CONFIGS, "nemochonk", cfg)
    ref = _served(tiny_families.build("nemochonk"))

    def copy(r, _mt):
        model, _ = build_model(cfg)
        model.load_weights(tree_flatten(r.parameters()))
        model.eval()
        mx.eval(model.parameters())
        return model

    monkeypatch.setattr(conformance, "copy", copy)
    adapter = contract.adapter_for("nemochonk")
    trunk = adapter.trunk_of(ref)
    assert hc_kernels._jit_ok(mx.zeros((1, 1, 256), mx.float32), mx.bfloat16)

    seen_ops: list[str] = []
    orig_reduce = hc_kernels._run_reduce

    def spy_reduce(name, *a, **kw):
        seen_ops.append(name)
        return orig_reduce(name, *a, **kw)

    monkeypatch.setattr(hc_kernels, "_run_reduce", spy_reduce)
    spec = adapter.spec(trunk)
    for cuts in conformance._plans(spec):
        seen_ops.clear()
        conformance._check_split(ref, adapter, "nemochonk", cuts, spec.n_layers, batch=False)
        assert ("init_read2" if layer0_moe else "init_read1") in seen_ops
        assert "read1" in seen_ops or "read2" in seen_ops
    conformance._check_split(ref, adapter, "nemochonk", (spec.cuts[0],), spec.n_layers, batch=True)
