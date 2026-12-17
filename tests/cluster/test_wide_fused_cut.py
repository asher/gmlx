"""On the GPU, at up to eight tokens, a wide layer of width 1024 hands its
last expand to the next layer, which folds it into its first collapse. A
segment applies that expand before its cut instead, and the split equals
the unsplit model bit for bit, caches included. A Hy4-Flash trunk folds
its last expand into the head's mix and the final norm; a split's end
takes the head's kernel on the streams the last segment returns."""
from __future__ import annotations

import os

import mlx.core as mx
import pytest

if os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available():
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
