"""For every registered family and every legal cut, a split forward equals
the unsplit one bit for bit, caches included, on tiny models with random
weights. Each segment runs on its own pruned copy of the model, and the
hidden state crosses the wire codec at every cut, as it does between two
Macs."""
from __future__ import annotations

import pytest

import mlx.core as mx
from mlx.utils import tree_flatten

from gmlx.cache import kv_cache
from gmlx.cluster import contract, protocol
from gmlx.cluster.contract import PrunedLayer, PrunedModule
from gmlx.load.loader import build_model

_BASE = {"hidden_size": 32, "num_hidden_layers": 4, "intermediate_size": 64,
         "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
         "rms_norm_eps": 1e-5, "vocab_size": 64, "max_position_embeddings": 128,
         "rope_theta": 10000.0, "tie_word_embeddings": False}
_MIXED = ["sliding_attention", "full_attention", "full_attention", "sliding_attention"]


def _cfg(model_type, **kw):
    return {**_BASE, "model_type": model_type, **kw}


CONFIGS = {
    "qwen3": _cfg("qwen3"),
    "qwen2": _cfg("qwen2"),
    "qwen3_moe": _cfg("qwen3_moe", num_experts=4, num_experts_per_tok=2,
                      decoder_sparse_step=1, mlp_only_layers=[0], moe_intermediate_size=16,
                      norm_topk_prob=True),
    "phi3": _cfg("phi3"),
    "seed_oss": _cfg("seed_oss"),
    "ernie4_5_moe": _cfg("ernie4_5_moe", use_bias=False, moe_num_experts=4, moe_k=2,
                         moe_intermediate_size=16, moe_layer_start_index=1),
    "minimax": _cfg("minimax", num_experts_per_tok=2, num_local_experts=4,
                    shared_intermediate_size=16, rotary_dim=4, intermediate_size=16),
    "minimax_m3": _cfg("minimax_m3", num_experts_per_tok=2, num_local_experts=4,
                       dense_intermediate_size=64, shared_intermediate_size=16,
                       rotary_dim=4, intermediate_size=16,
                       mlp_layer_types=["dense", "sparse", "sparse", "sparse"]),
    "granite": _cfg("granite", logits_scaling=2.0, attention_multiplier=0.125,
                    embedding_multiplier=4.0, residual_multiplier=0.5,
                    attention_bias=False, mlp_bias=False),
    "hunyuan": _cfg("hunyuan", attention_bias=False, moe_topk=2, num_experts=4,
                    num_shared_expert=1, use_mixed_mlp_moe=True, use_qk_norm=True,
                    use_cla=True, cla_share_factor=2, moe_intermediate_size=16,
                    rope_scaling={"type": "dynamic", "factor": 1.0, "alpha": 1000.0}),
    "deepseek_v3": _cfg("deepseek_v3", moe_intermediate_size=16, num_key_value_heads=4,
                        n_shared_experts=1, n_routed_experts=4, kv_lora_rank=16,
                        q_lora_rank=16, qk_rope_head_dim=4, v_head_dim=8,
                        qk_nope_head_dim=8, num_experts_per_tok=2, first_k_dense_replace=1),
    "glm4_moe": _cfg("glm4_moe", moe_intermediate_size=16, norm_topk_prob=True, n_group=1,
                     topk_group=1, n_shared_experts=1, n_routed_experts=4,
                     routed_scaling_factor=1.0, num_experts_per_tok=2,
                     first_k_dense_replace=1, rope_scaling=None, use_qk_norm=True,
                     attention_bias=False, partial_rotary_factor=0.5),
    "llama": _cfg("llama", layer_types=_MIXED, sliding_window=4),
    "smollm3": _cfg("smollm3"),
    "ministral3": _cfg("ministral3", layer_types=_MIXED, sliding_window=4,
                       rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                        "llama_4_scaling_beta": 0.1,
                                        "original_max_position_embeddings": 4}),
    "gemma3_text": _cfg("gemma3_text", num_hidden_layers=6, sliding_window=4,
                        sliding_window_pattern=3, query_pre_attn_scalar=8),
    "gemma2": _cfg("gemma2", query_pre_attn_scalar=8.0),
    "gemma": _cfg("gemma"),
    "gpt_oss": _cfg("gpt_oss", num_local_experts=4, num_experts_per_tok=2,
                    sliding_window=4),
}

PROMPT = [[5, 9, 30, 41, 7, 60, 12], [3, 8, 22, 17, 50, 2, 33]]
DECODE = [[[11], [19]], [[40], [6]]]
LEFT_PAD = [2, 0]
# GatherMM runs float32 only on the CPU, so the MoE families run float32;
# the dense ones run bfloat16, the served activation dtype.
_F32 = {"deepseek_v3", "ernie4_5_moe", "glm4_moe", "gpt_oss", "hunyuan", "minimax",
        "minimax_m3", "qwen3_moe"}


def _dtype(model_type):
    return mx.float32 if model_type in _F32 else mx.bfloat16


def _build(model_type):
    mx.random.seed(7)
    model, _ = build_model(CONFIGS[model_type])
    model.set_dtype(_dtype(model_type))
    mx.eval(model.parameters())
    return model


def _copy(ref, model_type):
    model, _ = build_model(CONFIGS[model_type])
    model.set_dtype(_dtype(model_type))
    model.load_weights(tree_flatten(ref.parameters()))
    mx.eval(model.parameters())
    return model


class _Seg:
    def __init__(self, start, end):
        self.start, self.end = start, end


def _wire(h):
    """The hidden state through the frame codec, as a FORWARD carries it."""
    frame = protocol.Frame(op=protocol.Op.FORWARD,
                           tensors=[protocol.Tensor.from_mx(h, protocol.ROLE_HIDDEN)])
    (t,) = protocol.decode(protocol.to_bytes(frame)).tensors
    return t.to_mx()


def _install(adapter, owners, bounds):
    """Swap the coordinator's trunk for one that runs ``begin``, each
    segment on its own owner's trunk with the hidden state crossing the
    codec, then ``end``. The model's own ``__call__`` runs the head."""
    head = adapter.trunk_of(owners[0])
    base = type(head)

    def __call__(self, *args, **kwargs):
        inputs, cache, kw = adapter.bind(self, args, kwargs)
        h, carry = adapter.begin(self, inputs, cache, kw)
        for owner, (s, e) in zip(owners, bounds):
            trunk = adapter.trunk_of(owner)
            seg = None if cache is None else cache[s:e]
            if s:
                h = _wire(h)
            aux = adapter.local_aux(trunk, h, seg, s, e, carry)
            h, carry = adapter.layers(trunk, h, seg, s, e, aux, carry)
            mx.eval(h)
            if s:
                h = _wire(h)
        return adapter.end(self, h, carry, kw)

    head.__class__ = type(base.__name__, (base,), {"__call__": __call__})


def _to_batch(c):
    """The batch cache the engine makes for ``c`` (``_make_cache``)."""
    if isinstance(c, kv_cache.RotatingKVCache):
        return kv_cache.BatchRotatingKVCache(c.max_size, LEFT_PAD)
    assert isinstance(c, kv_cache.KVCache)
    return kv_cache.BatchKVCache(LEFT_PAD)


def _drive(model, caches, batch: bool):
    rows = slice(None) if batch else slice(0, 1)
    out = [model(mx.array(PROMPT)[rows], cache=caches)]
    mx.eval(out, [c.state for c in caches])
    for step in DECODE:
        out.append(model(mx.array(step)[rows], cache=caches))
        mx.eval(out[-1], [c.state for c in caches])
    return out


def _same_caches(a, b):
    assert [type(c) for c in a] == [type(c) for c in b]
    for i, (x, y) in enumerate(zip(a, b)):
        assert x.meta_state == y.meta_state, f"layer {i} meta"
        xs, ys = tree_flatten(x.state), tree_flatten(y.state)
        assert [k for k, _ in xs] == [k for k, _ in ys]
        for (k, u), (_, v) in zip(xs, ys):
            if u is None or v is None:      # a cache that holds nothing yet
                assert u is None and v is None, f"layer {i} state {k}"
                continue
            assert u.dtype == v.dtype and mx.array_equal(u, v), f"layer {i} state {k}"


def _plans(spec):
    """Every legal single cut, and the first and last legal cut together."""
    plans = [(c,) for c in spec.cuts]
    if len(spec.cuts) > 1:
        plans.append((spec.cuts[0], spec.cuts[-1]))
    return plans


def test_every_tiny_config_is_a_registered_family():
    assert set(CONFIGS) == set(contract.registered())


@pytest.mark.parametrize("batch", [False, True], ids=["b1", "b2"])
@pytest.mark.parametrize("model_type", sorted(CONFIGS))
def test_split_forward_equals_unsplit(model_type, batch):
    ref = _build(model_type)
    adapter = contract.adapter_for(model_type)
    adapter.check(ref)
    spec = adapter.spec(adapter.trunk_of(ref))
    assert spec.cuts
    for cuts in _plans(spec):
        _check_split(ref, adapter, model_type, cuts, spec.n_layers, batch)


def _check_split(ref, adapter, model_type, cuts, n, batch):
    bounds = list(zip((0,) + cuts, cuts + (n,)))

    base = _copy(ref, model_type)
    want_caches = kv_cache.make_prompt_cache(base)
    owners = []
    for s, e in bounds:
        owner = _copy(ref, model_type)
        adapter.prune(owner, _Seg(s, e))
        owners.append(owner)
    got_caches = [c for owner, (s, e) in zip(owners, bounds)
                  for c in adapter.make_cache(owner, s, e)]
    _same_caches(want_caches, got_caches)
    if batch:
        want_caches = [_to_batch(c) for c in want_caches]
        got_caches = [_to_batch(c) for c in got_caches]

    want = _drive(base, want_caches, batch)
    _install(adapter, owners, bounds)
    got = _drive(owners[0], got_caches, batch)
    for step, (u, v) in enumerate(zip(want, got)):
        assert u.dtype == v.dtype and mx.array_equal(u, v), f"cuts {cuts} step {step} logits"
    _same_caches(want_caches, got_caches)


def test_prune_keeps_only_the_segment():
    """A pruned follower holds its layers and nothing of the head; the
    coordinator keeps the embedding, the norm and the head."""
    ref = _build("qwen3")
    adapter = contract.adapter_for("qwen3")
    head, tail = _copy(ref, "qwen3"), _copy(ref, "qwen3")
    adapter.prune(head, _Seg(0, 1))
    adapter.prune(tail, _Seg(1, 4))
    layers = [type(m) for m in tail.model.layers]
    assert layers[0] is PrunedLayer and PrunedLayer not in layers[1:]
    assert isinstance(tail.model.embed_tokens, PrunedModule)
    assert isinstance(tail.model.norm, PrunedModule) and isinstance(tail.lm_head, PrunedModule)
    assert not any(k.startswith(("model.embed_tokens", "model.norm", "lm_head", "model.layers.0."))
                   for k, _ in tree_flatten(tail.parameters()))
    keys = {k for k, _ in tree_flatten(head.parameters())}
    assert "model.embed_tokens.weight" in keys and "lm_head.weight" in keys
    assert not any(k.startswith(("model.layers.1.", "model.layers.3.")) for k in keys)
    whole = {k for k, _ in tree_flatten(ref.parameters())}
    assert keys | {k for k, _ in tree_flatten(tail.parameters())} == whole
    with pytest.raises(RuntimeError, match="layer 0 is held by another node"):
        tail.model.layers[0](mx.zeros((1, 1, 32)))
    with pytest.raises(ValueError, match="outside"):
        adapter.prune(_copy(ref, "qwen3"), _Seg(2, 9))


def test_hunyuan_cuts_only_at_a_shared_kv_group():
    adapter = contract.adapter_for("hunyuan")
    spec = adapter.spec(adapter.trunk_of(_build("hunyuan")))
    assert spec.cuts == (2,) and spec.n_layers == 4 and spec.min_head_layers == 1


def test_an_adapter_refuses_a_trunk_it_was_not_written_for():
    from gmlx.cluster.errors import ClusterRefusal

    with pytest.raises(ClusterRefusal, match="Qwen2Model is not the trunk"):
        contract.adapter_for("qwen3").check(_build("qwen2"))


def test_a_split_minimax_m3_refuses_a_caller_mask():
    ref = _build("minimax_m3")
    adapter = contract.adapter_for("minimax_m3")
    with pytest.raises(ValueError, match="builds its own mask"):
        adapter.begin(adapter.trunk_of(ref), mx.array([[1, 2]]), None,
                      {"mask": mx.zeros((2, 2)), "input_embeddings": None})
