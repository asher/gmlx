"""The cluster adapter of each model type, and why every other model
type in the arch table is not split.

Each adapter mirrors its trunk's ``__call__``: the embedding and its
scale, which cache each mask comes from, and how one layer is called.
``tests/cluster/test_contract_conformance.py`` holds every registered
family to the unsplit forward bit for bit, and
``tests/cluster/test_cluster_arch_tripwire.py`` fails when the arch table
gains a model type that is in neither list.
"""
from __future__ import annotations

import mlx.core as mx

from .contract import FULL, PlainLoop, TypedMaskLoop, register, segment_caches, trunk_module


class _ScaledLoop(PlainLoop):
    """One mask; the embedding is scaled by ``factor(trunk)``."""

    def __init__(self, *trunk_classes, factor, **kw):
        super().__init__(*trunk_classes, **kw)
        self._factor = factor

    def scale(self, trunk, h):
        return h * self._factor(trunk)


class _Gemma3Loop(TypedMaskLoop):
    def scale(self, trunk, h):
        # In place, as the trunk does: input_embeddings change with it.
        h *= mx.array(trunk.args.hidden_size**0.5, mx.bfloat16).astype(h.dtype)
        return h


class _HunyuanLoop(PlainLoop):
    """Cross-layer attention: a layer reuses the KV of the first layer of
    its group of ``cla_share_factor``. A cut inside a group would carry
    that KV across, so the legal cuts are the group starts."""

    def _factor(self, trunk) -> int:
        a = trunk.args
        return int(a.cla_share_factor) if a.use_cla else 1

    def cut_ok(self, trunk, c):
        return c % self._factor(trunk) == 0

    def layers(self, trunk, h, cache_seg, start, end, aux, carry):
        f = self._factor(trunk)
        if start % f:
            raise ValueError(f"segment start {start} is inside a group of {f} layers")
        shared = None
        for i, c in zip(range(start, end), segment_caches(cache_seg, start, end)):
            if (not trunk.args.use_cla) or i % trunk.args.cla_share_factor == 0:
                shared = None
            h, shared = trunk.layers[i](h, aux[FULL], c, shared)
        return h, carry


class _MiniMaxM3Loop(PlainLoop):
    def begin(self, trunk, inputs, cache, kw):
        if kw.get("mask") is not None:
            raise ValueError("a split MiniMax-M3 trunk builds its own mask; "
                             "it takes none from the caller")
        return super().begin(trunk, inputs, cache, kw)

    def layer_cache(self, owner, trunk, i):
        from gmlx.cache.kv_cache import KVCache
        from gmlx.models.minimax_m3 import MSAKVCache

        return MSAKVCache() if getattr(trunk.layers[i].self_attn, "msa", False) else KVCache()


class _Ministral3Loop(TypedMaskLoop):
    """Llama 4 attention scaling: every layer takes a scale built from the
    token positions, so it is an aux value of each segment. Its offset
    comes from a cache of layer 0's kind, the cache the trunk reads."""

    def extra_aux(self, trunk, h, caches, start, end):
        mod = trunk_module(trunk, self.trunk_classes)
        if all(c is None for c in caches):
            offset = 0
        else:
            want = self.kind(trunk, 0)
            same = [c for i, c in zip(range(start, end), caches) if self.kind(trunk, i) == want]
            offset = (same or caches)[0].offset
        rp = trunk.args.rope_parameters
        scale = mod._get_llama_4_attn_scale(
            h.shape[1], offset, rp["llama_4_scaling_beta"],
            rp["original_max_position_embeddings"]).astype(h.dtype)
        return {"attn_scale": scale}

    def call_layer(self, trunk, i, layer, h, mask, c, aux, carry):
        return layer(h, aux["attn_scale"], mask, cache=c)


def _layer_type_slides(trunk, i) -> bool:
    return trunk.layer_types[i] == "sliding_attention"


def _register_all() -> None:
    plain = {
        "qwen3": PlainLoop("qwen3.Qwen3Model"),
        "qwen2": PlainLoop("qwen2.Qwen2Model"),
        "qwen3_moe": PlainLoop("qwen3_moe.Qwen3MoeModel"),
        "phi3": PlainLoop("phi3.Phi3Model", embeddings=False),
        "seed_oss": PlainLoop("seed_oss.SeedModel", embeddings=False, cache_kw=True),
        "ernie4_5_moe": PlainLoop("ernie4_5_moe.Ernie45Model", embeddings=False),
        "minimax": PlainLoop("minimax.MiniMaxModel", embeddings=False),
        "minimax_m3": _MiniMaxM3Loop("minimax_m3.MiniMaxM3Model"),
        "granite": _ScaledLoop("granite.GraniteModel", embeddings=False, cache_kw=True,
                               factor=lambda t: t.embedding_multiplier),
        "hunyuan": _HunyuanLoop("hunyuan.HunYuanModel", embeddings=False),
        "deepseek_v3": PlainLoop("deepseek_v3.DeepseekV3Model", embeddings=False,
                                 cache_kw=True, return_array=True),
        "glm4_moe": PlainLoop("glm4_moe.LanguageModel", embeddings=False, cache_kw=True),
        # One mask, as the trunk builds it: this trunk applies no window.
        "gemma2": _ScaledLoop("gemma2.GemmaModel", embeddings=False, return_array=True,
                              factor=lambda t: t.args.hidden_size**0.5),
        "gemma": _ScaledLoop("gemma.GemmaModel", embeddings=False,
                             factor=lambda t: t.args.hidden_size**0.5),
    }
    typed = {
        "llama": TypedMaskLoop(
            "llama.LlamaModel", cache_kw=True, sliding=_layer_type_slides,
            window=lambda t: t.sliding_window,
            cache_window=lambda o: o.model.sliding_window),
        # SmolLM3 runs the llama trunk; its model has no make_cache, so every
        # layer gets a plain KV cache.
        "smollm3": TypedMaskLoop(
            "llama.LlamaModel", cache_kw=True, sliding=_layer_type_slides,
            window=lambda t: t.sliding_window),
        "ministral3": _Ministral3Loop(
            "ministral3.LanguageModel", sliding=_layer_type_slides,
            window=lambda t: t.sliding_window,
            cache_window=lambda o: o.model.sliding_window),
        "gemma3_text": _Gemma3Loop(
            "gemma3_text.Gemma3Model",
            sliding=lambda t, i: (t.sliding_window_pattern > 1 and i % t.sliding_window_pattern
                                  != t.sliding_window_pattern - 1),
            window=lambda t: t.window_size,
            cache_window=lambda o: o.args.sliding_window),
        "gpt_oss": TypedMaskLoop(
            "gpt_oss.GptOssMoeModel",
            sliding=lambda t, i: t.layer_types[i] != "full_attention",
            window=lambda t: t.window_size,
            cache_window=lambda o: o.args.sliding_window),
    }
    for model_type, adapter in {**plain, **typed}.items():
        register(model_type, adapter)


_register_all()


_HYBRID = "attention and recurrent layers: the hybrid adapter comes later"
_WIDE = "a residual wider than one hidden state: the wide-residual adapter comes later"
_UNREAD = "not yet read; refused until an adapter passes conformance"
_LATER = "a plain layer loop, not in the first adapter set"

# Every other model type in gmlx/load/arch_table.py, with the reason it is
# not split. A model of one of these types loads on one Mac as it does
# without a cluster.
UNSUPPORTED: dict[str, str] = {
    "qwen3_5": _HYBRID,
    "qwen3_5_moe": _HYBRID,
    "qwen3_next": _HYBRID,
    "granitemoehybrid": _HYBRID,
    "falcon_h1": _HYBRID,
    "nemotron_h": _HYBRID,
    "lfm3": _HYBRID,
    "deepseek_v4": _WIDE,
    "deepseek_v41": _WIDE,
    "hy_v4": _WIDE,
    "hy_v4_flash": _WIDE,
    "glm5_next": _WIDE,
    "gemma4_text": "layers share KV across the stack, which limits the cuts: "
                   "its adapter comes later",
    "kimi_k3": "banked residuals would cross the cuts: its adapter comes later",
    "gemma3n": _UNREAD,
    "qwen4_exp": _UNREAD,
    "sensenova_loop": _UNREAD,
    "ricursive": _UNREAD,
    "beam": _UNREAD,
    "flint": _UNREAD,
    "inkling2": _UNREAD,
    "muse_glimmer": _UNREAD,
    "muse_spark": _UNREAD,
    "k2_horizon": _UNREAD,
    "granite_switch": _UNREAD,
    "glm_moe_dsa": _UNREAD,
    "glm4": _LATER,
    "hy_v3": _LATER,
    "qwen2_moe": _LATER,
    "diffusion_gemma": "a block-diffusion encoder-decoder, not a causal layer stack",
    "gemma_embedding": "an embedding encoder: no generation to split",
    "gemma_embedding2": "an embedding encoder: no generation to split",
}
