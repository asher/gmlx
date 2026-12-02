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

from .contract import (
    FULL,
    SLIDING,
    LayerLoop,
    PlainLoop,
    TypedMaskLoop,
    _known_class,
    register,
    segment_caches,
    trunk_module,
)
from .errors import ClusterRefusal

# A recurrent layer (gated delta, Mamba, short conv), and a layer that
# holds no cache.
SSM = "ssm"
NONE = "none"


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


class _HybridLoop(LayerLoop):
    """Attention layers beside recurrent ones. Each kind's mask comes from
    the segment's first cache of that kind, as the trunk builds it from the
    first of the stack: an attention mask from a KV cache, an SSM mask from
    a recurrent one. ``kinds(trunk, i)`` names layer ``i``'s kind,
    ``caches(owner, trunk, kind)`` makes a cache of a layer of that kind. A
    layer of kind NONE holds no slot in the cache list and takes the SSM
    mask, as the trunk passes it. ``window(trunk)`` is the sliding
    window."""

    def __init__(self, *trunk_classes, kinds, caches, window=None, norm="norm",
                 embed="embed_tokens", trunk_attr="model", **kw):
        super().__init__(*trunk_classes, **kw)
        self.trunk_attr = trunk_attr
        self._kinds = kinds
        self._caches = caches
        self._window = window
        self._norm = norm
        self._embed = embed

    def kind(self, trunk, i):
        kinds = trunk.__dict__.get("_gmlx_kinds")
        return kinds[i] if kinds is not None else self._kinds(trunk, i)

    def prune(self, owner, segment):
        # A kind is read from its layer's module, which pruning drops, so
        # the kinds of the whole stack are kept on the trunk first.
        trunk = self.trunk_of(owner)
        if "_gmlx_kinds" not in trunk.__dict__:
            kinds = tuple(self._kinds(trunk, i) for i in range(len(trunk.layers)))
            object.__setattr__(trunk, "_gmlx_kinds", kinds)
        super().prune(owner, segment)

    def layer_cache(self, owner, trunk, i):
        return self._caches(owner, trunk, self.kind(trunk, i))

    def cached(self, trunk, i) -> bool:
        return self.kind(trunk, i) != NONE

    def cut_ok(self, trunk, c):
        # A segment starts on a layer with a cache, and the coordinator's
        # holds one, so no segment's cache list is empty.
        return self.cached(trunk, c) and any(self.cached(trunk, j) for j in range(c))

    def cache_count(self, trunk, start, end):
        return sum(1 for i in range(start, end) if self.cached(trunk, i))

    def make_cache(self, owner, start, end):
        trunk = self.trunk_of(owner)
        return [self.layer_cache(owner, trunk, i) for i in range(start, end)
                if self.cached(trunk, i)]

    def pairs(self, trunk, cache_seg, start, end):
        """``(i, cache)`` of each layer of the segment; None for a layer of
        kind NONE or a run with no caches."""
        n = self.cache_count(trunk, start, end)
        if cache_seg is not None and len(cache_seg) != n:
            raise ValueError(f"segment [{start}, {end}) got {len(cache_seg)} caches, "
                             f"not {n}")
        it = iter(cache_seg or ())
        return [(i, next(it) if cache_seg is not None and self.cached(trunk, i) else None)
                for i in range(start, end)]

    def mask(self, mod, trunk, kind, h, c):
        if kind == SSM:
            return mod.create_ssm_mask(h, c)
        if kind == SLIDING:
            return mod.create_attention_mask(h, c, window_size=self._window(trunk))
        return mod.create_attention_mask(h, c)

    def local_aux(self, trunk, h, cache_seg, start, end, carry):
        mod = trunk_module(trunk, self.trunk_classes)
        first: dict = {}
        for i, c in self.pairs(trunk, cache_seg, start, end):
            k = self.kind(trunk, i)
            if k != NONE:
                first.setdefault(k, c)
        aux = {k: self.mask(mod, trunk, k, h, c) for k, c in first.items()}
        aux[NONE] = aux.get(SSM)
        return aux

    def layers(self, trunk, h, cache_seg, start, end, aux, carry):
        for i, c in self.pairs(trunk, cache_seg, start, end):
            h = self.call_layer(trunk, i, trunk.layers[i], h, aux.get(self.kind(trunk, i)),
                                c, aux, carry)
        return h, carry

    def begin(self, trunk, inputs, cache, kw):
        emb = kw.get("input_embeddings") if self.embeddings else None
        h = emb if emb is not None else getattr(trunk, self._embed)(inputs)
        return self.scale(trunk, h), {}

    def end(self, trunk, h, carry, kw):
        return getattr(trunk, self._norm)(h)

    def head_modules(self, owner):
        trunk = self.trunk_of(owner)
        return [(trunk, self._embed), (trunk, self._norm), (self.head_owner(owner), "lm_head")]

    def head_owner(self, owner):
        return owner


def _arrays_or_kv(owner, trunk, kind):
    from gmlx.cache.kv_cache import ArraysCache, KVCache

    return ArraysCache(size=2) if kind == SSM else KVCache()


def _linear_kind(trunk, i):
    return SSM if trunk.layers[i].is_linear else FULL


class _Qwen35Loop(_HybridLoop):
    """The Qwen3.5 text trunk, under the text model or the dense model's
    wrapper (``language_model``). The trunk of the vision path re-runs the
    whole trunk once per row (a batch of one row, or a left-padded batch
    prefill), which a split does not do, so it is refused by name."""

    _PER_ROW = ("language.Qwen3_5Model",)

    def head_owner(self, owner):
        return getattr(owner, "language_model", owner)

    def trunk_of(self, owner):
        return self.head_owner(owner).model

    def check(self, owner):
        trunk = self.trunk_of(owner)
        if _known_class(trunk, self._PER_ROW) is not None:
            raise ClusterRefusal(
                f"{type(trunk).__name__} runs a row at a time through its per-row "
                "fallback, which re-enters the whole trunk; a split runs the text "
                "path's trunk only")
        super().check(owner)


class _FalconH1Loop(_HybridLoop):
    """Every layer runs Mamba and attention side by side on one cache list
    of both: the SSM mask comes from the segment's first layer's recurrent
    cache, the attention mask from its KV cache."""

    def local_aux(self, trunk, h, cache_seg, start, end, carry):
        mod = trunk_module(trunk, self.trunk_classes)
        first = segment_caches(cache_seg, start, end)[0]
        ssm, kv = (None, None) if first is None else (first[0], first[1])
        return {SSM: mod.create_ssm_mask(h, ssm), FULL: mod.create_attention_mask(h, kv)}

    def layers(self, trunk, h, cache_seg, start, end, aux, carry):
        for i, c in zip(range(start, end), segment_caches(cache_seg, start, end)):
            h = trunk.layers[i](h, cache=(None, None) if c is None else c,
                                attn_mask=aux[FULL], mamba_mask=aux[SSM])
        return h, carry


class _Lfm3Loop(_HybridLoop):
    """Short conv, sliding and full attention layers. A wide prefill chunk
    evaluates each layer as it ends, as the trunk does."""

    def begin(self, trunk, inputs, cache, kw):
        if trunk.args.decision:
            from gmlx.load.decision import DecisionModelOnly

            raise DecisionModelOnly()
        if kw.get("hidden_sink") is not None:
            raise ValueError("a split LFM3 trunk captures no layer inputs")
        return super().begin(trunk, inputs, cache, kw)

    def layers(self, trunk, h, cache_seg, start, end, aux, carry):
        from gmlx.models.lfm3.model import PREFILL_EVAL_ROWS

        per_layer = cache_seg is not None and h.shape[1] >= PREFILL_EVAL_ROWS
        for i, c in self.pairs(trunk, cache_seg, start, end):
            kind = self.kind(trunk, i)
            h = trunk.layers[i](h, aux[kind], c)
            if per_layer:
                # The conv tail, as the trunk evaluates it.
                mx.eval(h, *([c[0]] if kind == SSM else []))
        return h, carry


def _lfm3_kind(trunk, i):
    t = trunk.layers[i].layer_type
    return SSM if t == "conv" else SLIDING if t == "sliding_attention" else FULL


def _lfm3_cache(owner, trunk, kind):
    from gmlx.cache.kv_cache import ArraysCache, KVCache, RotatingKVCache

    if kind == SSM:
        return ArraysCache(size=1)
    if kind == SLIDING:
        return RotatingKVCache(max_size=trunk.sliding_window)
    return KVCache()


_NEMOTRON_KIND = {"*": FULL, "M": SSM}


def _falcon_cache(owner, trunk, kind):
    from gmlx.cache.kv_cache import ArraysCache, CacheList, KVCache

    return CacheList(ArraysCache(size=2), KVCache())


class _ScaledHybridLoop(_HybridLoop):
    def __init__(self, *trunk_classes, factor, **kw):
        super().__init__(*trunk_classes, **kw)
        self._factor = factor

    def scale(self, trunk, h):
        return h * self._factor(trunk)


def _hybrid() -> dict:
    qwen35 = dict(kinds=_linear_kind, caches=_arrays_or_kv, cache_kw=True)
    return {
        "qwen3_5": _Qwen35Loop("qwen3_5.Qwen3_5TextModel", **qwen35),
        "qwen3_5_moe": _Qwen35Loop("qwen3_5.Qwen3_5TextModel", **qwen35),
        "qwen3_next": _HybridLoop("qwen3_next.Qwen3NextModel", embeddings=False, **qwen35),
        "granitemoehybrid": _ScaledHybridLoop(
            "granitemoehybrid.GraniteMoeHybridModel", embeddings=False, cache_kw=True,
            kinds=lambda t, i: FULL if t.layers[i].layer_type == "attention" else SSM,
            caches=_arrays_or_kv, factor=lambda t: t.embedding_multiplier),
        "falcon_h1": _FalconH1Loop(
            "falcon_h1.FalconH1Model", embeddings=False, kinds=lambda t, i: FULL,
            caches=_falcon_cache, norm="final_layernorm"),
        "nemotron_h": _HybridLoop(
            "nemotron_h.model.NemotronHModel", cache_kw=True,
            kinds=lambda t, i: _NEMOTRON_KIND.get(t.layers[i].block_type, NONE),
            caches=_arrays_or_kv, embed="embeddings", norm="norm_f",
            trunk_attr="backbone"),
        "lfm3": _Lfm3Loop(
            "lfm3.model.Lfm3Model", kinds=_lfm3_kind, caches=_lfm3_cache,
            window=lambda t: t.sliding_window),
    }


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
        "glm4": PlainLoop("glm4.Glm4Model", embeddings=False, cache_kw=True),
        "qwen2_moe": PlainLoop("qwen2_moe.Qwen2MoeModel", embeddings=False),
        "hy_v3": PlainLoop("hy_v3.model.HYV3Model", embeddings=False, cache_kw=True),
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
    for model_type, adapter in {**plain, **typed, **_hybrid()}.items():
        register(model_type, adapter)


_register_all()


_WIDE = "a residual wider than one hidden state: the wide-residual adapter comes later"
_UNREAD = "not yet read; refused until an adapter passes conformance"

# Every other model type in gmlx/load/arch_table.py, with the reason it is
# not split. A model of one of these types loads on one Mac as it does
# without a cluster.
UNSUPPORTED: dict[str, str] = {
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
    "diffusion_gemma": "a block-diffusion encoder-decoder, not a causal layer stack",
    "gemma_embedding": "an embedding encoder: no generation to split",
    "gemma_embedding2": "an embedding encoder: no generation to split",
}
