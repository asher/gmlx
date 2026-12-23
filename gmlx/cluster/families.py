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

import math
from dataclasses import replace

import mlx.core as mx

from .contract import (
    FULL,
    SLIDING,
    ClusterSpec,
    LayerLoop,
    PlainLoop,
    TypedMaskLoop,
    _known_class,
    register,
    segment_caches,
    trunk_module,
)
from .errors import ClusterProtocolError, ClusterRefusal

# A recurrent layer (gated delta, Mamba, short conv), and a layer that
# holds no cache.
SSM = "ssm"
NONE = "none"


# Readers of the settings that change a family's forward beyond rounding
# (SegmentAdapter.settings), each read as the model code reads it. A flag
# the model reads at build time, inside the build's env window, is read
# from ``env`` before os.environ; one it reads at each call, outside any
# window, from os.environ alone. A setting at its default is left out, so
# a LOAD from a build that sends none matches.

def _flag(name, env, on, default=False) -> dict[str, str]:
    from gmlx.envflags import env_value

    value = on(env_value(name, env))
    return {} if value == default else {name: "1" if value else "0"}


def _sparse_attn(env, arch=None) -> dict[str, str]:
    """The lossy top-k decode attention (``gmlx.upstream.sparse_sdpa``):
    llama's once its load installed it in this process, ``arch``'s where
    GMLX_SPARSE_ARCHS names it. Its budget and depth only while it is on."""
    from gmlx.envflags import env_bool, env_value
    from gmlx.upstream import sparse_sdpa

    # Build time: the load installs or configures the route. The budget
    # and depth are read at each call.
    on = env_bool("GMLX_SPARSE_ATTN", False, env)
    if arch is None:
        name = "GMLX_SPARSE_ATTN"
        on = on or sparse_sdpa._installed
    else:
        name = f"GMLX_SPARSE_ATTN with {arch} in GMLX_SPARSE_ARCHS"
        archs = (env_value("GMLX_SPARSE_ARCHS", env) or "").split(",")
        on = on and arch in {a.strip() for a in archs}
    if not on:
        return {}

    def num(key, default):
        try:
            return str(int(env_value(key) or default))
        except ValueError:
            return str(default)
    return {name: "1", "GMLX_SPARSE_K": num("GMLX_SPARSE_K", 2048),
            "GMLX_SPARSE_MIN_S": num("GMLX_SPARSE_MIN_S", 8192)}


def _hy4_settings(env) -> dict[str, str]:
    # Call time.
    return _flag("GMLX_HY4_SPARSE_DISABLE", None, lambda v: v not in (None, "", "0"))


def _glm5_settings(env) -> dict[str, str]:
    # Read once at import, in each process.
    from gmlx.models.glm5_next import model

    return {"GMLX_GLM5_SPARSE_DISABLE": "1"} if model._SPARSE_DISABLE else {}


def _ds41_settings(env) -> dict[str, str]:
    # Call time, and at each cache's make.
    from gmlx.envflags import env_auto_bool

    out = _flag("GMLX_DS41_QAT", None, lambda v: v != "0", default=True)
    if env_auto_bool("GMLX_DS41_INDEXER_KV_Q8") is True:
        out["GMLX_DS41_INDEXER_KV_Q8"] = "1"
    return out


def _m3_settings(env) -> dict[str, str]:
    # Call time. GMLX_MSA_DISABLE, a build-time flag, rides in the LOAD's
    # msa block (hop.msa_block).
    return _flag("GMLX_MSA_F32_SCORES", None, lambda v: v == "1")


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


class _Gemma4Loop(LayerLoop):
    """The Gemma 4 text trunk. Its last layers write no KV: each reads the
    KV that the last layer of its type before them wrote in the same
    forward, so a cut lands at or before the first of those sources, and
    every KV-shared layer runs in the last segment. The per-layer inputs
    cross as carry, each segment given its own layers' and none sent
    back, and keep_last as a role: the last KV-writing layer
    writes from every column and the layers after it run on the kept
    ones, in the last segment, as the trunk runs them. That segment
    replies at the width it was sent, the kept columns last and zeros
    before them, and ``end`` cuts them before the norm."""

    trunk_order = True
    _EMBED = ("token_embd.weight", "per_layer_token_embd.weight",
              "per_layer_model_proj.weight", "per_layer_proj_norm.weight")
    _HEAD = ("embed_tokens", "norm", "embed_tokens_per_layer",
             "per_layer_model_projection", "per_layer_projection_norm")

    def spec(self, trunk) -> ClusterSpec:
        n = len(trunk.layers)
        cuts = tuple(c for c in range(self.min_head_layers, n) if self.cut_ok(trunk, c))
        return ClusterSpec(n_layers=n, cuts=cuts, min_head_layers=self.min_head_layers,
                           carry_roles=("per_layer_inputs", "keep_last"),
                           embed_tensors=self._EMBED)

    def cut_ok(self, trunk, c):
        sources = trunk.previous_kvs[trunk.first_kv_shared_layer_idx:]
        return not sources or c <= min(sources)

    def carry_ranges(self, trunk, *, rows, cols, keys, batch):
        from .hop import CarryRange

        # begin() emits keep_last only when 0 < keep_last < cols.
        return {"keep_last": (CarryRange(1, cols, ((1,),))
                              if cols > 1 else CarryRange(1, 1, ()))}

    def carry_wire(self, trunk, wire, value_bytes):
        # A hop is sent its own layers' per-layer inputs.
        per = trunk.hidden_size_per_layer_input or 0
        return replace(wire, out_layer=(per * value_bytes,) * len(trunk.layers))

    def cache_count(self, trunk, start, end):
        return max(0, min(end, trunk.first_kv_shared_layer_idx) - start)

    def make_cache(self, owner, start, end):
        # LanguageModel.make_cache reads the config alone, and gives the
        # KV-writing layers' caches; the split's model class makes its own.
        mod = trunk_module(self.trunk_of(owner), self.trunk_classes)
        return mod.LanguageModel.make_cache(owner)[start:end]

    def head_modules(self, owner):
        trunk = self.trunk_of(owner)
        return [(trunk, name) for name in self._HEAD]

    def _caches(self, trunk, cache_seg, start, end):
        """One entry per layer: the segment's caches, then None for the
        KV-shared layers."""
        n = self.cache_count(trunk, start, end)
        if cache_seg is None:
            return [None] * (end - start)
        if len(cache_seg) != n:
            raise ValueError(f"segment [{start}, {end}) got {len(cache_seg)} caches, not {n}")
        return list(cache_seg) + [None] * (end - start - n)

    def begin(self, trunk, inputs, cache, kw):
        if kw.get("mask") is not None:
            raise ValueError("a split Gemma 4 trunk builds its own masks; it takes none "
                             "from the caller")
        if kw.get("mm_token_type_ids") is not None or kw.get("token_type_ids") is not None:
            raise ValueError("a split Gemma 4 trunk runs text only")
        if (kw.get("capture_layer_ids") or kw.get("hidden_sink") is not None
                or kw.get("shared_kv_sink") is not None
                or (kw.get("kwargs") or {}).get("skip_final_norm")):
            raise ValueError("a split Gemma 4 trunk captures no hidden states or shared KV")
        if kw.get("logits_to_keep"):
            raise ValueError("a split Gemma 4 trunk keeps columns by keep_last only")
        emb = kw.get("inputs_embeds")
        h = trunk.embed_tokens(inputs) * trunk.embed_scale if emb is None else emb
        carry = {}
        if trunk.hidden_size_per_layer_input:
            mod = trunk_module(trunk, self.trunk_classes)
            ple = kw.get("per_layer_inputs")
            if inputs is not None and ple is None:
                ple = trunk.get_per_layer_inputs(inputs)
            elif ple is not None and ple.shape[1] != h.shape[1]:
                offset = next((mod._cache_columns(c) for c in (cache or [])
                               if c is not None and hasattr(c, "offset")), 0)
                first = min(offset, max(ple.shape[1] - h.shape[1], 0))
                ple = ple[:, first:first + h.shape[1]]
            if ple is not None or inputs is not None:
                carry["per_layer_inputs"] = trunk.project_per_layer_inputs(h, ple)
        keep = kw.get("keep_last")
        if keep:
            keep_i = int(keep)
            if 0 < keep_i < h.shape[1]:
                carry["keep_last"] = mx.array([keep_i], mx.int32)
        return h, carry

    def local_aux(self, trunk, h, cache_seg, start, end, carry):
        """The mask of each layer type, from the segment's first cache of
        that type, as ``_make_masks`` builds it from the stack's first."""
        mod = trunk_module(trunk, self.trunk_classes)
        types = trunk.config.layer_types
        masks: dict = {}
        for i, c in zip(range(start, end), self._caches(trunk, cache_seg, start, end)):
            t = types[i]
            if t in masks:
                continue
            if t == "full_attention":
                masks[t] = mod.create_attention_mask(
                    h, c, return_array=(h.shape[1] > 1
                                        and getattr(c, "left_padding", None) is not None))
            else:
                masks[t] = mod.create_attention_mask(
                    h, c, window_size=trunk.window_size,
                    return_array=h.shape[1] > 1 and c is not None and mod._cache_has_prefix(c))
        return masks

    def layers(self, trunk, h, cache_seg, start, end, aux, carry):
        caches = self._caches(trunk, cache_seg, start, end)
        first = trunk.first_kv_shared_layer_idx
        ple = carry.get("per_layer_inputs")
        want_dim = int(getattr(trunk, "hidden_size_per_layer_input", 0) or 0)
        if ple is not None:
            if ple.ndim == 4 and ple.shape[2] != end - start:
                # A coordinator of another build sends every layer's.
                raise ClusterProtocolError(
                    f"a request for layers {start}-{end} carries the per-layer inputs of "
                    f"{ple.shape[2]} layers, not {end - start}")
            if (ple.dtype not in (mx.float16, mx.bfloat16, mx.float32)
                    or ple.ndim != 4
                    or tuple(ple.shape[:2]) != tuple(h.shape[:2])
                    or (want_dim and ple.shape[3] != want_dim)):
                raise ClusterProtocolError(
                    f"a request for layers {start}-{end} carries per_layer_inputs of "
                    f"shape {tuple(ple.shape)} and dtype {ple.dtype}, expected "
                    f"({h.shape[0]}, {h.shape[1]}, {end - start}, {want_dim})")
        keep = int(carry["keep_last"][0].item()) if "keep_last" in carry else 0
        masks = [aux[trunk.config.layer_types[i]] for i in range(start, end)]
        # The trunk's first kept-column layer, read where the last
        # KV-writing layer is held: the last segment.
        kept_from = None
        if keep and start <= first - 1 < end:
            view = [None] * first
            view[first - 1] = caches[first - 1 - start]
            kept_from = trunk._kept_from(h, view, keep)
        shift = 0 if kept_from is None else h.shape[1] - keep
        if kept_from is not None:
            masks = trunk._kept_masks(masks, kept_from - start, keep)
        shared: dict = {}
        for i, c, m in zip(range(start, end), caches, masks):
            kvs, offset = shared.get(trunk.previous_kvs[i], (None, None))
            # The segment's own per-layer inputs (carry_for).
            pli = None if ple is None else ple[:, :, i - start, :]
            kept = {}
            if kept_from is not None and i >= kept_from:
                if i < first:
                    kept = {"keep_last": keep}
                else:
                    if i == kept_from:
                        h = h[:, -keep:, :]
                    offset = offset + shift
                if pli is not None:
                    pli = pli[:, -keep:, :]
            h, kvs, offset = trunk.layers[i](h, m, c, per_layer_input=pli, shared_kv=kvs,
                                             offset=offset, window=trunk.window_size, **kept)
            shared[i] = (kvs, offset)
        # The coordinator keeps the per-layer inputs (merge_carry), and its
        # end reads keep_last only where the columns were cut.
        back = {k: v for k, v in carry.items() if k != "per_layer_inputs"}
        if end == len(trunk.layers):
            if kept_from is None:
                back.pop("keep_last", None)
            else:
                pad = mx.zeros((h.shape[0], shift, *h.shape[2:]), h.dtype)
                h = mx.concatenate([pad, h], axis=1)
        return h, back

    def carry_for(self, trunk, carry, start, end):
        ple = carry.get("per_layer_inputs")
        if ple is None:
            return carry
        return {**carry, "per_layer_inputs": ple[:, :, start:end]}

    def merge_carry(self, trunk, carry, back, start, end):
        if "per_layer_inputs" in back:
            # A follower of another build sends them back.
            ple = back["per_layer_inputs"]
            if getattr(ple, "ndim", 0) >= 3:
                raise ClusterProtocolError(
                    f"a reply for layers {start}-{end} carries the per-layer inputs of "
                    f"{ple.shape[2]} layers, not 0")
            raise ClusterProtocolError(
                f"a reply for layers {start}-{end} carries per_layer_inputs, "
                "which no segment sends back")
        extra = sorted(set(back) - {"keep_last"})
        if extra:
            raise ClusterProtocolError(
                f"a reply for layers {start}-{end} carries {', '.join(extra)}, "
                "which no segment sends back")
        want_keep = carry.get("keep_last")
        got_keep = back.get("keep_last")
        if want_keep is None:
            if got_keep is not None:
                raise ClusterProtocolError(
                    f"a reply for layers {start}-{end} carries unsolicited keep_last")
        else:
            if got_keep is None:
                if end < len(trunk.layers):
                    raise ClusterProtocolError(
                        f"a reply for layers {start}-{end} dropped keep_last")
            else:
                if int(got_keep[0].item()) != int(want_keep[0].item()):
                    raise ClusterProtocolError(
                        f"a reply for layers {start}-{end} changed keep_last")
        if "per_layer_inputs" not in carry:
            return back
        return {**back, "per_layer_inputs": carry["per_layer_inputs"]}

    def end(self, trunk, h, carry, kw):
        if "keep_last" in carry:
            h = h[:, -int(kw["keep_last"]):, :]
        return trunk.norm(h)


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
    """One mask for every layer, as the trunk builds it from layer 0's
    cache, a plain layer's. A decode batch holds a cache per row on an MSA
    layer (BatchMSAKVCache), whose rows each build their own mask, so a
    segment builds its mask from its first plain layer's cache."""

    def begin(self, trunk, inputs, cache, kw):
        if kw.get("mask") is not None:
            raise ValueError("a split MiniMax-M3 trunk builds its own mask; "
                             "it takes none from the caller")
        return super().begin(trunk, inputs, cache, kw)

    def local_aux(self, trunk, h, cache_seg, start, end, carry):
        caches = segment_caches(cache_seg, start, end)
        plain = [c for i, c in zip(range(start, end), caches)
                 if not getattr(trunk.layers[i].self_attn, "msa", False)]
        mod = trunk_module(trunk, self.trunk_classes)
        return {FULL: mod.create_attention_mask(h, (plain or caches)[0])}

    def layer_cache(self, owner, trunk, i):
        from gmlx.cache.kv_cache import KVCache
        from gmlx.models.minimax_m3 import MSAKVCache

        return MSAKVCache() if getattr(trunk.layers[i].self_attn, "msa", False) else KVCache()


class _Ministral3Loop(TypedMaskLoop):
    """Llama 4 attention scaling: every layer takes a scale built from the
    token positions, so it is an aux value of each segment. Its offset
    comes from a cache of layer 0's kind, the cache the trunk reads."""

    def cut_ok(self, trunk, c):
        # Require at least one layer of layer 0's kind in [c, n) so the tail
        # segment computes the Llama 4 scaling offset from the same cache kind
        # as the whole model.
        want = self.kind(trunk, 0)
        return any(self.kind(trunk, i) == want for i in range(c, len(trunk.layers)))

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

    def check(self, owner):
        super().check(owner)
        if self.trunk_of(owner).args.decision:
            raise ClusterRefusal("a decision model runs its decision forward on one Mac")

    def begin(self, trunk, inputs, cache, kw):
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


class _KimiK3Loop(_HybridLoop):
    """KDA and MLA layers whose residual mixes in a bank of earlier layers'
    inputs: every ``attn_res_block_size``-th layer banks its input, and each
    layer mixes the bank before its attention and its FFN, the end before
    the norm. The bank crosses as carry, stacked; the normed copies the
    scores read are made again from it, as the trunk makes them. A
    segment returns only the entries it banked, and the coordinator adds
    them to the bank it holds. The end's score stays on the coordinator
    with the head."""

    def spec(self, trunk) -> ClusterSpec:
        n = len(trunk.layers)
        cuts = tuple(c for c in range(self.min_head_layers, n) if self.cut_ok(trunk, c))
        return ClusterSpec(n_layers=n, cuts=cuts, min_head_layers=self.min_head_layers,
                           carry_roles=("bank",),
                           head_tensors=(*ClusterSpec.head_tensors, "output_res_score.*"))

    def head_modules(self, owner):
        trunk = self.trunk_of(owner)
        extra = [(trunk, "output_res_score")] if "output_res_score" in trunk else []
        return [*super().head_modules(owner), *extra]

    def settings(self, env=None) -> dict[str, str]:
        # Read once at import, in each process: both ends must mix alike.
        # GMLX_K3_MOE_MIX only picks where the expert sum runs.
        from gmlx.models import kimi_k3

        return {"GMLX_KIMI_ATTNRES": "1" if kimi_k3._ATTNRES else "0"}

    def mask(self, mod, trunk, kind, h, c):
        if kind == FULL:
            return mod.create_attention_mask(h, c, return_array=True)
        return super().mask(mod, trunk, kind, h, c)

    def _mixer(self, trunk, carry, h_shape=None):
        mod = trunk_module(trunk, self.trunk_classes)
        mixer = mod._ResidualMixer(trunk.args.rms_norm_eps,
                                   enabled=trunk.args.attn_res_block_size > 0 and mod._ATTNRES)
        bank = carry.get("bank")
        if bank is not None:
            if (bank.dtype not in (mx.float16, mx.bfloat16, mx.float32)
                    or bank.ndim < 2
                    or (h_shape is not None and tuple(bank.shape[1:]) != tuple(h_shape))):
                raise ClusterProtocolError(
                    f"a Kimi K3 forward carries bank of shape {tuple(bank.shape)} "
                    f"and dtype {bank.dtype}")
            mixer.raw = [bank[i] for i in range(bank.shape[0])]
            mixer.normed = [mixer._rms(r) for r in mixer.raw]
        return mixer

    def layers(self, trunk, h, cache_seg, start, end, aux, carry):
        mixer = self._mixer(trunk, carry, h_shape=h.shape)
        held = len(mixer.raw)
        for i, c in self.pairs(trunk, cache_seg, start, end):
            h = trunk.layers[i](h, mixer, mask=aux[self.kind(trunk, i)], cache=c)
        back = {k: v for k, v in carry.items() if k != "bank"}
        if len(mixer.raw) > held:
            back["bank"] = mx.stack(mixer.raw[held:])
        return h, back

    def merge_carry(self, trunk, carry, back, start, end):
        extra = sorted(set(back) - {"bank"})
        if extra:
            raise ClusterProtocolError(
                f"a reply for layers {start}-{end} carries {', '.join(extra)}, "
                "which no segment sends back")
        made = back.get("bank")
        want = self._banked(trunk, start, end)
        if made is not None:
            if (made.dtype not in (mx.float16, mx.bfloat16, mx.float32)
                    or made.ndim != 4):
                raise ClusterProtocolError(
                    f"a reply for layers {start}-{end} carries bank of shape "
                    f"{tuple(made.shape)} and dtype {made.dtype}")
            got = made.shape[0]
            prior = carry.get("bank")
            if prior is not None and (tuple(made.shape[1:]) != tuple(prior.shape[1:])
                                      or made.dtype != prior.dtype):
                raise ClusterProtocolError(
                    f"a reply for layers {start}-{end} carries bank shape "
                    f"{tuple(made.shape)} incompatible with {tuple(prior.shape)}")
        else:
            got = 0
        if got != want:
            # A follower of another build sends back the whole bank.
            raise ClusterProtocolError(f"a reply for layers {start}-{end} carries {got} "
                                       f"bank entries, not {want}")
        banks = [b for b in (carry.get("bank"), made) if b is not None]
        if not banks:
            return back
        return {**back, "bank": banks[0] if len(banks) == 1 else mx.concatenate(banks)}

    def carry_wire(self, trunk, wire, value_bytes):
        # A hop is sent the entries banked before it, a hidden state each,
        # and sends back the ones it banks.
        bank = tuple(wire.each * self._banked(trunk, i, i + 1) for i in range(len(trunk.layers)))
        return replace(wire, out_before=bank, back_layer=bank)

    def _banked(self, trunk, start, end) -> int:
        """How many bank entries layers ``[start, end)`` make, as each
        layer's ``banked`` and the mixer's switch say."""
        size = trunk.args.attn_res_block_size
        if size <= 0 or not trunk_module(trunk, self.trunk_classes)._ATTNRES:
            return 0
        return sum(1 for i in range(start, end) if i % size == 0)

    def end(self, trunk, h, carry, kw):
        score = getattr(trunk, "output_res_score", None)
        if score is not None:
            h = self._mixer(trunk, carry).mix(h, score)
        return trunk.norm(h)


def _kimi_cache(owner, trunk, kind):
    from gmlx.cache.kv_cache import ArraysCache, KVCache

    # Model.make_cache: the KDA layers hold conv and recurrent state.
    return ArraysCache(size=4) if kind == SSM else KVCache()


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
        "kimi_k3": _KimiK3Loop("kimi_k3.KimiK3Model", embeddings=False, kinds=_linear_kind,
                               caches=_kimi_cache),
    }


_HC_HEAD = ("output_norm.*", "output.weight", "output_hc_*")
# A token id, a key pick and an n-gram row id as their carry holds them:
# int32 or uint32, uint32, int64; an engram live flag is a bool.
_ID_BYTES = 4
_PICK_BYTES = 4
_ROW_BYTES = 8


def _no_picks(like):
    """A row of no key picks, shaped and typed as ``like``: every entry -1
    in its dtype, which no key index reaches."""
    return mx.full(like.shape, -1, mx.int32).astype(like.dtype)


def _picks_wire(picks):
    """A decode batch's key picks by row, a list as the Hy4 trunk returns
    them for a cache per row, as one carry tensor: the rows in order, a row
    with no picks (its keys within ``index_topk``) as :func:`_no_picks`.
    None when no row has picks; picks already one tensor pass as they are."""
    if not isinstance(picks, (list, tuple)):
        return picks
    have = [p for p in picks if p is not None]
    if not have:
        return None
    none = _no_picks(have[0])
    return mx.concatenate([none if p is None else p for p in picks], axis=0)


def _picks_by_row(picks, n: int):
    """:func:`_picks_wire`'s tensor as the list by row the trunk reads, or
    None when no row has picks."""
    if picks is None:
        return None
    if picks.ndim < 2 or picks.shape[0] != n:
        raise ClusterProtocolError(
            f"key picks of shape {tuple(picks.shape)} for a batch of {n}")
    empty = mx.all((picks == _no_picks(picks[:1])).reshape(n, -1), axis=1).tolist()
    return [None if e else picks[i:i + 1] for i, e in enumerate(empty)]


def _plus(a, b) -> tuple[int, ...]:
    """Two HopWire tuples added by layer; a short one counts 0 past its end."""
    n = max(len(a), len(b))
    return tuple((a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n))


def _ids_range(trunk, rows: int, cols: int):
    """Token ids, which index the vocabulary's tables."""
    from .hop import CarryRange

    return CarryRange(0, int(trunk.args.vocab_size), ((rows, cols),))


def _engram_bytes(trunk) -> int:
    """A token's n-gram row ids, ``[modules, cols]`` as the hash's offsets
    are shaped, or 0 without engram layers."""
    hashed = getattr(trunk, "engram_hash", None)
    return 0 if hashed is None else math.prod(hashed._offsets.shape) * _ROW_BYTES


class _WideLoop(LayerLoop):
    """A residual of ``hc_mult`` streams, [B, L, hc, D], from the embedding
    to the end: ``begin`` widens the embedding, ``end`` collapses the
    streams. A layer may hand its last expand to the next layer, which folds
    it into its first collapse; a segment applies it before the cut, which
    the trunk's kernels give the same bits as folding it."""

    def __init__(self, *trunk_classes, carry=(), head_tensors=ClusterSpec.head_tensors, **kw):
        super().__init__(*trunk_classes, **kw)
        self.carry_roles = tuple(carry)
        self.head_tensors = tuple(head_tensors)

    def spec(self, trunk) -> ClusterSpec:
        n = len(trunk.layers)
        cuts = tuple(c for c in range(self.min_head_layers, n) if self.cut_ok(trunk, c))
        return ClusterSpec(n_layers=n, cuts=cuts, min_head_layers=self.min_head_layers,
                           hidden_rank=4, carry_roles=self.carry_roles,
                           head_tensors=self.head_tensors)

    def widen(self, trunk, kw, inputs):
        emb = kw.get("input_embeddings")
        h = trunk.embed_tokens(inputs) if emb is None else emb
        B, L, D = h.shape
        return mx.contiguous(mx.broadcast_to(h[:, :, None, :], (B, L, trunk.args.hc_mult, D)))

    def head_modules(self, owner):
        trunk = self.trunk_of(owner)
        extra = [(trunk, "hc_head")] if "hc_head" in trunk else []
        return [(trunk, "embed_tokens"), (trunk, "norm"), *extra, (owner, "lm_head")]

    # The carry roles a segment makes and sends back; the rest the
    # coordinator holds.
    made: tuple[str, ...] = ()

    def merge_carry(self, trunk, carry, back, start, end):
        extra = sorted(set(back) - set(self.made))
        if extra:
            raise ClusterProtocolError(f"a reply for layers {start}-{end} carries "
                                       f"{', '.join(extra)}, which no segment sends back")
        return {**carry, **back}


def _pool(ratio, lookback=True, quantizable=True):
    from gmlx.models.deepseek_v4.cache import DS4PoolingCache

    pool = DS4PoolingCache(ratio, lookback=lookback)
    if not quantizable:
        pool.quantizable = False
    return pool


class _DeepseekV4Loop(_WideLoop):
    """Every layer routes by token id (hash routing), so the ids ride as
    carry. One sliding-window mask from the segment's first window cache:
    every layer holds one, all at the same offset."""

    def begin(self, trunk, inputs, cache, kw):
        if kw.get("image_spans"):
            raise ValueError("a split DeepSeek-V4 trunk runs text only")
        if kw.get("capture_layers") is not None:
            raise ValueError("a split DeepSeek-V4 trunk captures no layer outputs")
        return self.widen(trunk, kw, inputs), {"input_ids": inputs}

    def carry_ranges(self, trunk, *, rows, cols, keys, batch):
        return {"input_ids": _ids_range(trunk, rows, cols)}

    def carry_wire(self, trunk, wire, value_bytes):
        # The token ids, out only.
        return replace(wire, out_each=wire.out_each + _ID_BYTES)

    def local_aux(self, trunk, h, cache_seg, start, end, carry):
        from gmlx.cache.kv_cache import CacheList

        c = segment_caches(cache_seg, start, end)[0]
        c = c[0] if isinstance(c, CacheList) else c
        mod = trunk_module(trunk, self.trunk_classes)
        return mod.create_attention_mask(h[:, :, 0, :], c, window_size=trunk.args.sliding_window,
                                         return_array=h.shape[1] > 1)

    def layers(self, trunk, h, cache_seg, start, end, aux, carry):
        mod = trunk_module(trunk, self.trunk_classes)
        caches = segment_caches(cache_seg, start, end)
        ids = carry.get("input_ids")
        if ids is None:
            raise ClusterProtocolError(
                f"a DeepSeek-V4 forward for layers {start}-{end} requires input_ids")
        pending = None
        for i, c in zip(range(start, end), caches):
            h, pending = trunk.layers[i](h, aux, c, ids, carry=pending,
                                         carry_mode=True)
        if pending is not None:
            h = mod.hc_expand_m1(*pending)
        mod._materialize_cache_arrays(caches)
        return h, {}

    def end(self, trunk, h, carry, kw):
        out = trunk.norm(trunk.hc_head(h))
        return (out, h) if kw.get("return_raw_hidden") else out

    def layer_cache(self, owner, trunk, i):
        from gmlx.cache.kv_cache import CacheList, RotatingKVCache

        # Model.make_cache, from the args: a pruned layer has no attention.
        window = RotatingKVCache(max_size=trunk.args.sliding_window)
        ratio = trunk.args.compress_ratios[i]
        if ratio == 0:
            return window
        if ratio == 128:
            return CacheList(window, _pool(ratio))
        return CacheList(window, _pool(ratio), _pool(ratio, quantizable=False))


class _HyV4Loop(_WideLoop):
    """A layer without an indexer reuses the key picks of the indexer
    layer before it, so the picks ride as carry. One mask from the
    segment's first latent cache. A decode batch holds an entry per row
    (BatchHyV4KVCache), where the trunk plans a mask per row and picks
    keys per row (HyV4Model.row_plans); a segment does the same, and the
    picks cross a cut as one tensor (``_picks_wire``). A segment that
    opens on an indexer layer picks its own, so it is sent none, and the
    last segment sends none back."""

    made = ("top_k",)

    def _indexed(self, trunk, i) -> bool:
        a = trunk.args
        return bool(a.index_topk and (not a.index_is_full or a.index_is_full[i]))

    def begin(self, trunk, inputs, cache, kw):
        mod = trunk_module(trunk, self.trunk_classes)
        if kw.get("slot_kinds") is not None or mod.rope_positions.active(
                mod.positions_slot(cache)):
            raise ValueError("a split HY4 trunk runs text only: image positions do not "
                             "cross a cut")
        return self.widen(trunk, kw, inputs), {}

    def carry_ranges(self, trunk, *, rows, cols, keys, batch, row_keys=None):
        from .hop import CarryRange

        # Key indices have shape [rows, 1, cols, index_topk]; a decode batch
        # sends a row of no picks as all -1 and bounds each row by its own length.
        topk = int(getattr(trunk.args, "index_topk", 0) or 0)
        shapes = ((rows, 1, cols, topk),) if topk > 0 else ()
        row_hi = (tuple(row_keys)
                  if row_keys is not None and len(row_keys) == rows else None)
        return {"top_k": CarryRange(0, keys, shapes, -1 if batch else None, row_hi)}

    def carry_wire(self, trunk, wire, value_bytes):
        # Once the keys pass index_topk the picks go out to a hop that
        # opens on a layer with no indexer, and come back from every hop
        # but the last. Both by the prefix sums HopWire takes: out_before
        # steps by the out picks of the next start layer (layer 0 owns an
        # indexer, which the config requires), and the picks counted back
        # by each are taken off again past the last layer.
        picks = trunk.args.index_topk * _PICK_BYTES
        if not picks:
            return wire
        n = len(trunk.layers)
        out = [0 if self._indexed(trunk, i) else picks for i in range(n)]
        steps = [out[i + 1] - out[i] for i in range(n - 1)] + [0]
        last = [0] * (n - 1) + [-picks]
        return replace(wire, each=wire.each + picks, out_each=wire.out_each - picks,
                       out_before=_plus(wire.out_before, steps),
                       back_layer=_plus(wire.back_layer, last))

    def carry_for(self, trunk, carry, start, end):
        if "top_k" in carry and self._indexed(trunk, start):
            return {k: v for k, v in carry.items() if k != "top_k"}
        return carry

    def merge_carry(self, trunk, carry, back, start, end):
        # The picks after the segment are its own, or none.
        super().merge_carry(trunk, carry, back, start, end)
        return back

    def local_aux(self, trunk, h, cache_seg, start, end, carry):
        mod = trunk_module(trunk, self.trunk_classes)
        first = segment_caches(cache_seg, start, end)[0]
        if isinstance(first, mod.BatchHyV4KVCache):
            return trunk.row_plans(h[:, :, 0, :], first.rows)[0]
        latent, _ = mod.split_cache(first)
        return mod.create_attention_mask(h[:, :, 0, :], latent, return_array=True)

    def layers(self, trunk, h, cache_seg, start, end, aux, carry):
        mod = trunk_module(trunk, self.trunk_classes)
        caches = segment_caches(cache_seg, start, end)
        rows = isinstance(caches[0], mod.BatchHyV4KVCache)
        top_k = carry.get("top_k")
        if rows:
            top_k = _picks_by_row(top_k, len(caches[0].rows))
        pending = prev = None
        for i, c in zip(range(start, end), caches):
            prev = trunk.layers[i]
            pending, top_k = prev.body(h, pending, aux, c, top_k=top_k)
        if pending is not None:
            h = prev.close(pending)
        if rows:
            top_k = _picks_wire(top_k)
        if top_k is None or end == len(trunk.layers):
            return h, {}
        return h, {"top_k": top_k}

    def end(self, trunk, h, carry, kw):
        return trunk.norm(trunk.hc_head(h))

    def layer_cache(self, owner, trunk, i):
        from gmlx.cache.kv_cache import CacheList, KVCache
        from gmlx.models.hy_v4.model import HyV4KVCache

        a = trunk.args
        if a.index_topk and (not a.index_is_full or a.index_is_full[i]):
            return CacheList(HyV4KVCache(), KVCache())
        return HyV4KVCache()


class _HyV4FlashLoop(_WideLoop):
    """Engram layers read n-gram table rows hashed from the token ids and
    a token history held on the first engram layer's cache (or on the
    coordinator via ``extra_caches`` when that layer runs on a peer).
    The row ids, the live mask and a prefill chunk's ids of the next chunk
    ride as carry. Each segment reads its own engram layers' rows from the
    table, which every segment holds, then holds the next chunk's, in the
    whole model's order.

    A decode batch's sliding layers take the rows' positions from a full
    layer's host counters, as the whole model stamps them (``stamp_rows``).
    The coordinator stamps them from its own layers, so a cut lands after a
    full layer, and a segment with no full layer is sent the coordinator's
    (``rows_at``). The last segment sends back ``head_ops`` alone, and
    only where its last FFN's output is not the stream type, so the head
    takes the ops as ``expand_head`` does there."""

    made = ("head_ops",)

    def spec(self, trunk) -> ClusterSpec:
        base = super().spec(trunk)
        full = tuple(i for i in range(base.n_layers) if not trunk.args.is_swa(i))
        if not full:
            return base
        return replace(
            base,
            coordinator_needs_any=full,
            coordinator_reason=(
                "this model needs at least one full-attention layer on the coordinator"
            ),
        )

    def extra_caches(self, owner, start: int, end: int) -> list:
        trunk = self.trunk_of(owner)
        ids = trunk.args.engram_layer_ids
        if ids and getattr(trunk, "engram_hash", None) is not None and not (
                start <= ids[0] < end):
            from gmlx.cache.kv_cache import ArraysCache

            slot = ArraysCache(1)
            slot.kv_policy_exempt = True
            return [slot]
        return []

    def cut_ok(self, trunk, c):
        a = trunk.args
        ids = a.engram_layer_ids
        return (not ids or c > ids[0]) and not all(a.is_swa(i) for i in range(c))

    def carry_ranges(self, trunk, *, rows, cols, keys, batch):
        from .hop import CarryRange

        # head_ops is a flag: the last segment sends 1 or nothing.
        out = {"rows_at": CarryRange(0, 1 << 31, ((rows,),)), "head_ops": CarryRange(1, 2, ((),))}
        slots = len(trunk.args.engram_layer_ids or ())
        if slots:
            table = (int(trunk.args.engram_table_rows),) * slots
            out["engram_ids"] = CarryRange(0, table, ((rows, cols, slots, None),))
            out["engram_ahead"] = CarryRange(0, table, ((rows, None, slots, None),))
        return out

    def carry_wire(self, trunk, wire, value_bytes):
        # The row ids and the live flag, out only. A prefill chunk under a
        # plan sends the next chunk's row ids too, one token's for each
        # planned token, up to a prefill step's even when this chunk is
        # shorter (HopWire.sent_planned). A decode batch also sends the
        # rows' positions to a segment of sliding layers alone, a few ids
        # a step, which this leaves out, as it leaves out the one int back
        # where the last FFN's output is not the stream type (head_ops).
        rows = _engram_bytes(trunk)
        return replace(wire, out_each=wire.out_each + (rows + 1 if rows else 0),
                       out_planned=wire.out_planned + rows)

    def begin(self, trunk, inputs, cache, kw):
        mod = trunk_module(trunk, self.trunk_classes)
        kw = dict(kw)
        extra_slot = kw.pop("_gmlx_history_slot", None)
        slot = extra_slot if extra_slot is not None else trunk._history_slot(cache)
        if kw.get("slot_kinds") is not None or mod.rope_positions.active(slot):
            raise ValueError("a split HY4-Flash trunk runs text only: image positions do not "
                             "cross a cut")
        at = mod.stamp_rows(cache) if cache is not None else None
        if at is not None and inputs.shape[1] != 1:
            # As the trunk: before the engram history moves.
            raise mod.BatchWidthError(f"hy_v4_flash: a batch of {inputs.shape[0]} rows takes "
                                      f"one token a row, not {inputs.shape[1]}")
        carry = {}
        if trunk.engram_hash is not None:
            row_ids, live, history = trunk.engram_hash(inputs, None if slot is None else slot[0])
            if slot is not None:
                slot[0] = history
            carry = {"engram_ids": row_ids, "engram_live": live}
            # Each Mac's load holds its table or reads it from the file by
            # its own memory, so a follower's table may hold rows ahead
            # where this one does not.
            ahead = trunk.rows_ahead(inputs, history)
            if ahead is not None:
                carry["engram_ahead"] = ahead
        if at is not None:
            carry["rows_at"] = mx.array(at, dtype=mx.int32)
        return self.widen(trunk, kw, inputs), carry

    def carry_for(self, trunk, carry, start, end):
        if "rows_at" in carry and not all(trunk.args.is_swa(i) for i in range(start, end)):
            return {k: v for k, v in carry.items() if k != "rows_at"}
        return carry

    def merge_carry(self, trunk, carry, back, start, end):
        if "head_ops" in back and end < len(trunk.layers):
            raise ClusterProtocolError(
                f"a reply for non-last layers {start}-{end} carries head_ops")
        return super().merge_carry(trunk, carry, back, start, end)

    def local_aux(self, trunk, h, cache_seg, start, end, carry):
        """This segment's engram rows by slot, read as the whole model
        reads them: started, then the next chunk's held behind them."""
        ids = carry.get("engram_ids")
        live = carry.get("engram_live")
        if live is not None:
            if live.dtype != mx.bool_ or tuple(live.shape) != (h.shape[0], h.shape[1]):
                raise ClusterProtocolError(
                    f"a HY4-Flash forward carries engram_live of shape "
                    f"{tuple(live.shape)} and dtype {live.dtype}, expected "
                    f"({h.shape[0]}, {h.shape[1]}) bool")
        slots = [trunk.layers[i].engram_slot for i in range(start, end)
                 if trunk.layers[i].engram is not None]
        if slots and getattr(trunk, "engram_embed", None) is not None and h.shape[1] > 0:
            if ids is None or live is None:
                raise ClusterProtocolError(
                    f"a HY4-Flash forward for layers {start}-{end} requires "
                    "engram_ids and engram_live")
        if live is not None and slots and ids is None:
            raise ClusterProtocolError(
                f"a HY4-Flash forward for layers {start}-{end} carries engram_live "
                "without engram_ids")
        if ids is None or not slots:
            return None
        pick = mx.array(slots)
        mine = mx.take(ids, pick, axis=2)
        table = trunk.engram_embed
        pf = getattr(table, "prefetch", None)
        if pf is not None:
            pf(mine)
        rows = None
        if live is not None:
            mod = trunk_module(trunk, self.trunk_classes)
            rows = dict(zip(slots, mod._slot_rows(table, mine)))
        hold, ahead = getattr(table, "hold_ahead", None), carry.get("engram_ahead")
        if hold is not None and ahead is not None:
            hold(mx.take(ahead, pick, axis=2))
        return rows

    def layers(self, trunk, h, cache_seg, start, end, aux, carry):
        mod = trunk_module(trunk, self.trunk_classes)
        caches = segment_caches(cache_seg, start, end)
        if mod.stamp_rows(caches) is None:
            if "rows_at" in carry:
                at = tuple(carry["rows_at"].tolist())
                for c in caches:
                    latent, _ = mod.split_cache(c)
                    if isinstance(latent, mod.BatchRotatingKVCache):
                        latent.__dict__["_hy4_at"] = at
            elif any(isinstance(mod.split_cache(c)[0], mod.BatchRotatingKVCache)
                     for c in caches):
                raise ClusterProtocolError(
                    f"a HY4-Flash batch forward for sliding layers {start}-{end} "
                    "requires rows_at")
        live = carry.get("engram_live")
        pending = prev = None
        for i, c in zip(range(start, end), caches):
            layer = trunk.layers[i]
            if layer.engram is not None and live is not None:
                if pending is not None:
                    h, pending = prev.close(pending), None
                h = layer.engram(h, aux[layer.engram_slot], live)
            pending, prev = layer.body(h, pending, c, None), layer
        back = {}
        if pending is not None:
            if end == len(trunk.layers) and pending[0].dtype != pending[1].dtype:
                # expand_head takes the ops here, where the head's kernel
                # reads nothing of y's type: the coordinator must too.
                back = {"head_ops": mx.array(1, dtype=mx.int32)}
            h = prev.close(pending)
        return h, back

    def end(self, trunk, h, carry, kw):
        if "head_ops" in carry:
            return trunk.norm(trunk.hc_head(h))
        return _flash_head(trunk, h)

    def make_cache(self, owner, start, end):
        # Model.make_cache reads the args alone, so a pruned model makes
        # the whole list; the split's model class makes its own.
        mod = trunk_module(self.trunk_of(owner), self.trunk_classes)
        return mod.Model.make_cache(owner)[start:end]


def _flash_head(trunk, h):
    """The head's mix and the final norm of the streams ``h``, as the
    Hy4-Flash trunk runs them after its last expand (``expand_head``):
    where its kernels apply, the head's collapse kernel with the norm in
    its rounding, which gives the bits of the trunk's one dispatch on the
    streams the last segment's expand kernel made."""
    import os

    from gmlx.envflags import env_bool
    from gmlx.models.hy_v4 import ihc_kernels
    from gmlx.models.hy_v4.model import _head_mix

    head, norm = trunk.hc_head, trunk.norm
    w = norm.weight
    if (not trunk.training and not head.training
            and h.dtype == w.dtype
            and head.hc_mult == trunk.args.hc_mult
            and head.norm_eps == norm.eps
            and env_bool("GMLX_HY4_HEAD_KERNEL", True)
            and os.environ.get("GMLX_HY4_IHC_FUSE", "1") != "0"
            and ihc_kernels.eligible(h, head.hc_mult, (head.fn,))):
        fn_t, scale, base = _head_mix(head)
        return ihc_kernels.front_collapse(h, fn_t, scale, base, w, head.hc_eps,
                                          head.norm_eps, 1.0)[0]
    return norm(head(h))


class _Glm5NextLoop(_WideLoop):
    """Gated delta layers beside MLA layers on a wide residual: an SSM mask
    from the segment's first recurrent cache, an attention mask from its
    first MLA layer's KV cache, as the trunk builds them from the first of
    the stack. The final collapse is the streams' mean."""

    def kind(self, trunk, i):
        return SSM if trunk.args.layer_types[i] == "linear_attention" else FULL

    def begin(self, trunk, inputs, cache, kw):
        if kw.get("gdn_sink") is not None:
            raise ValueError("a split GLM-5 Next trunk keeps no delta states for a rollback")
        return self.widen(trunk, kw, inputs), {}

    def local_aux(self, trunk, h, cache_seg, start, end, carry):
        mod = trunk_module(trunk, self.trunk_classes)
        first: dict = {}
        for i, c in zip(range(start, end), segment_caches(cache_seg, start, end)):
            first.setdefault(self.kind(trunk, i), c)
        h0 = h[:, :, 0, :]
        aux = {}
        if SSM in first:
            aux[SSM] = mod.create_ssm_mask(h0, first[SSM])
        if FULL in first:
            c = first[FULL]
            aux[FULL] = mod.create_attention_mask(h0, None if c is None else c[0],
                                                  return_array=True)
        return aux

    def layers(self, trunk, h, cache_seg, start, end, aux, carry):
        mod = trunk_module(trunk, self.trunk_classes)
        pending = None
        for i, c in zip(range(start, end), segment_caches(cache_seg, start, end)):
            h, pending = trunk.layers[i](h, aux[self.kind(trunk, i)], c, carry=pending,
                                         carry_mode=True)
        if pending is not None:
            h = mod.hc_expand_m1(*pending)
        return h, carry

    def end(self, trunk, h, carry, kw):
        collapsed = h.astype(mx.float32).mean(axis=2).astype(h.dtype)
        out = trunk.norm(collapsed)
        return (out, collapsed) if kw.get("return_raw_hidden") else out

    def layer_cache(self, owner, trunk, i):
        from gmlx.cache.kv_cache import ArraysCache, CacheList, KVCache

        if self.kind(trunk, i) == SSM:
            return ArraysCache(size=4)
        return CacheList(KVCache(), _pool(trunk.args.index_kpool, lookback=False,
                                          quantizable=False))


class _DeepseekV41Loop(_WideLoop):
    """Source layers publish compressed-KV, index-key, top-k and candidate
    streams that later layers read within one forward. A cut lands where
    every stream a later layer reads is published again at or after the
    cut, so each segment starts fresh streams; and after the first engram
    layer, whose token history stays on the coordinator (via
    ``extra_caches`` when that layer runs on a peer). The collapse weights of the last
    sublayer (``pre_mix``), the token ids and the engram row ids ride as
    carry; a segment sends back ``pre_mix`` alone. A segment reads the
    rows of its own engram layers from a shared table. A split runs every
    prompt row in every layer: the prompt-tail plan, which runs fewer rows
    in the layers after the last source, is disarmed."""

    made = ("pre_mix",)

    def _streams(self, trunk, i):
        """``(writes, reads)`` of layer ``i``: the stream fields it publishes
        and the ones a compressed layer may read."""
        a = trunk.args
        writes = set()
        if i in a.kv_source_layers:
            writes |= {"pooled", "index"}
            # Only from its own indexer's keys, as the model publishes them.
            if i in a.index_source_layers and i in a.index_key_layers:
                writes.add("index_k")
        if i in a.index_source_layers:
            writes.add("topk")
        if i == a.candidate_source_layer:
            writes.add("candidates")
        reads = {"pooled", "index", "index_k", "topk", "candidates"} if a.compress_ratios[i] \
            else set()
        return writes, reads

    def cut_ok(self, trunk, c):
        ids = trunk.args.engram_layer_ids
        if ids and c <= ids[0]:
            return False
        n = len(trunk.layers)
        before = set().union(*(self._streams(trunk, i)[0] for i in range(c)))
        fresh: set = set()
        for i in range(c, n):
            writes, reads = self._streams(trunk, i)
            fresh |= writes
            if (reads & before) - fresh:
                return False
        return True

    def extra_caches(self, owner, start: int, end: int) -> list:
        trunk = self.trunk_of(owner)
        ids = trunk.args.engram_layer_ids
        if ids and getattr(trunk, "engram_hash", None) is not None and not (
                start <= ids[0] < end):
            from gmlx.cache.kv_cache import ArraysCache

            slot = ArraysCache(1)
            slot.kv_policy_exempt = True
            return [slot]
        return []

    def carry_ranges(self, trunk, *, rows, cols, keys, batch):
        from .hop import CarryRange

        a = trunk.args
        out = {"input_ids": _ids_range(trunk, rows, cols)}
        slots = len(a.engram_layer_ids or ())
        if slots:
            # A shared table holds every slot's rows; else each its own.
            table = tuple(int(r) for r in (
                [a.engram_table_rows[0]] * slots if a.engram_shared_table
                else a.engram_table_rows))
            out["engram_ids"] = CarryRange(0, table, ((rows, cols, slots, None),))
        return out

    def carry_wire(self, trunk, wire, value_bytes):
        # pre_mix (float32 per stream) out and back; the token ids and the
        # row ids out only.
        return replace(wire, each=wire.each + 4 * trunk.args.hc_mult,
                       out_each=wire.out_each + _ID_BYTES + _engram_bytes(trunk))

    def begin(self, trunk, inputs, cache, kw):
        from gmlx.cache.kv_cache import CacheList

        kw = dict(kw)
        extra_slot = kw.pop("_gmlx_history_slot", None)
        if kw.get("image_mask") is not None:
            raise ValueError("a split DeepSeek-V4.1 trunk runs text only")
        if kw.get("capture_layers") is not None:
            raise ValueError("a split DeepSeek-V4.1 trunk captures no layer outputs")
        if cache is not None and cache[0] is not None:
            # Clears an armed prompt end as the trunk does; the split runs
            # every row.
            window, _, _ = trunk._split_cache(0, cache[0], CacheList)
            offset = window.offset if window is not None else 0
            trunk._tail_plan(cache[0], offset, inputs.shape[1], inputs.shape[0], False)
        carry = {"input_ids": inputs}
        if trunk.engram_hash is not None:
            slot = (extra_slot if extra_slot is not None
                    else trunk._history_slot(cache, CacheList))
            history = None if slot is None else slot[0]
            left_pad_mask = None
            valid_lengths = None
            engram_mask = None
            if slot is not None and not slot.mask_excludes_nothing(inputs.shape[1]):
                slot_mask = slot.make_mask(inputs.shape[1])
                if slot_mask is not None:
                    if slot.left_padding is not None:
                        left_pad_mask = ~slot_mask
                    elif slot.lengths is not None:
                        valid_lengths = slot.lengths
                    engram_mask = slot_mask
            row_ids, history = trunk.engram_hash(
                inputs,
                history,
                None,
                left_pad_mask=left_pad_mask,
                valid_lengths=valid_lengths,
            )
            if slot is not None:
                slot[0] = history
                if slot._left_padding is not None or slot._lengths is not None:
                    slot.advance(inputs.shape[1])
            carry["engram_ids"] = row_ids
            if engram_mask is not None:
                carry["engram_mask"] = engram_mask
        h = self.widen(trunk, kw, inputs)
        pre_mix = mx.zeros(h.shape[:3], dtype=mx.float32)
        pre_mix[:, :, 0] = 1.0
        carry["pre_mix"] = pre_mix
        return h, carry

    def local_aux(self, trunk, h, cache_seg, start, end, carry):
        from gmlx.cache.kv_cache import CacheList

        mod = trunk_module(trunk, self.trunk_classes)
        first = segment_caches(cache_seg, start, end)[0]
        window, _, _ = trunk._split_cache(start, first, CacheList)
        mask = mod.create_attention_mask(h[:, :, 0, :], window,
                                         window_size=trunk.args.sliding_window,
                                         return_array=True)
        row_ids = carry.get("engram_ids")
        engrams = [trunk.layers[i] for i in range(start, end) if trunk.layers[i].engram is not None]
        if row_ids is not None and engrams:
            # A file-backed table reads its rows off-thread from here on.
            pf = getattr(trunk.engram_embed, "prefetch", None)
            if pf is not None:
                pf(_own_slots(row_ids, engrams)[0])
            for layer in engrams:
                pf = getattr(getattr(layer.engram, "embed", None), "prefetch", None)
                if pf is not None:
                    pf(row_ids[:, :, layer.engram_slot, :])
        offset = window.offset if window is not None else 0
        # A batch cache moves its offset array in place as the first layer
        # writes; the segment reads where the step starts.
        if isinstance(offset, mx.array):
            offset = mx.array(offset)
        return {"mask": mask, "offset": offset}

    def merge_carry(self, trunk, carry, back, start, end):
        out = super().merge_carry(trunk, carry, back, start, end)
        got = back.get("pre_mix")
        want = carry.get("pre_mix")
        if got is None:
            raise ClusterProtocolError(
                f"a reply for layers {start}-{end} omitted pre_mix")
        if (got.dtype not in (mx.float16, mx.bfloat16, mx.float32)
                or (want is not None and tuple(got.shape) != tuple(want.shape))):
            raise ClusterProtocolError(
                f"a reply for layers {start}-{end} carries pre_mix of shape "
                f"{tuple(got.shape)} and dtype {got.dtype}")
        return out

    def layers(self, trunk, h, cache_seg, start, end, aux, carry):
        from gmlx.cache.kv_cache import CacheList

        mod = trunk_module(trunk, self.trunk_classes)
        caches = segment_caches(cache_seg, start, end)
        ids = carry.get("input_ids")
        pre_mix = carry.get("pre_mix")
        if ids is None or pre_mix is None:
            raise ClusterProtocolError(
                f"a DeepSeek-V4.1 forward for layers {start}-{end} requires "
                "input_ids and pre_mix")
        if (pre_mix.dtype not in (mx.float16, mx.bfloat16, mx.float32)
                or tuple(pre_mix.shape) != tuple(h.shape[:3])):
            raise ClusterProtocolError(
                f"a DeepSeek-V4.1 forward carries pre_mix of shape "
                f"{tuple(pre_mix.shape)} and dtype {pre_mix.dtype}, expected "
                f"{tuple(h.shape[:3])} float")
        row_ids = carry.get("engram_ids")
        engram_mask = carry.get("engram_mask")
        if engram_mask is not None:
            if (engram_mask.dtype != mx.bool_
                    or tuple(engram_mask.shape) != (h.shape[0], h.shape[1])):
                raise ClusterProtocolError(
                    f"a DeepSeek-V4.1 forward carries engram_mask of shape "
                    f"{tuple(engram_mask.shape)} and dtype {engram_mask.dtype}, "
                    f"expected ({h.shape[0]}, {h.shape[1]}) bool")
        engrams = [trunk.layers[i] for i in range(start, end)
                   if getattr(trunk.layers[i], "engram", None) is not None]
        if engrams and h.shape[1] > 0 and row_ids is None:
            has_hash = getattr(trunk, "engram_hash", None) is not None
            has_table = (
                getattr(trunk, "engram_embed", None) is not None
                or any(getattr(layer.engram, "embed", None) is not None for layer in engrams)
            )
            if has_hash and has_table:
                raise ClusterProtocolError(
                    f"a DeepSeek-V4.1 forward for layers {start}-{end} requires engram_ids"
                )
        streams = mod.SharedStreams()
        fused = (mod._hc_fused_route() and h.dtype in (mx.float16, mx.bfloat16)
                 and trunk.layers[start].attn_hc.m1_fused_ok(h))
        wide_fused = (
            not fused
            and mod._hc_fused_route()
            and h.dtype in (mx.float16, mx.bfloat16)
            and trunk.layers[start].attn_hc.wide_fused_ok(h)
        )
        pending = shared_rows = None
        mask, offset = aux["mask"], aux["offset"]
        for i, c in zip(range(start, end), caches):
            layer = trunk.layers[i]
            if layer.engram is not None and row_ids is not None and h.shape[1]:
                if pending is not None:
                    h, pending = mod.hc_expand_m1(*pending), None
                rows = None
                if trunk.engram_embed is not None:
                    if shared_rows is None:
                        engrams = [trunk.layers[j] for j in range(start, end)
                                   if trunk.layers[j].engram is not None]
                        mine, at = _own_slots(row_ids, engrams)
                        shared_rows = trunk.engram_embed(mine)
                    rows = shared_rows[:, :, at[layer.engram_slot]]
                h = layer.engram(h, row_ids[:, :, layer.engram_slot, :],
                                 engram_mask, rows=rows)
            parts = trunk._split_cache(i, c, CacheList)
            if fused:
                h, pre_mix, pending = layer.fused_step(h, pre_mix, pending, mask, parts, offset,
                                                       streams, ids, None)
            elif wide_fused:
                carry_box = [pending]
                h, pre_mix = layer._wide_step(h, pre_mix, mask, parts, offset,
                                              streams, ids, None, carry=carry_box)
                pending = carry_box[0]
            else:
                h, pre_mix = layer(h, pre_mix, mask, parts, offset, streams, ids, None)
        if pending is not None:
            h = mod.hc_expand_m1(*pending)
        mod._v4._materialize_cache_arrays(caches)
        return h, {"pre_mix": pre_mix}

    def end(self, trunk, h, carry, kw):
        mod = trunk_module(trunk, self.trunk_classes)
        return trunk.norm(mod._hc_collapse(h, carry["pre_mix"]))

    def make_cache(self, owner, start, end):
        # Model.make_cache reads the args alone.
        mod = trunk_module(self.trunk_of(owner), self.trunk_classes)
        return mod.Model.make_cache(owner)[start:end]


_NEMOCHONK_HEAD = ("output_norm.*", "output.weight", "hc_head_read.weight")
_NEMOCHONK_DTYPES = (mx.float32, mx.float16, mx.bfloat16)
_NEMOCHONK_DTYPE_CODE = {dt: i for i, dt in enumerate(_NEMOCHONK_DTYPES)}


class _NemochonkLoop(_WideLoop):
    """3-stream fp32 wide residual over Gated DeltaProduct recurrent layers
    and NoPE Sparse MQA layers. No state crosses between layers outside the
    residual streams, so every cut is legal and the coordinator may hold any
    contiguous segment. Segments infer ``act_dtype`` from their live layers
    (including the ``_act_dtype`` tag set by ``cast_fp32_norm_outputs`` under
    ``GMLX_NORM_DTYPE=fp32``); only when the embedding disagrees does
    ``act_dtype`` travel as a scalar int32 carry."""

    def kind(self, trunk, i):
        return SSM if trunk.args.is_recurrent(i) else FULL

    def hidden_dims(self, owner) -> tuple[int, int | None]:
        from .contract import _config_value

        trunk = self.trunk_of(owner)
        width = _config_value(trunk, owner, "hidden_size")
        streams = _config_value(trunk, owner, "hyper_connection_count")
        if not isinstance(width, int) or not isinstance(streams, int):
            raise ClusterRefusal(
                f"the config of {type(owner).__name__} gives no hidden "
                "width and stream count"
            )
        return width, streams

    def hop_wire(self, owner, value_bytes: int):
        from .contract import HopWire

        width, streams = self.hidden_dims(owner)
        # NemoChonk carries its 3-stream residual in float32 across cuts.
        wire = HopWire(each=width * (streams or 1) * 4)
        return self.carry_wire(self.trunk_of(owner), wire, 4)

    def head_modules(self, owner):
        trunk = self.trunk_of(owner)
        extra = [(trunk, "hc_head_read")] if "hc_head_read" in trunk else []
        return [(trunk, "embed_tokens"), (trunk, "norm"), *extra, (owner, "lm_head")]

    def carry_ranges(self, trunk, *, rows, cols, keys, batch):
        from .hop import CarryRange

        return {"act_dtype": CarryRange(0, len(_NEMOCHONK_DTYPES), ((),))}

    @staticmethod
    def _layer_act_dtype(trunk):
        live = next(
            (lyr for lyr in trunk.layers if hasattr(lyr, "self_attn")),
            None,
        )
        if live is not None:
            norm = getattr(live, "input_layernorm", None)
            norm_dt = getattr(norm, "_act_dtype", None)
            if isinstance(norm_dt, mx.Dtype) and norm_dt in (mx.bfloat16, mx.float16):
                return norm_dt
            for cand in (
                getattr(live.self_attn.q_proj, "weight", None),
                getattr(norm, "weight", None),
            ):
                if cand is not None and cand.dtype in (mx.bfloat16, mx.float16):
                    return cand.dtype
        else:
            norm = getattr(trunk, "norm", None)
            norm_dt = getattr(norm, "_act_dtype", None)
            if isinstance(norm_dt, mx.Dtype) and norm_dt in (mx.bfloat16, mx.float16):
                return norm_dt
            nw = getattr(norm, "weight", None)
            if nw is not None and nw.dtype in (mx.bfloat16, mx.float16):
                return nw.dtype
        return mx.float32

    @classmethod
    def _act_dtype(cls, trunk, h_dtype):
        if h_dtype != mx.float32:
            return h_dtype
        return cls._layer_act_dtype(trunk)

    @staticmethod
    def _decode_act_dtype(carry, start: int, end: int):
        dt_arr = carry.get("act_dtype")
        if dt_arr is None:
            raise ClusterProtocolError(
                f"a NemoChonk forward for layers {start}-{end} requires act_dtype"
            )
        if dt_arr.dtype != mx.int32 or tuple(dt_arr.shape) != ():
            raise ClusterProtocolError(
                f"a NemoChonk forward carries act_dtype of shape "
                f"{tuple(dt_arr.shape)} and dtype {dt_arr.dtype}, expected () int32"
            )
        dt_code = int(dt_arr.item())
        if not 0 <= dt_code < len(_NEMOCHONK_DTYPES):
            raise ClusterProtocolError(
                f"a NemoChonk forward carries act_dtype code {dt_code}"
            )
        return _NEMOCHONK_DTYPES[dt_code]

    def begin(self, trunk, inputs, cache, kw):
        if kw.get("ssm_verify_sink") is not None:
            raise ValueError("a split NemoChonk trunk keeps no recurrent verify states")
        if kw.get("capture_layers") is not None:
            raise ValueError("a split NemoChonk trunk captures no layer outputs")
        if kw.get("tree_parents") is not None or kw.get("tree_anc_mask") is not None:
            raise ValueError("a split NemoChonk trunk runs no tree verify")
        tap_mode = kw.get("capture_tap_mode", "block_readout")
        if tap_mode not in ("block_readout", "wide_residual_readout"):
            raise ValueError(
                f"nemochonk unsupported capture_tap_mode {tap_mode!r}; "
                "expected 'block_readout' or 'wide_residual_readout'"
            )
        emb = kw.get("input_embeddings")
        h = trunk.embed_tokens(inputs) if emb is None else emb
        act_dtype = self._act_dtype(trunk, h.dtype)
        default_dt = self._layer_act_dtype(trunk)
        carry: dict = {}
        if act_dtype != default_dt:
            code = _NEMOCHONK_DTYPE_CODE.get(act_dtype)
            if code is None:
                raise ClusterProtocolError(
                    f"a split NemoChonk trunk does not support activation dtype {act_dtype}"
                )
            carry["act_dtype"] = mx.array(code, dtype=mx.int32)
        mod = trunk_module(trunk, self.trunk_classes)
        streams = mod.hc_init(h)
        wide = mx.contiguous(mx.stack(streams, axis=2))
        return wide, carry

    def local_aux(self, trunk, h, cache_seg, start, end, carry):
        mod = trunk_module(trunk, self.trunk_classes)
        first: dict = {}
        for i, c in zip(range(start, end), segment_caches(cache_seg, start, end)):
            first.setdefault(self.kind(trunk, i), c)
        h0 = h[:, :, 0, :]
        aux = {}
        if SSM in first:
            aux[SSM] = mod.create_ssm_mask(h0, first[SSM])
        if FULL in first:
            aux[FULL] = mod.create_attention_mask(h0, first[FULL])
        return aux

    def layers(self, trunk, h, cache_seg, start, end, aux, carry):
        if h.dtype != mx.float32:
            raise ClusterProtocolError(
                f"a NemoChonk forward expects float32 hidden streams, got {h.dtype}"
            )
        act_dtype = (
            self._decode_act_dtype(carry, start, end)
            if "act_dtype" in carry
            else self._layer_act_dtype(trunk)
        )
        mod = trunk_module(trunk, self.trunk_classes)
        caches = segment_caches(cache_seg, start, end)
        tr = trunk.training
        l0 = trunk.layers[start]
        if start == 0:
            h0 = h[:, :, 0, :]
            if l0.has_moe:
                streams, attn_in, shortcut = mod.hc_init_read2_norm(
                    h0,
                    l0.hc.attn_read,
                    l0.input_layernorm,
                    l0.hc.moe_read,
                    l0.pre_exp_norm,
                    act_dtype,
                    training=tr,
                )
            else:
                streams, attn_in = mod.hc_init_read_norm(
                    h0, l0.hc.attn_read, l0.input_layernorm, act_dtype, training=tr
                )
                shortcut = None
        else:
            streams = (h[:, :, 0, :], h[:, :, 1, :], h[:, :, 2, :])
            if l0.has_moe:
                attn_in, shortcut = mod.hc_read2_norm(
                    streams,
                    l0.hc.attn_read,
                    l0.input_layernorm,
                    l0.hc.moe_read,
                    l0.pre_exp_norm,
                    act_dtype,
                    training=tr,
                )
            else:
                attn_in = mod.hc_read_norm(
                    streams, l0.hc.attn_read, l0.input_layernorm, act_dtype, training=tr
                )
                shortcut = None

        for i, c in zip(range(start, end), caches):
            layer = trunk.layers[i]
            m = aux[SSM if layer.is_recurrent else FULL]
            prep_routed = None
            if (
                layer.has_moe
                and not tr
                and shortcut is not None
                and hasattr(layer.mlp, "_prepare_routed")
            ):
                prep_routed = layer.mlp._prepare_routed(shortcut)
            attn_out = layer.self_attn(attn_in, mask=m, cache=c)

            if not layer.has_ffn:
                mix_w = layer.hc.attn_mix
                write_w = layer.hc.attn_write
                upd1, upd2 = attn_out, None
            else:
                streams, ffn_in = mod.hc_write_read_norm(
                    streams,
                    layer.hc.attn_mix,
                    layer.hc.attn_write,
                    attn_out,
                    layer.hc.ffn_read,
                    layer.post_attention_layernorm,
                    act_dtype,
                    training=tr,
                )
                if prep_routed is not None:
                    upd1, upd2 = layer.mlp._call_parts_prepared(ffn_in, *prep_routed)
                elif layer.has_moe and hasattr(layer.mlp, "_call_parts"):
                    upd1, upd2 = layer.mlp._call_parts(ffn_in, shortcut)
                elif layer.has_moe:
                    upd1, upd2 = layer.mlp(ffn_in, shortcut), None
                else:
                    upd1, upd2 = layer.mlp(ffn_in), None
                mix_w = layer.hc.ffn_mix
                write_w = layer.hc.ffn_write

            if i + 1 < end:
                nxt = trunk.layers[i + 1]
                if nxt.has_moe:
                    if upd2 is not None:
                        streams, attn_in, shortcut = mod.hc_write2_read2_norm(
                            streams,
                            mix_w,
                            write_w,
                            upd1,
                            upd2,
                            nxt.hc.attn_read,
                            nxt.input_layernorm,
                            nxt.hc.moe_read,
                            nxt.pre_exp_norm,
                            act_dtype,
                            training=tr,
                        )
                    else:
                        streams, attn_in, shortcut = mod.hc_write_read2_norm(
                            streams,
                            mix_w,
                            write_w,
                            upd1,
                            nxt.hc.attn_read,
                            nxt.input_layernorm,
                            nxt.hc.moe_read,
                            nxt.pre_exp_norm,
                            act_dtype,
                            training=tr,
                        )
                else:
                    if upd2 is not None:
                        streams, attn_in = mod.hc_write2_read_norm(
                            streams,
                            mix_w,
                            write_w,
                            upd1,
                            upd2,
                            nxt.hc.attn_read,
                            nxt.input_layernorm,
                            act_dtype,
                            training=tr,
                        )
                    else:
                        streams, attn_in = mod.hc_write_read_norm(
                            streams,
                            mix_w,
                            write_w,
                            upd1,
                            nxt.hc.attn_read,
                            nxt.input_layernorm,
                            act_dtype,
                            training=tr,
                        )
                    shortcut = None
            else:
                if upd2 is not None:
                    if upd1.dtype != upd2.dtype:
                        from gmlx.models.nemochonk.hc_kernels import _write2_op

                        streams = _write2_op(*streams, mix_w, write_w, upd1, upd2)
                    else:
                        upd = upd1.astype(mx.float32) + upd2.astype(mx.float32)
                        streams = mod.hc_write(streams, mix_w, write_w, upd, training=tr)
                else:
                    streams = mod.hc_write(streams, mix_w, write_w, upd1, training=tr)
        return mx.contiguous(mx.stack(streams, axis=2)), {}

    def end(self, trunk, h, carry, kw):
        if h.dtype != mx.float32:
            raise ClusterProtocolError(
                f"a NemoChonk end expects float32 hidden streams, got {h.dtype}"
            )
        act_dtype = (
            self._decode_act_dtype(carry, len(trunk.layers), len(trunk.layers))
            if "act_dtype" in carry
            else self._layer_act_dtype(trunk)
        )
        mod = trunk_module(trunk, self.trunk_classes)
        streams = (h[:, :, 0, :], h[:, :, 1, :], h[:, :, 2, :])
        return mod.hc_read_norm(
            streams, trunk.hc_head_read, trunk.norm, act_dtype, training=trunk.training
        )

    def layer_cache(self, owner, trunk, i):
        from gmlx.cache.kv_cache import ArraysCache
        from gmlx.models.nemochonk.cache import NemochonkAttnCache

        if self.kind(trunk, i) == SSM:
            return ArraysCache(size=2, pooled=True)
        return NemochonkAttnCache()


def _own_slots(row_ids, engrams):
    """``row_ids`` [B, L, slots, cols] at the slots of ``engrams`` alone,
    and each slot's place among them."""
    slots = [layer.engram_slot for layer in engrams]
    return mx.take(row_ids, mx.array(slots), axis=2), {s: j for j, s in enumerate(slots)}


def _wide() -> dict:
    return {
        "deepseek_v4": _DeepseekV4Loop("deepseek_v4.model.DeepseekV4Model",
                                       carry=("input_ids",), head_tensors=_HC_HEAD),
        "hy_v4": _HyV4Loop("hy_v4.model.HyV4Model", carry=("top_k",), head_tensors=_HC_HEAD,
                           settings=_hy4_settings),
        "hy_v4_flash": _HyV4FlashLoop("hy_v4_flash.model.HyV4FlashModel",
                                      carry=("engram_ids", "engram_live", "engram_ahead",
                                             "rows_at", "head_ops"),
                                      head_tensors=_HC_HEAD, settings=_hy4_settings),
        "glm5_next": _Glm5NextLoop("glm5_next.model.Glm5NextModel", settings=_glm5_settings),
        "deepseek_v41": _DeepseekV41Loop("deepseek_v41.model.DeepseekV41Model",
                                         carry=("input_ids", "pre_mix", "engram_ids",
                                                "engram_mask"),
                                         settings=_ds41_settings),
        "nemochonk": _NemochonkLoop("nemochonk.model.NemochonkModel",
                                    carry=("act_dtype",),
                                    head_tensors=_NEMOCHONK_HEAD),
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
        "minimax_m3": _MiniMaxM3Loop("minimax_m3.MiniMaxM3Model", settings=_m3_settings),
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
            cache_window=lambda o: o.model.sliding_window, settings=_sparse_attn),
        # SmolLM3 runs the llama trunk; its model has no make_cache, so every
        # layer gets a plain KV cache.
        "smollm3": TypedMaskLoop(
            "llama.LlamaModel", cache_kw=True, sliding=_layer_type_slides,
            window=lambda t: t.sliding_window, settings=_sparse_attn),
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
        "gemma4_text": _Gemma4Loop("gemma4.language.Gemma4TextModel",
                                   settings=lambda env: _sparse_attn(env, "gemma4_text")),
    }
    for model_type, adapter in {**plain, **typed, **_hybrid(), **_wide()}.items():
        register(model_type, adapter)


_register_all()


_UNREAD = "not yet read; refused until an adapter passes conformance"

# Every other model type in gmlx/load/arch_table.py or written by the
# config synthesis, with the reason it is not split. A model of one of
# these types loads on one Mac as it does without a cluster.
UNSUPPORTED: dict[str, str] = {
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
    # Llama-architecture GGUFs with an expert count (config synthesis).
    "mixtral": _UNREAD,
    "diffusion_gemma": "a block-diffusion encoder-decoder, not a causal layer stack",
    "gemma_embedding": "an embedding encoder: no generation to split",
    "gemma_embedding2": "an embedding encoder: no generation to split",
}
