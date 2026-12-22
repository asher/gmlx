"""Vision on the coordinator of a split model.

A model loaded with an mmproj is an mlx-vlm container: a vision tower, a
projector and a language model. Split, the coordinator keeps the tower
and the projector beside the embedding and the head. The image's rows
are built there, into the input embeddings, so a cut carries the hidden
state as for text, plus what a family's layers read of the image:

- ``qwen3_vl`` and ``qwen3_omni_moe`` rotate by three-axis positions that
  the image's grid sets. The coordinator builds them, and they cross each
  cut as a carry. The deepstack features of ``qwen3_vl`` join the first
  layers, so those layers stay on the coordinator: its least head layers
  are their count.
- ``kimi_k25``, ``minimax_m3_vision``, ``pixtral`` and ``llava`` read the
  embeddings alone.

Every Mac runs the container's own language model class, which for most
families is not the text model's: a LOAD names the container's model type
and config, and a follower builds the language model from them with no
tower (``gmlx.load.vlm.load_vlm_segment``).

``COVERED`` lists each container type with the text model types it is
split for. Any other pair keeps the model on one Mac under ``cluster:
auto``, and ``cluster: always`` splits it without its mmproj when the
folder scan paired it, as before.
"""
from __future__ import annotations

import copy
import json
import os
import struct
from dataclasses import dataclass, replace

import mlx.core as mx

from .contract import (ClusterSpec, LayerLoop, PlainLoop, PrunedModule, adapter_for,
                       segment_caches, trunk_module)
from .errors import ClusterProtocolError, ClusterRefusal

QWEN3_VL = "qwen3_vl"
QWEN3_OMNI = "qwen3_omni_moe"
KIMI_K25 = "kimi_k25"
MINIMAX_M3 = "minimax_m3_vision"
PIXTRAL = "pixtral"
LLAVA = "llava"

# Container type -> the text model types its language model is split for.
COVERED: dict[str, tuple[str, ...]] = {
    QWEN3_VL: ("qwen3",),
    QWEN3_OMNI: ("qwen3_moe",),
    KIMI_K25: ("deepseek_v3",),
    MINIMAX_M3: ("minimax_m3",),
    PIXTRAL: ("llama", "ministral3"),
    LLAVA: ("llama",),
}

# The carry role of the three-axis positions.
POSITIONS = "position_ids"


@dataclass
class VisionSplit:
    """The mmproj a split keeps on its coordinator: its path, the
    container's model type, and the container's config, as every Mac of
    the split builds it."""

    mmproj: str
    model_type: str
    config: dict

    def load_meta(self) -> dict:
        return {"model_type": self.model_type, "config": self.config}


def lm_path(model_type: str) -> str:
    """Where the container of ``model_type`` holds its language model."""
    return "thinker.language_model" if model_type == QWEN3_OMNI else "language_model"


def owner_of(container, model_type: str):
    """The language model of ``container``: the owner a split runs."""
    obj = container
    for part in lm_path(model_type).split("."):
        obj = getattr(obj, part)
    return obj


def prune_towers(container, model_type: str) -> None:
    """Replace every module of ``container`` off the path to its language
    model with a :class:`PrunedModule`, so a follower's load fills and
    holds no tower."""
    obj = container
    for part in lm_path(model_type).split("."):
        for name in list(obj.children()):
            if name != part:
                setattr(obj, name, PrunedModule(name))
        obj = getattr(obj, part)


def covered(model_type: str | None, text_type: str | None) -> bool:
    return text_type in COVERED.get(model_type or "", ())


def splits_with(model_path: str, mmproj_path: str) -> bool:
    """Whether a split of ``model_path`` keeps the vision of
    ``mmproj_path`` on its coordinator. Reads the two headers' keys."""
    return covered(*resolve(model_path, mmproj_path))


def resolve(model_path: str, mmproj_path: str) -> tuple[str | None, str | None]:
    """``(container type, text model type)`` of a model and its mmproj,
    from their headers, or ``(None, None)`` when the pair has no mapping."""
    from gmlx.commands.tool_preflight import _shards
    from gmlx.load.headerscan import scan_gguf
    from gmlx.load.vlm import UnsupportedVLMError, resolve_vlm_model_type

    try:
        kv = scan_gguf(_shards(model_path)[0], include_tensors=False).kv
        arch = kv.get("general.architecture")
        mm = scan_gguf(mmproj_path, include_tensors=False).kv
        model_type = resolve_vlm_model_type(str(arch), mm)
    except (OSError, ValueError, IndexError, struct.error, UnsupportedVLMError):
        return None, None
    from gmlx.load.config_synth import GGUF_ARCH_TO_MODEL_TYPE

    return model_type, GGUF_ARCH_TO_MODEL_TYPE.get(str(arch))


def vision_split(model_path: str, mmproj_path: str, env=None) -> VisionSplit | None:
    """The :class:`VisionSplit` of a model and its mmproj when the pair is
    covered, else None. The config is synthesized from the two headers,
    under the model's env window ``env``, and passed through JSON, as a
    LOAD carries it, so every Mac builds the same one. Raises
    ClusterRefusal for a pair whose config cannot be built."""
    from gmlx.load.vlm import UnsupportedVLMError

    model_type, text_type = resolve(model_path, mmproj_path)
    if model_type is None or not covered(model_type, text_type):
        return None
    try:
        config = _config(model_path, mmproj_path, model_type, env)
    except (OSError, ValueError, KeyError, IndexError, struct.error, UnsupportedVLMError) as e:
        raise ClusterRefusal(f"the config of {os.path.basename(model_path)} with "
                             f"{os.path.basename(mmproj_path)} cannot be built: {e}") from None
    return VisionSplit(mmproj_path, model_type, config)


# Every array of a header, the vocabulary too: the config reads the
# marker token ids from it.
_ALL = 1 << 62


def _config(model_path: str, mmproj_path: str, model_type: str, env=None) -> dict:
    """The container's config from the headers, with the inputs a load
    synthesizes it from: the first shard's keys, every shard's tensor
    shapes, an indexer sidecar's keys and shapes (found under the model's
    env window ``env``), and the mmproj's."""
    from gmlx.commands.tool_preflight import _shards
    from gmlx.load.headerscan import held_together, scan_gguf, scan_shards
    from gmlx.load.loader import _resolve_indexer_sidecar
    from gmlx.load.vlm import synthesize_vlm_config

    with held_together():
        scans = scan_shards(_shards(model_path), array_limit=_ALL)
        kv = dict(scans[0].kv)
        shapes: dict = {}
        for scan in scans:
            shapes.update({t.name: list(t.shape) for t in scan.tensors})
        sidecar = _resolve_indexer_sidecar(model_path, kv.get("general.architecture"), shapes,
                                           env=env)
        if sidecar:
            side = scan_gguf(sidecar, include_tensors=True, array_limit=_ALL)
            shapes.update({t.name: list(t.shape) for t in side.tensors})
            kv.update({k: v for k, v in side.kv.items() if ".attention.indexer." in k})
        mm = scan_gguf(mmproj_path, include_tensors=True, array_limit=_ALL)
    config = synthesize_vlm_config(
        model_type, kv, shapes, mm.kv,
        mm_tensor_names={t.name for t in mm.tensors},
        mm_shapes={t.name: list(t.shape) for t in mm.tensors})
    return json.loads(json.dumps(config))


def skeleton(config: dict):
    """The container of ``config`` with no weights read, and its language
    model."""
    from gmlx.load.vlm import build_vlm_model

    container, _ = build_vlm_model(copy.deepcopy(config))
    return container, owner_of(container, config["model_type"])


def segment_owner(container, model_type: str, config: dict, segment):
    """``(owner, adapter)`` of the language model of ``container``, built
    from ``config``, for a load of ``segment``. Raises ClusterRefusal for a
    container type no split covers, a trunk its adapter does not know, or
    a layer count other than the one the segment was planned for."""
    adapter = vision_adapter(model_type, config)
    owner = owner_of(container, model_type)
    adapter.check(owner)
    n = adapter.spec(adapter.trunk_of(owner)).n_layers
    if n != segment.n_layers:
        raise ClusterRefusal(f"the segment was planned for {segment.n_layers} layers, "
                             f"and this model has {n}")
    return owner, adapter


def spec_of(vision: VisionSplit) -> tuple[str, ClusterSpec]:
    """``(text model type, ClusterSpec)`` of a split's language model,
    with what a token crosses a hop as (``ClusterSpec.hop``), as
    ``placement.model_spec`` gives a text model's. Raises ClusterRefusal
    when the built tower's deepstack layers are not the ones the config
    names, which the least head layers count."""
    from dataclasses import replace

    from .placement import _hop_wire

    container, owner = skeleton(vision.config)
    adapter = vision_adapter(vision.model_type, vision.config)
    adapter.check(owner)
    built = _built_deepstack(container, vision.model_type)
    named = _deepstack_count((vision.config.get("thinker_config") or {})
                             if vision.model_type == QWEN3_OMNI else vision.config)
    if built is not None and built != named:
        raise ClusterRefusal(f"the {vision.model_type} tower takes {built} deepstack "
                             f"layers, and its config names {named}")
    spec = adapter.spec(adapter.trunk_of(owner))
    return vision.model_type, replace(spec, hop=_hop_wire(adapter, owner, vision.model_type))


def _built_deepstack(container, model_type: str) -> int | None:
    """How many deepstack layers the built tower feeds, or None for a
    tower that feeds none."""
    if model_type not in (QWEN3_VL, QWEN3_OMNI):
        return None
    holder = container.thinker if model_type == QWEN3_OMNI else container
    idx = getattr(getattr(holder, "vision_tower", None), "deepstack_visual_indexes", None)
    return None if idx is None else len(idx)


def text_config_of(config: dict):
    """The text config of a container's config: under the thinker for
    Qwen3-Omni only."""
    if config.get("model_type") == QWEN3_OMNI:
        thinker = config.get("thinker_config")
        return thinker.get("text_config") if isinstance(thinker, dict) else None
    return config.get("text_config")


def mmproj_bytes(mmproj_path: str) -> int:
    """The tensor bytes of an mmproj, which the coordinator holds."""
    from gmlx.load.headerscan import scan_gguf

    return sum(int(t.nbytes) for t in scan_gguf(mmproj_path, array_limit=0).tensors)


def vision_adapter(model_type: str, config: dict):
    """The adapter that splits the language model of a container of
    ``model_type`` built from ``config``. Raises ClusterRefusal for a type
    that is not covered."""
    if model_type == QWEN3_VL:
        return _Qwen3VLLoop("qwen3_vl.language.Qwen3VLModel",
                            min_head_layers=max(1, _deepstack_count(config)))
    if model_type == QWEN3_OMNI:
        return _Qwen3OmniLoop("qwen3_omni_moe.language.Qwen3VLMoEModel",
                              min_head_layers=max(1, _deepstack_count(
                                  config.get("thinker_config") or {})))
    if model_type == KIMI_K25:
        return _KimiLoop("kimi_k25.language.LanguageModel")
    if model_type == MINIMAX_M3:
        # The container's language model is the text model's class.
        adapter = adapter_for("minimax_m3")
        if adapter is None:
            raise ClusterRefusal("minimax_m3 has no cluster adapter")
        return adapter
    if model_type == PIXTRAL:
        return _EmbedsLoop("pixtral.language.Mistral")
    if model_type == LLAVA:
        return _LlavaLoop("llava.language.Llama")
    raise ClusterRefusal(f"a {model_type} model is not split with its mmproj")


def _deepstack_count(config: dict) -> int:
    """How many first layers the deepstack features join: one per vision
    block the config names."""
    return len((config.get("vision_config") or {}).get("deepstack_visual_indexes") or [])


class _EmbedsLoop(PlainLoop):
    """An mlx-vlm language trunk: it takes ``inputs_embeds``."""

    def begin(self, trunk, inputs, cache, kw):
        if kw.get("mask") is not None:
            raise ValueError("a split language model builds its own mask")
        emb = kw.get("inputs_embeds")
        return (emb if emb is not None else trunk.embed_tokens(inputs)), {}


class _LlavaLoop(_EmbedsLoop):
    """Its trunk builds the mask from the whole cache list, as it does
    unsplit."""

    def local_aux(self, trunk, h, cache_seg, start, end, carry):
        mask_fn = trunk_module(trunk, self.trunk_classes).create_attention_mask
        caches = segment_caches(cache_seg, start, end)
        return {"full": mask_fn(h, None if cache_seg is None else caches)}


class _KimiLoop(LayerLoop):
    """The language model runs its layers itself, never its trunk's
    forward: it is the trunk here, and its forward is the one split."""

    trunk_attr = ""

    def trunk_of(self, owner):
        return owner

    def spec(self, trunk) -> ClusterSpec:
        n = len(trunk.model.layers)
        cuts = tuple(range(self.min_head_layers, n))
        return ClusterSpec(n_layers=n, cuts=cuts, min_head_layers=self.min_head_layers)

    def begin(self, trunk, inputs, cache, kw):
        if kw.get("mask") is not None:
            raise ValueError("a split kimi_k25 language model builds its own mask")
        emb = kw.get("inputs_embeds")
        return (emb if emb is not None else trunk.model.embed_tokens(inputs)), {}

    def local_aux(self, trunk, h, cache_seg, start, end, carry):
        caches = segment_caches(cache_seg, start, end)
        mask_fn = trunk_module(trunk, self.trunk_classes).create_attention_mask
        return {"full": mask_fn(h, caches[0], return_array=True)}

    def layers(self, trunk, h, cache_seg, start, end, aux, carry):
        for i, c in zip(range(start, end), segment_caches(cache_seg, start, end)):
            h = trunk.model.layers[i](h, aux["full"], cache=c)
        return h, carry

    def end(self, trunk, h, carry, kw):
        from gmlx._vendor.mlx_vlm.models.base import LanguageModelOutput

        return LanguageModelOutput(logits=trunk.lm_head(trunk.model.norm(h)))

    def make_cache(self, owner, start, end) -> list:
        from gmlx.cache.kv_cache import KVCache

        return [KVCache() for _ in range(start, end)]

    def head_modules(self, owner):
        return [(owner.model, "embed_tokens"), (owner.model, "norm"), (owner, "lm_head")]

    def prune(self, owner, segment) -> None:
        from .contract import PrunedLayer

        layers = owner.model.layers
        if not 0 <= segment.start < segment.end <= len(layers):
            raise ValueError(f"segment [{segment.start}, {segment.end}) is outside "
                             f"the {len(layers)} layers")
        for i in range(len(layers)):
            if not segment.start <= i < segment.end:
                layers[i] = PrunedLayer(i)
        if not segment.on_coordinator:
            for holder, name in self.head_modules(owner):
                setattr(holder, name, PrunedModule(name))


class _Qwen3VLLoop(LayerLoop):
    """Three-axis rope and deepstack. The trunk takes the positions the
    language model built; they go to each follower as an int32 carry,
    which it does not send back, and each node builds the rotation from
    them as the trunk does once. The deepstack features join layers the
    coordinator holds."""

    def spec(self, trunk) -> ClusterSpec:
        n = len(trunk.layers)
        cuts = tuple(range(self.min_head_layers, n))
        return ClusterSpec(
            n_layers=n, cuts=cuts, min_head_layers=self.min_head_layers,
            carry_roles=(POSITIONS,),
            coordinator_first_only=True,
            coordinator_reason=(
                "this vision model keeps layer 0 on the coordinator for its "
                "deepstack features"
            ),
        )

    def carry_wire(self, trunk, wire, value_bytes):
        # An image turn's prefill token goes to the follower with three
        # positions at int32, a text turn's with one, so the price is 8
        # bytes over there. A decode token sends one, and the plan prices
        # a decode hop at its round trip alone.
        return replace(wire, out_each=wire.out_each + 3 * mx.int32.size)

    def _refuse(self, kw) -> None:
        if kw.get("mask") is not None:
            raise ValueError("a split language model builds its own mask")
        if kw.get("stop_after_layer") is not None:
            raise ValueError("a split language model runs every layer")

    def begin(self, trunk, inputs, cache, kw):
        self._refuse(kw)
        emb = kw.get("inputs_embeds")
        h = emb if emb is not None else trunk.embed_tokens(inputs)
        carry: dict = {}
        pos = kw.get("position_ids")
        if pos is not None:
            carry[POSITIONS] = pos.astype(mx.int32)
            carry["_positions"] = pos
        deep = self._deepstack(kw)
        if deep is not None:
            carry["_deepstack"] = (kw.get("visual_pos_masks"), deep)
        return h, carry

    def _deepstack(self, kw):
        deep = kw.get("deepstack_visual_embeds")
        return None if deep is None else list(deep)

    def local_aux(self, trunk, h, cache_seg, start, end, carry):
        caches = segment_caches(cache_seg, start, end)
        mask_fn = trunk_module(trunk, self.trunk_classes).create_attention_mask
        aux = {"full": mask_fn(h, caches[0])}
        pos = carry.get("_positions")
        if pos is None:
            pos = carry.get(POSITIONS)
        aux["pos"] = pos
        aux["pe"] = None
        if pos is not None and not trunk.layers[start].self_attn.rotary_emb.fused_apply:
            aux["pe"] = trunk.layers[start].self_attn.rotary_emb(h, pos)
        return aux

    def layers(self, trunk, h, cache_seg, start, end, aux, carry):
        deep = carry.get("_deepstack")
        if deep is not None and len(deep[1]) > end and start == 0:
            raise ValueError(f"{len(deep[1])} deepstack features join layers past the "
                             f"coordinator's {end}")
        for i, c in zip(range(start, end), segment_caches(cache_seg, start, end)):
            h = trunk.layers[i](h, aux["full"], c, aux["pos"], aux["pe"])
            if deep is not None and i < len(deep[1]):
                h = trunk._deepstack_process(h, deep[0], self._feature(deep[1], i))
        # The positions and the deepstack features stay where they are.
        return h, {k: v for k, v in carry.items()
                   if not k.startswith("_") and k != POSITIONS}

    def merge_carry(self, trunk, carry, back, start, end):
        if POSITIONS in back:
            raise ClusterProtocolError(f"a reply for layers {start}-{end} carries the "
                                       "positions, which no segment sends back")
        if POSITIONS in carry:
            return {**back, POSITIONS: carry[POSITIONS]}
        return back

    def _feature(self, deep, i):
        return deep[i]

    def end(self, trunk, h, carry, kw):
        if kw.get("apply_final_norm", True) and trunk.norm is not None:
            return trunk.norm(h)
        return h


class _Qwen3OmniLoop(_Qwen3VLLoop):
    """The omni trunk: its deepstack features stack on axis 2, and its
    final norm always runs."""

    def _refuse(self, kw) -> None:
        super()._refuse(kw)
        if kw.get("output_hidden_states") or kw.get("output_hidden_state_idx") is not None:
            raise ValueError("a split language model returns no hidden states")

    def _deepstack(self, kw):
        deep = kw.get("deepstack_visual_embeds")
        if deep is None:
            return None
        return [deep[:, :, i, :] for i in range(deep.shape[2])]

    def end(self, trunk, h, carry, kw):
        return trunk.norm(h)


def describe(vision: VisionSplit | None) -> str:
    return "" if vision is None else os.path.basename(vision.mmproj)
