"""How one model's forward splits into segments of layers.

An adapter leaves the model's own ``__call__`` untouched. It reads the
trunk, the module that holds the embedding, the layer list and the final
norm (``model.model`` in most families), and runs the trunk's forward in
four parts:

- ``begin``: the embedding, on the coordinator.
- ``local_aux``: the masks and positions of one segment, built on the
  node that runs it from that segment's own caches. Every cache of one
  kind holds the same offset and padding, so the segment's first cache
  of each kind gives the masks the whole trunk would build.
- ``layers``: the layers of one contiguous range ``[start, end)``.
- ``end``: the final norm, on the coordinator.

``carry`` holds values other than the hidden state that cross a cut, by
the role names in ``ClusterSpec.carry_roles``: the token ids, key picks
or n-gram rows a wide-residual family's later layers read, Gemma 4's
per-layer inputs and kept-column count, Kimi-K3's residual bank.
hunyuan's shared KV resets at the cuts its adapter allows, so it has
none. Each segment gets ``carry_for`` its range, and ``merge_carry``
joins what it returns to the carry the coordinator holds, so a segment
need not send back what the coordinator keeps.

The registry maps a ``model_type`` to its adapter. ``families.py``
registers them and lists every other model type with the reason it is
not split.
"""
from __future__ import annotations

import inspect
import sys
from dataclasses import dataclass
from typing import Any

import mlx.nn as nn

from .errors import ClusterRefusal


@dataclass(frozen=True)
class HopWire:
    """The bytes one token crosses a hop of layers ``[a, b)`` as: sent to
    it, ``each`` and ``out_each`` plus ``out_before`` of each layer before
    ``a`` and ``out_layer`` of each layer in the range; sent back, ``each``
    plus ``back_layer`` of each layer in the range. A tuple holds one entry
    per layer, or none for 0. ``out_planned`` is what each token of a
    planned next chunk adds to a prefill chunk told it
    (``table_readahead.plan_rows_ahead``), priced per chunk by
    ``sent_planned``; decode is never told."""

    each: int = 0
    out_before: tuple[int, ...] = ()
    out_layer: tuple[int, ...] = ()
    back_layer: tuple[int, ...] = ()
    out_each: int = 0
    out_planned: int = 0

    def sent(self, a: int, b: int) -> int:
        return (self.each + self.out_each + sum(self.out_before[:a])
                + sum(self.out_layer[a:b]))

    def sent_planned(self, n: int, step: int) -> int:
        """The most a prefill chunk of ``n`` tokens sends on top for its
        plan. The plan names up to ``max(n, step)`` next tokens, ``step``
        the prefill step size (None counts 0, as ``plan_rows_ahead``), so a
        chunk trimmed below ``step`` still sends a full step's worth."""
        return self.out_planned * max(int(n), int(step or 0))

    def returned(self, a: int, b: int) -> int:
        return self.each + sum(self.back_layer[a:b])


@dataclass(frozen=True)
class ClusterSpec:
    """What the planner and the segment loader need to know of a trunk.

    ``cuts`` are the legal cut points: a cut at ``c`` ends one segment
    before layer ``c``. The coordinator's segment holds at least
    ``min_head_layers`` layers (when ``coordinator_index == 0``), and
    ``coordinator_first_only`` or ``coordinator_needs_any`` constrain
    where the coordinator may sit. The tensor patterns are GGUF names,
    matched with ``fnmatch``. ``hop`` is what a token crosses a hop as,
    which ``placement.model_spec`` sets.
    """

    n_layers: int
    cuts: tuple[int, ...]
    min_head_layers: int = 1
    hidden_rank: int = 3
    carry_roles: tuple[str, ...] = ()
    needs_input_ids: bool = False
    embed_tensors: tuple[str, ...] = ("token_embd.weight",)
    head_tensors: tuple[str, ...] = ("output_norm.*", "output.weight")
    segment_extra_tensors: tuple[str, ...] = ()
    hop: HopWire | None = None
    coordinator_first_only: bool = False
    coordinator_needs_any: tuple[int, ...] = ()
    coordinator_reason: str = ""


class PrunedLayer(nn.Module):
    """Stands where a layer held by another node was. It has no
    parameters, so the loader fills nothing for it, and it keeps the
    layer indices of the ones that stay."""

    def __init__(self, index: int):
        super().__init__()
        self.index = index

    def __call__(self, *args, **kwargs):
        raise RuntimeError(f"layer {self.index} is held by another node")


class PrunedModule(nn.Module):
    """Stands where the embedding, the final norm or the head was on a
    node whose segment is not the coordinator's."""

    def __init__(self, name: str):
        super().__init__()
        self.name = name

    def __call__(self, *args, **kwargs):
        raise RuntimeError(f"{self.name} is held by the coordinator")

    def as_linear(self, *args, **kwargs):
        raise RuntimeError(f"{self.name} is held by the coordinator")


class SegmentAdapter:
    """The per-family contract. ``owner`` is the model the loader builds,
    ``trunk`` the module whose forward is split (``trunk_of(owner)``)."""

    trunk_attr = "model"
    # The trunk classes this adapter was written against, as
    # ``module.Class`` with the module's last name part. A trunk of
    # another class is refused, so a model rewrite cannot run a stale
    # adapter.
    trunk_classes: tuple[str, ...] = ()
    # True for a trunk that takes keep_last and cuts the columns itself:
    # the split passes keep_last to ``begin``, and the adapter cuts them
    # where the trunk does. Otherwise the coordinator cuts them after
    # ``end``.
    trunk_order = False

    def trunk_of(self, owner):
        return getattr(owner, self.trunk_attr)

    def check(self, owner) -> None:
        """Raise ClusterRefusal unless ``owner``'s trunk is a class this
        adapter knows."""
        trunk = self.trunk_of(owner)
        if _known_class(trunk, self.trunk_classes) is None:
            raise ClusterRefusal(
                f"{type(trunk).__name__} is not the trunk the "
                f"{type(self).__name__} adapter was written for "
                f"({', '.join(self.trunk_classes)})")

    def spec(self, trunk) -> ClusterSpec:
        raise NotImplementedError

    def begin(self, trunk, inputs, cache, kw) -> tuple[Any, dict]:
        raise NotImplementedError

    def local_aux(self, trunk, h, cache_seg, start, end, carry) -> Any:
        raise NotImplementedError

    def layers(self, trunk, h, cache_seg, start, end, aux, carry) -> tuple[Any, dict]:
        raise NotImplementedError

    def end(self, trunk, h, carry, kw):
        raise NotImplementedError

    def carry_for(self, trunk, carry, start, end) -> dict:
        """The carry segment ``[start, end)`` is given: all of it, unless
        the family gives a segment only the part it reads."""
        return carry

    def merge_carry(self, trunk, carry, back, start, end) -> dict:
        """The carry after segment ``[start, end)``, from ``carry``, the one
        held before it, and ``back``, the one it returned: ``back``, unless
        the family has a segment return only what it made. A reply whose
        carry is not what the segment makes raises ClusterProtocolError."""
        return back

    def hidden_dims(self, owner) -> tuple[int, int | None]:
        """``(width, streams)`` of the hidden state that crosses a cut, from
        the model's config; ``streams`` for a wide trunk, else None.
        Raises ClusterRefusal when the config gives none."""
        trunk = self.trunk_of(owner)
        wide = self.spec(trunk).hidden_rank == 4
        width = _config_value(trunk, owner, "hidden_size")
        streams = _config_value(trunk, owner, "hc_mult") if wide else None
        if not isinstance(width, int) or (wide and not isinstance(streams, int)):
            raise ClusterRefusal(f"the config of {type(owner).__name__} gives no hidden "
                                 f"{'width and stream count' if wide else 'width'}")
        return width, streams

    def hop_wire(self, owner, value_bytes: int) -> HopWire:
        """What one token crosses a hop as, the hidden state's values
        (:meth:`hidden_dims`) at ``value_bytes`` each, and the carry
        (:meth:`carry_wire`). Raises ClusterRefusal as ``hidden_dims``."""
        width, streams = self.hidden_dims(owner)
        wire = HopWire(each=width * (streams or 1) * int(value_bytes))
        return self.carry_wire(self.trunk_of(owner), wire, int(value_bytes))

    def carry_wire(self, trunk, wire: HopWire, value_bytes: int) -> HopWire:
        """``wire`` and what a token's carry adds to it: none, unless the
        family's carry crosses a cut."""
        return wire

    # ``settings``' reader, ``(env) -> dict``, where a family has one.
    _settings = None

    def settings(self, env=None) -> dict[str, str]:
        """The settings of this process that change what the family's
        forward computes beyond rounding, by name, as their effective
        values. The coordinator sends its own in LOAD, and a follower whose
        own differ refuses it. A speed seam is none of them. ``env``, the
        build's env window, is read before ``os.environ`` for a flag the
        model reads at build; one it reads at each call is the process's."""
        read = self._settings
        return read(env) if read is not None else {}

    def make_cache(self, owner, start, end) -> list:
        raise NotImplementedError

    def extra_caches(self, owner, start: int, end: int) -> list:
        """Extra coordinator-only caches (such as an engram token history)
        when the coordinator's segment ``[start, end)`` omits the layer
        that normally holds them."""
        return []

    def cache_count(self, trunk, start, end) -> int:
        """How many caches layers ``[start, end)`` hold: one each, but in a
        family whose cache list skips the layers that hold none."""
        return end - start

    def prune(self, owner, segment) -> None:
        raise NotImplementedError

    def bind(self, trunk, args, kwargs) -> tuple[Any, Any, dict]:
        """``(inputs, cache, kw)`` from one call of the trunk, bound
        against the trunk class's own ``__call__``: ``kw`` holds every
        other argument by name."""
        call = _trunk_call(trunk, self.trunk_classes)
        bound = inspect.signature(call).bind(trunk, *args, **kwargs)
        bound.apply_defaults()
        names = list(bound.arguments)
        kw = dict(bound.arguments)
        kw.pop(names[0])                  # self
        inputs = kw.pop(names[1])
        cache = kw.pop("cache", None)
        return inputs, cache, kw

    def run(self, trunk, inputs, cache, kw, segments):
        """The whole forward through ``segments``, a list of
        ``(trunk, cache_seg, start, end)`` covering every layer in order,
        in this process. The coordinator's hop replaces the step between
        two segments; the conformance test runs this with the hidden state
        crossing the wire codec."""
        h, carry = self.begin(trunk, inputs, cache, kw)
        for seg_trunk, cache_seg, start, end in segments:
            given = self.carry_for(trunk, carry, start, end)
            aux = self.local_aux(seg_trunk, h, cache_seg, start, end, given)
            h, back = self.layers(seg_trunk, h, cache_seg, start, end, aux, given)
            carry = self.merge_carry(trunk, carry, back, start, end)
        return self.end(trunk, h, carry, kw)


def _config_value(trunk, owner, name):
    """``name`` from the config of ``trunk`` or else ``owner`` (``args`` or
    ``config``, or its text config), or None."""
    def get(c, key):
        return c.get(key) if isinstance(c, dict) else getattr(c, key, None)

    for obj in (trunk, owner):
        for attr in ("args", "config"):
            cfg = getattr(obj, attr, None)
            for c in (cfg, None if cfg is None else get(cfg, "text_config")):
                value = None if c is None else get(c, name)
                if value is not None:
                    return value
    return None


def _known_class(trunk, names):
    """The first class in the trunk's MRO named in ``names``, or None. The
    subclass a split installs (``gmlx.cluster.coordinator``) carries its
    base's module and names, and its ``__call__`` its base's signature, so
    it reads as its base."""
    for cls in type(trunk).__mro__:
        qual = f"{cls.__module__}.{cls.__name__}"
        if any(qual == n or qual.endswith("." + n) for n in names):
            return cls
    return None


def _trunk_call(trunk, names):
    return (_known_class(trunk, names) or type(trunk)).__call__


def trunk_module(trunk, names):
    """The module that defines the trunk class: its own
    ``create_attention_mask`` binding is the one the trunk calls."""
    return sys.modules[(_known_class(trunk, names) or type(trunk)).__module__]


def segment_caches(cache_seg, start, end) -> list:
    n = end - start
    if cache_seg is None:
        return [None] * n
    if len(cache_seg) != n:
        raise ValueError(f"segment [{start}, {end}) got {len(cache_seg)} caches")
    return list(cache_seg)


FULL = "full"
SLIDING = "sliding"


class LayerLoop(SegmentAdapter):
    """A trunk that embeds, builds masks from its caches, runs its layers
    in a loop and normalizes. Hooks cover what differs by family: the
    embedding scale, the mask kinds and how one layer is called.

    ``return_array`` passes through to ``create_attention_mask`` of the
    full mask, ``cache_kw`` calls a layer with ``cache=`` as the trunk
    does, ``embeddings`` says whether the trunk takes
    ``input_embeddings``, ``settings`` reads the family's
    :meth:`SegmentAdapter.settings`.
    """

    def __init__(self, *trunk_classes: str, return_array: bool = False,
                 cache_kw: bool = False, embeddings: bool = True,
                 min_head_layers: int = 1, settings=None):
        self.trunk_classes = trunk_classes
        self.return_array = return_array
        self.cache_kw = cache_kw
        self.embeddings = embeddings
        self.min_head_layers = min_head_layers
        if settings is not None:
            self._settings = settings

    # What a family overrides.

    def kind(self, trunk, i: int) -> str:
        return FULL

    def mask_kwargs(self, trunk, kind: str) -> dict:
        return {"return_array": self.return_array}

    def cut_ok(self, trunk, c: int) -> bool:
        return True

    def scale(self, trunk, h):
        return h

    def layer_cache(self, owner, trunk, i: int) -> Any:
        """The cache of layer ``i``: a KVCache, or a family's own kind."""
        from gmlx.cache.kv_cache import KVCache

        return KVCache()

    def call_layer(self, trunk, i, layer, h, mask, c, aux, carry):
        if self.cache_kw:
            return layer(h, mask, cache=c)
        return layer(h, mask, c)

    def extra_aux(self, trunk, h, caches, start, end) -> dict:
        return {}

    # The contract.

    def spec(self, trunk) -> ClusterSpec:
        n = len(trunk.layers)
        cuts = tuple(c for c in range(self.min_head_layers, n) if self.cut_ok(trunk, c))
        return ClusterSpec(n_layers=n, cuts=cuts, min_head_layers=self.min_head_layers)

    def begin(self, trunk, inputs, cache, kw):
        emb = kw.get("input_embeddings") if self.embeddings else None
        h = emb if emb is not None else trunk.embed_tokens(inputs)
        return self.scale(trunk, h), {}

    def local_aux(self, trunk, h, cache_seg, start, end, carry):
        caches = segment_caches(cache_seg, start, end)
        mask_fn = trunk_module(trunk, self.trunk_classes).create_attention_mask
        first: dict[str, Any] = {}
        for i, c in zip(range(start, end), caches):
            first.setdefault(self.kind(trunk, i), c)
        aux = {k: mask_fn(h, c, **self.mask_kwargs(trunk, k)) for k, c in first.items()}
        aux.update(self.extra_aux(trunk, h, caches, start, end))
        return aux

    def layers(self, trunk, h, cache_seg, start, end, aux, carry):
        caches = segment_caches(cache_seg, start, end)
        for i, c in zip(range(start, end), caches):
            h = self.call_layer(trunk, i, trunk.layers[i], h, aux[self.kind(trunk, i)],
                                c, aux, carry)
        return h, carry

    def end(self, trunk, h, carry, kw):
        return trunk.norm(h)

    def make_cache(self, owner, start, end) -> list:
        trunk = self.trunk_of(owner)
        return [self.layer_cache(owner, trunk, i) for i in range(start, end)]

    def head_modules(self, owner):
        """The modules only the coordinator holds: ``(holder, name)``."""
        trunk = self.trunk_of(owner)
        return [(trunk, "embed_tokens"), (trunk, "norm"), (owner, "lm_head")]

    def prune(self, owner, segment) -> None:
        """Replace every layer outside ``[segment.start, segment.end)``
        with a :class:`PrunedLayer`, and on a segment that is not the
        coordinator's the embedding, final norm and head with a
        :class:`PrunedModule`. Runs on the built model before its weights
        load, so the loader fills only what stays."""
        trunk = self.trunk_of(owner)
        layers = trunk.layers
        if not 0 <= segment.start < segment.end <= len(layers):
            raise ValueError(f"segment [{segment.start}, {segment.end}) is outside "
                             f"the {len(layers)} layers")
        for i in range(len(layers)):
            if not segment.start <= i < segment.end:
                layers[i] = PrunedLayer(i)
        # A fused layer may point at the next one for its norm handoff
        # (gmlx.load.modules); past the segment that layer is pruned, and
        # nothing else holds it.
        for layer in layers:
            nxt = layer.__dict__.get("_kq_next")
            if nxt is not None and not any(nxt is other for other in layers):
                del layer.__dict__["_kq_next"]
        if not segment.on_coordinator:
            for holder, name in self.head_modules(owner):
                if name in holder:
                    setattr(holder, name, PrunedModule(name))


class PlainLoop(LayerLoop):
    """One mask for every layer, built from the first cache."""


class TypedMaskLoop(LayerLoop):
    """A full mask and a sliding-window mask, picked per layer by its
    type. ``sliding`` says whether layer ``i`` of ``trunk`` slides,
    ``window`` gives the trunk's window for the mask and ``cache_window``
    the owner's for the rotating cache, or None where the model makes a
    plain KV cache for a sliding layer."""

    def __init__(self, *trunk_classes, sliding, window, cache_window=None, **kw):
        super().__init__(*trunk_classes, **kw)
        self._sliding = sliding
        self._window = window
        self._cache_window = cache_window

    def kind(self, trunk, i):
        return SLIDING if self._sliding(trunk, i) else FULL

    def mask_kwargs(self, trunk, kind):
        if kind == SLIDING:
            return {"window_size": self._window(trunk)}
        return super().mask_kwargs(trunk, kind)

    def layer_cache(self, owner, trunk, i):
        from gmlx.cache.kv_cache import KVCache, RotatingKVCache

        if self._cache_window is not None and self._sliding(trunk, i):
            return RotatingKVCache(max_size=self._cache_window(owner))
        return KVCache()


_REGISTRY: dict[str, SegmentAdapter] = {}


def register(model_type: str, adapter: SegmentAdapter) -> None:
    if model_type in _REGISTRY:
        raise ValueError(f"{model_type} already has a cluster adapter")
    _REGISTRY[model_type] = adapter


def registered() -> dict[str, SegmentAdapter]:
    from . import families  # noqa: F401  (registers on import)

    return dict(_REGISTRY)


def adapter_for(model_type: str) -> SegmentAdapter | None:
    """The adapter of ``model_type``, or None when it is not split."""
    return registered().get(model_type)


def unsupported_reason(model_type: str) -> str:
    """Why ``model_type`` is not split: its UNSUPPORTED reason, or a
    generic line for a type the arch table does not know."""
    from .families import UNSUPPORTED

    return UNSUPPORTED.get(model_type, "no cluster adapter for this model type")
