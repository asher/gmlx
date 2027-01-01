"""LoRA student setup and adapter export, shared by ``gmlx train``, ``gmlx rl``,
and the distillation trainer.

The base stays a frozen K-quant GGUF: the tuner wraps each K-quant dense leaf
and (when ``expert_lora=True``) each supported ``SwitchGLU.down_proj`` expert
stack through ``gmlx.tune.kquant_lora``, and the extension's matmul ``vjp``
carries the gradient to the adapter, so the base holds no float copy and no
optimizer state. Trained factors are written as a llama.cpp GGUF adapter
through ``gmlx.load.adapter.save_lora_adapter`` and load back into the serving
path with ``--adapter``.
"""
from __future__ import annotations

import math
import os
from collections import Counter
from collections.abc import Iterable
from typing import Any

from gmlx.load.adapter import _gguf_py_names, adapter_tensor_names, save_lora_adapter

_A, _B = ".lora_a", ".lora_b"

# The dense projections of a decoder layer, the target set the distillation
# trainer adapts on every layer. ``gmlx train`` keeps mlx-lm's per-architecture
# defaults instead (``keys=None``).
LORA_KEYS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
             "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")

ALL_KEYS_SENTINEL = "all"

_CANONICAL_KEY_RANK = {k: i for i, k in enumerate(LORA_KEYS)}
_NON_ADAPTABLE_KEY_EXACT = frozenset(
    {
        "lm_head",
        "output",
        "output.weight",
        "embed_tokens",
        "token_embd",
        "token_embd.weight",
    }
)
_NON_ADAPTABLE_KEY_SUFFIXES = (
    ".lm_head",
    ".output",
    ".output.weight",
    ".embed_tokens",
    ".token_embd",
    ".token_embd.weight",
)


def validate_keys_arg(
    keys: Iterable[str] | None,
    *,
    flag: str = "--keys",
    allow_empty: bool = False,
) -> tuple[str, ...] | None:
    """Validate and normalize a target module key list.

    Accepts ``("all",)`` (or ``"all"``) to request architecture-aware dense
    linear discovery, and refuses mixing ``all`` with any other key.
    """
    if keys is None:
        return None
    if isinstance(keys, str):
        raw = [p.strip() for p in keys.split(",")]
    else:
        raw = []
        for item in keys:
            if not isinstance(item, str):
                raise ValueError(
                    f"{flag} entries must be strings, got {type(item).__name__}"
                )
            raw.append(item.strip())
    parts = tuple(p for p in raw if p)
    if not parts:
        if allow_empty:
            return ()
        raise ValueError(f"{flag} list must not be empty")
    if any(p == ALL_KEYS_SENTINEL for p in parts):
        if len(parts) > 1:
            raise ValueError(
                f"{flag} 'all' cannot be combined with other keys (got {list(parts)}); "
                f"pass '{flag} all' alone or list specific module paths"
            )
        return (ALL_KEYS_SENTINEL,)
    return parts


def is_all_keys(keys: Iterable[str] | None) -> bool:
    """Return True when ``keys`` is the ``('all',)`` auto-discovery sentinel."""
    if keys is None or isinstance(keys, str):
        return keys == ALL_KEYS_SENTINEL
    return tuple(keys) == (ALL_KEYS_SENTINEL,)


def _canonical_dense_key_order(keys: Iterable[str]) -> tuple[str, ...]:
    return tuple(
        sorted(
            set(keys),
            key=lambda k: (
                0 if k in _CANONICAL_KEY_RANK else 1,
                _CANONICAL_KEY_RANK.get(k, 0),
                k,
            ),
        )
    )


def discover_adaptable_dense_keys(
    model: Any,
    *,
    num_layers: int | None = None,
    base_arch: str | None = None,
    base_names: Any = None,
) -> tuple[str, ...]:
    """Discover all adaptable dense linear layer-relative paths on ``model``.

    Inspects decoder layers under ``model`` (or ``model.language_model``),
    excluding ``lm_head``, embeddings, norms, MoE switch/expert projections,
    sparse-attention indexers, private fused child slots, and MTP
    ``nextn_predict_layers``. Refuses target layers containing Planar INT8
    (``KQuantInt8Linear``) projections. When ``base_arch`` is provided,
    excludes loader-fused dense paths that :func:`adapter_tensor_names` (or
    gguf-py's map when ``base_names`` is ``None``) cannot map to a single
    base GGUF tensor. Returns paths in deterministic canonical order.
    """
    import mlx.nn as nn
    from mlx_kquant.nn import KQuantEmbedding, KQuantLinear

    from gmlx._vendor.mlx_lm.tuner.lora import LoRALinear
    from gmlx.load.modules import LoRAKQuantLinear
    from gmlx.load.planar_int8 import KQuantInt8Linear
    from gmlx.tune.kquant_lora import (
        KQuantLoRASwitchLinear,
        StackedLoRALinear,
        StackedLoRASwitchLinear,
    )
    from gmlx.tune.tiny_lora import TinyLoRALinear, VeRALinear

    layers = _layer_list(model)
    target_layers = (
        layers if num_layers is None else layers[-max(int(num_layers), 0) :]
    )
    switch_types = _all_switch_types() + (
        KQuantLoRASwitchLinear,
        StackedLoRASwitchLinear,
    )
    emb_types = (nn.Embedding, nn.QuantizedEmbedding, KQuantEmbedding)
    linear_types = (nn.Linear, nn.QuantizedLinear, KQuantLinear)
    lora_dense_types = (
        LoRALinear,
        StackedLoRALinear,
        VeRALinear,
        TinyLoRALinear,
        LoRAKQuantLinear,
    )

    found: set[str] = set()
    mods_by_key: dict[str, list[Any]] = {}
    saw_planar_int8 = False
    for layer in target_layers:
        skip_prefixes: list[str] = []
        for k, m in layer.named_modules():
            if not k:
                continue
            if any(k.startswith(p) for p in skip_prefixes):
                continue
            segs = k.split(".")
            if any(s.startswith("_") for s in segs):
                skip_prefixes.append(k + ".")
                continue
            if "nextn_predict_layers" in segs or "indexer" in segs:
                skip_prefixes.append(k + ".")
                continue
            if k in _NON_ADAPTABLE_KEY_EXACT or k.endswith(_NON_ADAPTABLE_KEY_SUFFIXES):
                skip_prefixes.append(k + ".")
                continue
            if isinstance(m, KQuantInt8Linear):
                saw_planar_int8 = True
                skip_prefixes.append(k + ".")
                continue
            if isinstance(m, switch_types) or isinstance(m, emb_types):
                skip_prefixes.append(k + ".")
                continue
            if isinstance(m, lora_dense_types):
                inner = getattr(m, "linear", None)
                if inner is None:
                    inner = getattr(m, "base", None)
                if isinstance(inner, linear_types):
                    found.add(k)
                    mods_by_key.setdefault(k, []).append(m)
                elif isinstance(inner, KQuantInt8Linear):
                    saw_planar_int8 = True
                skip_prefixes.append(k + ".")
                continue
            if isinstance(m, linear_types):
                found.add(k)
                mods_by_key.setdefault(k, []).append(m)
                skip_prefixes.append(k + ".")

    if saw_planar_int8:
        raise ValueError(
            "target layers contain Planar INT8 (KQuantInt8Linear) projections, "
            "which are not LoRA-adaptable; use a K-quant or float GGUF base "
            "with --keys all, or list explicit float module paths with --keys"
        )

    if found and base_arch is not None:
        root = getattr(model, "language_model", model)
        id_to_path = {id(mod): p for p, mod in root.named_modules()}
        paths_by_key: dict[str, list[str]] = {}
        all_paths: list[str] = []
        for k, mods in mods_by_key.items():
            k_paths = [
                id_to_path[id(mod)] for mod in mods if id(mod) in id_to_path
            ]
            if k_paths:
                paths_by_key[k] = k_paths
                all_paths.extend(k_paths)
        if all_paths:
            refused: dict[str, str] = {}
            if base_names is not None:
                _mapped, refused = adapter_tensor_names(
                    all_paths, base_arch=base_arch, base_names=base_names
                )
            else:
                try:
                    _mapped, refused = _gguf_py_names(
                        all_paths, base_arch=base_arch, n_layers=len(layers)
                    )
                except ValueError:
                    refused = {}
            if refused:
                found = {
                    k
                    for k in found
                    if not any(p in refused for p in paths_by_key.get(k, ()))
                }

    return _canonical_dense_key_order(found)


def resolve_dense_keys(
    model: Any,
    keys: Iterable[str] | None,
    *,
    num_layers: int | None = None,
    allow_empty: bool = False,
    base_arch: str | None = None,
    base_names: Any = None,
) -> tuple[str, ...] | None:
    """Resolve ``('all',)`` against ``model``; pass other key lists through."""
    if keys is None:
        return None
    norm = validate_keys_arg(keys, allow_empty=allow_empty)
    if is_all_keys(norm):
        discovered = discover_adaptable_dense_keys(
            model,
            num_layers=num_layers,
            base_arch=base_arch,
            base_names=base_names,
        )
        if not discovered:
            raise ValueError(
                "no adaptable dense linear modules found in the target layers "
                "for --keys all"
            )
        return discovered
    return norm


def lora_scale(
    rank: int,
    scale: float | None = None,
    alpha: float | None = None,
    *,
    rslora: bool = False,
) -> float:
    """The multiplier on the low-rank product: ``alpha / rank`` (or
    ``alpha / sqrt(rank)`` when ``rslora`` is True) when alpha is given, else
    ``scale`` as is (the GGUF adapter stores ``alpha = scale * rank``).
    Exactly one of ``scale`` and ``alpha`` must be given, and ``rslora``
    cannot be combined with raw ``scale``."""
    if rank < 1:
        raise ValueError(f"LoRA rank must be at least 1, got {rank}")
    if (alpha is None) == (scale is None):
        raise ValueError("give exactly one of scale and alpha")
    if rslora and scale is not None:
        raise ValueError("rslora cannot be combined with raw scale; pass alpha instead")
    if alpha is not None:
        a = float(alpha)
        if not (math.isfinite(a) and a > 0.0):
            raise ValueError(f"LoRA alpha must be finite and > 0, got {alpha}")
        return a / math.sqrt(rank) if rslora else a / float(rank)
    assert scale is not None
    s = float(scale)
    if not (math.isfinite(s) and s > 0.0):
        raise ValueError(f"LoRA scale must be finite and > 0, got {scale}")
    return s


def _layer_list(model):
    from gmlx.tune.checkpoint import layer_list
    return layer_list(model)


def _all_switch_types() -> tuple[type, ...]:
    from gmlx._vendor.mlx_lm.models.switch_layers import (
        QuantizedSwitchLinear,
        SwitchLinear,
    )
    from gmlx._vendor.mlx_vlm.models import switch_layers as vlm_sl
    from mlx_kquant.nn import KQuantSwitchLinear

    from gmlx.load.modules import KQuantInt8SwitchLinear, NativeFPSwitchLinear

    return (
        KQuantSwitchLinear,
        SwitchLinear,
        QuantizedSwitchLinear,
        vlm_sl.SwitchLinear,
        vlm_sl.QuantizedSwitchLinear,
        NativeFPSwitchLinear,
        KQuantInt8SwitchLinear,
    )


def _supported_expert_leaf_types() -> tuple[type, ...]:
    from gmlx._vendor.mlx_lm.models.switch_layers import (
        QuantizedSwitchLinear,
        SwitchLinear,
    )
    from gmlx._vendor.mlx_vlm.models import switch_layers as vlm_sl
    from mlx_kquant.nn import KQuantSwitchLinear

    return (
        KQuantSwitchLinear,
        SwitchLinear,
        QuantizedSwitchLinear,
        vlm_sl.SwitchLinear,
        vlm_sl.QuantizedSwitchLinear,
    )


def validate_expert_down_target(
    by_root: dict[str, Any], path: str
) -> tuple[Any, Any]:
    """Validate that ``path`` is a supported ``SwitchGLU.down_proj`` expert leaf.

    Returns ``(container, leaf)`` and clears any shared-expert fold stamp on
    ``container``. Refuses ``NativeFPSwitchLinear`` (gpt-oss),
    ``KQuantInt8SwitchLinear`` (planar_int8), non-``SwitchGLU`` containers
    (``SwitchMLP`` / ``fc2``), non-``down_proj`` leaves, and blocked wrappers.
    """
    from gmlx.load.modules import (
        KQuantInt8SwitchLinear,
        NativeFPSwitchLinear,
        _lora_container_blocked,
        _release_stores,
        switch_layer_types,
    )

    leaf = by_root.get(path)
    if leaf is None:
        raise ValueError(
            f"expert LoRA target {path!r} has no matching module in the model"
        )
    if isinstance(leaf, NativeFPSwitchLinear):
        raise ValueError(
            f"expert LoRA does not support gpt-oss NativeFPSwitchLinear ({path!r})"
        )
    if isinstance(leaf, KQuantInt8SwitchLinear):
        raise ValueError(
            f"expert LoRA does not support planar_int8 KQuantInt8SwitchLinear ({path!r})"
        )
    if not isinstance(leaf, _supported_expert_leaf_types()):
        raise ValueError(
            f"expert LoRA target {path!r} is a {type(leaf).__name__}, not a "
            "supported expert SwitchLinear"
        )
    cpath, _, proj = path.rpartition(".")
    if proj != "down_proj":
        raise ValueError(
            f"expert LoRA only supports SwitchGLU down_proj targets (got {path!r})"
        )
    _lin_types, glu_types = switch_layer_types()
    container = by_root.get(cpath)
    if container is None or not isinstance(container, glu_types):
        owner_name = type(container).__name__ if container is not None else "None"
        raise ValueError(
            f"expert LoRA only supports SwitchGLU down_proj experts "
            f"({path!r} is owned by {owner_name})"
        )
    parent = by_root.get(cpath.rpartition(".")[0])
    blocked = (
        _lora_container_blocked(container, parent)
        if parent is not None
        else _lora_container_blocked(container)
    )
    if blocked:
        raise ValueError(
            f"expert LoRA cannot adapt {path!r}: owner runs through {blocked}"
        )
    _release_stores(by_root, [path])
    if getattr(container, "_kq_shexp_mod", None) is not None:
        object.__setattr__(container, "_kq_shexp_mod", None)
    return container, leaf


def collect_expert_down_targets(
    root: Any, target_layers: Iterable[Any]
) -> list[tuple[str, Any, Any]]:
    """Find and validate all ``SwitchGLU.down_proj`` leaves in ``target_layers``.

    Raises ``ValueError`` loudly if ``target_layers`` contains refused expert
    types (``NativeFPSwitchLinear``, ``KQuantInt8SwitchLinear``, or
    non-``SwitchGLU`` ``SwitchMLP`` / ``fc2`` containers) or blocked wrappers.
    Returns ``[(root_path, container, down_leaf), ...]`` in deterministic order.
    """
    from gmlx.load.modules import (
        KQuantInt8SwitchLinear,
        NativeFPSwitchLinear,
        switch_layer_types,
        switch_mlp_types,
    )

    by_root = dict(root.named_modules())
    id_to_path = {id(m): p for p, m in by_root.items()}
    _lin_types, glu_types = switch_layer_types()
    mlp_types = switch_mlp_types()
    seen: set[str] = set()
    targets: list[tuple[str, Any, Any]] = []

    for layer in target_layers:
        for _k, mod in layer.named_modules():
            rp = id_to_path.get(id(mod))
            if rp is None:
                continue
            if isinstance(mod, NativeFPSwitchLinear):
                raise ValueError(
                    f"expert LoRA does not support gpt-oss NativeFPSwitchLinear ({rp!r})"
                )
            if isinstance(mod, KQuantInt8SwitchLinear):
                raise ValueError(
                    f"expert LoRA does not support planar_int8 KQuantInt8SwitchLinear ({rp!r})"
                )
            if isinstance(mod, mlp_types):
                raise ValueError(
                    f"expert LoRA only supports SwitchGLU down_proj experts "
                    f"({rp!r} is a {type(mod).__name__} with fc2)"
                )
        for _k, mod in layer.named_modules():
            if not isinstance(mod, glu_types):
                continue
            down = getattr(mod, "down_proj", None)
            if down is None:
                continue
            dp = id_to_path.get(id(down))
            if dp is None or dp in seen:
                continue
            seen.add(dp)
            container, leaf = validate_expert_down_target(by_root, dp)
            targets.append((dp, container, leaf))

    return targets


def prepare_lora_student(model, *, rank: int = 8, scale: float | None = 20.0,
                         dropout: float = 0.0, num_layers: int | None = None,
                         keys: Iterable[str] | None = None,
                         alpha: float | None = None,
                         rslora: bool = False,
                         expert_lora: bool = False,
                         expert_rank: int | None = None,
                         expert_scale: float | None = None) -> int:
    """Adapt ``model`` in place: LoRA on the top ``num_layers`` decoder
    layers (every layer when None) at the module paths in ``keys``
    (mlx-lm's per-architecture defaults when None), the base frozen and the
    adapter factors trainable. Works on a gmlx K-quant base and on an MLX
    float checkpoint. An expert stack (a switch layer) named by the keys
    is excluded before wrapping dense leaves when ``expert_lora`` is False,
    so no throwaway float ``SwitchLinear`` graph is allocated. When
    ``expert_lora`` is True, supported ``SwitchGLU.down_proj`` leaves in
    the target layers are wrapped with ``KQuantLoRASwitchLinear`` while
    ``gate_proj`` and ``up_proj`` switch leaves stay unwrapped. Returns the
    number of adapted modules."""
    import mlx.nn as nn
    from gmlx._vendor.mlx_lm.tuner.lora import (
        LoRAEmbedding,
        LoRALinear,
        LoRASwitchLinear,
    )
    from mlx.utils import tree_unflatten

    from gmlx.load.modules import clear_lora_lut_caches
    from gmlx.tune.kquant_lora import (
        KQuantLoRASwitchLinear,
        is_kquant,
        lora_from_kquant,
    )

    multiplier = lora_scale(rank, scale, alpha, rslora=rslora)
    clear_lora_lut_caches(model)
    layers = _layer_list(model)
    switch_types = _all_switch_types()
    dense_types = (
        nn.Linear,
        nn.QuantizedLinear,
        nn.Embedding,
        nn.QuantizedEmbedding,
    )

    def _to_lora(layer):
        if is_kquant(layer):
            return lora_from_kquant(layer, r=rank, scale=multiplier, dropout=dropout)
        if hasattr(layer, "to_lora"):
            return layer.to_lora(r=rank, scale=multiplier, dropout=dropout)
        if isinstance(layer, (nn.Linear, nn.QuantizedLinear)):
            return LoRALinear.from_base(layer, r=rank, scale=multiplier, dropout=dropout)  # pyright: ignore[reportArgumentType]
        if isinstance(layer, (nn.Embedding, nn.QuantizedEmbedding)):
            return LoRAEmbedding.from_base(layer, r=rank, scale=multiplier, dropout=dropout)  # pyright: ignore[reportArgumentType]
        raise ValueError(f"Can't convert layer of type {type(layer).__name__} to LoRA")

    target_layers = (
        layers if num_layers is None else layers[-max(int(num_layers), 0) :]
    )

    expert_targets: list[tuple[str, Any, Any]] = []
    if expert_lora:
        root = getattr(model, "language_model", model)
        expert_targets = collect_expert_down_targets(root, target_layers)
        if not expert_targets:
            raise ValueError(
                "--expert-lora requires a MoE model; no routed expert stacks "
                "were found in the target layers"
            )

    if keys is None:
        key_set: set[str] = set()

        def collect_dense(p, m):
            if isinstance(m, switch_types):
                return
            if hasattr(m, "to_lora") or isinstance(m, dense_types) or is_kquant(m):
                key_set.add(p)

        for layer in layers:
            layer.apply_to_modules(collect_dense)
    else:
        resolved = resolve_dense_keys(
            model, keys, num_layers=num_layers, allow_empty=True
        )
        key_set = set(resolved or ())

    if key_set:
        for layer in target_layers:
            updates = [
                (k, _to_lora(m))
                for k, m in layer.named_modules()
                if k in key_set and not isinstance(m, switch_types)
            ]
            if updates:
                layer.update_modules(tree_unflatten(updates))
        top_updates = [
            (k, _to_lora(m))
            for k, m in model.named_modules()
            if k in key_set and not isinstance(m, switch_types)
        ]
        if top_updates:
            model.update_modules(tree_unflatten(top_updates))

    if expert_targets:
        e_rank = int(rank if expert_rank is None else expert_rank)
        if e_rank < 1:
            raise ValueError(f"expert_rank must be >= 1, got {e_rank}")
        e_scale = float(multiplier if expert_scale is None else expert_scale)
        if not (math.isfinite(e_scale) and e_scale > 0.0):
            raise ValueError(f"expert_scale must be finite and > 0, got {e_scale}")
        for _dp, container, down in expert_targets:
            container.down_proj = KQuantLoRASwitchLinear.from_base(
                down, r=e_rank, scale=e_scale, dropout=dropout
            )

    for path, m in list(model.named_modules()):
        if isinstance(m, LoRASwitchLinear):
            _set_module(model, path, m.linear)
    model.freeze()
    count = 0

    def unfreeze(_k, m):
        nonlocal count
        if isinstance(m, (LoRALinear, KQuantLoRASwitchLinear)):
            m.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
            count += 1

    model.apply_to_modules(unfreeze)
    clear_lora_lut_caches(model)
    return count


def _set_module(root, path: str, module) -> None:
    """Replace the module at a dotted ``path`` under ``root`` (list
    entries by index)."""
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent[int(part)] if isinstance(parent, list) else getattr(parent, part)
    last = parts[-1]
    if isinstance(parent, list):
        parent[int(last)] = module
    else:
        setattr(parent, last, module)


def _selected(path: str, keys: Iterable[str] | None) -> bool:
    if keys is None:
        return True
    return any(path == k or path.endswith("." + k) for k in keys)


def lora_modules_with_meta(
    model,
    keys: Iterable[str] | None = None,
    *,
    export_delta_only: bool = False,
) -> list:
    """Trained (and, in Stacked Mode combined export, frozen SFT) LoRA factors
    with per-module ``(rank, scale)`` metadata, as
    ``(module_path, a, b, rank, scale)`` sorted by path in GGUF orientation.

    Dispatches on module instances so 3D expert wrappers with ``in == r``
    cannot mis-transpose."""
    from gmlx._vendor.mlx_lm.tuner.lora import LoRALinear, LoRASwitchLinear
    from gmlx.load.modules import LoRAKQuantEmbedding, LoRAKQuantLinear
    from gmlx.tune.kquant_lora import (
        KQuantLoRASwitchLinear,
        StackedLoRALinear,
        StackedLoRASwitchLinear,
    )

    out = []
    seen_paths: set[str] = set()
    for mp, mod in sorted(model.named_modules()):
        if not mp or mp in seen_paths or not _selected(mp, keys):
            continue
        if isinstance(
            mod,
            (KQuantLoRASwitchLinear, StackedLoRALinear, StackedLoRASwitchLinear),
        ):
            pair = mod.to_gguf_pair(export_delta_only=export_delta_only)
            if pair is not None:
                a, b, r_t, s_t = pair
                out.append((mp, a, b, int(r_t), float(s_t)))
                seen_paths.add(mp)
        elif isinstance(mod, LoRALinear):
            a = mod.lora_a
            b = mod.lora_b
            out.append((mp, a.T, b.T, int(a.shape[1]), float(mod.scale)))
            seen_paths.add(mp)
        elif isinstance(mod, LoRASwitchLinear):
            # Vendored LoRASwitchLinear stores (E, r, in) / (E, out, r) directly.
            a = mod.lora_a
            b = mod.lora_b
            out.append((mp, a, b, int(a.shape[1]), float(mod.scale)))
            seen_paths.add(mp)
        elif (
            hasattr(mod, "to_gguf_pair")
            and not isinstance(mod, (LoRAKQuantLinear, LoRAKQuantEmbedding))
        ):
            pair = mod.to_gguf_pair(export_delta_only=export_delta_only)
            if pair is not None:
                a, b, r_t, s_t = pair
                out.append((mp, a, b, int(r_t), float(s_t)))
                seen_paths.add(mp)
        elif (
            hasattr(mod, "lora_a")
            and hasattr(mod, "lora_b")
            and not isinstance(mod, (LoRAKQuantLinear, LoRAKQuantEmbedding))
        ):
            a = mod.lora_a
            b = mod.lora_b
            if a.ndim != 2 or b.ndim != 2:
                raise ValueError(
                    f"the LoRA factors of {mp} have {a.ndim} and {b.ndim} axes; "
                    "wrap 3D expert layers in KQuantLoRASwitchLinear or StackedLoRASwitchLinear"
                )
            out.append((mp, a.T, b.T, int(a.shape[1]), float(getattr(mod, "scale", 1.0))))
            seen_paths.add(mp)
    return out


def lora_modules_to_gguf(
    model,
    keys: Iterable[str] | None = None,
    *,
    export_delta_only: bool = False,
) -> list:
    """Trained LoRA factors from an adapted model, in GGUF/PEFT orientation,
    as ``(module_path, a, b)`` sorted by path.

    Dense modules export ``a (rank, in)`` and ``b (out, rank)``. 3D expert
    modules export ``a (E, rank, in)`` and ``b (E, out, rank)``."""
    return [
        (mp, a, b)
        for mp, a, b, _r, _s in lora_modules_with_meta(
            model, keys, export_delta_only=export_delta_only
        )
    ]


def adapter_refusals(model, *, base_arch: str, base_names=None,
                     keys: Iterable[str] | None = None,
                     export_delta_only: bool = False) -> dict:
    """The adapted modules :func:`save_trained_adapter` could not write,
    as path -> reason, empty when the export will succeed. The trainers
    call it before the first step, so a run whose adapter cannot be written
    stops before it trains."""
    paths = [
        mp
        for mp, _a, _b in lora_modules_to_gguf(
            getattr(model, "language_model", model),
            keys,
            export_delta_only=export_delta_only,
        )
    ]
    if base_names is not None:
        return adapter_tensor_names(paths, base_arch=base_arch, base_names=base_names)[1]
    return _gguf_py_names(
        paths, base_arch=base_arch, n_layers=len(_layer_list(model))
    )[1]


def _pad_merged_siblings(
    meta_mods: list,
    *,
    base_arch: str,
    base_names: Any,
) -> list:
    """Zero-pad sibling parts of any merged GGUF tensor whose ranks differ
    (for example, Stacked Mode combined export where one part was RL-adapted
    to ``r_sft + r_rl`` and its sibling stayed SFT-only at ``r_sft``)."""
    import mlx.core as mx

    if base_names is None or not meta_mods:
        return meta_mods
    paths = [mp for mp, *_ in meta_mods]
    names, _ = adapter_tensor_names(paths, base_arch=base_arch, base_names=base_names)
    by_tensor: dict[str, list[int]] = {}
    for idx, (mp, *_rest) in enumerate(meta_mods):
        target = names.get(mp)
        if target is not None and target.rows:
            by_tensor.setdefault(target.tensor, []).append(idx)

    padded = list(meta_mods)
    for idxs in by_tensor.values():
        if len(idxs) < 2:
            continue
        r_max = max(int(padded[i][3]) for i in idxs)
        for i in idxs:
            mp, a, b, r_t, s_t = padded[i]
            if r_t < r_max:
                pad_r = r_max - r_t
                a_f = a.astype(mx.float32)
                b_f = b.astype(mx.float32)
                a_p = mx.concatenate(
                    [a_f, mx.zeros((pad_r, int(a_f.shape[1])), dtype=mx.float32)],
                    axis=0,
                )
                b_p = mx.concatenate(
                    [b_f, mx.zeros((int(b_f.shape[0]), pad_r), dtype=mx.float32)],
                    axis=1,
                )
                padded[i] = (mp, a_p, b_p, r_max, s_t)
    return padded


def save_trained_adapter(model, config, *, base_arch: str, out_path: str,
                         scale: float | None = None, rank: int | None = None,
                         keys: Iterable[str] | None = None,
                         base_names=None,
                         export_delta_only: bool = False) -> int:
    """Write a model's trained LoRA layers as a llama.cpp GGUF adapter.
    When every module shares one ``(rank, scale)`` and ``scale`` is given,
    ``alpha`` is stored as ``scale * rank`` with no factor rescaling. When
    modules differ in rank or ``scale * rank`` (or ``scale`` is None), the
    modal ``(rank, scale)`` sets ``alpha_file`` and each tensor's ``b`` is
    rescaled by ``(s_t * r_t) / alpha_file``. Supports both 2D dense and 3D
    expert pairs, and zero-pads unequal-rank merged-pair siblings before
    export. A multimodal wrapper is read at its ``language_model``, so module
    paths match the text base. Returns the module count."""
    import mlx.core as mx

    meta_mods = lora_modules_with_meta(
        getattr(model, "language_model", model),
        keys,
        export_delta_only=export_delta_only,
    )
    if not meta_mods:
        raise ValueError("model has no trained LoRA layers to save")
    meta_mods = _pad_merged_siblings(
        meta_mods, base_arch=base_arch, base_names=base_names
    )
    distinct_rs = {(r_t, s_t) for _mp, _a, _b, r_t, s_t in meta_mods}
    distinct_ranks = {r_t for _mp, _a, _b, r_t, _s in meta_mods}
    if rank is not None:
        if len(distinct_ranks) > 1:
            raise ValueError(
                f"rank {rank} cannot match mixed-rank adapter with ranks "
                f"{sorted(distinct_ranks)}"
            )
        trained = next(iter(distinct_ranks))
        if int(rank) != trained:
            raise ValueError(f"rank {rank} differs from the trained factors' rank {trained}")

    if len(distinct_rs) == 1 and scale is not None:
        trained = meta_mods[0][3]
        alpha_file = float(scale) * int(trained)
        modules = [(mp, a, b) for mp, a, b, _r, _s in meta_mods]
    else:
        counts = Counter((r_t, s_t) for _mp, _a, _b, r_t, s_t in meta_mods)
        first_path: dict[tuple[int, float], str] = {}
        for mp, _a, _b, r_t, s_t in meta_mods:
            first_path.setdefault((r_t, s_t), mp)
        r_ref, s_ref = min(
            counts,
            key=lambda rs: (-counts[rs], rs[0], first_path[rs]),
        )
        alpha_file = float(s_ref) * float(r_ref)
        if not (math.isfinite(alpha_file) and alpha_file > 0.0):
            raise ValueError(
                f"exported adapter alpha must be finite and > 0, got {alpha_file}"
            )
        modules = []
        for mp, a, b, r_t, s_t in meta_mods:
            factor = (float(s_t) * float(r_t)) / alpha_file
            b_exp = b if math.isclose(factor, 1.0, rel_tol=0.0, abs_tol=1e-12) else b.astype(mx.float32) * factor
            modules.append((mp, a, b_exp))

    cfg = config.get("text_config", config)
    n_head = cfg["num_attention_heads"]
    n_head_kv = cfg.get("num_key_value_heads", n_head)
    n_layers = cfg["num_hidden_layers"]
    # written beside the final name and moved into place, so a failure
    # mid-write leaves no adapter a loader could read
    tmp = out_path + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    try:
        n = save_lora_adapter(
            tmp, modules, alpha=alpha_file, base_arch=base_arch,
            n_head=n_head, n_head_kv=n_head_kv, n_layers=n_layers, base_names=base_names)
        fd = os.open(tmp, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, out_path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return n


def resolve_model_arg(base: str, config: str | None = None) -> tuple[str, str | None, str | None]:
    """Resolve a ``model`` argument the way ``run`` and ``chat`` do: a bare
    name that is not a path on disk and does not end in ``.gguf`` is a
    server-config model id or alias (including discovered models and
    ``@profile`` suffixes). Returns ``(path, note, error)``: the path to use,
    a note about the resolution for the log (or None), and an error message
    when the config could not be read (or None)."""
    raw = os.fspath(base)
    if (os.path.exists(os.path.expanduser(raw))
            or "/" in raw or os.sep in raw
            or raw.lower().endswith(".gguf")):
        return raw, None, None
    import gmlx.config as cfgmod
    from gmlx.load.discovery import fill_families, merge_discovered
    try:
        cfg, cfg_path = cfgmod.load_cli_config(config)
        if cfg is None:
            return raw, None, None
        if raw.split("@", 1)[0] not in cfg.models and raw not in cfg.aliases:
            merge_discovered(cfg)
        fill_families(cfg)
        rm = cfgmod.resolve_cli_model(raw, cfg)
    except cfgmod.ConfigError as e:
        return raw, None, str(e)
    if rm is None:
        return raw, None, None
    return rm.path, f"'{raw}' -> {rm.path}  (from {cfg_path})", None


def probe_writable(path: str) -> str | None:
    """Prove a file can be written at ``path``. Returns the OS error
    message, or None when writable. The folders the probe makes on the way
    are removed again, so a run refused later leaves none behind, and the
    writer makes them when it writes. A path that names a directory is
    refused, since the file's own write would fail only after the run."""
    if os.path.isdir(path) or path.endswith(os.sep):
        return "it is a directory"
    made = []
    d = os.path.abspath(os.path.dirname(path) or ".")
    while not os.path.exists(d) and os.path.dirname(d) != d:
        made.append(d)
        d = os.path.dirname(d)
    err = None
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        probe = path + ".probe"
        with open(probe, "wb"):
            pass
        os.remove(probe)
    except OSError as e:
        err = str(e)
    for d in made:
        try:
            os.rmdir(d)
        except OSError:
            break
    return err
