"""LoRA student setup and adapter export, shared by ``gmlx train`` and the
distillation trainer.

The base stays a frozen K-quant GGUF: the vendored tuner wraps each
K-quant leaf through gmlx.tune.kquant_lora, and the extension's matmul
``vjp`` carries the gradient to the adapter, so the base holds no float
copy and no optimizer state. Trained factors are written as a llama.cpp GGUF adapter
through ``gmlx.load.adapter.save_lora_adapter`` and load back into the
serving path with ``--adapter``.
"""
from __future__ import annotations

import math
import os
from collections import Counter
from collections.abc import Iterable

from gmlx.load.adapter import adapter_tensor_names, save_lora_adapter

_A, _B = ".lora_a", ".lora_b"

# The dense projections of a decoder layer, the target set the distillation
# trainer adapts on every layer. ``gmlx train`` keeps mlx-lm's per-architecture
# defaults instead (``keys=None``).
LORA_KEYS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
             "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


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


def prepare_lora_student(model, *, rank: int = 8, scale: float | None = 20.0,
                         dropout: float = 0.0, num_layers: int | None = None,
                         keys: Iterable[str] | None = None,
                         alpha: float | None = None,
                         expert_lora: bool = False) -> int:
    """Adapt ``model`` in place: LoRA on the top ``num_layers`` decoder
    layers (every layer when None) at the module paths in ``keys``
    (mlx-lm's per-architecture defaults when None), the base frozen and the
    adapter factors trainable. Works on a gmlx K-quant base and on an MLX
    float checkpoint. An expert stack (a switch layer) named by the keys
    is excluded before calling ``linear_to_lora_layers`` when
    ``expert_lora`` is False, so no throwaway float ``SwitchLinear`` graph
    is allocated. A row-fused projection pair is split back into its
    members first, since the forward would call the fused module in place
    of an adapted member. Returns the number of adapted modules."""
    import mlx.nn as nn
    from gmlx._vendor.mlx_lm.models.switch_layers import (
        QuantizedSwitchLinear,
        SwitchLinear,
    )
    from gmlx._vendor.mlx_lm.tuner.lora import (
        LoRAEmbedding,
        LoRALinear,
        LoRASwitchLinear,
    )
    from mlx.utils import tree_unflatten
    from mlx_kquant.nn import KQuantSwitchLinear

    from gmlx.load.modules import drop_fused_children
    from gmlx.tune.kquant_lora import is_kquant, lora_from_kquant

    if expert_lora:
        raise ValueError("expert_lora is not supported yet")

    multiplier = lora_scale(rank, scale, alpha)
    drop_fused_children(model)
    layers = _layer_list(model)
    switch_types = (KQuantSwitchLinear, SwitchLinear, QuantizedSwitchLinear)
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
        key_set = set(keys)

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

    for path, m in list(model.named_modules()):
        if isinstance(m, LoRASwitchLinear):
            _set_module(model, path, m.linear)
    model.freeze()
    count = 0

    def unfreeze(_k, m):
        nonlocal count
        if isinstance(m, LoRALinear):
            m.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
            count += 1

    model.apply_to_modules(unfreeze)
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


def lora_modules_with_meta(model, keys: Iterable[str] | None = None) -> list:
    """Trained LoRA factors with per-module ``(rank, scale)`` metadata, as
    ``(module_path, a, b, rank, scale)`` sorted by path in GGUF orientation."""
    from mlx.utils import tree_flatten

    params = dict(tree_flatten(model.trainable_parameters()))
    a_by, b_by = {}, {}
    for key, arr in params.items():
        if key.endswith(_A):
            a_by[key[: -len(_A)]] = arr
        elif key.endswith(_B):
            b_by[key[: -len(_B)]] = arr
    mod_by_path = dict(model.named_modules())
    paths = sorted(mp for mp in set(a_by) & set(b_by) if _selected(mp, keys))
    out = []
    for mp in paths:
        a, b = a_by[mp], b_by[mp]
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError(
                f"the LoRA factors of {mp} have {a.ndim} and {b.ndim} axes, a GGUF "
                "adapter holds matrices only (stacked expert factors cannot be exported)"
            )
        mod = mod_by_path.get(mp)
        scale_t = float(getattr(mod, "scale", 1.0))
        out.append((mp, a.T, b.T, int(a.shape[1]), scale_t))
    return out


def lora_modules_to_gguf(model, keys: Iterable[str] | None = None) -> list:
    """Trained LoRA factors from an mlx-lm-adapted model, in GGUF/PEFT
    orientation, as ``(module_path, a, b)`` sorted by path.

    mlx-lm's ``LoRALinear`` stores ``lora_a`` ``(in, rank)`` and ``lora_b``
    ``(rank, out)`` with forward ``z = (x @ lora_a) @ lora_b``; the GGUF
    format is ``a = lora_a.T`` ``(rank, in)`` and ``b = lora_b.T``
    ``(out, rank)``, so the loader's ``(x @ a.T) @ b.T`` reproduces the
    delta exactly. ``keys`` keeps only the module paths ending in one of
    the given dotted suffixes, which is how a MoE student's expert stacks
    stay out of an adapter meant for its dense projections."""
    return [(mp, a, b) for mp, a, b, _r, _s in lora_modules_with_meta(model, keys)]


def adapter_refusals(model, *, base_arch: str, base_names,
                     keys: Iterable[str] | None = None) -> dict:
    """The adapted modules :func:`save_trained_adapter` could not write,
    as path -> reason, empty when the export will succeed. The trainers
    call it before the first step, so a run whose adapter cannot be written
    stops before it trains."""
    paths = [mp for mp, _a, _b in lora_modules_to_gguf(getattr(model, "language_model", model), keys)]
    return adapter_tensor_names(paths, base_arch=base_arch, base_names=base_names)[1]


def save_trained_adapter(model, config, *, base_arch: str, out_path: str,
                         scale: float | None = None, rank: int | None = None,
                         keys: Iterable[str] | None = None,
                         base_names=None) -> int:
    """Write a model's trained LoRA layers as a llama.cpp GGUF adapter.
    When every module shares one ``(rank, scale)`` and ``scale`` is given,
    ``alpha`` is stored as ``scale * rank`` with no factor rescaling. When
    modules differ in rank or ``scale * rank`` (or ``scale`` is None), the
    modal ``(rank, scale)`` sets ``alpha_file`` and each tensor's ``b`` is
    rescaled by ``(s_t * r_t) / alpha_file``. A multimodal wrapper is read
    at its ``language_model``, so module paths match the text base.
    Returns the module count."""
    import mlx.core as mx

    meta_mods = lora_modules_with_meta(getattr(model, "language_model", model), keys)
    if not meta_mods:
        raise ValueError("model has no trained LoRA layers to save")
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
    server-config model id or alias. Returns ``(path, note, error)``: the
    path to use, a note about the resolution for the log (or None), and an
    error message when the config could not be read (or None)."""
    if (os.path.exists(os.path.expanduser(base))
            or "/" in base or os.sep in base
            or base.lower().endswith(".gguf")):
        return base, None, None
    import gmlx.config as cfgmod
    try:
        cfg, cfg_path = cfgmod.load_cli_config(config)
        rm = cfgmod.resolve_cli_model(base, cfg) if cfg is not None else None
    except cfgmod.ConfigError as e:
        return base, None, str(e)
    if rm is None:
        return base, None, None
    return rm.path, f"'{base}' -> {rm.path}  (from {cfg_path})", None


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
