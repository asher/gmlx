"""Unified Continue/Superset SFT ``--init-adapter`` setup for RL training.

Loads an existing GGUF LoRA adapter through :func:`gmlx.load.adapter.load_lora_adapter`,
unstacks merged shared-input pairs (``ssm_beta_alpha``, ``attn_qkv_gate``) with
rank invariance, wraps the union of SFT and requested RL dense linear targets,
and captures immutable float32 reference factors so ``sess.reference()`` matches
the initial SFT policy exactly without keeping a second model copy in memory.
"""

from __future__ import annotations

import math
import os
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten

from gmlx.load import loadlog
from gmlx.load.adapter import (
    LoraModule,
    _config_as_dict,
    _fold_loop,
    _split_merged,
    _text_root,
    _visit_loop,
    load_lora_adapter,
)
from gmlx.load.transforms import qk_permute_wire
from gmlx.tune.checkpoint import layer_list
from gmlx.tune.kquant_lora import is_kquant, lora_from_kquant
from gmlx.tune.lora import _set_module, lora_scale

_FORBIDDEN_HEAD_KEYS = frozenset({"lm_head", "output.weight"})


@dataclass
class ResolvedInitAdapter:
    ref_factors: dict[str, tuple[mx.array, mx.array, float]]
    n_modules: int
    n_sft_modules: int
    modal_rank: int
    modal_scale: float
    adapter_identity: dict[str, Any]


def _is_all_zero(arr: mx.array) -> bool:
    return bool(mx.all(arr == 0).item())


def _is_forbidden_head(path: str) -> bool:
    return (
        path in _FORBIDDEN_HEAD_KEYS
        or path.endswith(".lm_head")
        or path.endswith(".output.weight")
    )


def _scale_pair(
    b_block: mx.array, lm_scale: float, *, k: int, alpha: float
) -> tuple[mx.array, float]:
    if alpha != 0.0:
        return b_block.astype(mx.float32) / float(k), float(k) * float(lm_scale)
    return b_block.astype(mx.float32), float(lm_scale)


def unstack_merged_pair(
    p0: str,
    p1: str,
    lm0: LoraModule,
    lm1: LoraModule,
    *,
    alpha: float,
    r_modal: int | None,
) -> tuple[dict[str, tuple[mx.array, mx.array, int, float]], dict[str, int]]:
    """Unstack a split shared-input LoRA pair into per-module factors.

    Returns ``(active_entries, untrained_sibling_ranks)`` where each active
    entry maps ``module_path -> (a, b, rank, scale)`` in GGUF orientation
    (``a`` is ``(rank, in)``, ``b`` is ``(out, rank)``).
    """
    a = lm0.a.astype(mx.float32)
    b0 = lm0.b.astype(mx.float32)
    b1 = lm1.b.astype(mx.float32)
    r_total = int(a.shape[0])
    z0 = _is_all_zero(b0)
    z1 = _is_all_zero(b1)

    active: dict[str, tuple[mx.array, mx.array, int, float]] = {}
    untrained_ranks: dict[str, int] = {}

    if z0 and z1:
        if r_total % 2 == 0 and (r_modal is None or r_total == 2 * r_modal):
            r = r_total // 2
            b0_s, s0 = _scale_pair(b0[:, :r], lm0.scale, k=2, alpha=alpha)
            b1_s, s1 = _scale_pair(b1[:, r:], lm1.scale, k=2, alpha=alpha)
            active[p0] = (a[:r], b0_s, r, s0)
            active[p1] = (a[r:], b1_s, r, s1)
        else:
            b0_s, s0 = _scale_pair(b0, lm0.scale, k=1, alpha=alpha)
            b1_s, s1 = _scale_pair(b1, lm1.scale, k=1, alpha=alpha)
            active[p0] = (a, b0_s, r_total, s0)
            active[p1] = (a, b1_s, r_total, s1)
        return active, untrained_ranks

    if (
        r_total % 2 == 0
        and _is_all_zero(b0[:, r_total // 2 :])
        and _is_all_zero(b1[:, : r_total // 2])
    ):
        r = r_total // 2
        b0_s, s0 = _scale_pair(b0[:, :r], lm0.scale, k=2, alpha=alpha)
        b1_s, s1 = _scale_pair(b1[:, r:], lm1.scale, k=2, alpha=alpha)
        active[p0] = (a[:r], b0_s, r, s0)
        active[p1] = (a[r:], b1_s, r, s1)
        return active, untrained_ranks

    if z0 != z1:
        if z0:
            b1_s, s1 = _scale_pair(b1, lm1.scale, k=1, alpha=alpha)
            active[p1] = (a, b1_s, r_total, s1)
            untrained_ranks[p0] = r_total
        else:
            b0_s, s0 = _scale_pair(b0, lm0.scale, k=1, alpha=alpha)
            active[p0] = (a, b0_s, r_total, s0)
            untrained_ranks[p1] = r_total
        return active, untrained_ranks

    b0_s, s0 = _scale_pair(b0, lm0.scale, k=1, alpha=alpha)
    b1_s, s1 = _scale_pair(b1, lm1.scale, k=1, alpha=alpha)
    active[p0] = (a, b0_s, r_total, s0)
    active[p1] = (a, b1_s, r_total, s1)
    return active, untrained_ranks


def _is_wrappable_dense(mod: Any, switch_types: tuple[type, ...]) -> bool:
    from mlx_kquant.nn import KQuantEmbedding, KQuantLinear

    if isinstance(mod, switch_types) or isinstance(
        mod, (nn.Embedding, nn.QuantizedEmbedding, KQuantEmbedding)
    ):
        return False
    return (
        isinstance(mod, (KQuantLinear, nn.Linear, nn.QuantizedLinear))
        or hasattr(mod, "to_lora")
    )


def _to_lora_linear(layer: Any, *, rank: int, scale: float, dropout: float) -> Any:
    from gmlx._vendor.mlx_lm.tuner.lora import LoRALinear

    if is_kquant(layer):
        return lora_from_kquant(layer, r=rank, scale=scale, dropout=dropout)
    if hasattr(layer, "to_lora"):
        return layer.to_lora(r=rank, scale=scale, dropout=dropout)
    if isinstance(layer, (nn.Linear, nn.QuantizedLinear)):
        return LoRALinear.from_base(layer, r=rank, scale=scale, dropout=dropout)  # pyright: ignore[reportArgumentType]
    raise ValueError(
        f"cannot wrap module of type {type(layer).__name__} as a dense LoRALinear"
    )


def _modal_rank(ranks: list[int]) -> int | None:
    if not ranks:
        return None
    counts = Counter(ranks)
    return min(counts, key=lambda r: (-counts[r], r))


def _modal_rank_scale(
    entries: dict[str, tuple[mx.array, mx.array, int, float]]
) -> tuple[int, float]:
    counts = Counter((r, s) for _a, _b, r, s in entries.values())
    first_path: dict[tuple[int, float], str] = {}
    for p in sorted(entries):
        _a, _b, r, s = entries[p]
        first_path.setdefault((r, s), p)
    r_m, s_m = min(counts, key=lambda rs: (-counts[rs], rs[0], first_path[rs]))
    return int(r_m), float(s_m)


@loadlog.seeds
def _load_init_adapter(
    path: str, *, base_arch: str | None = None, verbose: bool = False
) -> Any:
    return load_lora_adapter(path, base_arch=base_arch)


def prepare_lora_student_from_init(
    model: Any,
    config: Any,
    adapter_path: str,
    *,
    base_arch: str | None = None,
    rank: int | None = None,
    lora_alpha: float | None = None,
    scale: float | None = None,
    rslora: bool = False,
    rescale_init_scale: bool = False,
    dropout: float = 0.0,
    num_layers: int | None = None,
    keys: Iterable[str] | None = None,
) -> ResolvedInitAdapter:
    """Adapt ``model`` in place starting from an SFT GGUF LoRA adapter.

    Uses Unified Continue/Superset mode: SFT targets inherit their resolved
    rank and scale, non-SFT RL targets initialize at zero with the requested
    (or modal SFT) rank and scale, and immutable reference factors preserve
    the exact initial SFT policy.
    """
    from gmlx._vendor.mlx_lm.models.switch_layers import (
        QuantizedSwitchLinear,
        SwitchLinear,
    )
    from gmlx._vendor.mlx_lm.tuner.lora import LoRALinear
    from mlx_kquant.nn import KQuantSwitchLinear

    from gmlx.load.modules import drop_fused_children

    if lora_alpha is not None and scale is not None:
        raise ValueError("specify at most one of lora_alpha and scale")
    if rslora and scale is not None:
        raise ValueError("rslora cannot be combined with raw scale; pass lora_alpha")
    if rank is not None and int(rank) < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")

    plan = _load_init_adapter(os.path.expanduser(adapter_path), base_arch=base_arch)
    cfg = _config_as_dict(config)
    text_cfg = _config_as_dict(cfg.get("text_config") or {})
    n_head = cfg.get("num_attention_heads", text_cfg.get("num_attention_heads"))
    n_head_kv = cfg.get(
        "num_key_value_heads", text_cfg.get("num_key_value_heads", n_head)
    )

    root = _text_root(model, plan)
    prefix = "language_model." if root is not model else ""
    plan = _fold_loop(plan, _visit_loop(cfg, text_cfg))

    for p, lm in plan.modules.items():
        if _is_forbidden_head(p):
            raise ValueError(
                f"--init-adapter targets output head module {p!r}, which RL "
                "training cannot adapt"
            )
        if lm.embedding:
            raise ValueError(
                f"--init-adapter targets embedding module {p!r}; continue mode "
                "does not support token_embd pairs (use stacked mode with "
                "--export-delta-only when available)"
            )
        if lm.experts:
            raise ValueError(
                f"--init-adapter targets 3D expert module {p!r}, which is not "
                "supported in continue mode"
            )

    merged_pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    merged_paths: set[str] = set()
    for lm in plan.modules.values():
        if lm.split is not None:
            pair = (lm.split[0], lm.split[1])
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                merged_pairs.append(pair)
                merged_paths.update(pair)

    drop_fused_children(model)
    plan = _split_merged(root, plan)

    by_root = dict(root.named_modules())
    switch_types = (KQuantSwitchLinear, SwitchLinear, QuantizedSwitchLinear)
    for p in sorted(plan.modules):
        mod = by_root.get(p)
        if mod is None:
            raise ValueError(
                f"--init-adapter target {p!r} has no matching module in the model"
            )
        if not _is_wrappable_dense(mod, switch_types):
            raise ValueError(
                f"--init-adapter target {p!r} is a {type(mod).__name__}, "
                "not a wrappable dense linear layer"
            )

    non_merged_ranks = [
        int(lm.rank) for p, lm in plan.modules.items() if p not in merged_paths
    ]
    r_modal_non_merged = _modal_rank(non_merged_ranks)

    sft_entries: dict[str, tuple[mx.array, mx.array, int, float]] = {}
    untrained_sibling_ranks: dict[str, int] = {}

    for p, lm in sorted(plan.modules.items()):
        if p in merged_paths:
            continue
        b = lm.b.astype(mx.float32)
        if lm.transform == "qk_permute":
            nh = n_head_kv if p.endswith("k_proj") else n_head
            if nh is None:
                raise ValueError(
                    f"--init-adapter target {p!r} needs qk_permute but base head "
                    "counts (n_head / n_head_kv) are missing"
                )
            b = qk_permute_wire(b, int(nh))
        elif lm.transform != "passthrough":
            raise ValueError(
                f"--init-adapter target {p!r} has unsupported transform "
                f"{lm.transform!r}"
            )
        sft_entries[p] = (
            lm.a.astype(mx.float32),
            b,
            int(lm.rank),
            float(lm.scale),
        )

    for p0, p1 in merged_pairs:
        active_pair, sibling_ranks = unstack_merged_pair(
            p0,
            p1,
            plan.modules[p0],
            plan.modules[p1],
            alpha=float(plan.alpha),
            r_modal=r_modal_non_merged,
        )
        sft_entries.update(active_pair)
        untrained_sibling_ranks.update(sibling_ranks)

    modal_rank, modal_scale = _modal_rank_scale(sft_entries)

    id_to_root_path = {id(m): p for p, m in by_root.items()}
    layers = _layer_list(model)
    target_layers = (
        layers if num_layers is None else layers[-max(int(num_layers), 0) :]
    )
    rl_paths: set[str] = set()
    if keys is None:
        key_set: set[str] = set()

        def _collect_dense(p: str, m: Any) -> None:
            if _is_wrappable_dense(m, switch_types):
                key_set.add(p)

        for layer in layers:
            layer.apply_to_modules(_collect_dense)
    else:
        key_set = set(keys)

    if key_set:
        for layer in target_layers:
            for k, m in layer.named_modules():
                if k in key_set and _is_wrappable_dense(m, switch_types):
                    rp = id_to_root_path.get(id(m))
                    if rp is not None and not _is_forbidden_head(rp):
                        rl_paths.add(rp)
        for k, m in model.named_modules():
            if k in key_set and _is_wrappable_dense(m, switch_types):
                rp = id_to_root_path.get(id(m))
                if rp is not None and not _is_forbidden_head(rp):
                    rl_paths.add(rp)

    all_targets = sorted(set(sft_entries) | rl_paths)
    if not all_targets:
        raise ValueError(
            "no module matched --init-adapter or requested LoRA keys; nothing would train"
        )

    has_scale_override = (scale is not None) or (lora_alpha is not None) or bool(rslora)

    def _requested_scale(r_t: int) -> float:
        if scale is not None:
            return lora_scale(r_t, scale=scale, rslora=rslora)
        alpha_t = 2.0 * float(r_t) if lora_alpha is None else float(lora_alpha)
        return lora_scale(r_t, alpha=alpha_t, rslora=rslora)

    if rank is not None:
        req_r = int(rank)
        for p, (_a, _b, r_m, _s_m) in sorted(sft_entries.items()):
            if r_m != req_r:
                raise ValueError(
                    f"--rank {req_r} conflicts with --init-adapter target {p!r} "
                    f"(resolved rank {r_m})"
                )
        for p in sorted(all_targets):
            if p in untrained_sibling_ranks and untrained_sibling_ranks[p] != req_r:
                raise ValueError(
                    f"--rank {req_r} conflicts with untrained merged-pair sibling "
                    f"{p!r} (must inherit sibling rank {untrained_sibling_ranks[p]})"
                )

    init_specs: dict[str, tuple[int, float, mx.array | None, mx.array | None]] = {}
    ref_factors: dict[str, tuple[mx.array, mx.array, float]] = {}

    for p in all_targets:
        if p in sft_entries:
            a_sft, b_sft, r_m, s_m = sft_entries[p]
            s_new = _requested_scale(r_m) if has_scale_override else s_m
            if not math.isclose(s_new, s_m, rel_tol=1e-6, abs_tol=1e-9):
                if not rescale_init_scale:
                    raise ValueError(
                        f"requested LoRA scale {s_new:.6g} conflicts with "
                        f"--init-adapter scale {s_m:.6g} on {p!r}; pass "
                        "--rescale-init-scale to rescale initial lora_b"
                    )
                b_init = b_sft * (s_m / s_new)
            else:
                b_init = b_sft
            a_t = mx.contiguous(a_sft.T.astype(mx.float32))
            b_ref_t = mx.contiguous(b_sft.T.astype(mx.float32))
            b_init_t = mx.contiguous(b_init.T.astype(mx.float32))
            mx.eval(a_t, b_ref_t, b_init_t)
            ref_factors[prefix + p] = (a_t, b_ref_t, float(s_m))
            init_specs[p] = (r_m, float(s_new), a_t, b_init_t)
        else:
            if p in untrained_sibling_ranks:
                r_t = untrained_sibling_ranks[p]
            elif rank is not None:
                r_t = int(rank)
            else:
                r_t = modal_rank
            s_t = _requested_scale(r_t) if has_scale_override else modal_scale
            init_specs[p] = (r_t, float(s_t), None, None)

    updates = []
    for p in all_targets:
        r_t, s_t, a_t, b_init_t = init_specs[p]
        wrapped = _to_lora_linear(by_root[p], rank=r_t, scale=s_t, dropout=dropout)
        if a_t is not None and b_init_t is not None:
            if a_t.shape != wrapped.lora_a.shape or b_init_t.shape != wrapped.lora_b.shape:
                raise ValueError(
                    f"--init-adapter factor shape mismatch on {p!r}: expected "
                    f"lora_a {tuple(wrapped.lora_a.shape)} / lora_b {tuple(wrapped.lora_b.shape)}, "
                    f"got {tuple(a_t.shape)} / {tuple(b_init_t.shape)}"
                )
            wrapped.lora_a = a_t
            wrapped.lora_b = b_init_t
        updates.append((p, wrapped))
    root_updates = [(p, m) for p, m in updates if "." not in p]
    nested_updates = [(p, m) for p, m in updates if "." in p]
    if nested_updates:
        root.update_modules(tree_unflatten(nested_updates))
    for p, m in root_updates:
        _set_module(root, p, m)

    model.freeze()
    count = 0

    def _unfreeze(_k: str, m: Any) -> None:
        nonlocal count
        if isinstance(m, LoRALinear):
            m.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
            count += 1

    model.apply_to_modules(_unfreeze)
    return ResolvedInitAdapter(
        ref_factors=ref_factors,
        n_modules=count,
        n_sft_modules=len(sft_entries),
        modal_rank=modal_rank,
        modal_scale=modal_scale,
        adapter_identity={
            "sha256": plan.sha256,
            "nbytes": plan.nbytes,
            "arch": plan.arch,
        },
    )


def _layer_list(model: Any) -> list[Any]:
    return layer_list(model)
