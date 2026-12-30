"""SFT ``--init-adapter`` setup for RL training (Continue/Superset and Stacked modes).

Loads an existing GGUF LoRA adapter through :func:`gmlx.load.adapter.load_lora_adapter`,
unstacks merged shared-input pairs (``ssm_beta_alpha``, ``attn_qkv_gate``) with
rank invariance, supports dense and 3D ``SwitchGLU.down_proj`` expert stacks,
and builds either:

- **Unified Continue/Superset mode** (default): SFT targets inherit their
  resolved rank and scale, non-SFT RL targets initialize at zero, and immutable
  float32 reference factors preserve the initial SFT policy.
- **Explicit Stacked mode** (``stack_init_adapter=True``): bare base leaves are
  wrapped in :class:`StackedLoRALinear` / :class:`StackedLoRASwitchLinear`
  holding frozen SFT factors beside fresh trainable RL factors at independent
  rank and scale (and optional frozen ``LoRAKQuantEmbedding`` for ``token_embd``
  pairs when ``export_delta_only=True`` and ``lora_rows`` is in ``static`` mode).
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

from gmlx import lora_rows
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
from gmlx.tune.kquant_lora import (
    KQuantLoRASwitchLinear,
    StackedLoRALinear,
    StackedLoRASwitchLinear,
    is_kquant,
    lora_from_kquant,
)
from gmlx.tune.lora import (
    _all_switch_types,
    _set_module,
    collect_expert_down_targets,
    lora_scale,
    resolve_dense_keys,
    validate_expert_down_target,
)

_FORBIDDEN_HEAD_KEYS = frozenset({"lm_head", "output.weight"})


@dataclass
class ResolvedInitAdapter:
    ref_factors: dict[str, tuple[mx.array, mx.array, float]] | None
    n_modules: int
    n_sft_modules: int
    modal_rank: int
    modal_scale: float
    adapter_identity: dict[str, Any]
    stacked: bool = False
    has_token_embd: bool = False
    sft_bytes: float = 0.0
    rl_scale: float = 2.0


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


def _dense_dims(mod: Any) -> tuple[int, int] | None:
    """Return ``(in_dims, out_dims)`` for standard dense linear modules, or None."""
    from mlx_kquant.codec_geometry import in_features
    from mlx_kquant.nn import KQuantLinear

    if isinstance(mod, KQuantLinear):
        out_dims, row_bytes = mod.weight.shape
        return int(in_features(mod.kquant_type, row_bytes)), int(out_dims)
    if isinstance(mod, nn.QuantizedLinear):
        out_dims = int(mod.weight.shape[0])
        in_dims = int(mod.weight.shape[1]) * 32 // int(mod.bits)
        return in_dims, out_dims
    if isinstance(mod, nn.Linear):
        out_dims, in_dims = mod.weight.shape
        return int(in_dims), int(out_dims)
    return None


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


def _is_tied_embeddings(model: Any, cfg: dict[str, Any], text_cfg: dict[str, Any]) -> bool:
    inner = getattr(model, "language_model", model)
    if getattr(inner, "lm_head", None) is None:
        return True
    tied = cfg.get("tie_word_embeddings")
    if tied is None:
        tied = text_cfg.get("tie_word_embeddings")
    if tied is None:
        args = getattr(inner, "args", None) or getattr(inner, "config", None)
        tied = getattr(args, "tie_word_embeddings", None)
    return tied is True


def _apply_root_updates(root: Any, updates: list[tuple[str, Any]]) -> None:
    root_updates = [(p, m) for p, m in updates if "." not in p]
    nested_updates = [(p, m) for p, m in updates if "." in p]
    if nested_updates:
        root.update_modules(tree_unflatten(nested_updates))
    for p, m in root_updates:
        _set_module(root, p, m)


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
    expert_lora: bool = False,
    expert_rank: int | None = None,
    stack_init_adapter: bool = False,
    export_delta_only: bool = False,
) -> ResolvedInitAdapter:
    """Adapt ``model`` in place starting from an SFT GGUF LoRA adapter.

    Supports both Continue/Superset mode (``stack_init_adapter=False``) and
    explicit Stacked Mode (``stack_init_adapter=True``), across dense linear
    projections and 3D ``SwitchGLU.down_proj`` expert stacks.
    """
    from gmlx._vendor.mlx_lm.tuner.lora import LoRALinear
    from gmlx.load.modules import LoRAKQuantEmbedding, clear_lora_lut_caches

    if lora_alpha is not None and scale is not None:
        raise ValueError("specify at most one of lora_alpha and scale")
    if rslora and scale is not None:
        raise ValueError("rslora cannot be combined with raw scale; pass lora_alpha")
    if rank is not None and int(rank) < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    if expert_rank is not None and int(expert_rank) < 1:
        raise ValueError(f"expert_rank must be >= 1, got {expert_rank}")
    if export_delta_only and not stack_init_adapter:
        raise ValueError("--export-delta-only requires --stack-init-adapter")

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

    emb_paths: list[str] = []
    for p, lm in sorted(plan.modules.items()):
        if _is_forbidden_head(p):
            raise ValueError(
                f"--init-adapter targets output head module {p!r}, which RL "
                "training cannot adapt"
            )
        if lm.embedding:
            if not stack_init_adapter:
                raise ValueError(
                    f"--init-adapter targets embedding module {p!r}; pass "
                    "--stack-init-adapter --export-delta-only to train on top "
                    "of an adapter with token_embd pairs"
                )
            if not export_delta_only:
                raise ValueError(
                    f"--init-adapter targets embedding module {p!r}; pass "
                    "--export-delta-only when stacking an adapter with "
                    "token_embd pairs"
                )
            if _is_tied_embeddings(model, cfg, text_cfg):
                raise ValueError(
                    f"--init-adapter targets tied embedding module {p!r}, "
                    "which also acts as the output head and cannot be used "
                    "in RL training"
                )
            emb_paths.append(p)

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

    clear_lora_lut_caches(model)
    plan = _split_merged(root, plan)

    by_root = dict(root.named_modules())
    switch_types = _all_switch_types()

    for p in sorted(plan.modules):
        lm = plan.modules[p]
        mod = by_root.get(p)
        if mod is None:
            kind = "expert target" if lm.experts else "target"
            raise ValueError(
                f"--init-adapter {kind} {p!r} has no matching module in the model"
            )
        if lm.embedding:
            continue
        if lm.experts:
            if lm.transform != "passthrough":
                raise ValueError(
                    f"--init-adapter expert target {p!r} has unsupported "
                    f"transform {lm.transform!r}"
                )
            validate_expert_down_target(by_root, p)
        elif not _is_wrappable_dense(mod, switch_types):
            raise ValueError(
                f"--init-adapter target {p!r} is a {type(mod).__name__}, "
                "not a wrappable dense linear layer"
            )

    non_merged_dense_ranks = [
        int(lm.rank)
        for p, lm in plan.modules.items()
        if p not in merged_paths and not lm.embedding and not lm.experts
    ]
    r_modal_non_merged = _modal_rank(non_merged_dense_ranks)

    sft_dense: dict[str, tuple[mx.array, mx.array, int, float]] = {}
    sft_experts: dict[str, tuple[mx.array, mx.array, int, float]] = {}
    untrained_sibling_ranks: dict[str, int] = {}

    for p, lm in sorted(plan.modules.items()):
        if p in merged_paths or lm.embedding:
            continue
        if lm.experts:
            sft_experts[p] = (
                lm.a.astype(mx.float32),
                lm.b.astype(mx.float32),
                int(lm.rank),
                float(lm.scale),
            )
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
        sft_dense[p] = (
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
        sft_dense.update(active_pair)
        untrained_sibling_ranks.update(sibling_ranks)

    all_sft_entries = {**sft_dense, **sft_experts}
    if all_sft_entries:
        modal_rank, modal_scale = _modal_rank_scale(all_sft_entries)
    elif emb_paths:
        first_emb = plan.modules[emb_paths[0]]
        modal_rank, modal_scale = int(first_emb.rank), float(first_emb.scale)
    else:
        raise ValueError("--init-adapter contained no supported LoRA modules")

    id_to_root_path = {id(m): p for p, m in by_root.items()}
    layers = _layer_list(model)
    target_layers = (
        layers if num_layers is None else layers[-max(int(num_layers), 0) :]
    )

    rl_dense_paths: set[str] = set()
    if keys is None:
        key_set: set[str] = set()

        def _collect_dense(p: str, m: Any) -> None:
            if _is_wrappable_dense(m, switch_types):
                key_set.add(p)

        for layer in layers:
            layer.apply_to_modules(_collect_dense)
    else:
        resolved = resolve_dense_keys(
            model, keys, num_layers=num_layers, allow_empty=True
        )
        key_set = set(resolved or ())

    if key_set:
        for layer in target_layers:
            for k, m in layer.named_modules():
                if k in key_set and _is_wrappable_dense(m, switch_types):
                    rp = id_to_root_path.get(id(m))
                    if rp is not None and not _is_forbidden_head(rp):
                        rl_dense_paths.add(rp)
        for k, m in model.named_modules():
            if k in key_set and _is_wrappable_dense(m, switch_types):
                rp = id_to_root_path.get(id(m))
                if rp is not None and not _is_forbidden_head(rp):
                    rl_dense_paths.add(rp)

    rl_expert_paths: set[str] = set()
    if expert_lora:
        exp_targets = collect_expert_down_targets(root, target_layers)
        if not exp_targets:
            raise ValueError(
                "--expert-lora requires a MoE model; no routed expert stacks "
                "were found in the target layers"
            )
        rl_expert_paths = {dp for dp, _c, _d in exp_targets}

    has_scale_override = (scale is not None) or (lora_alpha is not None) or bool(rslora)

    def _requested_scale(r_t: int) -> float:
        if scale is not None:
            return lora_scale(r_t, scale=scale, rslora=rslora)
        alpha_t = 2.0 * float(r_t) if lora_alpha is None else float(lora_alpha)
        return lora_scale(r_t, alpha=alpha_t, rslora=rslora)

    adapter_identity = {
        "sha256": plan.sha256,
        "nbytes": plan.nbytes,
        "arch": plan.arch,
    }

    # --- Explicit Stacked Mode ---
    if stack_init_adapter:
        if emb_paths and lora_rows.mode() != "static":
            raise RuntimeError(
                "Stacked Mode with token_embd requires lora_rows static mode "
                f"(got {lora_rows.mode()!r})"
            )
        r_rl = 8 if rank is None else int(rank)
        s_rl = _requested_scale(r_rl)
        r_exp = r_rl if expert_rank is None else int(expert_rank)
        s_exp = _requested_scale(r_exp)

        all_dense = sorted(set(sft_dense) | rl_dense_paths)
        all_experts = sorted(set(sft_experts) | rl_expert_paths)
        if not (rl_dense_paths or rl_expert_paths):
            raise ValueError(
                "no trainable RL target matched requested LoRA keys; nothing would train"
            )

        updates: list[tuple[str, Any]] = []
        sft_bytes = 0.0

        if emb_paths:
            from gmlx.load.modules import _EMBEDDING_LEAVES, _embedding_refusal

            for ep in emb_paths:
                lm_e = plan.modules[ep]
                base_emb = by_root[ep]
                if not isinstance(base_emb, _EMBEDDING_LEAVES):
                    raise ValueError(
                        f"--init-adapter token_embd target {ep!r} is unsupported "
                        f"type {type(base_emb).__name__}"
                    )
                why = _embedding_refusal(base_emb, lm_e, cfg)
                if why is not None:
                    raise ValueError(f"--init-adapter token_embd rejected: {why}")
                wrapped_emb = LoRAKQuantEmbedding(
                    base_emb, lm_e.a, lm_e.b, lm_e.scale, slot=0
                )
                sft_bytes += float(lm_e.a.nbytes + lm_e.b.nbytes)
                updates.append((ep, wrapped_emb))

        for p in all_dense:
            base_mod = by_root[p]
            if p in sft_dense:
                a_sft, b_sft, _r_m, s_m = sft_dense[p]
                a_sft_t = mx.contiguous(a_sft.T.astype(mx.float32))
                b_sft_t = mx.contiguous(b_sft.T.astype(mx.float32))
                dims = _dense_dims(base_mod)
                if dims is not None and (
                    a_sft_t.shape[0] != dims[0] or b_sft_t.shape[1] != dims[1]
                ):
                    raise ValueError(
                        f"--init-adapter factor shape mismatch on {p!r}: base "
                        f"expects ({dims[0]}, r) / (r, {dims[1]}), got "
                        f"{tuple(a_sft_t.shape)} / {tuple(b_sft_t.shape)}"
                    )
                want_rl = p in rl_dense_paths
                wrapped = StackedLoRALinear(
                    base_mod,
                    sft_a_t=a_sft_t,
                    sft_b_t=b_sft_t,
                    sft_scale=s_m,
                    r_rl=r_rl if want_rl else 0,
                    scale_rl=s_rl if want_rl else 0.0,
                    dropout=dropout,
                )
                sft_bytes += float(wrapped.sft_nbytes)
                updates.append((p, wrapped))
            else:
                updates.append(
                    (p, _to_lora_linear(base_mod, rank=r_rl, scale=s_rl, dropout=dropout))
                )

        for p in all_experts:
            base_mod = by_root[p]
            if p in sft_experts:
                a_sft, b_sft, _r_m, s_m = sft_experts[p]
                a_sft_t = mx.contiguous(mx.swapaxes(a_sft, 1, 2).astype(mx.float32))
                b_sft_t = mx.contiguous(mx.swapaxes(b_sft, 1, 2).astype(mx.float32))
                want_rl = p in rl_expert_paths
                wrapped = StackedLoRASwitchLinear(
                    base_mod,
                    sft_a_t=a_sft_t,
                    sft_b_t=b_sft_t,
                    sft_scale=s_m,
                    r_rl=r_exp if want_rl else 0,
                    scale_rl=s_exp if want_rl else 0.0,
                    dropout=dropout,
                )
                sft_bytes += float(wrapped.sft_nbytes)
                updates.append((p, wrapped))
            else:
                updates.append(
                    (
                        p,
                        KQuantLoRASwitchLinear.from_base(
                            base_mod, r=r_exp, scale=s_exp, dropout=dropout
                        ),
                    )
                )

        _apply_root_updates(root, updates)
        model.freeze()
        count = 0

        def _unfreeze_stacked(_k: str, m: Any) -> None:
            nonlocal count
            if isinstance(m, (LoRALinear, KQuantLoRASwitchLinear)):
                m.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
                count += 1
            elif isinstance(m, (StackedLoRALinear, StackedLoRASwitchLinear)) and m._has_rl:
                m.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
                count += 1

        model.apply_to_modules(_unfreeze_stacked)
        clear_lora_lut_caches(model)
        return ResolvedInitAdapter(
            ref_factors=None,
            n_modules=count,
            n_sft_modules=len(all_sft_entries) + len(emb_paths),
            modal_rank=r_rl,
            modal_scale=s_rl,
            adapter_identity=adapter_identity,
            stacked=True,
            has_token_embd=bool(emb_paths),
            sft_bytes=sft_bytes,
            rl_scale=s_rl,
        )

    # --- Unified Continue / Superset Mode ---
    all_dense = sorted(set(sft_dense) | rl_dense_paths)
    all_experts = sorted(set(sft_experts) | rl_expert_paths)
    if not (all_dense or all_experts):
        raise ValueError(
            "no module matched --init-adapter or requested LoRA keys; nothing would train"
        )

    if rank is not None:
        req_r = int(rank)
        for p, (_a, _b, r_m, _s_m) in sorted(sft_dense.items()):
            if r_m != req_r:
                raise ValueError(
                    f"--rank {req_r} conflicts with --init-adapter target {p!r} "
                    f"(resolved rank {r_m})"
                )
        for p in all_dense:
            if p in untrained_sibling_ranks and untrained_sibling_ranks[p] != req_r:
                raise ValueError(
                    f"--rank {req_r} conflicts with untrained merged-pair sibling "
                    f"{p!r} (must inherit sibling rank {untrained_sibling_ranks[p]})"
                )
        if expert_rank is None:
            for p, (_a, _b, r_m, _s_m) in sorted(sft_experts.items()):
                if r_m != req_r:
                    raise ValueError(
                        f"--rank {req_r} conflicts with --init-adapter expert "
                        f"target {p!r} (resolved rank {r_m})"
                    )
    if expert_rank is not None:
        req_er = int(expert_rank)
        for p, (_a, _b, r_m, _s_m) in sorted(sft_experts.items()):
            if r_m != req_er:
                raise ValueError(
                    f"--expert-rank {req_er} conflicts with --init-adapter expert "
                    f"target {p!r} (resolved rank {r_m})"
                )

    ref_factors: dict[str, tuple[mx.array, mx.array, float]] = {}
    updates_cont: list[tuple[str, Any]] = []

    for p in all_dense:
        if p in sft_dense:
            a_sft, b_sft, r_m, s_m = sft_dense[p]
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
            wrapped = _to_lora_linear(by_root[p], rank=r_m, scale=float(s_new), dropout=dropout)
            if a_t.shape != wrapped.lora_a.shape or b_init_t.shape != wrapped.lora_b.shape:
                raise ValueError(
                    f"--init-adapter factor shape mismatch on {p!r}: expected "
                    f"lora_a {tuple(wrapped.lora_a.shape)} / lora_b {tuple(wrapped.lora_b.shape)}, "
                    f"got {tuple(a_t.shape)} / {tuple(b_init_t.shape)}"
                )
            wrapped.lora_a = a_t
            wrapped.lora_b = b_init_t
            ref_factors[prefix + p] = (a_t, b_ref_t, float(s_m))
            updates_cont.append((p, wrapped))
        else:
            if p in untrained_sibling_ranks:
                r_t = untrained_sibling_ranks[p]
            elif rank is not None:
                r_t = int(rank)
            else:
                r_t = modal_rank
            s_t = _requested_scale(r_t) if has_scale_override else modal_scale
            wrapped = _to_lora_linear(by_root[p], rank=r_t, scale=float(s_t), dropout=dropout)
            updates_cont.append((p, wrapped))

    exp_modal_rank, exp_modal_scale = (
        _modal_rank_scale(sft_experts) if sft_experts else (modal_rank, modal_scale)
    )
    for p in all_experts:
        if p in sft_experts:
            a_sft, b_sft, r_m, s_m = sft_experts[p]
            s_new = _requested_scale(r_m) if has_scale_override else s_m
            if not math.isclose(s_new, s_m, rel_tol=1e-6, abs_tol=1e-9):
                if not rescale_init_scale:
                    raise ValueError(
                        f"requested LoRA scale {s_new:.6g} conflicts with "
                        f"--init-adapter expert scale {s_m:.6g} on {p!r}; pass "
                        "--rescale-init-scale to rescale initial lora_b"
                    )
                b_init = b_sft * (s_m / s_new)
            else:
                b_init = b_sft
            a_t = mx.contiguous(mx.swapaxes(a_sft, 1, 2).astype(mx.float32))
            b_ref_t = mx.contiguous(mx.swapaxes(b_sft, 1, 2).astype(mx.float32))
            b_init_t = mx.contiguous(mx.swapaxes(b_init, 1, 2).astype(mx.float32))
            mx.eval(a_t, b_ref_t, b_init_t)
            wrapped = KQuantLoRASwitchLinear.from_base(
                by_root[p], r=r_m, scale=float(s_new), dropout=dropout
            )
            if a_t.shape != wrapped.lora_a.shape or b_init_t.shape != wrapped.lora_b.shape:
                raise ValueError(
                    f"--init-adapter expert factor shape mismatch on {p!r}: expected "
                    f"lora_a {tuple(wrapped.lora_a.shape)} / lora_b {tuple(wrapped.lora_b.shape)}, "
                    f"got {tuple(a_t.shape)} / {tuple(b_init_t.shape)}"
                )
            wrapped.lora_a = a_t
            wrapped.lora_b = b_init_t
            ref_factors[prefix + p] = (a_t, b_ref_t, float(s_m))
            updates_cont.append((p, wrapped))
        else:
            if expert_rank is not None:
                r_t = int(expert_rank)
            elif rank is not None:
                r_t = int(rank)
            else:
                r_t = exp_modal_rank
            s_t = _requested_scale(r_t) if has_scale_override else exp_modal_scale
            wrapped = KQuantLoRASwitchLinear.from_base(
                by_root[p], r=r_t, scale=float(s_t), dropout=dropout
            )
            updates_cont.append((p, wrapped))

    _apply_root_updates(root, updates_cont)
    model.freeze()
    count = 0

    def _unfreeze_cont(_k: str, m: Any) -> None:
        nonlocal count
        if isinstance(m, (LoRALinear, KQuantLoRASwitchLinear)):
            m.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
            count += 1

    model.apply_to_modules(_unfreeze_cont)
    clear_lora_lut_caches(model)
    return ResolvedInitAdapter(
        ref_factors=ref_factors,
        n_modules=count,
        n_sft_modules=len(all_sft_entries),
        modal_rank=modal_rank,
        modal_scale=modal_scale,
        adapter_identity=adapter_identity,
        stacked=False,
        has_token_embd=False,
        sft_bytes=0.0,
        rl_scale=modal_scale,
    )


def _layer_list(model: Any) -> list[Any]:
    return layer_list(model)
