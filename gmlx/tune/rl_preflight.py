"""Family-calibrated whole-machine memory preflight for resident RL training.

Constants are fitted against the multi-family sweep across dense (1.7B, 4B),
Gemma SWA (E4B), GDN hybrid (9B), and resident MoE (35B-A3B) models, including
constrained-cache and uncheckpointed dense 4B runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from gmlx.tune.checkpoint import layer_list
from gmlx.tune.head import h_dim, model_args

_GIB = 1024.0 ** 3

# Per-token-per-hidden-dim bytes beyond the 2 * L checkpoint-boundary term.
_LAYER_COEFF: dict[str, float] = {
    "dense": 270.0,
    "gemma_swa": 270.0,
    "gdn_hybrid": 340.0,
    "moe": 530.0,
}

_NOCKPT_PER_LAYER_BYTES = 110.0
_NOCKPT_FIXED_BYTES = 0.5 * _GIB
_HEAD_BYTES_PER_ELEM = 26.0
_HEAD_BYTES_PER_ELEM_SOFTCAP = 32.0
_HEAD_HIDDEN_BYTES = 12.0

_DENSE_ARCHES = frozenset(
    {
        "llama",
        "qwen2",
        "qwen3",
        "mistral",
        "phi3",
        "granite",
        "cohere",
        "cohere2",
        "olmo2",
        "smollm3",
        "starcoder2",
        "internlm2",
        "baichuan",
        "yi",
    }
)
_GDN_ARCHES = frozenset({"qwen35", "qwen3_5", "qwen36", "qwen3_6", "qwen4"})
_MOE_ARCHES = frozenset({"mixtral", "deepseek", "deepseek2"})
_SWITCH_CLASS_NAMES = frozenset(
    {
        "KQuantSwitchLinear",
        "SwitchLinear",
        "QuantizedSwitchLinear",
        "LoRASwitchLinear",
        "KQuantLoRASwitchLinear",
        "StackedLoRASwitchLinear",
    }
)


class RLMemoryRefused(ValueError):
    """Raised when the estimated RL peak exceeds the whole-machine working budget."""


@dataclass
class RLMemoryPlan:
    family: str
    calibrated: bool
    n_layers: int
    hidden_size: int
    vocab_size: int
    has_softcap: bool
    max_total_tokens: int
    micro_batch: int
    grad_checkpoint: bool
    rollout_batch_size: int
    effective_kv_bits: int | None
    working_budget: float
    base_bytes: float
    lora_opt_bytes: float
    head_cache_bytes: float
    rollout_kv_bytes: float
    est_train_peak_bytes: float
    cache_limit_bytes: float
    est_peak_bytes: float
    warnings: list[str] = field(default_factory=list)
    exceeds_budget: bool = False
    forward_only: bool = False
    stream_experts: bool = False


def resolve_base_bytes(
    model_path: str | None,
    file_bytes: float,
    *,
    stream_experts: bool = False,
) -> float:
    """Return base resident bytes for RL preflight.

    When ``stream_experts`` is enabled, delegates to ``_streaming_footprint`` so
    routed experts and streamable tables (such as engram tables) are priced at
    their resident every-token plus arena footprint rather than full file size.
    """
    if not stream_experts or not model_path:
        return float(file_bytes)
    from gmlx.serve.residency_footprint import _streaming_footprint

    return float(_streaming_footprint(model_path, int(file_bytes)))


def _config_dict(model: Any) -> tuple[Any, dict[str, Any]]:
    inner = getattr(model, "language_model", model)
    args = model_args(inner)
    raw = (
        args
        if isinstance(args, dict)
        else getattr(args, "__dict__", {})
        if args is not None
        else {}
    )
    cfg = raw.get("text_config", raw) if isinstance(raw, dict) else {}
    return args, cfg if isinstance(cfg, dict) else {}


def model_geometry(model: Any) -> tuple[int, int, int, bool]:
    """Return ``(n_layers, hidden_size, vocab_size, has_softcap)``."""
    inner = getattr(model, "language_model", model)
    args, cfg = _config_dict(model)
    n_layers = int(
        len(layer_list(model))
        or cfg.get("num_hidden_layers", 0)
        or getattr(args, "num_hidden_layers", 0)
        or 0
    )
    try:
        hidden_size = int(h_dim(inner))
    except Exception:
        hidden_size = int(
            cfg.get("hidden_size", 0) or getattr(args, "hidden_size", 0) or 0
        )
    vocab_size = int(
        cfg.get("vocab_size", 0) or getattr(args, "vocab_size", 0) or 0
    )
    if vocab_size <= 0:
        head = getattr(inner, "lm_head", None)
        body = (
            getattr(inner, "model", None)
            or getattr(inner, "backbone", None)
            or inner
        )
        emb = getattr(body, "embed_tokens", None) or getattr(body, "embeddings", None)
        for mod in (head, emb):
            w = getattr(mod, "weight", None)
            if w is not None and getattr(w, "ndim", 0) >= 1:
                vocab_size = int(w.shape[0])
                break
    softcap = cfg.get("final_logit_softcapping")
    if softcap is None and args is not None:
        softcap = getattr(args, "final_logit_softcapping", None)
    has_softcap = bool(softcap is not None and float(softcap) > 0.0)
    return n_layers, hidden_size, vocab_size, has_softcap


def _has_switch_leaf(model: Any) -> bool:
    named = getattr(model, "named_modules", None)
    if named is None:
        return False
    for _path, mod in named():
        if any(cls.__name__ in _SWITCH_CLASS_NAMES for cls in type(mod).__mro__):
            return True
    return False


def classify_rl_family(
    model: Any, base_arch: str | None = None
) -> tuple[str, bool]:
    """Return ``(family, calibrated)`` for train-peak sizing."""
    args, cfg = _config_dict(model)
    arch = (
        base_arch
        or cfg.get("model_type")
        or getattr(args, "model_type", None)
        or ""
    )
    arch_l = str(arch).lower()

    for key in ("num_experts", "n_routed_experts", "num_local_experts"):
        val = cfg.get(key)
        if val is None and args is not None:
            val = getattr(args, key, None)
        if isinstance(val, (int, float)) and val > 1:
            return "moe", True
    if "moe" in arch_l or arch_l in _MOE_ARCHES or _has_switch_leaf(model):
        return "moe", True

    layers = layer_list(model)
    if arch_l in _GDN_ARCHES or any(
        hasattr(layer, "linear_attn") or hasattr(layer, "gated_delta")
        for layer in layers
    ):
        return "gdn_hybrid", True

    softcap = cfg.get("final_logit_softcapping")
    if softcap is None and args is not None:
        softcap = getattr(args, "final_logit_softcapping", None)
    if arch_l.startswith("gemma") or (softcap is not None and float(softcap) > 0.0):
        return "gemma_swa", True

    if arch_l in _DENSE_ARCHES:
        return "dense", True

    return "unknown", False


def estimate_train_peak_bytes(
    *,
    family: str,
    calibrated: bool,
    n_layers: int,
    hidden_size: int,
    vocab_size: int,
    max_total_tokens: int,
    micro_batch: int,
    grad_checkpoint: bool,
    chunk: int = 512,
    has_softcap: bool = False,
) -> tuple[float, list[str]]:
    """Estimate peak training activation bytes above persistent resident state."""
    T = max(1, int(max_total_tokens))
    mb = max(1, int(micro_batch))
    L = max(0, int(n_layers))
    d = max(0, int(hidden_size))
    V = max(0, int(vocab_size))
    C_eff = min(max(1, int(chunk)), T * mb)

    coeff = (
        _LAYER_COEFF[family]
        if calibrated and family in _LAYER_COEFF
        else max(_LAYER_COEFF.values())
    )
    head_per_elem = (
        _HEAD_BYTES_PER_ELEM_SOFTCAP if has_softcap else _HEAD_BYTES_PER_ELEM
    )
    stage1_head_peak = C_eff * float(V) * head_per_elem + _HEAD_HIDDEN_BYTES * T * mb * float(d)
    if grad_checkpoint:
        stage2_trunk_peak = (2.0 * L + coeff) * T * mb * float(d)
    else:
        stage2_trunk_peak = _NOCKPT_PER_LAYER_BYTES * L * T * mb * float(d) + _NOCKPT_FIXED_BYTES
    est = max(stage1_head_peak, stage2_trunk_peak)

    warnings: list[str] = []
    if L == 0 or d == 0 or V == 0:
        warnings.append(
            f"incomplete model geometry (n_layers={L}, hidden_size={d}, "
            f"vocab_size={V}); train-peak estimate may understate memory"
        )
    if not grad_checkpoint:
        warnings.append(
            "uncheckpointed training peak is extrapolated from short-length dense "
            "measurements and scales with layer count"
        )
    if mb > 2 or T > 4096:
        warnings.append(
            f"train-peak estimate for micro_batch={mb}, max_total_tokens={T} "
            "is extrapolated linearly beyond the calibrated range "
            "(micro_batch <= 2, max_total_tokens <= 4096)"
        )
    if not calibrated:
        warnings.append(
            f"architecture family {family!r} is uncalibrated; using conservative "
            "MoE activation coefficient"
        )
    return float(est), warnings


def format_preflight_refusal(
    plan: RLMemoryPlan, *, can_suggest_kv_bits: bool
) -> str:
    """Format an actionable refusal message with GiB breakdown and remedies."""
    def _gib(val: float) -> str:
        return f"{val / _GIB:.2f} GiB"

    kv_label = (
        "fp16" if plan.effective_kv_bits is None else f"{plan.effective_kv_bits}-bit"
    )
    ckpt_label = "on" if plan.grad_checkpoint else "off"
    base_label = (
        "base weights (streamed):" if plan.stream_experts else "base weights:       "
    )
    param_label = (
        "ES master (f32):    " if plan.forward_only else "LoRA + AdamW:       "
    )
    lines = [
        f"RL memory preflight refused: estimated peak {_gib(plan.est_peak_bytes)} "
        f"exceeds working budget {_gib(plan.working_budget)}",
        f"  {base_label} {_gib(plan.base_bytes)}",
        f"  {param_label} {_gib(plan.lora_opt_bytes)}",
        f"  bf16 head cache:    {_gib(plan.head_cache_bytes)}",
        f"  rollout KV ({plan.rollout_batch_size}x{plan.max_total_tokens}, {kv_label}): "
        f"{_gib(plan.rollout_kv_bytes)}",
        f"  train peak ({plan.family}, mb={plan.micro_batch}, ckpt={ckpt_label}): "
        f"{_gib(plan.est_train_peak_bytes)}",
        f"  buffer cache limit: {_gib(plan.cache_limit_bytes)}",
    ]
    remedies: list[str] = []
    persistent = plan.base_bytes + plan.lora_opt_bytes + plan.head_cache_bytes
    if persistent > 0.75 * plan.working_budget:
        remedies.append("a smaller model or lower quant")
    kv_binding = plan.rollout_kv_bytes >= plan.est_train_peak_bytes
    if plan.rollout_batch_size > 1 and kv_binding:
        remedies.append("--rollout-batch-size")
    if plan.rollout_batch_size > 0:
        remedies.append("--max-completion-tokens")
    if not plan.forward_only and plan.micro_batch > 1:
        remedies.append("--micro-batch 1")
    if not plan.forward_only and not plan.grad_checkpoint:
        remedies.append("--grad-checkpoint")
    if can_suggest_kv_bits and kv_binding:
        remedies.append("--kv-bits 8")
    remedies.append("--cache-limit-gb")
    remedies.append("--force")
    lines.append("Try reducing memory with: " + ", ".join(remedies))
    for w in plan.warnings:
        lines.append(f"warning: {w}")
    return "\n".join(lines)
