"""Training session lifecycle for alternating rollout and update phases.

Coordinates training attention/GDN patches, per-layer activation checkpointing
toggles, index stop-gradient, switch-GEMM overrides, per-thread command-buffer
phase caps, unified uniform KV quantization policy, and wired/cache limits so
every phase runs with the right hooks and exits cleanly.
"""

from __future__ import annotations

import contextlib
import logging
import math
from typing import Any

import mlx.core as mx

from gmlx.cache.apc_pooling import model_has_pools
from gmlx.cache.kv_policy import (
    KvQuantPolicy,
    attention_kv_decline,
    dropped_policy,
    kv_line,
    resolve_kv_quant_policy,
)
from gmlx.device import cpu_default_device, metal_value
from gmlx.gen import prefill_decay
from gmlx.serve import capacity, cb_phase, kernel_vm, mem_preflight
from gmlx.serve.kv_policy import _config_head_dim, _probe_stack
from gmlx.tune.attention import install_training_attention
from gmlx.tune.checkpoint import checkpoint_layers, layer_list, set_checkpointing
from gmlx.tune.gdn import install_training_gdn
from gmlx.tune.indices import install_index_stop_gradient
from gmlx.tune.kernels import install_training_switch_gemm

_log = logging.getLogger(__name__)

_MIN_CACHE_BYTES = 256.0 * (1024 ** 2)
_MAX_CACHE_BYTES = 4.0 * (1024 ** 3)
_CACHE_SHARE = 0.25


def _is_lora_wrapper(m: Any) -> bool:
    from gmlx._vendor.mlx_lm.tuner.lora import (
        LoRAEmbedding,
        LoRALinear,
        LoRASwitchLinear,
    )
    from gmlx.load.modules import LoRAKQuantEmbedding, LoRAKQuantLinear

    if isinstance(
        m,
        (
            LoRALinear,
            LoRAEmbedding,
            LoRASwitchLinear,
            LoRAKQuantLinear,
            LoRAKQuantEmbedding,
        ),
    ):
        return True
    return type(m).__name__ in (
        "KQuantLoRASwitchLinear",
        "StackedLoRALinear",
        "StackedLoRASwitchLinear",
    )


def has_lm_head_lora(model: Any) -> bool:
    """True when ``lm_head`` / ``output.weight`` (or a tied embedding used as
    the output head) carries a LoRA wrapper."""
    inner = getattr(model, "language_model", model)
    head = getattr(inner, "lm_head", None)
    if head is not None and _is_lora_wrapper(head):
        return True
    args = getattr(inner, "args", None) or getattr(inner, "config", None)
    tied = getattr(args, "tie_word_embeddings", None)
    if head is None or tied is True:
        body = (
            getattr(inner, "model", None)
            or getattr(inner, "backbone", None)
            or inner
        )
        emb = getattr(body, "embed_tokens", None) or getattr(body, "embeddings", None)
        if emb is not None and _is_lora_wrapper(emb):
            return True
    return False


def check_no_lm_head_lora(model: Any) -> None:
    """Raise ValueError when the output head is LoRA-adapted."""
    if has_lm_head_lora(model):
        raise ValueError(
            "RL training does not support adapting lm_head / output.weight "
            "(or a tied output embedding); exclude it from LoRA keys"
        )


def _has_rotating_keep_gt_zero(caches) -> bool:
    """Recursively check ``CacheList`` / tuple ``.caches`` leaves for a
    ``RotatingKVCache`` with ``keep > 0``."""
    from gmlx.cache import kv_cache as kvc

    for c in caches or ():
        if isinstance(c, kvc.CacheList):
            if _has_rotating_keep_gt_zero(c.caches):
                return True
            continue
        if isinstance(c, tuple):
            if _has_rotating_keep_gt_zero(c):
                return True
            continue
        if hasattr(c, "caches") and getattr(c, "caches", None) is not None:
            if _has_rotating_keep_gt_zero(c.caches):
                return True
            continue
        if isinstance(c, kvc.RotatingKVCache) and (getattr(c, "keep", 0) or 0) > 0:
            return True
    return False


def resolve_rollout_kv_policy(
    model: Any,
    kv_bits: int | None,
    *,
    model_name: str = "model",
) -> tuple[int | None, KvQuantPolicy | None, list | None]:
    """Resolve the single uniform KV quantization policy driving both
    ``BatchGenerator`` and ``mem_preflight`` pricing.

    Returns ``(effective_kv_bits, policy, kv_layer_costs)``. Raises
    ``ValueError`` when the policy returns ``"error"``.
    """
    if kv_bits is None:
        return None, None, mem_preflight.scoring_kv_costs(model)

    stack = _probe_stack(model)
    try:
        geometry = mem_preflight.stack_geometry(model, stack)
    except Exception:
        geometry = None
    head_dim = _config_head_dim(model)
    decline = attention_kv_decline(model)
    policy = resolve_kv_quant_policy(
        stack,
        kv_bits=kv_bits,
        scheme="uniform",
        mode="batched",
        head_dim=head_dim,
        can_quantize_kv=(decline is None),
        no_kv_reason=decline,
    )
    if policy.verdict != "error":
        if model_has_pools(model):
            policy = dropped_policy(
                "pooled prompt cache requires fp16 KV in non-serve rollouts",
                int(kv_bits),
                64,
                "batched",
            )
        elif _has_rotating_keep_gt_zero(stack):
            policy = dropped_policy(
                "RotatingKVCache with keep > 0 requires fp16 KV in non-serve rollouts",
                int(kv_bits),
                64,
                "batched",
            )
    if policy.verdict == "error":
        raise ValueError(kv_line(model_name, policy))
    if policy.verdict == "dropped":
        _log.warning(kv_line(model_name, policy))
        return None, policy, mem_preflight.scoring_kv_costs(model)
    costs = mem_preflight.kv_layer_costs(
        model,
        2.0,
        per_layer_bpe=policy.bytes_per_element_vector(),
        per_layer_regions=policy.regions_vector(),
        per_layer_steps=policy.steps_vector(),
        geometry=geometry or None,
    )
    return int(kv_bits), policy, costs


class TrainingSession:
    """Lifecycle manager for resident RL rollout, reference, and update phases."""

    def __init__(
        self,
        model: Any,
        *,
        grad_checkpoint: bool = True,
        kv_bits: int | None = None,
        rollout_batch_size: int = 8,
        max_total_tokens: int | None = None,
        cache_limit_gb: float | None = None,
        outside_wired: float | None = None,
        unwired_pre: float | None = None,
        base_bytes: float = 0.0,
        lora_opt_bytes: float = 0.0,
        head_cache_bytes: float = 0.0,
        model_name: str = "model",
    ):
        self.model = model
        self.grad_checkpoint = bool(grad_checkpoint)
        self.kv_bits = kv_bits
        self.rollout_batch_size = int(rollout_batch_size)
        self.max_total_tokens = max_total_tokens
        if cache_limit_gb is not None and not (
            math.isfinite(float(cache_limit_gb)) and float(cache_limit_gb) >= 0.0
        ):
            raise ValueError(
                f"cache_limit_gb must be finite and >= 0, got {cache_limit_gb}"
            )
        self.cache_limit_gb = cache_limit_gb
        self.outside_wired = outside_wired
        self.unwired_pre = unwired_pre
        self.base_bytes = float(base_bytes)
        self.lora_opt_bytes = float(lora_opt_bytes)
        self.head_cache_bytes = float(head_cache_bytes)
        self.model_name = model_name

        self.effective_kv_bits: int | None = None
        self.kv_policy: KvQuantPolicy | None = None
        self.kv_costs: list | None = None
        self.working_budget: float | None = None
        self.cache_limit_bytes: int | None = None
        self.resolved_outside_wired: float | None = None
        self.resolved_unwired_pre: float | None = None

        self._restore_attn = None
        self._saved_cb = None
        self._prev_wired: int | None = None
        self._prev_cache_limit: int | None = None

    def _rollback(self) -> None:
        if self._prev_cache_limit is not None:
            mx.set_cache_limit(self._prev_cache_limit)
            self._prev_cache_limit = None
        if self._prev_wired is not None:
            mx.set_wired_limit(self._prev_wired)
            self._prev_wired = None
        if self._saved_cb is not None:
            cb_phase.restore(self._saved_cb)
            self._saved_cb = None
        set_checkpointing(self.model, False)
        if self._restore_attn is not None:
            self._restore_attn()
            self._restore_attn = None

    def _resolve_standalone_memory(
        self, wired_now: int | None, unwired_now: int | None, prev_wired: int | None
    ) -> tuple[float, float | None]:
        if wired_now is None or unwired_now is None:
            return 0.0, None
        recorded = capacity._OUTSIDE_WIRED
        if recorded is not None:
            outside = float(recorded)
            return outside, float(unwired_now) + max(0.0, float(wired_now) - outside)
        if (prev_wired or 0) == 0:
            return float(wired_now), float(unwired_now)
        own = min(
            float(wired_now),
            max(0.0, float(prefill_decay.own_wired_bytes() or 0.0)),
        )
        return float(wired_now) - own, float(unwired_now) + own

    def __enter__(self) -> "TrainingSession":
        # Unconditional refusal check runs first, before installing any hook.
        for layer in layer_list(self.model):
            why = getattr(type(layer), "_gmlx_checkpoint_refusal", None)
            if why:
                raise ValueError(
                    f"RL training cannot run {type(layer).__name__} "
                    f"(even with grad_checkpoint=False): {why}"
                )
        check_no_lm_head_lora(self.model)
        (
            self.effective_kv_bits,
            self.kv_policy,
            self.kv_costs,
        ) = resolve_rollout_kv_policy(
            self.model, self.kv_bits, model_name=self.model_name
        )

        try:
            self._restore_attn = install_training_attention(self.model)
            install_training_gdn(self.model)
            if self.grad_checkpoint:
                checkpoint_layers(self.model)
            # Always clear _gmlx_ckpt at entry so an uncheckpointed session
            # following a checkpointed one in the same process never recomputes.
            set_checkpointing(self.model, False)
            self._saved_cb = cb_phase.snapshot()
            cb_phase.install_cb_phase_flips()

            if not cpu_default_device() and mx.metal.is_available():
                ws = capacity.working_set_bytes()
                wired_now = kernel_vm.wired_bytes()
                unwired_now = kernel_vm.unwired_bytes()
                if ws is not None:
                    self._prev_wired = mx.set_wired_limit(int(ws))

                if self.outside_wired is not None and self.unwired_pre is not None:
                    outside = float(self.outside_wired)
                    unwired_pre: float | None = float(self.unwired_pre)
                else:
                    outside, unwired_pre = self._resolve_standalone_memory(
                        wired_now, unwired_now, self._prev_wired
                    )
                self.resolved_outside_wired = outside
                self.resolved_unwired_pre = unwired_pre

                if ws is not None and unwired_pre is not None and self.kv_costs is not None:
                    cap = (
                        capacity.working_budget_bytes()
                        if capacity.cap_applies()
                        else None
                    )
                    if cap is None:
                        cap = capacity.ceiling_bytes(ws, outside=outside)
                    try:
                        mem = float(metal_value("memory_size"))
                    except Exception:
                        mem = 0.0
                    unwired_budget = max(0.0, unwired_pre - capacity.reserve_bytes(mem))
                    working_budget = min(float(cap), unwired_budget)
                    self.working_budget = working_budget
                    rollout_kv = (
                        mem_preflight.prompt_kv_bytes(
                            self.kv_costs, self.max_total_tokens
                        )
                        * self.rollout_batch_size
                        if self.max_total_tokens is not None
                        else 0.0
                    )
                    est_train_peak = rollout_kv
                    remaining = working_budget - (
                        self.base_bytes
                        + self.lora_opt_bytes
                        + self.head_cache_bytes
                        + max(rollout_kv, est_train_peak)
                    )
                    cache_limit = min(
                        _MAX_CACHE_BYTES, max(_MIN_CACHE_BYTES, _CACHE_SHARE * remaining)
                    )
                    if self.cache_limit_gb is not None:
                        cache_limit = min(cache_limit, self.cache_limit_gb * 1e9)
                    self.cache_limit_bytes = int(cache_limit)
                    self._prev_cache_limit = mx.set_cache_limit(self.cache_limit_bytes)
                elif self.cache_limit_gb is not None:
                    self.cache_limit_bytes = int(self.cache_limit_gb * 1e9)
                    self._prev_cache_limit = mx.set_cache_limit(self.cache_limit_bytes)
            return self
        except BaseException:
            self._rollback()
            raise

    def __exit__(self, *exc) -> bool:
        self._rollback()
        return False

    @contextlib.contextmanager
    def rollout(self):
        """Eval mode with per-thread cb_phase flips and canonical exit cleanup."""
        self.model.eval()
        set_checkpointing(self.model, False)
        try:
            yield
        finally:
            cb_phase.flip("prefill")
            mx.synchronize()
            mx.clear_cache()

    @contextlib.contextmanager
    def reference(self):
        """Training kernels with ckpt disabled under FINE command-buffer caps."""
        self.model.train()
        set_checkpointing(self.model, False)
        with cb_phase.hold():
            restore_gemm = install_training_switch_gemm()
            try:
                yield
            finally:
                restore_gemm()

    @contextlib.contextmanager
    def train_step(self):
        """Training kernels with index stop-gradient and switch-GEMM overrides."""
        self.model.train()
        set_checkpointing(self.model, False)
        with cb_phase.hold():
            restore_gemm = install_training_switch_gemm()
            restore_ids = install_index_stop_gradient()
            try:
                yield
            finally:
                set_checkpointing(self.model, False)
                restore_ids()
                restore_gemm()

    @contextlib.contextmanager
    def grad_checkpoint_enabled(self):
        """Enable per-layer checkpointing around Stage 2 only (no-op when disabled)."""
        if not self.grad_checkpoint:
            yield
            return
        set_checkpointing(self.model, True)
        try:
            yield
        finally:
            set_checkpointing(self.model, False)
