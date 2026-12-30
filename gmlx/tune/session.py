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
from collections.abc import Callable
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
from gmlx.memory import ceiling as mem_ceiling, kernel as kernel_vm, policy as mem_policy
from gmlx.serve import cb_phase, mem_preflight
from gmlx.serve.kv_policy import _config_head_dim, _probe_stack
from gmlx.tune.attention import install_training_attention
from gmlx.tune.checkpoint import checkpoint_layers, layer_list, set_checkpointing
from gmlx.tune.gdn import install_training_gdn
from gmlx.tune.indices import install_index_stop_gradient
from gmlx.tune.kernels import install_training_switch_gemm
from gmlx.tune.rl_preflight import (
    RLMemoryPlan,
    classify_rl_family,
    estimate_train_peak_bytes,
    format_preflight_refusal,
    model_geometry,
)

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
        "VeRALinear",
        "TinyLoRALinear",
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
    warn: bool = True,
) -> tuple[int | None, KvQuantPolicy | None, list | None]:
    """Resolve the single uniform KV quantization policy driving both
    ``BatchGenerator`` and ``mem_preflight`` pricing.

    Returns ``(effective_kv_bits, policy, kv_layer_costs)``. Raises
    ``ValueError`` when the policy returns ``"error"``.
    """
    if kv_bits is None:
        return None, None, mem_policy.scoring_kv_costs(model)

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
        if warn:
            _log.warning(kv_line(model_name, policy))
        return None, policy, mem_policy.scoring_kv_costs(model)
    costs = mem_preflight.kv_layer_costs(
        model,
        2.0,
        per_layer_bpe=policy.bytes_per_element_vector(),
        per_layer_regions=policy.regions_vector(),
        per_layer_steps=policy.steps_vector(),
        geometry=geometry or None,
    )
    return int(kv_bits), policy, costs


def _lora_disabled(model: Any):
    """Temporarily zero trainable LoRA adapter scales while keeping LoRA
    wrappers in place so reference passes use the exact training kernels."""
    saved: list[tuple[Any, float]] = []
    saved_extra: list[tuple[Any, list]] = []
    seen: set[int] = set()

    def _drop_tables(m: Any) -> None:
        for name in ("_kq_tables", "_tables"):
            t = getattr(m, name, None)
            if isinstance(t, dict):
                t.clear()

    def _off(_k: str, m: Any) -> None:
        if id(m) in seen:
            return
        seen.add(id(m))
        if hasattr(m, "scale") and (
            hasattr(m, "lora_a")
            or (_is_lora_wrapper(m) and (hasattr(m, "lambda_d") or hasattr(m, "v")))
        ):
            saved.append((m, m.scale))
            m.scale = 0.0
            _drop_tables(m)
        extra = getattr(m, "_kq_extra", None)
        if isinstance(extra, list) and extra:
            saved_extra.append((m, list(extra)))
            zeroed = []
            for entry in extra:
                if isinstance(entry, tuple) and len(entry) == 4:
                    zeroed.append((entry[0], entry[1], 0.0, entry[3]))
                elif isinstance(entry, tuple) and len(entry) == 3:
                    zeroed.append((entry[0], 0.0, entry[2]))
                else:
                    zeroed.append(entry)
            m._kq_extra[:] = zeroed
            _drop_tables(m)
        first = getattr(m, "_kq_lora", None)
        if first is not None:
            for e in [first, *(getattr(m, "_kq_lora_extra", None) or [])]:
                if id(e) in seen:
                    continue
                seen.add(id(e))
                saved.append((e, e.scale))
                e.scale = 0.0
                _drop_tables(e)

    @contextlib.contextmanager
    def _ctx():
        try:
            model.apply_to_modules(_off)
            yield
        finally:
            for m, orig_extra in saved_extra:
                m._kq_extra[:] = orig_extra
                _drop_tables(m)
            for m, s in saved:
                m.scale = s
                _drop_tables(m)
            saved_extra.clear()
            saved.clear()

    return _ctx()


def _lora_rl_disabled(model: Any):
    """Temporarily zero trainable RL LoRA adapter scales while keeping frozen
    SFT factors (``StackedLoRA*._sft_scale`` and frozen ``LoRAKQuantEmbedding``)
    active so ``sess.reference()`` computes the exact SFT reference policy."""
    from gmlx._vendor.mlx_lm.tuner.lora import LoRALinear, LoRASwitchLinear
    from gmlx.tune.kquant_lora import (
        KQuantLoRASwitchLinear,
        StackedLoRALinear,
        StackedLoRASwitchLinear,
    )

    rl_types = (
        LoRALinear,
        LoRASwitchLinear,
        KQuantLoRASwitchLinear,
        StackedLoRALinear,
        StackedLoRASwitchLinear,
    )
    saved: list[tuple[Any, float]] = []
    seen: set[int] = set()

    def _off(_k: str, m: Any) -> None:
        if id(m) in seen:
            return
        if isinstance(m, rl_types) and getattr(m, "_has_rl", True):
            seen.add(id(m))
            saved.append((m, m.scale))
            m.scale = 0.0

    @contextlib.contextmanager
    def _ctx():
        try:
            model.apply_to_modules(_off)
            yield
        finally:
            for m, s in saved:
                m.scale = s
            saved.clear()

    return _ctx()


def _lora_with_ref_factors(
    model: Any, ref_factors: dict[str, tuple[mx.array, mx.array, float]]
):
    """Temporarily swap trainable LoRA weights to immutable reference factors
    (zeroing scale on non-reference modules) while keeping training kernels."""
    saved: list[tuple[Any, Any, Any, float]] = []
    saved_extra: list[tuple[Any, list]] = []
    seen: set[int] = set()
    matched: set[str] = set()

    def _drop_tables(m: Any) -> None:
        for name in ("_kq_tables", "_tables"):
            t = getattr(m, name, None)
            if isinstance(t, dict):
                t.clear()

    @contextlib.contextmanager
    def _ctx():
        try:
            for path, m in model.named_modules():
                if id(m) in seen:
                    continue
                if hasattr(m, "lora_a") and hasattr(m, "lora_b") and hasattr(m, "scale"):
                    seen.add(id(m))
                    saved.append((m, m.lora_a, m.lora_b, m.scale))
                    ref = ref_factors.get(path)
                    if ref is not None:
                        matched.add(path)
                        m.lora_a, m.lora_b, m.scale = ref
                    else:
                        m.scale = 0.0
                    extra = getattr(m, "_kq_extra", None)
                    if isinstance(extra, list) and extra:
                        saved_extra.append((m, list(extra)))
                        zeroed = []
                        for entry in extra:
                            if isinstance(entry, tuple) and len(entry) == 4:
                                zeroed.append((entry[0], entry[1], 0.0, entry[3]))
                            elif isinstance(entry, tuple) and len(entry) == 3:
                                zeroed.append((entry[0], 0.0, entry[2]))
                            else:
                                zeroed.append(entry)
                        m._kq_extra[:] = zeroed
                    _drop_tables(m)
            missing = sorted(set(ref_factors) - matched)
            if missing:
                raise RuntimeError(
                    f"ref_factors keys did not match any LoRA module: {missing}"
                )
            yield
        finally:
            for m, orig_extra in saved_extra:
                m._kq_extra[:] = orig_extra
                _drop_tables(m)
            for m, a, b, s in saved:
                m.lora_a = a
                m.lora_b = b
                m.scale = s
                _drop_tables(m)
            saved_extra.clear()
            saved.clear()

    return _ctx()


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
        micro_batch: int = 1,
        chunk: int = 512,
        cache_limit_gb: float | None = None,
        outside_wired: float | None = None,
        unwired_pre: float | None = None,
        base_bytes: float = 0.0,
        lora_opt_bytes: float = 0.0,
        head_cache_bytes: float = 0.0,
        base_arch: str | None = None,
        force: bool = False,
        log_fn: Callable[[str], None] | None = None,
        model_name: str = "model",
        ref_factors: dict[str, tuple[mx.array, mx.array, float]] | None = None,
        stacked_init: bool = False,
        forward_only: bool = False,
        stream_experts: bool = False,
        allow_head_lora: bool = False,
    ):
        self.model = model
        self.forward_only = bool(forward_only)
        self.stream_experts = bool(stream_experts)
        self.allow_head_lora = bool(allow_head_lora)
        self.grad_checkpoint = False if self.forward_only else bool(grad_checkpoint)
        self.kv_bits = kv_bits
        self.rollout_batch_size = int(rollout_batch_size)
        self.max_total_tokens = max_total_tokens
        self.micro_batch = int(micro_batch)
        self.chunk = int(chunk)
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
        self.head_cache_bytes = 0.0 if self.forward_only else float(head_cache_bytes)
        self.base_arch = base_arch
        self.force = bool(force)
        self._log_fn = log_fn
        self.model_name = model_name
        self.ref_factors = ref_factors
        self.stacked_init = bool(stacked_init)

        self.effective_kv_bits: int | None = None
        self.kv_policy: KvQuantPolicy | None = None
        self.kv_costs: list | None = None
        self.working_budget: float | None = None
        self.cache_limit_bytes: int | None = None
        self.resolved_outside_wired: float | None = None
        self.resolved_unwired_pre: float | None = None
        self.memory_plan: RLMemoryPlan | None = None

        self._restore_attn = None
        self._saved_cb = None
        self._prev_wired: int | None = None
        self._wired_hold_key: object | None = None
        self._cache_hold_key: object | None = None

    def _rollback(self) -> None:
        from gmlx.memory import limits as _limits

        steps = []
        if self._cache_hold_key is not None:
            ck = self._cache_hold_key
            self._cache_hold_key = None
            steps.append(lambda k=ck: _limits.release_cache_limit(k))
        if self._wired_hold_key is not None:
            wk = self._wired_hold_key
            self._wired_hold_key = None
            self._prev_wired = None
            steps.append(lambda k=wk: _limits.release_wired_limit(k))
        if self._saved_cb is not None:
            saved_cb = self._saved_cb
            self._saved_cb = None
            steps.append(lambda v=saved_cb: cb_phase.restore(v))
        if not self.forward_only:
            steps.append(lambda: set_checkpointing(self.model, False))
        if self._restore_attn is not None:
            restore_attn = self._restore_attn
            self._restore_attn = None
            steps.append(restore_attn)
        for fn in steps:
            try:
                fn()
            except Exception as exc:
                _log.warning("TrainingSession rollback step failed: %s", exc)

    def _resolve_standalone_memory(
        self, wired_now: int | None, unwired_now: int | None, prev_wired: int | None
    ) -> tuple[float, float | None]:
        if wired_now is None or unwired_now is None:
            return 0.0, None
        from gmlx.memory import ceiling as _ceiling

        recorded = _ceiling.outside_wired_raw()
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
        # Unconditional refusal check runs first for backprop sessions.
        if not self.forward_only:
            for layer in layer_list(self.model):
                why = getattr(type(layer), "_gmlx_checkpoint_refusal", None)
                if why:
                    raise ValueError(
                        f"RL training cannot run {type(layer).__name__} "
                        f"(even with grad_checkpoint=False): {why}"
                    )
        if not self.allow_head_lora:
            check_no_lm_head_lora(self.model)
        if self.rollout_batch_size == 0:
            self.effective_kv_bits = None
            self.kv_policy = None
            self.kv_costs = []
        else:
            (
                self.effective_kv_bits,
                self.kv_policy,
                self.kv_costs,
            ) = resolve_rollout_kv_policy(
                self.model, self.kv_bits, model_name=self.model_name
            )

        try:
            if not self.forward_only:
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
                from gmlx.memory import limits as _limits

                ws = mem_ceiling.working_set_bytes()
                wired_now = kernel_vm.wired_bytes()
                unwired_now = kernel_vm.unwired_bytes()
                if ws is not None:
                    self._wired_hold_key = object()
                    self._prev_wired = _limits.hold_wired_limit(
                        self._wired_hold_key, int(ws), holder="rl_session"
                    )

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
                        mem_ceiling.working_budget_bytes()
                        if mem_ceiling.cap_applies()
                        else None
                    )
                    if cap is None:
                        cap = mem_ceiling.ceiling_bytes(ws, outside=outside)
                    try:
                        mem = float(metal_value("memory_size"))
                    except Exception:
                        mem = 0.0
                    unwired_budget = max(0.0, unwired_pre - mem_ceiling.reserve_bytes(mem))
                    working_budget = min(float(cap), unwired_budget)
                    self.working_budget = working_budget
                    rollout_kv = (
                        mem_preflight.prompt_kv_bytes(
                            self.kv_costs, self.max_total_tokens
                        )
                        * self.rollout_batch_size
                        if self.max_total_tokens is not None
                        and self.rollout_batch_size > 0
                        else 0.0
                    )
                    est_train_peak = 0.0
                    plan_warnings: list[str] = []
                    family = "unknown"
                    calibrated = False
                    n_layers = hidden_size = vocab_size = 0
                    has_softcap = False
                    if self.max_total_tokens is not None:
                        family, calibrated = classify_rl_family(
                            self.model, base_arch=self.base_arch
                        )
                        n_layers, hidden_size, vocab_size, has_softcap = (
                            model_geometry(self.model)
                        )
                        if not self.forward_only:
                            est_train_peak, plan_warnings = estimate_train_peak_bytes(
                                family=family,
                                calibrated=calibrated,
                                n_layers=n_layers,
                                hidden_size=hidden_size,
                                vocab_size=vocab_size,
                                max_total_tokens=self.max_total_tokens,
                                micro_batch=self.micro_batch,
                                grad_checkpoint=self.grad_checkpoint,
                                chunk=self.chunk,
                                has_softcap=has_softcap,
                            )
                    live_no_cache = (
                        self.base_bytes
                        + self.lora_opt_bytes
                        + self.head_cache_bytes
                        + max(rollout_kv, est_train_peak)
                    )
                    remaining = working_budget - live_no_cache
                    cache_limit = min(
                        _MAX_CACHE_BYTES, max(_MIN_CACHE_BYTES, _CACHE_SHARE * remaining)
                    )
                    if self.cache_limit_gb is not None:
                        cache_limit = min(cache_limit, self.cache_limit_gb * 1e9)
                    if self.stream_experts:
                        active_cache = _limits.cache_limit()
                        if active_cache is not None:
                            cache_limit = min(cache_limit, float(active_cache))
                    est_peak = live_no_cache + cache_limit
                    if self.max_total_tokens is not None:
                        exceeds = est_peak > working_budget
                        plan = RLMemoryPlan(
                            family=family,
                            calibrated=calibrated,
                            n_layers=n_layers,
                            hidden_size=hidden_size,
                            vocab_size=vocab_size,
                            has_softcap=has_softcap,
                            max_total_tokens=int(self.max_total_tokens),
                            micro_batch=self.micro_batch,
                            grad_checkpoint=self.grad_checkpoint,
                            rollout_batch_size=self.rollout_batch_size,
                            effective_kv_bits=self.effective_kv_bits,
                            working_budget=working_budget,
                            base_bytes=self.base_bytes,
                            lora_opt_bytes=self.lora_opt_bytes,
                            head_cache_bytes=self.head_cache_bytes,
                            rollout_kv_bytes=rollout_kv,
                            est_train_peak_bytes=est_train_peak,
                            cache_limit_bytes=float(cache_limit),
                            est_peak_bytes=est_peak,
                            warnings=plan_warnings,
                            exceeds_budget=exceeds,
                            forward_only=self.forward_only,
                            stream_experts=self.stream_experts,
                        )
                        self.memory_plan = plan
                        for w in plan_warnings:
                            if self._log_fn is not None:
                                self._log_fn(f"[rl] warn: {w}")
                            else:
                                _log.warning(w)
                        if exceeds:
                            can_suggest_kv = False
                            if (
                                self.rollout_batch_size > 0
                                and self.kv_bits is None
                                and attention_kv_decline(self.model) is None
                            ):
                                try:
                                    eff_8, pol_8, _ = resolve_rollout_kv_policy(
                                        self.model,
                                        8,
                                        model_name=self.model_name,
                                        warn=False,
                                    )
                                    can_suggest_kv = (
                                        eff_8 is not None
                                        and pol_8 is not None
                                        and pol_8.verdict != "dropped"
                                    )
                                except ValueError:
                                    can_suggest_kv = False
                            msg = format_preflight_refusal(
                                plan, can_suggest_kv_bits=can_suggest_kv
                            )
                            mem_policy.check_rl_fit(
                                plan, msg, force=self.force, log_fn=self._log_fn
                            )
                    self.cache_limit_bytes = int(cache_limit)
                    self._cache_hold_key = object()
                    _limits.hold_cache_limit(
                        self._cache_hold_key,
                        self.cache_limit_bytes,
                        how="lower" if self.stream_experts else "set",
                        holder="rl_session",
                    )
                elif self.cache_limit_gb is not None:
                    req_cache = int(self.cache_limit_gb * 1e9)
                    if self.stream_experts:
                        active_cache = _limits.cache_limit()
                        if active_cache is not None:
                            req_cache = min(req_cache, int(active_cache))
                    self.cache_limit_bytes = req_cache
                    self._cache_hold_key = object()
                    _limits.hold_cache_limit(
                        self._cache_hold_key,
                        self.cache_limit_bytes,
                        how="lower" if self.stream_experts else "set",
                        holder="rl_session",
                    )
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
        from gmlx.memory.policy import check_stage

        est = (
            float(self.memory_plan.rollout_kv_bytes)
            if self.memory_plan is not None
            else 0.0
        )
        check_stage(est, "rl.rollout")
        self.model.eval()
        if not self.forward_only:
            set_checkpointing(self.model, False)
        try:
            yield
        finally:
            cb_phase.flip("prefill")
            mx.synchronize()
            mx.clear_cache()

    @contextlib.contextmanager
    def reference(self):
        """Training kernels on the frozen reference policy with ckpt disabled
        under FINE command-buffer caps."""
        if self.forward_only:
            raise RuntimeError(
                "forward_only TrainingSession does not support reference backward passes"
            )
        from gmlx.memory.policy import check_stage

        est = (
            float(self.memory_plan.est_train_peak_bytes)
            if self.memory_plan is not None
            else 0.0
        )
        check_stage(est, "rl.reference")
        self.model.train()
        set_checkpointing(self.model, False)
        if self.ref_factors is not None:
            ref_ctx = _lora_with_ref_factors(self.model, self.ref_factors)
        elif self.stacked_init:
            ref_ctx = _lora_rl_disabled(self.model)
        else:
            ref_ctx = _lora_disabled(self.model)
        from gmlx.load.cvec_runtime import cvec_disabled

        with cb_phase.hold(), ref_ctx, cvec_disabled(self.model):
            restore_gemm = install_training_switch_gemm()
            try:
                yield
            finally:
                restore_gemm()

    @contextlib.contextmanager
    def train_step(self):
        """Training kernels with index stop-gradient and switch-GEMM overrides."""
        if self.forward_only:
            raise RuntimeError(
                "forward_only TrainingSession does not support train_step backward passes"
            )
        from gmlx.memory.policy import check_stage

        est = (
            float(self.memory_plan.est_train_peak_bytes)
            if self.memory_plan is not None
            else 0.0
        )
        check_stage(est, "rl.train_step")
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
