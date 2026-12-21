"""RLVR training core (Dr.GRPO, GRPO, and DAPO over frozen K-quant LoRA)."""

from __future__ import annotations

import contextlib
import math
import shlex
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

from gmlx.gen.rollout import RolloutTrajectory, render_prompt, rollout_batch
from gmlx.serve.decode_batch import decode_batch
from gmlx.tune.head import (
    HEAD_PARITY_TOL,
    chunked_token_logprobs,
    chunked_token_logprobs_vjp,
    gather_positions,
    h_dim,
    head_backward_gap,
    head_parity_gap,
    head_spec_from_model,
    trunk_hidden,
    trunk_surrogate,
)
from gmlx.tune.lora import (
    LORA_KEYS,
    adapter_refusals,
    lora_scale,
    prepare_lora_student,
    probe_writable,
    resolve_model_arg,
    save_trained_adapter,
)
from gmlx.tune.rl_ckpt import (
    check_ckpt_dir_ready,
    check_ckpt_fingerprint,
    load_rl_checkpoint,
    model_file_identity,
    prompts_digest,
    rl_fingerprint,
    save_rl_checkpoint,
)
from gmlx.tune.rl_losses import (
    apply_overlong_handling,
    build_microbatches,
    compute_group_advantages,
    rlvr_loss,
    rlvr_token_stats,
)
from gmlx.tune.rl_reward import RewardItemError, RewardWorker, validate_prompt_items
from gmlx.tune.session import TrainingSession

__all__ = ["RLConfig", "RolloutTrajectory", "train_rl", "train_rl_model", "validate_rl_config"]

_FORBIDDEN_HEAD_KEYS = frozenset({"lm_head", "output.weight"})
_SUPPORTED_ALGOS = ("dr_grpo", "grpo", "dapo")
_SUPPORTED_OVERLONG = ("mask", "soft_penalty", "keep")


@dataclass
class RLConfig:
    algo: str = "dr_grpo"
    steps: int = 100
    prompts_per_step: int = 4
    group_size: int = 8
    rollout_batch_size: int | None = None
    micro_batch: int = 1
    mu_steps: int = 1
    max_completion_tokens: int = 1024
    overlong_handling: str = "mask"
    overlong_buffer: int = 256
    overlong_max_penalty: float = 1.0
    norm_adv: bool | None = None
    kl_beta: float = 0.0
    tis_cap: float | None = 2.0
    clip_low: float = 0.2
    clip_high: float = 0.28
    entropy_coef: float = 0.0
    rank: int = 8
    lora_alpha: float | None = None
    scale: float | None = None
    rslora: bool = False
    learning_rate: float = 1e-4
    lora_plus_ratio: float = 1.0
    warmup: float = 0.05
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    dropout: float = 0.0
    num_layers: int | None = None
    keys: tuple[str, ...] | None = LORA_KEYS
    grad_checkpoint: bool = True
    kv_bits: int | None = None
    system_prompt: str | None = None
    thinking: str | None = None
    apply_chat_template: bool = True
    eval_prompts: Sequence[dict[str, Any]] | None = None
    eval_every: int = 25
    reward_cmd: str | Sequence[str] | None = None
    reward_timeout: float = 30.0
    on_reward_error: str = "abort"
    ckpt_dir: str | None = None
    save_every: int = 25
    resume: bool = False
    seed: int = 0
    cache_limit_gb: float | None = None
    force: bool = False
    chunk: int = 512
    strict_gap_guard: bool = False
    hf_source: str | None = None


def validate_rl_config(cfg: RLConfig) -> None:
    """Validate RLVR config options before model load."""
    if cfg.algo not in _SUPPORTED_ALGOS:
        raise ValueError(
            f"unsupported algo {cfg.algo!r}; expected one of {_SUPPORTED_ALGOS}"
        )
    if not (math.isfinite(float(cfg.kl_beta)) and float(cfg.kl_beta) >= 0.0):
        raise ValueError(f"kl_beta must be finite and >= 0, got {cfg.kl_beta}")
    if int(cfg.mu_steps) < 1:
        raise ValueError(f"mu_steps must be >= 1, got {cfg.mu_steps}")
    if cfg.overlong_handling not in _SUPPORTED_OVERLONG:
        raise ValueError(
            f"overlong_handling must be one of {_SUPPORTED_OVERLONG}, "
            f"got {cfg.overlong_handling!r}"
        )
    if cfg.overlong_handling == "soft_penalty" and int(cfg.overlong_buffer) < 1:
        raise ValueError(
            f"overlong_buffer must be >= 1 for soft_penalty, got {cfg.overlong_buffer}"
        )
    if int(cfg.overlong_buffer) < 0:
        raise ValueError(
            f"overlong_buffer must be >= 0, got {cfg.overlong_buffer}"
        )
    if not (
        math.isfinite(float(cfg.overlong_max_penalty))
        and float(cfg.overlong_max_penalty) >= 0.0
    ):
        raise ValueError(
            f"overlong_max_penalty must be finite and >= 0, "
            f"got {cfg.overlong_max_penalty}"
        )
    if cfg.eval_every < 1:
        raise ValueError(f"eval_every must be >= 1, got {cfg.eval_every}")
    if cfg.tis_cap is not None and not (
        math.isfinite(float(cfg.tis_cap)) and float(cfg.tis_cap) >= 0.0
    ):
        raise ValueError(
            f"tis_cap must be None or finite and >= 0, got {cfg.tis_cap}"
        )
    if not (math.isfinite(float(cfg.clip_low)) and 0.0 < float(cfg.clip_low) < 1.0):
        raise ValueError(
            f"clip_low must be in (0, 1), got {cfg.clip_low}"
        )
    if not (math.isfinite(float(cfg.clip_high)) and float(cfg.clip_high) > 0.0):
        raise ValueError(f"clip_high must be finite and > 0, got {cfg.clip_high}")
    if not (
        math.isfinite(float(cfg.entropy_coef)) and float(cfg.entropy_coef) >= 0.0
    ):
        raise ValueError(
            f"entropy_coef must be finite and >= 0, got {cfg.entropy_coef}"
        )
    if cfg.lora_alpha is not None and cfg.scale is not None:
        raise ValueError("specify at most one of lora_alpha and scale")
    if cfg.rslora and cfg.scale is not None:
        raise ValueError("rslora cannot be combined with raw scale; pass lora_alpha")
    if cfg.lora_alpha is not None and not (
        math.isfinite(float(cfg.lora_alpha)) and float(cfg.lora_alpha) > 0.0
    ):
        raise ValueError(f"lora_alpha must be > 0, got {cfg.lora_alpha}")
    if cfg.scale is not None and not (
        math.isfinite(float(cfg.scale)) and float(cfg.scale) > 0.0
    ):
        raise ValueError(f"scale must be > 0, got {cfg.scale}")
    if not (
        math.isfinite(float(cfg.learning_rate)) and float(cfg.learning_rate) >= 0.0
    ):
        raise ValueError(
            f"learning_rate must be finite and >= 0, got {cfg.learning_rate}"
        )
    if not (
        math.isfinite(float(cfg.lora_plus_ratio)) and float(cfg.lora_plus_ratio) > 0.0
    ):
        raise ValueError(
            f"lora_plus_ratio must be finite and > 0, got {cfg.lora_plus_ratio}"
        )
    if not (math.isfinite(float(cfg.warmup)) and 0.0 <= float(cfg.warmup) <= 1.0):
        raise ValueError(f"warmup must be in [0, 1], got {cfg.warmup}")
    if not (
        math.isfinite(float(cfg.weight_decay)) and float(cfg.weight_decay) >= 0.0
    ):
        raise ValueError(
            f"weight_decay must be finite and >= 0, got {cfg.weight_decay}"
        )
    if float(cfg.dropout) != 0.0:
        raise ValueError(f"RL training requires dropout=0.0, got {cfg.dropout}")
    if cfg.on_reward_error not in ("abort", "mask", "zero"):
        raise ValueError(
            f"on_reward_error must be 'abort', 'mask', or 'zero', "
            f"got {cfg.on_reward_error!r}"
        )
    if cfg.reward_cmd is not None:
        if isinstance(cfg.reward_cmd, str):
            try:
                cmd_argv = shlex.split(cfg.reward_cmd)
            except ValueError as e:
                raise ValueError(f"invalid reward_cmd syntax: {e}") from e
        else:
            cmd_argv = [str(x) for x in cfg.reward_cmd]
        if not cmd_argv:
            raise ValueError("reward_cmd must not be empty")
    if not (
        math.isfinite(float(cfg.reward_timeout)) and float(cfg.reward_timeout) > 0.0
    ):
        raise ValueError(
            f"reward_timeout must be finite and > 0, got {cfg.reward_timeout}"
        )
    if cfg.save_every < 1:
        raise ValueError(f"save_every must be >= 1, got {cfg.save_every}")
    if cfg.resume and cfg.ckpt_dir is None:
        raise ValueError("resume=True requires ckpt_dir to be set")
    if cfg.keys is not None:
        bad = [
            k
            for k in cfg.keys
            if k in _FORBIDDEN_HEAD_KEYS
            or k.endswith(".lm_head")
            or k.endswith(".output.weight")
        ]
        if bad:
            raise ValueError(
                f"RL training cannot adapt output head keys {bad}; remove them from keys"
            )
    if cfg.rank < 1:
        raise ValueError(f"rank must be >= 1, got {cfg.rank}")
    if cfg.steps < 0:
        raise ValueError(f"steps must be >= 0, got {cfg.steps}")
    if cfg.prompts_per_step < 1:
        raise ValueError(f"prompts_per_step must be >= 1, got {cfg.prompts_per_step}")
    if cfg.group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {cfg.group_size}")
    if cfg.rollout_batch_size is not None and int(cfg.rollout_batch_size) < 1:
        raise ValueError(
            f"rollout_batch_size must be >= 1, got {cfg.rollout_batch_size}"
        )
    if cfg.micro_batch < 1:
        raise ValueError(f"micro_batch must be >= 1, got {cfg.micro_batch}")
    if cfg.max_completion_tokens < 1:
        raise ValueError(
            f"max_completion_tokens must be >= 1, got {cfg.max_completion_tokens}"
        )
    if cfg.chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {cfg.chunk}")
    if not (math.isfinite(float(cfg.grad_clip)) and float(cfg.grad_clip) >= 0.0):
        raise ValueError(f"grad_clip must be >= 0, got {cfg.grad_clip}")
    if cfg.cache_limit_gb is not None and not (
        math.isfinite(float(cfg.cache_limit_gb)) and float(cfg.cache_limit_gb) >= 0.0
    ):
        raise ValueError(
            f"cache_limit_gb must be finite and >= 0, got {cfg.cache_limit_gb}"
        )


def _resolved_lora_multiplier(cfg: RLConfig) -> tuple[float, float]:
    if cfg.scale is not None:
        mult = lora_scale(cfg.rank, scale=cfg.scale, rslora=cfg.rslora)
        return mult, float(cfg.scale)
    alpha = 2.0 * cfg.rank if cfg.lora_alpha is None else float(cfg.lora_alpha)
    mult = lora_scale(cfg.rank, alpha=alpha, rslora=cfg.rslora)
    return mult, mult


def _lr_schedule(
    learning_rate: float, total_updates: int, warmup_frac: float
) -> Callable[[mx.array], mx.array]:
    total = max(1, int(total_updates))
    warmup_steps = int(round(max(0.0, min(1.0, float(warmup_frac))) * total))
    lr = float(learning_rate)

    def sched(step):
        s = (
            step.astype(mx.float32)
            if isinstance(step, mx.array)
            else mx.array(float(step), dtype=mx.float32)
        )
        denom = float(max(1, total - warmup_steps))
        progress = mx.clip((s - float(warmup_steps)) / denom, 0.0, 1.0)
        cos_val = 0.5 * lr * (1.0 + mx.cos(math.pi * progress))
        if warmup_steps > 0:
            warm_val = lr * (s + 1.0) / float(warmup_steps)
            return mx.where(s < float(warmup_steps), warm_val, cos_val).astype(
                mx.float32
            )
        return cos_val.astype(mx.float32)

    return sched


def _build_optimizer(cfg: RLConfig, total_updates: int) -> Any:
    sched_a = _lr_schedule(cfg.learning_rate, total_updates, cfg.warmup)
    ratio = float(cfg.lora_plus_ratio)
    if ratio == 1.0:
        return optim.AdamW(learning_rate=sched_a, weight_decay=cfg.weight_decay)
    sched_b = _lr_schedule(cfg.learning_rate * ratio, total_updates, cfg.warmup)
    return optim.MultiOptimizer(
        [
            optim.AdamW(learning_rate=sched_b, weight_decay=cfg.weight_decay),
            optim.AdamW(learning_rate=sched_a, weight_decay=cfg.weight_decay),
        ],
        filters=[lambda p, _g: p == "lora_b" or p.endswith(".lora_b")],
    )


def _advance_skipped_step(opt: Any, model: Any, mu_steps: int) -> None:
    subs = getattr(opt, "optimizers", (opt,))
    if not any(
        set(getattr(sub, "state", None) or ()) - {"step", "learning_rate"}
        for sub in subs
    ):
        opt.init(model.trainable_parameters())
    for sub in subs:
        sub.state["step"] = sub.step + mu_steps
        mx.eval(sub.state["step"])


def _score_trajectories(
    trajs: Sequence[RolloutTrajectory],
    reward_fn: Callable[[dict[str, Any], RolloutTrajectory], float],
    on_reward_error: str,
) -> tuple[list[float], list[bool], int]:
    rewards: list[float] = []
    valid: list[bool] = []
    errors = 0
    for traj in trajs:
        try:
            raw = reward_fn(traj.meta, traj)
            if isinstance(raw, bool):
                raise ValueError(f"reward_fn returned bool {raw!r}; expected a number")
            r = float(raw)
            if not math.isfinite(r):
                raise ValueError(f"reward_fn returned non-finite value: {r}")
        except Exception as exc:
            errors += 1
            if on_reward_error == "abort":
                if isinstance(exc, RewardItemError):
                    raise
                raise RewardItemError(
                    f"reward_fn failed: {type(exc).__name__}: {exc}"
                ) from exc
            if on_reward_error == "mask":
                rewards.append(0.0)
                valid.append(False)
            else:
                rewards.append(0.0)
                valid.append(True)
            continue
        rewards.append(r)
        valid.append(True)
    return rewards, valid, errors


def _cache_by_traj(
    store: dict[int, mx.array],
    traj_slices: Sequence[tuple[int, int, int]],
    values: mx.array,
) -> None:
    for traj_idx, start, end in traj_slices:
        val = mx.stop_gradient(values[start:end])
        mx.eval(val)
        store[traj_idx] = val


def _gather_by_traj(
    store: dict[int, mx.array],
    traj_slices: Sequence[tuple[int, int, int]],
) -> mx.array:
    parts = [store[traj_idx] for traj_idx, _start, _end in traj_slices]
    return mx.concatenate(parts) if len(parts) > 1 else parts[0]


def _max_total_tokens(
    prompts: Sequence[dict[str, Any]], tokenizer: Any, cfg: RLConfig
) -> int:
    max_p = 0
    for item in prompts:
        _rendered, ids = render_prompt(
            item,
            tokenizer,
            system_prompt=cfg.system_prompt,
            thinking=cfg.thinking,
            apply_chat_template=cfg.apply_chat_template,
        )
        if len(ids) > max_p:
            max_p = len(ids)
    return max_p + int(cfg.max_completion_tokens)


def _remaining_eval_count(last_step_done: int, total_steps: int, eval_every: int, has_eval: bool) -> int:
    if not has_eval or last_step_done >= total_steps:
        return 0
    count = 0
    for s in range(last_step_done, total_steps - 1):
        if (s + 1) % eval_every == 0:
            count += 1
    return count + 1


def train_rl_model(
    model: Any,
    tokenizer: Any,
    model_config: Any,
    *,
    prompts: Sequence[dict[str, Any]],
    reward_fn: Callable[[dict[str, Any], RolloutTrajectory], float] | None = None,
    reward_worker: RewardWorker | None = None,
    config: RLConfig | None = None,
    out_path: str | None = None,
    base_arch: str | None = None,
    base_names: Any = None,
    model_identity: dict[str, Any] | None = None,
    outside_wired: float | None = None,
    unwired_pre: float | None = None,
    base_bytes: float = 0.0,
    should_stop: Callable[[], bool] | None = None,
    prepare_lora: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run RLVR training (``dr_grpo``, ``grpo``, or ``dapo``) on a loaded model."""
    cfg = config or RLConfig()
    validate_rl_config(cfg)
    if not prompts:
        raise ValueError("prompts must be non-empty")
    validate_prompt_items(
        prompts,
        system_prompt=cfg.system_prompt,
        thinking=cfg.thinking,
        apply_chat_template=cfg.apply_chat_template,
    )
    if cfg.eval_prompts:
        validate_prompt_items(
            cfg.eval_prompts,
            system_prompt=cfg.system_prompt,
            thinking=cfg.thinking,
            apply_chat_template=cfg.apply_chat_template,
        )
    has_cmd = reward_worker is not None or cfg.reward_cmd is not None
    if (reward_fn is None) == (not has_cmd):
        raise ValueError("provide exactly one of reward_fn and reward_cmd/reward_worker")
    log = log_fn or (lambda _msg: None)

    if out_path is not None:
        err = probe_writable(out_path)
        if err is not None:
            raise OSError(f"cannot write adapter to {out_path}: {err}")

    ckpt_path = Path(cfg.ckpt_dir).expanduser() if cfg.ckpt_dir is not None else None
    if ckpt_path is not None:
        check_ckpt_dir_ready(ckpt_path, resume=cfg.resume)

    from gmlx.tune.checkpoint import layer_list

    for layer in layer_list(model):
        why = getattr(type(layer), "_gmlx_checkpoint_refusal", None)
        if why:
            raise ValueError(
                f"RL training cannot run {type(layer).__name__} "
                f"(even with grad_checkpoint=False): {why}"
            )

    mx.random.seed(cfg.seed)
    multiplier, export_scale = _resolved_lora_multiplier(cfg)
    if prepare_lora:
        n_modules = prepare_lora_student(
            model,
            rank=cfg.rank,
            scale=multiplier,
            dropout=0.0,
            num_layers=cfg.num_layers,
            keys=cfg.keys,
            expert_lora=False,
        )
        if n_modules == 0:
            raise ValueError(
                "no module matched the requested LoRA keys; nothing would train"
            )
    else:
        from gmlx.tune.session import _is_lora_wrapper

        n_modules = sum(1 for _k, m in model.named_modules() if _is_lora_wrapper(m))

    if base_arch and base_names is not None:
        from gmlx.load.adapter import refusal_summary

        refused = adapter_refusals(
            model, base_arch=base_arch, base_names=base_names, keys=cfg.keys
        )
        if refused:
            raise ValueError(
                f"a GGUF adapter cannot hold {len(refused)} of the adapted "
                f"modules: {refusal_summary(refused)}"
            )

    inner = getattr(model, "language_model", model)
    head = head_spec_from_model(inner)

    n_trainable = sum(int(v.size) for _, v in tree_flatten(model.trainable_parameters()))
    lora_opt_bytes = float(n_trainable) * 16.0
    head_mod = head.module
    head_w = getattr(head_mod, "weight", None) if head_mod is not None else None
    if head_w is not None and head_w.dtype in (mx.float32, mx.bfloat16):
        head_cache_bytes = 0.0
    else:
        head_cache_bytes = float(head.V) * float(h_dim(inner)) * 2.0

    eval_prompts = list(cfg.eval_prompts or ())
    max_total = _max_total_tokens([*prompts, *eval_prompts], tokenizer, cfg)
    rollout_bs = (
        decode_batch()
        if cfg.rollout_batch_size is None
        else int(cfg.rollout_batch_size)
    )
    total_updates = max(1, int(cfg.steps) * int(cfg.mu_steps))
    opt = _build_optimizer(cfg, total_updates)

    ident = model_identity if model_identity is not None else {"arch": base_arch}
    fingerprint = rl_fingerprint(
        cfg,
        lora_mult=multiplier,
        model_ident=ident,
        prompts_hash=prompts_digest(prompts),
        rollout_batch_size=rollout_bs,
    )

    metrics: list[dict[str, Any]] = []
    eval_metrics: list[dict[str, Any]] = []
    stopped_early = False
    step0_gap: float | None = None
    start_step = 0
    steps_done = 0
    last_saved_step: int | None = None
    want_ent = float(cfg.entropy_coef) > 0.0

    def _ckpt_state(next_step: int) -> dict[str, Any]:
        return {
            "version": 1,
            "next_step": int(next_step),
            "seed": int(cfg.seed),
            "prompt_cursor": int(next_step * cfg.prompts_per_step),
            "step0_gap": step0_gap,
            "metrics": metrics,
            "eval_metrics": eval_metrics,
            "fingerprint": fingerprint,
        }

    with contextlib.ExitStack() as stack:
        active_worker = reward_worker
        if active_worker is None and cfg.reward_cmd is not None:
            active_worker = stack.enter_context(
                RewardWorker(cfg.reward_cmd, timeout=cfg.reward_timeout)
            )

        def _score_batch(
            step_idx: int, trajs: Sequence[RolloutTrajectory]
        ) -> tuple[list[float], list[bool], int]:
            try:
                if active_worker is not None:
                    return active_worker.score_batch(
                        step_idx, trajs, on_reward_error=cfg.on_reward_error
                    )
                assert reward_fn is not None
                return _score_trajectories(trajs, reward_fn, cfg.on_reward_error)
            except Exception:
                if ckpt_path is not None:
                    save_rl_checkpoint(ckpt_path, model, opt, _ckpt_state(step_idx))
                    log(f"[rl] saved checkpoint at step {step_idx} before aborting")
                else:
                    log(
                        "[rl] error during reward scoring; no checkpoint "
                        "directory configured, so no checkpoint was written"
                    )
                raise

        sess = stack.enter_context(
            TrainingSession(
                model,
                grad_checkpoint=cfg.grad_checkpoint,
                kv_bits=cfg.kv_bits,
                rollout_batch_size=rollout_bs,
                max_total_tokens=max_total,
                micro_batch=cfg.micro_batch,
                chunk=cfg.chunk,
                cache_limit_gb=cfg.cache_limit_gb,
                outside_wired=outside_wired,
                unwired_pre=unwired_pre,
                base_bytes=base_bytes,
                lora_opt_bytes=lora_opt_bytes,
                head_cache_bytes=head_cache_bytes,
                base_arch=base_arch,
                force=cfg.force,
                log_fn=log,
            )
        )

        probe_ids = mx.arange(1, min(9, head.V), dtype=mx.int32)[None]
        model.eval()
        pgap = head_parity_gap(model, head, probe_ids)
        if pgap > HEAD_PARITY_TOL:
            raise ValueError(
                f"head parity gap {pgap:.4f} exceeds tolerance {HEAD_PARITY_TOL}"
            )
        with sess.reference():
            bgap = head_backward_gap(model, head, probe_ids)
        if bgap > HEAD_PARITY_TOL:
            raise ValueError(
                f"head backward gap {bgap:.4f} exceeds tolerance {HEAD_PARITY_TOL}"
            )

        if cfg.resume:
            assert ckpt_path is not None
            saved = load_rl_checkpoint(ckpt_path, model, opt, fingerprint)
            start_step = int(saved["next_step"])
            steps_done = start_step
            metrics = list(saved.get("metrics") or [])
            eval_metrics = list(saved.get("eval_metrics") or [])
            step0_gap = saved.get("step0_gap")
            log(f"[rl] resumed from {ckpt_path / 'last'} at step {start_step}")

        def _run_eval(step_label: int) -> dict[str, Any]:
            te0 = time.perf_counter()
            with sess.rollout():
                etrajs, _estats = rollout_batch(
                    model,
                    tokenizer,
                    model_config,
                    eval_prompts,
                    group_size=1,
                    max_completion_tokens=cfg.max_completion_tokens,
                    rollout_batch_size=rollout_bs,
                    kv_bits=sess.effective_kv_bits,
                    seed=cfg.seed,
                    step=step_label,
                    greedy=True,
                    system_prompt=cfg.system_prompt,
                    thinking=cfg.thinking,
                    apply_chat_template=cfg.apply_chat_template,
                )
            er, ev, n_err = _score_batch(step_label, etrajs)
            valid_r = [r for r, ok in zip(er, ev) if ok]
            mean_r = sum(valid_r) / len(valid_r) if valid_r else 0.0
            mean_len = (
                sum(len(t.completion_ids) for t in etrajs) / len(etrajs)
                if etrajs
                else 0.0
            )
            trunc_frac = (
                sum(1 for t in etrajs if t.finish_reason == "length") / len(etrajs)
                if etrajs
                else 0.0
            )
            err_frac = float(n_err) / len(etrajs) if etrajs else 0.0
            eval_s = time.perf_counter() - te0
            erec = {
                "step": step_label,
                "eval_reward_mean": mean_r,
                "eval_mean_len": mean_len,
                "eval_truncated_frac": trunc_frac,
                "eval_error_frac": err_frac,
                "eval_s": eval_s,
            }
            eval_metrics.append(erec)
            log(
                f"[rl] eval step {step_label}: reward={mean_r:.4f} "
                f"len={mean_len:.1f} trunc={trunc_frac:.2f} "
                f"err={err_frac:.2f} ({eval_s:.1f}s)"
            )
            return erec

        if (
            eval_prompts
            and start_step == 0
            and not any(e.get("step") == 0 for e in eval_metrics)
            and not (should_stop and should_stop())
        ):
            _run_eval(0)

        step_durations: list[float] = []
        for step in range(start_step, cfg.steps):
            if should_stop is not None and should_stop():
                stopped_early = True
                break
            ts0 = time.perf_counter()
            batch_prompts = [
                prompts[(step * cfg.prompts_per_step + j) % len(prompts)]
                for j in range(cfg.prompts_per_step)
            ]
            group_ids = [
                p_idx
                for p_idx in range(len(batch_prompts))
                for _ in range(cfg.group_size)
            ]

            with sess.rollout():
                trajs, rstats = rollout_batch(
                    model,
                    tokenizer,
                    model_config,
                    batch_prompts,
                    group_size=cfg.group_size,
                    max_completion_tokens=cfg.max_completion_tokens,
                    rollout_batch_size=rollout_bs,
                    kv_bits=sess.effective_kv_bits,
                    seed=cfg.seed,
                    step=step,
                    greedy=False,
                    system_prompt=cfg.system_prompt,
                    thinking=cfg.thinking,
                    apply_chat_template=cfg.apply_chat_template,
                )

            tv0 = time.perf_counter()
            raw_rewards, reward_valid, n_err = _score_batch(step, trajs)
            verify_s = time.perf_counter() - tv0

            adj_rewards, kept, truncated = apply_overlong_handling(
                trajs,
                raw_rewards,
                reward_valid,
                handling=cfg.overlong_handling,
                max_completion_tokens=cfg.max_completion_tokens,
                overlong_buffer=cfg.overlong_buffer,
                overlong_max_penalty=cfg.overlong_max_penalty,
            )
            advantages, n_kept, zero_var_frac = compute_group_advantages(
                adj_rewards,
                kept,
                group_ids,
                algo=cfg.algo,
                norm_adv=cfg.norm_adv,
            )
            total_kept_tokens = sum(
                sum(1 for m in t.loss_mask if m)
                for t, ok in zip(trajs, kept)
                if ok
            )
            skip_zero = float(cfg.kl_beta) == 0.0 and not want_ent
            mbs = build_microbatches(
                trajs,
                advantages,
                kept,
                micro_batch=cfg.micro_batch,
                skip_zero_adv=skip_zero,
            )

            mean_len = (
                sum(len(t.completion_ids) for t in trajs) / len(trajs) if trajs else 0.0
            )
            trunc_frac = float(truncated) / len(trajs) if trajs else 0.0
            err_frac = float(n_err) / len(trajs) if trajs else 0.0
            valid_raw = [r for r, ok in zip(raw_rewards, reward_valid) if ok]
            r_mean = sum(valid_raw) / len(valid_raw) if valid_raw else 0.0
            r_var = (
                sum((r - r_mean) ** 2 for r in valid_raw) / len(valid_raw)
                if valid_raw
                else 0.0
            )
            rec: dict[str, Any] = {
                "step": step,
                "reward_mean": r_mean,
                "reward_std": math.sqrt(r_var),
                "mean_completion_len": mean_len,
                "truncated_frac": trunc_frac,
                "zero_var_group_frac": zero_var_frac,
                "reward_error_frac": err_frac,
                "n_kept": n_kept,
                "prefill_s": rstats.prefill_s,
                "decode_s": rstats.decode_s,
                "verify_s": verify_s,
                "ref_s": 0.0,
                "train_s": 0.0,
                "pg_loss": 0.0,
                "kl": 0.0,
                "entropy": 0.0,
                "clip_frac": 0.0,
                "tis_clip_frac": 0.0,
                "grad_norm": 0.0,
                "rollout_learner_gap": 0.0,
                "eta_s": 0.0,
                "all_truncated_step": int(n_kept == 0),
            }

            if not mbs:
                _advance_skipped_step(opt, model, cfg.mu_steps)
                if n_kept == 0:
                    if truncated == len(trajs) and trajs:
                        log(
                            f"[rl] step {step}: all_truncated_step=1; "
                            "raise max_completion_tokens"
                        )
                    else:
                        log(
                            f"[rl] step {step}: no kept trajectories "
                            f"(truncated={truncated}, reward_errors={n_err})"
                        )
            else:
                ref_logp_by_traj: dict[int, mx.array] = {}
                if float(cfg.kl_beta) > 0.0:
                    tr0 = time.perf_counter()
                    with sess.reference():
                        for mb in mbs:
                            hidden = trunk_hidden(inner, mb.input_ids)
                            mx.eval(hidden)
                            hg = gather_positions(hidden, mb.positions)
                            r_lp, _ = chunked_token_logprobs(
                                hg,
                                head,
                                mb.next_ids,
                                C=cfg.chunk,
                                temperature=1.0,
                                want_entropy=False,
                            )
                            _cache_by_traj(ref_logp_by_traj, mb.traj_slices, r_lp)
                    rec["ref_s"] = time.perf_counter() - tr0

                tt0 = time.perf_counter()
                old_logp_by_traj: dict[int, mx.array] = {}
                max_gap = 0.0
                tis_clipped_total = 0
                tis_tok_total = 0
                last_pg_loss = 0.0
                last_kl_sum = 0.0
                last_ent_sum = 0.0
                last_clipped = 0
                last_tok_total = 0
                last_gnorm = 0.0

                with sess.train_step():
                    for inner_pass in range(cfg.mu_steps):
                        acc_grads: Any = None
                        pass_pg_loss = 0.0
                        pass_kl_sum = 0.0
                        pass_ent_sum = 0.0
                        pass_clipped = 0
                        pass_tok_total = 0
                        for mb in mbs:
                            hidden = trunk_hidden(inner, mb.input_ids)
                            mx.eval(hidden)
                            hg = gather_positions(hidden, mb.positions)
                            logp, ent = chunked_token_logprobs(
                                hg,
                                head,
                                mb.next_ids,
                                C=cfg.chunk,
                                temperature=1.0,
                                want_entropy=want_ent,
                            )
                            if inner_pass == 0:
                                _cache_by_traj(old_logp_by_traj, mb.traj_slices, logp)
                                old_chunk = mx.stop_gradient(logp)
                                gap_val = float(
                                    mx.abs(logp - mb.token_rollout_logprobs)
                                    .max()
                                    .item()
                                )
                                if gap_val > max_gap:
                                    max_gap = gap_val
                            else:
                                old_chunk = _gather_by_traj(
                                    old_logp_by_traj, mb.traj_slices
                                )
                            ref_chunk = (
                                _gather_by_traj(ref_logp_by_traj, mb.traj_slices)
                                if float(cfg.kl_beta) > 0.0
                                else None
                            )

                            if want_ent:
                                assert ent is not None

                                def _mb_loss_ent(
                                    lp,
                                    e_arr,
                                    _adv=mb.token_advantages,
                                    _old=old_chunk,
                                    _rlp=mb.token_rollout_logprobs,
                                    _inv=mb.token_inv_lengths,
                                    _ref=ref_chunk,
                                ):
                                    return rlvr_loss(
                                        lp,
                                        _adv,
                                        old_logp=_old,
                                        rollout_logp=_rlp,
                                        algo=cfg.algo,
                                        n_kept=n_kept,
                                        max_completion_tokens=cfg.max_completion_tokens,
                                        total_kept_tokens=total_kept_tokens,
                                        token_inv_lengths=_inv,
                                        tis_cap=cfg.tis_cap,
                                        clip_low=cfg.clip_low,
                                        clip_high=cfg.clip_high,
                                        ref_logp=_ref,
                                        kl_beta=cfg.kl_beta,
                                        entropy=e_arr,
                                        entropy_coef=cfg.entropy_coef,
                                    )

                                loss, (d_logp, d_ent) = mx.value_and_grad(
                                    _mb_loss_ent, argnums=(0, 1)
                                )(logp, ent)
                                mx.eval(loss, d_logp, d_ent)
                            else:

                                def _mb_loss_no_ent(
                                    lp,
                                    _adv=mb.token_advantages,
                                    _old=old_chunk,
                                    _rlp=mb.token_rollout_logprobs,
                                    _inv=mb.token_inv_lengths,
                                    _ref=ref_chunk,
                                ):
                                    return rlvr_loss(
                                        lp,
                                        _adv,
                                        old_logp=_old,
                                        rollout_logp=_rlp,
                                        algo=cfg.algo,
                                        n_kept=n_kept,
                                        max_completion_tokens=cfg.max_completion_tokens,
                                        total_kept_tokens=total_kept_tokens,
                                        token_inv_lengths=_inv,
                                        tis_cap=cfg.tis_cap,
                                        clip_low=cfg.clip_low,
                                        clip_high=cfg.clip_high,
                                        ref_logp=_ref,
                                        kl_beta=cfg.kl_beta,
                                        entropy=None,
                                        entropy_coef=0.0,
                                    )

                                loss, d_logp = mx.value_and_grad(
                                    _mb_loss_no_ent, argnums=0
                                )(logp)
                                d_ent = None
                                mx.eval(loss, d_logp)

                            (
                                pg_c,
                                kl_s,
                                ent_s,
                                clip_c,
                                tis_c,
                                n_tok,
                            ) = rlvr_token_stats(
                                logp,
                                mb.token_advantages,
                                old_logp=old_chunk,
                                rollout_logp=mb.token_rollout_logprobs,
                                algo=cfg.algo,
                                n_kept=n_kept,
                                max_completion_tokens=cfg.max_completion_tokens,
                                total_kept_tokens=total_kept_tokens,
                                token_inv_lengths=mb.token_inv_lengths,
                                tis_cap=cfg.tis_cap,
                                clip_low=cfg.clip_low,
                                clip_high=cfg.clip_high,
                                ref_logp=ref_chunk,
                                entropy=ent,
                            )
                            pass_pg_loss += pg_c
                            pass_kl_sum += kl_s
                            pass_ent_sum += ent_s
                            pass_clipped += clip_c
                            pass_tok_total += n_tok
                            if inner_pass == 0:
                                tis_clipped_total += tis_c
                                tis_tok_total += n_tok

                            dh = chunked_token_logprobs_vjp(
                                hg,
                                head,
                                mb.next_ids,
                                d_logp=d_logp,
                                d_entropy=d_ent,
                                C=cfg.chunk,
                                temperature=1.0,
                            )
                            mx.eval(dh)

                            def _trunk_loss(
                                mdl,
                                _inp=mb.input_ids,
                                _pos=mb.positions,
                                _loss=loss,
                                _dh=dh,
                            ):
                                h = trunk_hidden(
                                    getattr(mdl, "language_model", mdl), _inp
                                )
                                return trunk_surrogate(h, _pos, head, _loss, _dh)

                            with sess.grad_checkpoint_enabled():
                                _val, grads = nn.value_and_grad(model, _trunk_loss)(
                                    model
                                )
                                mx.eval(grads)
                            acc_grads = (
                                grads
                                if acc_grads is None
                                else tree_map(mx.add, acc_grads, grads)
                            )

                        if cfg.grad_clip > 0.0:
                            acc_grads, gnorm = optim.clip_grad_norm(
                                acc_grads, cfg.grad_clip
                            )
                            last_gnorm = float(gnorm.item())
                        else:
                            sq = sum(
                                float(mx.sum(g.astype(mx.float32) * g.astype(mx.float32)).item())
                                for _k, g in tree_flatten(acc_grads)
                            )
                            last_gnorm = math.sqrt(sq)
                        opt.update(model, acc_grads)
                        mx.eval(model.trainable_parameters(), opt.state)
                        mx.clear_cache()

                        last_pg_loss = pass_pg_loss
                        last_kl_sum = pass_kl_sum
                        last_ent_sum = pass_ent_sum
                        last_clipped = pass_clipped
                        last_tok_total = pass_tok_total

                rec["train_s"] = time.perf_counter() - tt0
                rec["pg_loss"] = last_pg_loss
                rec["kl"] = (
                    last_kl_sum / float(last_tok_total) if last_tok_total > 0 else 0.0
                )
                rec["entropy"] = (
                    last_ent_sum / float(last_tok_total) if last_tok_total > 0 else 0.0
                )
                rec["clip_frac"] = (
                    float(last_clipped) / float(last_tok_total)
                    if last_tok_total > 0
                    else 0.0
                )
                rec["tis_clip_frac"] = (
                    float(tis_clipped_total) / float(tis_tok_total)
                    if tis_tok_total > 0
                    else 0.0
                )
                rec["grad_norm"] = last_gnorm
                rec["rollout_learner_gap"] = max_gap
                if step0_gap is None:
                    step0_gap = max_gap
                elif max_gap > 5.0 * step0_gap and max_gap > 0.05:
                    msg = (
                        f"rollout_learner_gap spiked to {max_gap:.4f} "
                        f"(step-0 baseline {step0_gap:.4f})"
                    )
                    if cfg.strict_gap_guard:
                        raise RuntimeError(msg)
                    log(f"[rl] warn: {msg}")

            step_durations.append(time.perf_counter() - ts0)
            avg_step_s = sum(step_durations) / len(step_durations)
            avg_eval_s = (
                sum(e["eval_s"] for e in eval_metrics) / len(eval_metrics)
                if eval_metrics
                else 0.0
            )
            rem_steps = max(0, cfg.steps - (step + 1))
            rem_evals = _remaining_eval_count(
                step + 1, cfg.steps, cfg.eval_every, bool(eval_prompts)
            )
            rec["eta_s"] = rem_steps * avg_step_s + rem_evals * avg_eval_s
            metrics.append(rec)
            steps_done = step + 1
            log(
                f"[rl] step {step}: reward={rec['reward_mean']:.3f} "
                f"len={rec['mean_completion_len']:.1f} "
                f"trunc={rec['truncated_frac']:.2f} "
                f"loss={rec['pg_loss']:.4f} kl={rec['kl']:.4f} "
                f"gap={rec['rollout_learner_gap']:.4f} "
                f"eta={rec['eta_s']:.0f}s"
            )

            if (
                eval_prompts
                and (step + 1) % cfg.eval_every == 0
                and (step + 1) < cfg.steps
                and not (should_stop and should_stop())
            ):
                _run_eval(step + 1)
            if (
                ckpt_path is not None
                and (step + 1) % cfg.save_every == 0
                and (step + 1) < cfg.steps
            ):
                save_rl_checkpoint(ckpt_path, model, opt, _ckpt_state(steps_done))
                last_saved_step = steps_done
            if should_stop is not None and should_stop():
                stopped_early = True
                break

        if (
            not stopped_early
            and eval_prompts
            and (not eval_metrics or eval_metrics[-1]["step"] != steps_done)
        ):
            _run_eval(steps_done)

        if ckpt_path is not None and last_saved_step != steps_done:
            save_rl_checkpoint(ckpt_path, model, opt, _ckpt_state(steps_done))

        memory_plan = sess.memory_plan

    if out_path is not None and base_arch is not None:
        n_saved = save_trained_adapter(
            model,
            model_config,
            base_arch=base_arch,
            out_path=out_path,
            scale=export_scale,
            rank=cfg.rank,
            keys=cfg.keys,
            base_names=base_names,
        )
        n_modules = n_saved

    return {
        "out_path": out_path,
        "n_modules": n_modules,
        "metrics": metrics,
        "eval_metrics": eval_metrics,
        "memory_plan": memory_plan,
        "stopped_early": stopped_early,
        "steps_completed": steps_done,
    }


def train_rl(
    model_path: str,
    *,
    prompts: Sequence[dict[str, Any]],
    reward_fn: Callable[[dict[str, Any], RolloutTrajectory], float] | None = None,
    out_path: str,
    config: RLConfig | None = None,
    should_stop: Callable[[], bool] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[str, int]:
    """Load a resident GGUF model, run RLVR, and export a GGUF LoRA adapter."""
    cfg = config or RLConfig()
    validate_rl_config(cfg)
    if not prompts:
        raise ValueError("prompts must be non-empty")
    validate_prompt_items(
        prompts,
        system_prompt=cfg.system_prompt,
        thinking=cfg.thinking,
        apply_chat_template=cfg.apply_chat_template,
    )
    if cfg.eval_prompts:
        validate_prompt_items(
            cfg.eval_prompts,
            system_prompt=cfg.system_prompt,
            thinking=cfg.thinking,
            apply_chat_template=cfg.apply_chat_template,
        )
    if (reward_fn is None) == (cfg.reward_cmd is None):
        raise ValueError("provide exactly one of reward_fn and config.reward_cmd")
    err = probe_writable(out_path)
    if err is not None:
        raise OSError(f"cannot write adapter to {out_path}: {err}")
    ckpt_path = Path(cfg.ckpt_dir).expanduser() if cfg.ckpt_dir is not None else None
    if ckpt_path is not None:
        check_ckpt_dir_ready(ckpt_path, resume=cfg.resume)

    import os

    import gmlx.load.loadlog as loadlog
    from gmlx.load import expert_store
    from gmlx.load.adapter import base_tensor_names
    from gmlx.load.loader import load_model
    from gmlx.load.preflight import find_split_shards, preflight
    from gmlx.serve import capacity, kernel_vm

    resolved, _note, res_err = resolve_model_arg(model_path)
    if res_err is not None:
        raise ValueError(res_err)

    base_arch = preflight(resolved, hf_source=cfg.hf_source).arch
    ident = model_file_identity(resolved, base_arch=base_arch)
    if cfg.resume and ckpt_path is not None:
        multiplier, _export_scale = _resolved_lora_multiplier(cfg)
        rollout_bs = (
            decode_batch()
            if cfg.rollout_batch_size is None
            else int(cfg.rollout_batch_size)
        )
        expected_fp = rl_fingerprint(
            cfg,
            lora_mult=multiplier,
            model_ident=ident,
            prompts_hash=prompts_digest(prompts),
            rollout_batch_size=rollout_bs,
        )
        check_ckpt_fingerprint(ckpt_path, expected_fp)

    with contextlib.ExitStack() as stack:
        worker: RewardWorker | None = None
        if cfg.reward_cmd is not None:
            worker = stack.enter_context(
                RewardWorker(cfg.reward_cmd, timeout=cfg.reward_timeout)
            )

        outside = capacity.note_outside_wired()
        unwired_pre = kernel_vm.unwired_bytes()
        base_names = base_tensor_names(resolved)
        shards = find_split_shards(resolved) if os.path.isfile(resolved) else []
        base_bytes = (
            float(sum(os.path.getsize(p) for p in shards))
            if shards
            else (
                float(os.path.getsize(resolved)) if os.path.isfile(resolved) else 0.0
            )
        )

        with loadlog.load_ui(False, resolved), expert_store.off("training"):
            model, model_config, tokenizer = load_model(
                resolved, hf_source=cfg.hf_source
            )

        summary = train_rl_model(
            model,
            tokenizer,
            model_config,
            prompts=prompts,
            reward_fn=reward_fn,
            reward_worker=worker,
            config=cfg,
            out_path=out_path,
            base_arch=base_arch,
            base_names=base_names,
            model_identity=ident,
            outside_wired=outside,
            unwired_pre=unwired_pre,
            base_bytes=base_bytes,
            should_stop=should_stop,
            prepare_lora=True,
            log_fn=log_fn,
        )
    return out_path, int(summary["n_modules"])
