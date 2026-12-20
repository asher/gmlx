"""Provisional internal RLVR core (Dr.GRPO over frozen K-quant LoRA).

This slice supports on-policy ``dr_grpo`` with ``kl_beta=0.0``, ``mu_steps=1``,
``overlong_handling="mask"``, ``dropout=0.0``, and in-process Python reward
callbacks. Features scheduled for follow-up are explicitly refused at preflight
so no config field acts as a silent no-op.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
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
from gmlx.tune.rl_losses import (
    build_microbatches,
    dr_grpo_advantages,
    dr_grpo_loss,
)
from gmlx.tune.session import TrainingSession

__all__ = ["RLConfig", "RolloutTrajectory", "train_rl", "train_rl_model", "validate_rl_config"]

_FORBIDDEN_HEAD_KEYS = frozenset({"lm_head", "output.weight"})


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
    kl_beta: float = 0.0
    tis_cap: float | None = None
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
    """Validate RLVR config and refuse every unimplemented deferred option."""
    if cfg.algo != "dr_grpo":
        raise ValueError(
            f"unsupported algo {cfg.algo!r} in this build; only 'dr_grpo' is supported"
        )
    if float(cfg.kl_beta) != 0.0:
        raise ValueError(
            f"kl_beta={cfg.kl_beta} is not supported yet (expected 0.0)"
        )
    if int(cfg.mu_steps) != 1:
        raise ValueError(
            f"mu_steps={cfg.mu_steps} is not supported yet (expected 1)"
        )
    if cfg.overlong_handling != "mask":
        raise ValueError(
            f"overlong_handling={cfg.overlong_handling!r} is not supported yet; "
            "only 'mask' is supported"
        )
    if cfg.eval_prompts is not None:
        raise ValueError("eval_prompts is not supported yet (expected None)")
    if cfg.tis_cap is not None and float(cfg.tis_cap) != 0.0:
        raise ValueError(
            f"tis_cap={cfg.tis_cap} is not supported yet (expected None or 0)"
        )
    if float(cfg.entropy_coef) != 0.0:
        raise ValueError(
            f"entropy_coef={cfg.entropy_coef} is not supported yet (expected 0.0)"
        )
    if cfg.rslora:
        raise ValueError("rslora=True is not supported yet (expected False)")
    if float(cfg.lora_plus_ratio) != 1.0:
        raise ValueError(
            f"lora_plus_ratio={cfg.lora_plus_ratio} is not supported yet (expected 1.0)"
        )
    if cfg.reward_cmd is not None:
        raise ValueError("reward_cmd is not supported yet (use in-process reward_fn)")
    if cfg.ckpt_dir is not None or cfg.resume:
        raise ValueError(
            "ckpt_dir and resume are not supported yet "
            "(expected ckpt_dir=None, resume=False)"
        )
    if float(cfg.dropout) != 0.0:
        raise ValueError(f"RL training requires dropout=0.0, got {cfg.dropout}")
    if cfg.on_reward_error not in ("abort", "mask", "zero"):
        raise ValueError(
            f"on_reward_error must be 'abort', 'mask', or 'zero', "
            f"got {cfg.on_reward_error!r}"
        )
    if cfg.lora_alpha is not None and cfg.scale is not None:
        raise ValueError("specify at most one of lora_alpha and scale")
    if cfg.lora_alpha is not None and not (math.isfinite(float(cfg.lora_alpha)) and float(cfg.lora_alpha) > 0.0):
        raise ValueError(f"lora_alpha must be > 0, got {cfg.lora_alpha}")
    if cfg.scale is not None and not (math.isfinite(float(cfg.scale)) and float(cfg.scale) > 0.0):
        raise ValueError(f"scale must be > 0, got {cfg.scale}")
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
        return lora_scale(cfg.rank, scale=cfg.scale), float(cfg.scale)
    alpha = 2.0 * cfg.rank if cfg.lora_alpha is None else float(cfg.lora_alpha)
    mult = lora_scale(cfg.rank, alpha=alpha)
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
            r = float(reward_fn(traj.meta, traj))
            if not math.isfinite(r):
                raise ValueError(f"reward_fn returned non-finite value: {r}")
        except Exception:
            errors += 1
            if on_reward_error == "abort":
                raise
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


def _cache_old_logp(
    store: dict[int, mx.array],
    traj_slices: Sequence[tuple[int, int, int]],
    logp: mx.array,
) -> None:
    for traj_idx, start, end in traj_slices:
        val = mx.stop_gradient(logp[start:end])
        mx.eval(val)
        store[traj_idx] = val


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


def train_rl_model(
    model: Any,
    tokenizer: Any,
    model_config: Any,
    *,
    prompts: Sequence[dict[str, Any]],
    reward_fn: Callable[[dict[str, Any], RolloutTrajectory], float],
    config: RLConfig | None = None,
    out_path: str | None = None,
    base_arch: str | None = None,
    base_names: Any = None,
    outside_wired: float | None = None,
    unwired_pre: float | None = None,
    base_bytes: float = 0.0,
    should_stop: Callable[[], bool] | None = None,
    prepare_lora: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run Dr.GRPO training on an already-loaded model."""
    cfg = config or RLConfig()
    validate_rl_config(cfg)
    if not prompts:
        raise ValueError("prompts must be non-empty")
    log = log_fn or (lambda _msg: None)

    if out_path is not None:
        err = probe_writable(out_path)
        if err is not None:
            raise OSError(f"cannot write adapter to {out_path}: {err}")

    from gmlx.tune.checkpoint import layer_list

    for layer in layer_list(model):
        why = getattr(type(layer), "_gmlx_checkpoint_refusal", None)
        if why:
            raise ValueError(
                f"RL training cannot run {type(layer).__name__} "
                f"(even with grad_checkpoint=False): {why}"
            )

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
    from gmlx.tune.head import h_dim

    n_trainable = sum(int(v.size) for _, v in tree_flatten(model.trainable_parameters()))
    lora_opt_bytes = float(n_trainable) * 16.0
    head_mod = head.module
    head_w = getattr(head_mod, "weight", None) if head_mod is not None else None
    if head_w is not None and head_w.dtype in (mx.float32, mx.bfloat16):
        head_cache_bytes = 0.0
    else:
        head_cache_bytes = float(head.V) * float(h_dim(inner)) * 2.0

    max_total = _max_total_tokens(prompts, tokenizer, cfg)
    rollout_bs = (
        decode_batch()
        if cfg.rollout_batch_size is None
        else int(cfg.rollout_batch_size)
    )
    total_updates = max(1, int(cfg.steps) * int(cfg.mu_steps))
    sched = _lr_schedule(cfg.learning_rate, total_updates, cfg.warmup)
    opt = optim.AdamW(learning_rate=sched, weight_decay=cfg.weight_decay)

    metrics: list[dict[str, Any]] = []
    stopped_early = False
    step0_gap: float | None = None

    with TrainingSession(
        model,
        grad_checkpoint=cfg.grad_checkpoint,
        kv_bits=cfg.kv_bits,
        rollout_batch_size=rollout_bs,
        max_total_tokens=max_total,
        cache_limit_gb=cfg.cache_limit_gb,
        outside_wired=outside_wired,
        unwired_pre=unwired_pre,
        base_bytes=base_bytes,
        lora_opt_bytes=lora_opt_bytes,
        head_cache_bytes=head_cache_bytes,
    ) as sess:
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

        for step in range(cfg.steps):
            if should_stop is not None and should_stop():
                stopped_early = True
                break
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
            rewards, reward_valid, n_err = _score_trajectories(
                trajs, reward_fn, cfg.on_reward_error
            )
            verify_s = time.perf_counter() - tv0

            kept: list[bool] = []
            truncated = 0
            for traj, ok in zip(trajs, reward_valid):
                is_trunc = traj.finish_reason == "length"
                if is_trunc:
                    truncated += 1
                keep_i = bool(ok and not is_trunc)
                if not keep_i:
                    traj.loss_mask = [0] * len(traj.completion_ids)
                kept.append(keep_i)

            advantages, n_kept, zero_var_frac = dr_grpo_advantages(
                rewards, kept, group_ids
            )
            mbs = build_microbatches(
                trajs,
                advantages,
                kept,
                micro_batch=cfg.micro_batch,
                skip_zero_adv=True,
            )

            mean_len = (
                sum(len(t.completion_ids) for t in trajs) / len(trajs) if trajs else 0.0
            )
            trunc_frac = float(truncated) / len(trajs) if trajs else 0.0
            err_frac = float(n_err) / len(trajs) if trajs else 0.0
            r_mean = sum(rewards) / len(rewards) if rewards else 0.0
            r_var = (
                sum((r - r_mean) ** 2 for r in rewards) / len(rewards)
                if rewards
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
                "all_truncated_step": int(n_kept == 0),
            }

            if not mbs:
                _advance_skipped_step(opt, model, cfg.mu_steps)
                if n_kept == 0:
                    log(
                        f"[rl] step {step}: all_truncated_step=1; "
                        "raise max_completion_tokens"
                    )
                metrics.append(rec)
                if should_stop is not None and should_stop():
                    stopped_early = True
                    break
                continue

            tt0 = time.perf_counter()
            old_logp_by_traj: dict[int, mx.array] = {}
            acc_grads: Any = None
            total_loss = 0.0
            max_gap = 0.0

            with sess.train_step():
                for mb in mbs:
                    hidden = trunk_hidden(inner, mb.input_ids)
                    mx.eval(hidden)
                    hg = gather_positions(hidden, mb.positions)
                    logp, _ent = chunked_token_logprobs(
                        hg,
                        head,
                        mb.next_ids,
                        C=cfg.chunk,
                        temperature=1.0,
                        want_entropy=False,
                    )
                    _cache_old_logp(old_logp_by_traj, mb.traj_slices, logp)
                    gap_val = float(
                        mx.abs(logp - mb.token_rollout_logprobs).max().item()
                    )
                    if gap_val > max_gap:
                        max_gap = gap_val

                    def _mb_loss(lp, _adv=mb.token_advantages):
                        return dr_grpo_loss(
                            lp,
                            _adv,
                            n_kept=n_kept,
                            max_completion_tokens=cfg.max_completion_tokens,
                        )

                    loss, d_logp = mx.value_and_grad(_mb_loss)(logp)
                    mx.eval(loss, d_logp)
                    total_loss += float(loss.item())
                    dh = chunked_token_logprobs_vjp(
                        hg,
                        head,
                        mb.next_ids,
                        d_logp=d_logp,
                        d_entropy=None,
                        C=cfg.chunk,
                        temperature=1.0,
                    )
                    mx.eval(dh)

                    def _trunk_loss(mdl, _inp=mb.input_ids, _pos=mb.positions, _loss=loss, _dh=dh):
                        h = trunk_hidden(getattr(mdl, "language_model", mdl), _inp)
                        return trunk_surrogate(h, _pos, head, _loss, _dh)

                    with sess.grad_checkpoint_enabled():
                        _val, grads = nn.value_and_grad(model, _trunk_loss)(model)
                        mx.eval(grads)
                    acc_grads = (
                        grads
                        if acc_grads is None
                        else tree_map(mx.add, acc_grads, grads)
                    )

                if cfg.grad_clip > 0.0:
                    acc_grads, gnorm = optim.clip_grad_norm(acc_grads, cfg.grad_clip)
                    rec["grad_norm"] = float(gnorm.item())
                opt.update(model, acc_grads)
                mx.eval(model.trainable_parameters(), opt.state)
                mx.clear_cache()

            rec["train_s"] = time.perf_counter() - tt0
            rec["pg_loss"] = total_loss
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
            metrics.append(rec)
            if should_stop is not None and should_stop():
                stopped_early = True
                break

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
        "stopped_early": stopped_early,
        "steps_completed": len(metrics),
    }


def train_rl(
    model_path: str,
    *,
    prompts: Sequence[dict[str, Any]],
    reward_fn: Callable[[dict[str, Any], RolloutTrajectory], float],
    out_path: str,
    config: RLConfig | None = None,
    should_stop: Callable[[], bool] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[str, int]:
    """Load a resident GGUF model, run Dr.GRPO, and export a GGUF LoRA adapter."""
    cfg = config or RLConfig()
    validate_rl_config(cfg)
    err = probe_writable(out_path)
    if err is not None:
        raise OSError(f"cannot write adapter to {out_path}: {err}")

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

    outside = capacity.note_outside_wired()
    unwired_pre = kernel_vm.unwired_bytes()
    base_arch = preflight(resolved, hf_source=cfg.hf_source).arch
    base_names = base_tensor_names(resolved)
    shards = find_split_shards(resolved) if os.path.isfile(resolved) else []
    base_bytes = float(sum(os.path.getsize(p) for p in shards)) if shards else (
        float(os.path.getsize(resolved)) if os.path.isfile(resolved) else 0.0
    )

    with loadlog.load_ui(False, resolved), expert_store.off("training"):
        model, model_config, tokenizer = load_model(resolved, hf_source=cfg.hf_source)

    summary = train_rl_model(
        model,
        tokenizer,
        model_config,
        prompts=prompts,
        reward_fn=reward_fn,
        config=cfg,
        out_path=out_path,
        base_arch=base_arch,
        base_names=base_names,
        outside_wired=outside,
        unwired_pre=unwired_pre,
        base_bytes=base_bytes,
        should_stop=should_stop,
        prepare_lora=True,
        log_fn=log_fn,
    )
    return out_path, int(summary["n_modules"])
