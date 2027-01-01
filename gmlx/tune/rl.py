"""RL post-training core (Dr.GRPO, GRPO, DAPO, DPO, SimPO, and ES over frozen K-quant LoRA)."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import json
import math
import os
import random
import re
import shlex
import sys
import sysconfig
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

from gmlx.gen.rollout import (
    RolloutTrajectory,
    build_multiturn_formatter,
    render_prompt,
    rollout_batch,
    rollout_multiturn_batch,
)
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
    is_all_keys,
    lora_scale,
    prepare_lora_student,
    probe_writable,
    resolve_dense_keys,
    resolve_model_arg,
    save_trained_adapter,
    validate_keys_arg,
)
from gmlx.tune.init_adapter import prepare_lora_student_from_init
from gmlx.tune.cvec_train import (
    parse_cvec_layers_syntax,
    prepare_cvec_student,
    save_trained_cvec,
)
from gmlx.tune.tiny_lora import (
    frozen_adapter_nbytes,
    prepare_tinylora_student,
    prepare_vera_student,
    sync_tied_tinylora_grads,
    tinylora_tie_groups,
)
from gmlx.tune.rl_ckpt import (
    adapter_file_identity,
    check_ckpt_dir_ready,
    check_ckpt_fingerprint,
    effective_dpo_beta,
    effective_learning_rate,
    effective_max_turns,
    effective_steps,
    load_rl_checkpoint,
    model_file_identity,
    prompts_digest,
    rl_fingerprint,
    save_rl_checkpoint,
)
from gmlx.tune.rl_env import (
    EnvItemError,
    EnvStepInput,
    EnvStepOutput,
    EnvWorker,
    EnvWorkerError,
    coerce_env_outputs,
)
from gmlx.tune.rl_losses import (
    PairMicroBatch,
    PreferencePair,
    apply_overlong_handling,
    build_microbatches,
    build_pair_microbatches,
    compute_group_advantages,
    dpo_loss,
    preference_batch_stats,
    rlvr_loss,
    rlvr_token_stats,
    select_online_pairs,
    simpo_loss,
)
from gmlx.tune.rl_es import (
    ES_LARGE_PARAM_WARN_THRESHOLD,
    ESArmResult,
    ESMasterState,
    build_es_master_state,
    run_es_step,
    sync_es_master_from_dict,
)
from gmlx.tune.rl_preflight import resolve_base_bytes
from gmlx.tune.rl_reward import (
    RewardItemError,
    RewardWorker,
    validate_dpo_pair_items,
    validate_prompt_items,
    validate_stratify_key,
)
from gmlx.tune.session import TrainingSession

__all__ = [
    "PromptOrderSchedule",
    "RLConfig",
    "RolloutTrajectory",
    "eval_rl",
    "eval_rl_model",
    "train_rl",
    "train_rl_model",
    "validate_rl_config",
]

_FORBIDDEN_HEAD_KEYS = frozenset({"lm_head", "output.weight"})
_SUPPORTED_ALGOS = ("dr_grpo", "grpo", "dapo", "dpo", "simpo", "es")
_PREF_ALGOS = ("dpo", "simpo")
_SUPPORTED_OVERLONG = ("mask", "soft_penalty", "keep")
_SUPPORTED_ADAPTER_TYPES = ("lora", "vera", "tinylora", "cvec")
_SUPPORTED_PROMPT_ORDERS = ("sequential", "shuffle", "stratified")


@dataclass
class RLConfig:
    algo: str = "dr_grpo"
    stream_experts: bool = False
    es_sigma: float = 1e-3
    es_pop: int = 8
    steps: int | None = None
    epochs: float | None = None
    prompts_per_step: int = 4
    prompt_order: str = "sequential"
    stratify_key: str | None = None
    group_size: int = field(default=None)  # type: ignore[assignment]
    rollout_batch_size: int | None = None
    micro_batch: int = 1
    mu_steps: int = 1
    max_completion_tokens: int = 1024
    overlong_handling: str = "mask"
    overlong_buffer: int = 256
    overlong_max_penalty: float = 1.0
    norm_adv: bool | None = None
    kl_beta: float = 0.0
    dpo_beta: float | None = None
    simpo_gamma: float = 0.5
    temperature: float = 1.0
    top_p: float = 1.0
    eval_only: bool = False
    tis_cap: float | None = 2.0
    clip_low: float = 0.2
    clip_high: float = 0.28
    entropy_coef: float = 0.0
    rank: int | None = None
    lora_alpha: float | None = None
    scale: float | None = None
    rslora: bool = False
    adapter_type: str = field(default=None)  # type: ignore[assignment]
    vera_d_init: float = 0.1
    tinylora_u: int = 1
    tinylora_tie: int = 1
    cvec_layers: str | None = None
    init_adapter: str | None = None
    rescale_init_scale: bool = False
    stack_init_adapter: bool = False
    export_delta_only: bool = False
    expert_lora: bool = False
    expert_rank: int | None = None
    learning_rate: float | None = None
    lora_plus_ratio: float = 1.0
    warmup: float = 0.05
    weight_decay: float = 0.0
    grad_clip: float | None = None
    dropout: float = 0.0
    num_layers: int | None = None
    keys: tuple[str, ...] | None = LORA_KEYS
    grad_checkpoint: bool = True
    kv_bits: int | None = None
    system_prompt: str | None = None
    thinking: str | None = None
    reasoning_effort: str | None = None
    apply_chat_template: bool = True
    eval_prompts: Sequence[dict[str, Any]] | None = None
    eval_dpo_pairs: Sequence[dict[str, Any]] | None = None
    eval_every: int = 25
    best_adapter_out: str | None = None
    save_adapter_every: int | None = None
    rollouts_out: str | None = None
    rft_out: str | None = None
    rft_min_reward: float = 1.0
    metrics_out: str | None = None
    reward_cmd: str | Sequence[str] | None = None
    reward_timeout: float = 30.0
    on_reward_error: str = "abort"
    env_cmd: str | Sequence[str] | None = None
    env_timeout: float = 60.0
    on_env_error: str = "abort"
    max_turns: int | None = None
    max_obs_tokens: int = 512
    max_episode_tokens: int | None = None
    ckpt_dir: str | None = None
    save_every: int = 25
    resume: bool = False
    seed: int = 0
    cache_limit_gb: float | None = None
    force: bool = False
    chunk: int = 512
    strict_gap_guard: bool = False
    hf_source: str | None = None
    _defaulted_adapter_type: bool = field(
        default=False, init=False, repr=False, compare=False
    )
    _defaulted_group_size: bool = field(
        default=False, init=False, repr=False, compare=False
    )
    _defaulted_grad_clip: bool = field(
        default=False, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.adapter_type is None:
            self._defaulted_adapter_type = True
            self.adapter_type = (
                "tinylora" if (self.algo == "es" and not self.eval_only) else "lora"
            )
        if self.group_size is None:
            self._defaulted_group_size = True
            self.group_size = 1 if (self.algo == "es" or self.eval_only) else 8
        if self.algo != "es" and not self.eval_only and self.grad_clip is None:
            self._defaulted_grad_clip = True
            self.grad_clip = 1.0


def _promote_eval_only_config(config: RLConfig | None) -> RLConfig:
    """Promote ``config`` to ``eval_only=True``, resetting auto-defaulted training fields."""
    if config is None:
        return RLConfig(eval_only=True)
    if config.eval_only:
        return config
    overrides: dict[str, Any] = {"eval_only": True}
    if config._defaulted_adapter_type:
        overrides["adapter_type"] = None
    if config._defaulted_group_size:
        overrides["group_size"] = None
    if config._defaulted_grad_clip:
        overrides["grad_clip"] = None
    return dataclasses.replace(config, **overrides)


_effective_dpo_beta = effective_dpo_beta
_effective_learning_rate = effective_learning_rate
_effective_steps = effective_steps


class PromptOrderSchedule:
    """Deterministic epoch-indexed batch ordering over training rows."""

    def __init__(
        self,
        n_items: int,
        *,
        order: str = "sequential",
        seed: int = 0,
        strata: Sequence[str] | None = None,
    ):
        if n_items < 1:
            raise ValueError(f"n_items must be >= 1, got {n_items}")
        if order not in _SUPPORTED_PROMPT_ORDERS:
            raise ValueError(
                f"unsupported prompt_order {order!r}; expected one of "
                f"{_SUPPORTED_PROMPT_ORDERS}"
            )
        self.n_items = int(n_items)
        self.order = order
        self.seed = int(seed)
        self._cache: dict[int, list[int]] = {}
        self._groups: list[tuple[str, list[int]]] = []
        if order == "stratified":
            if strata is None or len(strata) != self.n_items:
                raise ValueError(
                    "stratified prompt_order requires a stratum label per row"
                )
            grouped: dict[str, list[int]] = {}
            for idx, label in enumerate(strata):
                grouped.setdefault(label, []).append(idx)
            self._groups = sorted(
                grouped.items(), key=lambda kv: (-len(kv[1]), kv[0])
            )

    def _epoch_indices(self, epoch: int) -> list[int]:
        cached = self._cache.get(epoch)
        if cached is not None:
            return cached
        if self.order == "sequential":
            perm = list(range(self.n_items))
        elif self.order == "shuffle":
            digest = hashlib.blake2b(
                f"gmlx:prompt_order:shuffle:{self.seed}:{epoch}".encode(),
                digest_size=8,
            ).digest()
            rng = random.Random(int.from_bytes(digest, "little"))
            perm = list(range(self.n_items))
            rng.shuffle(perm)
        else:
            ranked: list[tuple[Fraction, int, int, int]] = []
            for g_rank, (key_str, base_indices) in enumerate(self._groups):
                items = list(base_indices)
                if epoch >= 1:
                    digest = hashlib.blake2b(
                        f"gmlx:prompt_order:stratified:{self.seed}:{epoch}:{key_str}".encode(),
                        digest_size=8,
                    ).digest()
                    rng = random.Random(int.from_bytes(digest, "little"))
                    rng.shuffle(items)
                n = len(items)
                for pos, row_idx in enumerate(items):
                    ranked.append(
                        (Fraction(2 * pos + 1, 2 * n), g_rank, pos, row_idx)
                    )
            ranked.sort(key=lambda item: (item[0], item[1], item[2]))
            perm = [row_idx for _frac, _gr, _pos, row_idx in ranked]
        self._cache[epoch] = perm
        return perm

    def batch_indices(self, step: int, batch_size: int) -> list[int]:
        out: list[int] = []
        base = int(step) * int(batch_size)
        for j in range(int(batch_size)):
            cursor = base + j
            epoch = cursor // self.n_items
            pos = cursor % self.n_items
            out.append(self._epoch_indices(epoch)[pos])
        return out


def _periodic_adapter_path(out_path: str, step: int) -> str:
    p = Path(out_path)
    stem = p.stem if p.suffix.lower() == ".gguf" else p.name
    return str(p.with_name(f"{stem}.step{int(step):04d}.gguf"))


def _eval_score_key(
    erec: Mapping[str, Any], *, offline_pref: bool
) -> float | list[float]:
    if offline_pref:
        return [float(erec["eval_pref_acc"]), -float(erec["eval_loss"])]
    return float(erec["eval_reward_mean"])


def _is_better_eval_score(
    cand: float | list[float], best: float | list[float] | None
) -> bool:
    if best is None:
        return True
    if isinstance(cand, list) and isinstance(best, list):
        return tuple(cand) > tuple(best)
    return float(cand) > float(best)


def _best_eval_from_history(
    eval_metrics: Sequence[Mapping[str, Any]], *, offline_pref: bool
) -> tuple[float | list[float] | None, int | None]:
    best_score: float | list[float] | None = None
    best_step: int | None = None
    for erec in eval_metrics:
        try:
            cand = _eval_score_key(erec, offline_pref=offline_pref)
        except KeyError:
            continue
        if _is_better_eval_score(cand, best_score):
            best_score = cand
            best_step = int(erec.get("step", 0))
    return best_score, best_step


def _build_rollout_record(
    item: Mapping[str, Any],
    traj: RolloutTrajectory,
    *,
    reward: float,
    valid: bool,
    prompt_global_idx: int,
) -> dict[str, Any]:
    comp_toks = sum(1 for m in traj.loss_mask if m)
    truncated = traj.finish_reason in ("length", "episode_length")
    prompt_id = (
        traj.prompt_id if traj.prompt_id is not None else str(prompt_global_idx)
    )
    prompt_val = (
        str(item["prompt"]) if "prompt" in item else traj.prompt_text
    )
    if traj.turns is not None:
        turns = list(traj.turns)
    else:
        turns = [
            {
                "turn": 0,
                "text": traj.text,
                "thinking_text": traj.thinking_text,
                "answer_text": traj.answer_text,
                "finish_reason": traj.finish_reason,
                "completion_tokens": comp_toks,
                "reward": float(reward),
                "done": True,
                "observation": None,
                "observation_role": None,
            }
        ]
    return {
        "prompt_id": prompt_id,
        "sample_idx": int(traj.sample_idx),
        "prompt": prompt_val,
        "completion": traj.text,
        "answer_text": traj.answer_text,
        "thinking_text": traj.thinking_text,
        "finish_reason": traj.finish_reason,
        "turns": turns,
        "reward": float(reward),
        "valid": bool(valid),
        "truncated": bool(truncated),
        "num_turns": int(traj.num_turns),
        "completion_tokens": int(comp_toks),
        "meta": dict(traj.meta),
    }


_RFT_DISALLOWED_FINISH_REASONS = frozenset(
    {"length", "episode_length", "env_error", "max_turns"}
)


@functools.lru_cache(maxsize=32)
def _rft_template_policy(chat_template: str | None) -> tuple[str, bool]:
    """Return ``(thinking_key, require_thinking_field)`` for ``chat_template``.

    Templates that read ``message.thinking`` without ``reasoning_content``
    (such as GPT-OSS) receive ``"thinking"``; all others receive
    ``"reasoning_content"``. Templates that raise when an assistant message
    lacks a thinking key (such as K2 Horizon) set ``require_thinking_field``
    to ``True`` so empty strings are still emitted.
    """
    if not isinstance(chat_template, str) or not chat_template.strip():
        return "reasoning_content", False
    from gmlx.tui.reasoning import _jinja_tags

    tags = _jinja_tags(chat_template)
    reads_rc = "reasoning_content" in tags
    loop_vars = {"message"}
    for match in re.finditer(
        r"\bfor\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\s+[A-Za-z0-9_.]*messages\b",
        tags,
    ):
        loop_vars.add(match.group(1))
    reads_msg_thinking = any(
        re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(v)}"
            rf"(?:\.thinking\b|\[['\"]thinking['\"]\]|\.get\(\s*['\"]thinking['\"])"
            rf"|['\"]thinking['\"]\s+in\s+{re.escape(v)}(?![A-Za-z0-9_])",
            tags,
        )
        is not None
        for v in loop_vars
    )
    think_key = "thinking" if (reads_msg_thinking and not reads_rc) else "reasoning_content"

    require_think = False
    if "missing a thinking field" in chat_template or "raise_exception" in tags:
        try:
            from transformers.utils.chat_template_utils import render_jinja_template

            plain = [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok"},
            ]
            try:
                render_jinja_template(
                    [plain],
                    chat_template=chat_template,
                    add_generation_prompt=False,
                    bos_token="",
                    eos_token="",
                )
            except Exception:
                with_think = [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "ok", think_key: ""},
                ]
                try:
                    render_jinja_template(
                        [with_think],
                        chat_template=chat_template,
                        add_generation_prompt=False,
                        bos_token="",
                        eos_token="",
                    )
                    require_think = True
                except Exception:
                    require_think = False
        except Exception:
            require_think = "missing a thinking field" in chat_template
    return think_key, require_think


def _is_rft_eligible(traj: RolloutTrajectory) -> bool:
    """Return True when ``traj`` completed cleanly and is safe for SFT/RFT."""
    if traj.finish_reason in _RFT_DISALLOWED_FINISH_REASONS:
        return False
    if traj.turns is not None:
        if not traj.turns:
            return False
        for turn in traj.turns:
            if turn.get("finish_reason") in _RFT_DISALLOWED_FINISH_REASONS:
                return False
            ans = str(turn.get("answer_text") or "")
            if not ans.strip():
                return False
        if not bool(traj.turns[-1].get("done", False)):
            return False
        return True
    ans = traj.answer_text or ""
    return bool(ans.strip())


def _build_rft_messages(
    item: Mapping[str, Any],
    traj: RolloutTrajectory,
    *,
    system_prompt: str | None = None,
    chat_template: str | None = None,
) -> dict[str, Any] | None:
    if not _is_rft_eligible(traj):
        return None
    if "messages" in item:
        msgs = [dict(m) for m in item["messages"]]
    elif "prompt" in item:
        msgs = [{"role": "user", "content": str(item["prompt"])}]
    else:
        return None
    if system_prompt is not None:
        msgs = [{"role": "system", "content": system_prompt}, *msgs]

    think_key, require_think = _rft_template_policy(chat_template)

    if traj.turns is not None:
        for t_idx, turn in enumerate(traj.turns):
            think = str(turn.get("thinking_text") or "")
            content = str(turn["answer_text"])
            asst_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if think or require_think:
                asst_msg[think_key] = think
            msgs.append(asst_msg)
            if t_idx < len(traj.turns) - 1 and turn.get("observation") is not None:
                obs_role = str(turn.get("observation_role") or "user")
                if obs_role == "tool":
                    obs_role = "user"
                msgs.append(
                    {
                        "role": obs_role,
                        "content": str(turn["observation"]),
                    }
                )
    else:
        think = traj.thinking_text or ""
        asst_msg = {
            "role": "assistant",
            "content": traj.answer_text,
        }
        if think or require_think:
            asst_msg[think_key] = think
        msgs.append(asst_msg)
    return {"messages": msgs}


def _deepest_existing_ancestor(path: str) -> tuple[str, list[str]]:
    cur = os.path.abspath(os.path.expanduser(path))
    tail: list[str] = []
    while cur and not os.path.exists(cur):
        parent, base = os.path.split(cur)
        if parent == cur:
            break
        if base:
            tail.append(base)
        cur = parent
    tail.reverse()
    return os.path.realpath(cur) if os.path.exists(cur) else cur, tail


def _dir_is_case_insensitive(dirpath: str) -> bool:
    """Detect whether the filesystem mounted at existing ``dirpath`` is case-insensitive."""
    cur = os.path.realpath(dirpath)
    try:
        dev = os.stat(cur).st_dev
    except OSError:
        return sys.platform == "darwin"
    try:
        for entry in os.listdir(cur):
            if entry.swapcase() != entry:
                p1 = os.path.join(cur, entry)
                if os.path.islink(p1):
                    continue
                p2 = os.path.join(cur, entry.swapcase())
                if os.path.exists(p2) and os.path.samefile(p1, p2):
                    return True
                return False
    except OSError:
        pass
    while True:
        parent, base = os.path.split(cur)
        if parent == cur:
            break
        try:
            if os.stat(parent).st_dev != dev:
                break
        except OSError:
            break
        if base and base.swapcase() != base:
            alt = os.path.join(parent, base.swapcase())
            try:
                if os.path.exists(alt) and os.path.samefile(cur, alt):
                    return True
                return False
            except OSError:
                return False
        cur = parent
    return sys.platform == "darwin"


def _same_path(a: str, b: str) -> bool:
    ra = os.path.realpath(os.path.expanduser(a))
    rb = os.path.realpath(os.path.expanduser(b))
    if ra == rb:
        return True
    if os.path.exists(ra) and os.path.exists(rb):
        try:
            return os.path.samefile(ra, rb)
        except OSError:
            return False
    anc_a, tail_a = _deepest_existing_ancestor(a)
    anc_b, tail_b = _deepest_existing_ancestor(b)
    if os.path.exists(anc_a) and os.path.exists(anc_b):
        try:
            if not os.path.samefile(anc_a, anc_b):
                return False
        except OSError:
            return False
        if tail_a == tail_b:
            return True
        if _dir_is_case_insensitive(anc_a):
            return [s.casefold() for s in tail_a] == [s.casefold() for s in tail_b]
    return False


def _periodic_collision_step(
    out_path: str,
    candidate: str,
    *,
    save_adapter_every: int,
    eff_steps: int,
) -> int | None:
    """Return the first planned snapshot step that collides with ``candidate``, or None."""
    if save_adapter_every < 1 or eff_steps <= save_adapter_every:
        return None
    p_out = Path(os.path.expanduser(out_path))
    p_cand = Path(os.path.expanduser(candidate))
    stem = p_out.stem if p_out.suffix.lower() == ".gguf" else p_out.name
    pat = re.compile(
        rf"{re.escape(stem)}\.step(\d+)\.gguf",
        flags=re.IGNORECASE,
    )
    names = [p_cand.name]
    real_name = Path(os.path.realpath(str(p_cand))).name
    if real_name not in names:
        names.append(real_name)
    for name in names:
        m = pat.fullmatch(name)
        if m is None:
            continue
        step = int(m.group(1))
        if 0 < step < eff_steps and step % save_adapter_every == 0:
            if _same_path(_periodic_adapter_path(out_path, step), candidate):
                return step
    return None


def _check_adapter_out_paths(
    out_path: str | None,
    *,
    base_path: str | None = None,
    init_adapter: str | None = None,
    best_adapter_out: str | None = None,
    metrics_out: str | None = None,
    rollouts_out: str | None = None,
    rft_out: str | None = None,
    save_adapter_every: int | None = None,
    eff_steps: int | None = None,
) -> None:
    labeled: list[tuple[str, str]] = []
    for label, path in (
        ("--adapter-out", out_path),
        ("--best-adapter-out", best_adapter_out),
        ("--metrics-out", metrics_out),
        ("--rollouts-out", rollouts_out),
        ("--rft-out", rft_out),
    ):
        if path is not None:
            labeled.append((label, path))
    if not labeled:
        return

    base_candidates: list[str] = []
    if base_path is not None:
        base_exp = os.path.expanduser(base_path)
        base_candidates = [base_exp]
        if os.path.isfile(base_exp):
            from gmlx.load.preflight import find_split_shards

            base_candidates.extend(find_split_shards(base_exp))

    for i, (label, path) in enumerate(labeled):
        if init_adapter is not None and _same_path(path, init_adapter):
            raise ValueError(
                f"{label} {path} must not overwrite --init-adapter {init_adapter}"
            )
        for cand in base_candidates:
            if _same_path(path, cand):
                raise ValueError(
                    f"{label} {path} must not overwrite base model file {cand}"
                )
        for other_label, other_path in labeled[i + 1 :]:
            if _same_path(path, other_path):
                raise ValueError(
                    f"{other_label} {other_path} must not collide with {label} {path}"
                )

    if (
        out_path is not None
        and save_adapter_every is not None
        and eff_steps is not None
        and save_adapter_every >= 1
    ):
        check_targets: list[tuple[str, str]] = []
        if init_adapter is not None:
            check_targets.append(("--init-adapter", init_adapter))
        for cand in base_candidates:
            check_targets.append(("base model file", cand))
        for other_label, other_path in labeled:
            check_targets.append((other_label, other_path))
        for other_label, other_path in check_targets:
            hit = _periodic_collision_step(
                out_path,
                other_path,
                save_adapter_every=save_adapter_every,
                eff_steps=eff_steps,
            )
            if hit is not None:
                snap = _periodic_adapter_path(out_path, hit)
                raise ValueError(
                    f"--save-adapter-every snapshot {snap} (step {hit}) must "
                    f"not collide with {other_label} {other_path}"
                )


def _prune_metrics_jsonl_tail(
    m_path: Path, *, start_step: int, saved_eval_steps: set[int]
) -> None:
    """Atomically drop unflushed post-checkpoint crash tail rows before resume append."""
    if not m_path.is_file():
        return
    kept_lines: list[str] = []
    dirty = False
    with open(m_path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                dirty = True
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                dirty = True
                continue
            if not isinstance(rec, dict):
                dirty = True
                continue
            ev = rec.get("event")
            step_val = rec.get("step")
            is_int_step = isinstance(step_val, int) and not isinstance(step_val, bool)
            if ev == "step" and is_int_step:
                if step_val < start_step:
                    kept_lines.append(line)
                else:
                    dirty = True
            elif ev == "eval" and is_int_step:
                if step_val in saved_eval_steps:
                    kept_lines.append(line)
                else:
                    dirty = True
            else:
                kept_lines.append(line)
    if not dirty:
        return
    tmp = m_path.with_name(m_path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for line in kept_lines:
            fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, m_path)


def _probe_output_paths(*labeled_paths: tuple[str, str | None]) -> None:
    for label, path in labeled_paths:
        if path is None:
            continue
        err = probe_writable(os.path.expanduser(path))
        if err is not None:
            raise OSError(f"cannot write {label} {path}: {err}")


def validate_rl_config(cfg: RLConfig) -> None:
    """Validate RL config options before model load."""
    if cfg.algo not in _SUPPORTED_ALGOS:
        raise ValueError(
            f"unsupported algo {cfg.algo!r}; expected one of {_SUPPORTED_ALGOS}"
        )
    if cfg.prompt_order not in _SUPPORTED_PROMPT_ORDERS:
        raise ValueError(
            f"unsupported --prompt-order {cfg.prompt_order!r}; expected one of "
            f"{_SUPPORTED_PROMPT_ORDERS}"
        )
    if cfg.prompt_order == "stratified":
        if (
            not isinstance(cfg.stratify_key, str)
            or not cfg.stratify_key.strip()
            or cfg.stratify_key != cfg.stratify_key.strip()
            or any(not seg.strip() for seg in cfg.stratify_key.split("."))
        ):
            raise ValueError(
                "--prompt-order stratified requires a non-empty dotted "
                f"--stratify-key (such as meta.family), got {cfg.stratify_key!r}"
            )
    elif cfg.stratify_key is not None:
        raise ValueError("--stratify-key requires --prompt-order stratified")
    if cfg.epochs is not None:
        if (
            isinstance(cfg.epochs, bool)
            or not isinstance(cfg.epochs, (int, float))
            or not (math.isfinite(float(cfg.epochs)) and float(cfg.epochs) > 0.0)
        ):
            raise ValueError(
                f"--epochs must be a positive finite number, got {cfg.epochs!r}"
            )
        if cfg.steps is not None:
            raise ValueError(
                "--epochs cannot be combined with --steps; specify at most one"
            )
    if cfg.save_adapter_every is not None:
        if (
            isinstance(cfg.save_adapter_every, bool)
            or not isinstance(cfg.save_adapter_every, int)
            or cfg.save_adapter_every < 1
        ):
            raise ValueError(
                "--save-adapter-every must be a positive integer >= 1, "
                f"got {cfg.save_adapter_every!r}"
            )
    if (
        isinstance(cfg.rft_min_reward, bool)
        or not isinstance(cfg.rft_min_reward, (int, float))
        or not math.isfinite(float(cfg.rft_min_reward))
    ):
        raise ValueError(
            f"--rft-min-reward must be a finite number, got {cfg.rft_min_reward!r}"
        )
    if isinstance(cfg.top_p, bool) or not isinstance(cfg.top_p, (int, float)):
        raise ValueError(
            f"--top-p must be a finite number in (0, 1], got {cfg.top_p!r}"
        )
    top_p_f = float(cfg.top_p)
    if not (math.isfinite(top_p_f) and 0.0 < top_p_f <= 1.0):
        raise ValueError(
            f"--top-p must be finite and in (0, 1], got {cfg.top_p}"
        )
    if not cfg.eval_only and top_p_f != 1.0:
        raise ValueError(
            f"--top-p {cfg.top_p} is refused during RL training (must be 1.0 "
            "because policy-gradient updates require exact full-vocabulary "
            "rollout log-probabilities); use --eval-only for nucleus sampling"
        )
    if isinstance(cfg.temperature, bool) or not isinstance(
        cfg.temperature, (int, float)
    ):
        raise ValueError(
            f"temperature must be a finite number, got {cfg.temperature!r}"
        )
    temp_f = float(cfg.temperature)
    if cfg.eval_only:
        if not (math.isfinite(temp_f) and temp_f >= 0.0):
            raise ValueError(
                f"temperature must be finite and >= 0 in --eval-only mode, "
                f"got {cfg.temperature}"
            )
        if temp_f > 0.0 and not math.isfinite(1.0 / temp_f):
            raise ValueError(
                "temperature must have finite 1/temperature when > 0, "
                f"got {cfg.temperature}"
            )
        if cfg.resume:
            raise ValueError("--resume cannot be combined with --eval-only")
        if cfg.best_adapter_out is not None:
            raise ValueError(
                "--best-adapter-out cannot be combined with --eval-only"
            )
        if cfg.save_adapter_every is not None:
            raise ValueError(
                "--save-adapter-every cannot be combined with --eval-only"
            )
        if cfg.stack_init_adapter:
            raise ValueError(
                "--stack-init-adapter cannot be combined with --eval-only"
            )
        if cfg.export_delta_only:
            raise ValueError(
                "--export-delta-only cannot be combined with --eval-only"
            )
        if cfg.rescale_init_scale:
            raise ValueError(
                "--rescale-init-scale cannot be combined with --eval-only"
            )
        if cfg.steps is not None:
            raise ValueError("--steps cannot be combined with --eval-only")
        if cfg.epochs is not None:
            raise ValueError("--epochs cannot be combined with --eval-only")
        if cfg.prompt_order != "sequential" or cfg.stratify_key is not None:
            raise ValueError(
                "--prompt-order and --stratify-key cannot be combined with --eval-only"
            )
        if cfg.eval_prompts is not None:
            raise ValueError(
                "--eval-prompts cannot be combined with --eval-only; "
                "pass your evaluation file to --prompts"
            )
        if cfg.eval_dpo_pairs is not None:
            raise ValueError(
                "--eval-dpo-data cannot be combined with --eval-only"
            )
        if cfg.expert_lora or cfg.expert_rank is not None:
            raise ValueError(
                "--expert-lora cannot be combined with --eval-only"
            )
        if cfg.cvec_layers is not None:
            raise ValueError(
                "--cvec-layers cannot be combined with --eval-only"
            )
        if cfg.algo in _PREF_ALGOS:
            raise ValueError(
                f"--algo {cfg.algo} cannot be combined with --eval-only"
            )
        if cfg.adapter_type != "lora":
            raise ValueError(
                f"--adapter-type {cfg.adapter_type} cannot be combined with --eval-only"
            )
        if cfg.scale is not None:
            raise ValueError("--scale cannot be combined with --eval-only")
        if cfg.lora_alpha is not None:
            raise ValueError("--lora-alpha cannot be combined with --eval-only")
        if cfg.rslora:
            raise ValueError("--rslora cannot be combined with --eval-only")
        if cfg.rank is not None:
            raise ValueError("--rank cannot be combined with --eval-only")
        if cfg.num_layers is not None:
            raise ValueError("--num-layers cannot be combined with --eval-only")
        if cfg.keys is None or tuple(cfg.keys) != LORA_KEYS:
            raise ValueError("--keys cannot be combined with --eval-only")
        if cfg.learning_rate is not None:
            raise ValueError("--learning-rate cannot be combined with --eval-only")
        if cfg.grad_clip is not None:
            raise ValueError("--grad-clip cannot be combined with --eval-only")
        if float(cfg.kl_beta) != 0.0:
            raise ValueError("--kl-beta cannot be combined with --eval-only")
        if float(cfg.entropy_coef) != 0.0:
            raise ValueError("--entropy-coef cannot be combined with --eval-only")
        if int(cfg.mu_steps) != 1:
            raise ValueError("--mu-steps cannot be combined with --eval-only")
        if int(cfg.micro_batch) != 1:
            raise ValueError("--micro-batch cannot be combined with --eval-only")
        if int(cfg.prompts_per_step) != 4:
            raise ValueError(
                "--prompts-per-step cannot be combined with --eval-only"
            )
        if cfg.norm_adv is not None:
            raise ValueError(
                "--norm-adv and --no-norm-adv cannot be combined with --eval-only"
            )
        if float(cfg.lora_plus_ratio) != 1.0:
            raise ValueError(
                "--lora-plus-ratio cannot be combined with --eval-only"
            )
        if float(cfg.weight_decay) != 0.0:
            raise ValueError("--weight-decay cannot be combined with --eval-only")
        if float(cfg.vera_d_init) != 0.1:
            raise ValueError("--vera-d-init cannot be combined with --eval-only")
        if int(cfg.tinylora_u) != 1 or int(cfg.tinylora_tie) != 1:
            raise ValueError(
                "--tinylora-u and --tinylora-tie cannot be combined with --eval-only"
            )
        if float(cfg.es_sigma) != 1e-3 or int(cfg.es_pop) != 8:
            raise ValueError(
                "--es-sigma and --es-pop cannot be combined with --eval-only"
            )
        if (
            cfg.overlong_handling != "mask"
            or int(cfg.overlong_buffer) != 256
            or float(cfg.overlong_max_penalty) != 1.0
        ):
            raise ValueError(
                "--overlong, --overlong-buffer, and --overlong-max-penalty "
                "cannot be combined with --eval-only"
            )
        if float(cfg.dropout) != 0.0:
            raise ValueError("--dropout cannot be combined with --eval-only")
        if cfg.dpo_beta is not None or float(cfg.simpo_gamma) != 0.5:
            raise ValueError(
                "--dpo-beta and --simpo-gamma cannot be combined with --eval-only"
            )
        if (
            cfg.tis_cap is None
            or float(cfg.tis_cap) != 2.0
            or float(cfg.clip_low) != 0.2
            or float(cfg.clip_high) != 0.28
        ):
            raise ValueError(
                "--tis-cap, --clip-low, and --clip-high cannot be combined with --eval-only"
            )
        if cfg.rft_out is not None and not cfg.apply_chat_template:
            raise ValueError(
                "--rft-out cannot be combined with --no-chat-template; "
                "raw pre-templated text cannot be converted to chat messages "
                "for gmlx train without double-templating"
            )
        if cfg.ckpt_dir is not None:
            raise ValueError("--ckpt-dir cannot be combined with --eval-only")
        if float(cfg.warmup) != 0.05:
            raise ValueError("--warmup cannot be combined with --eval-only")
        if int(cfg.eval_every) != 25:
            raise ValueError("--eval-every cannot be combined with --eval-only")
        if int(cfg.save_every) != 25:
            raise ValueError("--save-every cannot be combined with --eval-only")
        if not cfg.grad_checkpoint:
            raise ValueError(
                "--no-grad-checkpoint cannot be combined with --eval-only"
            )
        if cfg.strict_gap_guard:
            raise ValueError(
                "--strict-gap-guard cannot be combined with --eval-only"
            )
    else:
        if cfg.rollouts_out is not None:
            raise ValueError("--rollouts-out requires --eval-only")
        if cfg.rft_out is not None:
            raise ValueError("--rft-out requires --eval-only")
        if float(cfg.rft_min_reward) != 1.0:
            raise ValueError("--rft-min-reward requires --eval-only")
        if cfg.stream_experts and cfg.algo != "es":
            raise ValueError(
                f"--stream-experts is only supported with --algo es, got {cfg.algo!r}"
            )
        if cfg.stream_experts and cfg.expert_lora:
            raise ValueError("--expert-lora cannot be combined with --stream-experts")
        if not (math.isfinite(float(cfg.es_sigma)) and float(cfg.es_sigma) > 0.0):
            raise ValueError(
                f"--es-sigma must be finite and > 0, got {cfg.es_sigma}"
            )
        if (
            isinstance(cfg.es_pop, bool)
            or not isinstance(cfg.es_pop, int)
            or cfg.es_pop < 2
            or cfg.es_pop % 2 != 0
        ):
            raise ValueError(
                f"--es-pop must be an even integer >= 2, got {cfg.es_pop}"
            )
        if cfg.algo != "es":
            if float(cfg.es_sigma) != 1e-3 or int(cfg.es_pop) != 8:
                raise ValueError("--es-sigma and --es-pop require --algo es")
        else:
            if float(cfg.kl_beta) > 0.0:
                raise ValueError("--kl-beta > 0 is not supported with --algo es")
            if int(cfg.mu_steps) > 1:
                raise ValueError("--mu-steps > 1 is not supported with --algo es")
            if cfg.tis_cap is None or float(cfg.tis_cap) != 2.0:
                raise ValueError("--tis-cap is not supported with --algo es")
            if float(cfg.clip_low) != 0.2 or float(cfg.clip_high) != 0.28:
                raise ValueError(
                    "--clip-low and --clip-high are not supported with --algo es"
                )
            if float(cfg.entropy_coef) > 0.0:
                raise ValueError("--entropy-coef > 0 is not supported with --algo es")
            if cfg.grad_clip is not None:
                raise ValueError("--grad-clip is not supported with --algo es")
            if float(cfg.lora_plus_ratio) != 1.0:
                raise ValueError(
                    "--lora-plus-ratio != 1.0 is not supported with --algo es"
                )
            if float(cfg.weight_decay) > 0.0:
                raise ValueError("--weight-decay > 0 is not supported with --algo es")
            if not cfg.grad_checkpoint:
                raise ValueError("--no-grad-checkpoint is not supported with --algo es")
            if cfg.norm_adv is not None:
                raise ValueError(
                    "--norm-adv and --no-norm-adv are not supported with --algo es"
                )
            if int(cfg.micro_batch) > 1:
                raise ValueError("--micro-batch > 1 is not supported with --algo es")
        if cfg.adapter_type not in _SUPPORTED_ADAPTER_TYPES:
            raise ValueError(
                f"unsupported --adapter-type {cfg.adapter_type!r}; expected one of "
                f"{_SUPPORTED_ADAPTER_TYPES}"
            )
        if cfg.adapter_type != "lora":
            if cfg.init_adapter is not None:
                raise ValueError(
                    f"--init-adapter is not supported with --adapter-type {cfg.adapter_type}"
                )
            if cfg.expert_lora:
                raise ValueError(
                    f"--expert-lora is not supported with --adapter-type {cfg.adapter_type}"
                )
            if cfg.lora_alpha is not None or cfg.rslora:
                raise ValueError(
                    "--lora-alpha and --rslora apply only to --adapter-type lora "
                    + (
                        "(not supported with --adapter-type cvec)"
                        if cfg.adapter_type == "cvec"
                        else f"(use --scale for {cfg.adapter_type})"
                    )
                )
            if float(cfg.lora_plus_ratio) != 1.0:
                raise ValueError(
                    f"--lora-plus-ratio applies only to --adapter-type lora "
                    f"(got {cfg.lora_plus_ratio})"
                )
        if cfg.adapter_type == "cvec":
            if cfg.stack_init_adapter:
                raise ValueError(
                    "--stack-init-adapter is not supported with --adapter-type cvec"
                )
            if cfg.export_delta_only:
                raise ValueError(
                    "--export-delta-only is not supported with --adapter-type cvec"
                )
            if cfg.expert_rank is not None:
                raise ValueError(
                    "--expert-rank is not supported with --adapter-type cvec"
                )
            if cfg.rank is not None:
                raise ValueError("--rank is not supported with --adapter-type cvec")
            if cfg.scale is not None:
                raise ValueError(
                    "--scale is not supported with --adapter-type cvec "
                    "(controlvector GGUF files train at unit scale 1.0; set "
                    "inference strength via --control-vector PATH:STRENGTH)"
                )
            if cfg.num_layers is not None:
                raise ValueError(
                    "--num-layers is not supported with --adapter-type cvec "
                    "(use --cvec-layers START-END instead)"
                )
            if cfg.keys is None or tuple(cfg.keys) != LORA_KEYS:
                raise ValueError("--keys is not supported with --adapter-type cvec")
            if cfg.rescale_init_scale:
                raise ValueError(
                    "--rescale-init-scale is not supported with --adapter-type cvec"
                )
            if cfg.cvec_layers is not None:
                parse_cvec_layers_syntax(cfg.cvec_layers)
        elif cfg.cvec_layers is not None:
            raise ValueError("--cvec-layers requires --adapter-type cvec")
        if cfg.adapter_type == "vera":
            if not (math.isfinite(float(cfg.vera_d_init)) and float(cfg.vera_d_init) != 0.0):
                raise ValueError(
                    f"--vera-d-init must be finite and non-zero, got {cfg.vera_d_init}"
                )
        elif float(cfg.vera_d_init) != 0.1:
            raise ValueError("--vera-d-init requires --adapter-type vera")
        if cfg.adapter_type == "tinylora":
            if int(cfg.tinylora_u) < 1:
                raise ValueError(f"--tinylora-u must be >= 1, got {cfg.tinylora_u}")
            if int(cfg.tinylora_tie) < 0:
                raise ValueError(f"--tinylora-tie must be >= 0, got {cfg.tinylora_tie}")
        else:
            if int(cfg.tinylora_u) != 1 or int(cfg.tinylora_tie) != 1:
                raise ValueError(
                    "--tinylora-u and --tinylora-tie require --adapter-type tinylora"
                )
        if not (math.isfinite(float(cfg.kl_beta)) and float(cfg.kl_beta) >= 0.0):
            raise ValueError(f"kl_beta must be finite and >= 0, got {cfg.kl_beta}")
        eff_beta = _effective_dpo_beta(cfg)
        if not (math.isfinite(eff_beta) and eff_beta > 0.0):
            raise ValueError(f"dpo_beta must be finite and > 0, got {cfg.dpo_beta}")
        if not (math.isfinite(float(cfg.simpo_gamma)) and float(cfg.simpo_gamma) >= 0.0):
            raise ValueError(
                f"simpo_gamma must be finite and >= 0, got {cfg.simpo_gamma}"
            )
        if not (math.isfinite(temp_f) and temp_f > 0.0 and math.isfinite(1.0 / temp_f)):
            raise ValueError(
                f"temperature must be finite and > 0 with finite 1/temperature, got {cfg.temperature}"
            )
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
        eff_lr = _effective_learning_rate(cfg)
        if not (math.isfinite(eff_lr) and eff_lr >= 0.0):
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
        if cfg.save_every < 1:
            raise ValueError(f"save_every must be >= 1, got {cfg.save_every}")
        if cfg.resume and cfg.ckpt_dir is None:
            raise ValueError("resume=True requires ckpt_dir to be set")
        if cfg.keys is not None:
            norm_k = validate_keys_arg(cfg.keys, flag="--keys")
            assert norm_k is not None
            bad = [
                k
                for k in norm_k
                if k in _FORBIDDEN_HEAD_KEYS
                or k.endswith(".lm_head")
                or k.endswith(".output.weight")
            ]
            if bad:
                raise ValueError(
                    f"RL training cannot adapt output head keys {bad}; remove them from keys"
                )
        if cfg.rank is not None and cfg.rank < 1:
            raise ValueError(f"rank must be >= 1, got {cfg.rank}")
        if cfg.expert_rank is not None:
            if int(cfg.expert_rank) < 1:
                raise ValueError(f"--expert-rank must be >= 1, got {cfg.expert_rank}")
            if not cfg.expert_lora:
                raise ValueError("--expert-rank requires --expert-lora")
        if cfg.stack_init_adapter and cfg.init_adapter is None:
            raise ValueError("--stack-init-adapter requires --init-adapter")
        if cfg.export_delta_only and not cfg.stack_init_adapter:
            raise ValueError("--export-delta-only requires --stack-init-adapter")
        if cfg.stack_init_adapter and cfg.rescale_init_scale:
            raise ValueError(
                "--rescale-init-scale cannot be combined with --stack-init-adapter "
                "(stacked RL layers use their own scale directly)"
            )
        if cfg.steps is not None and int(cfg.steps) < 0:
            raise ValueError(f"steps must be >= 0, got {cfg.steps}")
        if cfg.prompts_per_step < 1:
            raise ValueError(f"prompts_per_step must be >= 1, got {cfg.prompts_per_step}")
        if cfg.micro_batch < 1:
            raise ValueError(f"micro_batch must be >= 1, got {cfg.micro_batch}")
        if cfg.grad_clip is not None and not (
            math.isfinite(float(cfg.grad_clip)) and float(cfg.grad_clip) >= 0.0
        ):
            raise ValueError(f"grad_clip must be >= 0, got {cfg.grad_clip}")
    if cfg.chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {cfg.chunk}")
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
    if cfg.on_env_error not in ("abort", "mask", "zero"):
        raise ValueError(
            f"on_env_error must be 'abort', 'mask', or 'zero', "
            f"got {cfg.on_env_error!r}"
        )
    if cfg.env_cmd is not None:
        if isinstance(cfg.env_cmd, str):
            try:
                env_argv = shlex.split(cfg.env_cmd)
            except ValueError as e:
                raise ValueError(f"invalid env_cmd syntax: {e}") from e
        else:
            env_argv = [str(x) for x in cfg.env_cmd]
        if not env_argv:
            raise ValueError("env_cmd must not be empty")
    if not (
        math.isfinite(float(cfg.env_timeout)) and float(cfg.env_timeout) > 0.0
    ):
        raise ValueError(
            f"env_timeout must be finite and > 0, got {cfg.env_timeout}"
        )
    if cfg.max_turns is not None and int(cfg.max_turns) < 1:
        raise ValueError(f"max_turns must be >= 1, got {cfg.max_turns}")
    if int(cfg.max_obs_tokens) < 1:
        raise ValueError(
            f"max_obs_tokens must be >= 1, got {cfg.max_obs_tokens}"
        )
    if cfg.max_episode_tokens is not None and int(cfg.max_episode_tokens) < 1:
        raise ValueError(
            f"max_episode_tokens must be >= 1, got {cfg.max_episode_tokens}"
        )
    if cfg.init_adapter is not None:
        if not os.path.isfile(os.path.expanduser(cfg.init_adapter)):
            raise ValueError(f"init_adapter file not found: {cfg.init_adapter}")
    if cfg.group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {cfg.group_size}")
    if cfg.rollout_batch_size is not None and int(cfg.rollout_batch_size) < 1:
        raise ValueError(
            f"rollout_batch_size must be >= 1, got {cfg.rollout_batch_size}"
        )
    if cfg.max_completion_tokens < 1:
        raise ValueError(
            f"max_completion_tokens must be >= 1, got {cfg.max_completion_tokens}"
        )
    if cfg.reasoning_effort is not None and (
        not isinstance(cfg.reasoning_effort, str) or not cfg.reasoning_effort.strip()
    ):
        raise ValueError(
            f"reasoning_effort must be a non-empty string, got {cfg.reasoning_effort!r}"
        )
    if not cfg.apply_chat_template and cfg.reasoning_effort is not None:
        raise ValueError(
            "apply_chat_template=False (--no-chat-template) cannot be "
            "combined with reasoning_effort"
        )
    if cfg.cache_limit_gb is not None and not (
        math.isfinite(float(cfg.cache_limit_gb)) and float(cfg.cache_limit_gb) >= 0.0
    ):
        raise ValueError(
            f"cache_limit_gb must be finite and >= 0, got {cfg.cache_limit_gb}"
        )


def validate_reasoning_effort_for_template(
    reasoning_effort: str | None,
    template: str | None,
    *,
    thinking: str | None = None,
    bos_token: str = "",
    eos_token: str = "",
) -> None:
    """Refuse an unsupported ``reasoning_effort`` for ``template`` before training."""
    if reasoning_effort is None:
        return
    if not isinstance(template, str) or not template.strip():
        raise ValueError(
            "cannot apply --reasoning-effort: this model has no chat template"
        )
    from gmlx.tui.reasoning import map_thinking_controls

    warnings: list[str] = []
    map_thinking_controls({}, None, reasoning_effort, template, warn=warnings.append)
    if warnings:
        msg = warnings[0].removesuffix(" - ignored")
        msg = msg.removesuffix("; reasoning_effort is likely a no-op")
        raise ValueError(msg)

    extra = map_thinking_controls({}, thinking, reasoning_effort, template)
    from jinja2 import TemplateError
    from transformers.utils.chat_template_utils import render_jinja_template

    try:
        render_jinja_template(
            [[{"role": "user", "content": "x"}]],
            chat_template=template,
            add_generation_prompt=True,
            bos_token=bos_token,
            eos_token=eos_token,
            **extra,
        )
    except TemplateError as exc:
        raise ValueError(
            f"unsupported --reasoning-effort {reasoning_effort!r} "
            f"for chat template: {exc}"
        ) from exc


def _effective_rank(cfg: RLConfig) -> int:
    if cfg.rank is not None:
        return int(cfg.rank)
    if cfg.adapter_type == "vera":
        return 64
    if cfg.adapter_type == "tinylora":
        return 2
    return 8


def _resolved_lora_multiplier(
    cfg: RLConfig, *, rank: int | None = None
) -> tuple[float, float]:
    if cfg.adapter_type != "lora":
        s = 1.0 if cfg.scale is None else float(cfg.scale)
        return s, s
    r = _effective_rank(cfg) if rank is None else int(rank)
    if cfg.scale is not None:
        mult = lora_scale(r, scale=cfg.scale, rslora=cfg.rslora)
        return mult, float(cfg.scale)
    alpha = 2.0 * r if cfg.lora_alpha is None else float(cfg.lora_alpha)
    mult = lora_scale(r, alpha=alpha, rslora=cfg.rslora)
    return mult, mult


def _fingerprint_lora_mult(cfg: RLConfig) -> float:
    if cfg.init_adapter is not None and not cfg.stack_init_adapter:
        if cfg.scale is not None:
            return float(cfg.scale)
        if cfg.lora_alpha is not None:
            return float(cfg.lora_alpha)
        return 0.0
    mult, _exp = _resolved_lora_multiplier(cfg)
    return mult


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
    lr = _effective_learning_rate(cfg)
    sched_a = _lr_schedule(lr, total_updates, cfg.warmup)
    ratio = float(cfg.lora_plus_ratio)
    if ratio == 1.0:
        return optim.AdamW(learning_rate=sched_a, weight_decay=cfg.weight_decay)
    sched_b = _lr_schedule(lr * ratio, total_updates, cfg.warmup)
    return optim.MultiOptimizer(
        [
            optim.AdamW(learning_rate=sched_b, weight_decay=cfg.weight_decay),
            optim.AdamW(learning_rate=sched_a, weight_decay=cfg.weight_decay),
        ],
        filters=[lambda p, _g: p == "lora_b" or p.endswith(".lora_b")],
    )


def _finalize_and_step_grads(
    acc_grads: Any,
    opt: Any,
    model: Any,
    *,
    grad_clip: float | None,
    tie_groups: dict[int, list[str]],
) -> float:
    """Sync tied TinyLoRA gradients, clip global L2 norm, and step optimizer."""
    clip_val = 0.0 if grad_clip is None else float(grad_clip)
    if tie_groups:
        acc_grads = sync_tied_tinylora_grads(acc_grads, tie_groups)
        flat_g = dict(tree_flatten(acc_grads))
        dup_paths: set[str] = set()
        for paths in tie_groups.values():
            present = [p for p in paths if p in flat_g]
            dup_paths.update(present[1:])
        sq = sum(
            float(mx.sum(g.astype(mx.float32) * g.astype(mx.float32)).item())
            for k, g in flat_g.items()
            if k not in dup_paths
        )
        norm = math.sqrt(sq)
        if clip_val > 0.0 and norm > clip_val:
            factor = clip_val / norm
            acc_grads = tree_map(lambda g: g * factor, acc_grads)
    elif clip_val > 0.0:
        acc_grads, gnorm = optim.clip_grad_norm(acc_grads, clip_val)
        norm = float(gnorm.item())
    else:
        sq = sum(
            float(mx.sum(g.astype(mx.float32) * g.astype(mx.float32)).item())
            for _k, g in tree_flatten(acc_grads)
        )
        norm = math.sqrt(sq)
    opt.update(model, acc_grads)
    mx.eval(model.trainable_parameters(), opt.state)
    mx.clear_cache()
    return norm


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


def _user_error_location(
    exc: BaseException, reward_fn: Callable[..., Any]
) -> str:
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return "unknown"
    target_file = getattr(getattr(reward_fn, "__code__", None), "co_filename", None)
    if target_file:
        target_real = os.path.realpath(target_file)
        for frame in reversed(frames):
            if os.path.realpath(frame.filename) == target_real:
                return f"{frame.filename}:{frame.lineno}"
    paths = sysconfig.get_paths()
    skip_prefixes = [
        os.path.realpath(p)
        for p in (paths.get("stdlib"), paths.get("platstdlib"), paths.get("purelib"), paths.get("platlib"))
        if p
    ]
    self_file = os.path.realpath(__file__)
    for frame in reversed(frames):
        fr = os.path.realpath(frame.filename)
        if fr == self_file:
            continue
        if any(fr == pref or fr.startswith(pref + os.sep) for pref in skip_prefixes):
            continue
        return f"{frame.filename}:{frame.lineno}"
    return f"{frames[-1].filename}:{frames[-1].lineno}"


def _score_trajectories(
    trajs: Sequence[RolloutTrajectory],
    reward_fn: Callable[[dict[str, Any], RolloutTrajectory], float],
    on_reward_error: str,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[list[float], list[bool], int]:
    rewards: list[float] = []
    valid: list[bool] = []
    errors = 0
    logged_err = False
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
                tb = traceback.format_exc().rstrip()
                raise RewardItemError(
                    f"reward_fn failed: {type(exc).__name__}: {exc}\n{tb}"
                ) from exc
            if not logged_err and log_fn is not None:
                loc = _user_error_location(exc, reward_fn)
                log_fn(
                    f"[rl] warn: reward_fn failed ({type(exc).__name__}: {exc} "
                    f"at {loc}); applying on_reward_error={on_reward_error}"
                )
                logged_err = True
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
    prompts: Sequence[dict[str, Any]],
    tokenizer: Any,
    cfg: RLConfig,
    *,
    has_env: bool = False,
) -> int:
    max_p = 0
    for item in prompts:
        _rendered, ids = render_prompt(
            item,
            tokenizer,
            system_prompt=cfg.system_prompt,
            thinking=cfg.thinking,
            reasoning_effort=cfg.reasoning_effort,
            apply_chat_template=cfg.apply_chat_template,
        )
        if len(ids) > max_p:
            max_p = len(ids)
    eff_turns = effective_max_turns(cfg, has_env=has_env)
    if not has_env:
        return max_p + int(cfg.max_completion_tokens)
    if cfg.max_episode_tokens is not None:
        budget = int(cfg.max_episode_tokens)
        if budget <= max_p:
            raise ValueError(
                f"--max-episode-tokens ({budget}) must exceed the longest "
                f"rendered prompt ({max_p} tokens)"
            )
        return budget
    return (
        max_p
        + eff_turns * int(cfg.max_completion_tokens)
        + max(0, eff_turns - 1) * int(cfg.max_obs_tokens)
    )


def _encode_completion(tokenizer: Any, text: str) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    out = [int(t) for t in ids]
    if not out:
        raise ValueError("preference completion tokenized to zero tokens")
    return out


def _encode_dpo_pairs(
    items: Sequence[dict[str, Any]], tokenizer: Any, cfg: RLConfig
) -> list[PreferencePair]:
    pairs: list[PreferencePair] = []
    for item in items:
        _rendered, pids = render_prompt(
            item,
            tokenizer,
            system_prompt=cfg.system_prompt,
            thinking=cfg.thinking,
            reasoning_effort=cfg.reasoning_effort,
            apply_chat_template=cfg.apply_chat_template,
        )
        pairs.append(
            PreferencePair(
                prompt_ids=pids,
                chosen_ids=_encode_completion(tokenizer, str(item["chosen"])),
                rejected_ids=_encode_completion(tokenizer, str(item["rejected"])),
            )
        )
    return pairs


def _max_total_tokens_pairs(pairs: Sequence[PreferencePair]) -> int:
    max_len = 0
    for p in pairs:
        longest = len(p.prompt_ids) + max(len(p.chosen_ids), len(p.rejected_ids))
        if longest > max_len:
            max_len = longest
    return max_len


def _run_preference_microbatches(
    model: Any,
    inner: Any,
    head: Any,
    sess: TrainingSession,
    mbs: Sequence[PairMicroBatch],
    *,
    n_pairs: int,
    cfg: RLConfig,
    opt: Any,
    tie_groups: dict[int, list[str]] | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Run optional DPO reference pass plus ``mu_steps`` preference updates.

    Returns ``(ref_s, train_s, loss_val, pref_acc, margin_mean, grad_norm)``.
    """
    ref_s = 0.0
    eff_beta = _effective_dpo_beta(cfg)
    ref_logp_by_mb: list[mx.array] = []
    if cfg.algo == "dpo":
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
                r_lp_det = mx.stop_gradient(r_lp)
                mx.eval(r_lp_det)
                ref_logp_by_mb.append(r_lp_det)
        ref_s = time.perf_counter() - tr0

    tt0 = time.perf_counter()
    last_loss = 0.0
    last_correct = 0
    last_margin_sum = 0.0
    last_count = 0
    last_gnorm = 0.0

    with sess.train_step():
        for _inner_pass in range(cfg.mu_steps):
            acc_grads: Any = None
            pass_loss = 0.0
            pass_correct = 0
            pass_margin = 0.0
            pass_count = 0
            for mb_idx, mb in enumerate(mbs):
                hidden = trunk_hidden(inner, mb.input_ids)
                mx.eval(hidden)
                hg = gather_positions(hidden, mb.positions)
                logp, _ = chunked_token_logprobs(
                    hg,
                    head,
                    mb.next_ids,
                    C=cfg.chunk,
                    temperature=1.0,
                    want_entropy=False,
                )
                ref_lp = ref_logp_by_mb[mb_idx] if cfg.algo == "dpo" else None
                if cfg.algo == "dpo":
                    assert ref_lp is not None

                    def _pref_loss(
                        lp,
                        _ref=ref_lp,
                        _cw=mb.chosen_slices,
                        _cl=mb.rejected_slices,
                    ):
                        return dpo_loss(
                            lp,
                            ref_logp=_ref,
                            chosen_slices=_cw,
                            rejected_slices=_cl,
                            n_pairs=n_pairs,
                            beta=eff_beta,
                        )
                else:

                    def _pref_loss(
                        lp,
                        _cw=mb.chosen_slices,
                        _cl=mb.rejected_slices,
                    ):
                        return simpo_loss(
                            lp,
                            chosen_slices=_cw,
                            rejected_slices=_cl,
                            n_pairs=n_pairs,
                            beta=eff_beta,
                            gamma=cfg.simpo_gamma,
                        )

                loss, d_logp = mx.value_and_grad(_pref_loss, argnums=0)(logp)
                mx.eval(loss, d_logp)
                lc, n_ok, m_sum, mb_n = preference_batch_stats(
                    logp,
                    chosen_slices=mb.chosen_slices,
                    rejected_slices=mb.rejected_slices,
                    n_pairs=n_pairs,
                    algo=cfg.algo,
                    beta=eff_beta,
                    gamma=cfg.simpo_gamma,
                    ref_logp=ref_lp,
                )
                pass_loss += lc
                pass_correct += n_ok
                pass_margin += m_sum
                pass_count += mb_n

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

                def _trunk_loss(
                    mdl,
                    _inp=mb.input_ids,
                    _pos=mb.positions,
                    _loss=loss,
                    _dh=dh,
                ):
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

            last_gnorm = _finalize_and_step_grads(
                acc_grads,
                opt,
                model,
                grad_clip=cfg.grad_clip,
                tie_groups=tie_groups or {},
            )

            last_loss = pass_loss
            last_correct = pass_correct
            last_margin_sum = pass_margin
            last_count = pass_count

    train_s = time.perf_counter() - tt0
    pref_acc = float(last_correct) / float(last_count) if last_count > 0 else 0.0
    margin_mean = last_margin_sum / float(last_count) if last_count > 0 else 0.0
    return ref_s, train_s, last_loss, pref_acc, margin_mean, last_gnorm


def _remaining_eval_count(last_step_done: int, total_steps: int, eval_every: int, has_eval: bool) -> int:
    if not has_eval or last_step_done >= total_steps:
        return 0
    count = 0
    for s in range(last_step_done, total_steps - 1):
        if (s + 1) % eval_every == 0:
            count += 1
    return count + 1


def _validate_data_mode(
    cfg: RLConfig,
    *,
    prompts: Sequence[dict[str, Any]] | None,
    dpo_pairs: Sequence[dict[str, Any]] | None,
    has_reward: bool,
    has_env: bool = False,
) -> bool:
    """Validate prompt/pair/reward/env combinations. Returns ``True`` for offline preference mode."""
    is_pref = cfg.algo in _PREF_ALGOS
    has_prompts = prompts is not None and len(prompts) > 0
    eff_turns = effective_max_turns(cfg, has_env=has_env)
    if has_env and has_reward:
        raise ValueError(
            "provide at most one of reward (--reward/--reward-cmd) and "
            "multi-turn environment (--env/--env-cmd)"
        )
    if has_env and eff_turns < 2:
        raise ValueError(
            f"--max-turns must be >= 2 when --env or --env-cmd is set, got {eff_turns}"
        )
    if not has_env and eff_turns > 1:
        raise ValueError(
            f"--max-turns > 1 requires --env or --env-cmd, got {eff_turns}"
        )
    if not has_env and cfg.max_episode_tokens is not None:
        raise ValueError(
            "--max-episode-tokens requires --env or --env-cmd"
        )
    if cfg.eval_only:
        if dpo_pairs is not None:
            raise ValueError(
                "--dpo-data cannot be combined with --eval-only; "
                "pass --prompts with a verifier or environment"
            )
        if not has_prompts:
            raise ValueError("--eval-only requires non-empty prompts (--prompts)")
        if not has_reward and not has_env:
            raise ValueError(
                "--eval-only requires exactly one of reward_fn, config.reward_cmd, "
                "env_step_fn, or config.env_cmd"
            )
        return False
    if not is_pref:
        if dpo_pairs is not None:
            raise ValueError(
                f"dpo_pairs is only valid for algo in {_PREF_ALGOS}, got {cfg.algo!r}"
            )
        if cfg.eval_dpo_pairs is not None:
            raise ValueError(
                f"eval_dpo_pairs is only valid for offline algo in {_PREF_ALGOS}, "
                f"got {cfg.algo!r}"
            )
        if not has_prompts:
            raise ValueError("prompts must be non-empty")
        if not has_reward and not has_env:
            raise ValueError(
                "provide exactly one of reward_fn, config.reward_cmd, "
                "env_step_fn, or config.env_cmd"
            )
        if cfg.best_adapter_out is not None and not cfg.eval_prompts:
            raise ValueError(
                "--best-adapter-out requires held-out eval prompts "
                "(--eval-prompts or 'split': 'eval' rows)"
            )
        return False
    if has_env:
        raise ValueError(
            f"multi-turn environment (--env/--env-cmd) is not supported with "
            f"algo {cfg.algo!r}; use dr_grpo, grpo, dapo, or es"
        )
    if float(cfg.kl_beta) > 0.0:
        raise ValueError(
            f"kl_beta is unused for {cfg.algo!r}; use dpo_beta for DPO/SimPO"
        )
    if float(cfg.entropy_coef) > 0.0:
        raise ValueError(
            f"entropy_coef is unused for {cfg.algo!r}; pass entropy_coef=0.0 for DPO/SimPO"
        )
    if dpo_pairs is not None:
        if prompts is not None or has_reward:
            raise ValueError(
                "offline preference training (--dpo-data) cannot be combined with "
                "--prompts, --reward, or --reward-cmd"
            )
        if len(dpo_pairs) == 0:
            raise ValueError("dpo_pairs must be non-empty")
        if cfg.eval_prompts is not None:
            raise ValueError(
                "eval_prompts cannot be used with offline preference training (--dpo-data); "
                "use eval_dpo_pairs (--eval-dpo-data) instead"
            )
        if float(cfg.temperature) != 1.0:
            raise ValueError(
                "offline preference training (--dpo-data) does not run rollouts "
                f"and requires temperature=1.0, got {cfg.temperature}"
            )
        if cfg.kv_bits is not None:
            raise ValueError(
                "offline preference training (--dpo-data) does not allocate a rollout "
                f"KV cache and disallows kv_bits, got {cfg.kv_bits}"
            )
        if cfg.best_adapter_out is not None and not cfg.eval_dpo_pairs:
            raise ValueError(
                "--best-adapter-out requires held-out eval preference pairs "
                "(--eval-dpo-data or 'split': 'eval' rows)"
            )
        return True
    if cfg.eval_dpo_pairs is not None:
        raise ValueError(
            "eval_dpo_pairs (--eval-dpo-data) requires offline preference pairs (--dpo-data)"
        )
    if not has_prompts:
        raise ValueError(
            f"algo {cfg.algo!r} requires either dpo_pairs (offline) or "
            "prompts plus a reward verifier (online)"
        )
    if not has_reward:
        raise ValueError(
            f"online {cfg.algo!r} requires exactly one of reward_fn and "
            "config.reward_cmd"
        )
    if cfg.group_size < 2:
        raise ValueError(
            f"online {cfg.algo!r} requires group_size >= 2, got {cfg.group_size}"
        )
    if cfg.best_adapter_out is not None and not cfg.eval_prompts:
        raise ValueError(
            "--best-adapter-out requires held-out eval prompts "
            "(--eval-prompts or 'split': 'eval' rows)"
        )
    return False


def validate_rl_inputs(
    cfg: RLConfig,
    *,
    prompts: Sequence[dict[str, Any]] | None = None,
    dpo_pairs: Sequence[dict[str, Any]] | None = None,
    has_reward: bool = False,
    has_env: bool = False,
) -> bool:
    """Validate config, data mode, and prompt/pair schemas before model load."""
    validate_rl_config(cfg)
    offline_pref = _validate_data_mode(
        cfg,
        prompts=prompts,
        dpo_pairs=dpo_pairs,
        has_reward=has_reward,
        has_env=has_env,
    )
    if prompts is not None:
        validate_prompt_items(
            prompts,
            system_prompt=cfg.system_prompt,
            thinking=cfg.thinking,
            reasoning_effort=cfg.reasoning_effort,
            apply_chat_template=cfg.apply_chat_template,
        )
    if dpo_pairs is not None:
        validate_dpo_pair_items(
            dpo_pairs,
            system_prompt=cfg.system_prompt,
            thinking=cfg.thinking,
            reasoning_effort=cfg.reasoning_effort,
            apply_chat_template=cfg.apply_chat_template,
        )
    if cfg.prompt_order == "stratified":
        assert cfg.stratify_key is not None
        if offline_pref:
            assert dpo_pairs is not None
            validate_stratify_key(
                dpo_pairs, cfg.stratify_key, label="preference pair"
            )
        else:
            assert prompts is not None
            validate_stratify_key(
                prompts, cfg.stratify_key, label="prompt row"
            )
    if cfg.eval_prompts:
        validate_prompt_items(
            cfg.eval_prompts,
            system_prompt=cfg.system_prompt,
            thinking=cfg.thinking,
            reasoning_effort=cfg.reasoning_effort,
            apply_chat_template=cfg.apply_chat_template,
        )
    if cfg.eval_dpo_pairs:
        validate_dpo_pair_items(
            cfg.eval_dpo_pairs,
            system_prompt=cfg.system_prompt,
            thinking=cfg.thinking,
            reasoning_effort=cfg.reasoning_effort,
            apply_chat_template=cfg.apply_chat_template,
        )
    return offline_pref


def train_rl_model(
    model: Any,
    tokenizer: Any,
    model_config: Any,
    *,
    prompts: Sequence[dict[str, Any]] | None = None,
    dpo_pairs: Sequence[dict[str, Any]] | None = None,
    reward_fn: Callable[[dict[str, Any], RolloutTrajectory], float] | None = None,
    reward_worker: RewardWorker | None = None,
    env_step_fn: Callable[
        [Sequence[EnvStepInput]], Sequence[EnvStepOutput | Mapping[str, Any]]
    ]
    | None = None,
    env_worker: EnvWorker | None = None,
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
    """Run RLVR (``dr_grpo``, ``grpo``, ``dapo``) or preference (``dpo``,
    ``simpo``) training on a loaded model."""
    cfg = config or RLConfig()
    if cfg.eval_only:
        raise ValueError("train_rl_model does not accept eval_only=True; call eval_rl_model instead")
    has_cmd = reward_worker is not None or cfg.reward_cmd is not None
    if reward_fn is not None and has_cmd:
        raise ValueError("provide at most one of reward_fn and reward_cmd/reward_worker")
    has_env_cmd = env_worker is not None or cfg.env_cmd is not None
    if env_step_fn is not None and has_env_cmd:
        raise ValueError("provide at most one of env_step_fn and env_cmd/env_worker")
    has_env = env_step_fn is not None or has_env_cmd
    eff_max_turns = effective_max_turns(cfg, has_env=has_env)
    offline_pref = validate_rl_inputs(
        cfg,
        prompts=prompts,
        dpo_pairs=dpo_pairs,
        has_reward=(reward_fn is not None or has_cmd),
        has_env=has_env,
    )
    if cfg.save_adapter_every is not None and out_path is None:
        raise ValueError(
            "--save-adapter-every requires out_path (--adapter-out) to be set"
        )
    if base_arch is None and (
        out_path is not None
        or cfg.best_adapter_out is not None
        or cfg.save_adapter_every is not None
    ):
        raise ValueError(
            "base_arch is required when out_path, best_adapter_out, or "
            "save_adapter_every is set"
        )
    if cfg.apply_chat_template and cfg.reasoning_effort is not None:
        validate_reasoning_effort_for_template(
            cfg.reasoning_effort,
            getattr(tokenizer, "chat_template", None),
            thinking=cfg.thinking,
            bos_token=str(getattr(tokenizer, "bos_token", None) or ""),
            eos_token=str(getattr(tokenizer, "eos_token", None) or ""),
        )
    log = log_fn or (lambda _msg: None)

    eff_steps_pre = _effective_steps(
        cfg,
        offline_pref=offline_pref,
        n_pairs=len(dpo_pairs) if (offline_pref and dpo_pairs is not None) else None,
        n_prompts=len(prompts) if (not offline_pref and prompts is not None) else None,
    )
    _check_adapter_out_paths(
        out_path,
        init_adapter=cfg.init_adapter,
        best_adapter_out=cfg.best_adapter_out,
        metrics_out=cfg.metrics_out,
        save_adapter_every=cfg.save_adapter_every,
        eff_steps=eff_steps_pre,
    )
    _probe_output_paths(
        ("--adapter-out", out_path),
        ("--best-adapter-out", cfg.best_adapter_out),
        ("--metrics-out", cfg.metrics_out),
    )

    ckpt_path = Path(cfg.ckpt_dir).expanduser() if cfg.ckpt_dir is not None else None
    if ckpt_path is not None:
        check_ckpt_dir_ready(ckpt_path, resume=cfg.resume)

    from gmlx.tune.checkpoint import layer_list

    is_es = cfg.algo == "es"
    forward_only = is_es
    if not forward_only:
        for layer in layer_list(model):
            why = getattr(type(layer), "_gmlx_checkpoint_refusal", None)
            if why:
                raise ValueError(
                    f"RL training cannot run {type(layer).__name__} "
                    f"(even with grad_checkpoint=False): {why}"
                )

    mx.random.seed(cfg.seed)
    resolved_keys = cfg.keys
    if cfg.adapter_type != "cvec" and is_all_keys(cfg.keys):
        resolved_keys = resolve_dense_keys(
            model,
            cfg.keys,
            num_layers=cfg.num_layers,
            base_arch=base_arch,
            base_names=base_names,
        )
        assert resolved_keys is not None
        log(
            f"[rl] --keys all resolved to {len(resolved_keys)} keys: "
            f"{', '.join(resolved_keys)}"
        )

    ref_factors: dict[str, tuple[mx.array, mx.array, float]] | None = None
    init_adapter_ident: dict[str, Any] | None = None
    stacked_init = False
    sft_bytes = 0.0
    eff_rank = _effective_rank(cfg)
    export_scale: float | None
    if cfg.init_adapter is not None:
        init_info = prepare_lora_student_from_init(
            model,
            model_config,
            cfg.init_adapter,
            base_arch=base_arch,
            rank=cfg.rank,
            lora_alpha=cfg.lora_alpha,
            scale=cfg.scale,
            rslora=cfg.rslora,
            rescale_init_scale=cfg.rescale_init_scale,
            dropout=0.0,
            num_layers=cfg.num_layers,
            keys=resolved_keys,
            expert_lora=cfg.expert_lora,
            expert_rank=cfg.expert_rank,
            stack_init_adapter=cfg.stack_init_adapter,
            export_delta_only=cfg.export_delta_only,
        )
        n_modules = init_info.n_modules
        stacked_init = bool(init_info.stacked)
        sft_bytes = float(init_info.sft_bytes)
        if stacked_init:
            eff_scale = float(init_info.rl_scale)
        elif cfg.scale is not None or cfg.lora_alpha is not None or cfg.rslora:
            r_for_scale = (
                int(cfg.rank) if cfg.rank is not None else int(init_info.modal_rank)
            )
            eff_scale, _exp = _resolved_lora_multiplier(cfg, rank=r_for_scale)
        else:
            eff_scale = float(init_info.modal_scale)
        if eff_scale > 4.0 and not stacked_init:
            log(
                f"[rl] warn: --init-adapter uses LoRA scale {eff_scale:.4g} "
                f"(about {eff_scale / 2.0:.1f}x higher than fresh RL scale 2.0); "
                "updates can destabilize training. Consider passing --scale 2 "
                "--rescale-init-scale or lowering --learning-rate proportionally."
            )
        ref_factors = None if cfg.algo in ("simpo", "es") else init_info.ref_factors
        init_adapter_ident = {
            "size": init_info.adapter_identity["nbytes"],
            "sha256": init_info.adapter_identity["sha256"],
        }
        export_scale = None
    elif prepare_lora and cfg.adapter_type == "cvec":
        multiplier, export_scale = 1.0, None
        n_modules, steered = prepare_cvec_student(
            model,
            base_arch=base_arch,
            config=model_config,
            cvec_layers=cfg.cvec_layers,
            training=not forward_only,
        )
        n_cv_params = sum(
            int(v.size) for _, v in tree_flatten(model.trainable_parameters())
        )
        if steered == tuple(range(steered[0], steered[-1] + 1)):
            span = f"{steered[0]}..{steered[-1]}"
        else:
            span = ",".join(str(k) for k in steered)
        log(
            f"[rl] cvec: {n_modules} layers ({span}, "
            f"{n_cv_params} trainable params)"
        )
    elif prepare_lora and cfg.adapter_type == "vera":
        multiplier, export_scale = _resolved_lora_multiplier(cfg)
        n_modules = prepare_vera_student(
            model,
            rank=eff_rank,
            d_init=cfg.vera_d_init,
            scale=multiplier,
            num_layers=cfg.num_layers,
            keys=resolved_keys,
            seed=cfg.seed,
        )
    elif prepare_lora and cfg.adapter_type == "tinylora":
        multiplier, export_scale = _resolved_lora_multiplier(cfg)
        n_modules, eff_params = prepare_tinylora_student(
            model,
            rank=eff_rank,
            u_dim=cfg.tinylora_u,
            tie=cfg.tinylora_tie,
            scale=multiplier,
            num_layers=cfg.num_layers,
            keys=resolved_keys,
            seed=cfg.seed,
        )
        log(
            f"[rl] tinylora: {n_modules} modules, rank={eff_rank}, "
            f"u={cfg.tinylora_u}, tie={cfg.tinylora_tie} "
            f"({eff_params} effective trainable params)"
        )
    elif prepare_lora:
        multiplier, export_scale = _resolved_lora_multiplier(cfg)
        exp_rank = eff_rank if cfg.expert_rank is None else int(cfg.expert_rank)
        exp_mult, _ = _resolved_lora_multiplier(cfg, rank=exp_rank)
        if cfg.expert_lora and exp_rank != eff_rank:
            export_scale = None
        n_modules = prepare_lora_student(
            model,
            rank=eff_rank,
            scale=multiplier,
            dropout=0.0,
            num_layers=cfg.num_layers,
            keys=resolved_keys,
            expert_lora=cfg.expert_lora,
            expert_rank=exp_rank,
            expert_scale=exp_mult,
        )
        if n_modules == 0:
            raise ValueError(
                "no module matched the requested LoRA keys; nothing would train"
            )
    else:
        if cfg.adapter_type == "cvec":
            from gmlx.load.cvec import parse_layer_spec
            from gmlx.load.cvec_runtime import cvec_state

            multiplier, export_scale = 1.0, None
            st = cvec_state(model)
            if st is None or st.mode != "train":
                raise ValueError(
                    "prepare_lora=False with adapter_type='cvec' requires "
                    "prepare_cvec_student(model) to be called first"
                )
            if cfg.cvec_layers is not None:
                want = parse_layer_spec(cfg.cvec_layers, st.n_layer)
                if want != st.steered_indices:
                    raise ValueError(
                        f"cvec_layers {cfg.cvec_layers!r} ({want}) does not "
                        f"match installed trainable layers {st.steered_indices}"
                    )
            n_modules = len(st.steered_indices)
        else:
            from gmlx.tune.session import _is_lora_wrapper

            multiplier, export_scale = _resolved_lora_multiplier(cfg)
            n_modules = sum(
                1
                for _k, m in model.named_modules()
                if _is_lora_wrapper(m) and getattr(m, "_has_rl", True)
            )

    export_keys = (
        None if (cfg.init_adapter is not None or cfg.expert_lora) else resolved_keys
    )
    has_export_path = (
        out_path is not None
        or cfg.best_adapter_out is not None
        or cfg.save_adapter_every is not None
    )
    if (
        base_arch
        and (base_names is not None or has_export_path)
        and cfg.adapter_type != "cvec"
    ):
        from gmlx.load.adapter import refusal_summary

        refused = adapter_refusals(
            model,
            base_arch=base_arch,
            base_names=base_names,
            keys=export_keys,
            export_delta_only=cfg.export_delta_only,
        )
        if refused:
            raise ValueError(
                f"a GGUF adapter cannot hold {len(refused)} of the adapted "
                f"modules: {refusal_summary(refused)}"
            )

    inner = getattr(model, "language_model", model)
    n_trainable = sum(int(v.size) for _, v in tree_flatten(model.trainable_parameters()))
    ref_bytes = (
        sum(float(a.nbytes + b.nbytes) for a, b, _s in ref_factors.values())
        if ref_factors is not None
        else 0.0
    )
    aux_frozen_bytes = frozen_adapter_nbytes(model)
    if forward_only:
        head = None
        lora_opt_bytes = float(n_trainable) * 4.0 + sft_bytes + aux_frozen_bytes
        head_cache_bytes = 0.0
    else:
        head = head_spec_from_model(inner)
        lora_opt_bytes = (
            float(n_trainable) * 16.0 + ref_bytes + sft_bytes + aux_frozen_bytes
        )
        head_mod = head.module
        head_w = getattr(head_mod, "weight", None) if head_mod is not None else None
        if head_w is not None and head_w.dtype in (mx.float32, mx.bfloat16):
            head_cache_bytes = 0.0
        else:
            head_cache_bytes = float(head.V) * float(h_dim(inner)) * 2.0

    eval_prompts = list(cfg.eval_prompts or ())
    eval_dpo_items = list(cfg.eval_dpo_pairs or ())
    encoded_pairs = (
        _encode_dpo_pairs(dpo_pairs, tokenizer, cfg)
        if offline_pref and dpo_pairs is not None
        else []
    )
    encoded_eval_pairs = (
        _encode_dpo_pairs(eval_dpo_items, tokenizer, cfg) if eval_dpo_items else []
    )
    if offline_pref:
        max_total = _max_total_tokens_pairs([*encoded_pairs, *encoded_eval_pairs])
        rollout_bs = 0
        sess_mb = 2 * int(cfg.micro_batch)
        mt_formatter = None
    else:
        assert prompts is not None
        max_total = _max_total_tokens(
            [*prompts, *eval_prompts], tokenizer, cfg, has_env=has_env
        )
        rollout_bs = (
            decode_batch()
            if cfg.rollout_batch_size is None
            else int(cfg.rollout_batch_size)
        )
        sess_mb = (
            2 * int(cfg.micro_batch) if cfg.algo in _PREF_ALGOS else int(cfg.micro_batch)
        )
        mt_formatter = (
            build_multiturn_formatter(
                tokenizer,
                thinking=cfg.thinking,
                reasoning_effort=cfg.reasoning_effort,
                apply_chat_template=cfg.apply_chat_template,
                max_obs_tokens=cfg.max_obs_tokens,
            )
            if has_env
            else None
        )
    n_dpo = len(dpo_pairs) if dpo_pairs is not None else None
    n_prompts_train = len(prompts) if prompts is not None else None
    eff_steps = effective_steps(
        cfg,
        offline_pref=offline_pref,
        n_pairs=n_dpo,
        n_prompts=n_prompts_train,
    )
    train_items_raw = dpo_pairs if offline_pref else prompts
    assert train_items_raw is not None
    train_strata = (
        validate_stratify_key(
            train_items_raw,
            cfg.stratify_key,
            label=("preference pair" if offline_pref else "prompt row"),
        )
        if cfg.prompt_order == "stratified" and cfg.stratify_key is not None
        else None
    )
    order_sched = PromptOrderSchedule(
        len(train_items_raw),
        order=cfg.prompt_order,
        seed=cfg.seed,
        strata=train_strata,
    )
    total_updates = max(1, eff_steps * int(cfg.mu_steps))
    tie_groups = tinylora_tie_groups(model) if cfg.adapter_type == "tinylora" else {}
    es_state: ESMasterState | None = None
    es_lr_sched: Callable[[Any], mx.array] | None = None
    if is_es:
        opt = None
        es_state = build_es_master_state(model, tie_groups=tie_groups)
        es_lr_sched = _lr_schedule(
            _effective_learning_rate(cfg), max(1, eff_steps), cfg.warmup
        )
        if es_state.effective_params > ES_LARGE_PARAM_WARN_THRESHOLD:
            log(
                f"[rl] warn: --algo es has {es_state.effective_params} trainable "
                f"parameters with es_pop={cfg.es_pop}; zeroth-order RGE variance "
                "grows with parameter count. Consider --adapter-type tinylora, "
                "vera, or cvec."
            )
    else:
        opt = _build_optimizer(cfg, total_updates)

    ident = model_identity if model_identity is not None else {"arch": base_arch}
    fingerprint = rl_fingerprint(
        cfg,
        lora_mult=_fingerprint_lora_mult(cfg),
        model_ident=ident,
        prompts_hash=prompts_digest(prompts or ()),
        rollout_batch_size=rollout_bs,
        init_adapter_ident=init_adapter_ident,
        dpo_pairs_hash=prompts_digest(dpo_pairs) if dpo_pairs is not None else None,
        n_dpo_pairs=n_dpo,
        n_prompts=n_prompts_train,
        resolved_keys=resolved_keys if cfg.adapter_type != "cvec" else None,
        has_env=has_env,
    )

    metrics: list[dict[str, Any]] = []
    eval_metrics: list[dict[str, Any]] = []
    stopped_early = False
    step0_gap: float | None = None
    best_eval_score: float | list[float] | None = None
    best_eval_step: int | None = None
    start_step = 0
    steps_done = 0
    last_saved_step: int | None = None
    want_ent = float(cfg.entropy_coef) > 0.0

    def _export_adapter(target_path: str) -> int:
        if base_arch is None:
            return 0
        if cfg.adapter_type == "cvec":
            return save_trained_cvec(
                model,
                base_arch=base_arch,
                out_path=target_path,
                config=model_config,
            )
        return save_trained_adapter(
            model,
            model_config,
            base_arch=base_arch,
            out_path=target_path,
            scale=export_scale,
            rank=(
                None
                if (
                    cfg.init_adapter is not None
                    or cfg.expert_lora
                    or cfg.adapter_type != "lora"
                )
                else eff_rank
            ),
            keys=export_keys,
            base_names=base_names,
            export_delta_only=cfg.export_delta_only,
        )

    def _ckpt_state(next_step: int) -> dict[str, Any]:
        st: dict[str, Any] = {
            "version": 1,
            "algo": cfg.algo,
            "next_step": int(next_step),
            "seed": int(cfg.seed),
            "prompt_cursor": int(next_step * cfg.prompts_per_step),
            "step0_gap": step0_gap,
            "best_eval_score": best_eval_score,
            "best_eval_step": best_eval_step,
            "metrics": metrics,
            "eval_metrics": eval_metrics,
            "fingerprint": fingerprint,
        }
        if is_es:
            st["es_rng"] = {
                "seed": int(cfg.seed),
                "next_step": int(next_step),
                "scheme": "blake2b-v1",
            }
        return st

    def _save_ckpt(next_step: int) -> None:
        assert ckpt_path is not None
        save_rl_checkpoint(
            ckpt_path,
            model,
            opt,
            _ckpt_state(next_step),
            master_params=(es_state.master_f32 if es_state is not None else None),
        )

    with contextlib.ExitStack() as stack:
        active_worker = reward_worker
        if active_worker is None and cfg.reward_cmd is not None:
            active_worker = stack.enter_context(
                RewardWorker(cfg.reward_cmd, timeout=cfg.reward_timeout)
            )
        elif active_worker is not None:
            active_worker.check_alive()

        active_env_worker = env_worker
        if active_env_worker is None and cfg.env_cmd is not None:
            active_env_worker = stack.enter_context(
                EnvWorker(cfg.env_cmd, timeout=cfg.env_timeout)
            )
        elif active_env_worker is not None:
            active_env_worker.check_alive()

        aborted_saved = False

        def _save_before_abort(step_idx: int, label: str) -> None:
            nonlocal aborted_saved
            if aborted_saved:
                return
            aborted_saved = True
            if ckpt_path is not None and steps_done > 0:
                _save_ckpt(step_idx)
                log(f"[rl] saved checkpoint at step {step_idx} before aborting")
            elif ckpt_path is not None:
                target = "environment" if "environment" in label else "verifier"
                log(
                    f"[rl] error during {label} at step 0; no checkpoint "
                    f"written so you can fix the {target} and rerun without --resume"
                )
            else:
                log(
                    f"[rl] error during {label}; no checkpoint "
                    "directory configured, so no checkpoint was written"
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
                return _score_trajectories(
                    trajs, reward_fn, cfg.on_reward_error, log_fn=log
                )
            except Exception:
                _save_before_abort(step_idx, "reward scoring")
                raise

        logged_env_fn_err_step: int | None = None

        def _env_step_batch(
            step_idx: int,
            turn_idx: int,
            items: Sequence[EnvStepInput],
        ) -> tuple[list[EnvStepOutput], list[bool], int]:
            nonlocal logged_env_fn_err_step
            try:
                if active_env_worker is not None:
                    return active_env_worker.step_batch(
                        step_idx, turn_idx, items, on_env_error=cfg.on_env_error
                    )
                assert env_step_fn is not None
                try:
                    raw = env_step_fn(items)
                except Exception as exc:
                    if cfg.on_env_error == "abort":
                        if isinstance(exc, EnvItemError):
                            raise
                        tb = traceback.format_exc().rstrip()
                        raise EnvItemError(
                            f"env_step_fn failed: {type(exc).__name__}: {exc}\n{tb}"
                        ) from exc
                    if logged_env_fn_err_step != step_idx:
                        loc = _user_error_location(exc, env_step_fn)
                        log(
                            f"[rl] warn: env_step_fn failed ({type(exc).__name__}: "
                            f"{exc} at {loc}); applying on_env_error={cfg.on_env_error}"
                        )
                        logged_env_fn_err_step = step_idx
                    return (
                        [
                            EnvStepOutput(
                                observation="",
                                done=True,
                                reward=0.0,
                                error=f"{type(exc).__name__}: {exc}",
                            )
                            for _ in items
                        ],
                        [cfg.on_env_error != "mask"] * len(items),
                        len(items),
                    )
                return coerce_env_outputs(
                    raw, len(items), on_env_error=cfg.on_env_error
                )
            except Exception:
                _save_before_abort(step_idx, "environment step")
                raise

        def _close_step_episodes(
            step_idx: int, n_prompts: int, g_size: int, prefix: str = ""
        ) -> None:
            if active_env_worker is None:
                return
            ids = [
                f"{prefix}{step_idx}:{p}:{s}"
                for p in range(n_prompts)
                for s in range(g_size)
            ]
            try:
                active_env_worker.close_episodes(ids)
            except EnvWorkerError:
                _save_before_abort(step_idx, "environment close")
                raise

        sess = stack.enter_context(
            TrainingSession(
                model,
                grad_checkpoint=cfg.grad_checkpoint,
                kv_bits=cfg.kv_bits,
                rollout_batch_size=rollout_bs,
                max_total_tokens=max_total,
                micro_batch=sess_mb,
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
                ref_factors=ref_factors,
                stacked_init=stacked_init,
                forward_only=forward_only,
                stream_experts=cfg.stream_experts,
            )
        )

        if not forward_only:
            assert head is not None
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
            if is_es:
                assert es_state is not None
                loaded_master: dict[str, Any] = {}
                saved = load_rl_checkpoint(
                    ckpt_path, model, None, fingerprint, master_out=loaded_master
                )
                sync_es_master_from_dict(model, es_state, loaded_master)
            else:
                saved = load_rl_checkpoint(ckpt_path, model, opt, fingerprint)
            start_step = int(saved["next_step"])
            steps_done = start_step
            metrics = list(saved.get("metrics") or [])
            eval_metrics = list(saved.get("eval_metrics") or [])
            step0_gap = saved.get("step0_gap")
            if "best_eval_score" in saved:
                best_eval_score = saved.get("best_eval_score")
                raw_bs = saved.get("best_eval_step")
                best_eval_step = None if raw_bs is None else int(raw_bs)
            elif eval_metrics:
                best_eval_score, best_eval_step = _best_eval_from_history(
                    eval_metrics, offline_pref=offline_pref
                )
            if (
                cfg.best_adapter_out is not None
                and best_eval_score is not None
                and not os.path.exists(os.path.expanduser(cfg.best_adapter_out))
            ):
                log(
                    f"[rl] warn: --best-adapter-out {cfg.best_adapter_out} does "
                    f"not exist yet, but checkpoint already has best eval score "
                    f"{best_eval_score} from step {best_eval_step}; the file will "
                    "only be written if a later eval beats it"
                )
            log(f"[rl] resumed from {ckpt_path / 'last'} at step {start_step}")

        metrics_fh: Any = None
        if cfg.metrics_out is not None:
            m_path = Path(os.path.expanduser(cfg.metrics_out))
            m_path.parent.mkdir(parents=True, exist_ok=True)
            if cfg.resume:
                saved_eval_steps = {
                    int(e["step"]) for e in eval_metrics if "step" in e
                }
                _prune_metrics_jsonl_tail(
                    m_path,
                    start_step=start_step,
                    saved_eval_steps=saved_eval_steps,
                )
            metrics_fh = stack.enter_context(
                open(m_path, "a" if cfg.resume else "w", encoding="utf-8")
            )

        def _emit_metric(event: str, payload: Mapping[str, Any]) -> None:
            if metrics_fh is None:
                return
            metrics_fh.write(
                json.dumps(
                    {"event": event, **payload},
                    sort_keys=True,
                    ensure_ascii=True,
                )
                + "\n"
            )
            metrics_fh.flush()

        def _run_eval(step_label: int) -> dict[str, Any]:
            te0 = time.perf_counter()
            if has_env:
                assert mt_formatter is not None
                try:
                    with sess.rollout():
                        etrajs, er, ev, n_err, _estats, _evs = rollout_multiturn_batch(
                            model,
                            tokenizer,
                            model_config,
                            eval_prompts,
                            _env_step_batch,
                            mt_formatter,
                            group_size=1,
                            max_turns=eff_max_turns,
                            max_completion_tokens=cfg.max_completion_tokens,
                            max_episode_tokens=cfg.max_episode_tokens,
                            rollout_batch_size=rollout_bs,
                            kv_bits=sess.effective_kv_bits,
                            seed=cfg.seed,
                            step=step_label,
                            greedy=True,
                            system_prompt=cfg.system_prompt,
                            thinking=cfg.thinking,
                            reasoning_effort=cfg.reasoning_effort,
                            apply_chat_template=cfg.apply_chat_template,
                            on_env_error=cfg.on_env_error,
                            episode_id_prefix="eval:",
                            log_fn=log,
                        )
                except (EnvWorkerError, EnvItemError):
                    _save_before_abort(step_label, "environment step")
                    raise
                finally:
                    _close_step_episodes(
                        step_label, len(eval_prompts), 1, prefix="eval:"
                    )
            else:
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
                        reasoning_effort=cfg.reasoning_effort,
                        apply_chat_template=cfg.apply_chat_template,
                    )
                er, ev, n_err = _score_batch(step_label, etrajs)
            valid_r = [r for r, ok in zip(er, ev) if ok]
            mean_r = sum(valid_r) / len(valid_r) if valid_r else 0.0
            mean_len = (
                sum(sum(1 for m in t.loss_mask if m) for t in etrajs) / len(etrajs)
                if etrajs
                else 0.0
            )
            trunc_frac = (
                sum(1 for t in etrajs if t.finish_reason in ("length", "episode_length"))
                / len(etrajs)
                if etrajs
                else 0.0
            )
            err_frac = float(n_err) / len(etrajs) if etrajs else 0.0
            eval_s = time.perf_counter() - te0
            erec: dict[str, Any] = {
                "step": step_label,
                "eval_reward_mean": mean_r,
                "eval_mean_len": mean_len,
                "eval_truncated_frac": trunc_frac,
                "eval_error_frac": err_frac,
                "eval_s": eval_s,
            }
            if has_env:
                mean_turns = (
                    sum(t.num_turns for t in etrajs) / len(etrajs) if etrajs else 0.0
                )
                erec["eval_mean_turns"] = mean_turns
                eval_metrics.append(erec)
                log(
                    f"[rl] eval step {step_label}: reward={mean_r:.4f} "
                    f"turns={mean_turns:.2f} len={mean_len:.1f} "
                    f"trunc={trunc_frac:.2f} err={err_frac:.2f} ({eval_s:.1f}s)"
                )
            else:
                eval_metrics.append(erec)
                log(
                    f"[rl] eval step {step_label}: reward={mean_r:.4f} "
                    f"len={mean_len:.1f} trunc={trunc_frac:.2f} "
                    f"err={err_frac:.2f} ({eval_s:.1f}s)"
                )
            return erec

        def _run_dpo_eval(step_label: int) -> dict[str, Any]:
            te0 = time.perf_counter()
            embs = build_pair_microbatches(
                encoded_eval_pairs, micro_batch=cfg.micro_batch
            )
            n_eval_pairs = len(encoded_eval_pairs)
            eval_refs: list[mx.array] = []
            if cfg.algo == "dpo":
                with sess.reference():
                    for mb in embs:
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
                        r_lp_det = mx.stop_gradient(r_lp)
                        mx.eval(r_lp_det)
                        eval_refs.append(r_lp_det)
            loss_sum = 0.0
            n_ok = 0
            m_sum = 0.0
            n_seen = 0
            with sess.train_step():
                for mb_idx, mb in enumerate(embs):
                    hidden = trunk_hidden(inner, mb.input_ids)
                    mx.eval(hidden)
                    hg = gather_positions(hidden, mb.positions)
                    lp, _ = chunked_token_logprobs(
                        hg,
                        head,
                        mb.next_ids,
                        C=cfg.chunk,
                        temperature=1.0,
                        want_entropy=False,
                    )
                    lc, ok_c, ms, mb_n = preference_batch_stats(
                        lp,
                        chosen_slices=mb.chosen_slices,
                        rejected_slices=mb.rejected_slices,
                        n_pairs=n_eval_pairs,
                        algo=cfg.algo,
                        beta=_effective_dpo_beta(cfg),
                        gamma=cfg.simpo_gamma,
                        ref_logp=eval_refs[mb_idx] if cfg.algo == "dpo" else None,
                    )
                    loss_sum += lc
                    n_ok += ok_c
                    m_sum += ms
                    n_seen += mb_n
            eval_s = time.perf_counter() - te0
            eacc = float(n_ok) / float(n_seen) if n_seen > 0 else 0.0
            emarg = m_sum / float(n_seen) if n_seen > 0 else 0.0
            erec = {
                "step": step_label,
                "eval_loss": loss_sum,
                "eval_pref_acc": eacc,
                "eval_margin_mean": emarg,
                "eval_s": eval_s,
            }
            eval_metrics.append(erec)
            log(
                f"[rl] eval step {step_label}: loss={loss_sum:.4f} "
                f"acc={eacc:.4f} margin={emarg:.4f} ({eval_s:.1f}s)"
            )
            return erec

        has_eval = bool(encoded_eval_pairs) if offline_pref else bool(eval_prompts)

        def _dispatch_eval(step_label: int) -> dict[str, Any]:
            nonlocal best_eval_score, best_eval_step, stopped_early
            erec = _run_dpo_eval(step_label) if offline_pref else _run_eval(step_label)
            if should_stop is not None and should_stop():
                if eval_metrics and eval_metrics[-1] is erec:
                    eval_metrics.pop()
                stopped_early = True
                return erec
            _emit_metric("eval", erec)
            cand = _eval_score_key(erec, offline_pref=offline_pref)
            if _is_better_eval_score(cand, best_eval_score):
                best_eval_score = cand
                best_eval_step = int(step_label)
                if cfg.best_adapter_out is not None and base_arch is not None:
                    best_dst = os.path.expanduser(cfg.best_adapter_out)
                    _export_adapter(best_dst)
                    log(
                        f"[rl] new best eval at step {step_label} -> {best_dst}"
                    )
            return erec

        if (
            has_eval
            and start_step == 0
            and not any(e.get("step") == 0 for e in eval_metrics)
            and not (should_stop and should_stop())
        ):
            _dispatch_eval(0)

        step_durations: list[float] = []
        warned_sat = False

        def _finish_step(
            step: int, ts0: float, rec: dict[str, Any], log_line: str
        ) -> bool:
            nonlocal steps_done, last_saved_step, stopped_early
            step_durations.append(time.perf_counter() - ts0)
            avg_step_s = sum(step_durations) / len(step_durations)
            avg_eval_s = (
                sum(e["eval_s"] for e in eval_metrics) / len(eval_metrics)
                if eval_metrics
                else 0.0
            )
            rem_steps = max(0, eff_steps - (step + 1))
            rem_evals = _remaining_eval_count(
                step + 1, eff_steps, cfg.eval_every, has_eval
            )
            rec["eta_s"] = rem_steps * avg_step_s + rem_evals * avg_eval_s
            metrics.append(rec)
            _emit_metric("step", rec)
            steps_done = step + 1
            log(log_line.format(eta_s=rec["eta_s"]))
            if (
                has_eval
                and (step + 1) % cfg.eval_every == 0
                and (step + 1) < eff_steps
                and not (should_stop and should_stop())
            ):
                _dispatch_eval(step + 1)
            if (
                cfg.save_adapter_every is not None
                and out_path is not None
                and base_arch is not None
                and (step + 1) % cfg.save_adapter_every == 0
                and (step + 1) < eff_steps
                and not (should_stop and should_stop())
            ):
                snap_path = _periodic_adapter_path(out_path, step + 1)
                _export_adapter(snap_path)
                log(
                    f"[rl] saved periodic adapter at step {step + 1} -> {snap_path}"
                )
            if (
                ckpt_path is not None
                and (step + 1) % cfg.save_every == 0
                and (step + 1) < eff_steps
            ):
                _save_ckpt(steps_done)
                last_saved_step = steps_done
            if should_stop is not None and should_stop():
                stopped_early = True
                return True
            return False

        if cfg.epochs is not None:
            kind = "pairs" if offline_pref else "prompts"
            log(
                f"[rl] {len(train_items_raw)} {kind}, {eff_steps} steps "
                f"({float(cfg.epochs):g} epochs)"
            )
        elif offline_pref and n_dpo is not None and cfg.steps is None:
            log(f"[rl] {n_dpo} pairs, {eff_steps} steps (1 epoch)")

        for step in range(start_step, eff_steps):
            if should_stop is not None and should_stop():
                stopped_early = True
                break
            ts0 = time.perf_counter()
            step_indices = order_sched.batch_indices(step, cfg.prompts_per_step)
            if offline_pref:
                batch_pairs = [encoded_pairs[idx] for idx in step_indices]
                pmbs = build_pair_microbatches(batch_pairs, micro_batch=cfg.micro_batch)
                ref_s, train_s, p_loss, p_acc, p_marg, p_gnorm = (
                    _run_preference_microbatches(
                        model,
                        inner,
                        head,
                        sess,
                        pmbs,
                        n_pairs=len(batch_pairs),
                        cfg=cfg,
                        opt=opt,
                        tie_groups=tie_groups,
                    )
                )
                rec = {
                    "step": step,
                    "ref_s": ref_s,
                    "train_s": train_s,
                    "pg_loss": p_loss,
                    "pref_acc": p_acc,
                    "pref_margin": p_marg,
                    "grad_norm": p_gnorm,
                    "n_pairs": len(batch_pairs),
                    "eta_s": 0.0,
                }
                should_break = _finish_step(
                    step,
                    ts0,
                    rec,
                    f"[rl] step {step}: loss={rec['pg_loss']:.4f} "
                    f"acc={rec['pref_acc']:.3f} margin={rec['pref_margin']:.3f} "
                    "eta={eta_s:.0f}s",
                )
                if p_loss < 0.01 and not warned_sat:
                    warned_sat = True
                    log(
                        f"[rl] warn: preference loss dropped below 0.01 "
                        f"(loss={p_loss:.4f}, acc={p_acc:.3f}, margin={p_marg:.3f}); "
                        "further steps can overfit and degrade general replies. "
                        "Check replies with gmlx run, or rerun with fewer --steps."
                    )
                if should_break:
                    break
                continue

            assert prompts is not None
            batch_prompts = [prompts[idx] for idx in step_indices]

            if is_es:
                assert es_state is not None and es_lr_sched is not None
                lr_step = float(es_lr_sched(step).item())

                def _eval_es_arm(
                    pair_idx: int, sign_label: str, rollout_seed: int
                ) -> ESArmResult:
                    if has_env:
                        assert mt_formatter is not None
                        ep_prefix = f"es:p{pair_idx}:{sign_label}:"
                        try:
                            with sess.rollout():
                                (
                                    arm_trajs,
                                    arm_raw_r,
                                    arm_valid,
                                    arm_n_err,
                                    arm_stats,
                                    _arm_vs,
                                ) = rollout_multiturn_batch(
                                    model,
                                    tokenizer,
                                    model_config,
                                    batch_prompts,
                                    _env_step_batch,
                                    mt_formatter,
                                    group_size=cfg.group_size,
                                    max_turns=eff_max_turns,
                                    max_completion_tokens=cfg.max_completion_tokens,
                                    max_episode_tokens=cfg.max_episode_tokens,
                                    rollout_batch_size=rollout_bs,
                                    kv_bits=sess.effective_kv_bits,
                                    seed=rollout_seed,
                                    step=step,
                                    greedy=False,
                                    system_prompt=cfg.system_prompt,
                                    thinking=cfg.thinking,
                                    reasoning_effort=cfg.reasoning_effort,
                                    apply_chat_template=cfg.apply_chat_template,
                                    temperature=cfg.temperature,
                                    on_env_error=cfg.on_env_error,
                                    episode_id_prefix=ep_prefix,
                                    log_fn=log,
                                )
                        except (EnvWorkerError, EnvItemError):
                            _save_before_abort(step, "environment step")
                            raise
                        finally:
                            _close_step_episodes(
                                step,
                                len(batch_prompts),
                                cfg.group_size,
                                prefix=ep_prefix,
                            )
                    else:
                        with sess.rollout():
                            arm_trajs, arm_stats = rollout_batch(
                                model,
                                tokenizer,
                                model_config,
                                batch_prompts,
                                group_size=cfg.group_size,
                                max_completion_tokens=cfg.max_completion_tokens,
                                rollout_batch_size=rollout_bs,
                                kv_bits=sess.effective_kv_bits,
                                seed=rollout_seed,
                                step=step,
                                greedy=False,
                                system_prompt=cfg.system_prompt,
                                thinking=cfg.thinking,
                                reasoning_effort=cfg.reasoning_effort,
                                apply_chat_template=cfg.apply_chat_template,
                                temperature=cfg.temperature,
                            )
                        arm_raw_r, arm_valid, arm_n_err = _score_batch(
                            step, arm_trajs
                        )

                    arm_asst_lens = [
                        sum(1 for m in t.loss_mask if m) for t in arm_trajs
                    ]
                    arm_adj_r, arm_kept, arm_trunc = apply_overlong_handling(
                        arm_trajs,
                        arm_raw_r,
                        arm_valid,
                        handling=cfg.overlong_handling,
                        max_completion_tokens=cfg.max_completion_tokens,
                        overlong_buffer=cfg.overlong_buffer,
                        overlong_max_penalty=cfg.overlong_max_penalty,
                    )
                    mean_len = (
                        sum(arm_asst_lens) / len(arm_asst_lens)
                        if arm_asst_lens
                        else 0.0
                    )
                    mean_turns = (
                        sum(t.num_turns for t in arm_trajs) / len(arm_trajs)
                        if arm_trajs
                        else 1.0
                    )
                    return ESArmResult(
                        adj_rewards=arm_adj_r,
                        kept=arm_kept,
                        n_truncated=arm_trunc,
                        n_errors=arm_n_err,
                        completion_tokens=int(arm_stats.completion_tokens),
                        mean_completion_len=mean_len,
                        mean_turns=mean_turns,
                        prefill_s=float(arm_stats.prefill_s),
                        decode_s=float(arm_stats.decode_s),
                    )

                es_res = run_es_step(
                    model,
                    es_state,
                    step=step,
                    run_seed=cfg.seed,
                    es_pop=cfg.es_pop,
                    es_sigma=cfg.es_sigma,
                    lr_step=lr_step,
                    eval_arm_fn=_eval_es_arm,
                    should_stop=should_stop,
                )
                if es_res.stopped_early:
                    stopped_early = True
                    break
                n_items = max(1, es_res.n_items)
                rec = {
                    "step": step,
                    "reward_mean": es_res.reward_mean,
                    "reward_std": es_res.reward_std,
                    "valid_pairs": es_res.valid_pairs,
                    "total_pairs": es_res.total_pairs,
                    "skipped_pairs": es_res.skipped_pairs,
                    "updated": es_res.updated,
                    "update_norm": es_res.update_norm,
                    "lr": lr_step,
                    "mean_completion_len": es_res.mean_completion_len,
                    "truncated_frac": float(es_res.n_truncated) / float(n_items),
                    "reward_error_frac": float(es_res.n_errors) / float(n_items),
                    "prefill_s": es_res.prefill_s,
                    "decode_s": es_res.decode_s,
                    "completion_tokens": es_res.completion_tokens,
                    "mean_turns": es_res.mean_turns,
                    "eta_s": 0.0,
                }
                turns_str = f"turns={rec['mean_turns']:.2f} " if has_env else ""
                if _finish_step(
                    step,
                    ts0,
                    rec,
                    f"[rl] step {step}: reward={rec['reward_mean']:.3f} "
                    f"std={rec['reward_std']:.3f} "
                    f"pairs={rec['valid_pairs']}/{rec['total_pairs']} "
                    f"{turns_str}len={rec['mean_completion_len']:.1f} "
                    f"trunc={rec['truncated_frac']:.2f} "
                    f"err={rec['reward_error_frac']:.2f} "
                    f"dnorm={rec['update_norm']:.4f} eta={{eta_s:.0f}}s",
                ):
                    break
                continue

            group_ids = [
                p_idx
                for p_idx in range(len(batch_prompts))
                for _ in range(cfg.group_size)
            ]

            if has_env:
                assert mt_formatter is not None
                try:
                    with sess.rollout():
                        (
                            trajs,
                            raw_rewards,
                            reward_valid,
                            n_err,
                            rstats,
                            verify_s,
                        ) = rollout_multiturn_batch(
                            model,
                            tokenizer,
                            model_config,
                            batch_prompts,
                            _env_step_batch,
                            mt_formatter,
                            group_size=cfg.group_size,
                            max_turns=eff_max_turns,
                            max_completion_tokens=cfg.max_completion_tokens,
                            max_episode_tokens=cfg.max_episode_tokens,
                            rollout_batch_size=rollout_bs,
                            kv_bits=sess.effective_kv_bits,
                            seed=cfg.seed,
                            step=step,
                            greedy=False,
                            system_prompt=cfg.system_prompt,
                            thinking=cfg.thinking,
                            reasoning_effort=cfg.reasoning_effort,
                            apply_chat_template=cfg.apply_chat_template,
                            temperature=cfg.temperature,
                            on_env_error=cfg.on_env_error,
                            log_fn=log,
                        )
                except (EnvWorkerError, EnvItemError):
                    _save_before_abort(step, "environment step")
                    raise
                finally:
                    _close_step_episodes(step, len(batch_prompts), cfg.group_size)
            else:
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
                        reasoning_effort=cfg.reasoning_effort,
                        apply_chat_template=cfg.apply_chat_template,
                        temperature=cfg.temperature,
                    )

                tv0 = time.perf_counter()
                raw_rewards, reward_valid, n_err = _score_batch(step, trajs)
                verify_s = time.perf_counter() - tv0

            asst_lens = [sum(1 for m in t.loss_mask if m) for t in trajs]
            adj_rewards, kept, truncated = apply_overlong_handling(
                trajs,
                raw_rewards,
                reward_valid,
                handling=cfg.overlong_handling,
                max_completion_tokens=cfg.max_completion_tokens,
                overlong_buffer=cfg.overlong_buffer,
                overlong_max_penalty=cfg.overlong_max_penalty,
            )
            if cfg.algo in _PREF_ALGOS:
                online_pairs, zero_var_frac = select_online_pairs(
                    trajs, adj_rewards, kept, group_ids
                )
                mean_len = (
                    sum(len(t.completion_ids) for t in trajs) / len(trajs)
                    if trajs
                    else 0.0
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
                rec = {
                    "step": step,
                    "reward_mean": r_mean,
                    "reward_std": math.sqrt(r_var),
                    "mean_completion_len": mean_len,
                    "truncated_frac": trunc_frac,
                    "zero_var_group_frac": zero_var_frac,
                    "reward_error_frac": err_frac,
                    "n_pairs": len(online_pairs),
                    "prefill_s": rstats.prefill_s,
                    "decode_s": rstats.decode_s,
                    "verify_s": verify_s,
                    "ref_s": 0.0,
                    "train_s": 0.0,
                    "pg_loss": 0.0,
                    "pref_acc": 0.0,
                    "pref_margin": 0.0,
                    "grad_norm": 0.0,
                    "eta_s": 0.0,
                }
                if not online_pairs:
                    _advance_skipped_step(opt, model, cfg.mu_steps)
                    log(
                        f"[rl] step {step}: no non-constant preference pairs "
                        f"(truncated={truncated}, reward_errors={n_err})"
                    )
                else:
                    pmbs = build_pair_microbatches(
                        online_pairs, micro_batch=cfg.micro_batch
                    )
                    ref_s, train_s, p_loss, p_acc, p_marg, p_gnorm = (
                        _run_preference_microbatches(
                            model,
                            inner,
                            head,
                            sess,
                            pmbs,
                            n_pairs=len(online_pairs),
                            cfg=cfg,
                            opt=opt,
                            tie_groups=tie_groups,
                        )
                    )
                    rec["ref_s"] = ref_s
                    rec["train_s"] = train_s
                    rec["pg_loss"] = p_loss
                    rec["pref_acc"] = p_acc
                    rec["pref_margin"] = p_marg
                    rec["grad_norm"] = p_gnorm
                if _finish_step(
                    step,
                    ts0,
                    rec,
                    f"[rl] step {step}: reward={rec['reward_mean']:.3f} "
                    f"len={rec['mean_completion_len']:.1f} "
                    f"trunc={rec['truncated_frac']:.2f} "
                    f"novar={rec['zero_var_group_frac']:.2f} "
                    f"err={rec['reward_error_frac']:.2f} "
                    f"loss={rec['pg_loss']:.4f} acc={rec['pref_acc']:.3f} "
                    f"margin={rec['pref_margin']:.3f} eta={{eta_s:.0f}}s",
                ):
                    break
                continue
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

            mean_len = sum(asst_lens) / len(trajs) if trajs else 0.0
            mean_turns = (
                sum(t.num_turns for t in trajs) / len(trajs) if trajs else 0.0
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
            dr_grpo_cap = (
                eff_max_turns * int(cfg.max_completion_tokens)
                if (has_env and cfg.max_episode_tokens is None)
                else (
                    min(
                        eff_max_turns * int(cfg.max_completion_tokens),
                        int(cfg.max_episode_tokens),
                    )
                    if (has_env and cfg.max_episode_tokens is not None)
                    else int(cfg.max_completion_tokens)
                )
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
            if has_env:
                rec["mean_turns"] = mean_turns

            if not mbs:
                _advance_skipped_step(opt, model, cfg.mu_steps)
                if n_kept == 0:
                    if truncated == len(trajs) and trajs:
                        cap_hint = (
                            "max_completion_tokens or max_episode_tokens"
                            if has_env
                            else "max_completion_tokens"
                        )
                        log(
                            f"[rl] step {step}: all_truncated_step=1; "
                            f"raise {cap_hint}"
                        )
                    else:
                        err_label = "env_errors" if has_env else "reward_errors"
                        log(
                            f"[rl] step {step}: no kept trajectories "
                            f"(truncated={truncated}, {err_label}={n_err})"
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
                                temperature=cfg.temperature,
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
                                temperature=cfg.temperature,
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
                                        max_completion_tokens=dr_grpo_cap,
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
                                        max_completion_tokens=dr_grpo_cap,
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
                                max_completion_tokens=dr_grpo_cap,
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
                                temperature=cfg.temperature,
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

                        last_gnorm = _finalize_and_step_grads(
                            acc_grads,
                            opt,
                            model,
                            grad_clip=cfg.grad_clip,
                            tie_groups=tie_groups,
                        )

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

            turns_str = f"turns={rec['mean_turns']:.2f} " if has_env else ""
            if _finish_step(
                step,
                ts0,
                rec,
                f"[rl] step {step}: reward={rec['reward_mean']:.3f} "
                f"{turns_str}len={rec['mean_completion_len']:.1f} "
                f"trunc={rec['truncated_frac']:.2f} "
                f"novar={rec['zero_var_group_frac']:.2f} "
                f"err={rec['reward_error_frac']:.2f} "
                f"loss={rec['pg_loss']:.4f} kl={rec['kl']:.4f} "
                f"gap={rec['rollout_learner_gap']:.4f} eta={{eta_s:.0f}}s",
            ):
                break

        if (
            not stopped_early
            and has_eval
            and (not eval_metrics or eval_metrics[-1]["step"] != steps_done)
        ):
            _dispatch_eval(steps_done)

        if ckpt_path is not None and steps_done > 0 and last_saved_step != steps_done:
            _save_ckpt(steps_done)

        memory_plan = sess.memory_plan

    if out_path is not None and base_arch is not None and steps_done > 0:
        n_modules = _export_adapter(out_path)
    elif out_path is not None and steps_done == 0:
        n_modules = 0

    return {
        "out_path": out_path,
        "n_modules": n_modules,
        "metrics": metrics,
        "eval_metrics": eval_metrics,
        "best_eval_score": best_eval_score,
        "best_eval_step": best_eval_step,
        "resolved_keys": resolved_keys,
        "memory_plan": memory_plan,
        "stopped_early": stopped_early,
        "steps_completed": steps_done,
    }


def _preload_validate_template_effort(
    pf: Any, resolved: str, cfg: RLConfig
) -> None:
    if not (cfg.apply_chat_template and cfg.reasoning_effort is not None):
        return
    from gmlx.load.tokenizer import bundled_chat_template_for_arch

    tmpl = bundled_chat_template_for_arch(pf.arch)
    if not tmpl:
        header_path = pf.shards[0] if getattr(pf, "shards", None) else resolved
        if os.path.isfile(header_path):
            from gmlx.load.gguf_meta import read_string
            from gmlx.load.headerscan import scan_gguf

            kv = scan_gguf(header_path, include_tensors=False).kv
            tmpl = read_string(kv, "tokenizer.chat_template")
    if tmpl:
        validate_reasoning_effort_for_template(
            cfg.reasoning_effort,
            tmpl,
            thinking=cfg.thinking,
        )


def _load_model_for_rl(
    resolved: str,
    cfg: RLConfig,
    stack: contextlib.ExitStack,
) -> tuple[Any, Any, Any, float, float | None, float, Any]:
    import gmlx.load.loadlog as loadlog
    from gmlx.load import expert_store
    from gmlx.load.adapter import base_tensor_names
    from gmlx.load.loader import load_model
    from gmlx.load.preflight import find_split_shards
    from gmlx.memory import ceiling as mem_ceiling, kernel as kernel_vm

    if cfg.stream_experts:
        from gmlx.serve.capacity import streamed_expert_bytes

        if os.path.isfile(resolved) and streamed_expert_bytes(resolved) == 0:
            raise ValueError(
                "--stream-experts requires a MoE model with routed "
                "expert stacks; none were found in this GGUF"
            )

    outside = mem_ceiling.note_outside_wired()
    unwired_pre = kernel_vm.unwired_bytes()
    base_names = base_tensor_names(resolved)
    shards = find_split_shards(resolved) if os.path.isfile(resolved) else []
    raw_file_bytes = (
        float(sum(os.path.getsize(p) for p in shards))
        if shards
        else (
            float(os.path.getsize(resolved)) if os.path.isfile(resolved) else 0.0
        )
    )
    base_bytes = resolve_base_bytes(
        resolved, raw_file_bytes, stream_experts=cfg.stream_experts
    )

    if cfg.stream_experts:
        from gmlx.load.loader import moe_streaming_active
        from gmlx.memory import limits as mem_limits
        from gmlx.serve import cb_phase
        from gmlx.stream import installs as stream_installs
        from gmlx.stream.expert_streaming import install_expert_streaming
        from gmlx.stream.table_stream import (
            force_table_stream,
            table_install_follows,
        )

        force_table_stream(True)
        table_install_follows(resolved, True)
        cb_phase.lift_load()
        try:
            with loadlog.load_ui(False, resolved), expert_store.off("training"):
                model, model_config, tokenizer = load_model(
                    resolved, hf_source=cfg.hf_source
                )
            if moe_streaming_active(model):
                raise RuntimeError(
                    "load_model installed expert streaming unexpectedly "
                    "before --stream-experts setup"
                )
            n_streamed, _offloaded = install_expert_streaming(
                model, gguf_path=resolved, explicit=True
            )
            if n_streamed == 0:
                stream_installs.release(model)
                if (
                    not stream_installs.live_arenas()
                    and stream_installs.live_wired_bytes() == 0
                ):
                    with mem_limits.LIMIT_LOCK:
                        mem_limits.release_memory_limit("expert_streaming")
                        mem_limits.release_cache_limit("expert_streaming")
                raise ValueError(
                    "--stream-experts requires a MoE model with routed "
                    "expert stacks; none were found on this model"
                )
        except BaseException:
            cb_phase.end_lift()
            raise
        finally:
            table_install_follows(resolved, False)
            force_table_stream(False)

        def _teardown_stream(m=model) -> None:
            dfeeder = getattr(m, "_kq_decode_feeder", None)
            if dfeeder is not None:
                dfeeder.close(wait=True, report=False)
            stream_installs.release(m)
            if (
                not stream_installs.live_arenas()
                and stream_installs.live_wired_bytes() == 0
            ):
                with mem_limits.LIMIT_LOCK:
                    mem_limits.release_memory_limit("expert_streaming")
                    mem_limits.release_cache_limit("expert_streaming")

        stack.callback(_teardown_stream)
    else:
        with loadlog.load_ui(False, resolved), expert_store.off("training"):
            model, model_config, tokenizer = load_model(
                resolved, hf_source=cfg.hf_source
            )
    return (
        model,
        model_config,
        tokenizer,
        outside,
        unwired_pre,
        base_bytes,
        base_names,
    )


def eval_rl_model(
    model: Any,
    tokenizer: Any,
    model_config: Any,
    *,
    prompts: Sequence[dict[str, Any]],
    reward_fn: Callable[[dict[str, Any], RolloutTrajectory], float] | None = None,
    reward_worker: RewardWorker | None = None,
    env_step_fn: Callable[
        [Sequence[EnvStepInput]], Sequence[EnvStepOutput | Mapping[str, Any]]
    ]
    | None = None,
    env_worker: EnvWorker | None = None,
    config: RLConfig | None = None,
    base_arch: str | None = None,
    outside_wired: float | None = None,
    unwired_pre: float | None = None,
    base_bytes: float = 0.0,
    should_stop: Callable[[], bool] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run standalone ``--eval-only`` rollouts and scoring without modifying weights."""
    cfg = _promote_eval_only_config(config)

    has_cmd = reward_worker is not None or cfg.reward_cmd is not None
    if reward_fn is not None and has_cmd:
        raise ValueError(
            "provide at most one of reward_fn and reward_cmd/reward_worker"
        )
    has_env_cmd = env_worker is not None or cfg.env_cmd is not None
    if env_step_fn is not None and has_env_cmd:
        raise ValueError(
            "provide at most one of env_step_fn and env_cmd/env_worker"
        )
    has_env = env_step_fn is not None or has_env_cmd
    eff_max_turns = effective_max_turns(cfg, has_env=has_env)
    validate_rl_inputs(
        cfg,
        prompts=prompts,
        dpo_pairs=None,
        has_reward=(reward_fn is not None or has_cmd),
        has_env=has_env,
    )
    if cfg.apply_chat_template and cfg.reasoning_effort is not None:
        validate_reasoning_effort_for_template(
            cfg.reasoning_effort,
            getattr(tokenizer, "chat_template", None),
            thinking=cfg.thinking,
            bos_token=str(getattr(tokenizer, "bos_token", None) or ""),
            eos_token=str(getattr(tokenizer, "eos_token", None) or ""),
        )
    _check_adapter_out_paths(
        None,
        init_adapter=cfg.init_adapter,
        metrics_out=cfg.metrics_out,
        rollouts_out=cfg.rollouts_out,
        rft_out=cfg.rft_out,
    )
    _probe_output_paths(
        ("--metrics-out", cfg.metrics_out),
        ("--rollouts-out", cfg.rollouts_out),
        ("--rft-out", cfg.rft_out),
    )

    log = log_fn or (lambda _msg: None)
    eval_slot: int | None = None
    try:
        if cfg.init_adapter is not None:
            from gmlx.load.adapter import apply_gguf_adapter, next_free_lora_slot

            eval_slot = next_free_lora_slot(model)
            n_applied = apply_gguf_adapter(
                model,
                model_config,
                os.path.expanduser(cfg.init_adapter),
                base_arch=base_arch,
                slot=eval_slot,
            )
            log(
                f"[rl] eval-only: loaded read-only adapter ({n_applied} modules) "
                f"<- {cfg.init_adapter}"
            )

        max_total = _max_total_tokens(prompts, tokenizer, cfg, has_env=has_env)
        rollout_bs = (
            decode_batch()
            if cfg.rollout_batch_size is None
            else int(cfg.rollout_batch_size)
        )
        mt_formatter = (
            build_multiturn_formatter(
                tokenizer,
                thinking=cfg.thinking,
                reasoning_effort=cfg.reasoning_effort,
                apply_chat_template=cfg.apply_chat_template,
                max_obs_tokens=cfg.max_obs_tokens,
            )
            if has_env
            else None
        )

        with contextlib.ExitStack() as stack:
            active_worker = reward_worker
            if active_worker is None and cfg.reward_cmd is not None:
                active_worker = stack.enter_context(
                    RewardWorker(cfg.reward_cmd, timeout=cfg.reward_timeout)
                )
            elif active_worker is not None:
                active_worker.check_alive()

            active_env_worker = env_worker
            if active_env_worker is None and cfg.env_cmd is not None:
                active_env_worker = stack.enter_context(
                    EnvWorker(cfg.env_cmd, timeout=cfg.env_timeout)
                )
            elif active_env_worker is not None:
                active_env_worker.check_alive()

            if should_stop is not None and should_stop():
                return {
                    "summary": {},
                    "trajectories": [],
                    "rewards": [],
                    "valid": [],
                    "n_errors": 0,
                    "n_rft_written": 0,
                    "rollouts_out": cfg.rollouts_out,
                    "rft_out": cfg.rft_out,
                    "metrics_out": cfg.metrics_out,
                    "memory_plan": None,
                    "stopped_early": True,
                }

            def _score_eval(
                trajs: Sequence[RolloutTrajectory],
            ) -> tuple[list[float], list[bool], int]:
                if active_worker is not None:
                    return active_worker.score_batch(
                        0, trajs, on_reward_error=cfg.on_reward_error
                    )
                assert reward_fn is not None
                return _score_trajectories(
                    trajs, reward_fn, cfg.on_reward_error, log_fn=log
                )

            logged_env_err = False

            def _env_step_eval(
                step_idx: int,
                turn_idx: int,
                items: Sequence[EnvStepInput],
            ) -> tuple[list[EnvStepOutput], list[bool], int]:
                nonlocal logged_env_err
                if active_env_worker is not None:
                    return active_env_worker.step_batch(
                        step_idx, turn_idx, items, on_env_error=cfg.on_env_error
                    )
                assert env_step_fn is not None
                try:
                    raw = env_step_fn(items)
                except Exception as exc:
                    if cfg.on_env_error == "abort":
                        if isinstance(exc, EnvItemError):
                            raise
                        tb = traceback.format_exc().rstrip()
                        raise EnvItemError(
                            f"env_step_fn failed: {type(exc).__name__}: {exc}\n{tb}"
                        ) from exc
                    if not logged_env_err:
                        loc = _user_error_location(exc, env_step_fn)
                        log(
                            f"[rl] warn: env_step_fn failed ({type(exc).__name__}: "
                            f"{exc} at {loc}); applying on_env_error={cfg.on_env_error}"
                        )
                        logged_env_err = True
                    return (
                        [
                            EnvStepOutput(
                                observation="",
                                done=True,
                                reward=0.0,
                                error=f"{type(exc).__name__}: {exc}",
                            )
                            for _ in items
                        ],
                        [cfg.on_env_error != "mask"] * len(items),
                        len(items),
                    )
                return coerce_env_outputs(
                    raw, len(items), on_env_error=cfg.on_env_error
                )

            sess = stack.enter_context(
                TrainingSession(
                    model,
                    grad_checkpoint=False,
                    kv_bits=cfg.kv_bits,
                    rollout_batch_size=rollout_bs,
                    max_total_tokens=max_total,
                    micro_batch=1,
                    chunk=cfg.chunk,
                    cache_limit_gb=cfg.cache_limit_gb,
                    outside_wired=outside_wired,
                    unwired_pre=unwired_pre,
                    base_bytes=base_bytes,
                    lora_opt_bytes=0.0,
                    head_cache_bytes=0.0,
                    base_arch=base_arch,
                    force=cfg.force,
                    log_fn=log,
                    forward_only=True,
                    stream_experts=cfg.stream_experts,
                    allow_head_lora=True,
                )
            )

            te0 = time.perf_counter()
            greedy_mode = float(cfg.temperature) == 0.0
            if has_env:
                assert mt_formatter is not None
                try:
                    with sess.rollout():
                        trajs, rewards, valid, n_err, rstats, _evs = (
                            rollout_multiturn_batch(
                                model,
                                tokenizer,
                                model_config,
                                prompts,
                                _env_step_eval,
                                mt_formatter,
                                group_size=cfg.group_size,
                                max_turns=eff_max_turns,
                                max_completion_tokens=cfg.max_completion_tokens,
                                max_episode_tokens=cfg.max_episode_tokens,
                                rollout_batch_size=rollout_bs,
                                kv_bits=sess.effective_kv_bits,
                                seed=cfg.seed,
                                step=0,
                                greedy=greedy_mode,
                                temperature=cfg.temperature,
                                top_p=cfg.top_p,
                                system_prompt=cfg.system_prompt,
                                thinking=cfg.thinking,
                                reasoning_effort=cfg.reasoning_effort,
                                apply_chat_template=cfg.apply_chat_template,
                                on_env_error=cfg.on_env_error,
                                episode_id_prefix="eval:",
                                log_fn=log,
                                allow_eval_sampling=True,
                            )
                        )
                finally:
                    if active_env_worker is not None:
                        ids = [
                            f"eval:0:{p}:{s}"
                            for p in range(len(prompts))
                            for s in range(cfg.group_size)
                        ]
                        active_env_worker.close_episodes(ids)
            else:
                with sess.rollout():
                    trajs, rstats = rollout_batch(
                        model,
                        tokenizer,
                        model_config,
                        prompts,
                        group_size=cfg.group_size,
                        max_completion_tokens=cfg.max_completion_tokens,
                        rollout_batch_size=rollout_bs,
                        kv_bits=sess.effective_kv_bits,
                        seed=cfg.seed,
                        step=0,
                        greedy=greedy_mode,
                        temperature=cfg.temperature,
                        top_p=cfg.top_p,
                        system_prompt=cfg.system_prompt,
                        thinking=cfg.thinking,
                        reasoning_effort=cfg.reasoning_effort,
                        apply_chat_template=cfg.apply_chat_template,
                        allow_eval_sampling=True,
                    )
                rewards, valid, n_err = _score_eval(trajs)

            eval_s = time.perf_counter() - te0
            memory_plan = sess.memory_plan

        if should_stop is not None and should_stop():
            return {
                "summary": {},
                "trajectories": [],
                "rewards": [],
                "valid": [],
                "n_errors": 0,
                "n_rft_written": 0,
                "rollouts_out": cfg.rollouts_out,
                "rft_out": cfg.rft_out,
                "metrics_out": cfg.metrics_out,
                "memory_plan": memory_plan,
                "stopped_early": True,
            }

        valid_r = [r for r, ok in zip(rewards, valid) if ok]
        mean_r = sum(valid_r) / len(valid_r) if valid_r else 0.0
        var_r = (
            sum((r - mean_r) ** 2 for r in valid_r) / len(valid_r)
            if valid_r
            else 0.0
        )
        mean_len = (
            sum(sum(1 for m in t.loss_mask if m) for t in trajs) / len(trajs)
            if trajs
            else 0.0
        )
        trunc_frac = (
            sum(
                1
                for t in trajs
                if t.finish_reason in ("length", "episode_length")
            )
            / len(trajs)
            if trajs
            else 0.0
        )
        err_frac = float(n_err) / len(trajs) if trajs else 0.0

        if cfg.rollouts_out is not None:
            r_path = Path(os.path.expanduser(cfg.rollouts_out))
            r_path.parent.mkdir(parents=True, exist_ok=True)
            with open(r_path, "w", encoding="utf-8") as fh:
                for traj, rew, ok in zip(trajs, rewards, valid):
                    rec = _build_rollout_record(
                        prompts[traj.prompt_idx],
                        traj,
                        reward=rew,
                        valid=ok,
                        prompt_global_idx=traj.prompt_idx,
                    )
                    fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
                fh.flush()

        n_rft_written = 0
        if cfg.rft_out is not None:
            rft_path = Path(os.path.expanduser(cfg.rft_out))
            rft_path.parent.mkdir(parents=True, exist_ok=True)
            min_r = float(cfg.rft_min_reward)
            chat_tmpl = getattr(tokenizer, "chat_template", None)
            with open(rft_path, "w", encoding="utf-8") as fh:
                for traj, rew, ok in zip(trajs, rewards, valid):
                    if not ok or float(rew) < min_r:
                        continue
                    row = _build_rft_messages(
                        prompts[traj.prompt_idx],
                        traj,
                        system_prompt=cfg.system_prompt,
                        chat_template=chat_tmpl,
                    )
                    if row is None:
                        continue
                    fh.write(json.dumps(row, ensure_ascii=True) + "\n")
                    n_rft_written += 1
                fh.flush()

        summary: dict[str, Any] = {
            "n_prompts": len(prompts),
            "group_size": int(cfg.group_size),
            "n_trajectories": len(trajs),
            "n_valid": len(valid_r),
            "eval_reward_mean": mean_r,
            "eval_reward_std": math.sqrt(var_r),
            "eval_mean_len": mean_len,
            "eval_truncated_frac": trunc_frac,
            "eval_error_frac": err_frac,
            "eval_s": eval_s,
            "prefill_s": float(rstats.prefill_s),
            "decode_s": float(rstats.decode_s),
            "prompt_tokens": int(rstats.prompt_tokens),
            "completion_tokens": int(rstats.completion_tokens),
            "n_rft_written": n_rft_written,
        }
        if has_env:
            summary["eval_mean_turns"] = (
                sum(t.num_turns for t in trajs) / len(trajs) if trajs else 0.0
            )

        if cfg.metrics_out is not None:
            m_path = Path(os.path.expanduser(cfg.metrics_out))
            m_path.parent.mkdir(parents=True, exist_ok=True)
            with open(m_path, "w", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {"event": "eval", "eval_only": True, **summary},
                        sort_keys=True,
                        ensure_ascii=True,
                    )
                    + "\n"
                )
                fh.flush()

        turns_str = (
            f"turns={summary['eval_mean_turns']:.2f} " if has_env else ""
        )
        rft_str = f" rft={n_rft_written}" if cfg.rft_out is not None else ""
        log(
            f"[rl] eval-only: prompts={len(prompts)} group={cfg.group_size} "
            f"trajs={len(trajs)} reward={mean_r:.4f} std={math.sqrt(var_r):.4f} "
            f"{turns_str}len={mean_len:.1f} trunc={trunc_frac:.2f} "
            f"err={err_frac:.2f}{rft_str} ({eval_s:.1f}s)"
        )

        return {
            "summary": summary,
            "trajectories": trajs,
            "rewards": rewards,
            "valid": valid,
            "n_errors": n_err,
            "n_rft_written": n_rft_written,
            "rollouts_out": cfg.rollouts_out,
            "rft_out": cfg.rft_out,
            "metrics_out": cfg.metrics_out,
            "memory_plan": memory_plan,
            "stopped_early": False,
        }
    finally:
        if eval_slot is not None:
            from gmlx.load.adapter import remove_gguf_adapter_slot

            remove_gguf_adapter_slot(model, slot=eval_slot)


def eval_rl(
    model_path: str | os.PathLike[str],
    *,
    prompts: Sequence[dict[str, Any]],
    reward_fn: Callable[[dict[str, Any], RolloutTrajectory], float] | None = None,
    env_step_fn: Callable[
        [Sequence[EnvStepInput]], Sequence[EnvStepOutput | Mapping[str, Any]]
    ]
    | None = None,
    config: RLConfig | None = None,
    should_stop: Callable[[], bool] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Load a GGUF model (optionally with a read-only ``--init-adapter``) and run ``--eval-only`` rollouts.

    Frees the loaded model and MLX cache before returning.
    """
    model_path = os.fspath(model_path)
    cfg = _promote_eval_only_config(config)

    if reward_fn is not None and cfg.reward_cmd is not None:
        raise ValueError("provide at most one of reward_fn and config.reward_cmd")
    if env_step_fn is not None and cfg.env_cmd is not None:
        raise ValueError("provide at most one of env_step_fn and config.env_cmd")
    has_env = env_step_fn is not None or cfg.env_cmd is not None
    validate_rl_inputs(
        cfg,
        prompts=prompts,
        dpo_pairs=None,
        has_reward=(reward_fn is not None or cfg.reward_cmd is not None),
        has_env=has_env,
    )
    _check_adapter_out_paths(
        None,
        base_path=model_path,
        init_adapter=cfg.init_adapter,
        metrics_out=cfg.metrics_out,
        rollouts_out=cfg.rollouts_out,
        rft_out=cfg.rft_out,
    )
    _probe_output_paths(
        ("--metrics-out", cfg.metrics_out),
        ("--rollouts-out", cfg.rollouts_out),
        ("--rft-out", cfg.rft_out),
    )

    from gmlx.load.preflight import preflight

    resolved, _note, res_err = resolve_model_arg(model_path)
    if res_err is not None:
        raise ValueError(res_err)
    _check_adapter_out_paths(
        None,
        base_path=resolved,
        init_adapter=cfg.init_adapter,
        metrics_out=cfg.metrics_out,
        rollouts_out=cfg.rollouts_out,
        rft_out=cfg.rft_out,
    )

    pf = preflight(resolved, hf_source=cfg.hf_source)
    base_arch = pf.arch
    _preload_validate_template_effort(pf, resolved, cfg)

    with contextlib.ExitStack() as stack:
        worker: RewardWorker | None = None
        if cfg.reward_cmd is not None:
            if should_stop is not None and should_stop():
                return {"summary": {}, "stopped_early": True, "n_rft_written": 0}
            worker = stack.enter_context(
                RewardWorker(cfg.reward_cmd, timeout=cfg.reward_timeout)
            )
        env_w: EnvWorker | None = None
        if cfg.env_cmd is not None:
            if should_stop is not None and should_stop():
                return {"summary": {}, "stopped_early": True, "n_rft_written": 0}
            env_w = stack.enter_context(
                EnvWorker(cfg.env_cmd, timeout=cfg.env_timeout)
            )

        (
            model,
            model_config,
            tokenizer,
            outside,
            unwired_pre,
            base_bytes,
            _base_names,
        ) = _load_model_for_rl(resolved, cfg, stack)
        try:
            if should_stop is not None and should_stop():
                return {"summary": {}, "stopped_early": True, "n_rft_written": 0}
            if worker is not None:
                worker.check_alive()
            if env_w is not None:
                env_w.check_alive()

            return eval_rl_model(
                model,
                tokenizer,
                model_config,
                prompts=prompts,
                reward_fn=reward_fn,
                reward_worker=worker,
                env_step_fn=env_step_fn,
                env_worker=env_w,
                config=cfg,
                base_arch=base_arch,
                outside_wired=outside,
                unwired_pre=unwired_pre,
                base_bytes=base_bytes,
                should_stop=should_stop,
                log_fn=log_fn,
            )
        finally:
            import gc

            del model, model_config, tokenizer
            gc.collect()
            mx.clear_cache()


def train_rl(
    model_path: str | os.PathLike[str],
    *,
    prompts: Sequence[dict[str, Any]] | None = None,
    dpo_pairs: Sequence[dict[str, Any]] | None = None,
    reward_fn: Callable[[dict[str, Any], RolloutTrajectory], float] | None = None,
    env_step_fn: Callable[
        [Sequence[EnvStepInput]], Sequence[EnvStepOutput | Mapping[str, Any]]
    ]
    | None = None,
    out_path: str | os.PathLike[str],
    config: RLConfig | None = None,
    should_stop: Callable[[], bool] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[str, int]:
    """Load a resident GGUF model, run RLVR or DPO/SimPO, and export a GGUF adapter or control vector.

    Frees the loaded model and MLX cache before returning.
    """
    model_path = os.fspath(model_path)
    out_path = os.fspath(out_path)
    cfg = config or RLConfig()
    if cfg.eval_only:
        raise ValueError("train_rl does not accept eval_only=True; call eval_rl instead")
    if reward_fn is not None and cfg.reward_cmd is not None:
        raise ValueError("provide at most one of reward_fn and config.reward_cmd")
    if env_step_fn is not None and cfg.env_cmd is not None:
        raise ValueError("provide at most one of env_step_fn and config.env_cmd")
    has_env = env_step_fn is not None or cfg.env_cmd is not None
    offline_pref = validate_rl_inputs(
        cfg,
        prompts=prompts,
        dpo_pairs=dpo_pairs,
        has_reward=(reward_fn is not None or cfg.reward_cmd is not None),
        has_env=has_env,
    )
    eff_steps_pre = _effective_steps(
        cfg,
        offline_pref=offline_pref,
        n_pairs=len(dpo_pairs) if (offline_pref and dpo_pairs is not None) else None,
        n_prompts=len(prompts) if (not offline_pref and prompts is not None) else None,
    )
    _check_adapter_out_paths(
        out_path,
        base_path=model_path,
        init_adapter=cfg.init_adapter,
        best_adapter_out=cfg.best_adapter_out,
        metrics_out=cfg.metrics_out,
        save_adapter_every=cfg.save_adapter_every,
        eff_steps=eff_steps_pre,
    )
    _probe_output_paths(
        ("--adapter-out", out_path),
        ("--best-adapter-out", cfg.best_adapter_out),
        ("--metrics-out", cfg.metrics_out),
    )
    ckpt_path = Path(cfg.ckpt_dir).expanduser() if cfg.ckpt_dir is not None else None
    if ckpt_path is not None:
        check_ckpt_dir_ready(ckpt_path, resume=cfg.resume)

    from gmlx.load.preflight import preflight

    resolved, _note, res_err = resolve_model_arg(model_path)
    if res_err is not None:
        raise ValueError(res_err)
    _check_adapter_out_paths(
        out_path,
        base_path=resolved,
        init_adapter=cfg.init_adapter,
        best_adapter_out=cfg.best_adapter_out,
        metrics_out=cfg.metrics_out,
        save_adapter_every=cfg.save_adapter_every,
        eff_steps=eff_steps_pre,
    )

    pf = preflight(resolved, hf_source=cfg.hf_source)
    base_arch = pf.arch
    _preload_validate_template_effort(pf, resolved, cfg)
    if cfg.adapter_type == "cvec":
        from gmlx.load.cvec import cvec_arch_refusal, parse_layer_spec
        from gmlx.load.gguf_meta import read_int
        from gmlx.load.headerscan import scan_gguf

        why = cvec_arch_refusal(base_arch, training=(cfg.algo != "es"))
        if why is not None:
            raise ValueError(why)
        if cfg.cvec_layers is not None:
            header_path = pf.shards[0] if getattr(pf, "shards", None) else resolved
            kv = scan_gguf(header_path, include_tensors=False).kv
            blocks = read_int(kv, f"{base_arch}.block_count")
            nextn = read_int(kv, f"{base_arch}.nextn_predict_layers") or 0
            if blocks is not None:
                parse_layer_spec(cfg.cvec_layers, blocks - nextn)
    ident = model_file_identity(resolved, base_arch=base_arch)
    if cfg.resume and ckpt_path is not None:
        rollout_bs = (
            0
            if offline_pref
            else (
                decode_batch()
                if cfg.rollout_batch_size is None
                else int(cfg.rollout_batch_size)
            )
        )
        expected_fp = rl_fingerprint(
            cfg,
            lora_mult=_fingerprint_lora_mult(cfg),
            model_ident=ident,
            prompts_hash=prompts_digest(prompts or ()),
            rollout_batch_size=rollout_bs,
            init_adapter_ident=adapter_file_identity(cfg.init_adapter),
            dpo_pairs_hash=prompts_digest(dpo_pairs) if dpo_pairs is not None else None,
            n_dpo_pairs=len(dpo_pairs) if dpo_pairs is not None else None,
            n_prompts=len(prompts) if prompts is not None else None,
            has_env=has_env,
        )
        check_ckpt_fingerprint(
            ckpt_path,
            expected_fp,
            ignore_keys=("keys",) if is_all_keys(cfg.keys) else (),
        )

    with contextlib.ExitStack() as stack:
        worker: RewardWorker | None = None
        if cfg.reward_cmd is not None:
            if should_stop is not None and should_stop():
                return out_path, 0
            worker = stack.enter_context(
                RewardWorker(cfg.reward_cmd, timeout=cfg.reward_timeout)
            )
        env_w: EnvWorker | None = None
        if cfg.env_cmd is not None:
            if should_stop is not None and should_stop():
                return out_path, 0
            env_w = stack.enter_context(
                EnvWorker(cfg.env_cmd, timeout=cfg.env_timeout)
            )

        (
            model,
            model_config,
            tokenizer,
            outside,
            unwired_pre,
            base_bytes,
            base_names,
        ) = _load_model_for_rl(resolved, cfg, stack)
        try:
            if should_stop is not None and should_stop():
                return out_path, 0
            if worker is not None:
                worker.check_alive()
            if env_w is not None:
                env_w.check_alive()

            summary = train_rl_model(
                model,
                tokenizer,
                model_config,
                prompts=prompts,
                dpo_pairs=dpo_pairs,
                reward_fn=reward_fn,
                reward_worker=worker,
                env_step_fn=env_step_fn,
                env_worker=env_w,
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
        finally:
            import gc

            del model, model_config, tokenizer
            gc.collect()
            mx.clear_cache()
