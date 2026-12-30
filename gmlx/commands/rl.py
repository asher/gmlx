"""``gmlx rl`` command line interface for RLVR, DPO, SimPO, and ES post-training (LoRA, VeRA, TinyLoRA, and control vectors) on GGUF models."""

from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path

from gmlx.tune.lora import LORA_KEYS, resolve_model_arg
from gmlx.tune.rl import (
    RLConfig,
    _check_adapter_out_paths,
    _effective_steps,
    _probe_output_paths,
    eval_rl,
    train_rl,
    validate_rl_inputs,
)
from gmlx.tune.rl_ckpt import check_ckpt_dir_ready
from gmlx.tune.rl_env import (
    EnvItemError,
    EnvWorkerError,
    load_env_callable,
)
from gmlx.tune.rl_preflight import RLMemoryRefused
from gmlx.tune.rl_reward import (
    RewardItemError,
    RewardWorkerError,
    has_active_workers,
    kill_active_workers_now,
    load_dpo_pairs_jsonl,
    load_eval_prompts_jsonl,
    load_prompts_jsonl,
    load_reward_callable,
)


def _normalize_out_path(raw: str | None) -> str | None:
    if raw is None:
        return None
    out = os.path.abspath(os.path.expanduser(raw))
    if raw.endswith(os.sep):
        out += os.sep
    return out


def _parse_keys(text: str) -> tuple[str, ...]:
    parts = tuple(p.strip() for p in text.split(",") if p.strip())
    if not parts:
        raise argparse.ArgumentTypeError("keys list must not be empty")
    return parts


def _build_parser(prog: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Train a LoRA adapter or control vector with RLVR (Dr.GRPO, GRPO, "
            "or DAPO), preference optimization (DPO or SimPO), or Evolution "
            "Strategies (ES, resident or --stream-experts) over a frozen GGUF "
            "model and export a GGUF file, or run standalone --eval-only "
            "evaluation and rejection fine-tuning collection."
        ),
    )
    p.add_argument(
        "model",
        help=(
            "Base GGUF path (sharded ok), or a server-config model id or alias "
            "resolved via --config or the default config."
        ),
    )
    p.add_argument(
        "--config",
        default=None,
        metavar="FILE",
        help=(
            "Server config YAML to resolve a model id or alias when model is "
            "not a file on disk (default: first default config)."
        ),
    )
    p.add_argument(
        "--prompts",
        default=None,
        metavar="PATH",
        help=(
            "Prompts JSONL path for RLVR, online DPO/SimPO, ES, or "
            "--eval-only. Training separates optional 'split': 'eval' rows "
            "for held-out eval, while --eval-only evaluates every row "
            "(default: None)."
        ),
    )
    p.add_argument(
        "--eval-prompts",
        default=None,
        metavar="PATH",
        help=(
            "Held-out eval prompts JSONL path, scored greedily at step 0, "
            "every --eval-every steps, and at completion (default: None)."
        ),
    )
    p.add_argument(
        "--dpo-data",
        default=None,
        metavar="PATH",
        help=(
            "Offline preference pairs JSONL path for DPO or SimPO. Rows hold "
            "prompt or messages plus chosen and rejected text, and may include "
            "'split': 'train' or 'eval' (default: None)."
        ),
    )
    p.add_argument(
        "--eval-dpo-data",
        default=None,
        metavar="PATH",
        help=(
            "Held-out preference pairs JSONL path scored at step 0, every "
            "--eval-every steps, and at completion (default: None)."
        ),
    )
    reward_grp = p.add_mutually_exclusive_group(required=False)
    reward_grp.add_argument(
        "--reward",
        default=None,
        metavar="SPEC",
        help=(
            "In-process Python verifier callable formatted as 'module:fn' or "
            "'file.py:fn' (mutually exclusive with --reward-cmd, --env, and "
            "--env-cmd, no kill timeout, default: None)."
        ),
    )
    reward_grp.add_argument(
        "--reward-cmd",
        default=None,
        metavar="CMD",
        help=(
            "Command string for a persistent JSONL reward worker subprocess "
            "(mutually exclusive with --reward, --env, and --env-cmd, parsed "
            "like a shell command, run directly without a shell, started "
            "before model load, default: None)."
        ),
    )
    p.add_argument(
        "--reward-timeout",
        type=float,
        default=30.0,
        metavar="SEC",
        help="Per-step batch timeout in seconds for --reward-cmd (default: 30.0).",
    )
    p.add_argument(
        "--on-reward-error",
        choices=("abort", "mask", "zero"),
        default="abort",
        help=(
            "Per-item verifier error policy: abort, mask, or zero "
            "(default: abort). Worker crashes and timeouts always abort."
        ),
    )
    env_grp = p.add_mutually_exclusive_group(required=False)
    env_grp.add_argument(
        "--env",
        default=None,
        metavar="SPEC",
        help=(
            "In-process Python multi-turn environment step callable formatted "
            "as 'module:fn' or 'file.py:fn' (mutually exclusive with "
            "--reward/--reward-cmd, default: None)."
        ),
    )
    env_grp.add_argument(
        "--env-cmd",
        default=None,
        metavar="CMD",
        help=(
            "Command string for a persistent JSONL multi-turn environment "
            "worker subprocess (run directly without a shell, started before "
            "model load, default: None)."
        ),
    )
    p.add_argument(
        "--env-timeout",
        type=float,
        default=60.0,
        metavar="SEC",
        help="Per-turn batch timeout in seconds for --env-cmd (default: 60.0).",
    )
    p.add_argument(
        "--on-env-error",
        choices=("abort", "mask", "zero"),
        default="abort",
        help=(
            "Per-item environment error policy: abort, mask, or zero "
            "(default: abort). Worker crashes and timeouts always abort."
        ),
    )
    p.add_argument(
        "--max-turns",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Maximum assistant turns per episode (default: 4 when --env or "
            "--env-cmd is set, 1 otherwise)."
        ),
    )
    p.add_argument(
        "--max-obs-tokens",
        type=int,
        default=512,
        metavar="N",
        help=(
            "Maximum tokens per appended environment observation turn "
            "(including chat-template wrapper tokens, default: 512)."
        ),
    )
    p.add_argument(
        "--max-episode-tokens",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Total token cap across prompt, assistant replies, and "
            "observations in a multi-turn episode (default: longest prompt + "
            "max_turns * max_completion_tokens + (max_turns - 1) * max_obs_tokens)."
        ),
    )
    p.add_argument(
        "--adapter-out",
        default=None,
        metavar="PATH",
        help=(
            "Output path for the exported .gguf LoRA adapter, or controlvector "
            "GGUF when --adapter-type cvec is set. Required unless --eval-only "
            "is set, and checked for writability before model load (default: None)."
        ),
    )
    p.add_argument(
        "--best-adapter-out",
        default=None,
        metavar="PATH",
        help=(
            "Output path to atomically export the adapter whenever held-out "
            "eval improves on the best score seen so far. Requires "
            "--eval-prompts, --eval-dpo-data, or 'split': 'eval' rows, "
            "refused with --eval-only (default: None)."
        ),
    )
    p.add_argument(
        "--save-adapter-every",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Export a periodic snapshot adapter <stem>.step<step:04d>.gguf "
            "beside --adapter-out every N steps before completion (positive "
            "integer, refused with --eval-only, default: None)."
        ),
    )
    p.add_argument(
        "--eval-only",
        action="store_true",
        default=False,
        help=(
            "Run rollouts and verifier or environment scoring without "
            "modifying weights or writing a training adapter. Allows omitting "
            "--adapter-out, defaults --group-size to 1, and enables "
            "--temperature 0, --top-p, --rollouts-out, and --rft-out "
            "(default: off)."
        ),
    )
    p.add_argument(
        "--rollouts-out",
        default=None,
        metavar="PATH",
        help=(
            "Output JSONL path recording one row per evaluated trajectory "
            "(requires --eval-only, default: None)."
        ),
    )
    p.add_argument(
        "--rft-out",
        default=None,
        metavar="PATH",
        help=(
            "Output JSONL path writing complete, valid trajectories with "
            "reward >= --rft-min-reward as chat messages ready for gmlx train "
            "--mask-prompt (requires --eval-only, refused with "
            "--no-chat-template, default: None)."
        ),
    )
    p.add_argument(
        "--rft-min-reward",
        type=float,
        default=1.0,
        metavar="F",
        help=(
            "Minimum reward threshold for trajectories written to --rft-out "
            "(requires --eval-only, default: 1.0)."
        ),
    )
    p.add_argument(
        "--metrics-out",
        default=None,
        metavar="PATH",
        help=(
            "Output JSONL path streaming flushed step and eval metric records. "
            "Truncates on fresh runs and appends on --resume (default: None)."
        ),
    )
    p.add_argument(
        "--algo",
        choices=("dr_grpo", "grpo", "dapo", "dpo", "simpo", "es"),
        default="dr_grpo",
        help=(
            "Training algorithm: dr_grpo, grpo, dapo, dpo, simpo, or es "
            "(default: dr_grpo)."
        ),
    )
    p.add_argument(
        "--stream-experts",
        action="store_true",
        default=False,
        help=(
            "Stream MoE routed experts from SSD during --algo es or "
            "--eval-only rollouts (refused on backprop training and dense "
            "models, default: off)."
        ),
    )
    p.add_argument(
        "--es-sigma",
        type=float,
        default=1e-3,
        metavar="F",
        help=(
            "Finite perturbation standard deviation > 0 for --algo es "
            "(default: 1e-3)."
        ),
    )
    p.add_argument(
        "--es-pop",
        type=int,
        default=8,
        metavar="N",
        help=(
            "Even antithetic population size >= 2 for --algo es "
            "(default: 8)."
        ),
    )
    p.add_argument(
        "--steps",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Number of RL training steps, mutually exclusive with --epochs "
            "(default: 100 for rollouts, 1 epoch for offline --dpo-data)."
        ),
    )
    p.add_argument(
        "--epochs",
        type=float,
        default=None,
        metavar="F",
        help=(
            "Positive finite training epochs over --prompts or --dpo-data, "
            "mutually exclusive with --steps. Resolves to "
            "max(1, ceil(epochs * n_items / prompts_per_step)) steps "
            "(default: None)."
        ),
    )
    p.add_argument(
        "--prompts-per-step",
        type=int,
        default=4,
        metavar="N",
        help=(
            "Prompt or pair slots per step drawn from --prompts or --dpo-data "
            "according to --prompt-order (default: 4)."
        ),
    )
    p.add_argument(
        "--prompt-order",
        choices=("sequential", "shuffle", "stratified"),
        default="sequential",
        help=(
            "Ordering over training prompts or preference pairs: sequential "
            "(file order), shuffle (deterministic per-epoch shuffle), or "
            "stratified (proportional interleaving by --stratify-key) "
            "(default: sequential)."
        ),
    )
    p.add_argument(
        "--stratify-key",
        default=None,
        metavar="KEY",
        help=(
            "Dotted path into each training JSONL row for --prompt-order "
            "stratified, such as meta.family or category. Required with "
            "stratified, refused otherwise (default: None)."
        ),
    )
    p.add_argument(
        "--group-size",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Rollout completions generated per prompt "
            "(default: 1 for es and --eval-only, 8 otherwise)."
        ),
    )
    p.add_argument(
        "--rollout-batch-size",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Maximum concurrent decode rows during rollouts. Prefill always "
            "runs one row at a time (default: device decode batch, usually 8)."
        ),
    )
    p.add_argument(
        "--micro-batch",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Trajectories (or preference pairs in DPO/SimPO) per "
            "forward/backward chunk, right-padded when >= 2 (default: 1)."
        ),
    )
    p.add_argument(
        "--mu-steps",
        type=int,
        default=1,
        metavar="N",
        help="Optimizer updates performed per rollout batch (default: 1).",
    )
    p.add_argument(
        "--max-completion-tokens",
        type=int,
        default=1024,
        metavar="N",
        help=(
            "Maximum generated tokens per completion, or per assistant turn "
            "in multi-turn RLVR (default: 1024)."
        ),
    )
    p.add_argument(
        "--overlong",
        choices=("mask", "soft_penalty", "keep"),
        default="mask",
        help=(
            "Handling for overlong completions: mask (drop truncated), "
            "soft_penalty (keep truncated at full penalty and ramp near the "
            "cap), or keep (default: mask)."
        ),
    )
    p.add_argument(
        "--overlong-buffer",
        type=int,
        default=256,
        metavar="N",
        help=(
            "Linear penalty ramp width in tokens for --overlong soft_penalty "
            "(default: 256)."
        ),
    )
    p.add_argument(
        "--overlong-max-penalty",
        type=float,
        default=1.0,
        metavar="F",
        help="Maximum penalty subtracted by --overlong soft_penalty (default: 1.0).",
    )
    p.add_argument(
        "--norm-adv",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Normalize group advantages by group standard deviation (default: "
            "off for dr_grpo, on for grpo and dapo)."
        ),
    )
    p.add_argument(
        "--kl-beta",
        type=float,
        default=0.0,
        metavar="F",
        help=(
            "Schulman k3 KL penalty weight against the frozen reference policy. "
            "0.0 skips the reference forward pass, refused on dpo, simpo, and "
            "es (default: 0.0)."
        ),
    )
    p.add_argument(
        "--dpo-beta",
        type=float,
        default=None,
        metavar="F",
        help=(
            "Inverse temperature beta for DPO and SimPO "
            "(default: 0.1 for dpo, 2.0 for simpo)."
        ),
    )
    p.add_argument(
        "--simpo-gamma",
        type=float,
        default=0.5,
        metavar="F",
        help="Target reward margin gamma for SimPO (default: 0.5).",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        metavar="F",
        help=(
            "Rollout sampling temperature (> 0 during training, >= 0 with 0 "
            "for greedy decoding in --eval-only). Also scales RLVR policy "
            "log-probabilities. Offline DPO and SimPO require 1.0 "
            "(default: 1.0)."
        ),
    )
    p.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        metavar="F",
        help=(
            "Nucleus sampling probability mass in (0, 1]. Must be 1.0 during "
            "RL training because policy-gradient updates require exact full-"
            "vocabulary rollout log-probabilities, and allowed in (0, 1] "
            "under --eval-only (default: 1.0)."
        ),
    )
    p.add_argument(
        "--tis-cap",
        type=float,
        default=2.0,
        metavar="F",
        help=(
            "Truncated importance sampling cap for policy-gradient terms. "
            "0 disables TIS (default: 2.0)."
        ),
    )
    p.add_argument(
        "--clip-low",
        type=float,
        default=0.2,
        metavar="F",
        help="Lower PPO/DAPO ratio clip bound in (0, 1) (default: 0.2).",
    )
    p.add_argument(
        "--clip-high",
        type=float,
        default=0.28,
        metavar="F",
        help="Upper PPO/DAPO ratio clip bound > 0 (default: 0.28).",
    )
    p.add_argument(
        "--entropy-coef",
        type=float,
        default=0.0,
        metavar="F",
        help=(
            "Subtracted per-token entropy bonus weight >= 0, refused on dpo, "
            "simpo, and es (default: 0.0)."
        ),
    )
    p.add_argument(
        "--adapter-type",
        choices=("lora", "vera", "tinylora", "cvec"),
        default=None,
        help=(
            "Trainable parameterization: lora (standard), vera (shared frozen "
            "random bases + diagonal vectors), tinylora (frozen top-r SVD + "
            "tiny projected vector v), or cvec (per-layer residual control "
            "vectors exported as a llama.cpp controlvector GGUF). "
            "Default: tinylora for es, lora otherwise."
        ),
    )
    p.add_argument(
        "--cvec-layers",
        default=None,
        metavar="SPEC",
        help=(
            "0-based decoder block indices or ranges to steer when "
            "--adapter-type cvec is set, within 1..n_layer-1 (for example "
            "12-28 or 4,8,12-16). Default: all steerable layers 1..n_layer-1."
        ),
    )
    p.add_argument(
        "--vera-d-init",
        type=float,
        default=0.1,
        metavar="F",
        help="Initial value for VeRA lambda_d vector (requires --adapter-type vera, default: 0.1).",
    )
    p.add_argument(
        "--tinylora-u",
        type=int,
        default=1,
        metavar="N",
        help="Projection count u >= 1 per TinyLoRA vector v (requires --adapter-type tinylora, default: 1).",
    )
    p.add_argument(
        "--tinylora-tie",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Modules sharing each TinyLoRA vector v: 1 = untied, 0 = tie all "
            "modules into one vector, > 1 = tie every N modules (requires "
            "--adapter-type tinylora, default: 1)."
        ),
    )
    p.add_argument(
        "--rank",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Adapter rank >= 1 for lora, vera, and tinylora, refused with "
            "--adapter-type cvec (default: 8 for lora or inherited from "
            "--init-adapter, 64 for vera, 2 for tinylora)."
        ),
    )
    p.add_argument(
        "--lora-alpha",
        type=float,
        default=None,
        metavar="F",
        help=(
            "LoRA alpha > 0, mutually exclusive with --scale "
            "(default: 2 * rank, or inherited from --init-adapter)."
        ),
    )
    p.add_argument(
        "--scale",
        type=float,
        default=None,
        metavar="F",
        help=(
            "Raw adapter multiplier > 0 for lora, vera, and tinylora, mutually "
            "exclusive with --lora-alpha and --rslora, and refused with "
            "--adapter-type cvec (default: None for lora, 1.0 for vera and tinylora)."
        ),
    )
    p.add_argument(
        "--rslora",
        action="store_true",
        default=False,
        help="Use alpha / sqrt(rank) scaling. Incompatible with --scale (default: off).",
    )
    p.add_argument(
        "--init-adapter",
        default=None,
        metavar="PATH",
        help=(
            "Existing GGUF LoRA adapter to continue from, held as the frozen "
            "reference policy on dpo and on RLVR when --kl-beta > 0 (skipped "
            "on simpo, default: None)."
        ),
    )
    p.add_argument(
        "--rescale-init-scale",
        action="store_true",
        default=False,
        help=(
            "Rescale initial lora_b weights when explicit LoRA scale settings "
            "differ from --init-adapter (default: off)."
        ),
    )
    p.add_argument(
        "--stack-init-adapter",
        action="store_true",
        default=False,
        help=(
            "Keep --init-adapter frozen beside fresh trainable RL LoRA "
            "factors at independent rank and scale (default: off)."
        ),
    )
    p.add_argument(
        "--export-delta-only",
        action="store_true",
        default=False,
        help=(
            "With --stack-init-adapter, export only the trainable RL delta "
            "without merging the frozen --init-adapter (required when "
            "--init-adapter has token_embd pairs, default: off)."
        ),
    )
    p.add_argument(
        "--expert-lora",
        action="store_true",
        default=False,
        help=(
            "Also adapt supported MoE routed expert down-projection stacks "
            "(ffn_down_exps) with 3D LoRA (default: off)."
        ),
    )
    p.add_argument(
        "--expert-rank",
        type=int,
        default=None,
        metavar="N",
        help=(
            "LoRA rank >= 1 for --expert-lora stacks (default: match --rank)."
        ),
    )
    p.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        metavar="F",
        help=(
            "Base learning rate (default for backprop: lora 3e-5 RLVR / 1e-5 "
            "dpo and simpo, vera 1e-2 RLVR / 1e-3 dpo and simpo, tinylora "
            "3e-3, cvec 1e-5, and for es: tinylora 1e-2, vera 1e-2, "
            "cvec 5e-3, lora 1e-3)."
        ),
    )
    p.add_argument(
        "--lora-plus-ratio",
        type=float,
        default=1.0,
        metavar="F",
        help="LoRA+ learning-rate multiplier on lora_b weights relative to lora_a (default: 1.0).",
    )
    p.add_argument(
        "--warmup",
        type=float,
        default=0.05,
        metavar="F",
        help="Linear warmup fraction of steps * mu_steps in [0, 1] (default: 0.05).",
    )
    p.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
        metavar="F",
        help="AdamW weight decay >= 0 (default: 0.0).",
    )
    p.add_argument(
        "--grad-clip",
        type=float,
        default=None,
        metavar="F",
        help=(
            "Global L2 gradient-norm clip for backprop algorithms. 0 disables "
            "clipping. Refused with --algo es and --eval-only (default: 1.0 "
            "for backprop)."
        ),
    )
    p.add_argument(
        "--num-layers",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Number of top decoder layers to adapt for lora, vera, and "
            "tinylora. Refused with --adapter-type cvec, which uses "
            "--cvec-layers instead (default: all layers)."
        ),
    )
    p.add_argument(
        "--keys",
        type=_parse_keys,
        default=None,
        metavar="LIST",
        help=(
            "Comma-separated layer-relative module paths to adapt for lora, "
            "vera, and tinylora (such as self_attn.q_proj,mlp.down_proj), or "
            "'all' to auto-discover every adaptable dense linear projection "
            "in the target layers. Output head keys, mixed 'all', and "
            "--adapter-type cvec are refused (default: self_attn.{q,k,v,o}_proj "
            "and mlp.{gate,up,down}_proj)."
        ),
    )
    p.add_argument(
        "--grad-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable per-layer activation checkpointing during backward. "
            "Unsupported architectures are refused even with "
            "--no-grad-checkpoint (default: on)."
        ),
    )
    p.add_argument(
        "--kv-bits",
        type=int,
        default=None,
        metavar="BITS",
        help=(
            "Optional uniform affine rollout KV cache quantization bits "
            "(2, 3, 4, 6, or 8, group size 64). Unsupported stacks fall back "
            "to fp16 or refuse (default: None)."
        ),
    )
    p.add_argument(
        "--system-prompt",
        default=None,
        metavar="STR",
        help="Optional system message prepended before templated prompts (default: None).",
    )
    p.add_argument(
        "--thinking",
        choices=("on", "off", "adaptive"),
        default=None,
        help=(
            "Thinking template control: on, off, or adaptive "
            "(default: model template default)."
        ),
    )
    p.add_argument(
        "--reasoning-effort",
        default=None,
        metavar="LEVEL",
        help=(
            "Reasoning effort level for models that grade thinking depth "
            "(mapped to the template's effort variable, default: model "
            "template default)."
        ),
    )
    p.add_argument(
        "--no-chat-template",
        action="store_true",
        default=False,
        help=(
            "Treat each row's 'prompt' text as already templated. Refuses "
            "'messages' rows, --system-prompt, --thinking, and "
            "--reasoning-effort (default: off)."
        ),
    )
    p.add_argument(
        "--eval-every",
        type=int,
        default=25,
        metavar="N",
        help="Held-out eval interval in steps (default: 25).",
    )
    p.add_argument(
        "--ckpt-dir",
        default=None,
        metavar="DIR",
        help=(
            "Checkpoint directory. Refuses existing checkpoints unless --resume "
            "is passed, refused with --eval-only (default: ./rl-ckpt)."
        ),
    )
    p.add_argument(
        "--no-ckpt",
        action="store_true",
        default=False,
        help="Disable saving run checkpoints (default: off).",
    )
    p.add_argument(
        "--save-every",
        type=int,
        default=25,
        metavar="N",
        help="Checkpoint save interval in steps (default: 25).",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume training from the checkpoint in --ckpt-dir (default: off).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        metavar="N",
        help="Master seed driving deterministic per-row rollouts and adapter initialization (default: 0).",
    )
    p.add_argument(
        "--cache-limit-gb",
        type=float,
        default=None,
        metavar="F",
        help="Optional upper ceiling in GB on MLX's buffer cache (default: auto).",
    )
    p.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Proceed past whole-machine memory preflight refusals (default: off).",
    )
    p.add_argument(
        "--chunk",
        type=int,
        default=512,
        metavar="N",
        help=(
            "Row chunk size for the chunked LM head projection. Larger chunks "
            "use more temporary logit memory (default: 512)."
        ),
    )
    p.add_argument(
        "--strict-gap-guard",
        action="store_true",
        default=False,
        help="Raise an error instead of warning if rollout_learner_gap spikes (default: off).",
    )
    p.add_argument(
        "--hf-source",
        default=None,
        metavar="ID",
        help="Optional HF repo id or directory for tokenizer/config fallback (default: None).",
    )
    return p


def cmd_rl(argv: list[str], prog: str = "gmlx rl") -> int:
    parser = _build_parser(prog)
    a = parser.parse_args(argv)

    if a.eval_only:
        ckpt_dir = a.ckpt_dir
    else:
        if a.resume and a.no_ckpt:
            print("error: --resume cannot be combined with --no-ckpt", file=sys.stderr)
            return 2
        ckpt_dir = None if a.no_ckpt else (
            a.ckpt_dir if a.ckpt_dir is not None else "./rl-ckpt"
        )

    adapter_out = _normalize_out_path(a.adapter_out)
    best_adapter_out = _normalize_out_path(a.best_adapter_out)
    rollouts_out = _normalize_out_path(a.rollouts_out)
    rft_out = _normalize_out_path(a.rft_out)
    metrics_out = _normalize_out_path(a.metrics_out)

    try:
        if a.eval_only:
            if adapter_out is not None:
                raise ValueError("--adapter-out cannot be combined with --eval-only")
            if a.ckpt_dir is not None:
                raise ValueError("--ckpt-dir cannot be combined with --eval-only")
            if a.no_ckpt:
                raise ValueError("--no-ckpt cannot be combined with --eval-only")
            if a.keys is not None:
                raise ValueError("--keys cannot be combined with --eval-only")
            if a.dpo_data is not None:
                raise ValueError(
                    "--dpo-data cannot be combined with --eval-only; "
                    "pass --prompts with a verifier or environment"
                )
            if a.eval_prompts is not None:
                raise ValueError(
                    "--eval-prompts cannot be combined with --eval-only; "
                    "pass your evaluation file to --prompts"
                )
            if a.eval_dpo_data is not None:
                raise ValueError(
                    "--eval-dpo-data cannot be combined with --eval-only"
                )
            if a.prompts is None:
                raise ValueError("--eval-only requires --prompts")
            train_prompts = load_eval_prompts_jsonl(a.prompts)
            eval_prompts: list[dict] = []
            train_dpo_pairs = None
            eval_dpo_pairs: list[dict] = []
        else:
            if adapter_out is None:
                raise ValueError(
                    "--adapter-out is required unless --eval-only is set"
                )
            train_prompts = None
            eval_prompts = []
            train_dpo_pairs = None
            eval_dpo_pairs = []
            if a.prompts is not None:
                train_prompts, eval_prompts = load_prompts_jsonl(
                    a.prompts, a.eval_prompts
                )
            elif a.eval_prompts is not None:
                raise ValueError("--eval-prompts requires --prompts")
            if a.dpo_data is not None:
                train_dpo_pairs, eval_dpo_pairs = load_dpo_pairs_jsonl(
                    a.dpo_data, a.eval_dpo_data
                )
            elif a.eval_dpo_data is not None:
                raise ValueError("--eval-dpo-data requires --dpo-data")

            if a.adapter_type == "cvec" and a.keys is not None:
                raise ValueError("--keys is not supported with --adapter-type cvec")

        cfg = RLConfig(
            algo=a.algo,
            stream_experts=bool(a.stream_experts),
            es_sigma=a.es_sigma,
            es_pop=a.es_pop,
            steps=a.steps,
            epochs=a.epochs,
            prompts_per_step=a.prompts_per_step,
            prompt_order=a.prompt_order,
            stratify_key=a.stratify_key,
            group_size=a.group_size,
            rollout_batch_size=a.rollout_batch_size,
            micro_batch=a.micro_batch,
            mu_steps=a.mu_steps,
            max_completion_tokens=a.max_completion_tokens,
            overlong_handling=a.overlong,
            overlong_buffer=a.overlong_buffer,
            overlong_max_penalty=a.overlong_max_penalty,
            norm_adv=a.norm_adv,
            kl_beta=a.kl_beta,
            dpo_beta=a.dpo_beta,
            simpo_gamma=a.simpo_gamma,
            temperature=a.temperature,
            top_p=a.top_p,
            eval_only=bool(a.eval_only),
            tis_cap=None if a.tis_cap == 0.0 else a.tis_cap,
            clip_low=a.clip_low,
            clip_high=a.clip_high,
            entropy_coef=a.entropy_coef,
            rank=a.rank,
            lora_alpha=a.lora_alpha,
            scale=a.scale,
            rslora=a.rslora,
            adapter_type=a.adapter_type,
            vera_d_init=a.vera_d_init,
            tinylora_u=a.tinylora_u,
            tinylora_tie=a.tinylora_tie,
            cvec_layers=a.cvec_layers,
            init_adapter=(
                os.path.expanduser(a.init_adapter)
                if a.init_adapter is not None
                else None
            ),
            rescale_init_scale=a.rescale_init_scale,
            stack_init_adapter=a.stack_init_adapter,
            export_delta_only=a.export_delta_only,
            expert_lora=a.expert_lora,
            expert_rank=a.expert_rank,
            learning_rate=a.learning_rate,
            lora_plus_ratio=a.lora_plus_ratio,
            warmup=a.warmup,
            weight_decay=a.weight_decay,
            grad_clip=a.grad_clip,
            dropout=0.0,
            num_layers=a.num_layers,
            keys=LORA_KEYS if a.keys is None else a.keys,
            grad_checkpoint=bool(a.grad_checkpoint),
            kv_bits=a.kv_bits,
            system_prompt=a.system_prompt,
            thinking=a.thinking,
            reasoning_effort=a.reasoning_effort,
            apply_chat_template=not a.no_chat_template,
            eval_prompts=eval_prompts or None,
            eval_dpo_pairs=eval_dpo_pairs or None,
            eval_every=a.eval_every,
            best_adapter_out=best_adapter_out,
            save_adapter_every=a.save_adapter_every,
            rollouts_out=rollouts_out,
            rft_out=rft_out,
            rft_min_reward=a.rft_min_reward,
            metrics_out=metrics_out,
            reward_cmd=a.reward_cmd,
            reward_timeout=a.reward_timeout,
            on_reward_error=a.on_reward_error,
            env_cmd=a.env_cmd,
            env_timeout=a.env_timeout,
            on_env_error=a.on_env_error,
            max_turns=a.max_turns,
            max_obs_tokens=a.max_obs_tokens,
            max_episode_tokens=a.max_episode_tokens,
            ckpt_dir=ckpt_dir,
            save_every=a.save_every,
            resume=a.resume,
            seed=a.seed,
            cache_limit_gb=a.cache_limit_gb,
            force=a.force,
            chunk=a.chunk,
            strict_gap_guard=a.strict_gap_guard,
            hf_source=a.hf_source,
        )
        offline_pref = validate_rl_inputs(
            cfg,
            prompts=train_prompts,
            dpo_pairs=train_dpo_pairs,
            has_reward=(a.reward is not None or a.reward_cmd is not None),
            has_env=(a.env is not None or a.env_cmd is not None),
        )
        eff_steps_pre = (
            None
            if cfg.eval_only
            else _effective_steps(
                cfg,
                offline_pref=offline_pref,
                n_pairs=len(train_dpo_pairs)
                if (offline_pref and train_dpo_pairs is not None)
                else None,
                n_prompts=len(train_prompts)
                if (not offline_pref and train_prompts is not None)
                else None,
            )
        )
        _check_adapter_out_paths(
            adapter_out,
            init_adapter=cfg.init_adapter,
            best_adapter_out=best_adapter_out,
            metrics_out=metrics_out,
            rollouts_out=rollouts_out,
            rft_out=rft_out,
            save_adapter_every=cfg.save_adapter_every,
            eff_steps=eff_steps_pre,
        )
        _probe_output_paths(
            ("--adapter-out", adapter_out),
            ("--best-adapter-out", best_adapter_out),
            ("--metrics-out", metrics_out),
            ("--rollouts-out", rollouts_out),
            ("--rft-out", rft_out),
        )
        if ckpt_dir is not None:
            check_ckpt_dir_ready(Path(ckpt_dir).expanduser(), resume=cfg.resume)
        reward_fn = load_reward_callable(a.reward) if a.reward is not None else None
        env_step_fn = load_env_callable(a.env) if a.env is not None else None
    except (ValueError, OSError, ImportError) as e:
        print(f"error: {e}", file=sys.stderr, flush=True)
        return 2

    base, note, res_err = resolve_model_arg(a.model, a.config)
    if res_err is not None:
        print(f"error: {res_err}", file=sys.stderr, flush=True)
        return 2
    try:
        _check_adapter_out_paths(
            adapter_out,
            base_path=base,
            init_adapter=cfg.init_adapter,
            best_adapter_out=best_adapter_out,
            metrics_out=metrics_out,
            rollouts_out=rollouts_out,
            rft_out=rft_out,
            save_adapter_every=cfg.save_adapter_every,
            eff_steps=eff_steps_pre,
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr, flush=True)
        return 2
    if note is not None:
        print(f"[config] {note}", flush=True)

    stop_requested = False
    prev_handler = None
    has_sig = False

    def _on_sigint(_signum, _frame):
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            if not has_active_workers():
                signal.signal(signal.SIGINT, signal.SIG_DFL)
            if cfg.eval_only:
                stop_msg = b"\nstopping eval (press Ctrl-C again to abort)\n"
            elif cfg.algo == "es":
                stop_msg = (
                    b"\nstopping after current arm (press Ctrl-C again to abort)\n"
                )
            else:
                stop_msg = (
                    b"\nstopping after current step (press Ctrl-C again to abort)\n"
                )
            try:
                os.write(2, stop_msg)
            except OSError:
                pass
        else:
            kill_active_workers_now()
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGINT)

    model_arg = (
        os.path.abspath(os.path.expanduser(base))
        if os.path.exists(os.path.expanduser(base))
        else base
    )

    try:
        try:
            prev_handler = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _on_sigint)
            has_sig = True
        except ValueError:
            has_sig = False

        if cfg.eval_only:
            assert train_prompts is not None
            eval_res = eval_rl(
                model_arg,
                prompts=train_prompts,
                reward_fn=reward_fn,
                env_step_fn=env_step_fn,
                config=cfg,
                should_stop=lambda: stop_requested,
                log_fn=lambda msg: print(msg, flush=True),
            )
            if stop_requested or eval_res.get("stopped_early"):
                print("[gmlx] eval stopped before completion", flush=True)
                return 130
            return 0

        assert adapter_out is not None
        out_path, n_modules = train_rl(
            model_arg,
            prompts=train_prompts,
            dpo_pairs=train_dpo_pairs,
            reward_fn=reward_fn,
            env_step_fn=env_step_fn,
            out_path=adapter_out,
            config=cfg,
            should_stop=lambda: stop_requested,
            log_fn=lambda msg: print(msg, flush=True),
        )
    except (RLMemoryRefused, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr, flush=True)
        return 2
    except (
        RewardWorkerError,
        RewardItemError,
        EnvWorkerError,
        EnvItemError,
        RuntimeError,
    ) as e:
        print(f"error: {e}", file=sys.stderr, flush=True)
        return 1
    finally:
        if has_sig and prev_handler is not None:
            signal.signal(signal.SIGINT, prev_handler)

    what = (
        f"{n_modules}-layer control vector"
        if cfg.adapter_type == "cvec"
        else f"{n_modules}-module LoRA adapter"
    )
    kind = "control vector" if cfg.adapter_type == "cvec" else "adapter"
    if stop_requested:
        if n_modules == 0:
            print(f"[gmlx] stopped before step 0; no {kind} written", flush=True)
        else:
            print(
                f"[gmlx] stopped early; wrote {what} -> {out_path}",
                flush=True,
            )
        return 130
    if n_modules == 0:
        print(f"[gmlx] completed 0 steps; no {kind} written", flush=True)
        return 0
    print(f"[gmlx] wrote {what} -> {out_path}", flush=True)
    return 0
