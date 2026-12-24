# RL reference

Reference details for `gmlx rl`, verifier protocols, algorithms, memory
preflight, checkpoints, and the Python API. For guides and worked steps,
see [Reinforcement learning](rl.md) and
[Preference optimization and SFT continuation](rl-preference.md). For the
full CLI flag table, see [CLI reference](cli.md#gmlx-rl).

- [Prompt and pair schemas](#prompt-and-pair-schemas)
- [Verifier protocols](#verifier-protocols)
- [Algorithms and training settings](#algorithms-and-training-settings)
- [Memory preflight and tuning knobs](#memory-preflight-and-tuning-knobs)
- [Checkpoints, resume and Ctrl-C](#checkpoints-resume-and-ctrl-c)
- [Python API](#python-api)
- [Limitations](#limitations)

## Prompt and pair schemas

Each non-empty line in `--prompts`, `--eval-prompts`, `--dpo-data`, or
`--eval-dpo-data` is a JSON object:

| Row type | Example |
|---|---|
| Chat prompt | `{"id": "p1", "messages": [{"role": "user", "content": "..."}], "meta": {...}}` |
| Text prompt | `{"id": "p2", "prompt": "...", "meta": {...}}` |
| Preference pair | `{"prompt": "...", "chosen": "...", "rejected": "...", "split": "train"}` |

Validation runs before model load:

- `"meta"`, when present and not `null`, must be a JSON object.
- `"id"`, when present and not `null`, must be a string or integer (not a
  boolean).
- `"messages"` must be a non-empty list of objects with string `"role"`
  and `"content"`. `--system-prompt` is refused if `messages[0]["role"]`
  is already `"system"`.
- `"split"` accepts `"train"` (default when omitted) or `"eval"`.
- `--no-chat-template` requires non-empty `"prompt"` text and refuses
  `"messages"`, `--system-prompt`, and `--thinking`.
- Any rendered prompt that tokenizes to zero tokens is refused.
- In `--dpo-data` and `--eval-dpo-data`, `"chosen"` and `"rejected"` must
  be non-empty strings.

## Verifier protocols

Choose `--reward` for a fast in-process Python function, or
`--reward-cmd` for an isolated subprocess with a hard per-step timeout.

### In-process Python (`--reward`)

Pass `module:fn` or `path/to/file.py:fn`. Modules in the current folder
and sibling imports beside a `.py` file resolve automatically. The
function receives `(meta, traj)` and returns a finite `int` or `float`
(not `bool`).

`traj` is a `RolloutTrajectory` with these fields:

| Field | Contents |
|---|---|
| `answer_text` | Final reply text after stripping reasoning tags when present. |
| `thinking_text` | Reasoning text captured inside thinking tags or headers, or empty. |
| `text` | Full detokenized reply without the terminating stop token. |
| `finish_reason` | `"stop"` if the model stopped on its own, or `"length"` if capped. |
| `completion_ids` | Generated token ids, including any terminating stop token. |
| `meta` | Copy of the prompt row's `meta` dictionary. |
| `prompt_text` | Rendered prompt string passed to the model. |
| `prompt_id` | Optional `id` from the prompt row (integer ids are converted to `str`), or `None`. |

Score `traj.answer_text` rather than `traj.text` on thinking models so an
answer inside the scratchpad does not earn credit by mistake.

### Subprocess worker (`--reward-cmd`)

The worker spawns once before the model loads, directly without a shell
(pipes, redirects, shell `$VAR` expansion, and `~` expansion do not apply,
though the worker still inherits the parent process environment). It runs
in its own process group so Ctrl-C lets the current step finish cleanly. A missing executable or immediate startup crash fails before
model load. Its stderr prints directly to your terminal.

Each step writes one JSON line to stdin and waits up to
`--reward-timeout` seconds (default `30.0`, covering write and read) for
one JSON line on stdout:

```json
{"step": 0, "items": [{"id": "p1", "prompt": "...", "text": "...", "answer_text": "...", "thinking_text": "...", "finish_reason": "stop", "meta": {"answer": "42"}}]}
```

When a row omits `"id"`, the worker receives `"<prompt_idx>:<sample_idx>"`,
where `prompt_idx` is the 0-based index within the current step batch
(not the line number in `--prompts`). Eval batches reuse the same
protocol with the eval step label.

Reply with a JSON object containing `rewards` and optional `errors`, both
matching the item count:

```json
{"rewards": [1.0], "errors": [null]}
```

Minimal starting worker (`--reward-cmd "python3 worker.py"`):

```python
import json
import re
import sys

for line in sys.stdin:
    req = json.loads(line)
    rewards = []
    errors = []
    for item in req["items"]:
        m = re.search(r"ANSWER:\s*(-?\d+)", item["answer_text"])
        if not m:
            rewards.append(0.0)
        elif m.group(1) == str(item["meta"]["answer"]):
            rewards.append(1.0)
        else:
            rewards.append(0.25)
        errors.append(None)
    sys.stdout.write(json.dumps({"rewards": rewards, "errors": errors}) + "\n")
    sys.stdout.flush()
```

### Error handling

Worker crashes, timeouts, invalid UTF-8 or malformed JSON, non-object
replies, missing/non-list/wrong-length `rewards`, and non-list or
wrong-length `errors` always abort training cleanly (saving a checkpoint
if enabled and at least one step finished).

Per-item errors follow `--on-reward-error`:

- `abort` (default): stop cleanly, printing the traceback for `--reward`
  or the worker error message for `--reward-cmd`.
- `mask`: drop the bad item from group statistics and loss. For
  `--reward`, logs the first failure per batch with its file and line.
  `--reward-cmd` prints only its own stderr and reports `err` on the step
  line.
- `zero`: score the bad item as `0.0` and keep it in training (same
  logging as `mask`).

Exceptions, booleans, non-numeric or non-finite scores, and non-null
non-empty entries in `errors` (even beside a finite score) all count as
per-item errors.

## Algorithms and training settings

| Algo | Objective | Default `norm_adv` |
|---|---|---|
| `dr_grpo` (default) | Group-centered rewards normalized by kept count times `--max-completion-tokens`. | Off |
| `grpo` | Group advantages divided by reward std, averaged per completion. | On |
| `dapo` | Per-token average across all kept completions in the step batch. | On |
| `dpo` | Reference-anchored preference loss (`--dpo-beta`, default `0.1`). | Unused |
| `simpo` | Reference-free length-normalized preference loss (`--dpo-beta`, default `2.0`, `--simpo-gamma`, default `0.5`). | Unused |

Start with `dr_grpo` (default), which avoids length bias and noisy
standard-deviation division on small groups. Choose `grpo` when reward
scale shifts across prompts and you want group-normalized advantages.
Choose `dapo` when reply lengths vary widely and you want every token
weighted equally across the step batch. For `dpo` and `simpo`, see
[Preference optimization and SFT continuation](rl-preference.md).

Key RLVR and LoRA options:

- `--overlong`: `mask` (default, drops truncated replies), `soft_penalty`
  (keeps truncated replies with the full `--overlong-max-penalty` and
  ramps a linear penalty over `--overlong-buffer` tokens near the cap,
  while logged `reward` stays raw), or `keep`.
- `--kl-beta` (default `0.0`): Schulman k3 KL penalty against the frozen
  reference model (`0.0` skips the reference pass, refused on `dpo` and
  `simpo`).
- `--mu-steps` (default `1`): optimizer updates per rollout batch. In
  RLVR, values above `1` apply ratio clipping via `--clip-low` (`0.2`) and
  `--clip-high` (`0.28`).
- `--tis-cap` (default `2.0`): caps truncated importance sampling weights
  (`0` disables).
- `--entropy-coef` (default `0.0`): entropy bonus weight (refused on
  `dpo` and `simpo`).
- `--temperature` (default `1.0`): rollout sampling and RLVR policy
  log-probability temperature (must be positive and finite with finite
  reciprocal). DPO and SimPO score at `1.0`, and offline `--dpo-data`
  requires `1.0`.
- `--keys` (default: `self_attn.q_proj`, `self_attn.k_proj`,
  `self_attn.v_proj`, `self_attn.o_proj`, `mlp.gate_proj`, `mlp.up_proj`,
  `mlp.down_proj`): layer-relative Python module paths to adapt. These 7
  defaults skip [GDN](glossary.md#gdn) `linear_attn.*` projections on
  Qwen3.5, 3.6, 3.8, and 4 and routed MoE expert stacks. Output head keys
  are refused.
- `--num-layers` (default: all layers): adapt only the top N decoder
  layers.
- `--rslora` and `--lora-plus-ratio`: enable `--rslora` (`alpha / sqrt(rank)`)
  when experimenting with higher ranks (`32` and above) so update scale
  stays steady, and raise `--lora-plus-ratio` (for example `4.0` to `8.0`)
  to give `lora_b` a faster learning rate than `lora_a`.
- `--init-adapter`: external GGUF adapters from llama.cpp with merged
  shared-input pairs (such as `ssm_beta_alpha` and `attn_qkv_gate`) and
  3D `ffn_down_exps` expert pairs are unpacked automatically. Pass
  `--stack-init-adapter` to keep the starting adapter frozen beside a
  fresh trainable RL adapter at an independent rank and scale, and
  `--export-delta-only` to write only the RL delta. See
  [Preference optimization and SFT continuation](rl-preference.md#stacking-instead-of-editing)
  and [CLI reference](cli.md#gmlx-rl) for all rank, scale, learning rate,
  and schedule defaults.

### Expert LoRA

Pass `--expert-lora` to adapt routed MoE expert down-projection stacks
(`ffn_down_exps`) with 3D LoRA alongside dense layers (`--expert-rank`
defaults to `--rank`). Works on standard gated-MLP MoE models such as
Qwen3-MoE, Qwen3.5/4 MoE, Gemma 4 MoE, DeepSeek, and GLM-5. NemoChonk
and Nemotron-H expert blocks are refused before training starts, and
passing `--expert-lora` on a dense model is refused. Exported 3D LoRA
adapters load directly in `gmlx` and llama.cpp:

```sh
gmlx rl moe-model.gguf --algo dpo --dpo-data pairs.jsonl \
    --expert-lora --rank 8 --expert-rank 4 --thinking off \
    --adapter-out moe-dpo.gguf
```

### Adapter types

`lora`, `vera`, and `tinylora` export standard GGUF LoRA files. `cvec`
trains one residual vector per selected block and exports a
llama.cpp-compatible control-vector GGUF applied with `--control-vector`
or `control_vectors:`. `vera` and `tinylora` need higher learning rates
than LoRA, while `cvec` defaults to a conservative `1e-5` so sensitive
models do not drift on the first update:

| Type | Default `--rank` | Default `--learning-rate` (RLVR / DPO and SimPO) | Best for |
|---|---|---|---|
| `lora` (default) | `8` | `3e-5` / `1e-5` | General use. Required for `--init-adapter`, `--expert-lora`, `--rslora`, and `--lora-plus-ratio`. |
| `vera` | `64` | `1e-2` / `1e-3` | Lower optimizer state at high rank over shared frozen bases (`--vera-d-init`, default `0.1`). |
| `tinylora` | `2` | `3e-3` / `3e-3` | Ultra-few trainable parameters over frozen top-r SVD (`--tinylora-u`, default `1`), small rank-2 export. |
| `cvec` | Refused | `1e-5` / `1e-5` | Residual steering vectors (`--cvec-layers`, default `1..n_layer-1`), exported as a tiny control-vector GGUF. |

Three practical notes when picking `vera`, `tinylora`, or `cvec`:

- `vera` trains only two diagonal vectors per layer, which cuts optimizer
  memory during training, but the exported GGUF expands to a standard
  rank-64 LoRA file (roughly 8x larger on disk than rank-8 LoRA unless
  you pass a smaller `--rank`).
- `tinylora` perturbs the top singular directions of each weight matrix,
  so check drift with `gmlx kld` and lower `--learning-rate` if KLD
  climbs.
- `cvec` trains one float32 vector per steered layer (block `0` is never
  steered in llama.cpp's format) at fixed steering strength `1.0` (no
  `--scale` flag) and exports the raw trained vectors without unit-L2
  normalization. Residual-stream sensitivity varies widely across model
  families: Gemma 4 12B and Qwen3.5 models can drift quickly above `1e-5`
  to `1e-4`, while smaller Qwen3 models learn slowly at `1e-5`. Start
  from a short run and check drift with `gmlx kld --control-vector`.
  Lower `--learning-rate` if KLD climbs or replies degrade, and raise it
  (for example `1e-4` on Qwen3.5 or `1e-3` to `3e-3` on Qwen3-0.6B) when
  loss or reward barely moves. Pass `--cvec-layers` (for example `10-24`)
  to focus updates on middle and late blocks, and load the result with
  `gmlx run --control-vector PATH[:STRENGTH]` or `gmlx serve`.

VeRA example:

```sh
gmlx rl Qwen3-0.6B-Q8_0.gguf --prompts prompts.jsonl \
    --reward verifier.py:exact_int --adapter-type vera \
    --max-completion-tokens 192 --thinking off --steps 20 \
    --adapter-out math-vera.gguf
```

TinyLoRA example:

```sh
gmlx rl Qwen3-0.6B-Q8_0.gguf --prompts prompts.jsonl \
    --reward verifier.py:exact_int --adapter-type tinylora \
    --max-completion-tokens 192 --thinking off --steps 20 \
    --adapter-out math-tinylora.gguf
```

By default `--tinylora-tie` is `1` (one vector per adapted module).
Setting `--tinylora-tie` to `N > 1` shares one vector per group of `N`
modules, and `--tinylora-tie 0` shares a single vector across the whole
model (for example, `--tinylora-u 13 --tinylora-tie 0` is an
experimental 13-parameter mode that may not learn your task).

Control-vector (`cvec`) example:

```sh
gmlx rl Qwen3-0.6B-Q8_0.gguf --prompts prompts.jsonl \
    --reward verifier.py:exact_int --adapter-type cvec \
    --cvec-layers 10-27 --learning-rate 3e-3 \
    --max-completion-tokens 192 --thinking off \
    --steps 20 --adapter-out math-cvec.gguf

gmlx run Qwen3-0.6B-Q8_0.gguf --control-vector math-cvec.gguf:1.0 \
    --thinking off --prompt "..."
```

The command above raises `--learning-rate` to `3e-3` because Qwen3-0.6B
has low residual sensitivity. On larger or more sensitive models such as
Gemma 4 or Qwen3.5, start at the `1e-5` default and verify drift with
`gmlx kld --control-vector` before raising it. Long runs on Gemma 4 12B
may need a lower rate than `1e-5`.

See [Control vectors](capture.md#control-vectors) for building contrast
vectors with `gmlx cvec make`, inspecting files with `gmlx cvec inspect`,
and serving per-request strengths.

## Memory preflight and tuning knobs

Before training starts, `gmlx rl` estimates peak whole-machine memory
across resident base weights, trainable adapter or control-vector and
optimizer state, any cached output head copy, rollout KV cache (zero in
offline `--dpo-data` mode), training activations, and MLX's buffer cache
(capped by `--cache-limit-gb`).

If preflight refuses to start, try these knobs in order:

1. On rollout runs (RLVR and online DPO/SimPO), lower
   `--rollout-batch-size` or pass `--kv-bits 8`. Offline `--dpo-data` has
   no rollout KV cache and disallows `--kv-bits`.
2. On rollout runs, lower `--max-completion-tokens` (and add
   `--thinking off` if appropriate).
3. Keep `--micro-batch 1` and `--grad-checkpoint` enabled. In `dpo` and
   `simpo`, each pair packs two rows (`2 x --micro-batch`).
4. Lower `--chunk` to reduce temporary output-head logit memory.
5. Lower `--num-layers`, narrow `--keys`, or narrow `--cvec-layers`.
6. Set a tighter `--cache-limit-gb`.
7. Use a smaller model or lower quant when base weights dominate.
8. Pass `--force` only if you understand the risk. Exceeding whole-machine
   working memory can stall or crash macOS.

## Checkpoints, resume and Ctrl-C

The CLI writes atomic checkpoints to `<ckpt-dir>/last` (`./rl-ckpt` by
default, disabled by `--no-ckpt`) every `--save-every` steps, at
completion, on graceful stops, and on mid-run reward errors. If a reward
error happens at step 0, no checkpoint is written so you can fix the
verifier and rerun without `--resume`.

A fresh run refuses a checkpoint directory that already contains
checkpoint files (`last`, `last.old`, `last.tmp`, or `state.json`). Pass
`--resume` to continue after verifying the run fingerprint (model,
`--init-adapter`, `--stack-init-adapter`, `--adapter-type`,
`--vera-d-init`, `--tinylora-u`, `--tinylora-tie`, `--cvec-layers`,
`--expert-lora`, `--expert-rank`, training prompts or pairs,
`--reward-cmd`, `--steps`,
`--temperature`, `--dpo-beta`, `--simpo-gamma`, `--hf-source`, and core
training and optimizer settings). A finished run cannot be extended by
raising `--steps` on `--resume` (for `--adapter-type lora`, start a new
run with `--init-adapter` pointing at the exported adapter. `vera`,
`tinylora`, and `cvec` do not support `--init-adapter`). Eval files, `--reward`, `--eval-every`,
`--save-every`, `--grad-checkpoint`, `--chunk`, `--cache-limit-gb`,
`--force`, `--strict-gap-guard`, `--reward-timeout`, `--adapter-out`, and
`--export-delta-only` are not fingerprinted.

`--adapter-out` is refused if it matches `--init-adapter` or any base
model shard (including case-insensitive aliases and symlinks). Pressing
Ctrl-C once finishes the current step, saves a checkpoint if enabled and
at least one step finished, exports the adapter, and exits with code
`130`. If Ctrl-C arrives before step 0 starts (during model load, startup
checks, or step-0 eval), no checkpoint and no adapter are written.
Pressing Ctrl-C a second time aborts the run. When no `--reward-cmd`
worker is running, the default signal handler takes over on the first
press so the second Ctrl-C stops right away. With a worker running, the
second press waits for the current GPU call to return, kills the worker
process group, and exits.

## Python API

```python
import re

from gmlx.tune.rl import RLConfig, RolloutTrajectory, train_rl

def score(meta: dict, traj: RolloutTrajectory) -> float:
    m = re.search(r"ANSWER:\s*(-?\d+)", traj.answer_text)
    if not m:
        return 0.0
    return 1.0 if m.group(1) == str(meta["answer"]) else 0.25

out_path, n_modules = train_rl(
    "model.gguf",
    prompts=[
        {
            "prompt": "Compute 347 * 29. Show brief steps and end with 'ANSWER: <int>'.",
            "meta": {"answer": "10063"},
        }
    ],
    reward_fn=score,
    out_path="math-rl.gguf",
    config=RLConfig(
        algo="dr_grpo",
        steps=4,
        prompts_per_step=1,
        group_size=4,
        max_completion_tokens=192,
        thinking="off",
        rank=8,
    ),
    log_fn=print,
)
```

In the Python API, `RLConfig.ckpt_dir` defaults to `None` (no checkpoints
unless set), `RLConfig.steps` defaults to `None` (`100` for rollouts, `1`
epoch offline), `RLConfig.rank` defaults to `None` (`8` for `lora` or stacked
`init_adapter`, `64` for `vera`, `2` for `tinylora`, must stay `None` for
`cvec`, or inherited from in-place `init_adapter`), `RLConfig.dpo_beta`
defaults to `None` (`0.1` for `dpo`, `2.0` for `simpo`), and
`RLConfig.learning_rate` defaults to `None` (`3e-5` for `lora` RLVR,
`1e-5` for `lora` `dpo`/`simpo`, `1e-2` for `vera` RLVR, `1e-3` for
`vera` `dpo`/`simpo`, `3e-3` for `tinylora`, and `1e-5` for `cvec`).
`RLConfig.cvec_layers` takes the same string spec as `--cvec-layers`
(such as `"10-27"`). `RLConfig` fields that differ from CLI flags are
`overlong_handling` (`--overlong`), `apply_chat_template=False`
(`--no-chat-template`), `tis_cap=None` (`--tis-cap 0`), and
`eval_dpo_pairs` (`--eval-dpo-data`). All prompt and pair arguments
(`prompts`, `dpo_pairs`, `RLConfig.eval_prompts`, and
`RLConfig.eval_dpo_pairs`) take sequences of row dicts rather than JSONL
file paths.

`train_rl()` requires `out_path` and accepts `prompts`, `dpo_pairs`,
`reward_fn`, `config`, `should_stop`, and `log_fn` as keyword arguments,
returning `(out_path, n_modules)` (for `adapter_type="cvec"`, `n_modules`
is the number of exported steered layers). Pass `log_fn=print` to stream step
logs (the default is silent). Use `train_rl_model(model, tokenizer,
model_config, ...)` when you already hold a loaded model from
`load_model()`. Note that `load_model()` returns
`(model, config, tokenizer)`, while `train_rl_model()` takes `tokenizer`
second and `model_config` third, and returns a summary `dict`.

## Limitations

- Base weights must stay resident in memory (no over-RAM expert
  streaming).
- Single-turn text-only prompts only (no VLM `--mmproj` image or audio
  inputs, and no multi-turn environment loops).
- Rollouts sample from the full vocabulary at `--temperature` only (no
  `--top-p`, `--top-k`, `--min-p`, or `--thinking-budget`).
- Group rollouts do not share prompt KV prefixes. Each completion prefills
  its prompt separately.
- Routed MoE expert-stack LoRA (`--expert-lora`) adapts gated-MLP MoE
  expert down-projections (`ffn_down_exps`) only. Expert gate/up
  projections, dense models, NemoChonk, and Nemotron-H expert blocks are
  not supported.
- Output head weights (`lm_head`, `output.weight`) and tied output
  embeddings cannot be adapted.
- `--init-adapter` refuses output head LoRA pairs. `token_embd` LoRA
  pairs require untied embeddings with `--stack-init-adapter
  --export-delta-only`.
- `--adapter-type vera` and `--adapter-type tinylora` do not support
  `--init-adapter`, `--expert-lora`, `--lora-alpha`, `--rslora`, or
  `--lora-plus-ratio`.
- `--adapter-type cvec` trains only verified text architectures on the
  control-vector RL allowlist (all
  [inference control-vector families](capture.md#limitations) except Kimi
  K3) and refuses LoRA-only flags (`--init-adapter`,
  `--stack-init-adapter`, `--export-delta-only`, `--rescale-init-scale`,
  `--expert-lora`, `--expert-rank`, `--rank`, `--lora-alpha`, `--scale`,
  `--rslora`, `--lora-plus-ratio`, `--num-layers`, `--keys`,
  `--vera-d-init`, `--tinylora-u`, and `--tinylora-tie`). Block `0`
  cannot be steered in llama.cpp's format.
- Kimi K3, DeepSeek-V4.1, Inkling 2, Hy4, Hy4-flash, and NemoChonk are
  refused, even with `--no-grad-checkpoint`.
- LoRA dropout must stay `0.0`.
- `--kv-bits` uses affine uniform quantization only (`2`, `3`, `4`, `6`,
  or `8` bits, group size 64, head dimension divisible by 64). Invalid
  bit widths and head dimensions not divisible by 64 are refused.
  Attention stacks that do not support uniform KV quantization (such as
  MLA, pooled caches, or rotating caches with kept sink tokens) warn and
  fall back to fp16.
