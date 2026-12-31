# RL reference

Reference details for `gmlx rl`, verifier protocols, algorithms, memory
preflight, checkpoints, and the Python API. For guides and worked steps,
see [Reinforcement learning](rl.md) and
[Preference optimization and SFT continuation](rl-preference.md). For the
full CLI flag table, see [CLI reference](cli.md#gmlx-rl).

- [Prompt and pair schemas](#prompt-and-pair-schemas)
- [Verifier protocols](#verifier-protocols)
- [Multi-turn environments](#multi-turn-environments)
- [Algorithms and training settings](#algorithms-and-training-settings)
- [Prompt ordering, epochs and adapter exports](#prompt-ordering-epochs-and-adapter-exports)
- [Standalone evaluation and RFT collection](#standalone-evaluation-and-rft-collection)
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
  `"messages"`, `--system-prompt`, `--thinking`, and `--reasoning-effort`.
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

## Multi-turn environments

Use `--env` (in-process Python) or `--env-cmd` (persistent JSONL worker)
to train RLVR (`dr_grpo`, `grpo`, or `dapo`) or Evolution Strategies
(`es`) over multi-turn episodes such as tool use, interactive code
testing, or multi-step reasoning with feedback. Environment flags are
mutually exclusive with `--reward` and `--reward-cmd`, and are refused
on `dpo` and `simpo`.

Each episode alternates assistant turns (`loss_mask = 1`, including turn
stop tokens) and appended environment observations (`loss_mask = 0`).
Observations enter causal context for later turns without contributing to
policy loss, KL, or entropy. Turn `0` uses the same per-row seed as
single-turn RLVR, while turns `1` and up derive distinct deterministic
per-turn seeds.

### Turn budgets and episode endings

- `--max-turns` defaults to `4` when `--env` or `--env-cmd` is set (must
  be at least `2` with an environment, and `1` without one).
- `--max-obs-tokens` (default `512`) caps each appended observation turn
  including its chat-template wrapper. Oversized observation text is
  shortened before encoding so the end-of-turn token and assistant header
  stay intact.
- `--max-episode-tokens` caps total tokens across the initial prompt, all
  assistant replies, and all appended observations (default: longest
  rendered prompt plus `max_turns * max_completion_tokens` plus
  `(max_turns - 1) * max_obs_tokens`).
- Reaching `done: true` ends the episode as `env_done` (kept in training).
- Reaching `--max-turns` without `done: true` ends the episode as
  `max_turns` without another environment call. `max_turns` is not
  treated as overlong and stays in training with its cumulative reward so
  the policy learns from running out of turns.
- Hitting `--max-completion-tokens` (or the remaining `--max-episode-tokens`
  budget) during an assistant turn still calls the environment for that
  turn with `finish_reason: "length"` so it can assign a terminal reward,
  then ignores `done` and `observation` and ends the episode as `length`
  (or `episode_length` if the episode cap was reached). If appending the
  formatted observation after a normal `"stop"` turn would reach
  `--max-episode-tokens`, the observation is skipped and the episode ends
  right away as `episode_length` without another environment call. Both
  `length` and `episode_length` follow `--overlong`. Under `--overlong
  soft_penalty`, the ramp uses the longest single assistant reply in the
  episode, and `length` or `episode_length` receives the full penalty.
- Before training starts, `gmlx rl` probes the model's chat template on a
  synthetic two-turn conversation for the default `"user"` role to verify
  append-only observation wrapping and that the empty wrapper fits
  `--max-obs-tokens`. Other roles returned via `role` or `roles` (such as
  `"tool"`) are probed lazily on first use with the same checks. If a
  model's template rejects a non-default role (for example `"tool"` on
  Gemma 4, Gemma 3n, or GPT-OSS), that item is treated as an environment
  error following `--on-env-error` (return `role: "user"` instead). If
  the template trims observation messages, observations are trimmed
  automatically. Templates that cannot be wrapped append-only are refused
  (pass `--no-chat-template` to format turns yourself, in which case no
  wrapper tokens are added and `role` is unused).
- Held-out eval (`"split": "eval"` or `--eval-prompts`) runs greedy
  multi-turn episodes (`group_size=1`) through the same `--env` or
  `--env-cmd`, logs `turns=...`, prefixes `episode_id` with `"eval:"`,
  and sends `close_episodes` after each eval batch.
- History mismatch on thinking models and dual stop markers: multi-turn
  training keeps earlier `<think>` blocks in context verbatim so token
  ids stay append-only, whereas chat templates typically strip earlier
  thinking blocks when serving multi-turn history. Models whose chat
  template uses a different end-of-turn marker in history than their stop
  token (such as GPT-OSS emitting `<|return|>` before `<|end|>`) keep
  both tokens across turns so sequences stay append-only.

### In-process Python (`--env`)

Pass `module:fn` or `path/to/file.py:fn`. Import the input and output
dataclasses from `gmlx.tune.rl_env` (`from gmlx.tune.rl_env import
EnvStepInput, EnvStepOutput`). The callable receives a batch sequence of
`EnvStepInput` items (`episode_id`, `prompt_id`, `prompt_idx`,
`sample_idx`, `turn`, `prompt_text`, `text`, `thinking_text`,
`answer_text`, `finish_reason`, `meta`) and returns a matching sequence
of `EnvStepOutput` objects (or dicts with `observation`, `done`,
`reward`, optional `role`, and optional `error`). NumPy scalar rewards
and `np.bool_` `done` values are accepted, and `observation` may be `""`
or `None` when `done` is `True`. Assistant `text`, `thinking_text`, and
`answer_text` exclude the turn stop token. Episode reward is the sum of
per-turn rewards.

```python
from gmlx.tune.rl_env import EnvStepInput, EnvStepOutput

def step_env(items: list[EnvStepInput]) -> list[EnvStepOutput]:
    outputs = []
    for item in items:
        target = str(item.meta["target"])
        if item.answer_text.strip() == target:
            outputs.append(EnvStepOutput(observation="", done=True, reward=1.0))
        else:
            outputs.append(
                EnvStepOutput(observation="Incorrect, try again.", done=False, reward=0.0)
            )
    return outputs
```

Returning a non-sequence or a sequence whose length does not match the
input batch always aborts regardless of `--on-env-error`. In-process
`--env` callables do not receive `close_episodes` notifications, and an
episode can also end without another call when the next observation does
not fit `--max-episode-tokens` or when an error occurs. Clean up
per-`episode_id` state on `done=True`, `finish_reason == "length"`, or
`turn == max_turns - 1`, and drop any leftover state from earlier steps
when a new step starts (based on the `step:` prefix of `episode_id`).

### Subprocess worker (`--env-cmd`)

The worker spawns once before model load with the same isolated process
group and stderr behavior as `--reward-cmd`. Each turn writes one JSON
line to stdin and waits up to `--env-timeout` seconds (default `60.0`)
for one JSON line on stdout. Wire items omit `prompt_text`, forward
`"meta"` on every turn, and fall back to `"<prompt_idx>:<sample_idx>"`
for `prompt_id` (0-based within the current step batch) when a prompt row
omits `"id"`:

```json
{"type": "step", "step": 0, "turn": 0, "items": [{"episode_id": "0:0:0", "prompt_id": "p1", "turn": 0, "text": "...", "answer_text": "...", "thinking_text": "...", "finish_reason": "stop", "meta": {"target": 42}}]}
```

Reply with a JSON object containing `observations` (strings, or `null`
when `dones[i]` is `true`), `dones` (JSON booleans), `rewards`
(finite numbers, not booleans), and optional `roles` (default `"user"`)
and `errors`, all matching the item count:

```json
{"observations": ["Try a larger number."], "dones": [false], "rewards": [0.0], "errors": [null]}
```

After each rollout step (and each held-out eval batch, which prefixes
`episode_id` with `"eval:"`), `gmlx rl` sends a no-response
`close_episodes` notification so stateful workers can clean up sandboxes
or shells. Do not write anything to stdout for `close_episodes`, or the
next turn's response will desynchronize:

```json
{"type": "close_episodes", "episode_ids": ["0:0:0", "0:0:1"]}
```

Minimal starting environment worker (`--env-cmd "python3 env_worker.py"`):

```python
import json
import sys

for line in sys.stdin:
    req = json.loads(line)
    if req.get("type") != "step":
        continue
    obs, dones, rewards, errors = [], [], [], []
    for item in req["items"]:
        target = str(item["meta"]["target"])
        if item["answer_text"].strip() == target:
            obs.append("")
            dones.append(True)
            rewards.append(1.0)
        else:
            obs.append("Incorrect, try again.")
            dones.append(False)
            rewards.append(0.0)
        errors.append(None)
    sys.stdout.write(
        json.dumps(
            {
                "observations": obs,
                "dones": dones,
                "rewards": rewards,
                "errors": errors,
            }
        )
        + "\n"
    )
    sys.stdout.flush()
```

Per-item errors follow `--on-env-error`: `abort` (default) stops the run
cleanly, `mask` immediately ends that episode and drops it from group
stats and loss, and `zero` ends that episode with `0.0` for the failed
turn while keeping earlier turns' cumulative reward in training. Worker
crashes, timeouts, and malformed responses always abort cleanly. To teach a
model a 4-turn binary-search game from interactive feedback using both `--env`
and `--env-cmd`, see
[`examples/rl/multiturn-env-rlvr.ipynb`](https://github.com/asher/gmlx/blob/main/examples/rl/multiturn-env-rlvr.ipynb).

## Algorithms and training settings

| Algo | Objective | Default `norm_adv` |
|---|---|---|
| `dr_grpo` (default) | Group-centered rewards normalized by kept count times `--max-completion-tokens` (multi-turn uses `max_turns * cap`, capped at `--max-episode-tokens`). | Off |
| `grpo` | Group advantages divided by reward std, averaged per completion. | On |
| `dapo` | Per-token average across all kept completions in the step batch. | On |
| `dpo` | Reference-anchored preference loss (`--dpo-beta`, default `0.1`). | Unused |
| `simpo` | Reference-free length-normalized preference loss (`--dpo-beta`, default `2.0`, `--simpo-gamma`, default `0.5`). | Unused |
| `es` | Forward-only opposite-sign (`+noise` and `-noise`) Evolution Strategies over `--es-pop / 2` paired perturbations (`--es-sigma`, default `1e-3`). | Unused |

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
  while logged `reward` stays raw on backprop RLVR and reflects
  overlong-adjusted valid pair means on `es`), or `keep`.
- `--kl-beta` (default `0.0`): Schulman k3 KL penalty (a non-negative,
  lower-variance KL divergence estimator) against the frozen reference
  model (`0.0` skips the reference pass, refused on `dpo` and `simpo`).
- `--mu-steps` (default `1`): optimizer updates per rollout batch. In
  RLVR, values above `1` apply ratio clipping via `--clip-low` (`0.2`) and
  `--clip-high` (`0.28`).
- `--tis-cap` (default `2.0`): caps truncated importance sampling weights
  (reweighting updates when rollout and training log-probabilities drift
  apart so outliers do not spike gradients, `0` disables).
- `--entropy-coef` (default `0.0`): entropy bonus weight (refused on
  `dpo` and `simpo`).
- `--temperature` (default `1.0`): rollout sampling and RLVR policy
  log-probability temperature (must be positive and finite with finite
  reciprocal). DPO and SimPO score at `1.0`, and offline `--dpo-data`
  requires `1.0`.
- `--keys` (default: `self_attn.q_proj`, `self_attn.k_proj`,
  `self_attn.v_proj`, `self_attn.o_proj`, `mlp.gate_proj`, `mlp.up_proj`,
  `mlp.down_proj`): layer-relative Python module paths to adapt, or `all`
  to auto-discover every adaptable dense linear projection in the target
  layers in canonical order. Discovery includes extra dense projections
  such as `self_attn.gate_proj` on Muse Glimmer or `linear_attn.*` and
  shared experts on hybrid GDN models. It excludes `lm_head`, norms,
  embeddings, routed switch stacks, sparse-attention `indexer` modules,
  MTP layers, and loader-fused projections that cannot map to a single
  base GGUF tensor. Target layers containing Planar INT8
  (`KQuantInt8Linear`) projections are refused with `--keys all` (pass
  explicit float module paths with `--keys` instead). Mixing `all` with
  other keys, output head keys, and `--adapter-type cvec` are refused.
  The resolved key list is logged once at startup and recorded in the
  checkpoint fingerprint.
- `--num-layers` (default: all layers): adapt only the top N decoder
  layers.
- `--rslora` and `--lora-plus-ratio`: see
  [Adapter and LoRA](glossary.md#adapter-and-lora) for `rank`, `alpha`,
  `lora_a`, and `lora_b`. Enable `--rslora` (`alpha / sqrt(rank)`) when
  experimenting with higher ranks (`32` and above) so update scale stays
  steady, and raise `--lora-plus-ratio` (for example `4.0` to `8.0`) to
  give `lora_b` a faster learning rate than `lora_a`.
- `--init-adapter`: external GGUF adapters from llama.cpp with merged
  shared-input pairs (such as `ssm_beta_alpha` and `attn_qkv_gate`) and
  3D `ffn_down_exps` expert pairs are unpacked automatically. Pass
  `--stack-init-adapter` to keep the starting adapter frozen beside a
  fresh trainable RL adapter at an independent rank and scale, and
  `--export-delta-only` to write only the RL delta. See
  [Preference optimization and SFT continuation](rl-preference.md#stacking-instead-of-editing)
  and [CLI reference](cli.md#gmlx-rl) for all rank, scale, learning rate,
  and schedule defaults.

### Evolution Strategies (`es`)

`--algo es` runs forward-only (zeroth-order) antithetic Randomized
Gradient Estimation (RGE, estimating the update direction from matched
`+noise` and `-noise` weight perturbations) without any backward pass or
optimizer state. It holds an exact float32 master copy of all trainable
parameters, respects TinyLoRA tie groups (`--tinylora-tie`) so tied
modules always receive identical perturbations and updates, and clears
cached LoRA lookup tables and recorded decode graphs on every parameter
write.

Each step evaluates `K = es_pop / 2` antithetic pairs (`--es-pop` must
be an even integer of at least `2`, default `8`):

1. For pair `k`, derive a deterministic perturbation seed `seed_k` and a
   common random number (CRN) rollout seed shared by both arms of the
   pair (so both arms draw identical sampling randomness, canceling
   sampling noise).
2. Sample standard-normal (`N(0, 1)`) float32 noise `eps(seed_k)`,
   perturb live weights to `theta_f32 + es_sigma * eps(seed_k)`, run
   single-turn or multi-turn rollouts on the step's `--prompts-per-step`
   prompts, and score the batch.
3. Perturb live weights to `theta_f32 - es_sigma * eps(seed_k)` and
   score the same prompts with the same rollout seed.
4. Apply symmetric masking across both arms of pair `k`: under
   `--on-reward-error mask`, `--on-env-error mask`, or `--overlong mask`,
   any prompt item masked in either `+eps` or `-eps` is dropped from both
   arms of pair `k`. If no items remain valid in both arms, pair `k` is
   skipped.
5. Restore `theta_f32` in a `finally` block so reward errors,
   environment errors, or Ctrl-C between arms can never leave perturbed
   weights on the model or in an emergency checkpoint. `should_stop` is
   checked between arms as well as between steps.
6. Compute population standard deviation `std` across all valid pair arm
   means `[r_pos_k, r_neg_k, ...]`. If `std == 0`, skip the update.
   Otherwise set `A_k = (r_pos_k - r_neg_k) / (2 * std)`, replay each
   `seed_k` once in float32, and update
   `theta_f32 += lr_step * mean_k(A_k * eps(seed_k))` with no extra
   `1 / es_sigma` factor (because rewards are already standardized by
   `std`, `--learning-rate` directly sets the update step size under the
   warmup and cosine schedule).

Defaults resolved automatically when `--algo es` is selected:

- `--adapter-type` defaults to `tinylora` (otherwise `lora`).
- `--group-size` defaults to `1` (otherwise `8`).
- `--learning-rate` defaults to `1e-2` for `tinylora` and `vera`, `5e-3`
  for `cvec`, and `1e-3` for `lora`.
- `--stream-experts` is accepted on MoE models (refused on backprop
  algorithms, dense models with zero routed expert stacks, and when
  combined with `--expert-lora`).

Backprop-only options are refused before model load when `--algo es` is
set: `--kl-beta > 0`, `--mu-steps > 1`, `--micro-batch > 1`,
`--norm-adv`, `--no-norm-adv`, non-default `--tis-cap`, non-default
`--clip-low` or `--clip-high`, `--entropy-coef > 0`, explicit
`--grad-clip`, `--lora-plus-ratio != 1.0`, `--weight-decay > 0`,
`--dpo-data`, and `--no-grad-checkpoint`. Because ES runs forward passes
only, it unlocks architectures whose blocks refuse activation
checkpointing (such as `hy_v4_flash`, `deepseek41`, `inkling2`,
`nemochonk`, and `kimi-k3`, including `--adapter-type cvec` on
`kimi-k3`).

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

| Type | Default `--rank` | Default `--learning-rate` (RLVR / DPO and SimPO / ES) | Best for |
|---|---|---|---|
| `lora` (default for backprop) | `8` | `3e-5` / `1e-5` / `1e-3` | General use. Required for `--init-adapter`, `--expert-lora`, `--rslora`, and `--lora-plus-ratio`. |
| `vera` | `64` | `1e-2` / `1e-3` / `1e-2` | Lower optimizer state at high rank over shared frozen bases (`--vera-d-init`, default `0.1`). |
| `tinylora` (default for `es`) | `2` | `3e-3` / `3e-3` / `1e-2` | Ultra-few trainable parameters over frozen top-r SVD (`--tinylora-u`, default `1`), small rank-2 export, best default for `--algo es`. |
| `cvec` | Refused | `1e-5` / `1e-5` / `5e-3` | Residual steering vectors (`--cvec-layers`, default `1..n_layer-1`), exported as a tiny control-vector GGUF. |

Three practical notes when picking `vera`, `tinylora`, or `cvec`:

- `vera` trains only two diagonal vectors per layer, which cuts optimizer
  memory during training, but the exported GGUF expands to a standard
  rank-64 LoRA file (roughly 8x larger on disk than rank-8 LoRA unless
  you pass a smaller `--rank`).
- `tinylora` perturbs the frozen top-r SVD directions (the top `r`
  singular vectors of each weight matrix, computed via singular value
  decomposition), so check drift with `gmlx kld` and lower
  `--learning-rate` if KLD climbs.
- `cvec` trains one float32 vector per steered layer (block `0` is never
  steered in llama.cpp's format) at fixed steering strength `1.0` (no
  `--scale` flag) and exports the raw trained vectors without scaling
  each vector to length 1 (unit-L2 normalization). Residual-stream sensitivity varies widely across model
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
and serving per-request strengths. For runnable walkthroughs, see
[`examples/rl/adapter-types-and-cvec-rl.ipynb`](https://github.com/asher/gmlx/blob/main/examples/rl/adapter-types-and-cvec-rl.ipynb)
(compare disk size, drift, and runtime steering across `lora`, `vera`,
`tinylora`, and `cvec`) and
[`examples/capture/control-vectors.ipynb`](https://github.com/asher/gmlx/blob/main/examples/capture/control-vectors.ipynb)
(steer tone and brevity without training weights via contrastive capture,
`pca`, merging, and live strength changes).

## Prompt ordering, epochs and adapter exports

Training batch order over `--prompts` (RLVR, ES, and online DPO/SimPO)
and `--dpo-data` (offline DPO/SimPO) is controlled by `--prompt-order`:

- `sequential` (default): cycles through rows in file order.
- `shuffle`: deterministically permutes each epoch using an isolated PRNG
  keyed by `(seed, epoch)` so global RNG state is untouched and `--resume`
  replays the exact same sequence.
- `stratified`: groups rows by the dotted path named in `--stratify-key`
  (such as `meta.family` or `category`), sorts groups by `(-count, key)`,
  and places item `i` of a stratum of size `n` at `(i + 0.5) / n` so each
  batch mirrors the dataset's group proportions. Epochs 1 and up
  deterministically permute items inside each stratum per `(seed, epoch)`
  while keeping the same proportional spacing. Every training row is
  validated before model load to hold a non-empty scalar at
  `--stratify-key`.

Pass `--epochs F` (positive finite float, mutually exclusive with
`--steps`) to set training length in epochs over the training rows of
`--prompts` or `--dpo-data` (counted after separating any `"split":
"eval"` rows). Step count resolves to
`max(1, ceil(epochs * n_train / prompts_per_step))`.

Additional export and metric outputs during training:

- `--best-adapter-out PATH`: requires held-out eval data
  (`--eval-prompts`, `--eval-dpo-data`, or `"split": "eval"` rows). It
  seeds from the step-0 baseline eval and atomically exports the current
  adapter whenever a later eval strictly improves on the best score seen
  so far (higher `eval_reward_mean` online, higher
  `(eval_pref_acc, -eval_loss)` offline), using the same stacked merge or
  `--export-delta-only` rules as `--adapter-out`. `best_eval_score` and
  `best_eval_step` persist in checkpoint `state.json` so `--resume` keeps
  the high-water mark and never overwrites a stronger pre-resume export.
  If you add `--best-adapter-out` on `--resume` and that file does not
  exist yet, `gmlx rl` warns that the file will only be written if a
  post-resume eval beats the saved score.
- `--save-adapter-every N`: atomically writes periodic GGUF snapshots
  named `<stem>.step<step:04d>.gguf` (where `<step:04d>` is the 1-based
  count of completed steps) beside `--adapter-out` every `N` steps
  strictly before the final step (never duplicating the final export).
- `--metrics-out PATH`: streams one flushed JSONL line per step and per
  eval. Step records carry `event: "step"` plus the step metric fields.
  For RLVR (`dr_grpo`, `grpo`, `dapo`), step fields are `step`,
  `reward_mean`, `reward_std`, `mean_completion_len`, `truncated_frac`,
  `zero_var_group_frac`, `reward_error_frac`, `n_kept`,
  `all_truncated_step`, `mean_turns` (for multi-turn), `prefill_s`,
  `decode_s`, `verify_s`, `ref_s`, `train_s`, `pg_loss`, `kl`, `entropy`,
  `clip_frac`, `tis_clip_frac`, `grad_norm`, `rollout_learner_gap`, and
  `eta_s`. For `dpo` and `simpo`, step fields include `step`, `pg_loss`,
  `pref_acc`, `pref_margin`, `grad_norm`, `ref_s`, `train_s`, `eta_s`,
  and `n_pairs` (plus rollout fields for online preference). For `es`,
  step fields include `step`, `reward_mean`, `reward_std`, `valid_pairs`,
  `total_pairs`, `skipped_pairs`, `updated`, `update_norm`, `lr`,
  `mean_completion_len`, `truncated_frac`, `reward_error_frac`,
  `completion_tokens`, `mean_turns` (for multi-turn), and `eta_s`. Eval
  records carry `event: "eval"` plus `step`, `eval_reward_mean`,
  `eval_mean_len`, `eval_truncated_frac`, `eval_error_frac`, `eval_s`,
  and `eval_mean_turns` (for multi-turn), or `eval_loss`,
  `eval_pref_acc`, and `eval_margin_mean` (for offline preference runs).
  Fresh runs truncate `PATH`. On `--resume`, `gmlx rl` atomically prunes
  any uncheckpointed crash tail or truncated trailing line and appends.

## Standalone evaluation and RFT collection

Pass `--eval-only` to score `--prompts` with a verifier or multi-turn
environment without modifying weights or writing a training adapter.
`--adapter-out` is omitted (and refused if passed), no checkpoints are
written, `--group-size` defaults to `1`, `--init-adapter` loads
read-only onto the base model (including adapters with `lm_head` pairs,
and omitted for bare base-model evaluation), `--temperature 0` runs
greedy decoding, `--top-p` accepts nucleus sampling values in `(0, 1]`,
and `--stream-experts` is supported for over-RAM MoE models. RL training
continues to refuse `--top-p != 1.0` (policy-gradient updates need exact
full-vocabulary rollout log-probabilities) and `--temperature <= 0`. All
rows in `--prompts` are evaluated regardless of `"split"`.

`--eval-only` refuses training and adapter-shaping flags upfront:
`--adapter-out`, `--dpo-data`, `--eval-prompts`, `--eval-dpo-data`,
`--ckpt-dir`, `--no-ckpt`, `--resume`, `--eval-every`, `--save-every`,
`--best-adapter-out`, `--save-adapter-every`,
`--stack-init-adapter`, `--export-delta-only`, `--rescale-init-scale`,
`--steps`, `--epochs`, `--prompt-order`, `--stratify-key`,
`--expert-lora`, `--expert-rank`, `--cvec-layers`, `--algo dpo` and
`simpo`, `--adapter-type` other than `lora`, `--rank`, `--lora-alpha`,
`--scale`, `--rslora`, `--num-layers`, `--keys`, `--learning-rate`,
`--warmup`, `--grad-clip`, `--no-grad-checkpoint`, `--strict-gap-guard`,
`--kl-beta`, `--entropy-coef`, `--mu-steps`,
`--micro-batch`, `--prompts-per-step`, `--norm-adv`, `--lora-plus-ratio`,
`--weight-decay`, `--overlong` / `--overlong-buffer` /
`--overlong-max-penalty`, `--dpo-beta`, `--simpo-gamma`, `--tis-cap`,
`--clip-low`, `--clip-high`, `--vera-d-init`, `--tinylora-u`,
`--tinylora-tie`, `--es-sigma`, and `--es-pop`. Pressing Ctrl-C during
`--eval-only` exits with code `130` without writing `--rollouts-out`,
`--rft-out`, or `--metrics-out`.

```sh
gmlx rl Qwen3-0.6B-Q8_0.gguf --eval-only --prompts eval.jsonl \
    --reward verifier.py:exact_int --init-adapter math-rl.gguf \
    --temperature 0 --rollouts-out rollouts.jsonl \
    --rft-out rft-data/train.jsonl --rft-min-reward 1.0 \
    --metrics-out eval-metrics.jsonl
```

- `--rollouts-out PATH`: writes one JSONL row per evaluated trajectory
  with 14 top-level keys: `prompt_id`, `sample_idx`, `prompt`,
  `completion`, `answer_text`, `thinking_text`, `finish_reason`,
  `turns`, `reward`, `valid`, `truncated`, `num_turns`,
  `completion_tokens`, and `meta`. Each element of `turns` holds 10
  keys: `turn`, `text`, `thinking_text`, `answer_text`, `finish_reason`,
  `completion_tokens`, `reward`, `done`, `observation`, and
  `observation_role`.
- `--rft-out PATH`: writes complete, valid trajectories with
  `reward >= --rft-min-reward` (default `1.0`) as `{"messages": [...]}`
  JSONL rows (prepending `--system-prompt` when set) ready for
  `gmlx train --data ./rft-data --mask-prompt` (write to `<dir>/train.jsonl`
  because `gmlx train --data` expects a dataset folder). Refused with
  `--no-chat-template`. Trajectories that stopped on `length`, `episode_length`, `env_error`, or `max_turns`,
  multi-turn episodes whose last turn has `done=False`, empty replies,
  and replies cut off inside thinking are excluded. Assistant messages
  adapt to the model's chat template: templates reading
  `message.thinking` without `reasoning_content` (such as GPT-OSS)
  receive `"thinking"`, templates requiring a thinking field on every
  assistant turn (such as K2 Horizon) always emit `"reasoning_content"`
  (including `""`), and other templates emit `"reasoning_content"` when
  non-empty. Multi-turn observations with role `"tool"` are written as
  `"user"` because assistant turns carry no structured `tool_calls`.
- `--metrics-out PATH`: in `--eval-only`, writes one flushed JSONL line
  with `event: "eval"`, `eval_only: true`, `n_prompts`, `group_size`,
  `n_trajectories`, `n_valid`, `eval_reward_mean`, `eval_reward_std`,
  `eval_mean_len`, `eval_truncated_frac`, `eval_error_frac`, `eval_s`,
  `prefill_s`, `decode_s`, `prompt_tokens`, `completion_tokens`,
  `n_rft_written`, and `eval_mean_turns` (for multi-turn).
- Python API: call `eval_rl(model_path, prompts=..., reward_fn=..., config=RLConfig(eval_only=True, ...))`
  or `eval_rl_model(model, tokenizer, model_config, ...)`. When
  `eval_rl_model` attaches `init_adapter` on a caller-supplied `model`,
  it installs into a fresh LoRA slot and detaches that slot in a
  `finally` block before returning so the caller's model and any
  pre-installed adapters are left unchanged.

## Memory preflight and tuning knobs

Before training starts, `gmlx rl` estimates peak whole-machine memory
across resident base weights, trainable adapter or control-vector and
optimizer state, any cached output head copy, rollout KV cache (zero in
offline `--dpo-data` mode), training activations, and MLX's buffer cache
(capped by `--cache-limit-gb`). Under `--algo es` and `--eval-only`
(forward-only), the bf16 head cache and training activation peak are `0`,
parameter state is priced at `4` bytes per trainable parameter for the
float32 master copy in `es` (plus any frozen VeRA or TinyLoRA auxiliary
bases, or `0` in `--eval-only`), and when `--stream-experts` is set, base
weights are priced at the streamed every-token plus decode arena
footprint rather than the full on-disk file size.

When known weights (base model plus trainable adapter state and, for
backprop, AdamW optimizer state) exceed the working budget, preflight
refuses to start unless `GMLX_OVERCOMMIT=1` or `--force` is set. When
known weights fit and only estimated rollout KV or training activations
exceed the budget, preflight logs a warning and proceeds with runtime
cache reclaim before each stage.

If preflight warns or refuses to start, try these knobs in order:

1. On rollout runs (RLVR and online DPO/SimPO), lower
   `--rollout-batch-size` or pass `--kv-bits 8`. Offline `--dpo-data` has
   no rollout KV cache and disallows `--kv-bits`.
2. On rollout runs, lower `--max-completion-tokens` (and add
   `--thinking off` or a lower `--reasoning-effort` if appropriate). On
   multi-turn runs, also set a
   tighter `--max-episode-tokens`, `--max-turns`, or `--max-obs-tokens`,
   since default preflight sizes for `max_turns * max_completion_tokens`
   plus `(max_turns - 1) * max_obs_tokens`.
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
completion, on graceful stops, and on mid-run reward or environment
errors. If a reward or environment error happens at step 0, no checkpoint
is written so you can fix the verifier or environment and rerun without
`--resume`.

A fresh run refuses a checkpoint directory that already contains
checkpoint files (`last`, `last.old`, `last.tmp`, or `state.json`). Pass
`--resume` to continue after verifying the run fingerprint (model,
`--init-adapter`, `--stack-init-adapter`, `--adapter-type`,
`--vera-d-init`, `--tinylora-u`, `--tinylora-tie`, `--cvec-layers`,
`--expert-lora`, `--expert-rank`, training prompts or pairs,
`--reward-cmd`, `--on-reward-error`, `--env-cmd`, `--on-env-error`,
`--max-turns`, `--max-obs-tokens`, `--max-episode-tokens`, `--steps`,
`--epochs` (via resolved `steps`), `--prompt-order`, `--stratify-key`,
`--keys` (resolved keys when `--keys all` is used), `--temperature`,
`--dpo-beta`, `--simpo-gamma`, `--es-sigma`, `--es-pop`,
`--reasoning-effort`, `--hf-source`, and core training and optimizer
settings).
Under `--algo es`, checkpoints persist exact float32 master weights in
`trainable.safetensors`, step metrics, and deterministic RNG metadata in
`state.json`, and skip `optimizer.safetensors`. `--stream-experts` is
excluded from the fingerprint so an ES checkpoint can resume resident or
streamed interchangeably. A finished run cannot be extended by raising
`--steps` on `--resume` (for `--adapter-type lora`, start a new run with
`--init-adapter` pointing at the exported adapter. `vera`, `tinylora`,
and `cvec` do not support `--init-adapter`). Eval files, `--reward`,
`--env`, `--eval-every`, `--save-every`, `--grad-checkpoint`,
`--stream-experts`, `--chunk`, `--cache-limit-gb`, `--force`,
`--strict-gap-guard`, `--reward-timeout`, `--env-timeout`,
`--adapter-out`, `--best-adapter-out`, `--save-adapter-every`,
`--metrics-out`, and `--export-delta-only` are not fingerprinted.

All output paths (`--adapter-out`, `--best-adapter-out`, `--metrics-out`,
`--rollouts-out`, `--rft-out`, and planned `--save-adapter-every`
snapshot paths) are checked before startup and refused if any two collide
with each other, with `--init-adapter`, or with any base model shard
(including symlinks and case-insensitive APFS aliases). On backprop
algorithms, pressing Ctrl-C once finishes the current step, saves a
checkpoint if enabled and at least one step finished, exports the
adapter, and exits with code `130`. On `--algo es`, Ctrl-C stops
between arms rather than finishing the full population step, restores
the last completed step's unperturbed float32 master weights, writes the
checkpoint and adapter if at least one step finished, and exits with
code `130`. If Ctrl-C arrives before step 0 starts (during model load,
startup checks, or step-0 eval), no checkpoint, no `--best-adapter-out`,
and no final adapter are written.
Pressing Ctrl-C a second time aborts the run. When no `--reward-cmd` or
`--env-cmd` worker is running, the default signal handler takes over on
the first press so the second Ctrl-C stops right away. With a worker
running, the second press waits for the current GPU call to return, kills
the worker process group, and exits.

## Python API

`RLConfig`, `train_rl`, and `eval_rl_model` are exported directly from the
top-level `gmlx` package (and `gmlx.tune.rl` also exposes `RolloutTrajectory`,
`train_rl_model`, and `eval_rl`). `train_rl` and `eval_rl` accept path-like
arguments and free their loaded model and MLX cache before returning.

```python
import re

from gmlx import RLConfig, train_rl
from gmlx.tune.rl import RolloutTrajectory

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

In the Python API, these `RLConfig` fields default to `None` and resolve
automatically:

- `adapter_type`: `"tinylora"` for `es` training, `"lora"` otherwise
  (including `eval_only=True`).
- `group_size`: `1` for `es` and `eval_only=True`, `8` otherwise.
- `grad_clip`: `1.0` for backprop (`None` for `es` and `eval_only=True`,
  refused if explicitly passed with `algo="es"` or `eval_only=True`).
- `ckpt_dir`: `None` (no checkpoints unless set).
- `steps`: `100` for rollouts, `1` epoch offline (mutually exclusive
  with `epochs`).
- `rank`: `8` for `lora` or stacked `init_adapter`, `64` for `vera`, `2`
  for `tinylora`, `None` for `cvec` (refused if set), or inherited from
  in-place `init_adapter`.
- `dpo_beta`: `0.1` for `dpo`, `2.0` for `simpo`.
- `learning_rate`: for backprop, `3e-5` for `lora` RLVR, `1e-5` for
  `lora` `dpo`/`simpo`, `1e-2` for `vera` RLVR, `1e-3` for `vera`
  `dpo`/`simpo`, `3e-3` for `tinylora`, and `1e-5` for `cvec`. For `es`,
  `1e-2` for `tinylora` and `vera`, `5e-3` for `cvec`, and `1e-3` for
  `lora`.
- `max_turns`: `4` with `env_step_fn` or `env_cmd`, `1` without.
- `max_episode_tokens`: derived from the longest rendered prompt plus
  turn and observation caps.

Additional `RLConfig` fields mirror the CLI ergonomics flags directly:
`epochs`, `prompt_order` (default `"sequential"`), `stratify_key`,
`best_adapter_out`, `save_adapter_every`, `eval_only` (default `False`),
`top_p` (default `1.0`), `rollouts_out`, `rft_out`, `rft_min_reward`
(default `1.0`), and `metrics_out`. `RLConfig.cvec_layers` takes the
same string spec as `--cvec-layers` (such as `"10-27"`), and
`RLConfig.keys=("all",)` enables architecture-aware dense key discovery.
`RLConfig` fields whose names differ from CLI flags are
`overlong_handling` (`--overlong`), `apply_chat_template=False`
(`--no-chat-template`), `tis_cap=None` (`--tis-cap 0`), and
`eval_dpo_pairs` (`--eval-dpo-data`). All prompt and pair arguments
(`prompts`, `dpo_pairs`, `RLConfig.eval_prompts`, and
`RLConfig.eval_dpo_pairs`) take sequences of row dicts rather than JSONL
file paths.

`train_rl()` requires `out_path` and accepts `prompts`, `dpo_pairs`,
`reward_fn`, `env_step_fn` (using `EnvStepInput` and `EnvStepOutput`
from `gmlx.tune.rl_env`), `config`, `should_stop`, and `log_fn` as
keyword arguments, returning `(out_path, n_modules)` (for
`adapter_type="cvec"`, `n_modules` is the number of exported steered
layers). Pass `log_fn=print` to stream step logs (the default is silent).
Use `train_rl_model(model, tokenizer, model_config, ...)` when you
already hold a loaded model from `load_model()`. `load_model()` returns
`(model, config, tokenizer)`, while `train_rl_model()` takes `tokenizer`
second and `model_config` third, requires `base_arch` whenever
`out_path`, `best_adapter_out`, or `save_adapter_every` is set, and
returns a summary `dict` including `out_path`, `n_modules`, `metrics`,
`eval_metrics`, `best_eval_score`, `best_eval_step`, `resolved_keys`,
`memory_plan`, `stopped_early`, and `steps_completed`.

For standalone read-only evaluation or RFT collection, call
`eval_rl(model_path, prompts=..., reward_fn=..., env_step_fn=..., config=RLConfig(eval_only=True, ...), should_stop=..., log_fn=...)`
or `eval_rl_model(model, tokenizer, model_config, ...)`. Both return a
`dict` containing `summary`, `trajectories`, `rewards`, `valid`,
`n_errors`, `n_rft_written`, `rollouts_out`, `rft_out`, `metrics_out`,
`memory_plan`, and `stopped_early`. See
[`examples/rl/README.md`](https://github.com/asher/gmlx/blob/main/examples/rl/README.md)
for runnable Python API notebooks.

## Limitations

- Backprop algorithms (`dr_grpo`, `grpo`, `dapo`, `dpo`, `simpo`)
  require resident base weights. Over-RAM MoE expert streaming
  (`--stream-experts`) is supported with `--algo es` and `--eval-only`
  on MoE models (no `--stream-cpu`, and dense models are refused).
- Text-only prompts only (no VLM `--mmproj` image or audio inputs).
  Multi-turn environments (`--env` / `--env-cmd`) support RLVR (`dr_grpo`,
  `grpo`, `dapo`) and `es`, not `dpo` or `simpo`.
- Training rollouts sample from the full vocabulary at `--temperature`
  only (`--top-p` must be `1.0`, with no `--top-k`, `--min-p`, or
  `--thinking-budget`). Standalone `--eval-only` additionally supports
  `--temperature 0` (greedy) and `--top-p` in `(0, 1]`.
- Group rollouts do not share prompt KV prefixes. Each completion prefills
  its prompt separately, and multi-turn rollouts re-prefill the growing
  episode history on each turn.
- Routed MoE expert-stack LoRA (`--expert-lora`) adapts gated-MLP MoE
  expert down-projections (`ffn_down_exps`) only, and cannot be combined
  with `--stream-experts`. Expert gate/up projections, dense models,
  NemoChonk, and Nemotron-H expert blocks are not supported.
- Output head weights (`lm_head`, `output.weight`) and tied output
  embeddings cannot be adapted.
- During training, `--init-adapter` refuses output head LoRA pairs
  (allowed in `--eval-only`). `token_embd` LoRA pairs require untied
  embeddings with `--stack-init-adapter --export-delta-only`.
- `--adapter-type vera` and `--adapter-type tinylora` do not support
  `--init-adapter`, `--expert-lora`, `--lora-alpha`, `--rslora`, or
  `--lora-plus-ratio`.
- `--adapter-type cvec` trains only verified text architectures on the
  control-vector allowlist. For backprop algorithms, this covers all
  [inference control-vector families](capture.md#limitations) except Kimi
  K3, while `--algo es` unlocks Kimi K3 as well. Multi-stream
  hyper-connection families (Qwen4, DeepSeek-V4/V4.1, Hy4, Hy4-flash, and
  NemoChonk) are unsupported for `cvec` because they pass multiple
  parallel residual streams between layers rather than a single vector
  that a `controlvector` GGUF can steer. `cvec` refuses LoRA-only flags (`--init-adapter`, `--stack-init-adapter`,
  `--export-delta-only`, `--rescale-init-scale`, `--expert-lora`,
  `--expert-rank`, `--rank`, `--lora-alpha`, `--scale`, `--rslora`,
  `--lora-plus-ratio`, `--num-layers`, `--keys`, `--vera-d-init`,
  `--tinylora-u`, and `--tinylora-tie`). Block `0` cannot be steered in
  llama.cpp's format. For a worked LoRA alternative on `qwen4exp`, see
  [`examples/rl/decision-steering-lora.ipynb`](https://github.com/asher/gmlx/blob/main/examples/rl/decision-steering-lora.ipynb).
- Kimi K3, DeepSeek-V4.1, Inkling 2, Hy4, Hy4-flash, and NemoChonk are
  refused on backprop algorithms even with `--no-grad-checkpoint`, and
  require `--algo es` for RL post-training.
- LoRA dropout must stay `0.0`.
- `--kv-bits` uses affine uniform quantization only (`2`, `3`, `4`, `6`,
  or `8` bits, group size 64, head dimension divisible by 64). Invalid
  bit widths and head dimensions not divisible by 64 are refused.
  Attention stacks that do not support uniform KV quantization (such as
  MLA, pooled caches, or rotating caches with kept sink tokens) warn and
  fall back to fp16.
