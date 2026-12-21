# Reinforcement learning and preference optimization

`gmlx rl` post-trains a LoRA adapter directly on a frozen resident GGUF
base model on Apple Silicon and exports a standard GGUF LoRA adapter for
`gmlx serve`, `gmlx run`, `gmlx chat`, and llama.cpp. It supports
verifiable-reward RL (RLVR: `dr_grpo`, `grpo`, and `dapo`), offline and
online preference optimization (`dpo` and `simpo`), and continuing from an
existing SFT LoRA adapter (`--init-adapter`).

Use RLVR when you can score replies in code, such as math, code tests, or
strict output formats. Use DPO or SimPO when you have chosen and rejected
preference pairs, or when you want online rollouts paired by reward. Use
[`gmlx train`](lora.md) when you have target conversations to imitate, and
[`gmlx distill`](distill.md) when you want a smaller model to match a
larger teacher's token probabilities.

See [CLI reference](cli.md#gmlx-rl) for the full flag table.

- [Quickstart](#quickstart)
- [Prompts and thinking models](#prompts-and-thinking-models)
- [Writing a verifier](#writing-a-verifier)
- [Choosing an algorithm and training settings](#choosing-an-algorithm-and-training-settings)
- [Continuing from an SFT adapter](#continuing-from-an-sft-adapter)
- [Preference optimization (DPO and SimPO)](#preference-optimization-dpo-and-simpo)
- [Reading the log and fixing a stuck run](#reading-the-log-and-fixing-a-stuck-run)
- [Memory and speed](#memory-and-speed)
- [Checkpoints, resume and stopping early](#checkpoints-resume-and-stopping-early)
- [Python API](#python-api)
- [Example notebook](#example-notebook)
- [Limitations](#limitations)

## Quickstart

Save a few prompts and expected answers in `prompts.jsonl`:

```json
{"id": "p1", "messages": [{"role": "user", "content": "What is 6 * 7?"}], "meta": {"answer": "42"}}
{"id": "p2", "messages": [{"role": "user", "content": "What is 9 + 15?"}], "meta": {"answer": "24"}}
{"id": "e1", "prompt": "What is 8 * 7?", "meta": {"answer": "56"}, "split": "eval"}
```

Write a Python function in `verifier.py` that returns a float score:

```python
def exact_match(meta, traj):
    return 1.0 if meta["answer"] in traj.answer_text else 0.0
```

Run training, try the exported adapter, and measure how far it moved from
the base model:

```sh
python3 -c 'print("A hash table maps keys to array buckets. " * 160)' > sample.txt
gmlx rl model.gguf --prompts prompts.jsonl --reward verifier.py:exact_match \
    --adapter-out math-rl.gguf --algo dr_grpo --steps 50
gmlx run model.gguf --adapter math-rl.gguf --prompt "What is 7 * 8?"
gmlx kld model.gguf --adapter math-rl.gguf --text sample.txt
```

This substring check is minimal for a quick smoke test. Use parsed exact
equality for real math verifiers so `"142"` does not match `"42"`.
Running the command a second time refuses the existing `./rl-ckpt` folder
unless you pass `--resume`, `--no-ckpt`, or a new `--ckpt-dir`.
`gmlx kld` needs `sample.txt` to hold at least two 512-token chunks.

## Prompts and thinking models

Each non-empty line in `--prompts` or `--eval-prompts` is a JSON object:

| Row format | Example |
|------------|---------|
| Chat | `{"id": "p1", "messages": [{"role": "user", "content": "..."}], "meta": {...}}` |
| Prompt | `{"id": "p2", "prompt": "...", "meta": {...}}` |

A `prompt` row is wrapped as a single user message through the model's chat
template unless `--no-chat-template` is set. Set `"split": "eval"` on rows
inside `--prompts` to hold them out for evaluation, or pass a separate
file with `--eval-prompts`. Missing `"split"` or `"split": "train"` marks
a training row. `"id"` and `"meta"` are optional, though `"meta"` is
usually where you store reference answers or test cases.

With `--no-chat-template`, each row must supply `"prompt"` already
formatted as you want it tokenized. `"messages"` rows, `--system-prompt`,
and `--thinking` are refused before the model loads. In chat mode,
`--system-prompt` is refused on `"messages"` rows that already start with
a `"system"` message. Any rendered prompt that tokenizes to zero tokens is
refused before rollouts or training start.

On thinking models, `--thinking` follows the model's chat template
default, which is on for models like Qwen3. A model that thinks before
answering can easily spend more than the default `--max-completion-tokens`
of `1024` tokens on a single chain of thought. With the default
`--overlong mask`, those cut-off replies are dropped from training and the
run can stall with little or no signal. Either raise
`--max-completion-tokens` above your task's reasoning length, or pass
`--thinking off` when the task does not need extended reasoning.

## Writing a verifier

Choose between two verifier modes:

- `--reward module:fn` (or `path/to/file.py:fn`) calls a Python function
  inside the training process. It is fast and easy to set up, with no kill
  timeout if your code hangs.
- `--reward-cmd CMD` runs a persistent subprocess outside the training
  process. Pick it when your grader needs another language, an isolated
  environment, untrusted code execution, or a hard per-step timeout.

### In-process Python verifiers

An in-process verifier receives `(meta, traj)` and returns a finite number
(`int` or `float`, not `bool`).
`traj` is a `RolloutTrajectory` with these verifier-facing fields:

| Field | Contents |
|-------|----------|
| `answer_text` | Final reply text after stripping reasoning tags when present. |
| `thinking_text` | Reasoning text captured inside thinking tags or headers, or empty. |
| `text` | Full detokenized reply without the terminating stop token. |
| `finish_reason` | `"stop"` if the model stopped on its own, or `"length"` if capped. |
| `completion_ids` | List of generated token ids, including any terminating stop token. |
| `meta` | Copy of the prompt row's `meta` dictionary. |
| `prompt_text` | Rendered prompt string passed to the model. |
| `prompt_id` | Optional `id` from the prompt row, or `None`. |

Score `traj.answer_text` rather than `traj.text` on thinking models so an
answer mentioned inside the scratchpad does not earn credit by mistake.

### Subprocess worker protocol (`--reward-cmd`)

The worker starts once before the model loads. Quotes are parsed like
shell arguments, and the command runs directly without a shell, so pipes,
redirects, environment variables, and `~` expansion do not work. Its stderr
prints straight to your terminal, so verbose logging will not stall
training.

On each step, `gmlx rl` writes one JSON line to stdin and waits up to
`--reward-timeout` seconds (default `30.0`, covering both request write
and reply read) for one JSON line on stdout:

```json
{"step": 0, "items": [{"id": "p1", "prompt": "...", "text": "...", "answer_text": "...", "thinking_text": "...", "finish_reason": "stop", "meta": {"answer": "42"}}]}
```

When a prompt row omits `"id"`, the worker receives
`"<prompt_idx>:<sample_idx>"`, where `prompt_idx` is the 0-based index
within the current step batch (not the line number in `--prompts`), so do
not treat fallback IDs as global keys across steps. Held-out eval batches
use the same protocol with the eval step label, so `"step": 0` appears
for both eval step 0 and training step 0.

Reply with one JSON object containing a `rewards` list matching the item
count and an optional `errors` list of the same length:

```json
{"rewards": [1.0], "errors": [null]}
```

Use this minimal Python loop in `worker.py` as a starting point and pass
`--reward-cmd "python3 worker.py"`:

```python
import json
import sys

for line in sys.stdin:
    req = json.loads(line)
    rewards = []
    errors = []
    for item in req["items"]:
        want = str(item["meta"]["answer"])
        rewards.append(1.0 if want in item["answer_text"] else 0.0)
        errors.append(None)
    sys.stdout.write(json.dumps({"rewards": rewards, "errors": errors}) + "\n")
    sys.stdout.flush()
```

Flush stdout after every line so the training process never waits on a
buffered reply.

### Verifier errors

Worker crashes, timeouts (covering both request write and reply read),
invalid UTF-8 or malformed JSON, non-object replies, missing, non-list,
or wrong-length `rewards` lists, and non-list or wrong-length `errors`
lists always abort training cleanly and save a checkpoint first when
checkpoints are enabled.

Per-item errors are handled by `--on-reward-error`:

- `abort` (default): stop cleanly and save a checkpoint if enabled.
- `mask`: drop the bad item from that step's group statistics and loss.
- `zero`: score the bad item as `0.0` and keep it in training.

For `--reward`, exceptions, booleans, and non-numeric or non-finite return
values count as per-item errors. For `--reward-cmd`, `null`, booleans, and
non-numeric or non-finite entries in `rewards` count as per-item errors.
Non-null, non-empty entries in `errors` also count as per-item errors, even
when the matching `rewards` entry is a finite number.

## Choosing an algorithm and training settings

Each step takes `--prompts-per-step` prompt slots in order, wrapping
around the file, and generates `--group-size` completions per prompt
(default `4 x 8 = 32` completions). Start with the defaults
(`--algo dr_grpo`, `--kl-beta 0.0`, `--overlong mask`, `--mu-steps 1`,
`--tis-cap 2.0`) and change one knob at a time when a run shows a clear
reason.

### Algorithm (`--algo`)

| Setting | How it scores | When to choose it |
|---------|---------------|-------------------|
| `dr_grpo` (default) | Centers rewards within each group and divides by kept completions times `--max-completion-tokens`. | Best default for pass/fail or fixed-scale verifiers. Avoids favoring short wrong answers and noisy std division. |
| `grpo` | Divides each group's advantage by its reward std and averages per completion. | Try when reward scales vary widely across prompts and every completion should carry equal weight. |
| `dapo` | Averages loss per token across all kept completions in the step batch. | Good fit for variable-length tasks, especially when reusing rollouts with `--mu-steps` above `1`. |

Advantage std normalization defaults off for `dr_grpo` and on for `grpo`
and `dapo`. Override it on any algorithm with `--norm-adv` or
`--no-norm-adv`. Groups where every kept completion receives the same
reward carry no learning signal and contribute zero gradient for that step.
For `--algo dpo` and `--algo simpo`, see
[Preference optimization (DPO and SimPO)](#preference-optimization-dpo-and-simpo).

### Overlong completions (`--overlong`)

- `mask` (default): drop completions that hit `--max-completion-tokens`
  before stopping. Pick this first so incomplete replies do not distort
  rewards.
- `soft_penalty`: keep all valid completions (stopped or truncated) and
  subtract a linear penalty starting at
  `max_completion_tokens - overlong_buffer`, reaching
  `--overlong-max-penalty` at `--max-completion-tokens`. Requires
  `--overlong-buffer` of at least `1`. The logged `reward` stays the raw
  verifier score before this penalty. Pick this when you want shorter
  answers that still finish cleanly inside the budget.
- `keep`: score cut-off completions as they are. Use this only when your
  verifier already accounts for truncation.

### Stability and rollout reuse

- `--kl-beta` (default `0.0`): adds a Schulman k3 KL penalty against the
  frozen reference policy (the base model, or `--init-adapter` when set).
  Leaving it at `0.0` skips the reference pass for faster steps. Turn it
  on at `0.01` to `0.04` if fluency drops, boilerplate repeats, or
  `gmlx kld` climbs too far.
- `--mu-steps` (default `1`): `1` runs strictly on-policy, one update per
  rollout batch. Raising it to `2` through `4` reuses each batch to get
  more updates per rollout and turns on asymmetric ratio clipping to
  `[1 - clip_low, 1 + clip_high]` (default `[0.8, 1.28]` from
  `--clip-low 0.2` and `--clip-high 0.28`).
- `--tis-cap` (default `2.0`): caps truncated importance sampling weights on
  the policy-gradient term to keep rollout and learner differences bounded.
  Leave it on unless debugging. Passing `0` turns it off.
- `--entropy-coef` (default `0.0`): subtracts a small entropy bonus from the
  loss. Leave it at `0.0` unless the model collapses onto one repetitive
  answer too early, then try `0.001` to `0.01`.

### LoRA and optimizer settings

- `--keys` (default: `self_attn.q_proj`, `self_attn.k_proj`,
  `self_attn.v_proj`, `self_attn.o_proj`, `mlp.gate_proj`, `mlp.up_proj`,
  `mlp.down_proj`): comma-separated layer-relative projections to adapt.
  These 7 default dense projections skip GDN `linear_attn.*` projections
  on Qwen3.5, Qwen3.6, and Qwen4 models and routed MoE expert stacks
  (`ffn_down_exps`). Pass `--keys` explicitly to target other dense
  projections. Output head keys (`lm_head`, `output.weight`) are refused.
- `--num-layers` (default: all decoder layers): lower this to adapt only
  the top N decoder layers when you want smaller adapters or lower
  backward activation memory.
- `--rank` (default `8`) and `--lora-alpha` (default `2 * rank`): raise
  rank to `16` or `32` if a larger task stops improving under rank `8`.
- `--rslora`: scales LoRA by `alpha / sqrt(rank)` instead of `alpha / rank`.
  Useful at larger ranks such as `16` or `32` so adapter updates stay
  balanced. Cannot be combined with `--scale`.
- `--lora-plus-ratio` (default `1.0`): multiplies the learning rate on
  `lora_b` weights relative to `lora_a`. Values from `2.0` to `4.0` often
  converge faster without lowering stability.
- `--learning-rate` (default `1e-4`): lower to `5e-5` if `kl` or reward
  swings sharply between steps.
- `--warmup` (default `0.05`): fraction of total updates
  (`steps * mu_steps`) spent ramping up the learning rate before cosine
  decay.

### Sampling and evaluation rules

Training rollouts run at `--temperature` (default `1.0`, any finite value
above `0` with finite `1/temperature`, rejecting underflowing values such as
`1e-320`) with no truncation so the update matches the sampled distribution. `--temperature` scales rollout sampling and RLVR policy
log-probabilities. DPO and SimPO score un-tempered (`1.0`)
log-probabilities, and offline `--dpo-data` requires `--temperature 1.0`.
`gmlx rl` does not expose sampling-truncation flags, and the Python rollout
API refuses non-positive temperature, `top_p`, `top_k`, `min_p`,
`typical_p`, `top_n_sigma`, `p_less`, `logits_processors`, and
`thinking_budget`. Terminating stop tokens stay in training so the model
learns when to stop, and are left out of detokenized `text` and
`answer_text`.

Held-out prompts from `--eval-prompts` (or `"split": "eval"` rows) run
greedily at step 0, every `--eval-every` steps, and at the end of training.

## Continuing from an SFT adapter

Pass `--init-adapter path/to/sft.gguf` to start RLVR, DPO, or SimPO from
an existing GGUF LoRA adapter instead of the raw base model. The starting
adapter initializes the trainable weights. On RLVR and DPO it also stays
frozen in memory as the reference policy for `--kl-beta` and `--algo dpo`.
On SimPO it initializes trainable weights without running a reference pass.

```sh
gmlx rl model.gguf --prompts prompts.jsonl --reward verifier.py:score \
    --init-adapter sft-lora.gguf --kl-beta 0.02 --adapter-out rl-lora.gguf
```

- Covered layers keep their rank and scale from `--init-adapter`. Newly
  added layers in the RL target set start at zero using `--rank` (or the
  starting adapter's most common rank when `--rank` is omitted). When a
  merged pair has only one trained sibling and the other sibling is
  targeted, the untrained sibling inherits the trained sibling's rank.
- If you pass `--rank`, `--lora-alpha`, `--scale`, or `--rslora` that
  conflicts with the starting adapter, training refuses before step 0.
  Pass `--rescale-init-scale` to rescale the starting `lora_b` weights
  when you want to change the scale without changing initial outputs.
- Merged shared-input pairs from llama.cpp (such as `ssm_beta_alpha` and
  `attn_qkv_gate`) are unstacked automatically so re-export keeps their
  rank stable. Mixed-rank exports rescale each tensor against the file's
  single `adapter.lora.alpha`.
- On `--resume`, gmlx checks the starting adapter's size and full SHA-256
  before loading the model, and keeps the starting adapter as the frozen
  reference after restoring the checkpoint.

## Preference optimization (DPO and SimPO)

Use `--algo dpo` or `--algo simpo` to train from `(chosen, rejected)`
preference pairs rather than scalar verifier scores. Pick RLVR when you
have a programmatic scorer, offline DPO or SimPO when you already have
fixed preference pairs, and online DPO or SimPO when you want live rollouts
paired by reward instead of advantage updates. `--kl-beta` and
`--entropy-coef` are refused on `dpo` and `simpo` (use `--dpo-beta`
instead), and RLVR-only flags `--tis-cap`, `--clip-low`, `--clip-high`, and
`--norm-adv` are unused. Offline `--dpo-data` also disallows `--kv-bits`.

Offline mode reads a JSONL file passed to `--dpo-data` (with optional
`"split": "eval"` rows or `--eval-dpo-data`):

```json
{"prompt": "Explain binary search briefly.", "chosen": "Halve a sorted array until found.", "rejected": "Scan every item one by one."}
{"prompt": "Capital of Japan?", "chosen": "Tokyo.", "rejected": "Many cities exist in Japan.", "split": "eval"}
```

```sh
gmlx rl model.gguf --algo dpo --dpo-data pairs.jsonl \
    --init-adapter sft-lora.gguf --dpo-beta 0.1 --adapter-out dpo-lora.gguf
gmlx rl model.gguf --algo simpo --dpo-data pairs.jsonl \
    --dpo-beta 2.0 --simpo-gamma 0.5 --adapter-out simpo-lora.gguf
```

Online mode passes `--prompts` with `--reward` or `--reward-cmd` (and
`--group-size` of at least `2`), samples completions each step, and pairs
the highest-scoring reply against the lowest-scoring reply in each group
that varies.

- `dpo` compares chosen and rejected log-probabilities against the frozen
  reference policy (`--init-adapter`, or the base model when omitted)
  using `--dpo-beta` (default `0.1`).
- `simpo` skips the reference forward pass completely and uses
  length-normalized log-probabilities with `--dpo-beta` and target margin
  `--simpo-gamma` (default `0.5`).
- `--dpo-data` cannot be combined with `--prompts`, `--reward`, or
  `--reward-cmd`. Offline mode runs no rollouts, so `--group-size`,
  `--rollout-batch-size`, `--max-completion-tokens`, and `--overlong*` are
  unused. Offline `chosen` and `rejected` strings are tokenized without
  appending an end-of-sequence token, while online pairs retain the
  terminating stop token. Preference step logs print `loss`, `acc` (fraction
  of pairs with positive raw beta-scaled margin), and `margin` (mean raw
  beta-scaled margin, before subtracting `--simpo-gamma` on SimPO).

## Reading the log and fixing a stuck run

Training prints one line per step and one line per evaluation pass.

RLVR example:

```text
[rl] eval step 0: reward=0.6250 len=148.2 trunc=0.00 err=0.00 (8.4s)
[rl] step 0: reward=0.594 len=152.0 trunc=0.03 loss=0.0124 kl=0.0000 gap=0.0012 eta=412s
```

Offline preference (`dpo` or `simpo`) example:

```text
[rl] eval step 0: loss=0.6931 acc=0.0000 margin=0.0000 (0.2s)
[rl] step 0: loss=0.6931 acc=0.000 margin=0.000 eta=4s
```

Online preference (`dpo` or `simpo`) prints a combined step line and uses
the same eval line format as RLVR:

```text
[rl] step 0: reward=0.625 len=118.4 trunc=0.00 loss=0.4821 acc=0.750 margin=0.812 eta=240s
```

| Field | Meaning |
|-------|---------|
| `reward` | Mean verifier score across valid completions in the batch (RLVR and online DPO/SimPO). |
| `len` | Mean completion length in tokens (RLVR and online DPO/SimPO). |
| `trunc` | Fraction of completions that hit `--max-completion-tokens` (RLVR and online DPO/SimPO). |
| `err` | Fraction of eval items that returned a verifier error (RLVR and online DPO/SimPO). |
| `loss` | Policy-gradient loss for RLVR (zero when no group varies), or preference loss for `dpo` and `simpo`. |
| `acc` | Fraction of preference pairs with positive raw beta-scaled margin (`dpo` and `simpo`, before subtracting `--simpo-gamma` on SimPO). |
| `margin` | Mean raw beta-scaled chosen-minus-rejected margin (`dpo` and `simpo`, before subtracting `--simpo-gamma` on SimPO). |
| `kl` | Mean KL divergence from the reference policy (`0.0` when `--kl-beta` is `0.0`). |
| `gap` | Largest rollout-vs-learner log-probability gap seen in the step. |
| `eta` | Estimated wall time remaining, including future eval passes. |

Common failure patterns and what to try first:

| Symptom | Likely cause | What to change |
|---------|--------------|----------------|
| `reward` stuck at one constant value and `loss=0.0000` | Every completion in each group received the same reward (zero variance). | Mix harder or easier prompts, or raise `--group-size`. |
| High `trunc`, or `all_truncated_step=1` / `no kept trajectories` | Completions hit the cap before finishing, or were dropped by verifier errors. | Raise `--max-completion-tokens`, pass `--thinking off`, or inspect reward errors. |
| Preference `loss` stuck near `0.693` and `acc` near `0.50` | Pairs are too similar, `--dpo-beta` is too small, or `--learning-rate` is too low. | Inspect `chosen` vs `rejected` contrast, adjust `--dpo-beta`, or raise `--learning-rate`. |
| `--init-adapter` rank or scale conflict error before step 0 | Explicit `--rank`, `--lora-alpha`, `--scale`, or `--rslora` differs from the starting adapter. | Omit the conflicting flag to inherit the adapter settings, or pass `--rescale-init-scale` for a scale change. |
| Eval reward stalls while train reward rises | Overfitting to a small prompt set. | Add more prompts, stop earlier, or lower `--learning-rate`. |
| `kl` rises steadily and replies lose fluency | Updates are drifting too far from the reference policy. | Set `--kl-beta 0.01` to `0.04` or lower `--learning-rate`. |
| `rollout_learner_gap` warning (or `--strict-gap-guard` error) | Gap exceeded 5x the step-0 baseline and 0.05. | Keep `--tis-cap 2.0`, or retry without `--kv-bits` to check drift. `--strict-gap-guard` exits without saving that step. |

## Memory and speed

Before training starts, `gmlx rl` estimates peak whole-machine memory
across resident base weights, LoRA and optimizer state, the output-head
cache (a cached bfloat16 copy of output-head weights when the base head is
fp16 or quantized), rollout KV cache, training activations, and MLX's
buffer cache limit (256 MiB to 4 GiB, up to 25% of remaining headroom,
capped by `--cache-limit-gb`). Prefill runs one row at a time during
rollouts, and rollout KV is released before the backward pass so rollout KV
and training activations do not sit in memory together. In `dpo` and
`simpo`, each preference pair packs chosen and rejected as two rows, so
`--micro-batch 2` runs `4` rows and triggers the extrapolated `> 2` row
warning. Adapted rollout decode runs slower than stock `gmlx serve` because
fused decode projections are unfused while LoRA wrappers are attached.

If the estimate exceeds available memory, training refuses to start and
prints a GiB breakdown with suggested changes. Try these knobs in order:

1. On rollout runs (RLVR and online DPO/SimPO), lower `--rollout-batch-size`
   or pass `--kv-bits 8` when KV cache is the largest term (if the model
   supports quantized KV). Offline `--dpo-data` has no rollout KV cache and
   disallows `--kv-bits`.
2. On rollout runs, lower `--max-completion-tokens` (and add `--thinking off`
   if appropriate). These flags do not apply to offline `--dpo-data`.
3. Keep `--micro-batch 1` and `--grad-checkpoint` enabled.
4. Lower `--chunk` to reduce temporary output-head logit memory.
5. Lower `--num-layers` or narrow `--keys` to adapt fewer projections.
6. Set a tighter `--cache-limit-gb` to cap MLX's buffer cache.
7. Switch to a smaller model or lower quant when base weights dominate.
8. Pass `--force` only if you understand the estimate. Exceeding
   whole-machine working memory can stall or crash macOS.

Memory warnings appear when an estimate is extrapolated outside the
calibrated range: `--no-grad-checkpoint`, `--micro-batch` above `2`, total
sequence length above `4096`, incomplete model geometry, or an uncalibrated
architecture family.

## Checkpoints, resume and stopping early

The CLI saves checkpoints under `./rl-ckpt` by default. Pass `--ckpt-dir`
to pick another path, or `--no-ckpt` to disable checkpoints. When enabled,
`gmlx rl` writes `trainable.safetensors`, `optimizer.safetensors`, and
`state.json` atomically to `<ckpt-dir>/last` every `--save-every` steps,
at completion, before aborting on a reward error, and on graceful stops.

A fresh run refuses a checkpoint directory that already contains saved
state so an old run is never overwritten by accident. Pass `--resume` to
continue from `<ckpt-dir>/last`. On resume, gmlx checks the saved
fingerprint before starting a reward worker or loading the model. It
matches the model identity (architecture, total size, and the leading
64 KiB of each shard), `--init-adapter` (size and full SHA-256), training
prompts or `--dpo-data`, `--reward-cmd`, `--steps`, `--temperature`,
`--dpo-beta`, `--simpo-gamma`, `--hf-source`, and core training and
optimizer settings.
Changes to `--eval-prompts`, `--eval-dpo-data`, `--reward`, `--eval-every`,
`--save-every`, `--grad-checkpoint`, `--chunk`, `--cache-limit-gb`,
`--force`, `--strict-gap-guard`, `--reward-timeout`, or `--adapter-out` are
not fingerprinted.

In `gmlx rl`, pressing Ctrl-C once finishes the current step, saves a
checkpoint if enabled, writes the exported adapter atomically to
`--adapter-out`, and exits with code `130`. Pressing Ctrl-C a second time
stops immediately.

## Python API

```python
from gmlx.tune.rl import RLConfig, RolloutTrajectory, train_rl

train_prompts = [
    {"prompt": "What is 6 * 7?", "meta": {"answer": "42"}},
    {"prompt": "What is 9 + 15?", "meta": {"answer": "24"}},
]

def reward_fn(meta: dict, traj: RolloutTrajectory) -> float:
    return 1.0 if meta["answer"] in traj.answer_text else 0.0

out_path, n_modules = train_rl(
    "model.gguf",
    prompts=train_prompts,
    reward_fn=reward_fn,
    out_path="math-rl.gguf",
    config=RLConfig(algo="dr_grpo", steps=50, group_size=8, rank=8),
)
```

In the Python API, `RLConfig.ckpt_dir` defaults to `None` (no checkpoints
unless you set a directory). In the `gmlx rl` CLI, `--ckpt-dir` defaults to
`./rl-ckpt`, and `--no-ckpt` turns checkpoints off. `RLConfig` fields that
differ in name or convention from CLI flags are `overlong_handling`
(`--overlong`), `apply_chat_template=False` (`--no-chat-template`),
`tis_cap=None` (`--tis-cap 0`), and `eval_dpo_pairs` (`--eval-dpo-data`).
`train_rl()` takes `reward_fn` (`--reward`), `dpo_pairs` (`--dpo-data`),
`out_path` (`--adapter-out`), and optional `should_stop` and `log_fn`
callbacks as keyword arguments. Use `train_rl_model` when you already hold
a loaded model and tokenizer in memory.

## Example notebook

[`examples/rl/rlvr-and-dpo.ipynb`](https://github.com/asher/gmlx/blob/main/examples/rl/rlvr-and-dpo.ipynb)
walks through an RLVR run at `--temperature 0.9`, continuing from that
adapter with `--init-adapter` and `--kl-beta`, offline DPO and SimPO, and
checking drift with `gmlx kld`.

## Limitations

- Base weights must stay resident in memory. Over-RAM expert streaming is
  not supported for RL training.
- Single-turn text-only prompts only. VLM `--mmproj` image or audio inputs
  and multi-turn environment loops are not supported.
- Group rollouts do not share prompt KV prefixes. Each completion prefills
  its prompt separately.
- Routed MoE expert-stack (`ffn_down_exps`) LoRA is not supported.
- Output head weights (`lm_head`, `output.weight`) and tied output
  embeddings cannot be adapted.
- `--init-adapter` refuses `token_embd`, output head, and 3D expert LoRA
  pairs.
- Architectures that do not support activation checkpointing (Kimi K3,
  DeepSeek-V4.1, Inkling 2, Hy4, Hy4-flash, and NemoChonk) are refused,
  even with `--no-grad-checkpoint`.
- LoRA dropout must stay `0.0`.
- `--kv-bits` uses affine uniform quantization only (`2`, `3`, `4`, `6`,
  or `8` bits, group size 64, head dimension divisible by 64). Unsupported
  cache stacks either fall back to fp16 with a warning or refuse invalid
  geometry.
