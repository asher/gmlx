# Reinforcement learning

`gmlx rl` trains a LoRA adapter (or a control vector with `--adapter-type
cvec`) on a frozen GGUF model and exports a GGUF file for `gmlx run`,
`gmlx chat`, `gmlx serve`, and llama.cpp. Use it when you can check
answers in code, or when you want to steer replies toward chosen answers
over rejected ones.

- [Choose a training command](#choose-a-training-command)
- [Key terms](#key-terms)
- [A ten-minute smoke run](#a-ten-minute-smoke-run)
- [Designing a good reward](#designing-a-good-reward)
- [From smoke run to a real run](#from-smoke-run-to-a-real-run)
- [Multi-turn RLVR](#multi-turn-rlvr)
- [Evolution Strategies and over-RAM MoE RL](#evolution-strategies-and-over-ram-moe-rl)
- [Time and memory](#time-and-memory)
- [Reading the log and when to stop](#reading-the-log-and-when-to-stop)
- [Troubleshooting](#troubleshooting)
- [Example notebooks](#example-notebooks)
- [Where to go next](#where-to-go-next)

## Choose a training command

Start with the cheapest method that fixes the behavior:

| Step | Method | Best for | What you supply |
|---|---|---|---|
| 1 | Prompt, system prompt, or `/v1/systemone` criteria | Clear instructions the base model can already follow. | Text edits only (no files trained). |
| 2 | [Activation steering](capture.md) (`gmlx capture`, `gmlx cvec make`, closed-form LoRA) | Seconds-long, gradient-free edits to tone, brevity, or thinking length. | Contrasting prompt sets. |
| 3 | [Supervised fine-tuning](lora.md) (`gmlx train`) | Imitating a style, format, or target answers you already have. | Conversations, prompt-completion pairs, or plain text. |
| 4 | [Preference optimization](rl-preference.md) (`gmlx rl --algo dpo` or `simpo`) | Pushing chosen replies or decision options above plausible rejected ones while staying close to the base model. | `(prompt, chosen, rejected)` pairs, or prompts plus a checker. |
| 5 | Verifier or environment RL (`gmlx rl --algo dr_grpo`, `dapo`, or `es`), or [distillation](distill.md) (`gmlx distill`) | Learning from unit tests, math/format checkers, or multi-turn feedback, or compressing a larger teacher into a smaller student. | Prompts plus a checker or environment, or a teacher GGUF and prompts. |

If you already trained a starter adapter with `gmlx train`, pass it to
`gmlx rl` with `--init-adapter` as described in
[Preference optimization and SFT continuation](rl-preference.md).

## Key terms

Short definitions also live in the [glossary](glossary.md):

- RLVR: reinforcement learning with verifiable rewards. The model tries
  each prompt several times, a checker scores each try, and training
  pushes future replies toward higher scores.
- Verifier: the checker function (`--reward`) or external worker program
  (`--reward-cmd`) that scores a single-turn reply.
- Environment: an interactive step function (`--env`) or persistent worker
  (`--env-cmd`) that returns observations, per-turn rewards, and a `done`
  flag over multi-turn RLVR episodes.
- SFT: supervised fine-tuning, training on target answers directly with
  `gmlx train`.
- RFT: rejection fine-tuning. Generate replies on prompts with
  `gmlx rl --eval-only --rft-out`, keep the complete replies that score
  at or above `--rft-min-reward`, and train on them with
  `gmlx train --mask-prompt`.
- Dr.GRPO, GRPO, and DAPO: group-based RL algorithms that compare several
  replies to the same prompt and use backpropagation (gradients computed
  by a backward pass) to reward the better ones.
- ES (Evolution Strategies): a forward-only RL algorithm (`--algo es`)
  that skips the backward pass altogether. Instead of computing
  gradients, each step tries small random tweaks to the adapter weights
  in opposite pairs (adding a tweak, then subtracting the exact same
  tweak) on the same prompts and moves the weights toward the tweaks that
  scored higher. Because it never stores backward activations, it works
  with `--stream-experts` on MoE models larger than RAM and on model
  architectures that backprop RL cannot train.
- DPO and SimPO: preference algorithms that push chosen replies above
  rejected ones.
- KL divergence: how far the adapted model's next-token probabilities have
  moved from a reference model. Lower means closer to the starting model.

## A ten-minute smoke run

This smoke run trains Qwen3-0.6B on multi-step arithmetic with
`--thinking off` so replies stay short and include a mix of right and
wrong answers. Any `gmlx rl` command accepts either a GGUF file path or a
`gmlx.yaml` model id or alias. Run this smoke check in an empty folder:

```sh
gmlx pull hf:unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf --to .
```

Save prompts with one held-out eval row in `prompts.jsonl`:

```sh
cat <<'EOF' > prompts.jsonl
{"id": "m1", "prompt": "Compute 347 * 29. Show brief steps and end with 'ANSWER: <int>'.", "meta": {"answer": "10063"}}
{"id": "m2", "prompt": "Compute 418 * 37. Show brief steps and end with 'ANSWER: <int>'.", "meta": {"answer": "15466"}}
{"id": "m3", "prompt": "Compute 729 // 27 + 19 * 14. Show brief steps and end with 'ANSWER: <int>'.", "meta": {"answer": "293"}}
{"id": "m4", "prompt": "Compute 684 * 17 - 953. Show brief steps and end with 'ANSWER: <int>'.", "meta": {"answer": "10675"}}
{"id": "e1", "prompt": "Compute 283 * 19. Show brief steps and end with 'ANSWER: <int>'.", "meta": {"answer": "5377"}, "split": "eval"}
EOF
```

Write an exact-match checker in `verifier.py`. `gmlx rl` passes each
prompt row's `"meta"` dictionary and a trajectory object whose
`traj.answer_text` holds the final reply with any reasoning tags
stripped. Use `--reward` for a fast Python function in the same process,
or `--reward-cmd` for a separate worker process with a per-step timeout
or a non-Python checker:

```sh
cat <<'EOF' > verifier.py
import re

def exact_int(meta, traj):
    m = re.search(r"ANSWER:\s*(-?\d+)", traj.answer_text)
    if not m:
        return 0.0
    return 1.0 if m.group(1) == str(meta["answer"]) else 0.25
EOF
```

Create a non-repeating prose file (`sample.txt`, at least 1,024 tokens) for
checking drift with [gmlx kld](cli.md#gmlx-kld). Repeated text hides
drift:

```sh
python3 -c 'import pathlib, pydoc; open("sample.txt", "w").write(pydoc.render_doc(pathlib, renderer=pydoc.plaintext)[:10000])'
```

Run four short RLVR steps, compare the held-out eval prompt with and
without the adapter, and measure KL drift against the base model:

```sh
gmlx rl Qwen3-0.6B-Q8_0.gguf --prompts prompts.jsonl \
    --reward verifier.py:exact_int --adapter-out math-rl.gguf \
    --algo dr_grpo --steps 4 --prompts-per-step 2 --group-size 4 \
    --learning-rate 1e-4 --max-completion-tokens 192 \
    --temperature 0.9 --thinking off
gmlx run Qwen3-0.6B-Q8_0.gguf --thinking off --temp 0 \
    --prompt "Compute 283 * 19. Show brief steps and end with 'ANSWER: <int>'."
gmlx run Qwen3-0.6B-Q8_0.gguf --adapter math-rl.gguf --thinking off --temp 0 \
    --prompt "Compute 283 * 19. Show brief steps and end with 'ANSWER: <int>'."
gmlx kld Qwen3-0.6B-Q8_0.gguf --adapter math-rl.gguf --text sample.txt
```

Training uses `--temperature 0.9` (or `1.0`) because RLVR needs diverse
replies across `--group-size` tries so some score higher than others
(`--temperature 0` makes every try identical, giving `novar=1.00` and zero
learning). Evaluation uses `--temp 0` (greedy) to test the model's single
best reply deterministically.

What passing looks like:

- `novar` is below `1.00` on at least one step, meaning replies in at
  least one group received different scores and produced a gradient
  update.
- `trunc` stays low (`0.00` or near it) and `err` is `0.00`.
- Held-out `eval` reward typically climbs (for example, `0.0000` at step 0
  to `1.0000` at step 4 on this single eval prompt).
- `gmlx rl` prints `[gmlx] wrote ...-module LoRA adapter -> .../math-rl.gguf`
  and `gmlx kld` completes on `sample.txt` with small positive drift.
  `gmlx kld` prints `Mean KLD` (in nats) and `Same top p` (percentage in
  CLI tables, `0..1` in `--json`). A few hundredths to about `0.1` (with
  `Same top p` above `90%`) is typical small drift for gradient-trained RL
  and DPO LoRA adapters, whereas zero-training activation steering in
  [Measure drift with gmlx kld](capture.md#measure-drift-with-gmlx-kld)
  aims tighter (`0.005` to `0.01`). Values climbing toward `0.5` or higher
  warrant checking general replies with `gmlx run`.

Rerunning the same command refuses the existing `./rl-ckpt` folder once
at least one step finished. Pass `--resume`, `--no-ckpt`, or a new
`--ckpt-dir` for a fresh run. A finished run cannot be extended by raising
`--steps` on `--resume` (start a new run with `--init-adapter` pointing at
the exported adapter). If a verifier bug stops step 0, no checkpoint is
saved, so you can fix `verifier.py` and rerun directly.

## Designing a good reward

A verifier shapes everything the model learns:

- Give partial credit for format (such as `0.25` for writing
  `ANSWER: <int>` and `1.0` for the right integer) so groups vary early
  instead of staying at `novar=1.00`.
- Parse the output and compare exact values instead of substring matching
  (`"42" in "142"` rewards wrong answers).
- Keep scores bounded on a consistent range such as `[0.0, 1.0]` so one
  outlier reply does not dominate the step.
- Pick prompts at the edge of what the base model can do. Prompts it
  always solves or never solves produce zero gradient.

## From smoke run to a real run

Moving from the 4-prompt smoke check to a real run takes four stages:
measure a baseline, optionally warm-start with rejection fine-tuning
(RFT), train with ordered prompts and saved outputs, and measure the
finished adapter.

### 1. Check template controls and measure a baseline

Before choosing `--thinking` or `--reasoning-effort`, inspect what the
model's chat template actually accepts:

```sh
gmlx validate model.gguf --json | jq '.template_controls'
```

Next, score the base model on a held-out evaluation file with
`--eval-only`. No weights change and no adapter file is written:

```sh
gmlx rl model.gguf --eval-only --prompts eval.jsonl \
    --reward verifier.py:exact_int --temperature 0 \
    --max-completion-tokens 512 --thinking off \
    --rollouts-out baseline-rollouts.jsonl \
    --metrics-out baseline-metrics.jsonl
```

`--eval-only` evaluates every row in `--prompts` (ignoring any `split`
marker), defaults `--group-size` to `1`, and allows greedy decoding
(`--temperature 0`) and nucleus sampling (`--top-p < 1.0`). RL training
refuses `--temperature 0` and `--top-p < 1.0` because policy-gradient
updates need multiple diverse replies per prompt and exact
full-vocabulary probabilities for every sampled token. `--eval-only`
also works with `--stream-experts` on over-RAM MoE models.

### 2. Optional warm-start with rejection fine-tuning (RFT)

If the base model solves some training prompts when sampled several
times, you can collect its passing completions into a chat dataset and
run a quick SFT warm-start before RL:

```sh
gmlx rl model.gguf --eval-only --prompts train.jsonl \
    --reward verifier.py:exact_int --group-size 4 \
    --temperature 0.8 --top-p 0.95 --max-completion-tokens 512 \
    --thinking off --rft-out rft-data/train.jsonl --rft-min-reward 1.0
gmlx train model.gguf --data ./rft-data --adapter-out rft-sft.gguf \
    --mask-prompt --keys all --thinking off --iters 100
```

Write `--rft-out` to `rft-data/train.jsonl` inside a folder rather than
a flat filename because `gmlx train --data` reads a dataset directory
containing `train.jsonl` (with at least `--batch-size` rows). `--rft-out`
keeps only complete, valid trajectories that finish cleanly without
truncation or environment errors and meet `--rft-min-reward`. You can
then pass `--init-adapter rft-sft.gguf --stack-init-adapter` into
`gmlx rl` to continue with RL at an independent rank and scale.

### 3. Order prompts, set run length, and choose outputs

For a full RL run, prepare a few dozen to a few hundred diverse training
prompts plus a held-out `"split": "eval"` slice (or `--eval-prompts`),
and drop `--learning-rate 1e-4` from the smoke command so `gmlx rl` uses
its steadier default rate:

```sh
gmlx rl model.gguf --prompts train.jsonl --eval-prompts eval.jsonl \
    --reward verifier.py:exact_int --adapter-out final-rl.gguf \
    --best-adapter-out best-rl.gguf --save-adapter-every 25 \
    --metrics-out metrics.jsonl --ckpt-dir ./rl-ckpt \
    --prompt-order stratified --stratify-key meta.family \
    --epochs 2 --keys all --thinking off --max-completion-tokens 512
```

- Prompt ordering (`--prompt-order`): `sequential` reads rows in file
  order, `shuffle` runs a deterministic per-epoch permutation keyed by
  `(--seed, epoch)`, and `stratified` interleaves rows proportionally
  across `--stratify-key` (a dotted path such as `meta.family`) so every
  batch sees a balanced mix of categories. Leaving `sequential` on a
  file grouped by topic or difficulty can put all easy or all hard
  prompts into the same batch (`novar=1.00`), stalling updates.
- Run length (`--epochs` vs `--steps`): `--epochs F` runs
  `max(1, ceil(F * n_train / prompts_per_step))` steps over the training
  rows and cannot be combined with `--steps`.
- Target matrices (`--keys all`): inspects the model's decoder layers
  and adapts every exportable dense linear projection (for example, all
  7 standard projections on Llama and Qwen, or all 8 including
  `self_attn.gate_proj` on Muse Glimmer) instead of only the default 7.
- Live metrics (`--metrics-out`): streams one flushed JSONL record per
  step and per eval (`event: "step"` and `event: "eval"`). Fresh runs
  truncate the file, and `--resume` drops any uncheckpointed crash tail
  and appends cleanly.

`gmlx rl` separates resumable training state from inference-ready
adapters across four output paths:

| Flag | What it writes | When it writes | Use it for |
|---|---|---|---|
| `--ckpt-dir` | Resumable weights, optimizer state, and `state.json` (not a GGUF). | Every `--save-every` steps, on early stop, and on finish. | Continuing an interrupted run with `--resume`. |
| `--adapter-out` | Final GGUF adapter (or control vector). | Once at completion or Ctrl-C after at least one step. | The end-of-run artifact. |
| `--best-adapter-out` | GGUF adapter at the highest held-out eval score. | At step 0 and whenever eval strictly beats the best score. | Serving the strongest adapter even if late steps overfit. |
| `--save-adapter-every N` | `<stem>.step<step:04d>.gguf` beside `--adapter-out`. | Every `N` completed steps strictly before the final step. | Comparing adapters across training without stopping the run. |

### 4. Measure after training

Score the finished or best adapter with `--eval-only --init-adapter` on
the same held-out prompts used for the baseline, then check general
drift with `gmlx kld`:

```sh
gmlx rl model.gguf --eval-only --init-adapter best-rl.gguf \
    --prompts eval.jsonl --reward verifier.py:exact_int \
    --temperature 0 --max-completion-tokens 512 --thinking off \
    --rollouts-out best-rollouts.jsonl --metrics-out best-metrics.jsonl
gmlx kld model.gguf --adapter best-rl.gguf --text sample.txt
```

## Multi-turn RLVR

Use single-turn `--reward` or `--reward-cmd` when one reply is enough to
grade the task. Switch to multi-turn `--env` (in-process Python) or
`--env-cmd` (persistent JSONL worker) when the model acts across turns
and reacts to feedback, such as running code tests, calling tools, or
refining an answer after hints. Multi-turn supports RLVR (`dr_grpo`,
`grpo`, `dapo`) and Evolution Strategies (`es`), and is refused on `dpo`
and `simpo`.

```sh
gmlx rl Qwen3-0.6B-Q8_0.gguf --prompts prompts.jsonl \
    --env-cmd "python3 env_worker.py" --adapter-out multiturn-rl.gguf \
    --algo dr_grpo --max-turns 4 --max-completion-tokens 192 \
    --max-obs-tokens 128 --max-episode-tokens 1024 --thinking off
```

How to size a multi-turn run:

- `--max-turns` (default `4` with an environment): keep it as small as
  the task allows. Each additional turn re-prefills the accumulated
  episode history.
- `--max-obs-tokens` (default `512`): caps each observation plus its
  chat-template wrapper. Keep it large enough for the model's turn
  wrapper (often `10` to `20` tokens) plus useful feedback.
- `--max-episode-tokens`: caps total tokens across prompt, assistant
  replies, and observations. Setting it explicitly keeps memory
  preflight tight instead of sizing for the full default
  `prompt + max_turns * max_completion_tokens + (max_turns - 1) * max_obs_tokens`.
- `--thinking` and `--overlong`: turning thinking off (or raising
  `--max-completion-tokens`) avoids cutting turn 0 short before the
  environment replies. Running out of turns (`max_turns`) stays in
  training with its cumulative reward, while hitting
  `--max-completion-tokens` or `--max-episode-tokens` follows
  `--overlong`.

See [Multi-turn environments](rl-reference.md#multi-turn-environments)
for the Python and JSONL protocols, a copy-pasteable `env_worker.py`,
and episode-ending rules, or follow
[`examples/rl/multiturn-env-rlvr.ipynb`](https://github.com/asher/gmlx/blob/main/examples/rl/multiturn-env-rlvr.ipynb)
to teach a model a 4-turn binary-search game from interactive feedback.

## Evolution Strategies and over-RAM MoE RL

Backprop RL (`dr_grpo`, `grpo`, `dapo`, `dpo`, `simpo`) keeps the full
model in memory and runs a backward pass after every rollout batch. That
rules out mixture-of-experts (MoE) models whose
[routed experts](glossary.md#expert-and-moe) stream from the SSD, and it
rules out architectures whose forward path cannot run activation
checkpointing (recomputing layer intermediates during the backward pass
to save memory), such as Hy4-flash, DeepSeek-V4.1, Kimi K3, Inkling 2,
and NemoChonk.

`--algo es` removes the backward pass. On each step it draws `--es-pop`
weight candidates in matched pairs (`--es-pop 8` means `4` pairs). For
each pair it adds random noise scaled by `--es-sigma` (`1e-3` by
default) to the trainable weights, scores a batch of `--prompts-per-step`
prompts, then subtracts the exact same noise and scores the same prompts
with the same random sampling seeds. Comparing paired `+noise` and
`-noise` runs (the two arms of a pair) cancels much of the sampling
noise and lets ES estimate an update direction from forward passes alone.

Because a handful of pairs cannot reliably estimate directions over
millions of parameters, `--algo es` automatically defaults to
`--adapter-type tinylora` (hundreds of trainable parameters over frozen
weight directions, or dozens when tied, instead of millions) and
`--group-size 1`. You can also choose `--adapter-type vera` (tiny
diagonal scaling vectors), `cvec` (per-layer residual steering vectors),
or `lora` (see [Adapter types](rl-reference.md#adapter-types)), and
`gmlx rl` prints a warning if your chosen adapter has more than `50,000`
trainable parameters. Both single-turn verifiers (`--reward` /
`--reward-cmd`) and multi-turn environments (`--env` / `--env-cmd`) work
with `--algo es`.

To train an over-RAM MoE model directly from the internal SSD, combine
`--algo es` with `--stream-experts`:

```sh
gmlx rl Hy4.1-flash-Q6_K-00001-of-00002.gguf --algo es --stream-experts \
    --prompts prompts.jsonl --reward verifier.py:exact_int \
    --adapter-out hy4-es.gguf --steps 20 --max-completion-tokens 512 \
    --thinking off
gmlx run Hy4.1-flash-Q6_K-00001-of-00002.gguf --stream-experts \
    --adapter hy4-es.gguf --thinking off --prompt "..."
```

What to expect on a streamed MoE run:

- Check fit first with `gmlx validate model-00001-of-00002.gguf` (see
  [Models larger than memory](streaming.md)). The every-token weights
  (attention, routers, embeddings, and shared experts),
  [decode arena](glossary.md#arena), and rollout
  [KV cache](glossary.md#kv-cache) must fit in RAM while routed experts
  and streamable [lookup tables](glossary.md#lookup-table) (such as
  Hy4-flash's engram table) stay on the SSD.
- On `Hy4.1-flash-Q6_K` (a 154 GB Hy4-flash GGUF) on a 128 GB M5 Max,
  batched decode runs around 27 tok/s aggregate at batch size 4
  (`--prompts-per-step 4`, `--group-size 1`), 33.5 tok/s at batch size 8,
  and 38 tok/s at batch size 16. Each ES arm uses different perturbed
  weights, so arms run one after another rather than sharing one batch.
  Raising `--prompts-per-step 8` (or `--group-size 2` with
  `--prompts-per-step 4`) fills the default decode batch of 8 and reuses
  SSD expert reads across more sequences at once, though it also
  generates twice as many tokens per step unless you lower
  `--max-completion-tokens`.
- Checkpoints skip `optimizer.safetensors` and store the exact
  unperturbed float32 master weights (kept in 32-bit float so tiny
  perturbations do not lose precision in 16-bit weights) in
  `trainable.safetensors`. Because `--stream-experts` is excluded from
  the checkpoint fingerprint, a checkpoint saved during a streamed run
  can resume with weights fully in RAM ([resident](glossary.md#resident))
  or streamed on another Mac.

See [Evolution Strategies (`es`)](rl-reference.md#evolution-strategies-es)
for the update rule, symmetric masking (dropping failed or truncated
prompts from both arms of a pair), and refused backprop flags.

## Time and memory

Backprop algorithms (`dr_grpo`, `grpo`, `dapo`, `dpo`, `simpo`) keep base
weights resident in memory and refuse to start if resident base weights
plus adapter and optimizer state exceed free GPU working memory (warning
and reclaiming caches when only estimated KV cache or training
activations exceed the budget). `--algo es --stream-experts` and
`--eval-only --stream-experts` stream routed experts and lookup tables
from the internal SSD and size preflight from the resident every-token
weights, decode arena, and rollout KV cache instead of the full on-disk
file size. Runs are text-only, covering single-turn verifiers and
multi-turn environments.
See [Memory preflight and tuning knobs](rl-reference.md#memory-preflight-and-tuning-knobs)
and [Limitations](rl-reference.md#limitations) for supported architectures
and memory knobs.

- Small models (`0.6B` to `1B` at `Q8_0`): run comfortably on any Apple
  Silicon Mac. At default settings (`4` prompts x `8` replies x `1024`
  tokens) with thinking on, a single step on `0.6B` can take around 80
  seconds. Passing `--thinking off` and `--max-completion-tokens 192`
  keeps the 4-step smoke run under a minute.
- Medium models (`4B` to `9B` at `Q4_K_M` or `Q8_0`): expect tens of
  seconds to several minutes per step depending on `--prompts-per-step`,
  `--group-size`, and `--max-completion-tokens`.
- Larger models: lower `--rollout-batch-size`, enable `--kv-bits 8` (for
  rollouts), keep `--micro-batch 1`, or lower `--num-layers`.

## Reading the log and when to stop

`gmlx rl` flushes every line right away so redirected logs show live
progress. For the smoke run above (`--prompts-per-step 2 --group-size 4`),
lines look like:

```text
[rl] eval step 0: reward=0.0000 len=95.0 trunc=0.00 err=0.00 (2.7s)
[rl] step 0: reward=0.031 len=127.4 trunc=0.00 novar=0.50 err=0.00 loss=0.0015 kl=0.0000 gap=0.3965 eta=28s
...
[rl] eval step 4: reward=1.0000 len=74.0 trunc=0.00 err=0.00 (2.9s)
```

With `--algo es`, each step prints pair statistics instead of backprop
loss fields:

```text
[rl] step 0: reward=0.500 std=0.250 pairs=4/4 len=120.5 trunc=0.00 err=0.00 dnorm=0.0042 eta=180s
```

| Field | Meaning |
|---|---|
| `reward` | Mean score across valid replies or episodes (cumulative across turns in multi-turn). |
| `turns` | Mean assistant turns per episode (shown when `--env` or `--env-cmd` is active). |
| `len` | Mean assistant tokens per reply or episode (excluding masked environment observations). |
| `trunc` | Share of replies or episodes cut at `--max-completion-tokens` or `--max-episode-tokens`. |
| `novar` | Share of prompt groups whose kept replies all got the same score (backprop only). |
| `err` | Share of replies or episodes where the verifier or environment failed. |
| `loss` | Policy update loss, or preference loss on DPO and SimPO (backprop only). |
| `kl` | Mean KL divergence from the reference model, `0.0000` unless `--kl-beta` is above `0` (backprop only). |
| `gap` | Largest rollout-vs-learner log-probability difference in the step (backprop RLVR only). |
| `std`, `pairs`, `dnorm` | ES fields: reward std across valid arms, valid pairs kept, and update size (L2 norm, `0.0000` when skipped). |
| `eta` | Estimated wall time left, including upcoming evals. |

In RLVR, `loss` reflects how strongly each step shifts token
probabilities up on above-average replies and down on below-average
ones, so it stays near `0` and can be positive or negative even while
the model is improving. Judge progress by `reward` and held-out `eval`
reward rather than expecting `loss` to fall (unlike `gmlx train`, DPO,
or SimPO). On multi-turn runs, watch `turns` alongside `reward` and
`trunc`: `turns` near `1.00` with high `trunc` means turn 0 is hitting
`--max-completion-tokens` before the environment can respond, while
`turns` pinned at `--max-turns` with low `reward` means episodes are
running out of turns before finishing.

Values of `gap` around `0.2` to `0.5` are normal on quantized runs because
KV-cached rollout decode and full-sequence training forwards round
slightly differently on quantized weights. `--tis-cap` clamps the ratio
between learner and rollout token probabilities during updates so
rounding differences do not destabilize training (it does not cap `gap`
itself). Pass `--best-adapter-out` when running long jobs so the highest
held-out eval adapter is already saved on disk if later steps overfit.
Stop early with Ctrl-C once held-out `eval` stops improving. On backprop runs, pressing
Ctrl-C once finishes the current step, writes a checkpoint if enabled,
exports the adapter (if at least one step finished), and exits with code
`130`. On `--algo es`, Ctrl-C stops between arms instead of waiting for
the rest of the step, restores the last completed step's unperturbed
master weights, saves the checkpoint and adapter if at least one step
finished, and exits with code `130`.

## Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| `novar=1.00` and `loss=0.0000` | Every kept reply in each group got the same score (or high `trunc` left fewer than 2 kept replies). | Add varied prompts or partial credit, raise `--group-size`, fix truncation, or warm-start via `--eval-only --rft-out`. |
| High `trunc`, or `all_truncated_step=1` | Replies hit `--max-completion-tokens` (common when thinking is on) or episodes hit `--max-episode-tokens`. | Pass `--thinking off`, raise `--max-completion-tokens`, or raise `--max-episode-tokens` and trim `--max-obs-tokens`. |
| Verifier or env abort, or `err` above `0.00` | Your verifier or environment raised an error or returned invalid output (`abort` is default, while `mask` and `zero` log `err`). | Fix the error shown (traceback or `file:line` for `--reward`/`--env`, stderr for `--reward-cmd`/`--env-cmd`). |
| Multi-turn `turns` near `1.00` with high `trunc` | Turn 0 hits `--max-completion-tokens` and ends the episode before turn 1 runs. | Pass `--thinking off` or raise `--max-completion-tokens`. |
| Multi-turn chat-template probe refused before step 0 | Turn wrapper exceeds `--max-obs-tokens`, or the model's template is not append-only. | Raise `--max-obs-tokens`, or pass `--no-chat-template` and format turns yourself. |
| Preference `loss` below `0.01`, `acc=1.000`, rising `margin` | Offline DPO or SimPO is overfitting the pair set. | Stop immediately and read replies with `gmlx run`. Lower `--steps` or `--learning-rate`. |
| Eval drops while train score rises | Overfitting to a small prompt or pair set. | Add more training rows, use `--best-adapter-out`, stop earlier, or lower `--learning-rate`. |
| `no module matched the requested LoRA keys` | The architecture uses different dense projection names than the default 7 keys. | Pass `--keys all` to discover all exportable dense linear projections automatically. |
| Replies turn repetitive or `gmlx kld` climbs too far | Updates moved too far from the starting model. | Set `--kl-beta 0.01` to `0.04` or lower `--learning-rate`. |
| High drift right after `--init-adapter` | Inherited `gmlx train` LoRA scale (`20.0`) is much higher than `2.0`. | Pass `--scale 2 --rescale-init-scale` or lower `--learning-rate`. |
| `rollout_learner_gap` warning | Gap jumped above 5x the step-0 baseline and `0.05`. | Keep `--tis-cap 2.0` or retry without `--kv-bits`. |
| ES logs `std=0.000` and `dnorm=0.0000` | Every valid arm got the same score, or all pairs were masked out. | Add partial credit, reduce truncation (`--thinking off` or higher `--max-completion-tokens`), or raise `--es-sigma` (for example `3e-3`). |
| `--stream-experts` refused on a dense model | Only MoE models have routed expert stacks to stream. | Drop `--stream-experts` or pick a smaller quant that fits in RAM. |

## Example notebooks

Five self-contained Jupyter notebooks under `examples/rl/` run end to end
on Apple Silicon with a local GGUF (no external dataset downloads
required):

- [`examples/rl/rlvr-and-dpo.ipynb`](https://github.com/asher/gmlx/blob/main/examples/rl/rlvr-and-dpo.ipynb):
  teaches a model to end arithmetic replies with a checkable `ANSWER:` line
  and give concise answers with LoRA adapters using single-turn `dr_grpo`,
  continuing from an existing adapter (`--init-adapter` with KL anchoring or
  stacked delta-only DPO), offline and online `simpo`, and a single-load
  `gmlx kld` drift check.
- [`examples/rl/multiturn-env-rlvr.ipynb`](https://github.com/asher/gmlx/blob/main/examples/rl/multiturn-env-rlvr.ipynb):
  teaches a model a 4-turn binary-search game from interactive feedback using
  both an in-process Python environment (`EnvStepInput` and `EnvStepOutput`)
  and a persistent JSONL `--env-cmd` worker, with before/after transcript
  replays and `gmlx kld`.
- [`examples/rl/adapter-types-and-cvec-rl.ipynb`](https://github.com/asher/gmlx/blob/main/examples/rl/adapter-types-and-cvec-rl.ipynb):
  compares disk size, drift, and runtime steering across all four adapter
  types (`lora`, `vera`, `tinylora`, and `cvec`) on the same preference task,
  scores them together with `gmlx kld`, inspects learned vector norms with
  `gmlx cvec inspect`, and trains a control vector with RLVR.
- [`examples/rl/decision-steering-lora.ipynb`](https://github.com/asher/gmlx/blob/main/examples/rl/decision-steering-lora.ipynb):
  trains offline DPO LoRA adapters (`triage` and `autonomy`) for
  `POST /v1/systemone`, compares against 30-shot prompting, evaluates and
  sweeps runtime strength in one model load, and checks drift with
  `gmlx kld`. Targets `Qwen4-35B-A3B-Q8_0` or `Qwen3.5-9B-Q4_K_M` on
  smaller Macs.
- [`examples/rl/metal-kernel-rlvr.ipynb`](https://github.com/asher/gmlx/blob/main/examples/rl/metal-kernel-rlvr.ipynb):
  runs a two-stage post-training pipeline in-process via the top-level `gmlx`
  Python API (`resolve_model`, `validate`, `train_lora`, `train_rl`,
  `eval_rl_model`, and `kld`, matching the CLI flags) over 366 disjoint Apple
  Silicon `mx.fast.metal_kernel` autograd and continuous-speedup optimization
  tasks: Stage 1 on-policy context-distilled RFT (`mask_prompt=True`,
  `keys=("all",)`) with a promotion gate, followed by Stage 2 stacked 3-turn
  `dapo` RLVR (`init_adapter`, `stack_init_adapter=True`, `keys=("all",)`,
  `prompt_order="stratified"`, `best_adapter_out`, `metrics_out`, and an
  isolated `--env-cmd` JSONL worker), locked OOD greedy and 3-seed evaluation,
  live GPU kernel benchmarking, Python retention checks, and drift scoring.
  Targets `Muse-Glimmer-1.5-30B-NVFP4` or a coding-capable 9B+ GGUF.

## Where to go next

- [Preference optimization and SFT continuation](rl-preference.md):
  offline and online DPO and SimPO, plus continuing from `gmlx train`.
- [LoRA adapters](lora.md#use-the-adapter): serving and mixing exported
  GGUF adapters across `gmlx run`, `gmlx chat`, and `gmlx serve`.
- [Control vectors](capture.md#control-vectors): applying, inspecting,
  and serving exported control-vector GGUFs across `gmlx run`, `gmlx
  chat`, `gmlx serve`, and `gmlx kld`.
- [RL reference](rl-reference.md): JSONL schemas, `--reward` and
  `--reward-cmd` protocols, multi-turn `--env` and `--env-cmd`
  environments, algorithm choices, MoE `--expert-lora`, VeRA, TinyLoRA,
  and control vectors (`cvec`), memory knobs, checkpoints, Python API,
  and limitations.
- [CLI reference](cli.md#gmlx-rl): every `gmlx rl` flag and default.
- [Example notebooks](#example-notebooks): runnable walkthroughs under
  [`examples/rl/`](https://github.com/asher/gmlx/blob/main/examples/rl/README.md)
  covering single-turn RLVR, preference optimization, multi-turn
  environments, all four adapter types, decision-steering LoRA, and
  Metal kernel RLVR.
