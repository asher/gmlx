# Reinforcement learning (RLVR)

`gmlx rl` and `gmlx.tune.rl.train_rl` run reinforcement learning with
verifiable rewards (Dr.GRPO, GRPO, and DAPO) directly over a frozen
resident K-quant GGUF base on Apple Silicon. Training produces a standard
GGUF LoRA adapter that loads back into `gmlx serve`, `gmlx run`,
`gmlx chat`, and llama.cpp.

See [CLI reference](cli.md#gmlx-rl) for the full flag table.

## Quickstart

Prepare a JSONL file of prompts with verifier metadata:

```json
{"id": "p1", "messages": [{"role": "user", "content": "What is 6 * 7?"}], "meta": {"answer": "42"}}
{"id": "p2", "prompt": "What is 9 + 15?", "meta": {"answer": "24"}, "split": "eval"}
```

Write a verifier function returning a float reward:

```python
def exact_match(meta, traj):
    return 1.0 if meta["answer"] in traj.answer_text else 0.0
```

Run training and inspect the exported adapter with `gmlx kld`:

```sh
gmlx rl model.gguf --prompts prompts.jsonl --reward verifier.py:exact_match \
    --adapter-out math-rl.gguf --algo dr_grpo --steps 50
gmlx kld model.gguf --adapter math-rl.gguf --text sample.txt
```

## Python API

```python
from gmlx.tune.rl import RLConfig, RolloutTrajectory, train_rl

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

In the Python API, `RLConfig.ckpt_dir` defaults to `None` (no run
checkpoints unless set). In the `gmlx rl` CLI, `--ckpt-dir` defaults to
`./rl-ckpt`; pass `--no-ckpt` to disable checkpoints.

## Input JSONL schema

Each non-empty line in `--prompts` or `--eval-prompts` is a JSON object:

- Chat row: `{"id": "opt", "messages": [{"role": "user", "content": "..."}], "meta": {...}}`
- Prompt row: `{"id": "opt", "prompt": "...", "meta": {...}}` (wrapped as a
  single user message through the chat template unless `--no-chat-template`
  is set)
- Optional `"split": "train" | "eval"` inside `--prompts` routes rows to
  the training or held-out eval list.

With `--no-chat-template`, each row must supply `"prompt"`, and
`"messages"`, `--system-prompt`, and `--thinking` are refused before load.

## Verifiers and `--reward-cmd`

`--reward module:fn` (or `path/to/file.py:fn`) runs in-process with no
kill timeout. Exceptions and non-finite return values follow
`--on-reward-error` (`abort`, `mask`, or `zero`).

`--reward-cmd CMD` spawns one persistent worker subprocess before loading
the model (`shlex.split`, `shell=False`, `stderr=None` so heavy stderr
output cannot deadlock on an unread pipe). Each step sends one JSON line
on stdin and waits up to `--reward-timeout` seconds for one JSON line on
stdout:

```json
{"step": 0, "items": [{"id": "p1", "prompt": "...", "text": "...", "answer_text": "...", "thinking_text": "...", "finish_reason": "stop", "meta": {"answer": "42"}}]}
```

Expected response on stdout:

```json
{"rewards": [1.0], "errors": [null]}
```

Worker crashes, timeouts, malformed JSON, and mismatched `rewards` lengths
always abort cleanly (saving a checkpoint first when checkpoints are
enabled). Per-item `null` or non-finite `rewards` entries and non-null,
non-empty `errors` entries follow `--on-reward-error`.

## Algorithms and sampling

- `dr_grpo` (default): centered group advantage `r_i - mean(r_g)` and
  global denominator `N_kept * max_completion_tokens`.
- `grpo`: std-normalized group advantage and per-sequence length
  normalization `1 / L_i` averaged over `N_kept`.
- `dapo`: std-normalized group advantage (or centered with
  `--no-norm-adv`) and global token denominator `sum(L_i)`.
- Truncated importance sampling (`--tis-cap`, default `2.0`; `0` disables)
  multiplies the policy-gradient term only.
- Asymmetric ratio clipping (`--clip-low 0.2`, `--clip-high 0.28`)
  activates when `--mu-steps` is greater than `1`.
- Optional Schulman k3 KL penalty (`--kl-beta`, default `0.0`) evaluates
  the frozen base policy on matching micro-batches; `0.0` skips the
  reference forward pass.
- Optional token entropy bonus (`--entropy-coef`, default `0.0`) is
  subtracted from the loss.
- `--overlong` handles length-truncated completions: `mask` (default)
  excludes them from group statistics and loss, `soft_penalty` applies a
  linear ramp over `(L_max - buffer, L_max]` across all completions, and
  `keep` leaves them in place.

Training rollouts run strictly at temperature `1.0` with no truncation
(`top_p`, `top_k`, `min_p`, `typical_p`, `top_n_sigma`, `p_less`, logits
processors, and thinking budgets are refused) so recorded rollout
log-probabilities match the sampled distribution. Terminating stop tokens
are retained with `loss_mask = 1` and excluded from detokenized `text`.
Held-out `--eval-prompts` runs greedily at step 0, every `--eval-every`
steps, and at completion.

## Memory preflight and limits

Before training begins, `TrainingSession` prices resident base weights,
LoRA plus AdamW state, the persistent bfloat16 head cache, rollout KV
cache (from a single resolved uniform KV policy), and family-calibrated
training activations against the whole-machine working budget from
`capacity.py` and `kernel_vm.unwired_bytes()`.

Prefill always runs one row at a time during rollouts, and rollout KV is
cleared before each training step so rollout KV and training activations
do not coexist. If the estimated peak exceeds the working budget, preflight
refuses with a GiB breakdown and concrete remedies (`--rollout-batch-size`,
`--max-completion-tokens`, `--micro-batch 1`, `--grad-checkpoint`,
`--kv-bits 8` when supported, `--cache-limit-gb`, or `--force`).

Extrapolation warnings are logged for `--no-grad-checkpoint`,
`--micro-batch` above `2`, total sequence length above `4096`, and
uncalibrated architecture families.

## Checkpoints, resume, and interrupts

When checkpoints are enabled, gmlx writes `trainable.safetensors`,
`optimizer.safetensors`, and `state.json` atomically to `<ckpt-dir>/last`
every `--save-every` steps, on reward aborts, and on graceful stops. A
fresh run refuses a directory that already holds checkpoints unless
`--resume` is passed, and `--resume` verifies the config, prompt list, and
model fingerprint before restoring state.

In `gmlx rl`, the first Ctrl-C finishes the current step, writes the
checkpoint (if enabled), exports the adapter atomically to `--adapter-out`,
and exits with code `130`. A second Ctrl-C aborts immediately.

## Scope and refusals in v1

- Requires resident base weights; over-RAM expert streaming is not
  supported for gradient-based RL.
- Output head keys (`lm_head`, `output.weight`) and tied output embeddings
  cannot be adapted in v1.
- Models whose decoder layers declare `_gmlx_checkpoint_refusal` (such as
  Kimi K3, DeepSeek-V4.1, Inkling 2, Hy4, Hy4-Flash, and NemoChonk) are
  refused unconditionally, including with `--no-grad-checkpoint`.
- LoRA dropout must stay `0.0`.
- `--kv-bits` uses the uniform affine scheme only; unsupported stacks
  either fall back to fp16 with a warning or refuse invalid geometry.
