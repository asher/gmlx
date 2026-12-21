# Reinforcement learning

`gmlx rl` trains a LoRA adapter on a frozen GGUF model and exports a
standard GGUF adapter for `gmlx run`, `gmlx chat`, `gmlx serve`, and
llama.cpp. Use it when you can check answers in code, or when you want to
steer replies toward chosen answers over rejected ones.

- [Choose a training command](#choose-a-training-command)
- [Key terms](#key-terms)
- [A ten-minute smoke run](#a-ten-minute-smoke-run)
- [Time and memory](#time-and-memory)
- [Reading the log and when to stop](#reading-the-log-and-when-to-stop)
- [Troubleshooting](#troubleshooting)
- [Where to go next](#where-to-go-next)

## Choose a training command

| Command | Best for | What you supply |
|---|---|---|
| [`gmlx train`](lora.md) | Imitating a style, format, or target answers you already have. | Conversations, prompt-completion pairs, or plain text. |
| [`gmlx distill`](distill.md) | Teaching a smaller student model from a larger teacher model. | A document, prompts, and a teacher GGUF. |
| `gmlx rl` | Verifiable tasks (math, code tests, strict formats) or preference tuning. | Prompts plus a checker, or chosen/rejected reply pairs. |

If you already trained a starter adapter with `gmlx train`, pass it to
`gmlx rl` with `--init-adapter` as described in
[Preference optimization and SFT continuation](rl-preference.md).

## Key terms

Short definitions also live in the [glossary](glossary.md):

- RLVR: reinforcement learning with verifiable rewards. The model tries
  each prompt several times, a checker scores each try, and training
  pushes future replies toward higher scores.
- Verifier: the checker function (`--reward`) or external worker program
  (`--reward-cmd`) that scores each reply.
- SFT: supervised fine-tuning, training on target answers directly with
  `gmlx train`.
- Dr.GRPO and GRPO: group-based RL algorithms that compare several replies
  to the same prompt and reward the better ones.
- DPO and SimPO: preference algorithms that push chosen replies above
  rejected ones.
- KL divergence: how far the adapted model's next-token probabilities have
  moved from a reference model. Lower means closer to the starting model.

## A ten-minute smoke run

This smoke run trains Qwen3-0.6B on multi-step arithmetic with
`--thinking off` so replies stay short and include a mix of right and
wrong answers. Run it in an empty folder:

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

Write an exact-match checker in `verifier.py`:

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

Create a multi-paragraph prose file (`sample.txt`) for checking drift
with `gmlx kld`. Avoid repeating one sentence, because repeated text hides
drift:

```sh
python3 - <<'EOF'
paras = [
    "Harbor pilots learn the tide tables before they memorize buoy colors, because a narrow channel changes depth faster than a printed chart can show.",
    "During dry winters the reservoir drops below the old stone bridge, exposing wheel ruts left by supply wagons before the dam was finished.",
    "Library archivists photograph fragile ledger pages under raking light so faded pencil annotations remain readable without pressing the binding flat.",
    "Alpine weather stations measure rime ice accumulation alongside wind speed, since frozen cups cause standard anemometers to underreport gusts.",
    "Orchard growers prune pear trees after the hardest freeze passes, opening the canopy so summer air moves freely and leaves dry before dusk.",
    "Bridge inspectors tap riveted steel plates with a light hammer and listen for dull rings that signal hidden rust between overlapping seams.",
]
text = "\n\n".join(paras * 10) + "\n"
open("sample.txt", "w", encoding="utf-8").write(text)
EOF
```

Run four short RLVR steps, test a prompt, and measure KL drift against the
base model:

```sh
gmlx rl Qwen3-0.6B-Q8_0.gguf --prompts prompts.jsonl \
    --reward verifier.py:exact_int --adapter-out math-rl.gguf \
    --algo dr_grpo --steps 4 --prompts-per-step 2 --group-size 4 \
    --max-completion-tokens 192 --temperature 0.9 --thinking off
gmlx run Qwen3-0.6B-Q8_0.gguf --adapter math-rl.gguf \
    --prompt "Compute 283 * 19. End with 'ANSWER: <int>'."
gmlx kld Qwen3-0.6B-Q8_0.gguf --adapter math-rl.gguf --text sample.txt
```

What passing looks like:

- `novar` is below `1.00` on at least one step, meaning the replies varied
  and training computed a non-zero update (`loss` is non-zero).
- `trunc` stays low (`0.00` or near it) and `err` is `0.00`.
- `gmlx rl` prints `[gmlx] wrote ...-module LoRA adapter -> math-rl.gguf`
  and `gmlx kld` completes on `sample.txt` with a small positive drift.

Rerunning the same command refuses the existing `./rl-ckpt` folder once
at least one step finished. Pass `--resume`, `--no-ckpt`, or a new
`--ckpt-dir` for a fresh run. If a verifier bug stops step 0, no
checkpoint is saved, so you can fix `verifier.py` and rerun directly.

## Time and memory

`gmlx rl` keeps base weights resident in memory and refuses to start if
estimated peak memory exceeds free GPU working memory.

- Small models (`0.6B` to `1B` at `Q8_0`): run comfortably on any Apple
  Silicon Mac. Short 4-step smoke runs finish in under a minute on recent
  chips.
- Medium models (`4B` to `9B` at `Q4_K_M` or `Q8_0`): expect a few seconds
  to tens of seconds per step depending on `--prompts-per-step`,
  `--group-size`, and `--max-completion-tokens`.
- Larger models: lower `--rollout-batch-size`, enable `--kv-bits 8` (for
  rollouts), keep `--micro-batch 1`, or lower `--num-layers`.

## Reading the log and when to stop

`gmlx rl` flushes every line right away so redirected logs show live
progress:

```text
[rl] eval step 0: reward=0.2500 len=92.0 trunc=0.00 err=0.00 (1.8s)
[rl] step 0: reward=0.312 len=104.5 trunc=0.00 novar=0.25 err=0.00 loss=0.0412 kl=0.0000 gap=0.2214 eta=48s
```

| Field | Meaning |
|---|---|
| `reward` | Mean checker score across valid replies (RLVR and online DPO/SimPO). |
| `len` | Mean reply length in tokens (RLVR and online DPO/SimPO). |
| `trunc` | Share of replies cut at `--max-completion-tokens`. |
| `novar` | Share of prompt groups whose kept replies all got the same score. |
| `err` | Share of replies where the checker failed. |
| `loss` | Policy update loss (or preference loss on DPO and SimPO). |
| `kl` | Mean KL divergence from the reference model (`0.0` when `--kl-beta 0`). |
| `gap` | Largest rollout-vs-learner log-probability difference in the step. |
| `eta` | Estimated wall time left, including upcoming evals. |

Values of `gap` around `0.2` to `0.5` are normal on quantized runs and are
bounded by `--tis-cap`. Stop early with Ctrl-C once held-out `eval` stops
improving. Pressing Ctrl-C once finishes the current step, writes a
checkpoint if enabled, exports the adapter (if at least one step
finished), and exits with code `130`.

## Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| `novar=1.00` and `loss=0.0000` | Every reply in each group got the same score. | Use harder or more varied prompts, or raise `--group-size`. |
| High `trunc`, or `all_truncated_step=1` | Replies hit `--max-completion-tokens` (common when thinking is on). | Pass `--thinking off` or raise `--max-completion-tokens`. |
| `err` above `0.00` | Your verifier raised an error or returned invalid output. | Read the logged traceback or run without `--on-reward-error zero`. |
| Preference `loss=0.0000`, `acc=1.000`, rising `margin` | Offline DPO or SimPO overfit the pair set. | Stop immediately and read replies with `gmlx run`. Lower `--steps` or `--learning-rate`. |
| Eval drops while train score rises | Overfitting to a small prompt or pair set. | Add more training rows, stop earlier, or lower `--learning-rate`. |
| `kl` climbs and replies turn repetitive | Updates moved too far from the starting model. | Set `--kl-beta 0.01` to `0.04` or lower `--learning-rate`. |
| High drift right after `--init-adapter` | Inherited `gmlx train` LoRA scale (`20.0`) is much higher than `2.0`. | Pass `--scale 2 --rescale-init-scale` or lower `--learning-rate`. |
| `rollout_learner_gap` warning | Gap jumped above 5x the step-0 baseline and `0.05`. | Keep `--tis-cap 2.0` or retry without `--kv-bits`. |

## Where to go next

- [Preference optimization and SFT continuation](rl-preference.md):
  offline and online DPO and SimPO, plus continuing from `gmlx train`.
- [RL reference](rl-reference.md): JSONL schemas, `--reward` and
  `--reward-cmd` protocols, algorithm choices, memory knobs, checkpoints,
  Python API, and limitations.
- [CLI reference](cli.md#gmlx-rl): every `gmlx rl` flag and default.
- [Example notebook](https://github.com/asher/gmlx/blob/main/examples/rl/rlvr-and-dpo.ipynb):
  end-to-end RLVR, `--init-adapter`, DPO, SimPO, and `gmlx kld`.
