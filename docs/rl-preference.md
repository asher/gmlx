# Preference optimization and SFT continuation

This guide covers training from `(chosen, rejected)` preference pairs with
`--algo dpo` or `--algo simpo`, and continuing RL or preference training
from an existing LoRA adapter with `--init-adapter`. Start with
[Reinforcement learning](rl.md) for the quickstart and basic terms.

- [Choose offline DPO, SimPO, or online pairs](#choose-offline-dpo-simpo-or-online-pairs)
- [Offline DPO and SimPO](#offline-dpo-and-simpo)
- [Online DPO and SimPO](#online-dpo-and-simpo)
- [Continuing from an SFT adapter](#continuing-from-an-sft-adapter)
- [Reading preference logs and stopping early](#reading-preference-logs-and-stopping-early)
- [Troubleshooting](#troubleshooting)
- [Where to go next](#where-to-go-next)

## Choose offline DPO, SimPO, or online pairs

| Mode | When to choose it | Reference model pass |
|---|---|---|
| Offline `dpo` | You already have fixed `(prompt, chosen, rejected)` pairs and want to stay anchored to a starting model. | Yes (base model, or `--init-adapter`). |
| Offline `simpo` | You have fixed pairs and want faster, reference-free training with length normalization. | No. |
| Online `dpo` or `simpo` | You have prompts and a verifier, and want to pair each group's best and worst live replies. | Yes for `dpo`, no for `simpo`. |

`--kl-beta` and `--entropy-coef` are refused on `dpo` and `simpo` (use
`--dpo-beta` instead). RLVR-only flags `--tis-cap`, `--clip-low`,
`--clip-high`, and `--norm-adv` are unused.

## Offline DPO and SimPO

Each non-empty line in `--dpo-data` is a JSON object with a prompt (or
`messages`), `chosen`, and `rejected`. Add `"split": "eval"` (or pass
`--eval-dpo-data`) to hold out pairs for evaluation:

```sh
cat <<'EOF' > pairs.jsonl
{"prompt": "Explain binary search briefly.", "chosen": "Halve a sorted array until found.", "rejected": "Scan every item one by one."}
{"prompt": "What does HTTP 404 mean?", "chosen": "The server could not find the requested resource.", "rejected": "HTTP is a long story about computers talking across oceans."}
{"prompt": "Name a primary pigment or light color.", "chosen": "Blue.", "rejected": "There are so many shades to discuss that picking just one feels incomplete."}
{"prompt": "Why use an index in SQL?", "chosen": "To speed up lookups on filtered or joined columns.", "rejected": "Indexes make tables look neat and organized for readers."}
{"prompt": "Capital of Japan?", "chosen": "Tokyo.", "rejected": "Many cities exist in Japan.", "split": "eval"}
EOF
```

On thinking models like Qwen3, pass `--thinking off` unless your `chosen`
and `rejected` strings include reasoning tags. Offline mode runs no
rollouts, so `--group-size`, `--rollout-batch-size`,
`--max-completion-tokens`, and `--overlong*` are unused. Offline mode
requires `--temperature 1.0` and disallows `--kv-bits`.

Safe defaults:

- `--learning-rate` defaults to `1e-5` for `dpo` and `simpo` (versus
  `1e-4` for RLVR). Higher rates quickly distort general knowledge on
  small pair sets.
- `--dpo-beta` defaults to `0.1` for `dpo` and `2.0` for `simpo`. Raising
  `--dpo-beta` keeps DPO closer to the reference policy and sharpens the
  chosen-versus-rejected margin on SimPO.
- `--simpo-gamma` defaults to `0.5` (SimPO target margin).
- `--steps` defaults to `1` epoch in offline `--dpo-data` mode
  (`ceil(n_pairs / --prompts-per-step)`, versus `100` for rollout runs).
  For example, `8` pairs at `--prompts-per-step 4` defaults to `2` steps,
  and `200` pairs defaults to `50` steps.

```sh
gmlx rl model.gguf --algo dpo --dpo-data pairs.jsonl \
    --thinking off --ckpt-dir ./ckpt-dpo --adapter-out dpo-lora.gguf

gmlx rl model.gguf --algo simpo --dpo-data pairs.jsonl \
    --thinking off --ckpt-dir ./ckpt-simpo --adapter-out simpo-lora.gguf

gmlx run model.gguf --adapter dpo-lora.gguf --thinking off \
    --prompt "Capital of Japan?"
```

The 4-pair `pairs.jsonl` snippet above is a format and smoke check (`1`
step at default `--prompts-per-step 4`). For a real offline run, prepare
a few hundred to a few thousand diverse pairs and keep training to 1 or 2
epochs. Offline `chosen` and `rejected` strings are tokenized without
appending a stop token. `--dpo-data` cannot be combined with `--prompts`,
`--reward`, or `--reward-cmd`.

Small pair sets overfit fast if you pass extra epochs with `--steps`.
Check real replies with `gmlx run` and drift with `gmlx kld` on a
diverse prose file, and stop as soon as `loss` collapses near zero.

## Online DPO and SimPO

Pass `--prompts` with `--reward` or `--reward-cmd` and `--group-size` of
at least `2`:

```sh
gmlx rl model.gguf --algo dpo --prompts prompts.jsonl \
    --reward verifier.py:exact_int --group-size 4 \
    --max-completion-tokens 192 --thinking off --steps 20 \
    --adapter-out online-dpo.gguf
```

Each step samples completions, scores them, and pairs the highest-scoring
kept reply against the lowest-scoring kept reply in each group that
varies. Online pairs keep the terminating stop token.

## Continuing from an SFT adapter

Pass `--init-adapter path/to/sft.gguf` to start RLVR, DPO, or SimPO from
an existing GGUF LoRA adapter instead of the raw base model:

```sh
gmlx rl model.gguf --prompts prompts.jsonl --reward verifier.py:score \
    --init-adapter sft-lora.gguf --scale 2 --rescale-init-scale \
    --kl-beta 0.02 --adapter-out rl-lora.gguf
```

Important behavior when starting from `gmlx train`:

- `gmlx train` defaults to LoRA scale `20.0`, while a fresh `gmlx rl` run
  defaults to scale `2.0`. By default, `--init-adapter` inherits scale
  `20.0` (including on newly added layers), which makes updates about 10x
  larger and can destabilize training. `gmlx rl` warns whenever the
  effective scale exceeds `4.0`.
- Pass `--scale 2 --rescale-init-scale` to normalize scale to `2.0`
  without changing the starting adapter's outputs, or lower
  `--learning-rate` proportionally.
- On RLVR and DPO, the starting adapter stays frozen in memory as the
  reference policy (`kl=0.0000` at step 0). On SimPO, it only initializes
  trainable weights and skips the reference pass.
- Covered layers keep their rank from `--init-adapter`. Newly targeted
  layers start at zero with the adapter's most common rank when `--rank`
  is omitted. Passing `--rank` is allowed only when it matches every
  covered layer (otherwise omit `--rank`). External GGUF LoRA adapters
  from llama.cpp work too, and merged projection pairs are unpacked
  automatically.
- `--adapter-out` must differ from both `--init-adapter` and the base
  model files.

## Reading preference logs and stopping early

Offline DPO example:

```text
[rl] eval step 0: loss=0.6931 acc=0.0000 margin=0.0000 (0.2s)
[rl] 8 pairs, 2 steps (1 epoch)
[rl] step 0: loss=0.6931 acc=0.000 margin=0.000 eta=4s
```

Online preference example (eval uses the same format as RLVR):

```text
[rl] step 0: reward=0.625 len=118.4 trunc=0.00 novar=0.25 err=0.00 loss=0.4821 acc=0.750 margin=0.812 eta=240s
```

| Field | Meaning |
|---|---|
| `loss` | Preference objective loss. Lower means chosen replies outscore rejected replies by a wider margin. |
| `acc` | Share of pairs (`0` to `1`) whose raw beta-scaled chosen-minus-rejected margin is strictly above `0`. |
| `margin` | Mean raw beta-scaled chosen-minus-rejected margin (before subtracting `--simpo-gamma` on SimPO). |

At step 0 on DPO, the policy matches the frozen reference model, so the
margin is `0.0000`, `acc` is `0.0000` (not strictly positive), and `loss`
is `ln(2) = 0.6931`. SimPO skips the reference pass and scores the base
model directly, so step-0 `acc` and `margin` can be non-zero (equal chosen
and rejected scores give neutral loss near `0.974` at default
`--simpo-gamma 0.5`).

Watch out for saturation: the first time offline `loss` drops below `0.01`,
`gmlx rl` prints a warning. A run can log `loss=0.0000 acc=1.000` while
damaging facts and fluency on normal prompts. Check replies with `gmlx run`,
or rerun with fewer `--steps`.

## Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| `loss=0.0000`, `acc=1.000`, rising `margin` | Overfitting on a small pair set. | Stop early, test normal prompts with `gmlx run`, lower `--steps` or `--learning-rate`. |
| `loss` stuck near `0.693` (DPO) or `0.974` (SimPO), `acc` near `0.50` | Pairs look too similar, `--dpo-beta` is too small, or `--learning-rate` is too low. | Check `chosen` vs `rejected` contrast, adjust `--dpo-beta`, or raise `--learning-rate`. |
| Rank or scale conflict before step 0 | Explicit `--rank`, `--lora-alpha`, `--scale`, or `--rslora` differs from `--init-adapter`. | Omit the conflicting flag, or pass `--rescale-init-scale` to change scale safely. |
| Large drift when continuing from `gmlx train` | Inherited scale `20.0` amplifies every update. | Add `--scale 2 --rescale-init-scale` or lower `--learning-rate` by 10x. |
| Empty or nonsensical replies after offline DPO | Missing `--thinking off` on a thinking model, or too many steps. | Add `--thinking off`, lower `--steps`, and check `gmlx kld` on prose. |

## Where to go next

- [RL reference](rl-reference.md): JSONL schemas, verifier protocols,
  memory preflight, checkpoints, and the Python API.
- [LoRA adapters](lora.md#use-the-adapter): serving and mixing exported
  GGUF adapters across `gmlx run`, `gmlx chat`, and `gmlx serve`.
- [CLI reference](cli.md#gmlx-rl): every `gmlx rl` flag and default.
- [Example notebook](https://github.com/asher/gmlx/blob/main/examples/rl/rlvr-and-dpo.ipynb):
  end-to-end RLVR, `--init-adapter`, DPO, SimPO, and `gmlx kld`.
