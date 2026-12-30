# Preference optimization and SFT continuation

This guide covers training from `(chosen, rejected)` preference pairs with
`--algo dpo` or `--algo simpo`, and continuing RL or preference training
from an existing supervised fine-tuning (SFT, `gmlx train`) LoRA adapter
with `--init-adapter`. Start with [Reinforcement learning](rl.md) for the
quickstart and basic terms.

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
`--clip-high`, and `--norm-adv` are unused. On DPO, the reference pass
reuses the single resident base GGUF in memory rather than loading a second
copy.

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
and `rejected` strings include reasoning tags (otherwise the chat template
opens a thinking tag before your reply). Offline mode runs no rollouts, so
`--group-size`, `--rollout-batch-size`, `--max-completion-tokens`, and
`--overlong*` are unused. Offline mode requires `--temperature 1.0` and
disallows `--kv-bits`.

Safe defaults:

- `--learning-rate` defaults to `1e-5` for `dpo` and `simpo` with
  `--adapter-type lora` (versus `3e-5` for RLVR) and `--adapter-type cvec`
  (also `1e-5` for RLVR). `--adapter-type vera` defaults to `1e-3`, and
  `--adapter-type tinylora` defaults to `3e-3`. Higher rates quickly
  distort general knowledge on small pair sets.
- `--dpo-beta` defaults to `0.1` for `dpo` and `2.0` for `simpo`. Raising
  `--dpo-beta` keeps DPO closer to the reference policy and sharpens the
  chosen-versus-rejected margin on SimPO.
- `--simpo-gamma` defaults to `0.5` (SimPO target margin).
- `--steps` defaults to `1` epoch in offline `--dpo-data` mode
  (`ceil(n_pairs / --prompts-per-step)`, versus `100` for rollout runs).
  For example, `8` pairs at `--prompts-per-step 4` defaults to `2` steps,
  and `200` pairs defaults to `50` steps. Pass `--epochs F` (mutually
  exclusive with `--steps`) to set run length directly in epochs,
  `--prompt-order shuffle` or `--prompt-order stratified --stratify-key
  meta.family` to mix pairs cleanly across batches, and
  `--best-adapter-out best-dpo.gguf` alongside held-out eval pairs to
  save the highest held-out accuracy (ties broken by lower eval loss).

```sh
gmlx rl model.gguf --algo dpo --dpo-data pairs.jsonl \
    --prompt-order shuffle --epochs 2 --best-adapter-out best-dpo.gguf \
    --thinking off --ckpt-dir ./ckpt-dpo --adapter-out dpo-lora.gguf

gmlx rl model.gguf --algo simpo --dpo-data pairs.jsonl \
    --prompt-order shuffle --epochs 2 --best-adapter-out best-simpo.gguf \
    --thinking off --ckpt-dir ./ckpt-simpo --adapter-out simpo-lora.gguf

gmlx run model.gguf --adapter best-dpo.gguf --thinking off \
    --prompt "Capital of Japan?"
```

In the commands on this page, replace `model.gguf` with your local GGUF
path or `gmlx.yaml` model id (such as `Qwen3-0.6B-Q8_0.gguf`). The
4-pair `pairs.jsonl` snippet above is a format and smoke check (`1`
step at default `--prompts-per-step 4`). For a real offline run, prepare
a few hundred to a few thousand diverse pairs and keep training to 1 or 2
epochs. Offline `chosen` and `rejected` strings are tokenized without
appending a stop token. `--dpo-data` cannot be combined with `--prompts`,
`--reward`, or `--reward-cmd`.

Small pair sets overfit fast if you pass extra epochs with `--epochs` or
`--steps`. Check real replies with `gmlx run` and drift with `gmlx kld`
on a diverse prose file, and stop as soon as `loss` collapses near zero.

## Online DPO and SimPO

Pass `--prompts` with `--reward` or `--reward-cmd` and `--group-size` of
at least `2` (reusing `prompts.jsonl` and `verifier.py` from
[Reinforcement learning](rl.md)). Multi-turn environments (`--env` and
`--env-cmd`) support RLVR (`dr_grpo`, `grpo`, `dapo`) and Evolution
Strategies (`es`), not online DPO or SimPO:

```sh
gmlx rl model.gguf --algo dpo --prompts prompts.jsonl \
    --reward verifier.py:exact_int --group-size 4 \
    --max-completion-tokens 192 --thinking off --steps 20 \
    --ckpt-dir ./ckpt-online-dpo --adapter-out online-dpo.gguf
```

Each step samples completions, scores them, and pairs the highest-scoring
kept reply against the lowest-scoring kept reply in each group that
varies. Online pairs keep the terminating stop token.

## Continuing from an SFT adapter

Pass `--init-adapter path/to/sft.gguf` to start RLVR, DPO, or SimPO from
an existing GGUF LoRA adapter instead of the raw base model. You have two
ways to build on that starting adapter:

- Stacked continuation (`--stack-init-adapter`): keeps the starting SFT
  adapter frozen beside a fresh RL LoRA adapter at its own `--rank` and
  `--scale`, so a scale-20 `gmlx train` adapter never needs rescaling and
  you can export either one merged adapter or the RL delta alone
  (`--export-delta-only`). On DPO and on RLVR with `--kl-beta > 0`, the
  frozen SFT adapter also serves as the reference policy. Start here when
  you want an independent RL rank or scale.
- In-place continuation (default): loads the starting weights as trainable
  LoRA factors and updates them directly. Covered layers keep the
  starting adapter's rank and scale unless you pass `--scale 2
  --rescale-init-scale`.

In-place RLVR example (using similar smoke-run settings to
[Reinforcement learning](rl.md)):

```sh
gmlx rl model.gguf --prompts prompts.jsonl --reward verifier.py:exact_int \
    --init-adapter sft-lora.gguf --scale 2 --rescale-init-scale \
    --kl-beta 0.02 --steps 4 --prompts-per-step 2 --group-size 4 \
    --max-completion-tokens 192 --thinking off \
    --ckpt-dir ./ckpt-rl-cont --adapter-out rl-lora.gguf
```

For offline DPO from an SFT adapter, omit `--kl-beta` (which is refused on
`dpo` and `simpo`):

```sh
gmlx rl model.gguf --algo dpo --dpo-data pairs.jsonl \
    --init-adapter sft-lora.gguf --scale 2 --rescale-init-scale \
    --thinking off --ckpt-dir ./ckpt-dpo-cont --adapter-out dpo-cont.gguf
```

Important behavior when starting from `gmlx train` (see
[Adapter and LoRA](glossary.md#adapter-and-lora) for how `rank`, `alpha`,
and `scale` shape each layer update):

- `gmlx train` defaults to LoRA scale `20.0`, while a fresh `gmlx rl` run
  defaults to scale `2.0`. By default, `--init-adapter` inherits scale
  `20.0` (including on newly added layers), which makes updates about 10x
  larger and can destabilize training. `gmlx rl` warns whenever the
  effective scale exceeds `4.0`.
- Pass `--scale 2 --rescale-init-scale` to normalize scale to `2.0`
  without changing the starting adapter's outputs, use
  `--stack-init-adapter` to train fresh RL factors at scale `2.0`, lower
  `--learning-rate` proportionally, or train the SFT adapter at
  `--scale 2` directly.
- On DPO, and on RLVR when `--kl-beta` is above `0`, the starting adapter
  stays frozen in memory as the reference policy (`kl=0.0000` at step 0
  on RLVR, `loss=0.6931` at step 0 on DPO). On RLVR with default
  `--kl-beta 0`, the reference pass is skipped. On SimPO,
  `--init-adapter` only initializes trainable weights and skips the
  reference pass.
- Covered layers keep their rank from `--init-adapter`. Newly targeted
  layers start at zero with the adapter's most common rank when `--rank`
  is omitted. Passing `--rank` is allowed only when it matches every
  covered layer (otherwise omit `--rank`). `gmlx train` adapts all dense
  projections in the top `8` layers by default while `gmlx rl` targets all
  layers and the 7 standard attention and MLP keys. Pass `--keys all`
  (and matching `--num-layers`) in both `gmlx train` and `gmlx rl` when
  you want both stages to cover every adaptable dense projection on any
  architecture, including models with extra projections such as Muse
  Glimmer's `self_attn.gate_proj`. External GGUF LoRA adapters from
  llama.cpp work too, and merged projection pairs are unpacked
  automatically.
- Match `--thinking` and `--reasoning-effort` between `gmlx train` (with
  `--mask-prompt` when required by the chat template) and `gmlx rl` so
  both stages train on the same template mode. Check supported thinking
  modes and effort levels first with
  `gmlx validate model.gguf --json | jq '.template_controls'`.
- `--adapter-out` and `--best-adapter-out` (plus any `--save-adapter-every`
  snapshot paths) must differ from `--init-adapter` and the base model
  files.

### Stacking instead of editing

By default, `--init-adapter` initializes the trainable LoRA weights and
updates them in place, so every covered layer keeps the starting
adapter's rank and scale (unless `--rescale-init-scale` is set). Pass
`--stack-init-adapter` to hold the starting adapter frozen beside a
fresh trainable RL LoRA adapter at its own `--rank` and `--scale` (or
`--lora-alpha` and `--rslora`):

```sh
gmlx rl model.gguf --algo dpo --dpo-data pairs.jsonl \
    --init-adapter sft-lora.gguf --stack-init-adapter \
    --rank 4 --scale 2 --thinking off \
    --ckpt-dir ./ckpt-dpo-stack --adapter-out combined-lora.gguf
```

When to use `--stack-init-adapter`:

- You want a different rank or scale for the RL stage without rescaling
  or modifying the SFT adapter's weights (for example, keeping a
  scale-20 `gmlx train` adapter untouched while training a fresh rank-4,
  scale-2 RL adapter on top).
- You want to export only the RL delta with `--export-delta-only` so you
  can compose the SFT and RL adapters separately at serve time. A
  delta-only file is not meant to be used alone. Load it alongside the
  starting adapter:

```sh
gmlx rl model.gguf --algo dpo --dpo-data pairs.jsonl \
    --init-adapter sft-lora.gguf --stack-init-adapter \
    --export-delta-only --rank 4 --scale 2 --thinking off \
    --ckpt-dir ./ckpt-dpo-delta --adapter-out delta.gguf
gmlx run model.gguf --adapter sft-lora.gguf --adapter delta.gguf \
    --thinking off --prompt "Capital of Japan?"
```

- Your starting adapter includes `token_embd` LoRA pairs (on models with
  untied output weights). Standard in-place continuation refuses
  `token_embd`, while `--stack-init-adapter --export-delta-only` holds
  the `token_embd` adapter frozen during rollouts and training and
  exports only the dense and expert RL layers (load both adapters
  together with repeated `--adapter` flags as shown above).

Without `--export-delta-only`, saving merges each layer's frozen SFT
factors and trainable RL factors into one rank-concatenated GGUF LoRA
pair (`r_sft + r_rl`), so the exported file loads in `gmlx run`,
`gmlx serve`, and llama.cpp as a single standard adapter.
`--stack-init-adapter` cannot be combined with `--rescale-init-scale`.

## Reading preference logs and stopping early

Offline DPO example (for an 8-pair dataset at default `--prompts-per-step 4`):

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
is `ln(2) = 0.6931`. A healthy finished DPO run drops well below `0.6931`
with positive held-out `margin` while stopping before training `loss`
collapses below `0.01`. Judge readiness by held-out task checks and
`gmlx kld` rather than a single loss band. SimPO skips the reference pass
and scores the base model directly, so step-0 `acc` and `margin` can be
non-zero (equal chosen and rejected scores give neutral loss near `0.974`
at default `--simpo-gamma 0.5`).

Watch out for saturation: the first time offline `loss` drops below `0.01`,
`gmlx rl` prints a warning. A run can log `loss=0.0000 acc=1.000` while
damaging facts and fluency on normal prompts. Check replies with `gmlx run`,
serve `--best-adapter-out`, or rerun with fewer `--epochs` or `--steps`.

## Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| `loss=0.0000`, `acc=1.000`, rising `margin` | Overfitting on a small pair set. | Stop early, use `--best-adapter-out`, test normal prompts with `gmlx run`, lower `--epochs`/`--steps` or `--learning-rate`. |
| `loss` stuck near `0.693` (DPO) or `0.974` (SimPO), `acc` near `0.00` or `0.50` | Pairs look too similar, `--dpo-beta` is too small, or `--learning-rate` is too low. | Check `chosen` vs `rejected` contrast, adjust `--dpo-beta`, or raise `--learning-rate`. |
| Online DPO/SimPO logs `novar=1.00` and `loss=0.0000` | Every kept reply in each group got the same score, leaving no preference pairs. | Use harder prompts, add partial credit, raise `--group-size`, or fix truncation. |
| Rank or scale conflict before step 0 | Explicit `--rank`, `--lora-alpha`, `--scale`, or `--rslora` differs from `--init-adapter`. | Omit the conflicting flag, or pass `--rescale-init-scale` to change scale safely. |
| Large drift when continuing from `gmlx train` | Inherited scale `20.0` amplifies every update. | Add `--scale 2 --rescale-init-scale` or lower `--learning-rate` by 10x. |
| Empty or nonsensical replies after offline DPO | Missing `--thinking off` on a thinking model, or too many steps. | Add `--thinking off`, lower `--steps`, and check `gmlx kld` on prose. |

## Where to go next

- [RL reference](rl-reference.md): JSONL schemas, verifier and multi-turn
  environment protocols, adapter types (`lora`, `vera`, `tinylora`,
  `cvec`), memory preflight, checkpoints, and the Python API.
- [LoRA adapters](lora.md#use-the-adapter): serving and mixing exported
  GGUF adapters across `gmlx run`, `gmlx chat`, and `gmlx serve`.
- [Control vectors](capture.md#control-vectors): applying, inspecting,
  and serving exported control-vector GGUFs.
- [CLI reference](cli.md#gmlx-rl): every `gmlx rl` flag and default.
- [`examples/rl/rlvr-and-dpo.ipynb`](https://github.com/asher/gmlx/blob/main/examples/rl/rlvr-and-dpo.ipynb):
  teach a model to end arithmetic replies with a checkable `ANSWER:` line
  and give concise answers with LoRA adapters using RLVR, `--init-adapter`,
  `--stack-init-adapter`, stacked delta-only DPO, offline and online SimPO,
  and `gmlx kld`.
- [`examples/rl/adapter-types-and-cvec-rl.ipynb`](https://github.com/asher/gmlx/blob/main/examples/rl/adapter-types-and-cvec-rl.ipynb):
  compare disk size, drift, and runtime steering across `lora`, `vera`,
  `tinylora`, and `cvec` on the same preference task, plus RLVR
  control-vector steering.
- [`examples/rl/decision-steering-lora.ipynb`](https://github.com/asher/gmlx/blob/main/examples/rl/decision-steering-lora.ipynb):
  train two offline DPO decision-steering LoRA adapters for
  `POST /v1/systemone` option-letter prompts (`triage` and `autonomy`),
  compare against 30-shot prompting, sweep runtime strength, and check drift
  with `gmlx kld`.
