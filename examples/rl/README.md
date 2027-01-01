# Reinforcement learning examples

Self-contained Jupyter notebooks covering `gmlx rl` and `gmlx.tune.rl`:
single-turn RLVR, preference optimization, adapter continuation and stacking,
multi-turn interactive environments, all four adapter types (`lora`, `vera`,
`tinylora`, `cvec`), `/v1/systemone` decision-steering LoRA adapters, and
multi-turn RLVR for Apple Silicon Metal kernels. The first three notebooks
run locally on Apple Silicon with a small GGUF chat model.
`decision-steering-lora.ipynb` targets `Qwen4-35B-A3B-Q8_0` and
`metal-kernel-rlvr.ipynb` targets `Muse-Glimmer-1.5-30B-NVFP4` (or any
smaller coding-capable local GGUF via `GMLX_MODEL`). None require external
dataset downloads.

| Notebook | What it covers |
| --- | --- |
| `rlvr-and-dpo.ipynb` | Teach a checkable `ANSWER:` format on arithmetic and concise replies (`dr_grpo`, `init_adapter`, stacked DPO, `simpo`, `kld`). |
| `multiturn-env-rlvr.ipynb` | Teach a 4-turn binary-search game from interactive feedback (Python env, JSONL `--env-cmd`, `kld`). |
| `adapter-types-and-cvec-rl.ipynb` | Compare size, drift, and steering across `lora`, `vera`, `tinylora`, and `cvec` (DPO, `kld`, RLVR). |
| `decision-steering-lora.ipynb` | Train `/v1/systemone` rank-4 DPO adapters (`triage` and `autonomy`) on 90 balanced pairs with validation tracking, 30-shot comparison, strength sweeps, and `kld`. |
| `metal-kernel-rlvr.ipynb` | Train stacked LoRA via Stage 1 RFT (`gmlx train --mask-prompt --keys all`) and Stage 2 3-turn `dapo` RLVR (`--prompt-order stratified`, `--env-cmd`). |

## Quick setup

Jupyter starts each notebook in the notebook's own folder, so pull a model
and export an absolute path (`$PWD/...`) for `GMLX_MODEL` (or point it at a
`gmlx.yaml` model id) before launching JupyterLab:

```sh
gmlx pull hf:unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf --to .
export GMLX_MODEL="$PWD/Qwen3-0.6B-Q8_0.gguf"
export GMLX_WORK_DIR="$PWD/rl-work"
```

Install JupyterLab if it is not already in your environment, then launch it
from the same shell so it inherits `GMLX_MODEL` and `GMLX_WORK_DIR`:

```sh
pip install jupyterlab
jupyter lab examples/rl
```

### Decision-steering setup (`decision-steering-lora.ipynb`)

`decision-steering-lora.ipynb` defaults to `Qwen4-35B-A3B-Q8_0` (`55.9 GiB`,
2 shards) and trains two packs: `triage` (lead positive example, 90 balanced
training pairs, 12 validation pairs, 48 held-out evals) and `autonomy`
(cautionary safety example, 90 training pairs, 12 validation pairs,
42 held-out evals), comparing zero-shot base, class-interleaved 30-shot
prompting, and each rank-4 adapter. If you ran Quick setup above in this shell
(`export GMLX_MODEL="$PWD/Qwen3-0.6B-Q8_0.gguf"`), override `GMLX_MODEL` before
launching Jupyter. `Qwen3-0.6B-Q8_0` only exercises the workflow and can lose
accuracy on these policies.

#### 128 GB Mac (both packs, about 22 min)

```sh
gmlx pull qwen4-35b-a3b --quant Q8_0 --no-vision --no-drafter
export GMLX_MODEL="qwen4-35b-a3b"
jupyter lab examples/rl/decision-steering-lora.ipynb
```

#### Smaller Mac (16 GB+ RAM, `triage` pack, about 8-9 min)

Running only `triage` cuts runtime roughly in half compared with both packs
on `Qwen3.5-9B-Q4_K_M` (about 16 min):

```sh
gmlx pull qwen3.5-9b --quant Q4_K_M --no-vision
export GMLX_MODEL="qwen3.5-9b"
export GMLX_DECISION_PACKS="triage"
jupyter lab examples/rl/decision-steering-lora.ipynb
```

Optional env vars: `GMLX_DECISION_PACKS` (`triage`, `autonomy`, or
`triage,autonomy`), `GMLX_LR` (default `2e-5`), and `GMLX_WORK_DIR`. See
Section 4 of the notebook for measured results.

### Metal kernel RLVR setup (`metal-kernel-rlvr.ipynb`)

`metal-kernel-rlvr.ipynb` uses the sidecar `examples/rl/metal_rlvr/` verifier,
on-policy RFT collector, and JSONL environment worker to run a two-stage
post-training pipeline over 366 disjoint Apple Silicon `mx.fast.metal_kernel`
tasks across two pillars (183 custom Metal autograd `.vjp` tasks and 183
continuous-speedup Metal optimization tasks):

1. Stage 1 on-policy context-distilled RFT (`gmlx.train_lora`, matching
   `gmlx train --mask-prompt --keys all --scale 2.0 --lr-schedule cosine
   --grad-clip 1.0 --max-seq-length 6144 --grad-checkpoint`) on verified
   1-turn passes, 2-turn verifier-feedback repairs, and on-policy Python and
   prose replay collected from `sft_train` (140 tasks), checked by a promotion
   gate on `dev` (10), `retention` (20), and `gmlx.kld`.
2. Stage 2 stacked multi-turn `dapo` RLVR (`gmlx.train_rl`, matching
   `gmlx rl --init-adapter ... --stack-init-adapter --keys all --prompt-order
   stratified --stratify-key meta.family --epochs 1 --kl-beta 0.02
   --max-turns 3 --best-adapter-out ... --metrics-out ... --env-cmd ...`)
   over `rl_train` (180 tasks, 45 steps per epoch), evaluated via
   `gmlx.eval_rl_model` (`--eval-only`) on locked `dev` (10), locked
   `test_ood` (36, greedy and 3-seed sampled), `retention` (20), and
   `gmlx.kld`.

If you ran Quick setup above in this shell
(`export GMLX_MODEL="$PWD/Qwen3-0.6B-Q8_0.gguf"`), override `GMLX_MODEL`
before launching Jupyter. `0.6B` only exercises the mechanics.

#### 64 GB+ Mac (`Muse-Glimmer-1.5-30B-NVFP4`, 15.2 GiB)

On M5 Ultra, `quick` runs a 24-task Stage 1 smoke collection plus 12 Stage 2
RLVR steps (about 4 to 5 h total including greedy before/after evals), while
`full` runs the full 140-task Stage 1 collection, 1 full epoch (45 steps,
zero prompt repeats) of Stage 2 RLVR, and paired greedy plus 3-seed
`test_ood` evaluation (about 21 h total on M5 Ultra, suitable for an
overnight run with checkpointing enabled):

```sh
gmlx pull hf:unsloth/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-NVFP4.gguf --to .
export GMLX_MODEL="$PWD/Muse-Glimmer-1.5-30B-NVFP4.gguf"
export GMLX_RL_MODE="quick"
jupyter lab examples/rl/metal-kernel-rlvr.ipynb
```

#### Smaller Mac (24 GB+ RAM)

```sh
gmlx pull qwen3.5-9b --quant Q4_K_M --no-vision
export GMLX_MODEL="qwen3.5-9b"
export GMLX_RL_MODE="quick"
jupyter lab examples/rl/metal-kernel-rlvr.ipynb
```

Optional env vars: `GMLX_RL_MODE` (`quick` or `full`, default `quick`),
`GMLX_RL_STEPS` (override Stage 2 RLVR steps, defaulting to `12` in `quick`
or `--epochs 1` = 45 steps in `full`), `GMLX_RFT_LIMIT` (cap `sft_train`
tasks in `quick` mode, default `24`), `GMLX_EVAL_SEEDS` (`1` greedy only or
`3` for paired 3-seed `test_ood`), `GMLX_RANK` (default `16`),
`GMLX_REASONING_EFFORT` (default `low` when supported by `gmlx validate
--json` `template_controls`), and `GMLX_WORK_DIR`.

See [Reinforcement learning](../../docs/rl.md),
[Preference optimization and SFT continuation](../../docs/rl-preference.md),
and [RL reference](../../docs/rl-reference.md) for the full guides and API
details.
