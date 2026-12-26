# Reinforcement learning examples

Self-contained Jupyter notebooks covering `gmlx rl` and `gmlx.tune.rl`:
single-turn RLVR, preference optimization, adapter continuation and stacking,
multi-turn interactive environments, all four adapter types (`lora`, `vera`,
`tinylora`, `cvec`), and `/v1/systemone` decision-steering LoRA adapters. The
first three notebooks run locally on Apple Silicon with a small GGUF chat model,
and `decision-steering-lora.ipynb` targets `Qwen4-35B-A3B-Q8_0` (or any
smaller local GGUF via `GMLX_MODEL`). None require external dataset downloads.

| Notebook | What it covers |
| --- | --- |
| `rlvr-and-dpo.ipynb` | Teach a checkable `ANSWER:` format on arithmetic and concise replies (`dr_grpo`, `init_adapter`, stacked DPO, `simpo`, `kld`). |
| `multiturn-env-rlvr.ipynb` | Teach a 4-turn binary-search game from interactive feedback (Python env, JSONL `--env-cmd`, `kld`). |
| `adapter-types-and-cvec-rl.ipynb` | Compare size, drift, and steering across `lora`, `vera`, `tinylora`, and `cvec` (DPO, `kld`, RLVR). |
| `decision-steering-lora.ipynb` | Train `/v1/systemone` rank-4 DPO adapters (`triage` and `autonomy`) on 90 de-confounded pairs with validation tracking, 30-shot comparison, strength sweeps, and `kld`. |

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
2 shards) and trains two packs: `triage` (lead positive example, 90
de-confounded training pairs, 12 validation pairs, 48 held-out evals) and
`autonomy` (cautionary safety example, 90 training pairs, 12 validation pairs,
42 held-out evals), comparing zero-shot base, class-interleaved 30-shot
prompting, and each rank-4 adapter. If you ran Quick setup above in this shell
(`export GMLX_MODEL="$PWD/Qwen3-0.6B-Q8_0.gguf"`), override `GMLX_MODEL` before
launching Jupyter. `Qwen3-0.6B-Q8_0` only exercises the workflow and can lose
accuracy on these policies.

#### 128 GB Mac (both packs, about 25 min)

```sh
gmlx pull qwen4-35b-a3b --quant Q8_0 --no-vision --no-drafter
export GMLX_MODEL="qwen4-35b-a3b"
jupyter lab examples/rl/decision-steering-lora.ipynb
```

#### Smaller Mac (16 GB+ RAM, `triage` pack, about 9-10 min)

Running only `triage` cuts runtime roughly in half compared with both packs
on `Qwen3.5-9B-Q4_K_M` (about 19 min):

```sh
gmlx pull qwen3.5-9b --quant Q4_K_M --no-vision
export GMLX_MODEL="qwen3.5-9b"
export GMLX_DECISION_PACKS="triage"
jupyter lab examples/rl/decision-steering-lora.ipynb
```

Optional env vars: `GMLX_DECISION_PACKS` (`triage`, `autonomy`, or
`triage,autonomy`), `GMLX_LR` (default `2e-5`), and `GMLX_WORK_DIR`. See
Section 4 of the notebook for measured results.

See [Reinforcement learning](../../docs/rl.md),
[Preference optimization and SFT continuation](../../docs/rl-preference.md),
and [RL reference](../../docs/rl-reference.md) for the full guides and API
details.
