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
| `decision-steering-lora.ipynb` | Train `/v1/systemone` DPO decision adapters (`autonomy`, `router`, `triage`) with `lora_rows` dialing and `kld`. |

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
2 shards, 128 GB Mac recommended, from `unsloth/Qwen4-35B-A3B-GGUF`). Pull it
with `gmlx pull` (or export the absolute path to shard 1 if you already have
the files locally). On a smaller Mac, `Qwen3.5-9B-Q4_K_M` (`5.5 GiB`,
`gmlx pull qwen3.5-9b --quant Q4_K_M --no-vision`) reaches higher `p_gold`
(`0.72 -> 0.87`) and one more correct answer (`9/12 -> 10/12`) on `triage` in
about 3.5 minutes. Very small models such as `Qwen3-0.6B-Q8_0` test
the workflow quickly, though they may show small, none, or negative accuracy
changes on these policies:

```sh
gmlx pull qwen4-35b-a3b --quant Q8_0 --no-vision --no-drafter
export GMLX_MODEL="qwen4-35b-a3b"
# optional: subset of packs
export GMLX_DECISION_PACKS="autonomy,triage"
export GMLX_WORK_DIR="$PWD/rl-decisions-work"
jupyter lab examples/rl/decision-steering-lora.ipynb
```

Omit `GMLX_DECISION_PACKS` to train all three packs (`autonomy`, `router`,
`triage`). Set `GMLX_LR` to override the default `2e-5` learning rate.

See [Reinforcement learning](../../docs/rl.md),
[Preference optimization and SFT continuation](../../docs/rl-preference.md),
and [RL reference](../../docs/rl-reference.md) for the full guides and API
details.
