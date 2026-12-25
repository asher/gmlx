# Reinforcement learning examples

Self-contained Jupyter notebooks covering `gmlx rl` and `gmlx.tune.rl`:
single-turn RLVR, preference optimization, adapter continuation and stacking,
multi-turn interactive environments, and all four adapter types (`lora`,
`vera`, `tinylora`, `cvec`). Each notebook runs locally on Apple Silicon with a
small GGUF chat model and no external dataset downloads.

| Notebook | What it covers |
| --- | --- |
| `rlvr-and-dpo.ipynb` | Teach a checkable `ANSWER:` format on arithmetic and concise replies (`dr_grpo`, `init_adapter`, stacked DPO, `simpo`, `kld`). |
| `multiturn-env-rlvr.ipynb` | Teach a 4-turn binary-search game from interactive feedback (Python env, JSONL `--env-cmd`, `kld`). |
| `adapter-types-and-cvec-rl.ipynb` | Compare size, drift, and steering across `lora`, `vera`, `tinylora`, and `cvec` (DPO, `kld`, RLVR). |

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

See [Reinforcement learning](../../docs/rl.md),
[Preference optimization and SFT continuation](../../docs/rl-preference.md),
and [RL reference](../../docs/rl-reference.md) for the full guides and API
details.
