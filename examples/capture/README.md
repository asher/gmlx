# Capture and control-vector examples

Self-contained Jupyter notebooks for activation capture, linear probing,
closed-form LoRA editing, and contrastive control vectors. Each notebook runs
locally on Apple Silicon with a single GGUF chat model and no external dataset
downloads.

| Notebook | What it covers |
| --- | --- |
| `control-vectors.ipynb` | Steer tone and brevity without training weights (`capture`, `cvec make`, `merge`, `kld`, live steering). |
| `concise-thinking-lora.ipynb` | Shorten reasoning traces without gradient descent (closed-form LoRA, `kld`, strength sweep). |
| `false-premise-probe.ipynb` | Find which layers catch false premises rather than wording (matched linear probes, unseen template). |

## Quick setup

Jupyter starts each notebook in the notebook's own folder, so pull a model
and export an absolute path (`$PWD/...`) for `GMLX_MODEL` before launching
JupyterLab.

For `control-vectors.ipynb` (defaults to `Qwen3-0.6B-Q8_0.gguf`, and also
accepts a `gmlx.yaml` model id):

```sh
gmlx pull hf:unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf --to .
export GMLX_MODEL="$PWD/Qwen3-0.6B-Q8_0.gguf"
export GMLX_WORK_DIR="$PWD/cvec-work"
```

For `concise-thinking-lora.ipynb` and `false-premise-probe.ipynb` (default to
`Qwen3-4B-Q8_0.gguf`, require the 4B model, and expect a local `.gguf` file
path rather than a `gmlx.yaml` model id):

```sh
gmlx pull hf:unsloth/Qwen3-4B-GGUF/Qwen3-4B-Q8_0.gguf --to .
export GMLX_MODEL="$PWD/Qwen3-4B-Q8_0.gguf"
export GMLX_WORK_DIR="$PWD/capture-4b-work"
```

Install JupyterLab if it is not already in your environment, then launch it
from the same shell so it inherits `GMLX_MODEL` and `GMLX_WORK_DIR`:

```sh
pip install jupyterlab
jupyter lab examples/capture
```

For the full guide and command reference, see
[Activation capture and steering](../../docs/capture.md) and
[RL notebooks](../rl/README.md).
