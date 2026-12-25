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

Pull a small chat model or point `GMLX_MODEL` at a local `.gguf` path (or a
`gmlx.yaml` model id for `control-vectors.ipynb`):

```sh
gmlx pull hf:unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf --to .
export GMLX_MODEL=Qwen3-0.6B-Q8_0.gguf
export GMLX_WORK_DIR=./cvec-work
```

`control-vectors.ipynb` defaults to `Qwen3-0.6B-Q8_0.gguf`.
`concise-thinking-lora.ipynb` and `false-premise-probe.ipynb` default to
`Qwen3-4B-Q8_0.gguf` and expect a local `.gguf` file path in `GMLX_MODEL`.
For the full guide and command reference, see
[Activation capture and steering](../../docs/capture.md) and
[RL notebooks](../rl/README.md).
