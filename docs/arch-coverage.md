# Supported architectures

gmlx maps 57 GGUF architectures to model types, and all 57 of them load
end-to-end with no `hf_source`. `scripts/check-coverage.py` generates this page
from the architecture table and the mlx-lm that gmlx carries, so do not edit it
by hand.

A GGUF loads when gmlx maps its `general.architecture` to a model type, the
backend has a model class for that type, and a config synthesizer exists for
the architecture. The backend is the mlx-lm that gmlx carries for most
architectures, the mlx-vlm it carries for a few, and gmlx itself for the
encoder embedders.

The caveat column names the limit a user is most likely to hit, and an empty
cell means none is known. Each mapped GGUF architecture has one row, with its
family, backend and caveat:

| GGUF arch | Family | Backend | Caveat |
|-----------|--------|---------|--------|
| `beam` | beam | mlx-lm | Speculative decoding is not available: the DFlash2 drafter ships only as safetensors. |
| `deepseek2` | deepseek | mlx-lm | DeepSeek-V2, with softmax gating, is not supported. |
| `deepseek4` | deepseek | mlx-lm | The GGUF is not a llama.cpp conversion. |
| `deepseek41` | deepseek | mlx-lm | Drafts with DSpark (`--draft-gguf`). An engram table too large for one GPU buffer, or of a model that fits the budget without it, is read from the file. |
| `diffusion-gemma` | gemma | mlx-vlm |  |
| `ernie4_5-moe` | ernie | mlx-lm |  |
| `falcon-h1` | falcon | mlx-lm |  |
| `flint` | flint | mlx-lm | The GGUF has no MTP head, so speculative decoding is not available. `--kv-bits` has no effect, and the KV cache stays fp16. |
| `gemma` | gemma | mlx-lm |  |
| `gemma-embedding` | gemma | gmlx |  |
| `gemma-embedding2` | gemma | gmlx |  |
| `gemma2` | gemma | mlx-lm | Pass hf_source for 27B. Output matches llama.cpp only up to 4096 tokens, the size of the model's sliding attention window. |
| `gemma3` | gemma | mlx-lm | Pass hf_source for 27B. |
| `gemma3n` | gemma | mlx-lm |  |
| `gemma4` | gemma | mlx-lm |  |
| `glm-dsa` | deepseek | mlx-lm |  |
| `glm4` | glm | mlx-lm |  |
| `glm4moe` | glm | mlx-lm |  |
| `glm5-next` | glm | mlx-lm | The hybrid cache cannot go back in place, so after `/retry` or `/undo`, chat reads the earlier conversation again with the next message. |
| `glm5next` | glm | mlx-lm | The earlier name of `glm5-next`, which the first GLM-5.3-Flash uploads carry. Both load the same way. |
| `gpt-oss` | gpt-oss | mlx-lm |  |
| `granite` | granite | mlx-lm |  |
| `granitehybrid` | granite | mlx-lm |  |
| `graniteswitch` | granite | mlx-lm | The GGUF has no MTP head, so speculative decoding is not available. |
| `hunyuan-moe` | hunyuan | mlx-lm |  |
| `hy_v3` | hunyuan | mlx-lm | Early GGUFs whose arch is hy-v3 with a dash are not mapped. Reconvert them. |
| `hy_v4` | hunyuan | mlx-lm | Drafts with DFly2 (arch hy_v4_dfly2) beside it or from `--draft-gguf`, one sequence at a time. `--kv-bits` has no effect. STQ1_0 needs mlx-kquant 0.5.15. |
| `hy_v4_flash` | hunyuan | mlx-lm | Drafts with MTP or DFly2; batched rows decode without it. Holds its engram table if the model fits its memory budget. Ignores `--kv-bits`; refuses rope options. |
| `hyv4` | hunyuan | mlx-lm | Drafts with DFly2 (arch hy_v4_dfly2) beside it or from `--draft-gguf`. `--kv-bits` has no effect, and the KV cache stays fp16. |
| `inkling2` | inkling | mlx-lm | The hybrid cache cannot rewind, so after `/retry` or `/undo` chat reads the earlier conversation again with the next message. `--kv-bits` has no effect. |
| `inkling2_loop` | inkling | mlx-lm | The hybrid cache cannot rewind, so after `/retry` or `/undo` chat reads the earlier conversation again with the next message. `--kv-bits` has no effect. |
| `k2-horizon` | k2-horizon | mlx-lm | The GGUF has no MTP head, so speculative decoding is not available. |
| `kimi-k3` | kimi | mlx-lm | The hybrid cache cannot go back in place, so after `/retry` or `/undo`, chat reads the earlier conversation again with the next message. |
| `lfm3` | lfm | mlx-lm | No MTP head. The hybrid cache cannot go back in place, so `/retry` and `/undo` read the conversation again. d1 files answer `/v1/systemone` only. |
| `llama` | llama | mlx-lm |  |
| `minimax-m2` | minimax | mlx-lm |  |
| `minimax-m3` | minimax_m3 | mlx-lm | Without indexer tensors or an indexer sidecar file, a GGUF runs dense. Its output is exact to 2048 tokens and degrades beyond that. |
| `mistral3` | llama | mlx-lm |  |
| `muse-glimmer` | muse | mlx-lm |  |
| `muse-spark` | muse | mlx-lm | The GGUF has no MTP head, so speculative decoding is not available. |
| `nemochonk` | nemochonk | mlx-lm | Drafts from the file's MTP head or a companion GGUF. Hybrid cache cannot rewind, so `/retry` and `/undo` re-read earlier turns. `--kv-bits` has no effect. |
| `nemotron_h_moe` | nemotron | mlx-lm |  |
| `phi3` | phi3 | mlx-lm | Pass hf_source for the 128K long-context variants. |
| `qwen2` | qwen2 | mlx-lm |  |
| `qwen2moe` | qwen2 | mlx-lm |  |
| `qwen3` | qwen3 | mlx-lm |  |
| `qwen35` | qwen3 | mlx-lm |  |
| `qwen35moe` | qwen3 | mlx-lm |  |
| `qwen3moe` | qwen3 | mlx-lm |  |
| `qwen3next` | qwen | mlx-lm |  |
| `qwen3vl` | qwen3 | mlx-lm |  |
| `qwen3vlmoe` | qwen3 | mlx-lm |  |
| `qwen4exp` | qwen3 | mlx-lm | Qwen3.8-Flash-Next and Qwen4. Drafts from the file's MTP head, else an MTP GGUF beside it, in `MTP`, or `--draft-gguf`. Holds its per-layer table if it fits. |
| `ricursive` | ripple | mlx-lm | Speculative decoding needs the DFlash2 drafter GGUF: `gmlx pull ripple-65b` pairs it; otherwise name it with `--draft-gguf`. |
| `seed_oss` | seed_oss | mlx-lm |  |
| `sensenova_loop` | qwen3 | mlx-lm |  |
| `smollm3` | llama | mlx-lm |  |
