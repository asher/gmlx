# Supported architectures

gmlx maps 57 GGUF architectures to model types, and all 57 of them load
end-to-end with no `hf_source`. 41 of them split across paired Macs in [cluster
mode](cluster.md). `scripts/check-coverage.py` generates this page from the
architecture table, the cluster registry and the mlx-lm that gmlx carries, so
do not edit it by hand.

A GGUF loads when gmlx maps its `general.architecture` to a model type, the
backend has a model class for that type, and a config synthesizer exists for
the architecture. The backend is the mlx-lm that gmlx carries for most
architectures, the mlx-vlm it carries for a few, and gmlx itself for the
encoder embedders.

The cluster column marks architectures that split across paired Macs. The
caveat column names the limit a user is most likely to hit, and an empty cell
means none is known. Each mapped GGUF architecture has one row, with its
family, backend, cluster support and caveat:

| GGUF arch | Family | Backend | Cluster | Caveat |
|-----------|--------|---------|---------|--------|
| `beam` | beam | mlx-lm | no | Speculative decoding is not available: the DFlash2 drafter ships only as safetensors. |
| `deepseek2` | deepseek | mlx-lm | yes | DeepSeek-V2, with softmax gating, is not supported. |
| `deepseek4` | deepseek | mlx-lm | yes | The GGUF is not a llama.cpp conversion. |
| `deepseek41` | deepseek | mlx-lm | yes | Drafts with DSpark (`--draft-gguf`). An engram table too large for one GPU buffer, or of a model that fits the budget without it, is read from the file. |
| `diffusion-gemma` | gemma | mlx-vlm | no |  |
| `ernie4_5-moe` | ernie | mlx-lm | yes |  |
| `falcon-h1` | falcon | mlx-lm | yes |  |
| `flint` | flint | mlx-lm | no | The GGUF has no MTP head, so speculative decoding is not available. `--kv-bits` has no effect, and the KV cache stays fp16. |
| `gemma` | gemma | mlx-lm | yes |  |
| `gemma-embedding` | gemma | gmlx | no |  |
| `gemma-embedding2` | gemma | gmlx | no |  |
| `gemma2` | gemma | mlx-lm | yes | Pass hf_source for 27B. Output matches llama.cpp only up to 4096 tokens, the size of the model's sliding attention window. |
| `gemma3` | gemma | mlx-lm | yes | Pass hf_source for 27B. |
| `gemma3n` | gemma | mlx-lm | no |  |
| `gemma4` | gemma | mlx-lm | yes |  |
| `glm-dsa` | deepseek | mlx-lm | no |  |
| `glm4` | glm | mlx-lm | yes |  |
| `glm4moe` | glm | mlx-lm | yes |  |
| `glm5-next` | glm | mlx-lm | yes | The hybrid cache cannot go back in place, so after `/retry` or `/undo`, chat reads the earlier conversation again with the next message. |
| `glm5next` | glm | mlx-lm | yes | The earlier name of `glm5-next`, which the first GLM-5.3-Flash uploads carry. Both load the same way. |
| `gpt-oss` | gpt-oss | mlx-lm | yes |  |
| `granite` | granite | mlx-lm | yes |  |
| `granitehybrid` | granite | mlx-lm | yes |  |
| `graniteswitch` | granite | mlx-lm | no | The GGUF has no MTP head, so speculative decoding is not available. |
| `hunyuan-moe` | hunyuan | mlx-lm | yes |  |
| `hy_v3` | hunyuan | mlx-lm | yes | Early GGUFs whose arch is hy-v3 with a dash are not mapped. Reconvert them. |
| `hy_v4` | hunyuan | mlx-lm | yes | Drafts with DFly2 (arch hy_v4_dfly2) beside it or from `--draft-gguf`, one sequence at a time. `--kv-bits` has no effect. STQ1_0 needs mlx-kquant 0.5.15. |
| `hy_v4_flash` | hunyuan | mlx-lm | yes | Drafts with MTP or DFly2; batched rows decode without it. Holds its engram table if the model fits its memory budget. Ignores `--kv-bits`; refuses rope options. |
| `hyv4` | hunyuan | mlx-lm | yes | Drafts with DFly2 (arch hy_v4_dfly2) beside it or from `--draft-gguf`. `--kv-bits` has no effect, and the KV cache stays fp16. |
| `inkling2` | inkling | mlx-lm | no | The hybrid cache cannot rewind, so after `/retry` or `/undo` chat reads the earlier conversation again with the next message. `--kv-bits` has no effect. |
| `inkling2_loop` | inkling | mlx-lm | no | The hybrid cache cannot rewind, so after `/retry` or `/undo` chat reads the earlier conversation again with the next message. `--kv-bits` has no effect. |
| `k2-horizon` | k2-horizon | mlx-lm | no | The GGUF has no MTP head, so speculative decoding is not available. |
| `kimi-k3` | kimi | mlx-lm | yes | The hybrid cache cannot go back in place, so after `/retry` or `/undo`, chat reads the earlier conversation again with the next message. |
| `lfm3` | lfm | mlx-lm | yes | No MTP head. The hybrid cache cannot go back in place, so `/retry` and `/undo` read the conversation again. d1 files answer `/v1/systemone` only. |
| `llama` | llama | mlx-lm | yes |  |
| `minimax-m2` | minimax | mlx-lm | yes |  |
| `minimax-m3` | minimax_m3 | mlx-lm | yes | Without indexer tensors or an indexer sidecar file, a GGUF runs dense. Its output is exact to 2048 tokens and degrades beyond that. |
| `mistral3` | llama | mlx-lm | yes |  |
| `muse-glimmer` | muse | mlx-lm | no |  |
| `muse-spark` | muse | mlx-lm | no | The GGUF has no MTP head, so speculative decoding is not available. |
| `nemochonk` | nemochonk | mlx-lm | yes | Drafts from the file's MTP head or a companion GGUF. Hybrid cache cannot rewind, so `/retry` and `/undo` re-read earlier turns. `--kv-bits` has no effect. |
| `nemotron_h_moe` | nemotron | mlx-lm | yes |  |
| `phi3` | phi3 | mlx-lm | yes | Pass hf_source for the 128K long-context variants. |
| `qwen2` | qwen2 | mlx-lm | yes |  |
| `qwen2moe` | qwen2 | mlx-lm | yes |  |
| `qwen3` | qwen3 | mlx-lm | yes |  |
| `qwen35` | qwen3 | mlx-lm | yes |  |
| `qwen35moe` | qwen3 | mlx-lm | yes |  |
| `qwen3moe` | qwen3 | mlx-lm | yes |  |
| `qwen3next` | qwen | mlx-lm | yes |  |
| `qwen3vl` | qwen3 | mlx-lm | yes |  |
| `qwen3vlmoe` | qwen3 | mlx-lm | yes |  |
| `qwen4exp` | qwen3 | mlx-lm | no | Qwen3.8-Flash-Next and Qwen4. Drafts from the file's MTP head, else an MTP GGUF beside it, in `MTP`, or `--draft-gguf`. Holds its per-layer table if it fits. |
| `ricursive` | ripple | mlx-lm | no | Speculative decoding needs the DFlash2 drafter GGUF: `gmlx pull ripple-65b` pairs it; otherwise name it with `--draft-gguf`. |
| `seed_oss` | seed_oss | mlx-lm | yes |  |
| `sensenova_loop` | qwen3 | mlx-lm | no |  |
| `smollm3` | llama | mlx-lm | yes |  |
