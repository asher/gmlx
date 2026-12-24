# Environment variables

Most settings are a flag or a config key, and that is the usual way to set
them. Use an environment variable for a setting that has neither, or for a
quick A/B run without editing the config:

```sh
GMLX_PULL_RETRIES=30 gmlx pull hf:org/repo/model.gguf
GMLX_STREAM_KV_CTX=16384 gmlx validate model-00001-of-00004.gguf
```

An exported variable applies to every model the process loads and to every
server started from that shell. When a flag or config key also sets the
value, the flag overrides the key, and the key overrides the variable,
except for the two variables listed in
[Flags and environment variables](config.md#flags-and-environment-variables).
Tuning and debug variables are in [Debug switches](internals/debug-switches.md).
Any variable not on either page is internal and may change between releases.

- [Commands](#commands)
- [Server](#server)
- [Runtime](#runtime)
- [Load and cache keys](#load-and-cache-keys)

## Commands

| Name | Default | Meaning |
|------|---------|---------|
| `GMLX_API_KEY` | Unset | Key that `ps` and `systemone` send when `--api-key` is not passed. The server reads its own key only from `server.api_key`. |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | The `hf auth login` token | Hugging Face token for `pull` and `validate`, checked in that order. Needed for gated or private repos. |
| `GMLX_PULL_RETRIES` | `10` | Failed attempts in a row that `pull` accepts on one file. An attempt that moves bytes resets the count, and `0` fails at once. |
| `GMLX_PULL_TIMEOUT` | `60` | Socket timeout of `pull` in seconds, which also bounds one stalled read. |
| `GMLX_TOOL_PREFLIGHT` | `1` | `0` skips the fit checks that `run`, `chat` and `image generate` make before a load. `run` and `chat` refuse with `cannot fit:`. |
| `GMLX_OVERCOMMIT` | `0` | `1` skips load-time memory checks in `run`, `chat`, `image generate`, `video` and `serve` (see [Server](#server)). Past RAM, streaming or refusals still apply. |
| `GMLX_NO_FAMILY_DEFAULTS` | Unset | Any value turns off the family sampling defaults on bare-path `run` and `chat`, as `--no-family-defaults` does. |
| `GMLX_BASE_URL` | Settings `base_url`, `gmlx status` address, or `http://127.0.0.1:8080` | Server URL that the [ComfyUI node pack](comfyui.md) calls. `gmlx launch comfyui` sets it, and the pack also reads `GMLX_API_KEY`. |
| `GMLX_COMFY_SETTINGS` | `~/.config/gmlx/comfyui.json` | ComfyUI node pack settings (`base_url`, `api_key`, install record). ComfyUI must see the same value, which Comfy Desktop cannot inherit from a shell. |
| `GMLX_DEFAULT_IMAGE_MODEL` | Model recorded by `gmlx comfyui install`, or `z-image-turbo` | Default image model selected by the ComfyUI node pack. `gmlx launch comfyui` sets it. |
| `XDG_CACHE_HOME` | `~/.cache` | Root of the `gmlx/` cache folder (see [Where files are on disk](troubleshooting.md#where-files-are-on-disk)). |
| `XDG_DATA_HOME` | `~/.local/share` | Root of the `gmlx/` data folder, storing saved chat sessions, assistant memory and the ComfyUI node pack copy. |

## Server

| Name | Default | Meaning |
|------|---------|---------|
| `MLX_VLM_RESIDENT_BUDGET_GB` | Unset | GB of resident weights when neither `--budget-gb` nor `server.budget_gb` sets a budget. |
| `MLX_VLM_MAX_RESIDENT_MODELS` | Unset | Most models resident at once when neither `--max-models` nor `server.max_models` sets a cap. |
| `MLX_VLM_PINNED_MODELS` | Unset | Comma-separated model paths to pin, added to `--pin` and `pin: true` entries. |
| `MLX_VLM_TOKEN_QUEUE_TIMEOUT` | `1800` | Seconds without a next token before a request fails. `server.token_queue_timeout_s` sets the same limit and wins. |
| `MLX_VLM_THINKING_BUDGET` | Unset | Default reasoning token budget for served models when neither a request, profile, override nor `--thinking-budget` sets one. |
| `MLX_VLM_DRAFT_MODEL` | Unset | Draft model path passed to the served engine for speculative decoding when not configured per model. |
| `TOP_LOGPROBS_K` | `20` | Maximum `top_logprobs` allowed, up to 100. Chat clamps higher values, and `/v1/completions` returns HTTP 400 (see [Logprobs](api.md#logprobs)). |
| `GMLX_DECODE_BATCH` | `16` | Requests decoded together per step (`1` serves one at a time, `0` restores upstream 32). Models near capacity start lower. |
| `GMLX_QUEUE_DEPTH_CAP` | Twice the decode batch | Maximum queued requests before returning HTTP 503. `0` disables the cap. |
| `GMLX_PREFLIGHT_MEM` | `1` | `0` disables the memory check that returns HTTP 400 when a prompt cannot fit. |
| `GMLX_OVERCOMMIT` | `0` | `1` skips load-time memory checks (see [Commands](#commands)), letting a MoE [keep experts in memory](streaming.md#when-a-moe-streams-its-experts). |
| `GMLX_MTP_WIDTH_CAP` | Each drafter's default | Global speculative width cap overriding per-model `speculative_width_cap`. `0` removes the cap. |
| `GMLX_CONTEXT_COPY` | Unset | `1` enables [context copy](speculative-decoding.md#context-copy) globally, `0` disables it. When unset, each model's `context_copy` applies. |
| `GMLX_CONTEXT_COPY_MAX` | `24` | Maximum context copy length in tokens (up to 31, replacing 24 or 7 on Qwen4). Values under 4 disable copying. |
| `GMLX_SPEC_TYPICAL_ACCEPT` | `0` | [Typical acceptance](speculative-decoding.md#typical-acceptance) threshold in 0 to 1, such as `0.15`, when no flag or config key sets it. |
| `GMLX_RESIDENCY_KEEPALIVE_S` | `600` | Seconds an idle server keeps model memory wired after a request so the next starts immediately. Yields to memory pressure and loads. `0` disables. |
| `GMLX_IMAGE_CHAT_SHARE` | `0.5` | Chat's GPU share while an image runs, `0` to `0.9`, or `off`. A clip gives chat more, as [Video jobs](internals/image-serving.md#video-jobs) says. |
| `GMLX_CLUSTER` | Unset | `0` turns the experimental [cluster](cluster.md) off in this process, over `cluster.enabled`, so a paired Mac runs alone. |
| `GMLX_CLUSTER_LOG` | Unset | A file that each forward of each split appends its [stage times](cluster-tuning.md#watch-a-split) to, as a CSV row. |
| `GMLX_CLUSTER_ALLOW_SKEW` | `0` | `1` lets this Mac link to a paired Mac whose gmlx source differs at the same version. Set it on both Macs. Versions that differ still refuse. |

## Runtime

| Name | Default | Meaning |
|------|---------|---------|
| `GMLX_CACHE_LIMIT_GB` | Sized from the weights | MLX buffer cache limit of `serve`, `run` and `chat` in GiB, over `server.cache_limit_gb` in `serve`. `0` disables it, and `unlimited` lifts the limit. |
| `GMLX_DECODE_ARENA_GB` | What the memory ceiling leaves | Size of a streamed model's expert [arena](glossary.md#arena) in GiB. Lower it to keep a second model loaded. |
| `GMLX_FUSED_MOE` | `1` | `0` loads every MoE block unfused, which is slower. |
| `GMLX_FUSED_MOE_BLOCK` | `1` | `0` loads the fused MoE blocks of models such as Qwen3.5 MoE and Gemma 4 unfused, which is slower. |
| `GMLX_MOE_EXPERT_STORE` | Store for Flash-Next | `0` keeps Qwen3.8-Flash-Next's experts as zero-copy views of the GGUF with no packed copy: a shorter load, a slower prefill and decode. |
| `GMLX_GOVERNOR` | `1` | `0` turns off the [governor](glossary.md#governor) that sheds requests when memory runs out. |
| `GMLX_SPARSE_ATTN` | `0` | `1` turns on top-k sparse attention for deep decode, which is lossy. |
| `GMLX_SPARSE_K` | `2048` | Tokens that sparse attention reads in each step. |
| `GMLX_SPARSE_MIN_S` | `8192` | Context depth in tokens where sparse attention starts. |
| `GMLX_STREAM_KV_CTX` | `32768`, at most the trained context | Tokens of KV cache that a streamed model keeps room for. A lower value leaves more memory for the expert arena. |
| `GMLX_KVARN_BITS` | Unset | Separate kvarn widths for keys and values, such as `k6v5`, over `kv_bits`. |
| `GMLX_IMAGE_ALLOW_FP16` | `0` | `1` lets `gmlx pull`, `gmlx image` and `gmlx serve` run Z-Image in float16 on an M1 or M2, with its VAE in float32. Its images differ from an M3's. |
| `GMLX_NORM_DTYPE` | `auto` | Width of a language model's norm weights. `auto` keeps each model's default, `fp32` keeps them float32, and `activation` casts them to bf16 (fp16 on M1, M2). |
| `GMLX_QWEN35_VISION_FP32` | `0` | `1` loads the vision encoder of a Qwen3.5 or Qwen3.6 pair in float32. Image features are more exact, and an image request's first token comes about 12% later. |
| `GMLX_LFM3_TOWER_FP32` | `0` | `1` runs the encoders and the speech decoders of an LFM3 pair in float32. Use it to tell a 16-bit rounding effect from a defect. |

## Load and cache keys

gmlx sets these variables for each model from the `load` and `cache`
blocks of the config, which [Model loading](config.md#model-loading) and
[Prompt cache](config.md#prompt-cache) describe. Set the config key
instead. `PREFILL_STEP_SIZE` is set the same way for the whole server.

| Variable | Config key |
|----------|------------|
| `KV_BITS` | [`load.kv_bits`](config.md#loadkv_bits) |
| `KV_GROUP_SIZE` | [`load.kv_group_size`](config.md#loadkv_group_size) |
| `KV_QUANT_SCHEME` | [`load.kv_quant_scheme`](config.md#loadkv_quant_scheme) |
| `KV_TAIL_TOKENS` | [`load.kv_tail_tokens`](config.md#loadkv_tail_tokens) |
| `MAX_KV_SIZE` | [`load.max_kv_size`](config.md#loadmax_kv_size) |
| `QUANTIZED_KV_START` | [`load.quantized_kv_start`](config.md#loadquantized_kv_start) |
| `APC_ENABLED` | [`cache.enabled`](config.md#cacheenabled) |
| `APC_BLOCK_SIZE` | [`cache.block_size`](config.md#cacheblock_size) |
| `APC_NUM_BLOCKS` | [`cache.num_blocks`](config.md#cachenum_blocks) |
| `APC_EXACT_CACHE_ENTRIES` | [`cache.exact_entries`](config.md#cacheexact_entries) |
| `APC_HASH` | [`cache.hash`](config.md#cachehash) |
| `APC_DISK_PATH` | [`cache.disk.path`](config.md#cachediskpath) |
| `APC_DISK_MAX_GB` | [`cache.disk.max_gb`](config.md#cachediskmax_gb) |
| `APC_DISK_WORKERS` | [`cache.disk.workers`](config.md#cachediskworkers) |
| `APC_DISK_READ_MODE` | [`cache.disk.read_mode`](config.md#cachediskread_mode) |
| `APC_DISK_NAMESPACE` | [`cache.disk.namespace`](config.md#cachedisknamespace) |
| `PREFILL_STEP_SIZE` | [`server.prefill_step_size`](config.md#serverprefill_step_size) |
