# Migrating from other tools

gmlx runs the same GGUF files as llama.cpp, LM Studio and Ollama, so a model
needs no conversion. Most of those tools' commands, flags and settings have
a gmlx equivalent, and an LM Studio library runs without a new download.

- [llama.cpp](#llamacpp)
- [Ollama](#ollama)
- [LM Studio](#lm-studio)

## llama.cpp

`gmlx chat model.gguf` is the equivalent of `llama-cli -m model.gguf`, and
`gmlx serve model.gguf` is the equivalent of `llama-server -m model.gguf`,
on the same default port 8080. `gmlx run model.gguf --prompt "..."`
generates one reply and exits.

Most flags have a direct equivalent:

| llama.cpp | gmlx | Notes |
|-----------|------|-------|
| `-m model.gguf` | Positional first argument | For a sharded model, pass the first shard. |
| `-n N` | `--max-tokens N` | Both generate until end-of-sequence by default. |
| `--temp`, `--top-k`, `--top-p`, `--min-p` | The same names | Defaults come from the model's [family defaults](family-defaults.md). |
| `--dry-multiplier`, `--dry-base`, `--dry-allowed-length`, `--dry-penalty-last-n`, `--dry-sequence-breaker` | The same names | On `run` and `chat`. In `gmlx.yaml`, use the [`dry_*`](config.md#samplingdry_multiplier) sampling keys. |
| `-c N` | `--max-kv-size N` | Context length comes from the GGUF, and this flag caps it. On `run` and `chat`, the cache also becomes a rotating window. |
| `--rope-scaling`, `--rope-scale`, `--rope-freq-base`, `--rope-freq-scale`, `--yarn-*` | The same [flags](cli.md#rope-scaling-flags) | On `run`, `chat` and positional `serve`. In `gmlx.yaml`, use the model's [`rope_scaling`](config.md#rope-scaling) block. |
| `-ngl N` | None | Every layer runs on the GPU. A model larger than memory runs with `--stream-experts` or `--stream-cpu`. |
| `--cache-type-k q8_0`, `--cache-type-v q8_0` | `--kv-bits 8` | `--kv-group-size` sets the group size. |
| `--draft-model`, `--spec-draft-n-max M` | `--draft-gguf`, `--draft-block-size M+1` | The block also counts the token that the drafts extend. A model with an MTP head needs no drafter. |
| `--chat-template` | `--chat-template` | Takes an inline template string or a file path. |
| `--ignore-eos` | `--ignore-eos` on `serve` | Same effect, for fixed-length benchmarks. |
| `--api-key K` | [`server.api_key`](config.md#serverapi_key) | Set only in `gmlx.yaml`, so it never appears in process listings or shell history. |
| `--parallel N` | None | The server batches concurrent requests automatically, and `--budget-gb` limits memory for loaded models. |
| `--lora FILE` | `--adapter FILE` | Repeat the flag for each adapter. [LoRA adapters](lora.md) covers adapter files in both directions. |
| `--lora-scaled FILE:SCALE` | `--adapter FILE:STRENGTH` | Same scale. A negative strength subtracts the adapter. |
| `--lora-init-without-apply` | `--adapter FILE:0` | Loads the adapter at strength 0 so each request can set its own strength. |
| `--control-vector FILE` | `--control-vector FILE` | Repeat for each vector. [Control vectors](capture.md#control-vectors) covers `add`, `project` and `clamp` modes. |
| `--control-vector-scaled FILE:SCALE` | `--control-vector FILE:STRENGTH` | Same scale. Use `FILE:0` to load at strength 0 for per-request overrides. |
| `--control-vector-layer-range START END` | `--control-vector-layer-range START END` | Same 0-based inclusive block range (`1..n_layer-1`). In `gmlx.yaml`, set `layer_range` under [`control_vectors`](config.md#modelscontrol_vectors). |
| `--reasoning-budget N` | `--thinking-budget N` | `-1` disables the budget in both. In `gmlx.yaml`, use [`thinking_budget`](config.md#samplingthinking_budget). |
| `--reasoning-budget-message MESSAGE` | [`thinking_budget_message`](config.md#samplingthinking_budget_message) | Sampling key in `gmlx.yaml`, with no CLI flag. |

The server answers the OpenAI, Anthropic Messages and OpenAI Responses APIs
on one port. See [HTTP API](api.md) for every field each route accepts.
These llama-server request fields carry over:

| llama-server | gmlx | Notes |
|--------------|------|-------|
| `lora: [{"id": 0, "scale": 0.5}]` | The same | `id` is the adapter's index in `/v1/models`. Each item needs `scale`. A bad or repeated id returns HTTP 400. |
| `reasoning_budget_tokens`, `reasoning_budget_message` | The same | Also accepted as `thinking_budget` and `thinking_budget_message`. |
| A trailing assistant message, which llama-server continues | `continue_final_message: true` and `add_generation_prompt: false` | Send both fields to llama-server too. In gmlx, only some chat templates support continuing a message. |
| `logprobs: true` | `logprobs: true` and `top_logprobs: 20` | llama-server returns 20 alternatives by default. gmlx returns them only when `top_logprobs` is set. |

[Mixing adapters per request](lora.md#mixing-adapters-per-request),
[Thinking budget](api.md#thinking-budget),
[Assistant prefill](api.md#assistant-prefill) and
[Logprobs](api.md#logprobs) cover these fields in detail. gmlx has no
`/lora-adapters` route, so each request sets the adapter strengths it needs.

### Assistant prefill

gmlx continues a trailing assistant message using the same prompt layout as
llama-server, with these differences:

- Prefill is opt-in. llama-server continues a final assistant message by
  default, while gmlx does so only when `continue_final_message` is set.
  With that field, llama-server continues a final message of any role,
  whereas gmlx requires an assistant message.
- gmlx merges all system messages into one system message at the start.
  llama-server keeps each one where the client sent it.
- gmlx passes system messages to the template as a single string, even when
  the client sends text parts. llama-server can pass the parts through, and
  a Gemma 4 template renders parts with a trailing space before end-of-turn.
- The reply contains only the newly generated text. A non-streaming
  llama-server reply includes the prefill as well.
- llama-server turns thinking on when the template has a switch, while gmlx
  keeps the template's default. Pass `chat_template_kwargs` with
  `enable_thinking` to get the same prompt from both servers.

### KL divergence

`llama-perplexity` measures the KL divergence in two runs. The first saves
the reference model's log-probabilities, and the second compares the test
model with them. `gmlx kld` does both in one command:

```sh
llama-perplexity -m Qwen3.5-9B-BF16.gguf -f page.txt -c 512 --kl-divergence-base base.kld
llama-perplexity -m Qwen3.5-9B-Q4_K_M.gguf -c 512 --kl-divergence-base base.kld --kl-divergence
gmlx kld Qwen3.5-9B-Q4_K_M.gguf --reference Qwen3.5-9B-BF16.gguf --text page.txt
```

`-c N` is `--ctx N` (512 by default), and `--chunks N` keeps the same name.
gmlx reports the same Mean KLD and Same top p. To score adapters, pass one
`--adapter FILE:STRENGTH` flag for each strength (see
[gmlx kld](cli.md#gmlx-kld)).

## Ollama

Ollama stores its models as hash-named blobs rather than `.gguf` files, and
`gmlx init` scans only `.gguf` files. Re-download the models you need with
`gmlx pull`. Before downloading, `gmlx validate hf:<org>/<repo>` lists a
repository's files and checks which ones fit.

gmlx does not implement the Ollama API. A client that can use an
OpenAI-compatible endpoint works with no changes, and an app built for
Ollama needs its OpenAI mode, pointed at port 8080.

A Modelfile's settings map to the [configuration file](config.md):

| Modelfile | gmlx |
|-----------|------|
| `PARAMETER num_predict` | [`sampling.max_tokens`](config.md#samplingmax_tokens) |
| `PARAMETER temperature`, `top_k`, `top_p`, `min_p`, `seed`, `stop` | The [sampling](config.md#sampling) keys of the same names |
| `PARAMETER repeat_penalty`, `repeat_last_n` | [`sampling.repetition_penalty`](config.md#samplingrepetition_penalty), [`sampling.repetition_context_size`](config.md#samplingrepetition_context_size) |
| `PARAMETER num_ctx` | [`load.max_kv_size`](config.md#loadmax_kv_size) |
| `SYSTEM` | [`system`](config.md#profilessystem) |

Each of these goes in a [profile](config.md#profiles) or in a model
entry's [`overrides`](config.md#modelsoverrides). A Modelfile
`TEMPLATE` does not carry over, because gmlx uses the Jinja chat template
in the GGUF.

Ollama's keep-alive setting corresponds to the server's idle timeout. A
model unloads after [`ttl_s`](config.md#serverdefaultsttl_s) seconds
without a request, or when the memory budget needs room for another model.
[`pin`](config.md#modelspin) keeps a model loaded. See
[Memory and residency](config.md#memory-and-residency) for the full rules.

## LM Studio

LM Studio stores plain GGUF files, so your library runs as it is:

```sh
gmlx init --models-dir ~/.lmstudio/models -r
```

The `-r` flag scans subfolders inside the library too. If you have no
`~/models` or `~/gguf` folder, the `gmlx init` wizard detects and offers
the LM Studio folder automatically. You can then rename the models and set
a default model in the [configuration file](config.md).

A client that used LM Studio's OpenAI-compatible endpoint works with
gmlx after you change its port from 1234 to 8080.
