# CLI reference

The `gmlx` command has one verb per task, each with its own flags. Run
`gmlx <verb> --help` or `gmlx help <verb>` for a verb's options, and
`--help-all` on `run` and `chat` for the full set. The guides linked from
each verb explain when to use a flag.

```sh
gmlx --version        # also -V or gmlx version
gmlx help serve       # the same as gmlx serve --help
```

| Category | Verb | Does |
|----------|------|------|
| Setup | [`gmlx init`](#gmlx-init) | Write a starter server config from the GGUFs on disk. |
| Setup | [`gmlx doctor`](#gmlx-doctor) | Check the runtime, config, models and services. |
| Setup | [`gmlx completion`](#gmlx-completion) | Print a shell completion script. |
| Models | [`gmlx pull`](#gmlx-pull) | Download a recommended model, or any GGUF by reference. |
| Models | [`gmlx validate`](#gmlx-validate) | Check that a local or remote GGUF will load. |
| Models | [`gmlx list`](#gmlx-list) | List the models a config defines. |
| Models | [`gmlx sync-models`](#gmlx-sync-models) | Reconcile a config with the files on disk. |
| Models | [`gmlx rm`](#gmlx-rm) | Delete a model's files and config entry. |
| Models | [`gmlx profiles`](#gmlx-profiles) | Show the family sampling defaults and intents. |
| Models | [`gmlx tokenize`](#gmlx-tokenize) | Tokenize or decode text offline from a GGUF and preview symbolic bias rules. |
| Server | [`gmlx serve`](#gmlx-serve) | Run the OpenAI and Anthropic compatible server. |
| Server | [`gmlx stop`](#gmlx-stop) | Stop a background server. |
| Server | [`gmlx restart`](#gmlx-restart) | Stop and relaunch a background server. |
| Server | [`gmlx status`](#gmlx-status) | Show a background server's pid, uptime and URL. |
| Server | [`gmlx ps`](#gmlx-ps) | Show the models resident in a running server. |
| Server | [`gmlx logs`](#gmlx-logs) | Print or follow a background server's log. |
| Server | [`gmlx service`](#gmlx-service) | Install the server and menu bar as a login item. |
| Server | [`gmlx cluster`](#gmlx-cluster) | Pair Macs on a Thunderbolt cable, show or remove them, plan a split, or copy a model to one. |
| Inference | [`gmlx run`](#gmlx-run) | Generate from, benchmark or inspect one GGUF. |
| Inference | [`gmlx chat`](#gmlx-chat) | Chat with a model in the terminal. |
| Inference | [`gmlx talk`](#gmlx-talk) | Voice chat with a served model. |
| Inference | [`gmlx launch`](#gmlx-launch) | Configure a coding agent or chat app to use the server. |
| Inference | [`gmlx systemone`](#gmlx-systemone) | Answer a structured-decision request. |
| Media | [`gmlx image`](#gmlx-image) | Generate images from GGUF diffusion models. |
| Media | [`gmlx video`](#gmlx-video) | Generate video clips with sound from MiniMax-H3 recipes. |
| Media | [`gmlx comfyui`](#gmlx-comfyui) | Put the gmlx node pack into ComfyUI, or remove it. |
| Training | [`gmlx train`](#gmlx-train) | Train a LoRA adapter on a GGUF base. |
| Training | [`gmlx rl`](#gmlx-rl) | Train a LoRA adapter or control vector with RLVR, preference pairs (DPO, SimPO), or forward-only Evolution Strategies (ES). |
| Training | [`gmlx distill`](#gmlx-distill) | Distill a teacher GGUF into a student adapter offline. |
| Training | [`gmlx capture`](#gmlx-capture) | Record the residual stream after each block over sets of prompts. |
| Training | [`gmlx cvec`](#gmlx-cvec) | Build, merge, inspect and calibrate llama.cpp-compatible control-vector GGUFs. |
| Training | [`gmlx kld`](#gmlx-kld) | Measure the KL divergence of a GGUF from a reference GGUF over a text. |

`gmlx ls` is an alias for `gmlx list`. Sampling flags you leave unset take
the model's [family defaults](family-defaults.md). "The first default
location" means the first file in the order that
[Where gmlx looks](config.md#where-gmlx-looks) gives. How flags, config keys
and [environment variables](env-vars.md) combine is in
[Flags and environment variables](config.md#flags-and-environment-variables).

## gmlx init

`gmlx init` scans your model folders and writes a starter config. Run bare
on a terminal, it opens a wizard that lets you rename models, set a
default and aliases, and enable the prompt cache and the speech, embedding
and rerank services. With flags it writes the file without asking.

```sh
gmlx init                                  # the wizard
gmlx init --models-dir ~/models            # flag-driven, writes ~/.config/gmlx/gmlx.yaml
gmlx init --models-dir ~/models -r --out ~/configs/studio.yaml
gmlx init --from-hf-cache                  # models already in the Hugging Face cache
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--models-dir DIR` | Required unless `--from-hf-cache` | Scan this folder. Repeat the flag for more folders. |
| `--from-hf-cache`, `--hf-cache` | Off | Also scan the local Hugging Face cache and write portable `hf:` entries. |
| `-r`, `--recursive`, `--no-recursive` | Shallow | Descend into subfolders. |
| `--out FILE` | `~/.config/gmlx/gmlx.yaml` | Write the config to this file. |
| `--force` | Off | Overwrite an existing file. |
| `-i`, `--interactive` | On a terminal with no other flags | Run the wizard even with flags, which pre-fill its answers. |
| `--no-interactive` | Off | Never run the wizard. |
| `--disk-cache [GB]` | On in the wizard, else off | Enable the on-disk prompt cache with this cap for each model, 50 GB when the flag is bare. |
| `--with-stt [MODEL]` | Off | Configure speech-to-text, with `whisper-turbo` when the flag is bare. |
| `--with-tts [MODEL]` | Off | Configure text-to-speech, with `kokoro` when the flag is bare. |
| `--with-embeddings [MODEL]` | Off | Configure embeddings, with `embeddinggemma-2-gguf` when the flag is bare. |
| `--with-rerank [MODEL]` | Off | Configure reranking, with `qwen3-rerank-0.6b` when the flag is bare. |
| `--install`, `--no-install` | Ask in the wizard, else off | Install the extras the chosen services need, or never offer to. |
| `--default-model ID` | None | A request that omits a model uses this one. |
| `--port N` | `8080` | Write this port into the config. |
| `--idle-ttl SECONDS` | `900` | A model unloads after this many idle seconds, and `none` keeps models resident. |
| `--request-timeout DURATION` | Unset, and the server applies `30m` | Fail the request when no token arrives for this long, such as `10m` or `1h`. `none` waits forever. |
| `--no-reload` | Off | Do not signal a running server to re-read the file. |

Model ids carry the quant in compact form, such as `qwen3-0.6b-q4`. The
walkthrough is in the [Quickstart](quickstart.md#serving-models), and
[Configuration](config.md) describes the file.

## gmlx serve

`gmlx serve` runs the server. It detaches by default and returns once the
server is ready, so the same shell can run `gmlx launch` next.
`--foreground` keeps it attached. A background server on a macOS desktop
also raises the [menu bar app](menubar.md).

```sh
gmlx serve                                  # the config in the default location
gmlx serve --config ~/configs/studio.yaml
gmlx serve --models-dir ~/models --recursive
gmlx serve model-Q4_K_M.gguf                # one model, id from the filename
gmlx serve model.gguf --mmproj mmproj.gguf  # one vision model
```

A bare `gmlx serve` needs a config in a
[default location](config.md#where-gmlx-looks), or it tells you to run
`gmlx init` or to name a GGUF.

These flags say where the models come from:

| Flag | Default | Meaning |
|------|---------|---------|
| `model`, positional | None | Serve this GGUF, pinned, with an id derived from the filename and the [prompt cache](prompt-cache.md) on. |
| `--config FILE` | The first default location | Serve a YAML config. |
| `--models-dir DIR` | None | Serve a scan of this directory. Repeat the flag for more directories. |
| `-r`, `--recursive`, `--no-recursive` | Shallow | Descend when scanning. |
| `--hf-cache`, `--from-hf-cache` | Off | Let Hugging Face ids resolve from the local cache, never the network. |
| `--print-config` | Off | Print the resolved config as YAML and exit. |

These flags control the process:

| Flag | Default | Meaning |
|------|---------|---------|
| `--host ADDR` | Config or `127.0.0.1` | Bind to this address. A non-loopback bind needs `server.api_key` or `--no-auth`. |
| `--port N` | Config or `8080` | Bind to this port. |
| `--no-auth` | Off | Allow a non-loopback bind with no key. |
| `-f`, `--foreground` | Off | Stay attached to the terminal. |
| `--no-menubar` | Off | Do not raise the menu bar app. |
| `--log FILE` | `~/.cache/gmlx/server-<host>-<port>.log` | Write the background log here. Each start rotates the last one to `.1`. |
| `--log-level LEVEL` | `info` | Set the log level to `critical`, `error`, `warning`, `info`, `debug` or `trace`. |
| `--start-timeout S` | `40` | A background start waits this many seconds for readiness before it returns. |
| `--no-cluster` | Off | Keep the [cluster](cluster.md) off in this server, as `GMLX_CLUSTER=0` does: no cluster port, and every model loads on this Mac. |

`serve` has no `--api-key` flag. The key lives in the config, as
[Address and authentication](config.md#address-and-authentication)
describes.

These flags set memory and scheduling. Most are also `server` keys in the
config:

| Flag | Default | Meaning |
|------|---------|---------|
| `--budget-gb F` | 0.8x the GPU working set | Keep the weights of all [resident](glossary.md#resident) models within this many GB. |
| `--max-models N` | None | Keep at most this many models resident. |
| `--pin ID_OR_PATH` | None | Load this model at start and never evict it. Repeat the flag for more models. |
| `--max-tokens N` | Until the model stops | Cap a completion at this many tokens when the request sets no cap. |
| `--no-family-defaults` | Off | Do not seed each family's model-card sampling under profiles and requests. |
| `--prefill-step-size N` | `2048`, `4096` for a sparse MoE from the M5 on when memory allows, `8192` when streaming, `4096` for HY4 when streaming | Prefill in chunks of this many tokens. A lower value caps peak memory. |
| `--dtype {auto,bfloat16,float16}` | `auto` | Set the activation width. `auto` picks float16 on M1 and M2. |
| `--decode-prefill-ratio R` | `auto` | Make each prefill chunk wait until decoding streams have had this multiple of its GPU time. `0` restores stock scheduling. |
| `--prefill-tick-ms MS` | `500` | Give each prefill chunk this wall-clock budget while streams decode, except on a streamed model. `0` never halves a chunk. |
| `--speculative-width-cap N` | Each drafter's default | Speculate on at most N requests at a time, for every model. Wins over each model's `speculative_width_cap`. `0` removes the cap. |
| `--ignore-eos` | Off | Decode each request to its output cap. |

These flags apply to a positional GGUF only. In config mode the same
settings are per-model keys under [models](config.md#models), the KV flags
are the [`load` keys](config.md#model-loading), and the sampling flags are
the [`sampling` keys](config.md#sampling):

| Flag | Default | Meaning |
|------|---------|---------|
| `--mmproj PATH` | None | Load this projector GGUF to make the model multimodal. |
| `--asr PATH` | Found beside the model | Speech companion GGUF for a model that reads audio through one, such as [Granite Switch](granite-switch.md). |
| `--no-asr` | Off | Pair no speech companion. |
| `--no-prompt-cache` | Off | Run without the in-memory [prompt cache](prompt-cache.md), which a positional GGUF has on. A config sets [`cache.enabled`](config.md#cacheenabled). |
| `--adapter PATH[:STRENGTH]` | None | Load this GGUF LoRA adapter, for text only, at this default strength, 1 when left out. A request can set its own. Repeat the flag for more. |
| `--control-vector PATH[:STRENGTH]` | None | Load this GGUF control vector, for text only, at this default strength, 1 when left out. A request can set its own. Repeat for more. |
| `--control-vector-layer-range START END` | All in file | Apply `--control-vector` only to 0-based blocks START..END inclusive (`1..n_layer-1`, matching llama.cpp). |
| `--control-vector-mode {add,project,clamp}` | `add` | Apply `--control-vector` as additive steering (`add`), orthogonal projection (`project`), or one-sided clamped suppression (`clamp`). |
| `--profile NAME` | None | Apply a built-in intent such as `coding` or `reasoning-high`, resolved for the model's family. |
| `--system-prompt STR` | None | Use this system prompt when the request has none. |
| `--thinking-budget N` | Unlimited | Cap reasoning tokens for each request. `0` closes thinking at once, and `-1` sets no budget. |
| `--kv-quant-scheme {auto,uniform,kvarn}` | `auto` | Pick the [scheme](kv-quantization.md#the-scheme-gmlx-picks) for the model, affine, or kvarn, where `--kv-bits` defaults to 6. |
| `--max-kv-size N` | None | Cap the request context budget at N tokens. |

These flags also work as under [run](#gmlx-run): `--hf-source`,
`--chat-template`, `--thinking`, `--reasoning-effort`,
`--chat-template-config`, `--kv-bits`, `--kv-group-size`,
`--kv-tail-tokens` and `--quantized-kv-start`.

The sampling flags work as under [run](#gmlx-run) too, as defaults for a
request that omits the field: `--temp`, `--top-p`, `--top-k`, `--min-p`,
`--seed`, `--repetition-penalty`, `--repetition-context-size`,
`--presence-penalty`, `--frequency-penalty`, `--stop`, `--xtc-probability`,
`--xtc-threshold`, `--thinking-start-token` and `--thinking-end-token`. A
request that sends the field wins, so `--temp 0` does not pin a client that
sends its own temperature.

`--speculative` turns on speculative decoding for a positional model, with
the model's own MTP head or `--draft-gguf`. A config `discover` scan turns
it on by itself. `--draft-gguf`, `--native-mtp`, `--draft-block-size`,
`--stochastic-mtp`, `--no-stochastic-mtp` and `--typical-accept` work as
under [run](#speculative-decoding-flags), and the first two imply
`--speculative`. Under serve, `--draft-block-size`, `--stochastic-mtp`,
`--no-stochastic-mtp` and `--typical-accept` apply to every model the
server loads (a model's own `typical_accept` key overrides `--typical-accept`).

`--stream-experts`, `--stream-cpu`, `--stream-fast-disk`,
`--prefill-feeder`, `--no-prefill-feeder`, `--decode-feeder`,
`--no-decode-feeder`, `--gpu-keepwarm`, `--no-gpu-keepwarm`,
`--moe-experts`, `--moe-expert-mass`, `--moe-miss-shed`, `--moe-layer-shed`
and `--moe-prestage` stream a positional model bigger than memory. They
work as under [run](#streaming-flags), and `--gpu-keepwarm` applies to the
whole server.

`--rope-scaling`, `--rope-scale`, `--rope-freq-base`, `--rope-freq-scale`,
`--yarn-orig-ctx`, `--yarn-ext-factor`, `--yarn-attn-factor`,
`--yarn-beta-slow` and `--yarn-beta-fast` work as under
[run](#rope-scaling-flags) for a positional model. In config mode they are
the model's [`rope_scaling`](config.md#rope-scaling) block, and serve
refuses them on the command line.

These flags enable the services in
[Speech, embeddings and rerank](services.md). Each is also a `server` key:

| Flag | Default | Meaning |
|------|---------|---------|
| `--stt [MODEL]` | Off | Serve speech-to-text at `POST /v1/audio/transcriptions`, with `whisper-turbo` when bare. MODEL can be a served model that hears audio. |
| `--tts [MODEL]` | Off | Serve text-to-speech at `POST /v1/audio/speech`, with `kokoro` when the flag is bare. |
| `--embeddings [MODEL]` | Off | Serve embeddings at `POST /v1/embeddings`, with `qwen3-embed-0.6b` when the flag is bare. |
| `--embeddings-mmproj MMPROJ` | The preset's, or one beside the model | The media projector of an EmbeddingGemma 2 GGUF, or `false` for text only. |
| `--rerank [MODEL]` | Off | Serve reranking at `POST /v1/rerank`, with `qwen3-rerank-0.6b` when the flag is bare. |

Each completed request logs a line with the endpoint, model, token counts,
timing and the MLX memory in use. A finish reason other than `stop` adds
`finish=<reason>`:

```text
[req] 2026-06-15 16:07:42 /chat/completions qwen3-0.6b prompt=19 gen=3 ttft=0.47s prefill=45t/s decode=172.6t/s total=0.51s active=1.3G cache=0.2G
```

## gmlx stop

`gmlx stop` asks a background server to stop. A server that is still
running after `--timeout` seconds is killed, which cuts off any generation
in progress.

| Flag | Default | Meaning |
|------|---------|---------|
| `--host H` | The managed server | Select the server by host when several run in the background. |
| `--port P` | The managed server | Select the server by port. |
| `--timeout S` | `15` | Force the server to stop after this many seconds. |
| `--stale` | Off | Clear the records of servers that have exited, and stop nothing. |

## gmlx status

`gmlx status` prints a background server's pid, uptime, URL, log path and
how it is managed. It needs no API key. After the servers, it lists your
[container sessions](container-sessions.md#see-and-stop-sessions).

| Flag | Default | Meaning |
|------|---------|---------|
| `--host H` | The managed server | Select the server by host. |
| `--port P` | The managed server | Select the server by port. |
| `--json` | Off | Emit JSON, without the container sessions. |

## gmlx restart

`gmlx restart` stops the server and starts it again with the same
arguments, from any directory. It checks the config and the model files
first, and if one is missing it leaves the server running. Once a peer is
paired or `cluster.enabled` is true, it first gives the gmlx menu bar app
the Local Network keys the cluster needs, where the app does not have
them yet. A `gmlx service install --headless` server is restarted by
launchd: `gmlx restart` prints the `launchctl kickstart -k` command.

| Flag | Default | Meaning |
|------|---------|---------|
| `--host H` | The managed server | Select the server by host. |
| `--port P` | The managed server | Select the server by port. |
| `--timeout S` | `15` | Force the old server to stop after this many seconds. |
| `--start-timeout S` | `40` | Wait this many seconds for the new server to become ready. |

## gmlx logs

`gmlx logs` prints the tail of a background server's log, without the menu
bar's health polls.

| Flag | Default | Meaning |
|------|---------|---------|
| `--host H` | The managed server | Select the server by host. |
| `--port P` | The managed server | Select the server by port. |
| `-n`, `--lines N` | `40` | Print this many lines. |
| `-f`, `--follow` | Off | Keep printing as the log grows. |
| `--clear` | Off | Truncate the log and exit. |

## gmlx service

`gmlx service` installs a launchd login item on macOS. By default the item
is the menu bar app, which starts the server at login. A server run this
way gets its own identity, so macOS asks for permissions on behalf of gmlx
instead of your terminal. `install` takes the `serve` flags.

```sh
gmlx service install --config ~/.config/gmlx/gmlx.yaml
gmlx service status
gmlx service uninstall
```

| Subcommand | Flags | Meaning |
|------------|-------|---------|
| `install` | The `serve` flags, `--no-autostart`, `--headless` and `--keepalive` | Register the login item and start now. |
| `status` | `--host H`, `--port P` | Print the launchd state. |
| `uninstall` | `--host H`, `--port P` | Remove the headless agent of the port and the menu bar's login item. |

| Flag | Default | Meaning |
|------|---------|---------|
| `--no-autostart` | Off | Install the menu bar item without starting the server at login. |
| `--headless` | Off | Install a server-only agent with no menu bar, for machines without a desktop session. |
| `--keepalive`, `--no-keepalive` | On | With `--headless`, restart the server when it crashes. |

To stop a headless server, run `gmlx service uninstall`, not `gmlx stop`.
For the menu bar side, read [Menu bar app](menubar.md).

## gmlx list

`gmlx list` lists the model ids a request can address. Discovered models
are tagged, aliases follow, and the default model is marked with `*`. The
KIND column reads `chat`, `image` or `video`. An image model's size counts
its DiT, VAE and vision tower, and its text encoder unless it shares a chat
model's, which that model's row counts. A video model's size counts every
file its entry loads.

```sh
gmlx list
gmlx list --image --edit
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--config FILE` | The first default location | Read this config. |
| `-v`, `--paths` | Off | Also show each model's GGUF path. |
| `--json` | Off | Emit JSON. |
| `--image` | Off | List only the [image models](images.md). |
| `--family NAME` | All | List only the image models of this family, such as `z-image`, `qwen-image-2.1` or `flux-3-klein`. |
| `--edit` | Off | List only the image models that edit from reference images: a family that takes them, with the encoder's vision tower where it needs one. |
| `--shared-encoder` | Off | List only the image models whose text encoder is a chat model they share. |

## gmlx run

`gmlx run` loads a GGUF and generates a completion, runs a benchmark, or
prints the load plan.

```sh
gmlx run model.gguf --prompt "Explain entropy." --max-tokens 128
gmlx run model.gguf --bench 512,4096,16384 --bench-runs 3
gmlx run model.gguf --bench-depths 0,4096,16384,32768
gmlx run model.gguf --report-only
gmlx run coder --prompt "Refactor this loop."    # a config id, with its settings
```

The positional argument is a path, or a model id or alias from your server
config. A config id brings its path, sampling, system prompt, template,
adapters and control vectors at their strengths, drafter and streaming
settings, and flags you pass still win. A typed `--adapter` replaces the
entry's adapters, and a typed `--control-vector` replaces its control vectors.

These flags control generation:

| Flag | Default | Meaning |
|------|---------|---------|
| `gguf`, positional | Required | Load this GGUF, which may be sharded, or this config id. |
| `--prompt STR` | `Hello, world!` | Generate from this prompt. |
| `--prompt-file PATH` | None | Read the prompt from a file. |
| `--system-prompt STR` | None | Pass this system message to the chat template. |
| `--max-tokens N` | Until the model stops | Stop after this many tokens. |
| `--temp F` | Family default | Set the sampling temperature. `0` is greedy. |
| `--top-p F`, `--top-k N`, `--min-p F` | Family default | Set the sampling filters. `0` disables `--top-k`. |
| `--repetition-penalty F` | `0` | Set the repetition penalty. `0` disables it. |
| `--repetition-context-size N` | `20` | The repetition penalty looks back over this many tokens. |
| `--presence-penalty F`, `--frequency-penalty F` | `0` | Set the presence and frequency penalties. |
| `--xtc-probability F`, `--xtc-threshold F` | `0` | Set XTC sampling, which works on the text path only. |
| `--logit-bias JSON` | None | Add these biases to the logits, given as a map from token id to bias. |
| `--bias-rule RULE` | None | Apply a preset (`no_emoji`, `ascii_only`, `no_cjk`, `PRESET:SCOPE`) or JSON rule (`{preset, bias, scope}` or `{text, bias, scope, match}`). Repeatable. |
| `--text-bias JSON` | None | Compile a JSON map of words or phrases to biases or `{bias, scope, match}` objects against this model's tokenizer. |
| `--dry-multiplier F` | `0` | Set the DRY n-gram repetition penalty multiplier. `0` disables it. |
| `--dry-base F` | `1.75` | Set the DRY exponential base (must be at least 1.0). |
| `--dry-allowed-length N` | `2` | Minimum repeated token span length before DRY penalizes continuations. |
| `--dry-penalty-last-n N` | `-1` | Recent context tokens scanned by DRY (`-1` scans all tokens, `0` disables). |
| `--dry-sequence-breaker STR` | Newline, `:`, `"`, `*` | Reset DRY sequence matching at tokens matching this text. Repeat to replace defaults. |
| `--thinking-loop-damping F` | `0` | Adaptive damping inside thinking blocks for repeated backtrack pivots (`Wait`, `Hmm`, `Actually`, ...). `0` disables it. |
| `--thinking-soft-budget N` | Off | Start nudging the thinking close marker at sentence boundaries after N reasoning tokens. `-1` disables it. |
| `--stop STR` | None | Stop at this sequence. Repeat the flag for more sequences. |
| `--seed N` | None | Seed the sampler. |
| `--reasoning {show,hide,raw}` | `show` | `show` styles the thinking, `hide` prints only the answer, and `raw` passes everything through. |
| `--thinking {on,off,adaptive}` | Template default | Turn reasoning on, off or adaptive. With no template switch, `off` closes thinking as soon as it opens. |
| `--reasoning-effort LEVEL` | Template default | Set the reasoning depth on models that support levels. |
| `--thinking-budget N` | Unlimited | Cap reasoning tokens. |
| `--thinking-start-token STR`, `--thinking-end-token STR` | Detected | Set the model's reasoning markers when detection fails. |
| `--chat-template-config JSON` | None | Pass extra template variables, such as `'{"enable_thinking": false}'`. |
| `--profile NAME` | None | Apply a built-in intent or, with a config, a user profile, as `@NAME` on the positional argument does. |
| `--no-family-defaults` | Off | Do not apply the family's sampling defaults on a bare path. |
| `--config FILE` | The first default location | Resolve an id against this config. |
| `-v`, `--verbose` | Off | Print full load diagnostics instead of the spinner. |

In `--bias-rule` and `--text-bias`, `scope` is `all`, `thinking` or `answer`,
and `match` on text rules is `auto` or `exact`. On local `gmlx run` and
`gmlx chat`, pass an inline JSON object to set a custom bias or clear a rule
from a profile's `bias_rules`, such as
`--bias-rule '{"preset":"no_emoji","bias":0}'` (which drops `no_emoji` while
keeping other profile rules such as `no_cjk`), or
`--bias-rule '{"text":"As an AI","bias":-100,"scope":"answer","match":"exact"}'`.
Passing only non-zero `--bias-rule` flags replaces the profile list. With
`gmlx chat --server` or `--assistant`, `--bias-rule` always replaces the
server profile's `bias_rules` (including zero-bias entries).
`--text-bias` accepts numbers or rule objects per key, such as
`'{"Wait": {"bias": -1.5, "scope": "thinking"}, "As an AI": -100}'`.

These flags control memory. [KV cache quantization](kv-quantization.md)
covers kvarn and the models it declines, and
[Settings that limit memory](memory.md#settings-that-limit-memory) covers
the window sizes:

| Flag | Default | Meaning |
|------|---------|---------|
| `--max-kv-size N` | None | Cap the KV cache with a rotating window. Works with kvarn but not with affine `--kv-bits`, so `auto` picks kvarn. |
| `--kv-bits N` | Off | Quantize the KV cache to 2, 3, 4, 6 or 8 bits affine, or to 2, 3, 4, 5, 6 or 8 under kvarn, where it defaults to 6. |
| `--kv-group-size N` | `64` | Set the affine quantization group size. |
| `--kv-quant-scheme {auto,uniform,kvarn}` | `auto` | Pick the [scheme](kv-quantization.md#the-scheme-gmlx-picks) for the model, affine, or kvarn. |
| `--kv-tail-tokens N` | `1024` | Under kvarn, the newest N tokens stay fp16. N is a multiple of 128, and `0` disables the tail. |
| `--quantized-kv-start N` | `0` | Keep the cache in fp16 until it holds this many tokens, then quantize all of it. Not under kvarn. |
| `--prefill-step-size N` | `2048`, `8192` when streaming, `4096` for HY4 when streaming | Prefill in chunks of this many tokens. |
| `--dtype {auto,bfloat16,float16}` | `auto` | Set the activation width. `auto` picks float16 on M1 and M2. |

These flags control loading:

| Flag | Default | Meaning |
|------|---------|---------|
| `--arch NAME` | Detected | Override architecture detection. |
| `--hf-source ID_OR_DIR` | None | Take the config, processor and template from this repo or directory. |
| `--chat-template STR_OR_PATH` | The GGUF's | Replace the chat template with inline Jinja or a `.jinja` or `.txt` file. |
| `--no-chat-template` | Off | Pass the prompt verbatim. |
| `--no-remap` | Off | Keep raw GGUF tensor names. |
| `--no-zero-copy` | Off | Copy tensors out of the mmap instead of viewing them. |
| `--adapter PATH[:STRENGTH]` | None | Apply this GGUF LoRA adapter at load at this strength, 1 when left out, for text only. Repeat for more adapters. |
| `--control-vector PATH[:STRENGTH]` | None | Apply this GGUF control vector at load, for text only, at this strength (default 1, negative inverts). Repeat to sum vectors. |
| `--control-vector-layer-range START END` | All in file | Restrict `--control-vector` to 0-based blocks START..END inclusive (`1..n_layer-1`, matching llama.cpp). |
| `--control-vector-mode {add,project,clamp}` | `add` | Apply `--control-vector` as additive steering (`add`), orthogonal projection (`project`), or one-sided clamped suppression (`clamp`). |

These flags control multimodal input, as [Vision and audio](vlm.md)
describes. Under `--mmproj`, the bench and report flags and `--stream-cpu`
are refused:

| Flag | Default | Meaning |
|------|---------|---------|
| `--mmproj PATH` | None | Load this projector GGUF. |
| `--no-mmproj` | Off | Load the text model alone, without the `mmproj` that the config gives it. |
| `--image PATH_OR_URL` | None | Prepend these comma-separated images. |
| `--audio PATH_OR_URL` | None | Prepend these comma-separated audio files. The model needs an audio tower or a speech companion. |
| `--asr PATH` | Found beside the model | Speech companion GGUF that transcribes `--audio` for a model that reads audio through one, such as [Granite Switch](granite-switch.md). |
| `--no-asr` | Off | Pair no speech companion. |
| `--resize-shape N_OR_WxH` | Model default | Resize images before encoding. |

These flags save speech, on a model with speech output:

```sh
gmlx run omni.gguf --mmproj mmproj.gguf --speech-out reply.wav --prompt "Why is the sky blue?"
gmlx run omni.gguf --mmproj mmproj.gguf --tts --speech-out hello.wav --prompt "Good morning."
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--speech-out FILE.wav` | None | Save the reply as speech in this WAV file. The reply's text still prints. |
| `--tts` | Off | With `--speech-out`: read the prompt's text aloud and give no answer. |
| `--voice NAME` | `female` | With `--tts`: the voice, `female` or `male`. |
| `--speech-language NAME` | Read from the text | With `--tts`: the language of the text, as a name or a code such as `French` or `fr`. |

These flags inspect and benchmark:

| Flag | Default | Meaning |
|------|---------|---------|
| `--report-only` | Off | Print the load plan and the rendered prompt without building the model. |
| `--bench LIST` | None | Time prefill and decode in tok/s at these comma-separated prompt lengths. |
| `--bench-depths LIST` | None | Time decode at these context depths. |
| `--bench-runs N` | `2` | Time each length this many times and report the best. |
| `--bench-decode-tokens N` | `32`, `128` for depths | Decode this many tokens in each run. |
| `--bench-temp T` | `0` | Sample speculative bench runs at this temperature. |
| `--bench-chat-dataset DATASET` | Synthetic | Take bench prompts from this Hugging Face chat dataset, given as `id` or `id:split`. |

### Speculative decoding flags

[Speculative decoding](speculative-decoding.md) describes the drafters.
Speculation drops, with a warning, a flag it cannot honor, as
[Settings that speculation drops](speculative-decoding.md#settings-that-speculation-drops)
lists.

| Flag | Default | Meaning |
|------|---------|---------|
| `--speculative`, `--mtp` | Auto for an MTP head or a DeepSeek-V4 companion, off under `--stream-experts` | Force speculation on. |
| `--no-speculative`, `--no-mtp` | Off | Force plain decoding, which honors every flag. |
| `--draft-gguf PATH` | None, or the companion beside a DeepSeek-V4 file | Draft with this separate [drafter](glossary.md#drafter) GGUF, which implies `--speculative`. |
| `--native-mtp` | Off | Draft with the model's own head, even when a drafter is set. Forces speculation on. |
| `--draft-block-size N` | Drafter default | Set the block size of each round, which drafts N-1 tokens and checks them in one N-token target pass. |
| `--stochastic-mtp`, `--no-stochastic-mtp` | On | Accept sampled drafts by rejection sampling, which accepts more but is not token-identical. `--no-stochastic-mtp` accepts exact matches only. |
| `--typical-accept EPS` | `0` (off) | Relaxed [typical acceptance](speculative-decoding.md#typical-acceptance) threshold in 0 to 1, such as `0.15`, on sampled runs. Greedy stays exact. |

### Streaming flags

These flags run a model bigger than memory, as
[Models larger than memory](streaming.md) describes. Without them, `run`
and `chat` stream the experts of a MoE that does not fit in memory, as
[When a MoE streams its experts](streaming.md#when-a-moe-streams-its-experts)
describes.

| Flag | Default | Meaning |
|------|---------|---------|
| `--stream-experts` | Off | Stream the routed experts and lookup tables from disk, even on a model that fits. Attention and KV stay on GPU. |
| `--stream-cpu` | Off | Run the whole model on the CPU device from the page cache. |
| `--stream-fast-disk {auto,on,off}` | `auto` | Set the prefetch policy under `--stream-experts`. `auto` measures the drive at load. |
| `--prefill-feeder`, `--no-prefill-feeder` | On | Stage expert prefill directly from the GGUF. |
| `--decode-feeder`, `--no-decode-feeder` | On under `--stream-experts` | Decode from a wired expert [arena](glossary.md#arena) that keeps the experts the router picks most often. |
| `--gpu-keepwarm`, `--no-gpu-keepwarm` | On with the decode feeder | Keep GPU clocks high while a streamed model decodes, or turn that off. |
| `--moe-experts K` | Trained | Cap the router at K experts for each token, which is lossy. |
| `--moe-expert-mass P` | Off | Keep the smallest expert set covering share P of gate mass, which is lossy. |
| `--moe-expert-probe` | Off | Run lossless and print how many experts each token needed at candidate P values. `run` and `chat` only. |
| `--moe-miss-shed P` | Off | Drop experts that would miss the arena down to share P, which is lossy. |
| `--moe-layer-shed P` | Off | Skip a streamed layer's experts with probability P, which is lossy. |
| `--moe-prestage {ranked,keepers}` | `ranked` | `keepers` filters prestage predictions through the miss-shed policy, so it needs `--moe-miss-shed`. |

### Rope scaling flags

These flags run a model past its trained context. They take llama.cpp's
names and meanings, so a llama.cpp command line ports unchanged, and each
one wins over its key in the GGUF header:

| Flag | Default | Meaning |
|------|---------|---------|
| `--rope-scaling {none,linear,yarn}` | The header's, else `linear` | Pick the rope frequency scaling method. `none` turns the header's scaling off. |
| `--rope-scale N` | The header's, else 1 | Expand the context by a factor of N. |
| `--rope-freq-scale N` | The header's, else 1 | Expand the context by a factor of 1/N, the same value as `--rope-scale` spelled the other way. |
| `--rope-freq-base N` | The header's | Set the rope base frequency. |
| `--yarn-orig-ctx N` | The header's, else the trained context | Set the context the model was trained at. |
| `--yarn-ext-factor N` | 1 under yarn, else 0 | Set the extrapolation mix. `0` is full interpolation. |
| `--yarn-attn-factor N` | 1 | Scale the attention magnitude when `--yarn-ext-factor` is 0. |
| `--yarn-beta-fast N` | A mistral3 header's, else 32 | Set the low correction dimension. |
| `--yarn-beta-slow N` | A mistral3 header's, else 1 | Set the high correction dimension. |

```sh
gmlx run model.gguf --rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 262144
```

A YaRN factor from these flags extends the reported context to the original
context times the factor. A linear factor does not: requests still stop at
the trained context. A constant factor can cost quality on short prompts,
so pick the smallest factor that fits your context. A model whose rope gmlx
cannot scale yet refuses the flags at load, and so does a load with
`--hf-source`, whose config does not take them.

## gmlx chat

`gmlx chat` is an interactive chat in the terminal. Locally the model loads
once and each turn prefills only the new message. When the config's server
is running, a bare `gmlx chat` or one naming a served id becomes a client of
that server instead of loading a second copy. The commands, sessions,
rendering and themes are in [Chat](chat.md).

```sh
gmlx chat model.gguf --temp 0.7 --system-prompt "You are terse."
gmlx chat                          # the running server's default model
gmlx chat --assistant              # the tool-loop assistant on the server
```

These flags say where the model runs:

| Flag | Default | Meaning |
|------|---------|---------|
| `gguf`, positional | Server default | Chat with this GGUF, config id or served id. |
| `--server` | Auto when the server is running | Run as a plain client of the server. |
| `--assistant` | Off | Chat through the server's tool-loop assistant, with MCP tools and memory. |
| `--local` | Off | Load in-process even when the server is running. |
| `--base-url URL` | The managed server | Connect to this server, implying `--server`. |
| `--host H`, `--port P`, `--api-key KEY` | The managed server | Select the server and give its key, implying `--server`. |
| `--no-start` | Off | Never start the server, implying `--server`. |
| `--start-timeout S` | `180` | Wait this many seconds for an auto-start. |
| `--config FILE` | The first default location | Resolve an id against this config. |
| `--profile NAME` | None | Apply a built-in intent or user profile. |
| `--no-family-defaults` | Off | Do not apply the family's sampling defaults on a bare path. |

Slash commands in the chat change the system prompt, sampling, penalties,
`--reasoning`, `--thinking`, `--thinking-budget`, `--adapter` and
`--control-vector` strength as you go, as
[Use the adapter](lora.md#use-the-adapter) shows for `/adapter` and
[Control vectors](capture.md#control-vectors) shows for `/cvec`. The other
flags last for the whole chat.

These flags control display and sessions:

| Flag | Default | Meaning |
|------|---------|---------|
| `--render {auto,plain,lite,rich}` | `auto` | Pick how replies render their Markdown. |
| `--theme NAME` | The config's `theme:`, else `dark` | Set the color theme. |
| `--colorblind` | Off | Use colorblind-friendly accents on any theme. |
| `--no-history` | Off | Do not read or write the prompt history file. |
| `--no-autosave` | Off | Do not save the session after each turn. |
| `--resume [NAME]` | Off | Resume a saved session, this model's latest when the flag is bare. |
| `-v`, `--verbose` | Off | Print full load diagnostics. |

These [`gmlx run`](#gmlx-run) flags mean the same as they do there:

| Group | Flags shared with `run` |
|-------|-------------------------|
| Generation | `--system-prompt`, `--max-tokens`, `--temp`, `--top-p`, `--top-k`, `--min-p`, `--seed`, `--stop`, `--logit-bias`, `--xtc-probability`, `--xtc-threshold` |
| Bias rules | `--bias-rule`, `--text-bias` |
| Penalties | `--repetition-penalty`, `--repetition-context-size`, `--presence-penalty`, `--frequency-penalty` |
| DRY penalty | `--dry-multiplier`, `--dry-base`, `--dry-allowed-length`, `--dry-penalty-last-n`, `--dry-sequence-breaker` |
| Reasoning | `--reasoning`, `--thinking`, `--reasoning-effort`, `--thinking-budget`, `--thinking-start-token`, `--thinking-end-token` |
| Thinking steering | `--thinking-soft-budget`, `--thinking-loop-damping` |
| Loading | `--arch`, `--hf-source`, `--chat-template`, `--no-chat-template`, `--chat-template-config`, `--no-remap`, `--no-zero-copy` |
| Adapters and steering | `--adapter`, `--control-vector`, `--control-vector-layer-range`, `--control-vector-mode` |
| Memory | `--max-kv-size`, `--kv-bits`, `--kv-group-size`, `--kv-quant-scheme`, `--kv-tail-tokens`, `--quantized-kv-start`, `--prefill-step-size`, `--dtype` |
| Multimodal | `--mmproj`, `--no-mmproj`, `--asr`, `--no-asr`, `--resize-shape` |
| Speculation | `--speculative`, `--mtp`, `--no-speculative`, `--no-mtp`, `--draft-gguf`, `--native-mtp`, `--draft-block-size` |
| Speculative acceptance | `--stochastic-mtp`, `--no-stochastic-mtp`, `--typical-accept` |
| Streaming | `--stream-experts`, `--stream-cpu`, `--stream-fast-disk` |
| Streaming feeders | `--prefill-feeder`, `--no-prefill-feeder`, `--decode-feeder`, `--no-decode-feeder`, `--gpu-keepwarm`, `--no-gpu-keepwarm` |
| Lossy streaming | `--moe-experts`, `--moe-expert-mass`, `--moe-expert-probe`, `--moe-miss-shed`, `--moe-layer-shed`, `--moe-prestage` |
| Rope scaling | `--rope-scaling`, `--rope-scale`, `--rope-freq-base`, `--rope-freq-scale` |
| YaRN | `--yarn-orig-ctx`, `--yarn-ext-factor`, `--yarn-attn-factor`, `--yarn-beta-slow`, `--yarn-beta-fast` |

A server client refuses `--adapter`, `--control-vector`,
`--control-vector-layer-range`, `--control-vector-mode`, `--mmproj`,
`--no-mmproj`, `--asr`, `--no-asr`, `--chat-template`, `--no-chat-template`,
`--chat-template-config` and the rope scaling flags, and ignores the other
loading, memory, speculation and streaming flags. A base model with no
chat template needs `--chat-template` or `--no-chat-template`.

## gmlx launch

`gmlx launch` points a coding agent or chat app at a gmlx server, starts
the server if none is reachable, and runs the tool. It never installs the
tool on the Mac, and [container mode](launch-container.md) installs it in
the container's image.

[Agents and chat apps](launch.md) describes each client, and
`gmlx launch CLIENT --help` ends with its install command. A
[custom agent](launch-agents.md) launches by its name and always runs in a
container. `gmlx launch --help` lists your agents.

```sh
gmlx launch opencode
gmlx launch pi --model qwen3.8-27b-ud-q6@coding
gmlx launch claude-code --container --model qwen3.8-27b-ud-q6
gmlx launch open-webui
gmlx launch omp --config-only
gmlx launch claude-code -- --continue
```

| Flag | Default | Meaning |
|------|---------|---------|
| `client`, positional | None | Launch a [client](launch.md#the-clients), such as `opencode`, `open-webui` or `comfyui`, `menubar`, or a [custom agent](launch-agents.md). |
| `--model ID[@profile]` | An agent's `model`, else the server's default | Point the tool at this served model, which the server keeps loaded through its idle timeout. |
| `--base-url URL` | None | Connect to this server, which is never auto-started. |
| `--host H`, `--port P` | The managed server | Select the server. |
| `--api-key KEY` | The running server's `server.api_key` | Write this key to the tool's native config field. Without a key, tools that require one get the provider id. |
| `--provider-id NAME` | `gmlx` | Write this provider id into the tool's config. |
| `--config-path PATH` | The client's location | Write the tool config here, as [How a launch works](launch.md#how-a-launch-works) lists. hermes and container mode refuse it. |
| `--config-only` | Off | Write the config and print the run command without running it. In container mode, print the `container run` command. |
| `--no-start` | Off | Never start a server. |
| `--start-timeout S` | `0`, no limit | Cap the auto-start wait. |
| `--no-keep` | Off | Let `--model`, or an agent's `model` setting, unload while idle. |
| `--dsh-profile NAME` | `gmlx` | Boot this dsh profile with the gmlx overlay, as [dsh](launch.md#dsh) describes. |
| `--comfyui-dir DIR` | The folder used last, else `~/ComfyUI`, else the ComfyUI found | Put the gmlx nodes into the ComfyUI in this folder and run it on its `.venv` or `venv`, as [ComfyUI](comfyui.md) describes. |
| `--container`, `--no-container` | The config's `enabled` | Run the client in an Apple container, or on the Mac, as [Container mode](launch-container.md) describes. |
| `--mount PATH[:DST][:ro]` | None | Share another folder with the container, beside the configured [mounts](config.md#launchcontainermounts). Repeatable. |
| `--mount-cwd`, `--no-mount-cwd` | The config's [`mount_cwd`](config.md#launchcontainermount_cwd) | Share the current folder with the container, or not. |
| `--image REF` | The configured image | Run this image in the container, as [A ready-made image](container-images.md#a-ready-made-image) describes. |
| `--rebuild` | Off | Rebuild the client's image, or pull an `image:` reference again. |
| `--update` | Off | Update already-installed container images (or only the named client or agent) and start nothing. Combine with `--rebuild` or `--config-only`. |
| `--reseed` | Off | Copy each [seed](config.md#launchcontainerclientsseed) into the [private home](glossary.md#private-home) again, over its old copy. |
| `--seed-instructions` | Off | Also seed the client's instruction and skill files, as [Instructions and skills](container-access.md#instructions-and-skills) lists. |
| `--network {default,none}` | The config's [`network`](config.md#launchcontainernetwork) | Set the container's network for this launch. |
| `--cpus N` | The config's [`cpus`](config.md#launchcontainercpus) | Override the CPU count for the container VM for this launch. |
| `--memory SIZE` | The config's [`memory`](config.md#launchcontainermemory) | Override the memory size for the container VM, such as `8G` or `6144M`. |
| `--env NAME[=VALUE]` | None | Pass an environment variable into the container, beside [`env`](config.md#launchcontainerenv). Repeatable. |
| `--forward PORT` | None | Forward a Mac loopback port into the container, beside [`forward`](config.md#launchcontainerforward). Repeatable. |
| `--shell` | Off | Open a shell instead of the client, in the project's running session if any. |
| `--remove-home` | Off | Ask, then remove the project's private home and the volumes only it uses, and start nothing. |
| `--detach` | Off | Start the session of Open WebUI, a dsh web profile or a custom agent in the background. |
| `--stop` | Off | End the project's session, and start nothing. |
| `--list` | Off | List the sessions of every client and agent, or of the one named, and start nothing. |
| `--forget-share PATH` | None | Remove `PATH` and each folder in it from the [share history](container-security.md#the-share-history), and start nothing. |
| `-- ARGS` | None | Pass the arguments after `--` to the client, after the arguments `launch` adds. |

The flags from `--mount` to `--stop` work only in a container, and each
turns on container mode by itself. [Container sessions](container-sessions.md)
covers `--detach`, `--stop`, `--list` and `--shell`. Once the client runs,
`launch` exits with the client's status. Its own codes are in
[Launch exit codes](#launch-exit-codes).

### launch menubar

`gmlx launch menubar` runs the macOS menu bar app directly, although a
background `serve` starts it automatically. What it shows is in
[Menu bar app](menubar.md).

| Flag | Default | Meaning |
|------|---------|---------|
| `-f`, `--foreground` | Off | Run the event loop in this process. |
| `--stop` | Off | Quit a detached menu bar app. |
| `--url URL` | The managed server | Track the server at this URL. |
| `--host H`, `--port P` | The managed server | Track the server at this host and port. |
| `--api-key KEY` | The managed server's | Send this key to a keyed server whose config the app cannot read. |
| `--interval S` | `4` | Poll the server at this interval in seconds. |

## gmlx pull

`gmlx pull` downloads a model. With no name it opens a picker of the
recommended models for this Mac. With a name it pulls that model at the
quality tier for this Mac's memory, with image input and faster replies
where they fit, and registers the name so `gmlx chat <name>` runs it. An
`hf:` reference or a URL pulls any GGUF, and an image model name pulls an
image model.

```sh
gmlx pull                                  # pick a recommended model for this Mac
gmlx pull qwen3.8-27b                      # pull one by name
gmlx pull qwen3.8-27b --quant balanced --no-vision --no-drafter
gmlx pull --list                           # the recommendations as text
gmlx chat qwen3.8-27b
gmlx pull hf:unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q6_K.gguf
gmlx pull hf:org/gemma-3-27b-GGUF/gemma-3-27b-Q4_K_M.gguf mmproj-F16.gguf
gmlx pull z-image-turbo
```

`gmlx pull --list` prints the same models as a table, the recommended ones
first, each at its default quality tier for this Mac, and the image models
after them with the quants for this Mac:

```text
Recommended for this Mac
  NAME                      DOWNLOAD  IMAGES  GOOD FOR
  qwen3.8-flash-next         88.6 GB  yes     documents, code and tool calls
  ornith-1.5-122b            75.1 GB  yes     coding

Image models
  NAME                      DOWNLOAD  IMAGES  GOOD FOR
  z-image-turbo              15.6 GB          fast images, edits one picture
  flux-3-klein                9.8 GB          fast images, edits from photos
```

`gmlx pull --list -v` adds each model's tiers under its row, and `gmlx pull
<name> --list` prints one model's tiers and how much context each leaves room
for. Context is how much text the model can keep in view. 1K tokens is
roughly 750 words.

```text
Qwen3.8-27B  27B  Apache 2.0
Strong at long documents, code and tool calls.
Steady for a 27B, with faster replies on by default.

Quality
  fastest   Q4_0               15.0 GB  room for ~256K
  balanced  UD-Q4_K_M          15.3 GB  room for ~256K
  high      UD-Q6_K            20.5 GB  room for ~256K  default
  xhigh     Q8_0               27.1 GB  room for ~256K
Extras: image input 0.9 GB, faster replies 1.9 GB
Room for about 256K tokens of context.
gmlx pull qwen3.8-27b
```

Each tier is one file of the model's repository:

| Tier | File |
|------|------|
| `fastest` | Q4_0, or IQ4_XS for a mixture-of-experts model |
| `balanced` | Q4_K_M |
| `high` | Q6_K |
| `xhigh` | Q8_0 |

A tier the repository does not ship is absent, and a smaller `compact`
quant appears where no tier fits. A mixture-of-experts model larger than
this Mac's memory is listed as running from the SSD, and `pull` says so
before it downloads one, as [Models larger than memory](streaming.md)
describes.

Faster replies come from a drafter file the pull takes beside the model,
as [Speculative decoding](speculative-decoding.md) describes. For
`qwen3.8-flash-next` it is the Q6_K file of Inco AI's DFlash 2 drafter.

A pull by name registers the model under its id and adds the name as an
alias, marked `set by gmlx pull` in the config, so `gmlx chat <name>` and a
request with `"model": "<name>"` find it. A later pull of the same name at
another tier moves the alias and leaves the earlier file on disk.

The recommended models:

| Name | Params | License | Good for |
|------|--------|---------|----------|
| `lfm3-1.7b` | 1.7B | LFM Open License v1.0 | chat on a small Mac |
| `lfm3-vl-2b` | 2B | LFM Open License v1.0 | images and video on a small Mac |
| `lfm3-audio-2b` | 2B | LFM Open License v1.0 | voice chat and transcription |
| `lfm3-omni-2b` | 2B | LFM Open License v1.0 | voice chat, images and video |
| `d1-2b` | 2B | LFM Open License v1.0 | decisions: text, images |
| `d1-omni-2b` | 2B | LFM Open License v1.0 | decisions: text, images, audio |
| `qwen3.5-4b` | 4B | Apache 2.0 | chat and questions about images |
| `ternary-bonsai-2-9b` | 9B | Apache 2.0 | chat on a small Mac |
| `nemotron-3.5-bolt-e4b` | E4B | NVIDIA Open Model License | tool calls and voice assistants |
| `ornith-1.5-9b` | 9B | MIT | coding |
| `qwen3.5-9b` | 9B | Apache 2.0 | chat with a long context |
| `gemma-4-12b` | 12B | Apache 2.0 | general chat |
| `k2-horizon-7b` | 7B | Apache 2.0 | chat with a 512K context |
| `granite-switch-4.1-8b` | 8B | Apache 2.0 | chat, decisions and audio |
| `gemma-4-26b-a4b` | 26B-A4B | Apache 2.0 | general chat |
| `inkling-2-mini` | 26B-A3.4B | Apache 2.0 | reasoning chat with images |
| `qwen3.8-27b` | 27B | Apache 2.0 | documents, code and tool calls |
| `ternary-bonsai-2-27b` | 27B | Apache 2.0 | 27B-class chat on a small Mac |
| `granite-switch-4.1-30b` | 30B | Apache 2.0 | chat, decisions and audio |
| `qwen4-35b-a3b` | 35B-A3B | Apache 2.0 | chat, code and images |
| `k2-horizon-mova-36b-a4b` | 36B-A4B | Apache 2.0 | chat with a 512K context |
| `ornith-1.5-122b` | 122B-A10B | MIT | coding |
| `nemotron-3.5-transcribe` | 30B-A4B | OpenMDW-1.1 | transcription and speech |
| `nemotron-3.5-super-vl` | 120B-A12B | NVIDIA Open Model License | long documents and images |
| `qwen3.8-flash-next` | 177B | Qwen Community License | documents, code and tool calls |
| `ripple-65b` | 65B | Apache 2.0 | reasoning and chat, long context |
| `glm-5.3-flash` | 321B | MIT | coding and agents |
| `deepseek-v4-flash-0731` | 284B | MIT | chat and code |
| `deepseek-v4.1-flash-1214` | 748B-A16B | MIT | code and agents, 1M context |
| `glm-5.3` | 754B | GLM-5.3 License | top coding and agents |

Image model names (`z-image-turbo`, `qwen-image`, `qwen-image-turbo`,
`krea-2-turbo`, `flux-2-klein`, `flux-2-klein-base`, `flux-2-klein-9b`,
`flux-2-klein-base-9b`, `flux-2-klein-9b-kv`, `flux-3-klein`,
`flux-3-klein-base`, `moss-image`, `moss-image-base`, `minimax-h3-image`)
download their DiT, text encoder and VAE, verify the VAE sha256, pack it
to GGUF, and register an `image_models` entry:

- Quants default to your Mac's memory class (see
  [Models and quants](images.md#models-and-quants)), and
  `gmlx pull <name> --list` prints available quants and download sizes
  without downloading.
- On Macs under 16 GB (or under 32 GB for `minimax-h3-image`), `pull`
  stops and reports the memory requirement unless `--quant` is passed. If
  the parts exceed memory together, the plan shows peak image memory.
- Matching text encoders and packed VAE GGUFs already on disk (including
  shared autoencoders such as an earlier F32 FLUX.2 VAE pack) are reused.
- `pull` prints each model's license before downloading. `flux-2-klein-9b`,
  `flux-2-klein-base-9b` and `flux-2-klein-9b-kv` are non-commercial only
  (see [Licenses](images.md#licenses)).

When multiple matching encoders exist on disk, `pull` prefers the quant
for your Mac, then an existing chat model (shared by id so the server
loads its weights once), then the file nearest the DiT. For Qwen-Image
2.1, sharing a chat model requires its `mmproj`. Otherwise the entry
records the encoder path and the vision tower that `pull` downloads.

| Flag | Default | Meaning |
|------|---------|---------|
| `REF`, positional | None | Nothing opens the picker. Otherwise a model name, an image model name, or `hf:<org>/<repo>/<file.gguf>[@rev]` references and URLs. |
| `--list` | Off | Print the recommended models and the image models for this Mac, or one model's quality tiers or quants, and download nothing. |
| `--verbose`, `-v` | Off | With `--list`, add each model's quality tiers, their sizes and room for context, and its extras. |
| `--quant QUANT` | The tier for this Mac | A model name: a quality tier, `fastest`, `balanced`, `high` or `xhigh`, or a quant name such as `Q6_K`. An image model name: the DiT quant. |
| `--vision`, `--no-vision` | On where it fits | Download the model's projector for image input, or leave it out. On a model that hears or speaks, it also carries audio and speech. |
| `--drafter`, `--no-drafter` | On where it fits | Download the model's companion file for faster replies, or leave it out. |
| `--to DIR`, `--out DIR` | The first `model_dirs` root | Download into this folder instead, with no repo subfolder. A file outside every `model_dirs` root is not added to the config. |
| `--config FILE` | The first default location | Read `model_dirs` from this config. With no config at all, a pull by name or from the picker asks for a model folder and writes one. |
| `--force` | Off | Download even when the header check, the disk-space check or the chip check of an image model fails. |
| `--no-register` | Off | Do not add the file to the config. |
| `--verify` | Off | Check each file's sha256 against Hugging Face, files already on disk too, and download again any that differ. |
| `--hf-source ID` | None | Treat the architecture as loadable with this config override. |
| `--max-mb N` | `128` | Cap the header range read. |
| `--json` | Off | Emit each verdict as JSON before downloading. With no name, or with `--list`, the recommendations as JSON. |
| `--encoder-quant QUANT` | The one for this Mac's memory | Image models: download the text encoder at this quant. Without it, a matching encoder on disk is used at any quant. |
| `--only PARTS` | All three | Image models: pull only these parts, a comma list of `dit`, `encoder` and `vae`. |
| `--keep-source` | Off | Image models: keep the safetensors VAE after packing it. |

Inside a `model_dirs` root, downloads go under `<org>__<repo>/`. An
interrupted `pull` resumes on the next run. A gated or private repo needs a
token in `HF_TOKEN`, or one stored by `hf auth login`. The retry settings
are in [Environment variables](env-vars.md).

### Update a model you already pulled

`pull` downloads from the latest commit of the repository. Run the same pull
again to get a quant its publisher has updated. A file whose size changed
downloads again, and the old copy stays in use until the new one is
complete:

```text
  Qwen3.8-27B-UD-Q6_K.gguf: the copy on disk differs from Hugging Face, downloading the current file
```

An update needs room for the new copy beside the old one until the
download completes. If the disk cannot fit both, `pull` stops before
downloading, reports the shortfall, and prints the `gmlx rm` command or
files to delete to free space.

A publisher can also change a file without changing its size. `--verify`
catches that by checking each file's sha256, which reads every file in
full:

```sh
gmlx pull qwen3.8-27b --verify
```

## gmlx validate

`gmlx validate` reports from the header alone whether a GGUF will load. A
remote file is range-read, so the check downloads a few megabytes. The
report names the architecture, the quant codecs, the total size, whether it
fits this Mac's RAM and, for a MoE model, the streaming plan and whether
its experts stay in memory with the memory free now. For
[planar INT8 GGUFs](planar-int8.md), it also checks the layout metadata and
verifies that every `I8` weight has a matching `.qscale` tensor. Companion
GGUFs (vision or audio projectors, LoRA adapters, control vectors and
drafters) are identified by role, checked for loadable codecs, and exit 0
when usable.

```sh
gmlx validate ~/models/Qwen3.8-27B-UD-Q6_K.gguf
gmlx validate hf:unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q6_K.gguf
gmlx validate hf:unsloth/NVIDIA-Nemotron-3-Super-120B-A12B-GGUF     # lists the quants
gmlx validate https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/main/Qwen3.8-27B-UD-Q6_K.gguf
```

| Ref form | Example |
|----------|---------|
| Local path | `~/models/model.gguf` |
| `hf:` file | `hf:org/repo/path/file.gguf`. An `@<revision>` suffix is optional. |
| `hf:` folder | `hf:org/repo/UD-Q5_K_M`. A single model inside resolves, and several are listed. |
| `hf:` repo | `hf:org/repo`. Each quant is listed as a complete ref. |
| Hugging Face page | A `blob`, `tree` or `resolve` link is rewritten to the file or folder. |
| Direct URL | `https://host/path/file.gguf` |

| Flag | Default | Meaning |
|------|---------|---------|
| `ref`, positional | Required | Check this file, folder, repo or URL. |
| `--arch NAME` | Detected | Override architecture detection. |
| `--hf-source ID` | None | Treat the architecture as loadable with this config override. |
| `--max-mb N` | `128` | Cap the header range read. |
| `--json` | Off | Emit the verdict as JSON, including `template_controls` (supported thinking modes and reasoning effort controls) for text models. |

Plain text output omits template control details. With `--json`, text
models include a `template_controls` object (companion, image, and speech
GGUFs set `template_controls` to `null`):

| Key | Type | Meaning |
|-----|------|---------|
| `has_template` | boolean | True when the GGUF or bundled template provides a chat template. |
| `thinking_var` | string or `null` | Template variable for `--thinking` (`enable_thinking`, `thinking`, `thinking_mode`, `reasoning_effort`, or `null`). |
| `thinking_modes` | list of strings | Supported `--thinking` values (`on`, `off`, `adaptive`). |
| `off_by_budget` | boolean | True when `--thinking off` uses a zero thinking budget instead of a template flag. |
| `reasoning_effort_var` | string or `null` | Template variable for `--reasoning-effort` (such as `reasoning_effort` or `reasoning_strength`). |
| `reasoning_effort_levels` | list of strings | Allowed effort level names when the template constrains them, or empty if unconstrained. |
| `reasoning_effort_constrained` | boolean | True when the template restricts effort to specific level names or branches. |
| `supports_numeric_effort` | boolean | True when the template accepts numeric effort budgets (such as `0` to `0.99` on Inkling 2). |

## gmlx rm

`gmlx rm` deletes a model's GGUF files, partial downloads, the old copy an
interrupted update left, and companions, and removes its entry, aliases
and default from the config. A file another model still uses is kept. `rm`
prints the plan and asks before it deletes anything.

An image model id removes its DiT, VAE, text encoder and vision tower. A text encoder
that is a chat model, or that another image model uses, is kept, and `rm`
refuses a chat model that an image model uses as its encoder, or that an
image or video model names as its `upsampler`.

A video model id removes its entry and its DiT, text encoder, vision
tower, VAEs and preview decoder, keeping the files another entry uses:
h3, h3-fast and h3-base share their DiT, encoder and VAEs, and fasth3
shares their encoder and VAEs. Its LoRAs stay.

```sh
gmlx rm old-model
gmlx rm old-model --yes
gmlx rm old-model --keep-files
```

| Flag | Default | Meaning |
|------|---------|---------|
| `ID`, positional | Required | Remove the model with this id, alias or discovered id. |
| `--config FILE` | The first default location | Read this config. |
| `--keep-files` | Off | Remove only the config entry. |
| `--yes` | Off | Skip the confirmation. Required without a terminal. |
| `--json` | Off | Emit the result as JSON. Needs `--yes`. |
| `--no-reload` | Off | Do not signal a running server to re-read the file. |

## gmlx sync-models

`gmlx sync-models` rescans the model directories and updates the `models`
block to match disk. Existing entries keep their comments and edits,
entries whose file is gone are dropped, and new files are added. Run it
after adding files by hand or pulling with `--no-register`. An image DiT
found with its text encoder and VAE is added to `image_models`.

New entries go at the top of the block, below the block's own comment.
When a blank line sets that comment apart, the lines after the last blank
line belong to the first entry and stay with it. Without a blank line,
the lines from the first entry's sampling comment on stay with it.

```sh
gmlx sync-models
gmlx sync-models --from-hf-cache
gmlx sync-models --dry-run
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--config FILE` | The first default location | Read this config. |
| `--models-dir DIR` | The config's `model_dirs` | Scan this directory. Repeat the flag for more directories. |
| `--from-hf-cache`, `--hf-cache` | The config's `hf_cache` | Also reconcile the Hugging Face cache. |
| `-r`, `--recursive`, `--no-recursive` | Deep | Descend into subdirectories. |
| `--dry-run` | Off | Print the plan without writing. |
| `--add-companions` | Off | Add an `mmproj` or drafter that the scan pairs with an entry that has no such key. |
| `--no-reload` | Off | Do not signal a running server to re-read the file. |

An entry on an unmounted drive is kept and reported, not dropped.

`--add-companions` gives an existing entry the vision companion or the
drafter that a scan pairs with it, such as one downloaded after the
model. It never changes an `mmproj` or `draft_gguf` key that the entry
has, and it leaves an entry alone when the key is there but commented
out. It adds no drafter to an entry set to `speculative: false`, and a
drafter it adds is marked `speculative: auto`, as a scan marks one, so
a load leaves it out when it does not fit beside the experts. Each
companion line it adds carries a comment that says so. Without the flag, a sync
adds no companion to an entry it keeps, and its plan prints a `hint:`
line for each companion it would add. `gmlx pull` prints the same hint
for a companion it leaves out.

A scan writes `stream: experts` for a MoE model whose weights are larger
than 90% of the GPU working set, with a comment that says so. A model that
fits without its lookup tables is not marked, since it keeps its
experts in memory without the key. Each sync checks a marked model again
and drops the key once the model fits, such as after you raise the GPU
wired limit, and `gmlx doctor` warns about a key that a sync would drop. A
`stream` key you wrote stays.

## gmlx ps

`gmlx ps` shows the models resident in a running server, with the id,
kind (`chat` or `image`), size, idle time, TTL, pinned and kept state,
and path of each.

| Flag | Default | Meaning |
|------|---------|---------|
| `--url URL` | The managed server | Query the server at this base URL. |
| `--host H`, `--port P` | The managed server | Select the server. |
| `--api-key KEY` | The `GMLX_API_KEY` variable | Send this key to a keyed server. |
| `--json` | Off | Emit JSON. |
| `--image` | Off | Show only the resident image models. |

## gmlx systemone

`gmlx systemone` sends a JSON file holding a `/v1/systemone` request body
to a running server and prints one line per question. The body is
described in [Structured decisions](decisions.md). With `--model` it loads
the GGUF itself and answers offline, with no server.

```sh
gmlx systemone ticket.json
gmlx systemone ticket.json --model diffusiongemma-Q4_K_M.gguf
gmlx systemone ticket.json --model OpenJev-Q4_K_M.gguf
```

A yes or no answer prints as its probability, a choice as the chosen
option with its [confidence](decisions.md#reading-the-answers), and a
score as the expected level with its confidence. A question skipped by
`ask_if` prints `skipped`.

| Flag | Default | Meaning |
|------|---------|---------|
| `REQUEST.json`, positional | Required | Send the request body in this file. |
| `--url URL` | The managed server | Query the server at this base URL. |
| `--host H`, `--port P` | The managed server | Select the server. |
| `--api-key KEY` | The `GMLX_API_KEY` variable | Send this key to a keyed server. |
| `--model GGUF` | None | Answer offline on this GGUF path or configured model id. Not with `--url`, `--host` or `--port`. |
| `--config FILE` | The first default location | Take an offline run's model ids and `server.systemone` settings from this config. Needs `--model`. |
| `--seed N` | The request's `seed` | Replace the request's seed. |
| `--json` | Off | Print the whole response body as JSON. |

## gmlx profiles

`gmlx profiles` prints the family sampling table with its intents, then the
config's user profiles and each model's family. With a model id it prints
that model's resolved sampling for its base and each intent.

```sh
gmlx profiles
gmlx profiles qwen3.8-27b-ud-q6
```

| Flag | Default | Meaning |
|------|---------|---------|
| `model`, positional | None | Resolve this model id or alias. |
| `--config FILE` | The first default location | Read this config. |
| `--json` | Off | Emit JSON. |

## gmlx talk

`gmlx talk` holds a voice chat with a served model. Say the wake phrase,
speak, and the reply streams back as speech. The server needs `stt` and
`tts` configured. Setup and the in-session keys are in
[Voice chat](talk.md).

```sh
gmlx talk
gmlx talk qwen3 --voice bf_emma
gmlx talk --mode vad
gmlx talk --once
```

Most flags override the key of the same name in the
[`talk` block](config.md#voice).

| Flag | Default | Meaning |
|------|---------|---------|
| `model`, positional | The server's default model | Talk to this served model, with an optional `@profile`. |
| `--mode {wake,vad,ptt,text}` | `wake` | Set how a turn starts. |
| `--once` | Off | Hold one exchange without the wake gate, then exit. |
| `--wake-word PHRASE` | `hey assistant` | Wake on this English phrase, which needs no training. |
| `--wake-threshold X` | `0.3` | Set the wake sensitivity from 0 to 1. A higher value means fewer false wakes. |
| `--vad-threshold X` | `0.6` | A frame counts as speech above this probability. |
| `--vad-silence-ms MS` | `550` | This much trailing silence ends an utterance. |
| `--min-speech-ms MS` | `300` | Discard utterances shorter than this. |
| `--voice NAME` | The server's default | Speak with this TTS voice. |
| `--list-voices` | Off | List the server's voices and exit. |
| `--speed X` | `1.0` | Set the speech speed, from 0.25 to 4. |
| `--no-chime` | Off | Disable the wake and idle sounds. |
| `--input-device D`, `--output-device D` | System default | Pick the audio devices by name substring or index. |
| `--list-devices` | Off | List audio devices and exit. |
| `--system TEXT` | The talk default | Set the spoken persona. |
| `--language L` | Detected | Pass this language hint to Whisper. |
| `--max-tokens N` | Until the model stops | Cap each reply at this many tokens. |
| `--brain {chat,assistant}` | `chat` | Use plain chat, or the assistant with tools and memory. |
| `--base-url URL` | The managed server | Connect to this server, which also runs the speech services. |
| `--host H`, `--port P`, `--api-key KEY` | The managed server | Select the server and give its key. |
| `--no-start` | Off | Never start the server. |
| `--start-timeout S` | `180` | Wait this many seconds for an auto-start. |
| `--config PATH` | The first default location | Read the `talk` block from this YAML file. |

## gmlx train

`gmlx train` trains a LoRA adapter on a quantized GGUF base and writes it
as a GGUF adapter. The base stays quantized, so a model that does not fit
in fp16 can still be fine-tuned. The walkthrough is in
[LoRA adapters](lora.md).

```sh
gmlx train base-Q8_0.gguf --data ./my-data --adapter-out my-lora.gguf
gmlx run base-Q8_0.gguf --adapter my-lora.gguf --prompt "..."
```

| Flag | Default | Meaning |
|------|---------|---------|
| `model`, positional | Required | Train on this base GGUF or config id. |
| `--data PATH_OR_ID` | Required | Train on a directory with `train.jsonl` and optional `valid.jsonl`, or on a Hugging Face dataset id. |
| `--adapter-out PATH` | Required | Write the adapter here. |
| `--config FILE` | The first default location | Resolve an id against this config. |
| `--iters N` | `150` | Train for this many iterations. |
| `--batch-size N` | `4` | Train on batches of this size. |
| `--num-layers N` | `8` | Adapt this many top transformer layers. |
| `--keys LIST` | All dense projections in target layers | Adapt comma-separated layer-relative module paths, or `all` for architecture-aware dense discovery (refuses heads, embeddings, mixed `all`, unmatched). |
| `--rank N` | `8` | Set the LoRA rank. |
| `--scale F` | `20.0` | Set the LoRA scale. Alpha is scale times rank. |
| `--dropout F` | `0.0` | Set the LoRA dropout, below 1. |
| `--learning-rate F` | `1e-4` | Set the Adam learning rate. |
| `--lr-schedule NAME` | `constant` | Choose `constant` or `cosine` learning-rate schedule over `--iters`. |
| `--warmup-steps N` | `0` | Ramp the learning rate linearly over this many steps, at least 0 and below `--iters`. |
| `--min-lr-ratio F` | `0.1` with cosine | Set the cosine learning-rate floor as a fraction of `--learning-rate` in `[0, 1]`, refused with `constant`. |
| `--grad-clip F` | `0.0` | Clip global L2 gradient norm at this threshold, or `0` to disable. |
| `--max-seq-length N` | `2048` | Cap training sequences at this many tokens. |
| `--mask-prompt` | Off | Compute loss only on completions or the final assistant turn. Refused on plain text datasets. |
| `--thinking MODE` | Model template default | Set thinking template mode (`on`, `off`, or `adaptive`) on chat or prompt/completion datasets, refused if unsupported or a no-op. |
| `--reasoning-effort LEVEL` | Model template default | Set reasoning effort on chat or prompt/completion datasets for models that grade thinking depth, refused if unsupported or a no-op. |
| `--val-batches N` | `25` | Use this many validation batches per eval, `-1` for the full set, or `0` to skip validation. |
| `--steps-per-report N` | `10` | Report the training loss every N steps. |
| `--steps-per-eval N` | `200` | Validate every N steps. |
| `--seed N` | `0` | Seed the random number generator. |
| `--hf-source ID` | None | Fall back to this repo for the tokenizer and config, which is rarely needed. |
| `--grad-checkpoint` | Off | Recompute activations in backward to save memory. Needs `--dropout 0`. Refused on Kimi K3, DeepSeek-V4.1, Inkling 2, Hy4, Hy4-flash, NemoChonk. |

The data can be chat messages, prompt and completion pairs, or plain text,
in the formats mlx-lm's trainer accepts. `--mask-prompt`, `--thinking`, and
`--reasoning-effort` require a chat template and chat or prompt/completion
records (refused on plain `text`). On templates whose thinking switch only
affects the generation prompt (such as Qwen3), `--thinking` requires
`--mask-prompt` and is refused without it. Conflicting `--thinking` and
`--reasoning-effort` values are refused.

## gmlx rl

`gmlx rl` trains a LoRA adapter (or a control vector with `--adapter-type
cvec`) with single-turn or multi-turn RLVR (Dr.GRPO, GRPO, or DAPO),
preference optimization (DPO or SimPO), or forward-only Evolution
Strategies (ES, resident or `--stream-experts`) over a frozen GGUF base
and exports a GGUF file. See [Reinforcement learning](rl.md),
[Preference optimization and SFT continuation](rl-preference.md), and
[RL reference](rl-reference.md) for worked steps, protocols, and
`--init-adapter` details.

```sh
gmlx rl base-Q8_0.gguf --prompts prompts.jsonl --reward verifier.py:score \
    --adapter-out rl-lora.gguf --algo dr_grpo --steps 50
gmlx rl base-Q8_0.gguf --prompts prompts.jsonl --env-cmd "python3 env_worker.py" \
    --adapter-out mt-lora.gguf --algo dr_grpo --max-turns 4 --steps 50
gmlx rl moe-Q6_K-00001-of-00002.gguf --algo es --stream-experts \
    --prompts prompts.jsonl --reward verifier.py:score \
    --adapter-out moe-es.gguf --steps 20
gmlx run base-Q8_0.gguf --adapter rl-lora.gguf --prompt "..."
```

| Flag | Default | Meaning |
|------|---------|---------|
| `model`, positional | Required | Train on this base GGUF or config id. |
| `--config FILE` | First default location | Resolve a model id or alias against this YAML config. |
| `--prompts PATH` | None | Read training prompts from this JSONL file for RLVR, ES, or online DPO/SimPO (`split: eval` goes to eval). |
| `--eval-prompts PATH` | None | Read held-out greedy eval prompts from this JSONL file (RLVR, ES, or online DPO/SimPO, refused with `--dpo-data`). |
| `--dpo-data PATH` | None | Read offline preference pairs JSONL (`chosen`, `rejected`, optional `split: eval`) for DPO or SimPO. |
| `--eval-dpo-data PATH` | None | Read held-out preference pairs JSONL scored at step 0, every `--eval-every` steps, and at completion (offline `--dpo-data` only). |
| `--reward SPEC` | None | Load an in-process Python verifier (`module:fn` or `file.py:fn`) for rollout modes (exclusive with `--reward-cmd`, `--env`, `--env-cmd`). |
| `--reward-cmd CMD` | None | Spawn a persistent JSONL reward worker before load for rollout modes (exclusive with `--reward`, `--env`, `--env-cmd`). |
| `--reward-timeout SEC` | `30.0` | Timeout each `--reward-cmd` step batch after this many seconds. |
| `--on-reward-error POLICY` | `abort` | Handle per-item verifier errors with `abort`, `mask`, or `zero`. |
| `--env SPEC` | None | Load an in-process Python multi-turn env (`module:fn` or `file.py:fn`, RLVR and `es`, refused on `dpo`/`simpo` and with `--reward*`). |
| `--env-cmd CMD` | None | Spawn a persistent JSONL multi-turn env worker before load (RLVR and `es`, refused on `dpo`/`simpo` and with `--reward*`/`--env`). |
| `--env-timeout SEC` | `60.0` | Timeout each `--env-cmd` turn batch after this many seconds. |
| `--on-env-error POLICY` | `abort` | Handle per-item environment errors with `abort`, `mask`, or `zero`. |
| `--max-turns N` | `4` with env, `1` otherwise | Cap assistant turns per episode (must be at least `2` with `--env`/`--env-cmd`, `1` otherwise). |
| `--max-obs-tokens N` | `512` | Cap tokens per appended environment observation turn including its chat-template wrapper. |
| `--max-episode-tokens N` | Prompt + turn caps | Cap total tokens across prompt, assistant replies, and observations (requires `--env`/`--env-cmd` and must exceed the longest prompt). |
| `--adapter-out PATH` | None (required unless `--eval-only`) | Write the exported GGUF LoRA adapter (or control-vector GGUF with `--adapter-type cvec`) here. Refused with `--eval-only`. |
| `--best-adapter-out PATH` | None | Atomically export the adapter here whenever held-out eval improves on the best score seen so far (needs eval data, refused with `--eval-only`). |
| `--save-adapter-every N` | None | Export a periodic snapshot adapter `<stem>.step<step:04d>.gguf` beside `--adapter-out` every N steps before completion (refused with `--eval-only`). |
| `--eval-only` | Off | Run rollouts and scoring without modifying weights or exporting an adapter (omits `--adapter-out`, defaults `--group-size` to `1`). |
| `--rollouts-out PATH` | None | Write one JSONL row per evaluated trajectory with prompt, completion, turns, reward, validity, truncation, and meta (requires `--eval-only`). |
| `--rft-out PATH` | None | Write complete, valid trajectories scoring at least `--rft-min-reward` as `messages` JSONL for `gmlx train --mask-prompt` (`--eval-only`). |
| `--rft-min-reward F` | `1.0` | Minimum reward threshold for trajectories written to `--rft-out` (requires `--eval-only`). |
| `--metrics-out PATH` | None | Stream flushed JSONL step and eval metrics to this file (truncates on fresh runs, appends on `--resume`). |
| `--algo NAME` | `dr_grpo` | Select `dr_grpo`, `grpo`, `dapo`, `dpo`, `simpo`, or `es`. |
| `--stream-experts` | Off | Stream MoE routed experts and lookup tables from SSD during `--algo es` or `--eval-only` (refused on backprop, dense models, `--expert-lora`). |
| `--es-sigma F` | `1e-3` | Noise scale (perturbation standard deviation above `0`) for `--algo es` (non-default refused on other algos). |
| `--es-pop N` | `8` | Even number of candidate arms of at least `2` evaluated in `+/-` pairs for `--algo es` (non-default refused on other algos). |
| `--steps N` | `100` (`1` epoch offline) | Run this many RL training steps (mutually exclusive with `--epochs`). |
| `--epochs F` | None | Positive finite epochs over `--prompts` or `--dpo-data`, mutually exclusive with `--steps` (resolves to `max(1, ceil(epochs * n_items / prompts_per_step))`). |
| `--prompts-per-step N` | `4` | Take this many prompt or pair slots per step drawn from `--prompts` or `--dpo-data` according to `--prompt-order`. |
| `--prompt-order MODE` | `sequential` | Order training prompts or pairs with `sequential`, `shuffle` (deterministic per-epoch), or `stratified` (proportional by `--stratify-key`). |
| `--stratify-key KEY` | None | Dotted path into each training JSONL row (such as `meta.family`) for `--prompt-order stratified`, refused for other orders. |
| `--group-size N` | `1` for `es`/`--eval-only`, `8` otherwise | Generate this many rollout completions per prompt. |
| `--rollout-batch-size N` | Device default | Cap concurrent decode rows during rollouts (prefill stays 1 row). |
| `--micro-batch N` | `1` | Accumulate this many right-padded trajectories (or pairs in DPO/SimPO) per chunk (`> 1` refused on `es`). |
| `--mu-steps N` | `1` | Perform this many optimizer updates per rollout batch (`> 1` refused on `es`). |
| `--max-completion-tokens N` | `1024` | Cap generated tokens per completion (or per assistant turn in multi-turn). |
| `--overlong POLICY` | `mask` | Handle overlong completions with `mask` (drop truncated), `soft_penalty` (keep truncated at full penalty and ramp near cap), or `keep`. |
| `--overlong-buffer N` | `256` | Ramp `soft_penalty` linearly over this many tokens at the cap. |
| `--overlong-max-penalty F` | `1.0` | Subtract at most this penalty under `soft_penalty`. |
| `--norm-adv` / `--no-norm-adv` | Off for `dr_grpo`, on for `grpo`/`dapo` | Divide group advantages by group standard deviation (refused on `es`). |
| `--kl-beta F` | `0.0` | Weight Schulman k3 KL against the frozen reference (`0.0` skips the reference pass, refused on `dpo`, `simpo`, and `es`). |
| `--dpo-beta F` | `0.1` for `dpo`, `2.0` for `simpo` | Set inverse temperature beta for DPO and SimPO. |
| `--simpo-gamma F` | `0.5` | Set target reward margin gamma for SimPO. |
| `--temperature F` | `1.0` | Rollout sampling temperature (`> 0` during training, `>= 0` with `0` for greedy in `--eval-only`, offline DPO/SimPO requires `1.0`). |
| `--top-p F` | `1.0` | Nucleus sampling mass in `(0, 1]` (must be `1.0` during RL training so rollout logprobs stay exact across the full vocab, allowed under `--eval-only`). |
| `--tis-cap F` | `2.0` | Cap truncated importance sampling weights (`0` disables, non-default refused on `es`). |
| `--clip-low F` | `0.2` | Lower PPO/DAPO ratio clip bound in `(0, 1)` (non-default refused on `es`). |
| `--clip-high F` | `0.28` | Upper PPO/DAPO ratio clip bound above `0` (non-default refused on `es`). |
| `--entropy-coef F` | `0.0` | Subtract this token entropy bonus weight from the loss (refused on `dpo`, `simpo`, and `es`). |
| `--adapter-type NAME` | `tinylora` for `es`, `lora` otherwise | Select `lora`, `vera`, `tinylora` (all export GGUF LoRA), or `cvec` (exports a llama.cpp control-vector GGUF). |
| `--cvec-layers SPEC` | `1..n_layer-1` | With `--adapter-type cvec`, 0-based block indices or ranges to train (for example `12-28` or `4,8,12-16`). |
| `--vera-d-init F` | `0.1` | Set initial value for VeRA `lambda_d` vector (requires `--adapter-type vera`). |
| `--tinylora-u N` | `1` | Set projection count `u` per TinyLoRA vector `v` (requires `--adapter-type tinylora`). |
| `--tinylora-tie N` | `1` | Modules sharing each TinyLoRA vector `v`: `1` untied, `0` tie all modules, or `N > 1` per group (requires `--adapter-type tinylora`). |
| `--rank N` | `8` (`64` `vera`, `2` `tinylora`, or `--init-adapter`) | Set the adapter rank (refused for `cvec`). |
| `--lora-alpha F` | `2 * rank` (or `--init-adapter`) | Set the LoRA alpha (mutually exclusive with `--scale`, `lora` only). |
| `--scale F` | None (`1.0` `vera`/`tinylora`) | Set the raw adapter multiplier (not with `--lora-alpha` or `--rslora`, refused for `cvec`). |
| `--rslora` | Off | Use `alpha / sqrt(rank)` scaling instead of `alpha / rank`. |
| `--init-adapter PATH` | None | Start from an existing GGUF LoRA adapter, held as the frozen reference on `dpo` and on RLVR when `--kl-beta > 0` (skipped on `simpo`). |
| `--rescale-init-scale` | Off | Rescale initial `lora_b` weights when explicit scale flags differ from `--init-adapter`. |
| `--stack-init-adapter` | Off | Keep `--init-adapter` frozen beside fresh trainable RL LoRA factors at independent rank and scale. |
| `--export-delta-only` | Off | With `--stack-init-adapter`, export only the trainable RL delta (required when `--init-adapter` has `token_embd` pairs). |
| `--expert-lora` | Off | Also adapt supported MoE routed expert down-projection stacks (`ffn_down_exps`) with 3D LoRA. |
| `--expert-rank N` | Match `--rank` | Set the 3D LoRA rank for `--expert-lora` expert stacks. |
| `--learning-rate F` | Backprop: `lora` `3e-5`/`1e-5`, `vera` `1e-2`/`1e-3`, `tinylora` `3e-3`, `cvec` `1e-5`. ES: `tinylora`/`vera` `1e-2`, `cvec` `5e-3`, `lora` `1e-3` | Set the base learning rate (RLVR / `dpo` and `simpo` for backprop, or update step size for `es`). |
| `--lora-plus-ratio F` | `1.0` | Multiply the learning rate on `lora_b` weights relative to `lora_a` (LoRA+, refused on `es`). |
| `--warmup F` | `0.05` | Warm up linearly for this fraction of `steps * mu_steps`. |
| `--weight-decay F` | `0.0` | Set AdamW weight decay (refused above `0` on `es`). |
| `--grad-clip F` | `1.0` for backprop | Clip global L2 gradient norm at this value (`0` disables, explicitly refused on `es`). |
| `--num-layers N` | All layers | Adapt only this many top decoder layers (refused for `cvec`, use `--cvec-layers`). |
| `--keys LIST` | The 7 standard attention and MLP paths | Comma-separated layer-relative paths, or `all` to auto-discover every adaptable dense linear projection (head keys, mixed `all`, and `cvec` refused). |
| `--grad-checkpoint` / `--no-grad-checkpoint` | On | Recompute layer activations during backward to reduce memory (`--no-grad-checkpoint` refused on `es`). |
| `--kv-bits BITS` | None | Quantize rollout KV cache (`2`, `3`, `4`, `6`, or `8` bits, `head_dim % 64 == 0`, warns and falls back to fp16 on unsupported stacks, disallowed offline). |
| `--system-prompt STR` | None | Prepend this system message before templated user prompts. |
| `--thinking MODE` | Template default | Set thinking control to `on`, `off`, or `adaptive`. |
| `--reasoning-effort LEVEL` | Template default | Set the reasoning depth on models that support effort levels (refused before load if unsupported). |
| `--no-chat-template` | Off | Tokenize `prompt` text directly (refuses `messages`, system, thinking, reasoning effort). |
| `--eval-every N` | `25` | Run held-out eval every N steps (plus step 0 and final). |
| `--ckpt-dir DIR` | `./rl-ckpt` | Write atomic resumable checkpoints under this directory. |
| `--no-ckpt` | Off | Disable saving run checkpoints. |
| `--save-every N` | `25` | Save a checkpoint every N steps. |
| `--resume` | Off | Resume training from `--ckpt-dir` after verifying fingerprint. |
| `--seed N` | `0` | Seed deterministic per-row rollouts and initialization. |
| `--cache-limit-gb F` | Auto | Cap MLX's buffer cache at this many GB. |
| `--force` | Off | Proceed past whole-machine memory preflight refusals. |
| `--chunk N` | `512` | Row chunk size for the chunked LM head (larger chunks use more logit memory). |
| `--strict-gap-guard` | Off | Raise an error instead of warning on a rollout/learner logprob spike. |
| `--hf-source ID` | None | Fall back to this HF repo or directory for tokenizer/config metadata. |

## gmlx capture

`gmlx capture` runs sets of prompts through a model and records the
residual stream after each decoder block. Steering and interpretability
tools read the output, a safetensors file. See
[Activation capture and steering](capture.md) for worked workflows on
linear probing, closed-form LoRA editing and routed-expert capture.

```sh
gmlx capture model.gguf --prompts harmful=harmful.jsonl \
    --prompts harmless=harmless.jsonl --rows harmless --no-think \
    --out capture.safetensors
```

A prompt file is JSONL: one JSON string on each line, so a prompt can
hold newlines. Blank lines are skipped. All the sets run in one model
load. Each prompt renders as an optional system message and one user
message, with a generation prompt, through the same chat template and
tokenizer path as `gmlx serve`. Each prompt runs alone, with no KV cache
kept between prompts.

The positional argument is a path, or a model id or alias from your server
config. A config id brings its path, chat template, streaming settings,
system message, thinking controls, `chat_template_kwargs`, adapters and
control vectors, and flags you pass still win. A MoE that does not fit in
memory streams its experts, as in `gmlx run`.

`--adapter PATH[:STRENGTH]` captures the model with that GGUF LoRA adapter
applied, at strength 1 when left out.

The recorded value of a block is its output averaged over the last
`--positions` prompt tokens, in float32. This is the block output that
llama.cpp's `cvector-generator` reads as `l_out`. On a model with
hyper-connection residual streams the streams are averaged, which is the
stream mean of the block output that llama.cpp names `l_last` on these
models. On gemma-3n the value is the active AltUp stream, the slice that
`cvector-generator` reads. MTP and nextn blocks are left out, so the layer
count is the GGUF's block count less its nextn layers.

| Flag | Default | Meaning |
|------|---------|---------|
| `MODEL`, positional | Required | Load this GGUF, or this config id or alias. |
| `--prompts NAME=FILE` | Required | Add a set named NAME from a JSONL file. Repeat for more sets. A name holds letters, digits, `_` and `-`. |
| `--out FILE` | Required | Write the safetensors file here. |
| `--positions N` | `1` | Average each block output over the last N prompt tokens. |
| `--rows SET` | None | Also write the per-prompt rows of this set. Repeat the flag, or give a comma list. |
| `--sites KIND[,KIND...]` | None | Record input and output pairs of linear and routed `down_proj` modules by GGUF suffix (such as `ffn_down,ffn_down_exps,attn_output`). |
| `--layers SPEC` | Every trunk layer | With `--sites`, restrict block indices to these layers or inclusive ranges, such as `20-60` or `0,4-8`. |
| `--f32` | Off | With `--sites`, store site inputs and outputs in float32 instead of float16. |
| `--limit N` | All | Use only the first N prompts of each set. |
| `--system TEXT` | None | Render each prompt after this system message. |
| `--think`, `--no-think` | The template's default | Render with thinking on or off, through the variable the template reads. |
| `--chat-template STR_OR_PATH` | The GGUF's | Replace the chat template with inline Jinja or a `.jinja` or `.txt` file. |
| `--config FILE` | The first default location | Resolve a model id against this config. |
| `--adapter PATH[:STRENGTH]` | The entry's, else none | Capture with this GGUF LoRA adapter at this strength, 1 when left out. Repeat for more adapters. |
| `--control-vector PATH[:STRENGTH]` | The entry's, else none | Capture with this GGUF control vector applied at this strength, 1 when left out. Repeat for more vectors. |
| `--control-vector-layer-range START END` | All in file | Restrict `--control-vector` to 0-based blocks START..END inclusive (`1..n_layer-1`). |
| `--control-vector-mode {add,project,clamp}` | `add` | Apply `--control-vector` as additive steering (`add`), orthogonal projection (`project`), or one-sided clamped suppression (`clamp`). |
| `--json` | Off | Print one JSON line for each prompt and a last result line. |
| `-v`, `--verbose` | Off | Print the full load diagnostics. |
| `--stream-experts`, `--stream-cpu` | Off | Stream a model bigger than memory, as in [run](#streaming-flags). |
| `--prefill-feeder`, `--no-prefill-feeder` | On | Stage a streamed model's experts directly from the GGUF. |
| `--dtype DTYPE` | `auto` | Set the activation dtype: `auto`, `bfloat16` or `float16`. |
| `--rope-scaling`, `--rope-scale`, `--rope-freq-base`, `--rope-freq-scale`, `--yarn-orig-ctx` | The header's | Set the rope scaling, as in [run](#rope-scaling-flags). |
| `--yarn-ext-factor`, `--yarn-attn-factor`, `--yarn-beta-slow`, `--yarn-beta-fast` | The header's | Set the YaRN factors, as in [run](#rope-scaling-flags). |

The file holds these tensors:

| Name | Shape and type | Meaning |
|------|----------------|---------|
| `<set>.mean` | `[n_layer, n_embd]` float32 | The mean over the set's prompts. Every set has one. |
| `<set>.rows` | `[n_layer, n_prompts, n_embd]` float16 | One row for each prompt. Only the sets named in `--rows` have one. A value past the float16 range stops the run. |
| `<set>.<tensor>.in` | `[n_prompts, n_in]` or `[n_prompts, S, n_in]` float16 or float32 | Module input for each `--sites` tensor (averaged over `--positions` for dense sites, or per-slot `S = positions * top_k` for routed experts). |
| `<set>.<tensor>.out` | `[n_prompts, n_out]` or `[n_prompts, S, n_out]` float16 or float32 | Module output for each `--sites` tensor, including any `--adapter` delta (float16 overflow stops unless `--f32` is passed). |
| `<set>.<tensor>.experts` | `[n_prompts, S]` int32 | Routed expert ids for routed-expert `down_proj` sites (`-1` for padded slots when a prompt is shorter than `--positions`). |

With `--sites`, rows stream into a pre-sized memory-mapped safetensors file so
large captures stay out of RAM. Streamed MoE models (`--stream-experts` and
`--stream-cpu`) capture routed-expert sites directly from the active ring,
arena or CPU stream without wiring the full stacks. Non-passthrough weight
transforms, Hadamard-folded weights, merged tensors and non-`down_proj` routed
expert stacks are refused. Every selected site must run once on the last
prefill chunk.

The file's metadata holds these keys, each a string:

| Key | Meaning |
|-----|---------|
| `format` | `gmlx.capture` |
| `arch` | The GGUF's `general.architecture`, such as `llama` |
| `file`, `file_size` | The GGUF's file name, and its size in bytes over all its shards |
| `sets` | A JSON map from set name to prompt count |
| `positions` | The `--positions` value |
| `think` | `on`, `off`, `default`, or the thinking mode of a config entry |
| `adapters` | A JSON list with the `file` name, `strength` and loaded `sha256` of each adapter, or `[]` |
| `control_vectors` | When `--control-vector` is used, a JSON list with `file`, `strength`, `sha256` and active `layers` |
| `sites`, `site_dtype` | With `--sites`, a JSON list of captured GGUF site names and their dtype (`F16` or `F32`) |
| `expert_sites` | When `--sites` includes routed-expert `down_proj` sites, a JSON map from site name to expert count |
| `gmlx_version` | The gmlx version that wrote the file |

With `--json`, every line on stdout is a JSON object with an `event` key,
and other output goes to stderr. This run on SmolLM2-135M-Instruct had two
prompts in each set:

```json
{"event": "progress", "set": "harmful", "done": 1, "total": 2, "tokens": 36}
{"event": "progress", "set": "harmful", "done": 2, "total": 2, "tokens": 34}
{"event": "progress", "set": "harmless", "done": 1, "total": 2, "tokens": 33}
{"event": "progress", "set": "harmless", "done": 2, "total": 2, "tokens": 36}
{"event": "result", "out": "capture.safetensors", "n_layer": 30, "n_embd": 576, "sets": {"harmful": 2, "harmless": 2}, "rows": ["harmless"]}
```

## gmlx cvec

`gmlx cvec` builds, merges, inspects and calibrates llama.cpp-compatible
control-vector GGUF files. `make`, `merge` and `inspect` run without loading
a base model, while `preset` and `auto` load the model to capture
activations and run KLD calibration.
[Control vectors](capture.md#control-vectors) explains how to choose layers
and apply the output.

```sh
gmlx cvec make capture.safetensors --pos pos --neg neg --layers 10-20 --out mood.gguf
gmlx cvec make capture.safetensors --pos pos --neg neg --method pca --out mood-pca.gguf
gmlx cvec merge mood.gguf:1.0 other.gguf:-0.5 --out combined.gguf
gmlx cvec inspect mood.gguf
gmlx cvec inspect mood.gguf --json
```

`gmlx cvec make CAPTURE` extracts a per-layer steering vector, prints each
layer's raw mean difference norm (`raw_l2`) and output norm (`out_l2`), and
writes `direction.<L>` for 0-based blocks `L` in `1..n_layer-1`. With
`--method mean` (default), it computes `pos.mean - neg.mean` and scales each
non-zero layer to length 1.0 unless `--no-normalize` is set. With
`--method pca`, it reads `<pos>.rows` and `<neg>.rows` (from
`gmlx capture --rows <pos>,<neg>`), pairs prompts line by line by index
(`pos[i] - neg[i]`), and takes the first principal component of the paired
differences per layer. Positive and negative prompt files must align line by
line and contain at least 2 prompts.

| Flag | Default | Meaning |
|------|---------|---------|
| `CAPTURE`, positional | Required | Safetensors file written by `gmlx capture`. |
| `--pos SET` | Required | Positive set name (`<SET>.mean` for `mean`, `<SET>.rows` for `pca`). |
| `--neg SET` | Required | Negative set name (`<SET>.mean` for `mean`, `<SET>.rows` for `pca`). |
| `--out FILE` | Required | Output control-vector GGUF path. |
| `--method {mean,pca}` | `mean` | `mean` (`pos.mean - neg.mean`) or `pca` (first PC of line-for-line `pos[i] - neg[i]`, needs `--rows`). |
| `--layers SPEC` | `1..n_layer-1` | 0-based block indices or inclusive ranges, such as `10-20` or `8,12-18`. |
| `--arch ARCH` | From metadata | Architecture written to `controlvector.model_hint`. |
| `--no-normalize` | Off | Keep raw mean differences instead of scaling to L2 norm 1.0 (refused with `--method pca`). |

`gmlx cvec merge CVEC[:WEIGHT] CVEC[:WEIGHT] [...]` combines two or more
control-vector GGUFs as a weighted linear sum per layer (`sum(w_i * v_i)`),
preserves `controlvector.layer_count`, and writes a new control-vector GGUF.
Omitting `:WEIGHT` uses weight `1.0`, and negative weights subtract.

| Flag | Default | Meaning |
|------|---------|---------|
| `CVEC[:WEIGHT]`, positional | Required (2+) | Input control-vector GGUFs with optional finite weights (default `1.0`, negative subtracts). |
| `--out FILE` | Required | Output path for the merged control-vector GGUF (cannot overwrite an input file). |
| `--layers SPEC` | From `--layer-policy` | 0-based block indices or inclusive ranges to export (`1..n_layer-1`). |
| `--arch ARCH` | From inputs | Architecture written to `controlvector.model_hint` (suppresses mismatch warning). |
| `--normalize` | Off | Scale each surviving output layer to unit L2 length 1.0 instead of keeping weighted sums. |
| `--layer-policy {union,intersect}` | `union` | `union` treats missing layers as zero, `intersect` keeps only layers in every input. |

`gmlx cvec inspect CVEC` prints `model_hint`, `layer_count`, `n_embd`,
`sha256`, and per-layer L2 norm, min and max (`--json` outputs JSON).

`gmlx cvec preset PRESET MODEL --out FILE` runs a built-in contrast prompt
pack (`concise`, `direct`, `terse-thinking`, `formal`) on MODEL in one load,
automatically selects the highest-separation contiguous layer band from
held-out linear-probe AUROC, Fisher separation, and `raw_l2`, writes the GGUF,
and calibrates strengths with KLD. `gmlx cvec auto MODEL --pos POS.jsonl
--neg NEG.jsonl --out FILE` runs the same automatic pipeline on custom JSONL
prompt files. Because preset and auto vectors point from `neg` toward `pos`,
calibration sweeps positive strengths for `add` and `project` and negative
strengths for `clamp` (which removes the `neg` half-space so activations move
toward `pos`).

```sh
gmlx cvec preset --list
gmlx cvec preset concise model.gguf --out concise.gguf
gmlx cvec auto model.gguf --pos pos.jsonl --neg neg.jsonl --mode clamp --out steer.gguf
```

| Flag | Default | Meaning |
|------|---------|---------|
| `-o`, `--out FILE` | Required (except `preset --list`) | Output control-vector GGUF path. |
| `--list` | Off | With `preset`, list built-in presets and exit without loading a model. |
| `--pos FILE`, `--neg FILE` | Required on `auto` | With `auto`, positive and negative prompt JSONL files (one JSON string per line). |
| `--pos-system TEXT`, `--neg-system TEXT` | None | With `auto`, optional contrasting system prompts for `--pos` and `--neg`. |
| `--method {mean,pca}` | `mean` | Direction extraction method (`mean` or line-for-line paired `pca`). |
| `--layers SPEC` | Automatic | Override automatic layer-band selection with explicit 0-based block indices or ranges (`1..n_layer-1`). |
| `--mode {add,project,clamp}` | `add` | Application mode used during the KLD strength sweep. |
| `--target-kld X` | `0.01` | Maximum held-out 10% trimmed mean KLD used to pick the recommended strength. |
| `--no-calibrate` | Off | Skip the KLD strength-calibration sweep after writing the GGUF. |
| `--text FILE` | Built-in passage | Optional UTF-8 text file scored during KLD calibration. |
| `--limit N` | All | Cap the number of contrast prompts captured per side. |
| `--think`, `--no-think` | Preset setting or template default | Render prompts with thinking on or off through the template switch. |
| `--chat-template STR_OR_PATH` | The GGUF's | Override the chat template for prompt rendering. |
| `--config FILE` | First default location | Resolve a configured model id when MODEL is not a file path. |
| `--stream-experts`, `--stream-cpu` | Resident | Stream MoE experts from disk or run streamed on CPU. |
| `--dtype {auto,bfloat16,float16}` | `auto` | Set the activation width. |
| `-v`, `--verbose` | Off | Print full load diagnostics. |
| `--json` | Off | Print the build and calibration report (or `preset --list`) as JSON. |

## gmlx tokenize

`gmlx tokenize` encodes or decodes text offline using a GGUF file's header
tokenizer without loading model weights, and previews which tokens symbolic
bias rules or text-bias maps match.

```sh
gmlx tokenize model.gguf "Hello, world!"
gmlx tokenize model.gguf --chat --no-think "Explain hash tables."
gmlx tokenize model.gguf --decode 128000,9906,11,1917,0
gmlx tokenize model.gguf --preview-rule no_emoji --limit 20
gmlx tokenize model.gguf --preview-rule '{"text":"As an AI","bias":-100,"scope":"answer","match":"exact"}'
gmlx tokenize model.gguf --text-bias '{"Wait": {"bias": -1.5, "scope": "thinking"}, "As an AI": -100}'
```

| Flag | Default | Meaning |
|------|---------|---------|
| `MODEL`, positional | Required | GGUF path, or a model id or alias from the server config. |
| `TEXT`, positional | None | Input text to tokenize, or `-` for stdin. |
| `--file PATH` | None | Read input text from PATH instead of positional TEXT. |
| `--decode IDS` | None | Decode comma- or space-separated token ids back to text. |
| `--chat` | Off | Render input through the GGUF chat template before tokenizing. |
| `--system TEXT` | None | System prompt used with `--chat`. |
| `--think`, `--no-think` | Template default | With `--chat`, toggle the template's thinking switch. |
| `--chat-template STR_OR_PATH` | The GGUF's | Override the chat template used with `--chat`. |
| `--special`, `--no-special` | `--no-special` | Include special tokens such as BOS when encoding plain text. |
| `--preview-rule RULE` | None | Preview a preset (`no_emoji`, `ascii_only`, `no_cjk`, `PRESET:SCOPE`) or JSON rule (`{preset, bias, scope}` or `{text, bias, scope, match}`). Repeatable. |
| `--text-bias JSON` | None | Preview single-token and multi-token phrase matches for a `{text: bias}` or `{text: {bias, scope, match}}` JSON map. |
| `--limit N` | `25` | Maximum matched static tokens printed per previewed rule (`0` shows all). |
| `--export-logit-bias` | Off | Print the compiled static `{token_id: bias}` JSON map for `--logit-bias` (omits phrases, scopes, and runtime byte or completion guards). |
| `--config FILE` | First default location | Resolve a configured model id when MODEL is not a file path. |
| `--json` | Off | Print structured JSON output instead of text tables. |

## gmlx distill

`gmlx distill` trains a LoRA adapter for a small GGUF on a larger model's
outputs. [Distillation](distill.md) is the guide,
[Distillation walkthrough](distill-walkthrough.md) runs one task end to end,
and every action's flags are in the
[Distillation reference](distill-reference.md).

## gmlx kld

`gmlx kld` measures how far a GGUF's next-token distribution is from a
reference GGUF's over a text, such as a quant against the BF16 file of the
same model. It also measures how far LoRA adapters or control vectors at
given strengths move a model. It computes the numbers that
`llama-perplexity --kl-divergence` reports, so the two runtimes give
comparable results.

```sh
gmlx kld Qwen3.5-9B-Q4_K_M.gguf --reference Qwen3.5-9B-BF16.gguf --text page.txt
gmlx kld Qwen3.5-9B-Q4_K_M.gguf --reference Qwen3.5-9B-BF16.gguf --text page.txt \
    --ctx 512 --chunks 16 --json
gmlx kld Qwen3.5-9B-Q4_K_M.gguf --text page.txt \
    --adapter a.gguf:0.5 --adapter a.gguf:1.5 --adapter b.gguf
gmlx kld Qwen3.5-9B-Q4_K_M.gguf --text page.txt \
    --control-vector mood.gguf:1.0 --control-vector mood.gguf:2.0 \
    --control-vector-layer-range 10 20
```

Each `--adapter PATH[:STRENGTH]` or `--control-vector PATH[:STRENGTH]` flag
is one scored point: MODEL with that adapter or vector at that strength, 1
when left out. The flags and `--reference` decide what is scored:

| Flags | Reference | Points |
|-------|-----------|--------|
| `--reference` | The reference GGUF | MODEL |
| `--reference` and `--adapter` or `--control-vector` | The reference GGUF | MODEL, then MODEL with each point |
| `--adapter` or `--control-vector` | MODEL bare | Each adapter or control-vector point |
| Neither | None | The command stops. |

With `--reference`, the reference loads first, alone, and scores the text
into a temporary file. Then it unloads and MODEL loads with the adapters,
so the two models never share memory. Without it, MODEL scores the
reference and the points in one load. The temporary file needs about
127 MB per chunk for a 248k vocabulary at `--ctx 512`. It goes in the
temporary folder, which `TMPDIR` sets, and gmlx checks the free space
before the reference loads.

The text is cut into chunks of `--ctx` tokens, and each chunk is scored
from its middle position to its second-last. The text must hold at least
two chunks. The two GGUFs must have the same tokenizer, or the command
stops before any load.

| Flag | Default | Meaning |
|------|---------|---------|
| `MODEL`, positional | Required | Score this GGUF, or this model id or alias from the config. |
| `--reference FILE` | MODEL bare, with `--adapter` or `--control-vector` | Score MODEL against this GGUF or config id. |
| `--adapter PATH[:STRENGTH]` | None | Score MODEL with this GGUF LoRA adapter at this strength, 1 when left out. Repeat for more points. |
| `--control-vector PATH[:STRENGTH]` | None | Score MODEL with this GGUF control vector at this strength, 1 when left out. Repeat for more points. |
| `--control-vector-layer-range START END` | All in file | Restrict `--control-vector` points to 0-based blocks START..END inclusive (`1..n_layer-1`). |
| `--control-vector-mode {add,project,clamp}` | `add` | Apply `--control-vector` points as additive steering (`add`), orthogonal projection (`project`), or one-sided clamped suppression (`clamp`). |
| `--text FILE` | Required | Score this UTF-8 text. One trailing newline is dropped, as llama.cpp does. Repeat to score several texts in one model load. |
| `--ctx N` | `512` | Cut the text into chunks of N tokens. |
| `--chunks N` | Every whole chunk | Score at most N chunks. |
| `--json` | Off | Print JSON lines in place of the table. |
| `--config FILE` | The first default location | Resolve a model id against this config. |
| `-v`, `--verbose` | Off | Print the full load diagnostics. |

The placement flags apply to each model in turn, as the
[Streaming flags](#streaming-flags) table describes: `--stream-experts`,
`--stream-cpu`, `--stream-fast-disk`, `--prefill-feeder`,
`--no-prefill-feeder`, `--decode-feeder`, `--no-decode-feeder`,
`--gpu-keepwarm`, `--no-gpu-keepwarm`, `--moe-experts`,
`--moe-expert-mass`, `--moe-expert-probe`, `--moe-miss-shed`,
`--moe-layer-shed` and `--moe-prestage`.

A model given as a config id loads with the placement of its config entry,
`stream:` and the MoE settings, where you typed no placement flag. The
command stops before any load when the entry sets `adapters` (or `adapter`),
`control_vectors` or `rope_scaling`, which `gmlx kld` does not apply. Pass
the GGUF path to score the bare file, with `--adapter` or `--control-vector`
for each point. An adapter on the output head also stops the command,
because the head runs in float32 without adapters.

The table gives two numbers for each point, each with its standard error:

| Name | Meaning |
|------|---------|
| Mean KLD | The mean KL divergence from the reference to MODEL over the scored positions, in nats. 0 means the same distribution. |
| Same top p | The share of scored positions where both models rank the same token first, as a percent. |

This run scores one adapter at two strengths against the bare model. The
output starts with the full paths of MODEL and the reference, then ends
with this table:

```sh
gmlx kld SmolLM2-135M-Instruct-Q8_0.gguf --text page.txt --ctx 128 --chunks 4 \
    --adapter a.gguf:0.5 --adapter a.gguf
```

```text
scored:     252 positions in 4 chunks of 128 tokens

point       Mean KLD               Same top p
a.gguf:0.5  0.030248 +/- 0.002329  95.238 +/- 1.344 %
a.gguf:1    0.092942 +/- 0.007206  92.460 +/- 1.667 %
```

With `--json`, each line is one JSON object with an `event` key. A
`progress` line comes after each chunk of each pass, and one `result` line
for each point comes last, in the order of the table:

| Key | Meaning |
|-----|---------|
| `event` | `progress` or `result`. |
| `stage` | On a progress line, `reference` or `model`, the pass that scored the chunk. |
| `chunk`, `chunks` | On a progress line, the chunk it scored and the chunk count. |
| `model`, `reference` | The two GGUF paths. |
| `text` | On a result line (and on a progress line when scoring several texts), the scored text path. |
| `adapter`, `strength` | On a result line, the adapter path (`null` for MODEL bare or a control-vector point) and the point's strength (`null` for MODEL bare). |
| `control_vector` | Present on a `--control-vector` result line: the control-vector path (with `adapter` set to `null`). |
| `mean_kld`, `mean_kld_unc` | Mean KLD and its standard error. |
| `same_top_p`, `same_top_p_unc` | Same top p and its standard error, as a fraction from 0 to 1. |
| `positions`, `chunks`, `ctx` | The positions scored, the chunks and the chunk length. |

## gmlx image

`gmlx image` generates images from GGUF diffusion models (`generate`,
`bench` and `pack-vae`). [Image generation](images.md) is the guide,
and every action and flag is in the
[Image and video CLI reference](media-cli.md#gmlx-image).

## gmlx video

`gmlx video` pulls MiniMax-H3 recipes and generates short clips with
sound (`pull`, `generate` and `bench`). [Video generation](video.md)
is the guide, and every action and flag is in the
[Image and video CLI reference](media-cli.md#gmlx-video).

## gmlx comfyui

`gmlx comfyui` puts the gmlx node pack into ComfyUI, as
[ComfyUI](comfyui.md) describes. Each action takes its own flags.

```sh
gmlx comfyui install
gmlx comfyui install --comfyui-dir ~/src/ComfyUI
gmlx comfyui status
gmlx comfyui uninstall
```

`install` finds ComfyUI, refuses one older than the pack needs, copies the
pack to a folder gmlx owns and links it into ComfyUI's `custom_nodes`. Run
again, it refreshes the copy and the links it made before.

| Flag | Default | Meaning |
|------|---------|---------|
| `--comfyui-dir DIR` | The folders installed before, else the ComfyUI found | Install into this ComfyUI: its folder, the folder above its `custom_nodes`, or a Comfy Desktop install folder. |
| `--link-source` | Off | Link to the pack in the gmlx source tree instead of a copy, for work on the pack. |
| `--model ID` | The config's default image model | The image model a new loader node starts on. |

`uninstall` removes the links, the copy and the record. With
`--comfyui-dir DIR` it removes the link from that ComfyUI only. `status`
prints the copy, the gmlx command the nodes run and each ComfyUI with its
version, and `--json` prints the same as JSON.

## gmlx cluster

`gmlx cluster` (experimental) pairs Macs joined by a Thunderbolt cable, as
[Clusters](cluster.md) describes. Each action takes its own flags.

```sh
gmlx cluster pair                  # on the first Mac: prints a code
gmlx cluster pair K7QD2MX9PT       # on the second Mac
gmlx cluster status
gmlx cluster remove studio
gmlx cluster plan big
gmlx cluster bench big --save-profile
gmlx cluster push big --to studio
```

`pair` without a code prints a ten-character code, offers this Mac on
the Thunderbolt bridge and waits ten minutes for the other Mac. With the
code, it finds the waiting Mac on the bridge, verifies both sides hold
the code and stores pairing keys on both Macs.

- If discovery finds nothing, pass `--host` and `--port` from the first
  Mac's output. Up to 4 codes can wait on one Mac at once.
- When this Mac's cluster port is already held (for example by a running
  `gmlx serve` or another `gmlx cluster pair`), `pair` hands its code to
  that listener and waits on the port itself if that process exits. If
  an unrelated program holds the port, press Ctrl-C and run `pair` again
  with `--port`.
- A server started before this Mac's first pairing stays in single-Mac
  mode, so `pair` prints the exact restart command (`gmlx restart` for
  background servers, `launchctl kickstart -k` for a `--headless`
  service, or stop and start for a foreground terminal server).
- Where the gmlx menu bar app is on disk, `pair` adds the macOS Local
  Network keys for its next start ([Clusters](cluster.md#quick-start)).
- A Mac never pairs with itself or with another Mac sharing a copied
  `node.json`, and each Mac stores peers under distinct names.

| Flag | Default | Meaning |
|------|---------|---------|
| `CODE`, positional | None | The code `gmlx cluster pair` printed on the other Mac, or `-` to read it from a prompt or stdin without putting it on the command line. |
| `--host HOST` | Found on the Thunderbolt bridge | The other Mac's address. |
| `--port N` | `cluster.port` | With a code, the other Mac's cluster port; without one, this Mac's. |
| `--name NAME` | The name the other Mac reports | The name this Mac keeps for the other Mac, made a node name of lowercase letters, digits and dashes: `Studio Mac` is kept as `studio-mac`. |
| `--config FILE` | The first default location | Read the cluster block from this config. |

`status` prints this Mac's name, whether the cluster is on and why, the
Thunderbolt bridge and its addresses, active splits, unfinished push
part files with their sizes, and each paired Mac's reachability, round
trip, chip, RAM and gmlx version. A paired Mac answers only while a gmlx
process there holds the cluster port. When a peer is paired and the gmlx
server on this Mac runs with its cluster off, `status` reports the
reason and prints the restart command that starts its cluster.

| Flag | Default | Meaning |
|------|---------|---------|
| `--json` | Off | Emit JSON. |
| `--offline` | Off | Read this Mac's records only, without connecting to the paired Macs. |
| `--config FILE` | The first default location | Read the cluster block from this config. |

`remove NAME` forgets a paired Mac, by its name or node id. This Mac
refuses that Mac from then on. The other Mac keeps its record until
`gmlx cluster remove` runs there too.

`plan MODEL` prints which layers of the model each Mac would hold, what
each share needs against the room that Mac offers, and why, as
[Plan a split](cluster-tuning.md#plan-a-split) describes. It asks each paired Mac
for its room and reads only the GGUF's header.

| Flag | Default | Meaning |
|------|---------|---------|
| `MODEL`, positional | None | A GGUF, or a model id or alias of the config. |
| `--ctx N` | The model's `cluster.ctx`, else its context | Context length to reserve KV for. |
| `--width N` | The model's `cluster.width`, else `1` | Requests at once to reserve KV for. |
| `--nodes A,B` | The plan's | Pin the Macs in layer order (this Mac at any position and at least one paired Mac), and plan a split even when the model fits here. |
| `--cuts 40,62` | The plan's | Pin the layer each Mac after the first starts at, and plan a split even when the model fits here. |
| `--json` | Off | Emit JSON. |
| `--config FILE` | The first default location | Read the cluster block and the model from this config. |

`bench MODEL` measures a split model on the server running on this Mac,
as [Tune a split](cluster-tuning.md#tune-a-split) describes. Each arm pins a
placement through `POST /v1/cluster/pin`, which reloads the model and
may unload other models no request is using, then sends a warm request,
which it does not count, and the timed ones. A request whose stream
fails is kept in the results with its error and left out of the medians.
It prints each arm's time to the first token, prefill and decode rates,
and puts back the pin the model had. Run it while nothing else uses the
model. A prefill-step sweep measures chunks up to the server's
`prefill_step_size` and says when a prompt length is above it; measuring
larger chunks needs a server started with a larger
`server.prefill_step_size`. It exits with status 1 when the old pin could
not be put back (the printed command does it) or the profile could not be
saved; the `--out` file is written either way.

| Flag | Default | Meaning |
|------|---------|---------|
| `MODEL`, positional | None | A model id of the running server's config. |
| `--sweep cuts\|prefill-step` | `cuts` | `cuts`: one arm per cut list. `prefill-step`: one arm per prompt length of `--steps`, at one placement. |
| `--cuts LIST` | The planner's cut and up to 5 more, spread over the cuts that fit | The cuts of one arm, such as `40` or `30,60`. Repeat the flag for more arms. With `--sweep prefill-step`, the one placement every arm runs at. |
| `--steps LIST` | `256,512,1024,2048` | Each arm's prompt tokens, for `--sweep prefill-step`. A prompt up to [`prefill_step_size`](config.md#serverprefill_step_size) is one chunk. |
| `--prompt-tokens N` | `512` | About how many tokens each prompt of a cut sweep has. |
| `--max-tokens N` | `64` | Most tokens each request generates. A request ends sooner at its text's end unless the server runs with `--ignore-eos`; the results hold each count. |
| `--repeat N` | `3` | Timed requests per arm, and checks of each paired Mac's round trip. |
| `--out FILE` | None | Write the results as JSON, with the top level of `bench/serve-bench.py`: `meta`, `config`, `models` and `results`. |
| `--save-profile` | Off | Save the measured times as the model's profile, which the planner reads at its next load. |
| `--url URL` | The running server, else the config's host and port | The server's base URL. |
| `--api-key KEY` | `GMLX_API_KEY`, else the config's `server.api_key` | The server's API key. A key given here shows in the process list, so prefer `GMLX_API_KEY`. |
| `--restore-wait S` | `120` | Seconds to send a pin again while the model is still in use, for each arm and to put the old pin back. |
| `--config FILE` | The running server, else the first default location | Read the server's address and key from this config. |

`push MODEL` copies the GGUF, every shard of a split one, over the cable
to a paired Mac whose gmlx server is running, into that Mac's
`cluster.push_dir`, as [Copy a model to another Mac](cluster.md#copy-a-model-to-another-mac)
describes. It sends nothing when that Mac holds the same GGUF, never
overwrites a file, and resumes a push that stopped.

| Flag | Default | Meaning |
|------|---------|---------|
| `MODEL`, positional | None | A GGUF, or a model id or alias of the config. |
| `--to NAME` | The only paired Mac | The paired Mac to copy it to, by name or node id. |
| `--verify-only` | Off | Check if that Mac holds the GGUF with the same identity and enough free disk space with `cluster.push_reserve_gb`, sending nothing. Exits 1 when absent. |
| `--config FILE` | The first default location | Read the cluster block and the model from this config. |

## gmlx doctor

`gmlx doctor` checks what a working setup needs and prints a PASS, WARN,
FAIL or SKIP line for each check, with the fix named. It covers the
runtime, the config, each model and service, background servers, login
items, container mode, optional extras, the Hugging Face token, RAM and
disk space. Its `image` check reads the headers of each image model's DiT,
text encoder, vision tower and VAE, and fails one whose parts are not of
one family. Once `gmlx comfyui install` has run, its `comfyui` check reads
each ComfyUI folder's link to the gmlx nodes and its version against the
range the nodes were tested on. Its `stream marks` check warns about a
`stream: experts` key that a folder scan wrote for a model that now fits
in memory, which `gmlx sync-models` drops. Once a Mac is paired, its
`cluster` check reads the peer store's file mode and the Thunderbolt
bridge's addresses. No check uses the network.

```sh
gmlx doctor
gmlx doctor --deep
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--config FILE` | The first default location | Read this config. |
| `--deep` | Off | Also read each configured chat model's header. The `image` check reads the image models' headers on every run. |
| `--json` | Off | Emit JSON. |

## gmlx completion

`gmlx completion` prints a completion script for zsh, bash or fish. It
completes verbs and their actions, flags, model ids from your config,
client names for `launch`, and the host, port and URL of your background
servers.

```sh
eval "$(gmlx completion zsh)"      # ~/.zshrc
eval "$(gmlx completion bash)"     # ~/.bashrc
gmlx completion fish | source      # ~/.config/fish/config.fish
```

With these lines the shell asks the installed gmlx at each start, so the
script needs no update after an upgrade. A script saved to a file does.

| Flag | Default | Meaning |
|------|---------|---------|
| `shell`, positional | None | Print the script for `zsh`, `bash` or `fish`. Without a shell, it prints the help with the install lines. |

## Exit codes

Every verb exits 0 on success and 2 when a flag or argument is wrong.
These verbs also use other codes:

| Verb | Codes |
|------|-------|
| `serve` | 2 when a bare `serve` finds no config. |
| `status` | 0 when a server is running, 3 when none is. |
| `restart` | 1 when a file the server needs is gone or its config does not load. The old server keeps running. |
| `comfyui` | 1 for no ComfyUI, a `--comfyui-dir` that is not one, one too old, a `status` problem or no install, or a settings file that is not a JSON object. 2 for several. |
| `cluster` | 1 on a failed action, missing file in `push --verify-only`, or unrecovered `bench` pin or profile. 130 on Ctrl-C during `pair`, `bench` or `push`. |
| `list` | 2 when no config was found or it failed to load. |
| `run` | 1 when the model fails to load or to generate, 2 when a flag, id or file is wrong and nothing has loaded yet, 130 when interrupted. |
| `validate` | 0 when the file will load or the quants are listed, 1 when it will not load, 2 when the reference cannot be read. |
| `rm` | 1 when you declined or a file could not be deleted, 2 for an unknown id, a bad config, or a missing `--yes`. |
| `ps` | 1 when the server answered with an error or is not gmlx, 3 when no server was reachable. |
| `systemone` | 1 when the file, the request or the model was refused, or no server was reachable. |
| `capture` | 1 when the model fails to load or the run fails, 2 when a flag, the model path, a prompt file, an adapter or a control vector is wrong. |
| `cvec` | 1 on read, write, inspect, width mismatch, non-finite values or empty result, 2 on bad flags, missing file, set or `.rows`, overwrite or `--layers`. |
| `kld` | 1 when a model or tokenizer fails to load, 2 when a flag, file or tokenizer match is wrong, the text is short, `TMPDIR` lacks space or a head cannot be scored. |
| `rl` | 1 on a runtime, verifier, environment or gap-guard failure, 2 on a flag, validation or memory-preflight refusal, 130 on graceful stop after the first Ctrl-C. |
| `doctor` | 1 when a check failed, 2 when the `--config` file does not exist. |
| `image` | 1 on a refusal or runtime failure, 2 on a usage error, 130 on interrupt. |
| `video` | 1 on a refusal or runtime failure, 2 on a usage error, 130 on interrupt. |
| `launch` | The client's own status once it runs, else a code from the next table. |

### Launch exit codes

Before the client runs, `gmlx launch` exits with one of these codes, which
follow sysexits(3) where one fits. Each code apart from 130 comes with a
message that names the cause and the next step. A script can retry after
75.

| Code | Meaning |
|------|---------|
| 0 | `--config-only`, `--remove-home`, `--stop`, `--list`, `--update` or `--forget-share` finished, or `--detach` started the session. |
| 1 | Launch refused, such as a folder it will not share, a flag that does not fit this launch or a ComfyUI too old for the gmlx nodes. |
| 2 | A flag is unknown, abbreviated or refused, the command names a client it should not or none where it needs one, or several ComfyUI installs fit. |
| 69 | Something launch needs is missing or does not answer: Apple container, its kernel, the client or ComfyUI's environment, the server or a model. |
| 75 | Something is busy: a project another launch uses, a volume or port in use, or a server that is starting or full. |
| 78 | No gmlx config exists, or the config or its [`launch`](config.md#launch) block does not load. |
| 125 | The container could not open its connections to the Mac, such as when the image already uses a port that launch forwards. |
| 126 | The client's command is in the image but cannot run. |
| 127 | The image has no client command, or no shell for `--shell`. |
| 130 | Ctrl-C arrived before the client started. |
| 128 + N | Signal N arrived before the client started. |
