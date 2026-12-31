# Configuration

`gmlx.yaml` defines the models gmlx can run, their settings, and the
server's configuration. Every key has a default, so you only need to
include the keys you want to change. Any model id from the file works in
requests, `gmlx run` and `gmlx chat`.

- [Create the file](#create-the-file)
- [Where gmlx looks](#where-gmlx-looks)
- [What the file contains](#what-the-file-contains)
- [Models](#models)
- [Image models](#image-models)
- [Video models](#video-models)
- [Aliases](#aliases)
- [Profiles](#profiles)
- [Rules](#rules)
- [Sampling](#sampling)
- [Model loading](#model-loading)
- [Prompt cache](#prompt-cache)
- [Model discovery](#model-discovery)
- [Server](#server)
- [Voice](#voice)
- [Assistant](#assistant)
- [Launch](#launch)
- [Cluster](#cluster)
- [Chat themes](#chat-themes)
- [Changing the file](#changing-the-file)
- [Flags and environment variables](#flags-and-environment-variables)
- [Complete example](#complete-example)

## Create the file

`gmlx init` scans a folder of GGUF files and writes a config with one entry
for each model it finds:

```sh
gmlx init --models-dir ~/models
```

The file goes to `~/.config/gmlx/gmlx.yaml`. With no flags on a terminal,
`init` asks its questions as a wizard instead. The result holds the server
settings you chose and the models it found:

```yaml
# gmlx configuration, written by `gmlx init`.
# Every key, with its default: https://asher.github.io/gmlx/config.html
# The settings a server runs with: gmlx serve --print-config
# The sampling each model starts from: gmlx profiles

server:
  host: 127.0.0.1
  port: 8080
  model_dirs:
    - ~/models
  defaults:
    ttl_s: 900
  cache:
    enabled: true

models:
  # sampling (gemma): t=1 top_p=0.95 top_k=64
  gemma-4-12b-it-q4:
    path: gemma-4-12b-it-Q4_K_M.gguf
  # sampling (qwen3.6): t=1 top_p=0.95 top_k=20
  qwen3.8-27b-ud-q6:
    path: Qwen3.8-27B-UD-Q6_K.gguf
    speculative: true
```

The comment above each model shows the sampling values it starts from,
taken from its [family defaults](family-defaults.md) and the GGUF. Start the
server with `gmlx serve`, which finds the file on its own.

## Where gmlx looks

A command that needs the file reads the first one it finds:

1. `~/.config/gmlx/gmlx.yaml`, where `gmlx init` writes.
2. `~/.gmlx.yaml`.

Pass `--config FILE` to read another file. gmlx never reads a `gmlx.yaml`
in the current folder, because a config can name commands that the server
runs.

gmlx reads only the first file it finds. If you already have a
`~/.gmlx.yaml`, a new `~/.config/gmlx/gmlx.yaml` hides it completely, so
add new blocks to the file you already have.

To see every setting a server would run with, including the defaults you
did not set, run `gmlx serve --print-config`. It prints YAML and exits
without loading a model.

## What the file contains

Every block is optional. A server needs models, from `models` or from a
`discover` scan.

| Block | What it sets |
|-------|--------------|
| [`models`](#models) | The models gmlx can run, each with its GGUF file and settings |
| [`aliases`](#aliases) | Extra model names, such as `coder` for `qwen3.8-27b-ud-q6@coding` |
| [`image_models`](#image-models) | Image generation models, each with its DiT, text encoder and VAE files |
| [`video_models`](#video-models) | Video generation models, each with its DiT, text encoder, VAEs and LoRA |
| [`profiles`](#profiles) | Named sets of sampling, loading and prompt settings that any model can use |
| [`rules`](#rules) | A profile for every model whose id matches a pattern |
| [`discover`](#model-discovery) | Folders scanned at each start for GGUFs that have no entry |
| [`server`](#server) | Address, API key, model folders, memory budget and extra services |
| [`talk`](#voice) | The voice client's model, voice, wake phrase and listening thresholds |
| [`assistant`](#assistant) | Tool servers and long-term memory of the built-in assistant |
| [`launch`](#launch) | How `gmlx launch` runs clients in containers |
| [`cluster`](#cluster) | This Mac's part in a cluster of Macs that split one model |
| [`theme`, `themes`](#chat-themes) | Colors of the terminal chat |

A key is named by its full path, such as `server.port`. `models.*.pin`
means the `pin` key of any entry under `models`.

## Models

Each entry under `models` is one model. The entry's key is the model's id,
which a request puts in its `model` field and which `gmlx run` and
`gmlx chat` take on the command line. You can rename an entry freely, but
an id cannot contain `@`, which separates an id from a profile name.

```yaml
models:
  qwen3.8-27b-ud-q6:
    path: Qwen3.8-27B-UD-Q6_K.gguf
    speculative: true
    pin: true
  gemma-12b:
    path: gemma-4-12b-it-Q4_K_M.gguf
    mmproj: mmproj-gemma-4-12b-it-bf16.gguf
    profile: coding
```

An entry whose file is missing is skipped with a warning, and the server
keeps running. `gmlx sync-models` removes such entries.

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="modelspath"></a>`path` | required | The GGUF file: absolute, relative to a [`server.model_dirs`](#servermodel_dirs) folder, or `hf:<org>/<repo>/<file.gguf>[@rev]` |
| <a id="modelsprofile"></a>`profile` | none | Profile for requests that name none: one under [`profiles`](#profiles) or an intent such as `coding` |
| <a id="modelsprofiles"></a>`profiles` | none | Changes to a profile for this model only, keyed by profile or intent name. Each value takes the keys of `overrides`. |
| <a id="modelsoverrides"></a>`overrides` | none | Settings that win over every profile, for this model only. Takes every profile key except `extends`. |
| <a id="modelsfamily"></a>`family` | detected | The [family defaults](family-defaults.md) to start from. Set it only when detection picks the wrong family. |
| <a id="modelsmmproj"></a>`mmproj` | none | Vision or audio projector GGUF that makes the model [multimodal](vlm.md) |
| <a id="modelsmmproj_paired"></a>`mmproj_paired` | `false` | A scan or pull paired the `mmproj` (written only with a peer). [`cluster: always`](#modelscluster) splits without it unless its family splits with vision. |
| <a id="modelsasr"></a>`asr` | found beside the model | Speech companion GGUF for a model that reads audio through one, such as [Granite Switch](granite-switch.md). `false` pairs none. |
| <a id="modelsspeculative"></a>`speculative` | `false` | Speculative decoding with the GGUF's MTP head, or with `draft_gguf`. On a MoE, `auto` loads the drafter only when the experts fit in memory beside it. |
| <a id="modelsdraft_gguf"></a>`draft_gguf` | none | A separate [drafter](glossary.md#drafter) GGUF. Setting it turns on `speculative`. |
| <a id="modelsnative_mtp"></a>`native_mtp` | `false` | Draft with the GGUF's own MTP head even when `draft_gguf` is set |
| <a id="modelsspeculative_width_cap"></a>`speculative_width_cap` | `null` | Speculate on at most this many requests at a time. `null` takes the drafter's default, `0` removes the cap. |
| <a id="modelscontext_copy"></a>`context_copy` | `null` | Also draft from the prompt, as [Context copy](speculative-decoding.md#context-copy) describes. `null` is on for Inkling-2-Mini, off for others. |
| <a id="modelstypical_accept"></a>`typical_accept` | `null` | [Typical acceptance](speculative-decoding.md#typical-acceptance) threshold in 0 to 1, such as `0.15`. `null` inherits `server.typical_accept`, `0` disables it. |
| <a id="modelsadapters"></a>`adapters` | none | [LoRA](lora.md) GGUFs, each a path or `{path, strength}`, strength 1 by default. A path listed twice is an error. |
| <a id="modelsadapter"></a>`adapter` | none | Shorthand for one `adapters` entry at strength 1. Set `adapter` or `adapters`, not both. |
| <a id="modelscontrol_vectors"></a>`control_vectors` | none | Control-vector GGUFs: a path or `{path, strength, layer_range, mode}` (`mode`: `add`, `project`, or `clamp`). |
| <a id="modelspin"></a>`pin` | `false` | Load at start and stay loaded. Only `POST /unload` unloads a pinned model. |
| <a id="modelsttl_s"></a>`ttl_s` | `server.defaults.ttl_s` | Seconds without a request before the model unloads. `null` or `0` turns off the timeout. |
| <a id="modelsstream"></a>`stream` | none | Run a model larger than memory. `experts` streams the routed experts from disk, `cpu` runs the whole model on the CPU. |
| <a id="modelscluster"></a>`cluster` | `auto` | Split the model across [paired Macs](#cluster): `auto`, `never`, `always`, or a mapping that also sets the Macs and the cuts |
| <a id="modelstables"></a>`tables` | `auto` | Where lookup tables such as engram live: `memory`, `disk` or `auto`, as the paragraph under this table describes. |

`tables: memory` keeps a model's lookup tables in RAM whenever the full
model fits its budget (90% of the GPU working set), while `disk` always
reads them from the GGUF. Under `auto`, Hy4-flash, Qwen4 and
Qwen3.8-Flash-Next keep tables in RAM when the full model fits (and, for
Qwen4 and Qwen3.8-Flash-Next, stays within [`budget_gb`](#serverbudget_gb)),
while other models stream tables from disk. A table kept under `auto`
yields to another model load or the prompt cache and streams from the GGUF
thereafter.

Loading a `stream: cpu` model moves the default device of the whole server
to the CPU until the server restarts, so other models the server serves run
some or all of their work on the CPU.

Each drafter has its own default `speculative_width_cap`, which
[Several requests at once](speculative-decoding.md#several-requests-at-once)
lists.

Ids with the same `path` and different `adapters` or `control_vectors` share
one loaded copy. Listing the same control-vector path twice on one model
entry is an error, while sibling entries on the same base GGUF may use the
same file with different `layer_range` values (each gets its own slot and
prompt-cache salt). The strength in `adapters` or `control_vectors` is the
default of a request, and a request can set another without a reload, as
[Mixing adapters per request](lora.md#mixing-adapters-per-request) and
[Control vectors](capture.md#control-vectors) show.

`profiles` changes one profile for one model. Here `@coding` also sets
`min_p` on this model, and other models keep the plain intent:

```yaml
models:
  qwen3.8-27b-ud-q6:
    path: Qwen3.8-27B-UD-Q6_K.gguf
    profiles:
      coding: {sampling: {min_p: 0.05}}
```

### Streaming keys

These keys apply only to a model with `stream` set.
[Models larger than memory](streaming.md) explains how to choose a
placement and how to size the `moe_*` keys, which all change the output.

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="modelsmoe_experts"></a>`moe_experts` | the model's count | Fixed number of experts per token, below the number the model was trained with |
| <a id="modelsmoe_expert_mass"></a>`moe_expert_mass` | off | Keep the smallest set of experts whose gate weights reach this share, above 0 and at most 1 |
| <a id="modelsmoe_miss_shed"></a>`moe_miss_shed` | off | Drop experts outside the decode [arena](glossary.md#arena) while the kept ones still cover this share of the gate weight |
| <a id="modelsmoe_layer_shed"></a>`moe_layer_shed` | off | Probability, between 0 and 1, of skipping a streamed layer's routed experts |
| <a id="modelsmoe_prestage"></a>`moe_prestage` | `ranked` | Experts read ahead: `ranked` reads the predicted ones, `keepers` only those that `moe_miss_shed` keeps, so it needs `moe_miss_shed` |
| <a id="modelsprefill_feeder"></a>`prefill_feeder` | `true` | Prefill reads expert weights directly from the GGUF |
| <a id="modelsdecode_feeder"></a>`decode_feeder` | `true` with `stream: experts` | Decoding keeps the most used experts in a wired arena |
| <a id="modelsstream_fast_disk"></a>`stream_fast_disk` | `auto` | Read-ahead for streamed decoding. `auto` tests the drive, `on` and `off` force the choice. |

### Rope scaling

`rope_scaling` runs a model past its trained context. Its keys are the
[rope scaling flags](cli.md#rope-scaling-flags) of `gmlx run`, and each one
wins over its key in the GGUF header:

```yaml
models:
  qwen3.8-flash-next-512k:
    path: Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
    rope_scaling:
      type: yarn
      factor: 2.0
      original_context: 262144
```

| Key | Flag | Meaning |
|-----|------|---------|
| <a id="modelsrope_scaling"></a>`type` | `--rope-scaling` | `none`, `linear` or `yarn` |
| `factor` | `--rope-scale` | Expand the context by this factor |
| `freq_scale` | `--rope-freq-scale` | The same value as `factor`, spelled as its inverse |
| `freq_base` | `--rope-freq-base` | Rope base frequency |
| `original_context` | `--yarn-orig-ctx` | The context the model was trained at |
| `ext_factor` | `--yarn-ext-factor` | Extrapolation mix, 1 under yarn and 0 otherwise by default |
| `attn_factor` | `--yarn-attn-factor` | Attention magnitude scale |
| `beta_fast` | `--yarn-beta-fast` | Low correction dimension, 32 by default, or a mistral3 header's |
| `beta_slow` | `--yarn-beta-slow` | High correction dimension, 1 by default, or a mistral3 header's |

Two ids on one GGUF with different `rope_scaling` load as separate models,
and the prompt cache on disk keeps their KV apart. A YaRN factor extends
the context that `/v1/models` reports to `original_context` times the
factor. A linear factor leaves it at the trained context. A constant factor can cost quality on short prompts, so pick the
smallest factor that fits.

## Aliases

An alias gives a model a second name, and can fix a profile to it. The
server lists each alias in `/v1/models` as its own entry, so a client that
picks models from a menu can choose a model and a profile together.

```yaml
aliases:
  fast: gemma-12b
  coder: qwen3.8-27b-ud-q6@coding
```

An alias cannot contain `@` or match a model id. `gmlx pull <name>` adds
the name as an alias with the comment `set by gmlx pull`, and a later pull
of the same name moves it to the new file.

## Image models

Each entry under `image_models` is one image generation model: a DiT GGUF
with its text encoder and VAE. [`gmlx pull`](images.md#make-your-first-image) writes
one for a model it downloads, and [model discovery](#model-discovery) adds
one for a DiT it finds with its parts. The entry's key is its id, which a request
to the image routes puts in its `model` field. Image ids, model ids,
aliases and served assistants share one set of names, so an image id
cannot repeat any of them, and it cannot contain `@`.

```yaml
# doctest: build
models:
  qwen3-4b:
    path: Qwen3-4B-Q4_K_M.gguf
image_models:
  z-image-turbo:
    path: z-image-turbo-Q4_K_M.gguf
    encoder: qwen3-4b
    vae: z-image-vae-BF16.gguf
  qwen-image:
    path: qwen-image-2.1-Q4_K_M.gguf
    encoder: Qwen3-VL-8B-Instruct-Q4_K_M.gguf
    encoder_mmproj: mmproj-Qwen3-VL-8B-Instruct-BF16.gguf
    vae: qwen-image-2.1-vae-F32.gguf
    defaults: {size: 1024x1024, steps: 30}
server:
  defaults:
    image_model: z-image-turbo
```

Image models load into the same memory budget as chat models, and unload
the same way: by `ttl_s`, by [`POST /unload`](api.md#endpoints), or to
make room for another model. The memory an entry counts is its weights
and what one image at its default size needs while it runs, so two ids
with the same files and another default `size` or `guidance` load as two
entries.

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="image_modelspath"></a>`path` | required | The DiT GGUF, found as a model [`path`](#modelspath) is |
| <a id="image_modelsencoder"></a>`encoder` | required | The text encoder: the id of an entry under `models`, whose loaded copy it shares, or a GGUF path |
| <a id="image_modelsencoder_mmproj"></a>`encoder_mmproj` | none | The encoder's vision tower GGUF, which Qwen-Image 2.1 edits from reference images need. A shared encoder brings its model's `mmproj` instead. |
| <a id="image_modelsvae"></a>`vae` | required | The VAE, a GGUF or a safetensors file |
| <a id="image_modelsfamily"></a>`family` | detected | The image family, such as `z-image`, `qwen-image-2.1` or `flux-3-klein`. A file of another family is refused at load. |
| <a id="image_modelsvariant"></a>`variant` | detected | The DiT's variant, such as `turbo`, for a file whose weights match no known variant. A Krea 2 file of unknown weights needs `variant: turbo` to load. |
| <a id="image_modelsadapters"></a>`adapters` | none | LoRA files applied to every request, each a path or `{path, strength}`, strength 1 by default, with optional [schedule](images.md#adapter-schedules) fields |
| <a id="image_modelsupsampler"></a>`upsampler` | none | The `models` id of the chat model that rewrites each prompt, as [Prompt upsampling](images.md#prompt-upsampling) describes |
| <a id="image_modelsupsample_prompt"></a>`upsample_prompt` | the family's | A text file with the system prompt for the `upsampler`, found in `model_dirs` when relative. Qwen-Image 2.1 needs one, which `gmlx pull qwen-image` fetches |
| <a id="image_modelsupsample"></a>`upsample` | `true` | Rewrite prompts with the `upsampler`. `false` runs them as typed, unless a request sends `prompt_upsampling: true`. |
| <a id="image_modelsdefaults"></a>`defaults` | the family's | Request defaults: `size` as `WxH`, `steps`, `guidance`, `sampler` (`euler` or `uni_pc_bh2`), `negative_prompt`, and `int8` on MiniMax-H3-Image |
| <a id="image_modelsencoder_release"></a>`encoder_release` | `auto` | Release the text encoder after each encode: `always`, `never`, or `auto`, which keeps it while the whole model fits in 80 percent of the working budget |
| <a id="image_modelspin"></a>`pin` | `false` | Load at start and stay loaded, as a model's [`pin`](#modelspin) |
| <a id="image_modelsttl_s"></a>`ttl_s` | `server.defaults.ttl_s` | Seconds without a request before the model unloads. `null` or `0` turns off the timeout. |

The `auto` choice of `encoder_release` counts no request LoRAs. A shared
encoder must be a model without adapters. A quantized chat GGUF used as
the encoder gives slightly different images than a full precision encoder
file.

## Video models

Each entry under `video_models` is one video generation model for
[`gmlx video generate`](cli.md#gmlx-video): a DiT GGUF with its text
encoder, its video and audio VAEs and its LoRA. `gmlx video pull` writes
one for each recipe it pulls. Video ids share one set of names with model
ids, image ids, aliases and served assistants.

```yaml
# doctest: build
video_models:
  h3:
    path: unsloth__MiniMax-H3-GGUF/minimax_h3_fl2va_pruned-Q4_K.gguf
    encoder: unsloth__Qwen3-VL-32B-Instruct-GGUF/Qwen3-VL-32B-Instruct-Q4_K_M.gguf
    vae: Comfy-Org__MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors
    audio_vae: Comfy-Org__MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors
    adapters: [lightx2v__Minimax-h3-Turbo/minimax_h3_fl2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors]
    defaults: {steps: 8, shift: 6, size: 1344x768, seconds: 5, int8: off}
```

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="video_modelspath"></a>`path` | required | The DiT GGUF, found as a model [`path`](#modelspath) is |
| <a id="video_modelsencoder"></a>`encoder` | required | The text encoder GGUF |
| <a id="video_modelsencoder_mmproj"></a>`encoder_mmproj` | none | The encoder's vision tower GGUF, which reads a first or last frame |
| <a id="video_modelsvae"></a>`vae` | required | The video VAE safetensors file |
| <a id="video_modelsaudio_vae"></a>`audio_vae` | required | The audio VAE safetensors file |
| <a id="video_modelstiny_vae"></a>`tiny_vae` | none | The TAEH3 file that `--preview` decodes with |
| <a id="video_modelsadapters"></a>`adapters` | none | LoRA files applied to every clip, each a path or `{path, strength}` with strength 1 by default |
| <a id="video_modelsvariant"></a>`variant` | detected | The DiT's variant, such as `fl2va-turbo4` for a merged Turbo file gmlx does not know |
| <a id="video_modelsdefaults"></a>`defaults` | none | Clip defaults: `steps`, `shift`, `size` as `WxH`, `seconds` and `int8`. Unset, steps and shift come from the variant, and a clip is 1344x768 for 5 s |
| <a id="video_modelsupsampler"></a>`upsampler` | none | The `models` id of the chat model that rewrites each prompt, as [Prompt upsampling](video.md#prompt-upsampling) describes |
| <a id="video_modelsupsample_prompt"></a>`upsample_prompt` | none | MiniMax's prompt guide, which the `upsampler` reads, found in `model_dirs` when relative. `gmlx video pull` fetches it |
| <a id="video_modelsupsample"></a>`upsample` | `true` | Rewrite prompts with the `upsampler`. `false` runs them as typed, unless a request sends `prompt_upsampling: true`. |

`defaults.int8` is `off`, the default, `attention`, `linears` or `all`,
the parts of the DiT that run in int8, as
[Faster clips with int8](video.md#faster-clips-with-int8) describes.
`linears` and `all` take more memory.

## Profiles

A profile is a named set of settings that any model can use. Every model
starts from its [family defaults](family-defaults.md), the sampling values
its publisher recommends, so a new file needs no profiles at all.

Some publishers also recommend values for a task, such as a lower
temperature for code. gmlx offers these as built-in profiles called
intents: `@coding`, `@instruct`, `@creative`, `@reasoning-low`,
`@reasoning-medium`, `@reasoning-high`, `@reasoning-max` and
`@reasoning-xhigh`. Add one to the model id to use it:

```sh
gmlx run qwen3.8-27b-ud-q6@coding --prompt "Write a binary search in Go."
```

Your own profiles go under `profiles`. A profile can start from an intent
with `extends` and change only what it sets. In the file, you write an
intent without the `@`, as in `extends: coding`. A profile with an
intent's name replaces that intent.

```yaml
profiles:
  review:
    extends: coding
    system: "You are a terse code reviewer."
    sampling:
      temperature: 0.3
      max_tokens: 2048
  agent:
    chat_template_kwargs: {preserve_thinking: true}
```

### How a request gets its settings

Settings come in layers, and a later layer wins over an earlier one:

| Layer | Set by |
|-------|--------|
| Family defaults | Built in, for each detected family |
| Server default profile | [`server.defaults.profile`](#serverdefaultsprofile) |
| Rule profile | The first matching entry in [`rules`](#rules) |
| Model profile | [`models.*.profile`](#modelsprofile), or `@name` on the request |
| Per-model profile change | [`models.*.profiles`](#modelsprofiles) |
| Model overrides | [`models.*.overrides`](#modelsoverrides) |
| Request fields | The request body |

A request's `@name` replaces the model's own profile rather than adding to
it. `gmlx profiles <id>` prints the sampling values a model resolves to
under each of its profiles, with every layer applied.

### Profile keys

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="profilesextends"></a>`extends` | none | Profile or intent to start from. Each key this profile sets replaces the inherited value. |
| <a id="profilessampling"></a>`sampling` | none | Defaults for the [sampling](#sampling) request fields. A field the request sends wins. |
| <a id="profilesload"></a>`load` | none | [Model loading](#model-loading) keys |
| <a id="profilescache"></a>`cache` | none | [Prompt cache](#prompt-cache) keys that change [`server.cache`](#servercache) for this profile's models |
| <a id="profilessystem"></a>`system` | none | System prompt, used only when the request has no system message |
| <a id="profileschat_template"></a>`chat_template` | the GGUF's | Inline Jinja, or a path to a `.jinja` or `.txt` file, that replaces the GGUF's chat template |
| <a id="profileschat_template_kwargs"></a>`chat_template_kwargs` | none | Variables passed to the chat template on each request. Keys the request sends win. |
| <a id="profilesthinking"></a>`thinking` | the template's | Reasoning `on`, `off` or `adaptive`, on any family |
| <a id="profilesreasoning_effort"></a>`reasoning_effort` | the template's | A reasoning level the template accepts, such as `low`, `medium` or `high` |

`preserve_thinking: true` in `chat_template_kwargs` keeps earlier `<think>`
blocks in the prompt on the Qwen3.6 and Gemma 4 templates, so an agent sees
its earlier reasoning. A template applies at load, so two ids with different
`chat_template` values are two loaded copies.

`thinking` and `reasoning_effort` map to the variable that each model's
template reads, so one profile works across families:

| Family | Template variable | Values |
|--------|-------------------|--------|
| Qwen3.x, GLM | `enable_thinking` | `true` or `false` |
| MiniMax-M3 | `thinking_mode` | Three states, so `adaptive` works |
| MiniMax-M3.1 | None | Thinking is adaptive. In `gmlx chat`, `on` ends the prompt inside the thinking block |
| Kimi K2.x | `thinking` | `true` or `false` |
| Hy3 | `reasoning_effort` | Levels that include `no_think` |
| gpt-oss, Beam | `reasoning_effort` | `low`, `medium` or `high` |

Some templates have no thinking switch, such as gpt-oss, Beam, Muse, K2
Horizon and MiniMax-M3.1. On these, `off` closes each thinking block as soon
as it opens. A [`thinking_budget`](#samplingthinking_budget) you set wins
over it.

Request fields (`enable_thinking`, `thinking` or `reasoning_effort`)
override the profile. An `enable_thinking` setting from the request,
`chat_template_kwargs`, a profile's `sampling` block or
`MLX_VLM_ENABLE_THINKING` automatically maps onto family-specific template
switches (for example, `false` sets `no_think` on Hy4), unless the request
already sets that family switch explicitly in `chat_template_kwargs`.
`gmlx run` and `gmlx chat` accept `--thinking` and `--reasoning-effort`.

A request's `thinking` also takes the z.ai form, `{"type": "enabled"}` or
`{"type": "disabled"}`. In that form, `clear_thinking: false` keeps earlier
reasoning in the prompt.

## Rules

Rules give a profile to every model whose id matches a pattern, so a group
of models can share settings. The first rule that matches wins. A rule
ranks below a model's own `profile` and above
[`server.defaults.profile`](#serverdefaultsprofile).

```yaml
rules:
  - {match: "*coder*", profile: review}
  - {match: "qwen3.8-*", profile: agent}
```

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="rulesmatch"></a>`match` | required | Model ids the rule applies to, as a shell wildcard pattern such as `qwen3.8-*`, not a regular expression |
| <a id="rulesprofile"></a>`profile` | required | The profile the matching models get |

## Sampling

A `sampling` block sets defaults for the request fields that control
generation. It goes in a profile or in a model's `overrides`. Each key is
also a request field of the same name, and the request's value wins. A
default of "family" comes from the [family defaults](family-defaults.md),
and `gmlx profiles <id>` prints it.

```yaml
profiles:
  precise:
    sampling:
      temperature: 0.2
      top_p: 0.9
      max_tokens: 4096
      stop: ["</answer>"]
```

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="samplingtemperature"></a>`temperature` | family | How random each token choice is. `0` always takes the most likely token. Also accepted as `temp`. |
| <a id="samplingtop_p"></a>`top_p` | family | Sample only from the most likely tokens whose probabilities add up to this value. `0` turns it off. |
| <a id="samplingtop_k"></a>`top_k` | family | Sample only from this many of the most likely tokens. `0` turns it off. |
| <a id="samplingmin_p"></a>`min_p` | family | Drop tokens below this share of the most likely token's probability. `0` turns it off. |
| <a id="samplingmax_tokens"></a>`max_tokens` | no limit | Stop after this many tokens. [`gmlx serve --max-tokens`](cli.md#gmlx-serve) caps requests that set none. |
| <a id="samplingseed"></a>`seed` | none | Repeatable sampling for this request, when its batch and the speculation setting also match |
| <a id="samplingstop"></a>`stop` | none | A string, or a list of strings, that ends generation. The Anthropic endpoint uses its own `stop_sequences`. |
| <a id="samplingrepetition_penalty"></a>`repetition_penalty` | off | Lowers the chance of tokens seen in the last `repetition_context_size` tokens. `1` has no effect. |
| <a id="samplingrepetition_context_size"></a>`repetition_context_size` | `20` | Recent tokens that `repetition_penalty` looks at |
| <a id="samplingpresence_penalty"></a>`presence_penalty` | off | Lowers the chance of every token already generated, by the same amount |
| <a id="samplingfrequency_penalty"></a>`frequency_penalty` | off | Lowers the chance of each token in proportion to how often it was generated |
| <a id="samplingxtc_probability"></a>`xtc_probability` | off | Chance that XTC removes the most likely candidates, to vary the text |
| <a id="samplingxtc_threshold"></a>`xtc_threshold` | `0.0` | XTC removes candidates whose probability is above this value |
| <a id="samplingbias_rules"></a>`bias_rules` | none | List of presets (`no_emoji`, `ascii_only`, `no_cjk`, or `PRESET:SCOPE`) or rule objects compiled per tokenizer |
| <a id="samplingtext_bias"></a>`text_bias` | none | Map of words or multi-token phrases to biases (or `{bias, scope, match}` objects), compiled per tokenizer |
| <a id="samplingdry_multiplier"></a>`dry_multiplier` | off | DRY n-gram repetition penalty multiplier (`0` disables it) |
| <a id="samplingdry_base"></a>`dry_base` | `1.75` | Exponential growth base for DRY repetition penalties (at least `1.0`) |
| <a id="samplingdry_allowed_length"></a>`dry_allowed_length` | `2` | Minimum repeated token span length before DRY penalizes continuations |
| <a id="samplingdry_penalty_last_n"></a>`dry_penalty_last_n` | `-1` | Recent tokens scanned by DRY (`-1` scans the full context, `0` disables it) |
| <a id="samplingdry_sequence_breakers"></a>`dry_sequence_breakers` | newline, `:`, `"`, `*` | List of strings whose matching tokens reset DRY n-gram matching |
| <a id="samplingthinking_loop_damping"></a>`thinking_loop_damping` | off | Adaptive penalty scale inside thinking blocks for repeated backtrack pivots (`Wait`, `Hmm`, `Actually`, ...) after two free occurrences |
| <a id="samplingthinking_soft_budget"></a>`thinking_soft_budget` | off | Start nudging the thinking close marker at sentence boundaries after this many reasoning tokens (`-1` disables it) |
| <a id="samplingenable_thinking"></a>`enable_thinking` | the template's | Whether the chat template opens a thinking block. A profile's [`thinking`](#profilesthinking) sets it on any family. |
| <a id="samplingthinking_budget"></a>`thinking_budget` | no limit | Close the thinking block after this many reasoning tokens. `-1` sets no budget. |
| <a id="samplingthinking_budget_message"></a>`thinking_budget_message` | none | Serve only. Text written in the thinking block ahead of the end marker when the budget runs out. |
| <a id="samplingthinking_start_token"></a>`thinking_start_token` | detected | Text that opens the model's reasoning. Family defaults set it for some families. Else gmlx reads it from the chat template or the vocabulary. |
| <a id="samplingthinking_end_token"></a>`thinking_end_token` | detected | Text that closes the model's reasoning. gmlx detects it with the start text. |

When gmlx detects no markers, a `response_format` schema applies from the
first token, and the thinking budget looks for `<think>`. Set both markers
for a model whose reasoning text gmlx does not detect.

In `bias_rules`, a rule object takes `{preset, bias, scope}` or
`{text, bias, scope, match}`. In `text_bias`, each key is the text string and
its value is a bias number or `{bias, scope, match}`. `scope` is `all`
(default), `thinking`, or `answer`. The `no_emoji` preset blocks Unicode emoji,
pictograph, and dingbat blocks, including symbols such as check marks, stars,
and checkboxes.

| `match` | Negative text rules | Positive text rules |
|---|---|---|
| `auto` (default) | Matches any tokenization split across case variants (such as `"As an AI"` -> `"as an AI"`), strips outer whitespace, and enforces word boundaries. | Canonical token match with case variants plus leading space and newline prefixes, so partial suffixes are not boosted. |
| `exact` | Matches any tokenization split of the literal text (keeping outer whitespace) and enforces word boundaries. | Canonical token match of the literal text only. |

Word boundaries keep `"part"` safe from a ban on `"art"`, while scripts without
word spaces or with unspaced particles (such as CJK, Thai, and Hangul) count as
boundaries so mid-sentence bans still fire. Because `_` counts as a word
character, `my_art` survives a ban on `"art"`, and `_Jupiter_` survives a ban
on `"Jupiter"`. A hard ban on a strongly favored word blocks that exact
spelling, though the model can still emit a near-miss misspelling.

```yaml
profiles:
  clean:
    sampling:
      bias_rules:
        - {preset: no_emoji, scope: answer}
        - {text: "As an AI", bias: -100, scope: answer, match: auto}
      text_bias:
        Wait: {bias: -1.5, scope: thinking}
```

On a model with a built-in drafter, `thinking_budget` can run up to one
draft round over, and a request that runs in a batch with other requests
drops it. `gmlx run` and `gmlx chat` ignore `thinking_budget_message`.
[Thinking budget](api.md#thinking-budget) describes the request fields and
the drafters.

To curb repeated phrasing and long reasoning loops without cutting a thought
off mid-sentence, start around `dry_multiplier: 0.8`,
`thinking_loop_damping: 1.0`, and `thinking_soft_budget` at 70 to 80 percent
of `thinking_budget` (or set `thinking_soft_budget` alone when you want no
hard cutoff). Unlike `thinking_budget`, `thinking_soft_budget` and
`thinking_loop_damping` run as logits processors, so they stay active in
batched `gmlx serve` requests and under the default owned MTP engine. Spoken
output (`gmlx run --speech-out` and `/speak` in `gmlx chat`) applies these
processors only to text slots (leaving audio frames untouched), whereas
diffusion models such as DiffusionGemma silently ignore `bias_rules`,
`text_bias`, `dry_*`, `thinking_loop_damping` and `thinking_soft_budget`.

## Model loading

A `load` block changes how a model is built, for example to quantize its KV
cache so that a long context uses less memory. It goes in a profile or in a
model's `overrides`. Two ids that differ in a load key are two loaded
copies. When you serve a single GGUF with no config, each key is also a
[`gmlx serve` flag](cli.md#gmlx-serve), such as `--kv-bits`.

```yaml
profiles:
  long-context:
    load: {kv_bits: 6, kv_quant_scheme: kvarn}
```

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="loadkv_bits"></a>`kv_bits` | none, `6` with `kvarn` | Bits per KV cache value. `uniform` takes 2, 3, 4, 6 or 8, and `kvarn` takes 2, 3, 4, 5, 6 or 8. |
| <a id="loadkv_quant_scheme"></a>`kv_quant_scheme` | `auto` | `auto` [picks for the model](kv-quantization.md#the-scheme-gmlx-picks), `uniform` is affine, and `kvarn` is kvarn |
| <a id="loadkv_group_size"></a>`kv_group_size` | `64` | Group size of `uniform` quantization |
| <a id="loadkv_tail_tokens"></a>`kv_tail_tokens` | `1024` | Newest tokens that stay fp16 under `kvarn`, as a multiple of 128 |
| <a id="loadquantized_kv_start"></a>`quantized_kv_start` | `0` | Tokens the cache holds in fp16 before it quantizes. Batched requests and `kvarn` quantize from the first token. |
| <a id="loadmax_kv_size"></a>`max_kv_size` | no cap | Most context tokens a request may use. `gmlx run` and `gmlx chat` also make the cache a rotating window of this size. |

`prefill_step_size` and `dtype` apply to the whole server, under
[Scheduling](#scheduling).

## Prompt cache

The prompt cache keeps the computed start of recent prompts, so a request
that begins the same way skips that part of prefill. Agents and long chats
gain the most, because they resend the same history every turn.
[`server.cache`](#servercache) sets it for every model, and a `cache` block
in a profile or a model's `overrides` changes it.
[Prompt cache](prompt-cache.md) says what it restores for each architecture.

```yaml
server:
  cache:
    enabled: true
    disk: {path: ~/.cache/gmlx/apc, max_gb: 100}
```

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="cacheenabled"></a>`enabled` | `false` | Turns the prompt cache on. `gmlx init` writes `true`, and `gmlx serve model.gguf` runs with it on. |
| <a id="cacheblock_size"></a>`block_size` | `128` | Tokens per cache block. Models whose sliding window is not divisible by 128 use a smaller size. MLX checkpoints use 16. |
| <a id="cachenum_blocks"></a>`num_blocks` | grows to fit | Blocks in the pool shared by cached prompts and [checkpoints](prompt-cache.md). When full, the oldest go first, and each conversation's newest checkpoint last. |
| <a id="cacheexact_entries"></a>`exact_entries` | `16`, `8` with `disk.path` | Whole-prompt copies kept for hybrid and recurrent models. Each copy is a full cache. |
| <a id="cachehash"></a>`hash` | `fast` | How blocks are identified. `sha256` is stable across processes and costs more per token. |
| <a id="cachedisk"></a>`disk` | `false` | A second tier on the SSD, which survives unloads and restarts. `true` uses the default `path`. |
| <a id="cachediskpath"></a>`disk.path` | `~/.cache/gmlx/apc` | Folder of the SSD tier, under `$XDG_CACHE_HOME` when that is set. Setting it turns the tier on. |
| <a id="cachediskmax_gb"></a>`disk.max_gb` | no limit | Space each namespace may use, in GB. By default each model has its own namespace. |
| <a id="cachedisknamespace"></a>`disk.namespace` | the model path | The partition on disk that the model reads and writes |
| <a id="cachediskworkers"></a>`disk.workers` | `1` | Threads that write entries to disk |
| <a id="cachediskread_mode"></a>`disk.read_mode` | `direct` | How entries are read back: `direct` with plain file reads, `mmap` by mapping the files |

## Model discovery

The `discover` block lists folders that the server scans at each start and
reload. Every GGUF without an entry under `models` becomes a model, named
after its file, so a new file appears after a restart or a reload.
`gmlx run`, `gmlx list` and `gmlx rm` scan the same folders. To write the
entries into the file once instead, run `gmlx init` or `gmlx sync-models`.

```yaml
discover:
  - dir: ~/models
    recursive: true
```

The scan names each model after its file. It drops the shard suffix,
markers such as `mmproj`, `assistant`, `draft` and `mtp`, and imatrix tags,
and adds the short quantization: `Qwen3-8B-Q4_K_M.gguf` becomes
`qwen3-8b-q4`. When two files would get the same name, both get the full
quantization, such as `qwen3-8b-q4-k-m` and `qwen3-8b-q4-k-s`, and a clash
that remains gets a number, as does a name that a model or an image model
already has. `gmlx list` shows the names.

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="discoverdir"></a>`dir` | `null` | The folder to scan. `null` scans every folder in `server.model_dirs`. |
| <a id="discoverrecursive"></a>`recursive` | `false` | Also scan subfolders |
| <a id="discoverpair_mmproj"></a>`pair_mmproj` | `true` | Pair each `mmproj*.gguf` with the quants of the model in the same folder that it matches, or with the quant folders below it |
| <a id="discoverspeculative"></a>`speculative` | `auto` | `auto` and `true` turn on speculative decoding for MTP models and pair drafters, as the model's [`speculative`](#modelsspeculative) does. `false` never does. |

A companion pairs with each quant of its model in the same folder. With
no model beside it, it pairs with every model in the folders one level
down when they are all quants of one model, the layout of repositories
that keep each quant in its own folder. A named companion, such as
`mmproj-Qwen3.8-27B-BF16.gguf`, must match the model's name. A generic
one, such as `mmproj-F16.gguf`, stays unpaired beside models that are not
all quants of one model. Files are quants of one model when their names
match past the quant and their headers give one arch and hidden size. A
companion whose header gives another hidden size than the model's also
stays unpaired. When a folder holds several companions, the first by file
name wins.

A drafter GGUF becomes a model's `draft_gguf` when all of these hold:

- It is in the same folder as the model, or in an `MTP` folder beside the
  model's folder or inside it.
- Its architecture can draft for the model, and their hidden sizes match.
- Its file name matches the model's, or the model is the only one in
  those folders that qualifies.

A drafter whose header names its base model pairs with that model in any
scanned folder. A model these rules leave without one takes the drafter
that `gmlx run` finds for it, which can sit outside the scanned folders,
as in a `<repo>-LiLiCorr-GGUF` repo beside the model's. A model with
`stream` set gets no drafter.

An image DiT becomes an [image model](#image-models) when the scan also
finds its family's text encoder and VAE. Files are matched by their
weights, not their names, and the nearest match to the DiT wins. A text
encoder that is also a chat model, scanned or configured without
adapters, is shared by its id. For the Qwen-Image models the chat model
must also have its `mmproj`. A DiT without its encoder or VAE is
reported with the `gmlx pull` command that fetches them.

## Server

The `server` block sets where the server listens, who may call it, where
models are found, how much memory they may use, and which extra services
run. With no `server` block, the server listens on `127.0.0.1:8080` with
the prompt cache off. The keys below are under `server`, as in the
[complete example](#complete-example).

### Address and authentication

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="serverhost"></a>`host` | `127.0.0.1` | The address to listen on. Any address other than loopback needs `api_key` or `no_auth`. |
| <a id="serverport"></a>`port` | `8080` | The port to listen on |
| <a id="serverapi_key"></a>`api_key` | none | Key every request must send, as `Authorization: Bearer <key>` or `x-api-key: <key>`. Read only from this file. |
| <a id="serverno_auth"></a>`no_auth` | `false` | Accept an address other than loopback without a key, for a proxy that handles authentication |
| <a id="servermedia_urls"></a>`media_urls` | `false` | Let a request name an image, audio or video by an `http(s)://` URL, which the server fetches |
| <a id="servercors_origins"></a>`cors_origins` | none | Web page origins that may call the server, such as `https://chat.example.com` or `http://192.168.1.20:3000` |

The client commands `chat`, `talk`, `ps`, `systemone`, `launch` and
`launch menubar` take `--api-key` to send the key. A change to `api_key`,
`media_urls` or `cors_origins` applies after `gmlx restart`.

With `media_urls` on, any client that reaches the port can make the Mac
fetch from any public host. The server still refuses hosts on the Mac and
the local network.

Pages on `localhost`, `127.0.0.1` and `[::1]`, and desktop apps built on
Electron, Tauri or VS Code webviews, may always call the server. curl sends
no origin and is not affected. For a browser extension, add the origin that
the server log names, such as `chrome-extension://<id>`. These wildcards
allow every extension of one browser:

- `chrome-extension://*` for Chrome, Edge and other Chromium browsers
- `moz-extension://*` for Firefox
- `safari-web-extension://*` for Safari, which changes an extension's ID at
  every start

A listed origin can use the tools of [served assistants](#served-assistants),
which run on the Mac, so prefer one extension's own origin to a wildcard.

### Model folders

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="servermodel_dirs"></a>`model_dirs` | none | Folders searched in order for a relative `path`, `mmproj`, `asr`, `draft_gguf`, adapter or control vector. `gmlx pull` downloads into the first. |
| <a id="serverhf_cache"></a>`hf_cache` | `false` | Run the Hugging Face libraries offline, so the server never downloads. `gmlx init --from-hf-cache` sets it. |

### Services

Each service adds an endpoint. `true` picks the default model.
[Speech, embeddings and rerank](services.md) lists the models each one
accepts.

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="serverstt"></a>`stt` | A served model that [hears audio](services.md#a-served-model-that-hears-audio), if any | Speech-to-text model: an alias such as `whisper-turbo`, a Hugging Face repo id, a folder, or the id of a served model that hears audio. `false` turns it off. |
| <a id="servertts"></a>`tts` | A served model that [speaks](services.md#a-served-model-that-speaks), if any | Text-to-speech model: an alias such as `kokoro`, a Hugging Face repo id, a folder, or the id of a served model that speaks. `false` turns it off. |
| <a id="serverembeddings"></a>`embeddings` | none | Embeddings model: a GGUF path, an `hf:` reference, an alias, or the repo id or folder of an MLX encoder checkpoint |
| <a id="serverembeddings_mmproj"></a>`embeddings_mmproj` | The preset's, or one beside the model | Media projector of an EmbeddingGemma 2 GGUF: a path or an `hf:` reference. `false` runs text only. |
| <a id="serverrerank"></a>`rerank` | none | Reranker: a Qwen3-Reranker GGUF path, an `hf:` reference or an alias |

### Memory and residency

The server keeps several models loaded up to `budget_gb`, and unloads a
model after `ttl_s` idle seconds or when the budget needs room.
[Memory](memory.md) explains which models stay loaded and when two ids
share one loaded copy.

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="serverbudget_gb"></a>`budget_gb` | 0.8 of the GPU working set | Memory that loaded models may use together, in GB |
| <a id="serverreserve_gb"></a>`reserve_gb` | `0` | Optional RAM in decimal GB held outside the GPU limit for macOS and other apps |
| <a id="servermax_models"></a>`max_models` | no limit | Most models loaded at once, checked after the budget |
| <a id="servercache_limit_gb"></a>`cache_limit_gb` | 4 to 12 GiB, set at start | Limit of the MLX buffer cache, in GiB. `0` turns the cache off, a negative value removes the limit. |
| <a id="serverdefaultsmodel"></a>`defaults.model` | the only model, else none | Model for requests that name none, and the first one loaded when no model is pinned |
| <a id="serverdefaultsttl_s"></a>`defaults.ttl_s` | `900` | Seconds without a request before a model that is not pinned unloads. `null` or `0` turns off the timeout. |
| <a id="serverdefaultspreload"></a>`defaults.preload` | none | Models and image models loaded at start, one at a time, after the pinned models. `all` loads every chat model. |
| <a id="serverdefaultsprofile"></a>`defaults.profile` | none | Profile for every model, below rules and the model's own profile |
| <a id="serverdefaultsimage_model"></a>`defaults.image_model` | the only image model, else none | Image model for image requests that name none |

[The MLX buffer cache](memory.md#the-mlx-buffer-cache) says when to change
`cache_limit_gb`.

### Scheduling

These keys apply to every model. Each one except `token_queue_timeout_s`
also has a [`gmlx serve` flag](cli.md#gmlx-serve).

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="serverprefill_step_size"></a>`prefill_step_size` | `2048` (see below) | Prompt chunk size in tokens. A lower value lowers a long prompt's memory peak and slows prefill. |
| <a id="serverdtype"></a>`dtype` | `auto` | Type of activations, unquantized weights and KV cache: `bfloat16`, `float16`, or `auto` (`float16` on M1 and M2) |
| <a id="serverdecode_prefill_ratio"></a>`decode_prefill_ratio` | `auto` | How a new prompt's prefill shares the GPU with generating requests. `auto` keeps generation above half its speed. |
| <a id="serverprefill_tick_ms"></a>`prefill_tick_ms` | `500` | Longest prefill chunk, in ms, while other requests generate. A longer chunk is halved, except on a streamed model. `0` turns off the halving. |
| <a id="servertoken_queue_timeout_s"></a>`token_queue_timeout_s` | `1800` | Seconds a request may wait for its next token before it fails. `0` waits forever. |

`prefill_step_size` defaults to `2048`, rising to `4096` for sparse MoE
models on M5 and newer Macs when memory allows, `8192` when streaming
experts, and `4096` when streaming Hy4. `decode_prefill_ratio` also takes a
number, such as `1.0`, which makes each prefill chunk wait until the
generating requests have had that multiple of its GPU time. `0` runs one
chunk per generation step. [Concurrent requests](concurrency.md) shows the
effect.

### Features

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="serverfamily_defaults"></a>`family_defaults` | `true` | Start each request from its [family defaults](family-defaults.md) and offer the intents. `false` turns off both. |
| <a id="serverstochastic_mtp"></a>`stochastic_mtp` | `true` | Accept more speculative tokens by rejection sampling. Sampled output is not token-identical. A reload does not apply it. |
| <a id="servertypical_accept"></a>`typical_accept` | `0` | Typical speculative acceptance threshold in 0 to 1 for sampled requests, such as `0.15`. `0` keeps strict rejection sampling. A reload does not apply it. |
| <a id="servergpu_keepwarm"></a>`gpu_keepwarm` | `true` | Keep the GPU clock up between tokens of a streamed model with a decode feeder. `false` turns it off. |
| <a id="servermenubar"></a>`menubar` | `true` | Let a server started in the background open the [menu bar app](menubar.md) |
| <a id="servercache"></a>`cache` | `false` | [Prompt cache](#prompt-cache) settings for every model |

[Stochastic acceptance](speculative-decoding.md#stochastic-acceptance) and
[Typical acceptance](speculative-decoding.md#typical-acceptance) describe
`stochastic_mtp` and `typical_accept`.

### Image requests

These keys set how the server answers the image routes for the models
under [`image_models`](#image-models).

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="serverimageurl_ttl_s"></a>`image.url_ttl_s` | `3600` | Seconds a file behind a `url` response stays available |
| <a id="serverimageurl_max_bytes"></a>`image.url_max_bytes` | `1G` | Most bytes of such files kept at once, as bytes or a size such as `2G`. The oldest go first. |
| <a id="serverimagemax_queue"></a>`image.max_queue` | `4` | Image requests that may wait behind the one running. One more gets 429 with `Retry-After`. |
| <a id="serverimageembed_metadata"></a>`image.embed_metadata` | `false` | Write the prompt and settings into each PNG the routes return |
| <a id="serverimagetensor_cache_mb"></a>`image.tensor_cache_mb` | `64` | MB each image model keeps of encoded prompts, and again of reference image latents. The step routes keep as much of uploaded tensors. |
| <a id="serverimageadapter_cache_mb"></a>`image.adapter_cache_mb` | none | Optional cap in MB on the request LoRAs of each image or video model, again on their merged patches and on step route uploads. Unset, LoRAs use free memory. |
| <a id="serverimagesteps_api"></a>`image.steps_api` | `true` | Serve the [image step routes](internals/image-steps.md) that the ComfyUI node pack and `gmlx image bench --via-steps` call. |
| <a id="serverimagesteps_remote"></a>`image.steps_remote` | `false` | Take step route requests from clients beyond loopback. The routes take uploads of any bytes, so they answer loopback clients alone by default. |

Memory accounting for an image model includes its tensor caches at full
size: two `image.tensor_cache_mb` pools, plus a third while step routes
are enabled. A video model with an `upsampler` reserves additional space
beyond `image.tensor_cache_mb` for one long encoded caption (about 120 MiB
on MiniMax-H3) so ComfyUI caption encodes are not rejected. Request LoRAs
are checked when their jobs run (see
[A LoRA is refused for memory](troubleshooting.md#a-lora-is-refused-for-memory)),
and any LoRA exceeding `image.adapter_cache_mb` is rejected with an error
naming that key. At default settings, one model of any family still fits
on a 16 GB Mac at its default quant and size.

### Video jobs

These keys set the job store of [`POST /v1/videos`](video-api.md) for the
models under [`video_models`](#video-models).

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="servervideomax_queue"></a>`video.max_queue` | `2` | Video jobs that may wait behind the one running. One more gets 429 with `Retry-After`. |
| <a id="servervideojob_ttl_s"></a>`video.job_ttl_s` | `86400` | Seconds a finished job and its MP4 stay available from when the job finishes. A job still queued that long after its creation never runs. |
| <a id="servervideostore_max_bytes"></a>`video.store_max_bytes` | `8G` | Most bytes of MP4s and job inputs kept at once, as bytes or a size such as `20G`. The oldest MP4s go first. |

### Structured decisions

These keys set up `POST /v1/systemone`, which
[Structured decisions](decisions.md) describes. `canvas`, `constrained` and
the three think keys apply only to DiffusionGemma. A reload applies new
values to the next request.

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="serversystemonemodel"></a>`systemone.model` | none | Model id or alias, with an optional `@profile`, for a request that names no configured model |
| <a id="serversystemonecanvas"></a>`systemone.canvas` | `64` | Most tokens one [structured read](glossary.md#structured-read) fills, as a positive multiple of 16 |
| <a id="serversystemoneconstrained"></a>`systemone.constrained` | `true` | Compute probabilities over the answer tokens only. `false` uses the full vocabulary. |
| <a id="serversystemonemax_questions"></a>`systemone.max_questions` | `64` | Most questions in one request |
| <a id="serversystemonemax_samples"></a>`systemone.max_samples` | `32` | Most `samples` and `auto_max` a request may ask for. A larger value is lowered to this one. |
| <a id="serversystemonethink"></a>`systemone.think` | `0` | Thought budget in tokens, from 0 to 4096, for a request that sets none. `"auto"` thinks only when an answer is uncertain. |
| <a id="serversystemonethink_threshold"></a>`systemone.think_threshold` | `0.8` | Under `"auto"`, think when the chosen label's probability is below this value |
| <a id="serversystemonethink_budget"></a>`systemone.think_budget` | `64` | Under `"auto"`, the thought budget in tokens |

### Served assistants

The server can run the [assistant's](#assistant) tool loop itself and offer
each assistant as a model. A client that names the assistant as its model
gets tools without a loop of its own, as
[Assistant](assistant.md#served-assistants) describes.

```yaml
server:
  assistants:
    helper:
      model: qwen3.8-27b-ud-q6
      mcp: []
```

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="serverassistantsmodel"></a>`assistants.*.model` | required | The configured model that answers for the assistant |
| <a id="serverassistantsmemory"></a>`assistants.*.memory` | `false` | Long-term memory, in one store that all the assistant's clients share |
| <a id="serverassistantsmcp"></a>`assistants.*.mcp` | `null` | Tool servers, with the keys of [`assistant.mcp`](#assistantmcp). `null` uses `assistant.mcp`, `[]` gives no tools. |
| <a id="serverassistant_allow_remote"></a>`assistant_allow_remote` | `false` | Allow served assistants on an address other than loopback. Their tools run on the server's Mac. |

## Voice

The `talk` block sets up the voice client [`gmlx talk`](talk.md) and the
menu bar app's voice sessions. Most keys also have a
[`gmlx talk` flag](cli.md#gmlx-talk), which wins over the file.

```yaml
talk:
  model: qwen3.8-27b-ud-q6@instruct
  voice: af_heart
  mode: vad
  vad: {silence_ms: 450}
```

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="talkmodel"></a>`model` | the server's default | Model id or alias to talk to, with an optional `@profile` |
| <a id="talkvoice"></a>`voice` | the server's default | A Kokoro preset or a Qwen3-TTS speaker name |
| <a id="talkspeed"></a>`speed` | `1.0` | Speaking speed, from 0.25 to 4 |
| <a id="talksystem"></a>`system` | a prompt for speakable text | System prompt for the spoken persona. `null` or `""` sends none. |
| <a id="talklanguage"></a>`language` | detected | Language hint for speech recognition, such as `en` |
| <a id="talkmax_tokens"></a>`max_tokens` | no limit | Most tokens in a spoken reply |
| <a id="talkmode"></a>`mode` | `wake` | How listening starts: `wake` on the wake phrase, `vad` on any speech, `ptt` on Space, `text` from typed prompts |
| <a id="talkwake_word"></a>`wake_word` | `hey assistant` | The wake phrase, any English text. It needs no training. |
| <a id="talkwake_threshold"></a>`wake_threshold` | `0.3` | Confidence, from 0 to 1, that the wake phrase needs. A higher value gives fewer false wakes. |
| <a id="talkpush_to_talk_modifier"></a>`push_to_talk_modifier` | `globe` | Modifier held with Space for the menu bar hotkey: `globe`, `right-command`, `right-option` or `control` |
| <a id="talkinput_device"></a>`input_device` | the system input | Microphone, by part of its name or by index. `/devices` in `gmlx talk` lists them. |
| <a id="talkoutput_device"></a>`output_device` | the system output | Speaker, by part of its name or by index |
| <a id="talkchime"></a>`chime` | `true` | Play a sound on wake and at the end of a turn |
| <a id="talkbrain"></a>`brain` | `chat` | What answers: `chat` is the plain model, `assistant` adds the [assistant](#assistant) block's tools and memory |
| <a id="talkvadthreshold"></a>`vad.threshold` | `0.6` | Speech probability, from 0 to 1, above which audio counts as speech |
| <a id="talkvadsilence_ms"></a>`vad.silence_ms` | `550` | Pause in ms that ends an utterance. Lower answers sooner and cuts off more sentences. |
| <a id="talkvadmin_speech_ms"></a>`vad.min_speech_ms` | `300` | Utterances shorter than this many ms are dropped as noise |
| <a id="talkvadpre_roll_ms"></a>`vad.pre_roll_ms` | `400` | Audio in ms kept from before speech starts |

## Assistant

The `assistant` block gives the built-in assistant its tools and memory.
`gmlx chat --assistant`, `gmlx talk` with `brain: assistant`, and
[served assistants](#served-assistants) use it. The coding agents that
`gmlx launch` connects do not. [Assistant](assistant.md) explains the tool
loop and memory.

```yaml
assistant:
  max_tool_rounds: 8
  mcp:
    - name: files
      command: [npx, -y, "@modelcontextprotocol/server-filesystem", "/Users/me/notes"]
    - name: search
      url: http://127.0.0.1:8931/mcp
  memory:
    top_k: 6
```

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="assistantmax_tool_rounds"></a>`max_tool_rounds` | `8` | Most rounds of tool calls in one turn before the model must answer |
| <a id="assistanttool_timeout_s"></a>`tool_timeout_s` | `60` | Most seconds one tool call may take |
| <a id="assistantmcp"></a>`mcp` | none | [MCP](glossary.md#mcp) servers that provide the tools. Each entry has a `name` and one of `command` and `url`. |
| <a id="assistantmcpname"></a>`mcp[].name` | required | A name for the server, unique in the list |
| <a id="assistantmcpcommand"></a>`mcp[].command` | none | Command that starts a server over stdio, as a list of arguments or a shell-style string |
| <a id="assistantmcpurl"></a>`mcp[].url` | none | Address of a server over streamable HTTP |
| <a id="assistantmcpenv"></a>`mcp[].env` | none | Environment variables for a stdio server, such as the token it needs |
| <a id="assistantmemoryenabled"></a>`memory.enabled` | `true` | Remember facts across conversations. Needs [`server.embeddings`](#serverembeddings). |
| <a id="assistantmemorypath"></a>`memory.path` | `~/.local/share/gmlx/assistant-memory.db` | Database file of the memory, under `$XDG_DATA_HOME` when that is set |
| <a id="assistantmemorytop_k"></a>`memory.top_k` | `4` | Remembered facts added to each turn |
| <a id="assistantmemoryextract"></a>`memory.extract` | `true` | Store short facts that the model extracts. `false` stores each exchange as it is. |
| <a id="assistantmemoryttl_days"></a>`memory.ttl_days` | forever | Facts older than this many days are forgotten at start |
| <a id="assistantmemorymax_items"></a>`memory.max_items` | `20000` | Most facts the store holds |

A stdio server gets only `HOME`, `PATH`, `SHELL`, `TERM`, `USER` and
`LOGNAME` from your environment, so put anything else it needs in `env`.
Its log goes to `~/.cache/gmlx/mcp-<name>.log`.

## Launch

The `launch` block configures [container mode](launch-container.md) and
defines [custom agents](launch-agents.md). `launch` reads it only from the
config file in your home folder, `~/.config/gmlx/gmlx.yaml` or
`~/.gmlx.yaml`, never from a file that `--config` names. The server ignores
the block.

Keys under `launch.container` apply to every client. Each one also works
under `launch.container.clients.<client>` for a single client, where the
client's value wins and lists from both levels add up. Eight keys exist only
under a client. Agents take most of these keys, plus five of their own.

This block turns on container mode with more memory, gives Claude Code a
volume and a seed, runs Open WebUI from its official image with the served
assistant `home`, and defines the agent `research-bot`:

```yaml
# doctest: build
launch:
  container:
    enabled: true
    memory: 6G
    clients:
      claude-code:
        volumes: [claude-pg:/var/lib/postgresql:8G]
        seed: [~/.claude/CLAUDE.md]
      open-webui:
        image: ghcr.io/open-webui/open-webui:v0.14.0
        command: image
        assistants: [home]
  agents:
    research-bot:
      runtime: python
      command: [research-bot]
```

### `launch.container`

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="launchcontainerenabled"></a>`enabled` | `false` | Run clients in a container. `--container` and `--no-container` override it. |
| <a id="launchcontainermount_cwd"></a>`mount_cwd` | `true`, `false` for `open-webui` and `elia` | Share the current folder read-write at the same path, and start the client there. `--mount-cwd` and `--no-mount-cwd` override it. |
| <a id="launchcontainermounts"></a>`mounts` | none | More folders to share, each `PATH[:DST][:ro]`. `PATH` is a full path or starts with `~`. `--mount` adds entries. |
| <a id="launchcontainervolumes"></a>`volumes` | none | Named volumes, each `NAME:/path[:SIZE]`, created with `SIZE` when missing. The default size is `32G`. |
| <a id="launchcontainerforward"></a>`forward` | none | Ports the container reaches on its own `127.0.0.1`, which lead to the same ports on the Mac's `127.0.0.1`. `--forward` adds ports. |
| <a id="launchcontainernetwork"></a>`network` | `default` | `default` reaches the internet and your local network. `none` reaches only the gmlx server and forwarded ports. `--network` overrides it. |
| <a id="launchcontainercpus"></a>`cpus` | `4` | CPUs the container gets. `--cpus` overrides it. |
| <a id="launchcontainermemory"></a>`memory` | `4G` | Memory the container gets, such as `6144M`. It counts against the memory the model server can use. `--memory` overrides it. |
| <a id="launchcontainerssh_agent"></a>`ssh_agent` | `false` | `true` lets the client use the SSH agent in `SSH_AUTH_SOCK`. A socket path gives it that agent instead. |
| <a id="launchcontainerenv"></a>`env` | none | Variables for the container: `NAME` passes yours in, `NAME=VALUE` sets one. `--env` adds entries. |
| <a id="launchcontaineropen_browser"></a>`open_browser` | `true` | Open a [browser app](launch-container.md#browser-apps) in the Mac's browser once it answers. `false` prints the address. |
| <a id="launchcontainerpaste_copy_max"></a>`paste_copy_max` | `1G` | Largest pasted file that `launch` copies from another disk into the private home. A file on the same disk is cloned, with no limit. |

For a variable that is part of the client's settings, such as
`OPENAI_API_KEY` or `ANTHROPIC_BASE_URL`, an `env` entry `NAME` keeps
launch's value. Only `NAME=VALUE` replaces it.

A volume under a client is separate for each project, while a volume at
the top level is shared by every project and client. With `ssh_agent`, the
client can sign with every key in the agent. To use 1Password's agent, give
its socket path,
`~/Library/Group Containers/2BUA8C4S2C.com.1password/t/agent.sock`.

More on each key:

- [Volumes](container-access.md#volumes),
  [Forwarded ports](container-access.md#forwarded-ports) and
  [Pasting files and images](container-access.md#pasting-files-and-images)
- [Limits](container-security.md#limits) for `memory`
- [Access you turn on](container-security.md#access-you-turn-on) for
  `ssh_agent`, `forward`, `env` and `network`

### `launch.container.clients`

Settings for single clients, keyed by `claude-code`, `codex`, `opencode`, `pi`,
`omp`, `hermes`, `goose`, `aichat`, `elia`, `open-webui` or `dsh`. Each
client takes the keys above and these eight:

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="launchcontainerclientsimage"></a>`image` | the image gmlx builds | Run this image, a local tag or a registry reference. Not with `build`, `packages` or `version`. |
| <a id="launchcontainerclientsbuild"></a>`build` | the image gmlx builds | Build the image from this Containerfile, or from a folder with a `Containerfile` or `Dockerfile`. A full path or one that starts with `~`. |
| <a id="launchcontainerclientscommand"></a>`command` | the client's own | A list replaces the client's command. `image` runs the image's own ENTRYPOINT and CMD. |
| <a id="launchcontainerclientspackages"></a>`packages` | none | Debian packages added to the image gmlx builds. With `build`, only when the Containerfile starts from the client's `:base`. |
| <a id="launchcontainerclientsversion"></a>`version` | the shipped pin | Pin a different exact client version in the shipped image. Never `latest`. With `build`, only when the Containerfile uses `:base`. |
| <a id="launchcontainerclientssha256"></a>`sha256` | the shipped digest | 64-character lowercase hex sha256 digest of the release asset, required with `version` for `omp`, `goose` and `aichat`. |
| <a id="launchcontainerclientsseed"></a>`seed` | none | Files and folders copied from your home folder into the private home, at the same path |
| <a id="launchcontainerclientsassistants"></a>`assistants` | none | [Served assistants](#served-assistants) the client can use. The others stay hidden from it. |

[Container images](container-images.md) covers `image`, `build` and
`command`. Here a client gets extra packages and two seeds:

```yaml
# doctest: build
launch:
  container:
    clients:
      claude-code:
        packages: [make, python3, postgresql-client]
        seed: [~/.claude/CLAUDE.md, ~/.claude/commands]
```

[Seeds](container-access.md#seeds) says when a seed is copied.
`--seed-instructions` also seeds the client's instruction and skill files,
which [Instructions and skills](container-access.md#instructions-and-skills)
lists. A served assistant's tools run on the Mac, so list assistants only
for chat apps where you write the messages, as
[What the client reaches on the server](container-security.md#what-the-client-reaches-on-the-server)
explains.

### `launch.agents`

Each entry under `launch.agents` defines a [custom agent](launch-agents.md),
such as `research-bot` in the example above. A name starts with a
lowercase letter and holds lowercase letters and digits, with single `-` or
`_` characters between them, as in `research-bot` or `ci_fixer2`. It has at
most 32 characters, does not end in `-` or `_`, and is not a client's name
or `menubar`.

An agent needs `command` and one of `runtime`, `image` or `build`. It also
takes every key of `launch.container` except `enabled` and `clients`, and
the client keys `image`, `build`, `seed` and `assistants`. The table lists
`command`, which an agent always needs, and the five keys only agents take:

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="launchagentscommand"></a>`command` | required | A list that starts the agent, or `image` for the image's own ENTRYPOINT and CMD. With `runtime`, the list runs in the project's environment. |
| <a id="launchagentsruntime"></a>`runtime` | none | `python` installs dependencies with uv, and `node` installs `package.json` dependencies with npm or pnpm. Without it, the command runs as written. |
| <a id="launchagentssource"></a>`source` | the current folder | The project folder whose dependencies the runtime installs, shared read-only. A full path or one that starts with `~`. Only with `runtime`. |
| <a id="launchagentsapi"></a>`api` | `openai` | `openai` sets the `OPENAI_` variables, `anthropic` the `ANTHROPIC_` ones, and `none` neither |
| <a id="launchagentsmodel"></a>`model` | the server's default | The served model in `GMLX_MODEL`. `--model` overrides it. |
| <a id="launchagentsweb_port"></a>`web_port` | none | Port of the agent's web app in the container, which makes it a browser app. Without it, the agent runs in the terminal. |

[Custom agents](launch-agents.md) covers
[dependencies at run time](launch-agents.md#dependencies-at-run-time),
[the source folder](launch-agents.md#the-source-folder),
[what the agent gets](launch-agents.md#what-the-agent-gets) and
[a browser interface](launch-agents.md#a-browser-interface).

## Cluster

The `cluster` block sets this Mac's part in an experimental cluster: Macs joined by a
Thunderbolt cable and paired with `gmlx cluster pair`, which split the
layers of a model too big for one of them. [Clusters](cluster.md) is the
guide. A Mac with no peer paired does not start the cluster unless
`cluster.enabled` is true, though invalid values still fail config load.
Every key has a default, so most setups leave it out.

```yaml
cluster:
  name: studio
  port: 8790
  bind: thunderbolt
  timeout_s: 60
models:
  big:
    path: Big-Model-Q4_K_M.gguf
    cluster:
      split: always
      nodes: [studio, laptop]
      cuts: [40]
```

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="clusterenabled"></a>`enabled` | on when a Mac is paired | Run the cluster port in this process. `false` keeps a paired Mac out of every cluster. Turning a running cluster off takes a restart. |
| <a id="clustername"></a>`name` | the computer name | This Mac's name in `gmlx cluster status` on the other Macs, in lowercase letters, digits and dashes |
| <a id="clusterport"></a>`port` | `8790` | TCP port of the cluster link. When another process holds it, the cluster is off in this one, with one log line. |
| <a id="clusterbind"></a>`bind` | `thunderbolt` | Where the port listens: `thunderbolt` for the Thunderbolt bridge, `loopback`, an interface name such as `en0`, or one address. Loopback is always bound as well. |
| <a id="clusterdiscover"></a>`discover` | `true` | Offer this Mac on the Thunderbolt bridge while `gmlx cluster pair` waits, so the other Mac finds it without an address, and while the server's cluster runs |
| <a id="clustertransport"></a>`transport` | `tcp` | How tensors cross the cable. `tcp` is the only one so far. |
| <a id="clusterpeers"></a>`peers` | none | Settings of each paired Mac, under the name `gmlx cluster status` lists: `transport`, how this Mac reaches that one, over `transport` above |
| <a id="clustercoordinate"></a>`coordinate` | `auto` | `never`: this Mac splits no model of its own and loads each one as it does without a cluster; it still holds layers for other Macs |
| <a id="clustersplit"></a>`split` | `auto` | The default of every model's `cluster` key |
| <a id="clusteroptimize"></a>`optimize` | `balanced` | What a split model's cuts favor, from its profile's times: `decode` for the fastest tokens, `prefill` for the fastest prompts, `balanced` for both |
| <a id="clusterprefill_weight"></a>`prefill_weight` | `0.5` | The share of prompt time in `balanced`, from `0`, as `decode`, to `1`, as `prefill` |
| <a id="clusterlearn"></a>`learn` | `true` | Save a split's measured times to its profile when the split closes. `false` keeps each profile as it is ([Tune a split](cluster-tuning.md#tune-a-split)). |
| <a id="clusterreserve_gb"></a>`reserve_gb` | `0` | Memory this Mac keeps back from what it offers to the other Macs |
| <a id="clustertimeout_s"></a>`timeout_s` | `60` | Seconds a cache request may take, and seconds without progress before a model load or file transfer fails. Above `2`. |
| <a id="clusterforward_timeout_s"></a>`forward_timeout_s` | `300` | Most seconds one forward pass on another Mac may take |
| <a id="clusterload_queue_timeout_s"></a>`load_queue_timeout_s` | `600` | Most seconds a model load waits in another Mac's queue before it starts, summed over each time it waits |
| <a id="clusterload_timeout_s"></a>`load_timeout_s` | `3600` | Most seconds one model load or file transfer to another Mac may take, however it progresses |
| <a id="clusterdrain_wait_s"></a>`drain_wait_s` | `120` | Seconds a load on this Mac waits for a busy part of another Mac's model to finish and free its memory |
| <a id="clusterrehome_idle_s"></a>`rehome_idle_s` | `300` | Seconds a split model sits idle before it loads whole on this Mac once it fits here again. `0` keeps it split. |
| <a id="clusterpush_dir"></a>`push_dir` | the first `server.model_dirs` folder | Folder that receives the GGUFs another Mac sends |
| <a id="clusterpush_reserve_gb"></a>`push_reserve_gb` | `20` | Free disk space, in GB, that a received file must leave |

The keys in seconds and GB take a finite number of at least `0`. The
`timeout_s` keys take a finite number above `0`, and `cluster.timeout_s`
takes one above `2`. A value such as `.inf` or `.nan` fails the config
load, on a Mac with no peer paired too.

`bind` never takes a wildcard such as `0.0.0.0`, `::` or an empty value,
which would listen on every network of the Mac. The port's addresses are
read when it opens, so an address the bridge gets later, as when the
cable is plugged in after the server starts, is listened on after a
restart.

A model's `cluster` key takes `auto`, `never` or `always`, or a mapping
of these keys:

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="modelsclustersplit"></a>`split` | `cluster.split` | `auto` splits only a model that does not fit this Mac, `never` keeps it on this Mac, `always` splits it or fails to load |
| <a id="modelsclusternodes"></a>`nodes` | the plan's | The Macs to use in layer order, by name: this Mac at any position and at least one paired Mac. One name alone is refused. |
| <a id="modelsclustercuts"></a>`cuts` | the plan's | The layer each Mac after the first starts at, in rising order |
| <a id="modelsclusterctx"></a>`ctx` | the model's context | Target context length the plan aims to reserve KV for (not a refusal limit when weights fit) |
| <a id="modelsclusterwidth"></a>`width` | `1` | Requests at once the plan reserves KV for |
| <a id="modelsclusteroptimize"></a>`optimize` | `cluster.optimize` | What this model's cuts favor: `decode`, `prefill` or `balanced` |
| <a id="modelsclusterprefill_weight"></a>`prefill_weight` | `cluster.prefill_weight` | The share of prompt time in `balanced` for this model |

`cluster: false` means `never`. `nodes` and `cuts` under `split: never`
are an error, and with both set there is one cut fewer than nodes. When
`cluster.name` is set, that name must appear in `nodes`, at any position.

## Chat themes

The `theme` and `themes` keys set the colors of [`gmlx chat`](chat.md).

```yaml
theme: my-black
themes:
  my-black:
    extends: dark
    heading: {bold: true, rgb: "#88c0d0"}
```

| Key | Default | Meaning |
|-----|---------|---------|
| <a id="theme"></a>`theme` | `dark` | Theme each chat starts with: a built-in name or one from `themes`. `--theme` and `/theme` change it. |
| <a id="themes"></a>`themes` | none | Your own themes, keyed by name. A theme with a built-in name replaces it. |

Each theme sets styles for kinds of text, such as `heading` and `thinking`,
and takes `extends` for the ones it leaves out. [Themes](chat.md#themes)
lists them.

## Changing the file

gmlx checks the whole file each time it reads it. An unknown key fails the
load and names the key, so a typo such as `pinned:` for `pin:` is caught
before the server starts. Under `sampling`, `load` and `cache`, an unknown
key prints only a warning and the load goes on, so read the server log
after you change those blocks.

A running server reads its file again on `POST /v1/reload` or `SIGHUP`, and
the commands that edit the file send the reload for you:

```sh
curl -X POST http://127.0.0.1:8080/v1/reload   # with api_key set, add -H "Authorization: Bearer <key>"
gmlx restart                                   # applies everything, such as a new api_key
```

Loaded models stay loaded through a reload. A change to a model's load
settings, such as `mmproj` or `speculative`, applies the next time it loads.
A reload also turns each [service](#services) on or off, or moves it to
another model.

| Command | What it changes |
|---------|-----------------|
| `gmlx sync-models` | Adds new GGUFs from `model_dirs` and removes entries whose file is gone |
| `gmlx pull` | Adds an entry for each GGUF it downloads |
| `gmlx rm` | Deletes a model's files and its entry |

These commands keep your comments and formatting. Pass `--no-reload` to
`init`, `sync-models` or `rm` to leave a running server alone, and
`--no-register` to `gmlx pull` to leave the file alone.

## Flags and environment variables

Some settings also have a `gmlx serve` flag or an environment variable.
The flag wins, then the key in the file, then the variable. Three variables
win over the file: `GMLX_CACHE_LIMIT_GB` over `server.cache_limit_gb`,
`GMLX_MTP_WIDTH_CAP` over each model's `speculative_width_cap`, and
`GMLX_CLUSTER=0` over `cluster.enabled`. For
`typical_accept`, a model's own `typical_accept` key overrides `gmlx serve
--typical-accept`, while the flag overrides `server.typical_accept` and
`GMLX_SPEC_TYPICAL_ACCEPT`. The flags are in the
[CLI reference](cli.md#gmlx-serve) and the variables in
[Environment variables](env-vars.md).

## Complete example

This file uses the blocks most setups need:

```yaml
# doctest: build
server:
  model_dirs: [~/models]
  budget_gb: 96
  cache:
    enabled: true
    disk: {path: ~/.cache/gmlx/apc, max_gb: 200}
  defaults:
    model: qwen3.8-27b-ud-q6
    ttl_s: 900
profiles:
  review:
    extends: coding
    system: "You are a terse senior engineer."
    sampling: {temperature: 0.2, max_tokens: 4096}
  long-context:
    load: {kv_bits: 8}
rules:
  - {match: "*coder*", profile: review}
models:
  qwen3.8-27b-ud-q6:
    path: Qwen3.8-27B-UD-Q6_K.gguf
    speculative: true
    pin: true
    profiles:
      coding: {sampling: {min_p: 0.05}}         # changes @coding for this model
    overrides: {sampling: {max_tokens: 8192}}   # wins over every profile
  gemma-31b:
    path: google_gemma-4-31B-it-Q6_K_L.gguf
    draft_gguf: gemma-4-31B-it-assistant.Q8_0.gguf
  gemma-e4b:
    path: gemma-4-E4B-it-Q6_K.gguf
    mmproj: mmproj-gemma-4-E4B-it-bf16.gguf
    profile: long-context
aliases:
  coder: qwen3.8-27b-ud-q6@review
assistant:
  mcp:
    - {name: clock, command: [uvx, mcp-server-time]}
discover:
  - {dir: null, recursive: true}   # serves GGUFs in model_dirs that have no entry
```

The smallest useful file has one model with a path:

```yaml
# doctest: build
models:
  my-model:
    path: ~/models/my-model-Q4_K_M.gguf
```
