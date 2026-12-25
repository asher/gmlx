# Troubleshooting

Run [gmlx doctor](cli.md#gmlx-doctor) first. It checks each part of a
working setup and names the fix for each check that fails. For a coding
agent or chat app that does not connect, read its entry under
[The clients](launch.md#the-clients).

- [Installing](#installing)
- [Downloading and loading models](#downloading-and-loading-models)
- [Starting the server](#starting-the-server)
- [Requests](#requests)
- [Memory](#memory)
- [Image generation](#image-generation)
- [Video generation](#video-generation)
- [ComfyUI](#comfyui)
- [Container mode](#container-mode)
- [Clusters](#clusters)
- [Voice](#voice)
- [Distillation](#distillation)
- [Reinforcement learning](#reinforcement-learning)
- [Logs and files](#logs-and-files)

## Installing

### The install fails on macOS before 26.2

The mlx-kquant kernels need macOS 26.2 or newer, and `gmlx doctor` warns on
an older version. Update macOS in System Settings, then install gmlx again.

### `gmlx: command not found` in a new terminal

A [pip](installation.md#pip) install lives in a Python venv, and each new
terminal starts with that venv inactive. Activate it again:

```sh
source <install dir>/.venv/bin/activate
```

Homebrew and `uv tool install` keep `gmlx` on PATH in every terminal.

## Downloading and loading models

### `not enough disk space`, or a download stopped partway

Run the same `gmlx pull` again. It resumes from the bytes already on disk.

- Not enough disk space: free some, pass `--to DIR` for another volume, or
  pass `--force` to skip the check.
- `stale partial download`: the repo replaced the file. Delete the `.part`
  file that the message names, and pull again.
- A flaky or slow host: raise `GMLX_PULL_RETRIES` or `GMLX_PULL_TIMEOUT`
  ([Command environment variables](env-vars.md#commands)).
- A load says `incomplete split GGUF` or `truncated GGUF`: pull again. A
  pull skips a file that exists, so delete a truncated file first.

### A gated or private repo will not download

Hugging Face answers 401 or 403. Accept the repo's terms on its Hugging Face
page, and check that your token has access to it. gmlx sends `HF_TOKEN`, or
the token that `hf auth login` stored.

### `GGUF architecture 'X' is not supported`

gmlx has no code for this model architecture.
[Supported architectures](arch-coverage.md) lists the ones it runs, and
`gmlx validate` shows a file's architecture before you download it.

### A tensor type is marked `<- no kernel`

The file uses a tensor type that gmlx cannot run, usually the plain ternary
`TQ1_0` or `TQ2_0`. Pick another quant from the same repo.
`gmlx validate hf:<org>/<repo>` lists the files without downloading, and a
uniform K-quant [decodes faster](performance.md#choosing-a-quant-for-speed) than a mixed or IQ build.

### A Hadamard-folded file refuses to load

gmlx runs a Hadamard-folded file only as a dense Qwen3.5, 3.6 or 3.8 model
at fold version 1, never as a drafter. Pick an unfolded quant. Before you
download, look for a `weights: Hadamard-folded` line in `gmlx validate`,
because its `loadable` verdict does not cover the fold.

## Starting the server

### `./gmlx.yaml` is ignored

Move the file to `~/.config/gmlx/gmlx.yaml`. gmlx does not load a config
from the current folder because a client in a container could write one
there. If a login item still points to the old path, the `login start` row
of `gmlx doctor` prints the commands to update it.

### `gmlx status` reports 0 models served

The config lists no models, or the server skipped every entry. `gmlx logs`
shows a line for each skip:

- `[server] skipping model`: the entry's file is missing.
- `[server] model_dirs root missing`: a folder in
  [`server.model_dirs`](config.md#servermodel_dirs) does not exist. Use
  `~` or an absolute path, not a relative path.

### `binding 0.0.0.0 exposes this server beyond localhost`

A server that the network can reach needs a key in
[`server.api_key`](config.md#serverapi_key).

### `binding 0.0.0.0 exposes the assistant tool loop beyond localhost`

With [served assistants](assistant.md#served-assistants), anyone with the
API key could run tools on the Mac. gmlx refuses to bind a host other than
localhost unless you set
[`server.assistant_allow_remote`](config.md#serverassistant_allow_remote).

### Port 8080 is already in use

`gmlx status` shows whether a gmlx server holds the port, and `gmlx stop`
stops it. A server from `gmlx service install` starts again at login until
`gmlx service uninstall`. For another program, `lsof -i :8080` names it, or
serve on another port with `--port 8081`.

### The first request after startup is slow

That request loaded the model. To load a model at startup,
[pin](config.md#modelspin) it or list it in
[`server.defaults.preload`](config.md#serverdefaultspreload). A slow first
turn on a long prompt is prefill instead, which the
[prompt cache](prompt-cache.md) shortens on later turns.

## Requests

### 404 `model_not_found`

The server never downloads a model on a request. Use an id from
`gmlx list`, which the error also gives in `available_models`, or fetch the
model with `gmlx pull`. A file that `--to` saved outside your model folders
needs `gmlx sync-models --models-dir DIR` or a [`models`](config.md#models)
entry.

A 400 `unknown_profile` means that a suffix such as `@coding` names no
intent or profile. The error lists the valid names.

### 404 `model_file_missing`

The model's GGUF was deleted, moved or renamed, and the log shows
`[server] skipping model '<id>'`. Restore the file, and the id works again
with no restart. When the file is gone for good, `gmlx sync-models` removes
its entry.

A missing [`server.embeddings`](config.md#serverembeddings) or
[`server.rerank`](config.md#serverrerank) file turns that service off. Once
the file is back, reload the server or run `gmlx restart`.

### `the chat template of <file> drops message text`

Replies ignore what you sent, and a request with a system prompt can fail
with 500. For models that also take images, the server sends each message
as a list of parts, and this template renders only plain strings. Replace
it, usually with the base model's template, through `--chat-template` on
[gmlx serve](cli.md#gmlx-serve) or
[`chat_template`](config.md#profileschat_template) in a profile or in the
model's `overrides`.

### Requests get 503

A 503 carries a `Retry-After` header, and its error type says why:

| Type | Cause | What to do |
|------|-------|------------|
| `server_overloaded` | More requests wait than the queue cap allows. | Retry after the delay, or raise `GMLX_QUEUE_DEPTH_CAP`. |
| `model_load_deferred` | The model cannot load beside the busy resident models. | Retry after the delay, or keep fewer models resident. |

[Limits and back-pressure](api.md#limits-and-back-pressure) lists every
limit a request can hit.

### A request with media gets 400 or 413

The server takes media only inline or from its media folder, as
[Media in requests](api.md#media-in-requests) describes. `gmlx logs` shows
the message, with the command that copies a file into the media folder.

### `server_overloaded_shed`

A streamed reply ends early with an error of type `server_overloaded_shed`,
code `row_shed` and `finish_reason: shed`. Under memory pressure, concurrent
requests are paused and resumed automatically once room returns. A request
fails with `server_overloaded_shed` only when it runs alone and still cannot
fit at `GMLX_PREFILL_MIN_STEP` after all caches are reclaimed. Send it again
with a shorter prompt or smaller context, and read [Memory](#memory) if it
happens often.

### A web page or browser extension gets 403 or a CORS error

The page's origin is not in
[`server.cors_origins`](config.md#servercors_origins). `gmlx logs` names the
origin. Add it to `server.cors_origins` and run `gmlx restart`.

An extension's origin holds an ID that the browser gives it:

- Chrome and Edge show it on the extension's card in `chrome://extensions`
  or `edge://extensions`, with Developer mode on.
- Firefox shows it as the Internal UUID in `about:debugging`, under This
  Firefox.
- Safari changes it at every start, so list `safari-web-extension://*`.

Do not list a website's origin for an extension, because every page on that
site could then call the server. A page opened from disk sends
`Origin: null`, so serve it from `http://localhost:<port>` instead.

## Memory

### `cannot fit:`, `out of GPU memory mid-run`, or the Mac swaps

The weights plus the KV cache need more memory than the GPU may use.
[Memory and the KV cache](memory.md) shows how to estimate both. To fix it:

- Use a [quantized KV cache](kv-quantization.md).
- Use a smaller context or a smaller quant.
- [Stream](streaming.md) a MoE model that is larger than memory.
- On a server with several models, lower
  [`server.budget_gb`](config.md#serverbudget_gb) or
  [`server.max_models`](config.md#servermax_models).

To try anyway when the model weights exceed the GPU limit, set
[`GMLX_OVERCOMMIT=1`](env-vars.md#commands).

### `the experts stream because the model is over its memory budget` or `the experts stream because they do not fit in the memory free now`

A MoE model's experts did not fit in memory, so they stream from disk and
decode slower. The line gives the memory the experts need and the memory
they were judged against. Before a load, `gmlx validate` says what the
load will do with the memory free now. To keep the experts in memory, set
`GMLX_OVERCOMMIT=1`, with which the Mac may swap. When the line names the
memory free now, quitting another model or other apps and loading again
also keeps them:

```sh
gmlx validate model.gguf
GMLX_OVERCOMMIT=1 gmlx run model.gguf
```

[When a MoE streams its experts](streaming.md#when-a-moe-streams-its-experts)
lists the ways to keep the experts in memory and what each costs.

### `auto MTP is off: the experts stay in memory`

The MTP drafter that `run` and `chat` turn on by themselves does not fit
beside the experts, so the load decodes without speculation. To speculate,
pass `--speculative`, which streams the experts to make room for the
drafter:

```sh
gmlx run model.gguf --speculative
```

`gmlx serve` logs the same line for a model with `speculative: auto`, which
`gmlx init` and `gmlx sync-models` write, or one that a `discover` scan found.
Set `speculative: true` on its entry, or in the `discover` block, to stream
the experts and keep the drafter.

### `a folder scan set stream: experts, and the model now fits`

`gmlx serve` logs this at its start, for each entry that an older folder
scan marked `stream: experts` and that now keeps its experts in memory
without the key. The key still streams the experts, so the model decodes
slower:

```text
[server] warning: flash-next: a folder scan set stream: experts, and the model now fits with its table read from the file, so its experts stream. Run gmlx sync-models to keep them in memory.
```

`gmlx sync-models` drops the key and keeps a `stream` key that you wrote.
`gmlx doctor` names the same entries on its `stream marks` row.

```sh
gmlx sync-models
```

## Image generation

### `image request does not fit`

The estimated peak for the image at this size exceeds the working budget,
and the message names the largest part. When the model weights themselves
exceed the budget, the load is refused. When the weights fit, gmlx logs this
message as a warning, applies available memory levers such as releasing the
text encoder or tiling VAE decode, and proceeds under runtime memory checks.
To lower memory use, try these in order:

- A smaller image, such as `--size 768x768` on `gmlx image generate`, or
  `"size": "768x768"` in a request.
- A smaller DiT quant. `gmlx pull z-image-turbo --quant Q3_K_M` downloads
  it and adds it as a new model, `z-image-turbo-q3-k-m`.
- A smaller text encoder as well, with `--encoder-quant Q4_K_M` on that
  pull.

`GMLX_OVERCOMMIT=1` skips the weight check. The run can then take more
memory than macOS can give it, so the Mac swaps and slows down. On a 16 GB
Mac it can stop responding until it restarts.

### `VAE decode of ... estimate ... exceeds ... free`

The VAE decode (or `VAE encode` for an edit) is estimated to need more
memory than is currently free at this size. Automatic mode switches to
tiled VAE passes when whole-image decode does not fit. When tiling is
forced off or even tiled decode exceeds free memory, gmlx logs a warning,
reclaims available caches, and proceeds. Make a smaller image or quit apps
that hold a lot of memory if the pass slows down or hits an out-of-memory
error. `GMLX_OVERCOMMIT=1` suppresses the check, with the risk the
[`image request does not fit`](#image-request-does-not-fit) entry describes.

### `The ... weights of ... GiB exceed the working budget of ... GiB`

The model's files alone are larger than the memory gmlx may use, which
happens with a quant meant for a Mac with more memory. Pull the model
without `--quant` to get the quant for this Mac, or a smaller one, as
[`image request does not fit`](#image-request-does-not-fit) shows.

### `size WxH does not fit in memory beside the models now loaded`

The server answers 400 when an image of that size does not fit beside the
chat models it has loaded. The message names the largest size of the same
shape that fits. Send that size, leave out `size` to get the model's
default, or unload chat models with [`POST /unload`](api.md#endpoints).

### `needs an M3 or newer`

`gmlx pull` refuses an image model on an M1 or M2 Mac before it downloads
anything, and `--force` downloads the files anyway. The models run in
bfloat16, which M1 and M2 chips lack. On those Macs `gmlx image generate`
and the server refuse Qwen-Image 2.1, Krea 2, MOSS-Image, FLUX.2 klein
and FLUX.3 klein with `needs bfloat16, which the M1 chip lacks`. Z-Image-Turbo can
run in float16, as the next entry describes.

### `runs in float16 on the M1 chip, which misses the reference checks`

Z-Image-Turbo can run in float16 on an M1 or M2, where the other image
models cannot. Its images then differ from those of an M3 or newer, because
float16 misses the reference checks. With
[`GMLX_IMAGE_ALLOW_FP16=1`](env-vars.md#runtime) set, `gmlx pull`,
`gmlx image generate` and the server run it that way.

### `no such file, and no image model of that id`

`gmlx image generate` takes the id of an image model in your configuration,
or the path of a DiT file. The message lists the ids the configuration has,
and `gmlx list --image` lists them too. `gmlx pull z-image-turbo` adds one.

### `--encoder and --vae are required with a DiT path`

Given the path of a DiT file, `generate` also needs the text encoder and VAE
files. Use the id that `gmlx pull` added instead, which brings both.

### `no image model is configured on this server`

The server has no image model, and answers 404 `model_not_found`.
`gmlx pull z-image-turbo` downloads one and adds it to the running server.

### `is not an image model` or `is an image model`

The request sent a chat model to an image route, or an image model to a
chat route, and got 400 `wrong_model_kind`. The message lists the image
models, or names the route the model takes.

### 400 `image_model_mismatch`

The text encoder, VAE or mmproj of an image model's entry belongs to
another model, and the message names the part. Set the entry's `encoder`,
`vae` or `encoder_mmproj` to the file made for this model, or pull the
model by name, which takes the parts that match.

### `is not the ... VAE, and a download would land on it`

`gmlx pull` found another file where it would save one of the model's parts.
Move or delete that file, and pull again.

### `has sha256 ..., and the ... VAE at ... has ...`

The VAE that `gmlx pull` downloaded is not the published file. Delete the
file that the message names, and pull again.

### FLUX.3 klein flow-map guidance or sampler errors

Triggered by `is a flow map, which samples without guidance: drop cfg ...` or `is a flow map, which samples with euler only, not ...`.

FLUX.3 klein is distilled to sample without guidance and with the `euler`
sampler alone. Leave out `--guidance` and `--sampler`, the request's
`guidance` and `sampler`, and the entry's `defaults.guidance` and
`defaults.sampler`, or set them to 1 and `euler`. FLUX.3 klein Base takes
other values of both.

### `distilled DiT samples without guidance: drop guidance ...`

FLUX.2 klein is distilled to sample without guidance. Leave out
`--guidance`, the request's `guidance` and the entry's
`defaults.guidance`, or set them to 1. FLUX.2 klein Base takes guidance.

### `has a side under 64` or `is wider or taller than 8 to 1`

FLUX.2 klein takes a reference image whose sides are 64 pixels or more,
and whose long side is at most 8 times its short side. The message names
the image and its size. Crop or resize that image into those limits.

### `gmlx image does not apply` or `is not a ... adapter`

The LoRA is of a kind gmlx does not apply, or it was made for another
model. [Use a LoRA](images.md#use-a-lora) says which LoRAs work.

### `gmlx applies them and ComfyUI drops them`

The LoRA loads in `gmlx image`, and ComfyUI's LoraLoader skips its keys,
so ComfyUI makes the image without it. A FLUX.3 klein LoRA trained with
diffusers is one: ComfyUI reads FLUX.3 keys only in the GGUF names, under
`lora_unet_` or `diffusion_model.`. A FLUX.2 klein LoRA in diffusers names
that trains the modulation layers or the time embedder is another:
ComfyUI has no diffusers name for those layers, so it drops those pairs
and applies the rest.

### `has text encoder layers; set it on the image model's adapters instead`

A LoRA in a request applies to the DiT only, so the server refuses one that
also trains the text encoder. List it in the image model's
[`adapters`](config.md#image_modelsadapters), where both halves apply.

### `never an absolute path` or `is not a configured adapter or a file in a model folder`

A LoRA in a request is named by a path inside one of your model folders,
such as `loras/watercolor.safetensors`, or by the file name of one in the
entry's `adapters`. Move the file into a model folder and use its path
there.

### A LoRA is refused for memory

When a LoRA needs memory that is not free, the server makes room for it
before it runs: it lets idle LoRAs and uploads go and unloads idle
models, as a model load does. A pinned model stays loaded, as
[`pin`](config.md#modelspin) describes. A LoRA that still does not fit
is refused. The message names what needs the memory, such as the
request's adapters or the LoRA matrices of an upload, the GB it needs,
and the room or what holds the request up. Each 503 carries
`Retry-After`:

- `... need ... GB of memory, over the ... GB the server's memory budget
  leaves beside ...` (413): the LoRAs do not fit beside the pinned models,
  even with every other model unloaded. An images API request on an
  image model counts that model and the chat model it shares as its
  encoder too, loaded or not, and the message names them. Use a smaller
  LoRA or fewer of them, or unpin a model.
- `... and ... GB is free beside the models in use (...); retry when one
  is idle` (503): the models named are generating, and their memory goes
  once they are idle. The server waits for a chat model among them up to
  the `Retry-After` seconds before it answers. Send the request again
  when one finishes. In ComfyUI, queue the prompt again.
- `... and ... GB is free beside layers other Macs placed here, which
  drain to make room; retry when they are unloaded` (503): the layers of
  a model split across Macs hold the memory while their requests run.
  They unload once those finish, and the server waits for them up to the
  `Retry-After` seconds before it answers. Send the request again then.
- `... and the image worker is busy with ...; retry when it is idle`
  (503): an upload waited the `Retry-After` seconds for a job of the
  image models named, with the memory free. Send it again when the job
  ends.
- `... and the server is loading ... (... GB) now; retry when it is
  loaded` (503): a model load holds the memory. Send the request again
  once the model is loaded.
- `... and the server is loading or unloading another model now; retry
  when it is done` (503): a model load or unload held the request up past
  the `Retry-After` seconds. Send it again when that ends.
- `... and ... GB is free; unload a model or retry when the requests in
  flight finish` (503): no model whose memory goes once idle is
  generating, and a preloaded or pinned model or the LoRAs and uploads of
  other requests hold the room. Unload a model with
  [`POST /unload`](api.md#endpoints), or send the request again once the
  other requests finish.
- `... GB is free in the working set now; retry when the models in use
  finish` (503): macOS has less memory free than the plan counts on while
  other models run. Retry when they finish.
- `... GB is free in the working set now; close other apps or unload a
  model to make room` (503): no model is in use, and other apps hold the
  memory macOS has free. Close one, or unload a model with
  [`POST /unload`](api.md#endpoints).
- `... and ... is idle on the image worker; unload it (POST /unload) to
  make room` (503), or `on the video worker`: the room is held by idle
  models of the other kind, image or video, which a LoRA's turn does not
  unload. Unload them with [`POST /unload`](api.md#endpoints), then send
  the request again. A video job fails with this message.

With
[`image.adapter_cache_mb`](config.md#serverimageadapter_cache_mb) set, a
LoRA over that cap is refused with a message that names the key. Raise the
cap, or remove the key to let LoRAs use the memory free.

## Video generation

### `the smallest MiniMax-H3 clip does not fit in memory`

MiniMax-H3 needs 32 GB of memory or more. On a smaller Mac,
`gmlx video pull` refuses before it downloads anything, since the text
encoder alone needs more memory than gmlx may use there. `--force`
downloads the files anyway, and `gmlx video generate` then refuses every
clip.

### `this clip does not fit in memory`

`gmlx video generate` checks the clip against the Mac's memory before it
loads models, and the message names the setting to change. When the known
model weights of a phase exceed the working budget, the run stops before
loading. When the weights fit and only the estimated activation peak exceeds
the budget, gmlx logs a warning and runs with runtime cache reclaim between
phases.
[Clip length, size and memory](video.md#clip-length-size-and-memory)
lists the largest clip each Mac makes. `GMLX_OVERCOMMIT=1` skips the weight
check, and the Mac can then swap, as
[`image request does not fit`](#image-request-does-not-fit) describes.

### `MiniMax-H3 needs an M3 or newer`

The model runs in bfloat16, which M1 and M2 chips lack. `gmlx video pull`
refuses it on those Macs before it downloads anything, and `--force`
downloads it anyway. `gmlx video generate` and `gmlx video bench` refuse
to run it.

### `--first-frame needs the encoder's vision tower`

A first or last frame is read through the text encoder's vision tower,
its `mmproj` file, which `gmlx video pull` downloads with the model and
names in the entry as
[`encoder_mmproj`](config.md#video_modelsencoder_mmproj). Pass
`--mmproj` when `MODEL` is a DiT GGUF, or add the key to an entry you
wrote yourself. A `gmlx serve` entry without the key refuses a ComfyUI
first or last frame with `names no encoder_mmproj`.

### `MiniMax-H3 fasth3 runs text to video only`

FastH3 takes no keyframe or guide. Run the clip on `h3`, or without
`--first-frame`, `--last-frame`, `--guide` and `--guide-audio`. In
ComfyUI, leave `first_frame` and `last_frame` unconnected and add no
`Add Guide for MiniMax H3` node.

### `a ...-frame guide clip at frame ... does not fit in the clip's ... frames`

The frames a guide video keeps, which
[Keyframes and guides](video.md#keyframes-and-guides) gives, must fit in
the clip from the guide's frame on. Move the guide to an earlier frame,
make the clip longer, or cut the video shorter.

### Int8 refusals

An [int8](video.md#faster-clips-with-int8) value this Mac or install
cannot run is refused before any weight loads, with one of these
messages:

- `MiniMax-H3 fl2va runs with int8 attention, whose kernel needs a GPU
  with NAX units (M5 or newer), and this Mac's GPU has none`, or the same
  with `int8 linears`: every value but `off` needs an M5 or newer. Run at
  `off`.
- `..., and the installed mlx-kquant X has no sdpa_qk8; update mlx-kquant
  to 0.5.10 or later`, or `... has no int8_matmul; update mlx-kquant to
  0.5.11 or later`: the installed mlx-kquant has no int8 kernel. Update
  gmlx, which brings the mlx-kquant it needs.
- `MiniMax-H3 fasth3 runs video sparse attention, and int8 attention
  applies to dense attention only`: run `fasth3` at `off` or `linears`,
  or the clip on `h3`.
- `this model's entry loads its DiT at int8 off, so a request names int8
  off or attention, not linears; set the entry's defaults.int8 to run
  linears`: the linear layers are converted as the DiT loads, so a job or
  a ComfyUI loader can change the attention only. Set `defaults.int8` on
  the entry, or add a second entry on the same files at the value you
  want.
- A memory refusal that names `int8 off or attention`, or `int8 off` on
  `fasth3`: the clip or the DiT does not fit with the int8 weights of
  `linears` or `all`, which [take more memory](video.md#faster-clips-with-int8).
  Run at the value the message names, which keeps the file's weights, or
  make the clip smaller. The text depends on where the check runs:
  - `this clip does not fit in memory: ... Run with int8 off or
    attention, which keep the file's linears, or try a smaller size or a
    shorter clip`, from `gmlx video generate`, and from `gmlx video
    bench` as `the WxHxF shape does not fit in memory: ...`.
  - `this clip does not fit in memory: ... Run with int8 off or
    attention, or try --size WxH, which fits at this length`, the same
    from `gmlx video generate` when a smaller size or length fits at the
    current setting.
  - `The MiniMax-H3 DiT weights of ... GiB exceed the working budget of
    ... GiB. Run with int8 off or attention, or try a smaller DiT quant`,
    from the check before the DiT loads.
  - `video model '...' needs ... GiB for one ... clip of ... frames, over
    the working budget of ... GiB. Set a smaller defaults.size or
    defaults.seconds, or defaults.int8 off or attention`, from
    `gmlx serve` for an entry at `linears` or `all`.

### Video jobs

These are the answers and job errors of
[`POST /v1/videos`](video-api.md#errors).

- `The gmlx server finds no ffmpeg on its PATH` (501): the server writes
  each MP4 through ffmpeg. Install it with `brew install ffmpeg`, or start
  the server from a shell whose PATH holds it.
- `the video job queue is full; retry later` (429): more jobs wait than
  [`video.max_queue`](config.md#video-jobs). Send the job again after the
  `Retry-After` seconds, or raise the setting.
- `the files of this job are ..., and the video job store has ... of room
  left` (413), or `the keyframe ... is ..., and the video job store has
  ... of room left` (413) for a JSON body's keyframe: the job store holds
  [`video.store_max_bytes`](config.md#video-jobs) of clips and inputs.
  Delete finished jobs you have downloaded, send smaller files, or raise
  the setting. With `..., and ... of it is held by uploads arriving now`,
  other jobs' files are arriving in the store. They stay as those jobs'
  inputs until the jobs end, so wait for one to end or delete one.
- `a ... clip of ... frames on ... does not fit in memory` (413): the clip
  does not fit beside the pinned models even with every other model
  unloaded. The message lists the memory of each phase and what to
  change, as [`this clip does not fit in
  memory`](#this-clip-does-not-fit-in-memory) describes.
- `a clip of ... does not fit in memory beside the models now loaded`, as
  a job's error with status 400: the clip did not fit beside the models
  loaded when it ran. Unload a model with [`POST /unload`](api.md#endpoints)
  and submit the job again, or make the clip smaller.
- `the encode of ..., a guide clip of ... frames of ..., does not fit in
  memory beside the models now loaded: no window fits`, as a job's error
  with status 400: the guide video's encode did not fit beside the models
  loaded, even a few seconds at a time. Unload a model with
  [`POST /unload`](api.md#endpoints) and submit the job again, or make the
  clip smaller.
- `server_restarted`: the server stopped while the job was queued or
  running, and a job does not resume. Submit it again.
- `upsample_failed`: the entry's upsampler gave no caption for a job whose
  prompt it rewrites. The server log names the reason. Fix the entry's
  `upsampler`, or send the job with `prompt_upsampling: false`.
- `timed_out`, `the job waited for memory until it expired`: models in use
  held the memory the job needed until the job's
  [`video.job_ttl_s`](config.md#video-jobs) ran out. Submit it again when
  the server is less busy.
- `timed_out`, `the job was still queued when it expired`: the jobs ahead
  of it ran for its whole `job_ttl_s`. Submit it again, or raise
  `job_ttl_s`.

## ComfyUI

[ComfyUI troubleshooting](comfyui-troubleshooting.md) covers node
installs, version mismatches, step-contract errors and ComfyUI video
memory refusals.

## Container mode

[Container and agent troubleshooting](container-troubleshooting.md)
covers Apple container setup, mounts, ports, image builds and custom
agent failures.

## Clusters

Cluster mode is experimental. Multi-Mac Thunderbolt operation and macOS
Local Network permission have not yet been tested on real two-Mac
hardware.

### `hint: macOS Local Network permission may be off`

macOS holds back Thunderbolt Bridge traffic until the app that runs gmlx
is allowed to reach the local network. `gmlx doctor` names the app that
holds the permission (your terminal app for CLI commands, or the gmlx
app for `gmlx service`).

- Open System Settings, Privacy and Security, Local Network, and turn on
  that app.
- For the menu bar app, run `gmlx restart` in a terminal to add the
  Local Network keys if the server log asks for them.
- Terminal, SSH sessions and root processes are exempt and need no
  permission. Note that `gmlx service install` (including `--headless`)
  runs as a per-user launchd agent under the gmlx app, which is not
  exempt.

### `warning: no Thunderbolt Bridge address was found`

Or `warning: the running gmlx serve listener on port N is bound to ...`.
The server listens on the bridge addresses that existed when its cluster
started, so a cable plugged in later is not picked up automatically.

- Connect the Thunderbolt cable and confirm `gmlx cluster status` shows
  the bridge up with an address.
- Restart the server with `gmlx restart`, or the `launchctl kickstart -k`
  command that `gmlx restart` prints for a `--headless` service.

### `The server at ... runs with its cluster off`

A server that started before the first pairing stays in single-Mac mode
until it restarts or reloads.

- Restart it with the command `gmlx cluster pair` or `gmlx cluster status`
  prints (`gmlx restart` for background servers, or stop and start a
  foreground `gmlx serve` in its terminal).
- Or reload the running server with `POST /v1/reload` or `kill -HUP` to
  start its cluster with the latest config. A reload never stops a
  cluster that is already running.

### `has different source files` or `install the same releases`

Every Mac in a cluster must run the same versions of `gmlx`,
`mlx-kquant` and `mlx`, and the same source files.

- Upgrade or reinstall so all Macs report the same versions in
  `gmlx cluster status`.
- For development builds with identical versions but different source
  files, set `GMLX_CLUSTER_ALLOW_SKEW=1` on both Macs to link anyway.

### A large MoE model streams from disk instead of splitting

`gmlx init`, `gmlx pull` and `gmlx sync-models` automatically add
`stream: experts` to any MoE model larger than one Mac's memory budget,
and entries with `stream:` stay local and never split.

- Open `~/.config/gmlx/gmlx.yaml` and delete the `stream: experts` line
  under that model.
- Reload or restart the server (`POST /v1/reload` or `gmlx restart`),
  then check `gmlx cluster plan <model>`.

### `no split over the paired Macs holds the weights`

The combined memory offered by your paired Macs is smaller than the
model's weights.

- Check `gmlx cluster status` to make sure every paired Mac's server is
  up and that idle models are not locked in RAM with `pin: true`.
- If the gap is small, raise macOS's GPU memory limit
  (`iogpu.wired_limit_mb`) on one or both Macs as described in
  [The GPU memory limit](memory.md#the-gpu-memory-limit).
- As a last resort, set `GMLX_OVERCOMMIT=1` for the server on the Mac
  that gets the request, and also on the other Mac if its own share is
  over its limit. Loading past physical RAM can trigger heavy swap or
  freeze macOS.

### `drain to make room; retry when they are unloaded` (503)

Another Mac's split model holds layers in this Mac's memory while its
requests run. Retry after the `Retry-After` header once those requests
finish. See [A LoRA is refused for memory](#a-lora-is-refused-for-memory)
and [Requests get 503](#requests-get-503) for related 503 messages.

## Voice

### The mic never works in talk

macOS gives the microphone to the terminal app that you run `gmlx talk`
from. In System Settings, open Privacy & Security, then Microphone, and
turn on your terminal app. If you dismissed the prompt long ago, turn the
entry off and on again. `gmlx talk --list-devices` shows whether any input
device is visible.

### Transcription or speech fails because ffmpeg is not found

Transcription, or speech in mp3, flac or opus, answers 500. Install ffmpeg,
and send the request again with no restart:

```sh
brew install ffmpeg
```

The server never runs an ffmpeg from a folder that a container session
shares or shared read-write, and the log names each folder it skips. Once
you trust a folder that only an earlier session shared, run
`gmlx launch --forget-share PATH`, as
[The share history](container-security.md#the-share-history) explains.

## Distillation

### A distill step fails or the adapter learns nothing

[Distillation troubleshooting](distill-troubleshooting.md)
covers each step, and [gmlx distill](distill-reference.md) lists the exit
codes.

## Reinforcement learning

### An RL or preference run stalls, truncates, or overfits

[Reinforcement learning troubleshooting](rl.md#troubleshooting) covers
RLVR runs (`novar=1.00`, truncation, verifier or environment errors, and
drift),
[Preference troubleshooting](rl-preference.md#troubleshooting) covers
DPO, SimPO, and `--init-adapter` issues, and
[Exit codes](cli.md#exit-codes) lists `gmlx rl` exit codes.

## Logs and files

### Where the logs are

```sh
gmlx logs -f                # Follows the background server's log.
gmlx serve --print-config   # Prints the full config the server would run with.
```

Each finished request logs a line with the model, the token counts and the
timing. `gmlx ps` lists the resident models.

### Where files are on disk

Paths under `~/.cache` and `~/.local/share` follow `XDG_CACHE_HOME` and
`XDG_DATA_HOME` when they are set.

| Path | Contents |
|------|----------|
| `~/.config/gmlx/gmlx.yaml`, `~/.gmlx.yaml` | The config, as [Where gmlx looks](config.md#where-gmlx-looks) describes. |
| `~/.config/gmlx/` | Client configs that `gmlx launch` writes. |
| `~/.config/gmlx/comfyui.json` | The ComfyUI settings and what `gmlx comfyui install` recorded. |
| `~/.local/share/gmlx/comfyui/` | The copy of the gmlx nodes that each ComfyUI's `custom_nodes/comfyui-gmlx` links to. |
| `~/.pi/agent/`, `~/.omp/agent/`, `~/.config/goose/config.yaml`, `~/.hermes/config.yaml` | Client files that `gmlx launch` adds its settings to. Delete those settings to remove gmlx. |
| `~/.cache/gmlx/` | Server runfiles and logs, chat input history and the GGUF header cache. |
| `~/.cache/gmlx/apc/` | The prompt cache, when the disk tier is on and has no `path` of its own. |
| `~/.cache/gmlx/media/` | Media files that requests name, as [Media in requests](api.md#media-in-requests) describes. |
| `~/.cache/gmlx/images/` | The images behind `url` answers of the [image routes](images.md), a folder per server port. They expire after `server.image.url_ttl_s`. |
| `~/.cache/gmlx/talk/` | The wake-word and voice-activity models of `gmlx talk`. |
| `~/.cache/huggingface/` | The files that `hf:` references resolve from. |
| `~/.local/share/gmlx/chats/` | Saved chat sessions. |
| `~/.local/share/gmlx/cluster/` | Cluster identity (`node.json`), pairing keys (`peers.json`) and saved split profiles (`profiles/`). |
| `~/.local/share/gmlx/assistant-memory.db` | The assistant's memory, with an `assistant-<id>.db` beside it for each served assistant. |
| `~/Library/Application Support/gmlx/` | The menu bar app bundle. |
| `~/Library/LaunchAgents/com.gmlx.*.plist` | Login items from `gmlx service install`. |
| `~/.open-webui/` | Open WebUI chat history. |
| `~/.local/share/gmlx/launch/` | Container mode's private homes, browser app ports, locks and records. |
| `~/.cache/gmlx/launch/` | Container mode's session logs, detached session output and session folders. |
| Your model folders | The GGUFs that `pull` downloads. |

[Removing gmlx](installation.md#removing-gmlx) gives the steps that remove
gmlx and these files.
