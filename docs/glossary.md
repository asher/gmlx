# Glossary

This page explains the terms that gmlx prints in its logs, help and errors,
and that these docs use. Each entry links to the page that covers it.

## Adapter and LoRA

A small file of weight changes that adjusts a base model for a task. One
base in memory can serve several. See [LoRA adapters](lora.md).

## APC

Automatic prefix caching, the [prompt cache](#prompt-cache). Its log lines
start with `APC`, such as `APC tier:`.

## Arena

The GPU memory where a streamed MoE model keeps its most used experts. The
log prints its size as `[stream] memory budget:`. See
[Models larger than memory](streaming.md).

## Budget

The memory that a server lets its models use, set by
[`server.budget_gb`](config.md#serverbudget_gb). To fit a new model, the
server unloads the least recently used models that are not pinned or busy.

## Canvas

The block of positions that a diffusion model such as DiffusionGemma writes
its reply into, all at once. See [Structured read](#structured-read).

## Codec

The quantization type of one tensor, such as `Q4_K` or `IQ2_XXS`. A file can
mix codecs, and `gmlx validate` lists them.

## Context and depth

The context is everything in the model's input, in tokens: the conversation,
pasted files and the reply so far. Depth is how many tokens it holds now.

## Control vector

A small per-layer vector added to a model's hidden activations during
inference to steer style or behavior without changing weights. Build one from
contrasting prompts with `gmlx cvec make` or train one with
`gmlx rl --adapter-type cvec`. See
[Control vectors](capture.md#control-vectors).

## Coordinator and follower

In a [cluster](cluster.md), the coordinator is the Mac that receives
your requests and holds the model's embedding and output head. Each
paired Mac holding other layers for that split is a follower.

## Custom agent

A program of your own, defined under `launch.agents`, that `gmlx launch`
runs in a container. See [Custom agents](launch-agents.md).

## Cut and segment

In a [cluster](cluster.md), a segment is the contiguous slice of model
layers held by one Mac, and a cut is the layer index where one Mac's
segment ends and the next Mac's segment starts.

## DFlash

A drafter that proposes a whole block of tokens in one pass. See
[DFlash drafters](speculative-decoding.md#dflash-drafters).

## Discovery

The scan that finds GGUF files in a folder, names each model and pairs it
with its mmproj and drafter. `gmlx init` and `gmlx sync-models` use it. See
[Model discovery](config.md#model-discovery).

## DiT

The diffusion transformer, the core weight file of an image or video model
that turns random noise into a picture or clip. At each [step](#steps) it
predicts less noise, guided by the prompt. See
[Image generation](images.md) and [Video generation](video.md).

## DPO and SimPO

Preference optimization methods that steer a model toward chosen replies
over rejected ones. DPO compares against a frozen reference model, while
SimPO skips the reference model and normalizes by reply length. See
[Preference optimization and SFT continuation](rl-preference.md).

## Drafter

The small predictor that [speculative decoding](#speculative-decoding-and-mtp)
uses: a [native head](#native-head) or a separate companion GGUF.

## Evolution Strategies (ES)

A forward-only RL algorithm (`gmlx rl --algo es`) that trains an adapter
or control vector without backpropagation. Each step scores matched pairs
of opposite-sign weight tweaks (`+noise` and `-noise`) on the same
prompts and moves the weights toward the better-scoring tweaks. Because
it skips the backward pass, it works with `--stream-experts` on MoE
models larger than RAM. See
[Evolution Strategies and over-RAM MoE RL](rl.md#evolution-strategies-and-over-ram-moe-rl).

## Expert and MoE

A mixture-of-experts (MoE) model is built from many small sub-networks called
experts, and each token uses only a few. `35B-A3B` means 3B active
parameters. A MoE model larger than memory can [stream](#stream) its experts.

## Family defaults

The sampling settings that a model family's publisher recommends, with its
intents. Each request starts from them. See
[Family defaults](family-defaults.md).

## Feeder

The code that moves expert weights for a [streamed](#stream) model. The
prefill feeder stages each layer's experts from the GGUF during prefill.
The decode feeder serves experts from the [arena](#arena) and reads the
misses from disk, and the log prints `[stream] decode feeder arena hit rate:`.
`--prefill-feeder` and `--decode-feeder` turn them off with `--no-`. See
[Models larger than memory](streaming.md).

## GDN

Gated delta net, a recurrent layer in Qwen3.5, 3.6, 3.8 and some other
families. Its state has a fixed size, so these models use less memory at
depth.

## GGUF

The single-file model format that the open-model community publishes on
Hugging Face. gmlx runs it as published. A reference such as
`hf:org/repo/file.gguf` points at a file there, for `gmlx pull`.

## Governor

The server's memory policy, reported under `memory` and `governor` in
`GET /v1/metrics`. When measured free memory under the macOS GPU limit is
too small for the next step, it reclaims memory in one fixed order:

1. Cheap caches: the [MLX buffer cache](memory.md#the-mlx-buffer-cache),
   peer snapshots and the decode [arena](#arena) above its floor.
2. Smaller prefill chunks and narrower speculative widths.
3. Non-pinned lookup tables and idle peer segments of another Mac's split.
4. Local prompt caches, coldest entries first.
5. Pausing the newest replayable requests while sending stream keepalives,
   failing a request only when it runs alone at the smallest chunk.

A request that arrives short of memory does not wait when idle caches can
cover what it is short of: the server evicts the shortfall from peer bytes,
the prompt cache (coldest entries first) and the drafter's prefix cache,
then admits it. It waits only when those caches cannot cover the shortfall.

`governor.band` projects that live state to `green`, `yellow`, `orange` or
`red` for dashboards and readiness checks.

See [Memory](memory.md) and [Capacity and metrics](capacity.md).

## GRPO, Dr.GRPO and DAPO

Group-based reinforcement learning algorithms that sample several replies
to the same prompt, compare their checker scores inside the group, and
reward the better ones. Dr.GRPO avoids dividing by reward standard
deviation or reply length, and DAPO averages per token across all kept
replies in the step batch. See [Reinforcement learning](rl.md).

## Guidance

How strongly each image [step](#steps) is pushed toward the prompt and away
from a negative prompt. A guidance of 1 turns it off, and the
[DiT](#dit) then runs once per step instead of twice. Turbo models are made
for guidance 1.

## Hadamard fold

Weights stored after a fixed rotation, so they quantize with less error.
`gmlx validate` prints `Hadamard-folded` for such a file.

## Intent and profile

An intent is a family's built-in sampling preset, such as `@coding`. A
profile is a set of settings you write under
[`profiles`](config.md#profiles). Select either with `model@NAME`.

## Keep, pin and idle

A pinned model unloads only by `POST /unload`. A kept model skips the idle
timeout but can still make room in the [budget](#budget). An idle model
unloads after `ttl_s` seconds without a request.

## KL divergence

A measure of how far one model's next-token probabilities have moved from
another model's. Zero means identical predictions, and higher values mean
more drift. `gmlx kld` measures it on a text file. See
[gmlx kld](cli.md#gmlx-kld) and [Reinforcement learning](rl.md).

## KV cache

The model's stored attention state for the context, in memory beside the
weights. It grows with the context. See
[KV cache quantization](kv-quantization.md) to shrink it.

## kvarn

A KV cache quantization scheme that normalizes keys and values before
rounding, keeping output closer to fp16 than uniform affine quantization at
low bit widths. gmlx picks it for recurrent and sliding-window models, and
`--kv-quant-scheme kvarn` names it for any model. See
[KV cache quantization](kv-quantization.md).

## Lookup table

A large per-layer or token-indexed embedding table (such as an engram table
in DeepSeek-V4.1 or Hy4-flash) that can stay in memory or stream from the
GGUF on disk. See [`models.*.tables`](config.md#modelstables).

## Letter readout

How [`/v1/systemone`](decisions.md) answers on models other than
DiffusionGemma: each option gets a letter, and the model's probability for
each letter is the answer. The diagnostics show `"readout": "letters"`.

## MCP

The Model Context Protocol, a standard way for a model to call tools that
other programs provide. The [assistant](assistant.md) supports it.

## MLA

Multi-head latent attention, used by DeepSeek and related families. Its KV
cache is already compressed, so kvarn does not apply. See
[The scheme gmlx picks](kv-quantization.md#the-scheme-gmlx-picks).

## mmproj

A companion GGUF with a vision or audio encoder, which lets its model
accept images or audio. See [Vision and audio](vlm.md#supported-families).

## Native head

A small prediction layer inside a model's own GGUF that drafts tokens for
speculative decoding. The `[load]` line shows `drafter native-head`.

## NAX

Neural Accelerators, the matrix-multiply units in Apple M5 and newer GPUs.
gmlx uses NAX kernels automatically on M5+ chips for quantized weights and
int8 diffusion steps.

## Prefill and decode

The two phases of a reply. Prefill reads the whole prompt at once, and
decode writes the reply one token at a time. gmlx reports both speeds.

## Preflight

The checks before a model loads: architecture, codecs, shards, and whether
the model and its context fit in memory.

## Planar INT8

A gmlx and mlx-kquant GGUF layout storing quantized weights as contiguous
`GGML_TYPE_I8` matrices paired with separate `.qscale` tensors so M5 and later
NAX matrix units read 8-bit tiles zero-copy. See
[Planar INT8 GGUFs](planar-int8.md).

## Prestage

Reading the experts that the router is predicted to select before the
router runs, so the read overlaps with compute. It never changes which
experts run. `--moe-prestage` chooses how it picks the experts. See
[The lossless settings](streaming.md#the-lossless-settings).

## Private home

The home folder that [container mode](launch-container.md) gives a client
in each project, which keeps its settings, logins and history. See
[The private home](container-access.md#the-private-home).

## Project

In container mode, the folder you launch from. Each project gets its own
[private home](#private-home) and session. See
[One session per project](container-sessions.md#one-session-per-project).

## Prompt cache

The server's store of prefilled prompts. A request that starts like an
earlier one skips prefilling the shared part. See
[Prompt cache](prompt-cache.md).

## PTT

Push-to-talk, a listening mode in [`gmlx talk`](talk.md) and the
[menu bar app](menubar.md) where you hold or press a key to speak instead
of using a wake phrase.

## Quant

A compressed version of a model. The GGUF name suffix, such as `Q4_K_M`,
`IQ2_M`, `Q8_0` or `MXFP4`, gives the type. Fewer bits per weight make a
smaller file that loses more quality.

## Re-home

Reloading a temporarily split model whole on one Mac after it sits idle
for [`cluster.rehome_idle_s`](config.md#clusterrehome_idle_s) seconds
and fits in memory again. See [Clusters](cluster.md#when-a-model-splits).

## Resident

Loaded and ready to answer. Several models can be resident within the
[budget](#budget), and `gmlx ps` lists them.

## RLVR

Reinforcement learning with verifiable rewards. The model tries each
prompt several times, a [verifier](#verifier) or multi-turn environment
scores each try, and `gmlx rl` updates a LoRA adapter or control vector
toward higher-scoring replies. See [Reinforcement learning](rl.md).

## RoPE and YaRN

Rotary position embeddings (RoPE) encode token positions in attention.
YaRN is a scaling method that extends a model past its trained context
length. See [Long context](long-context.md).

## Sampler

The rule that takes the [DiT](#dit)'s prediction at one [step](#steps) and
makes the next, less noisy image from it. gmlx has `euler`, the default,
and `uni_pc_bh2`.

## SFT

Supervised fine-tuning, training a model directly on example target
answers with `gmlx train` before optional RL or preference tuning. See
[LoRA adapters](lora.md).

## Shed

To end a request early to free memory. The [governor](#governor) ends the
largest one with the error type `server_overloaded_shed`.

## Speculative decoding and MTP

A [drafter](#drafter) proposes several tokens, and the model checks them in
one pass, with the same output. gmlx's flags and logs call this MTP. See
[Speculative decoding](speculative-decoding.md).

## Steps

The number of times an image or video model runs the [DiT](#dit) to make
one output. Turbo models take 4 to 8 steps and full models take 20 to 40.
Each step takes about the same time, so more steps take longer.

## Stream

How a model larger than memory runs. `stream: experts` reads the routed
experts from disk, and `stream: cpu` runs the whole model on the CPU. See
[Models larger than memory](streaming.md).

## Structured read

How [`/v1/systemone`](decisions.md) answers on DiffusionGemma. The model
predicts every answer position of a template on its [canvas](#canvas) at
once, limited to each question's labels.

## Text encoder

The language model that reads the prompt of an image or video model and
passes what it reads to the [DiT](#dit). Each model needs the encoder it
was trained with, such as Qwen3-4B for Z-Image-Turbo.

## Thinking model

A model that reasons before it answers, between markers such as `<think>`
and `</think>`. The chat client shows the reasoning in a collapsible frame.

## Token

The unit that models read and write, about three quarters of an English
word. Speeds are in tokens per second.

## VAD

Voice activity detection, a listening mode in [`gmlx talk`](talk.md) that
listens continuously and detects when you start and stop speaking without a
wake phrase or key press.

## VAE

The part of an image or video model that turns the [DiT](#dit)'s result, a
small grid of numbers called latents, into pixels or audio. It also turns
an input image or frame into latents for editing.

## Verifier

A checker function (`--reward`) or external worker program (`--reward-cmd`)
that scores replies during `gmlx rl` training. See
[RL reference](rl-reference.md#verifier-protocols).

## Wired memory

Memory that the GPU has pinned, so macOS cannot page it out. Weights and the
[arena](#arena) are wired.

## Working set

The share of RAM that macOS lets the GPU use. When a model and its context
need more than the working set, gmlx refuses to load it with `cannot fit`.
