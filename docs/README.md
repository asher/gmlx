# gmlx

Run, serve and fine-tune GGUF models natively on Apple Silicon. gmlx loads
community K-quant and IQ-quant GGUF files without conversion and runs them
on Metal kernels from [mlx-kquant](https://github.com/asher/mlx-kquant) for
Apple's MLX framework. Chat with an open model in the terminal or your
browser, serve it over OpenAI and Anthropic compatible APIs, launch coding
agents against it, talk by voice, generate images and video, and fine-tune
with LoRA.

These pages are the starting points:

- To run your first model, follow [Installation](installation.md) and
  [Quickstart](quickstart.md).
- To serve models to apps and agents, read
  [Configuration](config.md) and [Agents and chat apps](launch.md).
- To generate images or video, read [Image generation](images.md),
  [Video generation](video.md) and [ComfyUI](comfyui.md).
- To run an agent in a container, read [Container mode](launch-container.md)
  and [Custom agents](launch-agents.md).
- To adapt or steer a model, read [LoRA adapters](lora.md),
  [Activation capture and steering](capture.md) and
  [Reinforcement learning](rl.md).
- To look up a flag, a key or an endpoint, use the
  [CLI reference](cli.md), [Configuration](config.md) or the
  [HTTP API](api.md).
- To work on gmlx itself, start with [Internals](internals/README.md).

## Getting started

- [Installation](installation.md): Homebrew, uv and pip, the optional
  features, upgrading and removal.
- [Quickstart](quickstart.md): A first model, the server, a request and a
  connected client.
- [Migrating from other tools](migrating.md): What carries over from
  llama.cpp, Ollama and LM Studio.

## Clients

- [Chat](chat.md): The terminal chat client, its commands, sessions and
  themes.
- [Voice chat](talk.md): Talking to a model with `gmlx talk`.
- [Assistant](assistant.md): Tools and long-term memory for chat, voice and
  served models.
- [Menu bar app](menubar.md): Server status, controls and voice sessions in
  the macOS menu bar.

## Serving

- [Configuration](config.md): `gmlx.yaml`, its models, its profiles and how a
  request gets its settings.
- [Speech, embeddings and rerank](services.md): The services a server can host
  beside chat models.
- [RAG pipelines](rag.md): Retrieval with the embeddings and rerank services.
- [Structured decisions](decisions.md): A probability for each answer to a
  fixed set of questions.

## Images and video

- [Image generation](images.md): Choosing an image model, a first image on
  the command line, the API, and LoRAs.
- [Video generation](video.md): Clips with sound from a prompt, on the
  command line and in ComfyUI.
- [ComfyUI](comfyui.md): The gmlx node pack, which runs the server's image
  and video models in ComfyUI graphs.
- [Image API](image-api.md): The OpenAI image routes, their request fields
  and their errors.
- [Video API](video-api.md): The OpenAI video routes, their jobs, the job
  store and their errors.
- [ComfyUI troubleshooting](comfyui-troubleshooting.md): Node installs,
  version mismatches, step-contract errors and video memory refusals.

## Agents and containers

- [Agents and chat apps](launch.md): Claude Code, other coding agents and Open
  WebUI, set up by `gmlx launch`.
- [Container mode](launch-container.md): A client in an Apple container that
  sees only the folders you share.
- [Container access](container-access.md): Shares, the private home,
  volumes, forwarded ports, pasted files and SSH in a container.
- [Container sessions](container-sessions.md): Second terminals, background
  apps, stopping sessions and logs.
- [Custom container images](container-images.md): Packages, Containerfiles,
  ready-made images and services for container mode.
- [Container recipes](container-recipes.md): pi packages, dsh plugins, tool
  servers, a headless browser, Postgres and web search for Open WebUI.
- [Custom agents](launch-agents.md): A program of your own that `gmlx launch`
  runs in a container against the server.
- [Agent examples](agent-examples.md): A chat page, a notebook server and
  coding agents in the background, ready to copy.
- [Container security](container-security.md): What a client in a container
  can still reach on the Mac and the server, and the limits of a session.
- [Container and agent troubleshooting](container-troubleshooting.md): Apple
  container setup, mounts, ports, image builds and custom agent failures.

## Models

- [Supported architectures](arch-coverage.md): The GGUF architectures gmlx
  loads, with their caveats.
- [Vision and audio](vlm.md): Multimodal models and their `mmproj` files.
- [Models larger than memory](streaming.md): Mixture-of-experts models that
  stream their experts from disk.
- [Clusters](cluster.md): Macs on a Thunderbolt cable that split a model
  too big for one of them (experimental).
- [Tuning and monitoring a cluster](cluster-tuning.md): Planning,
  benchmarking, profiles, pins and stage timings for split models.
- [Long context](long-context.md): Running a model past its trained
  context with rope scaling.
- [LoRA adapters](lora.md): Training an adapter, serving several on one
  base model and mixing them per request.
- [Reinforcement learning](rl.md): Training a LoRA adapter or control
  vector from a checker, interactive environment or streamed MoE model,
  plus standalone evaluation and RFT collection.
- [Preference optimization and SFT continuation](rl-preference.md):
  Training from chosen and rejected reply pairs (DPO and SimPO), and
  continuing from a `gmlx train` adapter with `--init-adapter`.
- [Activation capture and steering](capture.md): Recording internal layer
  activations, building steering vectors (`gmlx cvec`), fitting LoRA edits
  without backpropagation, and checking drift with `gmlx kld`.
- [Granite Switch](granite-switch.md): IBM's chat model with built-in
  safety and decision adapters, and audio through its speech companion.
- [LFM3](lfm3.md): Liquid AI's small models that hear, see and speak, for
  a voice conversation on one model.
- [Nemotron 3.5 Transcribe](nemotron-transcribe.md): NVIDIA's speech model
  for transcripts, translations, speaker labels and word timestamps.
- [Distillation](distill.md): Teaching a small model a document or a larger
  model's behavior.
- [Distillation walkthrough](distill-walkthrough.md): One distillation task
  from prompts to a measured adapter.
- [Distillation troubleshooting](distill-troubleshooting.md): Reading the
  training lines and eval report, and fixing a run that goes wrong.

## Performance

- [Performance tuning](performance.md): What makes a model fast, measuring,
  and choosing a quant.
- [Planar INT8 GGUFs](planar-int8.md): Converting and running planar INT8
  GGUFs for faster 8-bit prefill on M5 and later GPUs.
- [Speculative decoding](speculative-decoding.md): Faster decoding with a
  drafter, with the same output.
- [Prompt cache](prompt-cache.md): Skipping prefill for prompts the server has
  seen.
- [Concurrent requests](concurrency.md): Batching, admission pacing and shared
  prompts.
- [Capacity and metrics](capacity.md): Planning how many requests fit, and the
  server's live metrics.
- [Memory and the KV cache](memory.md): How much memory a model and its
  context take.
- [KV cache quantization](kv-quantization.md): Storing the context in fewer
  bits.
- [Benchmarks](benchmarks.md): Prefill, decode, speculative, image and KV
  cache measurements on Apple Silicon.

## Help

- [Troubleshooting](troubleshooting.md): `gmlx doctor`, common failures, and
  where gmlx keeps its files.
- [Glossary](glossary.md): The terms these pages use.

## Reference

- [CLI reference](cli.md): Every command and flag.
- [Image and video CLI reference](media-cli.md): Every action and flag of
  `gmlx image` and `gmlx video`.
- [Distillation reference](distill-reference.md): The flags of every
  `gmlx distill` action.
- [RL reference](rl-reference.md): Prompt and pair schemas, verifier and
  multi-turn environment protocols, algorithms, adapter types,
  checkpoints, and the Python API for `gmlx rl`.
- [ComfyUI reference](comfyui-reference.md): ComfyUI launch options, how
  the gmlx nodes find the server and what they refuse.
- [Structured decisions reference](decisions-reference.md): Every field of a
  decision request and response.
- [HTTP API](api.md): The endpoints and request features.
- [Environment variables](env-vars.md): Environment variables you can set.
- [Family defaults](family-defaults.md): The sampling defaults and intents of
  each model family.
- [Python API](python.md): Using gmlx from Python.

## Development

- [Internals](internals/README.md): How gmlx works inside.
- [Adding a GGUF architecture](internals/adding-architectures.md): What
  supporting a new model family involves.
- [Upstream defects](upstream-defects.md): Defects of stock dependencies that
  gmlx guards against, each with its repro and its test.
- [Contributing](../CONTRIBUTING.md): Development setup, tests and commit
  style.
- [Changelog](../CHANGELOG.md): What changed in each release.
