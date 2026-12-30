<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/asher/gmlx/main/docs/assets/wordmark-dark.svg">
    <img src="https://raw.githubusercontent.com/asher/gmlx/main/docs/assets/wordmark.svg" alt="gmlx" height="56">
  </picture>
</h1>

[![CI build
status](https://github.com/asher/gmlx/actions/workflows/test.yml/badge.svg)](https://github.com/asher/gmlx/actions/workflows/test.yml)
[![License: Apache
2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/asher/gmlx/blob/main/LICENSE)
[![Documentation](https://img.shields.io/badge/docs-asher.github.io%2Fgmlx-blue.svg)](https://asher.github.io/gmlx/)

Run, serve and fine-tune GGUF models natively on Apple Silicon.

gmlx is a local inference platform for macOS. Chat with an open model in
the terminal or your browser, serve it over OpenAI and Anthropic compatible
APIs, launch coding agents against it, talk by voice, generate images and
video, and fine-tune it with LoRA.

It loads community K-quant and IQ-quant GGUF files without conversion,
running them on Metal kernels from
[mlx-kquant](https://github.com/asher/mlx-kquant) for Apple's
[MLX](https://github.com/ml-explore/mlx). Fused attention, prompt caching,
quantized KV caches and speculative decoding keep long contexts responsive.
A mixture-of-experts model bigger than RAM still runs, by streaming its
experts from disk.

![gmlx chat with a 27B model answering through a running server, with live
tokens per
second](https://raw.githubusercontent.com/asher/gmlx/main/docs/assets/demo.gif)

The recording runs at true speed, with a 27B model in a local server.

## Quickstart

gmlx needs an Apple Silicon Mac with macOS 26.2 or newer. Install it with
Homebrew:

```sh
brew install asher/gmlx/gmlx
```

Create a configuration file, pull a model that fits your Mac, and try it
out:

```sh
gmlx init --models-dir ~/models
gmlx pull
gmlx run  qwen3.8-27b --prompt "Explain entropy in one paragraph."
gmlx chat qwen3.8-27b
gmlx serve

curl localhost:8080/v1/chat/completions -H "Content-Type: application/json" -d \
  '{"model": "qwen3.8-27b", "messages": [{"role": "user", "content": "hi"}]}'
gmlx launch pi --model qwen3.8-27b
```

`gmlx init` writes `gmlx.yaml`, and `gmlx pull` with no name opens a picker
of recommended models sized for your Mac's memory. You can also pull by
name, such as `gmlx pull gemma-4-12b` on a 16 GB Mac or
`gmlx pull qwen3.8-27b` on 32 GB and up.
[Choosing a model](https://asher.github.io/gmlx/quickstart.html#choosing-a-model)
lists the first pick at each memory size.

`serve` starts the server in the background on port 8080, and `launch`
configures and starts the pi coding agent against it. Install pi with
`npm install -g @earendil-works/pi-coding-agent`, or pass `--container` to
run it in an Apple container with the tool preinstalled.

Any GGUF file also runs, chats and serves by its path, with no
configuration file:

```sh
gmlx chat Qwen3-4B-Q4_K_M.gguf
```

Without Homebrew, install with [uv](https://docs.astral.sh/uv/)
(`uv tool install "gmlx[all]"`) or into your own Python environment with
`pip install "gmlx[all]"`. The `all` extra installs every optional feature
except OpenCV (`video`), and speech or video generation needs `ffmpeg` on
your PATH.
[Installation](https://asher.github.io/gmlx/installation.html) covers each
install method, upgrading and
[removing gmlx](https://asher.github.io/gmlx/installation.html#removing-gmlx).

## What you get

### Local server and APIs

- One port for OpenAI Chat Completions, OpenAI Responses, Anthropic
  Messages, text completions and tokenization, with tool calls, structured
  output, logprobs, vision and audio. See the
  [HTTP API](https://asher.github.io/gmlx/api.html).
- Multi-model residency within a memory budget, continuous batching,
  admission pacing, RAM and SSD prompt caching, live JSON and Prometheus
  metrics, and a macOS [menu bar app](https://asher.github.io/gmlx/menubar.html)
  that shows loaded models and controls the server.
- [Embeddings, reranking, speech-to-text and text-to-speech](https://asher.github.io/gmlx/services.html)
  on the same server for local [RAG pipelines](https://asher.github.io/gmlx/rag.html)
  and voice apps. EmbeddingGemma 2 embeds text, images, audio and video
  into one vector space, and Nemotron 3.5 Transcribe adds speaker labels
  and word timestamps.
- A [structured decision API](https://asher.github.io/gmlx/decisions.html)
  at `/v1/systemone` that returns calibrated probabilities for yes-or-no,
  choice and score questions over text, images, video and audio.

### Chat, voice and assistant

- A terminal [chat client](https://asher.github.io/gmlx/chat.html) with
  streaming markdown, collapsible thinking frames, saved sessions, shell
  command attachment (`/!`), drag-and-drop images and audio, spoken
  replies (`/speak`) and each family's recommended sampling defaults.
- [Voice chat](https://asher.github.io/gmlx/talk.html) with a wake phrase,
  push-to-talk or voice activity detection, through server speech services
  or a single speech-to-speech model such as
  [LFM3-Omni-2B](https://asher.github.io/gmlx/lfm3.html).
- A built-in [assistant](https://asher.github.io/gmlx/assistant.html) with
  MCP tool servers and persistent long-term memory, shared across terminal
  chat, voice chat and served API models.

### Agents and containers

- One-command setup with [`gmlx launch`](https://asher.github.io/gmlx/launch.html)
  for 12 clients: Claude Code, Codex, OpenCode, pi, oh-my-pi, hermes, Goose,
  aichat, Elia, Open WebUI, DeepSeek Harness and ComfyUI.
- [Apple container mode](https://asher.github.io/gmlx/launch-container.html)
  (`--container`) runs clients or your own
  [custom agents](https://asher.github.io/gmlx/launch-agents.html) inside a
  Linux microVM that sees only the folders you share, with per-project
  private homes and custom Containerfiles.

### Images, video and ComfyUI

- [Image generation and multi-reference editing](https://asher.github.io/gmlx/images.html)
  with Z-Image-Turbo, Qwen-Image 2.1, Krea 2 Turbo, MOSS-Image, FLUX.2
  klein, FLUX.3 klein and MiniMax-H3-Image, on the command line, on the
  OpenAI image routes and in ComfyUI. Needs an M3 chip or newer and 16 GB
  of memory (32 GB for MiniMax-H3-Image).
- [Video clips with sound](https://asher.github.io/gmlx/video.html) using
  MiniMax-H3 and FastH3, including first-frame, last-frame and guide-video
  inputs, on the command line, on the OpenAI video routes and in ComfyUI.
  Needs an M3 chip or newer and 32 GB of memory (M5 or newer for FastH3).
- A built-in [ComfyUI node pack](https://asher.github.io/gmlx/comfyui.html)
  (`gmlx comfyui install`) with 18 example workflows that share loaded
  weights with `gmlx serve`.

### Fine-tuning, distillation and evaluation

- [LoRA training](https://asher.github.io/gmlx/lora.html) directly on
  quantized GGUF weights, writing GGUF adapters that can be served
  alongside the base model and mixed per request.
- [Reinforcement learning and preference optimization](https://asher.github.io/gmlx/rl.html)
  with Dr.GRPO, GRPO, DAPO, DPO, SimPO, and Evolution Strategies (`gmlx rl`)
  over a frozen GGUF base (including `--stream-experts` on over-RAM MoEs),
  supporting single-turn verifiers, multi-turn RLVR environments, offline
  preference pairs, `--init-adapter` SFT continuation, and standalone
  `--eval-only` evaluation and RFT collection.
- Offline [distillation](https://asher.github.io/gmlx/distill.html) from a
  larger teacher GGUF into a small student LoRA.
- [Activation capture and steering](https://asher.github.io/gmlx/capture.html)
  for linear probing, llama.cpp-compatible control vectors, closed-form
  LoRA editing on dense and MoE models, and KL divergence drift checks
  (`gmlx capture`, `gmlx cvec`, `gmlx kld`), plus remote fit and codec
  checks before download (`gmlx validate`). See the
  [CLI reference](https://asher.github.io/gmlx/cli.html).

## Performance

gmlx runs quantized weights directly on Metal kernels tuned for Apple
Silicon, including the neural accelerators on M5 and newer chips (with
optional [planar INT8 GGUFs](https://asher.github.io/gmlx/planar-int8.html)
for faster 8-bit prefill). Speculative decoding (from a model's native MTP
head or a companion drafter), the prompt cache, KV cache quantization and
batched serving are described in
[Performance tuning](https://asher.github.io/gmlx/performance.html), and
per-model throughput measurements across context depths are in
[Benchmarks](https://asher.github.io/gmlx/benchmarks.html).

Measure your own Mac with `gmlx run model.gguf --bench 128,512,2048`. A
[one-minute video](https://github.com/user-attachments/assets/de5dab84-3155-4cee-aa57-7d0b9c726ec5)
shows one server going from a single chat to four concurrent streams and
back.

## Supported architectures

56 GGUF architectures load end-to-end without conversion, including:

- Llama, Mistral, Phi-3, SmolLM3, Seed-OSS, ERNIE-4.5 and gpt-oss
- Qwen 2 through 4, dense, MoE and hybrid attention
- Gemma 1 through 4, DiffusionGemma and EmbeddingGemma
- DeepSeek V3, R1, V4-Flash and V4.1-Flash
- GLM 4 through 5.3, Kimi K2 and K3, and MiniMax M2 and M3
- Hunyuan, Hy3, Hy4, Muse Glimmer and Muse Spark
- Granite, Granite Switch, Nemotron-H, Nemotron 3.5 Transcribe and Falcon-H1
- LFM3, MiniCPM-V, SenseNova Loop, K2 Horizon, Beam-1.0, Flint, Ripple-65B
  and Inkling 2

Each family's output is checked against llama.cpp at 16k context. The
[coverage table](https://asher.github.io/gmlx/arch-coverage.html) lists
every architecture and caveat. All K-quant, IQ-quant and legacy types load,
plus MXFP4, NVFP4 and ternary types. Multimodal models load with their
vision, audio or speech projector.

## Python API

```python
from gmlx import load_model, generate

model, config, tokenizer = load_model("model.gguf")
print(generate(model, tokenizer, "Explain entropy.", max_tokens=128))
```

See the [Python API](https://asher.github.io/gmlx/python.html).

## Documentation

The [documentation site](https://asher.github.io/gmlx/) covers the latest
release, with navigation and search. Good places to start:

- [Installation](https://asher.github.io/gmlx/installation.html): Homebrew, uv and pip, and upgrading.
- [Quickstart](https://asher.github.io/gmlx/quickstart.html): A first model, and choosing one for your Mac.
- [Configuration](https://asher.github.io/gmlx/config.html): Every key of `gmlx.yaml`.
- [Agents and chat apps](https://asher.github.io/gmlx/launch.html): Connecting coding agents and chat apps.
- [Image generation](https://asher.github.io/gmlx/images.html) and [Video generation](https://asher.github.io/gmlx/video.html): Local diffusion models and ComfyUI.
- [HTTP API](https://asher.github.io/gmlx/api.html): The OpenAI and Anthropic endpoints.
- [CLI reference](https://asher.github.io/gmlx/cli.html): Every command and flag.
- [Troubleshooting](https://asher.github.io/gmlx/troubleshooting.html): Common errors and their fixes.
- [All documentation](https://asher.github.io/gmlx/): Every guide and reference page.

## Contributing

Pull requests are welcome. Dev setup and the rules are in the
[contributing guide](https://github.com/asher/gmlx/blob/main/CONTRIBUTING.md),
the test tiers in [Testing](https://asher.github.io/gmlx/internals/testing.html),
and the runtime's design in
[Internals](https://asher.github.io/gmlx/internals/index.html).

## Acknowledgments

gmlx builds on [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp)
for the GGUF format and the K-quant reference implementations,
[MLX and mlx-lm](https://github.com/ml-explore/mlx-lm) for the runtime and
model implementations, and [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) for
the server app, generation step loop and vision towers. gmlx carries
mlx-lm and mlx-vlm in its package, under their licenses. Speech uses
[mlx-whisper](https://pypi.org/project/mlx-whisper/) for speech-to-text and
[mlx-audio](https://pypi.org/project/mlx-audio/) for text-to-speech.

## License

gmlx is released under the [Apache License
2.0](https://github.com/asher/gmlx/blob/main/LICENSE). Downloaded model
weights have their own licenses.

The files listed in
[LICENSE-MIT](https://github.com/asher/gmlx/blob/main/LICENSE-MIT) are MIT
licensed and have an SPDX header saying so. A header that names MIT beside
another license, such as `Apache-2.0 AND MIT`, puts the parts gmlx wrote
under MIT. The ComfyUI node pack in
`gmlx/comfyui_pack` carries its own copy of the Apache License 2.0.
Vendored third-party code is documented in the
[third-party notices](https://github.com/asher/gmlx/blob/main/THIRD_PARTY_NOTICES.md).
