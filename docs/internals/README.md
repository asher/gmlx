# Internals

gmlx internals cover the serving path, the caches, speculative batching,
model support and the tooling for tests and upstream upgrades. The user
guides start at the [documentation home](../README.md), and the development
setup is in the [contributing guide](../../CONTRIBUTING.md).

## How it works

- [Serving architecture](serving-architecture.md): The path of a request
  through the server, and the scheduling policy gmlx adds to mlx-vlm.
- [Speculative batching](speculative-batching.md): How speculative decoding
  and continuous batching run together.
- [Prompt cache internals](prompt-cache.md): The cache tier of each
  architecture, the cache layers and the reuse counters.
- [Structured reads](structured-reads.md): How `/v1/systemone` answers
  questions from a denoise read, and its parity with the vLLM example.
- [Letter readout](letter-readout.md): How `/v1/systemone` answers on
  autoregressive models, and its parity with OpenJev's helper.
- [Hadamard-folded GGUFs](hadamard-fold.md): Weights stored under a Hadamard
  rotation, and where gmlx undoes it.
- [Byte-level pre-tokenizers](pre-tokenizers.md): How a GGUF's pre-tokenizer
  name picks the word split and flags that llama.cpp uses.
- [Distillation internals](distill.md): How the teacher pass and the
  training head bound their memory, and the costs of the worked run.
- [Image serving](image-serving.md): How image and video jobs share the GPU
  with chat replies, and how the server plans their memory.
- [Image step routes](image-steps.md): The HTTP step contract that lets an
  external sampler such as ComfyUI run image and video models one step at a
  time.
- [Cluster internals](cluster.md): The link between paired Macs, its
  frames, handshake and deadlines.

## Working on gmlx

- [Adding a GGUF architecture](adding-architectures.md): What supporting a
  model family involves, and its acceptance gate.
- [Testing](testing.md): Test tiers, CI host simulation, GGUF-gated runs,
  image oracle fixtures, ComfyUI suites and end-to-end harnesses.
- [CI and the GPU gate](ci.md): What a pull request needs to merge, the GPU
  gate run on a Mac, and what each CI leg runs.
- [Upstream releases](upstream-upgrades.md): The vendored copies of mlx-vlm
  and mlx-lm, how gmlx takes upstream changes, and upgrading mlx.
- [Upstream defects](../upstream-defects.md): Defects in stock dependencies
  that gmlx guards against, each with its repro and its test.
- [Debug switches](debug-switches.md): Internal environment variables for
  isolating kernel, serving, prompt cache and speculative decoding defects.

## Measurements

- [Streaming measurements](streaming-measurements.md): The data behind the
  lossless and lossy settings of streamed models.
- [Structured read measurements](structured-read-measurements.md): Prefill,
  read, sample, step and thought timings on DiffusionGemma, and the letter
  readout's timings and accuracy on OpenJev.
