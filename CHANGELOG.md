# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project aims to
adhere to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Tokenizer-agnostic logit bias rules (`bias_rules` presets and `text_bias`
  word/phrase maps) with `all`, `thinking`, and `answer` scopes across CLI, profiles, serve, and MTP.
- DRY n-gram repetition penalty (`dry_multiplier`, `dry_base`, `dry_allowed_length`,
  `dry_penalty_last_n`, `dry_sequence_breakers`) across CLI, profiles, serve, and MTP.
- Thinking-loop damping (`thinking_loop_damping`) and soft thinking budget
  (`thinking_soft_budget`) across CLI, profiles, serve, and MTP.
- Text-slot steering for spoken replies (`--speech-out`, `/speak`) and live
  `/bias-rule`, `/dry`, `/thinking-loop-damping`, and `/thinking-soft-budget` chat commands.
- Control-vector `project` and `clamp` modes (`--control-vector-mode`, `/cvec mode`)
  plus one-command `gmlx cvec preset` and `gmlx cvec auto` recipes.
- Offline `gmlx tokenize` CLI subcommand for header-only GGUF tokenization,
  decoding, chat-template inspection, and bias-rule previews.
- Opt-in paged KV cache (`GMLX_KV_PAGED`) for full-attention, window, 8-bit
  uniform, KVarN, MLA latent, indexer, and QSA serve caches (needs `mlx-kquant==0.7.4`).
- `gmlx rl` and `train_rl` accept `--reasoning-effort`
  (`RLConfig.reasoning_effort`) to set reasoning depth via chat templates.
- `gmlx train` adds `--mask-prompt`, `--thinking`, `--reasoning-effort`,
  `--keys`, `--lr-schedule`, `--warmup-steps`, `--min-lr-ratio`, and `--grad-clip`.
- `gmlx rl` adds prompt ordering (`--prompt-order`, `--stratify-key`),
  `--epochs`, `--best-adapter-out`, `--save-adapter-every`, and `--metrics-out`.
- `gmlx rl --eval-only` runs read-only evaluation and rejection fine-tuning
  collection with `--temperature 0`, `--top-p`, `--rollouts-out`, and `--rft-out`.
- `gmlx train` and `gmlx rl` accept `--keys all` to adapt every exportable
  dense linear projection automatically.
- Top-level Python API exports `resolve_model`, `validate`, `kld`,
  `train_lora`, `train_rl`, `RLConfig`, and `eval_rl_model` for running GGUF
  workflows without subprocess wrappers.
- `gmlx validate --json` adds `template_controls` reporting each text model's
  supported thinking modes and reasoning-effort levels.
- `gmlx chat` renders LaTeX math as Unicode, with stacked fractions, sums,
  matrices and aligned equations. Themes gain a `math` slot for its color.

### Fixed

- `gmlx chat` no longer strips the backslashes from `\( \)` and `\[ \]` math,
  which left the raw LaTeX in replies.
- `gmlx train` no longer includes the first padding token after each sequence
  in its cross-entropy loss.
- `POST /v1/systemone` letter and template readouts with `samples > 1` now
  use evenly spaced option rotations at every option count, so `samples <= n`
  never places an option on the same letter twice.
- A reply no longer fails with `partially initialized module ... has no
  attribute 'poll'` while the disk prompt cache writes its first entry.
- Batched Gemma 4 drafting reads each row's own keys when prompts differ in
  length and when a chat joins the batch.
- The Gemma 4 drafter no longer drops the oldest key of a full sliding
  window.
- Exiting with an open batch generator no longer prints an ignored
  exception or hangs.
- Speculative decode prompt checkpoints now key against committed target
  tokens rather than including the final unforwarded bonus token, so
  follow-up turns can reuse them.
- Single-row prompt-cache block harvest now skips latent, indexer, and QSA
  caches instead of treating them as plain full-attention KV caches.

## [0.6.0] - 2026-12-25

### Added

- `gmlx rl` and `gmlx.tune.rl.train_rl` train LoRA adapters on resident GGUFs
  with RLVR (Dr.GRPO, GRPO, DAPO) or preference pairs (DPO, SimPO), supporting
  verifiers, SFT adapter continuation, eval, and resumable checkpoints.
- `gmlx rl --algo es` adds forward-only antithetic Evolution Strategies
  (`--es-sigma`, `--es-pop`, defaulting to TinyLoRA and `--group-size 1`)
  and `--stream-experts` for over-RAM MoE RL post-training over single-turn
  verifiers and multi-turn environments, with resident and streamed
  checkpoint resume compatibility.
- `gmlx rl` supports multi-turn RLVR environments (`--env`, `--env-cmd`,
  `--max-turns`, `--max-obs-tokens`, `--max-episode-tokens`) with append-only
  observation formatting, masked environment tokens, and multi-turn greedy eval.
- `gmlx rl` supports 3D MoE `ffn_down_exps` LoRA (`--expert-lora`), stacked
  frozen SFT continuation (`--stack-init-adapter`, `--export-delta-only`), and
  VeRA and TinyLoRA (`--adapter-type vera` and `tinylora`), exporting standard
  GGUF LoRA files.
- Control-vector steering (`gmlx cvec make` and `inspect`, `--control-vector`,
  and `control_vectors:` in `gmlx.yaml`) across `run`, `chat` (`/cvec`),
  `serve`, `kld`, `capture` and `validate`, plus `gmlx rl --adapter-type cvec`
  (with `--cvec-layers`) to train llama.cpp-compatible control vectors with
  RLVR, DPO, or SimPO.
- `gmlx cvec make --method pca` extracts control vectors from line-for-line
  paired prompt rows (`gmlx capture --rows`), and `gmlx cvec merge` combines
  control-vector GGUFs linearly with per-input weights.
- Experimental cluster mode: split a GGUF across Thunderbolt-paired Macs
  with `gmlx cluster` and `gmlx serve` (single-Mac loopback tested only).
- Experimental cluster vision: keeps vision for Qwen3-VL, Qwen3-Omni,
  Kimi K2.5, MiniMax M3, Pixtral and Llava on the coordinating Mac.
- Experimental cluster placement: either Mac can coordinate any allowed
  layer range, and `cluster.ctx` is a target when weights fit.
- Experimental cluster re-home: reloads a temporarily split model whole
  after `cluster.rehome_idle_s` (300 s) idle once it fits again.
- Experimental cluster option `cluster.coordinate: never` keeps a Mac from
  splitting its own models, while it still holds layers for the other Macs.
- Experimental cluster pairing: lets the menu bar app request Local Network
  permission (macOS asks once more for microphone and notifications).
- Tree-DFlash2 best-first candidate tree verification speeds up NemoChonk
  DFlash 2 drafting on supporting GPUs, including wide residual readout taps
  for Flash-422B drafters.
- Opt-in rolling suffix context copy reuses repeated runs from both the prompt
  and generated output on MTP and Tree-DFlash2 decoding.
- `/v1/chat/completions` and `/v1/completions` now support non-streaming
  multi-sample rollouts (`n > 1`) with per-choice seeding and prefix-cache
  staging, `return_sampled_logprobs` for exact active-sampler logprobs, and
  `return_token_ids` on `/v1/completions`.
- `POST /v1/adapters/reload` reloads changed LoRA adapters and control vectors
  in place on a resident model without reloading base weights.
- `server.reserve_gb` lets `gmlx serve` hold back an optional amount of RAM
  in GB outside the GPU limit (off by default, replacing the fixed 10% RAM
  reserve).
- `/v1/metrics` now reports `server.memory` (ceiling, machine VM counters,
  per-owner memory inventory, table cache bytes, active MLX limits, peak
  measurement stats, reclaim counters, paused request stats, and peer reclaim
  stats) and kernel floor action metrics under `server.governor`.

### Changed

- Require `mlx-kquant==0.7.2` and `mlx==0.33.0`.
- Memory handling now acts on measured room under the macOS GPU limit instead
  of refusing or stopping prompts on estimates: short memory reclaims cheap
  caches first, shrinks chunks, drops non-pinned tables and idle peer segments
  before local prompt caches, pauses newest replayable requests with SSE
  keepalives, and fails a request only when it runs alone at the smallest
  chunk.
- Removed the 5% raised-limit GPU margin and the fixed 10% RAM reserve
  (replaced by optional `server.reserve_gb`), and changed `run`, `chat`,
  `image`, `video` and `rl` preflights to refuse only on known weights over
  the GPU limit while warning on estimates.
- Served chat requests return the first token faster by caching chat template
  parsing for thinking controls, emitting token one at the end of prefill, and
  deferring prompt cache clears until the next GPU submit when headroom allows.
- Qwen4-35B-A3B, Gemma 4, and Qwen3 decode run fewer GPU kernels per token via
  fused half-weight MoE routers, half-query QSA dense attention, Gemma 4 fused
  expert GLU and sliding-window QK-norm/RoPE with in-place rotating KV appends,
  and Qwen3 residual norm handoff.
- Mistral NemoChonk runs prefill and decode faster with chunked GDP attention,
  fused ReLU2 epilogues, pre-attention shortcut routing overlap, quantized `q4`
  MTP draft heads, and hybrid MXFP4 plus planar INT8 GGUF support.
- Qwen4-35B-A3B speculative decoding runs faster by default.
- Speculative decoding avoids DFlash 2 Metal shader recompiles on shorter tail
  blocks and removes per-step host syncs in the Gemma 4 assistant drafter.
- Qwen4 fused decode stays active through 32 rows when configured with a wider
  `GMLX_DECODE_BATCH`.
- GPU `min_p`-only sampling uses a fused Metal Gumbel sampler.
- Add `qwen4-35b-a3b` (paired with `unsloth`'s Q8_0 DFlash 2 drafter) to the `gmlx pull` catalog, replacing `qwen3.6-35b-a3b` and `ornith-1.5-35b-a3b`.
- Experimental cluster mode coordinates remote memory reclaim across paired
  Macs without breaking mixed-version skew links.
- NemoChonk streaming MoE disables fused segmented and mix gathers when expert
  stacks stream from CPU, and switches to segmented MoE matmul from 80 pairs.

### Removed

- Removed 14 retired memory tuning environment variables (`GMLX_PREFLIGHT_MEM`,
  `GMLX_TOOL_PREFLIGHT`, `GMLX_GOV_MARGIN`, `GMLX_GOV_RESERVE_GB`,
  `GMLX_ADMIT_RESERVE_GB`, `GMLX_GOV_THROTTLE_CACHE_GB`, `GMLX_GOV_KY`,
  `GMLX_GOV_DY`, `GMLX_GOV_KO`, `GMLX_GOV_RUNG_TICKS`,
  `GMLX_GOV_SHEDS_PER_MIN`, `GMLX_GOV_REFUSAL_BACKOFF_S`,
  `GMLX_GOV_MIN_DWELL_S`, `GMLX_DECODE_PRESSURE`) and 10 retired governor
  counters from `/v1/metrics`.

### Fixed

- `gmlx train` and `gmlx distill eval` run every layer of a Falcon-H1 model,
  where they ran its first layer alone and trained or scored the wrong output.
- DeepSeek-V4, V4.1 and GLM-5 Next requests batched with ones of other
  lengths match their output alone, also after the longest finishes.
- Batched Inkling-2 decode at batch size 1 now matches single-stream decode on
  M5 GPUs.
- Batched Qwen3.5 prefill with per-request adapters or control vectors applies
  each row's strengths instead of failing or mixing rows.
- Fixed loading and expert streaming on 4-D padded `hy_v4_flash` GGUFs.
- Two overlapping generations no longer drop the GPU wired limit to zero while
  the second generation is still running.
- Speculative decoding with an MTP drafter no longer holds several times its
  512 MB cache limit.
- An image job on a server short of memory no longer leaves MLX's buffer cache
  stuck at the image job's 2 GiB limit after it finishes.
- A GGUF header whose counts or lengths run past the end of its file is refused
  at once, where a scan walked it and held memory in step with the file's size.
- A GGUF header that claims more than 8 dimensions for a tensor is refused at
  once, where the scan could run for hours.
- Background `gmlx serve` now starts on python.org Python on macOS.
- `gmlx capture` now records activations cleanly on Muse Glimmer, NemoChonk,
  Hy4, Hy4-flash and DeepSeek-V4.1.
- Stopping `gmlx serve` while a video job runs no longer marks the job as
  failed. After a restart it reads `server_restarted`.
- On macOS, menu bar and service prompts always name gmlx, never Python.
  Re-run `gmlx service install` to update existing services.
- `gmlx serve` leaves SIGTERM ignored when the program that started it had
  ignored it.

## [0.5.14] - 2026-12-20

### Added

- Meta Muse Glimmer 1.5 (`muse-glimmer` with `muse-glimmer-1.5` projector)
  text, NVFP4, image, video, and DFlash 2 speculative decoding support.
- Mistral NemoChonk (`nemochonk`, NemoChonk-Nano-95B-A7B-Preview) text GGUFs
  run, with image input through their `--mmproj` and speculative decoding from
  the file's MTP head or a companion `mtp-*.gguf` sidecar.
- DeepSeek-V4.1 DSpark speculative decoding for single, batched (up to 3
  requests) and VLM text-only turns.
- Opt-in typical speculative acceptance (`--typical-accept`, off by default)
  for faster sampled speculative decoding.
- Opt-in 8-bit DeepSeek-V4.1 indexer key pool storage via
  `GMLX_DS41_INDEXER_KV_Q8=1`.

### Changed

- Muse Glimmer decode, long-context verify, and batched DFlash 2 speculative
  decoding (up to 4 concurrent requests by default, 8 via width cap) run faster
  with fused kernels and whole-layer bound Metal replay (up to 16 concurrent
  plain decode streams).
- DeepSeek-V4.1 prefill, single-stream decode, batched decode (up to 8
  requests) and DSpark speculation run faster across prompt lengths.
- Sampled speculative decoding adapts draft sharpness to target sampling
  temperature across all drafter families and runs faster on wide vocabularies
  in `gmlx serve`, `gmlx chat`, and `gmlx run`.
- Llama 3 class models (head dim 128, grouped-query attention) decode faster
  at long context, alone or in a batch.
- The `gmlx pull` catalog entry for DeepSeek-V4.1-Flash now tracks the 1214
  checkpoint with its vision projector and DSpark drafter.
- A prompt that prefills while another model decodes takes less memory when
  free memory is short, and that decode runs slower then.
- gmlx requires mlx 0.32.5 and mlx-kquant 0.6.2.

### Fixed

- Unsloth Muse Glimmer GGUFs padded to 4 GGML dimensions (such as
  `Muse-Glimmer-1.5-30B-Q8_0.gguf`) now load without shape errors.
- DeepSeek-V4.1 decode no longer slows down at longer context depths.
- DeepSeek-V4.1 answers prompts that run 3 to 128 tokens past a multiple
  of the prefill step (2048 by default), where the request failed.
- Deep concurrent speculative batches on DeepSeek-V4.1 no longer over-estimate
  KV memory and serialize joining requests.
- Auto buffer-cache sizing now excludes disk-offloaded lookup tables such as
  DeepSeek-V4.1 engram tables from resident weight bytes.
- `--stream-cpu` no longer stops with a kernel error after 384 to 32768
  tokens on models such as gpt-oss, Llama 3 70B, Gemma 4 and Qwen3.5 122B.
- Bound Metal sessions reopen cleanly when a thread switches its default GPU
  stream.
- Speculative rollbacks past a full sliding window no longer fail when a round
  rolls back twice on the same verify block.
- Two models served at once keep their own command buffer caps, and one
  model decodes faster while the other prefills.
- A plain request served after a speculative one no longer decodes on the
  speculative rounds' command buffer caps.
- Models served beside a `stream: experts` model or a MiniMax-H3 video job keep
  their work on the GPU, where steps ran slower or failed with a kernel error.
- `gmlx serve` loads a model it streams, from config, after another or to fit
  memory, on the coarse command buffer caps `gmlx run` loads on.
- Gemma 4 and Gemma 3n prompts are priced at the memory their cache holds. Long
  prompts on Gemma 4 12B, 26B and 31B are no longer refused on a Mac with room.
- The boot capacity table and the fit check of `gmlx run` and `chat` no longer
  overstate the context Gemma 2, Gemma 3 and Hy4-flash GGUFs fit in memory.
- A chat model preload that waits on memory at startup is retried for up to
  ten minutes, where it gave up and loaded on the first request.
- `gmlx chat` and `gmlx run` accept `--draft-gguf` alongside `--mmproj` from
  config on MTP bases instead of rejecting the combination.
- `gmlx run` and `gmlx chat` now honor `--prefill-step-size` (up to the
  speculative prefill cap) instead of dropping the flag.
- `gmlx pull` preserves quant subfolders when registering `mmproj`,
  `draft_gguf` and catalog aliases for multi-folder repositories.
- Companion drafter autodetection skips unrelated drafters in the same folder
  and leaves the model plain instead of failing to load.
- Gemma 2 models batch concurrent requests of different lengths, where the
  batch failed or decoded wrong text, and a load no longer warns against it.
- Gemma 2 models run with `--kv-bits` on the affine scheme, where the first
  step on the quantized cache failed with a type error.
- Gemma 2 models with `--kv-quant-scheme kvarn` keep their KV in fp16 and
  the load says why, where the first step failed.
- Qwen3-VL image requests that arrive together, reuse a cached prefix or span
  prefill chunks read their own image features, where some read another image's.
- Falcon-H1, DeepSeek-V4.1 and Hy4 with its vision model take a request that
  arrives while another decodes, where every request in flight failed.
- Falcon-H1 models answer right when prompts of different lengths prefill
  together under a raised decode batch, where output varied.
- Serve keeps the last layer of Falcon-H1 fp16 under `--kv-bits`, as `gmlx run`
  and the fit check do, so served text can change.
- MiniMax-M3 keeps its sparse attention on a request that joins others in
  decode, where the joined requests ran dense attention and wrote other text.
- MiniMax-M3 serves with `--kv-bits`, where every request failed; its sparse
  attention layers stay fp16.
- MiniMax-M3, M3.1-Flash, Hy4 and Qwen3.8-Flash-Next GGUFs serve with
  `--kv-quant-scheme kvarn`, where every request failed.
- Qwen3.8-Flash-Next with the prompt cache on serves short prompts that arrive
  together with a reply cap of 16 tokens or less, where every request failed.
- GLM-5.2 under `GMLX_DSV32_SPARSE=1` serves the text `gmlx run` writes, where
  the served text differed.
- Mamba-2 layers with a state size off a multiple of 32 decode right on the
  GPU, where the decode step dropped part of the state.
- Gated delta and RWKV-7 layers with a head dim off a multiple of 32 decode
  and verify right on the GPU, where the step kernels dropped part of a head.
- Vision towers with attention heads of 72 or 80, as in SigLIP and Qwen2.5-VL,
  run the same attention kernel whatever ran first in the process.
- Qwen4 Exp models keep their GPU kernels after the model first runs on the
  CPU in the same process, where they fell back to slower paths.
- Qwen4 Exp models run on the CPU after a `stream: cpu` model loads beside
  them in `gmlx serve`, where they failed with a kernel error.
- Under `GMLX_ACTIVATION_DTYPE=float32` kvarn keeps the KV unquantized and auto
  picks affine at the widths affine has, where a request failed at 256 tokens.
- A `stream: experts` model with BF16 or F16 experts runs as a vision model or
  with an expert LoRA adapter, where it failed with a GatherMM float32 error.
- A `stream: experts` model whose MoE layers keep some expert tensors at BF16
  or F16 beside quantized ones runs, where it failed with the same error.
- `gmlx capture` of a `stream: experts` vision model or expert LoRA with BF16
  or F16 experts runs, where it failed with the same error.
- `gmlx capture` of expert sites on a `stream: experts` model reads only the
  routed BF16 or F16 experts on the CPU, where it read whole stacks on the GPU.
- `gmlx capture --adapter PATH:0` of a `stream: experts` model records each
  expert site once, where it stopped with an exceeded chunk error.
- AIFF and raw AAC audio decode.
- Inline M4A audio whose index follows the audio decodes, where chat ran the
  model on no audio and embeddings refused it as too short to embed.
- Audio whose first track is of a codec ffmpeg lacks decodes from the next
  track that plays, where the request failed.
- Audio in which no track decodes gives the first failing track's ffmpeg
  error, where it gave a later track's or none.
- Non-streamed chat requests with audio of an unknown format get a 400 that
  names the formats the server reads, where they got a 500.
- Non-streamed chat requests with audio that holds no samples get a 400, where
  the model ran on an empty clip.
- A GGUF whose header holds a value of the wrong type no longer hides every
  model a `discover` folder holds; the scan skips that file and names it.
- `gmlx serve`, `run`, `chat` and `validate` count the memory of a drafter the
  load finds on its own, as DeepSeek-V4's in `MTP/`, where they left it out.
- `gmlx run`, `chat` and `serve` load DeepSeek-V4 with no companion drafter
  without speculative decoding. Run and chat exited, and serve loaded it twice.
- `--speculative` or `--native-mtp` on DeepSeek-V4 with no companion drafter
  refuses at once, where it first read the whole file or built the whole VLM.
- `gmlx serve` and `sync-models --add-companions` give a model the drafter
  `gmlx run` finds outside the scanned folder, where serve ran the model plain.
- Hy4 with the DFly2 drafter found beside it keeps its experts in memory when
  the pair fits, as with a named drafter, where serve streamed them.
- A `discover` folder set to `speculative: true` serves DeepSeek-V4 with no
  drafter plain, where its load refused it.
- `gmlx validate` and a `discover` scan take a `qwen4exp-mtp` drafter GGUF as
  a drafter, where they called its arch unsupported.
- A Hugging Face cache model in a repo subfolder loads and sync-models keeps
  it, and its drafter outlives a prune, where both failed or were dropped.
- A Hugging Face cache config names a drafter cached only at another commit
  by an `hf:` ref pinned to that commit, where it held the snapshot path.

## [0.5.13] - 2026-12-12

### Added

- `gmlx launch codex` connects OpenAI's Codex CLI to the server's
  `/v1/responses` endpoint, on the Mac or in a container.
- Custom agents under `launch.agents` now accept `runtime: node` (Node.js 26
  with npm and pnpm), installing `package.json` dependencies onto the agent's
  volume without modifying the Mac project folder.
- `gmlx launch` accepts `--cpus`, `--memory`, `--env` and `--forward` for
  one-off container overrides, and `launch.container.clients.<client>`
  accepts `version` (with `sha256` for verified release binaries) to pin a
  different client version in the shipped image.
- `gmlx launch --update` updates all already-installed shipped container
  images (or a single named client or agent) in one builder session without
  starting a server or client, and interactive launches now ask `[Y/n]`
  before rebuilding when a gmlx upgrade moves an existing local image.
- `scripts/check_container_pins.py` checks pinned base image digests, tools
  and client versions in the shipped `Containerfile` against upstream
  releases.
- `gmlx capture --sites` records input and output pairs of named linear and
  routed-expert `down_proj` modules (selected by GGUF tensor suffix and
  optional `--layers` range), including streamed MoE models under
  `--stream-experts` and `--stream-cpu`, written row by row into a
  memory-mapped safetensors file for weight editing, low-rank fitting and
  probe training, with `--f32` for float32 storage.
- `gmlx kld --text` can be repeated to score several texts in one model load.
- Zero-copy planar INT8 GGUF loading (`GGML_TYPE_I8` + `.qscale`), including
  fused MoE decode and prefill, `attn_qkv_gate` views, MTP/DFlash 2 heads, and
  a user guide in `docs/planar-int8.md`.
- `scripts/check_static.py` runs the CI static suite locally (ruff, vendor
  checks, docs, test timing, coverage, and pyright, with optional `--docs`
  and `--tests` modes), and `scripts/gate.py run` runs the static checks
  before the GPU gate.
- Hy4-flash drafts with its DFly2 drafter, from `--draft-gguf` or the
  model's folder, which decodes code output about a third faster.
- A model's `tables` key picks where its lookup tables live: `memory` holds
  them when the model fits, `disk` reads them from the GGUF.

### Changed

- Updated the shipped container image pins and split non-Node clients onto
  `debian:trixie-slim` while Node.js clients use `node:26-trixie-slim`,
  bumping `pip` 26.3.1, `uv` 0.13.14, `opencode-ai` 1.19.6, `claude-code`
  2.1.341, `pi` 1.9.1, `omp` 19.5.0, `goose` 1.63.0, `dsh` 0.2.2-rc.5,
  `open-webui` 0.14.0, CPU `torch` 2.15.0, OpenCode's Homebrew tap
  (`anomalyco/tap/opencode`) and the tested ComfyUI release (`0.48.2`).
- `gmlx launch opencode`, `gmlx launch pi` and `gmlx launch omp` now pass
  vision modality for VLMs, `opencode` and `omp` pass each model's context
  window and output limit, `omp` passes API keys through `GMLX_API_KEY`, and
  every client that needs a default model falls back to the server's sole
  chat model when no default is marked.
- Deep-context concurrent serving admits and retires requests faster by avoiding
  redundant full-prompt re-tokenization, prefix scans, and suppressed retirement
  cache copies.
- Qwen4-35B-A3B speculative verify and wide MoE prefill run faster on Apple
  Silicon with planar INT8 NAX verify kernels, tiled hyper-connection folds up
  to 32 rows, and fused `moe_pack_tiles` routing across planar INT8 and K-quant
  expert stores.
- DFlash 2 causal sliding-window drafters attend in place through
  `kq.sdpa_fa_verify` without ring copies or float32 fallback masks, batch
  greedy selector walks across rows, and keep bound GDN decode chains active
  when speculative batches park to plain decode.
- Qwen4 and Qwen3.8-Flash-Next hold their per-layer embedding tables in memory
  whenever they fit inside `budget_gb` (without requiring the file to be warm
  in the OS page cache first), decoding 2 to 6% faster until room is needed.
- Served decode with presence or frequency penalties stays asynchronous on the
  GPU without host synchronization stalls, and streaming plain-text SSE replies
  use an async bridge queue with lightweight JSON framing.
- Concurrent cold prompt bursts on Qwen4-35B-A3B and other models prefill
  together through left-padded batched QSA caches and admit into partial free
  decode slots without waiting for a full prefill batch width to open.
- Qwen4-35B-A3B prefills faster and in bounded score memory on Apple Silicon
  across short and long prompts, with `logits_to_keep`, NAX hyper-connection
  epilogues, block-mask-skipping sparse QSA attention, causal indexer prefix
  slicing, GDN Stage-3 fused output gating, and fused planar INT8 segmented
  and shared-expert GLU projections.
- Qwen4-35B-A3B decodes faster at single-stream (about 10% faster on an M5
  Ultra) and concurrent batches up to 16 rows across plain, native MTP and
  DFlash 2 modes, with pooled `ArraysCache` slots, GQA-shared dense attention,
  bound decode chains at wide batches (`B >= 12`), and fused half-float
  hyper-connection combines. On M5 GPUs, a near-tied token can differ from
  earlier releases.
- MoE models with K-quant routed experts and bfloat16 or float16 shared
  experts (such as Qwen4-35B-A3B UD-Q8_K_XL) fold their shared experts into
  the fused MoE gathers and avoid per-batch weight rereads in verify
  projections.
- Qwen4 with a DFlash 2 drafter decodes about 25 to 30% faster with one
  request.
- Qwen4 speculates for up to 8 requests at once with its MTP head, which
  decodes code up to 35% faster, and for up to 4 with a DFlash 2 drafter.
  A batch size where speculation cannot win decodes without it.
- With `context_copy: true`, a model with a DFlash 2 drafter no longer
  decodes 15 to 30% slower on text it does not copy, and Qwen4 decodes 20 to
  40% faster on text that repeats the prompt, such as code it edits.
- Qwen3.5, Qwen3.6 and other hybrid models reuse an identical prompt of 32
  tokens or more from the prompt cache, where a prompt under 1024 tokens
  prefilled again.
- Qwen3.5 and Qwen3.6 reuse the conversation on the next turn of a chat
  without tools under 2048 tokens, where they prefilled the whole chat again.
- A chat that comes back after several others still hits the prompt cache:
  it keeps 16 whole-prompt copies (8 with `disk.path`), where it kept 4.
- DeepSeek-V4, DeepSeek-V4.1 and GLM-5.3-Flash prompts already in the disk
  prompt cache (`APC_DISK_PATH`) miss once after the upgrade.
- Hy4-flash decodes concurrent requests in one batch, including requests with
  images, where two concurrent requests both failed.
- Hy4-flash prefills long prompts 20 to 38% faster and decodes faster: it
  holds its engram table in memory until another model or cache needs room,
  and runs decode query and key projections in one dispatch.
- Hy4-flash decodes faster with its DFly2 drafter (about 7% from overlapping
  verify builds and 1 to 4% after cut rounds) and Hy4 3 to 4% faster.
- Long prompts prefill faster with speculative decoding on a DFlash, DFly2
  or gemma-4 assistant drafter, and on MoE models with q4_k or q6_k experts
  (Hy4-flash by about 3.5%, gemma-4-26B-A4B UD-Q4_K_XL by about 1%).
- Flint decodes a batched request or a prompt cache hit about 1% faster: its
  sliding-window layers no longer move row positions on the GPU.
- Requires mlx-kquant 0.5.22.

### Fixed

- Unloading a model with streamed experts no longer leaves its decode arena
  pinned by a finishing read-pool thread.
- Raising a server generator's prefill width after an earlier clamp to 1 no
  longer keeps cold-burst admission clamped.
- `gmlx capture` now resolves deferred Qwen4 hyper-connection combines so
  block means and rows include the FFN output.
- `gmlx kld --reference` no longer refuses two GGUFs with the same vocabulary
  when they name different padding tokens.
- DFlash 2 drafters now accept tokens under `float16` (`dtype: auto` on M1
  and M2) instead of producing NaN drafts or failing the counted-draft guard.
- Qwen4 models with BF16 PLE weights stay in `float16` through prefill on M1
  and M2 (`GMLX_Q4_PLE_F16_CAST=0` restores the float32 promotion).
- A seeded request that speculates beside other requests now samples by its
  seed, as it does alone.
- A seeded request with speculative decoding repeats its reply when run again
  from the same prompt cache state.
- `speculative_width_cap` no longer lets Qwen3.8-Flash-Next's MTP head
  speculate for more than one request at a time.
- `serve` logged Hy4-flash's engram table as offloaded to disk when it held
  the table in memory; the log now says the table is held.
- Hy4-flash and GLM-5.3-Flash replies on long prompts after a prompt cache hit
  now match the same request without the cache.
- Hy4-flash reuses its prompt cache on a repeated prompt or a later chat turn
  served alone; it prefilled the whole prompt again.
- A prompt cache hit whose caches cannot join a batch is counted
  (`hits_dropped` in `/v1/cache/stats`) and logged, not dropped silently.
- DeepSeek-V4.1 replies decoded beside another request now match the same
  request alone.
- DeepSeek-V4 requests decoded beside another request now pick the experts
  they pick alone.
- Qwen2-MoE, Qwen3-Next, Qwen3.5, Qwen3.6 MoE and Qwen3.8-Flash-Next rows
  in a decode batch of 2 to 64 now pick the experts they pick alone.
- Qwen3.8-Flash-Next prefill forwards of 17 to 64 tokens now route their
  experts at float32, as decode does.
- Nemotron-H, K2 Horizon, Flint and Beam requests decoded beside another
  request now route their experts as they do alone.
- K2 Horizon and Flint models that pick more than 16 experts a token no
  longer fail at the first decoded token.
- A Flint request on a cached prefix, or left alone in a batch, decodes past
  1024 tokens of context as it does in-process.
- Ripple and DeepSeek-V4 requests served that way now decode their
  sliding-window layers as they do in-process.
- A gemma-4 request left decoding alone when the requests beside it finish
  now decodes its global layers on the mlx-kquant kernels, not stock SDPA.
- GLM-5.3-Flash replies past its indexer width decoded beside another request
  now match the same request alone, with no dense attention warning.
- DeepSeek-V3.2 and GLM-DSA with `GMLX_DSV32_SPARSE=1` no longer fail when a
  second request joins the decode.
- Hy4 no longer fails when a second request decodes beside one past 2048
  tokens.
- Hy4, MiniMax-M3 and `qwen4exp` no longer fail when requests that arrive
  together are served with `GMLX_DECODE_BATCH` above 8.
- Hy4, Hy4-flash, MiniMax-M3 and Granite Switch prompts are now saved to the
  disk prompt cache (`APC_DISK_PATH`), where every save failed with a warning.
- Hy4 and Hy4-flash files whose FFN runs in float32 under 16-bit streams no
  longer give garbled output.
- A server no longer crashes (SIGSEGV) after a clean shutdown, which Hy4-flash
  with its DFly2 drafter did on about one stop in three.
- `gmlx serve stop` no longer drops the prompt cache blocks queued for disk,
  unless an open request holds the server past the stop's 15 s.
- A server no longer hangs on a model that reads its lookup table from the
  GGUF after a reload, or beside another such model.

## [0.5.12] - 2026-12-06

### Changed

- Qwen4 decodes about three times as fast from files whose dense projections
  are BF16 or F16, such as UD-Q8_K_XL, and up to twice as fast with eight
  requests. With several requests, near-tied tokens can flip.
- Qwen4 prefills faster: about 45% on short prompts and 20% at 9,000 tokens
  and past. A prompt that crosses 2,048 tokens can change near-tied tokens.
- Qwen4 with its MTP head decodes about 10% faster with one request.
- Qwen4 from an all-BF16 file decodes many times faster: its expert layers
  and vocabulary head ran far slower than the rest of the model. Near-tied
  tokens can change on these files.
- Requires mlx-kquant 0.5.19.

## [0.5.11] - 2026-12-04

### Added

- Qwen4 can speculate with its MTP head on several requests at once when
  `GMLX_MTP_WIDTH_CAP` is above 1. The default stays at one request.

### Changed

- New prompts on Qwen4 and Qwen3.8-Flash-Next no longer prefill slower until
  the model file is in the page cache: its table is read in when memory is free.
- Qwen4 and Qwen3.8-Flash-Next decode faster on quantized files, and on every
  file past 2,048 tokens, most with several requests. Near-tied tokens can flip.

### Fixed

- Qwen4 served with its mmproj no longer fails a text reply after a prompt
  cache hit with `[broadcast_shapes] Shapes (3,1,10) and (3,1,0)`.
- With the prompt cache off, Qwen4 and Qwen3.8-Flash-Next prefilled a new
  prompt about 3 times slower until the model file was in the page cache.
- `gmlx serve` took seconds longer to load a model with a large vocabulary
  (about 6 s of 11 on Qwen4), on a second read of the file's header.

## [0.5.10] - 2026-12-03

### Added

- Qwen4 GGUFs run, MoE and dense, with speculative decoding on the MTP head
  in the model file and `reasoning_effort` at any level the chat template
  takes (`xhigh`, `high`, `low` or `off` in Qwen's own).

### Fixed

- Inkling 2 tokenizes as llama.cpp does, which now skips the merges for a
  word that is a whole vocab entry.
- `/thinking on` in `gmlx chat` turns reasoning back on for Inkling 2 after
  `--thinking off` or `/thinking off`.

## [0.5.9] - 2026-12-01

### Added

- SenseNova-Loop-9B GGUFs run, with image input through its mmproj,
  speculative decoding on its built-in MTP head, and LoRA adapters from
  `gmlx train` or llama.cpp.
- Hy4 drafts with Tencent's DFly2 drafter, from `--draft-gguf` or the
  model's folder, when the drafter fits beside the experts in memory.

### Changed

- gmlx is now licensed under the Apache License 2.0 instead of the Business
  Source License 1.1.
- Qwen3.8-Flash-Next verify steps take less GPU time.
- Qwen3.8-Flash-Next drafts faster with its DFlash 2 drafter, which attends
  over its key ring in place instead of copying the rows it reads.
- Qwen3.8-Flash-Next cuts fewer DFlash 2 draft rows before the verify
  (`GMLX_DFLASH_ROW_FLOOR` default 0.3, was 0.5), which decodes faster.
- Qwen3.8-Flash-Next decodes faster with its DFlash 2 or MTP drafter: a verify
  goes to the GPU as it is built. `GMLX_SPEC_VERIFY_BOUND=0` turns it off.
- Hy4 verifies a speculative block of 2 to 7 tokens about 0.9 ms faster, and
  batched decode of 2 to 8 streams takes the same faster indexer path.
- `gmlx pull inkling-2-mini` downloads the DFlash 2 drafter in place of the
  DSpark one, and serve pairs DFlash 2 when both are on disk: replies come faster.
- Requires mlx-kquant 0.5.17.

### Fixed

- Qwen3.5, Qwen3.6 and Qwen3.8-Flash-Next GGUFs from newer llama.cpp
  converters, which merge `attn_qkv_gate` and `ssm_beta_alpha`, now load and
  take LoRA adapters, including ones on the merged tensors.
- Hy4 prompts whose length is not a multiple of 64 no longer hold several GB
  of indexer scores on their last prefill chunk.
- Hy4 prefills prompts past about 20k tokens in 4096-token chunks, where it
  halved them to 2048.
- `gmlx serve` keeps Hy4's experts in memory at the default context on a
  256 GB Mac, where its KV room counted 12 GB of prefill scores Hy4 never holds.
- A chat request with `enable_thinking: false`, as a field or in
  `chat_template_kwargs`, turns thinking off on Hy4 and Kimi, where it still
  reasoned.
- Unloading a Qwen3.8-Flash-Next or Inkling-2-Mini model frees its recorded
  layer graphs, which kept the model's weights in memory.
- The Inkling 2 Mini DFlash 2 drafter GGUF now loads and drafts.

## [0.5.8] - 2026-11-25

### Added

- Hy4 GGUFs run, including the STQ1_0 build, and take image input through
  the Hy4 VL mmproj.
- Qwen3.8-Flash-Next speculates with Inco AI's DFlash 2 drafter, and
  `gmlx pull qwen3.8-flash-next` takes its Q6_K file beside the model.
- `gmlx pull inkling-2-mini --quant fastest` pulls bartowski's Q4_0 file,
  which decodes faster than the balanced tier.

### Changed

- Qwen3.8-Flash-Next prefills and decodes faster.
- Inkling-2-Mini decodes faster with its DSpark drafter.
- An idle server keeps its model wired 10 minutes for a faster next request,
  unless apps need memory. `GMLX_RESIDENCY_KEEPALIVE_S=0` turns it off.
- A Qwen3.8-Flash-Next load spends about 10 more seconds packing its experts
  into a copy; `GMLX_MOE_EXPERT_STORE=0` keeps them as zero-copy GGUF views.
- A speculative reply sends its first token sooner, and its last token goes
  out before the request is stored in the prompt cache.
- Requires mlx-kquant 0.5.15.

### Fixed

- Nemotron-H BF16 GGUFs stream their SwitchMLP experts from disk.
- Expert lookahead on Nemotron-H scales its predictions by the MoE block's
  norm, so streaming prefetches the right experts more often.
- A fresh `gmlx pull inkling-2-mini` speculates again. Unsloth's DSpark
  drafter now uses llama.cpp's layout, which gmlx left unpaired.
- `gmlx sync-models --add-companions` and discover scans pair a gemma-4
  assistant drafter that sits in its model's folder, which they skipped.

## [0.5.7] - 2026-11-21

### Added

- Inkling-2-Mini GGUFs run in both the Unsloth layout and the mainline
  llama.cpp layout, with tool calls and `reasoning_effort` from `none` to
  `max`. Its DSpark drafter (`--draft-gguf`) drafts three tokens a round,
  and copies from the prompt where the reply repeats it.
- Inkling-2-Mini takes image input through its mmproj file (`--mmproj`).
  `gmlx run --image` drafts with its drafter, as text prompts do.

### Changed

- `gmlx serve model.gguf` runs with the in-memory prompt cache on, so a
  repeated prompt or the next turn skips prefill. `--no-prompt-cache` turns it off.
- Requires mlx-kquant 0.5.13.

### Fixed

- `gmlx pull` on a Hugging Face file that does not end in `.gguf` said the
  file was not found. It now says that gmlx pulls `.gguf` files only.
- With the prompt cache off, a model with a drafter read a repeated prompt
  again in full. The repeat now reuses all but the prompt's last token.

## [0.5.6] - 2026-11-19

### Added

- EmbeddingGemma 2 embeds text, images, audio and video at
  `/v1/embeddings`, from the unsloth GGUF with its media projector or from
  the mlx-community builds. See [Embeddings](docs/services.md#embeddings).
- `/v1/embeddings` takes content parts, vLLM's chat forms,
  `mm_processor_kwargs` and `add_special_tokens`. See
  [Chat messages and vLLM requests](docs/services.md#chat-messages-and-vllm-requests).
- `server.embeddings_mmproj` and `--embeddings-mmproj` name the
  EmbeddingGemma 2 projector, or `false` runs it text only.
- Liquid AI's LFM3 models run, with image, video and audio input:
  `gmlx pull` has `lfm3-omni-2b`, `lfm3-audio-2b`, `lfm3-vl-2b` and
  `lfm3-1.7b`. See [LFM3](docs/lfm3.md).
- LFM3-Omni-2B and LFM3-Audio-2B answer in speech: on `/v1/audio/speech`,
  as audio output on `/v1/chat/completions`, with `gmlx run --speech-out`
  and with `/speak` in chat. See
  [Speech on the server](docs/lfm3.md#speech-on-the-server).
- `gmlx talk` runs a whole turn on one model that hears and speaks, with no
  `stt` or `tts` service. See
  [One model for the whole turn](docs/talk.md#one-model-for-the-whole-turn).
- `/v1/models` lists each chat model's `modalities`, and the `voices` of a
  model that speaks.
- Liquid AI's d1-2B and d1-Omni-2B answer structured decisions about text,
  images, video and sound on `/v1/systemone` and `gmlx systemone`, and
  `gmlx pull` has them as `d1-2b` and `d1-omni-2b`. See
  [Images, video and sound](docs/decisions.md#images-video-and-sound).
- `gmlx pull`, `image generate`, `serve` and the ComfyUI pack run
  MiniMax-H3-Image on a Mac with 32 GB or more, at 2048x2048 or up to 20 MP,
  with edits of up to 16 pictures. See
  [MiniMax-H3-Image](docs/images.md#minimax-h3-image).
- MiniMax-H3-Image rewrites prompts with MiniMax's prompt expander, which sees
  an edit's pictures. See [Prompt expander](docs/images.md#prompt-expander).
- `--int8 attention`, `linears` or `all` runs MiniMax-H3-Image in int8 on an M5
  or newer. See
  [Faster images with int8](docs/images.md#faster-images-with-int8).
- MiniMax-H3-Image LoRAs run in MiniMax's module names or diffusers', in gmlx
  and through the gmlx ComfyUI nodes. See
  [LoRA files](docs/images.md#lora-files).
- The ComfyUI pack has MiniMax-H3-Image workflows at 2048x2048 and 4096x4096,
  an edit of two pictures, and pDMD-2steps in 2 steps with `gmlx PDD Heads`.
- An image LoRA such as pDMD-2steps runs on the schedule it was trained on,
  and `--sigmas` or a request's `sigmas` set one. See
  [Adapter schedules](docs/images.md#adapter-schedules).
- Tencent Hy4-flash GGUFs run with sparse attention and the engram table
  read from the file, so the experts stay in memory on a 128 GB Mac. MTP
  drafts from the file's own draft block, two tokens a round by default.
  Its fast attention and indexer paths need mlx-kquant 0.5.12 or later.
- Hy4-flash takes image input through an mmproj file (`--mmproj`) in the
  layout of llama.cpp's `hy_v4_flash` projector.

### Changed

- `fasth3` runs `--int8 linears`, which it refused. See
  [Faster clips with int8](docs/video.md#faster-clips-with-int8).
- `gmlx serve` video jobs and ComfyUI video steps evaluate a step as
  `gmlx video generate` does, so a small clip's steps take less time.
- A request that arrives short of memory beside others decoding takes what
  it is short of from the oldest prompt cache entries and starts at once. It
  waited up to a minute, and the server then emptied the whole prompt cache.
- A request that joins others at long context is admitted only with room for
  what the join holds, so it no longer pushes the server past its memory budget.
- The prompt cache uses blocks of 128 tokens on GGUF models, so a server short
  of memory frees the cache without stalling.
- The prompt cache holds each block as one array, so storing a prompt takes
  less time and a server short of memory frees cache faster.
- `gmlx init` and `--with-embeddings` set up EmbeddingGemma 2.
  `embeddings: true` still picks `qwen3-embed-0.6b`.
- `prompt_name` and `dimensions` work on EmbeddingGemma and
  Qwen3-Embedding. See
  [Search prompts and shorter vectors](docs/services.md#search-prompts-and-shorter-vectors).
- Gemma 4 image and video input takes less memory.
- With ffmpeg installed, the server reads video input with it, so chat and
  embeddings models get the frames their reference code gets. OpenCV reads
  video only when ffmpeg is missing.
- Past the drafter's width cap a batch decodes without speculation, and a dense
  Qwen model's native head has a cap of 2. `GMLX_MTP_MIXED=1` undoes the first.
- Qwen3.8-Flash-Next prefills a chat turn restored after a reply as fast as a
  fresh prompt.
- A Qwen3.8-Flash-Next chat turn after a reply that decoded beside other
  requests no longer prefills that reply again.
- A chat turn on a model with recurrent layers, such as Qwen3.8-Flash-Next,
  whose last reply left nothing cached restores to the end of the previous
  prompt, where it stopped up to one prefill chunk short.
- A request on a model with recurrent layers, left alone in its batch, no
  longer waits for each decode step to finish before queuing the next.
- A Qwen3.8-Flash-Next server reading its lookup table from disk prefills a
  prompt whose table rows are not in the page cache faster.
- A chat turn whose template renders the last reply differently restores from
  inside a reply decoded beside other requests too, unless `--kv-bits` is set.
- On a model with recurrent or sliding-window layers, such as Qwen3.5, a
  request with a short prompt and a reply cap of 16 tokens or fewer skips the
  prompt cache, and on models with recurrent layers such requests that arrive
  together prefill together. Requests that run together can return logprobs
  that differ slightly from the same request sent alone.

### Fixed

- gmlx commands no longer start with a torch note about redirects on
  macOS where torch is installed.
- An image or video request served after a chat turn no longer takes tens of
  GB more memory than the same request alone, nor wires all of it.
- Qwen3.8-Flash-Next requests that decoded together past 2052 tokens of
  context attended to all of it and answered unlike a request decoding alone.
- Two Qwen3.8-Flash-Next requests failed when they decoded together with the
  vision tower loaded.
- With the vision tower loaded, a Qwen3.8-Flash-Next request decoding after
  another request's image prefill failed, or read that prompt's positions.
- A Qwen3.8-Flash-Next chat turn whose client renders the last reply
  differently no longer prefills that whole reply again.
- A server near its memory cap no longer fails a request while another joins
  its batch: the memory of the joining prompt was counted twice as it was read.
- A request the server fails to free memory no longer saves its reply to the
  prompt cache, which took back most of the memory the failure freed.
- A server near its memory cap frees the checkpoints its running requests
  keep for their next turn before it fails a request to free memory.
- A server near its memory cap no longer fails a request where it would have
  freed its caches and requeued it, after a request joins or leaves its batch.
- A server near its memory cap no longer holds back requests it has room for:
  it counted the KV cache of the requests decoding twice.
- With mlx-kquant 0.5.12 or later, a Gemma 4 server with a drafter no longer
  counts one attention layer's KV cache twice after each prompt.
- A model that reads its lookup table from disk, such as Qwen3.8-Flash-Next,
  no longer reads the whole table into memory at every load.
- Qwen3.8-Flash-Next keeps its weights and KV cache wired while it streams
  its lookup table, with an mlx-kquant that maps the table untracked.
- A model whose weights are wired, such as Qwen3.8-Flash-Next, no longer
  prints a large-model warning that gives about twice its size.
- Qwen3.8-Flash-Next's context budget counts the indexer keys its attention
  keeps, 16% more memory per token than it priced before.
- Running short of memory or a failed GPU command while a request was
  cancelled, or shed to free memory, no longer fails every other request.
- A request held for memory beside others decoding starts once memory frees.
  It could wait again after its hold, and the log said it had started.
- With a drafter, a server short of memory frees the drafter's prefix cache,
  up to 8 GiB, before it sheds a request or holds one for up to a minute.
- After a model swap, a server short of memory frees the new model's prompt
  cache. It freed only the first model's and shed requests instead.
- Saving or restoring a long prompt could take a prompt cache past its size
  limit, and the server past its memory cap.
- A cache reset while a prompt was being saved to or restored from the cache
  could make a later reply restore the wrong context.
- With a drafter, Qwen3.8-Flash-Next read a long prompt in chunks twice as
  wide as without one, and could pass the server's memory cap.
- On a server that streams a lookup table, memory other apps wired after it
  started could take the Mac past its wired limit. The server's memory cap
  now shrinks while that memory stays wired.
- With a drafter, requests that shared a long prompt prefix decoded slower
  once one of them had restored its prefix from the prompt cache.
- With a drafter, Qwen3.5 and Qwen3.6 requests decoding together at long
  context checked each draft slower than a request decoding alone.
- With a dense Qwen model's native head, requests decoding together at long
  context slowed each step they kept different numbers of drafted tokens.
- With a dense Qwen model's native head, a request that joined as every
  request decoding together finished in the same step failed.
- A MoE model with a lookup table, such as Qwen3.8-Flash-Next, now reads
  the table from the file whenever the rest of the model fits in memory.
  A model just under the memory budget no longer streams its experts.
- Gemma 4 audio input now matches the reference model. The audio encoder
  saw one frame too many, for some clip lengths the prompt held one audio
  token more than the encoder made, and with a GGUF projector the encoder
  scaled its attention queries wrongly.
- In a Gemma 4 request with several audio clips, a clip that came after a
  shorter one reached the model partly as that clip's padding.
- A video request to a server with neither ffmpeg nor OpenCV gets a 400
  that names both installs, not a 500.
- A damaged WAV, FLAC or MP3 file in a request gets a 400, not a 500.
- `gmlx video generate` and `gmlx serve` apply a LoRA's pairs on FastH3's
  attention gates, which they refused.
- `gmlx pull --list` no longer marks Nemotron 3.5 Transcribe as a model
  that reads images.
- On Qwen3.5 and other hybrid models the prompt cache stopped well short of
  its memory share, so long conversations side by side reran their prompts.
- On a hybrid model with no drafter, the last of several overlapping requests
  to finish could end its turn uncached, so its next turn reran it.
- On a hybrid model with no drafter, a chat request that others had joined
  could hold extra memory while it decoded alone, more the longer its context.
- A request that joined others already decoding long contexts could push
  memory far past what its admission had counted, for the length of one step.
- A request that finished beside others decoding long contexts could push
  memory up by several gigabytes for the length of one step.
- A request that joined one decoding alone, or a long conversation as it
  grew, could push memory up by several gigabytes for the length of one step.
- On Qwen3.5 and other hybrid models with a drafter, the last request left
  of a batch decoded slower than a request alone, more the longer its context.
- After a turn restored from the prompt cache, Qwen3.8-Flash-Next held that
  conversation's attention and indexer keys at twice their memory.
- With two or more requests decoding at once, Qwen3.8-Flash-Next held their
  attention keys and values at twice their memory.
- On hybrid models such as Qwen3.8-Flash-Next, a conversation running beside
  others could lose its deepest prompt cache entry and rerun most of its prompt.

## [0.5.5] - 2026-11-08

### Added

- `gmlx video` makes clips of up to 15 seconds with sound from a text prompt
  with MiniMax-H3. See [Video generation](docs/video.md) and its
  [licenses](docs/video.md#licenses).
- A clip can start or end at an image, which the text encoder's vision tower
  reads, and follow guide images, videos and sounds. See
  [Keyframes and guides](docs/video.md#keyframes-and-guides).
- The `fasth3` recipe runs FastVideo's FastH3, an 8-step MiniMax-H3 whose
  steps take about half as long as `h3`'s, on an M5 or newer. See
  [FastH3](docs/video.md#fasth3).
- `--int8 attention`, `linears` or `all` runs MiniMax-H3's attention, its block
  linears or both in int8 on an M5 or newer. Linears take more memory. See
  [Faster clips with int8](docs/video.md#faster-clips-with-int8).
- A chat model rewrites MiniMax-H3 prompts in the form of MiniMax's prompt
  guide, which `gmlx video pull` fetches. See
  [Prompt upsampling](docs/video.md#prompt-upsampling).
- `gmlx serve` makes MiniMax-H3 clips as jobs on the OpenAI video routes,
  `POST /v1/videos` and its MP4 download. See [Video API](docs/video-api.md).
- The gmlx ComfyUI nodes run the MiniMax-H3 recipes, with the new
  `minimax-h3-t2v`, `minimax-h3-i2v` and `fasth3-t2v` workflows. See
  [Make a video](docs/comfyui.md#make-a-video).
- In ComfyUI, `gmlx MiniMax-H3 Image to Video` gives the upsampler the
  clip's length and keyframes, which ComfyUI's own node does not.
- NVIDIA Nemotron 3.5 Transcribe hears audio through its speech encoder in
  `gmlx run`, chat and `gmlx serve`, and answers `/v1/audio/transcriptions`
  and `/v1/audio/translations` itself, with word times and speakers.
  `gmlx pull nemotron-3.5-transcribe` downloads the model with its encoder.
- Ricursive Ripple-65B Preview loads, and `gmlx pull ripple-65b` fetches it with
  its DFlash2 drafter for speculative decoding. `scripts/convert_dflash2.py`
  converts the drafter to GGUF.
- Gemma 3n GGUFs load and serve, such as ggml-org's gemma-3n-E2B-it, where
  gmlx refused every Gemma 3n file.
- A chat model entry loads several LoRA adapters with `adapters:`, each at a
  default strength, and a request sets their strengths for itself with
  `adapters` or llama-server's `lora` field. `/v1/models` lists each entry's
  adapters with the sha256 of the loaded file. See
  [Mixing adapters per request](docs/lora.md#mixing-adapters-per-request).
- `gmlx serve`, `run`, `chat`, `capture` and `kld` take
  `--adapter PATH[:STRENGTH]` as `gmlx image` does, and repeat it for more
  adapters. In chat, `/adapter S` sets an absolute strength. See
  [Use the adapter](docs/lora.md#use-the-adapter).
- An adapter that changes expert weights loads on models whose MoE blocks
  run fused, such as Qwen3.5 and Qwen3.6 MoE, when they run in memory. In
  `gmlx serve` a block leaves its fused path only in a step where a request
  has one of its adapters on.
- A LoRA adapter with a `token_embd.weight` pair, such as a PEFT adapter that
  trains `embed_tokens`, loads on a model with its own output head. See
  [Limitations](docs/lora.md#limitations).
- `gmlx capture` records the residual stream after each decoder block over
  sets of prompts, into a safetensors file. See
  [gmlx capture](docs/cli.md#gmlx-capture).
- `gmlx kld` reports the KL divergence over a text from a reference GGUF to a
  model, as `llama-perplexity --kl-divergence` does, and scores adapters at
  several strengths in one run. See [gmlx kld](docs/cli.md#gmlx-kld).
- `/v1/completions` takes token-id prompts, lists of prompts and
  `add_special_tokens`, and returns `logprobs` in the OpenAI completions
  shape. See [Text completions](docs/api.md#text-completions).
- `echo` with `logprobs` on `/v1/completions` returns the logprob of every
  prompt token, and `max_tokens: 0` scores a prompt without generating.
- `/v1/chat/completions` continues a partial last assistant message with
  `continue_final_message` and `add_generation_prompt: false`, in the prompt
  llama-server renders. See [Assistant prefill](docs/api.md#assistant-prefill).
- A request's `thinking_budget_message` puts its text in the thinking block
  before the end marker when the budget runs out. llama-server's
  `reasoning_budget_tokens` and `reasoning_budget_message` work too. See
  [Thinking budget](docs/api.md#thinking-budget).
- `return_tokens_as_token_ids: true` names each logprob token
  `token_id:<id>`, as vLLM does. See [Logprobs](docs/api.md#logprobs).
- `return_token_ids` on chat returns the prompt and reply token ids, and
  `/tokenize` and `/detokenize` serve vLLM's shapes. See
  [Tokens](docs/api.md#tokens).
- `gmlx pull --verify` checks each file's sha256 against Hugging Face and
  downloads again any file that differs.

### Changed

- `gmlx run`, `gmlx chat` and `gmlx train` now follow the chat template's
  thinking default, as `gmlx serve` does. Models whose template thinks only
  when asked, such as Gemma 4, Qwen3.5-9B, MiniCPM-V 4.6 and
  Nemotron-3.5-Bolt-E4B without an mmproj, no longer think unless asked, and
  `gmlx train` no longer adds a thinking system turn to their chat records.
- Logprobs are the log-softmax of the raw logits, before logit bias,
  penalties and the other processors, as in llama.cpp and vLLM. A profile's
  sampling values and the GGUF's sampling keys no longer change them.
- A thinking budget of N lets N reasoning tokens through, as llama-server
  does, where it let N+1 through, and the prompt's reasoning after its last
  start marker counts against it.
- A thinking budget of -1 takes the server's budget, and a negative budget in
  the config or the environment means no budget, where it closed thinking at
  once.
- `TOP_LOGPROBS_K` defaults to 20 and allows up to 100, so `top_logprobs`
  returns alternatives without setup. Before, it defaulted to 0 and stopped
  at 20.
- With a `response_format` schema or XTC on `gmlx serve`, a reply on Qwen3,
  MiniMax-M3, Flint, Ripple, Hy3 or HY4 starts with a thinking block or with
  the schema, where its first token was free. A top-level `enable_thinking:
  false` that the template does not turn off (GLM-5, K2 Horizon, Kimi K2.5 and
  K3, and gpt-oss, Beam and Muse with `family_defaults: false`) gets the
  schema after the reasoning, where the schema constrained the reasoning.
- `max_tokens: 0` on `/v1/completions` needs `echo`; before, it generated a
  reply of the default length.
- An adapter with no alpha, or an alpha of 0, applies at its strength with no
  alpha scaling, as llama.cpp applies it, where gmlx refused it or applied
  none of it.
- `gmlx pull <name>` downloads each file from the latest commit of its
  repository, so a quant its publisher updates reaches you without a new gmlx
  release, and pulling again replaces a copy whose size changed.
- gmlx needs Python 3.11.1 or newer: 3.11.0 can stall image and video uploads.
- gmlx now requires transformers older than 5.23, so a new transformers release
  cannot break an install before gmlx is tested against it.
- Requires mlx-kquant 0.5.11.
- Speculative decoding verifies 2 to 8 drafted tokens at head dim 128 on a
  fused kernel where MLX built the whole score matrix, so Nemotron-H and
  other models with wide query groups draft faster at long context.
- Nemotron-H models prefill in less memory, and a request takes the largest
  prefill step that fits beside the loaded models.
- An image LoRA runs when the Mac has the memory for it, where `gmlx serve`
  refused LoRAs over 256 MB.
- `server.image.adapter_cache_mb` is now an optional cap with no default.
- An image model reserves no memory for request LoRAs at load, so it fits
  beside more models.
- An image LoRA takes less memory: loading one no longer holds its file
  twice, and fewer of its weights are copied while it runs.
- A LoRA that fits once an idle model unloads makes room as a model load
  does, and one refused for memory names the GB it needs.
- `run`, chat and `gmlx serve` refuse an embedding adapter that the model
  cannot take before the model loads, so `gmlx serve` unloads no model for
  it.
- The images API prices a request body and each image's decode from the memory
  free first, where it refused bodies over 64 MiB and inline images over 32 MiB.
- A JSON `/v1/images/edits` request takes bare base64 image data in `image`
  and `images[].image_url`, beside data URLs.
- A chat model's cold load no longer waits for a running image job, unless
  it unloads a model of the worker that runs the job.
- A chat model's cold load counts the request LoRAs an image model holds or
  is loading, so it unloads an idle model sooner to make room.
- A LoRA upload to the ComfyUI step routes is admitted before its body is
  read, so a 413 or a 503 comes before the upload.
- The ComfyUI nodes send a step again, up to three times, when the server
  let its tensors go, and a 503 they show ends "Queue the prompt again then."
- On a layer the K-quant kernel does not take, an image LoRA at a strength not
  1 or an alpha not its rank scales in float32, so a seed's image may not
  match the last release's bit for bit.
- When `gmlx serve` checks whether a request fits in memory, it counts the
  prompt hidden states a DFlash drafter keeps.
- In the Python API, `gmlx.image.lora.pair_hash` and `register_pair` take no
  alpha, and `register_patch` returns `(hash, alpha)` for its table entry.

### Fixed

- `gmlx serve` no longer corrupts the KV cache when one of several decoding
  requests passes about 260K tokens, or when a long request joins them.
- Qwen3.5/3.6, Qwen3-VL with an mmproj, Qwen3-Omni and MiniCPM-V gave wrong output
  past 262K to 524K tokens in one prefill chunk, Qwen-Image 2.1 past 524K tokens.
- Byte-level GGUF tokenizers split words as llama.cpp does for Qwen 3.5,
  MiniCPM-V 4, SmolLM, GPT-2, Llama 3 and Tekken (Nemotron 3.5, Mistral)
  vocabs, so Hindi, Thai, blank lines and indented code get llama.cpp's ids.
  Only Qwen and K2-Horizon vocabs, whose `tokenizer.json` declares it, still
  apply NFC, and an unknown or empty pre-tokenizer name prints a warning.
- FLUX.2 klein and the FLUX.1 VAE encoder no longer leave rows of the image
  wrong at very large canvases and reference counts.
- When `gmlx serve` retires a request to free memory and resumes it, the
  reply now goes on from where it stopped. Before, it could repeat or skip
  text, or end every running request with an error.
- When `gmlx serve` recovers from a memory error, replies no longer lose a
  token, answer from a prompt the model read twice, run past their stop,
  or stay open until the queue timeout. MTP replies resume instead of
  ending early with "length".
- A `response_format` request that `gmlx serve` cuts off to free memory now
  resumes on its schema, where it could fail every running request.
- A thinking-budget close that `gmlx serve` cuts off to free memory now
  finishes when the request resumes, where the model could think on past
  its budget.
- On a model with a built-in drafter, a thinking-budget close now lands whole
  when another request joins, where its end was lost.
- Flint holds its residual stream in float32 in a bfloat16 graph too, as
  llama.cpp does, so a request in a batch no longer answers differently
  from the same request alone.
- Nemotron-H and Granite 4 hybrid models answer each request in a batch of
  prompts of different lengths as they answer it alone, where a short
  prompt lost its Mamba state to the padding.
- `gmlx serve` frees the prompt memory of a request that ends at a stop
  string or a client disconnect while other requests run. A request
  cancelled during a shared prefill now stops instead of running to its
  token limit.
- A client that disconnects or stops at a stop string just after its
  request finishes no longer ends another client's request.
- `gmlx serve` no longer stalls other requests to reload a chat model that
  another load unloaded just as a request for it started.
- An unload sent while a model loads or an image job runs no longer holds
  up the server's other requests until that ends.
- A Messages or Responses token count for a model not loaded yet no longer
  holds up the server's other requests while the model loads.
- A request during a config reload no longer sees a model list from both
  the old and the new config.
- A `response_format` grammar uses the vocabulary of the loaded tokenizer,
  and an unloaded model's grammar vocabulary is freed. After a model reload,
  it could mask tokens with the old model's vocabulary.
- A greedy request that joins a batch of sampled requests decodes greedily,
  and a request that asks for logprobs gets them in any batch.
- A model with a speculative drafter returns logprobs, from the target
  model's verify pass, where the lists came back empty.
- A logprob's `bytes` hold the token's raw bytes from the vocabulary, where a
  token that held part of a character came back as U+FFFD.
- `/v1/completions` adds BOS to a raw prompt on Gemma 3 and 4, as
  llama-server does.
- A thinking budget on Gemma 4 closes the thinking block at the budget, where
  the budget never ran: `thinking_budget` on `gmlx serve`, and on `gmlx run`
  and `gmlx chat` with an mmproj, and a Messages `thinking.budget_tokens`.
- A `response_format` schema and XTC now apply on `gmlx serve` to models that
  do not think, to Gemma 4, to Kimi K3 with thinking on or off, to
  Nemotron-3.5-Bolt-E4B with thinking off, and to gpt-oss, Beam, MiniMax-M3,
  Hy3 and HY4 with `family_defaults: false`. Before, they waited for a
  `</think>` that these models never write, or refused the answer header that
  Kimi K3 writes after its reasoning.
- On Kimi K3, the schema and XTC apply after the `<|open|>response<|sep|>`
  header, and a thinking budget that closes the reasoning writes that header.
  An MLX-format Kimi K3 checkpoint gets the same schema, XTC, budget and
  reasoning split as the GGUF.
- Streamed Kimi K3 replies on `gmlx serve` no longer show the
  `<|open|>response<|sep|>` header or the response and message closers in the
  content, and trim whitespace as non-streamed replies do.
- A system or developer message on a Gemma 4 model with vision (`mmproj:`,
  `--mmproj` or an MLX-format checkpoint) renders as on the text model. It got
  an extra space before the end of its turn, one more per video, a video
  marker, or on older templates a Python list.
- A request's thinking budget on a model whose stock drafter is not of kind
  `mtp` gets a 400, where it got a 500, and a budget from the config there is
  dropped with a warning.
- Served and VLM chat prompts render on transformers 5.22.2, where a request
  that set no thinking control failed with "'enable_thinking' is undefined".
- Distillation's pinned day renders on transformers 5.22, where a template that
  prints today's date failed with "'str' object is not callable".
- A fraction in a config key that takes a whole number, such as `port` or
  `max_queue`, now fails at startup naming the key, where it was cut down.
- `gmlx rm` keeps a file another model names in other letter case, and a file
  in the current folder named as a missing model file, where it deleted them.
- `gmlx rm` refuses a chat model that an image model names as its `upsampler`,
  where it removed it and left a config that no longer loaded.
- `gmlx image --save-latent` writes the path given, making its folder, where it
  added .npz, failed after the run in a new folder, or left a broken file.
- A chat, Responses, Messages or images request with a lone surrogate
  escape gets a 400 naming the field, where it returned a 500.
- `/v1/responses` and `/v1/responses/input_tokens` answer a body that is not
  a JSON object with a 400 and an invalid request with a 422, where they
  returned a 500.
- `gmlx serve` refuses audio sent to a model that cannot hear it with a 400
  that says why, where it returned a 500.
- `gmlx serve` frees a finished request's images and audio at once. It kept
  the last request's inputs in memory until the next request arrived.
- `gmlx serve` no longer unloads a chat model at its idle TTL while an image
  request rewrites its prompt or encodes its text through it.
- An adapter that changes expert weights loads and runs on a model whose
  experts stream from disk, Qwen3.6 MoE and Gemma 4 included. Before, the
  load refused it or every request failed.
- A Gemma 4 MoE whose experts stream decodes from the arena and prefills
  through the ring. Its fused gate-up tensor kept both feeders off, so a
  streamed load read its experts from the page cache.
- Speculative decoding on a Qwen3.5 or Qwen3.6 MoE model with an adapter that
  changes expert weights now verifies drafts against the adapted experts,
  where it skipped them on drafts of two or more tokens.
- An MTP load with an adapter that changes expert weights no longer fails
  when the load reads a lookup table from the file, or when it streams experts
  that run unfused.
- A rank-1 LoRA adapter written by llama.cpp's tools now loads. gmlx refused
  it with "share no dimension - cannot infer rank".
- An adapter that changes the gate or up projections of experts is refused
  before the model loads, with a message that names the adapter and tensor.
- A request on a text model with an adapter no longer reuses prompt cache
  that another adapter file or a rewrite of the file wrote under the same id.
- Two models with adapters that decode at once on one server no longer
  take each other's adapter rows, and a long-running request keeps its
  adapter when many requests finish around it.
- An adapter file rewritten while the server runs no longer changes the
  loaded model, since the server keeps its own copy of the weights.
- A speculative drafter's head and an image model that borrows a chat model
  as its text encoder run without the chat model's adapters, where both
  failed in a server with adapters.
- The server counts the memory of a chat model's adapters when it checks
  whether the model fits.
- An image request that names a file name two of the model's adapters share
  gets a 400, where the server picked one of them.
- The systemone reader no longer reads the rope positions of a live image or
  video chat request, and reads a kept prefix at its own positions.
- `/v1/systemone` answers on a vision model served with its mmproj, where
  it failed with a server error because the processor has no `encode`.
- `gmlx serve` now refuses an over-long image prompt with a 400 that names the
  prompt, where before the request ran past the memory budget.
- Prompts and the Qwen-Image 2.1 prefix are priced at their length: short image
  prompts fit at sizes refused before, and an over-long edit prompt is refused.
- Small reference images let a Qwen-Image 2.1 edit in `gmlx serve` run past the
  memory budget, and a large photo was refused on a Mac where it fits.
- A 16 GB Mac now pulls and runs the FLUX.2 klein 9B models at 1024x1024, and a
  Mac under 16 GB pulls no image model, which it could not run.
- `gmlx serve` frees an image model it releases after a ComfyUI workflow
  applied a LoRA to it. The next model loaded beside its memory before.
- `gmlx serve` frees an image LoRA that a later ComfyUI or images API LoRA
  pushed out, which its patch table kept in memory.
- An image model that `gmlx serve` refuses for memory shows its need above
  its budget, where both could read the same.
- A served image model keeps its own LoRAs when a request brings others,
  where requests failed with "patch table names adapter ...".
- The image and video prompt upsampler no longer takes the thinking budget of
  the chat model's profile.
- A served model's own LoRA sent again by ComfyUI, which reads no alpha from
  the file's header, no longer takes its memory twice.
- Two ComfyUI workflows whose LoRAs fit in memory run at once, where they
  could push each other's LoRA out until a run failed.
- A LoRA in a ComfyUI workflow adds to the LoRAs of the `gmlx serve` image
  model's `adapters` key, in place of replacing them.
- A ComfyUI step whose LoRA the server let go for another workflow's LoRA
  sends its LoRA again, in place of failing.
- A ComfyUI workflow with a negative prompt loads the DiT and VAE once, not
  twice, before its first step when the text encoder cannot fit beside them.
- The ComfyUI nodes show the server's 413 for a step body past its limit,
  where they said the server did not answer.
- Cancel in ComfyUI stops the server's prompt upsampling for a text encode,
  where the server went on writing the caption and encoding it.
- A reloaded model on `gmlx serve` logs its own `no boot KV costs stamped`
  warning, which a reload could skip.
- The kvarn serve test no longer fails when it runs after another test that
  installs the safe KV quantization.

## [0.5.4] - 2026-10-29

### Added

- MiniMax-M3.1-Flash GGUFs run with sparse attention on every layer,
  including the three leading dense layers, as the model was trained.
- MiniMax-M3.1-Flash takes image input through its mmproj file
  (`--mmproj`), with sparse attention and expert streaming as for text.
- NVFP4 MoE files with one weight scale per expert load, in place of
  failing as unsupported.
- Granite Switch 4.1 (`graniteswitch`) with its `guardian-core` and `decision`
  adapters, decisions through `/v1/systemone`, and audio through the Granite
  Speech companion, which also serves `/v1/audio/transcriptions`.
  `gmlx pull granite-switch-4.1-8b` and `granite-switch-4.1-30b` download a
  model with its companion.

### Changed

- MiniMax-M3 and M3.1-Flash decode faster at long context, and their
  sparse-attention key cache takes half the memory.
- MiniMax-M3 and M3.1-Flash prefill long prompts faster: past 16K tokens of
  context, attention reads only the blocks each token selects.
- With mlx-kquant 0.5.8 or later, MiniMax-M3 and M3.1-Flash decode faster on
  GGUF expert quants, such as UD-Q2_K_XL.
- MXFP4 and NVFP4 MoE models that fit in memory load without copying their
  experts and use the fused MoE kernels. `GMLX_NATIVE_FP=packed` copies them.
- Requires mlx-kquant 0.5.7. With it, NVFP4 projections decode closer to
  full precision and join the fused attention and MLP paths.
  `GMLX_KQ_OUT_SCALE=0` turns this off.
- Requires transformers 5.16.0.
- Decisions run every pass of a small request in one forward, and Granite
  models read answer scores in float32, so a Granite Switch decision takes
  about a quarter less time. Probabilities shift once in the third or fourth
  decimal, and a chat on the same model can pause for one longer forward.
- A hot-swapped GGUF adapter adds no work to a step where no request in the
  batch uses it.

### Fixed

- `/v1/responses` refuses audio that it would drop with a 400 that points to
  `/v1/chat/completions`. It answered as if the clip were not there before.
- `gmlx chat` no longer repeats a template's fixed header on later turns,
  such as MiniMax-M3.1's system block, Gemma 4's `<bos>` or a built-in
  default system prompt.
- On MiniMax-M3.1, `gmlx chat --thinking on` makes the model reason, and
  `--thinking adaptive` no longer prints a false warning.
- MiniMax-M3 prefill of prompts near its 1M-token context no longer
  overruns a GPU index limit.
- `gmlx serve` returns MiniMax-M3 reasoning in `reasoning_content`, not
  inside the reply text.
- `gmlx run --mmproj` and `gmlx chat --mmproj` honor `--thinking-budget`, and
  `--thinking off` on templates without a thinking switch, such as MiniMax-M3.1's.
- `gmlx chat --mmproj` takes `--stream-experts`, and streams a model too big
  for memory by itself, as `gmlx run --mmproj` does.
- With `--mmproj --stream-experts`, an MTP drafter in `gmlx run` and
  `gmlx chat` no longer raises the wired limit.
- In `gmlx chat`, `/undo` or `/retry` of the first turn after `--resume` no
  longer makes the model forget the restored conversation.
- An `--adapter` LoRA on the routed experts' down projection loads on Flint,
  K2 Horizon, Hunyuan 3 and DeepSeek-V4 instead of failing.
- A Qwen3.5-family text model (Qwen3.5 and 3.6 MoE, MiniCPM-V 4.7 without
  `--mmproj`) decodes with `--kv-bits 8` within a tenth of its fp16 KV
  speed instead of a quarter slower.
- A weight scale on a projection with a bias scaled the bias too. The bias
  now adds after the scale, as in llama.cpp.
- `/v1/systemone` and `gmlx distill` read an NVFP4 output head without its
  `.scale`.
- An adapter on an NVFP4 projection with a `.scale` lost most of its effect
  at decode, and decode failed with float16 activations.
- On NVFP4 files with `.scale` tensors in the MTP block, the MTP drafter
  dropped some of them, so its drafts were rarely accepted, and a
  Nemotron-H drafter failed to load.
- Granite 4.x models group digits in threes when they tokenize, as llama.cpp
  does. They split every digit apart before, so numbers took more tokens.

## [0.5.3] - 2026-10-26

### Fixed

- A model in memory decodes on the 0.5.1 command-buffer caps again; the
  0.5.2 caps decoded 4 to 8 percent slower on an M1 Ultra.
  `GMLX_CB_FINE_DECODE=1` keeps the 0.5.2 caps.
- Short prompts to a MoE model in memory prefill faster: the prefill chunk
  pick visited every module of every layer on each request.
- A client that disconnects before the server has read its request body
  no longer leaves an error traceback in the server log.
- Decode spends less host time per token: the memory governor and the
  command-buffer phase flip no longer repeat their per-step reads while
  nothing changed.
- A sparse MoE on M1 through M4 prefills in the 0.5.1 chunk again, a few
  percent faster than 0.5.2. `GMLX_MOE_WIDE_STEP=4096` keeps the wider chunk.

## [0.5.2] - 2026-10-25

### Added

- `gmlx pull <name>` pulls a recommended model at the quality tier for this
  Mac, with image input and a faster-replies drafter where they fit, and
  registers the name so `gmlx chat <name>` runs it. `gmlx pull` alone picks
  one interactively, and `gmlx pull --list` prints the recommendations, with
  `-v` for each model's quality tiers and how much context each leaves room
  for. The image models are listed and picked beside them, with their
  download for this Mac, and `gmlx pull <image model> --list` prints their
  quants.
- `gmlx init` offers to pull a recommended model when it finds none.
- MiniCPM-V 4.6 and 4.7 read images, on both the 35B-A3B and the 1B. The
  35B-A3B's DSpark drafter speculates on text turns, and its
  `<repo>-DSpark-gguf` repo pairs with the model's repo.
- `GMLX_PULL_RAM_GB=N` makes `gmlx pull` recommend for a Mac with N GB of
  memory.
- Beam-1.0 501B-A23B (GGUF arch `beam`), with `reasoning-low`, `-medium` and
  `-high` intents and tool calls. On a Mac with less memory than the file, it
  runs with `--stream-experts`.
- RecursiveSI Flint (GGUF arch `flint`), with its `<think>` reasoning and
  tool calls. It decodes 1.3x to 1.9x as fast as llama.cpp and 1.1x to 1.3x
  as fast as oMLX. See [Benchmarks](docs/benchmarks.md).
- `GMLX_NORM_DTYPE` sets the width of a language model's norm weights:
  `fp32` keeps the F32 norm weights in float32 and `activation` casts them to
  the activation dtype, whatever the model's default.
- unsloth's DeepSeek-V4.1-Flash-1017 vision companion (`mmproj-BF16.gguf` or
  `mmproj-F16.gguf`) loads with `--mmproj`, so the 1017 quants read images.
- A folder scan pairs an `mmproj` file at a repository root with the quants
  in the folders below it, as unsloth lays them out, when their headers agree
  on the model and its hidden size.
- `gmlx sync-models --add-companions` adds a paired `mmproj` or drafter to
  a model already in the config, so a companion downloaded later is picked up.
- `gmlx validate` says whether a MoE's experts stay in memory with the memory
  free now, and `--json` adds `experts_in_memory_now` and `auto_mtp_off_now`.
- `gmlx doctor` and the start of `gmlx serve` warn about a `stream: experts`
  key that a folder scan wrote for a model that now fits in memory.
- `--no-mmproj` on `run` and `chat` loads the text model alone, without the
  `mmproj` that the config gives it.
- Gemma 4 models run DFlash drafters, such as the one unsloth ships with
  NVIDIA-Nemotron-3.5-Bolt-E4B, and `gmlx pull` pairs one with its model.

### Changed

- Qwen3.8-Flash-Next drafts one, three or five tokens a round by how sure
  its head is of the first, instead of a fixed three. Code decodes up to
  a fifth faster, prose about as fast.
- A fused MoE block's router runs on the mlx-kquant skinny matmul when a
  speculative round checks two to sixteen tokens, exact in float32 where
  the stock matmul ran as TF32, and about three times as fast at four.
  `GMLX_KQ_SKINNY=0` keeps the matmul.
- Qwen3.8-Flash-Next decodes faster, plain and speculative: its MoE
  blocks now take the fused mlx-kquant path, which skipped the float32
  activations its hyper-connection residual hands every layer.
- Sampled requests accept speculative drafts by rejection sampling by
  default and decode faster. `--no-stochastic-mtp` keeps seeded runs
  token-identical to runs without speculation.
- Requires mlx-kquant 0.5.6. With it, decode writes each new KV cache row in
  place instead of copying the whole cache every token, so decode at long
  context is faster and peaks lower.
- On M5 Macs, the sliding-window layers of Gemma 4, Muse Glimmer, Muse Spark
  and Flint prefill on a kernel that reads only the keys inside the window.
  A 32k prompt prefills about 7% faster on Gemma 4 26B-A4B and 4% on 31B.
  `GMLX_SWA_KQ=0` turns it off.
- At prefill, Flint, K2 Horizon, Hunyuan 3 and DeepSeek-V4 sum their routed
  experts in one float32 dispatch instead of separate bf16 ops. A 32k Flint
  prompt prefills about 3% faster. `GMLX_MOE_MIX_PREFILL=0` restores the old
  sum.
- On M5 and later GPUs, MoE prefill reads the token rows in expert order where
  they are, instead of copying them. A 32k Flint prompt prefills about 2%
  faster, with the same output. `GMLX_MOE_ROW_MAP=0` restores the copy.
- Flint, Qwen3.6-35B-A3B, Gemma 4 26B-A4B and similar MoE models prefill in
  4096-token chunks when memory allows: a 32k prompt prefills 2 to 7% faster.
- The KV cache grows by an eighth of its size, at most 8192 rows, instead of
  256 rows at a time, so long decodes no longer stall on frequent regrows.
- Models in memory decode up to 5% faster: decode runs on 50 ops per command
  buffer instead of 400. `GMLX_CB_COARSE_DECODE=1` restores the old caps.
- `gmlx chat` has its completion menu, toolbar and multi-line paste without
  the `chat` extra, which now adds only styled markdown. The first chat after
  upgrading copies the old prompt history over.
- `gmlx sync-models` adds a drafter to a model already in the config only
  with `--add-companions`. Without it, a sync or pull names each drafter
  or `mmproj` it leaves out.
- `--stream-experts` and `stream: experts` now always stream the experts, also
  on a Qwen3.8-Flash-Next that fits its memory budget without its table.
- Without a stream flag, a MoE over its memory budget only by its lookup table,
  such as Qwen3.8-Flash-Next, reads the table from the file to stay under it.
- A folder scan no longer marks such a model `stream: experts`, and it keeps its
  drafter. An old mark now streams its experts: `gmlx sync-models` drops it.
- `run` and `chat` stream a MoE's experts when the model is over its memory
  budget or they do not fit the memory free at load, with a line that says why.
- A MoE keeps its experts in memory beside other apps, which macOS compresses
  to make room. Another model makes them stream while it generates.
- `serve` judges a MoE's experts with their KV room before the load, as `run`
  does, so a load no longer wires part of the model and then streams it.
- A MoE keeps its experts in memory when they fit beside the prefill of a
  model held in memory, which takes several GB less than a streamed prefill.
- While `serve` runs beside other apps, their memory no longer evicts the prefix
  cache or stops its stores, and it shrinks a streamed model's expert arena
  half as much.
- `speculative: auto` on a model entry, which `gmlx init` and `sync-models`
  now write, leaves out an MTP drafter that does not fit beside the experts.
- `/v1/metrics` reports `kernel_unwired_bytes` and `kernel_free_page_waiters`
  in place of `kernel_reclaimable_bytes`.
- `run` and `chat` keep a MoE's experts in memory and turn auto MTP off when its
  drafter does not fit beside them, with an `[mtp]` line.
- With `GMLX_OVERCOMMIT=1`, `run`, `chat` and `image generate` load a model
  past the GPU limit that fits in RAM. A MoE past RAM still streams.
- With `--stream-experts`, decoding is faster: between prefills the expert
  arena uses the prefill ring's memory. `GMLX_RING_TIMESHARE=0` turns it off.
- With `--stream-experts`, replies start sooner and their first tokens come
  faster: the expert arena updates its GPU residency and locks regrown memory
  on a background thread. `GMLX_RESIDENCY_ASYNC=0` turns it off.
- `gmlx serve --stream-experts` prefills in larger chunks, so a long prompt
  reaches its first token sooner.
- With `--stream-experts`, prompts prefill faster: experts the decode arena
  already holds are copied from memory. `GMLX_RING_FROM_ARENA=0` turns it off.
- With `--stream-experts`, Muse Spark and other sliding-window models start
  answering sooner on many follow-up turns and long prompts.
- An explicit `GMLX_DECODE_ARENA_GB` is now cut to leave the memory a prefill
  needs, as the default arena is. `GMLX_DECODE_ARENA_FORCE=1` still keeps it.
- With `--stream-experts`, DeepSeek-V4.1-Flash decodes about 5% faster and
  answers short prompts about 4% sooner: the MLX buffer pool is 2 GiB, not one
  prefill chunk, and the arena gains 6 GB. A 32k prompt takes about 3% longer.
- With `--stream-experts`, decoding runs on finer command buffers, about 2%
  faster on DeepSeek-V4.1-Flash in `gmlx run` and about 1% in `gmlx serve`.
- `gmlx chat` sets the command buffer caps per phase, as `run` does. A model in
  memory decodes about 2.6% faster near the start of a conversation.
- `--thinking off` now turns thinking off on gpt-oss, Beam, Muse Glimmer, Muse
  Spark and K2 Horizon, whose templates have no switch, by closing each
  thinking block as it opens. Thinking budgets now work for gpt-oss in
  `gmlx serve`.

### Fixed

- An mmproj made for a text model of another width is refused at load,
  before the weights load, in place of failing on the first image. A pair
  with no vision support also fails before the weights load.
- With speculative decoding on the server, an image request that joined or
  left a batch of other requests, or decoded while another request
  prefilled, could continue at text positions and lose track of the image.
  Each request now keeps its own image positions.
- `/v1/systemone` on a text model other than OpenJev lettered its options
  as `[A]`, which made gemma-4 answer with `[` first and left the letters a
  sliver of the probability. Those models now see `A)`, and OpenJev keeps
  the `[A]` form it was trained on.
- Qwen3.8-Flash-Next UD-IQ4_XS streamed its experts where the larger UD-Q4_K_XL
  kept them in memory. A MoE short of the memory free at load now reads its
  lookup tables from the file first, and keeps its experts in memory. A load
  that reads its tables from the file now prints a line that says so.
- `gmlx run` and `gmlx chat` printed the `[config] synthesized` line without
  `--verbose`, twice with a drafter. It now prints once, under `--verbose`.
- A drafter in a repository's `MTP` folder, as unsloth ships them, now pairs
  with the quants in the other folders of that repository on `gmlx pull` and
  `gmlx sync-models --add-companions`.
- A MoE GGUF with scale tensors on its expert weights, as NVFP4 exports have,
  gave wrong output. Those experts now run unfused, with the scale applied.
- A quantized `mmproj`, such as `mmproj-Q8_0.gguf`, failed to load for most
  vision and audio models. It now loads and keeps its weights quantized.
- A saved prompt cache of a Llama 4 conversation longer than its attention
  chunk held padding rows past the live ones and restored at the wrong offset.
- Llama 4 requests batched from the prefix cache lost the cached prefix of
  their chunked attention layers, and a speculative restore past the chunk
  size landed at the wrong offset.
- On Macs under 80 GB, gmlx keeps 2 GB or 10% of memory for the system
  instead of 8 GB, so more of the memory is available to load models, serve
  requests, stream experts and make images.
- `gmlx chat` and `gmlx run` with images and `--kv-bits` on a gemma-4 model
  no longer stop at the first prefill chunk. The sliding-window layers stay
  at full precision and the other layers pack, as they do under `gmlx serve`.
- Qwen-Image 2.1, FLUX.3 klein, Krea 2 and MOSS-Image failed every request
  when their `encoder` was a chat model served with its `mmproj`.
- In a `discover:` setup, `gmlx rm` of a chat model that image models share
  said to point their `encoder:` elsewhere, though they have no entry.
- A Qwen-Image 2.1 edit on an image model whose shared chat model has no
  `mmproj` failed in the encoder. It is now refused with a line naming the
  chat model.
- A folder scan paired an `mmproj` file with the model beside it when their
  headers gave different hidden sizes.
- A folder scan paired an `mmproj` file with only one quant of its model in the
  folder, or with none when the file name was generic.
- A sync or pull printed the pairing of a DFlash 2 drafter twice.
- A sync, pull or `discover:` scan said to configure a drafter that a model's
  entry already named.
- With `--stream-experts`, a prompt of more than 64 tokens filled the file
  cache as it prefilled, and macOS compressed other apps' memory to make room.
- A streamed model served with the default decode arena could leave the Mac
  with almost no free memory during prefill, and push it into swap.
- A model loaded beside a streamed model could take the memory the stream's
  next prefill needed, and leave the Mac with no free memory.
- With `--stream-experts`, the expert arena came out smaller than the one
  `gmlx validate` plans, by 5% of RAM or more, when the GPU limit set its size.
- On a Mac where DeepSeek-V4.1-Flash fits without its engram table, a folder
  scan marked it `stream: experts`. It now keeps its experts in memory.
- On that Mac, `gmlx validate` said DeepSeek-V4.1-Flash streams its experts
  and is larger than RAM, and `gmlx doctor` warned about it.
- Qwen3.8-Flash-Next with its table read from the file wired its experts even
  when other apps held the memory, and could leave the Mac with none free.
- `gmlx validate` overstated the weights and expert bytes of a GGUF with
  NextN layers, which only a drafter loads.
- While `serve` loaded a DeepSeek-V4.1-Flash whose engram table is read from
  the file, requests to other models could take memory the load already held.
- `gmlx validate` and the server overstated the context DeepSeek-V4, V4.1
  and GLM-5.3-Flash can hold, by 3.4 GB at 1M tokens on V4.1.
- `gmlx validate` and the server overstated the context GLM-5.x and HY4 can
  hold, by a fifth of the KV on GLM-5.x.
- The server could refuse a long DeepSeek-V4 or V4.1 prompt that the boot
  capacity table said fits: it priced the prompt's KV 2.6 times higher.
- unsloth's DeepSeek-V4.1-Flash-1017 GGUFs load. Their one shared engram
  table, larger than a GPU buffer, is read from the file, and MXFP8 tables
  are told apart from STQ1_0 weights, which share the same GGUF type id.
- A GGUF with a tensor too large for one GPU buffer now fails with the
  tensor's name instead of a Metal allocation error.
- A Ctrl-C that reached a `gmlx launch --container` session without a
  terminal just as its client exited was lost, and the session kept waiting
  for its other copies.
- `--moe-miss-shed` dropped no experts on Muse Spark, though the load said
  it was on. It now sheds them as on other MoE models.
- `--moe-layer-shed` no longer drops a shed layer's whole MoE output on models
  with no shared expert: Muse Spark keeps the top expert, others run in full.
- `--moe-layer-shed` could stop a request with a concatenate error on models
  such as DeepSeek-V4, GLM-5.2, GLM-5.3-Flash and K2 Horizon.
- With `--stream-experts`, the expert arena came out one prefill ring smaller
  than the memory budget allows when free RAM set its size.
- With `--stream-experts`, batched or speculative decoding of up to 64 tokens
  a step gets the GPU-wired expert arena from its first step.
- With `--stream-experts`, a long prompt on some models stopped
  prefilling and never answered.
- A drafter that `gmlx pull` added to a model already in the config landed
  below the comment of the next model in the file.
- `gmlx pull` said it registered a drafter for a model whose entry kept its
  own `draft_gguf`, and `gmlx sync-models` listed that update on every run.
- A model that `gmlx sync-models` or `gmlx pull` added went in above the first
  model but below its sampling comment and notes, and those comments piled up.
- `gmlx sync-models` left the sampling comment of a model it removed above
  the next model, and dropped that model's own.
- A `gmlx sync-models` that removed the last model under a commented
  `models:` block wrote a config that did not parse.
- A model that `gmlx sync-models` or `gmlx pull` added to an empty
  `models:` block went above the comment lines under it.
- `gmlx run` with `--mmproj` and `--stream-experts` prefilled in smaller
  chunks than a text run, so a long prompt took longer to its first token.
- With `--mmproj`, each reply printed a warning that the model was close to
  the maximum recommended size. It now prints once, and not with
  `--stream-experts`.
- With `--stream-experts`, the decode arena's size could differ by up to 9 GB
  from one load to the next: free memory counted speculative pages twice.
- Qwen3.8-Flash-Next loaded with its `mmproj` failed its first request with
  `There is no Stream(gpu, 1) in current thread`.
- A `GMLX_STREAM_CACHE_GB` that was not a number, or larger than the RAM,
  failed a streamed load.
- `gmlx serve` with a model in memory and a streamed model ran each step on
  the command buffer caps of the model that stepped last.
- An `MLX_MAX_MB_PER_BUFFER` set without `MLX_MAX_OPS_PER_BUFFER` was
  overwritten at each prefill and decode step.
- With `--stream-experts`, `run` and `chat` prefilled on coarse command
  buffers, and `run --mmproj` too. On DeepSeek-V4.1-Flash an 8k prompt left
  about 5 GB of memory free.
- With `--stream-experts`, the coarse command buffers of the load stayed on
  after it with `GMLX_CB_PHASE=0` and in `gmlx distill`, so prompts
  prefilled on them.

## [0.5.1] - 2026-10-18

### Added

- `gmlx pull`, `image generate`, `serve` and the ComfyUI pack run MOSS-Image
  and MOSS-Image Base GGUFs, and their LoRAs.
- The ComfyUI pack runs MOSS-Image without the OpenMOSS plugin, and takes
  `SkipLayerGuidanceDiTSimple` on it to leave blocks out of the negative pass.
- MOSS-Image takes an `upsampler`, on a caption prompt gmlx writes from the
  OpenMOSS prompt-enhancer skill.
- FLUX.3 klein rewrites each prompt with a chat model of your choice before
  encoding it, set as the entry's `upsampler` or by `--upsampler`.
- FLUX.2 klein, Krea 2, Z-Image and Qwen-Image 2.1 take an `upsampler` too,
  and `upsample_prompt` sets your own system prompt for any family.
- `gmlx pull`, `image generate`, `serve` and the ComfyUI pack run FLUX.3 klein
  and FLUX.3 klein Base GGUFs, with edits from up to 10 reference images.
- `gmlx pull`, `image generate`, `serve` and the ComfyUI pack run FLUX.2 klein
  4B and FLUX.2 klein Base 4B GGUFs, with edits from up to 10 reference images.
- `gmlx pull`, `image generate`, `serve` and the ComfyUI pack run FLUX.2 klein
  9B and FLUX.2 klein Base 9B GGUFs, licensed for non-commercial use only.
- `gmlx pull`, `image generate`, `serve` and the ComfyUI pack run FLUX.2 klein
  9B KV GGUFs, which edit from two 1024x1024 references in about half the
  9B's time.
- `context_copy: true` or `GMLX_CONTEXT_COPY=1` drafts from the prompt when the
  output repeats it, which speeds up edits and quotes.
- Muse Spark (GGUF arch `muse-spark`), with reasoning effort intents, tool calls
  and image and audio input through its `--mmproj` companion.
- An image LoRA whose PEFT header sets `use_rslora` loads, scaled as PEFT
  scales it, where it was refused.
- K2 Horizon 7B and K2 Horizon MoVA 36B-A4B (GGUF arch `k2-horizon`), with
  `reasoning-low`, `-medium` and `-high` intents and tool calls.
- NVIDIA Nemotron 3.5 Bolt 74B-A9B, with image input through its `--mmproj`
  companion and its LiLiCorr drafter, which gmlx pairs from the sibling
  `-LiLiCorr-GGUF` repo.
- NVIDIA Nemotron 3.5 Super VL 120B-A12B, with image input through its
  `--mmproj` companion and an MTP drafter from the `mtp-*.gguf` file beside it.
- Nemotron models take `@instruct` to turn thinking off, and
  `@reasoning-medium` for a shorter reasoning pass where the template has one.

### Changed

- A speculative batch wider than the drafter's width cap keeps speculating on
  its oldest requests instead of decoding plain. `GMLX_MTP_MIXED=0` reverts.
- `gmlx serve` with MTP on Qwen3.5 to 3.8 decodes faster when it batches
  several requests.
- Requires mlx-kquant 0.5.2. With it, Nemotron 3.5 Bolt decodes about 1.75
  times as fast, Q8_0 and IQ1 to IQ3 models decode faster, and speculative
  decoding on Qwen3.5 to 3.8 runs faster on NAX GPUs (M5).
- With `--stream-experts`, a prompt that uses most of a layer's experts
  prefills faster. `GMLX_ARENA_SPLIT_MAX_SHARE` tunes the choice.
- `gmlx pull` of an image model reuses a VAE GGUF on disk packed for its
  family from another source, and names it, where it downloaded the VAE again.
- `presence_penalty` and `frequency_penalty` count every generated token, as
  vLLM does, where they counted the last 20 tokens, the prompt's included.
- MTP speculative decoding on Nemotron 3.5 checks each draft in one batched
  forward, as llama.cpp does, and runs faster. Greedy output can now differ
  from plain decoding where two tokens tie.

### Fixed

- Tab completion after `gmlx image generate` and `gmlx image bench` offered
  only files, not the image models of your configuration.
- A large answer relayed into a `gmlx launch --container` session could end
  early when the client read it slowly.
- `gmlx distill gen` stopped with Ctrl-C could leave out a reply that had
  already arrived.
- A chat template with a `{% generation %}` block was refused by
  `--chat-template` as invalid Jinja.
- `--thinking off` was silently ignored on a model with no thinking switch
  when its template has the word thinking in its text. It now warns.
- A Krea 2 GGUF whose stored projector shape is not a list of integers
  crashed the load. It is refused with the reason.
- A GGUF whose NVFP4 weights carry a per-tensor `.scale` gave wrong output,
  as gmlx dropped the scale that llama.cpp applies.
- A dense NVFP4 or MXFP4 projection outside an expert block loads, where it
  was refused.
- A streamed image request refused while it ran, such as one too large for
  memory, got a server error frame where the same request unstreamed got a 400.
- The `gmlx pull` plan of an image model could say its parts fit in stages
  when `image generate` then refused the image, as it counted file bytes alone.
- A DFlash drafter that took speculation back up after a batch shrank within
  the width cap drafted from stale context, so almost no draft was accepted.
- A sampled request whose structured output allowed fewer tokens than its
  `top_k` could return token ids past the vocab when the vocab size is not a
  multiple of 128.
- A sampled request returned random tokens when its `logit_bias` held NaN,
  or an infinite ban on the only token its structured output allowed.
- Long prompts on Qwen3.5 to 3.8 prefill faster on M5-family Macs with
  macOS 26.2 or later, since the prefill chunk no longer shrinks at depth.
- MTP on Qwen3.8-Flash-Next refused to load on a Mac whose GPU buffer limit
  is smaller than the model's per-layer embedding table.
- gpt-oss gave wrong tokens on a Mac it does not fit, and with
  `--stream-experts` or a CPU placement. The batch tests now cover both
  `GMLX_NATIVE_FP` layouts, `wire` and `packed`.
- `gmlx list` names the family of an image entry whose `family` is spelled
  `qwen-image-2.1`, and `list --edit` keeps it, as `/v1/models` does.
- `gmlx rm` keeps a file that another model names through a symlink, where it
  deleted the file as unused.
- With `--stream-experts`, greedy output no longer changes with the arena size
  that free memory allows at load.
- On Muse Glimmer, the thinking budget now applies in `run`, `chat` and
  `serve`, and `response_format` constrains only the final answer.
- `gmlx launch` could miss a SIGTERM or SIGHUP on a busy Mac, so a stop or a
  closed terminal did not end the session until the client exited.
- `gmlx Sigmas` in ComfyUI gave Qwen-Image 2.1 ComfyUI's simple schedule. It
  takes the image's width and height and gives the schedule of that size.
- An image request that failed on an internal error got a 400 and left no
  trace in the log. It gets a 500, and the server logs its trace.

## [0.5.0] - 2026-10-12

### Added

- Chat, Responses and Messages requests take a `tool_parser` field that names
  the tool-call parser, gmlx's own parsers included.
- `server.embeddings` loads Qwen3-Embedding safetensors checkpoints, such as
  `mlx-community/Qwen3-Embedding-0.6B-8bit`.
- `gmlx image generate` makes images from a Z-Image-Turbo GGUF, its Qwen3-4B
  text encoder GGUF and its VAE. `bench` times them and `pack-vae` packs a VAE.
- `gmlx image generate` makes images from a Qwen-Image 2.1 GGUF, its
  Qwen3-VL-8B text encoder GGUF and its VAE, and `--ref PATH` edits from up to
  10 reference images with the encoder's mmproj as `--encoder-mmproj`.
- `gmlx image generate`, `serve` and the ComfyUI pack make images from a
  Krea 2 Turbo GGUF, its Qwen3-VL-4B-Instruct text encoder GGUF and its VAE.
- A Qwen-Image 2.1 GGUF labeled `qwen_image21`, and a Krea 2 GGUF labeled
  `krea-2`, `flux` or `pig`, load as their tensors say.
- `gmlx image generate` fits Qwen-Image 2.1 at 1024x1024 in the memory budget
  of a 16 GB Mac: the text encoder loads, encodes and is released before the
  DiT loads when the parts do not fit together.
- `gmlx image generate --background transparent` writes the alpha channel that
  Qwen-Image 2.1 decodes, as a png or a webp.
- `gmlx image generate` reads `--ref`, `--init-image` and `--mask` images upright
  by their EXIF orientation, so a phone photo is not encoded on its side.
- `gmlx image generate` and `bench` take `--adapter PATH[:STRENGTH]` for a LoRA
  safetensors file in the kohya, diffusers, PEFT or OneTrainer key spelling.
- An image request's `adapters` adds LoRAs for that request, and naming one of
  the model's own adapters sets its strength instead of applying it twice.
- On GPUs with NAX (M5), an image step under `--adapter` takes 1 to 2% less
  time on a Q4_K, Q5_K or Q6_K DiT when mlx-kquant has its low-rank kernel.
- On GPUs with NAX (M5), both image VAEs decode and Qwen-Image 2.1 steps run
  on new mlx-kquant kernels when the installed build has them.
- `gmlx serve` loads the image models of an `image_models` config block beside
  the chat models, and `ps`, `keep` and `unload` name each model's kind.
- `gmlx serve` answers the OpenAI image generations, edits and variations
  routes, with streamed partial images and `url` responses.
- In `gmlx serve`, a chat reply keeps decoding while an image renders, at a
  share of the GPU that `GMLX_IMAGE_CHAT_SHARE` sets.
- `gmlx serve` runs an image model whose text encoder does not fit beside its
  DiT by loading the encoder alone for each new prompt, as `image generate` does.
- `server.image.tensor_cache_mb` and `adapter_cache_mb` set how much each
  served image model keeps of encoded prompts and request LoRAs.
- `/v1/models` lists each image model with its family, variant and `edit`, and
  `/v1/metrics` counts image jobs and times each image and step.
- Qwen-Image 2.1 Turbo GGUFs sample in 8 steps on the model's own schedule,
  instead of the base model's 40.
- `gmlx serve` answers image step routes under `/internal/image-steps/v1`, one
  denoise step per request, for samplers that run elsewhere such as ComfyUI.
- `gmlx image bench --via-steps` runs each step through the step routes and
  records the transport time per step.
- `gmlx pull z-image-turbo`, `qwen-image`, `qwen-image-turbo` or `krea-2-turbo`
  downloads the DiT, text encoder and VAE at the quants for this Mac's memory,
  and registers it.
- Image generation needs an M3 or newer. On an M1 or M2, `gmlx pull` refuses an
  image model before it downloads anything, unless `--force`.
- On an M1 or M2, `GMLX_IMAGE_ALLOW_FP16=1` runs Z-Image-Turbo in float16, with
  images that differ from an M3's, and lets `gmlx pull` take it.
- On a 16 GB Mac, `gmlx pull krea-2-turbo` writes `defaults.size: 512x512`
  into the entry, and `image generate` takes an entry's `defaults.size`.
- An `image_models` entry takes `variant`, and `image generate` and `bench`
  take `--variant`, for a DiT whose weights match no known variant.
- Model discovery and `gmlx sync-models` add an image DiT found with its text
  encoder and VAE, and name the `gmlx pull` that completes a partial set.
- `gmlx list` shows a KIND column and takes `--image`, `--family`, `--edit` and
  `--shared-encoder`, and `gmlx ps --image` shows the resident image models.
- `gmlx rm` removes an image model's files, keeping an encoder another model uses.
- `gmlx doctor` checks that each image model's DiT, encoder and VAE belong together.
- `gmlx launch comfyui` runs ComfyUI with the gmlx node pack pointed at the server.
- The ComfyUI node pack ships with gmlx. `gmlx comfyui install` puts it into
  ComfyUI or Comfy Desktop, and `launch comfyui` does so itself.
- A gmlx upgrade updates the node pack in ComfyUI at the next server start.
- When a ComfyUI update breaks the node pack, its nodes still load, and
  running one names the change and the command that upgrades gmlx.
- `gmlx launch open-webui` turns on image generation with the server's default
  image model, and image edits when that model edits.
- `gmlx image generate` and `bench` take an `image_models` id in place of the files.
- Qwen3-VL GGUFs (architecture `qwen3vl`, such as Qwen3-VL-8B-Instruct) load as
  text models, and read images with their mmproj.
- `GMLX_QWEN35_VISION_FP32=1` loads the vision encoder of a Qwen3.5 or Qwen3.6
  pair in float32, which makes its image features more exact.
- `gmlx run`, `chat` and `serve` take llama.cpp's rope scaling flags, such as
  `--rope-scaling yarn --rope-scale 4`, and a `rope_scaling` model key, to run a
  model past its trained context. See [Long context](docs/long-context.md).

### Changed

- Batched decode of GLM-5.3-Flash and DeepSeek-V4 runs slightly faster.
- Requires mlx 0.32.3 and mlx-kquant 0.5.0, and no longer requires mlx-vlm,
  mlx-lm or OpenCV.
- Video input and DeepSeek-VL image input need the new `video` extra.
- `/v1/chat/completions` merges all system messages into one leading system
  message, as mlx-vlm 0.7.3 does. Developer messages stay where they were sent.
- In `gmlx run` and `gmlx chat`, a Gemma-4 12B or DeepSeek-V4-Flash-Vision-Exp
  image prompt prefills in chunks that keep each image whole, not in one pass.
- In `gmlx serve`, a Gemma-4 12B image prompt prefills in chunks that keep each
  image whole, not in one pass.
- In `gmlx serve`, a turn that adds an image reuses the cached earlier turns on
  Gemma-4 and on the qwen35 and qwen35moe architectures.
- On an M1 or M2, `gmlx distill --cpu` and a Python load on the CPU default
  device run the model in float16, as the GPU does, not bfloat16.
- gmlx runs its own copies of mlx-vlm 0.7.3 and mlx-lm 0.31.3 and no longer
  patches an installed mlx-vlm or mlx-lm in the same process.
- `/v1/embeddings` runs its encoders on gmlx's own code, and gmlx no longer
  installs mlx-embeddings.
- BGE-M3 and Arctic-Embed pool the first token, as their upstream
  sentence-transformers configs set. Re-embed an index from an earlier gmlx.
- A BERT or XLM-RoBERTa checkpoint without a pooling config takes the mean, or
  the first token for BGE v1, v1.5 and both mxbai-embed large models.
- A cached `server.embeddings` encoder whose files and name leave its pooling
  open fetches its model card at the cached commit, until the Hub answers.
- EmbeddingGemma attends within its sliding window on inputs over 257 tokens,
  as the reference model does, so the vectors of those inputs change.
- EmbeddingGemma scales its token embeddings as the reference model does, not
  by 27, so every vector from a quantized checkpoint or the GGUF changes.
- EmbeddingGemma no longer runs in float16, which its model card rules out: it
  runs in bfloat16, or in float32 on an M1 or M2 or with `--dtype float16`.
- `server.embeddings` refuses a chat model GGUF or an encoder GGUF it cannot
  run, and a Gemma 3 or Qwen3 chat checkpoint of an embedder's model type.
- On GPUs with NAX (M5), a LoRA adapter layer on a K-quant model picks its path
  by rank and row count. `GMLX_LORA_EPILOGUE=always` keeps the earlier path.
- With such an adapter, time to first token drops, most at rank 32 and above,
  and greedy output can differ from earlier releases where the path changes.
- MTP decode at long context no longer copies the draft head's KV cache every
  round: at 128K a round peaks about 0.5 GB lower and runs 2 to 6 percent faster.
- `gmlx distill cache --resume` refuses a run that an earlier gmlx started on a
  teacher GGUF with rope scaling in its header, whose logits have changed.

### Removed

- `install_gguf_bridge` no longer patches a stock `mlx_lm.server`, so that server
  loads no GGUF file. `python -m gmlx.serve.bridge_lm` runs the patched server.
- `GMLX_QSDPA_MASK_FIX=0` no longer turns off the fix for concurrent `kv_bits`
  requests on grouped-query models. The fix is always on.
- `GMLX_QSDPA_MASK_FIX=0` no longer turns off the fused `kv_bits` prefill and
  decode paths. `GMLX_KV8_PREFILL_FLASH=0` and `GMLX_QSDPA_KQ=0` still do.
- `GMLX_QKV_PACK_FIX=0` no longer turns off the fix for `kv_bits` 3, 5 or 6
  requests failing in `gmlx serve`. The fix is always on.
- `server.embeddings` no longer loads lfm2, siglip, colqwen2_5, qwen3_vl or
  colidefics3 checkpoints, and `/v1/embeddings` answers 501 with the reason.
- `GMLX_GEMMA_OWNED=0`, `GMLX_G4_NOSYNC=0` and `GMLX_G4_SOFTCAP_F32=0` no longer
  switch Gemma 4 back to mlx-vlm's model code. gmlx's own runs on every route.
- `GMLX_QWEN_OWNED=0` no longer builds Qwen3.5 and 3.6 speculative targets
  without gmlx's own forward. It runs on every such load.

### Fixed

- A `gmlx launch` client that opened many connections at once could get 503
  from the server on a busy Mac; it now waits its turn at the relay.
- `--stream-experts` and `stream: experts` loaded a model that fits into
  memory instead of streaming it; they now stream its experts and tables.
- `gmlx sync-models` kept a `stream: experts` key from an earlier scan after
  the model came to fit in memory; it now drops it.
- Discovery wrote `stream: experts` for a model over the memory budget by file
  size but under it by its weights; it now compares the weights the load keeps.
- `gmlx serve` exited at startup when its config named a speech service whose
  extra is missing; it now warns and starts without that service.
- `gmlx run` and `gmlx chat` kept every freed MLX buffer, so a deep prompt
  grew memory use with depth; they now cap the buffer cache as `serve` does.
- `gmlx run` and `gmlx chat` with MTP held the logits of the last prompt chunk,
  up to about 1 GB, until the reply ended.
- GLM-5.3-Flash mmproj files with llama.cpp's `glm5v` projector load instead
  of failing as unsupported, with the vision SwiGLU clamp read from the file.
- A Gemma 3 4B or larger GGUF ran its full attention layers without the linear
  rope factor 8 in its header, so its output differed from llama.cpp's.
- A qwen2moe, qwen3moe or glm4moe GGUF with YaRN in its header ran with a plain
  rope, and its output drifted from llama.cpp's at every position.
- A GGUF with YaRN in its header and no original context, such as a qwen3 one,
  placed the YaRN ramp at 4096 tokens rather than at its trained context.
- A mistral3 GGUF with a rope scaling factor under a linear or missing type ran
  as YaRN.
- A llava or pixtral GGUF with YaRN in its header refused to load.
- A deepseek4 config whose YaRN block lacked a factor or an original context
  refused to build.
- A DFlash or DSpark drafter with YaRN in its header, such as the Kimi K3 DSpark
  one, placed the YaRN ramp at 4096 tokens rather than at its original context.
- `gmlx launch` output sent to a file or a pipe keeps the summary it prints
  before the client starts.
- `gmlx pull`, `init` and `sync-models` reload a server started with
  `--foreground` at the config's address, or say why it did not reload.
- On the CPU default device, a Qwen3.5 or 3.6 GGUF loaded with its mmproj
  gave wrong text after a prompt of more than one token.
- An MLX-format Qwen3.5 or Qwen3-Next checkpoint gave wrong text in a process
  that had loaded a Qwen3.5 or 3.6 GGUF. A Qwen3-Next GGUF was refused there.
- A quantized EmbeddingGemma safetensors checkpoint gave wrong vectors for a
  text shorter than the longest one in the same `/v1/embeddings` request.
- The EmbeddingGemma GGUF embedded up to 8192 tokens of an input, past its
  2048-token context. It now cuts at 2048 and keeps the closing EOS.
- A GGUF embedder that sets mean or first-token pooling, as KaLM-Embedding
  does, gave its last token's vector. One that sets rank pooling gets a 501.
- A GGUF embedder that sets `attention.causal` to false, as Nemotron-3-Embed
  does, ran with the causal mask. Where gmlx needs the mask, it gets a 501.
- An EmbeddingGemma-architecture GGUF that pools the last token, such as
  KaLM-Embedding-Gemma3, was mean-pooled. It now gets a 501.
- Concurrent MTP requests on a Qwen3.5, 3.6 or 3.8 model could decode wrong
  tokens after a round in which they accepted different numbers of drafts.
- A Qwen3.5, 3.6 or 3.8 image request could fail or answer wrongly when it
  reused a cached prompt prefix, or when MTP prefilled it in several chunks.
- With MTP, a request could reuse the cached prefix of an earlier request that
  had the same tokens but another image or LoRA adapter, and answer for that one.
- A Gemma-4 request whose images differ in size could reuse the cached prefix of
  a request with other images of the same sizes, and answer about those images.
- A Kimi K2.5, DeepSeek-V4 or V4.1 image request could reuse the cached prefix
  of a request whose image had the same pixels in another shape.
- On `/v1/chat/completions`, an image sent in an earlier turn reached the model
  in the latest user message, and a new turn could not reuse the earlier turns.
- On `/v1/messages`, an image sent in an earlier turn reached the model in the
  latest user message, and a new turn could not reuse the earlier turns.
- In a chat, Responses or Messages request, a message's images reached the model
  ahead of its text (after it on Kimi K2.5), whatever order the client used.
- On `/v1/messages`, text sent beside a tool result reached the model ahead of
  the result, and a Gemma-4 model did not see the result at all.
- On `/v1/messages`, a tool result image failed the request on DeepSeek-V4 and
  on other models could reach it twice, in another turn or as a Python list.
- On `/v1/chat/completions`, `/v1/responses` and `/v1/messages`, a Mistral model
  failed a request whose user text or image came right after a tool result.
- A Gemma-4 model loaded with its mmproj, a Gemma-4 12B, DiffusionGemma and an
  MLX-format Gemma-4 read the system or developer message as a Python list.
- An image prompt, and a prompt in `gmlx chat`, started with two BOS tokens
  when the chat template wrote one and the tokenizer added another, as on
  Gemma-4, Llama-3, Mistral and Pixtral models.
- `gmlx chat` left out the BOS token that `gmlx run` and `gmlx serve` add when
  the tokenizer adds one and the chat template does not write it.
- The usage `cached_tokens` and the "Prefill completed" log line showed 0 when a
  request reused a prefix from the checkpoint tier or the MTP prefix cache.
- With a decode batch wider than 8 and the prefix cache on, a request sharing a
  prefill batch with a much longer one could start its reply with a wrong token.
- A DeepSeek-V4 or V4.1 vision model loaded with its mmproj failed on a system
  message, or read the system prompt and earlier replies as raw lists.
- `POST /v1/estimate` and `"dry_run": true` failed or left out the developer
  text when the template had no developer role.
- A Gemma-4 12B image request with the prefix cache on could answer wrongly,
  whether or not it reused a cached prefix.
- A Gemma-4 12B image request served with MTP (`--draft-gguf`) could answer
  wrongly when the prompt was longer than one prefill step.
- A Gemma-4 12B request holding both an image and audio could answer wrongly,
  and answered differently with MTP than without it.
- With `--kv-bits`, MTP and the prefix cache on, a request that reused a
  cached prefix could fail when it joined a batch that was already decoding.
- Concurrent requests on a Gemma-4 model that shared a prompt prefix of 1024
  or more tokens could decode wrong tokens.
- Concurrent MTP requests on a Gemma-4 or DeepSeek-V4 model could decode wrong
  tokens in a short request batched with one longer than the sliding window.
- MTP on a DeepSeek-V4 model could decode wrong tokens after a concurrent
  request finished, once the remaining request passed the sliding window.
- In a server that had loaded a DeepSeek-V4 model, MTP on a Gemma-4 model
  could decode wrong tokens once a request passed the sliding window.
- With Gemma-4 MTP, a request past the sliding window could decode wrong tokens
  once another joined its batch or its thinking budget or Ctrl-T ended thinking.
- With MTP on a Gemma-4, DeepSeek-V4 or other sliding-window model, a request
  reusing a cached prompt one or two tokens shorter could decode wrong tokens.
- A Gemma-4 12B image request could answer wrongly, because image tokens
  attended to later image tokens on the full-attention layers.
- A Gemma-4 26B-A4B or 31B image request could answer wrongly, because each
  image token saw only the image tokens before it.
- On a request without tools, a reply holding tool-call text left less of the
  conversation in the prefix cache for the next turn.
- A model whose load failed after its weights were read, as when its
  `--kv-bits` setting was refused, stayed in memory.
- A Gemma-4 model loaded with `--hf-source` ran on random weights and answered
  with nonsense.
- A Qwen3.5 or Qwen3.6 model loaded with `--hf-source` answered wrongly, and
  Qwen3.6-35B-A3B failed at its first token.
- With `--hf-source`, a Gemma-4 12B, Gemma-3 4B to 27B, Mistral-Small-3.1,
  Ministral-3 or Qwen3-VL-MoE model failed to load.
- A GGUF load that left model weights without a tensor ran with random values
  in them. It now stops and names the weights it could not fill.
- In Python, `generate` raised KeyError `max_recommended_working_set_size`
  when the program had made the CPU the MLX default device.
- `gmlx distill --cpu` failed to load a model with a table past the Metal
  buffer ceiling.
- `gmlx run` and `gmlx chat` with MTP copied the whole KV cache for every
  prompt chunk, so memory use during a deep prefill ran gigabytes high.

## [0.4.24] - 2026-10-10

### Fixed

- GLM-5.3-Flash GGUFs whose architecture is llama.cpp's `glm5-next` load
  instead of failing as an unsupported architecture. `glm5next` files still load.
- GLM-5.3-Flash and DeepSeek-V4 decode coherent text on an M5 Ultra instead
  of garbage. Requires mlx-kquant 0.4.18.

## [0.4.23] - 2026-10-07

### Changed

- `qwen4exp` decode and MTP verify run faster on GGUFs that keep the
  stream mixer weights at BF16 or F16, such as the ISTA-DASLab GSQ-RCO
  quants. `GMLX_Q4_HC_FLOAT_KERN=0` restores the previous path.
- MTP verify of 2 or 3 tokens runs faster on MoE GGUFs whose shared expert
  has its own codecs. Requires mlx-kquant 0.4.17.

## [0.4.22] - 2026-10-07

### Added

- GGUFs with `Q2_0` tensors load, such as the ISTA-DASLab GSQ-RCO quants of
  Qwen3.8-Flash-Next. Requires mlx-kquant 0.4.16.
- `GMLX_DECODE_LAYER_PROFILE` works on `qwen4exp`. Level 1 prints the time
  per token of each layer part at exit, and level 2 splits attention into
  its steps.

### Changed

- `qwen4exp` decode runs faster on GGUFs that give the shared expert its
  own codecs, such as the ISTA-DASLab GSQ-RCO quants.
  `GMLX_FUSED_MOE_ROUTER=0` and `GMLX_FUSED_MOE_SHEXP_SPLIT=0` restore the
  previous path.

### Fixed

- `qwen4exp` decode keeps its speed as the context grows. It fell to about
  half at 262K tokens, and further on a model that leaves little free
  memory, because each token copied the whole KV cache.

## [0.4.21] - 2026-10-06

### Fixed

- The server with affine `--kv-bits` stores prompt cache blocks, so a later
  prompt reuses the part it shares. It stored none, and each batched prefill
  logged `APC harvest failed`.

## [0.4.20] - 2026-10-04

### Added

- `gmlx launch <name>` runs a custom agent of your own from `launch.agents`
  in an Apple container, with the server's address, key and model in
  environment variables. `runtime: python` installs the agent's
  dependencies with uv when the session starts, and `web_port` opens its
  web app in the browser.
- `gmlx launch <client> -- ARGS` passes the arguments after `--` to the
  client.
- `gmlx launch <name> --detach` runs the container session of Open WebUI, a
  dsh web profile or a custom agent in the background, `--stop` ends a
  project's session, and `gmlx launch --list` lists the running sessions,
  which `gmlx status` names too.
- `gmlx launch <client> --container` runs the client in an Apple container
  that sees only the folders you share, with a private home for each
  project, named volumes and forwarded Mac ports. A pasted Mac file path
  places the file in the private home, and each press of the image paste key
  lets the client read one image from the Mac clipboard. A second launch of
  the same client in the same project joins the running session, and
  `gmlx doctor` reports the container service and its disk use.
- A client in container mode reaches a local server through a socket of its
  own, which serves only the API routes and the served assistants that
  `launch.container.clients.<client>.assistants` lists. The client's
  configuration never holds the server's API key.
- `gmlx launch <client> --seed-instructions` copies the client's global
  instruction, skill and command files into its private home in a
  container.

### Changed

- The `gmlx init` wizard turns on the on-disk prompt cache unless you
  answer no.
- `--kv-bits` without `--kv-quant-scheme` picks the scheme for each model,
  kvarn on recurrent and sliding-window models and affine elsewhere, and
  prints its pick. `--kv-quant-scheme uniform` keeps affine on every model.
- gmlx requires mlx-lm below 0.32 until that release is qualified.
- gmlx no longer reads `./gmlx.yaml` from the current directory, since a
  file there can name commands the server runs. When that file exists and
  no user-level config does, commands say to move it to
  `~/.config/gmlx/gmlx.yaml`.
- The server takes images, audio and video in a request only as inline
  `data:` URIs or as files in its media folder, `~/.cache/gmlx/media`, and
  refuses other file paths and URLs without opening them.
  `server.media_urls` lets it fetch http(s) URLs again, from public
  addresses only.
- The server answers 413 to a request body over 64 MiB, or to an audio
  upload over 1 GiB, and refuses an inline image, audio clip or video that
  decodes to more than 32 MiB.
- The server answers 400, before it decodes anything, to a request with
  more than 64 images, audio clips and videos, more than 268,435,456 pixels
  of images and video frames, or an audio clip that decodes to more than
  134,217,728 samples, which is 2 hours 19 minutes of 16 kHz mono. It
  decodes the media of one request at a time.
- An image in a request must be a PNG, JPEG, WebP, GIF, BMP or TIFF image
  of at most 67,108,864 pixels. The speech route refuses a `voice` that is
  not a voice name, such as a file path, and a route that takes JSON
  refuses a form body.
- The image routes refuse `output_path`, `output_dir`,
  `prompt_expansion_model` and a `response_format` of `path`, so images come
  back only as `b64_json`.
- The server refuses requests from browser extensions and from web pages
  served from an address other than loopback unless the new
  `server.cors_origins` lists their origin, or `chrome-extension://*`,
  `moz-extension://*` or `safari-web-extension://*` for every extension of
  one browser. It refuses pages opened from a file, and desktop apps built
  on Electron, Tauri or VS Code webviews are not affected.
- The speech, embeddings and rerank routes answer both with and without
  `/v1`, and a route of a service that is not configured answers 404 with a
  message that names its config key.
- A Sesame speech model set as a local folder in `server.tts` no longer
  speaks the preset voices. Set `server.tts` to its Hugging Face repo id.
- A `chat_template_kwargs` key in a profile or override that names a
  parameter of the template call, such as `max_pixels` or `tools`, is
  dropped with a warning when the config loads.
- `gmlx restart` and the menu bar's Restart server load the config before
  they stop the server, and leave it running with the reason when the config
  or a model file is missing, or the config does not load.
- `gmlx launch` exits 69 when something it needs is missing, 75 when
  something is busy, and 78 when the config does not load, as the CLI
  reference lists. `gmlx chat` and `gmlx talk` use the same codes when they
  start a server.
- `gmlx launch` prints the Claude Code prompt-cache note and the hermes
  context note only when they apply, and `gmlx launch <client> --help` ends
  with the client's install command.
- `gmlx launch` no longer accepts an abbreviated flag, so
  `gmlx launch pi --mod X` exits 2. Write each flag in full, such as
  `--model`.
- gmlx looks for ffmpeg, ffprobe and the commands of MCP tool servers on
  the `PATH` without its empty or relative entries, which name the current
  folder, and a tool server gets that `PATH`. The server log names the
  ffmpeg and ffprobe that it runs and each `PATH` entry that it skips, and
  `gmlx doctor` warns when a skipped entry holds an ffmpeg.
- When the config is a link into a folder that gmlx cannot write, such as
  one that home-manager manages, `gmlx init`, `gmlx rm` and
  `gmlx sync-models` stop before they change anything. `gmlx pull` warns,
  the menu bar's Edit config does not save, and the message names the file
  that the link leads to.

### Fixed

- `--kv-bits` on gpt-oss keeps an fp16 cache and says why, where `run`
  exited and the server failed every request, since no quantized attention
  reads its sinks.
- A config reload turns `server.stt`, `server.tts`, `server.embeddings` and
  `server.rerank` on, off or to another model. A service used to keep its
  start-time state until `gmlx restart`.
- A reload of a server started with `--no-family-defaults` keeps the family
  defaults off.
- With affine KV quantization, a GDN hybrid or sliding-window model logs once
  that it caches no prompts, and points to kvarn. It used to try to cache
  every request and then warn about zero checkpoint stores.
- `/v1/audio/voices` names a default voice only when the model has it. For
  qwen3-tts it used to report the Kokoro voice `af_heart`.
- `gmlx chat --server` names `--server`, not `--assistant`, when it refuses
  an attachment or `/thinking-budget`.
- Memory warnings in `gmlx chat` and the server start with `[chat]` and
  `[server]`. They used to start with `[talk]`.
- The `gmlx serve --stream-experts` help no longer compares its speed with
  `--stream-cpu`, a comparison that no longer holds.
- `response_format` and Anthropic `output_config` structured output work on
  models with MTP speculative decoding. These requests used to fail with
  "Structured response_format is not supported with speculative decoding".
- XTC, `logit_bias` and the repetition, presence and frequency penalties
  work on models with MTP speculative decoding. The penalties and the bias
  used to apply to the first token only, and XTC failed the request.
- `gmlx run` and `gmlx chat` apply `--logit-bias`, the penalties and XTC
  with speculative decoding, instead of dropping them with a warning. The
  first token of a speculative reply now honors `--top-p`.
- The server's decode progress log line reports the rate since the previous
  progress line. On speculative models it used to swing between impossible
  values.
- Muse Glimmer with `--mmproj` answers image requests and keeps its DFlash
  drafter. gmlx now loads its own model class even when the installed mlx-lm
  or mlx-vlm ships one of the same name.
- `gmlx serve` and `gmlx run --mmproj` send one BOS token when the chat
  template already opens with BOS, as `gmlx run` does.
- Tool servers in `assistant.mcp` work again on a new install, because
  gmlx now asks for an `mcp` release before 2.0. With 2.0, a `url` server
  did not connect, and a command server gave the model its tools without
  their parameters and returned tool errors as normal results. An install
  that still has mcp 2 gets no tools and a warning with the install
  command, and `gmlx doctor` fails its extras check for a config with tool
  servers or assistants.
- `gmlx launch hermes` works with hermes 0.19, which reads only its own
  `config.yaml`. Launch merges the gmlx provider into that file after a
  backup, and refuses `--config-path` for hermes.
- `gmlx launch` finds the API key of a server started with
  `gmlx serve --config FILE`, and its missing-key message names the client.
- `gmlx launch` with a server that has no models says to download one with
  `gmlx pull`, instead of waiting forever or saying the port is in use.
- A client that is not installed stops `gmlx launch` before it starts the
  server, and the message gives the install command and the `--container`
  route.
- `gmlx launch claude-code` sets `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to the
  model's context window, so Claude Code compacts a conversation before it
  outgrows a local model. A whole number of your own up to that window
  stays.
- `gmlx restart` and the menu bar find the `./gmlx.yaml` that a 0.4.19
  server started from, so restart no longer stops that server and fails.
- A login item or menu bar autostart set up from a folder with
  `./gmlx.yaml` names that file by a relative path and fails at every login.
  `gmlx service install` refuses such a path, `gmlx doctor` warns about one,
  the menu bar says why the server did not start, and a headless item stops
  instead of starting again every 10 seconds.
- A server that gmlx starts in the background runs in its config file's
  folder, so a relative path in the config no longer resolves in the folder
  you started it from.
- `gmlx logs` shows the start-up lines of a background server as soon as
  the server prints them.
- `gmlx init` accepts a models folder that does not exist yet, and the
  first-run help line and the `init` next step include `gmlx pull`. The
  `# No models found` comment goes away when the first model is added.
- A request refused for a bad sampling or template setting gets a message
  that no longer starts with "400:".
- A request whose model fails to load gets that load error. Before, the
  server sometimes answered 500 with an error about a missing `requests`
  attribute.
- The Anthropic Messages routes answer a model the server does not serve
  with a 404 `not_found_error`, as the OpenAI routes do. Before,
  `/v1/messages` answered 500.
- A Sesame speech model, such as `mlx-community/csm-1b`, reads its preset
  voices from its own repository, so they no longer need access to the
  gated `sesame/csm-1b` repository. A voice that it cannot speak, such as
  `read_speech_a`, gets a 400 that lists the voices it can, instead of 500.
- A chat request that the model's chat template rejects, such as one with
  an audio part for a model that takes no audio, gets a 400 with the
  template's message instead of 500.
- `gmlx serve` raises its soft limit on open files to 10240, or to the hard
  limit when that is lower, so many client connections no longer use up the
  256 that macOS gives a program started from Terminal. It warns when the
  limit stays below 3000.
- A web page whose origin the server allows reads the message of a refused
  request, such as a 401 for a missing key, instead of a CORS error.
- `gmlx launch` works with a server on `::` or another IPv6 address, and
  its lines and those of `gmlx doctor` show such an address in brackets.
  `--config-only` quotes each value in the command it prints, so the
  command runs as printed.
- Bash and zsh complete the models of a quoted `--config` path, and bash
  keeps a model id or file name with a space or parentheses as one word,
  also after a typed backslash or quote. Write a script that you saved to a
  file again with `gmlx completion bash` or `gmlx completion zsh` to get
  these fixes.
- The menu bar's Restart server no longer stops the menu bar and leaves the
  server down when a background server start opened the bar.
- The menu bar's Edit config no longer saves over a config that it could
  not read, such as a file that is not UTF-8 text, and it names the cause.
- `gmlx doctor` reports a headless server by whether it answers, not as a
  stale runfile.
- A second `gmlx serve` on the port of a running background server no
  longer marks that server's code as current, so `gmlx status` still says
  when its source changed on disk.
- A chat request with `"dry_run": true` that names a served assistant and
  sends no `tools` gets a 400 that names the assistant's model to estimate,
  instead of running the assistant's turn and its tools.
- A server that a login item starts finds ffmpeg, and tool server programs
  such as `npx` and `node`, in `/opt/homebrew/bin`, which the `PATH` of the
  login item leaves out.

### Removed

- A bare `gmlx serve` with no config no longer serves the GGUF files of the
  current folder, and says to run `gmlx init` instead. A login item or menu
  bar autostart set up for such a server fails until a config exists, and
  `gmlx doctor` warns about one.
- `gmlx init` no longer offers to write the config into the current folder.
- The server no longer serves mlx-vlm's `/v1/realtime` WebSocket route,
  which skipped the API key check.
- The server no longer serves mlx-vlm's `/v1/settings` route, which could
  point the prompt cache and the drafter at any folder, or its own
  transcription routes, which decoded an upload with ffmpeg before any
  check.

### Security

- A request's `chat_template_kwargs` must be an object, and can no longer
  replace the model's chat template or set another parameter of the
  template call. Such a request gets a 400, so the server never renders
  Jinja that a client sends.
- A server, menu bar or extra install that gmlx starts no longer imports a
  `gmlx` or `pip` package from the current folder in place of the installed
  one. The processes gmlx starts also drop the empty and relative entries of
  `PYTHONPATH`, which put the current folder on the import path.
- `gmlx launch` creates a configuration file with mode 600 and keeps the
  mode of each file it rewrites, so a file that holds a key stays private.
  It writes through a symbolic link that stays inside your home folder
  instead of replacing it, and refuses a link that leads outside.
- A server on a loopback address refuses a request whose address it cannot
  read, and one that reaches it from another address through a redirect,
  such as the one a localhost domain of Apple container adds. It also no
  longer takes a client's address from `X-Forwarded-For`.
- `gmlx launch open-webui` runs Open WebUI on `127.0.0.1` only and sets its
  `CORS_ALLOW_ORIGIN` to its own address, so other computers cannot reach it
  and other web pages cannot read its answers. Pass `-- --host 0.0.0.0` to
  listen on every address, and export `CORS_ALLOW_ORIGIN` for another
  address, such as that of a reverse proxy.
- `gmlx init`, `gmlx pull`, `gmlx sync-models` and `gmlx rm` keep the mode
  of the config file, and `gmlx init` gives a new config mode 600. These
  commands and the menu bar's Edit config write into the file that a config
  link leads to, instead of replacing the link with a plain file.
- When you press Tab, bash completion no longer runs a command, such as
  `$(...)`, that a model id, alias or assistant name in the config holds.
  Completion leaves out such a name, so a script from 0.4.19 that you saved
  to a file is safe too.
- The menu bar, `gmlx service` and the server run `launchctl`, `ps`,
  `sysctl`, `vm_stat`, `codesign`, `open`, `pgrep` and `pbcopy` by their
  full paths, never through `PATH`.


## [0.4.19] - 2026-09-27

### Added

- `gmlx --help` ends with the address of the docs site.
- A docs page shared as a link previews with its title, its opening
  sentences and the gmlx card.
- Qwen3.8-Flash-Next drafts with the llama.cpp `mtp-*.gguf` MTP files, such
  as those in the `MTP` folder of the unsloth repo.
- The loader looks for a companion drafter in an `MTP` folder inside or
  beside the model's folder, as well as beside the model.
- `/v1/systemone` and `gmlx systemone` answer on OpenJev and any other text
  model with OpenJev's letter readout, and `POST /v1/prewarm` reads a
  decision state ahead of its questions.

### Changed

- The prompt cache stores and restores checkpoints of models with
  recurrent layers faster.
- `/v1/systemone` reports the official Jev confidence for choice and score
  answers in place of the chosen probability. `think_threshold` still
  compares the chosen probability, which `diagnostics.think_auto` now names
  `chosen_probability`.
- The README links each page to the docs site instead of the Markdown file
  on GitHub, and the Homebrew formula names the site as its homepage.
- `gmlx run` and `gmlx chat` turn speculation on by themselves when they
  find the companion drafter of a Qwen3.8-Flash-Next or Muse Glimmer model,
  as they already did for DeepSeek-V4.
- Requires mlx-kquant 0.4.15. With it, gemma-4 31B and 26B-A4B decode
  faster, and so does plain decode of `Q6_K` models under sustained load.
- Gemma-4 decodes faster on NAX GPUs (M5) beyond a few thousand tokens of
  context. `GMLX_GQA_SDPA_NAX512=0` opts out.

### Fixed

- `--kv-bits` keeps an fp16 cache on Kimi K3, whose attention cannot read a
  quantized one. The server quantized its attention layers and failed at the
  first token, and `run` and `chat` did the same on Kimi K2 and K3.
- GLM-5.3 runs with `--kv-bits`. A quantized cache failed at the first
  token in its attention layers.
- `gmlx launch` sends the config's `server.api_key` to a keyed server that
  is already running. Before, only a server that `launch` started got the
  key, and a running one refused the launch.
- `gmlx validate` reports a Hadamard-folded file as not loadable when the
  loader cannot run its fold version or architecture.
- `gmlx talk` refuses a speech speed outside 0.25 to 4 from `--speed`,
  `/speed` or `talk.speed`. The server refused to speak at such a speed.
- `/thinking-budget` in `gmlx chat` no longer warns that MTP replies ignore
  it, since they honor it.
- `gmlx init` no longer offers to install the `[embeddings]` extra, which
  installs nothing.
- Help text: `/help` in `gmlx chat` lists `/thinking adaptive`, `serve
  --tts` lists the `qwen3-tts-small` alias, and `gmlx talk` names the
  command to run when the server has no default model.

## [0.4.18] - 2026-09-26

### Added

- `POST /v1/systemone` answers a fixed set of questions about a state with a
  served DiffusionGemma model, in the Jev decision API shapes.
- `think: "auto"` on `/v1/systemone` writes a thought only when an answer is
  unsure.
- `gmlx systemone` sends a decision request to a server or answers it
  offline, and `server.systemone` holds the route's settings.
- The docs are published at https://asher.github.io/gmlx/ with navigation
  and search, rebuilt from each release.
- `--no-gpu-keepwarm` and `server.gpu_keepwarm: false` turn GPU keep-warm
  off. The flag could only turn it on, which it already was by default.
- The server logs the block and exact prompt-cache tiers at load, as it
  already did for the checkpoint tier.
- `gmlx doctor` prints the macOS version and warns when it is older than
  26.2, the version that mlx-kquant's kernels need.

### Changed

- A server request that sets no output cap runs until the model stops or its
  context fills, as `gmlx run` does, instead of stopping at 2048 tokens.
  `gmlx serve --max-tokens` and a profile's `max_tokens` still set a cap.
- The package and Homebrew license metadata declare Apache-2.0 beside
  BUSL-1.1 and MIT, since gmlx ships Apache-2.0 files from omlx, misaki and
  vLLM.
- `gmlx distill train` refuses a view aligned before this release when the
  student is a gemma-4 or gemma-1.1 GGUF, since its stop ids changed. Run
  `gmlx distill align` again.
- Requires mlx-kquant 0.4.14. On GPUs with NAX (M5), its kernels speed up
  speculative decoding on `Q4_0`, `Q8_0`, `Q2_K` to `Q6_K`, `PQ2_0` and
  `PTQ1_0` targets, and batched decode on every codec.
- DFlash 2 decoding runs faster on targets with a float output head, such as
  Q8_K_XL Qwen3.8-27B. `GMLX_DRAFT_HEAD=f16` restores the previous head.
- `gmlx run`, `chat` and `bench` with MTP or a DFlash 2 drafter decode
  faster, on the command-buffer settings `gmlx serve` already decoded with.
- A single `gmlx serve` request with MTP or a DFlash 2 drafter spends less
  time between speculative rounds.
- Speculative decoding on Qwen3.x targets verifies faster, most of all with
  DFlash 2 drafters and on models with 2 KV heads such as Qwen3.6-35B-A3B.
- MTP on Qwen3.5-9B, and other models with 16 query heads and 4 KV heads,
  runs faster at long context when it verifies 3 or 4 tokens.
- Speculative decoding on Gemma-4 with its assistant drafter runs faster at
  long context, by 19% on E2B and 5% on 31B with a 30k-token prompt.
- Gemma-4 E2B and 12B decode faster at long context, by 2% on E2B with a
  30k-token prompt.
- `gmlx init` writes only the settings you chose and the model entries,
  under a header that links the configuration reference, instead of every
  option as a commented example.
- Only a pinned model is held for the life of the server. The default or
  sole model of a config still loads at start, but it now unloads after its
  idle timeout or under memory pressure like any other model.
- Every pinned model loads at start, in file order, instead of only the
  first one.
- The server quantizes the KV cache from the first token by default, as
  `gmlx run` and `gmlx chat` do. A single request kept an fp16 cache up to
  5000 tokens unless `quantized_kv_start` was set.
- `gmlx chat` with `--base-url`, `--host`, `--port`, `--api-key` or
  `--no-start` runs as a server client, as `--server` does, instead of
  refusing the flag.

### Fixed

- With `--mmproj` and `--kv-quant-scheme kvarn`, `run` and `chat` keep the
  KV cache in fp16, as their warning says. An explicit `--kv-bits` built an
  affine cache instead.
- `gmlx init -i` pre-fills the wizard from every flag it is given, such as
  `--with-stt`, `--disk-cache` and `--idle-ttl`. It used only the output
  file, the port and the first models folder.
- A server started without a config file ignores `SIGHUP` with a log line.
  The signal stopped it.
- `gmlx doctor` checks the MCP servers in `assistant.mcp`, which
  `gmlx chat --assistant` always uses. It skipped them unless talk or an
  alias used them.
- `gmlx launch open-webui` keeps an `AUDIO_TTS_VOICE` that you export
  instead of replacing it with the Kokoro default.
- The default prompt-cache disk folder follows `XDG_CACHE_HOME`, like the
  other gmlx caches.
- `cache.disk.namespace` now names the disk-tier namespace. The model path
  always took its place, so the key had no effect.
- The server applies `stream_fast_disk` and `gmlx serve --stream-fast-disk`
  to the decode feeder. Only `run` and `chat` applied them.
- A chat theme with a new name under `themes` no longer crashes the markdown
  renderer, and a theme that shadows a built-in renders with its own colors.
- The `ptk_toolbar` theme key now colors the chat toolbar. It was never
  applied.
- `gmlx serve`, `gmlx run` and `gmlx chat` serve the models that a config's
  `discover` block finds. Only `gmlx list` and `gmlx rm` saw them, so a
  request for a discovered id failed.
- The install docs state macOS 26.2 as the minimum for every install route.
  They described a build from source for older macOS, which the Metal
  kernels do not support.
- The `--draft-block-size` help and docs called N the drafted tokens. A round
  drafts N-1, so llama-server's `--spec-draft-n-max M` matches N = M+1.
- DiffusionGemma prompts on `gmlx run` and on the server started with two BOS
  tokens, one from the chat template and one from the tokenizer. They now
  start with one.
- gemma-4 GGUFs did not stop on `<|tool_response>` after a tool call, and
  some did not stop on `<eos>`, so a reply could run past its end.
- gemma-1.1 GGUFs that type `<end_of_turn>` as text did not stop on it, so a
  reply could show the tag or run on past the turn.
- Concurrent requests on a gemma-4 model with a drafter could decode wrong
  tokens, where the same request sent alone decoded right.
- With a drafter, a repeated gemma-4 prompt shorter than the sliding window
  prefilled in full unless its length fell on a block boundary.
- `gmlx distill gen` with `--serve-arg=--adapter` exited because the server
  lists the adapted model and `<id>-base`. It now sends its requests to the
  adapted model.
- A model entry with `ttl_s: null` took the server's idle timeout. It now
  never unloads, as `null` already meant under `server.defaults`.

## [0.4.17] - 2026-09-25

### Added

- `gmlx launch dsh` runs the DeepSeek Harness web app, 0.1.7 or newer, on a
  local model, and `--dsh-profile` boots another dsh profile, such as a
  terminal UI, the same way. A `--patch` file registers the server as two
  providers, one with thinking off that also writes session titles.
- `gmlx serve` warns at load when a model's chat template drops message text
  that the server passes as a list of parts, as some Qwen3.5 fine-tunes do.
  The warning names the settings that replace the template.

### Fixed

- `/v1/chat/completions` ignored `max_completion_tokens`, OpenAI's current
  name for the output cap. It now sets the cap and wins over `max_tokens`
  and a profile value, so omp and other pi-ai clients get the cap they send.
- The server's `max_kv_size`, set for a model or with `gmlx serve
  --max-kv-size`, did not cap the request context budget. Requests over it
  now get the overflow 400, and `/v1/models` caps `context_length` at it.
- A 400 for a request over the context budget or the memory preflight did
  not read as a context overflow to agent clients, so they stopped instead of
  compacting. Both messages now start with `prompt is too long`.
- A streaming `/v1/messages` request that did not fit got a 500, which
  Claude Code retries, and left a traceback in the server log. It now gets
  the overflow 400 with no traceback.
- `gmlx launch pi` left pi sending a `store` field the server does not read,
  which logged an ignored-parameter warning on every request. pi now sends
  its output cap as `max_tokens` and no `store`.
- A `thinking` request field in the z.ai form with a `clear_thinking` key, as
  pi-ai sends it, was ignored as unrecognized. The server now applies the switch
  and maps `clear_thinking` onto the variable the template reads.
- gmlx installs with Homebrew on macOS 26.2 and newer, as
  `brew install asher/gmlx/gmlx`, with every extra and ffmpeg included.
- Login items and background servers record the interpreter by a path that
  survives `brew upgrade`, and install hints name `brew reinstall` for a
  Homebrew install.

## [0.4.16] - 2026-09-24

### Added

- `gmlx train` takes `--grad-checkpoint`, which recomputes activations in
  the backward pass so longer rows fit in memory.
- `token_bytes`, `whitespace_start_mask` and `vocab_map_hash` are exported
  from `gmlx` for tools that line up two tokenizers over the same text.
- `gmlx distill` trains a LoRA adapter for a small GGUF on a larger GGUF's
  outputs, so the small model answers from a document without it in the prompt.
- `gmlx.stream.moe_routes` records a forward's expert ids per layer and
  replays them in a later forward over the same positions.
- `GMLX_BATCH_INVARIANT=1` keeps `nn.Linear` expert routers and the gated-delta
  decay gate the same at any prefill batch size, for about one percent of prefill.

### Changed

- Training attention at 4096-token rows peaks at 2.8 GB instead of
  10.7 GB on Qwen3.5-9B. `GMLX_TRAIN_BLOCKED_ATTN=0` restores MLX's path.
- Training on Qwen3.5, 3.6 and Qwen4 experimental runs a chunked gated
  delta scan, 64 tokens per step instead of one. `GMLX_TRAIN_GDN_CHUNK=0`
  restores the loop.
- `gmlx train` and `gmlx distill` run float32 matmul at exact precision
  unless `MLX_ENABLE_TF32` is set. Training a Qwen3.5 or Qwen3.6 model with
  TF32 left on prints a notice once.
- `--moe-expert-mass` and `--moe-expert-probe` now act on gpt-oss MoE
  blocks, which were reported as unsupported before.

### Fixed

- `serve` ignored a request's `thinking` control when the profile or
  `MLX_VLM_ENABLE_THINKING` set `enable_thinking`. The request now wins.
- Unloading a DeepSeek-V4.1 model that reads its engram tables from the GGUF
  could hang while a table read was still queued.
- A stalled prefill expert read could give later requests wrong output with
  no error. Prefill now reads through the page cache until the model is
  loaded again.
- A short prefill chunk, a model unload, or process exit could hang forever
  after a stalled expert read.
- A test run or a long session could stop dead when an expert streaming
  feeder was garbage-collected while a thread was starting.
- `gmlx train` on a text-only Qwen3.5 or Qwen3.6 GGUF kept every state
  of the gated delta scan on the gradient tape, so a 9B model ran out of
  memory at the first step on rows near 1000 tokens.
- `gmlx train` on Qwen3-Next, Kimi-K3 and GLM-5-Next ran the same
  per-token scan on the tape, and the GLM-5-Next chunk kernels carried no
  gradient. All three now take a checkpointed scan under training.
- `gmlx serve --adapter` on a base whose text stack sits under
  `language_model`, such as the Qwen3.5 hybrids, refused the adapter with
  every target reported as unmatched.
- Serving with an adapter failed at the first decode step with
  `'LoRAKQuantLinear' object has no attribute 'weight'` on models with
  fused gate-up or q-k-v projections.
- A request's `seed` could be applied to another request that arrived
  while the server was busy, so a seeded reply did not repeat.
- `gmlx train` on a MoE GGUF failed at the first step with
  `Cannot calculate VJP with respect to indices`.
- `gmlx train` with its default keys failed on Qwen4 experimental and
  GLM-5-Next with `'LoRALinear' object has no attribute 'weight'`.
- `gmlx train` on DeepSeek-V4.1 failed at the first step with
  `[async_eval] Not allowed inside a graph transformation`.
- `gmlx train` on DeepSeek-V4, V4.1, GLM-5-Next and HY4 without validation
  data failed at the first step with
  `Attempting to eval an array during function transformations`.
- Training on DeepSeek-V4.1 gave a zero gradient to the adapters on the `wkv`
  projections and on the compressor's `wgate`, so those modules never trained.
- `gmlx train` on MoE, DeepSeek-V4, Qwen4 experimental, HY4 and Hadamard-folded
  GGUFs failed on the GPU with `[Primitive::vjp] Not implemented`.
- `gmlx train` failed after its last step, while writing the adapter, on Qwen3.5
  and 3.6 MoE bases and on architectures gguf-py cannot name, such as GLM-5-Next.
- Serving with an adapter that covers a MoE model's shared expert failed at the
  first decode step with `'LoRAKQuantLinear' object has no attribute 'kquant_type'`.
- `gmlx serve --adapter` on DeepSeek-V4 ignored the adapter on the `wq_a` and
  `wkv` projections and on the compressor's `wkv` and `wgate`.
- `gmlx train --dropout` with 1 or a negative value failed with a traceback
  after the base model had loaded. It is now refused before the load.
- `gmlx train --adapter-out` naming an existing folder trained the whole run and
  then failed to write the adapter.
- `gmlx train --adapter-out` ending in `/` wrote the adapter as a file named
  after the folder.
- `gmlx train --rank 0` wrote an adapter that `gmlx serve --adapter` could not
  load.
- A `gmlx train` run that failed or was refused before writing its adapter left
  behind the empty folder made for `--adapter-out`.
- Streamed MoE experts could return wrong values at layers whose gate+up
  concat had been built, since the copy is expert-ordered while the
  decode arena binds slot bytes and slot ids. Feeder-swapped calls now
  gather from the bound bytes, and streamed stacks never build the copy.
- A Hadamard-folded model kept the last layer's gated activation in memory
  after a forward until its next one.

## [0.4.15] - 2026-09-22

### Added

- The PrismML `PTQ1_0` and `PQ2_0` ternary codecs load, and Hadamard-folded
  GGUFs such as the Ternary Bonsai Qwen3.8-27B files run with the rotation
  applied at run time. `validate` reports a folded file.
- DSpark drafters on the DFlash backbone, such as the community Ternary
  Bonsai 2 drafters, load with `--draft-gguf` against Qwen3.5-family targets.

### Changed

- Requires mlx-kquant 0.4.13. On GPUs without NAX (M1 to M4), its verify
  kernels speed up speculative decoding for `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`,
  `PQ2_0` and `PTQ1_0` targets.
- The Qwen3.5-family speculative verify runs the gated-delta scan on a kernel
  that spreads each head across the GPU, with the gated output norm as its
  own dispatch. The scan records each position's state update instead of
  storing every state, and the next step replays the accepted ones.

### Fixed

- A model load now ends with a full garbage collection, so Python's first
  full pass over the new model no longer stalls a decode step soon after.

## [0.4.14] - 2026-09-18

### Added

- DeepSeek-V4.1-Flash (`deepseek41`) support added with engram offloading.
  gmlx ships the V4.1 chat template and DSML tool as some GGUFs ship with
  the 4.0 templates.
- DeepSeek-V4.1-Flash-Vision: pass the encoder GGUF with `--mmproj` to run
  image turns.
- The ds4 conversion of DeepSeek-V4.1-Flash loads as well. Its engram
  tables exceed one GPU buffer on a 128 GB Mac, so they are read from the
  GGUF row by row.

### Changed

- DeepSeek-V4 MoE blocks run the shared expert inside the routed expert
  gathers on an mlx-kquant that carries the fold.
- A streamed decode starts with the prompt's most routed experts already
  in the arena, so the first tokens no longer miss on every expert. The
  fast-disk recipe engages from 5 GB/s of measured drive bandwidth.
- A streamed model unmaps the expert stacks from the GPU once the feeders
  read them from the file. Deep prefill and decode both gain.
- A streamed model's MLX buffer cache defaults to the KV room instead of
  4 GB.
- A streamed DeepSeek-V4.1 keeps its 8192-token prefill chunk past 180k
  tokens. The indexer now retires each query block before building the
  next, so the chunk no longer halves twice on the way to 384k.
- A streamed prefill folds a short last chunk into the ones before it.

### Fixed

- `serve` prefills a streamed DeepSeek-V4.1 about twice as fast. It cut
  the prompt into 2048-token chunks and re-read the whole expert set once
  per chunk.
- `pull` fetches a file in bounded range windows once it knows the remote
  length, so downloading or resuming a very large GGUF from Hugging Face's
  xet CDN no longer fails with HTTP 400.
- `--thinking on|off` sets the switch the chat template reads instead of
  the first name that matches by substring.
- `--stream-cpu` streams a declared lookup table instead of holding it
  resident.
- The Metal residency set is capped at the working set the arena and ring
  leave. An oversized set can panic the kernel.
- A quantized tensor stored beside sub-modules is dequantized at load.
- The bundled chat template applies to the report-only, MTP and VLM loads
  too.
- A streamed model reports when reclaimable RAM, not the memory ceiling,
  clamps its decode arena.
- A stalled or dropped read no longer abandons a `pull`: the transfer
  retries with backoff from the bytes already on disk, tunable by
  `GMLX_PULL_RETRIES` and `GMLX_PULL_TIMEOUT`.
- Streaming decode with the lookahead prestage no longer crashes on a
  model whose router scores are bfloat16 ("'bfloat16' is not a valid
  PEP 3118 buffer format string").

## [0.4.13] - 2026-09-12

### Changed

- Speculative models keep kvarn KV while batched: every row rolls back by
  its own rejected count, so concurrent requests no longer run fp16 KV.
  Needs mlx-kquant 0.4.9 or later; older kernels keep the fp16 fallback
  with a logged reason. Verify rounds on a batch cache run at up to four
  queries, a lone row that joined a batch included.
- Serve admission prices a speculative model's batched rows as kvarn
  records when the kernels support it, so the `[kv]` table matches what
  the batch holds.

### Fixed

- Serve admission measured no batch wider than one row (the batch caches
  report a per-row offset vector) and priced a kvarn cache's fp16 tail ring
  per token, so wide batches projected from stale single-row figures and
  every admission logged a rescale warning. The projection now reads the
  batch watermark and the kvarn cache's own record rate.
- A request admitted in the round every row of a speculative batch
  finished decoded its first tokens at the wrong position (the emptied
  batch kept its watermark and left-padded the adopted row).
- A speculative request that ended on an accepted draft (an EOS inside
  the block, or the token budget) retired without its drafter sidecar,
  so the next turn's warm start drafted from a cold head. The retirement
  now stores the target and the head at one length.

## [0.4.12] - 2026-09-11

### Added

- `gmlx serve model.gguf` takes `--kv-quant-scheme`, `--kv-bits` and the other
  `load` keys as flags, plus `--system-prompt`, `--chat-template-config` and
  `--stream-fast-disk`, so a positional model gets them without a config file.
- `gmlx serve model.gguf` also takes the sampling defaults as `gmlx run` names
  them (`--temp`, `--top-p`, `--stop` and the rest), `--profile`,
  `--reasoning-effort` and `--no-family-defaults`. A request that sends a field
  still wins, and an unknown `--profile` is refused at start.

## [0.4.11] - 2026-09-11

### Added

- GLM-5.3-Flash and Kimi Linear run KDA prefill on mlx-kquant's chunked
  delta-rule kernels instead of stepping token by token. Tensor-op
  hardware only. `GMLX_GLM5_KDA_CHUNK=0` keeps the sequential kernel and
  `GMLX_GLM5_KDA_CONV=0` the eager conv, norm and gate chain.
- Sorted-prefill MoE layers on mlx-kquant builds unsort and score-mix the
  routed slots in one dispatch. `GMLX_MOE_MIX_PREFILL=0` keeps the eager
  pair.
- Hyper-connected models (DeepSeek-V4, GLM-5.3-Flash) run each
  hyper-connection cycle of a decode or verify step as one dispatch
  instead of two, bit-identically. `GMLX_HC_FUSED_CYCLE=0` restores the
  pair.
- GLM-5.3-Flash sparse decode and MTP verify read each query's selected
  latent rows through index-gathered attention instead of gathering a copy
  per query. `GMLX_GLM5_SPARSE_INDEXED=0` restores the gather loop.
- `run`, `chat` and `bench` flip the MLX command-buffer caps per phase the
  way `serve` does, so CLI decode no longer splits every step into dozens
  of buffers. `GMLX_CB_PHASE=0` disables the flips.
- DeepSeek-V4-Flash-Vision-Exp loads with its `deepseek4v` mmproj: image
  turns on `run`, `chat` and `serve`, text turns unchanged.
- `--kv-quant-scheme kvarn` (server `kv_quant_scheme: kvarn`), a second KV
  cache quantization scheme: Huawei's KVarN (arXiv:2606.03458) in the
  beellama.cpp record format (MIT, see THIRD_PARTY_NOTICES.md). Widths
  2/3/4/5/6/8 via `--kv-bits`, split pairs via `GMLX_KVARN_BITS`, an fp16
  tail via `--kv-tail-tokens`. Reported and composed like the affine
  scheme. Requires mlx-kquant 0.4.6. `GMLX_KVARN=0` disables. Fidelity
  tables in docs/performance.md.
- `scripts/kld_harness.py`, the teacher-forced KLD harness behind those
  tables.
- A model loaded without KV quantization carries an explicit `off` policy,
  so request-time readers never inherit another model's boot env.

### Fixed

- A command buffer that timed out or page faulted was read as memory
  pressure, so serve reclaimed buffers and retired a decoding row that had
  done nothing wrong. A GPU fault now gets one retry and then surfaces with
  the error Metal reported, and only real allocation failures take the
  memory ladder.
- Every speculative request was shed on a 109 GB model with a native MTP
  head, the prefill gate+up expert concat having left the governor 1-2 GB.
  The concat is built only when the copy leaves
  `GMLX_MOE_GATEUP_CONCAT_HEADROOM_GB` (default 8) under the ceiling.
- KDA prefill (GLM-5.3-Flash, Kimi-K3) no longer holds every layer's short
  conv input until the chunk ends, which cuts the peak transient.
- The fused KDA decode step asked for 512 or 1024 threads per threadgroup,
  which a GPU with a smaller register file refuses, so GLM-5.3-Flash and
  Kimi Linear decode raised `Thread group size ... is greater than the
  maximum allowed threads per threadgroup` on M1 and M2 hardware. The
  kernel takes the widest split the GPU accepts, measured once per shape,
  and the eager chain runs when no split fits.
- GLM-5.3-Flash MTP verify forwards run the MLA layers in the absorbed
  form and each KDA layer as one dispatch for the whole verify block.
  `GMLX_GLM5_ABSORBED_MAX_L` and `GMLX_GLM5_KDA_FUSED_MAX_T` set the bands.
- GLM-5.3-Flash decode steps score the DSA indexer with a fused scorer and
  radix top-k instead of an inline fp32 matmul chain and argpartition.
  `GMLX_GLM5_INDEXER_DECODE=0` restores the inline scoring.
- GLM-5.3-Flash sparse decode called mlx-kquant's indexed attention on a
  CPU device, where the op has no implementation to dispatch. The route
  now asks for a Metal device, as the other kquant routes do.
- Hyper-connected models use the fused per-row hyper-connection kernels
  for steps up to 8 rows, not only the single decode row.
  `GMLX_HC_M1_MAX_ROWS` sets the band.
- `quantized_kv_start` as a per-model server load key is applied to that
  model, rather than read once from the process environment at start.
- A request admitted into a live MTP batch under `--kv-bits` failed with
  `type object 'QuantizedKVCache' has no attribute 'merge'`. It now
  recovers to fp16 rows.
- `gmlx discover` listed a DeepSeek-V4 GGUF carrying `embedding_length_out`
  as an assistant drafter.
## [0.4.10] - 2026-09-07

### Added

- A streaming fit planner. `gmlx validate` prints a `streaming:` block for
  a MoE file: the every-token weights by group, the routed experts, the
  prefill ring, and this machine's ceiling, KV room, decode arena and
  verdict. `--json` carries it under `stream`. `gmlx doctor` reports the
  plan for each `stream: experts` entry. docs/streaming.md explains the
  rule and the levers.
- `/v1/metrics` `memory` reports `arena_bytes`, `arena_nominal_bytes`,
  `kv_room_bytes`, `arena_hits` and `arena_lookups` for a streaming model.

### Fixed

- Streaming models on `gmlx serve` shed the first request with `governor
  red` (#49). The decode arena and the prefill ring were sized from a RAM
  fraction the governor never saw. The arena now takes what the governor's
  ceiling leaves after the every-token weights, a KV room priced for
  `GMLX_STREAM_KV_CTX` tokens (default 32768), the ring's own room and a
  host floor (`GMLX_DECODE_RAM_FLOOR_GB`). It registers with the governor,
  which shrinks it before it sheds a request and lets it regrow. The
  capacity table, the memory preflight and admission charge it.
  `GMLX_DECODE_ARENA_RAM_FRAC` has no default now and caps the ceiling when
  set; `GMLX_DECODE_KV_RESERVE_GB` replaces the priced room. Requires
  mlx-kquant 0.4.7, whose arena returns its pages to the kernel on release.
- The governor's kernel floor took the whole decode arena for a small dip,
  and a shrunk arena never regrew. A sub-floor sample now reclaims the
  deficit plus half a floor, a step maps onto what is left above the
  floor, and regrow reads the reclaimable measure.
  `governor.kernel_reclaimable_bytes` in `/v1/metrics` samples the kernel
  at idle.
- Residency priced a `stream: experts` entry at its file size, so any
  second model evicted it. The entry now counts its every-token weights,
  decode arena and prefill ring, the load gate keeps the ring and KV room
  a resident stream has not filled, and a streaming load over the
  residency budget beside pinned or busy models defers with the typed 503
  instead of taking a live generation's room.
- A streaming model loading beside a resident model failed with a Metal
  out-of-memory error: the resident generator had left the MLX wired
  limit raised, and the load's walk wired the file's pages. The limit is
  lowered before the walk. The governor also read the routed experts as
  live memory until the first request; the pool credits them from the load.
- A long prompt after the first decode on a streaming model could push the
  machine into swap under the wired arena. The prefill ring keeps its own
  room for the process lifetime instead of borrowing from the arena, ring
  reads bypass the page cache (`GMLX_PREFILL_NOCACHE=0` restores buffered
  reads), and arena layers and ring slots wire at allocation. A ring the
  ceiling cannot hold is not built; prefill uses page-cache prefetch and
  the load says why.
- The serve process no longer forks. The APC exact-cache lookup with a disk
  tier shelled out to `vm_stat` on every request, and a fork of a process
  with Metal-mapped buffers copies them before the exec, the wired arena
  included. The read is in-process now, and the arena, ring and pinned
  weights are `VM_INHERIT_NONE`, so a child maps none of them.
- A build that failed after the stock load left the model behind the
  exception, and the next load deferred on negative headroom. The pool
  tears a failed build down and logs it; the preload names the failure.
- `kv_bits` on MLA models (DeepSeek-V3, Kimi-K2.7) was refused with a head
  dim no cache holds, and past that check failed at the first token: the
  mlx-lm MLA attention cannot read a quantized cache. The policy drops
  `kv_bits` to fp16 on that attention with the reason in the `[kv]` line.

## [0.4.9] - 2026-09-06

### Fixed

- Streaming models size the decode arena to 0.6 of physical RAM again.
- Capacity planning priced every layer of a hybrid model as growing fp16
  KV. The boot table, `/v1/estimate`, the memory preflight and the APC
  pool budget now price recurrent layers (gated DeltaNet, Mamba2, KDA) as
  their fixed per-sequence state and grow only the attention layers, and
  read a nemotron_h cache list as the model builds it (MLP-only blocks own
  no cache). Qwen3.6-27B at 32k: 8.4 GB estimated, 2.1 GB priced now. The
  same fix reads a nested `text_config` (gemma-4) for the score transient.
- The boot capacity table was absent for sharded MLA models (GLM-5.3-Flash,
  Kimi-K2.7): the header synth read tensor shapes from the first shard only
  and could not derive the MLA head dims. It now reads every shard.

## [0.4.8] - 2026-09-02

### Added

- Streamed-expert decode probes the drive at load and takes a faster
  prefetch recipe when it has bandwidth to spare. With the wider arena
  below, GLM-5.3-Flash UD-Q4_K_XL decode goes 7.93 to 10.42 tok/s on an
  M5 Max with no configuration. `--stream-fast-disk`, the
  `stream_fast_disk` config key or `GMLX_DECODE_FAST_DISK` force the choice.
- `GMLX_DECODE_PRESTAGE_EVICT`, `GMLX_DECODE_SETTLE` and
  `GMLX_DECODE_DECAY_EVERY` select the individual prefetch policies.

### Changed

- GLM-5.3-Flash decode is faster on M5: the KDA sublayer runs its conv,
  norms, decay, delta rule, out-norm and gate as one dispatch per layer
  (`GMLX_KDA_FUSED=0` restores the op chain), the MoE gate uses the
  mlx-kquant sigmoid router kernel (`GMLX_GLM5_KQ_ROUTER=0` restores the
  compiled select). With the matching mlx-kquant gather work, UD-Q2_K_XL
  decode on an M5 Max goes 40.3 to 42.5 tok/s at d0 and 36.0 to 37.2 at
  d4096.
- The decode arena sizes to 0.7 of physical RAM rather than 0.6, which on a
  128 GB machine is 90.7 GB rather than 78.6 and is worth 12% of decode.
  The live reclaimable ceiling and the system floor are unchanged, and
  `GMLX_DECODE_ARENA_RAM_FRAC` still overrides.
- Tencent HY4-preview (`hyv4`, 256x29B) loads and runs end to end. Absorbed
  MLA with per-head attention sinks, a sigmoid gate on the attention output,
  and a per-token DSA lightning indexer that selects 2048 keys on 21 of the
  78 layers; the other layers reuse the preceding selection. Four-stream
  independent hyper-connections (no sinkhorn term) run in fp32. The 256
  routed experts use a clamped SwiGLU and stream from disk on boxes below
  the model's resident size, and prefill switches to an exact tiled online
  softmax at depth. Chat, thinking (`<think:6124c78e>`) and the
  `:6124c78e` tool-call format are wired, with `@reasoning-low` and
  `@reasoning-high` intents in the new `hy4` sampling family. HY4 has no MTP
  block, so it never drives speculative decoding, and its cache declares
  itself unquantizable, so the KV policy holds the whole stack at fp16:
  quantized SDPA has no place for the sink logit.
- HY4 runs its hyper-connection cycle in two fused Metal kernels instead of
  eight ops, and selects indexer keys through the mlx-kquant DSA kernels.
  A 4096-token prefill chunk spends 0.50 s in the cycle where it spent
  2.25 s, and the indexer no longer builds a 2.1 GB per-head score tensor
  per layer. `GMLX_HY4_IHC_KERNEL=0` and `GMLX_HY4_IDX_KERNEL=0` restore
  the ops paths.

### Fixed

- gpt-oss GGUFs (harmony) answer again: `run` and `serve` stopped on
  `<|end|>` after the analysis channel, so the CLI printed only the
  thinking block and `serve` returned `content: null`. The message-end
  token leaves the stop set when the vocab also spells `<|return|>` and
  `<|call|>`, as in llama.cpp; phi-3 still stops on `<|end|>`.
- A model addressed by config id or alias now gets the same command-buffer
  lift as a typed `--stream-experts`, so streamed decode no longer runs 40%
  slower from the config than from the bare GGUF path (10.3 vs 7.2 tok/s on
  GLM-5.3-Flash UD-Q4_K_XL). `serve` was never affected.
- STQ1_0 expert stacks now reach the fused MoE decode kernels instead of the
  stock SwitchGLU. HY4-preview holds 29 of its 77 routed layers in that
  codec and decodes 7% faster.
- Streaming no longer wires the GGUF bytes of a tensor the loader converts,
  such as an F32 lm head held as bf16. Those bytes have no view left to
  read, and the decode arena gets them instead: HY4-preview reads 3.5% less
  from disk per token. `GMLX_PIN_CAST_EXCLUDE=0` restores the old pin.
- HY4 chat splits thinking from the answer. Its close tag carries the
  `:6124c78e` suffix, which the stream splitter did not know, so the tag
  printed as literal text and the whole reply rendered as thinking.
- The Hunyuan 3 shared-expert fold accepts a q5_k shared expert over any
  expert codec and passes its mix weights without a per-layer ones-column
  concat on mlx-kquant builds whose mix gather takes the shared slot at an
  implicit weight of 1.

## [0.4.7] - 2026-08-30

### Fixed

- MTP with `kv_bits` no longer runs an fp16 cache on architectures whose
  layers are cache lists (glm5_next): nested KV members now convert, as
  `/v1/models` and admission already reported, and pooled members pack
  at rest as well. The `[kv]` line counts every pool packed.
- Hybrid sliding-window models no longer drop `kv_bits` on the MTP path:
  windows stay fp16 and full-attention layers quantize.
- Serve output with `kv_bits` set no longer corrupts into repeating
  garbage on long prompts (issue #104): a host-side mlx 0.32.1 bug made
  dequantize read the wrong buffers for strided cache slices; gmlx now
  hands it contiguous operands (fixed upstream in mlx 0.32.2).
- `GMLX_QWEN_OWNED=0` with `--kv-bits` and MTP no longer crashes every
  request; the spec path declines quantization on the stock fallback.
- Concurrent MTP requests with `kv_bits` no longer fail at batch
  formation; batched MTP runs fp16 KV (rollback cannot trim packed KV)
  and single-stream keeps the quantized cache.
- `--kv-bits` with `--max-kv-size` is refused at start instead of
  crashing mid-generation with "RotatingKVCache Quantization NYI".
- `/v1/metrics` server snapshot reports `apc.enabled` true whenever the
  residency pool holds a live APC manager; it said false until a request
  had touched the entry (the proxy resolves per request context).
- `serve` with `stream: experts` no longer refuses a model whose codec is
  newer than the installed gguf-py. The streamed-expert size is now read
  through headerscan, which carries the fallback type table, instead of
  through a reader that raises and reports zero streamable bytes.
- Loading a second expert-streaming model into one process no longer wires
  the machine solid. A released model did not give its wired bytes back at
  the drop, because the decode feeder and the MoE modules reference each
  other and the tree waits for a generational collection; the next load then
  mlocked a fresh weight pin and arena on top of the old ones. Both are
  mlocked, and mlocked pages are invisible to memory pressure and to jetsam,
  so the machine deadlocked instead of reporting pressure or killing
  anything. A streaming install now reclaims a released one before it wires
  anything, and charges whatever is still held against its own pin and
  arena.

### Changed

- KV quantization resolves one per-stack policy everywhere (serve,
  `run`, `chat`, MTP): attention KV quantizes (minus the last layer of
  a deep stack); windows and recurrent state stay fp16; pooled caches
  pack at rest. One `[kv]` line and `/v1/models` `kv_quant` report the
  verdict; admission pricing, the deepseek-v4 pooled path, and APC
  warm merges all follow the same policy (fp16 under MTP).

## [0.4.6] - 2026-08-29

### Added

- Qwen3.8-Flash-Next: when only its 27-54 GB n-gram table pushes the model
  past the wired budget, that table now streams instead of the experts, so
  the experts run fully on GPU (Q4 build: 45.9 tok/s decode, bit-identical
  output). Models too big even post-table stream table and experts together
  (Q6 build: short-context decode 8.4 -> 12.6-13.4 tok/s, wired peak
  106 -> 54 GB). `GMLX_STREAM_PLE` overrides; `GMLX_STREAM_PLE_COMPOSE=0`
  keeps the table resident when the experts stream.
- `chat` shows a spinner from send to first token.
- STQ1_0 GGUFs (llama.cpp PR #22836, GGML type 43 -- unmerged upstream, the
  id may shift) load end-to-end. Headerscan carries a fallback table for
  type ids newer than the installed gguf-py, preflight accepts the codec,
  discovery tags `-STQ1_0` filenames, and remote and local classification
  agree on it. Requires mlx-kquant >= 0.4.4, the release carrying the
  stq1_0 kernels.
- STQ1_0 GGUFs (llama.cpp PR #22836, GGML type 43; unmerged, the id may
  shift) load end-to-end. Requires mlx-kquant >= 0.4.4.

### Changed

- `gmlx validate` and the manage verbs classify local GGUFs via headerscan
  instead of gguf-py's `GGUFReader`, so a type id newer than the installed
  gguf-py gets a verdict instead of "cannot read as GGUF". The refusal
  message now also names mxfp4/nvfp4.

### Fixed

- Streaming Qwen3.8-Flash-Next no longer pins the n-gram table or sizes
  the decode arena around it (Q6 build default decode 3.4 -> 8.5 tok/s
  with the table resident).
- Streaming both the table and the experts credits both against tracked
  memory (the second credit was silently dropped), so serve headroom no
  longer understates free memory in that placement.
- Lookahead prestage reaches fused MoE decode blocks again; it stays off
  on Qwen3.8-Flash-Next, where it measured slower.

## [0.4.5] - 2026-08-29

### Added

- MTP drafter seeding streams into prefill: the long first-token stall on
  deep prompts is gone (worst inter-token gap at 67k depth drops from
  ~850ms to ~150ms; decode there gains ~13%). GMLX_MTP_SEED_STREAM=0
  restores the deferred seeding pass.
- The ^T finish-thinking key now works on the MTP path in `run` and `chat`:
  the owned round loop commits the forced close sequence as fully-accepted
  verify rounds at the next round boundary, so an open thinking block wraps
  up and the answer starts without leaving speculative decoding. `gmlx run`
  MTP now routes to the owned engine by default like `chat`, serve, and
  bench (`GMLX_OWNED_ROUND=0` opts back to the stock round, where ^T still
  prints its notice).
- `--thinking-budget` now applies on the MTP path in `run` and `chat`,
  through the same forced-close rounds as ^T (the stock MTP round still
  drops it with a notice).
- The server honors `thinking_budget` on MTP-drafted models (request field
  or profile/model config key), instead of rejecting those requests.
  Enforced by the owned round loop for a request decoding alone; requests
  batched with others drop the budget with a log note. See the behavior
  matrix in docs/server-config.md. Non-MTP speculative models keep the
  stock rejection.
- Model ids on one GGUF that differ only in `adapter:` now share a single
  resident model: base and every adapter load once, requests to any of the
  ids batch together, and each row applies only its own adapter. Single-model
  `serve --adapter` also registers the bare base as `<id>-base`.
- GGUF LoRA adapters apply on MoE expert targets, under `--stream-experts`,
  and with MTP speculative decoding; the delta runs inside the mlx-kquant
  matmul ops when the build has the LoRA epilogue, so an adapter costs about
  1-2% of decode.
- Managed servers detect when the gmlx install changed on disk after they
  started (a pip upgrade, or a checkout switch under an editable install):
  the runfile records a source fingerprint at boot, `gmlx status` and
  harness connects (`chat`, `launch`) flag the stale server with a
  `gmlx restart` hint, and a lazy import that fails inside the serve load
  path reports the condition instead of a bare "No module named" 500.
- `gmlx chat --server`: `/model <id>` switches the served model mid
  conversation with the transcript kept (`/model` lists the served ids,
  tab completes them), so a base and its adapters can be compared in one
  session.

### Fixed

- Prompt caching works on qwen4exp (Qwen3.8-Flash-Next): every APC tier now
  restores the QSA indexer state, and repeated prompts produce identical output.
- Metal buffer leaks: glm5next decode no longer hits the 499k resource limit
  on long generations, and streamed serve releases arena/weight residency on
  feeder close and model eviction.
- Per-request `seed` works on the server again: the thinking-budget patch
  installed after the seed wrapper on the same seam and clobbered it, so
  request seeds were silently ignored.

## [0.4.4] - 2026-08-27

### Added

- `glm5next` (GLM-5.3-Flash 320B-A18B, llama.cpp PR 27754) loads: hybrid
  KDA linear attention + NoPE MLA with a pooled DSA sparse indexer
  (top-512 key pools at depth), sigmoid MoE with clamped SwiGLU, 4-stream
  sinkhorn hyper-connections, and the glm4 BPE pretokenizer with
  `ignore_merges`. Long prompts stream the absorbed MLA attention in
  online-softmax tiles and gather the sparse-selected pool union per query
  block instead of masking the full key set.
- glm5next MTP speculative decoding from the GGUF's native NextN block:
  the drafter's DSA layer rides the trunk caches, verify rollback trims
  the latent-KV/pool caches and replays the KDA recurrent state from the
  recorded pre-verify sink.
- glm5next VLM pairing (`--mmproj`): the GLM-OCR ViT + conv-downsample
  projector load onto a vendored tower; images preprocess with the
  align-28 canvas search (16..8000 token budget), soft tokens splice at
  the `<|image|>` placeholders, and text-only requests keep MTP.
- VLM loads (--mmproj) compose with every speculative-decode form the text
  path supports: companion drafters (DFlash2, qwen4exp-mtp) load against a
  multimodal target, and companion-only families autodetect their drafter.
- nemotron_h_moe (Nemotron-3.5-Lightning) MTP speculative decoding from the
  in-file NextN head (auto-enabled) or the llama.cpp `mtp-*.gguf` sidecar
  (`--draft-gguf`, autodetected next to the target). Greedy decoding stays
  token-identical to plain decode: the verify walk steps Mamba2, attention
  and the MoE router gate per position, prefill matches mlx-lm's last-token
  split, and dense verify matmuls take the bit-exact kquant route
  (`--stochastic-mtp` keeps the faster non-exact route).

### Changed

- qwen4exp prefill rewritten around the sparse boundary: split-regime QSA
  dispatch (causal prefix, gathered ragged span, block-sparse tail) plus a
  ragged-length branch so serve one-shot prompts skip the dense token mask.
- qwen4exp hyper-connection prefill epilogues run as single-pass kernels
  (norm, mix+inject, combine, inject GEMV); `GMLX_Q4_HC_PREFILL_KERN=0`
  restores the bit-exact eager path.
- qwen4exp defaults to an 8192-token prefill chunk when the block-sparse
  kernels are armed (`GMLX_Q4_PREFILL_STEP` overrides).

### Fixed

- qwen3.5/3.6/3.8 image turns degraded to repetitive text with an early
  stop: mlx-vlm 0.6.15 vendored its qwen3_5 gated_delta functions, so plain
  VLM loads ran the GGUF's tiled V heads through grouped K-to-V kernels.
  Plain loads now rebind the vendored module like the MTP paths do.
- qwen4exp VLM conversations could fail with a broadcast_shapes error when
  the cache grew after a trim landed mid-step: the QSA position buffer was
  sized against its untruncated width and fell behind the key stream.
- `gmlx chat`/`serve` on nemotron_h_moe failed with "exposes no token
  embedding the batched engine can reach": the embedding probe now reaches
  the `Model.backbone.embeddings` nesting.
- Nemotron-3.5-Lightning built its trunk with the NextN/MTP block as a
  53rd layer, silently degrading all output; the trunk now excludes NextN
  layers, and their tensors are stripped from the trunk remap.
- `mtp-*.gguf` sidecars (same arch and metadata as their base model) were
  discovered as servable models; they now classify as drafters.
- qwen4exp ran the whole residual stream in fp32: the router's fp32 scores
  promoted each layer's MoE output and every downstream elementwise chain.
  Prefill is ~35% faster and decode ~20% faster after the dtype returns to
  the activation width.
- qwen4exp gate+up expert concat could freeze constructor placeholder zeros
  when weights were installed after the module was built, corrupting MoE
  outputs on some load orders.
- Serve governor: a kernel-floor breach zeroed the Metal cache and kept
  re-triggering itself, pinning throughput low until restart. The throttle
  now clamps the cache to a small budget (`GMLX_GOV_THROTTLE_CACHE_GB`) and
  the floor default drops to 4 GB (min with 10% of RAM) for small machines.

## [0.4.3] - 2026-08-26

### Added

- `qwen4exp` (Qwen3.8-Flash-Next, llama.cpp PR 27742) loads: the qwen3.5
  hybrid plus hyper-connections, QSA sparse attention and PLE n-gram hash
  embeddings (the 320M-row table stays zero-copy, rows gathered per token).
  Fused GDN decode kernel with the sigmoid output gate; fused MoE gathers
  at the 640-wide experts.
- qwen4exp MTP speculative decoding from a companion drafter GGUF (arch
  `qwen4exp-mtp`, built from the HF `mtp.*` tensors; autodetected next to
  the target or passed with `--draft-gguf`). Full-prompt teacher-forced
  seeding; verify rollback rewinds the GDN, PLE and QSA cache state to the
  accepted prefix.
- qwen4exp VLM pairing: the Qwen3-VL mmproj (`qwen3vl_merger`) loads onto a
  vendored wrapper reusing the qwen3.5 vision tower; interleaved mrope
  position ids thread through the attention and the QSA indexer (block keys
  roped at their cached positions), text-only turns keep the fast rope path.

## [0.4.2] - 2026-08-25

### Added

- `gmlx serve model.gguf --thinking on|off|adaptive` and `--thinking-budget N`
  set the reasoning switch and thinking-token cap for a single positional
  model without a config file (the same `thinking:` / sampling
  `thinking_budget:` keys a config sets).
- `/v1/metrics`: live per-request rows, `concurrency` and `rates`
  sections, waiting depth and in-flight counts.
- `GET /health?ready=1`: keyless readiness; 503 + `Retry-After` with
  reason `pressure`, `queue`, or `busy`.
- `GET /metrics?format=prometheus`: Prometheus rendering of the snapshot.
- `POST /v1/cache/reset` takes `{"model": "<id>"}`; with no body it clears
  every resident model's cache.
- `POST /v1/estimate` (or `"dry_run": true` on chat completions): memory
  preflight for a prompt without loading or generating.
- `GET /v1/capacity/plan?width=W&depth=D`: fan-out policy from the
  capacity table, governor band, and free slots.
- `/v1/models`: `context_length` and `max_context_at_width_1`; `gmlx
  launch pi` writes them as pi's `contextWindow` / `maxTokens`.

### Fixed

- Model loads are gated on the serve ceiling and the kernel floor (a
  co-load could Metal-OOM); memory still being freed is waited for.
- A deferred load answers `503 model_load_deferred` + `Retry-After`, not
  a 500.
- Speculative decode retires finished rows into the prefix cache at any
  batch width.
- Speculative decode at width > 1 on sliding-window models crashed on the
  first mid-decode admission.
- `GMLX_QUEUE_DEPTH_CAP` now fires under the residency pool.

### Changed

- `POST /unload` of the preloaded primary succeeds; in-flight streams
  still 409.
- Prefix cache key salt no longer hashes the embedding matrix per request;
  older on-disk prefix caches miss once and are rewritten.
- Stale runfiles no longer cause a running server refusal, with cleanup support.

## [0.4.1] - 2026-08-24

### Fixed

- Requests using the OpenAI `developer` role failed with a 500 on models
  whose chat template predates the alias ("Unexpected message role.", #66);
  the server now rewrites `developer` to `system` before render for
  templates that do not handle it.
- A chat template that rejects a conversation (`raise_exception`: misplaced
  system message, malformed tool call) now answers a clean 400 carrying the
  template's own message instead of a 500 traceback.

## [0.4.0] - 2026-08-24

### Added

- `/thinking [on|off|adaptive|default]` in chat flips the model's reasoning
  switch mid-session, in both server and local modes.
- Server-mode chat now forwards `--thinking` and `--reasoning-effort` (they
  were silently dropped); the server also accepts plain
  `thinking: on|off|adaptive` request values and a top-level
  `reasoning_effort` field.
- The `thinking` control maps onto Kimi K2.x's bare `thinking` template
  variable, so `thinking: off` works for Kimi K2.7.
- The config thinking keys (`thinking_budget`, `thinking_start_token`,
  `thinking_end_token`) now apply to `run` and `chat`, not just `serve`,
  with matching `--thinking-start-token`/`--thinking-end-token` flags.
- Server and assistant chat render the model's chain-of-thought through the
  standard reasoning display (it used to collapse into a "thinking..."
  status line); `serve --assistant` streams it as `reasoning` deltas.
- The server now governs memory pressure at runtime instead of dying on it:
  under pressure it stops admitting, throttles allocation, shrinks prefill
  chunks and speculative width, evicts idle caches, and as a last resort
  retires or fails the largest request with a clear error
  (`GMLX_GOVERNOR=0` disables; band and shed counters at `/v1/metrics`).
- A request shed under memory pressure now gets a typed answer instead of a
  hung stream: a 500 with the numbers before first byte, or a terminal SSE
  event with `finish_reason: shed` mid-stream.
- Cancelling one request in a speculative batch now frees its memory right
  away instead of holding it until the whole batch finishes.
- The server derives a capacity table at model load (max context by batch
  width, single-buffer and buffer-count ceilings) and logs it; a model that
  cannot hold any context refuses at boot with the numbers instead of
  aborting later (`GMLX_OVERCOMMIT=1` overrides). Decode concurrency is
  bounded by the derived width; the table shows at `/v1/metrics`.
- Loading or swapping a model that cannot fit the measured free working
  set now fails with the numbers instead of taking down the server.
- Sibling requests that arrive together no longer each prefill the shared
  prefix cold: the server admits the first one, waits for its stores, and
  starts the rest warm (`GMLX_APC_FRESH_WAIT_MS`, `0` disables).
- Requests beyond the queue cap now get an immediate 503 with Retry-After
  instead of queueing toward the timeout (`GMLX_QUEUE_DEPTH_CAP`).
- A prompt that cannot fit in memory now gets a 400 with the numbers before
  the stream opens, instead of dying mid-stream (`GMLX_PREFLIGHT_MEM=0`
  disables).
- `seed` is now honored per request inside a batch. Before, only the first
  request's seed took effect and it colored every row.
- Short prompts on sliding-window models now cache their block-aligned
  prefix at retirement instead of nothing, so an immediate follow-up
  turn starts warm.
- Decode concurrency is now a control (`GMLX_DECODE_BATCH`, default 8).
  The server always decoded up to 32 requests together, which slows every
  stream past the width where total throughput stops growing.
- DFlash 2 drafters (Inco AI / z-lab) for Qwen3.8-27B and Muse-Glimmer-30B:
  `--draft-gguf <DFlash2>.gguf`, or `gmlx discover` pairs a drafter with the
  base model its header declares, across directories. A DFlash 2 pairing
  replaces a DFlash v1 sibling on Muse Glimmer. Exact-match acceptance, so
  greedy output stays token-identical; `--stochastic-mtp` applies as well.
- `--native-mtp` (run/chat/serve) and the per-model `native_mtp` config key
  draft with the GGUF's own MTP head when a companion drafter is configured;
  a configured companion otherwise wins over the head.

### Changed

- Muse Glimmer's DFlash drafter runs on gmlx's own DFlash base. Its block
  attention now applies the reference sliding-window mask over the
  drafter's committed positions (a full ring trims the oldest keys per block
  row); output is unchanged until the ring fills.

### Fixed

- Hybrid prompt-cache retirement predicted the next turn with reasoning
  echoed back and stored a dead chain on keep-mode templates (deepseek4);
  it now echoes content only unless `preserve_thinking` is set.
- Exact-tier prompt-cache hits under serve `kv_bits` crashed the batch
  update path; the warm merge now re-quantizes to the live KV policy.
- Same-stream snapshots of rotating layers (exact retirement, drafter
  sidecars) reordered the ring and shifted MoE logits on the resumed turn;
  they now copy it bitwise.
- The memory governor read green while the box ran out of free pages (MLX
  buffer cache counted as free); a 128 GB box froze under a long-context
  batch. It now goes red below a kernel reclaimable floor
  (`GMLX_GOV_KERNEL_FLOOR_GB`, default min(8, 10% of RAM)) and block stores
  stop at it.
- The governor ceiling was 95% of the Metal working set, leaving the kernel
  14 GB on a 128 GB box; it is now capped at RAM minus a reserve
  (`GMLX_GOV_RESERVE_GB`, default max(8, 10% of RAM)).
- The MLX buffer cache is always bounded now (4-12 GiB); MLX's default let
  it hold 27-48 GB of freed buffers on an 8B model.
- Shell completion offered nothing for `gmlx launch <harness> --model`;
  it now lists the config's model ids and aliases.
- Served and VLM-local models stopped thinking by default on mlx-vlm 0.6.15,
  which injects `enable_thinking=false` into every render where the kwarg is
  absent; absent now means the template's own default again.
- Text-only served models build mlx-vlm cache classes again, keeping prompt
  caching engaged (the gmlx.cache crash fix built mlx-lm classes the APC
  engine's checks ignore).
- serve: evicting a streamed MoE model left its weights resident, so every
  later load deferred with a negative free working set until restart.
- Plain text models (qwen3, llama) failed every request with a missing
  gmlx.cache import.
- The exit-segfault guards (process exit and engine-thread park) armed only
  on mlx 0.32.1 exactly; newer mlx wheels carry the same unfixed upstream bug
  and ran unguarded. The guards now arm on every mlx from 0.32.1 on.
- Sampled speculative verify and the server's unfiltered sampler computed
  logprob math at the activation dtype; float16 rows reached categorical
  unwidened. Both now widen to float32 first (greedy paths unchanged).
- MiniMax MSA indexer projections stay F32 under float16 activations; the
  bfloat16 exact-bit narrowing does not exist at float16.
- Non-streamed replies lost the leading indentation of their first content
  line: the reasoning splitters (ATEM/harmony and the think-tag path all
  served models use) stripped all content whitespace. Verbatim code answers
  came back misindented on line one. Content now keeps first-line indent
  and still drops leading blank lines and trailing whitespace.
- gemma-4 applied the final logit softcap at the activation dtype, rounding
  every logit by up to ~0.12 nats at bfloat16 and flipping near-tie top-1
  picks. The softcap now computes in float32 and emits float32 logits, like
  muse-glimmer. GMLX_G4_SOFTCAP_F32=0 restores the old behavior.
- `--stochastic-mtp` with a block drafter (Muse Glimmer DFlash) stashed one
  proposal row per block and misaligned the walk; DFlash 2 records every
  draft row, and a DFlash v1 drafter (independent rows) keeps exact-match
  acceptance with a log line instead.
- serve: two model ids over one GGUF that differ in drafter (a companion
  `draft_gguf` and a `native_mtp: true` sibling) both loaded whichever was
  registered last; each build now carries its own drafter.
- The owned Qwen3.5 forward dispatched its Metal kernels (fused MRoPE,
  the bf16 verify GEMVs, the fused GDN bodies) whatever the default
  device; stock MLX raises on the CPU device (`KQUANT_FORCE_CPU=1`). The
  pure-MLX routes now take over there.

## [0.3.2] - 2026-08-13

### Changed

- `init`, `sync-models`, and `pull` now pair a sibling drafter (gemma4
  assistant, DSpark, DFlash) into the model it serves as that model's
  `draft_gguf`, which turns speculative decoding on. `sync-models` also adds
  the key to a model the config already carries. Before, you added it by hand.
- Muse-Glimmer DFlash drafts the block its checkpoint was trained for, which
  is 16 tokens per round on the current one, instead of 2. On a machine with
  no NAX tile a verify step costs about the same for 16 rows as for 8, so a
  full block accepts more tokens for the same forward.

### Fixed

- `--draft-block-size N` could only lower the draft depth. Each drafter froze
  its trained depth to the depth it loaded with, so a deeper request did
  nothing at all, and said nothing. A drafter now carries its trained depth
  apart from the depth it drafts by default, a request up to that depth is
  honored, and a deeper one clamps and warns. `gmlx run`, `gmlx chat` and
  `gmlx serve` (`--draft-block-size`, `GMLX_DRAFT_BLOCK_SIZE`) all resolve the
  depth the same way now.

## [0.3.1] - 2026-08-12

### Added

- Moonshot Kimi-K2.5 / K2.7 support and tool parser.
- Kimi K2.x vision (`--mmproj`, projector `kimik25`). The MoonViT tower and
  the patch-merge projector remap onto mlx-vlm's `kimi_k25`. llama.cpp's
  converter writes the vision Q/K in the split 2-D RoPE layout, and the
  remap puts them back into MoonViT's interleaved layout.
- You can now use `--stream-experts` with `--mmproj` with the cli run/chat
  commands. Server support for vision + streaming still to come.
- The server accepts `stream: experts` on a VLM entry, so you can serve an
  over-RAM VLM. gmlx puts the placement on the text tower, and the vision
  tower stays resident. The server refuses `stream: cpu` on a VLM entry.
  Send only one request at a time to a streamed entry (see streaming.md).

### Changed

- M1 and M2 now run the model graph in float16 instead of bfloat16. Those
  GPUs have no native bfloat16 arithmetic, so the compiler expanded every
  bfloat16 operation into a costly software sequence.
- mlx-kquant floor raised to 0.3.12: IQ4 perf improvements
- DeepSeek-V4 decodes slightly faster: the compressor emit-path fp8 round-trip
  runs as one mlx-kquant dispatch instead of a 13-dispatch graph, on
  every layer that completes a pool window. Bit-identical;
  GMLX_EMIT_QAT_FUSED=0 restores the graph.

### Fixed

- deepseek2 / glm-dsa yarn scaling. llama.cpp writes
  `rope.scaling.yarn_log_multiplier` as `0.1 * mscale_all_dim`, and gmlx
  read it back as `mscale_all_dim` itself. Thus every yarn-scaled GGUF on
  those arches (DeepSeek-V3/R1, Kimi-K2.x, GLM-5.2) ran with an attention
  scale approximately 1.85x too flat. Decoding stayed fluent, but it
  ignored the context and degenerated into repetition. `beta_fast` and
  `beta_slow` now pass through as well.
- Streaming decode-feeder token-split corruption. When gmlx staged one
  split piece, it could overwrite arena slots that an earlier piece's lazy
  gather still referenced. This garbled short-prompt prefills on
  low-residency models. Each piece now executes before the next piece
  stages.
- `--dtype auto|bfloat16|float16` (env `GMLX_ACTIVATION_DTYPE`, which serve
  reads too) sets the activation dtype for the model graph.
- serve: `--dtype` and `server.dtype` set the same knob for every model the
  server loads. An unrecognized value is a config error rather than a silent
  fall back to the default.
- Prompt cache: hybrid-arch models keep an anchor checkpoint at the end
  of the system prompt, so parallel requests sharing a system prompt and
  tool schemas (subagent fan-out) start warm instead of re-prefilling
  the shared prefix after the conversation deepens. GMLX_APC_CKPT_SYS=0
  disables.
- Prompt cache: exact-tier models (deepseek-v4-class pooling stacks) get
  the same system-prompt anchor as a whole-prefix snapshot in its own
  LRU, so sibling fan-out stays warm there too. GMLX_APC_ANCHOR_ENTRIES
  and GMLX_APC_ANCHOR_BUDGET_MB bound it; GMLX_APC_CKPT_SYS=0 disables.

## [0.3.0] - 2026-08-09

### Added

- Muse Glimmer support (GGUF arch `muse-glimmer`, Meta Muse Glimmer 30B):
  a vendored text decoder with sandwich norms at two epsilons, an
  attention output gate, and NoPE on the full-attention layers with RoPE
  only on the 2048-window sliding ones. Vision rides the `muse-glimmer`
  mmproj through a vendored ViT and a GGUF-only image processor. The ATEM
  reasoning channel and its XML tool calls are wired through chat, serve,
  thinking budgets, and the muse profile family (reasoning strength
  low/medium/high/xhigh). `--draft-gguf` loads the DFlash drafter for
  speculative decoding.
- serve --speculative: a request arriving while one stream decodes with
  MTP no longer waits for it to finish; the stream converts to shared
  batch decode and speculation resumes once the batch drains back under
  the width cap. GMLX_MTP_PREEMPT / GMLX_MTP_RESUME disable each half.
- gmlx chat --server: chat against a running server as a plain client,
  without the assistant's tools and memory (no background requests).
  Engages automatically when the config's server is already up and
  serves the requested model; --local pins the in-process load. An
  explicit GGUF path always loads the file on disk.
- decode_prefill_ratio accepts "auto" and it is the new default: live
  streams keep at least half their decode rate while deep prompts admit,
  and pacing stands down wherever it would not help (simultaneous
  bursts, cheap chunks, stuck queues). A numeric ratio pins the previous
  static behavior; GMLX_DECODE_PREFILL_AUTO=0 reverts on a live server.
- GMLX_SERVE_MEMSTATS=path.jsonl writes a per-tick serve memory trace:
  MLX counters, free-headroom estimate, and per-owner cache byte
  attribution with allocation shapes marked on change, for diagnosing
  serve memory growth under load.
- Serve admission is gated on projected memory headroom: a request whose
  measured KV and prefill-transient projection does not fit is kept
  queued and retried each tick instead of committing memory the box does
  not have. Requests are never failed by the gate, an idle server always
  admits, and a request deferred past GMLX_ADMIT_DEFER_MAX_S (default
  60s) is admitted anyway with a loud log. GMLX_ADMIT_HEADROOM=0
  disables.
- /v1/metrics reports residency budget vs resident bytes, live
  active/cache/headroom memory, and admission deferral counters.

### Changed

- mlx-kquant floor raised to 0.3.11: MoE prefill gather runs 12-28%
  faster per call at chat-chunk widths, lifting serve prefill 20-43%
  shallow and 8-14% deep on many-expert models.
- Bench chart value axes clamp to the data range when a zero anchor
  would waste the panel height on empty space; nearby engine lines
  now read as visually distinct.
- benchmarks.md tracks builds and measured date per model, and merged
  results carry the newest contributing run date: one model rebenched
  on newer releases no longer implies the rest was remeasured.
- DeepSeek-V4-Flash IQ2_XXS rebenched on gmlx 0.2.2 + mlx-kquant
  0.3.11 vs ds4-server b030961 (2026-08-05): prefill 1.11-1.86x and
  decode 1.05-1.59x across the full d512-500k ladder.
- DeepSeek-V4 single-token decode runs its hyper-connection glue as four
  native mlx-kquant ops instead of about 176 python kernel launches per
  step. `GMLX_HC_M1_FUSED=0` and `GMLX_HC_KQ=0` restore the previous
  routes for A/Bs.
- DeepSeek-V4 hyper-connections at speculative verify widths run as one
  fused kernel per call.
- The hc_expand between attention and the ffn hyper-connection fuses into
  the following collapse kernel, and dense small-N projections (router
  gate, indexer weights, hyper head) route through mlx-kquant's
  skinny_matmul at speculative verify widths when available
  (GMLX_KQ_SKINNY=0 opts out).
- The server now sizes command buffers per phase, coarse while decoding
  and fine during deep prefill, rather than one cap for both.
  `GMLX_CB_PHASE=0` restores the single cap.

### Fixed

- serve --speculative no longer serializes concurrent requests: MTP
  loads counted the model weights twice in the admission headroom
  estimate, holding it negative for the server's lifetime.
- Chat's bottom toolbar no longer clips the live tok/s readout on
  narrow terminals; sampling knobs are dropped first instead.
- The serve free-headroom estimate went negative on models whose load
  materializes weights into MLX-tracked memory (the same bytes counted
  twice); the loader now registers only the truly untracked mmap
  remainder, measured against the load's active-memory delta.
- DeepSeek V4 serves concurrent requests: multi-row prompt batches on
  pooling-cache models failed before prefill, and admission re-merged
  already-batched caches, killing every request in flight above c=1.
- GGUFs that quantize the MoE router gate (some community DeepSeek quants;
  llama.cpp's own quantize leaves it F32) now load: small quantized tensors
  on raw-array modules are dequantized to f32 at load instead of erroring.
- MTP prefill steps now use fine prefill caps to avoid a transient memory
  spike that could trigger a Metal OOM.
- Prompts short enough to skip chunked prefill also use fine prefill caps;
  they previously ran under decode caps, and a burst of 1-2k-token requests
  could crash the server with a Metal OOM.

## [0.2.2] - 2026-08-06

### Fixed

- Fixed a DeepSeek-V4 indexer crash on non-NAX (pre-M5) GPUs once the
  context passed ~8k tokens.
- The large-model memory warning now prints once per chat session, not
  every turn.

## [0.2.1] - 2026-08-05

### Added

- `--moe-prestage keepers`: lookahead reads skip experts the miss-shed
  policy would drop and stage predicted keepers demand-grade, turning
  their synchronous demand stalls into reads that overlap compute. Also
  a per-model server config key (`moe_prestage: keepers`) and serve flag.
- Ctrl-T during a `chat` or `run` reply closes the model's open thinking
  block early (as if the thinking budget had just run out) so the answer
  starts now.
- DeepSeek-V4 speculative decoding now accepts llama.cpp dflash draft GGUFs
  in addition to DwarfStar's.

### Fixed

- Server: two model ids over the same GGUF now share one resident copy when
  they differ only in spelling a default explicitly (`moe_prestage: ranked`,
  `prefill_feeder: true`, or any streaming lever on a model with no `stream`).
- `--over-generation` runs now render thinking in the verbose stream like
  normal runs (the probe path bypassed the styled emitter).
- CLI polish: `--help`/`--help-all` now win even after a value-taking flag,
  the short `-h` pages gained the typical sampling/config/streaming flags,
  tab completion offers flag values (choices, themes, profiles).
- Chat: cancelling or stopping mid-round no longer leaves rejected draft KV 
  in the persistent chat cache.

## [0.2.0] - 2026-08-02

### Added

- Kimi-K3 support (GGUF arch `kimi-k3`, llama.cpp PR #26185 / unsloth
  conversions): vendored KDA + nope-only MLA + latent-MoE model, kimi-k2
  pre-tokenizer, config synthesis from the GGUF header, and XTML thinking
  wired through chat, serve, thinking budgets, and the kimi profile family
  (thinking effort low/high/max).
- Larger-than-RAM MoE decode: expert streaming composes with an
  every-token-weight RAM pin, a GPU-resident Metal residency set for
  weights and arena (`GMLX_GPU_RESIDENT`), a wired-budget handoff between
  the prefill ring and the decode arena, wide layer slots for >2 GiB
  expert stacks, and an MLX command-buffer cap lift at CLI entry.
  Kimi-K3 UD-IQ2_XXS (662 GB) decodes at ~1.4 tok/s on a 128 GB box with
  bit-identical output.
- `GMLX_LOG_ROUTED`: routed-expert-id trace from the decode feeder, for
  offline arena replay and sizing experiments.
- Speculative decoding for the GA DeepSeek-V4-Flash 0731 checkpoint via its
  DSpark draft model (three chained draft blocks replacing the legacy
  single-block MTP head). The drafter loads from a sidecar GGUF discovered
  next to the target (preferred over legacy `deepseek4_mtp_support`
  sidecars; `--draft-gguf` selects one explicitly) - measured +20% decode
  over plain on UD-Q2_K_XL at ~0.99 acceptance. `GMLX_DSPARK_CONF` moves
  the confidence gate (default 0.9, the model's own calibration) and
  `GMLX_DSPARK_ROWS` the draft rows per block (default 3, the measured
  optimum: fewer noise rows sharpen the non-causal block and keep verify
  widths on the compiled attention paths).
- `scripts/convert_dspark_sidecar.py` builds that sidecar from the three
  draft shards of the upstream release (~10 GiB read instead of the full
  167 GB checkpoint): expert tensors repack bit-exact into GGML MXFP4,
  dense tensors encode Q8_0. `--experts-codec q3_k` (or `q4_k`/`q2_k`)
  trades a little acceptance for a smaller file, with a round-trip RMS
  report against the upstream weights.
- Draft-model sidecars whose codecs are all fp4-wire capable load in wire
  mode by default: the DSpark MXFP4 experts stay zero-copy and file-backed
  instead of pinning ~9.6 GiB of anonymous memory (an explicit
  `GMLX_NATIVE_FP` setting still wins).
- Shared-prefix cascade decode for concurrent serving: streams that share a
  prefix (same system prompt, warm history, cold or cached alike) read it
  once per step for the whole batch instead of once per stream - measured
  1.4x aggregate decode at four streams on a 12k system prompt. Exact and
  on by default; `GMLX_CASCADE_SDPA=0` disables. Speculative-verify rounds
  cascade too: two streams on a 13k prompt with the gemma assistant
  drafter decode 1.37x faster aggregate, and native-MTP models (qwen)
  get the same verify-round win. Composes with quantized KV
  (`kv_bits: 8`).
- Opt-in sparse attention for deep contexts: `GMLX_SPARSE_ATTN=1` decodes
  past `GMLX_SPARSE_MIN_S` (default 8192) tokens attending only the
  top-scoring KV pages within a `GMLX_SPARSE_K` (default 2048) token budget.
  Attention cost stops growing with depth - 1.40x end-to-end decode at 32k,
  quality loss on the order of Q6 quantization noise. Engages only on
  quality-gated architectures (llama-family full attention); measured SWA
  hybrids (gemma-4) are excluded and always run full attention.
- Sliding-window models (gemma-4) join the hybrid prompt-cache checkpoint
  tier, and prefill now checkpoints at intervals (`GMLX_APC_CKPT_INTERVAL`,
  default 4096 tokens): a burst of long shared-prefix requests converts to
  one cold prefill plus warm tails instead of N cold prefills.
- The checkpoint tier serves the plain (non-speculative) path too: lookup,
  interval checkpoints, and retirement no longer require an MTP drafter.
- On hybrid (GDN and sliding-window) models, generated tokens survive
  retirement even when the next turn's re-rendered history diverges
  (thinking strip, tool-call re-serialization): decode-time snapshots
  retain the reply up to the divergence point (`GMLX_APC_DECODE_CKPT`,
  default 512 generated tokens; `0` off).
- `run`/`chat --thinking on|off|adaptive` and `--reasoning-effort LEVEL`:
  first-class switches for thinking models. The chat template picks the
  spelling: MiniMax's three-state `thinking_mode`
  (enabled/disabled/adaptive) where present, `enable_thinking` next
  (Qwen3.x, GLM, DeepSeek-V4 alias), the Hy3 `reasoning_effort: no_think`
  dialect where neither exists, and a pointer at the effort levels on
  gpt-oss (which cannot disable reasoning). `--reasoning-effort` passes
  through verbatim - level names are the model's own (gpt-oss/GLM
  low|medium|high, Hy3 no_think|low|high, DeepSeek-V4 max) - and warns
  when the template has no such variable.
- The z.ai / GLM API spelling of the thinking switch -
  `thinking: {"type": "enabled"|"disabled"}` - now works everywhere the
  template kwargs do: `--chat-template-config`, config/profile
  `chat_template_kwargs`, and as a top-level request field on the server
  (the request field maps onto the serving model's own thinking switch).
- Config profiles and model overrides accept `thinking:` and
  `reasoning_effort:` keys, applied per model in whatever spelling its
  chat template reads; explicit `chat_template_kwargs` stay verbatim.

### Fixed

- `--moe-miss-shed` no longer crashes chat prefill on kimi-k3 (a
  concatenate rank mismatch): shed is decode-only and now skips the
  single-token leaves of an arena token split.
- `gmlx chat` no longer rejects `--stream-experts` on an MTP/speculative
  base.
- Chat markdown rendering no longer reverts a block to raw text when it
  grows taller than the terminal: the rendered top scrolls into scrollback
  and only the last screenful stays live-repainted, so long fenced code
  blocks keep their formatting end to end.
- The decode-arena reclaimable-RAM estimate now counts the whole
  file-backed page cache (droppable without swap), not just the inactive
  queue - a machine full of hot GGUF cache no longer clamps
  `GMLX_DECODE_ARENA_GB` as if it were out of RAM.
- Sampling embedded in the GGUF header (`general.sampling.*`) is now
  honored: it refines the arch-family defaults for both configured models
  and bare-path runs (profiles, overrides, and explicit flags still win).
- `gmlx init` / `sync-models` no longer scaffold `speculative: true` for
  models whose architecture has no MTP target class (they failed at load),
  and models too large for RAM get `stream: experts` (MoE) or a `stream:
  cpu` hint (dense) instead of an entry that cannot load.
- Kimi-K3 supports the router-side MoE levers: --moe-expert-probe,
  --moe-expert-mass and --moe-experts previously printed "no supported
  offloaded MoE block" and silently did nothing (the block's inline
  plain-Linear router was invisible to the installers).
- Kimi-K3 now thinks by default in chat and serve: templates that gate
  thinking on an XTML channel (<|open|>think<|sep|>) were missed by
  mlx-lm's vocab-pair detection, which then forced enable_thinking=False
  and the model answered without reasoning.
- Freed decode-arena and prefill-ring buffers are returned to the OS
  instead of idling in MLX's freed-buffer cache, where the kernel
  compressed them and ran the box to the free-page floor mid-prefill.
- Auto arena sizing credits the prefill ring's bytes now that the two
  time-share the wired budget: a large pinned model no longer sizes its
  decode arena to zero and decodes on the page-cache path with most of
  RAM wired (measured driving the box to the free-page floor).
- Long streamed-expert follow-up turns no longer breach the wired cap:
  rebuilding the prefill ring after decode now borrows the ring's footprint
  from the decode arena (hot experts kept), and the next decode returns it.
  Previously the ring re-allocated on top of the fully wired arena.
- Streamed-expert chat turns no longer stall at the decode-to-prefill
  transition: an expert call routing more distinct experts than the decode
  arena holds is now token-split and served from the arena's read pool
  instead of a CPU page-cache gather (measured 8.5x on a second-turn
  prefill; GMLX_ARENA_SPLIT_MAX_TOKENS caps, 0 disables).
- Non-stream replies that hit `max_tokens` inside a think block now return
  the partial reasoning as `reasoning_content` with empty content, matching
  the streaming path (the raw reasoning previously leaked into `content`).
- `preserve_thinking` now works on plain chat turns: the server keeps
  `reasoning_content` on assistant history messages instead of dropping it
  before the template renders (`GMLX_FAITHFUL_HISTORY=0` restores stock).
- Multi-turn prefix-cache entries from finished server requests now match
  the follow-up turn on thinking and tool-calling models (entries are keyed
  on what the chat template will actually replay; `GMLX_APC_RETIRE_LCP=0`
  restores the old keys).
- Checkpoint-tier memory and disk are bounded: record payload rides a byte
  budget (`GMLX_APC_CKPT_BUDGET_MB`, default 4096), drafter sidecars too
  (`GMLX_SPEC_APC_SIDECAR_BUDGET_MB`, default 512), and interval
  checkpoints on GDN models no longer write recurrent state to disk.
- A finished request's retirement-key memo no longer pins the response
  generator (and its model weights) past a pool unload.
- Quantized-KV (`kv_bits`) prefill no longer runs 1.6-1.9x slower than
  fp16: prefill-width attention now takes the fused flash path
  (`GMLX_KV8_PREFILL_FLASH=0` restores the old behavior).

### Changed

- The DSpark draft-model module (`deepseek_v4_dspark.py`) and the sidecar
  converter are MIT licensed (LICENSE-MIT, SPDX headers); the rest of gmlx
  stays BUSL-1.1.
- The mlx-lm-style model modules (kimi-k3, minimax-m3, hy-v3) and the
  kimi-k3 tests are MIT licensed (LICENSE-MIT, SPDX headers); the rest of
  gmlx stays BUSL-1.1.
- The mlx-kquant floor is 0.3.9 (kimi-k3 zero-copy load and residency ops).
- Informational `[stream]` banners (streaming summary, feeder/arena sizes,
  keep-warm, lookahead, MoE lever confirmations, runtime stats) and the
  `[prefill]` chunk-size note only print under `--verbose`; warnings
  (ignored flags, fallbacks, wedged reads, clamps) stay visible.
- Scaffolded config comments now sit on their own line above live keys
  instead of trailing them (no more wrapped lines on narrow terminals); the
  redundant mmproj `# VLM companion` comment is gone.
- Streamed installs default the every-token-weight residency set and the
  keep-warm heartbeat on; GMLX_GPU_RESIDENT=0 / GMLX_GPU_KEEPWARM=0 disable.
- glm-dsa/DeepSeek-V3.2 sparse decode uses the stock top-k gather again
  (O(index_topk) per step); the mask-path workaround is now opt-in via
  `GMLX_DSV32_MASK_DECODE=1`.
- The server's APC prompt-cache manager is now gmlx-owned, built at model
  load; config `cache.enabled` and a plain `APC_ENABLED=1` both keep working.
- gemma-4 batched decode runs the global (hd512) layers as one ragged
  kernel call per layer instead of a per-row loop (needs mlx-kquant with
  `sdpa_decode_gqa` starts; older wheels keep the loop).
- gemma4 text MTP targets now build gmlx-owned mask/attention classes at
  construction (`GMLX_GEMMA_OWNED=0` reverts to the stock classes plus the
  patch regime; numerics identical either way).
- Quantized-KV (`kv_bits: 8`) decode routes through the fused mlx_kquant
  kernel when available, ~1.4x per attention call at depth
  (`GMLX_QSDPA_KQ=0` restores the stock path).

## [0.1.4] - 2026-07-27

### Added

- `gmlx run --reasoning {show,hide,raw}`: `run` now streams a thinking
  model through the same styled reasoning display as chat (default `show`),
  on the plain, MTP-speculative, and VLM text paths alike.
- Size and RAM-fit verdicts: `validate` and `pull` report a model's total
  size (all shards) and whether it fits this Mac's RAM - comfortable, tight
  (KV-cache headroom), or over (with the `--stream-experts` pointer). Repo
  listings gain per-variant size and fit columns; a tight/over pull prints
  an advisory note but still downloads. `gmlx doctor` gains a `memory` row
  that warns on configured larger-than-RAM models not set to stream.
- `--help-all` on `run` and `chat`: the default `--help` now shows the
  everyday flags with a pointer at the rest; `--help-all` prints the full
  reference. Shell completion still offers every flag.
- A glossary in getting-started.md (GGUF, quant, KV cache, prefill/decode,
  MoE, MTP, ...), a pointer to it from the README opening, and a row for it
  in the docs index.

### Fixed

- A request admitted into a running speculative decode batch was truncated
  at its batchmates' `max_tokens` instead of its own.
- left-padded single-row batches attended their pad tokens as content:
  the stock B=1 batch-cache shortcut extracts a row cache that drops
  `left_padding` while recursing with the unsliced input. The owned
  forward takes the direct masked path instead and matches an unpadded
  reference exactly; the stock defect is pinned by an anti-identity
  test so an upstream fix surfaces.
- Extras now install correctly when gmlx itself was installed with `uv tool`
  or pipx. Those environments are owned by their installer - uv's has no pip
  at all - so `gmlx init`'s "install it now?" failed, and every "not
  installed" message named a `pip install` command that could not work.
  `gmlx.extras` detects the route and issues `uv tool install --force`
  (merging the extras and interpreter already recorded, so nothing is
  dropped), `pipx inject`, or `pip install` as appropriate.
- `gmlx[tts]` on its own could not synthesize: the vendored misaki G2P
  imported torch at module scope, and torch is not a dependency of any gmlx
  extra - it only ever arrived through `gmlx[stt]`'s mlx-whisper. The import
  now happens inside the one class that uses it, which Kokoro never
  constructs, so the voice stack no longer pulls torch at all.
- First speech synthesis no longer shells out to pip. The vendored G2P called
  `spacy.cli.download` for its English pipeline; with no pip in the
  environment spacy answered by exiting the process with no diagnostic. The
  pipeline is fetched from its Hugging Face mirror at a pinned revision
  instead, and an already-installed pipeline still takes precedence.
- The `tts`, `talk`, and `all` extras work on Python 3.14. spacy carried a
  `python_version < '3.14'` marker from when it had no cp314 wheels; it has
  shipped them since, and the stale marker had turned into a silent failure -
  spacy was dropped from the install while the G2P still imported it.
- `gmlx doctor`'s extras check now detects a voice stack that is missing
  spacy, which previously reported as fully installed.

### Changed

- qwen3.5/3.6 text MTP targets run owned gmlx forwards instead of
  runtime patches on the stock mlx-vlm classes, parity-tested against
  the pinned release (greedy tokens identical on every route).
  Multimodal MTP targets are still built stock and keep the patched
  regime; `GMLX_QWEN_OWNED=0` reverts text loads to genuinely stock
  classes for debugging.
- Install docs lead with `uv tool install "gmlx[all]"` / pipx: one command,
  on PATH in every terminal, every optional feature on, no follow-up
  installs. Smaller extra sets and the plain-venv route stay documented.
- `mlx-kquant>=0.3.7`, the first release with a cp314 wheel. Below it a
  Python 3.14 install - what uv and pipx select by default - silently
  compiled the Metal kernels from source.
- Python 3.14 is a supported release: the CI matrix runs it alongside
  3.11-3.13, and it carries the trove classifier. It is what the documented
  `uv tool` and pipx installs select, so it was already the default target.
- The quiet-load `[load]` summary now reads family | size | dominant quant
  | elapsed; the full codec histogram moved to `--verbose`.
- Bare `gmlx serve` with no config says so in the foreground before
  detaching; the ready banner and `gmlx status` count the served models and
  call out a server serving 0 models (with the init/pull/restart recipe)
  instead of reporting a bare "healthy".
- `gmlx chat` with no model now explains the four ways to get one instead
  of dumping the usage block.

## [0.1.2] - 2026-07-26

### Added

- Prefill ticks: while streams are decoding, each admission prefill chunk is
  halved until its predicted wall time fits a stall budget
  (`server.prefill_tick_ms` / `--prefill-tick-ms` / `GMLX_PREFILL_TICK_MS`,
  default 500 ms; 0 = full chunks), bounding the per-chunk decode hitch that
  pacing's average-share arithmetic cannot. Inert with no live decode, so
  single-stream TTFT is unchanged. Measured (27B dense, 14k context, four
  streams): worst inter-token gap 3.6 s -> 109 ms, per-stream decode +80%
  at the contended cell, aggregate throughput and single-stream rates
  unchanged.
- batched decode fuses the attention and MLP projections at load on
  llama and qwen3.5/3.6 text (full-attention layers; GDN layers
  untouched): q/k/v (and gate/up) K-quant wires row-concatenate into
  one matmul per group on the single-position B>=2 path, filling the
  GPU where the separate small-M launches underfill it (llama-8B k/v
  put up 16 threadgroups each). Certified bit-exact against stock on
  Dolphin3-8B and Qwen3.5-9B Q6_K (B=2 greedy logits and tokens
  identical, ragged BatchGenerator tokens identical); B=1 takes the
  stock path exactly (`GMLX_OCCUPANCY_FUSE=0` reverts, read per call).
- at batch width 12 and above the fused MLP also splits down_proj into
  two half-K matmuls plus an add: the single long-K launch craters at
  the M=12 kernel-route cliff (q6_k [4096x14336] serial 224 -> 124
  GB/s) while two overlapping halves hold 165. The add costs one bf16
  rounding, so this path is allclose-not-bit-identical to stock
  (certified: B=12 greedy tokens identical, logits within 1 ulp);
  single-stream traffic never reaches it. Combined step-time win at
  B=16 d64: -11.0% on Dolphin3-8B, -7.1% on Qwen3.5-9B
  (`GMLX_SPLITK_MIN_B` tunes the width, `0` kills the split).
- gemma-4 concurrent decode and speculative verify keep the global layers
  on fused attention: head_dim-512 batched calls at decode width (one
  position) and MTP verify width (2-8 positions) route each stream through
  the single-stream kernels (left padding via per-row K/V tail slices;
  verify blocks via end-aligned causal on the slice) instead of the stock
  materialized fallback, on both load paths (text-only GGUFs via the
  mlx-lm text module, multimodal via the mlx-vlm language module).
  Certified in-process on gemma-4-31b Q6_K: whole-step -8.6% at four
  streams on mixed 8k-14k contexts (tail slices also skip the padded
  prefix short rows would otherwise re-read); -3.4% at two streams at
  uniform 14k; speculative verify -17.5% per verify call at two streams
  with a 3-token block at 10-14k depth (`GMLX_G4_BATCHED_SDPA=0`
  reverts).

### Fixed

- worked around an upstream Metal kernel bug in `mx.fast.rope` (stock
  mlx 0.31.2): with a scalar offset and a single-position batched
  input (B, \*, 1, D) with B > 1, every batch row past the first is
  rotated from out-of-bounds memory (allocator-dependent garbage; the
  CPU path is correct). Scalar means fewer offset entries than batch
  rows: a plain int, a 0-d array (the `mx.array(cache.offset)` wrap in
  mlx-lm's gemma4_text produces one), or a size-1 array. Batched
  serving was never affected -- BatchKVCache passes size-B per-row
  offset arrays, which are correct -- but any plain-KVCache batched
  decode (raw chains, external harnesses) silently corrupted rows past
  the first. The fix wraps `mx.fast.rope` and expands any offset
  carrying fewer entries than the batch dimension to a per-row int32
  array, covering every arch including direct `mx.fast.rope` call
  sites (`GMLX_ROPE_BATCH_FIX=0` reverts; per-variant subprocess
  tripwire tests flag when an mlx upgrade fixes the kernel so the
  workaround can be dropped -- subprocesses because an in-process A/B
  is primed by the fix's own expanded-offset buffer and reads clean).
- the qwen3.5/3.6 batched-verify SDPA seam no longer forwards to the
  stock per-pad-group gather loop whenever the cache carries a
  left-padding attribute: it now bails only on real padding, and when
  padding is real it answers with one SDPA call under a combined
  left-pad + causal boolean mask (bit-exact against the stock loop on
  the bf16 serve path; `GMLX_VERIFY_RAGGED_MASK=0` restores the
  forward). Live verify traffic reaches this seam with the pad
  attribute already cleared and an upstream-built array mask, so this
  hardens the seam against flows that pass pads at verify width rather
  than changing current serve numbers; a one-shot
  `[verify] ragged-pads route:` stderr note reports whenever either
  branch actually fires.
- quantized KV cache (`kv_bits`) no longer crashes concurrent serving on
  grouped-query models: upstream's quantized SDPA applies the batched
  left-pad mask to 5D grouped scores and every B>1 masked call raised a
  broadcast error (single-stream was unaffected). gmlx inserts the missing
  mask axis at both upstream seams (`GMLX_QSDPA_MASK_FIX=0` reverts).

### Changed

- mlx-kquant floor raised to 0.3.6, which ships the M-banded NAX qmm
  routing (BM=32/64-db/128 tiles behind a measured per-codec policy).
  Older wheels still run correctly, but the batched-decode rates
  certified on this release, and the batch-width floor of the down_proj
  split, are calibrated against 0.3.6's routes.
- Batched decode on gated-delta hybrids (qwen3.6 dense) speeds up ~8%: the two
  tiny per-layer decay/gate projections (b/a) are concatenated at load and
  routed through the M-stationary head kernel at batch width 2-8, instead of
  falling onto a full GEMM tile per matvec (~70 us wall each for ~1 MB of
  weights). Token-identical; single-stream decode and prefill unaffected.
  `GMLX_GDN_BA_CAT=0` restores the separate matvecs.
- multimodal gemma-4 decode/verify no longer host-syncs per step: the
  sliding-mask cache probe compares int offsets host-side (array offsets skip
  the probe), and per-layer int rope offsets pass through without a device
  wrap. Array rope offsets keep upstream's snapshot copy: the cache update
  between the key rope and the query rope advances its offset array with an
  in-place `+=` (mx arrays mutate through every handle under augmented
  assignment), so an aliased offset rotates queries one position ahead of
  keys on every batched decode step. A serve-level gate certification caught
  width-cap-gated B>=3 gemma decode degenerating into repetition loops from
  exactly that skew (server-side throughput looked healthy; only the content
  was wrong). Token outputs are bit-identical on the int paths;
  `GMLX_G4_NOSYNC=0` restores upstream behavior. Text-only gemma-4 loads build from the mlx-lm text module, which
  has no per-step host syncs to begin with.
- gemma-4 MTP targets no longer install the three qwen3_5 verify levers
  (module-scoped no-ops on gemma4); the tied quantized head already serves
  verify logits directly.

## [0.1.1] - 2026-07-24

### Added

- Decode-priority prefill pacing: live decode batches keep a share of GPU time
  while admission prefills run (`server.decode_prefill_ratio` /
  `--decode-prefill-ratio`, default 1.0; 0 = stock). Concurrent decode at depth
  no longer stalls behind other requests' prefills: c2 per-stream +77% at 14k,
  ~5x at 50k, c1 unaffected.
- Speculative decoding backs off under concurrency: MTP runs while the live
  decode batch is at or under a per-model width cap, wider batches finish in
  plain decode with the drafter loaded (`models[].speculative_width_cap` /
  `--speculative-width-cap`; per-family default, 0 = uncapped). Mixture-of-experts
  targets default to a single stream and are detected from the loaded model, so
  the default reaches new MoE architectures unaided.
- Unified ragged-plan batched decode for the qwen3_5 family: concurrent streams
  at different depths stay on the fused ragged-attention kernel instead of a
  per-row fallback loop.
- `detect_arch` and `load_tokenizer_from_gguf` promoted to the stable public
  API (`gmlx.__all__`): synthesize the HF tokenizer from GGUF metadata without
  loading the model.
- Lossy MoE decode levers for streamed models: `--moe-miss-shed` drops
  non-resident experts while keeping a configured share of routing mass, and
  `--moe-layer-shed` probabilistically skips routed MoE paths per token.
- GPU keep-warm for streamed decode: `--gpu-keepwarm` (config
  `server.gpu_keepwarm`) holds the GPU clock up between tokens.
- Decode lookahead depth: `GMLX_DECODE_LOOKAHEAD_DEPTH` extends expert
  prestage prediction up to three MoE layers ahead, gated independently per
  layer and depth.
- Hunyuan 3 MoE fusion: routing-scores fold and shared-expert ride-along on
  the fused streaming path.
- MiniMax-M3 streaming enables miss-shed.
- Streaming MoE guide (`docs/streaming.md`) and a `bench/plot-bench.py
  batch-scaling` chart grammar for scheduler A/Bs.
- Chat CLI adds user customizable themes

### Changed

- `--stream-experts` now composes with MTP speculative decoding. Auto-MTP defers
  under `--stream-experts`; explicit `--speculative` opts in.
- Lookahead prestage defaults off for the `glm_moe_dsa` and `deepseek_v32`
  families.
- Feeder and lookahead end-of-run stats print only at `-v` on run and chat.
- `gmlx talk` takes the model as a positional (like `chat`/`run`, replacing
  `--model`) with tab completion, `max_tokens` now unset by default.

### Fixed

- Speculative serving: admitting a request into a live batch could kill every
  request in flight in three ways. A rope-deltas broadcast error on the
  qwen3.5/3.6 prompt path, `'RotatingKVCache' object has no attribute 'rotated'`
  on sliding-window models, and a shared-KV shape mismatch with the gemma
  assistant drafter. Deltas are now zero-padded to the live width, rotating
  caches are lifted to the batch class before the join, and injected rows are
  aligned into the drafter's view at the new width.
- Chat died at the first token with `There is no Stream(gpu, N) in current
  thread` on models carrying precomputed RoPE frequencies (Gemma 4 and other
  scaled-RoPE families).
- Menu bar pid tracking
- MoE expert controls (`--moe-experts` mass, probe, fixed-k, lookahead)
  silently no-opped on Hunyuan 3, whose gate submodule is named `router`.
- Streamed GLM decode could return corrupted output: under async pipelining,
  prestage evictions could overwrite arena slots a still-executing gather was
  reading. Layer outputs are now evaluated before any arena mutation.
- Loading an MTP model for streaming no longer wires the resident buffer set,
  which marched wired memory through the free-page floor on over-RAM targets.
- Miss-shed no longer costs a second per-layer host sync, and streamed decode
  uses the fused GLU pair instead of falling back to the stock triple-gather.

## [0.1.0] - 2026-07-19

First public release: a local inference platform for Apple Silicon that runs
GGUF models natively on MLX with no conversion, built on the companion
[mlx-kquant](https://github.com/asher/mlx-kquant) project's Metal kernels.
The feature surface at this release is documented in the
[README](README.md) and [docs/](docs/README.md); changes are recorded here
from the next release on.

## [0.0.1] - 2026-07-19

Initial public release: packaging and release-pipeline validation.
