# Clusters

A cluster joins two or more Macs with a Thunderbolt cable so they can
split the layers of one model between them. Use it when a GGUF is too
big for one Mac's memory. Each Mac keeps its own copy of the file and
holds only its slice of layers (a segment), passing layer activations
across the cable at each layer boundary (a cut). The Mac that receives
your requests is the coordinator, and each paired Mac holding other
layers for it is a follower.

Cluster mode is experimental. Multi-Mac Thunderbolt operation, macOS
Local Network permission and menu bar app re-signing have not yet been
tested on real two-Mac hardware. Existing tests run on one Mac over
loopback (two-process tests on CPU only).

- [Quick start](#quick-start)
- [Check that it worked](#check-that-it-worked)
- [Copy a model to another Mac](#copy-a-model-to-another-mac)
- [Settings](#settings)
- [When a model splits](#when-a-model-splits)
- [Supported models](#supported-models)
- [Security](#security)
- [Next steps](#next-steps)

## Quick start

Both Macs need the same releases of gmlx, mlx-kquant and mlx, a running
`gmlx serve` process, and their own copy of the GGUF. Until you pair two
Macs, gmlx listens on no cluster port and runs as a single-Mac server.

1. Connect the Macs with a Thunderbolt cable. macOS sets up the
   Thunderbolt Bridge and its link-local addresses automatically. If
   `gmlx cluster status` later shows no bridge address, check System
   Settings, Network, Thunderbolt Bridge (and macOS Firewall if enabled).
2. Run `gmlx doctor` on both Macs and check that `gmlx`, `mlx-kquant`
   and `mlx` report the same versions. Mismatched versions are refused at
   connect time.
3. Pair the Macs. Pairing works whether `gmlx serve` is running or
   stopped. On the first Mac (say `laptop`), run:

   ```sh
   gmlx cluster pair
   ```

   It prints a ten-character code, triggers the macOS Local Network
   permission prompt if macOS has not granted it yet (click Allow), and
   waits ten minutes. On the second Mac (say `studio`), run the same
   command with that code (or pass `-` to enter it at a prompt and keep
   it out of the process list):

   ```sh
   gmlx cluster pair K7QD2MX9PT
   ```

   Each Mac saves the other under a lowercase name derived from its
   macOS Computer Name (for example `paired with studio`). If the second
   Mac cannot find the first automatically, pass `--host` and `--port`
   from the first Mac's output. Pair a third Mac the same way with
   either of the first two. To unpair a Mac later, run
   `gmlx cluster remove NAME` on both sides.
4. Set up the second Mac's config and start `gmlx serve` on both Macs.
   The config lives at `~/.config/gmlx/gmlx.yaml`. On a fresh second Mac
   with no config yet, give it a folder to hold pushed GGUF files before
   starting the server:

   ```sh
   mkdir -p ~/models
   gmlx init --models-dir ~/models
   gmlx serve
   ```

   The second Mac does not need a `models:` entry for a GGUF to hold
   layers for the first Mac, only a folder in `cluster.push_dir` or
   `server.model_dirs`. On the first Mac, make sure your large model is
   configured in `~/.config/gmlx/gmlx.yaml`. If `gmlx init`, `gmlx pull`
   or `gmlx sync-models` added `stream: experts` under that model because
   it exceeded one Mac's RAM, remove the `stream: experts` line so it
   can split instead of streaming from disk. Then start `gmlx serve` on
   the first Mac.

   If either server was already running before the first pairing, or
   started before you plugged in the cable, restart it using the exact
   command `gmlx cluster pair` prints (`gmlx restart`, or
   `launchctl kickstart -k` for a `--headless` service).
5. Copy the model from the first Mac to the second while both servers
   are running:

   ```sh
   gmlx cluster push big --to studio
   ```

   `big` can be a model id from your config or a GGUF path. You can omit
   `--to studio` when only one Mac is paired. All shards of a split GGUF
   are sent, and re-running the command resumes a stopped push.
6. Send a request to the first Mac's server:

   ```sh
   gmlx chat big
   ```

   Or call the HTTP API directly:

   ```sh
   curl http://127.0.0.1:8080/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"model":"big","messages":[{"role":"user","content":"Hello"}]}'
   ```

   Only `gmlx serve` splits models. `gmlx chat big` connects to your
   running server, while `gmlx run big` and `gmlx chat Big-Model.gguf`
   load locally in one process and never split. For a model you pushed
   with `gmlx cluster push`, send requests to the Mac you pushed from,
   because a push copies the file without adding a `models:` entry on
   the other Mac (it cannot serve requests for that model directly until
   its config lists it or `gmlx sync-models` adds it). Whichever Mac
   coordinates the request keeps the embedding and output head and can
   run any allowed layer range, even after the follower's layers.

## Check that it worked

Run `gmlx cluster status` to check the bridge, active splits and paired
Macs (example output while `big` is loaded):

```text
laptop (a1b2c3d4): cluster on, a peer is paired; port 8790, bind thunderbolt
Thunderbolt bridge bridge0: up, 169.254.12.34
1 active split:
  big: laptop layers 0-46 (requests), studio layers 47-79
1 paired Mac:
  studio           169.254.56.78:8790           up, 0.35 ms, Apple M4 Max, 128 GB, gmlx 0.5.14
```

Run `gmlx cluster plan big` to inspect the split before loading
(example output):

```text
/models/Big-Model-Q4_K_M.gguf: llama, 80 layers, legal cuts 1-79
plan at 8192 tokens x 1: split over 2 Macs
  laptop           layers 0-46      weights 28.2 GB, KV 0.9 GB, needs 29.4 GB of 30.0 GB (requests, embed/head)
  studio           layers 47-79     weights 19.8 GB, KV 0.7 GB, needs 20.8 GB of 40.0 GB
estimated token time 22.4 ms
why:
  - does not fit this Mac at 8192 tokens x 1: needs 49.9 GB of 30.0 GB
  - the fewest Macs that hold it: 2
  - cuts chosen for the least sum of token time and prefill time per 2048-token chunk, each over its time on this Mac alone, weighted 0.5 and 0.5 from the chip estimates, then the most layers on this Mac
```

Because `gmlx serve` runs in the background by default, check its log
with `gmlx logs`. When a split loads, the log prints:

```text
cluster: Big-Model-Q4_K_M.gguf is split over laptop, studio, cut at layer 47
```

See [Tuning and monitoring a cluster](cluster-tuning.md) for planning
flags, benchmarks, pins and per-hop timings.

## Copy a model to another Mac

`gmlx cluster push` copies a GGUF (every shard of a split file) over
the cable into the other Mac's
[`cluster.push_dir`](config.md#clusterpush_dir), which defaults to its
first `server.model_dirs` folder.

```sh
gmlx cluster push big --to studio
gmlx cluster push big --to studio --verify-only
```

- `--verify-only` checks whether the other Mac already holds the file
  and has free disk space (leaving
  [`cluster.push_reserve_gb`](config.md#clusterpush_reserve_gb) free)
  without sending data.
- A matching copy in `push_dir` or any `server.model_dirs` folder skips
  sending. A push never overwrites a different file or redirects an
  existing model id.
- If you copy a GGUF manually (for example over an external SSD) instead
  of using `gmlx cluster push`, keep the exact filename and place it
  directly in the other Mac's `cluster.push_dir` or `server.model_dirs`
  root, not inside a subfolder. If it sits in a subfolder, run
  `gmlx sync-models` on that Mac so its server knows the folder.
- Re-run `gmlx cluster push` to resume a stopped push.
  `gmlx cluster status` on the receiver lists unfinished pushes. For
  checksum and takeover rules, see [Cluster internals](internals/cluster.md).

## Settings

Set node options under [`cluster`](config.md#cluster) and per-model
behavior under [`models.<id>.cluster`](config.md#modelscluster) in
`~/.config/gmlx/gmlx.yaml`:

```yaml
cluster:
  name: laptop
models:
  big:
    path: Big-Model-Q4_K_M.gguf
    cluster: auto
  small:
    path: Small-Model-Q4_K_M.gguf
    cluster: never
```

- `auto` (default) splits only when the model does not fit here.
  `never` keeps it local. `always` forces a split and refuses to load
  if none can be made.
- `cluster.coordinate: never` lets a Mac hold layers for peers without
  splitting its own models. `GMLX_CLUSTER=0` or `gmlx serve --no-cluster`
  turns clustering off for one process.
- `POST /v1/reload` or `kill -HUP` can start an off cluster with new
  settings. Stopping a running cluster requires a restart.

See [Configuration](config.md#cluster) for all 21 settings and
[CLI reference](cli.md#gmlx-cluster) for every flag.

## When a model splits

On a cold load, `gmlx serve` keeps models that fit locally and splits
models that do not across paired Macs holding a matching copy (matched
by metadata, tensor table, sizes and sampled data). If no split can be
made, it loads locally and logs why (naming `gmlx cluster push` when a
Mac lacks the file).

- Models with `stream:` (including `stream: experts` written by
  discovery), `speculative: true`, adapters, `kv_bits`,
  `kv_quant_scheme`, `asr`, or an unsupported `mmproj` stay local (as do
  exported `KV_BITS` or `KV_QUANT_SCHEME`). Remove `stream: experts`
  from a large MoE entry in `gmlx.yaml` and reload if you want it to
  split. Under `auto` these entries load locally and under `always` they
  are refused.
- Splits disable the automatic drafter and disk prefix cache. One Mac
  coordinates each model (either Mac can handle requests, whichever
  layers it runs, except models whose adapter requires layer 0 on the
  coordinator such as Qwen3-VL and Qwen3-Omni).
- [`models.<id>.cluster.ctx`](config.md#modelsclusterctx) sets the
  context length the plan aims for. When weights fit across the Macs
  but the full context does not, the model still splits, runs at the
  largest context its memory allows, and prints `fits up to N tokens`
  in `gmlx cluster plan` and the load log.
- When weights alone are slightly larger than the Macs' default GPU
  memory limits, raising `iogpu.wired_limit_mb` on one or both Macs
  gives the planner more room (see
  [The GPU memory limit](memory.md#the-gpu-memory-limit)). Setting
  `GMLX_OVERCOMMIT=1` on a Mac bypasses its weight-fit check, but
  loading past real RAM can trigger heavy swap or freeze macOS.
- A model split for temporary memory pressure reloads whole on one Mac
  (re-homes) after sitting idle for
  [`cluster.rehome_idle_s`](config.md#clusterrehome_idle_s) seconds
  (300 by default) once it fits. Set `0` to disable.

## Supported models

Run `gmlx cluster plan <model>` to check whether a model splits (or
`gmlx validate <file>` to inspect its GGUF architecture). Supported
families include Llama, Mistral 3 / Ministral 3, Qwen2 / Qwen2.5 / Qwen3
/ Qwen3.5 / Qwen3-Next, Gemma 1 to 4, DeepSeek-V2 / V3 / V4 / V4.1,
GLM-4 / GLM-5.3-Flash, MiniMax M2 / M3, Nemotron-H, NemoChonk,
Hunyuan / Hy3 / Hy4 / Hy4-flash, Kimi K2.5 / K3, Granite / Granite
Hybrid, Falcon-H1, Phi-3, ERNIE 4.5, GPT-OSS, LFM3, Seed-OSS and
SmolLM3.

Exact GGUF architectures that split: `deepseek2`, `deepseek4`,
`deepseek41`, `ernie4_5-moe`, `falcon-h1`, `gemma`, `gemma2`, `gemma3`,
`gemma4`, `glm4`, `glm4moe`, `glm5-next`, `glm5next`, `gpt-oss`,
`granite`, `granitehybrid`, `hunyuan-moe`, `hy_v3`, `hy_v4`,
`hy_v4_flash`, `hyv4`, `kimi-k3`, `lfm3`, `llama`, `minimax-m2`,
`minimax-m3`, `mistral3`, `nemochonk`, `nemotron_h_moe`, `phi3`,
`qwen2`, `qwen2moe`, `qwen3`, `qwen3moe`, `qwen35`, `qwen35moe`,
`qwen3next`, `qwen3vl`, `qwen3vlmoe`, `seed_oss` and `smollm3`.

- Prominent families that do not split yet include Qwen3.8-Flash-Next
  (`qwen4exp`), GLM-5.2 (`glm-dsa`), Muse Spark, Muse Glimmer, Beam-1.0,
  Mixtral (`llama` with an expert count) and LFM3 decision models.
- DeepSeek-V4, DeepSeek-V4.1, Hy4, Hy4-flash and NemoChonk split text
  only.
- DeepSeek-V4.1 cuts only at layers that publish KV state (Flash: 2, 8,
  14 or 20 from 0). Gemma 4 E2B cuts at 1 to 13 and E4B at 1 to 22.
- Vision splits cover Qwen3-VL, Qwen3-Omni (with audio), Kimi K2.5,
  MiniMax M3, Pixtral (Llama or Ministral3) and Llava (Llama). Only the
  coordinator holds the `mmproj` vision encoder file.
- MiniMax M3 merges its companion indexer file on every Mac
  (`GMLX_MSA_DISABLE=1` runs dense attention), and all Macs must match.

## Security

Pairing keys sit in `~/.local/share/gmlx/cluster/peers.json` (or under
`$XDG_DATA_HOME`), readable only by your user (`gmlx doctor` checks).
Each link authenticates both sides, then sends unencrypted traffic, so
use a direct Thunderbolt cable between your own Macs rather than Wi-Fi
or Ethernet via [`cluster.bind`](config.md#clusterbind). Each pair
allows up to 16 links. Without [`server.api_key`](config.md#serverapi_key),
`GET /v1/cluster?check=1` rejects cross-site browser requests.

## Next steps

- [Tuning and monitoring a cluster](cluster-tuning.md): plan, bench,
  profiles, pins and per-hop timings.
- [Troubleshooting](troubleshooting.md#clusters): Local Network
  permission, `stream: experts`, cable plugged in late, tight memory,
  version mismatches and 503 waits.
- [Cluster internals](internals/cluster.md): wire protocol, menu bar
  signing and push checks.
