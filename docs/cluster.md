# Clusters

A cluster joins two or more Macs with a Thunderbolt cable so they can
split the layers of one model between them. Each Mac keeps its own copy
of the GGUF and holds only its slice of layers (a segment), passing
layer activations across the cable at each layer boundary (a cut). The
Mac that receives your requests is the coordinator, and each paired Mac
holding other layers for it is a follower.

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
`gmlx serve` process, and their own copy of the GGUF. In the steps
below, the first Mac (`laptop`) is the one you will send requests to,
and the second Mac (`studio`) hosts extra layers.

1. Connect the Macs with a Thunderbolt cable. macOS configures the
   Thunderbolt Bridge automatically. If `gmlx cluster status` later
   shows no bridge address, check System Settings, Network, Thunderbolt
   Bridge (and macOS Firewall if enabled).
2. Run `gmlx doctor` on both Macs and verify `gmlx`, `mlx-kquant` and
   `mlx` match. Mismatched versions are refused at connect time.
3. Pair the Macs (works whether `gmlx serve` is running or stopped). On
   the first Mac, run:

   ```sh
   gmlx cluster pair
   ```

   It prints a ten-character code and waits ten minutes. If macOS asks
   to allow local network access, click Allow (Terminal, SSH and root
   sessions get no prompt). On the second Mac, run:

   ```sh
   gmlx cluster pair K7QD2MX9PT
   ```

   Pass `-` instead of the code to enter it at a prompt. Each Mac saves
   the other under a lowercase name from its macOS Computer Name (for
   example `studio`). Pass `--host` and `--port` from the first Mac's
   output if automatic discovery does not find it. Run
   `gmlx cluster remove NAME` on both sides to unpair.
4. Set up the second Mac's config (`~/.config/gmlx/gmlx.yaml`) and start
   `gmlx serve` on both Macs. On a fresh second Mac with no config yet,
   create a folder for pushed files and start the server (it needs no
   `models:` entry to hold layers for the first Mac):

   ```sh
   mkdir -p ~/models
   gmlx init --models-dir ~/models
   gmlx serve
   ```

   On the first Mac, delete any discovery-added `stream: experts` line
   from your large MoE model in `~/.config/gmlx/gmlx.yaml` so it splits
   instead of streaming from disk, then start `gmlx serve`. If either
   server was already running before pairing or before you plugged in
   the cable, restart it with the command `gmlx cluster pair` prints.
5. Copy the model from the first Mac to the second while both servers
   are running (omit `--to studio` when only one Mac is paired):

   ```sh
   gmlx cluster push big --to studio
   ```

   `big` can be a config model id or a GGUF path. All shards of a split
   GGUF are sent, and re-running the command resumes a stopped push.
6. Send a request to the first Mac's server (`gmlx chat big`, or via
   the HTTP API):

   ```sh
   gmlx chat big
   curl http://127.0.0.1:8080/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"model":"big","messages":[{"role":"user","content":"Hello"}]}'
   ```

   Only `gmlx serve` splits models (`gmlx run` and file-path `gmlx chat`
   stay local). For a model you pushed with `gmlx cluster push`, send
   requests to the Mac you pushed from, because a push copies the file
   without adding a `models:` entry on the other Mac.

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

Run `gmlx cluster plan big` to inspect the split before loading:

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

Check background server logs with `gmlx logs`. When a split loads, it
logs:

```text
cluster: Big-Model-Q4_K_M.gguf is split over laptop, studio, cut at layer 47
```

## Copy a model to another Mac

`gmlx cluster push` sends a GGUF (all shards) into the other Mac's
[`cluster.push_dir`](config.md#clusterpush_dir) (default: its first
`server.model_dirs` folder). Pass `--verify-only` to check presence and
free disk space (keeping
[`cluster.push_reserve_gb`](config.md#clusterpush_reserve_gb) free)
without sending data.

- A matching copy in `push_dir`, any `server.model_dirs` folder, or a
  configured model's folder skips sending. A push never overwrites a
  different file or redirects an existing model id.
- If you copy a GGUF manually instead of pushing, keep the exact
  filename in `push_dir` or a `server.model_dirs` root, or run
  `gmlx sync-models` on that Mac if it sits in a subfolder so both
  splits and `gmlx cluster push` find it.
- Re-run `gmlx cluster push` to resume a stopped push.
  `gmlx cluster status` on the receiver lists unfinished pushes.

## Settings

Set node options under [`cluster`](config.md#cluster) and per-model
options under [`models.<id>.cluster`](config.md#modelscluster) in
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

`auto` (default) splits only when the model does not fit here, `never`
keeps it local, and `always` forces a split or refuses to load.
`cluster.coordinate: never` lets a Mac host layers without splitting its
own models. `GMLX_CLUSTER=0` or `gmlx serve --no-cluster` turns
clustering off for one process. `POST /v1/reload` or `kill -HUP` can
start an off cluster, and stopping a running cluster requires a restart.
See [Configuration](config.md#cluster) and
[CLI reference](cli.md#gmlx-cluster).

## When a model splits

On a cold load, `gmlx serve` splits models that do not fit locally
across paired Macs holding a matching copy.

- Models with `stream:` (including `stream: experts` from discovery),
  `speculative: true`, adapters, `kv_bits`, `kv_quant_scheme`, `asr` or
  an unsupported `mmproj` stay local under `auto` and are refused under
  `always`. Remove `stream: experts` and reload to split a large MoE.
- Splits disable the automatic drafter and disk prefix cache. Either Mac
  can coordinate any allowed layer range (models such as Qwen3-VL and
  Qwen3-Omni keep layer 0 on the coordinator).
- [`models.<id>.cluster.ctx`](config.md#modelsclusterctx) sets the
  target context. When weights fit but the full context does not, the
  model still splits and runs at the largest context its memory allows
  (`fits up to N tokens`). If weights alone do not fit, see
  [Troubleshooting](troubleshooting.md#no-split-over-the-paired-macs-holds-the-weights).
- A model split for temporary memory pressure reloads whole (re-homes)
  after [`cluster.rehome_idle_s`](config.md#clusterrehome_idle_s)
  seconds idle (300 by default, or `0` to disable) once it fits.

## Supported models

Run `gmlx cluster plan <model>` to check whether a model splits (or see
the `Cluster` column in [Supported architectures](arch-coverage.md) for
every exact GGUF architecture name). Supported families include Llama,
Mistral 3 / Ministral 3, Qwen2 / Qwen2.5 / Qwen3 / Qwen3.5 / Qwen3.6 /
Qwen3-Next, Gemma 1 to 4, DeepSeek-V2 / V3 / V4 / V4.1, GLM-4 /
GLM-5.3-Flash, MiniMax M2 / M3, Nemotron-H, NemoChonk, Hunyuan / Hy3 /
Hy4 / Hy4-flash, Kimi K2.5 / K3, Granite / Granite Hybrid, Falcon-H1,
Phi-3, ERNIE 4.5, GPT-OSS, LFM3, Seed-OSS and SmolLM3.

- Not yet split: Qwen3.8-Flash-Next, GLM-5.2, Muse Spark, Muse Glimmer,
  Beam-1.0, Mixtral (`llama` with an expert count) and LFM3 decision
  models. DeepSeek-V4, DeepSeek-V4.1, Hy4, Hy4-flash and NemoChonk split
  text only.
- Vision splits cover Qwen3-VL, Qwen3-Omni (with audio), Kimi K2.5,
  MiniMax M3, Pixtral and Llava. Only the coordinator holds `mmproj`.
- DeepSeek-V4.1 cuts only at KV-publishing layers (Flash: 2, 8, 14 or
  20). Gemma 4 E2B cuts at 1 to 13 and E4B at 1 to 22. MiniMax M3 merges
  its companion indexer file on every Mac (`GMLX_MSA_DISABLE=1` must
  match).

## Security

Pairing keys sit in `~/.local/share/gmlx/cluster/peers.json` (or under
`$XDG_DATA_HOME`), readable only by your user (`gmlx doctor` checks).
Each link authenticates both sides, then sends unencrypted traffic, so
use a direct Thunderbolt cable between your own Macs rather than Wi-Fi
or Ethernet via [`cluster.bind`](config.md#clusterbind).

## Next steps

- [Tuning and monitoring a cluster](cluster-tuning.md): plan, bench,
  profiles, pins and per-hop timings.
- [Troubleshooting](troubleshooting.md#clusters): Local Network
  permission, `stream: experts`, tight memory, cable plugged in late,
  version mismatches and 503 waits.
- [Cluster internals](internals/cluster.md): wire protocol, menu bar
  signing and push checks.
