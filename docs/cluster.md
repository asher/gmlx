# Clusters

A cluster joins two or more Macs with a Thunderbolt cable so they can
split the layers of one model between them. Use it when a GGUF is too
big for one Mac's memory. Each Mac keeps its own copy of the file and
holds only its share of the layers, passing the hidden state across the
cable on each step.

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

## Quick start

Both Macs need the same versions of gmlx, mlx-kquant and mlx, a running
`gmlx serve` process, and their own copy of the GGUF. Until you pair two
Macs, gmlx listens on no cluster port and runs as a single-Mac server.

1. Connect the Macs with a Thunderbolt cable. macOS configures the
   Thunderbolt Bridge and its addresses automatically.
2. Check that both Macs run the same releases of `gmlx`, `mlx-kquant`
   and `mlx`. Mismatched versions are refused at connect time.
3. Pair the Macs. On the first Mac, run:

   ```sh
   gmlx cluster pair
   ```

   It prints a ten-character code and waits ten minutes. On the second
   Mac, run the same command with that code (or pass `-` to enter it at
   a prompt and keep it out of the process list):

   ```sh
   gmlx cluster pair K7QD2MX9PT
   ```

   If the second Mac cannot find the first automatically, pass `--host`
   and `--port` from the first Mac's output. Pair a third Mac the same
   way with either of the first two. To unpair a Mac later, run
   `gmlx cluster remove NAME` on both sides.
4. Start `gmlx serve` on both Macs. If a server was already running
   before the first pairing, or started before you plugged in the
   cable, restart it so it picks up the pairing keys and bridge address
   (`gmlx restart`, or the `launchctl kickstart -k` command it prints
   for a `--headless` service).
5. Copy the model to the other Mac while both servers are running (the
   other Mac's config must set `cluster.push_dir` or `server.model_dirs`
   so it has a folder to receive files into):

   ```sh
   gmlx cluster push big --to studio
   ```

   `big` can be a model id from your config or a GGUF path. All shards
   of a split GGUF are sent. Re-run the command to resume a stopped
   push.
6. Send a request to either Mac that can serve the model. For a model
   you just pushed, send the request to the Mac you pushed from, because
   a push copies the file without adding a model entry on the other Mac
   (it cannot serve the model directly until its config lists it, or a
   discovery scan picks it up on restart or reload). Whichever Mac
   handles requests keeps the embedding and output head and can hold
   any allowed layer range, even after the peer's layers. When the model
   does not fit on this Mac alone, it splits across the paired Macs
   automatically.

## Check that it worked

Run `gmlx cluster status` to check the bridge, server state and paired
Macs (example output):

```text
laptop (a1b2c3d4): cluster on, a peer is paired; port 8790, bind thunderbolt
Thunderbolt bridge bridge0: up, 169.254.12.34
1 paired Mac:
  studio           169.254.56.78:8790           up, 0.35 ms, Apple M4 Max, 128 GB, gmlx 0.5.14
```

Run `gmlx cluster plan big` to inspect the split before loading
(example output):

```text
/models/Big-Model-Q4_K_M.gguf: llama, 80 layers, legal cuts 1-79
plan at 8192 tokens x 1: split over 2 Macs
  laptop           layers 0-46      weights 28.2 GB, KV 0.9 GB, needs 29.4 GB of 30.0 GB
  studio           layers 47-79     weights 19.8 GB, KV 0.7 GB, needs 20.8 GB of 40.0 GB
why:
  - does not fit this Mac at 8192 tokens x 1: needs 49.9 GB of 30.0 GB
  - the fewest Macs that hold it: 2
  - no profile covers these Macs: the most layers on this Mac
```

When a split loads, the server log prints:

```text
cluster: Big-Model-Q4_K_M.gguf is split over laptop, studio, cut at layer 47
```

See [Tuning and monitoring a cluster](cluster-tuning.md) for planning
flags, benchmarks, pins and per-hop timings.

## Copy a model to another Mac

`gmlx cluster push` copies a GGUF (every shard of a split file) over
the cable into the other Mac's
[`cluster.push_dir`](config.md#clusterpush_dir), which defaults to its
first `model_dirs` folder.

```sh
gmlx cluster push big --to studio
gmlx cluster push big --to studio --verify-only
```

- `--verify-only` checks whether the other Mac already holds the file
  and has free disk space (leaving
  [`cluster.push_reserve_gb`](config.md#clusterpush_reserve_gb) free)
  without sending data.
- A matching copy in `push_dir` or any `model_dirs` folder skips sending.
  A push never overwrites a different file or redirects an existing model
  id.
- Re-run the command to resume a stopped push. `gmlx cluster status` on
  the receiver lists unfinished pushes. For checksum and takeover rules,
  see [Cluster internals](internals/cluster.md).

## Settings

Set node options under [`cluster`](config.md#cluster) and per-model
behavior under [`models.<id>.cluster`](config.md#modelscluster):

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

- Models with `stream:`, `speculative: true`, adapters, `kv_bits`,
  `kv_quant_scheme`, `asr`, or an unsupported `mmproj` stay local (as do
  exported `KV_BITS` or `KV_QUANT_SCHEME`). Under `auto` they load locally
  and under `always` they are refused.
- Splits disable the automatic drafter and disk prefix cache. One Mac
  coordinates each model (either Mac can handle requests, whichever
  layers it runs, except models whose adapter requires layer 0 on the
  coordinator such as Qwen3-VL and Qwen3-Omni).
- `cluster.ctx` sets the context length the plan aims for. When the
  weights fit, the model still splits and runs at the largest context
  its memory allows.
- A model split for temporary memory pressure loads whole again after
  sitting idle for
  [`cluster.rehome_idle_s`](config.md#clusterrehome_idle_s) seconds
  (300 by default) once it fits. Set `0` to disable.

## Supported models

These GGUF architectures split: `deepseek2`, `deepseek4`, `deepseek41`,
`ernie4_5-moe`, `falcon-h1`, `gemma`, `gemma2`, `gemma3`, `gemma4`,
`glm4`, `glm4moe`, `glm5-next`, `glm5next`, `gpt-oss`, `granite`,
`granitehybrid`, `hunyuan-moe`, `hy_v3`, `hy_v4`, `hy_v4_flash`,
`hyv4`, `kimi-k3`, `lfm3`, `llama`, `minimax-m2`, `minimax-m3`,
`mistral3`, `nemochonk`, `nemotron_h_moe`, `phi3`, `qwen2`, `qwen2moe`,
`qwen3`, `qwen3moe`, `qwen35`, `qwen35moe`, `qwen3next`, `qwen3vl`,
`qwen3vlmoe`, `seed_oss` and `smollm3`.

- Mixtral (`llama` with an expert count) and LFM3 decision models do
  not split. DeepSeek-V4, DeepSeek-V4.1, Hy4, Hy4-flash and NemoChonk
  split text only.
- DeepSeek-V4.1 cuts only at layers publishing compressed KV (Flash: 2,
  8, 14 or 20 from 0). Gemma 4 E2B cuts at 1 to 13 and E4B at 1 to 22.
- Vision splits cover Qwen3-VL, Qwen3-Omni (with audio), Kimi K2.5,
  MiniMax M3, Pixtral (Llama or Ministral3) and Llava (Llama). Only the
  coordinator holds the `mmproj`.
- MiniMax M3 merges its indexer sidecar on every Mac (`GMLX_MSA_DISABLE=1`
  runs dense), and all Macs must match.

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
  permission, cable plugged in late, version mismatches and 503 waits.
- [Cluster internals](internals/cluster.md): wire protocol, menu bar
  signing and push checks.
