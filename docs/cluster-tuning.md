# Tuning and monitoring a cluster

This page covers planning, benchmarking, locking placements and
observing a split model across paired Macs. Start with
[Clusters](cluster.md) to pair two Macs and run your first split.

Cluster mode is experimental. See [Clusters](cluster.md) for current
hardware testing status.

- [Plan a split](#plan-a-split)
- [Tune a split](#tune-a-split)
- [Pin a split](#pin-a-split)
- [Watch a split](#watch-a-split)

## Plan a split

`gmlx cluster plan` reads only the GGUF header and shows which layers
each Mac would hold, the memory each share needs against the room
offered, and why the planner chose that cut:

```sh
gmlx cluster plan big
gmlx cluster plan Big-Model-Q4_K_M.gguf --ctx 65536 --width 2
gmlx cluster plan big --nodes laptop,studio --cuts 40
```

A model that fits on this Mac stays here unless you pass `--nodes` or
`--cuts`. Otherwise the planner picks, in order:

1. The fewest Macs.
2. The least estimated time for [`cluster.optimize`](config.md#clusteroptimize)
   (`balanced`, `decode` or `prefill`), using the model's saved profile
   when present or chip estimates before one exists.
3. When times do not distinguish cuts (for example two identical Macs
   with no profile), a cut that puts as much as possible on one paired
   Mac that fits the whole model. This Mac keeps the embedding, the
   output head and the fewest layers allowed.
4. Coordinator position earlier in layer order, then the most layers
   early.

Either Mac can coordinate (handle requests), whichever allowed layer
range it runs. For example, on `studio`, pinning `--nodes laptop,studio`
with `--cuts 40` lets `studio` coordinate and run the later layers while
`laptop` runs layers 0 to 39:

```sh
gmlx cluster plan big --nodes laptop,studio --cuts 40
```

```text
/models/Big-Model-Q4_K_M.gguf: llama, 80 layers, legal cuts 1-79
plan at 32768 tokens x 1: split over 2 Macs
  laptop           layers 0-39      weights 24.0 GB, KV 0.6 GB, needs 25.0 GB of 30.0 GB
  studio           layers 40-79     weights 24.4 GB, KV 0.6 GB, needs 25.4 GB of 40.0 GB (requests, embed/head)
why:
  - split: always splits it (does not fit this Mac at 32768 tokens x 1: needs 49.9 GB of 40.0 GB)
  - nodes pinned: laptop, studio
  - cuts pinned: 40
```

Models such as Qwen3-VL and Qwen3-Omni keep layer 0 on the coordinator
for their early vision features, and HY4-Flash keeps at least one
full-attention layer on the coordinator.

[`models.<id>.cluster.ctx`](config.md#modelsclusterctx) (or `--ctx`)
sets what the plan aims for and is not a hard refusal limit. When the
weights fit on every Mac in a split but the full context does not, the
planner chooses the layout that allows the most context and prints
`(fits up to N tokens)`. KV cache memory is priced at that context for
one request at a time (or `--width`). A paired Mac whose server is
stopped is left out of the plan as down. When a reachable listener
reports RAM without offered memory (for example a waiting
`gmlx cluster pair`), the plan estimates room from its RAM and marks the
line `(estimated)`. A paired Mac makes room by unloading idle models,
leaving models locked in RAM with [`pin: true`](config.md#modelspin)
loaded.

## Tune a split

Chip estimates plus automatic learning (`cluster.learn: true`) pick good
cuts for most setups without running a benchmark. Use
`gmlx cluster bench` when you want measured cuts ahead of time, or want
to compare specific cuts or prefill chunk sizes.

`gmlx cluster bench` times a split model on the running server by
pinning each candidate cut, reloading the model, running one warm
request and then the timed requests. A default cut sweep reloads the
model up to 6 times (the planner's cut plus up to 5 others), which takes
several minutes on 100+ GB models:

```sh
gmlx cluster bench big --save-profile
gmlx cluster bench big --cuts 30 --cuts 40 --out bench.json
gmlx cluster bench big --sweep prefill-step --steps 512,1024,2048
```

Run it while nothing else uses the model. Each candidate waits up to
`--restore-wait` seconds (default 120) for active requests to finish,
and stops without overwriting if another client changes the split pin
mid-run. When the bench finishes, it restores the prior split pin (or
prints the command to restore it and exits with status 1). Run the
server with `--ignore-eos` if you want every timed request to generate
the full `--max-tokens`.

### Profiles and learning

With `--save-profile`, the bench saves each Mac's layer times and each
link's round trip and byte rate under `profiles/` beside `peers.json`.
Profiles key on GGUF contents, so renaming a file keeps its profile.

- `gmlx cluster plan` names the profile it used, or explains why it
  skipped it.
- If a profile covers only some Macs in a split, the planner fills in
  untimed Macs from chip estimates scaled to the timed ones.
- Served traffic also updates profiles when a split closes or reloads
  whole on one Mac (re-homes). Bench runs are excluded from automatic
  learning.
- Set [`cluster.learn`](config.md#clusterlearn) to `false` and remove
  the file under `profiles/` to plan without learned timings.
- [`cluster.optimize`](config.md#clusteroptimize) picks whether cuts
  favor `decode` (token speed), `prefill` (prompt speed) or `balanced`
  (default).

Cluster placement pins and `cluster: never` override profiles.

## Pin a split

Cluster placement pinning locks which Macs and cuts a split uses (this
is separate from residency [`pin: true`](config.md#modelspin), which
keeps a model loaded in RAM).

For a permanent placement across restarts, set `nodes` and `cuts` under
[`models.<id>.cluster`](config.md#modelscluster) in
`~/.config/gmlx/gmlx.yaml`:

```yaml
models:
  big:
    path: Big-Model-Q4_K_M.gguf
    cluster:
      nodes: [laptop, studio]
      cuts: [40]
```

For a temporary pin until the server stops, call `POST /v1/cluster/pin`
(add `-H "Authorization: Bearer <key>"` when `server.api_key` is set):

```sh
curl -X POST http://127.0.0.1:8080/v1/cluster/pin \
  -H "Content-Type: application/json" \
  -d '{"model": "big", "nodes": ["laptop", "studio"], "cuts": [40]}'
```

- A pinned model splits on its next load as under `cluster: always`.
- If no request is using the model, the route unloads it right away.
  Otherwise it answers `"busy": true` and keeps the current split until
  it unloads.
- Send neither `nodes` nor `cuts` (for example `{"model": "big"}`) to
  clear the temporary pin.
- A model with `cluster: never` refuses pins.
- Illegal cuts return 400 with the legal range. Settings that keep a
  model on one Mac (such as `stream:`) return 409 naming the setting.
- A model kept with [`POST /v1/keep`](api.md#endpoints) stays kept when
  the pin reloads it.

## Watch a split

The server exposes four cluster routes under `/v1` (behind `api_key`
when set):

| Route | Answers |
|-------|---------|
| `GET /v1/cluster` | This Mac's settings and bridge, paired Macs, active splits, hosted segments, excluded Macs and pins |
| `POST /v1/cluster/plan` | Same plan JSON as `gmlx cluster plan --json`, accepting `model`, `ctx`, `width`, `nodes` and `cuts` |
| `POST /v1/cluster/pin` | Pin or clear a model's Macs and cuts |
| `GET /v1/cluster/ledger` | Per-hop prefill and decode stage timings, plus each split's `measured` profile summary |

`GET /v1/cluster` checks peers over the cable only when `?check=1` is
passed. When clustering is off, `GET /v1/cluster` and
`GET /v1/cluster/ledger` return `"enabled": false` with the reason,
`POST /v1/cluster/pin` is refused, and `POST /v1/cluster/plan` still
works.

Each hop tracks the last 1024 forwards per phase (reporting count, p50
and p95):

| Field | Measures |
|-------|----------|
| `local_us` | This Mac's layers before the hop |
| `serialize_us` | Packing layer activations into request tensors |
| `rtt_us` | Total request round trip |
| `follower_queue_us` | Wait on the follower's segment thread |
| `follower_compute_us` | Time running the follower's layers |
| `wire_us` | Round trip minus the follower's request-to-reply time |
| `deserialize_us` | Unpacking reply tensors into layer activations |
| `bytes_out`, `bytes_in` | Tensor bytes sent and received |
| `tokens` | Tokens in the activations sent |

The `cluster` section of [`/v1/metrics`](capacity.md#live-metrics)
exposes the same numbers (Prometheus exports them as `gmlx_cluster_*`).
Set [`GMLX_CLUSTER_LOG`](env-vars.md#server) to a file path to append
one CSV row per forward.
