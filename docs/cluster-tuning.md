# Tuning and monitoring a cluster

This page covers planning, benchmarking, pinning and observing a split
model across paired Macs. Start with [Clusters](cluster.md) to pair two
Macs and run your first split.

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

Either Mac can handle requests, whichever allowed layer range it runs.
Models such as Qwen3-VL and Qwen3-Omni keep layer 0 on the coordinator
for their deepstack features, and HY4-Flash keeps at least one
full-attention layer on the coordinator.

`cluster.ctx` (or `--ctx`) sets what the plan aims for and is not a
requirement. When the weights fit on every Mac in a split but the full
context does not, the planner chooses the layout that allows the most
context and prints how many tokens fit. KV cache memory is priced at
that context for one request at a time (or `--width`). A paired Mac
whose server is stopped
is left out of the plan as down. When a reachable listener reports RAM
without `offer_bytes` (for example a waiting `gmlx cluster pair`), the
plan estimates room from its RAM and marks the line `(estimated)`. A
paired Mac makes room by unloading idle models, leaving models marked
[`pin: true`](config.md#modelspin) loaded.

## Tune a split

`gmlx cluster bench` times a split model on the running server by
pinning each arm, reloading, running one warm request and then the
timed requests:

```sh
gmlx cluster bench big --save-profile
gmlx cluster bench big --cuts 30 --cuts 40 --out bench.json
gmlx cluster bench big --sweep prefill-step --steps 512,1024,2048
```

Run it while nothing else uses the model. Each pin waits up to
`--restore-wait` seconds (default 120) for active requests to finish,
and stops without overwriting if another client changes the pin mid-run.
When the bench finishes, it restores the prior pin (or prints the
command to restore it and exits with status 1). Run the server with
`--ignore-eos` if you want every timed request to generate the full
`--max-tokens`.

### Profiles and learning

With `--save-profile`, the bench saves each Mac's layer times and each
link's round trip and byte rate under `profiles/` beside `peers.json`.
Profiles key on GGUF contents, so renaming a file keeps its profile.

- `gmlx cluster plan` names the profile it used, or explains why it
  skipped it.
- If a profile covers only some Macs in a split, the planner fills in
  untimed Macs from chip estimates scaled to the timed ones.
- Served traffic also updates profiles when a split closes or re-homes.
  Bench arms are excluded from automatic learning.
- Set [`cluster.learn`](config.md#clusterlearn) to `false` and remove
  the file under `profiles/` to plan without learned timings.
- [`cluster.optimize`](config.md#clusteroptimize) picks whether cuts
  favor `decode` (token speed), `prefill` (prompt speed) or `balanced`
  (default).
- Set `transport` under a peer's entry in
  [`cluster.peers`](config.md#clusterpeers) to choose how this Mac
  reaches that peer.

Pins and `cluster: never` override profiles.

## Pin a split

Use `POST /v1/cluster/pin` (behind your API key when configured) to pin
a model's Macs, cuts or both until the server stops:

```json
{"model": "big", "nodes": ["laptop", "studio"], "cuts": [40]}
```

- A pinned model splits on its next load as under `cluster: always`.
- If no request is using the model, the route unloads it right away.
  Otherwise it answers `"busy": true` and keeps the current split until
  it unloads.
- Send neither `nodes` nor `cuts` to clear the pin.
- A model with `cluster: never` refuses pins.
- Illegal cuts return 400 with the legal range. Settings that keep a
  model on one Mac (such as `stream:`) return 409 naming the setting.
- A model kept with [`POST /v1/keep`](api.md) stays kept when the pin
  reloads it.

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
| `serialize_us` | Packing the hidden state into request tensors |
| `rtt_us` | Total request round trip |
| `follower_queue_us` | Wait on the follower's segment thread |
| `follower_compute_us` | Time running the follower's layers |
| `wire_us` | Round trip minus the follower's request-to-reply time |
| `deserialize_us` | Unpacking reply tensors into the hidden state |
| `bytes_out`, `bytes_in` | Tensor bytes sent and received |
| `tokens` | Tokens in the hidden state sent |

The `cluster` section of [`/v1/metrics`](capacity.md#live-metrics)
exposes the same numbers (Prometheus exports them as `gmlx_cluster_*`).
Set [`GMLX_CLUSTER_LOG`](env-vars.md#server) to a file path to append
one CSV row per forward.
