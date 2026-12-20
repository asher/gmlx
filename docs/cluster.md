# Clusters

Cluster mode is experimental. Multi-Mac Thunderbolt operation and macOS Local
Network permission and menu bar app re-signing have not yet been tested on
real two-Mac hardware. Existing multi-node tests run CPU-only over loopback.

A cluster is two or more Macs joined by a Thunderbolt cable that split the
layers of one model between them, so a model too big for one Mac runs.
Each Mac reads its own copy of the GGUF and holds only its share of the
layers. The Mac that serves the request holds the first layers and sends
the hidden state across the cable to the next Mac for the rest.

A Mac with no other Mac paired runs as it does without clusters. Nothing
listens and nothing is offered on the network until you pair.

## Connect the cable

Join the Macs with a Thunderbolt cable. macOS gives each end of the cable a
network interface, the Thunderbolt Bridge, and an address of its own on
it, with no setup. `gmlx cluster status` shows the bridge and its
addresses:

```sh
gmlx cluster status
```

The cluster port listens on the Thunderbolt Bridge and on loopback only,
never on Wi-Fi or Ethernet, unless [`cluster.bind`](config.md#clusterbind)
names another interface.

## Pair two Macs

Pairing makes each Mac trust the other. On the first Mac, run:

```sh
gmlx cluster pair
```

It prints a ten-character code and waits ten minutes. On the second Mac,
run the same command with that code:

```sh
gmlx cluster pair K7QD2MX9PT
```

The second Mac finds the first on the Thunderbolt Bridge, both prove
that they hold the code, and each stores a key for the other. The code
works once and is never stored. When a gmlx server takes the pairing, as
below, a key made from the code waits in a file only your user can read,
and goes when the pairing ends. Where the second Mac does not find the
first, pass the address and port that the first Mac printed, as the [CLI
reference](cli.md#gmlx-cluster) shows.

A code on the command line shows in the list of running processes,
which other accounts on the Mac can read. To keep it out, pass `-` and
type the code at the prompt, or send it on stdin:

```sh
gmlx cluster pair -
```

Pair a third Mac the same way with either of the first two. Each pair of
Macs that link directly needs its own pairing. When a gmlx server on the
first Mac holds the cluster port, `gmlx cluster pair` hands its code to
that server and prints the address and port to pass all the same.

A server that started before this Mac's first pairing runs with its
cluster off. Both pair commands end a first pairing by naming the
restart that starts it: `gmlx restart --port N`, with `--host H` for a
server bound to an address other than 127.0.0.1, for each background or
`gmlx service` server on this Mac, or the `launchctl kickstart -k`
command for a `--headless` one. A server whose cluster already runs, or
is off for another reason such as `cluster.enabled: false` or
`GMLX_CLUSTER=0`, is not named. gmlx cannot see a `gmlx serve` in a
terminal, so one line always says to stop it and start it again. A reload of the server,
`POST /v1/reload` or `kill -HUP`, also starts its cluster, with the
`cluster` settings of the config it just read. A reload never stops a
running cluster: to turn it off with `cluster.enabled: false`, restart
the server.

Where the gmlx menu bar app is on disk, the first pairing also gives it
the Local Network keys it needs, and `gmlx restart` does the same where
the cluster is on by `cluster.enabled`. The menu bar's Restart item does
not add the keys to the app it runs as, and says once which
`gmlx restart` to run in a terminal. A start or a reload of the server
adds no keys either. When the cluster starts in a server that runs as
the gmlx app, and the app lacks the keys, the server log says how to add
them. The menu bar says it too, once, after its login start, its Start
item or Save & Reload. A server started in a terminal, or by a menu bar
that a terminal started, does not run as the app. A Mac whose menu bar never ran
takes the keys when it first starts. That signs the app again, so macOS asks once more
for the microphone and notification permissions it gave it, when the
menu bar next starts. The command prints the line that restarts a
running menu bar now. A Mac with no peer paired keeps the app as it was.
Once the app has the keys it keeps them, so removing the last peer or
`GMLX_CLUSTER=0` never signs it again.

## See the paired Macs

`gmlx cluster status` prints this Mac's name, whether the cluster is on,
and for each paired Mac whether it answers, with its chip, RAM, gmlx
version and the round trip over the cable. A paired Mac answers only while
a gmlx process there holds the cluster port. When this Mac's cluster is on
and its gmlx server runs with its cluster off because it started before
the first pairing, one line says so with the restart that starts it, as
`pair` names it.

macOS asks once whether the app that runs gmlx may reach the local
network, and holds the cable's traffic back until it is allowed. The app
is the terminal app a command runs in, such as iTerm2, and gmlx for the
server of `gmlx service`. `gmlx cluster pair` makes macOS ask for the app
it runs in as the pairing starts, and the server makes it ask for its own
app as its cluster starts, so each prompt shows then rather than at a
split's first request; a pairing that fails stays up a few seconds so the
prompt can show. `gmlx doctor` names the app that holds the permission.

When a Mac takes the connection over a link-local address, such as the
Thunderbolt Bridge's, and never answers, `pair` and `status` add a hint
naming that app, and `pair` adds it when it finds no Mac waiting to
pair. The server's line about a paired Mac it leaves out names the
permission in the same case. Turn the permission on in System Settings, Privacy and Security,
Local Network.

Launchd daemons, programs run as root, and tools run from Terminal or
over SSH need no Local Network permission. An app or a login item, such
as the menu bar app or the agent of `gmlx service install --headless`,
does.

To forget a Mac, remove it by name on each side:

```sh
gmlx cluster remove studio
```

No restart is needed. The links of a removed Mac close at their next
request, and so do those of a Mac paired again with a new code.

## Plan a split

`gmlx cluster plan` shows which layers of a model each Mac would hold, what
each share needs in memory against the room that Mac offers, and the
reason for each choice. It reads only the GGUF's header:

```sh
gmlx cluster plan big
gmlx cluster plan Big-Model-Q4_K_M.gguf --ctx 65536
gmlx cluster plan big --nodes studio,laptop --cuts 40
```

A model that fits this Mac stays here. Otherwise the plan prefers, in
order:

1. The fewest Macs.
2. The least estimated time, from a [profile](#tune-a-split) of the
   model or the chips' estimates, for what `optimize` favors.
3. When the times do not tell the cuts apart, for example two Macs of one
   chip and no profile, one Mac that fits the whole model: this Mac keeps
   the embedding, the output head and the fewest layers it may, and that
   Mac holds the rest. A paired Mac faster than this one that fits the
   whole model gets this cut from the times.
4. The most layers on this Mac.

The KV of each layer is priced at the model's context, or at `--ctx`, for
one request at a time, or `--width`. A paired Mac whose server is not
running quotes no room, so its room is estimated from its RAM and the
plan says so. A paired Mac makes room for its layers by unloading the
models it holds that no request is using; a model there with
[`pin: true`](config.md#modelspin) stays loaded. `--nodes` and `--cuts`
pin the Macs and the cuts as a model's
[`cluster`](config.md#modelscluster) key does, and plan a split even for
a model that fits here.

## Tune a split

`gmlx cluster bench` measures a split model on the server running on
this Mac, and saves what it measured as the model's profile:

```sh
gmlx cluster bench big --save-profile
gmlx cluster bench big --cuts 30 --cuts 40 --out bench.json
gmlx cluster bench big --sweep prefill-step --steps 512,1024,2048
```

Each arm pins a placement, reloads the model at it and times its
requests, after one warm request it does not count. Loading the model
may unload other models no request is using. The bench prints each arm's
time to the first token and its prefill and decode rates, then puts back
the pin the model had. Run it while nothing else uses the model: a pin
waits for the model's requests to end, for at most `--restore-wait`
seconds, and when another client changes the pin during the bench, the
bench stops and leaves that pin. If the old pin cannot be put back, the
bench prints the command that does it and exits with status 1. A request
ends at the end of its text or at `--max-tokens`; run the server with
`--ignore-eos` to time every request at the same length.

With `--save-profile` it writes each Mac's layer times and each link's
round trip and rate to the model's profile, in `profiles/` beside the
pairing keys. The planner reads it at the model's next load, and
`gmlx cluster plan` names it, and says when the plan does not use it and
why: a faster Mac gets more layers. A profile belongs to the GGUF's
contents, so a renamed file keeps it. One that cannot be read is skipped
with one line, and the plan is made without it. When a profile times
only some of the Macs a split could use, the planner fills in each
untimed Mac from its chip estimates, scaled to the timed Macs. A
partial profile is skipped only when an untimed Mac has no chip
estimate. Pins and `cluster: never` win over any profile.

Served requests tune it too: when a split model unloads, or loads whole
on its Mac once it fits there again, the times its requests measured
are folded into its profile, and the next load plans from them; the
bench's own arms are not. To plan without a profile, set
[`learn: false`](config.md#clusterlearn) in the `cluster` block and
delete the file. Before a model has a profile, the planner gives a Mac of a
slower chip fewer layers, from the chip's memory bandwidth and GPU cores.

A profile times prompts and tokens apart, and a Mac can be fast at one
and slow at the other: one without neural accelerators in its GPU falls
further behind on prompts. `optimize` in the `cluster` block, or in a
model's `cluster` key, picks what the cuts favor: `decode` for token
speed, `prefill` for prompt speed, or `balanced`, the default, for both
([config](config.md#clusteroptimize)).

Each link is timed on its own, by its transport: a Mac on a slower cable
costs its hop more, most of all on prompts, whose hidden states are
large. `transport` under a Mac's name in `cluster.peers` sets how this
Mac reaches it ([config](config.md#clusterpeers)).

## Copy a model to another Mac

Each Mac reads its own copy of the GGUF. `gmlx cluster push` copies one
over the cable to a paired Mac whose gmlx server is running:

```sh
gmlx cluster push big --to studio
gmlx cluster push Big-Model-Q4_K_M-00001-of-00003.gguf --to studio
gmlx cluster push big --to studio --verify-only
```

The file keeps its name and goes into the other Mac's
[`push_dir`](config.md#clusterpush_dir), by default its first
`model_dirs` folder. A split GGUF sends every shard. The other Mac
writes nothing outside that folder and refuses a name with a folder in
it, one that starts with a dot, or one that is not a `.gguf`. Before it
takes a byte, it checks that its disk holds the file, what the other
pushes to that disk have still to send, and
[`push_reserve_gb`](config.md#clusterpush_reserve_gb) more, and refuses
with the numbers when it does not. A part file it is about to start over
counts as free.

The data lands in `NAME.push.part`, with `NAME.push.json` beside it
recording how much reached the disk and a CRC-32 of each 64 MiB of it. A
push that stops, from a dropped cable or Ctrl-C, resumes when you run
the same command again: the other Mac reads the part back against those
CRC-32s and resumes from its first damaged block. When the old
connection is still open there, as after a power loss or a pulled cable,
the new push from the same Mac takes its place. So does a second push of
the same file from the same Mac while the first waits between two steps:
the first then ends with a closed connection, and running it again
resumes the copy. An old connection that has sent nothing for
[`timeout_s`](config.md#clustertimeout_s) is hung up by the next push
from any Mac that names its file or writes to its disk, which takes its
file name and its disk space; running the old push again resumes it.
`gmlx cluster status` there lists the part files of pushes that did not
finish. A part file that no push has added to for 7 days is removed when
the next push starts in that folder, and so is the record of its push. A
record is kept while a shard of its split GGUF that the push placed is
there, so running that push again still resumes it. The file takes its
name once its header, size and sampled data match the copy on this Mac.
When the other Mac holds the same GGUF, in the push folder or any of its
`model_dirs`, nothing is sent. A push never overwrites a file: when a
file of that name in the push folder holds another GGUF, or is a link to
a file that is gone, the push is refused. Nor does a push change what a
model the other Mac's config names by a file name or a path under
`model_dirs` loads: when that name finds another file there now, in a
folder after the push folder or in the folder its server runs in, the
push is refused. Remove or rename that file there first. A push never
makes an existing model name or id load another file, nor make its load
open another projector, speech encoder, drafter, speech companion,
indexer sidecar, encoder or VAE in place of the one it opens now, as
when a load finds a drafter in an `MTP/` folder, though adding a file
can rename the ids that discovery gives, as copying it by hand does. A
projector or drafter for a model whose load finds none yet is taken, so
a model and then its projector can be pushed in that order. A file whose
header the other Mac cannot read is refused too, and so is a push while
a folder or a file in the other Mac's model folders that could hold a
model cannot be read; fix or remove it there and send the same file
again, which resumes the copy received. A folder the system keeps from
every app, such as a volume's Spotlight index, never refuses a push.
`--verify-only` says whether the other Mac holds the GGUF and whether
its disk has room for it, and sends nothing.

## Versions

Every Mac in a cluster runs the same releases of gmlx, mlx-kquant and
mlx. A connection between Macs whose versions differ is refused, and the
message names the version on each side. Macs with the same gmlx version
but different source files, such as two development trees, are refused as
well, since each Mac must split the model the same way.
[`GMLX_CLUSTER_ALLOW_SKEW`](env-vars.md#server) lets such Macs link.

## Settings

The [`cluster`](config.md#cluster) block of the config sets this Mac's
name, the port, where it listens and how long a request across the cable
may take. Each model's [`cluster`](config.md#modelscluster) key decides
whether that model splits:

```yaml
cluster:
  name: studio
models:
  big:
    path: Big-Model-Q4_K_M.gguf
    cluster: auto
  small:
    path: Small-Model-Q4_K_M.gguf
    cluster: never
```

`auto` splits a model only when it does not fit on this Mac, `never`
keeps it on this Mac, and `always` splits it even when it fits.

A Mac whose [`cluster.coordinate`](config.md#clustercoordinate) is
`never` splits none of its own models, so the other Macs keep their
memory for the models they serve. It still holds layers for a Mac that
splits a model. A model that does not fit it loads as it does without a
cluster, and one line names the paired Mac to send that model's
requests to: of the Macs that are up and coordinate splits, the one
with the most room. `gmlx cluster status` shows the setting of this Mac
and of each paired Mac, and a pin is refused on such a Mac.
[`GMLX_CLUSTER`](env-vars.md#server) set to `0` turns the cluster off for
one process, so a paired Mac runs alone, and `gmlx serve --no-cluster`
does the same for one server.

The server holds the cluster port while it runs. When another gmlx
process holds it, the server runs without the cluster and says so in one
line. When that process is a `gmlx cluster pair` that waits for its
code, the server tries the port again every 5 s, and its cluster comes
on once the pairing ends. When it is another server, the cluster stays
off in this one until it restarts, so it never takes the port of a
server that restarts.

The server listens on the addresses the Thunderbolt Bridge has when its
cluster starts. Connect the cable before you start the server, or
restart the server once the cable is in: `gmlx restart`, or for a server
that [`gmlx service`](cli.md#gmlx-service) runs, the
`launchctl kickstart -k` command that `gmlx restart` prints for it.

## When a model splits

`gmlx serve` decides at each load of a model that is not already in
memory, in this order:

1. A model that fits this Mac loads here, and no other Mac is asked.
2. A model with `stream:` set streams, as it does with no Mac paired.
3. A model that does not fit splits over the paired Macs that answer.
   A model whose weights exceed this Mac's working budget splits before
   any model here unloads for it, where a dense model would be refused
   and a MoE would stream its experts; when this Mac's share of such a
   MoE does not fit the memory free then, the experts stream as they do
   with no Mac paired. A MoE short only of the memory
   free right now splits once the idle models here have unloaded, before
   its experts would stream; this Mac keeps only the share that fits the
   memory free then, and when even that share does not fit, the experts
   stream as they do with no Mac paired. After this Mac's share does
   not fit and the model loads as with no Mac paired, a load of that
   file in the next 30 s does not try the split again, even if memory
   has been freed since, and one line says when it will. A dense model
   short only of the memory free right now waits for room as it does
   with no Mac paired. One line in the server log names the Macs and the cuts:

   ```text
   cluster: Big-Model-Q4_K_M.gguf is split over studio, laptop, cut at layer 40
   ```

4. With no split to make, the model loads as it does with no Mac
   paired, and one line says why: no Mac is paired or each one is left
   out for now, no paired Mac answers, none holds a copy of the file, or
   no split fits. For a Mac with no copy, the line names the
   `gmlx cluster push` command that copies it there.

Under `always` a model splits even when it fits, and a split that cannot
be made refuses the load with the reason.

A model splits only when gmlx can cut its architecture into runs of
layers. These GGUF architectures split: `deepseek2`, `deepseek4`,
`deepseek41`, `ernie4_5-moe`, `falcon-h1`, `gemma`, `gemma2`, `gemma3`,
`gemma4`, `glm4`, `glm4moe`, `glm5-next`, `glm5next`, `gpt-oss`,
`granite`, `granitehybrid`, `hunyuan-moe`, `hy_v3`, `hy_v4`,
`hy_v4_flash`, `hyv4`, `kimi-k3`, `lfm3`, `llama`, `minimax-m2`,
`minimax-m3`, `mistral3`, `nemotron_h_moe`, `phi3`, `qwen2`, `qwen2moe`,
`qwen3`, `qwen3moe`, `qwen35`, `qwen35moe`, `qwen3next`, `qwen3vl`,
`qwen3vlmoe`, `seed_oss` and `smollm3`. A `llama` GGUF with an expert
count (Mixtral) is not split. A split DeepSeek-V4,
DeepSeek-V4.1, Hy4 or Hy4-flash model runs text only, and an LFM3
decision model is not split. A DeepSeek-V4.1 model cuts only where the
next run starts at a layer that publishes the compressed KV later layers
read: in DeepSeek-V4.1 Flash, at layer 2, 8, 14 or 20, counting from 0.
Gemma 4 E2B and E4B, whose last layers reuse the KV of earlier ones, cut
only before those earlier layers: E2B at layers 1 to 13, E4B at 1 to 22.
A model of another architecture loads here as it does with no Mac
paired, and one line says why; under `always` its load is refused with
the reason.

Each paired Mac reads its own copy of the GGUF. It looks for the file by
name in its `push_dir`, its `model_dirs` and the folder of each model in
its config, and takes it only when its header, size and sampled data
match the copy on the Mac that asks. The header holds the metadata and
the tensor table, so a copy whose metadata was edited is another file.

Some settings keep a model on one Mac: `stream:`, `speculative: true`,
adapters, `kv_bits` or `kv_quant_scheme`, `asr`, and an `mmproj` of a
family that does not split with its vision. `KV_BITS` or
`KV_QUANT_SCHEME` exported in the server's environment keeps a model on
one Mac the same way, and the line names the variable. Unset those
variables in the server's environment, or clear them in that model's
`env:` block (for example `KV_BITS: ""`), to allow splitting. Under `auto`
such a model loads here as today, and one line names the setting. Under `always` the
load is refused, with the setting to remove. An mmproj of such a family
that gmlx paired from the model's folder, or that a pull named, keeps the
model on one Mac under `auto`; under `always` the model splits without
vision, with a line saying so. A config entry that gmlx writes for such a
model on a Mac with a peer paired marks the mmproj `mmproj_paired: true`;
an entry written before the first pairing needs that line added by hand
to split this way. A split model leaves out
the automatic drafter, and its prefix cache keeps no disk tier.

A model splits with its vision when its mmproj is one of these: Qwen3-VL,
Qwen3-Omni, Kimi K2.5, MiniMax M3, Pixtral over a Llama or Ministral3 text
model, and Llava over a Llama text model. The Mac that coordinates the split runs the vision tower and holds
the mmproj; the other Macs need only the GGUF. For Qwen3-VL the layers
that take the image's deepstack features stay on that Mac too. Qwen3-Omni
also splits with its audio, which reaches the language model as
embeddings with one position per token, and no layer stays on the
coordinating Mac for it.

When a model's mmproj was paired from its folder and its vision cannot
split, for example because pinned cuts fall inside the deepstack layers
or the coordinating Mac has no room for the mmproj beside its layers,
`always` splits the model without its vision, with a line naming why. Under `auto` a pair whose split
cannot be built loads on one Mac, with a line naming why. An mmproj named
in the config is never left out: under `always` the load is refused.

A model's `rope_scaling:` options reach every Mac of the split: the
config of the vision split, the layers each paired Mac loads, and the
context its KV room is priced at. A paired Mac refuses options its copy
of gmlx cannot apply to that architecture, as a load on one Mac does.

A MiniMax M3 split runs one sparse attention on every Mac. Each Mac
merges the indexer sidecar file beside its own copy of the model, or
the one `GMLX_INDEXER_SIDECAR` names, and `GMLX_MSA_DISABLE=1` runs it
dense. A paired Mac whose sidecar or settings differ from the
coordinating Mac's refuses its layers, naming both, and is left out of
the split. A copy of the same sidecar under another file name is the
same sidecar.

When a paired Mac does not answer, it is left out of the split, and the
next split tries it again after a wait that starts at 1 s and doubles
each time it fails again, up to 30 s.

One Mac coordinates each model. When a paired Mac already coordinates a
split of the model, serves it whole, or is starting a split of it, it
holds no layers of that model for this Mac, and this Mac loads the model
as it does with no Mac paired, with a line naming the other Mac. When
two Macs start a split of the same file at once, the one of the lower
node id coordinates it: the other unloads the layers it placed and loads
the model as it does with no Mac paired. Once a split starts to build on
a Mac, that Mac coordinates the model. A copy of the file under another
name or in another folder is the same model.

When the plan has this Mac keep the fewest layers it can and one paired
Mac that fits the whole model hold the rest, the line says so. A request
sent to that Mac instead loads the model there whole, with nothing sent
across the cable, once the requests on this Mac's split finish.

A model that split because memory was short, for example while another
app held it, loads whole on this Mac once it fits here again. When the
server has no request in flight and the split has had none for
[`cluster.rehome_idle_s`](config.md#clusterrehome_idle_s) seconds, 300
by default, the split closes and the model loads here whole, with a line
saying so. This needs room for the whole model now, without unloading
any other model or taking the memory of layers another Mac placed here,
and it does not happen under `always`, for a model pinned with
`POST /v1/cluster/pin`, or for a split whose model a config reload has
changed, which stays until it unloads. When the model does not fit yet,
the split stays and the next try waits twice as long, up to an hour. A
re-home never unloads or slows another model, and when the whole model
no longer fits by the time it loads, the split stays, and the next try
waits twice as long too. A request for the model while it loads waits
for that load and is then served by the whole model or by the split.
The time the split sat idle counts toward the model's
[`ttl_s`](config.md#modelsttl_s), so the re-home never keeps a model
loaded longer. Set `rehome_idle_s: 0` to keep a split until it unloads.

A split stops taking new requests when its link breaks or a paired Mac
needs the memory of its layers for a load of its own. It unloads once its
last request ends, and the next request plans the split again. A link the
paired Mac closed while the split was idle, because it restarted or freed
those layers for a load of its own, is seen when the next request
arrives: that request waits for the new plan or is told to retry, and is
not failed. A link that breaks after the request was admitted, or a Mac
that drops off the network without closing the link, fails the request
at its next step on that Mac, as does a link that breaks while a request
runs. A server that stops unloads its splits' layers on the paired Macs
as it goes. When a paired Mac runs out of memory running its layers, the
step fails as one that runs out of memory on this Mac does: the server
frees memory and runs the requests again, on the same split.

## Watch a split

The server answers four routes about its cluster, behind its API key:

| Route | Answers |
|-------|---------|
| `GET /v1/cluster` | This Mac's settings and bridge, its paired Macs, its splits, the segments it holds for other Macs, the Macs it leaves out for now and the pins |
| `POST /v1/cluster/plan` | The plan of `{"model": "big"}`, as `gmlx cluster plan --json` prints it. `ctx`, `width`, `nodes` and `cuts` work as the flags do. |
| `POST /v1/cluster/pin` | Pin the Macs, the cuts or both of a model until the server stops |
| `GET /v1/cluster/ledger` | Where the time of each hop of each split goes, for prefill and decode |

`GET /v1/cluster` reaches each paired Mac for its state with `?check=1`
only, as `gmlx cluster status` does. With the cluster off in this
server, `GET /v1/cluster` and `GET /v1/cluster/ledger` answer
`"enabled": false` and the reason, `POST /v1/cluster/pin` is refused,
and `POST /v1/cluster/plan` still computes and returns a plan.

A pin takes the body of a plan, such as
`{"model": "big", "nodes": ["studio", "laptop"], "cuts": [40]}`, and a
pinned model splits at its next load as under `always`. The route
unloads the model at once when no request runs on it. Otherwise it
answers `"busy": true`, and the model keeps its split until it unloads.
A body with neither `nodes` nor `cuts` drops the pin. A model under
`cluster: never` takes no pin. A pin that every load of the model would
refuse is refused before anything changes: cuts that are not legal cuts
of the model answer 400 with the legal ones, and a model that a setting
such as `stream:` keeps on one Mac answers 409 with that setting. A
model kept loaded with [`POST /v1/keep`](api.md) stays kept once the pin
reloads it. A plan of a pinned model with neither
in its body plans the pin.

Each hop records the stages of every forward across it, in
microseconds and bytes:

| Field | Time or bytes of |
|-------|------------------|
| `local_us` | This Mac's layers before the hop |
| `serialize_us` | The hidden state made into the request's tensors |
| `rtt_us` | The request's round trip |
| `follower_queue_us` | The wait on the other Mac for its layers' thread |
| `follower_compute_us` | The other Mac's layers |
| `wire_us` | The round trip less the other Mac's time from the request to the reply |
| `deserialize_us` | The reply's tensors made into the hidden state |
| `bytes_out`, `bytes_in` | The tensors sent and received |
| `tokens` | The tokens the hidden state sent holds |

The ledger gives the count of the forwards of each phase, and the p50
and p95 of each field over the last 1024. The `cluster` section of
[`/v1/metrics`](capacity.md#live-metrics) carries the same figures, which
Prometheus reads as `gmlx_cluster_*` series. With
[`GMLX_CLUSTER_LOG`](env-vars.md#server) set to a file path, each
forward appends its stages to that file as a CSV row. The ledger route
also answers each split's `measured`: each Mac's layer times and each
link's round trip and rate, as a [profile](#tune-a-split) holds them.

## Security

Pairing keys are in `peers.json` under `~/.local/share/gmlx/cluster/`, or
under `$XDG_DATA_HOME` when that is set, readable by your user only.
`gmlx doctor` fails when the file is readable by others. Each connection
proves the key on both sides before either Mac serves a request. Before
that proof, a Mac that connects learns this Mac's name, node id and
protocol, and whether it is paired here, and nothing more.

The handshake proves who is at the other end. What crosses the link
after it is not encrypted or signed. The supported setup is a direct
Thunderbolt cable between your own Macs. When
[`cluster.bind`](config.md#clusterbind) names another interface, such as
Wi-Fi or Ethernet, a machine on that network can read and change the
traffic of a link and act as the paired Mac.

One paired Mac holds at most 16 links to another at once; one more is
refused until a link closes. A server with no
[`api_key`](config.md#serverapi_key) refuses `GET /v1/cluster?check=1`
to a web page of another site.
