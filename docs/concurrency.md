# Concurrent requests

The gmlx server decodes several clients' requests together as one batch.
It paces a new request's admission so that the running streams do not
stall, and when several requests share a prompt, it reads that prompt
only once.

- [Batched decoding](#batched-decoding)
- [Admitting a new request](#admitting-a-new-request)
- [Shared prompts](#shared-prompts)

## Batched decoding

The server decodes all active requests of a model as one batch. Decoding
is limited by memory bandwidth, and a batched step reads the weights once
for all requests. Total throughput therefore rises with the number of
clients, and each request slows by less than its share. The gain falls as
the contexts grow, because each request does its own attention work.
[Benchmarks](benchmarks.md) has measurements.

A model with speculative decoding speculates only while the batch is
within its drafter's width cap, and a wider batch decodes without
speculation. A DFlash drafter drafts for one request, and the native head
of a dense Qwen model for up to 2.
[Several requests at once](speculative-decoding.md#several-requests-at-once)
lists the cap of each drafter.

[`GMLX_DECODE_BATCH=1`](env-vars.md#server) serves one request at a time,
and the others wait their turn. That suits a server whose drafter works for
one request only, when each request matters more than the total. A model
that streams from disk should get one request at a time too, as
[Serving a streamed model](streaming.md#serving-a-streamed-model)
explains.

Hy4-flash decodes concurrent requests in one batch like other models, but
each request's prompt prefills on its own before its row joins the batch.
Its drafter speculates only while one request decodes.

## Admitting a new request

A new request's prompt must prefill while other requests are
decoding. Prefill runs in chunks of 2048 tokens, and at a deep context one
chunk can take as much GPU time as hundreds of decode steps. A scheduler
that alternates one decode step with one chunk therefore lets a long
prompt stall the streams that are already running. When chunks are short,
slowing admission only delays the new request and narrows the batch. Two
settings handle these stalls, one for each symptom:

| Symptom | Setting | Default | Effect |
|---------|---------|---------|--------|
| The running streams stall while a long prompt arrives. | [`server.decode_prefill_ratio`](config.md#serverdecode_prefill_ratio) | `auto` | The server slows admission only when a running stream would drop below half of its batched speed. A number fixes the ratio, and `0` alternates strictly. |
| A stream pauses during a long prefill chunk. | [`server.prefill_tick_ms`](config.md#serverprefill_tick_ms) | `500` | The server halves each chunk until its expected time fits the budget. A streamed model keeps its chunk whole. `0` turns off the halving, which suits batch jobs. |

With pacing, a new request waits at most about twice as long for its
first token as it would without pacing. Prefill runs at full speed when
nothing is decoding, so one client alone sees no difference under any
setting. The server reads both settings at start, so change them and run
`gmlx restart`.

Both settings protect a request that was decoding before the new ones
arrived. When several requests arrive together and nothing was decoding,
neither applies: the chunks run at full size with one decode step between
them. The request that finishes its prefill first then decodes one step
per chunk until the others have finished theirs.

## Shared prompts

Requests often share the start of their prompt, such as a common system
prompt or histories restored from the [prompt cache](prompt-cache.md).
The server finds the shared part from the requests' token ids, and
decodes such a batch with a cascade kernel that reads the shared part once
for the whole batch. The gain grows with the length of the shared part and
the number of requests. The cascade is exact and on by default, and
[`GMLX_CASCADE_SDPA=0`](internals/debug-switches.md#attention-and-kv-cache) turns it off.
