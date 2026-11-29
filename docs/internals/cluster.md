# Cluster internals

The `gmlx/cluster` package links paired Macs and splits a model's layers
between them. [Clusters](../cluster.md) is the user guide. This page
covers the link: the frame format, the handshake, the deadlines and the
peer store.

## Modules

| Module | Holds |
|--------|-------|
| `errors.py` | The status codes of a reply and the exceptions a link raises |
| `protocol.py` | Frame encode and decode, ops, flags, tensor descriptors, the stats block. Bytes only, no sockets and no MLX at import. |
| `transport.py` | `Transport`, `Conn` and `ServerSocket`, and `TcpTransport` over them |
| `link.py` | `Link`: one authenticated connection with its deadlines, and the client side of the handshake |
| `listener.py` | `Listener`: the cluster port, the server side of the handshake, PING and STAT |
| `identity.py` | This Mac's HELLO fields, the source hash, the version check and a GGUF's identity |
| `pairing.py` | Pairing codes, key derivation and proofs, and the peer store |
| `discovery.py` | `dns-sd` browse, resolve and advertise, and the Thunderbolt Bridge's addresses |
| `contract.py` | `ClusterSpec`, `SegmentAdapter` and the layer-loop adapters, and the registry |
| `families.py` | The adapter of each model type, and `UNSUPPORTED`: every other model type with its reason |
| `segment.py` | `Segment`: one node's layers and the GGUF tensors they read |
| `cache.py` | `RemoteSegmentCache`: the coordinator's stand-in for a remote segment's caches |
| `placement.py` | `plan_split` and `plan_for`: which Mac holds which layers, and why |
| `cli.py` | `gmlx cluster` |

## Frames

A frame is little-endian:

1. A 48-byte header, `<4sHHHHIIiQIIQ`: the magic `GMXC`, the protocol
   version, op, flags, tensor count, sequence number, model id, status,
   handle, meta length, aux and payload length.
2. A 32-byte descriptor per tensor, `<BBH6II`: dtype, ndim, role and up
   to six dims.
3. A 64-byte stats block, `<7Q2I`, when `HAS_STATS` is set: receive and
   send times, compute and queue time, headroom, cache and wired bytes,
   tokens and rows.
4. UTF-8 JSON meta, when `HAS_META` is set.
5. The tensors' bytes in descriptor order.

A reply carries the request's op with bit `0x8000` set and echoes its
sequence number. A reply that does not echo both closes the link. A
handle carries the epoch of the listener that issued it in its high 16
bits, so a follower can refuse a handle from before its restart with
`E_STALE`.

numpy has no bfloat16, so a bfloat16 tensor travels as its uint16 bits
and becomes bfloat16 again when it turns into an MLX array.

| Flag | Value | Meaning |
|------|-------|---------|
| `HAS_META` | 1 | JSON meta follows the descriptors |
| `HAS_STATS` | 2 | The stats block follows the descriptors |
| `NO_REPLY` | 4 | The sender reads no reply, as for a cache free |
| `CONTINUE` | 8 | A keepalive of a long request, with its state and byte count in meta |
| `RELAY` | 16 | Reserved for follower to follower relay |
| `RDMA_PAYLOAD` | 32 | Reserved for a payload sent over RDMA |
| `DRAINING` | 64 | The sender is freeing this model to make room |

## Handshake

1. The client connects and sends HELLO with its node id, name, versions,
   source hash, chip, RAM and a nonce.
2. The listener refuses unequal versions with `E_VERSION` and unequal
   source with `E_SKEW`, unless `GMLX_CLUSTER_ALLOW_SKEW` is set on its
   side. It refuses a node id that is not paired with `E_AUTH`. Otherwise
   it replies with its own fields, a nonce, and its epoch in aux.
3. The client checks the same versions, checks that the node id that
   answered is the one it paired, and sends AUTH with an HMAC-SHA256
   proof over both nonces and both node ids.
4. The listener checks the proof and replies with its own proof, which the
   client checks.

Before AUTH a frame carries no tensors and at most 64 KiB of meta, and
only HELLO and AUTH are read.

Pairing rides the same two ops with `purpose: pair` in HELLO. The waiting
Mac derives a key from the code with scrypt, salted with its own node id,
and the joining Mac derives the same key once HELLO's reply names that
node id. Both prove it as above. The key each keeps is an HMAC of that key
over both nonces, so the code itself never leaves either Mac. When the
cluster port on the waiting Mac is held by another gmlx process, `gmlx
cluster pair` writes the derived key to `pending.json` for that listener,
with its expiry, and reads the result back from the peer store.

## Deadlines

| Op | Deadline |
|----|----------|
| Connect | 3 s |
| HELLO, AUTH, PING, STAT, BYE | 5 s |
| LOAD and the file ops | `timeout_s` without a frame or without progress, and `load_queue_timeout_s` in the queued state |
| FORWARD | `forward_timeout_s` in all, and `timeout_s` without a frame |
| UNLOAD, LEDGER and the cache ops | `timeout_s` |

A long request stays alive on CONTINUE frames, sent every 2 s, whose
meta carries a state (`queued`, `loading`, `writing` or `running`) and a
byte count. A count that grows or a change of state is progress. A socket
error or a missed deadline closes the link and raises
`ClusterLinkError`. A reply with a nonzero status raises
`ClusterRemoteError`. The statuses `E_AUTH`, `E_VERSION`, `E_SKEW`,
`E_PROTO` and `E_EVICTED` also close the link.

## Peer store

`ClusterHome` keeps three files under `$XDG_DATA_HOME/gmlx/cluster/`,
each written atomically at mode 0600 under a file lock:

| File | Holds |
|------|-------|
| `node.json` | This Mac's node id, made on first use |
| `peers.json` | One record per paired Mac: node id, name, key, last address and port |
| `pending.json` | A pairing waiting for a listener in another process |

A listener records the address each paired Mac last connected from, so
`gmlx cluster status` finds it after its link-local address changes.

## Binding

`bind: thunderbolt` binds the Thunderbolt Bridge's IPv4 address and its
IPv6 link-local address, found through `networksetup` and `ifconfig`, and
loopback. Other link-local interfaces are never bound. An interface name
binds that interface's addresses, and an address binds itself, each with
loopback. When the port is taken, the listener logs one line and the
cluster is off in that process.

Tests bind loopback on port 0, and they parse canned `dns-sd` output
without advertising.

## Per-architecture contract

An adapter splits one trunk's forward (the module holding the embedding,
the layer list and the final norm) without touching the model's own
`__call__`:

| Method | Runs on | Does |
|--------|---------|------|
| `begin` | coordinator | The embedding and its scale |
| `local_aux` | each segment's node | The masks and positions of a segment, from that segment's own caches |
| `layers` | each segment's node | Layers `[start, end)` |
| `end` | coordinator | The final norm |
| `make_cache` | each segment's node | The caches of layers `[start, end)`, the types the model's own `make_cache` gives |
| `prune` | each segment's node | Replaces the layers outside the segment, and off the coordinator the embedding, norm and head, with stand-ins that hold no weights |

Every cache of one kind holds the same offset and padding, so a
segment's first cache of each kind gives the masks the whole trunk
builds. `PlainLoop` builds one mask. `TypedMaskLoop` builds a full and a
sliding-window mask and picks one per layer by its type. hunyuan's
cross-layer attention reuses KV within a group of layers, so its legal
cuts are the group starts. An adapter names the trunk classes it was
written against and refuses any other.

`tests/cluster/test_contract_conformance.py` runs each registered family
as a tiny model with random weights. For every legal cut, each segment
runs on its own pruned copy, the hidden state crosses the frame codec,
and logits and every cache state equal the unsplit forward through a
prefill and two decode steps, at one row and at two rows with left
padding. A model type the arch table gains must be registered or listed
in `UNSUPPORTED`, or `tests/cluster/test_cluster_arch_tripwire.py` fails.

## Segment load

`load_model(path, segment=Segment(start, end, n_layers))` loads one
node's share of a split model from that node's own copy of the GGUF:

- A segment reads `blk.N.*` for its layers, plus any block tensor its
  adapter names in `segment_extra_tensors`. The segment that starts at
  layer 0 is the coordinator's and also reads the embedding and the
  head. Other tensors outside the blocks, such as rope factors, are read
  by every segment.
- The names it does not read come from the shards' headers and go to
  the wire loader as `extra_skip`, so they get no mmap view. Their shapes
  still reach config synthesis, so every segment builds the same config.
- The model is built whole, and sanitize and the installs see the whole
  skeleton. The adapter then prunes it to the segment just before the
  weights load, and the fill check runs on what is left.
- A model type with no adapter, a trunk the adapter does not know, or a
  layer count other than the one the segment was planned for raises
  `ClusterRefusal`.

`tests/cluster/test_segment_load.py` loads tiny llama, gemma3 and
qwen3moe GGUFs in two segments: each read skips exactly the other
segment's tensors, the two parameter sets union to the whole model with
equal values, and the trunk output through both segments equals the
whole model's. Every registered family also sanitizes, prunes and fills
from a segment's share of its weights.

## Caches of remote layers

`make_cache()` on a split model gives the local layers' own caches and
one `RemoteSegmentCache` per remote segment. The follower holds that
segment's real caches under a handle and runs gmlx's own cache helpers on
them. Each engine helper the stand-in meets becomes one cache op:

| Engine call | Op |
|---|---|
| `prepare`, `finalize`, `extend`, `filter` | `CACHE_PREPARE`, `CACHE_FINALIZE`, `CACHE_EXTEND`, `CACHE_FILTER` |
| `extract(row)` | `CACHE_EXTRACT`, a new single-row handle |
| `merge`, the prefix cache's warm merge | `CACHE_MERGE`, a new batch handle |
| a prefix-cache snapshot | `CACHE_CLONE` with `snapshot`, held as a `RemoteSnapshot` |
| a restore, `copy.deepcopy` | `CACHE_CLONE`, a new handle |
| the capacity reserve after a restore | `CACHE_RESERVE` |

The follower's caches are made on the first op, so building a stack, the
prefix-cache plan and the startup clone check send nothing. A cache never
made snapshots as empty. Frees go through `SegmentRef.queue_free` from
`__del__` and are never sent from it.

The stand-in has no `keys`, `values`, `offset`, `caches`, `bits`,
`is_single_row` or `from_state`, and `kv_policy_exempt` keeps it out of
KV quantization. Its `nbytes` and `admit_bytes()` are 0: the follower's
pool prices those bytes. It registers as a checkpoint cache, so a split
model's prefix cache runs in exact mode.

A snapshot the follower declines (`E_NO_ROOM`, or `E_REFUSED` for a
batch its clone helper refuses) is `{"remote": None}`. Restoring that, or
a handle the follower no longer holds, raises `ClusterCacheMiss`. The
prefix cache's clone helper in `apc.py` returns None for it, so a store
is declined, and a lookup is a miss that drops the entry.
`tests/cluster/test_remote_cache_surface.py` drives each of these through
the engine's own helpers with a fake segment.

## Placement

`plan_split(layer_costs, spec, offers, *, ctx, width, policy, pins,
profile)` returns a `Plan`: its kind (`local` or `split`), one placement
per Mac with the bytes it needs and the room it offers, and the reason for
each choice. `plan_for(path, offers, ...)` prices a GGUF and plans it.

- Layer weights are the GGUF tensor bytes grouped by `blk.N.`. The
  embedding and head count on the coordinator; other tensors outside the
  blocks count on every Mac.
- KV per layer comes from `capacity.boot_costs`, split per layer along the
  config's cache geometry, priced at `ctx` tokens for `width` requests.
  Entries no single layer owns are charged by each range's share of the
  layers. Every Mac also holds the prefill transient at that depth.
- This Mac's room is the serve budget less the admission reserve. A peer's
  is the `offer_bytes` its STAT quotes, or, when it quotes none, the
  budget of a Mac of its RAM, marked estimated.
- The order: no split when it fits here (`auto`); a thin coordinator when
  one Mac fits the whole model; the fewest Macs; the least token time
  from a profile's per-node layer and hop times; the most layers on this
  Mac, then on each Mac in turn; then the node names. For each order of
  the Macs a search over the legal cuts finds the best cuts, so the plan
  depends only on its inputs.
- `pins` fix the Macs (this Mac first), the cuts, or both. A pinned plan
  that does not fit is returned with `fits` false and the Mac that is
  short.

`tests/cluster/test_placement.py` covers each step of the order, unequal
Macs both ways round, four Macs, legal cuts, pins, a profile, determinism
over shuffled offers, pricing from a tiny GGUF, and `gmlx cluster plan`.
