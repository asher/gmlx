# Cluster internals

The `gmlx/cluster` package links paired Macs and splits a model's layers
between them. [Clusters](../cluster.md) is the user guide and
[Tuning and monitoring a cluster](../cluster-tuning.md) covers planning
and metrics. This page covers the wire format, handshake, pairing and
Local Network signing, file push, layer adapters, hosting, memory hooks,
placement and HTTP routes.

## Modules

| Module | Holds |
|--------|-------|
| `errors.py` | The status codes of a reply and the exceptions a link raises |
| `protocol.py` | Frame encode and decode, ops, flags, tensor descriptors, the stats block. Bytes only, no sockets and no MLX at import. |
| `transport.py` | `Transport`, `Conn` and `ServerSocket`, `TcpTransport` over them, and `KINDS`, the transports by name |
| `link.py` | `Link`: one authenticated connection with its deadlines, and the client side of the handshake |
| `listener.py` | `Listener`: the cluster port, the server side of the handshake, PING and STAT |
| `identity.py` | This Mac's HELLO fields, the source hash, the version check and a GGUF's identity |
| `pairing.py` | Pairing codes, key derivation and proofs, and the peer store |
| `discovery.py` | `dns-sd` browse, resolve and advertise, and the Thunderbolt Bridge's addresses |
| `localnet.py` | The macOS Local Network prompt a pairing raises, and the app that holds the permission |
| `contract.py` | `ClusterSpec`, `SegmentAdapter` and the layer-loop adapters, and the registry |
| `families.py` | The adapter of each model type, and `UNSUPPORTED`: every other model type with its reason |
| `segment.py` | `Segment`: one node's layers and the GGUF tensors they read |
| `cache.py` | `RemoteSegmentCache`: the coordinator's stand-in for a remote segment's caches |
| `host.py` | `SegmentHost` and `Hosting`: the follower's end of a split model, the segments other Macs place here |
| `hop.py` | `Hop`: the coordinator's end of one remote segment, its link, its cache ops and the forward across its cut |
| `coordinator.py` | `install` and `Split`: a model loaded with the coordinator's segment made into the whole model's forward |
| `memory.py` | The memory hooks of a split model, and the bytes this Mac holds for its peers, as the memory governor reads and frees them |
| `placement.py` | `plan_split` and `plan_for`: which Mac holds which layers, and why |
| `prepare.py` | `Splits` and `Prepared`: a cold load's split from its settings check to its remote segments, the back-off of a Mac and the one-coordinator claim |
| `vision.py` | The VLM pairs a split keeps the vision of, their container config, and the adapters of their language models |
| `cli.py` | `gmlx cluster`, and the status and plan documents its routes answer too |
| `bench.py` | `gmlx cluster bench`: a client of the running server that pins each arm of a sweep and reads its ledger |
| `profile.py` | Saved profiles: each Mac's layer times and each link's rate per model, what a split's ledgers measure, what a closing split learns, and what the planner reads |
| `prior.py` | The chip estimates: each chip's memory bandwidth and GPU rate, and a Mac's layer times from them before a profile measures it |
| `push.py` | `send` and `Receiver`: `gmlx cluster push`, the files a paired Mac sends and where they land |
| `ledger.py` | `HopLedger` and `stage_of`: each hop's stage times, their p50 and p95 per phase, and the CSV of `GMLX_CLUSTER_LOG` |
| `routes.py` | The cluster's routes on a serving Mac, and the `cluster` section of `/v1/metrics` |
| `_testnode.py` | A cluster node in a process of its own, for tests |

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
`E_STALE`. A listener starts its epochs at a random point, so one that
starts again is unlikely to issue an epoch of its last run, and takes the
next epoch only for a connection that has proved the key.

numpy has no bfloat16, so a bfloat16 tensor travels as its uint16 bits
and becomes bfloat16 again when it turns into an MLX array.

A receiver bounds each frame from its header, before it reads the rest:

- Before AUTH, no tensors and at most 64 KiB of meta.
- After AUTH, at most 4 MiB of meta (`META_MAX`), and no tensors on an op
  that carries none (`NO_PAYLOAD_OPS`: the handshake and control ops,
  LOAD, UNLOAD, the cache ops, FILE_STAT and FILE_END).
- A payload no larger than the receiver's memory that is not wired, the
  governor's measure (`kernel_vm.unwired_bytes`). The descriptors must
  add up to the payload length, so the size a frame claims is the size
  its tensors imply. There is no fixed cap. A payload of 1 MiB or less
  (`ROOM_FREE_MAX`) is taken without the read, which would cost a few
  microseconds on each side of every decode FORWARD.
- Tensor shapes an array can take: no dim of 2^31 or more, since MLX holds
  dims in 32 bits, and an empty tensor whose shape, its zero dims read
  as 1, spans no more than 2^48 bytes.

A request after AUTH that expects a reply and whose payload is past that
bound is read into nothing, a piece of 1 MiB at a time and each gap
between bytes held to `timeout_s`, and answered `E_MEMORY` with a log
line; the link stays open. A `NO_REPLY` request or a reply past it closes
the link with a log line, since no reply can tell its sender, and so
does any frame past it on the client side. Before AUTH a frame carries
no payload at all.

A part of a frame up to 1 MiB is read into a buffer of its size, and a
larger one lands in one anonymous mapping of its exact size, committed as
bytes arrive, so a header that claims more than the peer sends costs only
the pages that came. No send or receive call moves more than 1 GiB, since
macOS refuses a call past 2 GiB. Meta is a JSON object as `encode` writes
it: NaN, Infinity and a number out of float range are refused, and so is
nesting past the depth the json module parses. That depth differs between
Python versions, from some thousands of levels in 3.12 to some hundreds
of thousands in 3.14. Whatever a peer sends, a frame that does not parse
raises `ClusterProtocolError`, a subclass of `ClusterLinkError`, and
closes the connection.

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

1. The client connects and sends HELLO with its protocol, node id, name,
   port and a nonce, and nothing more about itself.
2. The listener checks the node id and the nonce for the forms it issues
   (a node id of 32 lowercase hex characters, a nonce of 64), refuses
   its own node id with `E_AUTH` (a Mac paired with itself, or two Macs
   that hold one copied `node.json`), refuses another protocol with
   `E_VERSION`, and looks the node id up in the peer store, by id only. A
   node id that is not paired is refused with `E_AUTH`, as is any node id
   while the store cannot be read: the party is told the store cannot be
   read, and the store's path and the parser's words go to this Mac's log
   only.
   Otherwise it replies with the same four fields of its own and a nonce.
3. The client checks the reply's forms, that the node id that answered
   is not its own and is the one it paired, and sends AUTH with an HMAC-SHA256 proof over
   both nonces and both node ids. A proof is 64 lowercase hex characters;
   anything else fails the check without a compare.
4. The listener checks the proof and replies with its own, its node
   fields (gmlx, mlx-kquant and mlx versions, source hash, chip and RAM)
   and the link epoch in aux.
5. The client checks the proof and the node fields: unequal versions
   are `E_VERSION` and unequal source `E_SKEW`, unless
   `GMLX_CLUSTER_ALLOW_SKEW` is set on its side. Only when it takes them
   does it send its own node fields in a second AUTH, which the listener
   checks the same way and answers with OK.

So a node that has not proved the key learns this Mac's name, node id
and protocol, and from the refusal whether its node id is paired here,
never its versions, chip or RAM. The node id must come before any proof,
as it salts a waiting pairing code. A pairing is stored only once
both sides have passed the checks: the listener stores it after its own
check and before its OK, and the joining Mac after that OK. A store that
fails on the listener is refused with `E_INTERNAL` and its reason, which
the waiting `gmlx cluster pair` prints too, whether its own listener or
another process's took the pairing. An OK that does not go out takes the
store back in one write, while the store still holds that key: the
record it replaced returns, or with none the new one goes. A string
field of a peer is cut to 200 characters, and each character in it that
is not printable, such as a newline or an escape, is logged and printed
as its backslash escape. The same holds for the error text of a peer's
reply, cut to 1000 characters. RAM that is not a byte count reads as 0.

Before AUTH only HELLO and AUTH are read. At most 8 connections wait in
the handshake at once (`PREAUTH_MAX`), and at most 2 from one address
(`PREAUTH_PER_SOURCE`). A new connection from an address that has 2
others waiting closes one of those, and one past the 8 closes one of
all: the oldest that has sent nothing, else the oldest. So idle sockets
cannot hold the port. A connection whose HELLO was answered, which takes
a paired node id or a waiting pairing, is not the one closed: when every
connection the cap counts has been answered, the new one is closed
instead, so a stream of connections that never pass HELLO cannot cut a
paired Mac's handshake short. A node id is no secret, as any HELLO reply
names it, so one node id holds at most 2 such answered connections; a
third answered for it takes the place of its oldest, which can then be
closed. A pairing HELLO makes up its id, so all of them count as one
id. All ids together hold at most 7 answered connections, the oldest
giving way to a newer one, so one of the 8 slots can always be taken.
A party that names paired ids or sends pairing HELLOs from many
addresses so cannot hold every slot, and the paired Mac's own
handshake, answered after the party's, keeps its place. A connection
leaves that table once its proof verifies, and no later one can close
it. Those closes log one line a minute at most, with a count. A
connection refused before its proof verifies, or that breaks the
handshake or sends anything that does not parse, is closed and the
listener goes on; such connections log one line a minute at most, the
next line counting the ones left out, so a party that never paired
cannot grow the log. A refusal after the proof, as of other versions,
always logs its line.

Pairing rides the same two ops with `purpose: pair` in HELLO. The
waiting Mac derives a key from the code with scrypt, salted with its own
node id, and the joining Mac derives the same key once HELLO's reply
names that node id. Both prove it as above. The key each keeps is an
HMAC of that key over both nonces, so the code itself never leaves
either Mac. The code is never written; a pairing handed to a server
writes the key derived from it to its pending document, mode 0600, which
goes when the pairing ends. `gmlx cluster pair -` reads the code from a
prompt that does not echo, or from the first line of stdin, so it never
shows in the process list.

When the cluster port on the waiting Mac is held by another gmlx
process, `gmlx cluster pair` hands the pairing over: it writes the
derived key, its expiry and the name to keep into a document of its own
in the `pending` folder, named by a hash of the key. At most 4 wait at
once (`PENDING_MAX`), and a fifth command is refused in one line. A
listener checks a joiner's one AUTH proof against its own code's key,
when it has one, and against the key of each waiting document, until
each expires. So a guess gets one try per waiting code, under the same
handshake caps. A joiner's HELLO lists the folder, under the lock, only
when the folder changed since the last listing, so a HELLO costs one
stat. When the proof matches a document's key and both checks pass, the
listener claims the document under the lock, checking it again there.
It refuses `E_AUTH` "the pairing code was withdrawn" when the command
has taken it back, and "another Mac took the pairing code first" when
another joiner's listener claimed it or paired with it. The listener's
own code is claimed at the same point, under a lock of the listener, so
of two joiners that prove it at once the second gets that refusal, and
the command reports the first. A joiner that proves either code after
another paired with it gets the same refusal. The listener then stores
the pairing and writes the outcome into the document: the node id it
paired, or why the store failed. A store that fails ends the pairing,
and a joiner that proves the code after is refused `E_AUTH` "could not
store the pairing with this code; start a new pairing". An OK that does
not go out takes the store back, and then releases the claim, so the
code can be proved again. When the take-back cannot be written, the
pairing ends with that error and the code is spent, so no second Mac
pairs with it while this Mac keeps the first one's key; the listener's
own code ends the same way. When the outcome cannot be written, the
document is removed, so the code is never taken twice, and the command
says the listener's log has the reason; a listener that finds the
document gone when it writes the outcome logs one line.

The command reads its own document every half second, prints the
outcome and removes the document. A listener that claimed it says how
the pairing ended within two handshake deadlines of the claim; when
that time has passed with no outcome, the command says so at its next
look, whether it is waiting or stopping. As it stops, on Ctrl-C or at
expiry, it removes its document if no listener has claimed it, and
otherwise waits out that time; a second Ctrl-C ends the wait. While it
waits it also tries the port again, binding the addresses it looked up
at most 30 s before (`TARGETS_TTL_S`). Once those bind, it looks them up
again and binds afresh if they moved, so a bridge that came up meanwhile
is bound too. Once the holder has gone, it takes its code back and waits
on the port itself. A listing of the folder removes each document a
minute after its expiry (`PENDING_GRACE_S`), and an expired one that no
listener took counts toward no cap. A document that was unclaimed when
the command last read it and is gone once that minute has passed was
removed that way, and the command says the code expired. One gone
sooner was claimed after that look and removed as its outcome failed to
write, and the command says the listener did not say how it ended. A
`pending.json` that an earlier gmlx wrote is never read.

One paired node holds at most 16 sessions on a listener
(`SESSIONS_PER_PEER`); one more is refused `E_BUSY` after its proof,
with a line that names the cap. A split, a status, a plan, a bench and
a push each take one, and a session whose peer vanished ends by TCP
keepalive in about 30 s.

A pairing that changes ends the links that proved the old one, with no
restart and no thread. Each session and each link made from a store
record holds a `PairingWatch`: before each request it stats
`peers.json`, and only when the file changed reads the record again.
When the node is gone, or holds another key, the listener refuses the
request with `E_AUTH` and closes, and hangs up every other session
whose pairing is gone; a link closes and its request fails as on a
closed link, and `Link.ended` reports it, so a split stops taking
requests. An idle session ends at its peer's next request, on any link.
A store that cannot be read ends a link the same way.

## Deadlines

| Op | Deadline |
|----|----------|
| Connect | 3 s |
| HELLO, AUTH, PING, STAT, BYE | 5 s |
| LOAD and the file ops | `timeout_s` without a frame or without progress, `load_queue_timeout_s` in the queued state summed over each spell, and `load_timeout_s` in all |
| FORWARD | `forward_timeout_s` in all, and `timeout_s` without a frame |
| UNLOAD, LEDGER and the cache ops | `timeout_s` |

A long request stays alive on CONTINUE frames, sent every 2 s, whose
meta carries a state (`queued`, `loading`, `writing` or `running`) and a
byte count. Progress is a count above every one before in the request,
or a state the request has not been in; two states in turn, or a count
that falls and climbs back, are not. While queued the stall clock stands
still. A CONTINUE that does not parse closes the link, and so does a
caller's `on_continue` that raises, since the rest of the reply is never
read. A socket error or a missed deadline closes the link and raises
`ClusterLinkError`.

On the listener, a session waits for the first byte of a request with no
deadline. TCP keepalive on every cluster socket ends a session whose peer
vanished with no FIN or RST (power loss, a panic, a pulled cable): after
15 s idle the kernel sends up to 3 probes 5 s apart, so the session ends
and frees its caches about 30 s after the peer went, where the macOS
defaults take over two hours. That holds when nothing the listener sent
is still unacknowledged; otherwise the kernel retransmits instead of
probing, and its retransmit limit ends the session in minutes. A live
peer's kernel answers the probes
whatever its process is doing. A Mac asleep that long loses its links
too, and the coordinator's next request plans the split again. Either
end's error says the peer stopped answering (ETIMEDOUT), not that a
deadline passed. Once a
frame starts, each gap between its bytes is held to `timeout_s`, and so
is each send. A reply with a nonzero status raises
`ClusterRemoteError`. The statuses `E_AUTH`, `E_VERSION`, `E_SKEW`,
`E_PROTO` and `E_EVICTED` also close the link.

The thread inside a request owns the link's socket. `Link.close` from
another thread shuts the socket down, which ends that request with an
error that carries the reason `close` was given, and the socket closes
once the request lets go; the listener evicts and stops its connections
the same way. No thread closes a socket another thread is waiting on, so
a descriptor number reused by a later connection never reaches a waiting
receive.

## Peer store

`ClusterHome` keeps these under `$XDG_DATA_HOME/gmlx/cluster/`, each
file written atomically at mode 0600 under a file lock:

| File | Holds |
|------|-------|
| `node.json` | This Mac's node id, made on first use |
| `peers.json` | One record per paired Mac: node id, name, key, last address and port |
| `pending/` | One document per pairing handed to a listener in another process, then its claim and outcome; the folder is mode 0700 |
| `pair-port-N.json` | The pid of a `gmlx cluster pair` that waits for its code on port N, when that process started, and when the code expires |

Each is read only as a regular file of at most its size: 4 KiB for
`node.json`, 1 MiB for `peers.json` (some 3000 peers) and 16 KiB for a
pending document, which holds an error text cut to 1000 characters. A
symbolic link is not followed, a FIFO is not waited on and a larger file
is not read. Such a file, or one whose bytes are not UTF-8 JSON, is a
damaged store, refused in one line that names it; in the pending folder
it is removed. A symbolic link is refused with a line that says gmlx
writes the file itself and to put the file in place of the link: every
write replaces the file, so a link is only there when something other
than gmlx put it there. A write that would take `peers.json` past its size
is refused in one line that says to remove peers, so gmlx never writes a
file it would refuse to read.

A listener records the address each paired Mac last connected from, and
the port its HELLO names, so `gmlx cluster status` finds it after its
link-local address changes. Only the server's links and the joining pair
command name a port; status, plan and push listen on none and name
none, so they move the host the other Mac keeps and leave its port,
never pointing the record at a port nobody holds. A peer is stored under the name it reports, or the `--name`
given, with a numbered suffix when another peer or this Mac has it. An
IPv6 link-local address keeps its zone (`fe80::1%bridge0`), which Python
gives apart from the host at accept.

## Binding

`bind: thunderbolt` binds the Thunderbolt Bridge's IPv4 address and its
IPv6 link-local address, found through `networksetup` and `ifconfig`,
and loopback, and no other interface's address. An interface name binds
that interface's IPv4 and link-local IPv6 addresses, and an address
binds itself, each with loopback. Frames after AUTH carry no MAC, so a
bind on Wi-Fi or Ethernet leaves a link open to a machine on that
network that relays the handshake; the user docs name a direct cable as
the supported setup. A wildcard (`0.0.0.0`, `::`, an empty value and
their other spellings) is refused, in the config and by the listener,
whether it comes from `bind` or from a list of addresses. A socket on an
interface's address is also bound to that interface with `IP_BOUND_IF`
or `IPV6_BOUND_IF`: replies go out the bound interface, so a handshake
from another interface does not complete. A bare address binds no
interface. When the port is taken, the listener logs one line and the
cluster is off in that process. A retried start is quiet, and binds the
addresses an earlier start looked up while they are younger than its
`targets_ttl_s`: `TARGETS_TTL_S` (30 s) for `gmlx cluster pair`, and the
whole wait for a server.

The addresses are read once, when the listener starts. A cable plugged in
later, or an address the bridge gets later, is listened on only after the
listener starts again. An accept loop that ends on an error logs one line
and turns the listener off; descriptors past 1023 are fine, since the wait
is a `selectors` selector.

An advert is a `dns-sd -R` run under `/bin/sh`, which stops it once its
stdin, a pipe from the process that made the advert, reads end of file.
So an advert ends with that process however it ends, a `kill PID` or a
crash included, and no stale `pairing=1` stays on the bridge. The shell
leads its own process group. A stop closes the pipe and waits half its
time. Next it sends SIGTERM to the group, which reaches `dns-sd` even
before the shell's trap is set, and waits the rest of its time, at least
a fifth of a second. Finally it sends SIGKILL to what is left of the
group, which takes a `dns-sd` forked as the SIGTERM went out. A
`dns-sd` left by a shell that ended alone gets the same two signals. The
stop reaps the shell last, so the group id stays theirs while it signals.
So `dns-sd` never outlives the stop, which takes at most its time and a
fifth of a second. The shell stops `dns-sd` by its job, `%1`, not by
its pid, so once `dns-sd` ended on its own the shell signals nothing,
and a pid the system gave to another process is never hit. The joiner
counts two adverts of one node id as one Mac. A pairing handed to the
listener that holds the port is advertised by the pair command at that
port, with the addresses its own start looked up, which it prints too,
under the name `NAME (pairing)`, since the server advertises under its
own name there. A name too long for the 63 bytes of an instance name is
cut before the suffix. The joiner reads every registration of a name and takes
any with `pairing=1`.

Tests bind loopback on port 0, and they parse canned `dns-sd` output
without advertising.

### The Local Network permission

macOS holds back traffic to the local network, the Thunderbolt Bridge
included, until the app it holds responsible for the process is allowed.
`localnet.raise_prompt` makes it ask as a pairing starts, and as a
server's cluster starts, for the app each runs under (Apple TN3179):
it connects a UDP socket to two random link-local IPv6 addresses on each
interface that is up, can broadcast and has a link-local address, which
sends no packet. A pairing that targets loopback, or whose command needs
no permission, raises nothing. A pairing that raised it and failed stays
up `PROMPT_STAY_S` (5 s) from the raise, since macOS may not show the
prompt for a process that has exited; one that went through had the
permission and exits at once.

`localnet.holder` names the app: the responsible process from
`responsibility_get_pid_responsible_for_pid` (undocumented, looked up
with `ctypes`; without it, the outermost process of the parent chain),
read as the outermost `.app` bundle its executable lies in. A process
run as root, one with `sshd` among its parents, and one in Terminal
need none; `holder` and `app_of` never raise, and a bundle whose
Info.plist cannot be read is named after its folder. The menu bar app's
Info.plist (`gmlx/serve/procname.py`) takes
`NSLocalNetworkUsageDescription` and `NSBonjourServices` (`_gmlx._tcp`),
and its executable, a copy of the interpreter stub, its own LC_UUID
(`procname.own_uuid`, a UUID5 of a fixed namespace, the bundle id and the
slice's CPU type), since TN3179 warns that the permission may misbehave
for a main executable whose UUID other programs share. Both come only
once the cluster runs on this Mac by `gmlx.cluster.enabled` (a peer
paired or `cluster.enabled` true, and `GMLX_CLUSTER` not 0, the callers
that read a config passing its `cluster.enabled`), and stay once the
plist on disk has the keys, decided from the plist and not from the
pairing store, so the bundle is signed for them once. A bundle with no signed stamp, no unsigned stamp and the plist without
the keys, as a gmlx before the cluster signed it, takes the stamp
without signing only when its stub is unchanged and `codesign -dv`
reports an `org.gmlx.` identifier, so a Mac with no peer keeps a valid
signature and its TCC grants without adopting an unsigned copy. The launchd
agents' trampoline, `Contents/MacOS/gmlx-agent`, is written only by the
service install and its reinstall (`agent_trampoline`), with the
interpreter of the venv that installs it. `menubar_bundle`, which every
menu bar launch calls, writes none. The bundle is signed again whenever
the plist or the stub changed since its last signature, and with the
cluster's keys the trampoline file too (the `gmlx.app.signed` stamp
beside the bundle holds a hash of each). Without the keys a service
install that writes a new trampoline signs the script alone, as before
the cluster, so the app keeps its CDHash. In the bundle's own process,
as the menu bar runs, `menubar_bundle` changes nothing: the executable
loaded there is the app's, not an interpreter stub. `_sign_in_stage`
rebuilds the bundle in a `gmlx.app.stage.*` folder beside it from the
stub, the plist and the trampoline's text. When the plist has the
cluster's keys, it patches the staged executable's UUID. It signs only
the staged trampoline and staged bundle, verifies with
`codesign --verify`, runs the staged binary with `-P -c "import gmlx"`,
writes an empty `gmlx.app.unsigned` marker, and
only then moves the trampoline, seal, plist, runtime-lib link and
executable into the live bundle, after removing `gmlx.app.signed`. A
failed sign leaves the live bundle byte for byte as it was. The next
signing removes a stage older than ten minutes. A menu bar raised from
another venv changes neither the trampoline nor the signature. Each
codesign call has 60 s, and one that runs longer is a signing failure.
Where `/usr/bin/codesign` is missing, or signing or the check fails, the
last signed app stays on disk and is returned if it still runs.
Otherwise `menubar_bundle` gives None and never runs an unsigned copy. A
manual menu bar start and a service install retry signing immediately.
Automatic starts reuse the `gmlx.app.unsigned` outcome for 24 hours
(`_RETRY_S`) unless codesign, the gmlx version, the stub, the plist or
the trampoline changes. The trampoline tries to rebuild a broken bundle
from a child Python (with `repair=True`) before giving up. If it still
fails, the menu bar agent logs the reason and exits 0, and a headless
launchd server keeps serving with `GMLX_CLUSTER=0` and
`GMLX_CLUSTER_OFF_REASON` set. Each new signature has a new CDHash, so
the TCC grants keyed to it (microphone, notifications) are asked for
once more.

The tests stub the prompt for the whole directory (`conftest.py`) and
read canned `ifconfig` output and stand-in sockets and bundles.

## In a serving process

`gmlx serve` starts the listener with the server when the cluster is on
(`cluster.enabled`, else a peer paired, `GMLX_CLUSTER` not `0`, and no
`--no-cluster`), and hosts on it the segments paired Macs place here
(`gmlx/serve/patches/cluster.py`). Its handlers are in place before the
port opens. With `discover` on and `bind: thunderbolt`, it advertises the
listener on the bridge. As the cluster starts, the server raises the
Local Network prompt for the app it runs under (`localnet.raise_prompt`),
unless it binds loopback or needs no permission, and its line about a
paired Mac at a link-local address that never answered names that
permission. A server whose cluster is off by its config
(`cluster.enabled: false`), for want of a paired peer, for a pairing
store it cannot read, or after a start that failed, starts no thread
and watches nothing: at each reload (`POST /v1/reload` or SIGHUP), once
the changed config is read and registered, it reads that config and the
store again (`patches.cluster.recheck`). It starts its cluster once
they turn it on, from that config, as a restart would; while it stays
off, `GET /v1/cluster` and `POST /v1/cluster/plan` read that config,
and the reason is the one that config and store give now. A store
(peers or node id) that cannot be read gives that reason, or while the
cluster runs a reason that says it runs from the start, with no paired
Mac and no node id there, never a 500; the first read that finds each
error logs the store's path. A reload that a signal handler runs
inside another's look makes that look run once more, so the cluster
starts once. A reload never stops a running cluster: `cluster.enabled:
false` then takes a restart, and `GET /v1/cluster` says so in `note`,
also while the cluster waits for its port.
Off by `GMLX_CLUSTER=0` or `--no-cluster`, it never rereads. The first pairing on a Mac signals no server: it builds the menu
bar app again (`lifecycle.refresh_menubar_bundle`) and names each live
runfile's server whose `GET /v1/cluster` does not answer, says "no
peer is paired" or names an unreadable pairing store with `gmlx restart --port N` (`--host H` when it is
not bound to 127.0.0.1, as `auto_target` reads an explicit `--port` as
127.0.0.1), and a launchd one with its `launchctl kickstart -k` alone,
as `gmlx restart` refuses it (`cli._after_first_pairing`). A terminal
`gmlx serve` writes no runfile, so one line always covers it.
`gmlx restart` builds the menu bar app again before it stops the
server. The menu bar's Restart item runs the same restart: in the app's
own process it leaves the app as it is, and for a launchd server from a
menu bar not run as the app it builds the app only when that can add
the keys (`menubar._restart_work`). Where the cluster runs on this Mac
and the app lacks the keys, that Restart says so once per menu bar
process (`lifecycle.say_app_keys_missing`), with the
`gmlx restart --port N` (`--host H` as above) that adds them, in the
menu bar log and a notification; a failed Restart leaves it for the
next. A server whose cluster starts, at its start or at a reload, adds
no keys either: where it runs under the gmlx app (`localnet.app_id`),
the bind is not loopback and the app lacks the keys, it logs the same
advice (`patches.cluster._note_app_keys`). A reload also returns it as
`cluster_note`, which the menu bar's Reload posts, and the menu bar's
login start and Start read it from the fresh server log
(`lifecycle.app_keys_noted`). When `gmlx restart` adds the keys, the refresh says macOS asks only if
the sign worked (`procname.bundle_sign_failure`), and names the restart
of a live menu bar: the agent's `launchctl kickstart -k`, or
`gmlx launch menubar --stop` and then `gmlx launch menubar` for one a
serve or launch raised, which `gmlx restart` keeps up. Both leave a Mac with no gmlx.app on disk without one. `gmlx cluster status`, when a peer is paired, asks the server
for its `GET /v1/cluster` and shows its reason when its cluster is off. A port another process holds leaves the cluster
off in this one, with one line, and a `ServeNode` whose `reason()` says
why. While `gmlx cluster pair` waits for its code, it notes its pid,
when that process started, and the code's expiry in `pair-port-N.json`
(`ClusterHome.hold_port`). Its first bind of the port comes after the
note, so a server that starts between the two waits, and a port that
stays shut takes the note back. The note follows the bind on `--port 0`,
which names the port, and when another command's live note is there:
that note stays unless the bind succeeds. A handed pairing that retries
the port every half second while a running server holds it writes the
note the moment the port is its own (the `on_bound` of
`Listener.start`), before the listener looks up the bridge once more, so
no note comes and goes on each try and a server that starts during that
lookup waits. Such a pairing logs no line of a taken port; it says in
one line that the port is in use, that a gmlx server or pair command
holding it takes the pairing, and that a holder other than gmlx needs
Ctrl-C and another `--port`. Nothing checks that the holder is a gmlx
listener, which would take a HELLO probe on loopback: a program other
than gmlx on the port leaves the code to expire unless the user stops
the command. Once the port is the command's, its note replaces any
other, and it takes the note back once it has stopped listening. When
the port's holder is such a command (`pairing_holds`: its pid alive and
started when the note says, so a process that got the pid since is not
it, and the code not past its expiry by more than `PORT_HOLD_GRACE_S`,
10 s), the node waits for the port: a thread (`gmlx-cluster-port`) tries
it again every `RETRY_S` (5 s), and once it binds, the node hands the
pool its `Splits` and advertises, as a start that bound at once does.
Its retries look up no address before the port is theirs. Once no
pairing holds the port, the server binds once more, as the pairing may
have freed the port between the bind and the look at its note; when that
fails too, the thread logs one line and ends, the hosting closes as at
the shutdown, and the cluster stays off in this process (`off`). A
holder that is no pairing, such as another server, gives a node that is
off at once, after that one more bind, with no thread and its hosting
closed: a server that waited could take the port of one that restarts,
between its stop and its start. The shutdown ends the thread, and waits
for it only until it no longer starts or stops the listener: the bridge
lookup and the advert after a bind run outside the node's lock, and an
advert made once the node stopped is stopped there. A bind of the thread
can run long, with the bridge lookup that `Listener.start` runs once a
bind on the addresses it reused succeeds: two spawns, `networksetup`
then `ifconfig`, each with its own 10 s timeout, so up to about 20 s.
The shutdown waits for it only within `STOP_S`; a listener the thread
starts after that sees the stop and stops itself. The routes, and the
metrics, report such a node as `enabled` false, its `reason`, and
`waiting` while it tries the port.
The listener reads the bridge's addresses when it binds, so a cable
connected after that is not listened on until the server restarts. A
LOAD's file is looked for by name in
`push_dir`, each `model_dirs` entry and the folder of each configured
model, of the config as the server's last reload left it and then of
its start, and taken only at the identity the LOAD names. The pool keys
a segment by that identity and the indexer sidecar it runs with as well
as its range, so layers kept from a file replaced since are never handed
to a LOAD of the new one. Once the listener
runs, the server hands the residency pool a `Splits` over the same peer
store and `cluster.drain_wait_s`, so its cold loads may split (see
[Pool integration](#pool-integration)). The server's shutdown first
takes the `Splits` back from the pool, so no new split is made, and
closes each split the pool holds (`close_splits`): its entry drains, and
its UNLOADs go out on threads the stop waits for up to `CLOSE_WAIT_S`
(2 s), so each follower frees its layers at once rather than at its
keep time. A split a teardown closes, as after `/unload`, closes on the
same kind of thread, and the process's exit waits for it as well. The
stop and the exit share one deadline (`end_split_closes`): the first to
wait sets it, a later one waits only what is left, and once it passes
the links of the closes still sending are hung up, which ends each at
once and leaves those layers to the follower's keep time. Then the
shutdown stops the advert, then the listener, which ends every link and
frees its caches, then the hosting, which unloads the segments left on
threads of their own. The whole cluster stop ends within `STOP_S` (3 s),
what the workers' joins at exit (`gmlx.serve.exit_join`) leave of `gmlx
serve stop`'s 15 s: the port's retries, the listener's joins and the
hosting's unloads are each waited for only until then, so no stop waits
for the build lock behind a load. The segments' threads are stopped at
exit through one `exit_join.stop_at_exit` entry (`host._SegmentThreads`),
before the interpreter finalizes, as a generation worker is: each is
told to end, with no collection or cache clear, then all are joined
until one deadline; one still in a forward past it is named, and the
process ends before finalizing. A segment whose layers still load at
the stop makes the serve end as it does with a model loading
(`end_if_loading`).

The patch chain adds the cluster's routes (`gmlx/cluster/routes.py`),
which read the node, why the cluster is off and the config through
`patches.cluster.state()`, whether the cluster runs or not. `GET
/v1/cluster` is `cli.status_doc` with the node's view over it, and
reaches the peers only with `?check=1`. With no API key set, a request
whose `Sec-Fetch-Site` is `cross-site`, as an image tag on another
site sends, gets 403 for `?check=1`, so a web page cannot make the
server dial its peers. `POST /v1/cluster/plan` is
`cli.plan_doc` for a configured model id, with `pin`, the run-time pin
of that very file (by its real path) or null. `plan_doc` prices a
configured model in its env window as its split's build does
(`split_env(env_for(rm), rm)`). `POST /v1/cluster/pin`
checks the pin as `plan --nodes --cuts` does, then what no run time
changes and every load would refuse: a setting `kept_here` names under
`always` (409, with the setting), a model whose type no adapter splits
or that has no legal cut (409), and cuts `segment.split` refuses for the
GGUF's trunk (400). Only then, under one lock of the routes, does it
compare `expect`, when the body has it, with the file's pin (409 with
`pin`, the pin it has, on a mismatch), store the pin in `Splits` by the
file's real path, with `learn` (false keeps the splits made at the pin
from learning) and `bench` (true marks a bench arm's pin, which `pin`
shows), and evict the model unless a request holds it; the
evict leaves the model's keep mark (`evict(keep_mark=True)`), as the
model loads again at the pin. The ledger route reads the summaries on a
worker thread; `?since=N` limits them and `measured` to the stages
numbered after N, and `seq` is the number of the last stage.
`Splits.prepare` reads a stored pin before the model's own pins and
makes the split as under `always`. The runtime snapshot adds the node's
view as `cluster`. A launch session socket refuses the four routes, as
it does every route outside its list.

## Pushed files

`gmlx cluster push` (`push.send`) sends a GGUF over one link in three
ops. FILE_STAT names each file, the GGUF's one file or every shard of a
split one in order, with its size, and the GGUF's identity
(`identity.shards_identity`). FILE_DATA carries one chunk of
`push.CHUNK` (64 MiB) of one file at an offset, with its CRC-32, as one
uint8 tensor of role `ROLE_FILE`. FILE_END has the receiver check what
it received and give each file its name.

`push.Receiver` takes the three ops on the listener of `gmlx serve`. It
writes in the push folder only (`push.push_folder`: `cluster.push_dir`,
else the first `server.model_dirs` entry), through a descriptor of that
folder and with `O_NOFOLLOW`. FILE_STAT refuses, with `E_REFUSED`, a
name with a folder in it or a character that does not print, one that
starts with a dot, one that does not end in `.gguf`, one whose canonical
path (`safe_path.canonical`), or its part file's, lies outside the
folder, and names that are not one GGUF's files, the shard pattern
matched in any case. A push holds the folded name (`safe_path.folded`)
of each of its files from before it looks at the folder until its push
ends, all or none under one lock, and a link that names one another link
holds gets `E_BUSY`, unless that link is the same paired Mac's (by node
id) and waits between two FILE ops: then the new link takes its names
and its push, and hangs the old link up, which a sender that lost power
or panicked leaves waiting for a frame with no deadline
(`Receiver._claim`). A link that holds a push and has sent no FILE op
for `cluster.timeout_s` loses it to the next push that names one of its
names or counts the bytes still to come on its disk, from any Mac: its
push ends and its link is hung up (`Receiver._expire`). That check runs
only inside a FILE_STAT that claims names or counts room, never on a
timer; a `--verify-only` check ends no link and leaves such a link's
bytes out of the count it reports. Another `server.model_dirs` entry
that holds the GGUF with the identity sent under the names sent answers
`have` with its name. No FILE_STAT or FILE_END reply names a folder of
this Mac: `have` and FILE_END carry the file's name alone, `have` adds
`in` (`push` for the push folder, `models` for another model folder),
and a check carries no folder (`send` reports "its push folder"). Only a
refusal the user acts on there, such as one for a model id, names a
path. A push that would change what a bare path loads is refused
(`Receiver._shadowed`): for each model folder the placed file lies in,
its path from that folder is resolved by `config.resolve_path` over
`model_dirs` and then the working folder, as the server resolves it, and
once placed it would load the pushed file unless a folder listed before
that one holds the same path; a path that loads nothing now may load it.
In the push folder, a name that holds a file of another size, or a set
of the sizes sent with another identity, is refused, since a push never
overwrites, and so is a link there to a file that is not there; a set
with the identity sent is answered `have`, nothing is sent, and the part
files a push of it left are removed with its record: each one the record
of this GGUF lists, and else one that is the named file or holds the
same GGUF, which a push that stopped between its hard link and its
unlink leaves. Some of the files holding their names is refused unless
the record of this GGUF says a push placed them. Otherwise the disk must
hold the bytes still to come, the bytes the other links' pushes to that
disk have still to come, and `cluster.push_reserve_gb`, checked and the
push listed under one lock, else `E_NO_ROOM` with the numbers; the bytes
a part holds past the offset it resumes from count as free, as the push
cuts them. A FILE_STAT with `check` (`--verify-only`) answers those
numbers and writes nothing. Refusals name the file sent. Those for its
name, size or room, for a bare path it would change (`_refuse_shadow`)
and for an OSError, which sends its reason and the file's base name,
never name the push folder. A refusal for a model id also names the path
of the file the id loads now, and one for a scan names what it could not
read, below the base name of its discover root (`Receiver._shown`);
either path can lie in the push folder when it is a discover root, as
the default `model_dirs[0]` is. FILE_STAT runs on a thread while the
connection's thread sends a CONTINUE in state `writing` every 2 s that
carries the bytes read back so far, so the sender's stall clock sees a
read-back of any length move.

Data goes to `NAME.push.part`, a name `gmlx pull` never writes (its part
is `NAME.part`, which it resumes by its length alone), so a push and a
download of one name never mix their bytes. `FIRST.push.json` records
the identity, the block size (`push.CHUNK` when the push started) and,
for each file, the length that reached the disk and the CRC-32 of each
block of it, the last one partial: the part is synced with `F_FULLFSYNC`
every `push.SYNC_EVERY` (1 GiB) and at its end, and only then is the
record written to a temporary name, synced, renamed over the old one and
its folder synced, so it never runs ahead of the data. A FILE_STAT of
the same files and identity reads each part back against its CRC-32s,
resumes it from the start of its first block that does not match, and
cuts what lies past it, while any other record starts the parts over. A
chunk larger than `push.CHUNK`, out of order, past its file's end or
with a CRC-32 that does not match is `E_PROTO`, which closes the link.
The record keeps what reached the disk, and a record write that fails
removes its temporary file. FILE_END runs on a thread while the connection's
thread sends a CONTINUE in state `writing` every 2 s, each counting one
more than the last, so the sender's stall clock sees checks that outlast
`cluster.timeout_s` move; `cluster.load_timeout_s` still caps the whole
op. A sender that hangs up meanwhile ends its link with one log line;
the work goes on to its end. The identity of the parts, read through the
descriptors the receiver wrote (`/dev/fd`), with the files that held
their names already, must be the one sent, else the parts and the record
are removed. A push that a file which appeared during it makes change
what a bare path loads is refused and the parts kept. So is one that
would change the files of a model id (`Receiver._takeover`): the
server's config as its last reload left it (`bridge_vlm.server_config`,
read at each FILE_END), before discovery (`discovery.before_discovery`,
which `merge_discovered` and a start with `--models-dir` keep), is
scanned with `discovered_models` as it is and again with the first file
listed under its name and read from its part (`scan_dirs(extra=...)`):
the header, and the weights the image pairing reads, every shard of a
split DiT. Both scans print nothing (`discovery.quiet`). Each chat model
the config names counts as well, with or without discover, its paths and
options resolved as serve resolves them (`push._named_files`,
`resolve_model`); one whose file is not there loads nothing and is left
out. For each id the files its load opens are found by the functions the
load finds them with (`push._load_files`). Those include the model, its
mmproj or the speech encoder serve pairs (`find_speech_encoder`), its
drafter (either named or found by `discovery.companion_drafter`, the
same call as `mtp_load._resolve_companion_drafter`), its speech
companion (`asr.companion_path`), and its MSA indexer sidecar
(`loader.indexer_sidecar`). The second pass runs under
`discovery.as_if`, so those searches list the parts under their names
and read their headers from them. A GGUF embeddings model whose mmproj
the server pairs at its start counts its mmproj
(`embeddings._paired_mmproj`). For an image model the files are its DiT,
encoder, VAE and encoder mmproj. An id of both scans one of whose files
differs from the one its load opens now is refused, naming the id and
that file. A file for which the load finds nothing now is no swap, so a
projector or drafter pushed after its model is taken. An id renamed or
gone is taken, as copying the file by hand does it. Both passes run
under `discovery.recording`, which collects each OSError the scans and
searches meet and skip on an entry that could hold a model they find
once it reads: a discover root gone or unreadable, a folder of this
user's that its mode keeps out, a file or a link to nothing whose header
cannot be read. Any one refuses the push, naming the path from its
discover root, a link by its own name and a root by its whole path
(`Receiver._shown`), while a scan without the recording skips them as
before. An entry that never can hold one is not collected: a folder
whose name ends in `.gguf`, which a flat scan reads as a file and skips
(EISDIR) and a recursive one walks, and a folder other than a root that
this user can never list (`discovery._unlisted`): one the system keeps
from every process whatever its mode (EPERM, as a volume's
`.Spotlight-V100`), or one another user owns whose mode keeps this one
out (EACCES). A scan that raises refuses the push, naming the error with
each path cut to its file name, and so does a pushed header that does
not classify or that the memory free cannot hold
(`classify_gguf(strict=True)`), which a scan without the part skips.
Either refusal says that the same push sent again resumes the copy kept
in its part. The push folder lies under a model folder by its real path
or by file identity (`discovery.parts_below`), so a folder named in
another case on a volume that ignores case is one folder, for this rule
and for the bare paths. Each part takes its name with a hard link of the
part name itself, never what a link there points to, which fails on a
name that exists. On a volume without hard links it uses `renameatx_np`
with `RENAME_EXCL`. On one without that either (exFAT) it checks that
the name is free and runs a plain rename, so a file taking the name
between the two is replaced. The name must then be the file the receiver wrote,
by `fstat`, else it is removed and the push refused; a name that
appeared during the push is refused and the part kept. The files take
their names last to first, so the first shard, the name discovery lists
a split model under, appears only once the others hold theirs.
`push.unfinished`, which `gmlx cluster status` lists, lists the
`NAME.push.part` files and skips the AppleDouble `._NAME.push.part`
files that macOS writes on exFAT, FAT and SMB volumes, told by their
magic number `0x00051607`. A FILE_STAT that starts a push, after it
claims its names, removes each `NAME.push.part` and `NAME.push.json` in
the push folder whose mtime is older than `PART_MAX_AGE_S` (7 days) and
whose name no push holds (`Receiver._sweep`); names that start with a
dot are left. A record is kept while a file it marks as all received
holds its name with the recorded size (`Receiver._places`): a split push
that placed some shards resumes from it at any age. Nothing runs on a
timer.

A follower looks a LOAD's file up in the push folder first
(`segment_dirs`), so a pushed file serves the next split. When a Mac
answers a LOAD with `E_NOT_FOUND`, the coordinator's line names the push
command that copies the file there.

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

The hybrid adapter runs trunks that mix attention with recurrent layers
(gated delta, Mamba, short conv): qwen3_5, qwen3_5_moe, qwen3_next,
granitemoehybrid, falcon_h1, nemotron_h and lfm3. Each layer has a kind
(full, sliding, recurrent, or none), and each kind's mask comes from the
segment's first cache of that kind. A Nemotron-H MLP or MoE layer holds
no cache and no slot in the cache list (`cache_count`), so a cut lands
only on a layer that holds a cache, with one before it. Pruning keeps
the kinds on the trunk, as they are read from the layer modules. The
Qwen3.5 trunk of the vision path re-runs the whole trunk a row at a
time, and is refused; the text path's trunk splits. glm4, qwen2_moe and
hy_v3 are plain loops that cut at any layer. kimi_k3 is a hybrid of KDA
and MLA layers whose residual every `attn_res_block_size`-th layer
banks: each layer mixes the bank into its residual before its attention
and its FFN, and the end does before the norm. The bank crosses as
carry, stacked, and each segment makes the normed copies the scores read
from it again, as the trunk makes them. A follower is sent the whole
bank and sends back only the entries its layers banked, which the
coordinator adds to the bank it holds (`merge_carry`). A reply with
another count of entries closes that link with a `ClusterProtocolError`
that names both counts.

The Gemma 4 text trunk's last `num_kv_shared_layers` layers write no KV:
each reads the KV that the last layer of its type before them wrote in
the same forward. A cut lands at or before the first of those sources,
so the last segment holds them and every KV-shared layer, and a
segment's cache list holds only its layers that write KV (`cache_count`).
On E2B the cuts are 1 to 13 and on E4B 1 to 22; 26B-A4B and 31B share no
KV and cut at any layer. The per-layer inputs of E2B and E4B cross as
carry, and only the coordinator reads their tables. Each segment is
sent the inputs of its own layers (`carry_for`) and sends none back; a
request whose inputs are of another count of layers, or a reply that
carries any, closes the link with a `ClusterProtocolError` that names
both counts. A split Gemma 4
trunk refuses a caller mask, token types, hidden-state and
shared-KV captures, and `logits_to_keep`.

The wide adapters run trunks whose residual is several streams from the
embedding to the head: deepseek_v4, deepseek_v41, hy_v4, hy_v4_flash
and glm5_next (`hc_mult` streams) and nemochonk (three float32 streams,
`hyper_connection_count`). Their spec has `hidden_rank` 4, so the
hidden state crosses as `[B, L, hc, D]`. The head of deepseek_v4, hy_v4
and hy_v4_flash reads the `output_hc_*` collapse tensors, glm5_next's
takes the streams' mean, and nemochonk's reads `hc_head_read.weight`
(kept on the coordinator via `head_tensors` and `head_modules`). A layer
may hand its last expand to the next layer to fold into its first
collapse; a segment applies it before the cut, with the same bits. hy_v4_flash's coordinator runs the head's mix
and the final norm as the trunk's `expand_head` does after its last
expand: where its kernels apply, in the head's collapse kernel with the
norm in its rounding (`_flash_head`). Where the last segment's last FFN
output is not the stream type, `expand_head` takes the head's ops, so
that segment sends back `head_ops`, one int32, and the coordinator
takes the ops too; otherwise it sends back nothing.

What a later layer reads besides the hidden state crosses as carry, a
float, integer or bool tensor per role (an integer role's range is
below). The coordinator keeps the carry it holds, and a segment sends
back only the roles it makes (`made`); a reply with any other role
closes the link with a `ClusterProtocolError` that names it. deepseek_v4
sends its token ids, which the hash-routed layers route by, out only.
hy_v4's layers without an indexer reuse the key picks of the indexer
layer before them: a segment that opens on an indexer layer picks its
own and is sent none, every other segment is sent the picks, and every
segment but the last sends back the picks its layers end on, which
replace the coordinator's. hy_v4_flash sends its engram row ids and
live mask out only, and in a chunked prefill under a plan the next
chunk's row ids, out only. It keeps the token history on its first
engram layer, and stamps a decode batch's positions from its own full
layers, so a cut lands after the first engram layer and after a full
layer; each segment reads its own engram layers' rows from the n-gram
table and then holds the next chunk's, as the whole model does. The
others cut at any layer. A split Hy4 or Hy4-flash trunk refuses image
positions, a split DeepSeek-V4 trunk refuses image spans and layer
captures, a split GLM-5 Next trunk refuses the delta-state rollback,
and a split NemoChonk trunk refuses recurrent verify states, layer
captures and tree verify. deepseek_v4, glm5_next, hy_v4 and nemochonk
caches have no batch form, so the engine prefills their rows one at a
time and merges them.
hy_v4_flash requests decode in one batch, each row at its own position.
A segment's sliding layers read the rows' positions off its first full
layer, as the whole model does, and a segment of sliding layers alone is
sent the coordinator's positions (`rows_at`), out only. deepseek_v41's
source layers publish compressed KV, index keys, top-k picks and
candidates that its compressed layers read within one forward, so a
cut lands where every stream a later layer reads is published again at
or after the cut, and after its first engram layer, which keeps the
token history. In DeepSeek-V4.1 Flash's 40 layers the cuts are 2, 8, 14
and 20. Each segment starts fresh streams. The collapse weights of the
last sublayer (`pre_mix`) cross out and back; the token ids and the
engram row ids go out only, and each segment takes its own engram
layers' slots of the row ids. A split disarms the prompt tail, which
runs fewer rows in the layers after the last source, and runs every
row: its prefill, caches and later steps equal the whole model's with
the tail off, and differ from the armed whole's by rounding. A split
DeepSeek-V4.1 trunk refuses image positions.

nemochonk carries its three streams in float32 across cuts regardless
of activation dtype, cuts at any layer, and lets the coordinator sit at
any position. Each segment infers its activation dtype from its live
layers (including the `_act_dtype` tag `cast_fp32_norm_outputs` sets
under `GMLX_NORM_DTYPE=fp32`), so normal forwards send no carry. Only
when the embedding disagrees does `act_dtype` travel out as one int32.

A split is meant to be refused at its LOAD, before any request runs:
the adapter's check of the trunk class (the Qwen3.5 vision trunk, an
LFM3 decision model), a range that is no segment of the model, a config
that gives no hidden width (each FORWARD's hidden state is checked
against the width and stream count read at LOAD), and settings that
differ from the coordinator's. The refusals of a split trunk above each
depend on what one call passes (a caller mask, token types, captures,
image inputs, `logits_to_keep`, a rollback sink), so they stay in
`begin` as guards and raise before any layer runs; no request the
server takes reaches them.

`tests/cluster/test_contract_conformance.py` runs each registered family
as a tiny model with random weights. For every legal cut, each segment
runs on its own pruned copy, the hidden state crosses the frame codec,
and logits and every cache state equal the unsplit forward through a
prefill and two decode steps, at one row and at two rows with left
padding; a forward with no caches gives the same logits too. A model
type the arch table gains must be registered or listed in
`UNSUPPORTED`, or `tests/cluster/test_cluster_arch_tripwire.py` fails.

## Segment load

`load_model(path, segment=Segment(start, end, n_layers))` loads one
node's share of a split model from that node's own copy of the GGUF:

- A segment reads `blk.N.*` for its layers, plus any block tensor its
  adapter names in `segment_extra_tensors`. The coordinator segment
  (`Segment.on_coordinator`, marked by `coordinator=True` from
  `Plan.coordinator_index`) also reads the embedding and the head,
  whatever layer it starts at. Other tensors outside the blocks, such
  as rope factors, are read by every segment. A block past the trunk,
  such as an MTP or nextn head (`blk.N` with N of at least the layer
  count), is read by no segment: a split model runs without its MTP
  head.
- The names it does not read come from the shards' headers and go to
  the wire loader as `extra_skip`, so they get no mmap view. Their shapes
  still reach config synthesis, so every segment builds the same config.
- The page-cache populate reads only the tensors the segment reads, and
  the budget it checks is their bytes, not the file's.
- Its untracked weight bytes are registered under a key of the shards
  and the range (`segment_source_key`), so a whole load of the file and
  a segment of another range each register their own.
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

### A split with vision

A model loaded with an mmproj is an mlx-vlm container: the vision tower,
the projector and a language model, whose class for most families is
the container's own, not the text model's. `vision.COVERED` lists the
container types a split keeps the vision of, each with the text model
types of its pair: `qwen3_vl`, `qwen3_omni_moe`, `kimi_k25`,
`minimax_m3_vision`, `pixtral`, and `llava` over `llama`.

- `vision_split(model, mmproj)` reads the two headers, as a load does,
  and synthesizes the container's config. The config passes through
  JSON, so every Mac builds the same one. The coordinator's LOADs carry
  it in `vlm` with the container type.
- The coordinator loads the container with `load_vlm_model(segment=,
  vlm_config=)`: the tower, the projector, the embedding, the head and
  its layers. The split is installed on the language model.
- A follower builds the container from a copy of the carried config
  whose layer counts outside the text config are cut to one (no peer's
  tower depth sizes what it builds), prunes its towers and the other
  layers, and reads only its layers of
  the text GGUF (`load_vlm_segment`). It needs no copy of the mmproj.
  Its pool entry is keyed by the range, the container type and a hash
  of the carried config.
- Before it builds, the follower checks the carried text config against
  its own copy of the GGUF: the hidden size, the layer count, the heads,
  the KV heads and the vocabulary, and the rope the LOAD's options give
  there. A mismatch, a config that does not build, or a tower whose
  deepstack layers are not the ones the config names is `E_REFUSED`, and
  so is a deepstack count not below the language model's layers.
- Under `always`, or a pin, a pair whose mmproj the folder scan paired
  and whose vision split cannot be made (`Splits._without_vision`) is
  priced and made again without the mmproj. `plan_doc` and
  `routes._check_pin` follow the same rule.
- The image rows are built on the coordinator, into the input
  embeddings. Qwen3-VL and Qwen3-Omni rotate by three-axis positions
  that the image's grid sets: they go to each follower as an int32
  carry (`position_ids`), which it does not send back, and they are
  priced one way (`HopWire.out_each`). The deepstack
  features of Qwen3-VL join its first layers, so those layers stay on
  the coordinator (`coordinator_first_only=True` with `min_head_layers`
  as their count).
- The mmproj's tensor bytes are priced in the coordinator's head bytes.
  The tower's transient while it encodes an image is not priced.
- A split with vision evaluates a prefill's input embeddings before the
  coordinator's layers run (`Split.embeds_first`, which
  `Prepared.install` sets): the tower runs there, so the first hop's
  `local_us`, which the profile learns as the coordinator's layers,
  holds them alone. A decode step and an unsplit model run as before.
- Every other mmproj keeps the model on one Mac under `auto`, and
  `always` splits it without vision when the folder scan paired it.
  Gemma 4, Qwen3.5 and 3.6, MiniCPM-V, Qwen3.8-Flash-Next,
  SenseNova-Loop, DeepSeek V4 and V4.1, HY4, Inkling-2, Muse Glimmer,
  Muse Spark, GLM-5.3-Flash, LFM3, Nemotron-H omni and Llava over Qwen2
  wait for adapters of their language models.

`tests/cluster/test_split_vision.py` runs an image turn on a split
Qwen3-VL and Pixtral pair through the serve pool, the MiniMax M3
container with its tower, and the Qwen3-Omni, Kimi K2.5 and Llava
language models given an image's embeddings and positions: the logits
equal the whole model's bit for bit. For Qwen3-Omni audio, the tests
drive an audio turn at the language model's boundary, since no small
audio tower exists to run through.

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
| a prefix-cache store | `CACHE_CLONE` with `snapshot`, a new stand-in |
| a finished row's store | `CACHE_CLONE` with `snapshot` and `row`, a new stand-in |
| a prefix-cache lookup | `CACHE_CLONE` with `reserve`, a new stand-in |
| `copy.deepcopy` | `CACHE_CLONE`, a new handle |
| a capacity reserve | `CACHE_RESERVE` |

The follower's caches are made on the first op, so building a stack, the
prefix-cache plan and the startup clone check send nothing. A cache never
made snapshots as empty. Frees go through `SegmentRef.queue_free` from
`__del__` and are never sent from it. A free queued on a link goes out
ahead of its next request. One thread for the process
(`gmlx-cluster-frees`) gathers those queued on idle links, and each such
link sends its own within `FREE_FLUSH_S` (0.5 s) on a thread of its own,
so an idle follower is not left holding memory freed here, and a slow
peer delays only its own link's frees. A link a request holds is tried
again a window later, as that request may be its last.

The stand-in has no `keys`, `values`, `offset`, `caches`, `bits`,
`is_single_row` or `from_state`, and `kv_policy_exempt` keeps it out of
KV quantization. Its `nbytes` and `admit_bytes()` are 0: the follower's
pool prices those bytes. It registers as a checkpoint cache, so a split
model's prefix cache runs in exact mode.

The prefix cache copies a stand-in through its `prefix_cache_clone`, one
op each way: a store's copy is a snapshot the follower holds for the
entry, and a lookup's is a copy of that snapshot reserved for the
request in the same op, which runs as a request's cache and takes no
snapshot's room. A finished row's store reads the row through a view
(`RemoteSegmentRow`) and copies it in that one snapshot op. The follower
reads the row as an extract does, left unevaluated (a view of the row for
a plain KV layer), and the clone copies it once into one booked snapshot.
A store whose key is capped short of the row sends nothing, as no remote
copy truncates. A copy the follower declines (`E_NO_ROOM`, `E_MEMORY`,
or `E_REFUSED` for a cache its clone helper refuses), of a handle it no
longer holds, or of a stand-in bound to no segment raises
`ClusterCacheMiss`. The prefix cache's clone helper in `apc.py` returns
None for it, so a store is declined, and a lookup is a miss that drops
the entry. The generic `prefix_cache_snapshot` and `prefix_cache_restore`
of a stand-in raise it with no op, so the disk tier declines a split
model's entries. In a warm merge, a row the follower no longer holds
makes `apc.py`'s merge return None, so the batch prefills cold.
`tests/cluster/test_remote_cache_surface.py` drives each of these through
the engine's own helpers with a fake segment.

The follower may drop a snapshot, or a prefix entry cloned from one, for
room (see Prefix snapshots held for peers). The first final reply on the
link that made it names it in its meta's `evicted`, whatever that
reply's status. `Link.on_evicted(handles)` takes the list, on the
requesting thread with the link held, and `mark_evicted(segment,
handles)` marks the stand-ins that hold those handles: each is a prefix
miss from then on, with no op, and frees nothing. An `evicted` that is
not a list of handles closes the link. A lookup that meets a dropped
handle before any reply named it is a miss too, as is a reserve on a
copy the follower no longer holds. A `Hop` sets its link's
`on_evicted` to its own, which marks the stand-ins and then drops at once,
from each prefix cache that stored a cache of that segment, the exact
entries and anchors that hold a marked one. The gmlx prefix cache
registers with the segment of each stand-in in a stack it stores as an
exact entry or an anchor, so the entry leaves before any lookup could
pick it. An anchor whose copy fails at a lookup all the same is dropped
there. No prefix cache sends an op while it
holds its lock, so the drop, which takes that lock on the requesting
thread, waits on no link. The stand-ins key a `SegmentRef` by its
identity, so a ref of any class, a dataclass among them, is one
segment.

## A split model's forward

`coordinator.install(model, adapter, plan, hops)` takes a model loaded
with the coordinator's segment (`Plan.coordinator`, with the embedding,
the final norm and the head) and one loaded `Hop` per remote placement
of the plan (`Plan.remote_placements`), in layer order (`hop.load` sends
the LOAD). It swaps the trunk's class for a subclass whose `__call__`
runs the adapter's `begin`, the remote hops before the coordinator, the
local layers, the remote hops after the coordinator, then `end`, with
the trunk's signature, module and name, so the engine's probes read as
before. Each segment gets the adapter's `carry_for` its range, and
`merge_carry` joins the carry it returns to the carry the coordinator
holds, so a family can keep there what a segment need not send back:
Gemma 4's per-layer inputs, Kimi-K3's bank entries made before the
segment, the wide families' token ids and row ids. The model's class
gets a `make_cache` that returns caches in layer order (one
`RemoteSegmentCache` per remote segment and the local layers' caches)
plus any coordinator-only `adapter.extra_caches` (such as the engram
token history of DeepSeek-V4.1 and HY4-Flash when layer `ids[0]` runs
on a peer), and a `fused_greedy_decode` of None where the model has
one, as that path runs
every layer here. `Split.uninstall` gives both their classes back.

`Hop.run` evaluates the hidden state and the carry, sends them in one
FORWARD with the handle of the request's stand-in (a stand-in's first
use makes its caches with one `CACHE_MAKE`), and checks the reply: one
float hidden state of the sent shape and only the segment's carry roles.
Anything else closes the link. The phase of the calling thread, else
prefill for more than one column, sets the follower's caps. The last
follower returns every column, and `end` runs on the shape the whole
model's trunk runs it on: at more than one row, a norm of the last
columns alone is not bit for bit the norm of all of them, so no column
is cut before it. FORWARD's `aux` (the last columns only) stays in the
protocol, unused by the coordinator. A trunk that takes `keep_last`
itself cuts where it chooses, before its norm in the Gemma 4 text trunk,
so a family with such a trunk is split only with an adapter that cuts in
that order (`trunk_order`); the conformance tests fail for one registered
without it. Gemma 4's adapter takes `keep_last` in `begin` and carries
it. The last segment, which holds the last layer that writes KV, writes
the caches from every column and runs the layers after it on the kept
columns, as the trunk does. Its reply keeps the sent width, the kept
columns last and zeros before them, and `end` cuts them before the norm.

A link error, a status after which the follower closes the link, and
`E_NOT_FOUND` or `E_STALE` on a FORWARD or on a cache op on a request's
cache leave the hop `broken`, and `Split.broken` gives the reason led by
the peer's name, once: a transport error names the socket's address and
a follower's answer its own name after the status, so neither repeats
it. The follower drops a request's cache only when its link ends or the
segment goes, and each of those closes the link, so such a status means
the two Macs disagree on what the split holds. Only a prefix copy, reserve or
merge may name a snapshot the follower dropped before a reply said so;
the stand-in makes that a prefix miss and the hop stands. A broken split
is torn down and planned again.

Each FORWARD reply carries the follower's headroom, total cache bytes,
live request cache bytes (`live_bytes`, excluding prefix snapshots), and
landed evictable peer snapshot bytes (`snapshots_ready_bytes`). Two hooks
read them, and neither changes a number without a split:

- `prefill_decay.split_headroom_bytes` returns `memory.floor` of this
  Mac's headroom. While a split model's forward or prefill sizing runs
  on the thread (`memory.bound`, let go of at the end), it returns the
  least of this Mac's headroom and each follower's last raw headroom
  (excluding evictable peer snapshots, so MoE prefill chunks do not widen
  past the follower's true free memory). Anywhere else it returns the
  local figure. The prefill caps read it.
  The governor reads `headroom_bytes`, this Mac's alone, so a short
  follower never makes it shed this Mac's rows or peer bytes.
- `project_admission` reads `memory.split_admission`. Each follower
  that has reported is priced from its own per-layer KV costs
  (`Split.peer_kv_costs`) at the joined batch width and depth
  (`max(live_depth, candidate_tokens)`, including remote cache depth on
  state-only coordinators), less its live request cache bytes
  (`hop.live_bytes`), plus the transient, against its headroom plus its
  reported evictable peer snapshot bytes (`Split.peer_snapshot_bytes`).
  When a split carries no per-layer peer costs it falls back to the
  plan's KV share ratio. This Mac keeps its projection against its own
  headroom. On a state-only coordinator, `admission_slack_bytes` and
  `governor._demand_bytes` respect `_kq_admit_state_only` and skip
  `FixedRows` boot entries so constant state is never billed per token.
  The admit gate defers a join the follower with the least room left
  cannot hold, before the governor is asked (evicting local models here
  does not free follower room, though dropping coordinator prefix
  entries can free remote snapshots), and the deferral line names that
  follower with its share and transient. Otherwise the governor's
  cover, the held tables' fit and the defer ceiling's handoff judge this
  Mac's projection against this Mac's headroom and governed budget, as
  without a split.

`Split.remote_bytes()`, the followers' cache bytes, is a resident
model's `remote_bytes` in `/v1/metrics`, never in this Mac's bytes.

## Stage ledger

Each `Hop` keeps a `HopLedger`. `Hop.run` reads `perf_counter_ns` at
its start, after evaluating the hidden state and the carry, after making
the request's tensors, at the send, at the reply and after its tensors
become arrays, and `stage_of` makes a `Stage` of those and the reply's
stats block. The follower's figures need no op of their own: the stats
block of each FORWARD reply carries `t_recv_ns`, `t_send_ns`,
`queue_ns` and `compute_ns`, on the follower's clock, and only their
differences are used, so the two clocks need not agree. `wire_us` is
`rtt_us` less `t_send_ns - t_recv_ns`. A request's first forward makes
its caches with a `CACHE_MAKE` between the tensors and the send, which
no field counts. `tokens` is the hidden state's batch rows times its
columns (a wide-residual family's streams are one token's), so a prefill
stage's times read per token.

The ledger keeps the last `KEEP` (1024) stages of each phase in a deque
and counts every one; a phase other than `prefill` counts as `decode`.
Each stage takes the next number of one count over the process
(`ledger.seq()` reads the last). `summary(since)` gives the nearest-rank
p50 and p95 of each field, from one tuple per kept stage numbered after
`since` (0: all, with `count` every stage recorded), and
`stages(phase, since)` the kept stages themselves. The sink of
`GMLX_CLUSTER_LOG` opens the file at the first stage after the variable
is set, writes the header to a new or empty file, flushes each row, and
follows the variable when it changes or goes. A file whose first line is
another header is left alone: the rows go to the first of `FILE.1`,
`FILE.2` and on that is empty or has this header. A file that cannot be
written logs one warning and is left until the variable changes.

## Segments hosted here

`Hosting` serves LOAD, UNLOAD, FORWARD and the cache ops on a follower's
listener, and adds the segments to its STAT, with this Mac's
`cluster.coordinate`. A FORWARD carries the hidden
state (and the carry roles of the model's adapter) and names the
request's caches by its header handle, or none for 0. It runs the
segment's layers on the segment's thread, under the command buffer caps
of the phase its meta names, marks the cache it ran on a request's cache,
and replies with the hidden state, its last `aux` columns when `aux` is
not 0, the cache's `size` and `bytes`, this Mac's `headroom_bytes`
(`memory.node_memory_report`, the one builder of a node's report) and a
stats block with the queue and compute times. A FORWARD that runs past
2 s sends `CONTINUE` frames in state `running`. A hidden state of
another rank or width, a tensor of no carry role, or a cache of another
row count is `E_PROTO`. `Hosting.close()`, once the listener has
stopped, unloads every segment left and takes its snapshot store out of
the governor, so the governor counts no peer bytes here of either kind.
A segment's thread that ends on an error, such as one its phase reset
raises after an op, logs it, drops the layers, marks its host stopped
and fails each op still queued with `SegmentGone`, so no caller waits on
a thread that has ended; an op on it from then on is `E_EVICTED`. A
segment that stops for any reason while links hold it, evicted, drained
or ended on an error, hangs those links up from its thread
(`Hosting._gone`), so each coordinator sees its link end before its
next request rather than at a failed op of it, and before it drops the
layers. The window left: a request admitted before the hang-up lands fails at
its first op, and a peer gone with no FIN is seen only by an op. The
pool then takes its entry out on a thread of its own, whatever holds
it, and no acquire returns a segment whose thread has ended (a LOAD
that comes first takes it out under the build lock), so the
coordinator's next LOAD builds the range afresh.

A LOAD's meta names the GGUF's `identity` (64 hex), the `file` to look
for, the range `start` and `end`, `kv_bytes` (the KV room the
coordinator planned for that range), and `dtype` (the coordinator's
activation dtype, so heterogeneous Macs match across hops instead of
promoting to float32). A `kv_bytes` above this Mac's memory is
`E_NO_ROOM`. For a family whose forward a process setting changes beyond
rounding, LOAD also carries `settings` (`SegmentAdapter.settings`,
applied to VLM splits as well). That map covers Kimi-K3's
`GMLX_KIMI_ATTNRES` and GLM-5 Next's `GMLX_GLM5_SPARSE_DISABLE` (each
read once at import), llama and SmolLM3's `GMLX_SPARSE_ATTN` (on once a
llama load installed that route in the process, with `GMLX_SPARSE_K` and
`GMLX_SPARSE_MIN_S` only while it is on), Gemma 4 text's
`GMLX_SPARSE_ATTN` where `GMLX_SPARSE_ARCHS` names `gemma4_text`, HY4
and HY4-Flash's `GMLX_HY4_SPARSE_DISABLE`, DeepSeek-V4.1's
`GMLX_DS41_QAT`, and MiniMax M3's `GMLX_MSA_F32_SCORES`. The coordinator
reads each where the model reads it. Flags read at build
(`GMLX_SPARSE_ATTN`, `GMLX_SPARSE_ARCHS`) come from the model's env
window before its process env. Flags read at each call (the sparse
budget and depth, `GMLX_HY4_SPARSE_DISABLE`, `GMLX_DS41_QAT`,
`GMLX_MSA_F32_SCORES`) and the two read at import come from the process
alone. It leaves out a setting at its default, Kimi-K3's excepted. The
follower compares its own process's values. Speed seams such as
`GMLX_K3_MOE_MIX` are not carried. `rope`, when the model has
`rope_scaling:` options, carries them in that block's keys
(`hop.rope_block`): the follower loads its layers under them, as an
unsplit load does, refuses options the architecture does not take with
`E_REFUSED`, and keys the pool entry by them, so layers under other
options are another segment. The coordinator prices the split's KV at
the context the options give. `msa`, for an architecture whose MSA
indexer may come from a sidecar GGUF (`loader._INDEXER_SIDECAR_ARCHS`),
says how the coordinator's load runs its sparse attention
(`hop.msa_block`): `dense` under `GMLX_MSA_DISABLE=1`, and the identity
and file name of the indexer sidecar it merges, which
`GMLX_INDEXER_SIDECAR` may name, or none, each read from the model's
env window before the process env, as its load reads them. Each Mac's
load merges the sidecar beside its own copy under its own settings, and the identity
covers the model alone, so the follower works out the same for its copy
and refuses with `E_REFUSED` a LOAD whose `msa` differs in `dense` or in
the sidecar's identity, naming both: one split runs one attention on
every Mac. Each Mac may name its copy of the sidecar as it likes, so the
file names show only in the refusal. A LOAD with no `msa` is of a
model that takes no sidecar, as linked Macs run the same source, so the
follower reads nothing for it. The one exception is two dev trees of
one version linked under `GMLX_CLUSTER_ALLOW_SKEW`, whose sources may
differ in which architectures send `msa`. `tables` is the table setting
the coordinator's plan priced the lookup tables under (`hop.tables_block`):
the model's `tables:` key, else the shell's `GMLX_STREAM_PLE`, as `""`
(automatic), `memory`, `1` (disk) or `0`. The follower prices the range
under it, loads it with `GMLX_STREAM_PLE` set to it, and under `memory`
holds the tables its gate priced in memory, so it keeps the tables where
the plan put them. It keys the pool entry by it, and a value of another
form is `E_PROTO`. The follower looks in its model
folders for a file of that basename and identity, and answers
`E_NOT_FOUND` when it has none. Every identity, the coordinator's (the
make, the plan, the profile it reads) and the follower's, is
`identity.file_identity`: the shards of a split GGUF are found by name
beside the path as given, before any link is followed, so a Hugging Face
cache's links into its blob store hash every shard; it is read again
when any shard's device, inode, size, modification or change time
moves. A range that is no segment of the model, or layer 0 on a
`coordinator_first_only` model, is `E_REFUSED`, and so is a LOAD whose
settings differ from the follower's own, with a message naming both
values. While the pool builds the
segment the follower sends a `CONTINUE` every 2 s, with the state
`queued` while the load waits behind another build of this Mac's, then
`loading` and the bytes of the segment's tensors read so far. The
page-cache populate reads those tensors and no others of the file, and
its readers count each run as they read it, so the count rises while
they read. A LOAD that starts while a load of the whole file streams it
joins that stream and counts only its own tensors' bytes. Once the
populate has read them, and when none runs (the pages are resident, or
`GMLX_RESIDENCY_WARM=0`), the count stands still while the loader works
on the rest. The coordinator fails the LOAD once `timeout_s` passes
without progress: a load that hangs, and also one whose stages after
the populate take longer than that. Each segment load logs its time and
how long the count stood still at its end:

```text
cluster: layers 40-80 of Big-Model-Q4_K_M.gguf loaded in 31.20 s; the populate counted 41023012864 tensor bytes, and the count stood still for the last 2.10 s
```

`tests/cluster/test_two_process.py` records the two figures of a minted
GGUF's segment, with the populate and with `GMLX_RESIDENCY_WARM=0`, and
checks that both figures are reported cleanly.
The reply's header model id names the segment on this link, and its meta
has `model`, `start`, `end`, `weight_bytes` and `kv_bytes`. A second
LOAD of the same range on a link gets the same id; a LOAD from another
link shares the same layers, priced by the first LOAD's `kv_bytes`. A
link carries one range, since its end frees every segment it loaded: a
LOAD on it for another range is `E_PROTO`.

Each segment is an entry of the follower's residency pool, of kind
`gmlx_segment`:

- It is priced at the bytes of the tensors its layers read, from the
  shards' headers, plus `kv_bytes`. It has no adapter bytes. The load
  gate applies, and its refusal is `E_NO_ROOM`.
- The untracked weight bytes its load registers are the entry's, as a
  chat build's are: its teardown forgets them, and so does a load that
  fails.
- It never overcommits the budget or `cluster.reserve_gb`. When
  `budget_gb` is 0 and `cluster.reserve_gb` is set, segment admission,
  eviction and worker reservation price against `local_room_bytes()`
  less the reserve. When the idle entries cannot make its room, the LOAD
  is `E_NO_ROOM` and nothing is evicted. That check runs before any
  table a model of this Mac's holds in memory is asked to drop, so a
  LOAD this check refuses drops none.
- An idle segment is evicted before any idle model of this Mac's, however
  old that model is. Idle segments go in order of last use, which moves
  each time its count of live caches falls to 0 (an op held on it that
  leaves no live cache counts too), and each time a LOAD from a link
  that does not hold it yet loads it or finds it loaded.
- It is never pinned, and a pin or keep mark of the same file holds only
  this Mac's own model of it. It is none of this Mac's models: the busy
  paths, `/v1/models`, the queue caps and the capacity routes leave it
  out. The pool's stats list it with kind `segment`, `kept` false. An
  `/unload` of every model leaves a segment that holds a live cache, and
  its reply names it in `skipped_segments`.
- One thread per segment, `gmlx-segment-<file>-<start>-<end>`, loads its
  layers, runs its ops in the order they arrive, and tears it down. An
  op's meta `phase` (`prefill` or `decode`) sets that thread's command
  buffer caps through `cb_phase` before the op runs. A decode op puts the
  thread in its decode phase, as an engine's decode step does, so a
  prefill of this Mac's own engines beside it takes the caps beside a
  decode. The thread leaves its decode phase after an op that leaves the
  segment no live cache, as an engine with no request in flight does.

A segment is busy while its links hold live request caches, and no
evictor takes a busy entry. Every handle is live except a prefix-cache
snapshot (`CACHE_CLONE` with `snapshot`), which is how the prefix cache
stores an entry. A lookup's copy (`CACHE_CLONE` with `reserve`) is live
from its clone, as is a copy of a snapshot once it is reserved,
prepared, finalized, extended into or filtered. A segment that holds
only prefix entries is idle. An op that
may make a live cache holds the segment busy from its arrival until its
count lands, so no evictor takes the layers it is about to run on.

While any link holds a segment it has no idle TTL. When a link leaves,
by UNLOAD or a dropped connection, the caches it made are freed. Once no
link holds the segment, the reaper may unload it after
`SEGMENT_KEEP_S` (300 s), so a link that comes back finds its layers
loaded. The last link's UNLOAD of an idle segment tears it down as soon
as no build of this Mac's holds the build lock, under that lock, as
every teardown, so no load's gate measures while it frees. The teardown
runs on a thread of its own, so the reply does not wait, and a link that
loads the range again before then keeps the layers. A segment evicted
for this Mac's own load hangs up the links that hold it; an op that
reaches it before the hang-up is answered `E_EVICTED`, and the link
closes.

When a load of this Mac's own needs room that only busy segments hold,
it drains them. After the load's header checks and before the build
lock, the pool walks its entries as the eviction does, under the same
budget and count-cap test: the idle entries in eviction order, then the
busy segments, least recently used first, until the load fits. A load
the walk empties the pool for fits, as the eviction loads it alone over
the budget. Among busy segments the least recently used is the one busy
the longest. Each busy segment it needs is marked draining. When the
busy segments cannot make the room either, none is marked, and the load
goes on as it does today. A segment's load never drains another.
Another load's build in flight is not counted in the walk: it lands
busy or idle, which the walk cannot tell, and the eviction and the
measure under the build lock count it once it is in. So two requests
for one model drain nothing for a second copy, and a load beside a
build that lands idle, as a warm-up's does, drains nothing that the
eviction of that entry would make room for.

- Every reply on a draining segment's links carries `DRAINING` until its
  teardown ends: the replies to its ops, PING, STAT and the refusals. A
  link that holds no draining segment hears none. STAT's `draining`
  field says the same per segment.
- A LOAD of a draining segment's range is `E_NO_ROOM`, on its own link
  or another.
- The follower runs every op its links send meanwhile; admitting no new
  rows to the split is the coordinator's part.
- The segment is torn down the moment its last live cache goes, whether
  or not the load still waits, on a thread of its own
  (`gmlx-segment-drained`) and under the build lock, and hangs up its
  links.
- The load waits for those teardowns with no lock held, up to the
  pool's `drain_wait_s`, 120 s by default, which the serving node sets
  from `cluster.drain_wait_s` once its listener runs. Past it
  the load takes today's path: a resident load goes over the budget, and
  a streamed one gets the retry 503. The segments keep draining, so a
  retry finds the room.
- From the mark until the load reaches its eviction or gives up, a
  segment's load counts the load's bytes as held, so a peer's LOAD that
  would take the room a teardown freed is `E_NO_ROOM` and re-plans.
  The hold is one per model: a second request for the same cold model
  holds nothing more, and none counts once the model's build, which
  counts its bytes, is in flight, or once the model is resident.
- A streamed build whose install prices it up and defers for bytes only
  busy segments hold marks them draining the same way, so its retry
  finds the room.
- A LoRA turn whose budget test needs room that busy segments hold, past
  the idle entries and the chat models in use, drains them the same way,
  holds the room as a load does, and waits for them in its wait for the
  chat models in use, up to its `Retry-After`. A drained segment's
  teardown counts as a release in that wait, so the turn tries again
  once the room is free. Its 503 past that says the layers other Macs
  placed here drain, and names no file of theirs.
- Measured room is room. A load of this Mac's own whose gate finds the
  measured working set short, after the budget passed, takes the landed
  peer snapshots first, then the idle segments, each torn down at once,
  and only for what is left drains the busy segments whose bytes cover
  it, least recently used first. It leaves the build lock and the
  worker reservation, holds its room as a budget drain does, waits for
  the teardowns with no lock held and measures again. Past its deadline
  it answers the retryable 503 as today, and the segments keep draining
  for its retry. A plain MoE build whose keep check would stream its
  experts, or read its tables from the file, for room busy segments
  hold drains and waits the same way before it picks that mode, and
  takes the mode past its deadline. A LoRA turn whose measured room is
  short reclaims landed peer snapshots first, accounts for unfreed
  pending bytes, takes idle segments even while a chat model is busy,
  and drains busy segments when no chat model is waited on, holding the
  room as for the budget. None drains a segment it does not need.
- Every wait of one load, the measures' settles and the drain waits,
  shares one deadline of `drain_wait_s` from its start; a LoRA turn's
  is its `Retry-After`, capped at `drain_wait_s`.
- The segments draining already count first in those walks and in the
  LoRA turn's budget walk, as their bytes come free whatever the walk
  marks. In the measured walks so does a draining segment whose last
  cache has gone and whose teardown has not yet run: a turn that
  measures in that window keeps waiting rather than answer the 503. The
  budget walk counts that segment among its idle entries instead.

An acquire for a draining entry's key never gets that entry, and only
the warm waits for its teardown. The routes that warm (chat, responses,
messages, completions, systemone and prewarm) load the model on a thread
before the handler's own resolve and keep the warm's hold until the
handler returns, so a resolve that waited would hold the entry its
teardown waits for. Every other acquire that meets a draining entry, at
either of the pool's lookups, on the event loop or on a worker thread,
raises `DrainDeferred`, a 503 `model_load_deferred` with the floor
`Retry-After`. That covers the handler's own resolve, the routes that do
not warm, such as tokenize, the keep warm, which leaves the load to the
first request as on any failed warm, and the preload, which retries a
deferral with its back-off up to `GMLX_PRELOAD_RETRY_S`. A warm that meets a
draining entry, or whose entry starts draining before the handler's
resolve, lets its hold go, waits for the teardown on a thread of its own
rather than the default executor the token steps share, and takes a
fresh entry, so a request that only warmed adds no rows to a draining
split. A load of another model does not wait. `mark_draining(entry)`
marks any entry draining, and `retire_draining(entry)` tears it down
once no live request holds it, for the split entry of a coordinator
whose follower drains.

Cache ops name their handles in meta `handles`, or in the header's
handle. The follower makes each new handle with its link's epoch. A
handle of another link is `E_STALE` and an unknown one `E_NOT_FOUND`.
Active handles are capped at `MAX_HANDLES_PER_SEGMENT` (4096) per
segment and `MAX_HANDLES_PER_LINK` (4096) per link, and batch ops cap
row counts at `MAX_BATCH_ROWS` (4096). `CACHE_FREE` is `NO_REPLY`
(grouping handles per segment into one call, bounded by the frame's
`META_MAX`), and one sent without `NO_REPLY` is `E_PROTO`. A reply
carries the tokens the caches hold (`size`), their `bytes`, and the new
`handle` for an op that makes one. `CACHE_TRIM` is `E_REFUSED`, and so
is `CACHE_PREPARE` or `CACHE_FINALIZE` on caches without that step,
`CACHE_FILTER` with no rows, and any mutating op (`CACHE_PREPARE`,
`CACHE_FINALIZE`, `CACHE_EXTEND`, `CACHE_FILTER`, `CACHE_RESERVE`) or
`CACHE_MERGE` naming a prefix snapshot. `CACHE_EXTEND` and `CACHE_MERGE`
reject duplicate handles with `E_PROTO`. A `CACHE_FILTER` or `CACHE_EXTRACT` row past the
batch's rows, and a `CACHE_MERGE` whose `prefix_lens` does not name one
length per cache, are `E_PROTO`, and so is a `CACHE_PREPARE` list whose
length is not the rows, or a `CACHE_MAKE`, `CACHE_PREPARE` or
`CACHE_MERGE` value below 0 or past 2147483647. An empty `CACHE_MAKE`
`left_padding` makes one row. An op that runs out of memory is
`E_MEMORY`.

A follower trusts a paired coordinator with neither its memory nor its
indices. Before it runs, each op that grows caches or allocates prefill
transients is priced (`SegmentHost._admit`): a `FORWARD` at the sum
of the KV its columns add and its prefill transient (hidden activation
and attention score or fused mask bytes, also checked when `handle == 0`
or KV growth is 0), a `CACHE_RESERVE`, a `CACHE_CLONE` with `reserve`, a
copy of a live cache, `CACHE_EXTRACT`, `CACHE_EXTEND` and `CACHE_MERGE`.
The prices come from
the header's KV costs for the range (`capacity.boot_costs`); without
them from the bytes a cache holds a token, or, for a cache that holds
none yet, a float16 key and value a layer at the model's width, or at
its KV heads' width where that is wider. A cache
allocates in steps, so the bytes it holds a token are never taken above
that width price. An op past both the LOAD's `kv_bytes` that the live caches leave and this
Mac's headroom, as its reports give it to the coordinator's admission,
first tries to drop the oldest landed peer snapshots (preferring the
segment's own snapshots, all or none, keeping the op's own handles).
Pending cross-segment drops are tracked by owner against the post-drop
headroom read. When that still does not fit, the op is `E_NO_ROOM` with
the live caches as they were and the link open. Where
the header or a cache gives the price, a request inside the
coordinator's admission is never refused here. The width price is only
for a header with no KV costs, whose first prefill would else take any
room.

Each integer carry role names its valid range in its family
(`carry_ranges`, `hop.CarryRange`): token ids below the vocabulary,
a `keep_last` of at most the columns sent, key picks below the keys
held (a decode batch's row of no picks is all -1), n-gram row ids below
each slot's table rows, row positions inside int32, and the shape of
each. A request whose integer carry is outside
it, or an integer tensor for a role with none, is `E_PROTO` on the
follower; a reply so is a protocol error on the coordinator, which
closes the link. The check is one reduction a hop.

STAT's meta carries `offer_bytes` from `pool.peer_offer_bytes()` (the
room this Mac offers peers after `cluster.reserve_gb` and non-evictable
resident bytes, or 0 when the model count cap leaves no evictable slot)
and `segments`, one object per segment with `identity`, `file`, `start`,
`end`, `weight_bytes`, `kv_bytes`, `cache_bytes`, `handles`, `live`,
`links` and `draining`. The cache figures are as of the segment's last
op, and `links` and `draining` as they are now. The stats block's cache
bytes are their `cache_bytes` summed.

`tests/cluster/test_segment_entry.py` loads a tiny GGUF's segment over a
real loopback link and runs every cache op on its real caches.
`tests/serve/test_residency_segment.py` covers the pricing, the gate, the
eviction order and the busy rule, `tests/serve/test_segment_drain.py` the
drain and the wait for a draining entry, and
`tests/serve/test_cb_phase_threads.py` counts the command buffer commits
of a segment thread in decode beside an engine thread in prefill, while
a row is in flight on the segment and once its cache is freed.

## Prefix snapshots held for peers

A segment's pool entry counts the prefix-cache snapshots its peer stores
here besides its weights and KV room, in `snapshot_bytes`: each snapshot
(`CACHE_CLONE` with `snapshot`), and each copy of one that is no
request's cache yet, from its clone until it is freed or runs as a
request's cache, which its KV room prices from then on. A lookup's copy
is reserved in its clone and is a request's cache from the start, so it
takes no snapshot's room. The pool's `figures` carry their sum as
`snapshots`, inside `resident`, and the landed ones' as
`snapshots_ready`.

- A new one is counted before its clone at the bytes of the arrays the
  clone copies, read from their shapes (a window's or a chunk's whole
  buffer, a quantized cache's packed state, a plain cache's tokens), or at
  its source's bytes where the copy cannot be read that way, so the count
  is never below what lands, and at the clone's own bytes once the clone
  lands. It fits both the effective budget (falling back to
  `local_room_bytes()` when `budget_gb` is 0 and live headroom is
  unmeasured, less `cluster.reserve_gb`, beside resident, drain holds,
  request bodies, tearing and incoming bytes) and live headroom
  (adding `landed_in_cache()` under `cap_applies()`, less reclaimable
  tables, incoming and body bytes, unready snapshots, building bytes,
  drain holds, reserved stream room, pending LoRA bookings and
  `cluster.reserve_gb`), as well as the `MAX_PEER_SNAPSHOTS` (2048) cap,
  or the oldest landed peer snapshots of any segment make its room, all
  or none. The one it is cloned from is never taken. When they cannot
  make it, the CLONE is `E_NO_ROOM` with nothing taken, and nothing else
  is evicted for it: the prefix cache declines the store.
- A batch cache of more than one row is `E_REFUSED` as a snapshot before
  any room is counted, as the prefix cache's clone helper takes one row.
- A clone from a snapshot makes that snapshot the newest, so a prefix in
  use is taken last. A hit takes no room, so it never costs the entry it
  hit or another.
- Every room check of this Mac's counts the landed snapshots as room and
  takes them first, oldest first: a load's eviction and drain walk, a
  segment's LOAD, a LoRA turn's budget and measured room, an upload's
  intake, and the figures request plans and body intake read. Only then
  do idle segments go, then this Mac's idle models, and only then is a
  busy segment marked draining. A snapshot asked for on a draining
  segment is `E_NO_ROOM`.
- A check takes snapshots only when it goes on with what it takes, all
  or none: a LoRA turn takes them first only when they make its room
  alone, else with the models its eviction takes, and a turn refused at
  once takes none. A streaming load that the snapshots and every idle
  entry cannot fit takes no snapshot: it evicts the idle entries and
  defers, as it does with no cluster. A keep or table step past
  its load's deadline takes none and marks no segment, as it goes on in
  another mode. Bodies being read that reach into the snapshots' room
  take them.
- A snapshot taken leaves the count at once, and its bytes are pending
  until its segment's thread drops it, in order with that segment's ops.
  The thread drops it only while it is still no request's cache, and
  names the ones it dropped to the hosting, which adds each to the
  `evicted` list of the link that made it. Each reply on that link, of
  any op, STAT and refusals included, carries up to
  `MAX_EVICTED_PER_REPLY` handles from that list and leaves any overflow
  queued for later replies.
- The drop lets go of the snapshot's caches with no lock held and counts
  the bytes down after. It clears nothing: each landing of this Mac's own
  takes, a store's room included, marks MLX's cache dirty, and the next
  measure that reads that cache as used clears it once before it reads,
  with no pool lock held. Those are the headroom under the wired cap, and
  every check of the memory not wired, cap or not, as the cache reads as
  wired while a generation holds MLX's wired limit raised: the load gate's
  kernel check, the wire checks and the governor's kernel floor. A
  measure that finds a clear running waits for it.
- A measure reads the bytes still pending as free and waits for none of
  them, as a peer's long op on the segment's thread would hold it. A drop
  stops counting as pending before it frees a byte, and a measure that a
  landing moved while it ran, and that defers or returns a figure, reads
  once more after the clear, so each byte reads as pending or as free,
  once.
- The governor takes them through the store `Hosting` installs
  (`PeerSnapshots`): `nbytes()` is the landed ones' sum as of `figures`,
  `pending()` the bytes taken and not yet dropped, and `evict(want)`
  takes the oldest landed ones until they cover `want`, all of it
  pending. A snapshot whose clone still runs is never taken.
  `Hosting.close()` takes the store back out if it is still the one
  installed.
- A segment's teardown forgets its snapshots, whose bytes leave with its
  entry. The idle segment bytes the governor reads leave the snapshots
  out, as it counts them first.

`tests/cluster/test_snapshot_ownership.py` covers both ends over a real
link.

## Peer bytes in the governor

The memory governor (`gmlx/serve/governor.py`) frees the bytes this Mac
holds for its peers before its own caches. They are the prefix-cache
snapshots held here for the segments other Macs placed on this Mac, and
those segments while they are idle. `gmlx/cluster/memory.py` reads and
frees them:

- `peer_reclaimable_bytes()`: the snapshots, and the idle segments that
  are neither draining nor pinned. A segment counts at what its teardown
  frees, not at the room its load was priced at: the zero-copy weights
  it alone holds, its weights held as copies, and the caches it holds
  past its snapshots. An idle segment holds no KV room: a request makes
  its caches.
- `peer_pending_bytes()`: the bytes freed and not yet back. A segment the
  governor takes leaves the pool at once and tears down on a thread of
  its own (`gmlx-segment-shed`). Its copies and caches count here until
  the teardown has let go of them and cleared MLX's cache, its zero-copy
  weights until it lands, which is before they leave the weight estimate,
  under the pool's lock. A segment whose teardown would free nothing, its
  weights shared and no cache held, is not taken.
  A snapshot taken on it and not dropped yet counts once, as the
  snapshot's. A segment the pool evicts or drains for a load is that
  load's room, and never counts here.
- That teardown takes no build lock, which a cold build holds for as
  long as it loads; the join the governor frees the bytes for would wait
  that long, and past the defer ceiling every cache would go. A gate that
  measures counts the bytes as coming free instead: the load gate, the
  plain MoE build's keep check and the LoRA turn's measured room wait for
  those teardowns before they measure, up to the load's or the turn's one
  deadline, so a free in flight never defers them. A teardown older than
  `drain_wait_s` counts as used again, with one log line, and no later
  measure waits for it. An upload's
  admission, its measure and its store turn share one deadline, and so
  does the 503 of a turn that never started.
  The budget's figures count them free already, so a refit, which
  checks only the budget, needs no wait. An unload's and an eviction's
  teardowns stay under the build lock.
- `evict_peer_bytes(want)`: frees snapshots oldest first, then whole idle
  segments, least recently used first, only for what the snapshots
  cannot cover. It returns the bytes freed now and the bytes newly
  pending.

`set_snapshot_store(store)` installs the store of the snapshots; the
segment hosting installs its own. With none installed they count 0.
With no segment hosted here and no store, each function returns 0 and
frees nothing, so the governor's numbers are what they are without a
cluster.

Admission. When a join is over the budget in green or yellow,
`cover_admission_shortfall` counts the peer bytes in the room, those
coming back included. If the room cannot cover what the join is short,
nothing is evicted, as without a cluster. The bytes coming back come off
the shortfall first, so nothing is evicted for bytes about to return.
Peer bytes go next, then the prompt cache pool, then the drafter's
prefix layer. While bytes coming back count toward the shortfall, the
join defers on every pass with no retry back-off and evicts nothing for
them. The first pass after they land clears the MLX cache, measures the
shortfall again, and admits the join on the governor's test when it is
gone; else the pass goes on as a normal one for what is short. The wait
belongs to its join: only a pass whose candidates include one of its
rows skips the back-off or lands, such as the rest of the join after the
defer ceiling admitted its head. Another join can reach the head of the
queue first, as a row the tick guard requeues there does. Once peer
bytes landed while a join waits, the first pass of any join clears the
MLX cache before it measures, with no back-off, and admits that join
when it fits, unless a table held in memory counts as room: then the
pass goes on as a normal one and the gate asks for the table's drop
first. A waiting pass whose own bytes coming back cover the shortfall
defers without reading the prompt cache pool or the peer bytes left. The
wait stays the waiting join's, whose own pass then lands, and evicts for
itself if the row took the room. Each pass books the bytes it leaves
coming back to its join, and counts the bytes coming back as freed but
those booked to other joins, so a row requeued ahead of the waiting join
counts none of the join's and evicts once for its own, then defers with
its retry back-off and leaves the wait as it is. The book follows the
bytes coming back down as they land, oldest first. The gate clears the
wait, and a join's booked bytes, when a pass admits any of the join's
rows, alone on an idle batch included, once none of them waits in the
queue, however they left it, and when the generator closes, so the next
join's first pass is a normal pass.

Sheds. Every shed of the registered caches (`_evict_registered`) takes
peer bytes first, up to its need, at any wired limit. A first dip
under the kernel floor needs its deficit in bytes. The other sheds need their fraction of the registered bytes and
the peer reclaimable bytes together, so a Mac with no caches of its own
still frees peer bytes. The registered caches then shed only the
remainder, as a share of their own bytes. A segment in teardown counts
as freed, and the tick does not wait for it. A full fraction takes all
of both. With no peer bytes, each shed frees what it frees with no
cluster.

Each shed books its peer bytes to a consumer of its own
(`cluster_memory.Shed`), so they count for no join, load, LoRA turn or
upload. Every read of the memory after a shed counts the bytes of every
shed still coming back as freed: the tick's headroom, the headroom a red
reclaim reads again, and the kernel floor's memory not wired, on its
reclaim and on each later sample, there only while MLX's wired limit is
raised. A shed's measured recovery adds its own takes still coming back
and the zero-copy weights of its own segments that landed, which MLX's
active bytes never held.
`peer_shed_figures()` reads both for each shed under the pool's lock,
and each read of memory takes them first: a byte that leaves memory
between the two reads counts as freed twice, never not at all, and a
take that lands between them counts as landed or as pending, never as
neither. Nothing else in the weight estimate moves it: a model that loads in the window is no
loss of the shed's, one that unloads no recovery of it, and another
shed's take that lands or counts as used again is neither. So no shed
met by a slow teardown reads as failed, and red fails no row for bytes
on their way back. A shed that frees nothing still goes red. A shed that
took no peer bytes is measured by MLX's active bytes alone, as with no
cluster.

`tests/serve/test_governor_peer_bytes.py` covers both paths on a pool
with real segments and a stand-in snapshot store, and that with no
cluster the governor's numbers do not change.

## Placement

`plan_split(layer_costs, spec, offers, *, ctx, width, policy, pins,
profile, short)` returns a `Plan`: its kind (`local` or `split`), one
placement per Mac with the bytes it needs and the room it offers, and the
reason for each choice. `price_for(path, ...)` prices a GGUF once, as a
`Priced`, and `plan_priced(priced, offers, ...)` plans it, so a split
planned again without a Mac does not price the file again.
`plan_for(path, offers, ...)` does both. `short`, under `auto`, is why
the build found the whole model does not fit this Mac, from the room it
measured: the plan then splits whatever the priced fit says, and its
first reason quotes it. `local_kv_costs(costs, end)` is the KV of layers
`[0, end)`, with their share of the entries no one layer owns, which
prices a split coordinator's capacity table.

- Each Mac is priced for exactly the tensors its segment reads. Layer
  weights are the GGUF tensor bytes grouped by `blk.N.`; a block tensor
  the adapter names in `segment_extra_tensors` counts on every Mac. The
  embedding and head count on the coordinator; other tensors outside the
  blocks count on every Mac. A block past the trunk (MTP or nextn) counts
  on none, since no segment reads it.
- KV per layer comes from `capacity.boot_costs`, split per layer along the
  config's cache geometry, priced at `ctx` tokens for `width` requests.
  Entries no single layer owns are charged by each range's share of the
  layers. Every Mac also holds the prefill transient at that depth.
- This Mac's room is the serve budget less the admission reserve. For a
  MoE whose keep check failed for the memory free now (`NeedsPeers`
  with `room_bytes`), it is at most what that check found free: the
  memory not wired less the kernel floor, and the wired cap, each less
  the room resident streamed models keep. A peer's is the `offer_bytes`
  its STAT quotes, or, when it quotes none, the budget of a Mac of its
  RAM, marked estimated. A STAT whose `offer_bytes` or `ram` is not a
  number from 0 to 2^50 leaves that Mac out, with its line, and closes
  its link.
- The ranking order breaks ties in steps. First is no split when the
  model fits here (`auto`). Next are the fewest Macs, then the least
  time from a profile's per-node layer and hop times or chip estimates
  (Profiles, below) by the objective. After that comes a thin
  coordinator (this Mac holds the embedding, the head and layers up to
  the first legal cut, and a Mac that fits the whole model holds the
  rest, never with pinned cuts), then the most layers on this Mac and on
  each Mac in turn, and finally the node names. The thin coordinator only
  breaks a tie of the times, as
  between two Macs of one chip with no profile, or when nothing times
  them; it never overrides a time difference, `optimize` or a pin. A
  faster peer that fits the whole model gets the thin cut from the times
  alone (`_best_cuts`), and `Plan.thin` is set either way. For each order
  of the Macs a search over the legal cuts finds the best cuts, so the
  plan depends only on its inputs. The orders (`_orders`) leave out a
  Mac whose room holds no single range between two legal cuts and any
  order that cannot hold the layers left by a bound on rooms, and take
  Macs of one room and one set of times as one, the first names first.
  A count of Macs is ruled out when the most legal ranges each Mac left
  holds from any one start cannot cover the ranges left. With the cuts
  pinned, each Mac in an order takes only its pinned range, so orders
  the pins refuse are never counted. A plan ranks at most `MAX_ORDERS`
  (2000) orders, the largest rooms first, and each count of Macs visits
  at most `MAX_STEPS` (50000) partial orders; past either bound the
  plan's reason names the bound that stopped the search. Times rank only
  when every order of that many Macs that fits has them; else each order
  is ranked as without a profile, the plan has no estimates and its
  reason says the profile is not read.
- A split always has two Macs or more in layer order from layer 0,
  with `Plan.coordinator_index` marking this Mac (ties break to the
  earlier coordinator position). `nodes` names this Mac too, so one
  name is refused by the config, by `gmlx cluster plan --nodes` and by
  `plan_split`.
- `pins` fix the Macs (with this Mac at any position allowed by the
  adapter), the cuts, or both. With both
  pinned, a plan that does not fit is returned with `fits` false and the
  Mac that is short. With only one pinned, no split that fits leaves a
  local plan whose reason says no split over the paired Macs holds it,
  with each Mac's room.
- The objective (`objective`, `prefill_weight`, `chunk`) says what the
  times are summed for. `objective_of` resolves `optimize` and
  `prefill_weight` with a model's values over the `cluster` block's.
  `chunk` comes from `PREFILL_STEP_SIZE` in the build's env, else
  `server.prefill_step_size` when planned outside the server (`gmlx
  cluster plan`, while a server's start puts it over the process env),
  else the process env, else 2048. `decode`: a
  decode token, each layer's `layer_s` and each hop's round trip.
  `prefill`: a prefill chunk, each layer's `prefill_fixed_s` plus its
  `prefill_s` times `chunk`, and each hop's round trip plus what the
  chunk crosses it as, out and back, at the link's rate
  (`_Pricer.wire(a, b) * chunk / rate`; no rate, no such charge, and a
  reason names the peers without one). `LayerCosts.hop` is the
  adapter's `HopWire` (`SegmentAdapter.hop_wire`, which `model_spec`
  sets on the spec at this Mac's activation dtype, or float32 for
  NemoChonk's three residual streams): the hidden state (`hidden_dims`,
  times the stream count on a wide residual) each way, and the carry by
  the hop's layers (`carry_wire`): Gemma 4's per-layer inputs
  of its range out, Kimi-K3's bank entries made before it out and in
  it back, the token ids out (DeepSeek-V4), the ids and n-gram row ids
  out and `pre_mix` each way (DeepSeek-V4.1), the key picks (HY4, whose
  layer 0 owns an indexer, once the keys pass `index_topk`) out to a hop
  that opens on a layer with no indexer and back from every hop but the
  last, and the row ids and live flag out (HY4-Flash). A prefill chunk
  under a plan also sends HY4-Flash's next-chunk row ids, a step's worth
  (`HopWire.sent_planned` of `chunk` at a step of `chunk`), which only
  the prefill sum charges at the link's rate. `Profile.rates` is the
  rate a peer is priced at: its own of at least 1 byte per second,
  else, with a round trip, the median of the rated peers on its
  `Profile.transport`.
  `balanced`: `1 - prefill_weight` times the decode sum over its value
  with every layer on this Mac, plus `prefill_weight` times the prefill
  sum over its own, in integer units of 1e-12, so neither phase's scale
  outweighs the other. A profile without a prefill time for every Mac it
  times plans for decode, with a reason that says so. `est_token_s` is
  always the decode token's time and `est_prefill_s` the chunk's, None
  without prefill times; the plan's JSON names its `objective` and
  `chunk`.

A coordinator plans with the saved profile of the GGUF it splits and
the chip estimates (`profile.load`, then `profile.planner_profile` of the
offers, the priced costs and `ClusterCfg.transport_for`), at each make
and in `gmlx cluster plan` and the plan route, which name the profile
they read. Each offer carries the chip and GPU cores its Mac reports.

A coordinator reaches each peer by the transport its settings name
(`cluster.peers.<name>.transport`, else `cluster.transport`):
`Splits._transport_for` makes one of each kind from `transport.KINDS`,
`open_link` stamps its name on the link (`Link.transport`), and the
hop reads it (`Hop.transport`), so the times a split learns land under
that link's transport. `gmlx cluster status` opens each peer's link the
same way and includes its `transport` in `gmlx cluster status --json`.
Pairing and the followers' listeners stay on TCP.

`tests/cluster/test_placement.py` covers each step of the order, unequal
Macs both ways round, four Macs, legal cuts, pins, a profile, determinism
over shuffled offers, pricing from a tiny GGUF, and `gmlx cluster plan`.

## Profiles

A profile is `profiles/<identity>.json` in the cluster folder, one per
GGUF identity, written whole through a temporary file with sorted keys,
and the folder synced after the rename. A save removes the temporary
files a process no longer running left, and a profile is read only when
its `version` is the integer 1.
`nodes` holds by Mac name its `node_id`, `chip`, `decode_layer_s`
(seconds per layer per decode step), `prefill_layer_s` (seconds per layer
per prefill token), `prefill_fixed_s` (seconds per layer per prefill
stage whatever its tokens, or `None` for an unfitted short-span fallback
which the planner reads as 0) and the stage counts each came from.
`links` holds by Mac name and transport `rtt_s`, `bytes_per_s`,
`samples` and `rate_samples` (so link rates weight by prefill rate
samples rather than decode step counts). `best` holds the arms a bench
found fastest, which the planner does not read.

- `load` returns None for a file that is missing, of another `version`
  or for another `identity`, or that fails to read or parse in any way
  (nested past the JSON reader's depth, say), and logs each such file
  once per change. A field of the wrong kind is dropped; a time is a
  finite number above zero, and a rate one of at least 1 byte per
  second.
- `planner_profile(doc, offers, costs, chunk, transport_for)` covers a
  Mac whose entry has a decode time and whose `node_id` matches the
  offer's, or where either side names none, and reads its prefill times
  beside it. Each covered peer's hop is the `rtt_s` of its link on its
  transport (`transport_for(name)`, else `tcp`), and its rate that
  link's `bytes_per_s`. With the model's `LayerCosts`, a phase timed for
  some Macs fills the rest with their chips' estimates times the median,
  over the timed Macs, of measured over estimated time (for prefill, a
  `chunk`-token chunk's: the fixed part plus the tokens'). A phase the
  profile times for no Mac stays untimed (nothing scales its estimates),
  so a profile without prefill times plans for decode. With no Mac
  covered the estimates alone are read, and only when two Macs'
  estimates differ, so Macs of one chip and core count plan as they did
  without a profile, and a binned Max takes fewer layers than the full
  part. A peer with a time and no link of its own on its transport takes
  the median round trip and rate of the peers measured on that
  transport; with none, its hop is free. A Mac whose chip the estimates
  do not know leaves them out, as does an error in them (one line): an
  order with a Mac the profile does not cover then has no times
  (`_Pricer.times` is None), and the planner ranks as without a profile
  (the order, above). `Profile.source` names what the times came from in
  the plan's reason. `gmlx cluster plan` and the plan route say in
  `profile_unused` why a saved profile was not read.
- `prior.py` holds the chip estimates. `rates(chip, gpu_cores)` parses
  the whole brand string `Apple M<gen>[ Pro| Max| Ultra]`, a generation
  of one or two digits, into memory bandwidth and GPU operations per
  second from a table of published figures, each row's source in a
  comment: the full part's bandwidth and cores per generation and tier,
  a Max of fewer cores than the full part from M3 on at its published
  bandwidth (`_BINNED_MAX`) or else scaled by its cores, a core's FP16
  rate per generation, times `NAX_GAIN` from `NAX_FROM` (M5) on, whose
  GPU cores carry neural accelerators. A later generation reads as the
  latest in the table. `layer_times(offers, costs)` is the mean layer's
  step bytes over the bandwidth (decode) and twice its step parameters
  over the GPU rate (prefill, per token). A Mac reports `chip` in STAT
  (and HELLO) and `gpu_cores` in STAT, from `ioreg`'s `gpu-core-count`,
  both read once when the listener starts (`identity.warm`), not on the
  STAT or load paths; a read that fails is not kept. An Offer carries
  both, the chip as `peer_text` shows it and 0 cores for a count that is
  not an int from 1 to 512 (the full part's).
- `LayerCosts.step_bytes` is what a decode step reads of each layer: a
  routed expert tensor (`*_exps`, three dimensions) at the share a token
  picks, the config's top-k over its experts, every other tensor whole.
  `step_params` counts parameters the same way. `head_step_bytes` is
  `output.weight`, or `token_embd.weight` when the head is tied to it.
- `measure(split)` reads the ledgers: a follower's time is its
  replies' `follower_compute_us`, and this Mac's is `Split.local_ledger`
  when remote hops precede it, else the first hop's `local_us`, over
  `Plan.coordinator`'s layers. When reading `Split.local_ledger`, the
  head is excluded (it brackets only `local_aux`, local layers and
  `merge_carry`, so `head_layers` is 0). Otherwise decode time divides
  by the layers plus `Split.head_layers`: `head_step_bytes` over the
  mean step bytes of this Mac's layers (`head_layers(costs, start,
  end)`), which `Prepared.install` sets. The embedding's row lookup and sampling stay
  in it. A decode time is the median per step. A prefill time is a line
  over the prefill stages, `prefill_fixed_s` plus `prefill_layer_s` per
  token, the Theil-Sen line of the last `FIT_MOST` (256) stages
  (`prefill_fit`: the median slope over pairs of stages, then the median
  intercept), so a few slow stages do not move it. When there are at
  least two prefill stages and the largest has at least 64 tokens,
  `_prefill_stages` drops tiny tail remainder stages below 16 tokens
  before fitting and link-rate estimation (keeping all stages if none
  has 16 or more tokens) so short remainders do not skew either figure.
  With fewer than `FIT_STAGES` (3) stages, the largest
  under `FIT_SPAN` (4) times the smallest's tokens, or a term of the
  line below 0, it returns `prefill_fixed_s` as `None` and the median
  stage rate (each stage's time over its tokens), which one slow stage
  of three moves no further than the other stages' rates. A stage's
  fixed cost spread over a short stage's few tokens would otherwise read
  as a slow per-token rate. The split's first prefill stage, which runs
  cold, is left out of every time (`HopLedger.first`). A node's
  `prefill_samples` counts the stages the fit read, so a fold weighs the
  fit by them. A node's row also holds `prefill_median_tokens` and
  `prefill_median_s`, the prefill stages' medians, which the profile
  does not save. A link's `rtt_s` is the median decode `wire_us`, and
  its rate is the prefill bytes over the wire time past it, counted in
  `rate_samples`. `measure(split, since)` reads only the stages numbered
  after `since`. `GET /v1/cluster/ledger` answers it as each split's
  `measured`.
- A split learns when it closes: `Split.close` unloads the remote
  segments, then calls `Split.on_close`, which `Prepared.install` sets to
  `Splits.learn`. A re-home that closes a split calls it too, once the
  split does not form again (`_rehome_learn`). `Splits.learn` measures
  the split and folds the result into the saved profile (`profile.learn`,
  under `home.locked()` across processes, through `merge`). By Mac name,
  each time is a mean weighted by samples (and `bytes_per_s` by
  `rate_samples`), with the saved side weighing at most `HopLedger.KEEP`
  samples so the profile follows the Macs as they run now. Out-of-range
  values past `_MOST_S` (60 s) or outside `1..1e13` bytes per second are
  dropped before folding. An unfitted short-span fallback
  (`prefill_fixed_s` None) never dilutes a calibrated two-parameter
  `(prefill_fixed_s, prefill_layer_s)` line, and a new calibrated fit
  replaces an unfitted fallback cleanly. A Mac whose saved node id
  belongs to another Mac starts over and loses its links too. Node ids
  come from this Mac's and the peer records, and chips come from the
  offers the split was planned over. A split that measured no stage
  writes nothing, and a profile that cannot be read is started over. A
  failure anywhere in it, the measure and the peer lookups too, is
  logged once per model and the close goes on. `source` becomes
  `served`. The next load reads the file again. A split made at a pin
  set with `learn` false, or with `cluster.learn` false, does not learn.
  `load` reads profiles via `O_NOFOLLOW | O_NONBLOCK` with a byte cap.
  `save` holds `home.locked()`, writes a private (`0o600`) exclusive
  temporary file, syncs it and renames it over the profile, and removes
  it when the write fails. A profiles folder that cannot be read gives
  no profile, with one line per folder.
- `gmlx cluster bench` is a client of the server on this Mac. It does
  not start while the file's pin is a bench arm's (`bench` true), and
  says how to drop that pin if no bench runs. Each arm
  is pinned through the pin route with `expect` (the pin the bench set
  last, or the file's pin from the plan route at the start), `learn`
  false and `bench` true, sent again while it is answered busy for at
  most `--restore-wait`; a 409 for a changed pin stops the bench and
  leaves that pin. A pin whose answer never comes (a client timeout or
  Ctrl-C) is settled from the plan route's `pin`
  (`_Pinner.settle`): the pin sent counts as set and the bench goes on
  (a timeout) or puts it back (Ctrl-C), the pin set last means it was
  not set, and any other is another client's, which stops the bench and
  is left. The put-back settles its own lost answer the same way. The
  arm runs a warm request, reads the ledger's `seq` once it
  stops moving, runs the timed ones, each prompt led by a nonce so no
  prefix cache holds it, and reads the ledger route `?since=` that
  number, so the warm request is never measured. A request whose stream
  reports an error, sends a line that is not JSON, ends before `[DONE]`
  or times out is kept with its error and left out of the medians. The
  sweep with no `--cuts` runs the planner's cut and up to `AUTO_ARMS` (5)
  more, spread over the run of legal cuts that fit, found by bisection
  from the planner's. At the end the file's old pin is put back with
  `expect`: `meta.restore` is `done`, `changed` (another client's pin is
  left) or `busy` (the line gives the command); the command exits 1
  unless `done`. A prefill-step sweep says when a prompt length is above
  the server's step (the plan route's `chunk`), as such a prompt runs as
  more than one chunk. `--save-profile` writes each Mac's decode time
  as the median over the arms and its prefill time as the line fit over
  one point per arm (its prefill stages' median tokens and median
  time), and
  refuses a server whose node id is not this Mac's; `--out` is written
  either way. Its JSON has the top level of `bench/serve-bench.py`.

`tests/cluster/test_profile.py`, `tests/cluster/test_prior.py` and
`tests/cluster/test_cluster_bench.py` cover them.

## Pool integration

The residency pool decides a split at each cold load of a chat model,
through the `Splits` the server hands it (`pool.splits`; None with no
cluster, for a worker kind and for a segment).

- Before any lock, `Splits.prepare` reads only the model's settings.
  `never`, a path that is not a GGUF, or a setting that keeps the model
  on one Mac (`kept_here`: `stream:`, an explicit drafter, adapters,
  `KV_BITS` or `KV_QUANT_SCHEME` in the model's env window or as the
  server inherited them (noted when the serve path starts, before the
  preload warm thread or any other load, since another model's window
  may be open in `os.environ`), `asr`, an mmproj
  set in the config, or under `auto` one the folder scan or a pull
  paired, which a written entry marks `mmproj_paired`) gives
  None. An mmproj whose pair `gmlx.cluster.vision` covers keeps nothing
  here, paired or not: the split keeps it on the coordinator. Under `auto` that setting is logged once per model; under
  `always` it is a `ClusterRefusal`. Otherwise it returns a `Prepared`,
  and under `always` makes the split at once.
- Under `auto`, before any drain or eviction, a model whose weights
  exceed the working budget (`capacity.over_budget`), a MoE's with its
  experts in memory, makes the split (`_wont_fit`, then `Splits.make`),
  so the eviction covers only this Mac's share. A split that cannot be
  made leaves the load on its path with no cluster.
- Under `auto` the build decides, under the build lock: once the keep
  check has run and before the experts would stream, a MoE whose
  resident set does not fit raises `NeedsPeers` with why and the room
  the check found free now. A re-home's whole load whose gate falls
  short of the measured room raises it too; any other load the gate
  defers, a dense model short only of the room free now among them, as
  it does without a cluster. The acquire then makes the split with no
  lock held (`Splits.make`) and builds again. When the gate of a split
  made for the memory free now, or of a MoE's split made over the
  working budget (`Prepared.streams_alone`), still defers its share,
  under `auto`, the build raises `SplitDeferred`: the acquire unloads the hops with no
  lock held (`Prepared.fall_back`) and the model loads as it does
  without a cluster, its experts streamed. Until the acquire ends its
  claim answers a peer's LOAD of the file `loads NAME whole`, and for
  `FALL_BACK_HOLD_S` (30 s) the next loads of the file skip the split
  with a line (one its build finds short of the resident set streams
  its experts at once and makes no split, `Splits.held_back`), so a
  load the client retries on a 503 loads and unloads no segment on the
  peers at each attempt; such a make claims the file
  fallen back too, so a peer's LOAD is answered the same way. A follower's LOAD may queue
  behind that Mac's own build lock, so no Mac waits on a peer while it
  holds its own.
- `Splits.make` prices the GGUF, reaches each paired Mac that is up and
  plans over this Mac's room and their STAT offers. A split with vision
  prices the container's language model (`vision.spec_of`) and adds the
  mmproj's bytes to the coordinator's head. It loads each remote
  segment over a link of its own, in parallel. A Mac that answers
  `E_NO_ROOM` or `E_NOT_FOUND`, or drops the link, is left out and the
  plan is made again without it. A split that cannot be made sets
  `declined`, logs it and leaves the build on its path with no cluster;
  under `always` it is a `ClusterRefusal`. A planner that raises, as for
  two offers of one name, declines the split the same way.
- Under `cluster.coordinate: never`, `Splits.make` makes no split, under
  `always` too. It reaches the Macs that are up, and one line names the
  one whose STAT does not say `never` and that offers the most room, as
  the Mac to send the model's requests to. The build goes on with no
  cluster. Its `Hosting` still serves the LOADs of other Macs.
- A ready split's build (`_build_split`) gates this Mac's layers, with
  the embedding and the head, alone, prices its capacity table at their
  KV (`local_kv_costs`), turns off the automatic drafter and the prefix
  cache's disk tier, and drops a paired mmproj under `always`, each with
  a line. The build passes the `Prepared` to the load on the engine's
  worker thread (`bridge_vlm.set_build_split`). The load reads this
  Mac's segment alone and installs the split on the model, which the
  entry keeps as `entry.split`. A split with vision loads the VLM with
  its towers and this Mac's layers of the language model, and installs
  the split on the language model. The bridge refuses a split build that
  would load a drafter, an mmproj the split does not keep, or no mmproj
  when the split keeps one.
- The acquire's `finally` closes the `Prepared`: hops that no installed
  split took are unloaded, and the claim on the file ends.
- A split entry keeps the acquire that built it (`entry.rebuild`), with
  its `Prepared`'s plan, price and settings and no hop or model
  (`Prepared.template`). On the reaper's tick, with no request in
  flight, `rehome_idle` (`gmlx/serve/residency_rehome.py`) takes each
  split that has had no request for `cluster.rehome_idle_s`. The live
  config must still load the entry's file under its load signature by
  the id that loaded it (`loaded_as`) or any other configured id
  (`_live_spec`), else the split stays until it unloads; its setting
  there must be `auto`, with no pin set at run time. The re-home runs on
  the TTL reaper's thread, so `MLX_VLM_RESIDENT_TTL_DISABLE` turns it
  off too.
- The question and the close run in one teardown window, with the build
  lock held, so no build of this process lands between the measure and
  the close. The question asks whether the whole model fits now by the
  checks its cold load makes, each with the split's bytes read as
  freed: `_wont_fit`, the pool's byte budget without another eviction,
  the keep check of a MoE and the measured gate, both with `ask`: judged
  once, with nothing logged, taken or waited for. The gate leaves the
  residency keep-alive beating and the kept buffers held, and while
  segments the memory governor took still tear down it reads the model
  short by their bytes, where a load waits for them (`_shed_settled`).
  When it fits, the in-flight count and the pin are read again under
  the pool's lock, the split's hops are taken out of its `Split`
  (`_rehome_keep`), and the entry is detached and torn down with no
  UNLOAD sent. The hops go into the split formed again
  (`Prepared.again`), which claims the file with its build started in
  one hold of the claims' lock, before the pool's lock drops, so every
  LOAD of the file is answered `E_COORDINATOR` meanwhile and none makes
  it give way.
- In the same hold the entry key goes into `_rehomes` with the run's
  event, which the re-home's end sets on every path (`_rehome_over`).
  An acquire of that key from another thread that finds no entry, at
  the first lookup or under the build lock, raises `_Rehoming`
  (`_rehome_pending`); `acquire` waits on the event with no lock held
  and no limit of its own, then looks again, and takes the whole entry,
  the split formed again, or, when the model unloaded, its own cold
  load. The re-home's own loads pass, and an acquire of another key
  never waits.
- The reaper's thread then acquires the model whole with the stored
  arguments and the entry's live TTL, under `rehoming` (`_Run`). That
  load takes room from nothing (`rehoming_whole`): `_prepare_split`
  gives it no split, the measured drain takes no snapshot and marks no
  segment, the budget drain is skipped, and a load the byte budget or
  count cap does not fit as it stands raises `NeedsPeers` before any
  eviction (`_rehome_room`), as do a gate that defers, a keep check
  that would stream the experts, and a budget that fits only once a
  table another model holds in memory drops (`_reclaim_tables`). The
  measured gate and the keep check drop no such table either: the gate
  defers, so `NeedsPeers`, and the keep check judges the load beside
  them. The question counts those tables as used too, by the budget and
  by the measure (`_rehome_fits`). Its insert keeps the split's
  `last_access` and `seq` (`_rehome_carry`), so the TTL and the LRU
  order run on. Once the whole entry is in place, the closed split
  learns from the kept hops' ledgers (`_rehome_learn` calls its
  `on_close` with no lock held), and the kept hops unload
  (`close_split_soon`), as a split's close does both.
- On any failure of the whole load, `NeedsPeers`, a deferral or any
  other exception, the split forms again (`_rehome_again`): the acquire
  runs once more with `forming` set, `_prepare_split` gives it the kept
  `Prepared`, and this Mac's share builds over the hops still loaded,
  with no new LOAD, so the peers need no new room. That build takes room
  from nothing too (`rehoming_load`): no drain, no eviction, no
  streaming. When a kept hop broke, or this Mac's share does not fit
  either, the closed split learns, the kept hops unload and the model
  unloads, with one warning that names why the whole load failed and the
  share's bytes and shortfall; its next request loads it as a cold load
  does. A split formed again learns nothing at the re-home: it learns at
  its own close, from the same hops' ledgers, so each stage is folded
  once.
- A question that finds the model short, or a re-home that ends split,
  doubles that model's wait, up to an hour (`REHOME_BACKOFF_MAX_S`),
  counted from the later of its last request and that try:
  `_rehome_misses` keeps the misses and the time of the last by entry
  key. One that ends whole, or the entry's unload (`_detach`), resets
  it.

A Mac that cannot be reached is left out for a back-off of `BACKOFF_S`
(1 s), doubled at each failure in a row up to `BACKOFF_MAX_S` (30 s),
and the line that leaves it out says when it is tried again, in whole
seconds. A Mac reached again leaves the back-off.

One coordinator per model. From `make` to the `Prepared`'s close,
`Splits` holds a claim on the file, keyed by its GGUF identity (two
Macs hold the file at different paths): `_begin` takes it and `_end`
lets it go, and `Splits.building(identity)` reports one. The listener answers a LOAD `E_COORDINATOR` when this Mac has a
chat entry of the file that is not draining, which coordinates a split of it or serves it
whole, or when it holds a claim on the file and its node id is lower
than the requester's (`making` in the reply's meta). The requester then
loads the model as it does with no cluster, under `always` too, and logs
the Mac that answered. A whole entry loaded on giving way, after a
`making` answer or after the Mac answered the lower node id's LOAD
while it made its own split, keeps that node id (`gave_way_to`) and
does not turn its LOAD away: of two Macs that preload the model at once,
the lower node id's LOAD may reach the higher once that whole load ended.

A split entry leaves the pool by the drain path. At an acquire's lookup,
a split whose hop broke, or whose follower drains its segment for a load
of its own, marks the entry draining, logs why, and the entry goes once
its last request ends. The lookup first looks at each hop's link while
no op holds it (`Split.check_links`, a peek that does not wait): a link
the follower closed since the last op, as it does when it evicts the
segment or its server stops, breaks the hop there, so the request takes
the drain path's wait and new plan instead of failing on its first op.
A follower that vanishes without closing its socket is seen only by an
op. The reaper takes an idle broken split even when
it is pinned. The teardown closes the `Split` on a thread of its own
(`gmlx-split-close`), so its UNLOADs never wait under the build lock.

A follower that runs out of memory answers `E_MEMORY`, which the link
raises as `ClusterMemoryError`, a `RuntimeError`. The tick guard reads it
as a memory error and as a command buffer that failed, since the local
layers of the step already ran: the engine is dropped, its rows requeue,
and the split stands. A follower admission refusal answers `E_NO_ROOM`,
which the link raises as `ClusterNoRoomError`, a subclass of
`ClusterMemoryError`. When it fires only in the prefill arm without
spoiling a live decode batch, the tick guard keeps the decode batch and
its salvaged tokens, drops only the joining prompt batch, and rebuilds
those rows so a repeat refusal fails the joining row alone. A decode-step
or mid-extend `E_NO_ROOM` drops and replays the engine like `E_MEMORY`,
and the split stands. A follower's op that fails on any other command
buffer failure answers `E_INTERNAL` with `command_buffer` true in its
meta, which the link raises as `ClusterCommandBufferError`, a
`RuntimeError` that carries the follower's Metal error. The tick guard
takes it as it takes a GPU fault on this Mac: one contained retry that
drops the engine, takes back the prefix-cache stores of the window and
requeues the rows, whose dropped stand-ins free their caches on the
follower, snapshots included; a second one in a row propagates. The
split stands.

Test coverage is split by area:

- `tests/cluster/test_split_decision.py` covers the decision in order,
  with real splits whose logits equal the whole model's.
- `tests/cluster/test_refusals.py` covers each setting's line and
  refusal.
- `tests/cluster/test_one_coordinator.py` covers each answer of
  `E_COORDINATOR`.
- `tests/cluster/test_deadlines.py` covers the back-off and two Macs
  that each coordinate a model on the other.
- `tests/cluster/test_split_failures.py` covers a broken split, an idle
  one, a link the follower closed between requests, a follower out of
  memory or with a GPU fault, and teardown off the build lock.
- `tests/cluster/test_split_conformance.py` covers replay on the same
  split after a follower runs out of memory or meets a GPU fault under
  the serve engine.
- `tests/cluster/test_ledger.py` covers the stage arithmetic and a real
  split's stages.
- `tests/cluster/test_cluster_routes.py` covers the routes, a pin and
  the metrics.
- `tests/cluster/test_two_process.py` covers a follower in a process of
  its own, at one row and at three, and the link error once it is
  killed.
