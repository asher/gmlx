# Clusters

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

The second Mac finds the first on the Thunderbolt Bridge, both prove that
they hold the code, and each stores a key for the other. The code is used
once and never stored. Where the second Mac does not find the first, pass
the address and port that the first Mac printed, as the
[CLI reference](cli.md#gmlx-cluster) shows.

Pair a third Mac the same way with either of the first two. Each pair of
Macs that link directly needs its own pairing.

## See the paired Macs

`gmlx cluster status` prints this Mac's name, whether the cluster is on,
and for each paired Mac whether it answers, with its chip, RAM, gmlx
version and the round trip over the cable. A paired Mac answers only while
a gmlx process there holds the cluster port.

To forget a Mac, remove it by name on each side:

```sh
gmlx cluster remove studio
```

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
[`GMLX_CLUSTER`](env-vars.md#server) set to `0` turns the cluster off for
one process, so a paired Mac runs alone.

## Security

Pairing keys are in `peers.json` under `~/.local/share/gmlx/cluster/`, or
under `$XDG_DATA_HOME` when that is set, readable by your user only.
`gmlx doctor` fails when the file is readable by others. Each connection
proves the key on both sides before either Mac serves a request, so a Mac
that is not paired gets no answer past the handshake.

The link proves who is at the other end, but it does not encrypt what
crosses the cable. Use it between your own Macs, on a cable or a network
you trust.
