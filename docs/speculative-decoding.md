# Speculative decoding

Speculative decoding makes a model generate faster without changing its
output. A small, fast drafter proposes the next few tokens, and the model
checks all of them in one pass. It keeps the tokens it agrees with and adds
one of its own, so a round can produce several tokens for about the cost of
one.

```sh
gmlx run Qwen3.8-27B-UD-Q6_K.gguf                          # a native head turns it on
gmlx run model.gguf --draft-gguf drafter.gguf              # a separate drafter file
gmlx run model.gguf --bench-depths "0,4096" --speculative  # measure the gain
```

## Turning it on

Some GGUF files carry a [native head](glossary.md#native-head), a small
extra layer that drafts tokens, as the Qwen3.5, Qwen3.6, Qwen3.8 and
SenseNova Loop models do. `run` and `chat` turn speculation on for these without a flag. DeepSeek-V4,
Qwen3.8-Flash-Next, Muse Glimmer, Hy4 and Nemotron 3.5 Super VL turn it on
the same way when their companion drafter sits in the model's folder, or in
an `MTP` folder inside or beside it. Nemotron 3.5 Bolt and MiniCPM-V 4.7 35B-A3B
turn it on when their drafter repo, `<repo>-LiLiCorr-GGUF` or
`<repo>-DSpark-gguf`, sits beside the model's repo. Other families, such as
gemma-4 with its assistant drafter, need `--draft-gguf`.

| Flag | Config key | Effect |
|------|------------|--------|
| `--speculative` | [`speculative: true`](config.md#modelsspeculative) | Turns it on with a native head or a companion that the loader finds. |
| `--draft-gguf PATH` | [`draft_gguf`](config.md#modelsdraft_gguf) | Drafts with this file. Turns speculation on, and wins over a native head. |
| `--native-mtp` | [`native_mtp: true`](config.md#modelsnative_mtp) | Drafts with the native head even when a drafter file is set. |
| `--no-mtp` | `speculative: false` | Turns it off. |

On the server, a model speculates when its `speculative` key is `true` or
`auto`. `gmlx init` sets `auto` for models with a head, and `gmlx pull` and
a [discover](config.md#model-discovery) scan pair a drafter that they find
with its model. A model pulled by name, as in `gmlx pull qwen3.8-27b`,
comes with its drafter and registers it, unless you pass `--no-drafter`.
`gmlx pull qwen3.8-flash-next` takes the Q6_K file of Inco AI's DFlash 2
drafter, which accepts as many drafts as its Q8_0 file and is the smaller
download.
For a model already in the config,
[`gmlx sync-models --add-companions`](cli.md#gmlx-sync-models) adds the
drafter to its entry.

Speculation works with some other features and stays off with others:

- `--stream-experts`: off by default, and `--speculative` turns it on.
- A MoE whose experts stay in memory: on in `run` and `chat` and for
  `speculative: auto`, off with an `[mtp]` line when the drafter does not
  fit beside them. `--speculative` or `speculative: true` streams the
  experts to keep it, as
  [When a MoE streams its experts](streaming.md#when-a-moe-streams-its-experts)
  describes.
- `--stream-cpu`: `run` and `chat` refuse `--speculative`.
- The [lossy MoE settings](streaming.md#the-lossy-settings): off, and
  `chat` refuses `--speculative`.
- `--mmproj`: text turns speculate. Turns with images or audio speculate on
  the server. In `run` and `chat`, audio turns on a model with its own
  speech encoder speculate too, and other media turns decode without it.
- `--adapter`: the adapted model checks each draft, so the output matches
  plain decoding with the adapter.

## Settings that speculation drops

In `run` and `chat`, speculation drops a few settings with a warning for
each, such as:

- `--max-kv-size` and `--quantized-kv-start`
- on `run`, also `--stop`

Pass `--no-mtp` to keep them.

Logit bias, the penalties and XTC work with speculation. They lower the
share of accepted drafts, XTC the most, so a request that sets them gains
less from speculation.

## How much it gains

The gain depends on how many drafts the model accepts. A dense model
decodes about 1.6 to 1.9 times as fast at short contexts and keeps a
smaller gain deep into long ones. Most MoE models gain less, and some
become slower at depth. Code gains more than free prose, because it is
easier to predict. [Benchmarks](benchmarks.md) has each model's speedup
curves, and `--bench-depths` measures your own model, as in the example
above.

With its MTP head, Qwen3.8-Flash-Next sizes each round by how sure the
head is of the first draft: five drafts when it is sure, three when it is
fairly sure, and one when it is not, with at most three after a round
where the model rejected a draft. Code decodes up to a fifth faster this way than with a fixed
three drafts, and prose about as fast.

The native head of [Nemotron 3.5 Transcribe](nemotron-transcribe.md)
drafts 7 tokens a round, where other Nemotron-H heads draft 2.
`--draft-block-size` sets a smaller block, and `GMLX_NEM_MTP_BLOCK` sets
the block of every Nemotron-H head, drafts plus one. Below 48 GB of
memory, `gmlx pull` registers this model with `speculative: false`.

A [quantized KV cache](kv-quantization.md#speed-and-speculative-decoding)
lowers the share of accepted drafts, and 4 bits costs the most. With
speculation on, keep the KV cache at full precision if you can, and use 8
bits if memory requires it.

## Several requests at once

Checking a draft costs little while one request decodes and much more when
several do. The server therefore gives each model a width cap, the number
of requests that speculate together. Up to the cap, every request in the
batch speculates. A batch wider than the cap decodes without speculation.
When enough requests finish to bring the batch back within the cap, the
ones left speculate again, unless one of them has fewer than 32 tokens left
before its token limit.

| Drafter | Default cap |
|---------|-------------|
| A native head on a dense Qwen model, the gemma-4 assistant drafter, and any family without a default of its own | 2 |
| Any mixture-of-experts model, except Qwen4 and DeepSeek-V4.1 | 1 |
| The native head of Qwen4 | 8 |
| The DFlash 2 drafter of Qwen4 | 2, which a setting raises to 8 at most |
| The DSpark drafter of DeepSeek-V4.1 | 3 |
| The heads of Hy3, DeepSeek-V4, Muse Glimmer, Nemotron-H, Qwen3.8-Flash-Next and GLM-5.3-Flash, other DFlash drafters, Hy4 DFly2 drafters | 1, which no setting raises |

A DFlash drafter other than Qwen4's therefore drafts only for a request
that decodes alone, and two or more requests decode without speculation.
The native head of a dense Qwen model drafts for up to 2 requests, and 3
or more decode without speculation. On Qwen4, up to 8 requests speculate
together with the native head and up to 2 with the DFlash 2 drafter. A
batch whose rounds give fewer tokens a second than plain decode would
switches to plain decode for a while, then tries again
([parking](internals/speculative-batching.md#parking-a-batch-that-speculates-slower)).
At 2 to 8 requests, code decodes up to 37% faster than without
speculation, and prose about as fast or up to 9% faster.

[`speculative_width_cap`](config.md#modelsspeculative_width_cap) sets the
cap for one model, and `0` removes it. `gmlx serve --speculative-width-cap N`
sets it for every model and overrides each model's key.

To give every request the drafter, serve one request at a time: start the
server with [`GMLX_DECODE_BATCH=1`](env-vars.md#server). The other requests
wait their turn, and the waiting queue is two requests long at that
setting, so raise `GMLX_QUEUE_DEPTH_CAP` if clients get a 503.

[`GMLX_MTP_MIXED=1`](internals/debug-switches.md#speculative-decoding)
turns on mixed batches: past the cap, the oldest requests keep speculating
and the others decode without speculation in the same step. It is off by
default because such a batch is slower than the same requests without
speculation. [Speculative batching](internals/speculative-batching.md)
describes it, and how the batch switches between these modes.

## DFlash drafters

[DFlash 2](https://inco.ai/blog/dflash2/) is a block-diffusion drafter,
with checkpoints for Qwen3.8-27B and Muse-Glimmer-30B. One drafter pass
proposes a whole block of tokens, where a native head runs one pass for
each token it drafts.

```sh
gmlx run Qwen3.8-27B-UD-Q6_K.gguf --draft-gguf Qwen3.8-27B-DFlash2-Q8_0.gguf
```

A DFlash 2 file's header names its base model, so a discover scan pairs the
two even in different folders. Muse Glimmer also finds a drafter in its own
folder with `--speculative`, or when `--mmproj` loads its vision encoder.
Qwen3.8-27B keeps its native head until you pass `--draft-gguf`.

The block is the size the checkpoint was trained with, 8 on Qwen3.8 and 16
on Muse Glimmer, so a round drafts 7 or 15 tokens. `--draft-block-size`
makes it smaller. The drafter handles one request at a time, so its server
width cap is 1. On Qwen4 it drafts every request of a batch of up to 2 in
one pass, and of up to 8 when `speculative_width_cap` raises its cap, with
blocks of at most 4 tokens, 3 at 5 requests and 2 at 6 to 8.

On NemoChonk, a DFlash 2 drafter with a candidate selector runs Tree-DFlash2
by default (`GMLX_DFLASH2_TREE=1`): each round builds a best-first branching
tree on the GPU and verifies up to 5 drafted nodes plus the anchor (6 rows)
without syncing the tree to the host (`GMLX_DFLASH2_TREE_ZEROSYNC=1`).
Setting `GMLX_DFLASH2_TREE_ZEROSYNC=0` defaults to up to 15 drafted nodes and
trims each round with a verify-cost model, and `GMLX_DFLASH2_TREE=0` falls
back to linear drafting.
To convert a Hugging Face DFlash 2 checkpoint into a GGUF next to your target:

```sh
uv run scripts/convert_dflash2.py \
  --checkpoint /path/to/NemoChonk-Nano-95B-A7B-DFlash2 \
  --target-gguf NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --outtype q8_0 --keep-selector-bf16 --context-window 4096 \
  --out NemoChonk-Nano-95B-DFlash2-Q8_0.gguf
```

Pass `--keep-selector-bf16` so the selector codebooks stay in `BF16` for
direct codebook reads during tree construction. For Flash-422B DFlash 2
checkpoints trained on unnormalized wide residual streams, also pass
`--tap-mode wide_residual_readout`. Set `GMLX_DRAFT_HEAD=q4` to draft through
a `q4_0` copy of a float or planar INT8 target head while keeping target
verification on the target's own head.

gmlx also runs the community DSpark drafters for Ternary Bonsai 2 27B,
which draft a block in one pass too. The loader reports them as
`dflash_dspark`. On Bonsai, the Qwen3.8-27B DFlash 2 drafter is faster for
most prompts, and the Bonsai-trained drafters lead only on long code
output. Start with the Qwen3.8 drafter and measure the others on your own
work.

Gemma 4 models run plain DFlash drafters too. unsloth ships one beside its
NVIDIA-Nemotron-3.5-Bolt-E4B quants. `gmlx pull nemotron-3.5-bolt-e4b`
downloads and pairs the two, and a pull by reference pairs them when you
name both files:

```sh
gmlx pull hf:unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF \
  NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf \
  dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf
```

Its block is 8, so a round drafts 7 tokens.

MiniCPM-V 4.7 ships a DSpark drafter beside each model. For the 35B-A3B, a
pull that names the drafter pairs it, as
[Supported families](vlm.md#supported-families) shows, and `gmlx chat` then
speculates on text turns. Its block is 16, but a round drafts 3 tokens,
because longer drafts cost more than they gain. `--draft-block-size` sets
another size. The 1B's drafter decodes slower than the 1B alone, so gmlx
never pairs it. Pass it with `--draft-gguf` to try it.

### Hy4 and Hy4-flash (DFly2)

Hy4 uses Tencent's DFly2 drafter, which reads cached keys from five target
layers rather than keeping its own KV cache. Pass it with `--draft-gguf` or
place it in the model folder:

- Each round drafts up to 6 tokens and stops early when the cumulative
  confidence-head score drops below 0.5 (or 0.3 on the product of token
  probabilities if the drafter has no confidence head). With a confidence
  head, the target verifies up to the previous round's accepted length
  ahead of that cutoff.
- Code benefits the most. On chat prose, acceptance drops to roughly one in
  four drafts and decode runs slower than without the drafter.
- The drafter and its head copy use 4.6 GB, which pushes Hy4 over its
  stream budget on a 256 GB Mac. Experts stay resident while free memory
  fits both (streaming experts would re-read them for every verified row).
  If only Hy4 fits, an auto-discovered drafter in the folder is skipped,
  while an explicit `--draft-gguf` streams experts (see
  [When a MoE streams its experts](streaming.md#when-a-moe-streams-its-experts)).

Hy4-flash pairs with its own `dflash` DFly2 drafter via `--draft-gguf`, or
automatically from the model folder or its `MTP/` subfolder when loaded by
config id in `gmlx serve` or `gmlx run` (a bare `.gguf` path drafts only
with `--draft-gguf`). Its three layers read cached keys from three target
layers via each layer's indexer, drafting up to 5 tokens per round with a
0.3 cumulative probability cutoff. Code speeds up by roughly a third on an
M5 Ultra at default sampling settings, chat gains slightly, and agent
harness turns run slightly slower than without the drafter.

## Context copy

When the output repeats the prompt, as when the model edits code it was
given or quotes a document, the prompt itself is a good draft. Context copy
looks for the newest generated tokens in the prompt, and when it finds them,
the round checks the prompt tokens that follow in place of the drafter's
draft. The model accepts them by the same rule as any draft. The drafter
learns the accepted tokens and drafts the next round as usual.

A copy can run longer than the drafter's draft, up to 24 tokens, or up to
`GMLX_CONTEXT_COPY_MAX`, at most 31. Some models copy less:

- Qwen4 copies at most 7 tokens unless `GMLX_CONTEXT_COPY_MAX` is set. A
  longer copy costs it more time than the extra tokens bring.
- DeepSeek-V4 and GLM-5.3-Flash copy at most 5 tokens, the most they can
  take back after a rejected draft.

The model checks a longer copy with other kernels than a drafter round uses, and
their rounding can change which token wins where the model's top two
candidates are almost equally likely. From such a token on, the output can
differ from a run without context copy. For a block drafter,
`GMLX_CONTEXT_COPY_MAX` set to its draft length, 7 for a DFlash 2 drafter
with blocks of 8, keeps the output token-identical to a run without copies.
Qwen4 is the exception: there, copies of 7 tokens can still change
near-tied tokens.

A copy shorter than 4 tokens is not worth a round, so a value under 4
turns copying off. A native head that drafts 2 or 3 tokens therefore has
no copy length that keeps the output identical, other than no copies at
all.

If the model rejects most of a copy, or a copy round produces tokens more
slowly than normal drafter rounds, copying backs off with an increasing
cooldown.

- At temperature 0, a copy starts at 8 tokens (7 on Qwen4), or `2 * avg - 1`
  when the drafter's average round is longer, and doubles on each fully
  accepted copy up to the cap. That ensures a copy round beats an active
  drafter by at least 2x before replacing it.
- Under sampling, each copied token is accepted only at its sampled
  probability, so copy length adapts to recent acceptance rates and how
  deeply the current output matches the prompt. Copying stops when
  expected tokens per round fall below 1.5x a normal drafter round.

On the server, a request copies when it starts while no other request
decodes, and stops copying when another request joins it.

Inkling-2-Mini copies by default, and other models do not. To change it:

- [`context_copy`](config.md#modelscontext_copy) set to `true` or `false`
  turns it on or off for one model.
- `GMLX_CONTEXT_COPY=1` turns it on for every model, in `run` and `chat`
  too, and `GMLX_CONTEXT_COPY=0` turns it off everywhere.
- `GMLX_CONTEXT_COPY_MAX` sets the longest copy.

Context copy gains on grounded answers, edits and rewrites, and does
nothing on free prose that does not repeat the prompt.

## Stochastic acceptance

On a request with a temperature above zero, gmlx accepts drafts by
rejection sampling. The output is a true sample from the model's
distribution, and more drafts pass than by exact match, so decoding is
faster. The gain is largest on low-bit quants and on text where the model
is unsure. Greedy requests match a run without speculation. On
Nemotron-H, an explicit `--stochastic-mtp` or `stochastic_mtp: true` takes
a faster verify, and a greedy request can then differ on a near tie.

A seeded request run alone draws its drafts and its acceptance draws from
keys of its seed and position, so it gives the same text on each run that
starts from the same prompt cache state. A prompt cache hit can change the
drafts, and with them the text. It is not token-identical to the same run
without speculation. To accept only
drafts that match the token the model would sample, turn stochastic
acceptance off:

```sh
gmlx run model.gguf --no-stochastic-mtp --temp 0.7 --seed 7 --prompt "Hello"
```

In a server config, set
[`server.stochastic_mtp: false`](config.md#serverstochastic_mtp).

## Typical acceptance

Typical acceptance is off (`0`) by default, so sampled speculative runs
stay strictly faithful to the target model's sampling distribution. Setting
a positive threshold `eps` in 0 to 1 adds Medusa typical acceptance on top
of stochastic acceptance: any draft token that survives the sampler's
filters with target probability
`p(d) >= min(eps, sqrt(eps) * exp(-H(p)))`, where `H(p)` is the target
distribution's entropy, is accepted even when rejection sampling would
reject it.

Tokens ruled out by sampling filters (`p(d) = 0`) are never accepted, and
greedy requests (`temp = 0`) and runs with `--no-stochastic-mtp` stay
exact. Higher acceptance speeds up sampled decoding by favoring plausible
draft continuations instead of exact rejection sampling. Start around
`0.15` when you want faster sampled output close to the target
distribution. Lower values such as `0.08` accept more drafts with slightly
more drift, and `0` turns it off.

```sh
gmlx run model.gguf --draft-gguf drafter.gguf --temp 1.0 --typical-accept 0.15
```

In a server config, set
[`server.typical_accept`](config.md#servertypical_accept) for every model
and [`models.<id>.typical_accept`](config.md#modelstypical_accept) to tune
or disable (`0`) one model:

```yaml
server:
  typical_accept: 0.15
models:
  strict-eval:
    path: model.gguf
    typical_accept: 0
```

Precedence is `--typical-accept` on `run` and `chat`, then
`models.<id>.typical_accept`, then `--typical-accept` on `serve`, then
`server.typical_accept`, then [`GMLX_SPEC_TYPICAL_ACCEPT`](env-vars.md#server).
