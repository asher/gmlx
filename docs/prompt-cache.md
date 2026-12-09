# Prompt cache

The prompt cache lets the server skip prefill for the start of a prompt
that it has seen before. It is on for a server started on one GGUF, and a
configuration file turns it on for the others. It reuses more or less of a
prompt depending on the model family, and can keep entries on the SSD.

Agents and long chats gain the most, because they send the same system
prompt and history again on every turn. With the cache, a 32K-token
history that the server has already read costs well under a second before
the first token, instead of tens of seconds of prefill.

- [Turning it on](#turning-it-on)
- [What each family reuses](#what-each-family-reuses)
- [The SSD tier](#the-ssd-tier)
- [What a hit restores](#what-a-hit-restores)

## Turning it on

`gmlx serve model.gguf` runs with the cache on, in memory only, and
`--no-prompt-cache` turns it off. The cache takes no memory at the start. It
grows into what is free after the model loads, and the server takes entries
back from it before a request goes short.

With a configuration file or `--models-dir`, the cache is off unless the
file turns it on, and `gmlx init` writes a file with it on:

```yaml
server:
  cache:
    enabled: true
```

[`server.cache`](config.md#prompt-cache) holds the settings, and a `cache`
block in a profile or in a model's `overrides` changes them for some
models. The server chooses each model's block size and pool
size. `GET /v1/cache/stats` reports the hits, the stores and the
other counters, as [Endpoints](api.md#endpoints) lists.

A [scoring request](api.md#text-completions) does not read or fill the
cache: it runs on a full-precision cache of its own.

## What each family reuses

How much of a prompt the cache can reuse depends on the model family,
because a recurrent layer's state cannot be rolled back to an
earlier token. [GDN](glossary.md#gdn), the gated delta network, is the
recurrent layer of the Qwen3.5, Qwen3.6 and Qwen3.8 hybrids.

| Family | Identical prompt | Next turn | Edited or regenerated turn |
|--------|------------------|-----------|----------------------------|
| Dense models and MoE models with plain attention | The whole prompt is reused. | The whole earlier conversation is reused. | Reuse stops at the edit, in blocks of up to 128 tokens. |
| GDN hybrids, such as Qwen3.5 and Qwen3.6 | All but the last token is reused. | Reuse reaches the turn boundary, rounded down to the nearest checkpoint. | Reuse stops at the nearest checkpoint before the edit. |
| Sliding-window models, such as gemma-4 and gpt-oss | Reuse matches the GDN hybrids. | Reuse stops a few tokens before the change, once the prompt is longer than the window. | Reuse matches the GDN hybrids. |
| Pure recurrent and multi-cache models, such as Falcon-H1 and DeepSeek-V4 | The whole prompt is reused. | The whole conversation is reused, because each turn extends it unchanged. | Nothing is reused, and an edited conversation prefills from the start. |

Hybrid models save checkpoints along the prompt and at the end of each
turn. A prompt shorter than 32 tokens saves no checkpoint for an
identical resend. The cache keeps the checkpoints of the 8 most recent
prompts under 1024 tokens, so short prompts never push out a long
conversation.

In three cases, the cache reuses less than the table shows. A
sliding-window model under speculative decoding keeps no record of the
tokens it generated, so the next turn reuses only up to the end of the
previous prompt, and the reply is read again. Under a
[kvarn KV cache](kv-quantization.md), dense models reuse whole prompts
only, as the pure recurrent models do, because the cache blocks cannot
split kvarn records. Under affine KV quantization, the GDN hybrids and
sliding-window models reuse nothing, and the server log says
`APC ckpt tier off` once for each such model. gmlx picks kvarn for these
models, which keeps the reuse, unless you name affine, set an affine-only
flag such as `kv_group_size`, or run a sliding-window model with
speculative decoding. [KV cache quantization](kv-quantization.md#the-scheme-gmlx-picks)
lists the cases.

Some thinking models remove the reasoning of earlier turns when the chat
template renders the conversation again. The rendered text then changes
right after the start of the last reply, so the server stores the entry
for the reply in the form that the next turn will render. What comes after
the change is read again on any server, because the template itself
changes the text.

## The SSD tier

The SSD tier keeps entries across model unloads and server restarts, and
holds more entries than memory would. It needs a configuration file. The
`gmlx init` wizard turns it on unless you answer no, and
`gmlx init --disk-cache` turns it on without the wizard. You can also add
it to the file:

```yaml
server:
  cache:
    enabled: true
    disk: {path: ~/.cache/gmlx/apc, max_gb: 100}
```

The tier's place and size are the [`cache.disk`](config.md#cachedisk) keys, and
the server removes entries to keep the tier within that size.

## What a hit restores

A hit restores more than the prompt's KV cache. The server stores the
finished conversation again after the reply, so the next turn starts after
the reply. For a model with speculative decoding, it also stores the
drafter's KV cache beside the model's. [Prompt cache
internals](internals/prompt-cache.md) describes the tiers, their counters
and the switches for finding problems.
