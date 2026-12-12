# Long context

RoPE scaling lets a model handle prompts longer than its trained context
window. gmlx supports YaRN and linear scaling using the same flag names
and defaults as llama.cpp, so the same GGUF and flags produce the same
position encoding.

## Run a model past its trained context

Qwen3.8-Flash-Next is trained at 262,144 tokens. YaRN with factor 2
extends it to 524,288 tokens:

```sh
gmlx run Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 262144
```

`gmlx chat` and `gmlx serve` accept the same flags for a model passed on
the command line. In `gmlx.yaml`, configure them under `rope_scaling`:

```yaml
models:
  qwen3.8-flash-next-512k:
    path: Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
    rope_scaling:
      type: yarn
      factor: 2.0
      original_context: 262144
```

See the [RoPE scaling flags](cli.md#rope-scaling-flags) and
[`rope_scaling` keys](config.md#rope-scaling) for every option. Under
YaRN, the context window reported by `/v1/models` expands to
`original_context * factor`.

Linear scaling does not expand the reported or enforced context limit, so
prompts and replies still stop at the trained length. Use YaRN to extend
past it.

## Choose a factor

YaRN modifies rotary embeddings at every position, which also slightly
changes output on short prompts. Model cards generally recommend enabling
YaRN only for long inputs and picking the smallest factor that fits
(factor 2 for 2x context, factor 4 for 4x). You can configure two model
ids on the same GGUF with different factors: one for normal prompts and
one for long documents. They load as separate entries with isolated prompt
caches.

KV cache memory scales with context length. At 300,000 tokens,
Qwen3.8-Flash-Next uses roughly 10 GB beyond its weights. At one million
tokens, the KV cache and sparse attention index take about 28 GB, plus a
few GB during prefill. Check [Capacity](capacity.md) and
[Memory](memory.md) before running very long contexts.

## Scaling declared in the GGUF header

Some GGUFs declare RoPE scaling in their header, such as gpt-oss (YaRN
factor 32) and Gemma 3 4B and larger (linear factor 8). gmlx applies
header scaling automatically. CLI flags override header keys, and
`--rope-scaling none` disables header scaling.

## Supported architectures

RoPE scaling flags work on the architectures below. Passing them for any
other architecture fails at load time.

| GGUF arch | Notes |
|-----------|-------|
| `beam` | Only sliding-window layers rotate, and they keep the header scale, so flags change only the reported context. |
| `deepseek4`, `deepseek41` | Compressed layers scale. Other layers keep standard RoPE, matching llama.cpp. |
| `ernie4_5-moe` | |
| `falcon-h1` | |
| `flint` | Only sliding-window layers rotate, and flags scale them. |
| `gemma` | |
| `gemma2` | Sliding-window layers keep the header scale. |
| `gemma3`, `gemma4` | Sliding-window layers keep standard RoPE. |
| `glm4`, `glm4moe` | |
| `gpt-oss` | Sliding-window layers keep the header factor of 32. |
| `granite`, `granitehybrid`, `graniteswitch` | |
| `hy_v3`, `hyv4`, `hy_v4` | |
| `k2-horizon` | |
| `llama` | |
| `minimax-m2`, `minimax-m3` | |
| `mistral3` | |
| `muse-glimmer`, `muse-spark` | Only sliding-window layers rotate and keep standard RoPE, so flags change only the reported context. |
| `qwen2`, `qwen2moe` | |
| `qwen3`, `qwen3moe`, `qwen3next` | |
| `qwen35`, `qwen35moe`, `qwen3vl`, `qwen3vlmoe` | The vision tower's text model scales too. |
| `qwen4exp` | The sparse attention indexer scales with attention. |
| `ricursive` | Only sliding-window layers rotate and keep the header scale, so flags change only the reported context. |
| `seed_oss` | |
| `sensenova_loop` | |
| `smollm3` | |

## Speculative decoding

A built-in MTP head scales alongside the target model, and the Gemma 4
assistant inherits the target's scaling because it reads the target's KV
cache. Standalone DFlash and DSpark drafter GGUFs apply the scaling flags
against their own header and trained context.
