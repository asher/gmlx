# Planar INT8 GGUFs

A planar INT8 GGUF stores each quantized linear and MoE expert weight as a
contiguous `GGML_TYPE_I8` matrix (`[-127, 127]` symmetric codes) paired with a
separate `.qscale` tensor. On M5 and later Apple Silicon GPUs, gmlx maps the
file zero-copy and feeds native INT8 neural-accelerator (NAX) kernels during
prefill and speculative verification, at a slightly smaller disk footprint than
`Q8_0`.

```sh
python -m mlx_kquant.convert_int8 model-Q8_0.gguf model-Planar-I8.gguf
gmlx validate model-Planar-I8.gguf
gmlx serve model-Planar-I8.gguf
```

Planar INT8 GGUFs are a gmlx and mlx-kquant format and are not readable by
stock llama.cpp.

- [When to choose planar INT8](#when-to-choose-planar-int8)
- [Converting a GGUF](#converting-a-gguf)
- [Conversion options](#conversion-options)
- [Validating and running](#validating-and-running)
- [How the layout works](#how-the-layout-works)
- [Measured trade-offs](#measured-trade-offs)

## When to choose planar INT8

Choose planar INT8 when you run 8-bit models on an M5 or newer Mac and your
workload spends significant time in prefill or speculative verification:

- Coding agents, RAG pipelines and long-context sessions (64K to 128K prompts)
  see about 25% faster cold prefill than `Q8_0` and 4-bit K-quants, and 11 to
  15% faster at 1K.
- Single-stream speculative decoding with MTP or DFlash 2 uses tiled NAX verify
  kernels on M5 and later GPUs, running close to `Q8_0` at 1K and 2 to 7%
  slower at long contexts (up to 12% slower on 128K greedy DFlash 2).
- On batched decode across 8 and 16 streams, planar INT8 is 3 to 5% slower
  than `Q8_0`, and a 4-bit K-quant such as `UD-Q4_K_S` leads 8-bit quants
  because it reads fewer weight bytes per token.
- On M1 through M4 GPUs without NAX units, stick to standard `Q8_0` or K-quant
  GGUFs.

## Converting a GGUF

The converter lives in `mlx-kquant` (`mlx_kquant.convert_int8`), which
installs with gmlx. Convert from a float (`F16`, `BF16`, `F32`) or `Q8_0` GGUF
rather than a 4-bit quant, because re-quantizing from a low-bit file cannot
recover lost precision.

```sh
# Single-file source GGUF.
python -m mlx_kquant.convert_int8 Qwen4-35B-A3B-Q8_0.gguf Qwen4-35B-A3B-Planar-I8.gguf

# Split source GGUF: pass the first shard path.
python -m mlx_kquant.convert_int8 \
  Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  Qwen4-35B-A3B-Planar-I8.gguf
```

The converter streams tensor by tensor in bounded row chunks, so peak RAM stays
under about 2 GB even for 35B and larger models. On Apple Silicon it runs
dequantization and quantization on the GPU.

## Conversion options

| Option | Default | Meaning |
|--------|---------|---------|
| `--group-size N` | `0` | Scale granularity: `0` for per-channel F32 scales, or a multiple of 32 such as `128` or `256` for grouped scales. |
| `--scale-dtype {f32,f16}` | `f32` for `0`, `f16` for grouped | Dtype written for `.qscale` tensors. |
| `--quantize-embed` | off | Also quantize `token_embd.weight` to planar INT8 instead of keeping its source dtype. |
| `--keep-lm-head` | off | Keep `output.weight` in its source dtype instead of quantizing it to planar INT8. |
| `--keep-regex REGEX` | none | Additional regex of tensor names to leave in their source dtype verbatim. |
| `--keep-codecs LIST` | none | Comma-separated GGML codec names to leave verbatim instead of re-quantizing (for example `mxfp4` or `mxfp4,q3_k`). |
| `--alignment N` | `64` | GGUF tensor data alignment in bytes. |
| `--quiet` | off | Suppress per-tensor progress lines on stderr. |

Start with the default `--group-size 0`. Per-channel scaling gives the smallest
file (about 3.4% smaller than `Q8_0`) and the fastest prefill path because
matrix tiles multiply by one scale per output row. Pass `--group-size 128` if a
model has wide weight outliers across input channels and you want finer 8-bit
scaling at a small size and speed cost.

Small control tensors stay in their source dtype automatically, including norms,
biases, routers (`ffn_gate_inp`), conv1d weights, SSM scalars, hyper-connection
weights (`hc_`), QSA indexer weights and streamed per-layer embedding tables
(`per_layer_token_embd`).

Convert a float or `Q8_0` model that already ships low-bit routed experts
(such as `MXFP4` or `Q3_K`) into a hybrid file with `--keep-codecs`. The dense
projections, attention layers, shared experts and LM head become planar INT8
while the routed experts stay in their original codec verbatim:

```sh
python -m mlx_kquant.convert_int8 --keep-codecs mxfp4 \
  NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  NemoChonk-Nano-95B-MXFP4-PI8.gguf
```

Pass `--keep-codecs mxfp4,q3_k` when a checkpoint mixes two expert codecs.

## Validating and running

Run `gmlx validate` on the converted file before serving it. Preflight checks
the `quantization.int8.layout` and `quantization.int8.version` metadata keys,
verifies that every `I8` `.weight` tensor has a matching `.qscale` tensor in
`F32`, `F16` or `BF16`, and prints the codec histogram:

```sh
gmlx validate Qwen4-35B-A3B-Planar-I8.gguf
```

A valid file lists `I8` alongside the kept control-tensor dtypes and ends with
`=> loadable`.

Use the converted file anywhere gmlx takes a GGUF path:

```sh
gmlx run Qwen4-35B-A3B-Planar-I8.gguf --prompt "Explain Metal residency sets."
gmlx serve Qwen4-35B-A3B-Planar-I8.gguf --speculative
```

In [`gmlx.yaml`](config.md), point the model entry's `path` at the converted
GGUF as usual:

```yaml
models:
  qwen4-i8:
    path: /path/to/Qwen4-35B-A3B-Planar-I8.gguf
    speculative: true
```

Planar INT8 files load zero-copy through mmap, pair with native MTP heads and
companion DFlash 2 drafters, and work with the [prompt cache](prompt-cache.md)
and [concurrent batching](concurrency.md).

## How the layout works

Standard `Q8_0` interleaves a 2-byte float16 scale with every 32 int8 weights
in a 34-byte block. That layout reads well on vector decode kernels, but matrix
units on M5 and later GPUs load contiguous 8-bit tiles without per-block header
unpacking.

A planar INT8 GGUF separates the two streams:

- Each quantized weight `<base>.weight` is stored as plain `GGML_TYPE_I8` with
  64-byte GGUF alignment so mmap pages map straight into Metal buffers without
  repacking or copying.
- Each sibling `<base>.qscale` tensor holds `[N]` or `[E, N]` scales for
  `--group-size 0`, or `[N, K // group_size]` / `[E, N, K // group_size]` scales
  for grouped conversion.
- The GGUF header records `quantization.int8.version = 1`,
  `quantization.int8.layout = "planar"`, `quantization.int8.group_size`, and
  `quantization.int8.symmetric = true`.

## Measured trade-offs

Scoped measurements for Qwen4-35B-A3B served on an M5 Ultra (256 GB RAM,
planar INT8 converted from `Q8_0` with `--group-size 0`, 54.0 GiB vs 55.9 GiB
for `Q8_0` and 31.8 GiB for `UD-Q4_K_S`):

| Workload | Planar INT8 (`--group-size 0`) | `Q8_0` | `UD-Q4_K_S` |
|----------|--------------------------------|--------|-------------|
| Cold prefill, 1K prompt (1,043 tokens) | 7,154 tok/s | 6,201 tok/s | 6,458 tok/s |
| Cold prefill, 64K prompt (65,094 tokens) | 13,312 tok/s | 10,545 tok/s | 10,646 tok/s |
| Cold prefill, 128K prompt (130,240 tokens) | 12,774 tok/s | 10,240 tok/s | 10,324 tok/s |
| 128K cold time to first token | 10.20 s | 12.72 s | 12.61 s |
| 1 stream MTP decode, 1K (recommended) | 216 tok/s | 211 tok/s | 226 tok/s |
| 1 stream MTP decode, 128K (recommended) | 166 tok/s | 174 tok/s | 176 tok/s |
| 8 streams settled decode, 1K | 542 tok/s | 562 tok/s | 659 tok/s |
| 16 streams settled decode, 1K | 782 tok/s | 826 tok/s | 977 tok/s |
| 16 streams settled decode, 128K | 693 tok/s | 728 tok/s | 841 tok/s |

Across all five measured Qwen4-35B-A3B quants at 128K cold prefill
(`UD-Q4_K_S` through `UD-Q8_K_XL` and `Q8_0`), the four standard quants
clustered between 10,098 and 10,324 tok/s while planar INT8 reached
12,774 tok/s (+24.7% over `Q8_0`, cutting 128K time to first token from
12.72 s to 10.20 s). See
[Benchmarks](benchmarks.md#qwen4-35b-a3b-on-m5-ultra) for the full five-quant
matrix and charts, and [Performance tuning](performance.md) for general quant
selection across models.

On NemoChonk Nano-95B-A7B MXFP4 (M5 Ultra, 256 GB RAM, converted with
`--keep-codecs mxfp4`, 51.9 GiB vs 55.8 GiB stock `BF16+MXFP4`, `c=1`,
`temperature=1.0`, `top_p=1.0`, `min_p=0.005`, 4 requests x 2 rounds):

| Workload | Hybrid `PI8+MXFP4` | Stock `BF16+MXFP4` |
|----------|--------------------|--------------------|
| Served prefill, 4K prompt | 6,288 tok/s | 5,547 tok/s |
| Served prefill, 16K prompt | 7,186 tok/s | 6,290 tok/s |
| Served prefill, 32K prompt | 7,160 tok/s | 6,322 tok/s |
| 1 stream plain decode, 512 | 134.3 tok/s | 84.3 tok/s |
| 1 stream plain decode, 4K | 127.1 tok/s | 81.8 tok/s |
| 1 stream plain decode, 32K | 125.4 tok/s | 80.5 tok/s |

Across 192 teacher-forced tokens from 3 chat prompts (64 generated tokens
each), hybrid `PI8+MXFP4` (`--group-size 0`) measured mean KL `0.00603`
(median `0.00103`, p95 `0.02765`, max `0.05591`) and `95.8%` top-1 agreement
(`184/192`) against the stock `BF16+MXFP4` file.
