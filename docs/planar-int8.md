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

- Coding agents, RAG pipelines and long-context sessions (4K to 128K prompts)
  see 21 to 24% faster cold prefill than both `Q8_0` and 4-bit K-quants.
- Single-stream speculative decoding with MTP or DFlash 2 uses tiled NAX verify
  kernels on M5 and later GPUs, matching or slightly edging out `Q8_0`.
- Pure plain decode without speculation favors `Q8_0` by 1 to 5% across 1 to 16
  streams, and a 4-bit K-quant such as `UD-Q4_K_S` leads 8-bit quants at 4 to
  16 streams because it reads fewer weight bytes per token.
- On M1 through M4 GPUs without NAX units, stick to standard `Q8_0` or K-quant
  GGUFs.

## Converting a GGUF

The converter lives in `mlx-kquant` (`mlx_kquant.convert_int8`, installed with
gmlx) and requires `mlx-kquant` 0.5.22 or later. Convert from a float
(`F16`, `BF16`, `F32`) or `Q8_0` GGUF rather than a 4-bit quant, because
re-quantizing from a low-bit file cannot recover lost precision.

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
gmlx run Qwen4-35B-A3B-Planar-I8.gguf -p "Explain Metal residency sets."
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

| Workload | Planar INT8 (`g0`) | `Q8_0` | `UD-Q4_K_S` |
|----------|--------------------|--------|-------------|
| Cold prefill, 3.8K prompt | 13,236 tok/s | 10,723 tok/s | 10,887 tok/s |
| Cold prefill, 64K prompt | 10,968 tok/s | 8,914 tok/s | not measured |
| Cold prefill, 128K prompt | 12,611 tok/s | 10,203 tok/s | 10,137 tok/s |
| Short-context plain decode, 1 stream | 177 tok/s | 178 tok/s | 189 tok/s |
| Short-context plain decode, 8 streams | 563 tok/s | 587 tok/s | 709 tok/s |
| Short-context plain decode, 16 streams | 838 tok/s | 877 tok/s | 1,049 tok/s |
| 64K context MTP decode, 1 stream greedy | 197 tok/s | 194 tok/s | not measured |

At 128K cold prefill across seven Qwen4-35B-A3B quants (`UD-IQ3_XXS` through
`UD-Q8_K_XL` and `Q8_0`), every non-planar quant clustered between 9,896 and
10,203 tok/s while planar INT8 reached 12,611 tok/s (+23.6% over `Q8_0`,
cutting 128K TTFT from 12.78 s to 10.34 s). See
[Performance tuning](performance.md) for general quant selection across models.
