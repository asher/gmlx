# Planar INT8 GGUFs

A planar INT8 GGUF stores each quantized linear and MoE expert weight as a
contiguous `GGML_TYPE_I8` matrix (`[-127, 127]` symmetric codes) paired with a
separate `.qscale` tensor. On M5 and later Apple Silicon GPUs, gmlx maps the
file zero-copy through mmap and feeds native INT8 neural-accelerator
([NAX](glossary.md)) kernels during prefill and speculative verification, at a
slightly smaller disk footprint than `Q8_0`.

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

What planar INT8 gives depends on whether you convert an 8-bit model or a mixed
model that keeps float (`BF16`/`F16`) dense layers beside low-bit routed
experts:

| Source layout | Mode | M5 and later result | Trade-offs |
|---------------|------|---------------------|------------|
| `Q8_0` or uniform float (`F16`, `BF16`) | Default (full) | ~25% faster 64K-128K cold prefill (11-15% at 1K), ~3.4% smaller than `Q8_0`. | Decode near `Q8_0` at 1K, 2-7% slower deep, 3-5% slower at 8-16 streams. |
| Mixed `BF16` dense + low-bit experts (`MXFP4`) | `--keep-codecs mxfp4` | Converts float layers to INT8 and keeps experts verbatim. NemoChonk Nano-95B +55-59% decode, +13-14% prefill. | Smaller file (51.9 vs 55.8 GiB), small KL shift on converted layers. |
| M1 through M4 Macs (no NAX) | `Q8_0` or K-quants | Loads via ALU/CPU fallback without the NAX prefill speedup. | Prefer `Q8_0` or K-quants for speed and llama.cpp support. |

Workloads that benefit most:

- Coding agents, retrieval-augmented generation (RAG) pipelines, and long-context
  sessions (64K to 128K prompts) running `Q8_0` or float models on M5 and later.
- Hybrid MoE checkpoints that ship `BF16` attention, shared-expert, or dense
  layers alongside `MXFP4` or `Q3_K` routed experts.
- Single-stream speculative decoding with [MTP](glossary.md) or
  [DFlash 2](speculative-decoding.md#dflash-drafters) on M5 and later GPUs.

## Converting a GGUF

The converter lives in `mlx-kquant` (`mlx_kquant.convert_int8`). It needs the
Python environment where `mlx-kquant` is installed together with `gguf` and
`numpy`:

- In a pip or source checkout venv with gmlx installed, `python -m
  mlx_kquant.convert_int8` works directly (in a standalone `mlx-kquant` install,
  install `mlx-kquant[tools]` first so `gguf` and `numpy` are present).
- Homebrew and `uv tool install` place gmlx in an isolated environment, so run
  the module with that environment's Python binary (for example, `uv run --with
  "mlx-kquant[tools]" python -m mlx_kquant.convert_int8 ...` or the gmlx venv
  Python).

Convert from a float (`F16`, `BF16`, `F32`), a `Q8_0` GGUF, or a mixed GGUF
whose routed experts you preserve with `--keep-codecs`. Avoid re-quantizing
4-bit weights to INT8, because that adds memory without recovering lost
precision. Run `gmlx validate <src.gguf>` first to see the exact codec names
inside the file.

```sh
# Single-file source GGUF.
python -m mlx_kquant.convert_int8 Qwen4-35B-A3B-Q8_0.gguf Qwen4-35B-A3B-Planar-I8.gguf

# Split source GGUF: pass the first shard path.
python -m mlx_kquant.convert_int8 \
  Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  Qwen4-35B-A3B-Planar-I8.gguf
```

The CLI always writes a single unsplit output file, so keep free disk space for
both the source and the destination file while converting (for example, about
52 to 54 GiB extra for a 35B `Q8_0` or NemoChonk Nano-95B file). The converter
processes one tensor at a time in row chunks of 8,192 rows on the GPU when
Metal is available (or CPU with `KQUANT_FORCE_CPU=1`). It holds each full
converted output tensor in host RAM before writing it, so peak host RAM is
bounded by the largest single converted tensor plus one FP32 chunk.

Version note: `--keep-codecs` is available on the unreleased `mlx-kquant`
branch past `0.6.2`. Earlier released wheels (`0.6.0` through `0.6.2`) do not
accept `--keep-codecs`.

## Conversion options

| Option | Default | Meaning |
|--------|---------|---------|
| `--group-size N` | `0` | Scale granularity: `0` for per-channel scales (one scale per output row), or a multiple of 32 such as `128` or `256` for grouped scales. |
| `--scale-dtype {f32,f16}` | `f32` for `0`, `f16` for grouped | Dtype written for `.qscale` tensors (`convert_int8` emits `F32` or `F16`, never `BF16`). |
| `--quantize-embed` | off | Also quantize `token_embd.weight` to planar INT8 instead of keeping its source dtype. |
| `--keep-lm-head` | off | Keep `output.weight` in its source dtype instead of quantizing it to planar INT8. |
| `--keep-regex REGEX` | none | Additional Python `re.search` regex of tensor names to leave in their source dtype verbatim. |
| `--keep-codecs LIST` | none | Comma-separated codecs to keep verbatim (for example `mxfp4,q3_k`). Typos are ignored, so copy names from `gmlx validate`. |
| `--alignment N` | `64` | GGUF tensor data alignment in bytes (must be a power of 2 >= 32). |
| `--quiet` | off | Suppress per-tensor progress lines on stderr. |

Only 2D and 3D `.weight` tensors whose last dimension `K` is a multiple of 32
(and a multiple of `--group-size` when grouped) are quantized. `nvfp4` tensors
are always left verbatim because they carry an external `.scale` tensor.

Start with the default `--group-size 0`. Per-channel scaling gives the smallest
file (about 3.4% smaller than `Q8_0`) and the fastest prefill path because
matrix tiles multiply by one scale per output row. Pass `--group-size 128` if a
model has wide weight outliers across input channels and you want finer 8-bit
scaling at a small size and speed cost.

Small control tensors stay in their source dtype automatically, including
norms, biases, `.scale`, `.qscale`, routers (`ffn_gate_inp`), conv1d weights
(`ssm_conv1d`, `ple_conv1d`), state-space model (SSM) scalars, hyper-connection
weights (`hc_`, `output_hc_`), `attn_sinks`, `rope_freqs`, QSA indexer weights
(`indexer.`), and streamed per-layer embedding tables
(`per_layer_token_embd`).

For a model whose file name says `MXFP4` or `Q3_K` but whose dense, attention,
and shared-expert layers are stored in `BF16` or `F16`, pass `--keep-codecs` so
only the float and 8-bit layers become planar INT8 while the routed experts
stay verbatim:

```sh
gmlx validate NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
python -m mlx_kquant.convert_int8 --keep-codecs mxfp4 \
  NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  NemoChonk-Nano-95B-MXFP4-Planar-I8.gguf
gmlx validate NemoChonk-Nano-95B-MXFP4-Planar-I8.gguf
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

For a hybrid NemoChonk file paired with a DFlash 2 drafter, see
[Speculative decoding](speculative-decoding.md) for converting the drafter and
serving it with `--draft-gguf`.

In [`gmlx.yaml`](config.md), point the model entry's `path` at the converted
GGUF as usual:

```yaml
models:
  qwen4-i8:
    path: /path/to/Qwen4-35B-A3B-Planar-I8.gguf
    speculative: true
```

Planar INT8 files load zero-copy through mmap (runtime RAM is roughly the file
size plus KV cache and scratch buffers). To verify zero-copy mapping in Python,
compare `kq.zero_copy_view_count()` against the tensor count after load. They
pair with native MTP heads and companion DFlash 2 drafters, and work with the
[prompt cache](prompt-cache.md) and [concurrent batching](concurrency.md).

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
for `Q8_0` and 31.8 GiB for `UD-Q4_K_S`). Recommended sampling is
`temperature=0.6`, `top_p=0.95`, `top_k=20`. No quality/KL divergence figure
for `Q8_0` to planar INT8 is recorded here yet, and you can measure one with
[`gmlx kld`](cli.md#gmlx-kld):

| Workload | Planar INT8 (`--group-size 0`) | `Q8_0` | `UD-Q4_K_S` |
|----------|--------------------------------|--------|-------------|
| Cold prefill, 1K prompt (1,040-1,042 tokens) | 7,383 tok/s | 6,335 tok/s | 6,611 tok/s |
| Cold prefill, 64K prompt (65,146 tokens) | 13,229 tok/s | 10,461 tok/s | 10,557 tok/s |
| Cold prefill, 128K prompt (130,220 tokens) | 12,740 tok/s | 10,221 tok/s | 10,301 tok/s |
| 128K cold time to first token | 10.22 s | 12.74 s | 12.64 s |
| 1 stream MTP decode, 1K (recommended) | 220 tok/s | 209 tok/s | 224 tok/s |
| 1 stream MTP decode, 128K (recommended) | 167 tok/s | 162 tok/s | 181 tok/s |
| 8 streams settled decode, 1K | 556 tok/s | 555 tok/s | 650 tok/s |
| 16 streams settled decode, 1K | 788 tok/s | 817 tok/s | 970 tok/s |
| 16 streams settled decode, 128K | 693 tok/s | 724 tok/s | 830 tok/s |

Across all five measured Qwen4-35B-A3B quants at 128K cold prefill
(`UD-Q4_K_S` through `UD-Q8_K_XL` and `Q8_0`), the four standard quants
clustered between 10,035 and 10,301 tok/s while planar INT8 reached
12,740 tok/s (+24.6% over `Q8_0`, cutting 128K time to first token from
12.74 s to 10.22 s). See
[Benchmarks](benchmarks.md#qwen4-35b-a3b-on-m5-ultra) for the full five-quant
matrix, spreads, and charts, and [Performance tuning](performance.md) for
general quant selection across models.

On NemoChonk Nano-95B-A7B MXFP4 (M5 Ultra, 256 GB RAM, converted with
`--keep-codecs mxfp4`, 51.9 GiB vs 55.8 GiB stock `BF16+MXFP4`, concurrency 1,
`temperature=1.0`, `top_p=1.0`, `min_p=0.005`, 4 requests x 2 rounds, no
drafter, warm server):

| Workload | Hybrid planar INT8 + `MXFP4` | Stock `BF16+MXFP4` |
|----------|------------------------------|--------------------|
| Served prefill, 4K prompt | 6,288 tok/s | 5,547 tok/s |
| Served prefill, 16K prompt | 7,186 tok/s | 6,290 tok/s |
| Served prefill, 32K prompt | 7,160 tok/s | 6,322 tok/s |
| 1 stream plain decode, 512 | 134.3 tok/s | 84.3 tok/s |
| 1 stream plain decode, 4K | 127.1 tok/s | 81.8 tok/s |
| 1 stream plain decode, 32K | 125.4 tok/s | 80.5 tok/s |

Across 192 teacher-forced tokens from 3 chat prompts (64 generated tokens
each, separate check from `gmlx kld`), hybrid planar INT8 + `MXFP4`
(`--group-size 0`) measured mean KL divergence `0.00603` (median `0.00103`,
p95 `0.02765`, max `0.05591`) and `95.8%` top-1 agreement (`184/192`) against
the stock `BF16+MXFP4` file. To check quality on your own conversion, run
[`gmlx kld`](cli.md#gmlx-kld).
