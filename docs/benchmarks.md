# Benchmarks

These tables report server throughput for gmlx on Apple Silicon across
context depths from 512 to 500K tokens. Each model table gives median
prefill and decode tokens per second, with the lowest and highest sample in
parentheses.

Speculative decoding is measured where the model has a
[native head](glossary.md#native-head) or a companion drafter. The
measurements behind the performance pages' guidance are under
[Serving measurements](#serving-measurements) and
[KV cache fidelity](#kv-cache-fidelity). The data behind the charts is
in [a JSON file](benchmarks.json), and the
[benchmark harness](../bench/) reproduces any cell.

- [Summary](#summary)
- [Methodology](#methodology)
- [Model provenance](#model-provenance)
- [Per-model detail](#per-model-detail)
- [Qwen4-35B-A3B on M5 Ultra](#qwen4-35b-a3b-on-m5-ultra)
- [DeepSeek-V4.1-Flash-1214 on M5 Ultra](#deepseek-v41-flash-1214-on-m5-ultra)
- [Muse-Glimmer-1.5-30B on M5 Ultra](#muse-glimmer-15-30b-on-m5-ultra)
- [Image generation](#image-generation)
- [Serving measurements](#serving-measurements)
- [KV cache fidelity](#kv-cache-fidelity)

## Summary

The chart shows speculative decoding speedup over plain decoding on the
same gmlx server, for each model with a native head or companion drafter,
against the context depth.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/mtp-lift-dark.svg">
  <img src="assets/perf/mtp-lift.svg" alt="gmlx speculative decoding speedup by KV depth">
</picture>

## Methodology

Every number in the per-model tables is server throughput through gmlx's
HTTP API, measured on the setup below.

| Item | Setting |
|---|---|
| Hardware | Apple M5 Max with 128 GB of unified memory, in a MacBook Pro. |
| gmlx | `0.1.0` for most models. |
| mlx-kquant | `0.3.5` for most models, with the K-quant and performance kernels. |
| Build overrides | Models measured again on newer releases list their own builds under Model provenance. |
| Dates | 2026-07-05 to 2026-10-25. |
| Prompt corpus | `HuggingFaceH4/ultrachat_200k:train_sft`, with the chat template applied. |
| Sampling | Temperature 0.6, top-p 0.95, top-k 20 and seed 1234. |
| Speculative draft | Three draft tokens a round, two on Qwen3.8-Flash-Next, from the native MTP head or gemma-4's companion drafter. |
| Aggregation | Four requests a cell across two rounds. Median, then lowest and highest sample in parentheses. |
| Thermal protocol | Cooldown to 50 C or below, 20 seconds of baseline cooldown and one warmup request. |
| Decode metric | Median decode tokens per second over samples of at least 150 output tokens. |
| Prefill metric | Median prefill tokens per second over all successful samples. |

MTP@N in the tables means speculative decoding with N draft tokens in
each round. The baseline column is the same server with speculative
decoding off.

## Model provenance

Chart labels give the base model, even for an abliterated community
build, so each row names the GGUF file behind a label for reproduction.
The Builds column names the gmlx and mlx-kquant builds that each model's
rows were measured on. Models are measured again independently, so a
newer build on one row does not apply to the others. The Measured column
gives the date of the newest run still contributing cells to the row,
because a partial rerun replaces an older depth series
one cell at a time.

| Model | GGUF file | Source | MTP | Builds | Measured |
|---|---|---|---|---|---|
| Qwen3.5-122B-A10B UD-Q5_K_M | `Qwen3.5-122B-A10B-UD-Q5_K_M-00001-of-00003.gguf` | [HF](https://huggingface.co/unsloth/Qwen3.5-122B-A10B-MTP-GGUF) | Native | gmlx 0.1.0 / kq 0.3.5 | 2026-07-18 |
| Qwen3.6-35B-A3B Q6_K | `Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q6_K.gguf` | [HF](https://huggingface.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF) | Native | gmlx 0.1.0 / kq 0.3.5 | 2026-07-18 |
| Qwen3.6-27B Q6_K | `Qwen_Qwen3.6-27B-Q6_K.gguf` | [HF](https://huggingface.co/bartowski/Qwen_Qwen3.6-27B-GGUF) | Native | gmlx 0.1.0 / kq 0.3.5 | 2026-07-18 |
| Qwen3.5-9B Q6_K | `Qwen3.5-9B-Q6_K.gguf` | [HF](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF) | Native | gmlx 0.1.0 / kq 0.3.5 | 2026-07-18 |
| gemma-4-31B-it Q6_K | `gemma-4-31B-it-Q6_K.gguf` | - | Drafter | gmlx 0.1.0 / kq 0.3.5 | 2026-07-18 |
| gemma-4-26B-A4B-it Q6_K | `google_gemma-4-26B-A4B-it-Q6_K.gguf` | [HF](https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF) | Drafter | gmlx 0.1.0 / kq 0.3.5 | 2026-07-18 |
| gemma-4-12B-it Q6_K | `gemma-4-12b-it-Q6_K.gguf` | - | Drafter | gmlx 0.1.0 / kq 0.3.5 | 2026-07-18 |
| gemma-4-E4B-it Q6_K | `gemma-4-E4B-it-Q6_K.gguf` | - | - | gmlx 0.1.0 / kq 0.3.5 | 2026-07-18 |
| gemma-4-E2B-it UD-Q6_K_XL | `gemma-4-E2B-it-UD-Q6_K_XL.gguf` | - | - | gmlx 0.1.0 / kq 0.3.5 | 2026-07-18 |
| gpt-oss-120b MXFP4 | `gpt-oss-120b-heretic-v2-MXFP4.gguf` | [HF](https://huggingface.co/llmfan46/gpt-oss-120b-heretic-v2-GGUF) | - | gmlx 0.1.0 / kq 0.3.5 | 2026-07-18 |
| gpt-oss-20b MXFP4 | `gpt-oss-20b-mxfp4.gguf` | - | - | gmlx 0.1.0 / kq 0.3.5 | 2026-07-18 |
| Dolphin3.0-Llama3.1-8B Q6_K | `Dolphin3.0-Llama3.1-8B-abliterated.Q6_K.gguf` | [HF](https://huggingface.co/RavichandranJ/Dolphin3-Cyber-8B-GGUF) | - | gmlx 0.1.0 / kq 0.3.5 | 2026-07-18 |
| DeepSeek-V4-Flash UD-IQ3_XXS | `DeepSeek-V4-Flash-UD-IQ3_XXS-00001-of-00004.gguf` | [HF](https://huggingface.co/unsloth/DeepSeek-V4-Flash-GGUF) | - | gmlx 0.1.0 / kq 0.3.5 | 2026-07-13 |
| DeepSeek-V4-Flash IQ2_XXS | `DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf` | [HF](https://huggingface.co/antirez/deepseek-v4-gguf) | - | gmlx 0.2.2 / kq 0.3.11 | 2026-08-09 |
| DeepSeek-V4.1-Flash Q2 | `DeepSeek-V4.1-Flash-Q2.gguf` | [HF](https://huggingface.co/antirez/deepseek-v4.1-flash-gguf) | - | gmlx 0.4.13+ds41 / kq 0.4.11 | 2026-09-18 |
| Flint INT4 Q4_1 | `flint-int4-q4_1.gguf` | [HF](https://huggingface.co/RecursiveSI/flint-int4-gguf) | - | gmlx 0.5.1+flint-perf / kq 0.5.6 | 2026-10-24 |
| Qwen3.8-27B Q4_0 | `Qwen3.8-27B-Q4_0.gguf` | [HF](https://huggingface.co/quark75/Qwen3.8-27B-Q4_0.gguf) | Native, drafter | gmlx 0.5.1+#225 / kq 0.5.6 | 2026-10-25 |
| Qwen3.8-Flash-Next UD-Q3_K_XL | `Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00003.gguf` | [HF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | Native | gmlx 0.4.5+#98 / kq 0.4.3 | 2026-08-29 |

## Per-model detail

### Qwen3.5-122B-A10B UD-Q5_K_M

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/per-model/qwen3.5-122b-a10b-ud-q5km-panels-dark.svg">
  <img src="assets/perf/per-model/qwen3.5-122b-a10b-ud-q5km-panels.svg" alt="gmlx prefill and decode throughput against KV depth for Qwen3.5-122B-A10B UD-Q5_K_M">
</picture>

| KV depth | Decode (baseline) | Decode (MTP@3) | MTP lift | Prefill |
|---|--:|--:|--:|--:|
| 512 | 47.8 (47.4-48) | 59 (55.6-67.3) | 1.23x | 643.9 (482.2-706.7) |
| 4.3k | 45.9 (45.7-46.2) | 58.3 (55.6-62.8) | 1.27x | 950.3 (935.3-956.4) |
| 17k | 42.2 (42.1-42.4) | 56 (46.6-61.2) | 1.33x | 957.6 (945.2-968.5) |
| 67k | 33.6 (32.8-33.9) | 42 (38.5-44.7) | 1.25x | 649.5 (628-654.5) |
| 110k | 28.4 (27.9-28.8) | 36.7 (34.4-38.2) | 1.29x | 474.2 (463.2-478.4) |
| 200k | 21.9 (21.8-22) | 22 (20.6-23.8) | 1.00x | 300.3 (297.5-301.3) |

### Qwen3.6-35B-A3B Q6_K

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/per-model/qwen3.6-35b-a3b-heretic-q6k-panels-dark.svg">
  <img src="assets/perf/per-model/qwen3.6-35b-a3b-heretic-q6k-panels.svg" alt="gmlx prefill and decode throughput against KV depth for Qwen3.6-35B-A3B Q6_K">
</picture>

| KV depth | Decode (baseline) | Decode (MTP@3) | MTP lift | Prefill |
|---|--:|--:|--:|--:|
| 512 | 128.8 (126.7-130) | 138.1 (131.4-143.1) | 1.07x | 2106.6 (1554.9-2319.9) |
| 4.3k | 128.1 (127.5-128.7) | 139 (123.1-151.3) | 1.09x | 2764.5 (2636.6-2849.5) |
| 17k | 114.3 (113.9-114.5) | 118.8 (117.1-130.5) | 1.04x | 2736.4 (2685.6-2761.8) |
| 67k | 83.4 (82.8-84.7) | 85 (80.7-89.8) | 1.02x | 1841.4 (1834.8-1849.8) |
| 110k | 68.5 (68.4-69.1) | 72.6 (66-80.3) | 1.06x | 1364.7 (1338.3-1374.4) |
| 200k | 46.8 (46.5-48.2) | 48.3 (46.2-50.7) | 1.03x | 805.1 (785-835) |

### Qwen3.6-27B Q6_K

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/per-model/qwen3.6-27b-q6k-panels-dark.svg">
  <img src="assets/perf/per-model/qwen3.6-27b-q6k-panels.svg" alt="gmlx prefill and decode throughput against KV depth for Qwen3.6-27B Q6_K">
</picture>

| KV depth | Decode (baseline) | Decode (MTP@3) | MTP lift | Prefill |
|---|--:|--:|--:|--:|
| 512 | 20.7 (20.7-20.8) | 36.8 (35.1-39.9) | 1.78x | 430.2 (407.4-489.8) |
| 4.3k | 19.8 (19.7-20.1) | 37.1 (33.9-47) | 1.87x | 600.9 (596-606.2) |
| 17k | 18.8 (18.7-18.8) | 34.1 (29.5-39.3) | 1.81x | 575.9 (570.1-587.6) |
| 67k | 15.8 (15.5-16.2) | 24.6 (21.8-31.3) | 1.56x | 454.5 (436.6-466.1) |
| 110k | 14.5 (14.5-14.6) | 22.2 (18.5-23.8) | 1.53x | 387.7 (384.6-389.3) |
| 200k | 12.1 (11.7-12.4) | 16.3 (15.3-17.1) | 1.35x | 280.3 (273.1-285.8) |

### Qwen3.5-9B Q6_K

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/per-model/qwen3.5-9b-q6k-panels-dark.svg">
  <img src="assets/perf/per-model/qwen3.5-9b-q6k-panels.svg" alt="gmlx prefill and decode throughput against KV depth for Qwen3.5-9B Q6_K">
</picture>

| KV depth | Decode (baseline) | Decode (MTP@3) | MTP lift | Prefill |
|---|--:|--:|--:|--:|
| 512 | 70.3 (69.1-72.4) | 111.9 (102.9-126.7) | 1.59x | 1595 (1407.5-2267.2) |
| 4.3k | 69.1 (69-69.6) | 96.6 (85.7-103) | 1.40x | 1817.4 (1786.1-1916.4) |
| 17k | 62.7 (62-63.5) | 85.1 (76.7-91.9) | 1.36x | 1962.4 (1920-1997.6) |
| 67k | 49.8 (49.3-50.7) | 58.5 (52.5-64.1) | 1.17x | 1551.7 (1540.2-1600.1) |

### gemma-4-31B-it Q6_K

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/per-model/gemma-4-31b-q6k-panels-dark.svg">
  <img src="assets/perf/per-model/gemma-4-31b-q6k-panels.svg" alt="gmlx prefill and decode throughput against KV depth for gemma-4-31B-it Q6_K">
</picture>

| KV depth | Decode (baseline) | Decode (MTP@3) | MTP lift | Prefill |
|---|--:|--:|--:|--:|
| 512 | 17.8 (17.6-18) | 34.5 (32.5-37.5) | 1.94x | 367.5 (360.3-384.2) |
| 4.3k | 16.1 (15.2-17) | 30 (26.5-31.7) | 1.86x | 461.8 (439-490.4) |
| 17k | 15.2 (13.9-16.1) | 29.1 (27.4-34.4) | 1.91x | 439 (407.9-463.6) |
| 67k | 12.4 (11.1-13.2) | 23.6 (19.9-25.5) | 1.90x | 343.1 (319.2-363.7) |
| 110k | 11.3 (11.2-11.4) | 18.2 (17-19.6) | 1.61x | 292.3 (290.5-293.3) |
| 200k | 9 (9-9.1) | 12.4 (11.8-13.5) | 1.38x | 204.2 (192.2-207.7) |

### gemma-4-26B-A4B-it Q6_K

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/per-model/gemma-4-26b-a4b-q6k-panels-dark.svg">
  <img src="assets/perf/per-model/gemma-4-26b-a4b-q6k-panels.svg" alt="gmlx prefill and decode throughput against KV depth for gemma-4-26B-A4B-it Q6_K">
</picture>

| KV depth | Decode (baseline) | Decode (MTP@3) | MTP lift | Prefill |
|---|--:|--:|--:|--:|
| 512 | 97.8 (96.9-98.8) | 113.9 (104.2-127.1) | 1.16x | 1821.3 (1531.2-2125) |
| 4.3k | 97.2 (97.1-97.3) | 107.1 (98.1-117.7) | 1.10x | 2610.2 (2514.4-2668.2) |
| 17k | 90.4 (90.1-90.9) | 95.9 (89.5-124.4) | 1.06x | 2679.4 (2647.9-2731) |
| 67k | 68.6 (67.9-69.3) | 69.7 (65.7-75.5) | 1.02x | 1992.6 (1964-2010.6) |
| 110k | 57.9 (57.5-58.5) | 53.8 (49.9-70.2) | 0.93x | 1558 (1541.4-1564.8) |

### gemma-4-12B-it Q6_K

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/per-model/gemma-4-12b-q6k-panels-dark.svg">
  <img src="assets/perf/per-model/gemma-4-12b-q6k-panels.svg" alt="gmlx prefill and decode throughput against KV depth for gemma-4-12B-it Q6_K">
</picture>

| KV depth | Decode (baseline) | Decode (MTP@3) | MTP lift | Prefill |
|---|--:|--:|--:|--:|
| 512 | 43.9 (43.3-44) | 71.9 (66.3-87.3) | 1.64x | 854.4 (808.8-965.4) |
| 4.3k | 42.9 (42.8-43.3) | 67.1 (62.9-76.9) | 1.56x | 1208 (1185.8-1228.8) |
| 17k | 40.2 (40-40.5) | 67.6 (63.8-77) | 1.68x | 1219.7 (1209.2-1239.5) |
| 67k | 34.4 (33.9-34.9) | 50.1 (47.1-66.6) | 1.46x | 961.2 (944.2-976.6) |
| 110k | 30.1 (30-30.7) | 46.2 (38.6-53.1) | 1.53x | 821 (806.1-827.9) |

### gemma-4-E4B-it Q6_K

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/per-model/gemma-4-e4b-q6k-panels-dark.svg">
  <img src="assets/perf/per-model/gemma-4-e4b-q6k-panels.svg" alt="gmlx prefill and decode throughput against KV depth for gemma-4-E4B-it Q6_K">
</picture>

| KV depth | Decode | Prefill |
|---|--:|--:|
| 512 | 91.9 (91.2-92.1) | 2317.7 (2223.7-2456.6) |
| 4.3k | 91.3 (90.2-91.8) | 4564.5 (4367.5-4613.2) |
| 17k | 84.1 (82.9-85) | 4810.2 (4662.7-4954) |
| 67k | 62.8 (61.1-63.5) | 4095.1 (4031.9-4239.9) |
| 110k | 51.9 (51.2-52.2) | 3326.1 (3266.9-3420.2) |

### gemma-4-E2B-it UD-Q6_K_XL

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/per-model/gemma-4-e2b-q6kxl-panels-dark.svg">
  <img src="assets/perf/per-model/gemma-4-e2b-q6kxl-panels.svg" alt="gmlx prefill and decode throughput against KV depth for gemma-4-E2B-it UD-Q6_K_XL">
</picture>

| KV depth | Decode | Prefill |
|---|--:|--:|
| 512 | 155.3 (155-156) | 5217 (5037.3-5527) |
| 4.3k | 153.9 (153.7-163) | 16620.1 (16156.5-17589) |
| 17k | 140.4 (139.6-141.8) | 16188.3 (15211.5-19019.1) |
| 67k | 107.2 (106.6-107.7) | 10403.4 (9910.2-11056.5) |
| 110k | 88.6 (84.6-90.2) | 7706.8 (7288.2-8190.8) |

### gpt-oss-120b MXFP4

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/per-model/gpt-oss-120b-heretic-mxfp4-panels-dark.svg">
  <img src="assets/perf/per-model/gpt-oss-120b-heretic-mxfp4-panels.svg" alt="gmlx prefill and decode throughput against KV depth for gpt-oss-120b MXFP4">
</picture>

| KV depth | Decode | Prefill |
|---|--:|--:|
| 512 | 89.9 (87.6-91.2) | 875.5 (764.8-1078.1) |
| 4.3k | 88.5 (86.8-91.6) | 1502.4 (1423.3-1558.5) |
| 17k | 77.9 (76.7-78.5) | 1658.1 (1579.1-1676.7) |
| 67k | 57 (54-65.9) | 1374.5 (1340.1-1386.8) |
| 90k | 49.8 (48.7-51.3) | 1229 (1219.9-1241.3) |

### gpt-oss-20b MXFP4

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/per-model/gpt-oss-20b-mxfp4-panels-dark.svg">
  <img src="assets/perf/per-model/gpt-oss-20b-mxfp4-panels.svg" alt="gmlx prefill and decode throughput against KV depth for gpt-oss-20b MXFP4">
</picture>

| KV depth | Decode | Prefill |
|---|--:|--:|
| 512 | 128.4 (126.5-130.5) | 2307.5 (2149.1-2689.5) |
| 4.3k | 133.4 (131.3-135.1) | 3441.8 (3269.6-3525.8) |
| 17k | 121.7 (119.7-122.6) | 3520.6 (3354.2-3607.7) |
| 67k | 88.2 (84.2-92.7) | 2636.2 (2453-2655.5) |
| 90k | 77.5 (74.8-82.8) | 2285.5 (2258.9-2333.2) |

### Dolphin3.0-Llama3.1-8B Q6_K

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/per-model/dolphin3-llama3.1-8b-q6k-panels-dark.svg">
  <img src="assets/perf/per-model/dolphin3-llama3.1-8b-q6k-panels.svg" alt="gmlx prefill and decode throughput against KV depth for Dolphin3.0-Llama3.1-8B Q6_K">
</picture>

| KV depth | Decode | Prefill |
|---|--:|--:|
| 512 | 80.2 (78.9-82.1) | 2384.4 (2279.7-2462.6) |
| 4.3k | 71.3 (70.5-71.8) | 2120.1 (1940.1-2236.3) |
| 17k | 53.4 (52.7-54.6) | 1846.2 (1752.2-1902.3) |
| 67k | 28.7 (26.7-29.1) | 1065.5 (1009.8-1087.3) |
| 110k | 20.7 (19.4-21.9) | 765.6 (742.2-776.3) |

### DeepSeek-V4-Flash UD-IQ3_XXS

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/per-model/deepseek-v4-flash-unsloth-udiq3xxs-panels-dark.svg">
  <img src="assets/perf/per-model/deepseek-v4-flash-unsloth-udiq3xxs-panels.svg" alt="gmlx prefill and decode throughput against KV depth for DeepSeek-V4-Flash UD-IQ3_XXS">
</picture>

| KV depth | Decode | Prefill |
|---|--:|--:|
| 512 | 34.9 (34.1-35) | 377.9 (334.7-438.4) |
| 4.3k | 32.5 (32.3-32.7) | 572.3 (567.3-582.8) |
| 17k | 31 (30.6-31.8) | 614.1 (610-619.6) |
| 67k | 30.1 (29.1-30.5) | 597.4 (591-610.5) |
| 110k | 28.3 (28-28.9) | 543.8 (492.2-569.6) |
| 200k | 24.9 (24.8-25.1) | 484.3 (450-493.2) |
| 384k | 22.3 (20.7-22.9) | 411.1 (397.2-431.8) |

### DeepSeek-V4-Flash IQ2_XXS

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/per-model/deepseek-v4-flash-antirez-iq2xxs-panels-dark.svg">
  <img src="assets/perf/per-model/deepseek-v4-flash-antirez-iq2xxs-panels.svg" alt="gmlx prefill and decode throughput against KV depth for DeepSeek-V4-Flash IQ2_XXS">
</picture>

| KV depth | Decode | Prefill |
|---|--:|--:|
| 512 | 42.6 (42.3-43.1) | 541.6 (541.5-548.3) |
| 4.3k | 38.8 (37.9-39.7) | 783.5 (733.9-803.4) |
| 17k | 36.9 (34.8-37.4) | 774.3 (726.3-789.7) |
| 50k | 34.7 (34.6-35.2) | 765.7 (756.4-767.4) |
| 67k | 33.8 (32.2-34.3) | 718.2 (651.3-725.6) |
| 110k | 32.2 (31.8-32.9) | 672 (629.1-680) |
| 200k | 30.1 (29.5-30.2) | 602.9 (583.8-619.1) |
| 300k | 27.6 (27.5-27.7) | 542.4 (540.8-542.8) |
| 384k | 24.9 (24.8-25) | 495.4 (493.8-496.9) |
| 500k | 22.6 (22.6-22.7) | 440.7 (438.9-442.5) |

### DeepSeek-V4.1-Flash Q2

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/per-model/deepseek-v4.1-flash-antirez-q2-panels-dark.svg">
  <img src="assets/perf/per-model/deepseek-v4.1-flash-antirez-q2-panels.svg" alt="gmlx prefill and decode throughput against KV depth for DeepSeek-V4.1-Flash Q2">
</picture>

| KV depth | Decode | Prefill |
|---|--:|--:|
| 512 | 20.8 (18.3-20.9) | 53.3 (47.1-84.6) |
| 4.3k | 18.1 (17.6-19) | 332.6 (322.8-354.5) |
| 17k | 18.6 (18.2-20.6) | 611.4 (485.1-620.6) |
| 50k | 18.7 (17-20.5) | 668.8 (662.9-685) |
| 67k | 19.2 (17.1-21) | 719.7 (716.4-727.8) |
| 110k | 19.6 (18.9-20.5) | 798.5 (759.8-835.1) |
| 200k | 18.7 (18.1-18.9) | 807.9 (782.1-831.4) |
| 384k | 17.4 (12.9-18.2) | 796.9 (790.7-807.7) |

### Flint INT4 Q4_1

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/per-model/flint-int4-q4_1-panels-dark.svg">
  <img src="assets/perf/per-model/flint-int4-q4_1-panels.svg" alt="gmlx prefill and decode throughput against KV depth for Flint INT4 Q4_1">
</picture>

| KV depth | Decode | Prefill |
|---|--:|--:|
| 512 | 157.2 (150-163.4) | 3227.1 (2711.2-3695.8) |
| 4.3k | 153.4 (151.8-156.3) | 5177.2 (4876-5539.7) |
| 17k | 145.2 (142.2-148.3) | 4708.7 (4410.1-4984) |
| 67k | 107.7 (103.4-109.5) | 2755.7 (2577.5-3030.6) |
| 110k | 86.4 (85.5-87.6) | 1963.1 (1902.7-2031.8) |
| 200k | 60.9 (60.9-61.2) | 1242.8 (1238.2-1247.8) |

### Qwen3.8-27B Q4_0

Measured on `ise-uiuc/Magicoder-Evol-Instruct-110K` code prompts with
thinking at medium effort, temperature 1.0, top-p 0.95, top-k 20, seed
1234 and 256 output tokens (8 requests a cell up to 17K tokens and 2 from
67K). The Q6_K output tensor was requantized to Q4_0. The native MTP head
drafted 5 tokens a round, and the
[DFlash 2 drafter](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2-GGUF)
(`Qwen3.8-27B-DFlash2-Q4_0.gguf`) drafted 7. Prefill is from the
native-head run.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/per-model/qwen3.8-27b-q4_0-panels-dark.svg">
  <img src="assets/perf/per-model/qwen3.8-27b-q4_0-panels.svg" alt="gmlx prefill and decode throughput against KV depth for Qwen3.8-27B Q4_0">
</picture>

| KV depth | Decode (MTP@5) | Decode (DFlash 2) | DFlash / MTP | Prefill |
|---|--:|--:|--:|--:|
| 512 | 66.2 (53.9-84.8) | 80.9 (63.9-140) | 1.22x | 577.1 (547.5-618.8) |
| 4.3k | 69.8 (58.4-89.7) | 76.3 (45.1-113.2) | 1.09x | 737 (726.9-748.4) |
| 17k | 59 (51.8-83.9) | 71.8 (38.5-124.8) | 1.22x | 712.6 (687.6-726.5) |
| 67k | 48.8 (42-61) | 63.8 (52.8-85.1) | 1.31x | 548.2 (542.2-551.3) |
| 110k | 44.5 (40.6-46.3) | 58.9 (40.7-61) | 1.32x | 472.2 (471-480.5) |
| 200k | 37.3 (33.2-38.2) | 47.3 (41.9-55.4) | 1.27x | 358.7 (355.9-361.2) |

### Qwen3.8-Flash-Next UD-Q3_K_XL

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/per-model/qwen38-flash-next-udq3kxl-panels-dark.svg">
  <img src="assets/perf/per-model/qwen38-flash-next-udq3kxl-panels.svg" alt="gmlx prefill and decode throughput against KV depth for Qwen3.8-Flash-Next UD-Q3_K_XL">
</picture>

| KV depth | Decode (baseline) | Decode (MTP@2) | MTP lift | Prefill |
|---|--:|--:|--:|--:|
| 512 | 50.4 (48.1-50.8) | 61 (51.7-67.5) | 1.21x | 743 (637-842.2) |
| 4.3k | 47.8 (46.2-48.4) | 54.3 (47.5-57.5) | 1.14x | 1338.6 (1249.5-1392.2) |
| 17k | 44.9 (44.4-45.9) | 54.1 (49.6-58.3) | 1.20x | 1516.1 (1485.9-1559.4) |
| 67k | 36.8 (36.4-37.6) | 51.4 (47.7-58.1) | 1.40x | 1447.8 (1408.1-1489.7) |
| 110k | 31.7 (31-32.4) | 49.8 (46-55.4) | 1.57x | 1379.9 (1354.6-1461.2) |
| 200k | 25.3 (25.3-25.6) | 46.8 (44.9-49.7) | 1.85x | 1250 (1234.9-1275.6) |

## Qwen4-35B-A3B on M5 Ultra

Five quants of Qwen4-35B-A3B were measured through the HTTP SSE API on an
Apple M5 Ultra. Every cell lives in [benchmarks.json](benchmarks.json) under
`qwen4_35b_a3b_m5_ultra` and renders through `bench/plot-bench.py quant-matrix`.

| Item | Setting |
|---|---|
| Hardware | Apple M5 Ultra with 256 GB of unified memory (Mac Studio). |
| Builds | Unreleased development builds based on gmlx `0.5.14` (`edfbbfd4b`) and mlx-kquant `0.6.2` (`5ae7b10`), with mlx `0.32.5`. |
| Storage | `Q8_0` from internal SSD, and the other four quants from USB flash after per-server warmup (swapouts 0). |
| Rounds | Two mirrored rounds (forward quant order in round 0, reversed in round 1), decode batch 16. |
| Prompt corpus | Regenerated depth-tagged synthetic technical prefixes with coding task tails, end-of-sequence ignored, default thinking mode. |
| Sampling | Recommended (temperature 0.6, top-p 0.95, top-k 20) and greedy (temperature 0.0). |
| Cold prefill | Single stream, prompt cache off, no drafter, unique-nonce prompts (1,040-1,043, 65,144-65,146 and 130,220 tokens), greedy, 16 output tokens. |
| Single-stream speculative | Warm prompt-cache prefixes at 1k, 64k and 128k with native MTP or Q8_0 DFlash 2. Output 192, 160 and 128 tokens. |
| Batched decode | 8 and 16 streams with native MTP (parks to plain decode past 8), recommended sampling, 288 output tokens per stream. |

The regenerated prompt corpus is not identical to the `2026-12-12` entry, so
small single-stream speculative deltas mix code changes and prompt acceptance
differences. The DFlash 2 numbers below were recorded with the earlier `hc_head`
capture tap before switching to the next layer's attention mix.

The overview chart compares cold prefill, single-stream MTP decode and batched
decode at 8 and 16 streams across all five quants and three context depths.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/qwen4-35b-a3b-m5-ultra-overview-dark.svg">
  <img src="assets/perf/qwen4-35b-a3b-m5-ultra-overview.svg" alt="Qwen4-35B-A3B on M5 Ultra overview across cold prefill, single-stream MTP, and 8 and 16 stream decode">
</picture>

### Quants and drafter

The matrix benchmarks the `foobarbif` DFlash 2 file below, while `gmlx pull
qwen4-35b-a3b` pairs `unsloth`'s `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf`.

| Quant | Size | GGUF file | Source |
|---|--:|---|---|
| UD-Q4_K_S | 31.8 GiB | `Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf` | [HF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| UD-Q6_K_XL | 48.6 GiB | `Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` | [HF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| Planar-I8 | 54.0 GiB | `Qwen4-35B-A3B-Planar-I8-g0.gguf` | Converted from Q8_0 (`--group-size 0`), see [Planar INT8 GGUFs](planar-int8.md) |
| Q8_0 | 55.9 GiB | `Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` | [HF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| UD-Q8_K_XL | 58.0 GiB | `Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` | [HF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| DFlash 2 drafter | Q8_0 | `incoai-dflash2-Qwen4-35B-A3B-Q8_0.gguf` | [HF](https://huggingface.co/foobarbif/incoai-Qwen4-35B-A3B-DFlash2-GGUF) |

### Cold prefill

The chart below pairs the two compute- and bandwidth-bound ends of the matrix:
cold prefill throughput and 16-stream consecutive decode.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/qwen4-35b-a3b-m5-ultra-consecutive-dark.svg">
  <img src="assets/perf/qwen4-35b-a3b-m5-ultra-consecutive.svg" alt="Qwen4-35B-A3B on M5 Ultra cold prefill and 16-stream consecutive decode across five quants">
</picture>

Median prefill tokens per second with prompt caching disabled (lowest and
highest sample in parentheses) and median 128k time to first token.

| Quant | Size | 1k (1,040-1,043 tok) | 64k (65,144-65,146 tok) | 128k (130,220 tok) | 128k TTFT |
|---|--:|--:|--:|--:|--:|
| UD-Q4_K_S | 31.8 GiB | 6610.6 (6608.2-6613) | 10557.1 (10545-10569.2) | 10300.6 (10289-10312.2) | 12.64 s |
| UD-Q6_K_XL | 48.6 GiB | 6252.7 (6228.7-6276.8) | 10397 (10394.5-10399.6) | 10160.6 (10158.5-10162.7) | 12.82 s |
| Planar-I8 | 54.0 GiB | 7383.4 (7374.3-7392.5) | 13228.7 (13212.6-13244.8) | 12739.9 (12722.3-12757.5) | 10.22 s |
| Q8_0 | 55.9 GiB | 6335.3 (6231.1-6439.5) | 10460.7 (10428.3-10493) | 10220.6 (10165.3-10275.9) | 12.74 s |
| UD-Q8_K_XL | 58.0 GiB | 5866 (5748.6-5983.5) | 10230.4 (10222-10238.8) | 10035.3 (9977.7-10093) | 12.98 s |

### Single-stream speculative decode

Median decode tokens per second on a single stream (lowest and highest sample
in parentheses) with the native MTP head and the Q8_0 DFlash 2 drafter.
Recommended sampling ran five coding prompts per round (n=10), and greedy
ran three prompts per round at 1k (n=6) and two at 64k and 128k (n=4).

| Quant | Depth | MTP rec | MTP greedy | DFlash 2 rec | DFlash 2 greedy |
|---|---|--:|--:|--:|--:|
| UD-Q4_K_S | 1k | 223.5 (211.9-252.4) | 254.9 (248.8-261.9) | 227.8 (209.6-245.9) | 228.1 (207.5-242.4) |
| UD-Q4_K_S | 64k | 197.3 (158.4-209.3) | 199.8 (175.4-226.2) | 173.5 (169.1-197.3) | 195.9 (173.7-217.6) |
| UD-Q4_K_S | 128k | 180.9 (121.5-185.3) | 158.5 (125.3-193.2) | 177.7 (159.4-184.8) | 182.6 (178-192.2) |
| UD-Q6_K_XL | 1k | 223.3 (199.6-241.5) | 240.9 (236.3-256.6) | 203.3 (181.8-217.1) | 222.1 (214.3-233.3) |
| UD-Q6_K_XL | 64k | 179.5 (149.7-223.6) | 184.3 (176.6-191.9) | 172.2 (161.8-198.4) | 177.3 (166.5-192) |
| UD-Q6_K_XL | 128k | 171.9 (111.9-186.9) | 160.6 (125.5-195) | 166.7 (144.6-184.1) | 184.7 (170.9-202.8) |
| Planar-I8 | 1k | 219.7 (201.1-222.8) | 226.5 (222.3-243.6) | 204.7 (150.2-230.7) | 200.7 (198.6-214.6) |
| Planar-I8 | 64k | 172.8 (160.3-191.1) | 187.4 (177.5-196.2) | 175.9 (137.1-202.3) | 190.8 (177.1-200.2) |
| Planar-I8 | 128k | 167.2 (116.7-177.6) | 158.1 (129.1-189.1) | 168.8 (144.9-193.9) | 178.7 (172-185.4) |
| Q8_0 | 1k | 209.3 (197.8-224.1) | 231.8 (228.5-242.4) | 204.7 (180.2-215.6) | 210.1 (194.4-214.3) |
| Q8_0 | 64k | 180.4 (157.6-188.1) | 176.8 (167.2-182.2) | 181.8 (159.1-190.9) | 180.8 (166.8-194.8) |
| Q8_0 | 128k | 161.5 (116.2-193.1) | 152.8 (115.2-191.5) | 167 (159.6-177.1) | 162.3 (158.8-165.4) |
| UD-Q8_K_XL | 1k | 191.6 (174.5-198.8) | 193.6 (186.2-199.6) | 163.2 (152.6-167.6) | 165.2 (155.1-173.9) |
| UD-Q8_K_XL | 64k | 166.4 (120.2-176.2) | 172.6 (158.9-187.7) | 163.6 (158.3-170.1) | 174.9 (169.2-180.7) |
| UD-Q8_K_XL | 128k | 149.7 (115.6-175.3) | 145.6 (120.6-169.4) | 157.4 (141.6-164.3) | 166.1 (163.7-166.7) |

### Batched decode at 8 and 16 streams

Aggregate decode tokens per second across all active streams during full
overlap, excluding prefill and the drain tail (lowest and highest round in
parentheses). Runs used cold 1k shared prefixes and pre-warmed 64k and 128k
shared prefixes. Client-side SSE token arrivals were timed after all streams
finished prefill and before any stream finished decoding, skipping the first
0.5 s of overlap for the settled column and taking the maximum 1.0 s rolling
window for the peak column.

| Quant | Depth | 8 streams settled | 8 streams peak | 16 streams settled | 16 streams peak |
|---|---|--:|--:|--:|--:|
| UD-Q4_K_S | 1k | 650.3 (650-650.7) | 675.7 (672.2-679.3) | 970 (968.4-971.5) | 1008.9 (1008-1009.8) |
| UD-Q4_K_S | 64k | 592 (591.6-592.5) | 600.1 (600-600.3) | 875.4 (871.8-879) | 897 (896.8-897.2) |
| UD-Q4_K_S | 128k | 554.1 (550.3-557.9) | 583.1 (582.3-584) | 829.7 (828.5-831) | 848.6 (848.6-848.7) |
| UD-Q6_K_XL | 1k | 590.3 (589.9-590.7) | 612.5 (608.5-616.5) | 882 (881.4-882.6) | 936.2 (928.8-943.6) |
| UD-Q6_K_XL | 64k | 539.5 (538.6-540.3) | 552 (551.7-552.2) | 803.5 (803-804) | 831.9 (831.9-831.9) |
| UD-Q6_K_XL | 128k | 507.9 (507.3-508.5) | 535.7 (535.5-536) | 765.4 (764.7-766) | 784.9 (784.5-785.2) |
| Planar-I8 | 1k | 556 (552.2-559.8) | 575.5 (574.7-576.3) | 787.8 (787.7-787.8) | 824.7 (816.7-832.7) |
| Planar-I8 | 64k | 508.8 (502.6-515) | 524 (519.5-528.5) | 723.3 (721.2-725.3) | 753.2 (752.8-753.5) |
| Planar-I8 | 128k | 479.2 (477.3-481.2) | 504.1 (504-504.2) | 692.5 (691-694) | 712.8 (704.6-720.9) |
| Q8_0 | 1k | 555.1 (554.3-555.9) | 576.5 (576.5-576.5) | 816.9 (812.7-821) | 865 (864.8-865.3) |
| Q8_0 | 64k | 514.9 (512.2-517.7) | 524.5 (520.5-528.5) | 753.4 (753.2-753.6) | 768.7 (768.5-768.8) |
| Q8_0 | 128k | 486 (480.8-491.3) | 512.1 (512-512.2) | 723.5 (723.4-723.6) | 744.3 (737-751.7) |
| UD-Q8_K_XL | 1k | 517 (507.1-526.8) | 548 (544.5-551.5) | 760.2 (759.5-761) | 808.9 (801.4-816.4) |
| UD-Q8_K_XL | 64k | 488.4 (485.9-491) | 500.7 (497.1-504.2) | 596 (593.2-598.9) | 624.1 (623.1-625.1) |
| UD-Q8_K_XL | 128k | 453.1 (446.3-459.9) | 480.3 (480.2-480.4) | 672.5 (667.7-677.4) | 688.2 (688.1-688.3) |

## DeepSeek-V4.1-Flash-1214 on M5 Ultra

DeepSeek-V4.1-Flash-1214 (`UD-Q2_K_XL`) with its `Q8_0` DSpark drafter was
measured through the HTTP SSE API on an Apple M5 Ultra. Every cell lives in
[benchmarks.json](benchmarks.json) under `deepseek_v41_flash_1214_m5_ultra`
and renders through `bench/plot-bench.py mode-matrix`.

| Item | Setting |
|---|---|
| Hardware | Apple M5 Ultra with 256 GB of unified memory (Mac Studio). |
| Builds | gmlx `0.5.13+0ffc75329` (decode, batch) and `+aecb3cf73` (cold prefill), kq `0.6.0+7bbe4cc` (decode, batch) and `+25022e1` (cold prefill), mlx `0.32.5`. |
| Placement | 185.9 GiB GPU-resident weights, 125.9 GiB engram tables offloaded to disk via read-ahead `pread`, 7.4 GiB DSpark drafter. |
| Rounds | Two mirrored rounds (forward arm order in round 0, reversed in round 1), decode batch 8 (DSpark up to 3 concurrent streams). |
| Prompt corpus | Synthetic technical prefix corpus with coding task tails through the chat template, plus five short general prompts, EOS ignored. |
| Sampling | Recommended (temperature 1.0, top-p 0.95) and greedy (temperature 0.0). |
| Cold prefill | Single stream, prompt cache off, no drafter, 512-token warmup, greedy, 16 output tokens. Default plus opt-in A8 and 8192-step arms. |
| Single-stream decode | Warm prefixes at 1k, 64k and 128k (192, 160 and 128 output tokens) plus short general prompts. Plain, default DSpark and opt-in typical-accept. |
| Batched decode | Pre-warmed prefixes at 1k, 64k and 128k, recommended sampling, 256 output tokens per stream. Plain at c=2, 4, 8 and DSpark at c=2, 3. |

The overview chart compares cold prefill, single-stream decode and batched
plain and DSpark decode across 1k, 64k and 128k depths. Opt-in rows
(`KQ_NAX_PREFILL_A8=1`, `GMLX_DS41_PREFILL_STEP=8192` and
`--typical-accept 0.15`) are off by default and labeled directly on the chart.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/deepseek-v41-flash-1214-m5-ultra-overview-dark.svg">
  <img src="assets/perf/deepseek-v41-flash-1214-m5-ultra-overview.svg" alt="DeepSeek-V4.1-Flash-1214 UD-Q2_K_XL on M5 Ultra overview across cold prefill, single-stream decode with opt-in DSpark gains, and batched plain and DSpark decode">
</picture>

### DeepSeek-V4.1-Flash-1214 files

| Role | Size | GGUF file | Source |
|---|--:|---|---|
| Base (`UD-Q2_K_XL`) | 311.8 GiB (185.9 GiB GPU) | `DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00007.gguf` | [HF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) |
| DSpark drafter (`Q8_0`) | 7.4 GiB | `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` | [HF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) |

### DeepSeek-V4.1-Flash-1214 cold prefill

Median cold prefill tokens per second with prompt caching disabled (lowest and
highest sample in parentheses) and median 128k time to first token. Default
BF16 and opt-in A8 used identical prompts of 1,185, 79,672 and 161,333 tokens.
The opt-in A8 plus 8192-step arm used prompts of 82,720 and 167,429 tokens
(prompts below 4,096 tokens do not use 8192-token chunks), which accounts for
its slightly longer 128k wall time despite higher throughput.

| Mode | Flags / env | 1k | 64k | 128k | 128k TTFT |
|---|---|--:|--:|--:|--:|
| Default (BF16) | none (default) | 1633.6 (1633.0-1634.3) | 4379.6 (4361.8-4397.4) | 4336.3 (4335.2-4337.5) | 37.21 s |
| Opt-in A8 | `KQ_NAX_PREFILL_A8=1` | 1691.1 (1689.8-1692.3) | 4648.0 (4633.5-4662.5) | 4590.2 (4585.6-4594.8) | 35.15 s |
| Opt-in A8 + 8k | `KQ_NAX_PREFILL_A8=1`, `GMLX_DS41_PREFILL_STEP=8192` | - | 4747.5 (4744.2-4750.7) | 4727.3 (4722.5-4732.2) | 35.42 s |

### DeepSeek-V4.1-Flash-1214 single-stream decode

Median decode tokens per second on a single stream (lowest and highest sample
in parentheses) across plain decoding, lossless default DSpark and opt-in
DSpark with `--typical-accept 0.15` (relaxed acceptance, off by default).
Recommended sampling (temperature 1.0, top-p 0.95) ran five prompts per round
(n=10), and greedy ran three coding prompts per round at 1k (n=6) and two at
64k and 128k (n=4). On the short general prompts (73-88 input tokens, 192
output tokens, n=10), plain decode reached 67.7 (67.4-67.9) tok/s, default
DSpark reached 102.1 (80.4-113.9) tok/s (mean 1.73 accepted tokens per round)
and opt-in `--typical-accept 0.15` reached 105.2 (92.8-155.6) tok/s (mean 2.09
accepted tokens per round).

| Depth | Plain rec | DSpark default rec | DSpark default greedy | DSpark opt-in rec (`--typical-accept 0.15`) | Opt-in lift (vs plain / default) |
|---|--:|--:|--:|--:|--:|
| 1k (1,080-1,125 tok) | 65.1 (64.8-65.3) | 95.4 (87.4-107.7) | 98.6 (89.7-114.9) | 109.6 (101.9-119.9) | +68.6% / +15.0% |
| 64k (72,560-75,608 tok) | 63.2 (62.9-63.4) | 94.8 (83.3-106.2) | 104.3 (98.9-106.7) | 112.3 (101.3-126.1) | +77.7% / +18.4% |
| 128k (147,109-153,205 tok) | 61.9 (61.6-62.2) | 96.2 (79.5-114.2) | 94.8 (90.6-97.8) | 110.0 (102.9-124.8) | +77.7% / +14.3% |

### DeepSeek-V4.1-Flash-1214 batched decode

Aggregate decode tokens per second across all active streams during full
overlap, using the same settled window `(max(t_first)+0.5s, min(t_last)]` and
1.0 s rolling peak metric as the Qwen4-35B-A3B section above (lowest and
highest round in parentheses).

Plain batched decode (no drafter, temperature 1.0, top-p 0.95, 256 output
tokens per stream):

| Depth | c=2 settled | c=2 peak | c=4 settled | c=4 peak | c=8 settled | c=8 peak |
|---|--:|--:|--:|--:|--:|--:|
| 1k | 96.3 (96.2-96.3) | 100.3 (100.2-100.4) | 144.0 (143.6-144.4) | 153.3 (153.1-153.5) | 218.8 (218.2-219.3) | 233.8 (233.3-234.3) |
| 64k | 88.5 (88.1-88.9) | 92.8 (92.2-93.5) | 128.1 (127.7-128.4) | 136.3 (136.1-136.4) | 186.4 (185.7-187.1) | 200.2 (200.0-200.4) |
| 128k | 83.1 (82.9-83.2) | 87.4 (87.2-87.7) | 115.6 (115.2-116.0) | 124.2 (124.1-124.4) | 158.4 (157.6-159.3) | 176.1 (176.0-176.2) |

Batched DSpark decode (up to 3 concurrent streams, temperature 1.0, top-p
0.95, 256 output tokens per stream). At `c=2` and `c=3`, batched verification
uses narrower draft blocks than single-stream decode, so opt-in
`--typical-accept 0.15` delivers its largest gain at `c=1` and stays close to
lossless default DSpark in multi-stream batches.

| Mode | Depth | Settled | 1.0 s peak | Mean accepted / round |
|---|---|--:|--:|--:|
| c=2 DSpark (default, lossless) | 1k | 102.2 (98.3-106.1) | 121.5 (120.2-122.7) | 1.41 |
| c=2 DSpark (opt-in `--typical-accept 0.15`) | 1k | 96.2 (96.0-96.4) | 106.7 (104.4-109.0) | 1.41 |
| c=3 DSpark (default, lossless) | 1k | 127.7 (125.1-130.3) | 145.4 (141.7-149.0) | 0.72 |
| c=3 DSpark (opt-in `--typical-accept 0.15`) | 1k | 126.8 (126.0-127.5) | 140.7 (137.4-144.0) | 0.74 |
| c=2 DSpark (default, lossless) | 64k | 92.8 (90.3-95.3) | 110.7 (101.0-120.4) | 1.69 |
| c=2 DSpark (opt-in `--typical-accept 0.15`) | 64k | 88.7 (87.8-89.5) | 95.6 (93.2-98.0) | 1.50 |
| c=3 DSpark (default, lossless) | 64k | 112.3 (112.2-112.5) | 120.7 (118.3-123.2) | 0.96 |
| c=3 DSpark (opt-in `--typical-accept 0.15`) | 64k | 111.0 (110.8-111.1) | 116.6 (116.2-117.0) | 0.93 |
| c=2 DSpark (default, lossless) | 128k | 85.9 (85.7-86.1) | 96.4 (94.2-98.5) | 1.77 |
| c=2 DSpark (opt-in `--typical-accept 0.15`) | 128k | 82.3 (81.8-82.8) | 90.8 (90.5-91.0) | 1.82 |
| c=3 DSpark (default, lossless) | 128k | 100.7 (99.4-101.9) | 105.1 (105.0-105.1) | 0.89 |
| c=3 DSpark (opt-in `--typical-accept 0.15`) | 128k | 102.7 (100.8-104.7) | 109.2 (107.1-111.3) | 1.05 |

## Muse-Glimmer-1.5-30B on M5 Ultra

Two quants of Muse-Glimmer-1.5-30B (`NVFP4` and `Q8_0`) with the `Q4_K_M`
DFlash 2 companion drafter were measured through the HTTP SSE API on an Apple
M5 Ultra. Every cell lives in [benchmarks.json](benchmarks.json) under
`muse_glimmer_15_30b_m5_ultra` and renders through
`bench/plot-bench.py mode-matrix`.

| Item | Setting |
|---|---|
| Hardware | Apple M5 Ultra with 256 GB of unified memory (Mac Studio). |
| Builds | gmlx `0.5.13+1a28a8202`, mlx-kquant `0.6.1+ea0ce3f` and mlx `0.32.5`. |
| Rounds | Two mirrored rounds (`NVFP4` then `Q8_0` in round 0, reversed in round 1), decode batch 16 (DFlash 2 up to 4 concurrent streams). |
| Prompt corpus | Multi-turn `ultrachat_200k` histories with `Magicoder-Evol-Instruct-110K` coding turns through the chat template, EOS ignored. |
| Sampling | Recommended (temperature 1.0, top-p 0.95, top-k 64, seed 1234) and greedy (temperature 0.0). |
| Cold prefill | Single stream, `--no-prompt-cache`, no drafter, unique system nonce after a 1k warmup, greedy, 16 output tokens. |
| Single-stream decode | Cold 1k plain (below 2048 window), warm 64k/128k plain (192 tok, n=4) and warm DFlash 2 (256, 192, 160 tok, rec n=10, greedy n=6). |
| Batched decode | Cold 1k for plain (below 2048 window) and warm 64k and 128k, rec sampling. Plain c=8/c=16 (288 tok) and DFlash 2 c=2/c=4 (256 tok). |

The overview chart compares cold prefill, single-stream plain and DFlash 2
decode, batched plain decode at 8 and 16 streams and batched DFlash 2 decode
at 2 and 4 streams across both quants and three context depths.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf/muse-glimmer-15-30b-m5-ultra-overview-dark.svg">
  <img src="assets/perf/muse-glimmer-15-30b-m5-ultra-overview.svg" alt="Muse-Glimmer-1.5-30B NVFP4 vs Q8_0 on M5 Ultra overview across cold prefill, single-stream decode, and batched plain and DFlash 2 decode">
</picture>

### Muse-Glimmer-1.5-30B files

| Role | Size | GGUF file | Source |
|---|--:|---|---|
| Base (`NVFP4`) | 15.2 GiB | `Muse-Glimmer-1.5-30B-NVFP4.gguf` | [HF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) |
| Base (`Q8_0`) | 27.6 GiB | `Muse-Glimmer-1.5-30B-Q8_0.gguf` | [HF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) |
| DFlash 2 drafter (`Q4_K_M`) | 1.8 GiB | `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | [HF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) |

### Muse-Glimmer-1.5-30B cold prefill

Median cold prefill tokens per second with prompt caching disabled (lowest and
highest sample in parentheses) and median 128k time to first token.

| Quant | Size | 1k (1,873-1,874 tok) | 64k (66,261-66,262 tok) | 128k (131,994-131,995 tok) | 128k TTFT |
|---|--:|--:|--:|--:|--:|
| NVFP4 | 15.2 GiB | 1891.9 (1889.9-1893.8) | 1915.4 (1913.9-1917.0) | 1640.6 (1640.5-1640.7) | 80.46 s |
| Q8_0 | 27.6 GiB | 1755.8 (1755.6-1756.1) | 1850.8 (1850.5-1851.0) | 1590.6 (1590.5-1590.6) | 82.99 s |

### Muse-Glimmer-1.5-30B single-stream decode

Median decode tokens per second on a single stream (lowest and highest sample
in parentheses) across plain decoding and the `Q4_K_M` DFlash 2 drafter
(block size 16). Recommended sampling ran five coding prompts per round
(n=10), and greedy ran three distinct coding prompts per round (n=6). On
`Q8_0` plain `c=1`, samples at 64k and 128k spanned wider ranges (17.9-33.5
and 22.2-31.4 tok/s) than at 1k (34.7-35.0 tok/s). On `Q8_0` DFlash 2 at
128k, recommended sampling ranged from 85.0 to 333.4 tok/s across the ten
samples (median 237.4 tok/s).

| Quant | Depth | Plain rec | DFlash 2 rec | DFlash 2 greedy |
|---|---|--:|--:|--:|
| NVFP4 | 1k | 58.0 (57.5-58.5) | 166.9 (125.7-293.0) | 178.3 (141.4-229.7) |
| NVFP4 | 64k | 54.9 (54.9-55.0) | 175.0 (130.5-247.7) | 142.8 (140.5-333.9) |
| NVFP4 | 128k | 52.0 (52.0-52.1) | 166.9 (80.1-216.8) | 179.0 (112.5-414.2) |
| Q8_0 | 1k | 34.8 (34.7-35.0) | 90.1 (73.4-153.8) | 125.3 (98.4-197.3) |
| Q8_0 | 64k | 25.9 (17.9-33.5) | 101.7 (80.0-172.7) | 126.2 (113.1-213.9) |
| Q8_0 | 128k | 29.3 (22.2-31.4) | 237.4 (85.0-333.4) | 109.3 (87.9-304.5) |

### Muse-Glimmer-1.5-30B batched decode

Aggregate decode tokens per second across all active streams during full
overlap, using the settled window `(max(t_first)+0.5s, min(t_last)]` and
1.0 s rolling peak metric (lowest and highest round in parentheses).

Plain batched decode (no drafter, temperature 1.0, top-p 0.95, top-k 64, 288
output tokens per stream):

| Quant | Depth | c=8 settled | c=8 peak | c=16 settled | c=16 peak |
|---|---|--:|--:|--:|--:|
| NVFP4 | 1k | 367.2 (366.3-368.2) | 396.1 (396.1-396.1) | 640.4 (639.5-641.4) | 735.7 (727.6-743.8) |
| NVFP4 | 64k | 286.9 (286.7-287.1) | 299.1 (299.1-299.1) | 438.2 (438.2-438.3) | 469.0 (469.0-469.0) |
| NVFP4 | 128k | 227.2 (226.8-227.5) | 242.5 (242.5-242.5) | 313.8 (313.0-314.6) | 339.6 (339.6-339.7) |
| Q8_0 | 1k | 236.4 (236.3-236.4) | 250.6 (250.6-250.6) | 437.5 (436.8-438.2) | 485.1 (485.1-485.1) |
| Q8_0 | 64k | 201.1 (200.8-201.4) | 210.2 (210.2-210.3) | 331.5 (331.2-331.9) | 355.8 (355.7-355.8) |
| Q8_0 | 128k | 170.2 (169.6-170.8) | 181.9 (177.9-185.9) | 255.2 (255.0-255.4) | 274.9 (274.9-274.9) |

Batched DFlash 2 decode (`Q4_K_M` drafter, temperature 1.0, top-p 0.95,
top-k 64, 256 output tokens per stream). The width-cap probe parks batched
speculation to plain decode when a batch is slower than plain decode:

| Quant | Depth | c=2 settled | c=2 peak | c=4 settled | c=4 peak |
|---|---|--:|--:|--:|--:|
| NVFP4 | 1k | 152.4 (148.6-156.2) | 183.2 (181.1-185.2) | 299.5 (293.3-305.7) | 331.4 (326.9-335.9) |
| NVFP4 | 64k | 153.7 (153.5-153.9) | 221.6 (220.6-222.6) | 276.1 (276.0-276.3) | 312.7 (298.5-326.9) |
| NVFP4 | 128k | 142.6 (142.6-142.7) | 201.4 (201.4-201.4) | 240.9 (233.3-248.5) | 290.4 (272.2-308.6) |
| Q8_0 | 1k | 109.7 (108.6-110.8) | 138.6 (135.6-141.7) | 205.9 (204.8-207.1) | 250.4 (249.9-250.9) |
| Q8_0 | 64k | 115.1 (112.8-117.4) | 163.9 (160.9-167.0) | 214.9 (211.9-217.9) | 275.2 (274.2-276.2) |
| Q8_0 | 128k | 109.0 (108.8-109.1) | 154.8 (154.8-154.8) | 202.9 (201.7-204.2) | 253.5 (249.9-257.0) |

## Image generation

Image generation times on the M5 Max listed under
[Methodology](#methodology). Each model ran at 1024x1024 with seed 42,
cfg 1, euler and its default step count, over three rounds. The tables give
the median of rounds 2 and 3. Seconds per step leave out the first step.
Seconds per image cover the prompt encode, the steps and the VAE decode,
without the model load.

| Model | Weights | Steps | Seconds per step | Seconds per image |
|---|---|--:|--:|--:|
| Z-Image-Turbo | `z-image-turbo-Q4_K_M.gguf` | 8 | 1.48 | 12.2 |
| Z-Image-Turbo | `z-image-turbo-Q8_0.gguf` | 8 | 1.50 | 12.4 |
| Qwen-Image 2.1 Turbo | `Qwen-Image-2.1-Turbo-AD-Q4_K.gguf` | 8 | 1.76 | 14.7 |
| Qwen-Image 2.1 | `qwen-image-2.1-Q4_K_M.gguf` | 40 | 1.66 | 66.5 |
| Krea 2 Turbo | `Krea-2-Turbo-Q4_K_M.gguf` | 8 | 2.89 | 23.4 |

### MiniMax-H3-Image pruned, 6 steps

MiniMax-H3-Image (`minimax_h3_image_pruned-UD-Q4_K_XL.gguf`) ran at
1024x1024 and 4096x4096 with the Qwen3-VL-32B-Instruct Q4_K_M text
encoder. At 1024x1024 each round timed two images after warmup. At
4096x4096 each round timed one image after warmup. Speedup is relative to
`--int8 off`.

At 1024x1024:

| Setting | Seconds per step | Seconds per image | Speedup per step | Speedup per image |
|---|--:|--:|--:|--:|
| `--int8 off` | 1.19 | 7.5 | 1.00x | 1.00x |
| `--int8 attention` | 1.19 | 7.5 | 1.00x | 1.00x |
| `--int8 linears` | 0.68 | 4.5 | 1.75x | 1.67x |
| `--int8 all` | 0.68 | 4.6 | 1.74x | 1.66x |

At 4096x4096:

| Setting | Seconds per step | Seconds per image | Speedup per step | Speedup per image |
|---|--:|--:|--:|--:|
| `--int8 off` | 30.60 | 188.0 | 1.00x | 1.00x |
| `--int8 attention` | 28.39 | 175.0 | 1.08x | 1.07x |
| `--int8 linears` | 24.71 | 152.9 | 1.24x | 1.23x |
| `--int8 all` | 22.51 | 139.8 | 1.36x | 1.35x |

## Serving measurements

These measurements back the performance pages' guidance. Unless a
row names another machine, they come from the M5 Max listed under
[Methodology](#methodology).

| Measurement | Result |
|---|---|
| Uniform against mixed quant | A uniform Q6_K decoded 64% faster than the mixed UD build on the dense Qwen3.6-27B, and 15% faster on the MoE Qwen3.6-35B-A3B, with equal or better output. |
| Batched decoding | Three streams on Qwen3.6-35B-A3B Q6_K gave 1.3x to 1.7x the total throughput of one, falling as the context grew. |
| Admission pacing | A client arriving at 14K tokens left the running stream 4% of its decode speed under strict alternation, and 80% with pacing. |
| Shared-prompt cascade | Four streams on a 12K-token system prompt decoded about 1.4x faster in total. |
| Sparse attention | On Llama-3.1-8B Q6_K at 32K, decoding ran 1.4x faster for one stream and 1.8x in total for three, with Q6-level divergence. |
| Stochastic acceptance | Acceptance rose by a few points on a Q6 dense model and by about 14 points on a low-bit MoE quant. |
| DFlash 2 drafter | On Qwen3.8-27B at Q6, the drafter about tripled decoding speed over plain decoding, and was about 1.5x the native head. |
| Thermal behavior | A 14-inch M5 Max ran about twenty minutes of streamed MoE decoding before settling about 20% lower. The 16-inch model holds its boost clocks longer. |

## KV cache fidelity

The fidelity measure is the teacher-forced logit KL divergence against an
fp16 cache on wikitext, from `scripts/kld_harness.py`. One leg scores the
chunked prefill logits, and the other scores decoding token by token from
the full prefill depth. KL divergence is in nats, and lower is better. The
median is the typical position. The decode p99 is the worst hundredth,
where a quantizer's outliers show, and top-1 is the share of
generated positions whose most likely token matches the fp16 cache.

<!-- kld-tables -->
### Qwen3.5-9B Q4_K_M at 16K

The model has a head dimension of 256, and 7 of its 32 layers quantize.

| Cache | Prefill median | Decode median | Decode p99 | Decode top-1 |
|---|---|---|---|---|
| affine 2 | 0.02778 | 0.02745 | 0.5596 | 89.0% |
| kvarn 2 | 0.01503 | 0.00612 | 0.2301 | 94.7% |
| affine 3 | 0.00648 | 0.00606 | 0.1057 | 94.3% |
| kvarn 3 | 0.00291 | 0.00139 | 0.0313 | 97.4% |
| affine 4 | 0.00190 | 0.00183 | 0.0276 | 96.9% |
| kvarn 4 | 0.00117 | 0.00060 | 0.0071 | 98.3% |
| kvarn 5 | 0.00055 | 0.00029 | 0.0042 | 98.2% |
| kvarn k6 v5 | 0.00046 | 0.00028 | 0.0039 | 98.6% |
| affine 6 | 0.00046 | 0.00038 | 0.0045 | 98.7% |
| kvarn 6 | 0.00036 | 0.00027 | 0.0036 | 98.7% |
| affine 8 | 0.00029 | 0.00020 | 0.0027 | 98.7% |
| kvarn 8 | 0.00027 | 0.00020 | 0.0030 | 99.2% |

### Qwen3.8-27B Q6_K_XL at 16K

The model has a head dimension of 256, and 15 of its 65 layers quantize.

| Cache | Prefill median | Decode median | Decode p99 | Decode top-1 |
|---|---|---|---|---|
| affine 2 | 0.01975 | 0.02314 | 0.4697 | 90.3% |
| kvarn 2 | 0.01009 | 0.00491 | 0.1280 | 95.1% |
| affine 3 | 0.00383 | 0.00419 | 0.1034 | 96.1% |
| kvarn 3 | 0.00212 | 0.00113 | 0.0318 | 97.3% |
| affine 4 | 0.00138 | 0.00136 | 0.0268 | 97.5% |
| kvarn 4 | 0.00084 | 0.00045 | 0.0078 | 97.4% |
| kvarn 5 | 0.00041 | 0.00025 | 0.0039 | 98.4% |
| kvarn k6 v5 | 0.00034 | 0.00019 | 0.0039 | 98.5% |
| affine 6 | 0.00033 | 0.00030 | 0.0055 | 98.7% |
| kvarn 6 | 0.00027 | 0.00019 | 0.0030 | 98.8% |
| affine 8 | 0.00023 | 0.00019 | 0.0032 | 98.7% |
| kvarn 8 | 0.00021 | 0.00015 | 0.0037 | 98.9% |

### Qwen3.8-27B Q6_K_XL at 32K

This run uses the same model and layers at twice the context.

| Cache | Prefill median | Decode median | Decode p99 | Decode top-1 |
|---|---|---|---|---|
| affine 4 | 0.00162 | 0.00205 | 0.0176 | 97.6% |
| kvarn 4 | 0.00104 | 0.00070 | 0.0068 | 98.1% |
| affine 6 | 0.00039 | 0.00049 | 0.0037 | 98.5% |
| kvarn 6 | 0.00033 | 0.00032 | 0.0027 | 99.4% |
| affine 8 | 0.00027 | 0.00030 | 0.0038 | 98.8% |
| kvarn 8 | 0.00026 | 0.00028 | 0.0026 | 99.0% |

### Nemotron-3.5-Lightning-30B-A3B at 16K

This Mamba2 hybrid has a head dimension of 128.

| Cache | Prefill median | Decode median | Decode p99 | Decode top-1 |
|---|---|---|---|---|
| kvarn 4 | 0.00270 | 0.00163 | 0.0508 | 98.1% |
| kvarn 6 | 0.00125 | 0.00103 | 0.0266 | 98.8% |
| affine 8 | 0.00123 | 0.00094 | 0.0335 | 98.2% |
| kvarn 8 | 0.00111 | 0.00095 | 0.0298 | 98.6% |
<!-- /kld-tables -->

### Reading the tables

The kvarn cache beats the affine cache of the same width on both legs at
every width below 8, by 3 to 5x on the decode median at 2 to 4 bits, and
the two converge at 8. At 6 bits, kvarn sits between affine 6 and affine 8
on the 9B model and matches affine 8 on the 27B model, in three quarters
of the memory of affine 8. At 32K, its decode median can trail affine 8
by a few percent while its p99 and top-1 stay ahead. The split width
k6 v5 keeps kvarn 6's decode median, and its p99 and top-1 are at
least as good as kvarn 5's.

When two caches differ by a few percent on one measure, prefer the one
with the lower p99 and the higher top-1. Top-1 is closest to what a greedy
or low-temperature user sees. The median measures how far the whole
next-token distribution moved, which is what sampling draws from. The p99
bounds the outliers, which matter because one badly wrong position can
change a reasoning chain or a tool call, and a long generation feeds its
errors back in. The corpus is wikitext under teacher forcing, so these
tables rank caches against each other and do not predict a task score.

TurboQuant, mlx-vlm's scheme
([arXiv:2504.19874](https://arxiv.org/abs/2504.19874)), was measured on
the same models and legs. It was ahead of affine at 2 and 3 bits, level
at 4 and behind at 6 and 8. It trailed kvarn at each width on all
measures.

Speed was measured on Qwen3-0.6B Q8 with 27 of 28 layers quantized, a
dense model whose decoding is limited by the KV read. At 16K, kvarn 6
decoded at 0.81x fp16 and 0.69x affine 8, and at 32K at 0.98x and 0.75x.
Prefill stayed within 10% of both. On [GDN](glossary.md#gdn) hybrids and
gemma-4, all three caches ran within the spread between runs.
