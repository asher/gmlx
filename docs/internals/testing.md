# Testing

The test suite has three tiers, ordered by what they need to run. Use the
interpreter that has gmlx and mlx-kquant installed for all of them, with the
test plugins from `pip install --group test`.

| Tier | Needs | Command |
|------|-------|---------|
| CPU logic | It needs nothing beyond Python. | `pytest -n 8` |
| GGUF-gated integration | It needs real GGUFs on disk. | `KQUANT_TEST_GGUF_DIR=<dir> pytest` |
| Server end-to-end | It needs GGUFs and the GPU. | Run the harnesses under `tests/e2e/`. |

A pull request also needs a GPU gate run on a Mac, which
[CI and the GPU gate](ci.md) explains.

## CPU logic tests

The CPU tier runs on synthetic inputs, with no model loaded and no GPU
kernel dispatched, so it runs anywhere, including CI. It reaches every
subsystem, from the loader's remap tables and config synthesis to the
server patches and the chat client. The doc tests under
`tests/test_docs_*.py` belong to this tier as well.

```sh
pytest -n 8                  # whole suite on 8 workers, GGUF-gated tests skip
pytest tests/test_config.py  # one module
```

While you work, run only the tests your change can break:

```sh
python scripts/affected_tests.py --run        # changes since main, committed or not
python scripts/affected_tests.py              # list them instead
```

It picks the tests that ran the changed code in the last full gate run,
plus the tests that import it. A changed test file, conftest or doc picks
its own tests.

Set `KQUANT_FORCE_CPU=1` on a machine with no usable Metal GPU to keep the
few tests that use array ops off the GPU path.

To compare CPU logits with GPU or float logits, also set `KQ_CPU_NEON=0`.
On the CPU, mlx-kquant rounds activations to int8 for a matmul of a few
rows, which moves decode logits more than the GPU's rounding does.

The docs style and link check, `scripts/check-docs.py`, is not collected
by pytest. CI runs it as a separate step, so run it yourself after editing
a doc. It also fails when a page directly under `docs/` is not linked from
the [documentation home](../README.md), so a new top-level page needs a
link there.

## Tests that pass in CI

CI runs the CPU tier on a small macOS runner, not on a developer's Mac. Every
test sees that runner by default, a Mac VM of 7.5 GB with a virtual GPU, so a
test that would fail in CI fails on your machine first.

A unit test that needs more memory declares the Mac it assumes:

```python
pytestmark = pytest.mark.host_gb(16)  # a 16 GB Mac, as most users run
```

Derive expected numbers from that machine (`host_box.mac(16)`), never from a
120 or 128 GB literal. A test that scripts every memory counter it reads,
as the governor rig does, needs no machine at all.

| CI differs in | So a test |
|---------------|-----------|
| About 7.5 GB of memory and a virtual GPU | Never reads this Mac's memory, chip or kernel counters unless it runs on model files from this Mac. A unit test that needs more declares `host_gb`. |
| Python 3.11 to 3.14, tests spread over parallel workers | Passes on each version, alone or beside any other test, in any order. |
| A slower, shared machine | Waits on an event, a pipe or a hook, never on a sleep, and asserts no upper bound on elapsed time. |
| Only the `all` extras, so no OpenCV | That needs an optional package skips without it, with `pytest.importorskip`. |
| The newest release of every dependency | Handles a dependency's behavior change in gmlx code, and covers both versions. |

To run the suite as CI does, in a fresh venv:

```sh
pip install --upgrade pip    # --group needs pip 25.1 or newer
pip install -U -e ".[all]" && pip install --group test
KQUANT_FORCE_CPU=1 pytest -n auto -m "not nightly"
```

A test on model files from this Mac never runs in CI, so it sees this Mac,
live, as its models load and free. That holds for a test marked
`integration`, a test that fetches a gate fixture or a fixture that
depends on one, and a test that calls a gate helper. A gate fixture, such
as `gguf_dir`, carries `@host_box.gate` under `@pytest.fixture`. A gate
helper, such as `image_dir()`, calls `host_box.real_files()` once the files
it needs are there. A new gate does one or the other. Above
`@pytest.fixture`, `@host_box.gate` marks nothing, and the fixture's tests
stay on the runner.

A `host_gb` on the module is for its unit rows, and a test on model files
in that module still sees this Mac. A `host_gb` on such a test or its class
fails the test. Keep rows that read no files out of a module marked
`integration`, or they see this Mac too.

`GMLX_TEST_HOST_RAM_GB` changes the size of the default runner.
`GMLX_TEST_REAL_HOST=1` turns the simulation off, so a run sees the real
host. A test that needs the real GPU checks it with
`helpers._real_apple_gpu()`, which reads the real device.

## Write a test

Every pull request runs the whole suite, so each test adds to every
contributor's wait. Keep a test small and in this process:

- Test one behavior per test. Parametrize only over inputs that take
  different code paths.
- Run in this process, with fakes for programs and services. A subprocess,
  a child interpreter or a real wait needs a comment that says why.
- Write a fake program once per session and link it into each test's
  folder. macOS checks each new program file with Apple's servers the first
  time it runs, which can take seconds.
- Add a model or image family as rows of the shared tables, not as new
  files per aspect.
- Assert the text of a message only when users search for that message.
- Never sleep to let another thread or process get somewhere, and never
  assert that elapsed time stays under a bound. Wait on an event, a pipe,
  an injected clock or a hook.

The lint job enforces the last rule with `scripts/check-test-timing.py`. A
function that stands in for a hung service, or bounds a hang guard, can
keep its sleep: list it in `scripts/test_timing_allowlist.txt` with the
reason.

Mark a costly test that rarely breaks as [nightly](ci.md#nightly-tests).

M5-class GPUs multiply float32 matrices at TF32 precision, which keeps 10
of the 23 mantissa bits. A test that compares float32 output with a
float32 reference at a tight tolerance passes on an M3 and fails on an M5.
Decorate it with `@f32_exact` from `tests/f32_exact.py`. On a GPU with
TF32 it reruns in a child process with `MLX_ENABLE_TF32=0`; elsewhere it
runs in place.

To find tests whose coverage a neighbour already has:

```sh
python scripts/redundant_tests.py tests/image
```

It reads the coverage of the last `gate.py run --full`. A listed test is a
candidate only: two tests with the same coverage can assert different
things.

## Process state between tests

Each test hands the process back as it found it. `tests/process_state.py`
captures the environment, the MLX default device and streams, the memory,
cache and wired limits, the RNG key, the command buffer caps (the global
caps, and the test thread's own) and the Python-side copies of those
settings as the first function-scoped fixture of a test sets up, and puts
them back after the last one tears down. What a class-, module- or
session-scoped fixture changes stays for the tests that share it.

The last test of a run, `test_the_run_ends_on_production_numerics` in
`tests/test_process_state.py`, checks that the run ends on the session's
settings. It also fails when a test set a `KQ_*` key that mlx-kquant
reads once per process, since that test decided the key for the rest of
the run. Run such a test in a child process.

Set `GMLX_TEST_STATE_REPORT=1` to list, at the end of the run, each test
whose changes the restore undid and the fields it put back:

```sh
GMLX_TEST_STATE_REPORT=1 pytest tests/serve
```

## GGUF-gated integration tests

The GGUF-gated tests check numerical correctness against real weights and
stay skipped until `KQUANT_TEST_GGUF_DIR` points at a folder of GGUFs.
Each test selects a model by architecture from the GGUF header, and any
architecture you do not have skips, so one small model is enough to
exercise a path. The Qwen-Image 2.1 rows find their DiT by its tensor
names instead, as the loader does, because the GGUFs of
`unsloth/Qwen-Image-2.1-GGUF` carry no metadata keys at all. The `gmlx kld`
parity rows and the assistant prefill rows find their files by name and
size, because they compare with a fixture that llama.cpp recorded on those
exact files. The prefill rows and the embedding adapter rows find them
through `tests/llama_fixture.py`, which also checks the sha256 of each file
of at most 512 MiB.

| Module | Extra gate | What it checks |
|--------|------------|----------------|
| `tests/gen/test_batch_parity.py` | None | A batch of one matches single-stream decode, and a ragged batch diverges from it only at exact logit ties. |
| `tests/gen/test_long_context.py` | None | A long decode keeps its ids in range, its logprobs finite and its output free of single-token collapse. |
| `tests/gen/test_long_context.py::test_long_prefill_parity` | `KQUANT_LLAMACPP_BIN` | Long-prefill greedy output agrees with llama.cpp. |
| `tests/gen/test_kld_llama_parity.py` | `Qwen3.5-9B-Q4_K_M.gguf` and `Qwen3.5-9B-BF16.gguf` of the fixture's sizes | `gmlx kld` of Q4_K_M against BF16, and of Q4_K_M with a checked-in adapter against bare Q4_K_M, match llama-perplexity. The text tokenizes to its ids. |
| `tests/load/test_fused_moe_adapter_gguf.py` | The Flash-Next row needs the three `Qwen3.8-Flash-Next-UD-IQ4_XS` shards of the catalog size. | A minted expert adapter keeps base steps fused and bit-exact, matches the unfused block when on, and reaches qwen35moe MTP verify. |
| `tests/gen/test_serve_logprobs_gguf.py` | None | A lone serve row with a repetition penalty reports the f32 log_softmax of a plain step-by-step forward. |
| `tests/gen/test_budget_message_gguf.py` | None | On the serve plain path, a thinking budget of 8 with a message forces the message and the end marker right after the budget. |
| `tests/spec/test_full_prompt_prefill.py` | `KQUANT_TEST_MTP_GGUF` | The MTP serve path handles prefill, the prompt cache, batching, injection and the thinking-budget message. |
| `tests/image/test_image_check3.py` | `GMLX_IMAGE_FIXTURES` | A Z-Image-Turbo step matches the oracle at 512x512 per block and per attention and FFN output, teacher-forced and free running, and in velocity at 512 and 1024. |
| `tests/image/test_image_check3_qwen.py` | `GMLX_IMAGE_FIXTURES` | A Qwen-Image 2.1 step matches the oracle per block at 512x512 and in velocity at 1024, and each op of a block its stock op. |
| `tests/image/test_image_qwen_real.py` | None | A Qwen-Image 2.1 DiT GGUF has the committed header, loads with each tensor as bytes of the file, and a small cached step is finite with and without a reference. |
| `tests/image/test_image_load_real.py` | None | A Z-Image DiT GGUF loads with its variant from the identity hash, one `KQuantLinear` per quantized matrix and fp32 embedders, and a small step stays finite. |
| `tests/image/test_image_text_encoder_real.py` | None | A Qwen3-4B GGUF passes the Z-Image encoder checks, its last-layer tap equals the copied mlx-lm forward before the final norm, and release drops the model. |
| `tests/image/test_image_check2.py` | `GMLX_IMAGE_FIXTURES` | The Z-Image encoder tap has the oracle's token ids and stays within its calibrated relative L2 and per-token cosine. |
| `tests/image/test_image_vae_real.py` | `GMLX_TEST_IMAGE_DIR` in place of `KQUANT_TEST_GGUF_DIR` | The official Z-Image VAE safetensors and a GGUF packed from it load to the same weights bit for bit. |
| `tests/image/test_image_check5.py` | `GMLX_TEST_IMAGE_DIR` and `GMLX_IMAGE_FIXTURES` in place of `KQUANT_TEST_GGUF_DIR` | On the default conv path the FLUX.1 VAE stays within the oracle's tolerances, fp32 with TF32 off in a child process, tiled passes included. |
| `tests/image/test_image_qwen_vae_real.py` | `GMLX_TEST_IMAGE_DIR` in place of `KQUANT_TEST_GGUF_DIR` | The official Qwen-Image 2.1 VAE safetensors has the committed header and sha256, and a GGUF packed from it keeps F32 and loads to the same weights bit for bit. |
| `tests/image/test_image_check5_qwen.py` | `GMLX_TEST_IMAGE_DIR`, `GMLX_IMAGE_FIXTURES` and a committed `check5_qwen_image21_vae` manifest, in place of `KQUANT_TEST_GGUF_DIR` | The official Qwen-Image 2.1 VAE holds the oracle's tolerances in guarded passes, whole up to 1024 pixels and in tiles. Its tiny tests run in the CPU tier. |
| `tests/image/test_image_cli_real.py` | `GMLX_TEST_IMAGE_DIR` | `gmlx image generate` writes the latents that `sample` returns for the noise of the same seed, bit for bit. |
| `tests/image/test_image_check6.py` | `GMLX_TEST_IMAGE_DIR` and `GMLX_IMAGE_FIXTURES` | A whole Z-Image-Turbo run from the oracle's noise stays within the PSNR gate of the oracle's fp32 image. |
| `tests/image/test_image_check7.py` | `GMLX_IMAGE_FIXTURES` | A Z-Image-Turbo step at 512x512 under a live LoRA matches the oracle on merged weights block by block and in velocity. The base and each wrong table fail. |
| `tests/image/test_image_check7_community.py` | `GMLX_TEST_LORA_DIR` and `GMLX_IMAGE_FIXTURES` | Public Z-Image-Turbo LoRA files load with every key matched, give the float64 delta, and pass the step against the merged oracle block by block. |
| `tests/image/test_image_check6_qwen.py` | `GMLX_IMAGE_FIXTURES` | A whole Qwen-Image 2.1 run from the oracle's conditioning and noise ends within the gate of the oracle's fp32 latents, on its schedule. |
| `tests/image/test_image_check7_qwen.py` | `GMLX_IMAGE_FIXTURES` | A Qwen-Image 2.1 step at 512x512 under one live LoRA or two matches the oracle on merged weights, and each leaf its exact product. Wrong tables fail. |
| `tests/models/test_nemotron_transcribe_speech.py` | `GMLX_TEST_NEMOTRON_TRANSCRIBE` and `GMLX_SPEECH_FIXTURES` in place of `KQUANT_TEST_GGUF_DIR` | The Nemotron 3.5 Transcribe encoder holds the transformers oracle's tolerances on three clips. Its tiny tests run in the CPU tier. |
| `tests/load/test_embedding_lora_parity.py` | `stories15M_MOE-F16.gguf` of the fixture's size | Under the checked-in token embedding adapter, the greedy ids and the shift of each top-k logprob match the llama-server fixture at strengths 0, 1 and 1.5. |
| `tests/load/test_embedding_lora_memory.py` | `Qwen3.5-9B-Q4_K_M.gguf` | A 32k token prompt embedded under a rank-16 embedding adapter peaks within one extra prompt-sized array of the bare lookup. |
| `tests/serve/test_prefill_logp.py` | `Qwen3.5-9B-Q4_K_M.gguf` or `gemma-4-12B-it-Q6_K.gguf` of the fixture's sizes | A prompt that continues k generated tokens tokenizes to the generation prompt and those ids, and scores the next token near decode, with and without an adapter. |
| `tests/serve/test_structured_output_gguf.py` | `gemma-4-12B-it-Q6_K.gguf`, `Qwen3.5-9B-Q4_K_M.gguf`, `SmolLM2-135M-Instruct-Q8_0.gguf`, `Qwen3-0.6B-Q8_0.gguf` or `gpt-oss-20b-MXFP4.gguf` | Through `gmlx serve`, a JSON schema reply parses to the schema with thinking off, on its default and on with a budget. |
| `tests/serve/test_think_marker_vocab_gguf.py` | None | The synthetic vocabs of the think-marker matrix give the gate's first step and the marker splits of the real vocabs. Reads GGUF headers only. |
| `tests/serve/test_serve_apc_engagement.py` | `GMLX_TEST_BIG_GGUFS=1` adds the multi-GB rows. | One model per cache-shape family runs through the server's load path and batch engine, and its own tier counters move. |
| `tests/models/test_qwen3vl_integration.py` | None | A Qwen3-VL pair loads with every tensor used, the text model and the pair agree before the final norm, and prompt layout and image features match llama.cpp. |
| `tests/models/test_embedders_reference.py` | `GMLX_TEST_MLX_DIR` runs the safetensors rows. | The embeddings encoders, the EmbeddingGemma GGUF among them, match reference vectors recorded with mlx-embeddings, on single texts and on a padded batch. |

```sh
gmlx pull hf:unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf --to ~/models/qwen3-0.6b
KQUANT_TEST_GGUF_DIR=~/models pytest tests/gen/test_batch_parity.py -k qwen3
```

`-k <arch>` restricts a run to one architecture, and `-m integration` runs
only the tests marked `integration`. `KQUANT_LONGCTX_TOKENS` shortens the
long-context tests for a smoke run. `KQUANT_LLAMACPP_BIN` must name
`llama-completion`, because the interactive `llama-cli` cannot run the
comparison.

`GMLX_TEST_MLX_DIR` names a folder that holds the mlx-community encoder
checkpoints the embeddings test compares, such as
`mlx-community__embeddinggemma-300m-8bit`, each under its repository name
with or without the `mlx-community__` prefix. A checkpoint that is not
there skips.

Before a release, run `tests/serve/test_serve_apc_engagement.py` with
the big rows enabled. CI has no GGUFs, so this test and the server end-to-end harnesses are the
only checks that a real model engages its cache tier.

## Image oracle fixtures

The image parity checks compare gmlx with an oracle: diffusers loading the
same GGUF file and computing on the CPU. The oracle runs in its own Python
environment, which holds torch, diffusers at the revision the scripts
name, transformers, gguf, safetensors and numpy, and never gmlx or mlx.
The oracle scripts live in `scripts/image_oracle/`, and `run.py` starts
each one in that environment as a separate process.

```sh
export GMLX_IMAGE_FIXTURES=~/image-fixtures
python scripts/image_oracle/run.py --python ~/oracle-env/bin/python \
    probe_load.py --dit z-image-turbo-Q4_K_M.gguf --config ~/Z-Image-Turbo
```

The runner refuses an interpreter that can import gmlx or mlx. It runs
the script with `HF_HUB_OFFLINE=1`, without `PYTHONPATH`, and with
`GMLX_IMAGE_FIXTURES` set, so an oracle run reads only local files.

| Name | Read by | Meaning |
|------|---------|---------|
| `GMLX_IMAGE_FIXTURES` | `scripts/image_oracle/` and the image parity tests | The directory of oracle fixtures. A test that reads a fixture skips while it is unset. |
| `GMLX_TEST_IMAGE_DIR` | The image integration tests | A directory of image model files other than text GGUFs, such as a VAE's safetensors. A test that needs one skips while it is unset. |
| `GMLX_TEST_LORA_DIR` | `tests/image/test_image_check7_community.py` | A directory of the public LoRA files the check 7 manifest names, found by file name and checked by sha256. The tests skip while it is unset. |

An oracle script writes each fixture to that directory as a `.npz` of
arrays and a `.manifest.json`. The manifest records the oracle's package
versions and revisions, the model files with their sizes and sha256, the
prompts, noise seeds and sigmas, the shape, dtype and sha256 of every
array, the oracle's own measurements and the tolerances. `manifest.json`
in the same directory indexes the fixtures. Fixtures stay outside the
repository. The repository keeps a copy of each manifest that a test
reads, under `tests/fixtures/image/oracle/`, and the test refuses a
fixture whose arrays differ from that copy. A fixture of at most a few
hundred KiB, such as the check 4 sigma tables and the tiny VAEs of check
5 for Qwen-Image 2.1, keeps its `.npz` beside the manifest, so its test
runs in the CPU tier.

The oracle runs each check in float32 and in bfloat16. A tolerance is
twice the gap between those two runs, and the manifest records the gap
beside the tolerance. The velocity also has a cosine floor of
`1 - 4(1 - c)`, where c is the oracle's own cosine between the two runs.
Cosine distance grows with the square of the angle, so the floor bounds
the angle at twice the oracle's own, as the tolerance bounds the
relative L2.
A late block adds a few percent to its output, so an error in the
block's own computation hides under the bfloat16 rounding of its output.
Each block therefore also has two branch rows, the outputs of its
attention and feed-forward modules. An update row, output minus input,
would inherit the residual stream's bfloat16 rounding and hide the same
error.

Checks 3 and 7 read one denoise step through three gates, which
`tests/image/block_gates.py` holds for both. The exact gate proves the
structure: the model in the oracle's float32 arithmetic, with exact
float32 products, every K-quant product on its dequantized weight and the
stock ops, matches the oracle on every row and branch row at `5e-5`, and
each listed wrong model or wrong adapter table fails it. A kernel route
left in force fails it too. Check 7 also runs it with
`GMLX_IMAGE_LORA_PLACEMENT=split`, where a K-quant product runs once per
output band past its module's call. The product gate proves the result
of the path a request takes: the block rows, the free-running blocks and
the velocity are within the manifest's tolerances, each twice the
oracle's own bfloat16 against float32 gap at that point. A kernel route
of `gmlx.image.ops.kq_routes` rounds at other points than the oracle's
bfloat16 run, so on a build with routes the block rows and the
free-running blocks are read on the stock ops and the velocity on the
routes. The site gate proves the arithmetic of each op on the path a
request takes: the output of every op between a block's input and its
output is within a relative L2 of `2 n u` of the stock op in float32 on
the same input, where `u = 2^-8` is one bfloat16 rounding and `n` counts
the roundings to bfloat16 on the path the site ran. On the stock ops that
is the outputs the ops write in bfloat16. A site on a kernel is held to
the kernel's own count, 1 for the q and k norm with RoPE, 4 for the
feed-forward gate product and 3 for a layer with its LoRA delta on the
low-rank op, and not to the count of the ops it replaces. The stock ops
of a layer under a delta are three sites, and the addmm of one rounding
among them sees a strength a tenth off that the one site of the op does
not; the exact gate and the route's own tests hold the strength.
A relative L2 over all rows does not see a fault in one row of a few
thousand, so a site on a kernel is also held to the same gate on every
row of its output, and the q and k site on every head of every row. MLX
reads `MLX_ENABLE_TF32` once per process, so the exact and the site
tests rerun themselves in a child process with `MLX_ENABLE_TF32=0`, the
exact tests with the image ops on the stock path and the site tests on
the kernel routes the build has.
The oracle dequantizes GGUF blocks in float32
arithmetic, as ggml does. Stock diffusers keeps the block scales in
float16, which moves K-quant weights by about 8e-4 in relative L2, and
`probe_load.py` reports that gap for each codec. In the bfloat16 run each
linear layer multiplies the bfloat16 operands in a float32 GEMM and rounds
the result once to bfloat16, because torch's CPU bfloat16 GEMM is too slow
for a DiT. The manifest records both modes.

`check3_z_image.py --self-test` writes a tiny random Z-Image model and its
fixture. With only `GMLX_IMAGE_FIXTURES` set, `tests/image/test_image_check3.py`
checks the gmlx forward against that fixture on the CPU in float32. Its free
run takes the oracle's timestep embedding, because torch's float32 `exp`
rounds some sinusoid frequencies one ulp away from numpy's, and the random
tiny blocks amplify that gap to about 1e-5. The `t_embedder` row still
compares gmlx's own embedding with the oracle's.

`check3_qwen_image21.py --self-test` writes a tiny Qwen-Image 2.1 model
in GGUF tensor names, loads it back through diffusers' single-file path
and runs one conditioning through three calls: the joint forward of the
whole sequence, the extract call that keeps each block's K and V of the
prefix, and the cached decode of the target rows at another sigma. It
writes four fixtures small enough to commit beside their manifests: a
text prefix, one reference image, two reference images with every block
row, and the token layouts of five conditionings.
`scripts/image_oracle/qwen_image21_tiny.py` forms the tiny model's
weights and inputs from integer arithmetic, so the oracle and the gmlx
tests build the same arrays with no weights file between them, and each
manifest holds the sha256 of the weights.
`tests/image/test_image_check3_qwen.py` loads the same weights from a
GGUF and runs the gmlx prefill and target forward against these fixtures
on the CPU in float32, with the rows that `tests/image/qwen_gates.py`
describes. Every row is held to `4e-6`, about seven times the largest
reading, and each wrong model of its list must miss a row by twice that.
`tests/image/test_image_qwen_layout.py` holds the position of every
token, the expansion of image slots, the modulation row of every token
and the prefill segments to the layout fixture. The rows of
`test_image_check3_qwen.py` that read the real file take the committed
manifests that `check3_qwen_image21.py` wrote from it. Their exact gate
also runs the model's own timestep embedding, which is two K-quant
products in the real file and float32 in the tiny one.

`check5_qwen_image21_vae.py --self-test` builds diffusers'
`AutoencoderKLQwenImage21` at a tiny config, with the seeded weights of
`qwen_image21_vae_tiny.py`, and writes a fixture that the repository
keeps. `tests/image/test_image_check5_qwen.py` writes the same weights as
a safetensors file, whose sha256 the manifest holds, packs it into a GGUF,
and checks the gmlx decode and encode from both files against the fixture
on the CPU. Nine wrong models, each one departure from the reference, must
fail the float32 gate. Without `--self-test` the script runs on the
official VAE and writes the fixture of the gated tests.

`check7_qwen_image21_lora.py --self-test` merges the adapters of
`qwen_image21_tiny.py` into the dense weights of that tiny model and runs
the same three calls. It writes one fixture per variant: an adapter with
an alpha, one without, and a stacked pair with a negative strength. The
first manifest also records, for every linear layer of the reference
class and every key spelling of an adapter file, the layer that
diffusers' own Qwen LoRA loader gives the key.
`tests/image/test_image_check7_qwen.py` writes the same pairs in each
dialect and runs the step under a patch table, on a model that holds the
fused gate and projection weight and on one that holds the pair apart.
Every row is held to the bounds of check 3, and each wrong table of its
list must miss a bound by twice. Its rows that read the real file take
the committed manifests that `check7_qwen_image21_lora.py` wrote from
it. On the real file the script seeds the pairs itself, at a norm of
0.15 times each weight, and writes an adapter with an alpha, one
without, and a stack of two on different layers and blocks. At that
norm the gates differ in what they show. The block rows of the product
gate do not see a missing adapter in the first adapted blocks, and up
to a third of the adapted leaf calls would pass their site gate without
the adapter. The exact gate is the one that shows the adapter is
applied: it leaves the adapter out of each block in turn, and each must
miss.

`check2_qwen_image21.py` loads Qwen3-VL-8B from its text GGUF into the
transformers class by tensor name and runs the pipeline's own prompt
encoding. `check6_qwen_image21.py` takes one of its taps as the
conditioning and runs the pipeline's own call on injected noise, with
the bf16 run as a loop of the same calls. Both manifests are committed,
and `tests/image/test_image_check6_qwen.py` reads the second.

## Server end-to-end harnesses

`tests/e2e/` holds standalone scripts that launch the real server, load
models on the GPU and grade the results. They are not part of the pytest
suite, although `tests/test_e2e_harness_smoke.py` checks every harness's
imports and arguments in CI.
[Server end-to-end test harness](../../tests/e2e/README.md) describes each
harness, its tiers, its grading and its model bootstrap.

```sh
python tests/e2e/run_server_e2e.py --print-pull   # pull commands for the harness models
python tests/e2e/run_server_e2e.py --dry-run      # CPU-only: validate the config matrix
python tests/e2e/run_server_e2e.py                # full run, writes report.md and report.json
```

A serve performance claim is measured in the real server process, with
the round profile switch that [Debug switches](debug-switches.md#profiling)
lists.

## ComfyUI node pack suites

The node pack's own tests live in `tests/comfyui_pack`, beside a stub
server that speaks the image step contract with no model. They need a
ComfyUI checkout and its Python, which has torch, so gmlx's pytest
collects none of them. `run_tests.py` runs the wire, client and in-process
ComfyUI suites on the CPU, then a headless ComfyUI with the pack:

```sh
python -m gmlx comfyui install --comfyui-dir ~/ComfyUI
~/ComfyUI/.venv/bin/python tests/comfyui_pack/run_tests.py --comfy ~/ComfyUI \
    --label main --out /tmp/pack --pack ~/ComfyUI/custom_nodes/comfyui-gmlx
```

`python -m gmlx` from the checkout copies this tree's pack, not the one of
an installed gmlx. `--pack` tests the pack through the link that `install`
made; without it the suites load the source in `gmlx/comfyui_pack`. The
`comfyui-pack` job in CI runs the same on the schedule, on a release tag
and when the pack, its tests or its install change. It runs on the pinned
ComfyUI commit, the oldest ComfyUI release the pack supports and the
newest one it was tested on.

The CPU tier covers the rest without ComfyUI: `install` and its detection
on fake folders, the copy and its refresh, and the stand-in nodes that load
when the pack's full import fails.

## Voice loop manual pass

Run this checklist by hand before merging a change to the `gmlx talk`
loop. The unit tests fake audio and HTTP and cover none of the checklist.

1. With the server down, `gmlx talk` starts it, and the prompt appears.
2. A question after the wake phrase gets a spoken reply.
3. Space in the middle of a reply stops speech quickly, and the next wake
   still works.
4. `/voice` switches to another voice.
5. A long answer of many sentences plays without gaps.
6. A minute of silence and a minute of background noise produce no ghost
   turns.
7. `--once` exits after one exchange, and `--mode text` speaks the replies
   to typed input.
8. The menu bar item that talks to a model opens a working session.
