# Working on gmlx and mlx-kquant

This file is the same in [gmlx](https://github.com/asher/gmlx) and
[mlx-kquant](https://github.com/asher/mlx-kquant). Change it in both repos
together. It holds the rules a coding agent needs on every task. Each
repo's `CONTRIBUTING.md` and the docs linked below hold the full detail.

Contents:

- [The two repos](#the-two-repos)
- [Working with your user](#working-with-your-user)
- [Set up](#set-up)
- [Change both repos](#change-both-repos)
- [Tests](#tests)
- [Hand off a change](#hand-off-a-change)
- [Correctness](#correctness)
- [Memory and the machine](#memory-and-the-machine)
- [Kernels](#kernels)
- [Performance numbers](#performance-numbers)
- [Diagnose](#diagnose)
- [Write](#write)
- [Pitfalls](#pitfalls)

## The two repos

| Repo | Import | What goes here |
|---|---|---|
| mlx-kquant (kq) | `mlx_kquant` | K-quant ops, C++ and Metal kernels, the GGUF reader, quantization tools. |
| gmlx | `gmlx` | Inference platform for GGUF models on Apple Silicon: loader, models, serve, batch, speculative decoding, LoRA, distill. |

gmlx depends on kq, never the reverse. kq's op layer knows nothing of
models or serving, and its model-level quantization helpers stay behind
the `[tools]` extra. Metallib kernels, codec kernels and anything shared
across models go in kq, where the Metal kernels are in `metal/`, the host
code in `src/` and the Python bindings in `bindings.cpp`. A small
model-specific JIT kernel
(`mx.fast.metal_kernel`) may live with its model in gmlx, with a CPU
fallback.

gmlx's own loader and server run GGUF files. MLX checkpoints reach gmlx
only through the embedding and speech encoders, image VAEs, the distill
student and the mlx-lm bridge. Before you fix a bug, name the route that
reaches the code. If none does, say so in your report and leave it.

## Working with your user

- Ask before you push, open a pull request, download a multi-GB model, or
  start a long GPU run or a large model load.
- If a push or an API call fails on credentials, stop and report it. Never
  work around an auth failure.
- Stage files by path, never `git commit -a`, and check `git show --stat`
  after each commit.
- State every departure from what you were asked in your report, not only
  in the code.

## Set up

gmlx needs macOS 26.2 or newer on Apple Silicon and Python 3.11.1 or
newer. kq needs Python 3.11 or newer and macOS 26.2 for Metal, and it also
builds CPU-only on Linux. Each repo's `CONTRIBUTING.md` has its dev setup:

- gmlx: [CONTRIBUTING.md](https://github.com/asher/gmlx/blob/main/CONTRIBUTING.md),
  which uses the kq wheel from PyPI.
- kq: [CONTRIBUTING.md](https://github.com/asher/mlx-kquant/blob/main/CONTRIBUTING.md),
  which needs the Xcode command-line tools and the exact mlx version kq pins.

### Develop gmlx against a local kq

Install your kq clone into the gmlx venv, after gmlx itself. Take the
`mlx` and `nanobind` versions from kq's `pyproject.toml`:

```sh
pip install "mlx==<kq pin>" "nanobind==<kq pin>" "cmake>=3.27" "setuptools>=77" wheel
pip install -e path/to/mlx-kquant --no-build-isolation
```

The local kq version (`mlx_kquant/_version.py`) must fall inside the range
gmlx's `pyproject.toml` asks for. Outside it, pip reports a conflict, and
the next install of gmlx swaps your build for the PyPI wheel. After a
kernel edit, rebuild in the kq tree:

```sh
python setup.py build_ext --inplace
```

Before you trust any result, print what is actually imported, from a
folder outside both trees:

```sh
python -c 'import gmlx, mlx_kquant as kq, mlx.core as mx; print(gmlx.__file__, kq.__file__, kq.__version__, kq.metallib_loads(), mx.__version__)'
```

An editable install points at one checkout. To run code from a git
worktree, set `PYTHONPATH` to the worktree, and check `gmlx.__file__`
again.

## Change both repos

A gmlx change that needs a new kq op lands in this order:

1. The kq pull request, then wait for the kq release.
2. A gmlx pull request that raises the kq floor in every place it lives,
   in one commit: `pyproject.toml`, `gmlx/upstream/versions.py`, and each
   `mlx-kquant==` install in `.github/workflows/test.yml`. Tests hold
   `versions.py` equal to `pyproject.toml` and check that the workflow
   pins fall inside that range, but not that they equal the floor, so
   change all of them by hand.

gmlx CI installs the released kq wheel, so a gmlx branch that needs
unreleased kq cannot pass CI. Open it as a draft until kq ships.

When gmlx calls a kq feature that older kq releases lack, check for it
with `hasattr(kq, "name")` and fall back, or fail with an error that names
the kq version needed, as the existing checks do.

The gmlx GPU gate records the gmlx tree only, not the kq build it ran
against. If you gated against a local kq, say so in the pull request.

After a kq kernel change that gmlx uses, run the gmlx tests that import
`mlx_kquant` against your kq build before the kq pull request.

## Tests

The full rules are in gmlx's
[Testing](https://github.com/asher/gmlx/blob/main/docs/internals/testing.md)
and kq's `CONTRIBUTING.md`. The rules agents break most:

- Write each test for the CI runner: about 7.5 GB of RAM, a paravirtual
  GPU that may be missing, Python 3.11 to 3.14, and the newest release of
  each unpinned dependency.
  - In gmlx, a unit test that needs more memory declares
    `pytest.mark.host_gb(16)` and takes expected sizes from `host_box`.
    Never write a host RAM figure as a literal.
  - Use `pytest.importorskip` for optional extras.
  - No sleeps, and no upper bounds on elapsed time.
- Users run on Metal. Reproduce numerics, repros and failing-first tests
  on the GPU. A failure seen only on the CPU still fails CI and gets
  fixed, but do not infer a GPU bug from it. In gmlx, check for a real GPU
  with `helpers._real_apple_gpu()`, which rejects CI's paravirtual one.
- CI also runs on the CPU (`KQUANT_FORCE_CPU=1`) and, for kq, on Linux,
  with no Metal and copying loads. A test that needs Metal skips when
  `KQUANT_FORCE_CPU` is set or `mx.metal.is_available()` is false. Every
  `mx.fast.metal_kernel` call site needs a fallback for a CPU default
  device. `KQUANT_FORCE_CPU=1` on a Mac does not reproduce Linux CI.
- A kq test of a GPU op runs on the default device, so the CPU leg
  covers it too. Pass `stream=` only in a test of the CPU path or one that
  compares devices.
- Add a test only for a realistic case whose breakage would matter, and
  only if it would catch a real defect. Exception: every kq fast-path
  guard.
- A kq fast path with a host guard (alignment, contiguity, shape) gets
  inputs that fail the guard in each way it can. Delete the guard and
  check that a test turns red.
- Test a check in the state its real caller leaves behind, such as eval
  mode after load and the GPU as default device.
- A test that sets a `KQ_*` variable that kq reads once per process runs in
  a child process.
- Hang guards: gmlx's pytest-timeout fails a hung test on SIGALRM, so do
  not call `signal.alarm` there; use `@pytest.mark.timeout(n)` for a
  tighter bound. kq has no pytest timeout: use `signal.alarm` with
  `faulthandler.register(signal.SIGALRM, chain=True)`, because pytest
  cancels `faulthandler.dump_traceback_later` on the first failure.
- Report skip counts (`pytest -rs`). Integration tests skip without their
  `KQUANT_TEST_*` variables, so "all green" alone says little.
- Send a long run's output to a log file, and read the log. Piping pytest
  through `tail` hides progress and hangs, and drops output that
  subprocess tests print after the summary.
- A failure that is already on main, including one that depends on test
  order, is a bug, never a baseline. Report it, and fix it if it is in
  your change's area.

Test environment variables:

| Name | Repo | Meaning |
|---|---|---|
| `KQUANT_FORCE_CPU` | both | Makes the CPU the default device, as CI does. |
| `KQUANT_TEST_GGUF_DIR` | gmlx | Folder of real GGUFs for the integration tier. |
| `KQUANT_TEST_GGUF`, `KQUANT_TEST_MODEL` | kq | A GGUF file or HF model for the gated loader and round-trip tests. |
| `KQUANT_BIG_TESTS` | kq | Runs the tests that allocate or write past 2 GB. |
| `KQ_CPU_NEON` | kq | Set to 0 when you compare CPU logits against the GPU, in either repo. |

## Hand off a change

Have the change reviewed (by a second agent or a person), fix the
findings and review again until clean. Then run the full checks, and the
gate last. A fix after the gate needs a new gate run.

gmlx ([CI and the GPU gate](https://github.com/asher/gmlx/blob/main/docs/internals/ci.md)
explains the gate):

```sh
python scripts/affected_tests.py --run   # while you work
ruff check . && python scripts/check-docs.py && python scripts/check-test-timing.py
pyright                                  # install line and pin are in CONTRIBUTING.md
python scripts/gate.py setup             # once per clone
git commit ...                           # the gate refuses uncommitted changes
python scripts/gate.py run               # on the final commit
git push                                 # only on your user's go; a bare push carries the gate result
```

kq:

```sh
ruff check . && ruff format --check .
clang-format --dry-run --Werror bindings.cpp src/*.cpp src/*.h \
  metal/*.metal metal/mlx/backend/metal/kernels/*.h
python scripts/check-codecs.py --check
python scripts/check-wheel-size.py --check   # after any kernel instantiation change
pytest -q                                    # full suite on the GPU
KQUANT_FORCE_CPU=1 pytest -q                 # and on the CPU
```

Both repos:

- The branch merges cleanly into current main. Fetch, check with
  `git merge-tree --write-tree origin/main HEAD`, and run the checks on
  the merged result. A change to `gmlx/_vendor` also passes
  `scripts/vendor_upstream.py` `rewrite --check`, `verify` and `lint`.
- A user-visible change adds a bullet under `[Unreleased]` in
  `CHANGELOG.md`.
- Commit subjects are one line, `type(scope): lowercase summary`, with
  type `feat`, `fix`, `perf`, `docs`, `test` or `chore`. A gmlx commit
  is the subject alone, with no body and no trailers. Releases are
  `release: X.Y.Z` in gmlx and `chore(release): X.Y.Z` in kq.
- Pull requests squash-merge. To see whether a branch's work is on main,
  look for its lines in main's files; `git log main..branch` cannot tell
  you.

## Correctness

Priority: generation correctness, then bugs that block users, then speed,
then structure and features.

- Fix the root cause. Never turn a fast path off by default to hide a bug,
  and never park a falsified idea behind a default-off flag: remove it.
- Size a fix by the routes that reach the bug. A bug only a smoke test can
  reach gets a small fix and one test.
- Before you say a change leaves a path alone (prefill, a codec, a
  shape), find the gates of the ops you changed and cite them as
  file:line.
- gmlx carries copies of mlx-lm and mlx-vlm in `gmlx/_vendor`. That copy
  is gmlx code: fix a bug in place, marked `# gmlx:`, with a test that
  fails without the fix. Port an upstream fix whenever the bug applies to
  the copy. The rules are in
  [Upstream releases](https://github.com/asher/gmlx/blob/main/docs/internals/upstream-upgrades.md).
- For a bug in a dependency that is still stock (mlx, transformers), add a
  guard in owned code, a test that fails without it, and an entry in that
  repo's `docs/upstream-defects.md`.
- Before you delete owned code because upstream now seems to cover it,
  A/B the real serve path: kernel routing, output and speed.
- A new architecture follows
  [Adding a GGUF architecture](https://github.com/asher/gmlx/blob/main/docs/internals/adding-architectures.md),
  including long-context parity against llama.cpp. Use `llama-completion`
  as the reference binary.
- Platform features (prompt cache, memory policy, batching) are
  designed and tested across model families. One model's quirks never
  set their limits.
- A new image model ships with ComfyUI support: its step adapter, a
  check against stock ComfyUI, an example workflow and docs.

## Memory and the machine

A bad memory estimate on a Mac can freeze or panic the whole machine, and
the user loses their work.

- If your user reports a freeze or stall during a GPU run, kill the run
  first, then investigate.
- Before a run at a new size, step up through smaller sizes and estimate
  the whole-machine total. MLX's buffer cache can hold several times the
  live peak: in a sweep, call `mx.set_cache_limit` and `mx.clear_cache()`
  between cells and write each cell to disk as it finishes.
- Near the GPU wired limit, do not widen prefill chunks or add resident
  weight copies. Prefill's transient memory grows with chunk width.
- Rehearse a run that exceeds RAM on a model that fits, with streaming
  forced on. Run the real attempt under a watchdog in another process
  that watches swap and the compressor. Code inside the run cannot act
  once the system livelocks.
- Wait on or signal the PID you started, or a log line. `pgrep -f`
  matches the shell that is waiting.

Product rules for gmlx memory code:

- Guards key on whole-machine memory (wired, available). A process
  footprint varies with how much of the load was zero-copy.
- A change to limits, preflight or the resident-versus-streamed choice
  never refuses or streams a model that loads today.
- Bounds on user payloads (LoRAs, uploads) are sized from free memory when
  the request arrives. A fixed setting is only an optional ceiling. The
  server has no fixed system-wide memory ceiling.
- Count only real allocation failures as out of memory. A command-buffer
  timeout or page fault is a kernel bug: log the Metal error, and never
  evict or fail requests over it.
- No standing threads, pollers or timers in the server for a risk nobody
  has measured.
- LoRA and model memory is decided on the owning worker, at the job's
  turn, under the pool lock. Request threads never book memory. Never
  hold the pool lock across teardown.

## Kernels

The rules for kq kernels and the wheel size are in kq's
[CONTRIBUTING.md](https://github.com/asher/mlx-kquant/blob/main/CONTRIBUTING.md).
In short:

- PyPI refuses a file over 100 MB, and the metallib is most of the wheel.
  Run `scripts/check-wheel-size.py --check` after any change to
  instantiations. Past 90 MB, fold another kernel family in the same
  change.
- Instantiate a kernel once per code shape. A vector kernel takes
  `kq_x16` activations and `KQ_GLU_ACT_FC`, never one copy per dtype or
  per activation. Only kernels that feed matrix-unit tiles keep one
  instantiation per type.
- Host code asks for the typed name; `kq_get_kernel` resolves the folded
  function. When you fold a family, check that every old name in
  `kq.metallib_kernels()` still resolves.
- Iterate by compiling the one `.metal` you touched, then
  `python setup.py build_ext --inplace`, then the family's test files. Run
  the full suite once on the final commit.

Design rules:

- A kq speed feature covers every codec (all K-quants, legacy and IQ),
  with a clean per-tensor fallback. Record the reason for any exclusion.
- Expert and weight kernels read GGUF blocks where they sit in the
  mapped file. A repacked layout must be optional and keep zero-copy
  loading.
- When you design a block loader, count the bytes read per weight against
  the minimum, and read llama.cpp's dequant for the codec first.
- A kernel tuned for one batch or verify width applies only to the widths
  where it measured faster. Time plain decode and the small widths with it
  on and off before you route a model type to it.
- A change that only improves rounding is opt-in and off by default,
  unless a serve A/B shows no slowdown. Overflow to inf or NaN is a bug to
  fix regardless.
- A chip-gated path gets a force variable, so any Mac can test both sides
  against a float64 reference. Keep the chip decision a pure function of
  the architecture string, with a test.

## Performance numbers

- The served-API benchmark (gmlx `bench/serve-bench.py`) is the scoreboard
  for speed claims. In-process profiler figures explain where time goes;
  never set them beside served numbers.
- In-process decode timing must use the server's command-buffer settings
  (`gmlx/serve/cb_phase.py`). The device default inflates per-dispatch
  cost.
- Soak the GPU under the cell's own load before timing; boost clocks fade.
  For an in-process A/B, put the arms in one process and interleave them
  in Thue-Morse order (ABBABAAB). The served benchmark alternates server
  order by round instead. A lever that shapes the page cache is measured
  per arm at steady state.
- Report each arm's spread beside its median, and explain a wider spread
  before you claim a win. A comparison is never one run.
- Every tok/s states its prompts, sampling, drafter on or off, cold or
  warm, and tokens generated. When arms can write different text
  (sampling, speculative decoding), average over five or more prompts and
  say so. Compare single-prompt tok/s only between arms that wrote the
  same text.
- Measure speculative decoding at the model's recommended sampling
  settings, on real prompts through the chat template. Greedy is a second
  column.
- An arm named after another engine runs that engine's own entry point,
  and the log proves it.
- To explain a gap against another engine, build a per-layer op ledger of
  both on the live path. Do not blame heat or clocks before the ledger
  rules out a difference in work.
- When speed drops against an older number, A/B your own main against the
  branch with fresh builds first.
- Count graph primitives and dispatches at the real shape before you
  estimate a fusion win. `mx.compile` does not fuse across gathers or
  reductions.
- In a kernel microbench, confirm which kernel dispatches: the NAX one
  for the matrix unit, or the ALU one that runs on every chip
  (`KQ_DISABLE_NAX=1` forces ALU). Cycle distinct buffers larger than the
  cache, chain layer outputs so calls cannot overlap, and keep an untouched
  codec as a control.
- Judge a kernel by its share of peak memory bandwidth, not only by
  beating llama.cpp.
- There is no percentage bar. Any lossless win confirmed on the served
  benchmark counts, and small wins add up.
- Byte-compile a venv built by uv before timing in it
  (`python -m compileall`). Missing `.pyc` files slow every child process.

## Diagnose

- When the build may be stale, rebuild clean and rerun the exact failing
  command before you diagnose. Untracked `.so` and metallib files survive
  `git checkout`. After switching kq branches, rebuild and check the exit
  code.
- Print the imported package paths at the top of every log.
- Never edit, check out or pull a tree that tests or benches are running
  from. Compare against main in a separate worktree.
- Find the real cause before blaming the environment, the driver or memory
  pressure.
- Before you blame a model file or gmlx, run the simplest greedy
  generation, through the chat template for an instruct model.
- Check a GGUF before downloading it: `gmlx validate <file or hf: path>`
  range-reads every shard's header and lists its codecs and whether gmlx
  can load them. For per-tensor codecs, read the header with the `gguf`
  package.
- Before starting a test server, free its port, and check the log shows
  the build you expect. When you start a server from a dev tree, set
  `XDG_DATA_HOME` and `GMLX_COMFY_SETTINGS` to a scratch folder first.
  Otherwise it overwrites the user's ComfyUI node pack.
- Recompute every number you report from the raw log, and say what it
  measures. Never invent a mechanism to explain a result, in a report or
  in docs.

## Write

gmlx's `scripts/check-docs.py` enforces most of these on gmlx docs. Apply
them to all prose in both repos: docs, comments, `--help`, changelogs and
commit messages.

- ASCII only: `->`, `x`, straight quotes, `...`.
- No bold, italics or capitals for emphasis. No dash asides, no `--` in
  prose. No chains of clauses joined by semicolons.
- Use the literal phrase, not a metaphor, and names users can search for:
  the model card, the GGUF keys, the public API. Never coin a term.
- Docs teach the feature and how to choose. They are not a session
  report: no dates, issue numbers or measurement stories. Present a
  measurement as a scoped data point.
- Fix a doc finding by rewriting its section after reading the whole
  page, by hand. Scripted find-and-replace produces mechanical prose.
- Run every command a doc shows, and grep for the old value after you
  change a number or flag.
- Comments are rare and short, in plain technical English, and say what
  the code cannot. No incident stories, numbers or history.
- A changelog bullet is one or two lines of what changed for the user.
  The mechanism goes in the pull request description.
- `--help` says what a flag does, its values and its default.
- Error messages say what was expected, what was found and what to do.
- Keep local paths, usernames and private plan names out of code, comments
  and commits.
- Generated files are fixed in their generator. In gmlx, the charts in
  `docs/assets/perf/` come from `bench/plot-bench.py`, from data that
  `bench/serve-bench.py` and `bench/merge.py` write.
- In gmlx, a new docs page goes in `docs/README.md` and the `nav` of
  `mkdocs.yml`.

## Pitfalls

MLX and Metal:

- On M5, float32 matmul runs as TF32 by default (`MLX_ENABLE_TF32=0` turns
  it off). Loosen parity tolerances, but compute top-k, argmax and
  threshold choices on float32 scores. gmlx tests use `@f32_exact`.
- `mx.eval` returns before it frees its temporaries. A peak-memory test
  calls `mx.synchronize()` after each eval. macOS keeps freed large blocks
  in the footprint, so compare peaks only between runs of the same tests.
- `mx.set_memory_limit` neither blocks nor raises. It is not a guard.
- GPU gathers on strided views, and `mx.pad` and `mx.concatenate`, go
  wrong past INT32_MAX elements. Read `docs/upstream-defects.md` in either
  repo before working at those sizes.
- `softmax`, `sum` and `cumsum` accumulate in the input dtype. Cast to
  float32 in logprob and sampler code.
- `mx.fast.metal_kernel` caches by name and source, so renaming a kernel
  does not fix a "collision". kq's function-constant pipelines are keyed by
  name only and can collide.
- Threadgroup width is limited per pipeline (`maxTotalThreadsPerThreadgroup`),
  not by the device's 1024. Too wide a dispatch returns garbage silently.
  Clamp to the pipeline's limit. M5 reports 1024, so only other chips
  catch this.
- Compute byte offsets in 64 bits past 2 GB. `elem_to_loc` computes in the
  type of its index argument, so pass an `int64_t`. Narrow integers after
  clamping, never before.
- A kq op that passes an encoder temporary on as its output races. Copy
  into the output instead, and test repeated calls with
  `mx.set_cache_limit(0)`, eager and compiled.
- Evaluate an expensive fixture before the op under test. If it stays
  lazy, it shares the op's command buffer and times out in CI.
- Wrap a kq function only with `functools.wraps`. gmlx reads kq
  docstrings to turn fused paths on.
- A deterministic result is not a correct one. Compare a kernel against
  dequantize plus matmul, or another kernel.

GGUF, mmap and tokenizers:

- Same-size dtype casts (float16 to bfloat16, int32 to float32) and
  elementwise ops on their output can donate the input buffer and write
  through a zero-copy GGUF mapping into the file. Cast through a wider
  dtype or copy first. `kq.verify_zero_copy_views` catches it.
- Map GGUF weights read-only and shared. A private mapping is copied in
  full when the GPU wires it.
- If a load takes seconds or the footprint is far above the mapped
  weights, compare `kq.zero_copy_view_count()` with the tensor count.
  A silent copy fallback is the usual cause.
- Long-context peak memory is the last prefill chunk's attention scores,
  which grow with chunk size. Any full-prompt pass must chunk too.
- The byte-level pre-tokenizer regex is chosen by `tokenizer.ggml.pre`. A
  new value needs its pattern from llama.cpp's `llama-vocab.cpp`, checked
  token-for-token with `llama-tokenize`.
- Check that both sides agree on BOS. llama.cpp follows
  `tokenizer.ggml.add_bos_token`, and an HF-style encode follows its
  tokenizer config. Raw parity harnesses add it explicitly.
- Repeating prompts create exact logit ties at depth. Use non-repeating
  prompts, and check the logit gap before you hunt an attention bug.
- llama.cpp allocates the whole `-c` KV cache up front. Parity harnesses
  pass a context that fits the prompt, and free their own model first.
- Keep speculative-decoding drafter state per request, never in a module
  global.
