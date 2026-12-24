# CI and the GPU gate

A pull request needs two checks before it can merge: `test-summary` from
Linux CI and `gate/gpu` from a local run of `scripts/gate.py` on a Mac,
recorded in git and pushed with the branch. The macOS CI test legs have
moved into `scripts/gate.py` so pull requests do not wait on hosted macOS
runners.

- [Gate a branch](#gate-a-branch)
- [Gate a pull request from a fork](#gate-a-pull-request-from-a-fork)
- [What the gate runs](#what-the-gate-runs)
- [The gate/gpu status](#the-gategpu-status)
- [How results reach GitHub](#how-results-reach-github)
- [What CI runs](#what-ci-runs)
- [Required checks](#required-checks)
- [Flaky tests](#flaky-tests)
- [Nightly tests](#nightly-tests)

## Gate a branch

Set up the clone once. Commit your change, run the gate, then push once so
CI reads the recorded result when the pull request event starts:

```sh
python scripts/gate.py setup    # once per clone
git commit ...                  # run tests the committed HEAD
python scripts/gate.py run      # clean uv venvs on the Mac
git push                        # publishes branch and gate result together
```

`run` needs `uv` on `PATH` and both Python 3.14 and 3.11 for code changes
(and Python 3.12 and 3.13 as well for `run --full`).
It builds fresh `uv` venvs with the `mlx`, `mlx-kquant` and `uv` pins in
`scripts/gate.py`, `.[all]`, and the `test` and `lint` dependency groups.
It records `static` as a tier along with the Python, `mlx` and `mlx-kquant`
versions and paths, and whether `mlx-kquant` came from the pinned wheel.

If you push a result after the pull request workflow has already run,
`gate/gpu` does not refresh on its own. Refresh it with:

```sh
gh workflow run gate.yml -f pr=<number>
```

Every code push needs a new gate run, including a rebase onto a newer
main. A docs-only push also needs a gate run unless it builds on a tree
whose qualifying result already passed.

## Gate a pull request from a fork

A contributor's fork cannot push gate results, so a maintainer can gate the
pull request's tree. The gate runs the pull request's code and tests as you
on your Mac, so read the whole diff first, tests and scripts included.
Then run the gate on a worktree of it, push the results on their own and
refresh the status:

```sh
git fetch origin pull/<number>/head:pr-<number>
git worktree add ../gmlx-pr-<number> pr-<number>
cd ../gmlx-pr-<number>
python scripts/gate.py run
git push origin 'refs/gmlx-gate-mine/*:refs/gmlx-gate/*'
gh workflow run gate.yml -f pr=<number>
```

Use that push, not a plain `git push`, which would also publish the
`pr-<number>` branch on origin.

## What the gate runs

For a code change, the gate runs:

- `static` on Python 3.14: `scripts/check_static.py` (ruff, vendor copy
  checks, docs and timing checks, arch coverage and pyright) and the check
  that no stock `mlx-vlm`, `mlx-lm` or `mlx-embeddings` is installed and
  the copied version files match `gmlx/_vendor/manifest.json`
- `gpu` on Python 3.14: the numerics folders under `tests/` (`models`,
  `cache`, `image`, `gen`, `spec`, `distill`, `tune`, `load` and `stream`),
  every other test file that imports `mlx` or `mlx_kquant` (or runs code
  that does in a child interpreter), and `GPU_EXTRA`
- `logic` on Python 3.14 and `logic-3.11` on Python 3.11: every test file
  outside the GPU set and `tests/comfyui_pack`, with `-m "not nightly"`,
  `KQUANT_FORCE_CPU=1`, and single-threaded BLAS, OpenMP and mlx-kquant
  CPU pools (`OMP_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `KQ_CPU_THREADS` set to `1`)

Venv setup and the native guest entry build run in parallel. Static checks
run first and abort before any test tier starts when they fail. Pass
`--no-static` only when you need to skip them during iteration. `decide`
still refuses a result without `static`.

On Macs with at least 12 CPU cores and 32 GiB of memory, `gpu` runs beside
the sequential `logic` then `logic-3.11` lane (their test sets are
disjoint, and the two logic runs never overlap each other). Worker counts
scale from CPU cores and memory unless `--workers` is given. When the
change touches concurrency code, such as `gmlx/container`, `gmlx/stream`
or the server lifecycle, the `stress` tier runs alone after the test lanes
finish.

For a docs-only change, `run` detects it through `scripts/changed_paths.py`
and runs only `static` and `docs` (`DOCS_TESTS`: `tests/test_docs_*.py`,
`tests/test_ascii_hygiene.py`, `tests/test_mkdocs_hooks.py`).

To list the GPU-tier tests:

```sh
python scripts/gate.py scope
```

### The full run

```sh
python scripts/gate.py run --full
```

The full run takes every test, nightly ones included, on the GPU with
coverage and then on the CPU, checks the gate scope against both reports,
writes the test map that `scripts/affected_tests.py` reads, and runs the
logic tier on Python 3.11, 3.12 and 3.13. Run it before each release, and
when `affected_tests.py` reports a test map over four weeks old.

## The gate/gpu status

| Status | Meaning |
|--------|---------|
| success, `passed in 4m` | The newest run on this tree passed the required tiers on the pinned `mlx-kquant` wheel. |
| failure, `failed` | The newest run on this tree failed. Fix it, commit and run the gate again. |
| success, `inherited from <commit>, docs-only delta` | This tree differs only in docs from a tree with a qualifying pass. |
| pending, `unreleased mlx-kquant (<ver>); needs pinned wheel` | Tests ran on an unreleased or editable `mlx-kquant`. Rerun on the pinned wheel. |
| pending, `missing mlx-kquant pin info; rerun gate` | An older result lacks `mlx-kquant` pin metadata. Rerun the gate. |
| pending, `missing tiers: <tiers>` | The result lacks required tiers (`static`, `gpu`, `logic` or the full tiers for code, or `static`, `docs` for docs-only). |
| pending, `no gate result for this tree` | No Mac has gated this tree. Run the gate and push. |

A result for the exact tree always wins over an inherited one. When the
tree has more than one result, from reruns or from other Macs, the newest
counts. Results expire after four weeks.

To see the status that HEAD would get, and whether your result has reached
GitHub:

```sh
python scripts/gate.py status
```

## How results reach GitHub

A result is a git ref under `refs/gmlx-gate/`, named for the tree it
tested. `gate.py setup` configures the clone so that a plain `git push`
sends the current branch and this Mac's results together. That setting
changes what a plain push does in this clone: it pushes the current branch
to the branch of the same name.

Other forms of push carry the branch only. That includes
`git push -u origin <branch>`, and a plain push fails from a detached
HEAD. To send the results on their own:

```sh
git push origin 'refs/gmlx-gate-mine/*:refs/gmlx-gate/*'
```

Results stay on the Mac that ran the gate. When you push from another
machine, push the results from the Mac, then refresh the status with
`gh workflow run gate.yml -f pr=<number>`.

`python scripts/gate.py prune` deletes results older than four weeks, on
this Mac and on GitHub.

## What CI runs

All GitHub Actions checks in `test.yml` run on Linux:

| Event | Jobs |
|-------|------|
| Pull request or push to main | `changes`, `guest-entry`, `lint`, `test-summary` and `gate` (pull requests only). |
| Pull request that changes the ComfyUI pack | Adds `comfyui-pack (pin)`. |
| Weekly | The drift report and the four ComfyUI pack legs. |
| Release tag | Three ComfyUI pack legs. |

Docs are `docs/`, `overrides/`, `mkdocs.yml` and Markdown files outside
`gmlx/` and `tests/`. Everything else counts as code.
`scripts/changed_paths.py` holds this rule for CI and the gate.

`lint` runs the deps-free checks (`scripts/check_static.py --deps-free`)
and `mkdocs build --strict`. `guest-entry` runs the Rust crate tests,
builds the sdist and wheel on `ubuntu-24.04-arm`, checks that both ship
the guest entry, and checks wheel completeness (every tracked module,
package-data file and ComfyUI pack file, and nothing untracked). The
`comfyui-pack` job runs on Linux with CPU-only PyTorch wheels.

## Required checks

Branch protection needs two checks: `test-summary` and `gate/gpu`.
`test-summary` waits for `changes`, `guest-entry`, `lint` and
`comfyui-pack`, and fails when any of them failed or was cancelled. A job
that did not run, such as `comfyui-pack` on a pull request that leaves the
pack alone, counts as passed. `gate/gpu` is posted by GitHub Actions via
`gate.yml`.

## Flaky tests

When tests fail in a logic tier (`logic` or `logic-3.11`, plus `logic-3.12`
and `logic-3.13` under `run --full`), `gate.py` reruns the failed tests
alone, serially. A test that passes on the rerun is recorded
under `flaky` in the gate result JSON and printed in the run output, and
the tier passes. A test that fails again fails the gate.

## Nightly tests

Mark a costly test that rarely breaks as `nightly`:

```python
@pytest.mark.nightly
def test_every_import_order_binds_the_owned_classes():
    ...
```

Regular gate runs skip it. `gate.py run --full` runs it.
