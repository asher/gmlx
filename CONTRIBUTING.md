# Contributing

A contribution to gmlx needs a dev setup, passing tests, clean lint and a
commit in the house style. Thanks for considering one. For design context,
the [gmlx documentation](docs/README.md) is authoritative.

## Dev setup

gmlx needs Python 3.11.1 or newer, and macOS 26.2 or newer on Apple Silicon.
Its kernel dependency, `mlx-kquant`, comes from PyPI as a prebuilt arm64
wheel. On Linux, `mlx-kquant` builds CPU-only, which is enough for the
default test tier. gmlx carries mlx-vlm and mlx-lm in `gmlx/_vendor`, and
[Upstream releases](docs/internals/upstream-upgrades.md) explains how that
copy takes upstream changes and how the mlx version is held.

Dev setup is a venv, a clone, an editable install with the `chat` and
`assistant` extras, and the `test` group of pinned test plugins. Without
`assistant`, the MCP tool-server tests skip themselves. The local gate
installs the `all` extra. These commands create the dev setup:

```sh
python3 -m venv .venv && source .venv/bin/activate
git clone https://github.com/asher/gmlx && cd gmlx
pip install --upgrade pip    # --group needs pip 25.1 or newer
pip install -e ".[chat,assistant]" ruff && pip install --group test
```

## Rust toolchain for the guest entry

Container mode runs a small static Linux program, the guest entry, from
`crates/gmlx-entry/`. The default test tier builds it for your Mac, so it
needs Rust from rustup with the Linux musl target. The crate's
`rust-toolchain.toml` names the stable channel, so rustup builds it with
the current release. Install rustup and the target once:

```sh
brew install rustup
export PATH="$(brew --prefix rustup)/bin:$PATH"
rustup toolchain install stable --profile minimal --target aarch64-unknown-linux-musl
```

With that `PATH`, `python scripts/build_guest_entry.py` builds the Linux
binary into `gmlx/container/guest/gmlx-entry`, and `--native` builds one
for the Mac. Every build checks the toolchain first. It prints these
commands when the musl target is missing, or when `cargo` or `rustc` is
older than the `rust-version` in the crate's `Cargo.toml`. A Homebrew
`rust` earlier on `PATH` has no musl target, so put rustup's folder first.
The first build fetches the `libc` crate from crates.io at the version and
checksum that `Cargo.lock` pins, so it needs the network.

The same source and Rust release give identical bytes on one kind of
machine but not across macOS and Linux, because cargo hashes the build
machine into symbol names. A release therefore ships the binary that the
release job builds on arm64 Linux.

## Tests

There are three tiers, described in full in
[Testing](docs/internals/testing.md):

```sh
pytest -n 8                              # CPU logic tests, no models, runs anywhere
python scripts/affected_tests.py --run   # only the tests your change can break
KQUANT_TEST_GGUF_DIR=~/llm/gguf pytest   # adds numerical parity against real GGUFs, and -m integration runs only those
python tests/e2e/run_server_e2e.py       # server end-to-end harness, needs the GPU
```

A PR needs Linux CI (`test-summary`) and the `gate/gpu` status from a local
gate run on a Mac. Commit first, run the gate, then push once:

```sh
python scripts/gate.py setup   # once per clone
git commit ...
python scripts/gate.py run     # clean uv venvs on the Mac
git push                       # publishes branch and gate result together
```

If you push a result after the pull request workflow already ran, refresh
`gate/gpu` with `gh workflow run gate.yml -f pr=<number>`. From a fork, a
push can't carry the result. Run the gate anyway and say in the pull
request that it passed.

[CI and the GPU gate](docs/internals/ci.md) explains the gate and what CI
runs. If your change
touches loading or numerics, say which integration tests you ran and on
which model. A new architecture has its own acceptance gate and required
tests, in
[Adding a GGUF architecture](docs/internals/adding-architectures.md).

## Lint

```sh
pip install --group lint                 # pinned ruff and pyright
python scripts/check_static.py           # ruff, vendor copy, docs, timing, coverage, pyright
python scripts/check_static.py --tests   # adds top-level scanner and affected tests
pip install --group docs && mkdocs serve # preview the docs site locally
pre-commit install                       # optional, runs ruff on each commit
```

pyright type-checks gmlx's calls into the copied mlx-vlm and mlx-lm, and it
does not type-check the whole tree. It covers the files in
`[tool.pyright].include`, all of them at zero errors. The other files that
import the copy statically are listed in `[tool.gmlx.pyright].backlog` and
join the gate one file at a time as each reaches zero.
`tests/test_pyright_scope.py` holds both lists to the tree, so a new static
import lands in one list or the other.

A `# pyright: ignore[rule]` is allowed only where the false positive comes
from upstream typing (a stub that omits the attribute, a scalar union, a
field added to an upstream dataclass), with a comment saying which. Keep
the count under twenty repo-wide.

ruff's S110 rule flags a `try`/`except Exception: pass`. Either log the
failure, or say where the error goes on the except line:
`except Exception:  # noqa: S110 - <reason>`. A bare marker without a
reason is not accepted in review. Tests are exempt.

The docs site is built from `docs/` by MkDocs and published by the release
workflow for each release tag, so a docs change reaches the site with the
next release. A new page goes in the `nav` of `mkdocs.yml` as well as the
docs index. The site's CI build fails on a page that is missing from the
`nav`.

## Things to know before you patch

- The serving stack is the mlx-vlm server that gmlx carries in
  `gmlx/_vendor`, with patches in `gmlx/serve/bridge_vlm.py`,
  `gmlx/serve/residency.py` and `gmlx/serve/patches/`. The loader patches a
  few mlx-lm classes at load time, and `gmlx/serve/bridge_lm.py` separately
  patches the `ModelProvider._load` of the copied mlx-lm server, the
  sequential one. A fix to the copy goes in place with a `# gmlx:` comment.
  Every patch has a row in the claims table, is guarded, and raises rather
  than doing nothing when the name it rebinds is missing. The rules are in
  [Upstream releases](docs/internals/upstream-upgrades.md).
- `gmlx/serve/residency.py` keeps the server seam and composes the
  residency pool from one class per concern: `residency_pool.py` (entries,
  cold load, eviction, unload, the idle reaper), `residency_lora.py` (the
  LoRA turn), `residency_workers.py` (image and video worker admission and
  release), `residency_teardown.py`, `residency_build.py` (the chat cold
  build), `residency_footprint.py` (what a model costs resident) and
  `residency_types.py` (entries, ledgers, kinds). A test patches a module
  global on the module whose code reads it.
- Each concern has a module. Tensor-name remap is in `gmlx/load/remap.py`,
  config synthesis in `gmlx/load/config_synth.py` and arch metadata in
  `gmlx/load/arch_table.py`. Those three are where a new architecture lands.
- The package tree follows subsystems. Tests mirror it under `tests/`:

  | Package | Concern |
  |---------|---------|
  | `gmlx/load/` | It covers GGUF discovery, parsing, remap, config synthesis and model construction. |
  | `gmlx/models/` | It holds the owned model backbones, one subpackage or module per family. |
  | `gmlx/upstream/` | It holds the patches installed over the copied mlx-lm and mlx-vlm, and the claims table that checks them. |
  | `gmlx/cache/` | It holds the automatic prompt cache and KV-cache persistence. |
  | `gmlx/spec/` | It covers speculative decoding, MTP, drafters and acceptance. |
  | `gmlx/stream/` | It covers weight streaming and residency for over-RAM models. |
  | `gmlx/serve/` | It holds the server, admission and batched decode, with HTTP patches in `serve/patches/`. |
  | `gmlx/gen/` | It holds the generation loop, sampling profiles and benchmarks. |
  | `gmlx/tune/` | It holds training-time helpers: LoRA student setup, blocked attention, per-layer checkpointing and selection ids kept off the gradient. |
  | `gmlx/distill/` | It holds offline distillation: teacher cache, cross-tokenizer alignment, fused head and losses, batch loader and eval. |
  | `gmlx/commands/` | It holds the CLI verbs behind the `gmlx` umbrella. |
  | `gmlx/tui/` | It holds the interactive chat terminal UI. |
  | `gmlx/talk/` | It holds the voice client, audio I/O and hotkey. |
  | `gmlx/assistant/` | It holds the tool-loop assistant brain and its MCP surface. |

  Cross-cutting modules such as `config.py`, `envflags.py`,
  `eval_guard.py`, `textfmt.py` and `spinner.py` stay at the `gmlx/` top
  level.
- Error messages follow the existing style: they say what was expected,
  what was found and what the user or upgrader should do next.
- Install instructions show Homebrew first, then uv, and pip only for a
  venv the user manages. The [Installation](docs/installation.md) page owns
  the install facts, and a page that adds an extra shows the uv and pip
  forms, because a Homebrew install already has every extra.

## Commit style

A commit message is a single subject line with no body, in the form
`type(scope): short lowercase summary`. The type is one of `feat`, `fix`,
`perf`, `docs`, `test` and `chore`, plus `release` for a version bump. The
scope in parentheses names the subsystem or model family the change is
about, such as `stream`, `kv`, `server`, `cli`, `distill` or `qwen4exp`, and is left
out when the change has no single home, as in `docs: fix audit findings`.
Subjects from the history include `feat(kvarn): KVarN variance-normalized
KV cache`, `fix(tokenizer): drop <|end|> from the harmony stop set for
gpt-oss` and `release: 0.4.10`. A revert is `chore(scope): revert <what>`.

## License

gmlx is licensed under Apache 2.0, and a contribution is accepted under
the same license. The files copied from mlx-lm and mlx-vlm in
`gmlx/_vendor` stay MIT and keep their headers, as `LICENSE-MIT` explains.

Code brought in from another project must carry an MIT, BSD or Apache 2.0
license. Keep its copyright notice, and add the project to
`THIRD_PARTY_NOTICES.md` and its license text to `licenses/`. Never copy
code from a GPL, LGPL or AGPL project, or code that has no license.
