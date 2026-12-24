"""Shared pytest fixtures.

The logic tests (remap / config-synth / arch-gate / transforms / preflight) are
pure Python and need no models - they run anywhere, including CI.

The ``integration`` tests need real GGUFs, and the parity tests additionally
need a ``llama.cpp`` completion binary. To keep this package free of any machine-
specific paths, those locations come from the environment and the tests skip when
unset:

  KQUANT_TEST_GGUF_DIR   directory searched recursively for ``*.gguf`` test models
  KQUANT_LLAMACPP_BIN    path to a llama.cpp ``llama-completion`` (or ``llama-cli``)
                         binary, used as the reference for greedy/long-context parity

A test on such files never runs in CI, so it sees this Mac, not the CI
runner (host_box.py).
"""

from __future__ import annotations

import os
from pathlib import Path

import shutil
import sys
import tempfile

import pytest

# The suite is split into per-subsystem directories, but tests import shared
# helpers from sibling directories by module basename (pytest prepend mode).
# Make every test directory importable up front so collection order and
# single-file runs cannot break those imports.
_TESTS_DIR = Path(__file__).resolve().parent
for _sub in sorted(_TESTS_DIR.iterdir()):
    if _sub.is_dir() and any(_sub.glob("test_*.py")):
        _p = str(_sub)
        if _p not in sys.path:
            sys.path.insert(0, _p)
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

# gmlx carries mlx-vlm and mlx-lm under gmlx._vendor. Hide any installed
# stock copy, so a stray import fails here as it does without one.
import stock_blocker  # noqa: E402

stock_blocker.install()

# The logic tests touch only small mx array ops (transforms,
# config-synth instantiation) and never dispatch a kquant kernel, so they
# can run on the CPU device. Set KQUANT_FORCE_CPU=1 in environments without
# a usable Metal GPU (e.g. CI) to keep them off the GPU path.
# The switch comes before anything imports a module that makes a stream:
# the copied mlx-lm and mlx-vlm generate modules and gmlx.spec.helpers make
# their generation stream at import, on the default device of that moment.
# pytest imports the conftest of a directory named on the command line
# before pytest_configure runs, and host_box.install imports the copied
# mlx-vlm. gmlx first, as the console entry point does; the import loads
# no MLX.
if os.environ.get("KQUANT_FORCE_CPU"):
    import gmlx  # noqa: E402,F401
    import mlx.core as mx  # noqa: E402

    mx.set_default_device(mx.cpu)

import host_box  # noqa: E402


def _private_basetemp(config) -> None:
    """Give a pytest run from inside a test its own temp root. pytest runs
    that share the default root race in their exit cleanup: two unlink the
    same dead ``pytest-current`` link, and the second fails a child whose
    tests passed. The outer run marks the environment; xdist workers take
    their root from the controller."""
    if (os.environ.get("GMLX_PYTEST_OUTER")
            and not hasattr(config, "workerinput")
            and config.option.basetemp is None):
        root = tempfile.mkdtemp(prefix="pytest-inner-")
        config.option.basetemp = root
        config.add_cleanup(lambda: shutil.rmtree(root, ignore_errors=True))
    os.environ.setdefault("GMLX_PYTEST_OUTER", "1")


def _private_cache() -> None:
    """Give the run a cache folder of its own, so no test, and no process
    a test starts, writes the cache folder of the user running the suite:
    the header-meta cache, the prefix store and every other gmlx cache
    follow XDG_CACHE_HOME. Under /tmp, as the socket paths in it must stay
    short. It is removed at exit after every writer a test leaves for the
    exit, such as the chat's prompt history, since exit handlers run last
    to first."""
    import atexit

    root = os.path.realpath(tempfile.mkdtemp(prefix="gmlx-xc-", dir="/tmp"))
    os.environ["XDG_CACHE_HOME"] = root
    atexit.register(shutil.rmtree, root, True)


def pytest_configure(config):
    _private_basetemp(config)
    # Every test sees the CI runner unless it declares a Mac with
    # host_gb (host_box.py). Before anything reads the device.
    import host_box

    host_box.install()
    _switch_on_fetch()
    config.addinivalue_line(
        "markers", "host_gb(n): the test runs on a simulated Mac of n GiB")

    # Each directory's paths together, or pytest 9.1 hides a conftest's
    # fixtures from a directory named twice (arg_order.py).
    import arg_order

    config.args[:] = arg_order.grouped(config.args)

    # It lists the blocked imports and fails the run on any.
    config.pluginmanager.register(stock_blocker, "stock_blocker")

    # No test writes to the user's Hugging Face cache (hf_cache_guard.py).
    import hf_cache_guard

    # The first process of the run keeps the user's XDG_CACHE_HOME before
    # the move below; xdist workers start with the moved one and guard
    # from the value kept.
    os.environ.setdefault(hf_cache_guard.USER_CACHE_ENV, os.environ.get("XDG_CACHE_HOME", ""))
    hf_cache_guard.install(hf_cache_guard.users_environ(os.environ))
    _private_cache()

    # gmlx first, as the console entry point does. The import loads no MLX.
    import gmlx  # noqa: F401

    # Every test hands the process back as it found it (process_state.py).
    import process_state

    process_state.start_session()

    # Track every daemon read pool so the autouse fixture below can shut
    # down the ones a test leaks. Leaked pools park their workers in
    # queue.get forever; past ~100 live threads faulthandler truncates
    # fatal-error dumps, cutting off the main thread's stack (the one that
    # names the crashing test).
    import gmlx.stream.feeder_common as feeder_common

    orig_init = feeder_common.DaemonPool.__init__

    def tracking_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        _read_pools.append(self)

    feeder_common.DaemonPool.__init__ = tracking_init


_read_pools: list = []


# Every test hands the process back as it found it (process_state.py).
# pytest sets up a test's fixtures in scope order, the wider scopes first.
# The capture runs as the first function-scoped fixture sets up, whatever
# the fixture names, and the restore runs as an item finalizer registered
# then: after the teardown of every function-scoped fixture, and before
# the teardown of any wider one. Restore covers the test and its
# function-scoped fixtures. Class-, module- and session-scoped fixtures
# set up outside the capture, so what they change stays for the tests
# that share them, and what their own teardown does not undo persists
# until the end-of-run check. The copied mlx-vlm bindings a VLM load wraps
# also come back at the end of each module (_restore_vlm_bindings).
_awaiting_capture = None


_CAPTURED = pytest.StashKey[dict]()
# (test node id or "<module node id> (module end)", fields restore
# changed), kept under GMLX_TEST_STATE_REPORT=1.
_restored: list = []


def _hand_back_process_state(item) -> None:
    import process_state

    state = item.stash[_CAPTURED] = process_state.capture()

    def restore():
        process_state.note_kq_env(state, item.nodeid)
        changed = process_state.restore(state)
        if changed and _state_report():
            _restored.append((item.nodeid, changed))

    item.addfinalizer(restore)


@pytest.fixture(autouse=True, scope="module")
def _restore_vlm_bindings(request):
    """load_vlm_model and the serve patches wrap the copied mlx-vlm render
    functions and input builders for the whole process. A module or class
    fixture that runs one sets up outside every test's capture, so each
    module hands them back as it found them."""
    import process_state

    saved = process_state.vlm_bindings()
    yield
    changed = process_state.put_back(saved)
    if changed and _state_report():
        _restored.append((f"{request.node.nodeid} (module end)", changed))


def _state_report() -> bool:
    import process_state

    return process_state.SESSION["env"].get("GMLX_TEST_STATE_REPORT") == "1"


def pytest_terminal_summary(terminalreporter):
    if not _state_report():
        return
    terminalreporter.section("process state restored")
    if not _restored:
        terminalreporter.write_line("no test changed the process state")
    for nodeid, changed in _restored:
        terminalreporter.write_line(f"{nodeid}: {', '.join(changed)}")


# Its own name, so the plain hook that skips the kvarn tests stays a plain
# hook: a skip raised there runs inside every plugin's setup wrapper, whose
# teardown then finds what its setup left.
@pytest.hookimpl(wrapper=True, tryfirst=True, specname="pytest_runtest_setup")
def pytest_runtest_setup_capture(item):
    global _awaiting_capture
    _awaiting_capture = item
    try:
        result = yield
    except BaseException:
        # Setup stopped. A capture it made still restores at teardown.
        _awaiting_capture = None
        raise
    if _awaiting_capture is item:
        # A test with no function-scoped fixture.
        _awaiting_capture = None
        _hand_back_process_state(item)
    return result


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_fixture_setup(fixturedef, request):
    global _awaiting_capture
    item = _awaiting_capture
    if item is not None and fixturedef.scope == "function":
        _awaiting_capture = None
        _hand_back_process_state(item)
    if fixturedef.scope == "function":
        return (yield from _noting_real_files(fixturedef))
    # A wider fixture sets up and tears down outside the capture of every
    # test, so its KQ_* keys are recorded under its own name, around its
    # setup here and around its teardown below.
    import process_state

    before = {"env": dict(os.environ)}
    try:
        return (yield from _noting_real_files(fixturedef))
    finally:
        process_state.note_kq_env(before, _fixture_name(fixturedef))
        # Added after the fixture's own teardown, so it runs first.
        fixturedef.addfinalizer(
            lambda: _before_teardown.__setitem__(
                fixturedef, {"env": dict(os.environ)}))


# The environment as each wider fixture's teardown starts.
_before_teardown: dict = {}

# The fixtures whose own setup called a gate helper (host_box.real_files),
# such as a module fixture that reads image_dir(). A gate fixture itself
# carries host_box.gate.
_real_file_fixtures: set = set()


def _noting_real_files(fixturedef):
    # Counts a gate the fixture calls and a gate fixture it depends on, as
    # pytest fetches its arguments inside this hook. Either way the fixture
    # finds model files on this Mac.
    import host_box

    gates = host_box.gates
    try:
        return (yield)
    finally:
        if host_box.gates != gates:
            _real_file_fixtures.add(fixturedef)


def _real_file_fixture(fixturedef) -> bool:
    import host_box

    return host_box.is_gate(fixturedef.func) or fixturedef in _real_file_fixtures


def _reads_real_files(item) -> bool:
    """Marked integration, or a fixture in its closure finds model files on
    this Mac. A gate the test reaches as it runs switches it then."""
    if item.get_closest_marker("integration") is not None:
        return True
    info = getattr(item, "_fixtureinfo", None)
    if info is None:
        return False
    return any(defs and _real_file_fixture(defs[-1])
               for defs in info.name2fixturedefs.values())


def _fetching_real_files(request, argname: str) -> bool:
    """The fixture just fetched, or one it depends on, finds model files.
    Its dependencies were fetched with it, so they are in the request's
    table even when the fixture came from the cache. Without that private
    table (a later pytest), only the setup rule switches a test."""
    defs = getattr(request, "_fixture_defs", None)
    if not isinstance(defs, dict):
        return False
    todo, seen = [argname], set()
    while todo:
        name = todo.pop()
        fixturedef = defs.get(name)
        if name in seen or fixturedef is None:
            continue
        seen.add(name)
        if _real_file_fixture(fixturedef):
            return True
        todo.extend(fixturedef.argnames)
    return False


def _switch_on_fetch() -> None:
    # pytest fills every fixture a test requests through getfixturevalue,
    # and a body or fixture fetches one by name through it too. A cached
    # fixture runs no setup, so the fetch is where a gate fixture switches
    # the test to this Mac, however it was reached.
    fetch = pytest.FixtureRequest.getfixturevalue

    def getfixturevalue(self, argname):
        value = fetch(self, argname)
        if _fetching_real_files(self, argname):
            import host_box

            host_box.real_files()
        return value

    getfixturevalue.__doc__ = fetch.__doc__
    pytest.FixtureRequest.getfixturevalue = getfixturevalue


def _fixture_name(fixturedef) -> str:
    where = f"{fixturedef.baseid}::" if fixturedef.baseid else ""
    return f"{where}{fixturedef.argname} ({fixturedef.scope} fixture)"


@pytest.hookimpl(tryfirst=True)
def pytest_fixture_post_finalizer(fixturedef, request):
    before = _before_teardown.pop(fixturedef, None)
    if before is not None:
        import process_state

        process_state.note_kq_env(before, _fixture_name(fixturedef))


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_call(item):
    # A KQ_* key set by a fixture shows before the call, and one the test
    # sets through monkeypatch until its teardown.
    import process_state

    state = item.stash.get(_CAPTURED, None)
    if state is not None:
        process_state.note_kq_env(state, item.nodeid)
    try:
        return (yield)
    finally:
        if state is not None:
            process_state.note_kq_env(state, item.nodeid)


_END_OF_RUN = "test_process_state.py::test_the_run_ends_on_production_numerics"


@pytest.hookimpl(tryfirst=True)
def pytest_collection_finish(session):
    # The production-numerics check reads the state the whole run left, so
    # it runs last. The --ff, --nf and --lf reorders are wrappers around
    # pytest_collection_modifyitems that run after every plain hook, a
    # trylast one included, so the move waits until that hook returns.
    items = session.items
    last = [i for i in items if i.nodeid.endswith(_END_OF_RUN)]
    if last:
        items[:] = [i for i in items if i not in last] + last


def pytest_collection_modifyitems(config, items):
    # An integration test decodes real models for as long as it needs.
    if config.pluginmanager.hasplugin("timeout"):
        for item in items:
            if item.get_closest_marker("integration"):
                item.add_marker(pytest.mark.timeout(0))


@pytest.fixture(autouse=True)
def _kq_env_reads_live():
    # A model that records kq graphs turns on kq's cache of KQ_* reads for
    # the process; the next test reads its levers fresh, and its first
    # record turns the cache on again (gmlx.models.kq_levers).
    yield
    kq = sys.modules.get("mlx_kquant")
    if kq is not None and hasattr(kq, "env_cache"):
        kq.env_cache(False)
    levers = sys.modules.get("gmlx.models.kq_levers")
    if levers is not None:
        levers._ON[0] = False


@pytest.fixture(autouse=True)
def _row_cache_bound_stays_out_of_the_process(monkeypatch):
    # A streamed table's first row read sets mlx-kquant's row cache bound
    # in the environment, which kq reads once: a test's read sets a copy,
    # and the process keeps its own bound.
    import gmlx.stream.table_stream as ts

    monkeypatch.setattr(ts, "_KQ_ENV", dict(os.environ))
    yield


@pytest.fixture(autouse=True)
def _no_hf_cache_writes():
    # The guard refuses each write; this fails the test that tried one,
    # even when its code caught the error.
    import hf_cache_guard

    start = len(hf_cache_guard.WRITES)
    yield
    failure = hf_cache_guard.failure(hf_cache_guard.take(start))
    if failure:
        pytest.fail(failure, pytrace=False)


def pytest_sessionfinish(session, exitstatus):
    # A write outside any test, as by a wider fixture, fails the run.
    import hf_cache_guard

    failure = hf_cache_guard.failure(hf_cache_guard.take(0))
    if failure:
        print(f"\n{failure}", file=sys.stderr)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.hookimpl(tryfirst=True, specname="pytest_runtest_setup")
def pytest_runtest_setup_host(item):
    # A test on model files from this Mac never runs in CI, so it sees this
    # Mac. A host_gb on its module is for the module's unit rows; one on
    # the test or its class would price for another machine, so it fails.
    # Else the Mac a test declares, else the CI runner. Set before any
    # fixture, module-scoped ones included, reads the device.
    import host_box

    marks = [(isinstance(node, (pytest.Function, pytest.Class)), mark)
             for node, mark in item.iter_markers_with_node("host_gb")]
    if _reads_real_files(item):
        host_box.use_real()
        own = [mark for on_test, mark in marks if on_test]
        if own:
            pytest.fail(f"{item.nodeid} reads model files from this Mac, so "
                        f"it runs on this Mac: remove its host_gb"
                        f"({own[0].args[0]})", pytrace=False)
    elif marks:
        on_test, mark = marks[0]
        host_box.use(*host_box.mac(mark.args[0]), declared=on_test)
    else:
        host_box.use(*host_box.default())


@pytest.fixture
def empty_hf_cache(monkeypatch, tmp_path):
    """An empty scratch Hugging Face cache, so a repo id is not cached,
    whatever the cache of the user running the suite holds."""
    from huggingface_hub import constants

    cache = str(tmp_path / "hf")
    monkeypatch.setenv("HF_HUB_CACHE", cache)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", cache)


@pytest.fixture(autouse=True)
def _no_frozen_heap():
    # A frozen heap never frees the cycles it holds, so a test that
    # freezes must unfreeze. Python 3.12 counts its immortal objects as
    # frozen, so the check is against the count at the start.
    import gc
    before = gc.get_freeze_count()
    yield
    if gc.get_freeze_count() > before:
        gc.unfreeze()
        gc.collect()
        pytest.fail("the test left the heap frozen (gc.freeze without "
                    "gc.unfreeze)")


@pytest.fixture(autouse=True)
def _shutdown_read_pools():
    n = len(_read_pools)
    yield
    # Only the pools this test created. A module or session fixture is set
    # up before this one, so the pools of a model it shares stay open for
    # the next test, and its own teardown closes them.
    # wait=False: a deliberately wedged worker (feeder wedge tests) never
    # takes its poison pill; joining it would hang the suite.
    while len(_read_pools) > n:
        _read_pools.pop().shutdown(wait=False)


@pytest.fixture(scope="session")
@host_box.gate
def gguf_dir() -> Path:
    d = os.environ.get("KQUANT_TEST_GGUF_DIR")
    if not d:
        pytest.skip("set KQUANT_TEST_GGUF_DIR to a dir of *.gguf to run integration tests")
    p = Path(d).expanduser()
    if not p.is_dir():
        pytest.skip(f"KQUANT_TEST_GGUF_DIR={d!r} is not a directory")
    return p


@pytest.fixture(scope="session")
@host_box.gate
def llamacpp_bin() -> str:
    b = os.environ.get("KQUANT_LLAMACPP_BIN")
    if not b:
        pytest.skip("set KQUANT_LLAMACPP_BIN to a llama.cpp completion binary for parity tests")
    if not Path(b).expanduser().is_file():
        pytest.skip(f"KQUANT_LLAMACPP_BIN={b!r} not found")
    b = str(Path(b).expanduser())
    # Parity tests drive one-shot completions via -no-cnv. Newer llama.cpp
    # builds split that out of llama-cli (interactive-only) into
    # llama-completion; catch the wrong binary here, not 20 minutes into a run.
    import subprocess
    try:
        help_text = subprocess.run(
            [b, "--help"], capture_output=True, text=True, timeout=30,
        ).stdout
    except Exception as e:
        pytest.skip(f"KQUANT_LLAMACPP_BIN={b!r} --help failed: {e}")
    if "-no-cnv" not in help_text:
        pytest.fail(
            f"KQUANT_LLAMACPP_BIN={b!r} does not support -no-cnv (interactive-"
            f"only llama-cli?) - point it at llama-completion instead")
    return b


@pytest.fixture(scope="session")
def gguf_index(gguf_dir) -> dict:
    """Map ``general.architecture`` -> list of GGUF paths found under the test dir.

    Reads only the header of each shard-0 GGUF (cheap). Split shards collapse to
    their first shard. Lets a parity test ask for "a gemma2 model" without hard-
    coding filenames.
    """
    from gmlx.load.headerscan import scan_gguf

    index: dict[str, list[str]] = {}
    for path in sorted(gguf_dir.rglob("*.gguf")):
        name = path.name
        # skip non-first split shards and multimodal projectors
        if "-of-" in name and not ("00001-of-" in name or "-00001-of" in name):
            continue
        if "mmproj" in name:
            continue
        try:
            kv = scan_gguf(str(path), include_tensors=False).kv
            arch = kv.get("general.architecture")
            if arch is None:
                continue
            # Mixtral ships under general.architecture='llama' + an expert count;
            # index it as 'mixtral' so a parity test can select it distinctly from
            # a dense Llama (the loader still routes model_type=mixtral via the
            # same metadata signal).
            if arch == "llama" and int(kv.get("llama.expert_count") or 0) > 0:
                arch = "mixtral"
        except Exception:
            continue
        index.setdefault(arch, []).append(str(path))
    if not index:
        pytest.skip(f"no readable *.gguf found under {gguf_dir}")
    # Deterministic pick order: non-embedding/rerank names first, then smallest.
    # Generation-parity tests asking for e.g. "qwen3" must not land on an
    # embedding checkpoint that happens to sort or size first.
    for paths in index.values():
        paths.sort(key=lambda s: (
            ("embed" in Path(s).name.lower() or "rerank" in Path(s).name.lower()),
            Path(s).stat().st_size,
        ))
    return index


@pytest.fixture(scope="session")
def _isolated_root(tmp_path_factory) -> str:
    # The folders of the two fixtures below. A numbered folder, as
    # tmp_path makes, costs a listing of its parent, so they stay out of it.
    return str(tmp_path_factory.mktemp("isolated", numbered=False))


@pytest.fixture(autouse=True)
def _isolated_xdg_data(_isolated_root, monkeypatch):
    # Chat autosave writes sessions under $XDG_DATA_HOME/gmlx/chats; keep
    # every test away from the user's real data dir.
    monkeypatch.setenv("XDG_DATA_HOME", tempfile.mkdtemp(prefix="xdg-data", dir=_isolated_root))


@pytest.fixture(autouse=True)
def _isolated_comfyui_record(_isolated_root, monkeypatch):
    # `gmlx serve` and `gmlx launch comfyui` read and write the ComfyUI
    # install record; keep every test away from the user's real one.
    folder = tempfile.mkdtemp(prefix="comfyui", dir=_isolated_root)
    monkeypatch.setenv("GMLX_COMFY_SETTINGS", os.path.join(folder, "comfyui.json"))


@pytest.fixture(autouse=True)
def _isolated_cluster_env(monkeypatch):
    # GMLX_CLUSTER=0 in the caller's shell turns the cluster off in every
    # process the suite starts; the other two let nodes with different
    # gmlx source link and append every stage to a CSV file. Each test
    # starts with all three unset, and so do the children it starts. A
    # test that wants one sets it itself.
    for k in ("GMLX_CLUSTER", "GMLX_CLUSTER_ALLOW_SKEW", "GMLX_CLUSTER_LOG"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture(autouse=True)
def _isolated_share_history(monkeypatch):
    # Launch keeps its share history under ~/.local/share whatever
    # XDG_DATA_HOME says, and most tests keep the real home folder. Here it
    # follows XDG_DATA_HOME, as the rest of the launch data does, so no test
    # reads or writes the share history of the real user.
    from gmlx.container import state
    monkeypatch.setattr(state, "history_path", state.data_path)


@pytest.fixture(autouse=True)
def _isolated_server_max_tokens(monkeypatch):
    # `_serve` sets MLX_VLM_MAX_TOKENS in the process environment; restore it
    # after each test so one server test cannot change another's default.
    monkeypatch.setenv("MLX_VLM_MAX_TOKENS", "0")
    monkeypatch.delenv("MLX_VLM_MAX_TOKENS")


@pytest.fixture(autouse=True)
def _no_live_server(monkeypatch):
    # chat's automatic --server gate probes the box's managed server; a
    # live server on the dev machine must not flip test behavior. Tests
    # that want the probe up re-patch it locally.
    import gmlx.commands.launch as _launch
    monkeypatch.setattr(_launch, "_server_ready",
                        lambda base_url, api_key=None: False)
    # A config write never reloads a server on the dev machine; tests of the
    # HTTP reload take the function at import and patch it back.
    import gmlx.serve.lifecycle as _lifecycle
    monkeypatch.setattr(_lifecycle, "reload_over_http", lambda path: None)


@pytest.fixture(autouse=True)
def _fresh_local_config_note(monkeypatch):
    # The ./gmlx.yaml line prints once per process; every test sees its own.
    import gmlx.config as _config
    monkeypatch.setattr(_config, "_local_config_noted", False)


@pytest.fixture(autouse=True)
def _fresh_governor_band():
    # A governor test can leave _STATS["band"] non-green in the worker process,
    # which blocks deferred_clear.can_defer() in later tests.
    yield
    gov = sys.modules.get("gmlx.serve.governor")
    if gov is not None and isinstance(getattr(gov, "_STATS", None), dict):
        gov._STATS["band"] = "green"


def pytest_runtest_setup(item):
    ops = item.get_closest_marker("needs_kvarn_ops") is not None
    row_ends = item.get_closest_marker("needs_kvarn_row_ends") is not None
    if not (ops or row_ends):
        return
    from gmlx.cache import kvarn_sdpa

    reason = kvarn_sdpa._probe()
    if reason:
        pytest.skip(f"kvarn ops unavailable: {reason}")
    if row_ends and not kvarn_sdpa._probe_row_ends():
        pytest.skip("kvarn per-row ends need mlx-kquant 0.4.9 or later")


@pytest.fixture
def kvarn_ops_ok(monkeypatch):
    """kvarn eligibility without the Metal kernels: the resolver reads the
    ops probe (and the per-row ends version gate), and the env knobs start
    clear."""
    from gmlx.cache import kvarn_sdpa

    monkeypatch.setattr(kvarn_sdpa, "_probe_result", (None,))
    monkeypatch.setattr(kvarn_sdpa, "_row_ends_result", (True,))
    for k in ("GMLX_KVARN", "GMLX_KVARN_BITS", "KV_BITS", "KV_TAIL_TOKENS",
              "KV_QUANT_SCHEME"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def kvarn_apc_arms(monkeypatch):
    """install_kvarn_apc for one test: the APC arms it rebinds are pinned
    first, so the wrap does not outlive the test."""
    from gmlx.cache import kvarn_apc
    from helpers import pin_apc_arms

    apc = pin_apc_arms(monkeypatch)
    monkeypatch.setattr(apc, kvarn_apc._FLAG, False, raising=False)
    kvarn_apc.install_kvarn_apc()
