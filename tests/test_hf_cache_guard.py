"""The suite's guard against writes to the user's Hugging Face cache
(hf_cache_guard.py), checked on a guarded folder under tmp_path, and the
run's own cache folder (conftest.py)."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import hf_cache_guard

_TESTS = Path(__file__).resolve().parent

_EXIT_WRITER = """
import atexit, os, pathlib

def test_a_writer_left_for_the_exit():
    cache = pathlib.Path(os.environ["XDG_CACHE_HOME"])
    pathlib.Path(os.environ["GMLX_TEST_SEEN"]).write_text(str(cache))
    atexit.register(lambda: (cache / "gmlx").mkdir(parents=True, exist_ok=True))
"""


def test_the_runs_cache_folder_is_gone_after_a_writer_left_for_the_exit(tmp_path):
    """A test may leave a writer that runs at exit, as the chat's prompt
    history does. The run's own cache folder goes after it, so a run
    leaves none behind. Runs a fresh pytest process with the suite's
    conftest as its plugin, on the gmlx this run imported."""
    import gmlx

    (tmp_path / "test_inner.py").write_text(_EXIT_WRITER)
    seen = tmp_path / "seen"
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    env["PYTHONPATH"] = os.pathsep.join(p for p in (
        str(_TESTS), str(Path(gmlx.__file__).resolve().parent.parent),
        os.environ.get("PYTHONPATH")) if p)
    env["GMLX_TEST_SEEN"] = str(seen)
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "-p", "conftest", "--basetemp", str(tmp_path / "inner-tmp"),
         "test_inner.py"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:]
    cache = seen.read_text()
    assert cache != os.environ["XDG_CACHE_HOME"]
    assert not os.path.exists(cache)


@pytest.fixture
def guarded(monkeypatch, tmp_path):
    """A folder the guard treats as the user's cache, with one file in it.
    The writes refused in it are taken, so they fail no test."""
    root = tmp_path / "hf"
    (root / "hub").mkdir(parents=True)
    (root / "hub" / "kept").write_text("x")
    monkeypatch.setattr(hf_cache_guard, "ROOTS", (str(root) + os.sep,))
    start = len(hf_cache_guard.WRITES)
    yield root
    hf_cache_guard.take(start)


def test_the_guard_is_on_for_the_users_cache():
    """The guard covers the cache that the user's environment names, by
    the XDG_CACHE_HOME the first process of the run kept before the suite
    moved it to a folder of its own (conftest.py): HF_HOME, by default in
    the user's cache folder."""
    user = os.environ[hf_cache_guard.USER_CACHE_ENV]
    home = os.path.expanduser(os.environ.get("HF_HOME") or os.path.join(
        user or "~/.cache", "huggingface"))
    assert os.path.realpath(home) + os.sep in hf_cache_guard.ROOTS
    private = os.path.realpath(os.environ["XDG_CACHE_HOME"]) + os.sep
    assert not any(r.startswith(private) for r in hf_cache_guard.ROOTS)


_HUB_WRITER = """
import os, pathlib

import pytest

import hf_cache_guard


@pytest.mark.parametrize("n", range(4))
def test_a_write_to_the_users_hub(n):
    with open(os.environ["GMLX_TEST_SEEN"], "a") as f:
        f.write(os.environ.get("PYTEST_XDIST_WORKER", "none") + "\\n")
    hub = pathlib.Path(os.environ["HOME"], ".cache", "huggingface", "hub")
    start = len(hf_cache_guard.WRITES)
    with pytest.raises(PermissionError):
        (hub / f"x{n}").write_text("x")
    assert hf_cache_guard.take(start)
"""


def test_an_xdist_worker_guards_the_users_cache(tmp_path):
    """Run as CI runs it, in xdist workers with HF_HOME and XDG_CACHE_HOME
    unset, a write to the default cache of the user running the suite is
    refused in each worker: the workers start after the suite moved
    XDG_CACHE_HOME, and guard from the value the run kept. Runs a fresh
    pytest process with HOME under tmp_path and the suite's conftest as
    its plugin, on the gmlx this run imported. The plugin goes by a name
    of its own: a worker starts with the run's import path, where
    ``conftest`` names a conftest of a test folder."""
    pytest.importorskip("xdist")
    import gmlx

    home = tmp_path / "home"
    hub = home / ".cache" / "huggingface" / "hub"
    hub.mkdir(parents=True)
    (tmp_path / "test_inner.py").write_text(_HUB_WRITER)
    (tmp_path / "suite_conftest.py").symlink_to(_TESTS / "conftest.py")
    seen = tmp_path / "seen"
    drop = {"XDG_CACHE_HOME", "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE",
            hf_cache_guard.USER_CACHE_ENV}
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("PYTEST_") and k not in drop}
    env["HOME"] = str(home)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (
        str(tmp_path), str(_TESTS), str(Path(gmlx.__file__).resolve().parent.parent),
        os.environ.get("PYTHONPATH")) if p)
    env["GMLX_TEST_SEEN"] = str(seen)
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "-p", "suite_conftest", "-n", "2", "--basetemp", str(tmp_path / "inner-tmp"),
         "test_inner.py"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:]
    workers = seen.read_text().split()
    assert len(workers) == 4 and all(w.startswith("gw") for w in workers)
    assert os.listdir(hub) == []


@pytest.mark.parametrize("write", [
    lambda r: open(r / "hub" / "new", "w"),
    lambda r: open(r / "hub" / "kept", "a"),
    lambda r: os.open(r / "hub" / "new", os.O_WRONLY | os.O_CREAT),
    lambda r: os.makedirs(r / "hub" / "models--a--b" / "refs"),
    lambda r: os.symlink("kept", r / "hub" / "link"),
    lambda r: os.replace(r / "hub" / "kept", r / "hub" / "moved"),
    lambda r: os.remove(r / "hub" / "kept"),
    lambda r: shutil.rmtree(r / "hub"),
    lambda r: os.utime(r / "hub" / "kept"),
], ids=["open-w", "open-a", "os-open", "makedirs", "symlink", "replace",
        "remove", "rmtree", "utime"])
def test_a_write_in_the_cache_is_refused_and_recorded(guarded, write):
    start = len(hf_cache_guard.WRITES)
    with pytest.raises(PermissionError, match="make a cache under tmp_path"):
        write(guarded)
    writes = hf_cache_guard.take(start)
    assert writes and all(p.startswith(str(guarded)) for _, p in writes)
    assert "were refused" in hf_cache_guard.failure(writes)
    assert (guarded / "hub" / "kept").read_text() == "x"


@pytest.mark.parametrize("make", [
    lambda r: os.makedirs(r / "hub", exist_ok=True),
    lambda r: (r / "hub").mkdir(exist_ok=True),
    lambda r: os.makedirs(r, exist_ok=True),
], ids=["makedirs", "path-mkdir", "makedirs-root"])
def test_a_folder_made_where_it_exists_writes_nothing_and_passes(guarded, make):
    # huggingface_hub makes its cache folders with exist_ok, and where a
    # folder exists the call writes nothing.
    start = len(hf_cache_guard.WRITES)
    make(guarded)
    assert hf_cache_guard.take(start) == []


def test_a_write_from_outside_into_the_cache_is_refused(guarded, tmp_path):
    (tmp_path / "out").write_text("y")
    with pytest.raises(PermissionError):
        shutil.copyfile(tmp_path / "out", guarded / "hub" / "copy")
    with pytest.raises(PermissionError):
        os.rename(tmp_path / "out", guarded / "hub" / "moved")
    assert sorted(os.listdir(guarded / "hub")) == ["kept"]


def test_reads_and_writes_beside_the_cache_pass(guarded, tmp_path):
    start = len(hf_cache_guard.WRITES)
    assert (guarded / "hub" / "kept").read_text() == "x"
    assert os.listdir(guarded / "hub") == ["kept"]
    beside = tmp_path / "hf-other"
    beside.mkdir()
    (beside / "f").write_text("z")
    assert hf_cache_guard.WRITES[start:] == []
    assert hf_cache_guard.failure([]) is None


@pytest.mark.parametrize("env,expect", [
    ({}, ["~/.cache/huggingface", "~/.cache/huggingface/hub"]),
    ({"HF_HOME": "/h"}, ["/h", "/h/hub"]),
    ({"HF_HOME": "/h", "HF_HUB_CACHE": "/c"}, ["/h", "/c"]),
    ({"XDG_CACHE_HOME": "/x"}, ["/x/huggingface", "/x/huggingface/hub"]),
    ({"HUGGINGFACE_HUB_CACHE": "/old"}, ["~/.cache/huggingface", "/old"]),
    # The suite's own XDG_CACHE_HOME, with the user's kept or kept unset.
    ({"XDG_CACHE_HOME": "/run", hf_cache_guard.USER_CACHE_ENV: "/x"},
     ["/x/huggingface", "/x/huggingface/hub"]),
    ({"XDG_CACHE_HOME": "/run", hf_cache_guard.USER_CACHE_ENV: ""},
     ["~/.cache/huggingface", "~/.cache/huggingface/hub"]),
])
def test_the_guarded_folders_follow_the_environment(env, expect):
    want = set()
    for e in expect:
        e = os.path.expanduser(e)
        want |= {os.path.abspath(e) + os.sep, os.path.realpath(e) + os.sep}
    assert set(hf_cache_guard.roots(hf_cache_guard.users_environ(env))) == want
