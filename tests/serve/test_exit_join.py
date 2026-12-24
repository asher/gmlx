"""The serve worker is stopped and joined at interpreter exit, ahead of the
finalization: a thread that ran a compiled MLX function and is still alive
then crashes the exit when it ends (docs/upstream-defects.md). A stop's
SIGTERM exits through atexit. No model is loaded."""

from __future__ import annotations

import gc
import importlib
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from gmlx.serve import exit_join

pytest.importorskip("gmlx._vendor.mlx_vlm")

_GEN = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
ROOT = str(Path(__file__).resolve().parents[2])


@pytest.fixture
def hooks(monkeypatch):
    """The exit hooks registered, in place of atexit's, in order."""
    seen = []
    monkeypatch.setattr(exit_join.atexit, "register", seen.append)
    monkeypatch.setattr(
        exit_join.atexit, "unregister",
        lambda fn: seen.__setitem__(slice(None),
                                    [h for h in seen if h is not fn]))
    monkeypatch.setattr(exit_join, "_stops", [])
    monkeypatch.setattr(exit_join, "_hooked", False)
    monkeypatch.setattr(exit_join, "_exiting", False)
    monkeypatch.setattr(exit_join, "_left", False)
    monkeypatch.setattr(exit_join, "_code", 1)
    monkeypatch.setattr(exit_join, "_also", [])
    return seen


def test_the_generation_worker_is_stopped_and_joined_at_exit(monkeypatch,
                                                             hooks):
    # The worker runs a compiled function, so its thread holds a compile
    # cache, then waits for requests as the serve loop does.
    def run(self):
        double = mx.compile(lambda x: x * 2 + 1)
        mx.eval(double(mx.ones(4)))
        self._ready.set()
        while self.requests.get() is not None or not self._stop:
            pass

    monkeypatch.setattr(_GEN.ResponseGenerator, "_run", run)
    rg = _GEN.ResponseGenerator("model")
    try:
        assert rg._ready.wait(10) and rg._thread.is_alive()
        assert hooks == [exit_join._stop_all]
        hooks[0]()
        assert not rg._thread.is_alive()
    finally:
        rg.stop_and_join(timeout=5)


def test_a_stuck_worker_is_logged_and_a_second_ctrl_c_ends_the_join(
        monkeypatch, hooks, caplog):
    # A worker stuck in a request: the join times out with one line naming
    # the thread, and a Ctrl-C during the exit's join leaves the hook, so
    # atexit goes on to the finalization.
    release = threading.Event()
    monkeypatch.setattr(_GEN.ResponseGenerator, "_run",
                        lambda self: (self._ready.set(), release.wait(30)))
    rg = _GEN.ResponseGenerator("model")
    prior = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with caplog.at_level(logging.WARNING):
            rg.stop_and_join(timeout=0.1)
        assert [r.getMessage() for r in caplog.records
                if r.name == _GEN.logger.name] == [
            "gmlx-generation model still draining in-flight requests after "
            "0.1 s; letting it finish in the background."]
        later = []
        exit_join.stop_at_exit(lambda timeout: later.append(1))
        threading.Timer(0.3, signal.pthread_kill,
                        (threading.main_thread().ident, signal.SIGINT)).start()
        # The Ctrl-C comes during the join: the hook ends there, well before
        # the join's timeout, so the worker after it is not stopped.
        t0 = time.monotonic()
        with pytest.raises(KeyboardInterrupt):
            hooks[0]()
        assert time.monotonic() - t0 < exit_join._JOIN_S / 2 and not later
    finally:
        signal.signal(signal.SIGINT, prior)
        release.set()
        rg._thread.join(5)


def test_the_exit_joins_end_at_their_total_and_name_each_worker_left(
        monkeypatch, hooks, caplog):
    # Workers stuck in a request: each gets its join or what is left of
    # the exit's total, none once that is spent, and each one not joined
    # is logged by name, so a stop's exit ends before serve stop's SIGKILL.
    monkeypatch.setattr(exit_join, "_JOIN_S", 0.4)
    monkeypatch.setattr(exit_join, "_EXIT_JOIN_S", 0.6)
    # The exit's clock moves by each join's timeout, as a stuck worker's
    # join takes it, so the budget each gets does not hang on machine load.
    clock = [100.0]
    monkeypatch.setattr(exit_join, "time",
                        SimpleNamespace(monotonic=lambda: clock[0]))
    stop = _GEN.ResponseGenerator.stop_and_join

    def timed_stop(self, timeout=10.0):
        try:
            return stop(self, timeout)
        finally:
            clock[0] += timeout

    monkeypatch.setattr(_GEN.ResponseGenerator, "stop_and_join", timed_stop)
    release = threading.Event()
    monkeypatch.setattr(_GEN.ResponseGenerator, "_run",
                        lambda self: (self._ready.set(), release.wait(30)))
    gens = [_GEN.ResponseGenerator(f"m{i}") for i in range(3)]
    try:
        assert hooks == [exit_join._stop_all]
        with caplog.at_level(logging.WARNING):
            hooks[0]()
        msgs = [r.getMessage() for r in caplog.records
                if r.name == _GEN.logger.name]
        assert len(msgs) == 3, msgs
        tail = (" s at exit; exiting without it, so its prompt cache stores "
                "and APC disk writes may not finish.")
        waits = []
        for i, m in enumerate(msgs):
            head = f"gmlx-generation m{i} not joined after "
            assert m.startswith(head) and m.endswith(tail), m
            waits.append(float(m[len(head):-len(tail)]))
        assert waits == [0.4, pytest.approx(0.2), pytest.approx(0, abs=1e-9)]
    finally:
        release.set()
        for g in gens:
            g._thread.join(5)


def test_the_exit_hook_stops_each_live_worker_once(hooks):
    calls = []

    class Worker:
        def __init__(self, name):
            self.name = name

        def stop(self, timeout):
            calls.append(self.name)

    kept, dropped, late = Worker("kept"), Worker("dropped"), Worker("late")
    exit_join.stop_at_exit(kept.stop)
    exit_join.stop_at_exit(dropped.stop)
    del dropped
    gc.collect()
    # A registration drops the references of workers gone since.
    exit_join.stop_at_exit(late.stop)
    assert len(exit_join._stops) == 2
    assert hooks == [exit_join._stop_all]
    hooks[0]()
    hooks[0]()
    assert calls == ["kept", "late"]


def test_a_ready_worker_stops_before_the_hooks_its_load_registered(
        monkeypatch, hooks):
    # A stream's load registers exit hooks of its own (the feeder's and the
    # prefetcher's closes). atexit runs the last registered first, so once
    # the load is done the worker's stop moves behind them, or they would
    # close under a worker still running.
    def feeder_close():
        pass

    # A real load outlasts the constructor, which registers the stop.
    built = threading.Event()

    def load(self):
        assert built.wait(10)
        exit_join.atexit.register(feeder_close)

    monkeypatch.setattr(_GEN.ResponseGenerator, "_initialize_model", load)
    monkeypatch.setattr(_GEN, "is_diffusion_model", lambda model: True)
    monkeypatch.setattr(_GEN.ResponseGenerator, "_run_diffusion",
                        lambda self: None)
    rg = _GEN.ResponseGenerator("model")
    built.set()
    try:
        assert rg._ready.wait(10)
        rg._thread.join(10)
        assert hooks == [feeder_close, exit_join._stop_all]
    finally:
        rg.stop_and_join(timeout=5)


_SIGTERM_CHILD = """\
import atexit
import sys
from pathlib import Path

from gmlx.serve.server import _serve_uvicorn

out = Path(sys.argv[1])
atexit.register(lambda: (out / "atexit").write_text("ran"))


async def app(scope, receive, send):
    while True:
        msg = await receive()
        if msg["type"] == "lifespan.startup":
            (out / "ready").write_text("")
            await send({"type": "lifespan.startup.complete"})
        elif msg["type"] == "lifespan.shutdown":
            await send({"type": "lifespan.shutdown.complete"})
            return


_serve_uvicorn(app, host="127.0.0.1", port=0, log_level="warning")
"""


def test_a_sigterm_stop_exits_through_atexit(tmp_path):
    # gmlx serve stop sends SIGTERM. uvicorn shuts down, then raises the
    # signal again under the handler it found: the serve's must exit
    # through atexit (the workers' stops, the cache flushes), where the
    # default handler would end the process before it.
    proc = _child(_SIGTERM_CHILD, tmp_path)
    try:
        deadline = time.monotonic() + 30
        while not (tmp_path / "ready").exists():
            assert proc.poll() is None, proc.communicate()[1].decode()[-800:]
            assert time.monotonic() < deadline
            time.sleep(0.05)
        proc.send_signal(signal.SIGTERM)
        _, err = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == 128 + signal.SIGTERM, err.decode()[-800:]
    assert (tmp_path / "atexit").read_text() == "ran"


_LOADING_CHILD = """\
import importlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx

from gmlx.serve import exit_join
from gmlx.serve.server import _serve_uvicorn

gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
out = Path(sys.argv[1])


def run(self):
    if self.model_path == "loading":
        # A load that holds a compile cache and does not end.
        double = mx.compile(lambda x: x * 2 + 1)
        mx.eval(double(mx.ones(4)))
        while True:
            time.sleep(0.5)
    self._ready.set()
    while self.requests.get() is not None or not self._stop:
        pass
    (out / "stopped").write_text("")


gen.ResponseGenerator._run = run
ready = gen.ResponseGenerator("ready")
loading = gen.ResponseGenerator("loading")
assert ready._ready.wait(10)
# Work a user would miss: user data first (the assistant's queued memory
# writes, registered at serve start), then the rest (a page cache release,
# registered by a load, so later).


def note(name):
    with open(out / "at_exit", "a") as f:
        f.write(name + " ")


exit_join.at_exit(lambda: note("memories"), first=True)
exit_join.at_exit(lambda: note("sweep"))
# Queued work that Python's exit waits for before the atexit hooks: 30 s.


def work(i):
    time.sleep(0.5)
    with open(out / "drained", "a") as f:
        f.write(f"{i} ")


pool = ThreadPoolExecutor(1)
for i in range(60):
    pool.submit(work, i)


async def app(scope, receive, send):
    while True:
        msg = await receive()
        if msg["type"] == "lifespan.startup":
            (out / "ready").write_text("")
            await send({"type": "lifespan.startup.complete"})
        elif msg["type"] == "lifespan.shutdown":
            await send({"type": "lifespan.shutdown.complete"})
            return


_serve_uvicorn(app, host="127.0.0.1", port=0, log_level="warning")
"""


def _child(code, tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path)], env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def test_a_sigterm_during_a_load_ends_before_queued_work_drains(tmp_path):
    # A stop during a model load: the ready worker still stops (its held
    # stores and APC drain) and the at_exit hooks run, and the process ends
    # with 143 without waiting for a thread pool's queued work or
    # finalizing with the loader alive.
    proc = _child(_LOADING_CHILD, tmp_path)
    try:
        deadline = time.monotonic() + 30
        while not (tmp_path / "ready").exists():
            assert proc.poll() is None, proc.communicate()[1].decode()[-800:]
            assert time.monotonic() < deadline
            time.sleep(0.05)
        proc.send_signal(signal.SIGTERM)
        _, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    err = err.decode()
    assert proc.returncode == 128 + signal.SIGTERM, err[-800:]
    # The exit did not wait for the pool's queue to drain.
    drained = tmp_path / "drained"
    assert len(drained.read_text().split() if drained.exists() else []) < 60
    assert (tmp_path / "stopped").exists()
    assert (tmp_path / "at_exit").read_text().split() == ["memories", "sweep"]
    assert ("gmlx-generation loading still loading its model at exit; "
            "exiting without it.") in err


_LAST_HOOK_CHILD = """\
import atexit
import importlib
import sys
import threading
from pathlib import Path

out = Path(sys.argv[1])
atexit.register(lambda: (out / "earlier").write_text(""))
from gmlx.serve import exit_join

gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
atexit.register(lambda: (out / "later").write_text(""))
exit_join._JOIN_S = 0.2


def run(self):
    self._ready.set()
    threading.Event().wait()  # a request that does not end


gen.ResponseGenerator._run = run
worker = gen.ResponseGenerator("stuck")
assert worker._ready.wait(10)
exit_join.end_if_loading(5)
sys.exit(5)
"""


def test_an_exit_that_leaves_a_worker_running_ends_before_finalizing(
        tmp_path):
    # A worker whose join ran out is still running: the exit ends from the
    # hook registered at exit_join's import, after the hooks registered
    # since and with the serve's status, so the finalization never runs
    # with its thread alive.
    proc = _child(_LAST_HOOK_CHILD, tmp_path)
    try:
        _, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    err = err.decode()
    assert proc.returncode == 5, err[-800:]
    assert "gmlx-generation stuck not joined after 0.2 s at exit" in err
    assert (tmp_path / "later").exists()
    assert not (tmp_path / "earlier").exists()


_ERROR_CHILD = """\
import importlib
import time

import uvicorn

from gmlx.serve.server import _serve_uvicorn

gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")


def run(self):
    while True:
        time.sleep(0.5)  # a load that does not end


def fail(app, **kwargs):
    raise RuntimeError("the serve failed")


gen.ResponseGenerator._run = run
loading = gen.ResponseGenerator("loading")
uvicorn.run = fail
_serve_uvicorn(None)
"""


def test_an_error_that_ends_the_serve_during_a_load_is_logged(tmp_path):
    # The process ends before Python would print the error, so it is logged
    # with its traceback first.
    proc = _child(_ERROR_CHILD, tmp_path)
    try:
        _, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    err = err.decode()
    assert proc.returncode == 1, err[-800:]
    assert "the server stopped on an error with a model loading" in err
    assert "RuntimeError: the serve failed" in err


def test_exit_on_sigterm_preserves_ignored_and_custom_handlers():
    prior = signal.getsignal(signal.SIGTERM)

    def custom(signum, frame):
        return None

    try:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        exit_join.exit_on_sigterm()
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN

        signal.signal(signal.SIGTERM, custom)
        exit_join.exit_on_sigterm()
        assert signal.getsignal(signal.SIGTERM) is custom

        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        exit_join.exit_on_sigterm()
        installed = signal.getsignal(signal.SIGTERM)
        assert callable(installed) and installed is not custom
        with pytest.raises(SystemExit) as ei:
            installed(signal.SIGTERM, None)
        assert ei.value.code == 128 + signal.SIGTERM
    finally:
        if prior is not None:
            signal.signal(signal.SIGTERM, prior)


def test_residency_flush_all_registers_with_exit_join(monkeypatch):
    """install_gguf_residency_pool registers pool.flush_all via
    exit_join.at_exit without first=True so end_if_loading runs it after
    user-data hooks."""
    import types

    from gmlx.serve import residency

    pkg = types.ModuleType("gmlx._vendor.mlx_vlm.server")
    app = types.ModuleType("gmlx._vendor.mlx_vlm.server.app")
    rt = types.ModuleType("gmlx._vendor.mlx_vlm.server.runtime")
    rt.runtime = object()
    app._INHERIT_ADAPTER = object()
    app.get_cached_model = lambda *a, **k: None
    app.unload_model_sync = lambda: True
    monkeypatch.setitem(sys.modules, "gmlx._vendor.mlx_vlm.server", pkg)
    monkeypatch.setitem(sys.modules, "gmlx._vendor.mlx_vlm.server.app", app)
    monkeypatch.setitem(sys.modules, "gmlx._vendor.mlx_vlm.server.runtime", rt)
    monkeypatch.setenv("MLX_VLM_RESIDENT_TTL_DISABLE", "1")
    recorded = []
    monkeypatch.setattr(
        exit_join, "at_exit",
        lambda fn, *, first=False: recorded.append((fn, first)))
    residency.install_gguf_residency_pool(budget_bytes=1 << 30)
    pool = pkg._kq_residency_pool
    assert recorded == [(pool.flush_all, False)]


def test_serve_uvicorn_marks_serving_ended_on_return(monkeypatch):
    import uvicorn

    from gmlx.serve import server, subservice

    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: None)
    monkeypatch.setattr(exit_join, "exit_on_sigterm", lambda: None)
    monkeypatch.setattr(exit_join, "end_if_loading", lambda code, err: None)
    assert subservice.serving_ended() is False
    server._serve_uvicorn(None)
    assert subservice.serving_ended() is True
