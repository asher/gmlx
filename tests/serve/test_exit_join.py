"""The serve worker is stopped and joined at interpreter exit, ahead of the
finalization: a thread that ran a compiled MLX function and is still alive
then crashes the exit when it ends (docs/upstream-defects.md). No model is
loaded."""

from __future__ import annotations

import gc
import importlib
import logging
import signal
import threading
import time

import mlx.core as mx
import pytest

from gmlx.serve import exit_join

pytest.importorskip("gmlx._vendor.mlx_vlm")

_GEN = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")


@pytest.fixture
def hooks(monkeypatch):
    """The exit hooks registered, in place of atexit's."""
    seen = []
    monkeypatch.setattr(exit_join.atexit, "register", seen.append)
    monkeypatch.setattr(exit_join, "_stops", [])
    monkeypatch.setattr(exit_join, "_hooked", False)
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
                        lambda self: release.wait(30))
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
        exit_join.stop_at_exit(lambda: later.append(1))
        threading.Timer(0.3, signal.pthread_kill,
                        (threading.main_thread().ident, signal.SIGINT)).start()
        t0 = time.monotonic()
        with pytest.raises(KeyboardInterrupt):
            hooks[0]()
        assert time.monotonic() - t0 < 5 and not later
    finally:
        signal.signal(signal.SIGINT, prior)
        release.set()
        rg._thread.join(5)


def test_the_exit_hook_stops_each_live_worker_once(hooks):
    calls = []

    class Worker:
        def __init__(self, name):
            self.name = name

        def stop(self):
            calls.append(self.name)

    kept, dropped = Worker("kept"), Worker("dropped")
    exit_join.stop_at_exit(kept.stop)
    exit_join.stop_at_exit(dropped.stop)
    del dropped
    gc.collect()
    assert hooks == [exit_join._stop_all]
    hooks[0]()
    hooks[0]()
    assert calls == ["kept"]
