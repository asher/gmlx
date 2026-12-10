"""The MLX cache clear a prefill chunk leaves for the GPU's next work."""
from __future__ import annotations

import mlx.core as mx
import pytest

import gmlx.serve.capacity as capacity
from gmlx.gen import deferred_clear


@pytest.fixture
def calls(monkeypatch):
    seen = []
    monkeypatch.setattr(mx, "clear_cache", lambda: seen.append("clear"))
    monkeypatch.setattr(capacity, "note_own_before_clear",
                        lambda: seen.append("book"))
    monkeypatch.setattr(deferred_clear, "_pending", False)
    return seen


def test_a_chunk_end_leaves_the_clear_for_one_later_run(calls, monkeypatch):
    monkeypatch.setattr(deferred_clear, "_ENABLED", True)
    deferred_clear.run()
    assert calls == []
    deferred_clear.at_chunk_end()
    assert calls == [] and deferred_clear.pending()
    deferred_clear.run()
    assert calls == ["book", "clear"] and not deferred_clear.pending()
    deferred_clear.run()
    assert calls == ["book", "clear"]


def test_a_clear_by_other_code_settles_the_one_left_waiting(calls, monkeypatch):
    monkeypatch.setattr(deferred_clear, "_ENABLED", True)
    deferred_clear.at_chunk_end()
    deferred_clear.settled()
    deferred_clear.run()
    assert calls == []
    deferred_clear.at_chunk_end()
    deferred_clear.clear_now()
    deferred_clear.run()
    assert calls == ["book", "clear"]


def test_the_lever_off_clears_at_the_chunk_end(calls, monkeypatch):
    monkeypatch.setattr(deferred_clear, "_ENABLED", None)
    monkeypatch.setenv("GMLX_SPEC_CLEAR_AFTER_SUBMIT", "0")
    deferred_clear.at_chunk_end()
    assert calls == ["book", "clear"] and not deferred_clear.pending()


def test_two_threads_ending_steps_together_run_a_held_clear_once(calls, monkeypatch):
    # Two engines' worker threads end their steps together. The one that
    # takes the held clear also unholds it before the other can read it,
    # so the clear runs once. The first thread is paused where it has
    # read the hold and not yet unheld it.
    import inspect
    import sys
    import threading

    monkeypatch.setattr(deferred_clear, "_step_end", False)
    assert deferred_clear.hold_to_step_end()
    paused, go = threading.Event(), threading.Event()
    code = deferred_clear.run_step_end.__code__
    lines = [n for n, src in enumerate(
        inspect.getsource(deferred_clear.run_step_end).splitlines(),
        code.co_firstlineno) if "False" in src]

    def trace(frame, event, arg):
        if frame.f_code is not code:
            return None
        if event == "line" and frame.f_lineno == lines[0] \
                and not paused.is_set():
            paused.set()
            go.wait(5)
        return trace

    def first():
        sys.settrace(trace)
        try:
            deferred_clear.run_step_end()
        finally:
            sys.settrace(None)

    a = threading.Thread(target=first, daemon=True)
    a.start()
    assert paused.wait(5)
    b = threading.Thread(target=deferred_clear.run_step_end, daemon=True)
    b.start()
    b.join(0.3)
    go.set()
    a.join(5)
    b.join(5)
    assert not a.is_alive() and not b.is_alive()
    assert calls == ["clear"] and not deferred_clear.step_end_held()
