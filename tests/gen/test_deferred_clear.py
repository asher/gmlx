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
    monkeypatch.setattr(deferred_clear, "can_defer", lambda: True)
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
    monkeypatch.setattr(deferred_clear, "can_defer", lambda: True)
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


def test_can_defer_honors_governor_unwired_and_working_set_ceilings(
    calls, monkeypatch
):
    """Deferral requires governor GREEN, kernel unwired RAM above
    capacity.reserve_bytes(mem_size), and own_wired_bytes (active + cache +
    zero-copy untracked weights) below working_budget_bytes, including when
    unwired RAM sits well above reserve while zero-copy weights push own
    wired bytes past the working-set ceiling."""
    import gmlx.device as device
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.memory.kernel as mem_kernel
    import gmlx.serve.governor as governor

    GB = 1 << 30
    mem_size = 512 * GB
    ws = 384 * GB
    state = {
        "band": "green",
        "unwired": 128 * GB,
        "active": 25 * GB,
        "cache": 8 * GB,
        "untracked": 100 * GB,
    }
    monkeypatch.setattr(deferred_clear, "_ENABLED", True)
    monkeypatch.setattr(governor, "_STATS", state)
    monkeypatch.setattr(device, "metal_value", lambda _k: mem_size)
    budget = mem_ceiling.ceiling_bytes(float(ws))
    monkeypatch.setattr(mem_ceiling, "working_budget_bytes", lambda: float(budget))
    monkeypatch.setattr(mem_ceiling, "working_set_bytes", lambda: float(ws))
    monkeypatch.setattr(mem_kernel, "unwired_bytes", lambda: state["unwired"])
    monkeypatch.setattr(mx, "get_active_memory", lambda: state["active"])
    monkeypatch.setattr(mx, "get_cache_memory", lambda: state["cache"])
    monkeypatch.setattr(
        mem_ceiling, "untracked_weight_bytes", lambda: float(state["untracked"])
    )
    monkeypatch.setattr(mem_ceiling, "streamed_tracked_bytes", lambda: 0.0)

    assert deferred_clear.can_defer() is True
    deferred_clear.at_chunk_end()
    assert deferred_clear.pending() and calls == []
    deferred_clear.settled()

    # Non-green governor band forces an immediate clear.
    state["band"] = "yellow"
    assert deferred_clear.can_defer() is False
    deferred_clear.at_chunk_end()
    assert not deferred_clear.pending() and calls == ["book", "clear"]
    calls.clear()
    state["band"] = "green"

    # Unwired RAM at or below reserve_bytes(mem_size) forces immediate clear.
    state["unwired"] = int(capacity.reserve_bytes(mem_size))
    assert deferred_clear.can_defer() is False
    deferred_clear.at_chunk_end()
    assert not deferred_clear.pending() and calls == ["book", "clear"]
    calls.clear()
    state["unwired"] = 128 * GB

    # 512 GB box / 384 GB GPU working-set gap with zero-copy GGUF weights:
    # unwired is 128 GB (well above reserve) and active + cache is only 33 GB,
    # yet untracked zero-copy weights push own_wired_bytes() past the budget.
    state["untracked"] = int(budget) - 20 * GB
    assert deferred_clear.can_defer() is False
    deferred_clear.at_chunk_end()
    assert not deferred_clear.pending() and calls == ["book", "clear"]
