"""The MLX cache clear after a prefill chunk, held until the GPU has work.

A chunk's scratch buffers sit in MLX's cache when the chunk ends, and
releasing them takes the host several milliseconds. Cleared at the end of
a chunk that waited for its forward, that time passes with the GPU idle.
Deferred, the clear runs right after the next forward's first submit (a
next chunk), or at the end of the first decode round (the last chunk),
while the GPU runs what was submitted. The buffers are held for those few
milliseconds more and no longer. A chunk submitted without a wait clears
at its end, while the GPU still runs it (gmlx.spec.mtp_prefill).

``GMLX_SPEC_CLEAR_AFTER_SUBMIT=0`` clears at the chunk's end.

A finished speculative batch's release may also hold its clear for the end
of the serve step (``GMLX_SPEC_CLEAR_IN_FLIGHT``, gmlx.spec.admission), so
the step's responses go out first. A prefill in the same step runs it
before it allocates.
"""
import sys
import threading

import mlx.core as mx

from gmlx.envflags import env_bool

_ENABLED = None
_pending = False
# Clears run or settled, in the process (clears).
_clears = 0
# A release clear held for the end of the serve step, read and set under
# _step_lock: worker threads hold and run it.
_step_end = False
_step_lock = threading.Lock()


def enabled() -> bool:
    global _ENABLED
    if _ENABLED is None:
        _ENABLED = env_bool("GMLX_SPEC_CLEAR_AFTER_SUBMIT", True)
    return _ENABLED


def clear_now() -> None:
    """Book what the process holds, clear the cache, and settle a deferred
    clear."""
    global _pending, _clears
    from gmlx.memory.ceiling import note_own_before_clear
    from gmlx.memory.reclaim import note_cache_cleared

    _pending = False
    note_own_before_clear()
    mx.clear_cache()
    note_cache_cleared()
    _clears += 1


def can_defer() -> bool:
    """Whether both host and GPU working-set ceilings allow deferring a
    prompt-chunk cache clear until the next GPU submit.

    Requires the governor in GREEN (when loaded), kernel unwired RAM above
    ``gmlx.memory.ceiling.reserve_bytes(mem_size)``, and this process's wired
    bytes (active, cache, and zero-copy weights via
    ``gmlx.memory.ceiling.own_wired_bytes``) below
    ``gmlx.memory.ceiling.working_budget_bytes()`` (or ``ceiling_bytes(ws)``).
    On hosts without Metal counters (e.g. CPU-only Linux CI), returns True."""
    gov = sys.modules.get("gmlx.memory.policy") or sys.modules.get("gmlx.serve.governor")
    if gov is not None:
        stats = getattr(gov, "_STATS", None)
        if isinstance(stats, dict) and stats.get("band", "green") != "green":
            return False

    try:
        from gmlx.device import metal_value
        from gmlx.memory import ceiling as mem_ceiling
        from gmlx.memory import kernel as mem_kernel

        unwired = mem_kernel.unwired_bytes()
        if unwired is not None:
            try:
                mem_size = float(metal_value("memory_size"))
            except Exception:
                mem_size = None
            floor = max(
                mem_kernel.kernel_floor_bytes(),
                mem_ceiling.reserve_bytes(mem_size) if mem_size else 0.0,
            )
            if floor > 0 and unwired <= floor:
                return False
        budget = mem_ceiling.working_budget_bytes()
        if budget is None:
            ws = mem_ceiling.working_set_bytes()
            if ws is not None:
                budget = mem_ceiling.ceiling_bytes(ws)
        if budget is not None:
            own = mem_ceiling.own_wired_bytes()
            if own is not None and own >= budget:
                return False
    except Exception:
        return False
    return True


def at_chunk_end() -> None:
    """A prefill chunk has ended: clear now, or leave it to the next
    submit when memory headroom allows."""
    global _pending
    if enabled() and can_defer():
        _pending = True
    else:
        clear_now()


def settled() -> None:
    """The cache was cleared by other code: nothing is left to run."""
    global _pending, _clears
    _pending = False
    _clears += 1


def pending() -> bool:
    return _pending


def clears() -> int:
    """The count of clears run or settled so far: a clear held from one
    point is spent once it has moved."""
    return _clears


def run() -> None:
    """Run a deferred clear, if one is waiting."""
    if _pending:
        clear_now()


def hold_to_step_end() -> bool:
    """Hold a clear for the end of the serve step. False where one is
    held already. The hold is process-wide and the step-end queues are per
    worker thread: with two engines, whichever step end or prefill comes
    first runs the one clear, which frees every thread's cached buffers."""
    global _step_end
    with _step_lock:
        if _step_end:
            return False
        _step_end = True
        return True


def step_end_held() -> bool:
    return _step_end


def run_step_end() -> None:
    """Run the clear held for the end of the serve step, if one is."""
    global _step_end
    with _step_lock:
        held, _step_end = _step_end, False
    if held:
        mx.clear_cache()
        settled()
