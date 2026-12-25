"""Tests for gmlx.memory.limits: keyed holds, cache-cap restoration, overlap safety, and parity."""

from __future__ import annotations

import random
import threading
import types

import mlx.core as mx
import pytest

from gmlx.memory import ceiling, limits

GiB = 1 << 30
GB = 10**9
MLX_MEMORY = 180 * GiB
MLX_CACHE = 190 * GiB
CAP = 96 * GiB


@pytest.fixture
def fake_mlx(monkeypatch):
    """Install fake bottom-of-chain MLX limit setters and clean limits state."""
    held = {"wired": 0, "memory": MLX_MEMORY, "cache": MLX_CACHE}
    trace: list[tuple[str, int]] = []

    def make_setter(kind: str):
        def setter(n: int) -> int:
            prev = held[kind]
            held[kind] = int(n)
            trace.append((kind, int(n)))
            return prev

        return setter

    def reset():
        held.update(wired=0, memory=MLX_MEMORY, cache=MLX_CACHE)
        trace.clear()
        monkeypatch.setattr(mx, "set_wired_limit", make_setter("wired"))
        monkeypatch.setattr(mx, "set_memory_limit", make_setter("memory"))
        monkeypatch.setattr(mx, "set_cache_limit", make_setter("cache"))
        monkeypatch.setattr(mx, "get_memory_limit", lambda: held["memory"])
        monkeypatch.setattr(mx, "get_cache_memory", lambda: 4 * GiB)
        monkeypatch.setattr(ceiling, "wired_cap_bytes", lambda *a, **k: CAP)
        monkeypatch.setattr(ceiling, "working_set_bytes", lambda: 120 * GiB)
        monkeypatch.setattr(ceiling, "outside_wired_bytes", lambda: 0.0)
        with limits._HOLD_LOCK:
            limits._PINNED = False
            limits._CAPPED = False
            limits._HOLDS = 0
            limits._CLAMP_LOGGED = False
            limits._LIMIT_NOW = 0
            limits._WIRED_HOLDER_NOW = None
            limits._WIRED_BASE = 0
            limits._WANT = 0
            limits._WANT_BY = None
            limits._WIRED_RAISES.clear()
            limits._OUTSIDE_STACKS.clear()
        with limits.LIMIT_LOCK:
            for k in ("memory", "cache"):
                limits._HELD[k].clear()
                limits._BASE[k] = None
                limits._GIVEN[k] = None
                limits._HOLDER_NOW[k] = None
                limits._SETTLING[k] = 0
        limits.cover_outside_asks()
        return held, trace

    reset()
    return reset


def test_image_job_overlapping_governor_throttle_restores_base_cache_limit(
    fake_mlx,
):
    """Overlapping image bounded_cache and governor throttle restore
    the startup cache limit regardless of release order."""
    from gmlx.image.memfit import bounded_cache

    # Order 1: throttle disarms while image job still runs, then image ends.
    held, _ = fake_mlx()
    limits.hold_cache_limit("startup", 6 * GiB, how="set", holder="startup")
    assert held["cache"] == 6 * GiB
    assert limits.limits_snapshot()["cache_bytes"] == 6 * GiB
    assert limits.limits_snapshot()["cache_holder"] == "startup"

    limits.hold_cache_limit("throttle", 2 * GB, how="lower", holder="throttle")
    assert held["cache"] == 2 * GB
    assert limits.limits_snapshot()["cache_holder"] == "throttle"

    with bounded_cache(2 * GiB):
        assert held["cache"] == 2 * GB  # min(6 GiB, 2 GB, 2 GiB) = 2 GB
        limits.release_cache_limit("throttle")
        assert held["cache"] == 2 * GiB
        assert limits.limits_snapshot()["cache_holder"] == "image_job"
    assert held["cache"] == 6 * GiB
    assert limits.limits_snapshot()["cache_bytes"] == 6 * GiB
    assert limits.limits_snapshot()["cache_holder"] == "startup"

    # Order 2: image ends while throttle still armed, then throttle disarms.
    held, _ = fake_mlx()
    limits.hold_cache_limit("startup", 6 * GiB, how="set", holder="startup")
    limits.hold_cache_limit("throttle", 2 * GB, how="lower", holder="throttle")
    with bounded_cache(1 * GiB):
        assert held["cache"] == 1 * GiB
        assert limits.limits_snapshot()["cache_holder"] == "image_job"
    assert held["cache"] == 2 * GB
    assert limits.limits_snapshot()["cache_holder"] == "throttle"
    limits.release_cache_limit("throttle")
    assert held["cache"] == 6 * GiB
    assert limits.limits_snapshot()["cache_holder"] == "startup"


def test_cache_limit_zero_is_valid_minimum_and_never_raised_by_lower(fake_mlx):
    held, _ = fake_mlx()
    limits.hold_cache_limit("startup", 0, how="set", holder="startup")
    assert held["cache"] == 0
    limits.hold_cache_limit("throttle", 2 * GB, how="lower", holder="throttle")
    assert held["cache"] == 0
    assert limits.limits_snapshot()["cache_holder"] == "startup"
    limits.release_cache_limit("throttle")
    assert held["cache"] == 0
    limits.release_cache_limit("startup")
    assert held["cache"] == MLX_CACHE
    assert limits.limits_snapshot()["cache_bytes"] is None
    assert limits.limits_snapshot()["cache_holder"] is None


def test_lower_above_mlx_base_does_not_raise_cache_limit(fake_mlx):
    held, _ = fake_mlx()
    limits.hold_cache_limit("image", 2 * MLX_CACHE, how="lower", holder="image")
    assert held["cache"] == MLX_CACHE
    assert limits.cache_limit() is None
    assert limits.limits_snapshot()["cache_holder"] is None
    limits.release_cache_limit("image")
    assert held["cache"] == MLX_CACHE


def test_overlapping_generations_keep_wired_limit_until_last_finishes(fake_mlx):
    """Two overlapping generations keep the wired limit raised when the first
    exits, and drop to 0 when the second exits."""
    held, _ = fake_mlx()
    # Keyed raise path (owned gmlx callers).
    limits.hold_wired_limit("gen-a", 120 * GiB, holder="generation")
    limits.hold_wired_limit("gen-b", 120 * GiB, holder="generation")
    assert held["wired"] == 120 * GiB
    limits.release_wired_limit("gen-a")
    assert held["wired"] == 120 * GiB
    assert limits.limits_snapshot()["wired_holder"] == "generation"
    limits.release_wired_limit("gen-b")
    assert held["wired"] == 0
    assert limits.limits_snapshot()["wired_holder"] is None

    # External / vendored path through front door on two threads.
    held, _ = fake_mlx()
    a_entered = threading.Event()
    b_entered = threading.Event()
    a_exit = threading.Event()
    b_exit = threading.Event()
    mid_wired: list[int] = []

    def gen_a():
        old = mx.set_wired_limit(120 * GiB)
        a_entered.set()
        a_exit.wait(10)
        mx.set_wired_limit(old)

    def gen_b():
        a_entered.wait(10)
        old = mx.set_wired_limit(120 * GiB)
        b_entered.set()
        b_exit.wait(10)
        mx.set_wired_limit(old)

    ta = threading.Thread(target=gen_a)
    tb = threading.Thread(target=gen_b)
    ta.start()
    tb.start()
    assert b_entered.wait(10)
    a_exit.set()
    ta.join(10)
    mid_wired.append(held["wired"])
    b_exit.set()
    tb.join(10)
    assert mid_wired == [120 * GiB]
    assert held["wired"] == 0


def test_memory_limit_raise_vs_cap_with_cap_throttle_pin_and_streaming(
    fake_mlx,
):
    """Cap holds cap raises and sets; pin releases wired_cap under throttle."""
    held, _ = fake_mlx()
    limits.install_wired_cap()
    assert held["memory"] == CAP
    assert limits.limits_snapshot()["memory_holder"] == "wired_cap"

    # A higher set hold stays capped while wired_cap is active.
    limits.hold_memory_limit("throttle", 110 * GiB, how="set", holder="throttle")
    assert held["memory"] == CAP
    assert limits.limits_snapshot()["memory_holder"] == "wired_cap"

    # Streaming pin releases wired_cap, leaving active throttle in force.
    assert limits.pin_wired() is True
    assert held["memory"] == 110 * GiB
    assert limits.limits_snapshot()["memory_holder"] == "throttle"

    # When throttle disarms, MLX default returns (wired_cap was already released).
    limits.release_memory_limit("throttle")
    assert held["memory"] == MLX_MEMORY
    assert limits.limits_snapshot()["memory_holder"] is None

    # expert_streaming raise -> throttle cap -> disarm restores expert_streaming.
    held, _ = fake_mlx()
    limits.hold_memory_limit(
        "expert_streaming", 300 * GiB, how="raise", holder="expert_streaming"
    )
    assert held["memory"] == 300 * GiB
    limits.hold_memory_limit("throttle", 100 * GiB, how="cap", holder="throttle")
    assert held["memory"] == 100 * GiB
    limits.release_memory_limit("throttle")
    assert held["memory"] == 300 * GiB
    assert limits.limits_snapshot()["memory_holder"] == "expert_streaming"


@pytest.mark.parametrize("kind", ["cache", "memory"])
def test_reentrant_release_inside_mlx_setter_resolves_cleanly(
    fake_mlx, monkeypatch, kind
):
    """Historical defect replay: GC finalizer releasing a hold inside MLX setter."""
    held, _ = fake_mlx()
    own = held[kind]
    limits.hold(kind, "startup", 6 * GiB, "set", holder="startup")
    limits.hold(kind, "throttle", 3 * GiB, "set", holder="throttle")
    limits.hold(kind, "image", 1 * GiB, "lower", holder="image")
    inner = getattr(mx, f"set_{kind}_limit")
    fired: list[int] = []

    def collecting(n):
        prev = inner(n)
        if not fired:
            fired.append(n)
            limits.release(kind, "throttle")
        return prev

    monkeypatch.setattr(mx, f"set_{kind}_limit", collecting)
    limits.release(kind, "image")
    assert fired and held[kind] == 6 * GiB
    limits.release(kind, "startup")
    assert held[kind] == own


def test_interrupted_hold_rolls_back_without_leaking_entry(
    fake_mlx, monkeypatch
):
    """Historical defect replay: KeyboardInterrupt inside MLX setter rolls back."""
    held, _ = fake_mlx()
    limits.hold("cache", "startup", 6 * GiB, "set", holder="startup")
    inner = mx.set_cache_limit
    fired: list[int] = []

    def interrupted(n):
        prev = inner(n)
        if not fired:
            fired.append(n)
            raise KeyboardInterrupt
        return prev

    monkeypatch.setattr(mx, "set_cache_limit", interrupted)
    with pytest.raises(KeyboardInterrupt):
        limits.hold("cache", "image", 1 * GiB, "lower", holder="image")
    assert held["cache"] == 6 * GiB
    assert not limits.holds("cache", "image")
    limits.release("cache", "startup")
    assert held["cache"] == MLX_CACHE


def test_external_wired_asks_respect_cap_hold_pin_and_cross_thread_gc(fake_mlx):
    """Historical defect replay: external mlx-audio asks + cross-thread GC."""
    held, _ = fake_mlx()
    limits.install_wired_cap()
    old = mx.set_wired_limit(120 * GiB)
    assert held["wired"] == CAP
    assert limits.limits_snapshot()["wired_holder"] == "external"
    mx.set_wired_limit(old)
    assert held["wired"] == 0

    # Cross-thread GC put-back beside an MTP sticky hold.
    held, _ = fake_mlx()
    limits.hold_wired_limit("mtp", 120 * GiB, holder="mtp")
    saved_prev: list[int] = []
    t = threading.Thread(target=lambda: saved_prev.append(mx.set_wired_limit(120 * GiB)))
    t.start()
    t.join(10)
    assert held["wired"] == 120 * GiB
    mx.set_wired_limit(saved_prev[0])
    assert held["wired"] == 120 * GiB
    assert limits.limits_snapshot()["wired_holder"] == "mtp"

    # Zero hold and permanent pin override external asks.
    with limits.wired_limit_held():
        mx.set_wired_limit(120 * GiB)
        assert held["wired"] == 0
    assert held["wired"] == 120 * GiB
    assert limits.pin_wired() is True
    assert mx.set_wired_limit(120 * GiB) == 0
    assert held["wired"] == 0


def test_wired_limit_held_interrupt_and_invalid_hold_input(fake_mlx, monkeypatch):
    """Historical defect replays: KeyboardInterrupt in hold + TypeError on None."""
    held, _ = fake_mlx()
    limits.hold_cache_limit("startup", 6 * GiB, how="set", holder="startup")
    with pytest.raises(TypeError):
        limits.hold("cache", "startup", None)  # type: ignore[arg-type]
    assert held["cache"] == 6 * GiB

    limits.hold_wired_limit("gen", 60 * GiB, holder="generation")
    down = limits._wired_down()
    fired = [False]

    def boom(n):
        if n == 0 and not fired[0]:
            fired[0] = True
            raise KeyboardInterrupt
        return down(n)

    monkeypatch.setattr(mx, "set_wired_limit", boom)
    limits.cover_outside_asks()
    with pytest.raises(KeyboardInterrupt):
        with limits.wired_limit_held():
            pass
    assert limits.wired_state()["holds"] == 0
    assert held["wired"] == 60 * GiB


def test_randomized_wired_limit_order_preserves_all_invariants(fake_mlx):
    """Property test: any order of keyed raises, holds, cap, and pin holds."""
    ops = ("raise", "release", "hold", "end", "cap", "pin")
    for seed in range(40):
        held, _ = fake_mlx()
        rng = random.Random(seed)
        active_raises: dict[int, int] = {}
        next_key = 0
        holds_open: list = []
        pinned = False
        capped = False
        for op in [rng.choice(ops) for _ in range(40)] + ["end"] * 20:
            if op == "raise":
                k = next_key
                next_key += 1
                val = rng.choice((60 * GiB, 120 * GiB))
                limits.hold_wired_limit(k, val, holder=f"h{k}")
                if not pinned:
                    active_raises[k] = val
            elif op == "release" and active_raises:
                k = rng.choice(list(active_raises))
                limits.release_wired_limit(k)
                del active_raises[k]
            elif op == "hold":
                cm = limits.wired_limit_held()
                cm.__enter__()
                holds_open.append((cm, not pinned))
            elif op == "end" and holds_open:
                cm, _counted = holds_open.pop(rng.randrange(len(holds_open)))
                cm.__exit__(None, None, None)
            elif op == "cap":
                limits.install_wired_cap()
                if not pinned and not capped:
                    capped = True
            elif op == "pin":
                assert limits.pin_wired() is not pinned
                pinned = True
                active_raises.clear()
            counted = sum(1 for _cm, c in holds_open if c)
            if pinned or counted:
                expect = 0
            else:
                raw = max(active_raises.values(), default=0)
                expect = min(raw, CAP) if capped and raw > 0 else raw
            assert held["wired"] == expect, f"seed={seed} op={op}"
            assert limits.wired_pinned() is pinned
            assert limits.wired_capped() is capped
        assert limits.wired_state()["holds"] == 0


def test_bottom_of_chain_trace_parity_across_entry_points(fake_mlx, monkeypatch):
    """Verify actual bottom-of-chain MLX calls across serve, kld, image, and mtp."""
    from gmlx.commands import kld
    from gmlx.image.memfit import bounded_cache
    from gmlx.memory import apply_cache_limit, cache_release_gate
    from gmlx.spec import mtp_load

    held, trace = fake_mlx()
    monkeypatch.delenv("GMLX_CACHE_LIMIT_GB", raising=False)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)

    # 1. Server startup cache limit.
    apply_cache_limit(types.SimpleNamespace(cache_limit_gb=5, models={}))
    assert held["cache"] == 5 * GiB

    # 2. Step a cache hold -> image bounded_cache -> cache_release_gate -> release.
    limits.hold_cache_limit("reclaim_step_a", 2 * GB, how="lower", holder="step_a")
    assert held["cache"] == 2 * GB
    with bounded_cache(1 * GiB):
        assert held["cache"] == 1 * GiB
    assert held["cache"] == 2 * GB
    with cache_release_gate():
        # get_cache_memory is 4 GiB > step_a 2 GB, so min stays 2 GB.
        assert held["cache"] == 2 * GB
    limits.release_cache_limit("reclaim_step_a")
    assert held["cache"] == 5 * GiB
    assert held["memory"] == MLX_MEMORY

    # 3. kld._resident_wire raises wired limit and restores on exit.
    monkeypatch.setattr("gmlx.device.cpu_default_device", lambda: False)
    with kld._resident_wire(types.SimpleNamespace(), types.SimpleNamespace(stream=None, stream_cpu=False)):
        assert held["wired"] == 120 * GiB
    assert held["wired"] == 0

    # 4. MTP sticky wire.
    monkeypatch.setattr(mtp_load, "cpu_default_device", lambda: False)
    mtp_load._wire_big_model(types.SimpleNamespace())
    assert held["wired"] == 120 * GiB
    assert limits.limits_snapshot()["wired_holder"] == "mtp"
    assert any(k == "wired" and v == 120 * GiB for k, v in trace)


def test_bounded_cache_synchronizes_before_releasing_limit(fake_mlx, monkeypatch):
    """bounded_cache drains pending frees while the lower limit still holds,
    and still releases its hold if mx.synchronize() raises."""
    from gmlx.memory.limits import bounded_cache

    held, _ = fake_mlx()
    seen: list[int] = []

    def record_sync():
        seen.append(held["cache"])

    monkeypatch.setattr(mx, "synchronize", record_sync)
    with bounded_cache(1 * GiB):
        assert held["cache"] == 1 * GiB
    assert seen == [1 * GiB]
    assert held["cache"] == MLX_CACHE
    assert limits.limits_snapshot()["cache_holder"] is None

    def failing_sync():
        seen.append(held["cache"])
        raise RuntimeError("sync boom")

    monkeypatch.setattr(mx, "synchronize", failing_sync)
    with pytest.raises(RuntimeError, match="sync boom"):
        with bounded_cache(1 * GiB):
            assert held["cache"] == 1 * GiB
    assert seen == [1 * GiB, 1 * GiB]
    assert held["cache"] == MLX_CACHE
    assert limits.limits_snapshot()["cache_holder"] is None


def test_three_concurrent_external_wired_threads_and_keyed_overlap(fake_mlx):
    """Regression: 3 concurrent external threads (and 2 beside a keyed hold)
    never pop each other's stacks, drop to 0 early, or leak on exit."""
    held, _ = fake_mlx()
    entered = [threading.Event() for _ in range(3)]
    exits = [threading.Event() for _ in range(3)]

    def worker(i: int):
        if i > 0:
            entered[i - 1].wait(10)
        old = mx.set_wired_limit(120 * GiB)
        entered[i].set()
        exits[i].wait(10)
        mx.set_wired_limit(old)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    assert entered[2].wait(10)
    assert held["wired"] == 120 * GiB
    exits[0].set()
    threads[0].join(10)
    assert held["wired"] == 120 * GiB
    exits[1].set()
    threads[1].join(10)
    assert held["wired"] == 120 * GiB
    exits[2].set()
    threads[2].join(10)
    assert held["wired"] == 0
    assert not limits._OUTSIDE_STACKS

    # Two external threads beside a keyed hold of the same value.
    held, _ = fake_mlx()
    limits.hold_wired_limit("mtp", 120 * GiB, holder="mtp")
    e2 = [threading.Event(), threading.Event()]
    x2 = [threading.Event(), threading.Event()]

    def w2(i: int):
        if i > 0:
            e2[0].wait(10)
        old = mx.set_wired_limit(120 * GiB)
        e2[i].set()
        x2[i].wait(10)
        mx.set_wired_limit(old)

    ts = [threading.Thread(target=w2, args=(i,)) for i in range(2)]
    for t in ts:
        t.start()
    assert e2[1].wait(10)
    limits.release_wired_limit("mtp")
    assert held["wired"] == 120 * GiB
    x2[0].set()
    ts[0].join(10)
    assert held["wired"] == 120 * GiB
    x2[1].set()
    ts[1].join(10)
    assert held["wired"] == 0
    assert not limits._OUTSIDE_STACKS


def test_hold_wired_limit_returns_prior_and_preserves_higher_base(fake_mlx):
    """hold_wired_limit returns previous limit when non-idle and preserves
    a higher pre-existing MLX wired limit."""
    held, _ = fake_mlx()
    assert limits.hold_wired_limit("a", 60 * GiB, holder="a") == 0
    assert limits.hold_wired_limit("b", 120 * GiB, holder="b") == 60 * GiB
    limits.release_wired_limit("a")
    limits.release_wired_limit("b")
    assert held["wired"] == 0

    # Pre-existing higher MLX wired limit is not lowered by a smaller hold,
    # and an explicit external mx.set_wired_limit(0) clears it cleanly.
    held, _ = fake_mlx()
    limits._wired_down()(100 * GiB)
    assert limits.hold_wired_limit("small", 50 * GiB, holder="small") == 100 * GiB
    assert held["wired"] == 100 * GiB
    limits.release_wired_limit("small")
    assert held["wired"] == 100 * GiB
    mx.set_wired_limit(0)
    assert held["wired"] == 0


def test_idle_external_memory_and_cache_writes_are_preserved(fake_mlx):
    """External writes to memory_limit or cache_limit while no hold is active
    become the restored base after the next hold/release."""
    held, _ = fake_mlx()
    limits.hold_memory_limit("a", 100 * GiB, how="set")
    limits.release_memory_limit("a")
    assert held["memory"] == MLX_MEMORY

    # External write while idle.
    mx.set_memory_limit(150 * GiB)
    limits.hold_memory_limit("b", 90 * GiB, how="set")
    assert held["memory"] == 90 * GiB
    limits.release_memory_limit("b")
    assert held["memory"] == 150 * GiB

    # Same for cache_limit while idle.
    limits.hold_cache_limit("c1", 6 * GiB, how="set")
    limits.release_cache_limit("c1")
    assert held["cache"] == MLX_CACHE
    mx.set_cache_limit(8 * GiB)
    limits.hold_cache_limit("c2", 2 * GiB, how="lower")
    assert held["cache"] == 2 * GiB
    limits.release_cache_limit("c2")
    assert held["cache"] == 8 * GiB


def test_interrupted_update_preserves_original_hold_order(fake_mlx, monkeypatch):
    """KeyboardInterrupt updating an older key restores it in its original slot."""
    held, _ = fake_mlx()
    limits.hold_memory_limit("older", 100 * GiB, how="set", holder="older")
    limits.hold_memory_limit("newer", 120 * GiB, how="set", holder="newer")
    inner = mx.set_memory_limit
    fired = [False]

    def boom(n):
        prev = inner(n)
        if not fired[0]:
            fired[0] = True
            raise KeyboardInterrupt
        return prev

    monkeypatch.setattr(mx, "set_memory_limit", boom)
    with pytest.raises(KeyboardInterrupt):
        limits.hold_memory_limit("older", 80 * GiB, how="set", holder="older")
    assert held["memory"] == 120 * GiB
    assert limits.limits_snapshot()["memory_holder"] == "newer"


def test_none_returning_stub_setters_do_not_crash(fake_mlx, monkeypatch):
    """Test stubs that patch mx.set_memory_limit / set_cache_limit to return
    None are tolerated without TypeError or bogus _OUTSIDE entries."""
    fake_mlx()
    seen_mem: list[int] = []
    seen_cache: list[int] = []
    monkeypatch.setattr(mx, "set_memory_limit", lambda n: seen_mem.append(int(n)))
    monkeypatch.setattr(mx, "set_cache_limit", lambda n: seen_cache.append(int(n)))

    assert limits.hold_memory_limit("a", 80 * GiB, how="set", holder="a") == 0
    assert seen_mem == [80 * GiB]
    assert limits.release_memory_limit("a") is True

    assert limits.hold_cache_limit("b", 2 * GiB, how="lower", holder="b") == 0
    assert seen_cache == [2 * GiB]
    assert limits.release_cache_limit("b") is True


def test_vlm_common_wired_limit_same_thread_and_cross_thread_orders(
    fake_mlx, monkeypatch
):
    """common.wired_limit uses keyed holds under holder 'generation':
    1. Two generators on one thread, first closed first -> stays raised until
       both close, then returns to 0.
    2. Generator opened on thread A and closed on live thread B -> returns to 0.
    """
    import mlx.nn as nn

    from gmlx._vendor.mlx_vlm.generate import common as vlm_common

    held, _ = fake_mlx()
    ws = 120 * GiB
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": ws}
    )
    monkeypatch.setattr(mx, "synchronize", lambda *a, **k: None)

    m = nn.Linear(2, 2)
    # Order 1: two generators on one thread, first closed before second.
    g1 = vlm_common.wired_limit(m, streams=[])
    g2 = vlm_common.wired_limit(m, streams=[])
    g1.__enter__()
    assert held["wired"] == ws
    assert limits.limits_snapshot()["wired_holder"] == "generation"
    g2.__enter__()
    assert held["wired"] == ws
    g1.__exit__(None, None, None)
    assert held["wired"] == ws
    assert limits.limits_snapshot()["wired_holder"] == "generation"
    g2.__exit__(None, None, None)
    assert held["wired"] == 0
    assert limits.limits_snapshot()["wired_holder"] is None

    # Order 2: opened on thread A, closed on live thread B while A stays alive.
    opened = threading.Event()
    done = threading.Event()
    box: list = []

    def opener():
        cm = vlm_common.wired_limit(m, streams=[])
        cm.__enter__()
        box.append(cm)
        opened.set()
        done.wait(10)

    t = threading.Thread(target=opener)
    t.start()
    try:
        assert opened.wait(10)
        assert held["wired"] == ws
        assert limits.limits_snapshot()["wired_holder"] == "generation"
        box[0].__exit__(None, None, None)
        assert held["wired"] == 0
        assert limits.limits_snapshot()["wired_holder"] is None
    finally:
        done.set()
        t.join(10)


def test_stray_unmatched_zero_does_not_wipe_other_thread_external_raise(fake_mlx):
    """A stray mx.set_wired_limit(0) from another thread must not clear a live
    thread's non-zero external raise recorded beside a keyed hold."""
    held, _ = fake_mlx()
    limits.hold_wired_limit("mtp", 120 * GiB, holder="mtp")
    assert held["wired"] == 120 * GiB

    b_ready = threading.Event()
    b_done = threading.Event()

    def thread_b():
        prev = mx.set_wired_limit(120 * GiB)
        b_ready.set()
        b_done.wait(10)
        mx.set_wired_limit(prev)

    tb = threading.Thread(target=thread_b)
    tb.start()
    try:
        assert b_ready.wait(10)
        # Thread C sends a stray 0 while B holds (120 GiB, 120 GiB).
        c_done = threading.Event()
        tc = threading.Thread(
            target=lambda: (mx.set_wired_limit(0), c_done.set())
        )
        tc.start()
        assert c_done.wait(10)
        tc.join(10)

        # Releasing MTP must keep the wired limit raised for live Thread B.
        limits.release_wired_limit("mtp")
        assert held["wired"] == 120 * GiB
    finally:
        b_done.set()
        tb.join(10)
    assert held["wired"] == 0


def test_interrupted_update_with_reentrant_release_and_add_preserves_order(
    fake_mlx, monkeypatch
):
    """Updating C in [A, B, C, D] when a re-entrant callback releases A and
    adds E before raising restores [B, C, D, E] in exact relative order."""
    held, _ = fake_mlx()
    for name, val in (("A", 100 * GiB), ("B", 110 * GiB), ("C", 120 * GiB), ("D", 130 * GiB)):
        limits.hold_memory_limit(name, val, how="set", holder=name)

    inner = mx.set_memory_limit
    fired = [False]

    def boom(n):
        prev = inner(n)
        if not fired[0]:
            fired[0] = True
            limits.release_memory_limit("A")
            limits.hold_memory_limit("E", 140 * GiB, how="set", holder="E")
            raise KeyboardInterrupt
        return prev

    monkeypatch.setattr(mx, "set_memory_limit", boom)
    with pytest.raises(KeyboardInterrupt):
        limits.hold_memory_limit("C", 90 * GiB, how="set", holder="C")

    assert [e[0] for e in limits._HELD["memory"]] == ["B", "C", "D", "E"]
    assert held["memory"] == 140 * GiB
    assert limits.limits_snapshot()["memory_holder"] == "E"

    # Case 2: updating C in [A, B, C, D] releases D (after_keys) and adds E ->
    # C stays before E so the newly added E still wins.
    held, _ = fake_mlx()
    for name, val in (("A", 100 * GiB), ("B", 110 * GiB), ("C", 120 * GiB), ("D", 130 * GiB)):
        limits.hold_memory_limit(name, val, how="set", holder=name)
    inner2 = mx.set_memory_limit
    fired2 = [False]

    def boom2(n):
        prev = inner2(n)
        if not fired2[0]:
            fired2[0] = True
            limits.release_memory_limit("D")
            limits.hold_memory_limit("E", 140 * GiB, how="set", holder="E")
            raise KeyboardInterrupt
        return prev

    monkeypatch.setattr(mx, "set_memory_limit", boom2)
    with pytest.raises(KeyboardInterrupt):
        limits.hold_memory_limit("C", 90 * GiB, how="set", holder="C")
    assert [e[0] for e in limits._HELD["memory"]] == ["A", "B", "C", "E"]
    assert held["memory"] == 140 * GiB
    assert limits.limits_snapshot()["memory_holder"] == "E"

    # Case 3: updating top key C in [A, C] adds E before raising -> [A, C, E].
    held, _ = fake_mlx()
    limits.hold_memory_limit("A", 100 * GiB, how="set", holder="A")
    limits.hold_memory_limit("C", 120 * GiB, how="set", holder="C")
    inner3 = mx.set_memory_limit
    fired3 = [False]

    def boom3(n):
        prev = inner3(n)
        if not fired3[0]:
            fired3[0] = True
            limits.hold_memory_limit("E", 140 * GiB, how="set", holder="E")
            raise KeyboardInterrupt
        return prev

    monkeypatch.setattr(mx, "set_memory_limit", boom3)
    with pytest.raises(KeyboardInterrupt):
        limits.hold_memory_limit("C", 90 * GiB, how="set", holder="C")
    assert [e[0] for e in limits._HELD["memory"]] == ["A", "C", "E"]
    assert held["memory"] == 140 * GiB
    assert limits.limits_snapshot()["memory_holder"] == "E"
