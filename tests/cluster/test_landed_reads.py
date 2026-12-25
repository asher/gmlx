"""Every read of the memory MLX's cache may hold counts the peer bytes that
landed in it as free. A read off the decode path, a load's chunk guard
among them, clears the cache first when a take landed since the last
clear. A read that must not clear, on the event loop, in a follower's
report, on a decode step or at a frame's receipt, counts those bytes as
free only where they read as used: in the headroom under the wired cap,
and in the memory not wired while MLX's wired limit is raised. At limit
0 the kernel reads MLX's cache as unwired already."""
from __future__ import annotations

from gmlx.memory import policy as _mem_policy
from types import SimpleNamespace

import pytest

from gmlx.memory import reclaim as cm

GB = 1 << 30
BASE = 40 * GB          # the memory not wired, as the kernel reads it
LANDED = 3 * GB         # the bytes of the takes that landed since the clear
CACHED = 2 * GB         # MLX's buffer cache


@pytest.fixture
def landed(monkeypatch):
    """A landing since the last clear, a clear and each memory read
    recorded in order."""
    import mlx.core as mx

    from gmlx.memory import kernel as mem_kernel

    events: list = []
    monkeypatch.setattr(cm, "_dirty", True)
    monkeypatch.setattr(cm, "_landed_bytes", LANDED)
    monkeypatch.setattr(mx, "clear_cache", lambda: events.append("clear"))
    monkeypatch.setattr(mx, "get_cache_memory", lambda: CACHED)
    monkeypatch.setattr(mem_kernel, "unwired_bytes", lambda: events.append("read") or BASE)
    return events


def _store_floor(monkeypatch):
    from gmlx.cache.apc_manager import GmlxAPCManager

    monkeypatch.setattr(_mem_policy, "armed_kernel_floor_bytes", lambda: 1)
    return GmlxAPCManager._kernel_floor_hit()


def _arena_clamp(monkeypatch):
    from gmlx.serve.residency_footprint import _env_arena_cap

    model = SimpleNamespace(ring_bytes=0, every_token_bytes=0)
    box = SimpleNamespace(room=SimpleNamespace(bytes=0), ram_bytes=128 * GB,
                          ring_fits=False, host_bytes=0)
    return _env_arena_cap(model, box, {}, 0)


def _idle_release(monkeypatch):
    from gmlx.memory import policy as idle_release

    return idle_release._idle_unwired()


def _governor_stats(monkeypatch):
    from gmlx.memory import policy as governor

    monkeypatch.setattr(_mem_policy, "_ARMED_FLOOR", 1)
    monkeypatch.setattr(_mem_policy, "_kernel_waiters", lambda: 0)
    return governor.governor_stats()["kernel_unwired_bytes"]


def _load_read(monkeypatch):
    from gmlx.stream import budget

    return budget.unwired_cleared()


def _chunk_guard(monkeypatch, nbytes=0, keep=0):
    from gmlx.stream.expert_streaming import _ChunkGuard

    monkeypatch.setattr("gmlx.stream.budget.kernel_floor_bytes", lambda: 0.0)
    return _ChunkGuard(keep, stall_s=0.0, wait_s=0.0)(nbytes)


@pytest.mark.parametrize("site", ["store floor", "arena clamp", "idle release",
                                  "load read", "chunk guard"])
def test_a_read_off_the_decode_path_clears_mlx_cache_first(site, landed, monkeypatch):
    """The prompt cache store's floor, the decode arena clamp, the idle
    release, a load's read and the expert chunk guard of a load's wire
    clear MLX's cache once, then read."""
    got = {"store floor": _store_floor, "arena clamp": _arena_clamp,
           "idle release": _idle_release, "load read": _load_read,
           "chunk guard": _chunk_guard}[site](monkeypatch)
    assert landed == ["clear", "read"]
    assert not cm._dirty and cm.landed_in_cache() == 0
    if site in ("idle release", "load read"):
        assert got == BASE


@pytest.fixture(params=[True, False], ids=["limit raised", "limit 0"])
def raised(request, monkeypatch):
    """MLX's wired limit raised, as a generation holds it, or at 0."""
    from gmlx.memory import limits as mem_limits

    monkeypatch.setattr(mem_limits, "_LIMIT_NOW", GB if request.param else 0)
    assert mem_limits.wired_limit_raised() is request.param
    return request.param


def _payload_room(monkeypatch):
    from gmlx.cluster.transport import payload_room

    return payload_room()


@pytest.mark.parametrize("site", ["governor stats", "frame receipt"])
def test_a_read_that_must_not_clear_counts_the_landed_bytes_while_they_read_as_wired(
        site, raised, landed, monkeypatch):
    """The governor's stats on the event loop and a frame's receipt never
    clear. Under a raised wired limit the landed bytes MLX's cache holds
    read as wired, and count as free as far as the cache holds them; at
    limit 0 the kernel's count holds them already."""
    got = {"governor stats": _governor_stats, "frame receipt": _payload_room}[site](
        monkeypatch)
    assert got == BASE + (min(LANDED, CACHED) if raised else 0)
    assert landed == ["read"] and cm._dirty


def test_the_decode_feeders_room_reads_the_kernel_as_it_stands(raised, landed, monkeypatch):
    """The decode feeder's room check never clears, and counts no landed
    byte as free."""
    from gmlx.stream.decode_feeder import DecodeFeeder

    monkeypatch.setattr("gmlx.stream.budget.kernel_floor_bytes", lambda: 0.0)
    assert DecodeFeeder._kernel_has_room(BASE)
    assert not DecodeFeeder._kernel_has_room(BASE + 1)
    assert "clear" not in landed and cm._dirty


@pytest.mark.parametrize("cap", [True, False], ids=["under the cap", "off the cap"])
def test_a_follower_report_never_clears(cap, landed, monkeypatch):
    """A follower's report rides every FORWARD reply: it never clears.
    Under the wired cap the headroom counts MLX's cache as used, so the
    landed bytes it holds read as free; off the cap the report reads the
    headroom as it stands."""
    from gmlx.memory import ceiling as mem_ceiling

    monkeypatch.setattr(mem_ceiling, "cap_applies", lambda: cap)
    monkeypatch.setattr(mem_ceiling, "headroom_bytes",
                        lambda: landed.append("read") or BASE)
    monkeypatch.setattr(mem_ceiling, "own_wired_bytes", lambda: 0)
    for _ in range(2):
        assert cm.node_memory_report()["headroom_bytes"] == (
            BASE + min(LANDED, CACHED) if cap else BASE)
    assert landed == ["read", "read"] and cm._dirty


def test_at_wired_limit_0_the_chunk_guard_answers_the_same_across_a_clear(landed,
                                                                          monkeypatch):
    """At limit 0 a GB that landed in a GB of MLX's cache reads as unwired
    in the kernel's count already: the guard does not count it twice, so
    a clear does not turn its answer."""
    import mlx.core as mx

    from gmlx.memory import limits as mem_limits

    monkeypatch.setattr(mem_limits, "_LIMIT_NOW", 0)
    monkeypatch.setattr(cm, "_landed_bytes", GB)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: GB)
    keep = BASE + GB // 2
    first = _chunk_guard(monkeypatch, keep=keep)
    cm.clear_if_dirty()
    again = _chunk_guard(monkeypatch, keep=keep)
    assert first is again is False


def test_a_landing_whose_teardown_cleared_the_cache_leaves_no_landed_bytes(monkeypatch):
    """A segment's teardown clears MLX's cache as it ends: the takes it
    lands move the count of landings, and no read counts their bytes as
    held in the cache."""
    import mlx.core as mx

    monkeypatch.setattr(cm, "_dirty", False)
    monkeypatch.setattr(cm, "_landed_bytes", 0)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: CACHED)
    before = cm.peer_landings()
    cm.note_landed(GB, cached=False)
    assert cm.peer_landings() == before + 1
    assert not cm._dirty and cm.landed_in_cache() == 0 and cm.landed_wired() == 0
    cm.note_landed(GB)
    assert cm._dirty and cm.landed_in_cache() == GB


def test_the_wired_limit_reads_raised_only_while_mlx_holds_it_raised(monkeypatch):
    """The recorder under ``mx.set_wired_limit`` sees each limit that
    reaches MLX; a hold that keeps it at 0 reads as not raised."""
    import mlx.core as mx

    from gmlx.memory import limits as mem_limits

    asked: list = []

    def fake(limit):
        prev = asked[-1] if asked else 0
        asked.append(int(limit))
        return prev

    monkeypatch.setattr(mx, "set_wired_limit", fake)
    monkeypatch.setattr(mem_limits, "_LIMIT_NOW", 0)
    mem_limits.track_wired_limit()
    mem_limits.track_wired_limit()             # once
    mx.set_wired_limit(8 * GB)
    assert asked == [8 * GB] and mem_limits.wired_limit_raised()
    with mem_limits.wired_limit_held():
        assert not mem_limits.wired_limit_raised()
        mx.set_wired_limit(4 * GB)              # recorded, held at 0
        assert not mem_limits.wired_limit_raised()
    assert asked == [8 * GB, 0, 4 * GB] and mem_limits.wired_limit_raised()
    mx.set_wired_limit(0)
    assert not mem_limits.wired_limit_raised()


def test_the_landed_bytes_count_until_the_clear_and_no_further_than_the_cache(
        landed, monkeypatch):
    """Below MLX's cache the landed bytes count whole; a clear ends them."""
    import mlx.core as mx

    monkeypatch.setattr(mx, "get_cache_memory", lambda: 8 * GB)
    assert cm.landed_in_cache() == LANDED
    cm.note_landed(GB)
    assert cm.landed_in_cache() == LANDED + GB
    assert cm.clear_if_dirty()
    assert cm.landed_in_cache() == 0 and landed == ["clear"]


# M14: cached=False resets _dirty/_landed_bytes, repeated cached=True caps at
# mx.get_cache_memory(), and note_cache_cleared() clears dirty state.

def test_note_landed_resets_on_uncached_caps_to_cache_and_note_cache_cleared(monkeypatch):
    import mlx.core as mx

    monkeypatch.setattr(cm, "_dirty", False)
    monkeypatch.setattr(cm, "_landed_bytes", 0)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 2 * GB)
    cm.note_landed(GB)
    assert cm._dirty and cm._landed_bytes == GB
    # Repeated landings cap at mx.get_cache_memory() instead of growing unboundedly.
    for _ in range(5):
        cm.note_landed(GB)
    assert cm._landed_bytes == 2 * GB
    # A teardown that cleared MLX's cache (cached=False) resets _dirty and _landed_bytes.
    cm.note_landed(GB, cached=False)
    assert not cm._dirty and cm._landed_bytes == 0 and cm.landed_in_cache() == 0
    # Direct clear hook resets dirty state too.
    cm.note_landed(GB)
    assert cm._dirty and cm._landed_bytes == GB
    cm.note_cache_cleared()
    assert not cm._dirty and cm._landed_bytes == 0


def test_teardown_land_preserves_concurrent_snapshot_and_governor_clears_reset_dirty(
        monkeypatch):
    import mlx.core as mx

    from gmlx.memory import policy as governor
    from test_residency import make_pool

    monkeypatch.setattr(cm, "_dirty", False)
    monkeypatch.setattr(cm, "_landed_bytes", 0)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 4 * GB)
    _, pool, _ = make_pool(64, {})
    seg = pool._new_entry(("seg", "/s.gguf"), "/s.gguf", GB, None, kind="segment",
                          segment=object())
    from gmlx.serve.residency_segment import _Take

    with pool._lock:
        pool._takes = (_Take(seg, GB, None, 0.0, seg=True),)
    # A snapshot drop lands on another segment after this segment's _drop() cleared.
    cm.note_landed(2 * GB)
    landings_before = cm.peer_landings()
    with pool._lock:
        pool._land(lambda t: t.seg and t.key is seg, cleared=True)
    # Landing the teardown advances peer_landings() without wiping the concurrent snapshot.
    assert cm.peer_landings() == landings_before + 1
    assert cm._dirty and cm._landed_bytes == 2 * GB
    # Governor cache clear resets landed-cache dirty state.
    governor._clear_cache()
    assert not cm._dirty and cm._landed_bytes == 0
