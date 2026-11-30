"""Every read of the memory MLX's cache may hold counts the peer bytes that
landed in it as free: a read off the decode path clears the cache first
when a take landed since the last clear, and a read on a decode step or a
frame's receipt, which must not clear, counts those bytes as free."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from gmlx.cluster import memory as cm

GB = 1 << 30
BASE = 40 * GB          # the memory not wired, as the kernel reads it
LANDED = 3 * GB         # the bytes of the takes that landed since the clear
CACHED = 2 * GB         # MLX's buffer cache


@pytest.fixture
def landed(monkeypatch):
    """A landing since the last clear, a clear and each memory read
    recorded in order."""
    import mlx.core as mx

    from gmlx.serve import kernel_vm

    events: list = []
    monkeypatch.setattr(cm, "_dirty", True)
    monkeypatch.setattr(cm, "_landed_bytes", LANDED)
    monkeypatch.setattr(mx, "clear_cache", lambda: events.append("clear"))
    monkeypatch.setattr(mx, "get_cache_memory", lambda: CACHED)
    monkeypatch.setattr(kernel_vm, "unwired_bytes", lambda: events.append("read") or BASE)
    return events


def _store_floor(monkeypatch):
    from gmlx.cache.apc_manager import GmlxAPCManager

    monkeypatch.setattr("gmlx.serve.governor.armed_kernel_floor_bytes", lambda: 1)
    return GmlxAPCManager._kernel_floor_hit()


def _arena_clamp(monkeypatch):
    from gmlx.serve.residency_footprint import _env_arena_cap

    model = SimpleNamespace(ring_bytes=0, every_token_bytes=0)
    box = SimpleNamespace(room=SimpleNamespace(bytes=0), ram_bytes=128 * GB,
                          ring_fits=False, host_bytes=0)
    return _env_arena_cap(model, box, {}, 0)


def _idle_release(monkeypatch):
    from gmlx.serve import idle_release

    return idle_release._unwired()


def _governor_stats(monkeypatch):
    from gmlx.serve import governor

    monkeypatch.setattr(governor, "_ARMED_FLOOR", 1)
    monkeypatch.setattr(governor, "_kernel_waiters", lambda: 0)
    return governor.governor_stats()["kernel_unwired_bytes"]


def _node_report(monkeypatch, events):
    monkeypatch.setattr("gmlx.serve.capacity.cap_applies", lambda: True)
    monkeypatch.setattr("gmlx.gen.prefill_decay.headroom_bytes",
                        lambda: events.append("read") or BASE)
    monkeypatch.setattr("gmlx.gen.prefill_decay.own_wired_bytes", lambda: 0)
    return cm.node_memory_report()["headroom_bytes"]


def _load_read(monkeypatch):
    from gmlx.stream import budget

    return budget.unwired_cleared()


@pytest.mark.parametrize("site", ["store floor", "arena clamp", "idle release",
                                  "governor stats", "node report", "load read"])
def test_a_read_off_the_decode_path_clears_mlx_cache_first(site, landed, monkeypatch):
    """The prompt cache store's floor, the decode arena clamp, the idle
    release, the governor's stats, a follower's report to its peers and a
    load's read clear MLX's cache once, then read."""
    if site == "node report":
        got = _node_report(monkeypatch, landed)
    else:
        got = {"store floor": _store_floor, "arena clamp": _arena_clamp,
               "idle release": _idle_release, "governor stats": _governor_stats,
               "load read": _load_read}[site](monkeypatch)
    assert landed == ["clear", "read"]
    assert not cm._dirty and cm.landed_in_cache() == 0
    if site in ("idle release", "governor stats", "node report", "load read"):
        assert got == BASE


def test_a_follower_report_off_the_cap_does_not_clear(landed, monkeypatch):
    """Off the wired cap the headroom does not count MLX's cache as used:
    the report reads it as it stands."""
    monkeypatch.setattr("gmlx.serve.capacity.cap_applies", lambda: False)
    monkeypatch.setattr("gmlx.gen.prefill_decay.headroom_bytes",
                        lambda: landed.append("read") or BASE)
    monkeypatch.setattr("gmlx.gen.prefill_decay.own_wired_bytes", lambda: 0)
    assert cm.node_memory_report()["headroom_bytes"] == BASE
    assert landed == ["read"] and cm._dirty


def _feeder_room(nbytes):
    from gmlx.stream.decode_feeder import DecodeFeeder

    return DecodeFeeder._kernel_has_room(nbytes)


def _chunk_guard(nbytes):
    from gmlx.stream.expert_streaming import _ChunkGuard

    return _ChunkGuard(0, stall_s=0.0, wait_s=0.0)(nbytes)


@pytest.mark.parametrize("site", ["feeder room", "chunk guard"])
def test_a_read_on_a_decode_step_counts_the_landed_bytes_as_free(site, landed,
                                                                 monkeypatch):
    """The decode feeder's room check and the expert chunk guard never
    clear: they read the landed bytes MLX's cache holds as free, as far as
    the cache holds them."""
    monkeypatch.setattr("gmlx.stream.budget.kernel_floor_bytes", lambda: 0.0)
    fits = {"feeder room": _feeder_room, "chunk guard": _chunk_guard}[site]
    room = BASE + min(LANDED, CACHED)
    assert fits(room)
    assert not fits(room + 1)
    assert "clear" not in landed and cm._dirty


def test_a_frame_receipt_counts_the_landed_bytes_as_free(landed):
    from gmlx.cluster.transport import payload_room

    assert payload_room() == BASE + CACHED
    assert landed == ["read"] and cm._dirty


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
