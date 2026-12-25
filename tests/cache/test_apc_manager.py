#!/usr/bin/env python3
"""gmlx-owned APC manager: build gate + from_env knob mirror, the bridge
channel, and the residency wiring that leaves apc.from_env unpatched and
unused (pinned APC_ENABLED=0 around the stock load; the effective enablement
crosses as GMLX_APC_ENABLED). CPU-only, fake stock loads, no model files."""
from __future__ import annotations

from gmlx.memory import policy as _mem_policy
import os
from types import SimpleNamespace

import pytest

apc = pytest.importorskip("gmlx._vendor.mlx_vlm.apc")

import gmlx.serve.bridge_vlm as serving  # noqa: E402
from gmlx.cache.apc_manager import GmlxAPCManager, build_apc_manager  # noqa: E402
from gmlx.serve.residency import _RuntimeProxy, _ResidencyPool, _active_entry  # noqa: E402

# A Mac of 16 GB, as most users run (tests/host_box.py).
pytestmark = pytest.mark.host_gb(16)

GB = 1024**3


# -- build gate + knobs --

def test_build_gate_absent_or_off(monkeypatch):
    monkeypatch.delenv("GMLX_APC_ENABLED", raising=False)
    assert build_apc_manager() is None
    monkeypatch.setenv("GMLX_APC_ENABLED", "0")
    assert build_apc_manager() is None


def test_build_reads_the_env_from_env_reads(monkeypatch):
    monkeypatch.setenv("GMLX_APC_ENABLED", "1")
    monkeypatch.setenv("APC_BLOCK_SIZE", "32")
    monkeypatch.setenv("APC_NUM_BLOCKS", "8")
    monkeypatch.delenv("APC_DISK_PATH", raising=False)
    m = build_apc_manager(model_namespace="/m/a.gguf")
    assert isinstance(m, GmlxAPCManager)
    assert m.block_size == 32
    assert len(m.pool) == 8
    assert m.disk is None


def test_disk_namespace_key_wins_over_the_model_path(monkeypatch, tmp_path):
    seen = {}

    class FakeStore:
        def __init__(self, path, *, namespace, **kw):
            seen["ns"] = namespace

        def set_write_callbacks(self, success, failure):
            pass

    monkeypatch.setattr(apc, "DiskBlockStore", FakeStore)
    monkeypatch.setenv("GMLX_APC_ENABLED", "1")
    monkeypatch.setenv("APC_DISK_PATH", str(tmp_path))
    monkeypatch.setenv("APC_DISK_NAMESPACE", "shared")
    build_apc_manager(model_namespace="/m/a.gguf")
    assert seen["ns"] == "shared"
    monkeypatch.delenv("APC_DISK_NAMESPACE")
    build_apc_manager(model_namespace="/m/a.gguf")
    assert seen["ns"] == "/m/a.gguf"


def test_disk_namespace_folds_in_the_rope_options(monkeypatch, tmp_path):
    """The disk tier outlives a model instance: KV made under one rope
    scaling must never be read under another, and no options keep the
    namespace as it was."""
    from gmlx.load.rope_scaling import RopeOverride

    seen = []

    class FakeStore:
        def __init__(self, path, *, namespace, **kw):
            seen.append(namespace)

        def set_write_callbacks(self, success, failure):
            pass

    monkeypatch.setattr(apc, "DiskBlockStore", FakeStore)
    monkeypatch.setenv("GMLX_APC_ENABLED", "1")
    monkeypatch.setenv("APC_DISK_PATH", str(tmp_path))
    monkeypatch.delenv("APC_DISK_NAMESPACE", raising=False)
    four = RopeOverride(rope_scaling="yarn", rope_scale=4.0)
    for ov in (None, RopeOverride(), four,
               RopeOverride(rope_scaling="yarn", rope_scale=2.0), four):
        build_apc_manager(model_namespace="/m/a.gguf", rope_override=ov)
    assert seen[0] == seen[1] == "/m/a.gguf"
    assert seen[2].startswith("/m/a.gguf#rope-")
    assert len({seen[0], seen[2], seen[3]}) == 3
    assert seen[2] == seen[4]
    monkeypatch.setenv("APC_DISK_NAMESPACE", "shared")
    build_apc_manager(model_namespace="/m/a.gguf", rope_override=four)
    assert seen[-1] == "shared" + seen[2][len("/m/a.gguf"):]


def test_build_defaults_match_stock(monkeypatch):
    monkeypatch.setenv("GMLX_APC_ENABLED", "1")
    for k in ("APC_BLOCK_SIZE", "APC_NUM_BLOCKS", "APC_DISK_PATH"):
        monkeypatch.delenv(k, raising=False)
    m = build_apc_manager()
    assert m.block_size == apc.DEFAULT_BLOCK_SIZE
    assert len(m.pool) == apc.DEFAULT_NUM_BLOCKS


def test_build_rebinds_the_free_ram_read_in_process(monkeypatch):
    """The stock exact disk-restore gate shells out to vm_stat, and a
    fork beside a Metal-mapped arena copies the arena. The build rebinds
    it to the mach counters, and no program runs while they read."""
    import subprocess

    from gmlx.memory import kernel as kernel_vm

    if kernel_vm.snapshot() is None:
        pytest.skip("mach counters unavailable")
    monkeypatch.setenv("GMLX_APC_ENABLED", "1")
    for k in ("APC_BLOCK_SIZE", "APC_NUM_BLOCKS", "APC_DISK_PATH"):
        monkeypatch.delenv(k, raising=False)
    build_apc_manager()
    def no_program(*a, **k):
        raise AssertionError("a program ran")
    monkeypatch.setattr(subprocess, "run", no_program)
    monkeypatch.setattr(subprocess, "check_output", no_program)
    assert apc._free_ram_bytes() > 0


def test_the_free_ram_read_never_runs_vm_stat_from_path(monkeypatch, tmp_path):
    """Without the mach counters, stock runs the vm_stat on PATH, which can
    lie in a folder that a container client writes. The rebound read runs
    /usr/bin/vm_stat by its path instead, with posix_spawn, so the gate
    still reads the memory."""
    import subprocess

    import host_box

    from gmlx.cache import apc_manager
    from gmlx.memory import kernel as mem_kernel

    planted = tmp_path / "vm_stat"
    planted.write_text(f"#!/bin/sh\ntouch {tmp_path}/ran\n")
    planted.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    def stock():
        """Stock's fallback without psutil, which another test may already
        have replaced in the module."""
        import subprocess
        subprocess.check_output(["vm_stat"], timeout=1.0)
        return 0

    monkeypatch.setattr(apc, "_free_ram_bytes", stock)
    monkeypatch.setattr(mem_kernel, "snapshot", lambda: None)
    # The real /usr/bin/vm_stat read, which the simulated host replaces.
    monkeypatch.setattr(apc_manager, "_vm_stat_free_ram_bytes",
                        host_box.real("vm_stat_free_ram"))
    monkeypatch.setenv("GMLX_APC_ENABLED", "1")
    for k in ("APC_BLOCK_SIZE", "APC_NUM_BLOCKS", "APC_DISK_PATH"):
        monkeypatch.delenv(k, raising=False)
    build_apc_manager()
    runs = []
    real_run = subprocess.run
    def run(argv, **kw):
        runs.append((argv, kw.get("close_fds")))
        return real_run(argv, **kw)
    monkeypatch.setattr(subprocess, "run", run)
    assert apc._free_ram_bytes() > 0
    assert runs == [(["/usr/bin/vm_stat"], False)]
    assert not (tmp_path / "ran").exists()


def test_free_ram_read_without_mach_counters_runs_vm_stat_once_per_interval(
        monkeypatch):
    """mlx-vlm 0.7.3 also reads free RAM for the memory headroom in every
    _make_room. Without the mach counters the rebound read runs
    /usr/bin/vm_stat, so the build puts it behind a cache."""
    from gmlx.cache import apc_manager
    from gmlx.memory import kernel as mem_kernel

    calls = []

    def vm_stat_read():
        calls.append(1)
        return 40 * GB

    monkeypatch.setattr(mem_kernel, "_disabled", "test")
    monkeypatch.setattr(apc_manager, "_vm_stat_free_ram_bytes", vm_stat_read)
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: 0)
    monkeypatch.setenv("GMLX_APC_ENABLED", "1")
    for k in ("APC_BLOCK_SIZE", "APC_NUM_BLOCKS", "APC_DISK_PATH"):
        monkeypatch.delenv(k, raising=False)
    m = build_apc_manager()
    # Direct _memory_headroom calls still go through the cached vm_stat reader.
    for _ in range(8):
        assert m._memory_headroom() > 0
    assert len(calls) == 1
    assert apc._free_ram_bytes() == 40 * GB
    bound = apc._free_ram_bytes
    build_apc_manager()
    assert apc._free_ram_bytes is bound


def test_cached_free_ram_rereads_after_the_interval():
    from gmlx.cache.apc_manager import _cached_free_ram

    now = [100.0]
    reads = []

    def read():
        reads.append(1)
        return len(reads)

    cached = _cached_free_ram(read, ttl=1.0, clock=lambda: now[0])
    assert cached() == 1 and cached() == 1
    now[0] += 1.0
    assert cached() == 2


def _full_manager(monkeypatch):
    """A manager holding 32 idle blocks, with the working-set term never
    the limit, so the free-RAM reading decides the headroom."""
    import mlx.core as mx

    import gmlx.gen.prefill_decay as prefill_decay

    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: 100 * GB)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 0)
    monkeypatch.setattr(prefill_decay, "streamed_tracked_bytes", lambda: 0.0)
    m = GmlxAPCManager(num_blocks=64, block_size=16)
    k = mx.zeros((1, 2, 512, 16), mx.float16)
    m.release(m.store_kv_blocks(list(range(512)), [k, k], [k, k]))
    assert len(m.hash_table) == 32
    block = next(b.resident_bytes() for b in m.pool if b.block_hash is not None)
    m.memory_reserve_bytes = 0
    m._working_set_bytes = 100 * GB
    m.memory_max_bytes = 10 * GB
    return m, block


def test_make_room_rereads_headroom_after_same_cache_eviction(monkeypatch):
    """When room under macos_headroom_bytes() is short, _make_room evicts
    coldest blocks from that same cache to make room and succeeds."""
    from gmlx.memory import ceiling as mem_ceiling

    m, block = _full_manager(monkeypatch)
    base = 4 * block

    def live_room():
        return float(base + m.stats.memory_evictions * block)

    monkeypatch.setattr(mem_ceiling, "macos_headroom_bytes", live_room)
    results = [(m._make_room(6 * block), len(m.hash_table),
                m.stats.memory_evictions) for _ in range(4)]
    assert results == [(True, 30, 2)] * 4


def test_only_a_make_room_cache_clear_rereads_the_cached_free_ram(
        monkeypatch):
    """When macos_headroom_bytes is unavailable (CPU/Linux), _make_room
    falls back to _memory_headroom and clears MLX cache on shortfall."""
    import mlx.core as mx

    from gmlx.cache.apc_manager import _cached_free_ram
    from gmlx.memory import ceiling as mem_ceiling

    monkeypatch.setattr(mem_ceiling, "macos_headroom_bytes", lambda: None)
    m, _ = _full_manager(monkeypatch)
    reads = []

    def live():
        reads.append(1)
        return 4 * GB

    monkeypatch.setattr(apc, "_free_ram_bytes",
                        _cached_free_ram(live, ttl=1.0, clock=lambda: 0.0))
    cache = [1 * GB]
    monkeypatch.setattr(mx, "get_cache_memory", lambda: cache[0])
    monkeypatch.setattr(mx, "clear_cache", lambda: cache.__setitem__(0, 0))
    assert m._make_room()
    mx.clear_cache()
    assert m._make_room()
    assert len(reads) == 1

    empty = GmlxAPCManager(num_blocks=64, block_size=16)
    empty.memory_reserve_bytes = 0
    empty._working_set_bytes = 100 * GB
    empty.memory_max_bytes = 10 * GB
    cache[0] = 1 * GB
    assert not empty._make_room(8 * GB)
    assert cache[0] == 0
    assert len(reads) == 2


def _streamed_registry(monkeypatch):
    import gmlx.gen.prefill_decay as prefill_decay

    for name in ("_UNTRACKED_WEIGHTS", "_UNTRACKED_OWNERS",
                 "_STREAMED_TRACKED", "_STREAMED_CAP", "_BUILD_CREDIT"):
        monkeypatch.setattr(prefill_decay, name, {})
    return prefill_decay


@pytest.mark.parametrize("cls", ["vendored", "gmlx"])
def test_make_room_credits_streamed_weight_bytes(monkeypatch, cls):
    """A streamed model's mapped file sits in the active count. Its
    streamed bytes are page cache, so the working-set term credits them,
    and the free-RAM term still bounds the room."""
    import mlx.core as mx
    from gmlx.memory import ceiling as mem_ceiling

    pd = _streamed_registry(monkeypatch)
    monkeypatch.setattr(mem_ceiling, "macos_headroom_bytes", lambda: None)
    free = [24 * GB]
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: free[0])
    monkeypatch.setattr(mx, "get_active_memory", lambda: 106 * GB)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 0)
    manager = apc.APCManager if cls == "vendored" else GmlxAPCManager
    m = manager(num_blocks=64, block_size=16)
    m._working_set_bytes = 112 * GB
    m.memory_reserve_bytes = 11 * GB
    assert not m._make_room()
    pd.note_streamed_tracked_bytes(27 * GB, key=("/models/q4e.gguf",),
                                   source="table")
    assert m._memory_headroom() == 24 * GB
    assert m._make_room()
    free[0] = 4 * GB
    assert not m._make_room()


def test_autosize_credits_streamed_weight_bytes(monkeypatch):
    for k in ("APC_NUM_BLOCKS", "APC_EXACT_CACHE_ENTRIES"):
        monkeypatch.delenv(k, raising=False)
    import mlx.core as mx

    pd = _streamed_registry(monkeypatch)
    streamed = pd.streamed_tracked_bytes
    _autosize_rig(monkeypatch, budget=100 * GB)
    monkeypatch.setattr(pd, "streamed_tracked_bytes", streamed)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 106 * GB)
    m = GmlxAPCManager(num_blocks=2048, block_size=16)
    m.autosize(_fake_model())
    assert m.num_blocks == 2048 and m._exact_budget_bytes == 0
    pd.note_streamed_tracked_bytes(27 * GB, key=("/models/q4e.gguf",),
                                   source="table")
    m = GmlxAPCManager(num_blocks=2048, block_size=16)
    m.autosize(_fake_model())
    assert m.num_blocks > 2048 and m._exact_budget_bytes > 0


def test_governor_eviction_drops_the_cached_free_ram(monkeypatch):
    from gmlx.cache.apc_manager import _cached_free_ram

    m, _ = _full_manager(monkeypatch)
    reads = []

    def live():
        reads.append(1)
        return 4 * GB

    read = _cached_free_ram(live, ttl=1.0, clock=lambda: 0.0)
    monkeypatch.setattr(apc, "_free_ram_bytes", read)
    read()
    assert m.governor_evict(0.5) > 0
    read()
    assert len(reads) == 2


def test_evict_bytes_takes_the_coldest_idle_blocks_then_a_clone(monkeypatch):
    """An eviction by bytes stops at the figure asked: it takes the blocks
    released longest ago, one at a time, and leaves a later prompt's
    blocks, an exact-prefix clone and the blocks a row still leases. Only
    a figure the idle blocks cannot cover reaches the clone."""
    import mlx.core as mx

    from gmlx.cache.kv_cache import KVCache

    m, block = _full_manager(monkeypatch)
    k = mx.zeros((1, 2, 64, 16), mx.float16)
    m.release(m.store_kv_blocks(list(range(1000, 1064)), [k, k], [k, k]))
    leased = m.store_kv_blocks(list(range(2000, 2064)), [k, k], [k, k])
    clone = KVCache()
    clone.update_and_fetch(k, k)
    m._exact_cache[1] = apc.APCExactCacheEntry(
        token_ids=(1,), extra_hash=0, prompt_cache=[clone])
    clone_bytes = apc._cache_nbytes([clone])
    assert clone_bytes > 0
    cold = []
    b = m._free_head
    while b is not None:
        if b.block_hash is not None:
            cold.append(b.block_hash)
        b = b.next
    assert len(cold) == 36 and len(leased) == 4
    idle = 36 * block
    assert m.reclaimable_bytes() == idle + clone_bytes

    assert m.evict_bytes(3 * block - 1) == 3 * block
    assert [h for h in cold if h not in m.hash_table] == cold[:3]
    assert 1 in m._exact_cache

    assert m.evict_bytes(idle) == idle - 3 * block + clone_bytes
    assert not m._exact_cache
    assert {id(b) for b in m.hash_table.values()} == {id(b) for b in leased}
    assert m.reclaimable_bytes() == 0


def test_pool_bytes_follow_stores_evictions_growth_and_a_clear(monkeypatch):
    """The pool's resident bytes are kept as its blocks change, where a
    scan of the pool read them: the figure equals the scan after a store,
    an eviction, an overwrite of a block, pool growth and a clear."""
    import mlx.core as mx

    m, block = _full_manager(monkeypatch)

    def scan():
        return sum(b.resident_bytes() for b in m.pool)

    assert m._pool_bytes.bytes == scan()
    held = scan()
    k = mx.zeros((1, 2, 64, 16), mx.float16)
    m.release(m.store_kv_blocks(list(range(1000, 1064)), [k, k], [k, k]))
    leased = m.store_kv_blocks(list(range(2000, 2064)), [k, k], [k, k])
    assert m._pool_bytes.bytes == scan() >= max(held, 8 * block)
    assert m.resident_bytes() == scan() and m.governor_bytes() >= scan()

    assert m.evict_bytes(3 * block) == 3 * block
    assert m._pool_bytes.bytes == scan()

    leased[0].set_kv([k[..., :8, :]], [k[..., :8, :]])
    assert m._pool_bytes.bytes == scan()

    n = len(m.pool)
    monkeypatch.delenv("APC_NUM_BLOCKS", raising=False)
    monkeypatch.delenv("APC_MAX_POOL_TENSORS", raising=False)
    _autosize_rig(monkeypatch, budget=100 * GB)
    m.autosize(_fake_model())
    assert len(m.pool) > n
    assert all(b._tally is m._pool_bytes for b in m.pool)

    m.release(leased)
    m.clear()
    assert m._pool_bytes.bytes == scan() == 0


def test_an_eviction_by_bytes_gives_the_headroom_its_bytes(monkeypatch):
    """The admission gate reads the headroom again after it evicts and
    clears the buffer cache (``governor.cover_admission_shortfall``). Each
    block holds its own buffers, so the bytes ``evict_bytes`` reports are
    bytes the headroom gains. The cache is wired beside the active bytes
    under a raised limit, so the headroom counts it until the clear."""
    import mlx.core as mx

    from gmlx.gen.prefill_decay import headroom_bytes

    if os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available():
        pytest.skip("reads the Metal allocator's active memory")
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: 100 * GB)
    m = GmlxAPCManager(num_blocks=64, block_size=16)
    k = mx.random.normal((1, 8, 512, 2048)).astype(mx.float16)
    mx.eval(k)
    m.release(m.store_kv_blocks(list(range(512)), [k, k], [k, k]))
    assert len(m.hash_table) == 32
    block = next(b.resident_bytes() for b in m.pool if b.block_hash is not None)
    assert block == 4 * k.nbytes // 32
    mx.synchronize()
    mx.clear_cache()
    before = headroom_bytes()
    freed = m.evict_bytes(16 * block)
    mx.clear_cache()
    gained = headroom_bytes() - before
    assert freed == 16 * block
    assert 0.9 * freed <= gained <= 1.1 * freed


def test_from_env_is_dead_under_the_pin(monkeypatch):
    monkeypatch.setenv("APC_ENABLED", "0")
    assert apc.from_env(model_namespace="/m/a.gguf") is None


# -- bridge channel --

def test_channel_pop_returns_and_clears():
    serving.publish_built_apc_manager("MGR")
    assert serving.pop_built_apc_manager() == "MGR"
    assert serving.pop_built_apc_manager() is None


# -- residency wiring --

def make_pool(*, enabled_windows=True, fail=False, registry=False):
    """Pool whose fake stock load plays the bridge's part: records the APC env
    it sees and publishes a manager on the channel when the gmlx gate is on.
    ``registry`` leaves the model cache as the ModelCacheRegistry stock
    load turns the dict into."""
    from gmlx._vendor.mlx_vlm.server.runtime import ModelCacheRegistry

    proxy = _RuntimeProxy(SimpleNamespace(metrics=None))
    seen = []
    built = []

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        seen.append({k: os.environ.get(k)
                     for k in ("APC_ENABLED", "GMLX_APC_ENABLED")})
        cache = {"model_path": model_path, "apc_manager": None}
        if registry:
            reg = ModelCacheRegistry()
            reg.set("text_generation", cache)
            proxy.model_cache = reg
        else:
            proxy.model_cache = cache
        proxy.response_generator = SimpleNamespace(apc_manager=None)
        proxy.apc_manager = None                    # stock: from_env returned None
        if os.environ.get("GMLX_APC_ENABLED") == "1":
            mgr = f"GMLX-APC:{model_path}"
            built.append(mgr)
            serving.publish_built_apc_manager(mgr)
        if fail:
            raise RuntimeError("load failed")

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, 200 * GB, (),
        footprint_fn=lambda p: GB, in_flight_fn=lambda: 0)
    return proxy, pool, seen, built


def _acq(pool, path, **kw):
    e = pool.acquire(path, None, "auto", **kw)
    _active_entry.set(e)
    return e


@pytest.mark.parametrize("registry", [False, True], ids=["dict", "registry"])
def test_manager_wired_into_entry_cache_and_rg(monkeypatch, registry):
    monkeypatch.delenv("APC_ENABLED", raising=False)
    monkeypatch.delenv("GMLX_APC_ENABLED", raising=False)
    _proxy, pool, seen, built = make_pool(registry=registry)
    e = _acq(pool, "/m/a.gguf", env={"APC_ENABLED": "1"})
    assert built == ["GMLX-APC:/m/a.gguf"]
    assert e.apc_manager == built[0]                       # proxy target
    assert e.model_cache["apc_manager"] == built[0]        # unload/reuse cache
    assert e.response_generator.apc_manager == built[0]    # lazy BatchGenerator read
    assert serving.pop_built_apc_manager() is None         # channel drained
    assert os.environ.get("APC_ENABLED") is None           # window restored
    assert os.environ.get("GMLX_APC_ENABLED") is None


def test_ambient_env_enables_without_config(monkeypatch):
    # APC_ENABLED=1 in the shell (no config cache block) still enables the
    # cache - the documented plain-env flow the disk e2e exercises.
    monkeypatch.setenv("APC_ENABLED", "1")
    monkeypatch.delenv("GMLX_APC_ENABLED", raising=False)
    _proxy, pool, seen, built = make_pool()
    e = _acq(pool, "/m/a.gguf", env=None)
    assert seen[-1] == {"APC_ENABLED": "0", "GMLX_APC_ENABLED": "1"}
    assert e.apc_manager == built[0]
    assert os.environ["APC_ENABLED"] == "1"                # ambient value restored


def test_config_off_beats_ambient_on(monkeypatch):
    # An explicit cache.enabled: false window pins the gate off even when the
    # shell exports APC_ENABLED=1 - the stock window-over-ambient precedence.
    monkeypatch.setenv("APC_ENABLED", "1")
    monkeypatch.delenv("GMLX_APC_ENABLED", raising=False)
    _proxy, pool, seen, built = make_pool()
    e = _acq(pool, "/m/a.gguf", env={"APC_ENABLED": "0"})
    assert seen[-1]["GMLX_APC_ENABLED"] == "0"
    assert built == []
    assert e.apc_manager is None


def test_disabled_build_wires_nothing(monkeypatch):
    monkeypatch.delenv("APC_ENABLED", raising=False)
    monkeypatch.delenv("GMLX_APC_ENABLED", raising=False)
    _proxy, pool, _seen, built = make_pool()
    e = _acq(pool, "/m/a.gguf", env=None)
    assert built == []
    assert e.apc_manager is None
    assert e.response_generator.apc_manager is None


def test_failed_load_drains_the_channel(monkeypatch):
    monkeypatch.delenv("APC_ENABLED", raising=False)
    monkeypatch.delenv("GMLX_APC_ENABLED", raising=False)
    _proxy, pool, _seen, built = make_pool(fail=True)
    with pytest.raises(RuntimeError):
        _acq(pool, "/m/a.gguf", env={"APC_ENABLED": "1"})
    assert built                                            # bridge did build
    assert serving.pop_built_apc_manager() is None          # but never leaks
    assert os.environ.get("APC_ENABLED") is None
    assert os.environ.get("GMLX_APC_ENABLED") is None


# -- pool autosize --

def _fake_model(layers=10, n_kv=4, head_dim=64):
    cfg = SimpleNamespace(num_hidden_layers=layers, num_attention_heads=8,
                          num_key_value_heads=n_kv, head_dim=head_dim)
    return SimpleNamespace(config=cfg)


def _weights_held(monkeypatch, held=0):
    import mlx.core as mx

    import gmlx.gen.prefill_decay as prefill_decay

    monkeypatch.setattr(prefill_decay, "untracked_weight_bytes", lambda: 0.0)
    monkeypatch.setattr(prefill_decay, "streamed_tracked_bytes", lambda: 0.0)
    monkeypatch.setattr(mx, "get_active_memory", lambda: int(held))


def _autosize_rig(monkeypatch, budget):
    import gmlx.memory.ceiling as capacity

    monkeypatch.setattr(capacity, "working_budget_bytes", lambda: budget)
    _weights_held(monkeypatch)


def test_a_qwen4exp_block_is_priced_at_the_k_and_v_it_holds(monkeypatch):
    """A qwen4exp prompt-cache store puts each QSA layer's K and V in the
    pool's blocks; the indexer keys and block keys ride the store's
    record whole. The pool sizes its blocks at what one stored block
    holds, while the live cache price keeps the indexer and block keys."""
    import mlx.core as mx

    from gmlx.models.qwen4_exp.model import ModelArgs, QSAKVCache
    from gmlx.serve.mem_preflight import kv_layer_costs, per_token_bytes

    monkeypatch.delenv("APC_NUM_BLOCKS", raising=False)
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: 100 * GB)
    _autosize_rig(monkeypatch, budget=100 * GB)
    args = ModelArgs(num_hidden_layers=4, full_attention_interval=2,
                     num_key_value_heads=2, head_dim=16,
                     indexer_head_dim=8, compress_ratios=[0, 4, 0, 4])
    model = SimpleNamespace(config=args)
    m = GmlxAPCManager(num_blocks=8, block_size=16)
    m.autosize(model)
    tokens = 64
    qsa = [QSAKVCache(4), QSAKVCache(4)]
    for c in qsa:
        rows = mx.zeros((1, 2, tokens, 16), mx.bfloat16)
        c.append_qsa(rows, rows, mx.zeros((1, tokens, 8), mx.bfloat16))
    m.release(m.store_kv_blocks(list(range(tokens)),
                                [c.keys for c in qsa],
                                [c.values for c in qsa]))
    block = next(b.resident_bytes() for b in m.pool
                 if b.block_hash is not None)
    assert block == m.block_size * m._pool_per_token_bytes
    assert per_token_bytes(kv_layer_costs(model)) > m._pool_per_token_bytes


def test_autosize_extends_pool_to_budget_share(monkeypatch):
    import gmlx.cache.apc_manager as am

    monkeypatch.delenv("APC_NUM_BLOCKS", raising=False)
    monkeypatch.delenv("APC_MAX_POOL_TENSORS", raising=False)
    _autosize_rig(monkeypatch, budget=100 * GB)
    m = GmlxAPCManager(num_blocks=2048, block_size=16)
    m.autosize(_fake_model())
    per_tok = 10 * 2 * 4 * 64 * 2.0  # layers x 2KV x kv_heads x hd x fp16
    # A block is one stacked buffer, so the cap counts blocks.
    want = min(int(100 * GB * 0.5 // (16 * per_tok)), am._MAX_POOL_TENSORS)
    assert m.num_blocks == want > 2048
    assert len(m.pool) == want
    assert m._free_tail is m.pool[-1]  # new blocks join the free queue


def test_autosize_takes_the_whole_share_on_a_27b_hybrid(monkeypatch):
    # Qwen3.5 27B geometry: 16 attention layers among 64. A block is one
    # stacked buffer, so the tensor cap does not scale with the layers.
    monkeypatch.delenv("APC_NUM_BLOCKS", raising=False)
    monkeypatch.delenv("APC_MAX_POOL_TENSORS", raising=False)
    _autosize_rig(monkeypatch, budget=200 * GB)
    cfg = SimpleNamespace(
        model_type="qwen3_5", num_hidden_layers=64, num_attention_heads=16,
        num_key_value_heads=4, head_dim=256, full_attention_interval=4,
        linear_num_value_heads=32, linear_num_key_heads=16,
        linear_key_head_dim=128, linear_value_head_dim=128,
        linear_conv_kernel_dim=4)
    m = GmlxAPCManager(num_blocks=2048, block_size=64)
    m.autosize(SimpleNamespace(config=cfg))
    per_tok = 16 * 2 * 4 * 256 * 2.0
    share = int(200 * GB * 0.5 // (64 * per_tok))
    assert m.num_blocks == share > 450000 // (2 * 16)


def test_autosize_env_and_floor_win(monkeypatch):
    _autosize_rig(monkeypatch, budget=100 * GB)
    m = GmlxAPCManager(num_blocks=2048, block_size=16)
    monkeypatch.setenv("APC_NUM_BLOCKS", "2048")
    m.autosize(_fake_model())
    assert m.num_blocks == 2048
    monkeypatch.delenv("APC_NUM_BLOCKS", raising=False)
    _autosize_rig(monkeypatch, budget=1 * GB)  # target below current cap
    m.autosize(_fake_model(layers=100))
    assert m.num_blocks == 2048  # never shrinks
    m.autosize(None)
    assert m.num_blocks == 2048


def test_autosize_byte_cap_follows_the_budgets(monkeypatch):
    # The stock byte cap (at most 8 GiB) and reserve would evict the pool
    # below its autosized share; both follow the gmlx working budget.
    for k in ("APC_NUM_BLOCKS", "APC_EXACT_CACHE_ENTRIES",
              "APC_MEMORY_MAX_GB", "APC_MEMORY_RESERVE_GB"):
        monkeypatch.delenv(k, raising=False)
    _autosize_rig(monkeypatch, budget=100 * GB)
    m = GmlxAPCManager(num_blocks=2048, block_size=16)
    m.autosize(_fake_model())
    per_tok = 10 * 2 * 4 * 64 * 2.0
    pool = m.num_blocks * 16 * per_tok
    assert m.memory_max_bytes >= int(pool + m._exact_budget_bytes)
    assert m.memory_reserve_bytes == 0
    assert m._working_set_bytes == 100 * GB
    monkeypatch.setenv("APC_MEMORY_MAX_GB", "2")
    monkeypatch.setenv("APC_MEMORY_RESERVE_GB", "3")
    m = GmlxAPCManager(num_blocks=2048, block_size=16)
    m.autosize(_fake_model())
    assert m.memory_max_bytes == 2 * (1 << 30)
    assert m.memory_reserve_bytes == 3 * (1 << 30)


def _long_prompt_admission(monkeypatch):
    """Autosize a manager holding 32 idle blocks, then admit a 100k-token
    prompt whose predicted prefill (64 KB per token, twice) exceeds the
    10 GB left under the 100 GB budget. Returns (manager, disk flushes)."""
    import mlx.core as mx
    from gmlx._vendor.mlx_vlm.models import cache as vc
    from gmlx.memory import ceiling as mem_ceiling
    from gmlx.memory import kernel as mem_kernel

    _autosize_rig(monkeypatch, budget=100 * GB)
    monkeypatch.setattr(mem_kernel, "ram_bytes", lambda: float(128 * GB))
    monkeypatch.setattr(mem_ceiling, "working_set_bytes", lambda: float(100 * GB))
    monkeypatch.setattr(mem_ceiling, "_CAP", False)
    m = GmlxAPCManager(num_blocks=64, block_size=16)
    m.autosize(_fake_model())
    k = mx.zeros((1, 2, 512, 16), mx.float16)
    m.release(m.store_kv_blocks(list(range(512)), [k, k], [k, k]))
    assert len(m.hash_table) == 32
    flushes = []
    m.disk = SimpleNamespace(flush=lambda: flushes.append(1))
    monkeypatch.setattr(mx, "get_active_memory", lambda: 90 * GB)
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: 40 * GB)

    class _LM:
        def make_cache(self):
            return [vc.KVCache(), vc.KVCache()]

    kk = mx.zeros((1, 8, 1024, 128), mx.float16)
    m.memory_plan.observe_kv([kk] * 16, [kk] * 16, live_bytes=0)
    m.coordinator(_LM()).prepare_prefill([100_000], prefill_step_size=2048)
    return m, flushes


def test_autosize_drops_the_stock_prefill_reserve(monkeypatch):
    # The stock prefill reserve evicts idle blocks and exact entries until
    # the predicted prefill fits; autosize leaves pressure to the governor,
    # so only APC_MEMORY_RESERVE_GB brings it back. The disk queue still
    # flushes at every prepare.
    for k in ("APC_NUM_BLOCKS", "APC_EXACT_CACHE_ENTRIES",
              "APC_MEMORY_MAX_GB", "APC_MEMORY_RESERVE_GB"):
        monkeypatch.delenv(k, raising=False)
    m, flushes = _long_prompt_admission(monkeypatch)
    assert len(m.hash_table) == 32
    assert m.stats.memory_evictions == 0
    assert m._prefill_reserve_bytes == 0
    assert flushes == [1]

    monkeypatch.setenv("APC_MEMORY_RESERVE_GB", "0")
    m, flushes = _long_prompt_admission(monkeypatch)
    assert m._prefill_reserve_bytes > 10 * GB
    assert m.stats.memory_evictions == 32
    assert len(m.hash_table) == 0
    assert flushes == [1]


def test_checkpoint_defaults_keep_the_guard_and_no_interval(monkeypatch):
    for k in ("APC_CHECKPOINT_GUARD_TOKENS", "APC_EXACT_PREFIX_GUARD_TOKENS",
              "APC_CHECKPOINT_INTERVAL_TOKENS"):
        monkeypatch.delenv(k, raising=False)
    m = GmlxAPCManager(num_blocks=8, block_size=16)
    assert m.exact_cache_guard_tokens == 16
    assert m.checkpoint_interval_tokens == 0
    monkeypatch.setenv("APC_CHECKPOINT_GUARD_TOKENS", "1")
    monkeypatch.setenv("APC_CHECKPOINT_INTERVAL_TOKENS", "2048")
    m = GmlxAPCManager(num_blocks=8, block_size=16)
    assert m.exact_cache_guard_tokens == 1
    assert m.checkpoint_interval_tokens == 2048


# Qwen3.8-27B Q4_K_S: 16 attention layers of 4 KV heads at head dim 256,
# fp16, beside 48 recurrent layers.
_Q38_27B_BYTES = 16363513568
_Q38_27B_CFG = dict(
    model_type="qwen3_5", num_hidden_layers=64, num_attention_heads=16,
    num_key_value_heads=4, head_dim=256, full_attention_interval=4,
    linear_num_value_heads=32, linear_num_key_heads=16,
    linear_key_head_dim=128, linear_value_head_dim=128,
    linear_conv_kernel_dim=4)
_Q38_27B_PER_TOK = 16 * 2 * 4 * 256 * 2.0


def _q38_27b_costs():
    from gmlx.serve.mem_preflight import kv_layer_costs

    cfg = SimpleNamespace(**_Q38_27B_CFG)
    return kv_layer_costs(SimpleNamespace(config=cfg))


def _pick(monkeypatch, tmp_path, costs, room, held=0):
    """_auto_block_size for a model whose cache would have ``room`` bytes
    of the budget once it loads, beside ``held`` bytes of weights already
    loaded, every APC setting at its default. The pick reads neither."""
    import gmlx.cache.apc_manager as am
    import gmlx.memory.ceiling as capacity
    import gmlx.commands.tool_preflight as tp

    for k in ("APC_BLOCK_SIZE", "APC_NUM_BLOCKS", "APC_MAX_POOL_TENSORS"):
        monkeypatch.delenv(k, raising=False)
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 1024)
    monkeypatch.setattr(tp, "_shards", lambda p: [str(f)])
    monkeypatch.setattr(tp, "_synth_config", lambda p: {"ok": True})
    monkeypatch.setattr(tp, "_kv_costs", lambda cfg: costs)
    # The stand-in shard is 1024 bytes; the budget carries the rest.
    budget = room + held + 1024
    monkeypatch.setattr(capacity, "working_budget_bytes", lambda: budget)
    _weights_held(monkeypatch, held)
    return am._auto_block_size(str(f))


def _block_size_on_a_mac(monkeypatch, tmp_path, costs, weights, gib, held=0):
    """(block size, cache room after the load) for a model of ``weights``
    file bytes on a Mac of ``gib`` GiB, governor settings at default."""
    import gmlx.memory.ceiling as capacity

    monkeypatch.delenv("GMLX_GOV_RESERVE_GB", raising=False)
    monkeypatch.delenv("GMLX_GOV_MARGIN", raising=False)
    room = capacity.ram_budget_bytes(gib << 30) - held - weights
    return _pick(monkeypatch, tmp_path, costs, room, held), room


def _pool_blocks(monkeypatch, cfg, free, bs):
    import gmlx.cache.apc_manager as am

    _autosize_rig(monkeypatch, budget=free)
    m = GmlxAPCManager(num_blocks=am._floor_blocks(bs), block_size=bs)
    m.autosize(SimpleNamespace(config=SimpleNamespace(**cfg)))
    return m.num_blocks


@pytest.mark.parametrize("gib, held", [(16, 0), (96, 0), (96, 30e9),
                                       (96, 60e9), (512, 0)])
def test_block_does_not_follow_the_budget_or_other_models(
        monkeypatch, tmp_path, gib, held):
    # The block is the same on every boot, so disk blocks written on one
    # boot are read on the next whatever else is loaded.
    bs, _room = _block_size_on_a_mac(
        monkeypatch, tmp_path, _q38_27b_costs(), _Q38_27B_BYTES, gib, held)
    assert bs == 128


def test_unreadable_header_keeps_the_stock_block(monkeypatch, tmp_path):
    import gmlx.cache.apc_manager as am
    import gmlx.commands.tool_preflight as tp

    assert _pick(monkeypatch, tmp_path, [(None, 1024.0)] * 10, 8e9) == 128
    monkeypatch.setattr(tp, "_synth_config", lambda p: None)
    assert am._auto_block_size(str(tmp_path / "m.gguf")) is None


@pytest.mark.parametrize("windows, bs", [
    ({64}, 64), ({96}, 32), ({1024, 128}, 128), ({48}, None), ({2047}, None)])
def test_block_divides_every_sliding_window(monkeypatch, tmp_path, windows, bs):
    # A block that does not divide a window sends that layer to the exact
    # tier. None keeps the stock 16.
    costs = [(None, 1024.0)] + [(w, 1024.0) for w in sorted(windows)]
    assert _pick(monkeypatch, tmp_path, costs, 8e9) == bs


@pytest.mark.parametrize("bs, blocks", [(16, 2048), (128, 256)])
def test_floor_is_32768_tokens_at_any_block(monkeypatch, bs, blocks):
    monkeypatch.setenv("GMLX_APC_ENABLED", "1")
    for k in ("APC_NUM_BLOCKS", "APC_DISK_PATH"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("APC_BLOCK_SIZE", str(bs))
    m = build_apc_manager()
    assert (m.block_size, len(m.pool)) == (bs, blocks)
    monkeypatch.setenv("APC_NUM_BLOCKS", "100")
    assert len(build_apc_manager().pool) == 100


def test_floor_follows_the_picked_block(monkeypatch, tmp_path):
    assert _pick(monkeypatch, tmp_path, _q38_27b_costs(), 8e9) == 128
    monkeypatch.setenv("GMLX_APC_ENABLED", "1")
    monkeypatch.delenv("APC_DISK_PATH", raising=False)
    m = build_apc_manager(model_namespace=str(tmp_path / "m.gguf"))
    assert (m.block_size, len(m.pool)) == (128, 256)


def test_27b_hybrid_takes_128_token_blocks_on_96_gb(monkeypatch, tmp_path):
    from gmlx.serve.mem_preflight import FixedRows

    costs = _q38_27b_costs()
    assert sum(isinstance(w, FixedRows) for w, _b in costs) == 48
    bs, free = _block_size_on_a_mac(
        monkeypatch, tmp_path, costs, _Q38_27B_BYTES, 96)
    assert bs == 128
    assert _pool_blocks(monkeypatch, _Q38_27B_CFG, free, bs) == 3632


def test_27b_hybrid_takes_its_full_share_on_512_gb(monkeypatch, tmp_path):
    bs, free = _block_size_on_a_mac(
        monkeypatch, tmp_path, _q38_27b_costs(), _Q38_27B_BYTES, 512)
    assert bs == 128
    share = int(free * 0.5 // (bs * _Q38_27B_PER_TOK))
    assert _pool_blocks(monkeypatch, _Q38_27B_CFG, free, bs) == share


def test_27b_beside_a_loaded_model_takes_its_share(monkeypatch, tmp_path):
    # 30 GB of another model held when the 27B loads on a 96 GB Mac leaves
    # a 13.5 GB share, under 2048 blocks of 128 (17.2 GB). The 32768-token
    # floor fits it, so the pool is the share.
    bs, free = _block_size_on_a_mac(
        monkeypatch, tmp_path, _q38_27b_costs(), _Q38_27B_BYTES, 96,
        held=30e9)
    share = free * 0.5
    assert bs == 128 and 13.5e9 < share < 2048 * 128 * _Q38_27B_PER_TOK
    assert (_pool_blocks(monkeypatch, _Q38_27B_CFG, free, bs)
            == int(share // (bs * _Q38_27B_PER_TOK)) > 256)


def test_qwen3_8b_q8_0_takes_128_token_blocks_on_96_gb(monkeypatch, tmp_path):
    cfg = dict(model_type="qwen3", num_hidden_layers=36,
               num_attention_heads=32, num_key_value_heads=8, head_dim=128)
    per_tok = 36 * 2 * 8 * 128 * 2.0
    bs, free = _block_size_on_a_mac(
        monkeypatch, tmp_path, [(None, 2 * 8 * 128 * 2.0)] * 36,
        8709519168, 96)
    assert bs == 128
    assert (_pool_blocks(monkeypatch, cfg, free, bs)
            == int(free * 0.5 // (bs * per_tok)))


@pytest.mark.parametrize("gib", [64, 96, 128])
def test_gpt_oss_blocks_keep_its_checkpoint_tier(monkeypatch, tmp_path, gib):
    # gpt-oss-20b: 12 layers slide over a 128-token window. A block that
    # does not divide the window sends them to the exact tier.
    from gmlx.cache.kv_cache import RotatingKVCache
    from gmlx.cache.snapshot import rotating_geometry

    costs = [(None, 2 * 8 * 64 * 2.0), (128, 2 * 8 * 64 * 2.0)] * 12
    bs, _free = _block_size_on_a_mac(
        monkeypatch, tmp_path, costs, 12109566560, gib)
    assert bs is not None
    rings = [RotatingKVCache(max_size=128) for _ in range(12)]
    assert rotating_geometry(rings, bs) == (128, 0)


def test_zero_pool_tensor_cap_means_no_cap(monkeypatch):
    import gmlx.cache.apc_manager as am

    monkeypatch.delenv("APC_NUM_BLOCKS", raising=False)
    monkeypatch.setenv("APC_MAX_POOL_TENSORS", "0")
    _autosize_rig(monkeypatch, budget=8 * GB)
    with monkeypatch.context() as mp:
        # A default under the share, so 0 read as the default would cap it.
        mp.setattr(am, "_MAX_POOL_TENSORS", 1000)
        m = GmlxAPCManager(num_blocks=2048, block_size=16)
        m.autosize(_fake_model())
    per_tok = 10 * 2 * 4 * 64 * 2.0
    share = int(8 * GB * 0.5 // (16 * per_tok))
    assert m.num_blocks == share > 1000


def test_exact_tier_byte_budget(monkeypatch):
    import mlx.core as mx

    from gmlx._vendor.mlx_vlm.apc import APCExactCacheEntry

    import gmlx.memory.ceiling as capacity
    import gmlx.gen.prefill_decay as prefill_decay

    monkeypatch.delenv("APC_EXACT_CACHE_ENTRIES", raising=False)
    monkeypatch.delenv("APC_NUM_BLOCKS", raising=False)
    monkeypatch.setattr(capacity, "working_budget_bytes", lambda: 100 * GB)
    monkeypatch.setattr(prefill_decay, "untracked_weight_bytes", lambda: 0.0)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    m = GmlxAPCManager(num_blocks=8, block_size=16)
    m.autosize(_fake_model())
    assert m._exact_cache_max == 64

    class FakeKVClone:
        def __init__(self):
            self.keys = mx.zeros((1, 4, 256, 64), dtype=mx.float16)

    m._exact_budget_bytes = 3 * FakeKVClone().keys.nbytes  # fits 3 entries
    for i in range(5):
        m._exact_cache[i] = APCExactCacheEntry(
            token_ids=(i,), extra_hash=0,
            prompt_cache=[FakeKVClone()])
    m._trim_exact_to_budget()
    assert set(m._exact_cache) == {2, 3, 4}  # oldest two evicted

    # explicit env keeps stock count semantics: no budget stashed
    m2 = GmlxAPCManager(num_blocks=8, block_size=16)
    monkeypatch.setenv("APC_EXACT_CACHE_ENTRIES", "2")
    m2.autosize(_fake_model())
    assert getattr(m2, "_exact_budget_bytes", None) is None


def test_exact_bytes_reaches_stats_snapshot():
    # Three silent gaps found on the DSv4-Flash cert, locked here:
    # the byte gauge must survive trim -> stats attr -> stats_snapshot
    # (upstream's APCStats.snapshot is a fixed whitelist that drops
    # dynamically-set attrs).
    import mlx.core as mx

    from gmlx._vendor.mlx_vlm.apc import APCExactCacheEntry

    class FakeKVClone:
        def __init__(self):
            self.keys = mx.zeros((1, 4, 64, 64), dtype=mx.float16)

    m = GmlxAPCManager(num_blocks=8, block_size=16)
    m._exact_budget_bytes = 10 * FakeKVClone().keys.nbytes
    m._exact_cache[1] = APCExactCacheEntry(
        token_ids=(1,), extra_hash=0,
        prompt_cache=[FakeKVClone()])
    m._trim_exact_to_budget()
    snap = m.stats_snapshot()
    assert snap.get("exact_bytes") == FakeKVClone().keys.nbytes


def test_exact_bytes_counts_cachelist_wrapped_layers():
    # deepseek_v4 make_cache wraps each sparse layer's caches in a
    # CacheList; walking the wrapper's vars sees cache objects, not
    # arrays, so the gauge read ~0 on the DSv4-Flash cert. entry_bytes
    # must unwrap one CacheList level and descend tuple-packed pools.
    import mlx.core as mx

    from gmlx._vendor.mlx_vlm.apc import APCExactCacheEntry

    class FakePool:
        def __init__(self):
            self._pbuf = (mx.zeros((1, 32, 8), dtype=mx.float16),
                          mx.zeros((1, 32, 8), dtype=mx.float16))

    class FakeList:
        def __init__(self):
            self.caches = [FakePool()]

    m = GmlxAPCManager(num_blocks=8, block_size=16)
    m._exact_budget_bytes = 10 ** 9
    m._exact_cache[1] = APCExactCacheEntry(
        token_ids=(1,), extra_hash=0,
        prompt_cache=[FakeList()])
    m._trim_exact_to_budget()
    expect = sum(a.nbytes for a in FakePool()._pbuf)
    assert m.stats.exact_bytes == expect


def test_inline_layer_major_store_enforces_budget():
    # store_kv_blocks' inline exact branch bypassed the budget wrappers
    # (count cap only); the trim must fire there too.
    import mlx.core as mx

    m = GmlxAPCManager(num_blocks=4, block_size=16)
    m._exact_cache_max = 64
    m._exact_budget_bytes = 1e12
    m._layer_major_memory_min_tokens = 32
    ks = [mx.zeros((1, 2, 160, 8)) for _ in range(2)]
    vs = [mx.zeros((1, 2, 160, 8)) for _ in range(2)]
    m.store_kv_blocks(list(range(160)), ks, vs)
    assert m.stats.exact_stores == 1
    one = m.stats.exact_bytes
    assert one > 0
    m._exact_budget_bytes = int(1.5 * one)  # fits one entry, not two
    for i in range(3):
        m.store_kv_blocks(list(range(1000 + i, 1160 + i)), ks, vs)
    assert len(m._exact_cache) == 1
    assert m.stats.exact_bytes <= m._exact_budget_bytes
    assert m.stats_snapshot().get("exact_bytes") == m.stats.exact_bytes


def test_store_stops_at_kernel_floor(monkeypatch):
    # A block store is one call between governed ticks; it must stop
    # wiring pages itself when the kernel is below the floor.
    import mlx.core as mx
    from gmlx.memory import kernel as _mem_kernel
    from gmlx.cache.apc_manager import GmlxAPCManager


    monkeypatch.delenv("GMLX_APC_PAGED", raising=False)
    monkeypatch.setattr(_mem_policy, "_ARMED_FLOOR", 8e9)   # as install_governor arms it
    man = GmlxAPCManager(num_blocks=16, block_size=16)
    ids = list(range(96))
    lk = [mx.random.normal((1, 2, 96, 8)).astype(mx.float16)]
    lv = [mx.random.normal((1, 2, 96, 8)).astype(mx.float16)]
    calls = []

    def scripted():
        calls.append(1)
        return 100e9 if len(calls) <= 2 else 1e9   # floor hit at block 3

    monkeypatch.setattr(_mem_kernel, "unwired_bytes", scripted)
    blocks = man.store_kv_blocks(ids, lk, lv, extra_hash=0)
    man.release(blocks)
    assert len(blocks) == 2
    assert man.stats.rejects_by_reason.get("kernel_floor") == 1

    monkeypatch.setattr(_mem_policy, "_ARMED_FLOOR", 0.0)   # no governor installed
    man2 = GmlxAPCManager(num_blocks=16, block_size=16)
    blocks = man2.store_kv_blocks(ids, lk, lv, extra_hash=0)
    man2.release(blocks)
    assert len(blocks) == 6
    assert "kernel_floor" not in man2.stats.rejects_by_reason


def test_store_beside_other_apps_memory_stores_every_block(monkeypatch):
    # Apps hold the RAM the model leaves: free and the page cache read
    # near empty, but their memory is the kernel's to compress, so every
    # block stores.
    import mlx.core as mx
    from gmlx.memory import kernel as _mem_kernel
    from gmlx.cache.apc_manager import GmlxAPCManager


    monkeypatch.delenv("GMLX_APC_PAGED", raising=False)
    monkeypatch.setattr(_mem_policy, "_ARMED_FLOOR", 8e9)
    monkeypatch.setattr(_mem_kernel, "unwired_bytes", lambda: 40e9)
    monkeypatch.setattr(_mem_kernel, "reclaimable_bytes", lambda: 1e9)
    man = GmlxAPCManager(num_blocks=16, block_size=16)
    lk = [mx.random.normal((1, 2, 96, 8)).astype(mx.float16)]
    lv = [mx.random.normal((1, 2, 96, 8)).astype(mx.float16)]
    blocks = man.store_kv_blocks(list(range(96)), lk, lv, extra_hash=0)
    man.release(blocks)
    assert len(blocks) == 6


def test_kvarn_salt_applied_from_the_stamped_model(monkeypatch):
    """The wire salt is read off the response generator's model, the
    object the load-time policy stamps. The runtime's model cache is a
    registry, not a dict, so it cannot be the only route to the model."""
    monkeypatch.delenv("APC_ENABLED", raising=False)
    monkeypatch.delenv("GMLX_APC_ENABLED", raising=False)
    import gmlx.cache.kvarn_apc as kvarn_apc
    import gmlx.serve.kv_policy as skv
    from gmlx.cache.kvarn_apc import kvarn_entry_salt

    class Registry:  # mlx-vlm's ModelCacheRegistry shape: get(), no dict
        def __init__(self, d):
            self._d = d

        def get(self, key, default=None, *, kind=None):
            return self._d.get(key, default)

    pol = SimpleNamespace(single=SimpleNamespace(
        scheme="kvarn", bits=6, value_bits=None, tail_tokens=1024))
    model = SimpleNamespace(_gmlx_kv_policy=pol, _kq_apc_mode="exact")
    manager = SimpleNamespace(_exact_extra_salt=0, autosize=lambda m: None)
    proxy = _RuntimeProxy(SimpleNamespace(metrics=None))

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        proxy.model_cache = Registry({"model": model})
        proxy.response_generator = SimpleNamespace(apc_manager=None, model=model)
        proxy.apc_manager = None
        serving.publish_built_apc_manager(manager)

    monkeypatch.setattr(skv, "resolve_for_load", lambda rg, mid: pol)
    monkeypatch.setattr(kvarn_apc, "kvarn_model_converts", lambda m: True)
    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, 200 * GB, (),
        footprint_fn=lambda p: GB, in_flight_fn=lambda: 0)
    e = _acq(pool, "/m/a.gguf", env={"APC_ENABLED": "1"})
    assert e.apc_manager is manager
    assert manager._exact_extra_salt == kvarn_entry_salt(model) != 0
