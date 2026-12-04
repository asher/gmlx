"""A table a model holds in memory by its arch's rule (Hy4-flash's engram
table) is priced as the room it is when the table is read from the file,
as on main: the pool, the governor, the MLX cache limit and the prompt
cache see main's numbers. A load or a cache that needs the room has the
table dropped, on its holder's worker, before a model is evicted."""
from __future__ import annotations

import os
import threading
import time

import pytest

import gmlx.serve.capacity as cap
import gmlx.stream.table_hold as th
import gmlx.stream.table_pread as tpr
from gmlx.serve.residency import _ResidencyPool, _RuntimeProxy
from test_governor import FakeGen, rig  # noqa: F401  (the rig fixture)

# The pool's budgets are those of a Mac of 256 GiB.
pytestmark = pytest.mark.host_gb(256)

GB = 1024**3


class _Worker:
    """A generation worker that loaded a model holding ``nbytes`` of
    tables, stepping it until stopped. A drop is recorded, not run."""

    def __init__(self, monkeypatch, nbytes, events=None):
        self.model = type("Model", (), {})()
        self.drops: list = []
        events = [] if events is None else events
        self.steps = 0
        self._stop = threading.Event()
        loaded = threading.Event()

        def drop(model):
            self.drops.append((threading.get_ident(), self.steps))
            events.append("drop")
            th.released(model)
            return nbytes

        monkeypatch.setattr(tpr, "drop_held_tables", drop)

        def run():
            th.hold(self.model, nbytes)
            loaded.set()
            while not self._stop.is_set():
                th.at_step_boundary()
                self.steps += 1
                time.sleep(0.002)

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        assert loaded.wait(5)
        until = time.monotonic() + 5
        while not th.reclaimable_bytes() and time.monotonic() < until:
            time.sleep(0.002)
        assert th.reclaimable_bytes() == nbytes

    def stop(self):
        """The model is unloaded."""
        self._stop.set()
        self.thread.join(5)
        th.released(self.model)


@pytest.fixture(autouse=True)
def _no_holders(monkeypatch):
    monkeypatch.setattr(th, "_HOLDERS", {})
    monkeypatch.setattr(th, "_WAIT_S", 10.0)
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)


class _FakeOriginal:
    metrics = "METRICS"


HY, OTHER = "/models/hy4-flash.gguf", "/models/other.gguf"
TABLE = 63 * GB


def _pool(monkeypatch, budget_gb, files_gb):
    """A pool of fake loads whose footprints are the plain load's pricing
    of ``files_gb`` (path -> file GB): Hy4-flash holds a 63 GB table when
    it fits."""
    monkeypatch.setattr(cap, "deferred_table_bytes",
                        lambda path, env=None: 0)
    monkeypatch.setattr(cap, "ram_table_bytes",
                        lambda path, latched=False, env=None:
                        TABLE if path == HY else 0)
    proxy = _RuntimeProxy(_FakeOriginal())
    torn: list = []
    events: list = []

    def stock_get(model_path, adapter_path, *, model_kind="auto"):
        proxy.apc_manager = f"APC:{model_path}"
        proxy.response_generator = f"RG:{model_path}"
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path, "model": f"M:{model_path}"}

    def stock_unload():
        torn.append(proxy.model_cache.get("model_path"))
        events.append("evict")
        return True

    pool = _ResidencyPool(proxy, stock_get, stock_unload,
                          int(budget_gb * GB), (),
                          footprint_fn=lambda p: int(files_gb[p] * GB))
    return pool, torn, events


def _resident(pool):
    return {e["model_path"] for e in pool.stats()["resident"]}


def test_a_second_model_loads_beside_hy4_flash_and_its_table_drops(
        monkeypatch):
    # 100 GB of Hy4-flash weights and a 63 GB table beside a 100 GB model
    # under 256 GB: on main the table is read from the file and both
    # load. With the table held, the load drops it, on Hy4-flash's
    # worker, and evicts nothing.
    pool, torn, _ = _pool(monkeypatch, 256, {HY: 163, OTHER: 100})
    pool.release(pool.acquire(HY, None, "auto"))
    assert pool.stats()["resident_bytes"] == 100 * GB
    hy = _Worker(monkeypatch, TABLE)
    try:
        pool.release(pool.acquire(OTHER, None, "auto"))
        assert _resident(pool) == {HY, OTHER}
        assert torn == []
        assert [t for t, _ in hy.drops] == [hy.thread.ident]
        assert th.reclaimable_bytes() == 0
    finally:
        hy.stop()


def test_a_load_the_table_alone_cannot_make_room_for_evicts_after_it(
        monkeypatch):
    # Eviction order: the held table goes first, and a model only when
    # its room is not enough.
    pool, torn, events = _pool(monkeypatch, 256, {HY: 163, OTHER: 180})
    pool.release(pool.acquire(HY, None, "auto"))
    hy = _Worker(monkeypatch, TABLE, events)
    try:
        pool.release(pool.acquire(OTHER, None, "auto"))
        assert events == ["drop", "evict"] and torn == [HY]
        assert _resident(pool) == {OTHER}
    finally:
        hy.stop()


def test_a_pinned_table_is_a_weight(monkeypatch):
    # ``tables: memory`` pins the table: priced whole, never reclaimed.
    monkeypatch.setenv("GMLX_STREAM_PLE", "memory")
    pool, torn, _ = _pool(monkeypatch, 256, {HY: 163, OTHER: 100})
    pool.release(pool.acquire(HY, None, "auto"))
    assert pool.stats()["resident_bytes"] == 163 * GB
    pool.release(pool.acquire(OTHER, None, "auto"))
    assert torn == [HY]


@pytest.mark.parametrize("capped", [True, False])
def test_the_sizings_with_a_held_table_are_main_s(monkeypatch, tmp_path,
                                                   capped):
    """Main reads the table from the file: the MLX active count is less
    by the table, and the weights leave it out. Held, the table sits in
    the active count, and every sizing reads as main's."""
    from helpers import mint_type43_gguf

    import gmlx.cache.apc_manager as apcm
    import gmlx.gen.prefill_decay as pd
    import gmlx.serve.governor as gov
    import gmlx.serve.memory as sm
    from gmlx._vendor.mlx_vlm import apc

    for name in ("_STREAMED_TRACKED", "_STREAMED_CAP", "_UNTRACKED_OWNERS",
                 "_UNTRACKED_WEIGHTS", "_BUILD_CREDIT"):
        monkeypatch.setattr(pd, name, {})
    monkeypatch.setattr(cap, "cap_applies", lambda: False)
    monkeypatch.setattr(pd, "metal_value", lambda key: 200 * GB)
    active, free = {}, {}
    monkeypatch.setattr(pd.mx, "get_active_memory", lambda: active["now"])
    monkeypatch.setattr(pd.mx, "get_cache_memory", lambda: 0)
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: free["now"])
    monkeypatch.setattr(gov, "_ceiling_bytes", lambda ws, margin: 180 * GB)
    limits = []
    monkeypatch.setattr(gov.mx, "set_memory_limit",
                        lambda v: limits.append(v) or 0)
    monkeypatch.setattr(gov.mx, "set_cache_limit", lambda v: 0)
    monkeypatch.setattr(gov, "_HOLDERS", [])
    headroom = type("Apc", (), {"_working_set_bytes": 200 * GB,
                                "memory_max_bytes": 0,
                                "memory_reserve_bytes": 0})()

    def sizings():
        gov._arm_throttle(None, gov._GovState(), 200 * GB, 0.05)
        return {"headroom": pd.headroom_bytes(),
                "throttle room": limits[-1] - active["now"],
                "prompt cache room": apcm._cache_room_bytes(150 * GB),
                "apc headroom": apc.APCManager._memory_headroom(headroom)}

    # Main: the table read from the file.
    active["now"], free["now"] = 90 * GB, 80 * GB
    main = sizings()
    # Held: 63 GB more in the active count and less free.
    hy = _Worker(monkeypatch, TABLE)
    try:
        active["now"], free["now"] = 90 * GB + TABLE, 80 * GB - TABLE
        assert sizings() == main
    finally:
        hy.stop()

    # The auto MLX cache limit at a serve's start reads main's weights.
    path = str(tmp_path / "hy.gguf")
    mint_type43_gguf(
        path, [("per_layer_token_embd.weight", (8, 4096), "F8_E4M3", None)],
        arch="hy_v4_flash")
    monkeypatch.setattr(cap, "_CAP", capped)
    monkeypatch.delenv("GMLX_CACHE_LIMIT_GB", raising=False)
    monkeypatch.setattr(sm, "_AUTO_FLOOR", 0)
    table = 8 * 4096
    assert cap.reclaimable_table_bytes(path) == table
    # Weights past the pressure share, so the limit reads them.
    ws = os.path.getsize(path) - table + 4096
    disk = {"GMLX_STREAM_PLE": "disk"}
    assert (sm.resolve_cache_limit(None, [(path, None, None)], ws)
            == sm.resolve_cache_limit(None, [(path, None, disk)], ws))
    # A run or chat, which no reclaim serves, and a pinned table count it.
    pinned = {"GMLX_STREAM_PLE": "memory"}
    for entry in ((path, None, None, False), (path, None, pinned)):
        assert (sm.resolve_cache_limit(None, [entry], ws)[0]
                < sm.resolve_cache_limit(None, [(path, None, disk)], ws)[0])


def _gate(monkeypatch, free_gb, kernel=None):
    """The load gate on ``free_gb`` of free working set, beside the held
    tables (``headroom_bytes`` counts them as room)."""
    import gmlx.gen.prefill_decay as pd

    monkeypatch.setattr(pd, "headroom_bytes",
                        lambda m=None: free_gb * GB + th.reclaimable_bytes())
    monkeypatch.setattr(cap, "cap_applies", lambda: False)
    monkeypatch.setattr(cap, "working_budget_bytes", lambda: 200 * GB)
    monkeypatch.setattr(cap, "working_set_bytes", lambda: 200 * GB)
    monkeypatch.setattr(cap, "_kernel_gate", kernel or (lambda *a, **k: None))


def test_a_load_into_the_held_table_s_room_drops_it_first(monkeypatch):
    # 50 GB free and a 63 GB table: a 40 GB load leaves the table, an
    # 80 GB one has it dropped before it loads.
    _gate(monkeypatch, 50)
    hy = _Worker(monkeypatch, TABLE)
    try:
        cap.preload_gate(40 * GB, "small")
        assert hy.drops == []
        cap.preload_gate(80 * GB, "large")
        assert len(hy.drops) == 1 and th.reclaimable_bytes() == 0
    finally:
        hy.stop()


def test_a_load_the_kernel_gate_defers_drops_the_table_and_is_judged_again(
        monkeypatch):
    # The memory not wired holds the table: the kernel gate passes once
    # it is dropped.
    calls = []

    def kernel(*a, quiet=False, **k):
        calls.append(quiet)
        if th.reclaimable_bytes():
            raise cap.LoadDeferred("short")

    _gate(monkeypatch, 150, kernel)
    hy = _Worker(monkeypatch, TABLE)
    try:
        cap.preload_gate(40 * GB, "small")
        assert len(hy.drops) == 1
        # Judged quiet while a drop could make the room.
        assert calls == [True, False]
    finally:
        hy.stop()


def test_the_governor_drops_a_held_table_before_it_evicts_a_cache(
        monkeypatch):
    import gmlx.serve.governor as gov

    evicted = []
    monkeypatch.setattr(gov, "_REG", {"apc": (
        None, lambda f: evicted.append(f) or 1.0)})
    hy = _Worker(monkeypatch, TABLE)
    try:
        assert gov._evict_registered(0.5) == TABLE
        assert len(hy.drops) == 1 and evicted == []
    finally:
        hy.stop()


def test_the_prompt_cache_gives_room_only_after_the_held_table(monkeypatch):
    from gmlx._vendor.mlx_vlm import apc
    from gmlx.cache.apc_manager import GmlxAPCManager

    seen = []
    monkeypatch.setattr(apc.APCManager, "_make_room",
                        lambda self, n, retain_bytes=0: seen.append(
                            (n, th.reclaimable_bytes())) or True)
    mgr = object.__new__(GmlxAPCManager)
    mgr.memory_reserve_bytes = 0
    free = {"gb": 10}
    monkeypatch.setattr(mgr, "_memory_headroom", lambda: int(
        free["gb"] * GB + th.reclaimable_bytes()))
    hy = _Worker(monkeypatch, TABLE)
    try:
        assert mgr._make_room(5 * GB)
        assert hy.drops == []
        assert mgr._make_room(20 * GB)
        assert len(hy.drops) == 1
        assert seen == [(5 * GB, TABLE), (20 * GB, 0)]
    finally:
        hy.stop()


@pytest.mark.usefixtures("rig")
def test_a_tick_drops_a_held_table_where_the_memory_without_it_is_yellow(
        monkeypatch):
    # The rig's headroom is 94 GB, held tables counted. Without a 10 GB
    # table it is still green; without one that leaves 1 MB it would be
    # yellow, and the table is dropped while the band stays green.
    import gmlx.serve.governor as gov

    gen = FakeGen(rows=2, rate=1e6)
    for held, drops in ((int(10e9), 0), (int(94e9 - 1e6), 1)):
        hy = _Worker(monkeypatch, held)
        try:
            gov._governor_tick(gen)
            assert len(hy.drops) == drops, held
            assert gov._state(gen).band == gov.GREEN
        finally:
            hy.stop()


def test_a_lora_turn_into_the_held_table_s_room_drops_it_first(monkeypatch):
    # 10 GB, 4 held by a busy image model and 3 by a chat model's table:
    # a 1 GB LoRA books beside the table, a 4 GB one has 1 GB of it
    # dropped, and sheds and evicts nothing.
    from test_lora_turn import image, turn
    from test_lora_turn import make_pool as lora_pool

    pool = lora_pool(monkeypatch, 10)
    x = image(pool, "x", 4, busy=True)
    hy = _Worker(monkeypatch, 3 * GB)
    try:
        turn(pool, x, GB)
        assert hy.drops == []
        turn(pool, x, 4 * GB)
        assert len(hy.drops) == 1
        assert pool.released == [] and x.lora.pending == 4 * GB
    finally:
        hy.stop()


def test_a_join_short_of_room_drops_the_held_table_before_the_cache_evicts(
        monkeypatch):
    import types

    import gmlx.serve.governor as gov

    events = []
    shorts = iter([2e9, -1.0])
    monkeypatch.setattr(gov, "shortfall_eviction_due", lambda gen: True)
    monkeypatch.setattr(gov, "_admission_shortfall",
                        lambda gen, st, projected: next(shorts))
    monkeypatch.setattr(gov, "_shortfall_spec", lambda gen: None)
    monkeypatch.setattr(gov.mx, "clear_cache", lambda: None)
    gen = types.SimpleNamespace(
        _kq_governor=gov._GovState(),
        apc_manager=types.SimpleNamespace(
            reclaimable_bytes=lambda: 10e9,
            evict_bytes=lambda n: events.append("evict") or n))
    hy = _Worker(monkeypatch, TABLE, events)
    try:
        assert gov.cover_admission_shortfall(gen, 5e9, 0.0)
        assert events == ["drop", "evict"]
    finally:
        hy.stop()


@pytest.mark.parametrize("short", ["experts", "tables", "drafter"])
def test_a_build_short_of_memory_drops_the_held_table_and_is_judged_again(
        monkeypatch, short):
    # The check before the load reads the memory not wired, which the
    # held table takes: where it would stream the experts or the tables,
    # or leave the drafter out, the table is dropped and the check made
    # again. The pool's budget holds both with the table.
    from types import SimpleNamespace

    pool, torn, _ = _pool(monkeypatch, 256, {HY: 163, OTHER: 50})
    pool.release(pool.acquire(HY, None, "auto"))
    hy = _Worker(monkeypatch, TABLE)
    checks = []

    def keep_check(path, env=None, build_spec=None):
        held = bool(th.reclaimable_bytes())
        checks.append(held)
        check = SimpleNamespace(fits=True, table_bytes=0, mtp_off=False,
                                reason="")
        if held and short == "experts":
            check.fits, check.reason = False, "short"
        elif held and short == "tables":
            check.table_bytes = GB
        elif held:
            check.mtp_off = True
        return check, SimpleNamespace(bytes=0), 0

    monkeypatch.setattr(pool, "_keep_check", keep_check)
    try:
        pool.release(pool.acquire(OTHER, None, "auto"))
        assert checks == [True, False]
        assert len(hy.drops) == 1 and torn == []
    finally:
        hy.stop()


def test_a_build_repriced_up_drops_the_held_table_before_it_evicts(
        monkeypatch):
    # The install streamed less than its 50 GB price: at 120 GB beside
    # 100 GB of Hy4-flash and its 63 GB table it is over 256, and the
    # table goes before the eviction.
    from types import SimpleNamespace

    pool, _, events = _pool(monkeypatch, 256, {HY: 163, OTHER: 50})
    pool.release(pool.acquire(HY, None, "auto"))
    hy = _Worker(monkeypatch, TABLE, events)
    monkeypatch.setattr(pool, "_evict_for_room",
                        lambda incoming, **k: events.append("evict"))
    monkeypatch.setattr(pool, "_teardown_all", lambda torn, released: None)
    pool._building = 50 * GB
    try:
        pool._fit_repriced(SimpleNamespace(footprint=120 * GB), OTHER, [])
        assert events == ["drop", "evict"]
    finally:
        pool._building = 0
        hy.stop()
