"""A table a model holds in memory by its arch's rule (Hy4-flash's engram
table) is priced as the room it is when the table is read from the file,
as on main: the pool, the governor, the MLX cache limit and the prompt
cache see main's numbers. A load or a cache that needs the room has the
table dropped, on its holder's worker, before a model is evicted."""
from __future__ import annotations

from gmlx.memory import policy as _mem_policy
from gmlx.memory import reclaim as _mem_reclaim
import os
import queue
import threading
import time
import types

import pytest

import gmlx.serve.capacity as cap
import gmlx.stream.table_hold as th
import gmlx.stream.table_pread as tpr
from gmlx.serve.residency import _ResidencyPool, _RuntimeProxy
from helpers import blocked_waits
from test_governor import FakeGen, rig  # noqa: F401  (the rig fixture)

# The pool's budgets are those of a Mac of 256 GiB.
pytestmark = pytest.mark.host_gb(256)

GB = 1024**3


class _Worker:
    """A generation worker that loaded a model holding ``nbytes`` of
    tables, stepping it until stopped. A drop is recorded, not run.
    ``early``: a table a load that cannot hold it reads from the file, as
    Qwen4's per-layer table (``table_hold.hold``); otherwise one that any
    load holds, as Hy4-flash's engram table."""

    def __init__(self, monkeypatch, nbytes, events=None, early=False):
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

        self.drop = drop
        monkeypatch.setattr(tpr, "drop_held_tables", drop)

        def run():
            th.hold(self.model, nbytes, early=early)
            loaded.set()
            while not self._stop.is_set():
                th.at_step_boundary()
                self.steps += 1
                time.sleep(0.002)

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        assert loaded.wait(5)
        h = th._HOLDERS[id(self.model)]
        until = time.monotonic() + 5
        while not h.steps and time.monotonic() < until:
            time.sleep(0.002)
        assert h.steps

    def stop(self):
        """The model is unloaded."""
        self._stop.set()
        self.thread.join(5)
        th.released(self.model)


class _Stepper:
    """A generation worker that loaded a model holding ``nbytes`` of
    tables and takes its next step only on ``step``: a model whose step
    outlasts the caller's. A drop is recorded, not run, and ``on_drop``
    runs in it, as the memory the drop frees. ``early`` as in
    ``_Worker``."""

    def __init__(self, monkeypatch, nbytes, early=False, on_drop=None):
        self.model = type("Model", (), {})()
        self.drops: list = []
        self._go = threading.Semaphore(0)
        self._stepped = threading.Semaphore(0)
        self._stop = False

        def drop(model):
            self.drops.append(threading.get_ident())
            if on_drop is not None:
                on_drop()
            th.released(model)
            return nbytes

        monkeypatch.setattr(tpr, "drop_held_tables", drop)

        def run():
            th.hold(self.model, nbytes, early=early)
            th.at_step_boundary()
            self._stepped.release()
            while True:
                self._go.acquire()
                if self._stop:
                    return
                th.at_step_boundary()
                self._stepped.release()

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        assert self._stepped.acquire(timeout=5)
        self.holder = th._HOLDERS[id(self.model)]

    def step(self):
        """The model's step ends: its worker reaches a step boundary."""
        self._go.release()
        assert self._stepped.acquire(timeout=5)

    def stop(self):
        """The model is unloaded."""
        self._stop = True
        self._go.release()
        self.thread.join(5)
        th.released(self.model)


class _Paced(_Stepper):
    """A ``_Stepper`` beside others: each drop frees its own ``nbytes``
    into ``free["b"]``, the memory the headroom reads."""

    def __init__(self, monkeypatch, nbytes, free, early=False):
        sizes = getattr(tpr.drop_held_tables, "sizes", {})

        def drop(model, prepared=None):
            n = sizes[id(model)]
            free["b"] += n
            th.released(model)
            return n

        drop.sizes = sizes
        super().__init__(monkeypatch, nbytes, early=early)
        sizes[id(self.model)] = nbytes
        monkeypatch.setattr(tpr, "drop_held_tables", drop)


def _quick(call, *args):
    """``call(*args)`` and the seconds it took."""
    t0 = time.monotonic()
    out = call(*args)
    return out, time.monotonic() - t0


@pytest.fixture(autouse=True)
def _no_holders(monkeypatch):
    monkeypatch.setattr(th, "_HOLDERS", {})
    monkeypatch.setattr(th, "_REPLAYS", {})
    monkeypatch.setattr(th, "_FAILED", {})
    monkeypatch.setattr(th, "_ON_FAILED", [])
    monkeypatch.setattr(th, "_WAIT_S", 10.0)
    monkeypatch.setattr(th, "_PASSES", threading.local())
    monkeypatch.setattr(th, "_BLOCKED", {})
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
        assert th.reclaimable_bytes() == 0
        th.await_dropping()
        assert [t for t, _ in hy.drops] == [hy.thread.ident]
    finally:
        hy.stop()


def test_a_load_the_table_alone_cannot_make_room_for_evicts_after_it(
        monkeypatch):
    # Eviction order: the held table is asked for first, and a model goes
    # only when its room is not enough.
    pool, torn, events = _pool(monkeypatch, 256, {HY: 163, OTHER: 180})
    pool.release(pool.acquire(HY, None, "auto"))
    hy = _Worker(monkeypatch, TABLE, events)
    ask = th.reclaim_held_tables
    monkeypatch.setattr(th, "reclaim_held_tables", lambda need, wait=True,
                        **k: (events.append("ask"), ask(need, wait, **k))[1])
    try:
        pool.release(pool.acquire(OTHER, None, "auto"))
        assert events.index("ask") < events.index("evict") and torn == [HY]
        assert _resident(pool) == {OTHER}
        th.await_dropping()
        assert sorted(events) == ["ask", "drop", "evict"]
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
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.serve.governor as gov
    import gmlx.serve.memory as sm
    from gmlx._vendor.mlx_vlm import apc

    for name in ("_STREAMED_TRACKED", "_STREAMED_CAP", "_UNTRACKED_OWNERS",
                 "_UNTRACKED_WEIGHTS", "_BUILD_CREDIT"):
        monkeypatch.setattr(mem_ceiling, name, {})
    monkeypatch.setattr(mem_ceiling, "cap_applies", lambda: False)
    monkeypatch.setattr(mem_ceiling, "working_set_bytes", lambda: 200 * GB)
    active, free = {}, {}
    monkeypatch.setattr(pd.mx, "get_active_memory", lambda: active["now"])
    monkeypatch.setattr(pd.mx, "get_cache_memory", lambda: 0)
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: free["now"])
    monkeypatch.setattr(_mem_policy, "_ceiling_bytes", lambda ws, margin: 180 * GB)
    limits = []
    monkeypatch.setattr(gov.mx, "set_memory_limit",
                        lambda v: limits.append(v) or 0)
    monkeypatch.setattr(gov.mx, "set_cache_limit", lambda v: 0)
    monkeypatch.setattr(_mem_policy, "_HOLDERS", [])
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
    monkeypatch.setattr(mem_ceiling, "_CAP", capped)
    monkeypatch.delenv("GMLX_CACHE_LIMIT_GB", raising=False)
    monkeypatch.setattr(mem_ceiling, "_AUTO_FLOOR", 0)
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


def _qwen4_gguf(tmp_path):
    """A qwen4exp GGUF with a 1.2 MB iq4_nl per-layer table. Returns its
    path and table bytes."""
    import numpy as np

    gguf = pytest.importorskip("gguf")
    wire = np.zeros((4096, 16 * 18), dtype=np.uint8)
    path = str(tmp_path / "Qwen4-IQ4_NL.gguf")
    w = gguf.GGUFWriter(path, "qwen4exp")
    w.add_tensor("per_layer_token_embd.weight", wire,
                 raw_dtype=gguf.GGMLQuantizationType.IQ4_NL)
    w.add_tensor("token_embd.weight", np.zeros((64, 64), np.float32),
                 raw_dtype=gguf.GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path, wire.nbytes


def test_qwen4_s_held_table_is_priced_as_main_prices_it(monkeypatch,
                                                        tmp_path):
    """Main reads Qwen4's per-layer table from the file whenever the rest
    of the model fits the budget, and a serve maps it outside MLX's
    tracker under the wired cap. Held, it is room: the pool footprint,
    the weights and the auto MLX cache limit of a serve are main's,
    before the check before the load latches the hold and after. A run
    or chat, which no reclaim serves, counts the table it holds, and
    the one it reads from the file it does not."""
    import gmlx.device as device
    import gmlx.serve.memory as sm
    import gmlx.stream.table_stream as ts
    from gmlx.load.discovery import text_tensor_bytes
    from gmlx.serve.residency_footprint import _plain_footprint

    path, table = _qwen4_gguf(tmp_path)
    size = os.path.getsize(path)
    monkeypatch.setattr(device, "stream_budget_bytes",
                        lambda: text_tensor_bytes(path))
    monkeypatch.setattr(ts, "_HOLD_ALLOWED", set())
    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    monkeypatch.setattr(ts, "_FORCED", False)
    import gmlx.memory.ceiling as mem_ceiling

    monkeypatch.setattr(ts, "untracked_tables_supported", lambda: True)
    monkeypatch.setattr(mem_ceiling, "_CAP", True)
    monkeypatch.delenv("GMLX_CACHE_LIMIT_GB", raising=False)
    monkeypatch.setattr(mem_ceiling, "_AUTO_FLOOR", 0)
    # Weights past the pressure share, so the limit reads them.
    ws = size - table + 4096
    disk = {"GMLX_STREAM_PLE": "1"}
    for latched in (False, True):
        ts.allow_table_hold(path, latched)
        assert _plain_footprint(path, size) == size - table
        assert sm.model_weight_bytes(path) == size - table
        assert (sm.resolve_cache_limit(None, [(path, None, None)], ws)
                == sm.resolve_cache_limit(None, [(path, None, disk)], ws))
        run = sm.model_weight_bytes(path, held_room=False)
        assert run == (size if latched else size - table)
    # A pinned table is a weight on any load.
    pinned = {"GMLX_STREAM_PLE": "memory"}
    assert sm.model_weight_bytes(path, env=pinned) == size
    assert _plain_footprint(path, size, pinned) == size


def _gate(monkeypatch, free_gb, kernel=None):
    """The load gate on ``free_gb`` of free working set, beside the held
    tables (``headroom_bytes`` counts them as room)."""
    import gmlx.memory.ceiling as mem_ceiling

    monkeypatch.setattr(mem_ceiling, "headroom_bytes",
                        lambda m=None: free_gb * GB + th.reclaimable_bytes())
    monkeypatch.setattr(mem_ceiling, "cap_applies", lambda: False)
    monkeypatch.setattr(mem_ceiling, "working_budget_bytes", lambda: 200 * GB)
    monkeypatch.setattr(mem_ceiling, "working_set_bytes", lambda: 200 * GB)
    monkeypatch.setattr(_mem_policy, "_kernel_gate", kernel or (lambda *a, **k: None))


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


@pytest.mark.parametrize("ask", [False, True], ids=["load", "question"])
@pytest.mark.parametrize("leg", ["headroom", "memory not wired"])
def test_a_load_that_may_drop_no_table_defers_beside_it(monkeypatch, leg,
                                                        ask):
    # A load whose room a held table takes, which may drop none (a split
    # model's whole load on its coordinator): it defers and the table
    # stays, by the headroom and by the memory not wired, and a question
    # reads the table as held by either. Only the leg named binds.
    def kernel(*a, freeing_bytes=0.0, **k):
        if cap.freeing_now(freeing_bytes) < TABLE and th.reclaimable_bytes():
            raise cap.LoadDeferred("short")

    if leg == "headroom":
        _gate(monkeypatch, 50)
    else:
        _gate(monkeypatch, 150, kernel)
    hy = _Worker(monkeypatch, TABLE, early=leg != "headroom")
    load = (80 if leg == "headroom" else 40) * GB
    try:
        with pytest.raises(cap.LoadDeferred):
            cap.preload_gate(load, "large", ask=ask, reclaim=False)
        assert hy.drops == [] and th.reclaimable_bytes() == TABLE
        cap.preload_gate(load, "large", ask=ask)
        assert len(hy.drops) == (0 if ask else 1)
    finally:
        hy.stop()


def test_a_question_that_may_drop_no_table_reads_its_own_freed_table_as_room(
        monkeypatch):
    # A split's re-home asks with the split's bytes freeing, and those
    # carry a table the split's share holds as a weight. The headroom
    # counts every held table as room, and the question takes them all
    # off: the split's own table counts once, through what it frees.
    _gate(monkeypatch, 50)
    hy = _Worker(monkeypatch, TABLE)
    try:
        cap.preload_gate(50 * GB + TABLE - GB, "whole", ask=True,
                         reclaim=False, freeing_bytes=TABLE)
        with pytest.raises(cap.LoadDeferred):
            cap.preload_gate(50 * GB + TABLE + GB, "whole", ask=True,
                             reclaim=False, freeing_bytes=TABLE)
        assert hy.drops == []
    finally:
        hy.stop()


def test_a_load_the_kernel_gate_defers_drops_the_table_and_is_judged_again(
        monkeypatch):
    # The memory not wired holds Qwen4's table, which a load that cannot
    # hold it reads from the file: the kernel gate passes once it is
    # dropped. Beside the table it judges the memory as it is, without
    # the wait for memory still being freed, so the drop comes first; the
    # gate after the drop waits as on main.
    calls = []

    def kernel(*a, quiet=False, settle=True, **k):
        calls.append((quiet, settle))
        if th.reclaimable_bytes():
            raise cap.LoadDeferred("short")

    _gate(monkeypatch, 150, kernel)
    hy = _Worker(monkeypatch, TABLE, early=True)
    try:
        cap.preload_gate(40 * GB, "small")
        assert len(hy.drops) == 1
        # Judged quiet while a drop could make the room.
        assert calls == [(True, False), (False, True)]
        calls.clear()
        cap.preload_gate(40 * GB, "small")
        assert calls == [(False, True)]
    finally:
        hy.stop()


def test_a_load_beside_a_held_table_drops_it_before_the_memory_settles(
        monkeypatch):
    # The real kernel gate, Qwen4's table wired: the memory not wired is
    # short of the load until the drop, and would not rise without it.
    # The drop comes first, and the gate after it passes at once.
    import gmlx.memory.kernel as mem_kernel

    settles: list = []
    monkeypatch.setattr(_mem_policy, "_settle_unwired",
                        lambda sample, free, need: settles.append(free)
                        or free)
    monkeypatch.setattr(_mem_policy, "armed_kernel_floor_bytes", lambda: 4 * GB)
    monkeypatch.setattr(mem_kernel, "unwired_bytes",
                        lambda: (60 + 63 * (not th.reclaimable_bytes())) * GB)
    _gate(monkeypatch, 150, _mem_policy._kernel_gate)
    hy = _Worker(monkeypatch, TABLE, early=True)
    try:
        cap.preload_gate(80 * GB, "large")
        assert len(hy.drops) == 1 and settles == []
    finally:
        hy.stop()


def _rising_unwired(monkeypatch, gb):
    """The real kernel gate with a 4 GB floor, on memory not wired that
    ``gb()`` gives a sample, and samples 10 ms apart. Returns the
    ``settle`` of each judgment."""
    import gmlx.memory.kernel as mem_kernel

    monkeypatch.setattr(_mem_policy, "_SETTLE_STEP_S", 0.01)
    monkeypatch.setattr(_mem_policy, "armed_kernel_floor_bytes", lambda: 4 * GB)
    monkeypatch.setattr(mem_kernel, "unwired_bytes", lambda: gb() * GB)
    settles: list = []
    real = _mem_policy._kernel_gate

    def kernel(*a, settle=True, **k):
        settles.append(settle)
        return real(*a, settle=settle, **k)

    _gate(monkeypatch, 150, kernel)
    return settles


def test_a_load_beside_hy4_flash_s_table_waits_for_the_memory_as_main(
        monkeypatch):
    # A model torn down a moment ago unwires 20 GB a sample, whatever
    # Hy4-flash's held table does. Any load holds that table, so it
    # follows main: the gate waits for the memory to settle, finds the
    # room, and the table stays.
    import itertools

    rise = itertools.count()
    settles = _rising_unwired(monkeypatch, lambda: 60 + 20 * next(rise))
    hy = _Worker(monkeypatch, TABLE)
    try:
        cap.preload_gate(80 * GB, "large")
        assert settles == [True]
        assert hy.drops == [] and th.reclaimable_bytes() == TABLE
    finally:
        hy.stop()


def test_a_load_short_by_qwen4_s_table_beside_hy4_flash_s_drops_only_it(
        monkeypatch):
    # Qwen4's 20 GB table and Hy4-flash's 63 GB table are wired. The
    # memory not wired is short of an 80 GB load by Qwen4's table alone:
    # it drops before the memory settles, and Hy4-flash keeps its table.
    hy = _Worker(monkeypatch, TABLE)
    q4 = _Worker(monkeypatch, 20 * GB, early=True)
    monkeypatch.setattr(tpr, "drop_held_tables", lambda m: (
        q4 if m is q4.model else hy).drop(m))
    _rising_unwired(monkeypatch, lambda: (
        64 + 20 * (not th.reclaimable_bytes(early=True))
        + 63 * (not th.reclaimable_bytes(early=False))))
    try:
        cap.preload_gate(80 * GB, "large")
        assert len(q4.drops) == 1 and hy.drops == []
        assert th.reclaimable_bytes() == TABLE
    finally:
        q4.stop()
        hy.stop()


def test_a_build_beside_hy4_flash_s_table_is_judged_settled_as_main(
        monkeypatch):
    # The memory not wired is short until it settles: the check before
    # the load waits for it, as on main, finds the room, and Hy4-flash
    # keeps its table.
    from types import SimpleNamespace

    pool, torn, _ = _pool(monkeypatch, 256, {HY: 163, OTHER: 50})
    pool.release(pool.acquire(HY, None, "auto"))
    hy = _Worker(monkeypatch, TABLE)
    checks = []

    def keep_check(path, env=None, build_spec=None, settle=True):
        checks.append(settle)
        check = SimpleNamespace(fits=settle, table_bytes=0, mtp_off=False,
                                reason="short", unwired_bytes=None)
        return check, SimpleNamespace(bytes=0), 0

    monkeypatch.setattr(pool, "_keep_check", keep_check)
    try:
        pool.release(pool.acquire(OTHER, None, "auto"))
        assert checks == [True] and hy.drops == [] and torn == []
    finally:
        hy.stop()


def test_a_build_short_by_qwen4_s_table_beside_hy4_flash_s_drops_only_it(
        monkeypatch):
    # The check before the load is short while Qwen4's 20 GB table is
    # held, and fits once it is dropped: it drops before the memory
    # settles, and Hy4-flash keeps its table.
    from types import SimpleNamespace

    pool, torn, _ = _pool(monkeypatch, 256, {HY: 163, OTHER: 50})
    pool.release(pool.acquire(HY, None, "auto"))
    hy = _Worker(monkeypatch, TABLE)
    q4 = _Worker(monkeypatch, 20 * GB, early=True)
    monkeypatch.setattr(tpr, "drop_held_tables", lambda m: (
        q4 if m is q4.model else hy).drop(m))
    checks = []

    def keep_check(path, env=None, build_spec=None, settle=True):
        checks.append(settle)
        check = SimpleNamespace(fits=not th.reclaimable_bytes(early=True),
                                table_bytes=0, mtp_off=False, reason="short",
                                unwired_bytes=None)
        return check, SimpleNamespace(bytes=0), 0

    monkeypatch.setattr(pool, "_keep_check", keep_check)
    try:
        pool.release(pool.acquire(OTHER, None, "auto"))
        assert checks == [False, True]
        assert len(q4.drops) == 1 and hy.drops == [] and torn == []
    finally:
        q4.stop()
        hy.stop()


def test_the_governor_asks_for_a_held_table_and_evicts_the_caches_as_main(
        monkeypatch):
    # The headroom counted the table as room already, and the caches give
    # what main's would. The governor runs on a worker with running rows:
    # it asks for the table without waiting, and the holder's next step
    # drops it. The bytes returned are the caches'.
    import gmlx.serve.governor as gov

    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    events = []
    monkeypatch.setattr(_mem_reclaim, "_REG", {"apc": (
        None, lambda f: events.append(("evict", f)) or 1.0)})
    q4 = _Stepper(monkeypatch, TABLE)
    try:
        freed, took = _quick(gov._evict_registered, 0.5)
        assert freed == 1.0 and events == [("evict", 0.5)]
        assert took < 1.0 and q4.holder.asked and q4.drops == []
        q4.step()
        assert q4.drops == [q4.thread.ident]
    finally:
        q4.stop()


def _beside_a_held_table(monkeypatch):
    """A prompt cache with 10 GB free beside a 63 GB table another model's
    worker holds, and what the stock make_room reads: the room asked for
    and the headroom."""
    from gmlx._vendor.mlx_vlm import apc
    from gmlx.cache.apc_manager import GmlxAPCManager

    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    free = {"now": 10 * GB}
    seen: list = []
    mgr = object.__new__(GmlxAPCManager)
    mgr.memory_reserve_bytes = 0
    monkeypatch.setattr(mgr, "_memory_headroom", _headroom(mgr, free, "now"))
    monkeypatch.setattr(apc.APCManager, "_make_room",
                        lambda self, n, retain_bytes=0: seen.append(
                            (n, mgr._memory_headroom())) or True)
    q4 = _Stepper(monkeypatch, TABLE, on_drop=lambda: free.__setitem__(
        "now", 10 * GB + TABLE))
    return mgr, q4, seen


def _headroom(mgr, free, key):
    """The prompt cache's headroom: ``free[key]``, with the held tables a
    reclaim drops as room unless its room making reads it without them."""
    return lambda: int(free[key] + (
        th.reclaimable_bytes()
        if getattr(mgr, "_gmlx_tables_room", True) else 0))


def test_the_prompt_cache_waits_for_the_held_table_s_drop_that_covers_it(
        monkeypatch):
    # 5 GB of room leaves the table. 20 GB is 10 GB short without it:
    # the call asks for the drop and waits for the holder's next step,
    # then the stock make_room reads the room the drop freed.
    mgr, q4, seen = _beside_a_held_table(monkeypatch)
    try:
        assert mgr._make_room(5 * GB)
        assert not q4.holder.asked
        out: list = []
        t = threading.Thread(target=lambda: out.append(
            mgr._make_room(20 * GB)), daemon=True)
        t.start()
        t.join(0.3)
        assert t.is_alive() and q4.holder.asked and q4.drops == []
        q4.step()
        t.join(5)
        assert out == [True] and len(q4.drops) == 1
        # The stock make_room reads the memory as it is, no held table as
        # room: the 5 GB fit without the table.
        assert seen == [(5 * GB, 10 * GB), (20 * GB, 10 * GB + TABLE)]
    finally:
        q4.stop()


def test_the_prompt_cache_waits_for_a_drop_its_worker_asked_for(
        monkeypatch):
    # The worker's governor asked for the drop and did not wait. 20 GB is
    # 10 GB short beside the table still in memory: the call waits for
    # the holder's next step, then reads the free RAM again, which the
    # drop raised, as the stock make_room reads it with the table read
    # from the file.
    import gmlx.cache.apc_manager as am

    mgr, q4, seen = _beside_a_held_table(monkeypatch)
    ram = {"read": 10 * GB}
    monkeypatch.setattr(mgr, "_memory_headroom", _headroom(mgr, ram, "read"))
    monkeypatch.setattr(am, "_invalidate_free_ram", lambda: ram.__setitem__(
        "read", 10 * GB + TABLE * bool(q4.drops)))
    try:
        out: list = []

        def worker():
            assert th.reclaim_held_tables(TABLE, wait=False) == 0
            out.append(mgr._make_room(20 * GB))

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        t.join(0.3)
        assert t.is_alive() and q4.drops == []
        q4.step()
        t.join(5)
        assert out == [True] and seen == [(20 * GB, 10 * GB + TABLE)]
    finally:
        q4.stop()


def test_the_prompt_cache_waits_on_an_asked_drop_and_asks_no_other_table(
        monkeypatch):
    # 10 GB free beside two other workers' tables: Qwen4's 14 GB, which
    # this worker's governor asked for and its worker has not dropped yet,
    # and Hy4-flash's 63 GB. 20 GB is 10 GB short without them, and
    # Qwen4's drop covers it: the call waits for Qwen4's step and asks for
    # no other table. Hy4-flash keeps its table, as on main.
    from gmlx._vendor.mlx_vlm import apc
    from gmlx.cache.apc_manager import GmlxAPCManager

    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    free = {"b": 10 * GB}
    seen: list = []
    mgr = object.__new__(GmlxAPCManager)
    mgr.memory_reserve_bytes = 0
    monkeypatch.setattr(mgr, "_memory_headroom", _headroom(mgr, free, "b"))
    monkeypatch.setattr(apc.APCManager, "_make_room",
                        lambda self, n, retain_bytes=0: seen.append(
                            (n, mgr._memory_headroom())) or True)
    hy = _Paced(monkeypatch, 63 * GB, free)
    q4 = _Paced(monkeypatch, 14 * GB, free, early=True)
    try:
        out: list = []

        def worker():
            assert th.reclaim_held_tables(14 * GB, wait=False,
                                          early=True) == 0
            out.append(mgr._make_room(20 * GB))

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        t.join(0.3)
        assert t.is_alive() and q4.holder.asked and not hy.holder.asked
        q4.step()
        t.join(5)
        assert out == [True] and not hy.holder.asked
        assert seen == [(20 * GB, 24 * GB)]
    finally:
        q4.stop()
        hy.stop()


def test_the_prompt_cache_short_past_the_held_table_waits_for_its_drop(
        monkeypatch):
    # 80 GB is 70 GB short without the table, more than its drop frees:
    # the call asks for the drop and waits for the holder's next step, and
    # the stock make_room then reads the room the drop freed, as with the
    # table read from the file, and evicts only the 7 GB still short.
    mgr, q4, seen = _beside_a_held_table(monkeypatch)
    try:
        out: list = []
        t = threading.Thread(target=lambda: out.append(
            mgr._make_room(80 * GB)), daemon=True)
        t.start()
        t.join(0.3)
        assert t.is_alive() and q4.holder.asked and seen == []
        q4.step()
        t.join(5)
        assert out == [True] and len(q4.drops) == 1
        assert seen == [(80 * GB, 10 * GB + TABLE)]
    finally:
        q4.stop()


def _cache_beside(monkeypatch, free):
    """A prompt cache whose memory is ``free["b"]``, and what its stock
    make_room reads: the room asked for, the headroom and the memory
    free."""
    from gmlx._vendor.mlx_vlm import apc
    from gmlx.cache.apc_manager import GmlxAPCManager

    seen: list = []
    mgr = object.__new__(GmlxAPCManager)
    mgr.memory_reserve_bytes = 0
    monkeypatch.setattr(mgr, "_memory_headroom", _headroom(mgr, free, "b"))
    monkeypatch.setattr(apc.APCManager, "_make_room",
                        lambda self, n, retain_bytes=0: seen.append(
                            (n, mgr._memory_headroom(), free["b"])) or True)
    return mgr, seen


def _held_here(nbytes, early=False):
    """A model this thread's worker loaded, holding ``nbytes`` of tables
    whose drop (``_Paced``'s) frees them into ``free["b"]``; the worker
    is between two steps."""
    model = type("Model", (), {})()
    tpr.drop_held_tables.sizes[id(model)] = nbytes
    th.hold(model, nbytes, early=early)
    th.at_step_boundary()
    return model


def test_the_prompt_cache_reads_no_table_it_did_not_ask_for_as_room(
        monkeypatch):
    # Qwen4's worker (this thread) holds its 14 GB table, which a load
    # asked for; Hy4-flash's 63 GB table is on another worker; 10 GB free.
    # A 30 GB need is 20 GB short. Qwen4's drop is the load's room: the
    # call drops it for the load and asks for Hy4-flash's table, and waits
    # for its step. The stock make_room reads the memory as it is, no
    # table counted as room.
    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    free = {"b": 10 * GB}
    mgr, seen = _cache_beside(monkeypatch, free)
    hy = _Paced(monkeypatch, 63 * GB, free)
    q4 = _held_here(14 * GB, early=True)
    step = threading.Timer(0.3, hy.step)
    try:
        _asked_by_load(14 * GB)
        assert th._HOLDERS[id(q4)].asked and not hy.holder.asked
        step.start()
        assert mgr._make_room(30 * GB)
        assert hy.holder.asked and hy.holder.done.is_set()
        assert seen == [(30 * GB, 87 * GB, 87 * GB)]
    finally:
        step.join()
        hy.stop()
        th.released(q4)


def test_a_holder_worker_s_cache_waits_for_another_table_and_keeps_its_own(
        monkeypatch):
    # Hy4-flash's worker (this thread) holds its 63 GB table; Qwen4's
    # 14 GB table is on another worker; 10 GB free. A 20 GB need is 10 GB
    # short, which Qwen4's drop covers, as on main, where Qwen4's table is
    # read from the file: the call asks for Qwen4's table, waits for its
    # step and keeps Hy4-flash's. The stock make_room reads the 24 GB
    # free.
    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    free = {"b": 10 * GB}
    mgr, seen = _cache_beside(monkeypatch, free)
    q4 = _Paced(monkeypatch, 14 * GB, free, early=True)
    hy = _held_here(63 * GB)
    step = threading.Timer(0.3, q4.step)
    try:
        step.start()
        made, took = _quick(mgr._make_room, 20 * GB)
        assert made and took < 2.0
        assert q4.holder.done.is_set() and id(hy) in th._HOLDERS
        assert seen == [(20 * GB, 24 * GB, 24 * GB)]
    finally:
        step.join()
        q4.stop()
        th.released(hy)


def test_the_prompt_cache_asks_for_an_early_table_before_an_older_one(
        monkeypatch):
    # Hy4-flash's 63 GB table, held first, and Qwen4's 14 GB one, which a
    # load that cannot hold it reads from the file, on two other workers.
    # A cache 10 GB short asks for Qwen4's table alone and waits for its
    # step.
    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    free = {"b": 10 * GB}
    mgr, seen = _cache_beside(monkeypatch, free)
    hy = _Paced(monkeypatch, 63 * GB, free)
    q4 = _Paced(monkeypatch, 14 * GB, free, early=True)
    step = threading.Timer(0.3, q4.step)
    try:
        step.start()
        made, took = _quick(mgr._make_room, 20 * GB)
        assert made and took < 2.0 and not hy.holder.asked
        assert seen == [(20 * GB, 24 * GB, 24 * GB)]
    finally:
        step.join()
        q4.stop()
        hy.stop()


def test_a_holder_in_a_pass_keeps_its_table_and_evicts_what_is_short(
        monkeypatch):
    # Hy4-flash's worker (this thread) read its 63 GB table for a pass it
    # has not submitted, beside 10 GB free and no other table. Its prompt
    # cache, 10 GB short, cannot have the table dropped before the next
    # step boundary: it neither asks for it nor waits, and evicts what is
    # short of the memory free.
    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    free = {"b": 10 * GB}
    mgr, seen = _cache_beside(monkeypatch, free)
    model = type("Model", (), {})()
    _one_table(monkeypatch, {id(model): 63 * GB}, free)
    th.hold(model, 63 * GB)
    th.at_step_boundary()
    th.reading()
    try:
        made, took = _quick(mgr._make_room, 20 * GB)
        assert made and took < 1.0
        assert not th._HOLDERS[id(model)].asked
        assert seen == [(20 * GB, 10 * GB, 10 * GB)]
    finally:
        th.released(model)


@pytest.mark.parametrize("need_gb", [20, 100])
def test_a_holder_between_prefill_chunks_drops_its_own_table(
        monkeypatch, need_gb):
    # Hy4-flash's worker (this thread) read its 63 GB table for a prefill
    # chunk, then evaluated the chunk, beside 10 GB free and no other
    # table. The chunk's checkpoint store, short only into the table,
    # drops it inline, as main does, and the stock make_room reads the
    # 73 GB then free: it evicts nothing for 20 GB, and 27 GB for 100 GB.
    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    free = {"b": 10 * GB}
    mgr, seen = _cache_beside(monkeypatch, free)
    model = type("Model", (), {})()
    drops = _one_table(monkeypatch, {id(model): 63 * GB}, free)
    th.hold(model, 63 * GB)
    th.at_step_boundary()
    th.reading()
    th.pass_submitted()
    try:
        made, took = _quick(mgr._make_room, need_gb * GB)
        assert made and took < 1.0
        assert drops == [threading.get_ident()] and not th._HOLDERS
        assert seen == [(need_gb * GB, 73 * GB, 73 * GB)]
    finally:
        th.released(model)


def test_the_prompt_cache_takes_no_room_of_a_drop_a_load_asked_for(
        monkeypatch):
    # A load asked for the table, and waits for its drop. On main the
    # prompt cache reads a table asked for as room no more and evicts at
    # once: here too, without waiting for the load's drop or taking its
    # room.
    mgr, q4, seen = _beside_a_held_table(monkeypatch)
    try:
        _asked_by_load(TABLE)
        made, took = _quick(mgr._make_room, 20 * GB)
        assert made and took < 1.0 and q4.drops == []
        assert seen == [(20 * GB, 10 * GB)]
    finally:
        q4.stop()


def test_a_cache_waits_one_wait_s_in_all_on_holders_that_do_not_step(
        monkeypatch):
    # This worker's governor asked for Qwen4's 14 GB table, and the prompt
    # cache is 30 GB short, past it: the call asks for Hy4-flash's 63 GB
    # table too. Neither worker steps: the call waits _WAIT_S in all, not
    # once a drop, then evicts what is short, as main does.
    monkeypatch.setattr(th, "_WAIT_S", 1.0)
    free = {"b": 10 * GB}
    mgr, seen = _cache_beside(monkeypatch, free)
    hy = _Paced(monkeypatch, 63 * GB, free)
    q4 = _Paced(monkeypatch, 14 * GB, free, early=True)
    try:
        assert th.reclaim_held_tables(14 * GB, wait=False, early=True) == 0
        made, took = _quick(mgr._make_room, 40 * GB)
        assert made and 0.9 <= took < 1.6, took
        assert hy.holder.asked and seen == [(40 * GB, 10 * GB, 10 * GB)]
    finally:
        q4.stop()
        hy.stop()


def test_a_cache_waits_only_for_the_drops_its_need_takes(monkeypatch):
    # This worker's governor asked for Qwen4's 14 GB table and Hy4-flash's
    # 63 GB one. A cache 5 GB short is covered by Qwen4's drop alone: the
    # call goes on after Qwen4's step, without waiting for Hy4-flash's.
    monkeypatch.setattr(th, "_WAIT_S", 5.0)
    free = {"b": 10 * GB}
    mgr, seen = _cache_beside(monkeypatch, free)
    hy = _Paced(monkeypatch, 63 * GB, free)
    q4 = _Paced(monkeypatch, 14 * GB, free, early=True)
    out: list = []

    def worker():
        assert th.reclaim_held_tables(77 * GB, wait=False) == 0
        out.append(mgr._make_room(15 * GB))

    t = threading.Thread(target=worker, daemon=True)
    try:
        t.start()
        t.join(0.3)
        assert t.is_alive() and hy.holder.asked and q4.holder.asked
        q4.step()
        t.join(2.0)
        assert not t.is_alive() and out == [True]
        assert not hy.holder.done.is_set()
        assert seen == [(15 * GB, 24 * GB, 24 * GB)]
    finally:
        q4.stop()
        hy.stop()
        t.join(10)


class _WatchedLock:
    """A prompt cache lock's inner lock, telling a thread that found it
    taken: ``missed`` at a try that did not get it, ``blocked`` as a wait
    for it with no timeout begins, the wait of main."""

    def __init__(self, serving):
        self._lock = serving._lock
        self.missed, self.blocked = threading.Event(), threading.Event()
        serving._lock = self

    def acquire(self, blocking=True, timeout=-1):
        if blocking and timeout == -1:
            self.blocked.set()
        got = self._lock.acquire(blocking, timeout)
        if not got:
            self.missed.set()
        return got

    def release(self):
        self._lock.release()

    def _is_owned(self):
        return self._lock._is_owned()


def _a_real_cache(monkeypatch, free):
    """A prompt cache with its own lock, whose memory is ``free["b"]``,
    and what its stock make_room reads, as ``_cache_beside``."""
    from gmlx._vendor.mlx_vlm import apc
    from gmlx.cache.apc_manager import GmlxAPCManager

    seen: list = []
    mgr = GmlxAPCManager(num_blocks=8, block_size=16)
    mgr.memory_reserve_bytes = 0
    monkeypatch.setattr(mgr, "_memory_headroom", _headroom(mgr, free, "b"))
    monkeypatch.setattr(apc.APCManager, "_make_room",
                        lambda self, n, retain_bytes=0: seen.append(
                            (n, self._memory_headroom(), free["b"])) or True)
    return mgr, seen


def test_a_cache_waiting_under_its_lock_lets_the_holder_s_tick_drop(
        monkeypatch):
    # Qwen4's worker holds its table and, after its step boundary, runs
    # its governor tick, which reads every model's prompt cache under that
    # cache's lock. Another model's ckpt store holds its cache's lock
    # while its room making waits for Qwen4's drop. Waiting for the lock,
    # Qwen4's worker drops its table, so the store goes on at once and
    # Qwen4's tick right after it.
    import gmlx.serve.governor as gov

    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    free = {"b": 10 * GB}
    mgr, seen = _a_real_cache(monkeypatch, free)
    gov._REG.clear()
    gov._maybe_register_apc(types.SimpleNamespace(apc_manager=mgr))
    st = gov._GovState()
    st.tick_no, st.reg_sampled_tick = 16, 0
    model = type("Model", (), {})()
    dropped: list = []

    def drop(m, prepared=None):
        dropped.append(time.monotonic())
        free["b"] += TABLE
        th.released(m)
        return TABLE

    monkeypatch.setattr(tpr, "drop_held_tables", drop)
    ready, go = threading.Event(), threading.Event()
    ticked: list = []

    def qwen4():
        th.hold(model, TABLE, early=True)
        th.at_step_boundary()
        ready.set()
        go.wait(10)
        gov._sample_registered(st)
        ticked.append(time.monotonic())
        th.at_step_boundary()

    a = threading.Thread(target=qwen4, daemon=True)
    a.start()
    assert ready.wait(5)
    locked, proceed = threading.Event(), threading.Event()
    lock = _WatchedLock(mgr.lock)
    out: dict = {}

    def store():
        with mgr.lock:
            locked.set()
            proceed.wait(10)
            t0 = time.monotonic()
            out["made"] = mgr._make_room(20 * GB)
            out["took"] = time.monotonic() - t0
            out["end"] = time.monotonic()

    b = threading.Thread(target=store, daemon=True)
    try:
        b.start()
        assert locked.wait(5)
        go.set()
        # Qwen4's tick found the lock taken and waits for it.
        assert lock.missed.wait(5)
        proceed.set()
        b.join(10)
        a.join(10)
        assert out["made"] and out["took"] < 1.0, out
        assert dropped and dropped[0] <= out["end"] <= ticked[0]
        assert seen == [(20 * GB, 10 * GB + TABLE, 10 * GB + TABLE)]
    finally:
        go.set()
        proceed.set()
        b.join(10)
        a.join(10)
        th.released(model)
        gov._REG.clear()


def _one_table(monkeypatch, sizes, free):
    """``drop_held_tables`` for models of ``sizes`` (id -> bytes), each
    drop freeing its bytes into ``free["b"]``, and the threads the drops
    ran on."""
    lock = threading.Lock()
    drops: list = []

    def drop(m, prepared=None):
        with lock:
            free["b"] += sizes[id(m)]
            drops.append(threading.get_ident())
        th.released(m)
        return sizes[id(m)]

    monkeypatch.setattr(tpr, "drop_held_tables", drop)
    return drops


@pytest.mark.parametrize("mid_pass", [True, False])
def test_a_worker_blocked_on_a_cache_lock_drops_its_table_between_passes(
        monkeypatch, mid_pass):
    # Qwen4's worker waits for another model's prompt cache lock, and a
    # reclaim asks for its table. Between two passes it drops the table
    # while it waits. After a read of the table, whose graph it has not
    # submitted, it drops nothing and waits for the lock as on main.
    from gmlx.cache.apc_manager import GmlxAPCManager

    mgr = GmlxAPCManager(num_blocks=8, block_size=16)
    model = type("Model", (), {})()
    drops = _one_table(monkeypatch, {id(model): TABLE}, {"b": 0})
    ready, done = threading.Event(), threading.Event()
    lock = _WatchedLock(mgr.lock)

    def worker():
        th.hold(model, TABLE, early=True)
        th.at_step_boundary()
        if mid_pass:
            th.reading()
        ready.set()
        with mgr.lock:
            done.set()

    t = threading.Thread(target=worker, daemon=True)
    try:
        with mgr.lock:
            t.start()
            assert ready.wait(5)
            # The worker found the lock taken: mid pass it waits as on
            # main, with no timeout, and looks at no ask from there.
            assert lock.missed.wait(5)
            assert not mid_pass or lock.blocked.wait(5)
            h = th._HOLDERS[id(model)]
            _asked_by_load(TABLE)
            assert mid_pass or h.done.wait(5)
            assert not done.is_set()
            assert drops == ([] if mid_pass else [t.ident])
        t.join(5)
        assert done.is_set()
    finally:
        t.join(5)
        th.released(model)


def _two_holders(monkeypatch, free, mid_pass, submitted=False):
    """Qwen4's worker holding its 14 GB table and Hy4-flash's its 63 GB
    one, each with its prompt cache; ``mid_pass``: each read its table
    for a pass it has not submitted; ``submitted``: then evaluated it, as
    a prefill chunk before its checkpoint store. ``run(name, need)``
    makes room for ``need`` in that model's cache, under its lock, on its
    worker, which then reaches its next step boundary; ``out[name]`` is
    what it made and the seconds it took. What the stock make_rooms
    read."""
    from gmlx._vendor.mlx_vlm import apc
    from gmlx.cache.apc_manager import GmlxAPCManager

    seen: list = []
    monkeypatch.setattr(apc.APCManager, "_make_room",
                        lambda self, n, retain_bytes=0: seen.append(
                            (n, self._memory_headroom(), free["b"])) or True)
    models = {"q4": type("Model", (), {})(), "hy": type("Model", (), {})()}
    sizes = {id(models["q4"]): 14 * GB, id(models["hy"]): 63 * GB}
    _one_table(monkeypatch, sizes, free)
    mgrs = {}
    for name in models:
        mgrs[name] = GmlxAPCManager(num_blocks=8, block_size=16)
        mgrs[name].memory_reserve_bytes = 0
        monkeypatch.setattr(mgrs[name], "_memory_headroom",
                            _headroom(mgrs[name], free, "b"))
    held = {k: threading.Event() for k in models}
    go: dict = {k: queue.Queue() for k in models}
    out: dict = {}

    def worker(name):
        th.hold(models[name], sizes[id(models[name])], early=name == "q4")
        th.at_step_boundary()
        if mid_pass:
            th.reading()
        if submitted:
            th.pass_submitted()
        held[name].set()
        need = go[name].get(timeout=10)
        if need is None:
            return
        t0 = time.monotonic()
        with mgrs[name].lock:
            out[name] = (mgrs[name]._make_room(need), time.monotonic() - t0)
        th.at_step_boundary()

    ts = {k: threading.Thread(target=worker, args=(k,), daemon=True)
          for k in models}
    for t in ts.values():
        t.start()
    assert all(e.wait(5) for e in held.values())

    def run(name, need):
        go[name].put(need)

    def stop():
        for q in go.values():
            q.put(None)
        for t in ts.values():
            t.join(10)
        for m in models.values():
            th.released(m)

    return types.SimpleNamespace(
        run=run, stop=stop, out=out, seen=seen, threads=ts,
        holder=lambda name: th._HOLDERS.get(id(models[name])))


def _until(cond, s=5.0):
    until = time.monotonic() + s
    while not cond() and time.monotonic() < until:
        time.sleep(0.002)
    return cond()


@pytest.mark.parametrize("chunk", [False, True],
                         ids=["step_boundary", "prefill_chunk"])
def test_two_holder_workers_short_into_each_other_s_table_both_finish(
        monkeypatch, chunk):
    # Qwen4's worker holds its 14 GB table and Hy4-flash's its 63 GB one,
    # beside 10 GB free, both between two passes: at a step boundary, or
    # mid-prefill after a chunk that read the table was evaluated, before
    # its checkpoint store. Each one's prompt cache, under its own lock, is
    # short into the other's table: Hy4-flash's 20 GB asks for Qwen4's
    # table and waits, then Qwen4's 40 GB asks for Hy4-flash's and waits.
    # Each drops its table for the other while it waits: both go on far
    # inside _WAIT_S, both tables drop, and no stock make_room reads more
    # room than is free.
    monkeypatch.setattr(th, "_WAIT_S", 5.0)
    free = {"b": 10 * GB}
    two = _two_holders(monkeypatch, free, mid_pass=chunk, submitted=chunk)
    try:
        two.run("hy", 20 * GB)
        assert _until(lambda: two.holder("q4").asked)
        two.run("q4", 40 * GB)
        assert _until(lambda: len(two.out) == 2, 4.0)
        assert all(made and took < 1.0 for made, took in two.out.values()), \
            two.out
        assert free["b"] == 87 * GB and not th._HOLDERS
        assert sorted(two.seen) == [(20 * GB, 87 * GB, 87 * GB),
                                    (40 * GB, 87 * GB, 87 * GB)], two.seen
    finally:
        two.stop()


def test_two_holder_workers_in_a_pass_short_into_each_other_s_table(
        monkeypatch):
    # The same two workers, each in a pass that read its table: neither
    # drops its table before its next step boundary. Hy4-flash's cache
    # waits for Qwen4's drop; Qwen4's, its own table waited on, neither
    # waits for Hy4-flash's worker nor asks for its table, whose drop it
    # could not use: it evicts what is short of the memory free. At its
    # next boundary Qwen4 drops its table, which Hy4-flash's cache waited
    # for; Hy4-flash keeps its own.
    monkeypatch.setattr(th, "_WAIT_S", 5.0)
    free = {"b": 10 * GB}
    two = _two_holders(monkeypatch, free, mid_pass=True)
    try:
        two.run("hy", 20 * GB)
        assert _until(lambda: two.holder("q4").asked)
        two.run("q4", 40 * GB)
        assert _until(lambda: len(two.out) == 2, 4.0)
        assert all(made and took < 1.0 for made, took in two.out.values()), \
            two.out
        assert _until(lambda: two.holder("q4") is None)
        assert not two.holder("hy").asked and free["b"] == 24 * GB
        assert two.seen == [(40 * GB, 10 * GB, 10 * GB),
                            (20 * GB, 24 * GB, 24 * GB)], two.seen
    finally:
        two.stop()


def test_a_flush_s_next_step_waits_on_a_cache_lock_between_two_passes(
        monkeypatch):
    # Qwen4's worker (this thread) holds its 14 GB table and drains its
    # pending prompts before a media request, two steps in a row; the
    # first reads the table. Hy4-flash's worker, beside 10 GB free, makes
    # 20 GB of room under its prompt cache's lock and waits for Qwen4's
    # drop. The flush reaches a step boundary after each step, as the
    # loop does between its own: Qwen4's table drops there, and the next
    # step's governor tick, which reads Hy4-flash's cache under its lock,
    # waits for it no longer than the make_room. Hy4-flash's stock
    # make_room reads the 24 GB then free.
    from gmlx._vendor.mlx_vlm import apc
    from gmlx._vendor.mlx_vlm.server.generation import ResponseGenerator
    from gmlx.cache.apc_manager import GmlxAPCManager

    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    free = {"b": 10 * GB}
    seen: list = []
    monkeypatch.setattr(apc.APCManager, "_make_room",
                        lambda self, n, retain_bytes=0: seen.append(
                            (n, self._memory_headroom(), free["b"])) or True)
    q4, hy = type("Model", (), {})(), type("Model", (), {})()
    drops = _one_table(monkeypatch, {id(q4): 14 * GB, id(hy): 63 * GB},
                       free)
    mgr = GmlxAPCManager(num_blocks=8, block_size=16)
    mgr.memory_reserve_bytes = 0
    monkeypatch.setattr(mgr, "_memory_headroom", _headroom(mgr, free, "b"))
    th.hold(q4, 14 * GB, early=True)
    th.at_step_boundary()
    go, out = threading.Event(), {}

    def hy_worker():
        th.hold(hy, 63 * GB)
        th.at_step_boundary()
        assert go.wait(10)
        t0 = time.monotonic()
        with mgr.lock:
            out["made"] = mgr._make_room(20 * GB)
            out["took"] = time.monotonic() - t0
        th.at_step_boundary()

    class Batch:
        left = 2

        @property
        def has_pending_prompts(self):
            return self.left > 0

    batch = Batch()

    def step(batch_gen, active):
        if batch_gen.left == 2:
            th.reading()
            go.set()
            assert _until(lambda: th._HOLDERS[id(q4)].asked)
        else:
            with mgr.lock:
                pass
        batch_gen.left -= 1

    t = threading.Thread(target=hy_worker, daemon=True)
    t.start()
    try:
        ResponseGenerator._flush(types.SimpleNamespace(_step=step), batch, {})
        t.join(10)
        assert out["made"] and out["took"] < 1.0, out
        assert drops == [threading.get_ident()]
        assert seen == [(20 * GB, 24 * GB, 24 * GB)], seen
    finally:
        go.set()
        t.join(10)
        th.released(q4)
        th.released(hy)


def test_a_spec_step_s_retirement_store_drops_the_holder_s_own_table(
        monkeypatch):
    # Qwen4's worker (this thread) holds its 14 GB table and serves a B=1
    # MTP request. The last round's verify reads the table, and the
    # rounds leave the request's close and prompt cache store for the
    # step's end (GMLX_SPEC_RETIRE_AFTER_FINAL). The store, beside 10 GB
    # free, makes 20 GB of room under its cache's lock. The round synced
    # its verify before the step went on: the store drops the worker's
    # own table, as main does, and the stock make_room reads the 24 GB
    # then free.
    import gmlx.spec.speculative as sp
    from gmlx._vendor.mlx_vlm import apc
    from gmlx._vendor.mlx_vlm.generate import ar
    from gmlx._vendor.mlx_vlm.server.generation import ResponseGenerator
    from gmlx.cache.apc_manager import GmlxAPCManager
    from test_spec_engine_release import _make_batch

    free = {"b": 10 * GB}
    seen: list = []
    monkeypatch.setattr(apc.APCManager, "_make_room",
                        lambda self, n, retain_bytes=0: seen.append(
                            (n, self._memory_headroom(), free["b"])) or True)
    q4 = type("Model", (), {})()
    drops = _one_table(monkeypatch, {id(q4): 14 * GB}, free)
    mgr = GmlxAPCManager(num_blocks=8, block_size=16)
    mgr.memory_reserve_bytes = 0
    monkeypatch.setattr(mgr, "_memory_headroom", _headroom(mgr, free, "b"))
    out: dict = {}

    def store():
        with mgr.lock:
            out["made"] = mgr._make_room(20 * GB)

    def rounds(model, draft_model, prompt_cache, hidden, **kw):
        yield [11], None
        th.reading()
        sp.step_end_queue().append(store)
        yield [12], None

    monkeypatch.setattr(ar, "run_speculative_server_rounds", rounds)
    batch = _make_batch(ar, max_tokens=3)
    th.hold(q4, 14 * GB)
    th.at_step_boundary()
    try:
        batch.next()                                # first token
        batch.next()                                # 11
        th.at_step_boundary()
        gen = types.SimpleNamespace(next=lambda **kw: ([], batch.next()))
        ResponseGenerator._step(
            types.SimpleNamespace(_log_prefill_progress=lambda *a: None),
            gen, {})
        assert out["made"]
        assert drops == [threading.get_ident()]
        assert seen == [(20 * GB, 24 * GB, 24 * GB)], seen
    finally:
        th.released(q4)


@pytest.mark.parametrize("asked_before", [False, True],
                         ids=["unasked", "asked_before"])
def test_a_holder_in_a_pass_asks_a_free_table_past_one_that_waits_on_it(
        monkeypatch, asked_before):
    # This thread's worker holds its 20 GB table and reads it for a pass
    # it has not submitted, beside 10 GB free. Qwen4's worker holds its
    # 14 GB table, marked early, and waits under its own prompt cache lock
    # for this worker's table. A third worker holds a 30 GB table and
    # steps. This worker's prompt cache, 10 GB short, cannot wait on
    # Qwen4's worker, which waits on it: it asks for the third table, as
    # main would, waits for its step and evicts nothing. Qwen4's table is
    # not asked for; or this worker asked for it before Qwen4's wait
    # began, and that drop, which cannot come before this worker's own,
    # counts nothing.
    from gmlx._vendor.mlx_vlm import apc
    from gmlx.cache.apc_manager import GmlxAPCManager

    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    free = {"b": 10 * GB}
    seen: list = []
    monkeypatch.setattr(apc.APCManager, "_make_room",
                        lambda self, n, retain_bytes=0: seen.append(
                            (n, self._memory_headroom(), free["b"])) or True)
    mgrs = []
    for _ in range(2):
        mgr = GmlxAPCManager(num_blocks=8, block_size=16)
        mgr.memory_reserve_bytes = 0
        monkeypatch.setattr(mgr, "_memory_headroom",
                            _headroom(mgr, free, "b"))
        mgrs.append(mgr)
    mine, q4 = type("Model", (), {})(), type("Model", (), {})()
    th.hold(mine, 20 * GB)
    th.at_step_boundary()
    free3 = _Paced(monkeypatch, 30 * GB, free)
    tpr.drop_held_tables.sizes.update({id(mine): 20 * GB, id(q4): 14 * GB})
    out: dict = {}
    held, asked = threading.Event(), threading.Event()

    def q4_worker():
        th.hold(q4, 14 * GB, early=True)
        th.at_step_boundary()
        held.set()
        asked.wait(5)
        th.reading()
        with mgrs[1].lock:
            out["q4"] = mgrs[1]._make_room(25 * GB)
        th.at_step_boundary()

    t = threading.Thread(target=q4_worker, daemon=True)
    step = threading.Timer(0.3, free3.step)
    try:
        t.start()
        assert held.wait(5)
        if asked_before:
            assert th.reclaim_held_tables(14 * GB, wait=False,
                                          early=True) == 0
            assert th._HOLDERS[id(q4)].asked
        asked.set()
        assert _until(lambda: id(mine) in th._HOLDERS
                      and th._HOLDERS[id(mine)].asked)
        th.reading()
        step.start()
        made, took = _quick(mgrs[0]._make_room, 20 * GB)
        assert made and took < 2.0
        assert free3.holder.asked and free3.holder.done.is_set()
        assert th._HOLDERS[id(q4)].asked == asked_before
        assert seen[0] == (20 * GB, 40 * GB, 40 * GB), seen
        th.at_step_boundary()
        t.join(5)
        assert out["q4"] and not th._HOLDERS.get(id(mine))
    finally:
        asked.set()
        step.join()
        free3.stop()
        th.released(mine)
        t.join(5)
        th.released(q4)


def test_a_read_of_a_held_table_ends_the_worker_s_time_between_passes():
    # Qwen4's per-layer embedding reads the held table for the graph it
    # builds: from then on to its next step boundary the worker drops no
    # table inline.
    import mlx.core as mx

    from gmlx.models.qwen4_exp.model import PLEEmbedding

    th.at_step_boundary()
    assert th.between_passes()
    ple = types.SimpleNamespace(
        row_ids=lambda ids, cache, prev=None: ids,
        reads_ahead=PLEEmbedding.reads_ahead)
    emb = PLEEmbedding.__call__(ple, mx.zeros((1, 2, 3), dtype=mx.int32),
                                None, lambda rows: mx.zeros(rows.shape + (4,)))
    assert emb.shape == (1, 2, 12)
    assert not th.between_passes()
    th.at_step_boundary()
    assert th.between_passes()


def test_a_tick_asks_for_a_held_table_where_the_memory_without_it_is_yellow(
        request, monkeypatch):
    # The headroom is 94 GB, a held table counted as room. Without a 10 GB
    # table it is still green; without one that leaves 1 MB it would be
    # yellow, and the tick asks for the table without waiting. Until the
    # holder's next step drops it, the ticks read the asked table as
    # room, as before the ask, and the band stays green.
    import gmlx.serve.governor as gov

    box = request.getfixturevalue("rig")
    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    free = {"bytes": 0.0}
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda margin: (
        free["bytes"] + th.reclaimable_bytes() - margin * box["ws"],
        box["ws"]))
    gen = FakeGen(rows=2, rate=1e6)
    for held, asked in ((int(10e9), False), (int(94e9 - 1e6), True)):
        free["bytes"] = 100e9 - held
        q4 = _Stepper(monkeypatch, held, on_drop=lambda h=held: (
            free.__setitem__("bytes", free["bytes"] + h)))
        try:
            _, took = _quick(gov._governor_tick, gen)
            assert took < 1.0
            assert q4.holder.asked == asked and q4.drops == [], held
            assert gov._state(gen).band == gov.GREEN
            gov._governor_tick(gen)
            assert gov._state(gen).band == gov.GREEN
            q4.step()
            assert len(q4.drops) == int(asked)
            gov._governor_tick(gen)
            assert gov._state(gen).band == gov.GREEN
        finally:
            q4.stop()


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


def test_a_join_short_of_room_asks_for_the_held_table_and_evicts_nothing_yet(
        monkeypatch):
    # The join is 2 GB short, the held table counted as room. The cover
    # asks for the table without waiting, so the running rows go on, and
    # evicts no prompt cache block while the drop is to come: the gate
    # judges the join again at a later tick. Once the holder's step
    # dropped it, a join still short is covered from the pool, as on main.
    import types

    import gmlx.serve.governor as gov

    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    events = []
    short = {"bytes": 2e9}
    monkeypatch.setattr(_mem_policy, "shortfall_eviction_due",
                        lambda gen, uids=(): True)
    monkeypatch.setattr(_mem_policy, "_admission_shortfall",
                        lambda gen, st, projected: short["bytes"])
    monkeypatch.setattr(_mem_policy, "_shortfall_spec", lambda gen: None)
    monkeypatch.setattr(gov.mx, "clear_cache", lambda: None)

    def evict(n):
        events.append("evict")
        short["bytes"] = -1.0
        return n

    gen = types.SimpleNamespace(
        _kq_governor=gov._GovState(),
        apc_manager=types.SimpleNamespace(reclaimable_bytes=lambda: 10e9,
                                          evict_bytes=evict))
    q4 = _Stepper(monkeypatch, TABLE)
    try:
        fits, took = _quick(gov.cover_admission_shortfall, gen, 5e9, 0.0)
        assert fits is False and took < 1.0 and events == []
        assert q4.holder.asked and q4.drops == []
        assert gov.cover_admission_shortfall(gen, 5e9, 0.0) is False
        assert events == []
        q4.step()
        assert gov.cover_admission_shortfall(gen, 5e9, 0.0)
        assert events == ["evict"]
    finally:
        q4.stop()


def test_a_join_on_another_model_into_the_table_s_room_waits_for_its_step(
        monkeypatch):
    # On B's worker, a 40 GB join beside 10 GB free and Qwen4's 63 GB
    # table fits only in the table's room. The gate asks for the table
    # without waiting and declines the join, so B's running rows decode
    # on. It declines again while Qwen4's step runs, and admits the join
    # at the tick after that step dropped the table.
    import gmlx.serve.admit_gate as ag
    from test_admit_gate import FakeGen as AdmitGen

    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    free = {"bytes": 10 * GB}
    monkeypatch.setattr(_mem_policy, "project_admission", lambda gen, cands: (
        40 * GB, free["bytes"] + th.reclaimable_bytes(), "kv"))
    monkeypatch.setattr(ag, "_evict_shortfall", lambda *a: False)
    q4 = _Stepper(monkeypatch, TABLE, early=True, on_drop=lambda: (
        free.__setitem__("bytes", 10 * GB + TABLE)))
    gen = AdmitGen(rows=1)
    try:
        declined, took = _quick(ag._should_decline, gen)
        assert declined is True and took < 1.0
        assert q4.holder.asked and q4.drops == []
        assert "dropped at its next step" in ag._LAST_DEFER
        assert ag._should_decline(gen) is True
        q4.step()
        assert q4.drops == [q4.thread.ident]
        assert ag._should_decline(gen) is False
    finally:
        q4.stop()


def _join_beside(monkeypatch, free, projected, pool=0):
    """A join of ``projected`` on a third model's worker. The gate's
    projection and the governor read ``free["b"]`` with the held tables as
    room; the prompt cache pool has ``pool`` bytes to give, which its
    evict frees into ``free["b"]``. The bytes evicted, a list."""
    import types

    import gmlx.serve.governor as gov

    monkeypatch.setattr(_mem_policy, "project_admission", lambda gen, cands: (
        projected, free["b"] + th.reclaimable_bytes(), "kv"))
    monkeypatch.setattr(_mem_policy, "shortfall_eviction_due",
                        lambda gen, uids=(): True)
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda margin: (
        free["b"] + th.reclaimable_bytes(), 120e9))
    monkeypatch.setattr(_mem_policy, "_demand_bytes", lambda gen, st: (0.0, 0.0))
    monkeypatch.setattr(_mem_policy, "_shortfall_spec", lambda gen: None)
    monkeypatch.setattr(gov.mx, "clear_cache", lambda: None)
    evicted: list = []

    def evict(n):
        n = min(n, pool - sum(evicted))
        evicted.append(n)
        free["b"] += n
        return n

    mgr = types.SimpleNamespace(
        reclaimable_bytes=lambda: pool - sum(evicted), evict_bytes=evict)
    monkeypatch.setattr(_mem_policy, "_shortfall_pool", lambda gen: mgr)
    return evicted


def _asked_by_load(nbytes):
    """A load on another thread asks for ``nbytes`` of held tables
    without waiting."""
    load = threading.Thread(
        target=lambda: th.reclaim_held_tables(nbytes, wait=False))
    load.start()
    load.join(5)


@pytest.mark.parametrize("hy_gb", [63, 5])
def test_a_join_waits_on_the_drop_it_asked_for_and_asks_no_other_table(
        monkeypatch, hy_gb):
    # 10 GB free beside two other workers' tables, Qwen4's 14 GB and
    # Hy4-flash's. A 20 GB join on a third model fits once Qwen4's table
    # drops: the gate asks for it and declines, and declines again while
    # Qwen4's step runs, asking for no other table; with Hy4-flash's table
    # the smaller, the governor's read counts the drop as room too. On
    # main, with Qwen4's table read from the file, the join is admitted at
    # once and Hy4-flash keeps its table; here it is admitted after
    # Qwen4's step, and Hy4-flash keeps its table too.
    import gmlx.serve.admit_gate as ag
    import gmlx.serve.governor as gov
    from test_admit_gate import FakeGen as AdmitGen

    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    free = {"b": 10 * GB}
    evicted = _join_beside(monkeypatch, free, 20 * GB)
    hy = _Paced(monkeypatch, hy_gb * GB, free)
    q4 = _Paced(monkeypatch, 14 * GB, free, early=True)
    gen = AdmitGen(rows=1)
    gen._kq_governor = gov._GovState()
    try:
        assert ag._should_decline(gen) is True
        assert q4.holder.asked and not hy.holder.asked
        assert ag._should_decline(gen) is True
        assert not hy.holder.asked
        q4.step()
        assert ag._should_decline(gen) is False
        assert not hy.holder.asked and evicted == []
    finally:
        q4.stop()
        hy.stop()


def test_a_join_the_pool_covers_beside_a_drop_a_load_asked_for_is_admitted(
        monkeypatch):
    # A load asked for Hy4-flash's 63 GB table, which drops at Hy4-flash's
    # next step. A join on a third model is 2 GB short beside it, which
    # the prompt cache pool covers. The join does not count on that
    # drop: the pool gives the 2 GB and the join is admitted now, as on
    # main.
    import types

    import gmlx.serve.governor as gov

    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    short = {"b": 2e9}
    monkeypatch.setattr(_mem_policy, "shortfall_eviction_due",
                        lambda gen, uids=(): True)
    monkeypatch.setattr(_mem_policy, "_admission_shortfall",
                        lambda gen, st, projected: short["b"])
    monkeypatch.setattr(_mem_policy, "_shortfall_spec", lambda gen: None)
    monkeypatch.setattr(gov.mx, "clear_cache", lambda: None)
    evicted: list = []

    def evict(n):
        evicted.append(n)
        short["b"] = -1.0
        return n

    gen = types.SimpleNamespace(
        _kq_governor=gov._GovState(),
        apc_manager=types.SimpleNamespace(reclaimable_bytes=lambda: 10e9,
                                          evict_bytes=evict))
    hy = _Stepper(monkeypatch, TABLE)
    try:
        load = threading.Thread(
            target=lambda: th.reclaim_held_tables(TABLE, wait=False))
        load.start()
        load.join(5)
        assert hy.holder.asked and th.reclaimable_bytes() == 0
        fits, took = _quick(gov.cover_admission_shortfall, gen, 5e9, 0.0)
        assert fits is True and took < 1.0 and evicted == [2e9]
        assert hy.drops == []
    finally:
        hy.stop()


def test_a_join_beside_a_drop_a_load_asked_for_takes_the_pool_now(
        monkeypatch):
    # A load asked for Hy4-flash's 63 GB table, which drops at Hy4-flash's
    # next step. A 12 GB join on a third model beside 10 GB free is 2 GB
    # short, which the prompt cache pool covers. On main, where that load
    # waits for the drop with the table in memory, the cover evicts the
    # 2 GB and the join is admitted now: here too, and the room of the
    # load's drop stays the load's.
    import gmlx.serve.admit_gate as ag
    import gmlx.serve.governor as gov
    from test_admit_gate import FakeGen as AdmitGen


    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    monkeypatch.setattr(_mem_policy, "admission_slack_bytes", lambda gen, n: GB / 2)
    free = {"b": 10 * GB}
    evicted = _join_beside(monkeypatch, free, 12 * GB, pool=10 * GB)
    hy = _Paced(monkeypatch, 63 * GB, free)
    gen = AdmitGen(rows=1)
    gen._kq_governor = gov._GovState()
    try:
        _asked_by_load(63 * GB)
        assert hy.holder.asked
        declined, took = _quick(ag._should_decline, gen)
        assert declined is False and took < 1.0
        assert evicted == [2.5 * GB]
        assert not hy.holder.done.is_set()
    finally:
        hy.stop()


def test_a_join_beside_a_drop_a_load_asked_for_asks_for_the_room_it_needs(
        monkeypatch):
    # A load asked for Hy4-flash's 63 GB table. A 20 GB join on a third
    # model beside 10 GB free and Qwen4's 14 GB table needs Qwen4's room,
    # which on main is free: the gate asks for Qwen4's table, the load's
    # drop counted as no room of the join's, and admits the join after
    # Qwen4's step.
    import gmlx.serve.admit_gate as ag
    import gmlx.serve.governor as gov
    from test_admit_gate import FakeGen as AdmitGen

    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    free = {"b": 10 * GB}
    evicted = _join_beside(monkeypatch, free, 20 * GB)
    hy = _Paced(monkeypatch, 63 * GB, free)
    _asked_by_load(63 * GB)
    q4 = _Paced(monkeypatch, 14 * GB, free, early=True)
    gen = AdmitGen(rows=1)
    gen._kq_governor = gov._GovState()
    try:
        assert hy.holder.asked and not q4.holder.asked
        assert ag._should_decline(gen) is True
        assert q4.holder.asked
        q4.step()
        assert ag._should_decline(gen) is False
        assert evicted == [] and not hy.holder.done.is_set()
    finally:
        q4.stop()
        hy.stop()


def _red_beside(box, monkeypatch, held):
    """``_red`` on a worker beside another worker's table of ``held``
    bytes, whose memory the headroom reads as what the table leaves free,
    and the table as room; the pool's evict frees 100 GB. Also the
    seconds the tick took."""
    import gmlx.serve.governor as gov
    import gmlx.serve.tick_guard as tg

    failed: list = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    free = {"bytes": 100e9 - held}
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda margin: (
        free["bytes"] + th.reclaimable_bytes() - margin * box["ws"],
        box["ws"]))
    q4 = _Stepper(monkeypatch, held) if held else None
    gen = FakeGen(rows=2, rate=60e9, live=30e9)
    st = gov._state(gen)
    st.obs_delta_ema = 20e9
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, None)
    evicted: list = []
    gov._REG["pool"] = (lambda: 50e9,
                        lambda fraction: (evicted.append(fraction),
                                          free.__setitem__(
                                              "bytes", free["bytes"] + 100e9),
                                          50e9)[2])
    try:
        _, took = _quick(gov._governor_tick, gen)
        return failed, evicted, gov._STATS["last_action"], took
    finally:
        if q4 is not None:
            q4.stop()


def test_a_red_tick_beside_another_worker_s_held_table_does_as_main(
        request, monkeypatch):
    # Main evicts the pool, reads 194 GB and sheds nothing. Beside a
    # 100 GB table another worker holds, the tick asks for it without
    # waiting; the headroom read after the evict counts it as room until
    # the holder's step drops it, and the tick sheds nothing either.
    box = request.getfixturevalue("rig")
    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    main = _red_beside(box, monkeypatch, 0)
    assert main[0] == [] and "shed skipped" in main[2]
    held = _red_beside(box, monkeypatch, int(100e9))
    assert held[:3] == main[:3] and held[3] < 1.0


def _orange_beside(box, monkeypatch, step_between, asked_by=None,
                   then=False, free_b=34e9, evict_frees=0.0):
    """Two ticks on a worker beside another worker's 10 GB table, with
    ``free_b`` bytes free: the first is orange, evicts the registered
    caches, which refill by the next tick, and asks for the table; the
    holder's step drops it before the second tick or after it;
    "in_drop": the holder's drop of a load's ask is under way at the
    first tick, and its memory goes before the second; "left_first": the
    drop let go of the table's memory before the first tick and tells
    its waiters after it; "told_late": it let go of it between the two
    ticks and tells its waiters after the second; "at_watch": under way
    at the first tick, it lets go of it once the shed watched the drops.
    ``asked_by``: "load", a load on another thread
    asked for the table before the first tick; "join", a join on the
    worker did. ``evict_frees``: the memory the evict frees. The rows
    the two ticks shed. ``then``: the second tick shed a row; the holder
    steps and a third tick runs. Also the recovery it measured for the
    second's shed."""
    import gmlx.serve.governor as gov
    import gmlx.serve.tick_guard as tg

    failed: list = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    held = 10e9
    free = {"b": free_b}
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda margin: (
        free["b"] + th.reclaimable_bytes() - margin * box["ws"], box["ws"]))
    in_drop, gone = threading.Event(), threading.Event()
    leave = th._leave

    def told(h, freed):
        # The waiters of a drop that let go of the memory hear of it
        # after the tick that follows.
        if (step_between in ("left_first", "told_late") and freed
                and h is q4.holder):
            in_drop.set()
            assert gone.wait(10)
        leave(h, freed)

    monkeypatch.setattr(th, "_leave", told)
    watch = th.watch_drops

    def watched():
        w = watch()
        if step_between == "at_watch" and not gone.is_set():
            gone.set()
            stepping.join(5)
        return w

    monkeypatch.setattr(th, "watch_drops", watched)

    def evict(fraction):
        free["b"] += evict_frees
        box["active"] -= evict_frees
        return 5e9

    def on_drop():
        if step_between in ("in_drop", "at_watch"):
            in_drop.set()
            assert gone.wait(10)
        free["b"] += held
        box["active"] -= held

    q4 = _Stepper(monkeypatch, int(held), on_drop=on_drop)
    gov._REG.clear()
    gov.register_cache("pool", lambda: 50e9, evict)
    gen = FakeGen(rows=2, rate=2e9, live=30e9)
    st = gov._state(gen)
    st.obs_delta_ema = 1e9
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, None)
    stepping = None
    under_way = step_between in ("in_drop", "left_first", "at_watch")
    try:
        if asked_by == "load":
            _asked_by_load(int(held))
        elif asked_by == "join":
            assert th.reclaim_held_tables(int(held), wait=False) == 0
        assert q4.holder.asked == (asked_by is not None)
        if under_way:
            stepping = threading.Thread(target=q4.step)
            stepping.start()
            assert in_drop.wait(5)
        gov._governor_tick(gen)
        assert st.band == gov.ORANGE and q4.holder.asked
        if under_way:
            gone.set()
            stepping.join(5)
        elif step_between == "told_late":
            stepping = threading.Thread(target=q4.step)
            stepping.start()
            assert in_drop.wait(5)
        elif step_between:
            q4.step()
        gov._governor_tick(gen)
        if step_between == "told_late":
            gone.set()
            stepping.join(5)
        if then:
            assert failed and st.band == gov.RED
            q4.step()
            gov._governor_tick(gen)
            return failed, gov._STATS["last_recovered_bytes"]
        return failed
    finally:
        gone.set()
        if stepping is not None:
            stepping.join(5)
        q4.stop()


def test_an_orange_shed_counts_the_drop_it_asked_for_as_recovered(
        request, monkeypatch):
    # On main the orange evict waits for the drop, and the next tick
    # measures the table's 10 GB as recovered: no row is shed. Here the
    # drop runs at the holder's next step boundary, after that tick, and
    # the tick counts the asked bytes still in memory as recovered: no row
    # is shed either.
    box = request.getfixturevalue("rig")
    monkeypatch.setenv("GMLX_GOV_MIN_DWELL_S", "0")
    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    assert _orange_beside(box, monkeypatch, True) == []
    assert _orange_beside(box, monkeypatch, False) == []


@pytest.mark.parametrize("step_between",
                         [False, True, "in_drop", "told_late"],
                         ids=["pending", "dropped", "in_drop", "told_late"])
def test_an_orange_shed_counts_no_drop_a_load_asked_for_as_recovered(
        request, monkeypatch, step_between):
    # A load asked for the table before the orange tick, and its drop
    # waits for the holder's next step boundary, which comes after the
    # next tick or before it, or is under way at the orange tick and
    # done before the next, or lets go of the memory before the next and
    # tells its waiters after it. On main that load waits for the drop with
    # the table in memory, and the next tick measures nothing recovered:
    # the shed fails over to a row. The load's drop is no recovery of the
    # shed's here either, pending or dropped.
    box = request.getfixturevalue("rig")
    monkeypatch.setenv("GMLX_GOV_MIN_DWELL_S", "0")
    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    assert _orange_beside(box, monkeypatch, step_between, asked_by="load")


@pytest.mark.parametrize("step_between", [False, True],
                         ids=["pending", "dropped"])
def test_an_orange_shed_counts_no_drop_its_join_asked_for_as_recovered(
        request, monkeypatch, step_between):
    # A join on this worker asked for the table before the orange tick,
    # for the room of its own rows. The shed finds it asked and asks for
    # nothing: the join's drop, pending at the next tick or dropped before
    # it, is no recovery of the shed's, and that tick, which measures
    # nothing recovered, sheds a row as on main.
    box = request.getfixturevalue("rig")
    monkeypatch.setenv("GMLX_GOV_MIN_DWELL_S", "0")
    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    assert _orange_beside(box, monkeypatch, step_between, asked_by="join")


@pytest.mark.parametrize("free_gb", [24, 34])
@pytest.mark.parametrize("left", ["left_first", "at_watch"])
def test_an_orange_shed_counts_a_drop_out_of_memory_at_its_measure_as_nothing(
        request, monkeypatch, left, free_gb):
    # A load asked for the table, and the holder's drop let go of its
    # memory before the orange tick measured it, or right after its shed
    # measured the memory and watched the drops; the drop has not told its
    # waiters yet. The tick's evict frees 5 GB. On main the load's drop
    # ran before the tick, which measured the memory without the table:
    # the next tick counts the 5 GB as recovered and sheds no row. Here
    # too: a drop out of the measure is taken off nothing, one in it
    # once.
    import gmlx.serve.governor as gov

    box = request.getfixturevalue("rig")
    monkeypatch.setenv("GMLX_GOV_MIN_DWELL_S", "0")
    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    failed = _orange_beside(box, monkeypatch, left, asked_by="load",
                            free_b=free_gb * 1e9, evict_frees=5e9)
    assert failed == []
    assert gov._STATS["last_recovered_bytes"] == int(5e9)


@pytest.mark.parametrize("shed", ["retire", "fail"])
def test_a_shed_counts_a_load_s_drop_it_watched_once(
        request, monkeypatch, shed):
    # A load asked for another worker's 10 GB table, and the holder's drop
    # is under way at an orange retire or a red fail: it lets go of the
    # table's memory right after the shed measured the memory and watched
    # the drops. On main the load's drop is none of the shed's, and the
    # next tick measures nothing recovered. Here it is taken off the
    # measure that held it once, and nothing is recovered either.
    import gmlx.serve.governor as gov
    import gmlx.serve.tick_guard as tg

    box = request.getfixturevalue("rig")
    monkeypatch.setenv("GMLX_GOV_MIN_DWELL_S", "0")
    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    monkeypatch.setattr(tg, "_row_failed_callbacks", [])
    monkeypatch.setattr(tg, "_rebuild_row",
                        lambda gen, tg_st, uid: gen.remove(uid))
    held = 10e9
    in_drop, go = threading.Event(), threading.Event()

    def on_drop():
        in_drop.set()
        assert go.wait(10)
        box["active"] -= held

    q4 = _Stepper(monkeypatch, int(held), on_drop=on_drop)
    stepping = threading.Thread(target=q4.step)
    watch = th.watch_drops

    def watched():
        w = watch()
        if not go.is_set():
            go.set()
            stepping.join(5)
        return w

    monkeypatch.setattr(th, "watch_drops", watched)
    gen = FakeGen(rows=2, rate=1e6, live=8e9)
    st = gov._state(gen)
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, None)
    try:
        _asked_by_load(int(held))
        stepping.start()
        assert in_drop.wait(5)
        st.tick_asked_from = time.monotonic()
        if shed == "retire":
            assert gov._retire_largest(gen, st) is gov.RetireOutcome.RETIRED
        else:
            assert gov._fail_largest(gen, st, "red")
        assert q4.holder.done.is_set() and q4.holder.freed
        gov._governor_tick(gen)
        assert gov._STATS["last_recovered_bytes"] == 0
    finally:
        go.set()
        if stepping.is_alive():
            stepping.join(5)
        q4.stop()


class _Bytes:
    """Stands for a held table's array: ``on_release`` runs as the drop
    lets go of it, the table's bytes still in memory."""

    nbytes = 0

    def __init__(self, on_release=None):
        self.on_release = on_release

    def __del__(self):
        if self.on_release is not None:
            self.on_release()


def _own_holder(monkeypatch, nbytes, drop, arrays=None):
    """A model the calling thread loaded and steps, holding ``nbytes`` of
    tables whose drop is ``drop``; an ask of its own runs the drop
    inline."""
    monkeypatch.setattr(th, "_LETTING_GO", [], raising=False)
    model = type("Model", (), {})()
    monkeypatch.setattr(tpr, "drop_held_tables", drop)
    if arrays is not None:
        monkeypatch.setattr(th, "_held_arrays", lambda m: arrays())
    th.hold(model, nbytes)
    th.at_step_boundary()
    return model, th._HOLDERS[id(model)]


def test_a_watch_made_while_a_drop_lets_go_of_its_table_lists_it(
        monkeypatch):
    # The drop marked the table gone and is letting go of its bytes: a
    # shed that measures the memory then finds them in it, so its watch
    # lists the table and reads its bytes back as another's drop, not as
    # memory it recovered. Once the drop is done the watch lists it no
    # more.
    held = int(10e9)
    seen: list = []
    box: dict = {}

    def on_release():
        h = box["h"]
        seen.append((h.gone, th.watch_drops()))

    model, h = _own_holder(monkeypatch, held, lambda m, **k: held,
                           arrays=lambda: [_Bytes(on_release)])
    box["h"] = h
    assert th.reclaim_held_tables(held) == held
    (gone, watched), = seen
    assert gone and any(h is w for w in watched)
    assert th.dropped_for_others(watched, None) == held
    assert th.watch_drops() == []


def test_a_table_its_drop_let_go_of_is_no_room_a_reclaim_still_waits_for(
        monkeypatch):
    # Between the release of the table's bytes and the holder's leave
    # (the clear of MLX's cache, the log line) the memory measured shows
    # the bytes free: they count as freed, and not as room still to come
    # on top of it.
    held = int(10e9)
    seen: list = []
    model, h = _own_holder(monkeypatch, held, lambda m, **k: held,
                           arrays=lambda: [_Bytes()])
    tables = th.Held()
    assert tables.nbytes == held
    monkeypatch.setattr(th, "_holds_arrays", lambda m: True)
    monkeypatch.setattr(th, "_clear_cache", lambda: seen.append(
        (h.done.is_set(), th.dropping(), tables.dropping(), tables.freed(),
         tables.unfreed())))
    assert th.reclaim_held_tables(held) == held
    assert seen == [(False, 0, 0, held, 0)], seen
    assert (th.dropping(), tables.dropping(), tables.freed()) == (0, 0, held)


def test_a_drop_that_fails_partway_reports_the_bytes_that_left(monkeypatch):
    # The drop raised after a part of its tables left memory: the rest is
    # the model's weight, and a shed that watched reads the part that
    # left back as the drop's, not as memory it recovered.
    import gmlx.stream.table_stream as ts

    held, part = int(10e9), int(4e9)
    told: list = []

    class _Owner:
        def failed(self):
            told.append(1)

    owner = _Owner()
    th.on_drop_failed(owner.failed)

    def drop(m, **k):
        raise ts.DropError(part)

    model, h = _own_holder(monkeypatch, held, drop,
                           arrays=lambda: [_Bytes()])
    watched = th.watch_drops()
    assert any(h is w for w in watched)
    assert th.reclaim_held_tables(held) == 0
    assert th.dropped_for_others(watched, None) == part
    assert th.failed_bytes(model) == held - part and told == [1]
    assert h.done.is_set() and not h.freed and th._HOLDERS == {}


def test_a_drop_that_fails_partway_leaves_unfreed_only_what_stays(
        monkeypatch):
    # A caller that priced the table as room reads as still in memory the
    # part the failed drop left there, not the part that went.
    import gmlx.stream.table_stream as ts

    held, part = int(10e9), int(4e9)

    def drop(m, **k):
        raise ts.DropError(part)

    model, h = _own_holder(monkeypatch, held, drop,
                           arrays=lambda: [_Bytes()])
    tables = th.Held()
    assert tables.nbytes == held and tables.unfreed() == 0
    assert th.reclaim_held_tables(held) == 0
    assert tables.unfreed() == held - part and tables.freed() == 0


def test_a_load_s_drop_whose_release_raises_ends_its_watch(monkeypatch):
    # The load's own drop tells the holder released, and that raises: the
    # drop lets go of the table all the same, and no watch lists the
    # holder for it from then on.
    import gmlx.stream.table_stream as ts

    held = int(10e9)
    monkeypatch.setattr(th, "_LETTING_GO", [])
    monkeypatch.setattr(ts, "drop_gathered_tables",
                        lambda model, prepared=None: held)
    monkeypatch.setattr(ts, "streamable_tables_for", lambda *a, **k: [])
    model = type("Model", (), {})()
    th.hold(model, held)
    h = th._HOLDERS[id(model)]

    def raises(m):
        assert any(h is g for g in th._LETTING_GO)
        raise RuntimeError("injected: the release raises")

    monkeypatch.setattr(th, "released", raises)
    with pytest.raises(RuntimeError, match="injected"):
        tpr.drop_held_tables(model)
    assert th._LETTING_GO == []
    del th._HOLDERS[id(model)]
    assert th.watch_drops() == []


@pytest.mark.parametrize("leaving", [True, False])
def test_a_shed_measured_while_a_table_leaves_fails_no_row(
        request, monkeypatch, leaving):
    # Another worker's drop is letting go of its 2 GB table, half of it out of memory, when the orange shed measures
    # the memory and watches the drops. The other half leaves before the
    # next tick, which reads the whole table back as that worker's drop:
    # more than left the measure, so the shed's recovery is not measured
    # and no row fails for it. A shed that measured before the drop
    # marked the table gone reads its recovery whole, and fails no row
    # either.
    import gmlx.serve.governor as gov
    import gmlx.serve.tick_guard as tg

    box = request.getfixturevalue("rig")
    monkeypatch.setenv("GMLX_GOV_MIN_DWELL_S", "0")
    monkeypatch.setattr(th, "_LETTING_GO", [])
    failed: list = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    held, evicts = 2e9, 0.5e9
    in_release, go, ready = (threading.Event(), threading.Event(),
                             threading.Event())
    hold_back = threading.Event()

    def on_release():
        box["active"] -= held / 2
        in_release.set()
        assert go.wait(10)
        box["active"] -= held / 2

    def drop(m, **k):
        if not leaving:
            # Not gone yet: the whole table is in the memory measured.
            in_release.set()
            assert hold_back.wait(10)
        return int(held)

    def evict(fraction):
        box["active"] -= evicts
        # Not dry: a dry evict fails over by itself.
        return 50e9

    gov._REG.clear()
    gov.register_cache("pool", lambda: 50e9, evict)
    gen = FakeGen(rows=2, rate=2e9, live=30e9)
    st = gov._state(gen)
    st.obs_delta_ema = 1e9
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, None)
    box["head"] = 44e9
    out: dict = {}

    def worker():
        model, h = _own_holder(
            monkeypatch, int(held), drop,
            arrays=lambda: [_Bytes(on_release if leaving else None)])
        out["h"] = h
        ready.set()
        th.reclaim_held_tables(int(held))
        if not leaving:
            box["active"] -= held

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    try:
        assert ready.wait(5) and in_release.wait(5)
        h = out["h"]
        assert h.gone == leaving and not h.released
        gov._governor_tick(gen)
        assert st.band == gov.ORANGE and st.shed_measure_from is not None
        assert any(h is w for w in st.shed_watch)
        assert st.shed_watch.leaving == leaving
        go.set()
        hold_back.set()
        t.join(5)
        assert h.released and h.done.is_set()
        gov._governor_tick(gen)
        assert not st.orange_failed and failed == []
        assert st.band == gov.ORANGE
    finally:
        go.set()
        hold_back.set()
        t.join(5)


def test_a_drop_whose_arrays_cannot_be_told_reports_none_as_left(
        monkeypatch):
    # The walk of the model's tables failed, so the drop cannot tell
    # whether its map stays MLX-tracked, its bytes in memory: a watch
    # reads back none of them as out of memory.
    import gmlx.stream.table_stream as ts

    held = int(10e9)

    def walk(model, every=False):
        raise RuntimeError("injected: the tables cannot be walked")

    monkeypatch.setattr(ts, "held_table_arrays", walk)
    model, h = _own_holder(monkeypatch, held, lambda m, **k: held)
    watched = th.watch_drops()
    assert th.reclaim_held_tables(held) == held
    assert h.freed and h.left == 0
    assert th.dropped_for_others(watched, None) == 0


def test_a_red_shed_counts_no_drop_a_load_asked_for_as_recovered(
        request, monkeypatch):
    # The orange shed beside a table a load asked for fails over to a row
    # while the load's drop waits for the holder's step, which comes
    # before the next tick. On main the load's drop ran before the first
    # tick, and the red shed's recovery, as the governor reports it,
    # counts nothing of the table. Here it counts none of it either.
    box = request.getfixturevalue("rig")
    monkeypatch.setenv("GMLX_GOV_MIN_DWELL_S", "0")
    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    failed, recovered = _orange_beside(box, monkeypatch, False,
                                       asked_by="load", then=True)
    assert failed and recovered <= 0


def test_a_kernel_floor_tick_beside_a_held_table_it_asked_for_sheds_nothing(
        request, monkeypatch):
    # The memory not wired reads 1 GB, under a quarter of the 8 GB floor,
    # beside a 10 GB table another worker holds. The floor's evict asks
    # for the table without waiting; read again, the memory not wired
    # counts it until the holder's step drops it, and no row is shed, as
    # when the drop ran before the read.
    import gmlx.serve.governor as gov
    import gmlx.serve.tick_guard as tg

    box = request.getfixturevalue("rig")
    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    failed: list = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    gen = FakeGen(rows=1, rate=1e6, live=8e9)
    tg._state(gen).ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    box["kernel"] = 1e9
    q4 = _Stepper(monkeypatch, int(10e9))
    try:
        _, took = _quick(gov._governor_tick, gen)
        assert took < 1.0 and q4.holder.asked and q4.drops == []
        assert failed == []
        assert gov._STATS["last_action"].startswith("kernel floor reclaim")
    finally:
        q4.stop()


@pytest.mark.parametrize("short", ["experts", "tables", "drafter"])
def test_a_build_short_of_memory_drops_the_held_table_and_is_judged_again(
        monkeypatch, short):
    # The check before the load reads the memory not wired, which Qwen4's
    # held table takes: where it would stream the experts or the tables,
    # or leave the drafter out, the table is dropped and the check made
    # again. The pool's budget holds both with the table.
    from types import SimpleNamespace

    pool, torn, _ = _pool(monkeypatch, 256, {HY: 163, OTHER: 50})
    pool.release(pool.acquire(HY, None, "auto"))
    hy = _Worker(monkeypatch, TABLE, early=True)
    checks = []

    def keep_check(path, env=None, build_spec=None, settle=True):
        held = bool(th.reclaimable_bytes())
        checks.append((held, settle))
        check = SimpleNamespace(fits=True, table_bytes=0, mtp_off=False,
                                reason="", unwired_bytes=None)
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
        # Beside the table the memory is judged as it is, so the drop
        # comes before any wait for memory still being freed.
        assert checks == [(True, False), (False, True)]
        assert len(hy.drops) == 1 and torn == []
    finally:
        hy.stop()


def _owing_holder(monkeypatch, nbytes, drops, early=True):
    """A worker that holds ``nbytes`` of a table, by default one a load
    that cannot hold it reads from the file (``early``), and steps once,
    then reaches its next step boundary only once ``go`` is set, as one
    inside a prefill chunk. Each drop it runs is recorded and frees
    ``nbytes``."""
    model = type("Model", (), {})()
    ready, go, stop = threading.Event(), threading.Event(), threading.Event()

    def drop(m):
        drops.append(threading.get_ident())
        th.released(m)
        return nbytes

    monkeypatch.setattr(tpr, "drop_held_tables", drop)

    def run():
        th.hold(model, nbytes, early=early)
        th.at_step_boundary()
        ready.set()
        go.wait(10)
        th.at_step_boundary()
        stop.wait(10)
        th.worker_exited()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert ready.wait(5)
    return go, stop, t


@pytest.mark.parametrize("load_gb", [40, 80])
def test_a_load_waits_for_a_drop_it_did_not_wait_for_only_when_short(
        monkeypatch, load_gb):
    # The pool asked for the 63 GB table without waiting. 50 GB are free
    # while the drop is owed: a 40 GB load goes on beside it, and an
    # 80 GB one waits for the drop, then loads into its room.
    import gmlx.memory.ceiling as mem_ceiling

    _gate(monkeypatch, 0)
    free = {"gb": 50}
    monkeypatch.setattr(mem_ceiling, "headroom_bytes", lambda m=None: (
        free["gb"] * GB + th.reclaimable_bytes()))
    drops: list = []
    go, stop, t = _owing_holder(monkeypatch, TABLE, drops)
    owed_drop = tpr.drop_held_tables

    def drop(m):
        free["gb"] += TABLE // GB
        return owed_drop(m)

    monkeypatch.setattr(tpr, "drop_held_tables", drop)
    try:
        th.reclaim_held_tables(TABLE, wait=False)
        assert th.dropping() == TABLE
        threading.Timer(0.2, go.set).start()
        cap.preload_gate(load_gb * GB, "load")
        assert len(drops) == (load_gb > 50)
    finally:
        go.set()
        stop.set()
        t.join(5)


def test_a_kernel_gate_short_beside_an_owed_drop_waits_for_it_unsettled(
        monkeypatch):
    # The memory not wired is short while the drop the pool asked for is
    # owed: the gate judges it once, as it is, waits for the drop, and is
    # judged again as on main.
    calls = []

    def kernel(*a, quiet=False, settle=True, **k):
        calls.append((quiet, settle))
        if th.dropping():
            raise cap.LoadDeferred("short")

    _gate(monkeypatch, 150, kernel)
    drops: list = []
    go, stop, t = _owing_holder(monkeypatch, TABLE, drops)
    try:
        th.reclaim_held_tables(TABLE, wait=False)
        threading.Timer(0.2, go.set).start()
        cap.preload_gate(40 * GB, "small")
        assert len(drops) == 1
        assert calls == [(True, False), (False, True)]
    finally:
        go.set()
        stop.set()
        t.join(5)


def test_a_build_short_beside_the_drop_the_pool_did_not_wait_for_waits(
        monkeypatch):
    # 100 GB of Hy4-flash, its 63 GB table and a 120 GB load are over
    # 256: the pool asks for the table and goes on. The build's check is
    # short while the drop is owed: it is judged as it is, waits for the
    # drop, and is judged again.
    from types import SimpleNamespace

    pool, torn, _ = _pool(monkeypatch, 256, {HY: 163, OTHER: 120})
    pool.release(pool.acquire(HY, None, "auto"))
    drops: list = []
    go, stop, t = _owing_holder(monkeypatch, TABLE, drops)
    checks = []

    def keep_check(path, env=None, build_spec=None, settle=True):
        owed = bool(th.reclaimable_bytes() or th.dropping())
        checks.append((owed, settle))
        check = SimpleNamespace(fits=not owed, table_bytes=0, mtp_off=False,
                                reason="short", unwired_bytes=None)
        return check, SimpleNamespace(bytes=0), 0

    monkeypatch.setattr(pool, "_keep_check", keep_check)
    try:
        threading.Timer(0.2, go.set).start()
        pool.release(pool.acquire(OTHER, None, "auto"))
        assert checks == [(True, False), (False, True)]
        assert len(drops) == 1 and torn == []
    finally:
        go.set()
        stop.set()
        t.join(5)


def test_a_pool_load_waits_for_hy4_flash_s_drop_as_main(monkeypatch):
    # Hy4-flash's worker is inside a prefill chunk. Any load holds its
    # table, so the pool's ask follows main: the load waits for the drop
    # at the worker's next boundary, then builds into its room.
    pool, torn, _ = _pool(monkeypatch, 256, {HY: 163, OTHER: 100})
    pool.release(pool.acquire(HY, None, "auto"))
    drops: list = []
    go, stop, t = _owing_holder(monkeypatch, TABLE, drops, early=False)
    try:
        threading.Timer(0.3, go.set).start()
        t0 = time.monotonic()
        pool.release(pool.acquire(OTHER, None, "auto"))
        assert time.monotonic() - t0 >= 0.25
        assert len(drops) == 1 and th.dropping() == 0
        assert _resident(pool) == {HY, OTHER} and torn == []
    finally:
        go.set()
        stop.set()
        t.join(5)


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
    ask = th.reclaim_held_tables
    monkeypatch.setattr(th, "reclaim_held_tables", lambda need, wait=True,
                        **k: (events.append("ask"), ask(need, wait, **k))[1])
    pool._building = 50 * GB
    try:
        pool._fit_repriced(SimpleNamespace(footprint=120 * GB), OTHER, [])
        assert events.index("ask") < events.index("evict")
        th.await_dropping()
        assert sorted(events) == ["ask", "drop", "evict"]
    finally:
        pool._building = 0
        hy.stop()


# The holder's own generation worker: this thread loaded the model and
# steps it, as when Hy4-flash is served alone.


def _own(monkeypatch, nbytes, drops):
    model = type("Model", (), {})()

    def drop(m):
        drops.append(threading.get_ident())
        th.released(m)
        return nbytes

    monkeypatch.setattr(tpr, "drop_held_tables", drop)
    th.hold(model, nbytes)
    th.at_step_boundary()
    assert th._HOLDERS[id(model)].steps
    return model


def test_on_its_own_worker_the_prompt_cache_reads_room_after_the_drop(
        monkeypatch):
    # 10 GB free beside a 63 GB table: 20 GB of prompt cache room has the
    # table dropped, inline, before the stock make_room reads the room,
    # and the free RAM it reads is read again.
    import gmlx.cache.apc_manager as apcm
    from gmlx._vendor.mlx_vlm import apc
    from gmlx.cache.apc_manager import GmlxAPCManager

    seen = []
    monkeypatch.setattr(apcm, "_invalidate_free_ram",
                        lambda: seen.append("free RAM read again"))
    monkeypatch.setattr(apc.APCManager, "_make_room",
                        lambda self, n, retain_bytes=0: seen.append(
                            (n, th.reclaimable_bytes())) or True)
    mgr = object.__new__(GmlxAPCManager)
    mgr.memory_reserve_bytes = 0
    drops: list = []
    model = _own(monkeypatch, TABLE, drops)  # noqa: F841
    monkeypatch.setattr(mgr, "_memory_headroom",
                        _headroom(mgr, {"b": 10 * GB}, "b"))
    assert mgr._make_room(20 * GB)
    assert drops == [threading.get_ident()]
    assert seen == ["free RAM read again", (20 * GB, 0)]


def test_on_its_own_worker_a_join_into_the_table_s_room_drops_it_first(
        monkeypatch):
    # A join of 20 GB beside 10 GB free and a 63 GB table is admitted
    # once the table is dropped; one of 5 GB leaves it.
    import gmlx.serve.admit_gate as ag
    from test_admit_gate import FakeGen as AdmitGen

    drops: list = []
    model = _own(monkeypatch, TABLE, drops)  # noqa: F841
    monkeypatch.setattr(ag, "_evict_shortfall", lambda *a: False)
    for join, dropped in ((5 * GB, []), (20 * GB, [threading.get_ident()])):
        monkeypatch.setattr(_mem_policy, "project_admission", lambda gen, cands: (
            join, 10 * GB + th.reclaimable_bytes(), "kv"))
        assert ag._should_decline(AdmitGen(rows=1)) is False
        assert drops == dropped, join
    assert th.reclaimable_bytes() == 0


def _red(box, monkeypatch, held):
    """test_governor's red tick that reclaims before it sheds, with a
    table of ``held`` bytes held by the ticking worker."""
    import gmlx.serve.governor as gov
    import gmlx.serve.tick_guard as tg

    failed: list = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    drops: list = []
    model = _own(monkeypatch, held, drops) if held else None  # noqa: F841
    box["head"] = 100e9
    gen = FakeGen(rows=2, rate=60e9, live=30e9)
    st = gov._state(gen)
    st.obs_delta_ema = 20e9
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, None)
    evicted: list = []
    gov._REG["pool"] = (lambda: 50e9,
                        lambda fraction: (evicted.append(fraction),
                                          box.__setitem__("head", 200e9),
                                          50e9)[2])
    gov._governor_tick(gen)
    return failed, evicted, gov._STATS["last_action"], len(drops)


def test_a_red_tick_on_the_holder_s_own_worker_does_as_main(request,
                                                            monkeypatch):
    # Main evicts the 50 GB pool, reads 200 GB and sheds nothing. With a
    # 10 GB table held, the table drops and the tick does the same.
    box = request.getfixturevalue("rig")
    main = _red(box, monkeypatch, 0)
    assert main[0] == [] and "shed skipped" in main[2]
    held = _red(box, monkeypatch, 10 * GB)
    assert held[:3] == main[:3] and held[3] == 1


def test_the_throttle_limit_follows_a_held_table_s_drop(request, monkeypatch):
    # Yellow arms the throttle. A table that turns reclaimable while it is
    # armed widens the limit by its bytes, and its drop narrows it back
    # to main's, while the band holds.
    import gmlx.serve.governor as gov

    box = request.getfixturevalue("rig")

    def tick(gen):
        gov._governor_tick(gen)
        return gov._state(gen).band, box["mem_limit"]

    gen = FakeGen(rows=2, rate=8e9)
    gov._state(gen).obs_delta_ema = 1e9
    band, main = tick(gen)
    assert band == gov.YELLOW
    # The pressure eases: the band holds yellow and no reclaim runs.
    box["head"] = 115e9
    gov._state(gen).obs_delta_ema = 1e6
    gen._kq_admit_kv_rates["layers.0.k"]["rate"] = 1e6
    hy = _Worker(monkeypatch, 10 * GB)
    try:
        band, wide = tick(gen)
        assert band == gov.YELLOW and wide == main + 10 * GB
        assert th.reclaim_held_tables(1) == 10 * GB
        band, narrow = tick(gen)
        assert band == gov.YELLOW and narrow == main
    finally:
        hy.stop()


def test_the_throttle_limit_counts_an_asked_table_until_its_drop(
        request, monkeypatch):
    # The throttle is armed in yellow beside a 10 GB table, its limit
    # wider by it. A reclaim asks for the table without waiting: the limit
    # stays wide while the table is in memory, and narrows to main's once
    # the holder's step dropped it, while the band holds.
    import gmlx.serve.governor as gov

    box = request.getfixturevalue("rig")
    monkeypatch.setattr(th, "_WAIT_S", 3.0)

    def tick(gen):
        gov._governor_tick(gen)
        return gov._state(gen).band, box["mem_limit"]

    gen = FakeGen(rows=2, rate=8e9)
    gov._state(gen).obs_delta_ema = 1e9
    band, main = tick(gen)
    assert band == gov.YELLOW
    box["head"] = 115e9
    gov._state(gen).obs_delta_ema = 1e6
    gen._kq_admit_kv_rates["layers.0.k"]["rate"] = 1e6
    q4 = _Stepper(monkeypatch, 10 * GB)
    try:
        band, wide = tick(gen)
        assert band == gov.YELLOW and wide == main + 10 * GB
        assert th.reclaim_held_tables(1, wait=False) == 0
        band, still = tick(gen)
        assert band == gov.YELLOW and still == wide
        q4.step()
        band, narrow = tick(gen)
        assert band == gov.YELLOW and narrow == main
    finally:
        q4.stop()


def _holding_thread(nbytes, exit_hook=True, early=False):
    """A worker that holds ``nbytes``, steps once and blocks until
    ``stop``; it then ends, through the serve worker's exit hook.
    ``early`` as in ``_Worker``."""
    model = type("Model", (), {})()
    ready, stop = threading.Event(), threading.Event()

    def run():
        th.hold(model, nbytes, early=early)
        th.at_step_boundary()
        ready.set()
        stop.wait(10)
        if exit_hook:
            th.worker_exited()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert ready.wait(5)
    return model, t, stop


_TIMED_OUT = "did not reach a step boundary"


def _reclaim_in_thread(nbytes):
    """A reclaim of ``nbytes`` on another thread, returned once it has
    asked for the held tables. It waits up to ``_WAIT_S``; a wait that
    ran out logs ``_TIMED_OUT``."""
    done: dict = {}

    def reclaim():
        done["freed"] = th.reclaim_held_tables(nbytes)

    r = threading.Thread(target=reclaim)
    r.start()
    until = time.monotonic() + 5
    while not any(h.asked for h in list(th._HOLDERS.values())):
        assert time.monotonic() < until
        time.sleep(0.002)
    return r, done


def test_a_reclaim_waiting_on_a_worker_that_ends_wakes_with_nothing_freed(
        monkeypatch, caplog):
    # The holder's worker ends, as at an unload, with a drop asked of it:
    # the reclaim wakes then, before its wait runs out, and counts
    # nothing freed.
    monkeypatch.setattr(th, "_WAIT_S", 30.0)
    model, t, stop = _holding_thread(TABLE)
    r, done = _reclaim_in_thread(TABLE)
    stop.set()
    t.join()
    r.join()
    assert done["freed"] == 0 and _TIMED_OUT not in caplog.text


def test_a_held_table_whose_worker_ended_is_neither_room_nor_waited_on(
        monkeypatch, caplog):
    monkeypatch.setattr(th, "_WAIT_S", 30.0)
    model, t, stop = _holding_thread(TABLE)
    assert th.reclaimable_bytes() == TABLE
    stop.set()
    t.join()
    assert th.reclaimable_bytes() == 0
    assert th.reclaim_held_tables(TABLE) == 0
    assert _TIMED_OUT not in caplog.text


def test_a_reclaim_waiting_on_a_table_wakes_when_its_model_goes(
        monkeypatch, caplog):
    # The model is unloaded and collected while its worker is between
    # boundaries: the reclaim wakes at once, and the bytes are freed.
    import gc

    monkeypatch.setattr(th, "_WAIT_S", 30.0)
    box = [type("Model", (), {})()]
    ready, stop = threading.Event(), threading.Event()

    def run():
        th.hold(box[0], TABLE)
        th.at_step_boundary()
        ready.set()
        stop.wait(10)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert ready.wait(5)
    r, done = _reclaim_in_thread(TABLE)
    box.clear()
    gc.collect()
    r.join()
    stop.set()
    t.join()
    assert done["freed"] == TABLE and _TIMED_OUT not in caplog.text


def test_a_reclaim_whose_wait_times_out_counts_nothing_freed(monkeypatch):
    # A worker that never reaches its boundary: after the wait nothing is
    # freed, and the table asked for is room no more.
    monkeypatch.setattr(th, "_WAIT_S", 0.3)
    model, t, stop = _holding_thread(TABLE)
    try:
        assert th.reclaim_held_tables(TABLE) == 0
        assert th.reclaimable_bytes() == 0
    finally:
        stop.set()
        t.join(5)


def test_two_holders_workers_never_wait_on_each_other(monkeypatch):
    # This thread holds 10 GB and asks for 30: its own table drops
    # inline, the other worker's is asked and not waited on, so only the
    # 10 GB count, and it drops at that worker's next boundary.
    other = _Worker(monkeypatch, 20 * GB)
    drops: list = []
    mine = _own(monkeypatch, 10 * GB, drops)  # noqa: F841
    monkeypatch.setattr(th, "_WAIT_S", 30.0)
    try:
        assert th.reclaim_held_tables(30 * GB) == 10 * GB
        until = time.monotonic() + 5
        while len(drops) < 2 and time.monotonic() < until:
            time.sleep(0.002)
        assert drops == [threading.get_ident(), other.thread.ident]
    finally:
        other.stop()


def test_a_drop_that_raises_keeps_the_worker_going(monkeypatch, caplog):
    # The drop raises at the worker's boundary: it is logged, the worker
    # steps on, nothing counts as freed, and the table is priced as a
    # weight.
    hy = _Worker(monkeypatch, TABLE)

    def drop(model):
        raise RuntimeError("drop failed")

    monkeypatch.setattr(tpr, "drop_held_tables", drop)
    try:
        assert th.reclaim_held_tables(TABLE) == 0
        assert th._HOLDERS == {} and th.reclaimable_bytes() == 0
        assert "dropping a held table failed" in caplog.text
        steps = hy.steps
        until = time.monotonic() + 5
        while hy.steps <= steps and time.monotonic() < until:
            time.sleep(0.002)
        assert hy.thread.is_alive() and hy.steps > steps
    finally:
        hy.stop()


class _Made:
    """What a drop's prep made: its threads, fd and maps, until closed."""

    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def test_a_prep_that_ends_as_its_holder_leaves_is_closed(monkeypatch):
    # The drop's prep is still making the maps when the holder's worker
    # ends. Its holder leaves while the prep stores what it made: the
    # prep finds the holder gone, or the leave finds the prep's work, and
    # either closes it.
    made = _Made()
    release = threading.Event()
    monkeypatch.setattr(tpr, "prepare_drop",
                        lambda m: (release.wait(5), made)[1])
    model, t, stop = _holding_thread(TABLE)
    (h,) = th._HOLDERS.values()

    class Leaving(threading.Event):
        def set(self):
            # The prep stores what it made while the holder leaves.
            release.set()
            h.prep[0].wait(0.5)
            super().set()

    h.done = Leaving()
    try:
        assert th.reclaim_held_tables(TABLE, wait=False) == 0
        stop.set()
        t.join(5)
        assert h.done.is_set() and h.prep[0].wait(5)
        assert made.closed
    finally:
        release.set()
        stop.set()
        t.join(5)


def test_a_prep_thread_that_does_not_start_delays_no_drop(monkeypatch):
    # The thread that makes the drop's maps cannot start: the ask goes
    # on, and the worker's next boundary drops the table at once, making
    # the maps itself.
    start = threading.Thread.start

    def failing(self):
        if self.name == "gmlx-table-drop-prep":
            raise RuntimeError("can't start new thread")
        return start(self)

    drops: list = []
    go, stop, t = _owing_holder(monkeypatch, TABLE, drops)
    (h,) = th._HOLDERS.values()
    monkeypatch.setattr(threading.Thread, "start", failing)
    try:
        assert th.reclaim_held_tables(TABLE, wait=False) == 0
        # The drop waits for no maps: none are being made.
        assert h.prep is None or h.prep[0].is_set()
        go.set()
        assert h.done.wait(5) and drops == [t.ident]
    finally:
        go.set()
        stop.set()
        t.join(5)


def test_a_held_model_collected_inside_the_hold_lock_does_not_deadlock(
        monkeypatch):
    # A collection may run the hold's finalizer inside any section that
    # holds its lock, as a request's record of its tokens does: it takes
    # no lock, and the next call lets go of the holder.
    monkeypatch.setattr(th, "_LOCK", threading.Lock())
    box = [type("Model", (), {})()]
    th.hold(box[0], TABLE)
    (h,) = th._HOLDERS.values()

    def collect():
        with th._LOCK:
            box.clear()

    c = threading.Thread(target=collect, daemon=True)
    c.start()
    c.join(2)
    assert not c.is_alive()
    assert th.reclaimable_bytes() == 0
    assert th._HOLDERS == {} and h.done.is_set() and h.freed


def test_a_held_table_s_worker_says_once_that_it_gives_way(caplog):
    # A load that holds its tables says nothing until its serve worker
    # steps: from then on a reclaim can drop them, and the log says so,
    # once. Hy4-flash's build called its held engram table offloaded to
    # disk.
    model = type("Model", (), {})()
    line = ("[tables] the tables held in memory, 63.4 GB, are read from the "
            "file once another load or cache needs the room")
    seen = []

    def run():
        th.hold(model, 63_400_000_000)
        seen.append(caplog.text.count(line))
        for _ in range(3):
            th.at_step_boundary()
        th.worker_exited()

    with caplog.at_level("INFO", logger="gmlx.stream.table_hold"):
        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(5)
    assert not t.is_alive()
    assert seen == [0]
    assert caplog.text.count(line) == 1


def test_the_serve_worker_s_exit_lets_go_of_its_held_tables(monkeypatch):
    # The real generation worker's exit: the tables its load held are
    # room no more.
    import importlib

    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    rg = object.__new__(gen.ResponseGenerator)
    model = type("Model", (), {})()

    def run_impl():
        th.hold(model, TABLE)
        th.at_step_boundary()
        assert th.reclaimable_bytes() == TABLE

    rg._run_impl = run_impl
    t = threading.Thread(target=rg._run)
    t.start()
    t.join(10)
    assert th._HOLDERS == {} and th.reclaimable_bytes() == 0


def test_a_reclaim_wakes_the_idle_serve_worker_for_its_drop(monkeypatch):
    # The real serve loop: the holder replied and its worker waits for
    # the next request when a second model's load asks for the held
    # table. The ask wakes the worker, which drops the table at once:
    # the load does not wait out the worker's wait, here longer than
    # any reclaim waits.
    import importlib

    from test_generation_loop import _request, _response_generator, _stop

    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    rg = _response_generator(monkeypatch)
    model = type("Model", (), {})()
    drops: list = []

    def drop(m):
        drops.append(threading.get_ident())
        th.released(m)
        return TABLE

    monkeypatch.setattr(tpr, "drop_held_tables", drop)
    monkeypatch.setattr(th, "_WAIT_S", 5.0)
    rg._initialize_model = lambda: th.hold(model, TABLE)
    collect = rg._collect_pending_requests
    rg._collect_pending_requests = lambda **kw: collect(
        **{**kw, "idle_timeout": 600.0})
    thread = threading.Thread(target=rg._run_impl, daemon=True)
    thread.start()
    try:
        _request(rg, gen.GenerationArguments(max_tokens=1))
        assert th.reclaimable_bytes() == TABLE
        assert th.reclaim_held_tables(TABLE) == TABLE
        assert drops == [thread.ident]
    finally:
        _stop(rg, thread)


def test_a_ready_worker_s_held_table_is_room_a_reclaim_drops(monkeypatch):
    # The real serve loop: the pool prices the table as room once the
    # model is ready, so from then on a reclaim drops it, before the
    # worker's first wait for a request ends, here longer than any
    # reclaim waits.
    import importlib

    from test_generation_loop import _response_generator, _stop

    importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    rg = _response_generator(monkeypatch)
    model = type("Model", (), {})()
    drops: list = []

    def drop(m):
        drops.append(threading.get_ident())
        th.released(m)
        return TABLE

    monkeypatch.setattr(tpr, "drop_held_tables", drop)
    monkeypatch.setattr(th, "_WAIT_S", 5.0)
    rg._initialize_model = lambda: th.hold(model, TABLE)
    collect = rg._collect_pending_requests
    rg._collect_pending_requests = lambda **kw: collect(
        **{**kw, "idle_timeout": 600.0})
    thread = threading.Thread(target=rg._run_impl, daemon=True)
    thread.start()
    try:
        assert rg._ready.wait(5)
        assert th.reclaimable_bytes() == TABLE
        assert th.reclaim_held_tables(TABLE) == TABLE
        assert drops == [thread.ident]
    finally:
        _stop(rg, thread)


def test_an_idle_worker_drops_its_table_before_a_held_store_runs(
        monkeypatch):
    # The real serve loop, idle with a prompt cache store held for its
    # grace: a reclaim's wake ends the wait, and the drop runs before the
    # store, which would keep the load that asked waiting.
    import importlib
    import sys
    import types

    from test_generation_loop import _response_generator, _stop

    importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    rg = _response_generator(monkeypatch)
    model = type("Model", (), {})()
    events: list = []
    stored, reclaimed = threading.Event(), threading.Event()

    def drop(m):
        events.append("drop")
        th.released(m)
        return TABLE

    def run_held_stores(when):
        # A store that lasts until the reclaim is back.
        events.append("store")
        events.append(reclaimed.wait(10))
        stored.set()

    monkeypatch.setattr(tpr, "drop_held_tables", drop)
    monkeypatch.setitem(sys.modules, "gmlx.spec.speculative",
                        types.SimpleNamespace(
                            has_held_stores=lambda: not stored.is_set(),
                            held_store_grace_s=lambda: 600.0,
                            run_held_stores=run_held_stores))
    monkeypatch.setattr(th, "_WAIT_S", 5.0)
    rg._initialize_model = lambda: th.hold(model, TABLE)
    thread = threading.Thread(target=rg._run_impl, daemon=True)
    thread.start()
    try:
        assert rg._ready.wait(5)
        assert th.reclaim_held_tables(TABLE) == TABLE
        reclaimed.set()
        assert stored.wait(5) and events == ["drop", "store", True]
    finally:
        reclaimed.set()
        _stop(rg, thread)


def test_a_reclaim_queues_no_wake_behind_a_full_batch(monkeypatch):
    # The real serve loop at max_num_seqs 1, its one request decoding:
    # the worker drops the table at its next step without a wake, which
    # would wait behind the full batch as a queued request.
    import importlib
    import types

    from test_generation_loop import _Batch, _response_generator, _stop

    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    finish = threading.Event()

    class _Decode(_Batch):
        def next(self, **kw):
            return [], [types.SimpleNamespace(
                uid=self.uid, token=7, token_logprob=None,
                finish_reason="stop" if finish.is_set() else None)]

    rg = _response_generator(monkeypatch)
    monkeypatch.setattr(gen, "BatchGenerator", _Decode)
    monkeypatch.setattr(gen, "get_max_num_seqs", lambda: 1)
    del rg._step
    rg._stream_text = lambda info, tok, finish: ""
    model = type("Model", (), {})()

    def drop(m):
        th.released(m)
        return TABLE

    monkeypatch.setattr(tpr, "drop_held_tables", drop)
    monkeypatch.setattr(th, "_WAIT_S", 5.0)
    rg._initialize_model = lambda: th.hold(model, TABLE)
    thread = threading.Thread(target=rg._run_impl, daemon=True)
    thread.start()
    try:
        rq: queue.Queue = queue.Queue()
        rg.requests.put(gen.QueuedGenerationRequest(
            rqueue=rq, raw_inputs={"input_ids": None, "audio_clips": []},
            prompt_tokens=2, args=gen.GenerationArguments(max_tokens=10**6)))
        assert isinstance(rq.get(timeout=5), gen.GenerationContext)
        assert rq.get(timeout=5).token == 7
        assert th.reclaim_held_tables(TABLE) == TABLE
        assert rg.requests.qsize() == 0
        finish.set()
        while rq.get(timeout=5) is not None:
            pass
    finally:
        _stop(rg, thread)


def test_the_serve_worker_keeps_the_tokens_a_held_table_served(monkeypatch):
    # The real serve loop: a request decodes with the table held, then a
    # load asks for the table. The drop is handed the request's tokens,
    # the history its first row hashes first, less the last token, which
    # no step reads; the idle worker reads their rows into the row cache:
    # a load that read the table from the file from the start read them
    # there as it decoded.
    import importlib
    import types

    import gmlx.stream.table_stream as ts
    from test_generation_loop import _Batch, _response_generator, _stop

    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")

    class _Decode(_Batch):
        def insert(self, prompts, **kw):
            uid = super().insert(prompts, **kw)[0]
            self.out = [(uid, 7, None), (uid, 8, "stop")]
            return [uid]

        def next(self, **kw):
            uid, tok, finish = self.out.pop(0)
            return [], [types.SimpleNamespace(
                uid=uid, token=tok, token_logprob=None,
                finish_reason=finish)]

    rg = _response_generator(monkeypatch)
    monkeypatch.setattr(gen, "BatchGenerator", _Decode)
    del rg._step
    rg._stream_text = lambda info, tok, finish: ""
    model = type("Model", (), {})()
    replayed: list = []
    handed = threading.Event()

    def drop(m):
        th.released(m)
        return TABLE

    def replay(m, records):
        replayed.append([r.tolist() for r in records])
        handed.set()
        return iter(())

    monkeypatch.setattr(tpr, "drop_held_tables", drop)
    monkeypatch.setattr(ts, "replay_table_rows", replay)
    # Rows hash two tokens of history; 0 fills a short prompt's.
    rg._initialize_model = lambda: th.hold(model, TABLE, record=(2, 0))
    thread = threading.Thread(target=rg._run_impl, daemon=True)
    thread.start()
    try:
        rq: queue.Queue = queue.Queue()
        rg.requests.put(gen.QueuedGenerationRequest(
            rqueue=rq, raw_inputs={"input_ids": None, "audio_clips": []},
            prompt_tokens=2, args=gen.GenerationArguments(max_tokens=2)))
        assert isinstance(rq.get(timeout=5), gen.GenerationContext)
        assert [rq.get(timeout=5).token for _ in range(2)] == [7, 8]
        assert rq.get(timeout=5) is None
        assert th.reclaim_held_tables(TABLE) == TABLE
        # The worker hands the records over after the reclaim goes on.
        assert handed.wait(5)
        # The prompt is [1, 2]; no step reads the last token, 8.
        assert replayed == [[[0, 1, 2, 7]]]
    finally:
        _stop(rg, thread)


def test_a_dropped_table_s_rows_are_read_once_no_load_runs(monkeypatch):
    # The idle worker reads a dropped table's rows into the row cache
    # only while no model load runs: those reads would slow the load that
    # had the table dropped. A load that starts stops them until it ends.
    monkeypatch.setattr(th, "_LOADS", 0)
    me = threading.get_ident()
    reads: list = []
    load = th.loading()

    def replay(start_at):
        for i in range(3):
            reads.append(i)
            if i == start_at:
                load.__enter__()
            yield

    th._REPLAYS[me] = replay(None)
    with th.loading():
        th.at_step_boundary(idle=True)
        assert reads == [] and me in th._REPLAYS
    th.at_step_boundary(idle=True)
    assert reads == [0, 1, 2] and th._REPLAYS == {}
    reads.clear()
    th._REPLAYS[me] = replay(0)
    th.at_step_boundary(idle=True)
    assert reads == [0] and me in th._REPLAYS
    load.__exit__(None, None, None)
    th.at_step_boundary(idle=True)
    assert reads == [0, 1, 2] and th._REPLAYS == {}


def test_a_pool_build_and_the_reclaim_before_it_run_as_a_load(monkeypatch):
    # The reclaim that drops the table for a build and the build itself
    # run as a load (``table_hold.loading``): the dropped table's rows
    # wait for both.
    monkeypatch.setattr(th, "_LOADS", 0)
    pool, _, _ = _pool(monkeypatch, 256, {HY: 163, OTHER: 100})
    seen: list = []
    stock = pool._stock_get

    def stock_get(*a, **k):
        seen.append(("build", th._LOADS))
        return stock(*a, **k)

    reclaim = pool._reclaim_tables

    def reclaim_tables(incoming):
        seen.append(("reclaim", th._LOADS))
        return reclaim(incoming)

    monkeypatch.setattr(pool, "_stock_get", stock_get)
    monkeypatch.setattr(pool, "_reclaim_tables", reclaim_tables)
    pool.release(pool.acquire(OTHER, None, "auto"))
    assert seen == [("reclaim", 1), ("build", 1)] and th._LOADS == 0


def test_an_acquire_that_finds_the_entry_built_drops_no_table(monkeypatch):
    # A second cold acquire of Hy4-flash, queued behind the first build,
    # finds the entry built: no table is dropped for it.
    pool, torn, _ = _pool(monkeypatch, 256, {HY: 163, OTHER: 100})
    pool.release(pool.acquire(HY, None, "auto"))
    hy = _Worker(monkeypatch, TABLE)
    (key, entry), = pool._entries.items()
    del pool._entries[key]
    price = pool._price

    def priced(*a, **k):
        # The first build lands while this acquire waits for its turn.
        pool._entries[key] = entry
        return price(*a, **k)

    monkeypatch.setattr(pool, "_price", priced)
    try:
        assert pool.acquire(HY, None, "auto") is entry
        assert hy.drops == [] and torn == []
    finally:
        hy.stop()


# A table whose drop did not run is room no more: the callers that asked
# for it go on without it, as main would.


def test_a_load_whose_table_drop_did_not_run_is_deferred(monkeypatch):
    monkeypatch.setattr(th, "_WAIT_S", 0.3)
    _gate(monkeypatch, 50)
    model, t, stop = _holding_thread(TABLE)
    try:
        with pytest.raises(cap.LoadDeferred, match="lookup table"):
            cap.preload_gate(80 * GB, "large")
    finally:
        stop.set()
        t.join(5)


def test_a_pool_load_does_not_wait_for_the_drop_it_asked_for(monkeypatch):
    # Qwen4's holder is inside a long prefill, and its next step
    # boundary, where the drop runs, is up to a chunk away. On main the
    # table is read from the file and the load starts at once: the pool
    # asks for the drop and goes on, and the build's memory checks wait
    # for it only when they are short.
    pool, torn, _ = _pool(monkeypatch, 256, {HY: 163, OTHER: 100})
    pool.release(pool.acquire(HY, None, "auto"))
    model, t, stop = _holding_thread(TABLE, early=True)
    waited = blocked_waits(th._HOLDERS[id(model)].done)
    try:
        pool.release(pool.acquire(OTHER, None, "auto"))
        assert waited == []
        assert _resident(pool) == {HY, OTHER} and torn == []
        assert th.dropping() == TABLE and th.reclaimable_bytes() == 0
    finally:
        stop.set()
        t.join(5)


def test_a_pool_load_whose_hy4_flash_drop_did_not_run_is_deferred(
        monkeypatch):
    # Hy4-flash's worker does not reach its boundary while the load
    # waits: the table stays in memory, and the load is deferred, as on
    # main.
    monkeypatch.setattr(th, "_WAIT_S", 0.3)
    pool, torn, _ = _pool(monkeypatch, 256, {HY: 163, OTHER: 100})
    pool.release(pool.acquire(HY, None, "auto"))
    model, t, stop = _holding_thread(TABLE)
    try:
        with pytest.raises(cap.LoadDeferred, match="lookup table"):
            pool.acquire(OTHER, None, "auto")
        assert _resident(pool) == {HY} and torn == []
    finally:
        stop.set()
        t.join(5)


def test_a_pool_load_whose_table_drop_failed_is_deferred(monkeypatch):
    # The drop failed between the pool's read and its ask: the table
    # stays in memory, and the load the footprints admitted with its room
    # waits.
    pool, torn, _ = _pool(monkeypatch, 256, {HY: 163, OTHER: 100})
    pool.release(pool.acquire(HY, None, "auto"))
    model, t, stop = _holding_thread(TABLE)
    ask = th.reclaim_held_tables

    def failed(need, wait=True, **k):
        for h in list(th._HOLDERS.values()):
            th._leave(h, False)
        return ask(need, wait, **k)

    monkeypatch.setattr(th, "reclaim_held_tables", failed)
    try:
        with pytest.raises(cap.LoadDeferred, match="lookup table"):
            pool.acquire(OTHER, None, "auto")
        assert _resident(pool) == {HY} and torn == []
    finally:
        stop.set()
        t.join(5)


def _failing_holder(monkeypatch, pool, path):
    """``path``'s resident entry holding a 63 GB table, one a load that
    cannot hold it reads from the file (``early``), on a worker that
    steps once, then, at ``go``, reaches its next boundary, where the
    drop a reclaim asked for raises. Returns (model, go, stepped, stop,
    thread)."""
    import types

    def drop(model):
        raise OSError("injected: the table does not map again")

    monkeypatch.setattr(tpr, "drop_held_tables", drop)
    model = type("Model", (), {})()
    entry = pool.acquire(path, None, "auto")
    entry.response_generator = types.SimpleNamespace(model=model)
    pool.release(entry)
    ready, go, stepped, stop = (threading.Event() for _ in range(4))

    def run():
        th.hold(model, TABLE, early=True)
        th.at_step_boundary()
        ready.set()
        go.wait(10)
        th.at_step_boundary()
        stepped.set()
        stop.wait(10)
        th.worker_exited()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert ready.wait(5)
    return model, go, stepped, stop, t


def test_a_failed_drop_a_load_went_on_without_evicts_for_it_at_once(
        monkeypatch):
    # The load asks for the held table and goes on with its room, not
    # waiting for the drop. The drop then fails on the holder's worker:
    # the table stays in memory, a weight, and the pool evicts for it at
    # once, as a load over its budget does, with no other load to judge.
    pool, torn, _ = _pool(monkeypatch, 256, {HY: 163, OTHER: 100})
    model, go, stepped, stop, t = _failing_holder(monkeypatch, pool, HY)
    try:
        pool.release(pool.acquire(OTHER, None, "auto"))
        assert _resident(pool) == {HY, OTHER} and torn == []
        assert th.dropping() == TABLE
        go.set()
        assert stepped.wait(5)
        assert th.failed_bytes(model) == TABLE
        pool._refit.join(5)
        assert torn == [HY] and _resident(pool) == {OTHER}
        assert pool.stats()["resident_bytes"] == 100 * GB
    finally:
        go.set()
        stop.set()
        t.join(5)


def test_a_failed_drop_beside_busy_models_counts_for_the_next_load(
        monkeypatch):
    # Both models are in use when the drop fails: neither is taken, and
    # the pool counts the table as a weight, so the next load evicts for
    # it.
    pool, torn, _ = _pool(monkeypatch, 256, {HY: 163, OTHER: 100,
                                             "/models/third.gguf": 50})
    model, go, stepped, stop, t = _failing_holder(monkeypatch, pool, HY)
    try:
        hy = pool.acquire(HY, None, "auto")
        other = pool.acquire(OTHER, None, "auto")
        go.set()
        assert stepped.wait(5)
        pool._refit.join(5)
        assert torn == [] and _resident(pool) == {HY, OTHER}
        assert pool.stats()["resident_bytes"] == 263 * GB
        pool.release(hy)
        pool.release(other)
        pool.release(pool.acquire("/models/third.gguf", None, "auto"))
        assert torn == [HY]
    finally:
        go.set()
        stop.set()
        t.join(5)


def test_a_failed_drop_s_refit_asks_the_other_held_tables_first(
        monkeypatch):
    # Budget 256 GB: Hy4-flash 100 GB with a 63 GB table, B 30 GB holding
    # 40 GB, and a 50 GB load, which asks for the 63 GB table. That drop
    # fails: 243 GB of weights and B's 40 GB table are 283 GB. The refit
    # counts B's table and asks for it, which brings the pool under its
    # budget, so no model is evicted.
    b_path = "/models/b.gguf"
    pool, torn, _ = _pool(monkeypatch, 256, {HY: 163, b_path: 30,
                                             OTHER: 50})
    hy_model, go, stepped, stop, t = _failing_holder(monkeypatch, pool, HY)
    pool.release(pool.acquire(b_path, None, "auto"))
    b_model, bt, bstop = _holding_thread(40 * GB)

    def drop(model):
        if model is hy_model:
            raise OSError("injected: the table does not map again")
        th.released(model)
        return 40 * GB

    monkeypatch.setattr(tpr, "drop_held_tables", drop)
    try:
        pool.release(pool.acquire(OTHER, None, "auto"))
        assert th.dropping() == TABLE
        go.set()
        assert stepped.wait(5)
        assert th.failed_bytes(hy_model) == TABLE
        pool._refit.join(5)
        assert pool._resident_bytes() == 243 * GB
        assert th.dropping() == 40 * GB and th.reclaimable_bytes() == 0
        assert torn == [] and _resident(pool) == {HY, b_path, OTHER}
    finally:
        go.set()
        stop.set()
        t.join(5)
        bstop.set()
        bt.join(5)


def test_a_lora_turn_whose_table_drop_did_not_run_does_not_book_its_room(
        monkeypatch):
    from test_lora_turn import image, turn
    from test_lora_turn import make_pool as lora_pool

    from gmlx.serve.residency_types import LoraRefused

    monkeypatch.setattr(th, "_WAIT_S", 0.3)
    pool = lora_pool(monkeypatch, 10)
    x = image(pool, "x", 4, busy=True)
    model, t, stop = _holding_thread(3 * GB)
    try:
        # The busy image model has nothing to shed: the turn is refused.
        with pytest.raises(LoraRefused):
            turn(pool, x, 4 * GB)
        assert x.lora.pending == 0
    finally:
        stop.set()
        t.join(5)


def test_a_tick_whose_table_drop_did_not_run_reads_the_band_as_main(
        request, monkeypatch):
    # The headroom counts a held 63 GB table as room, and reads green with
    # it. The memory without it is yellow: the tick asks for the drop, and
    # reads the asked table as room for as long as a reclaim would wait
    # for it. The worker does not reach its boundary in that time, and the
    # tick after it reads its band without the table, as main does.
    import gmlx.serve.governor as gov

    box = request.getfixturevalue("rig")
    # The hold's clock, which the test moves past the wait.
    late = [0.0]
    monkeypatch.setattr(th, "time", types.SimpleNamespace(
        monotonic=lambda: time.monotonic() + late[0]))
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda margin: (
        box["head"] + th.reclaimable_bytes() - margin * box["ws"],
        box["ws"]))

    def band():
        gen = FakeGen(rows=2, rate=8e9)
        gov._state(gen).obs_delta_ema = 1e9
        gov._governor_tick(gen)
        return gov._state(gen).band

    main = band()
    assert main == gov.YELLOW
    model, t, stop = _holding_thread(TABLE)
    try:
        assert band() == gov.GREEN
        assert th._HOLDERS[id(model)].asked
        late[0] = th._WAIT_S + 1
        assert band() == main
    finally:
        stop.set()
        t.join(5)


def test_with_no_table_the_throttle_limit_holds_while_other_weights_move(
        request, monkeypatch):
    # No table is held. The throttle arms in yellow beside 20 GB of
    # another model's streamed bytes; that model unloads, and the limit
    # stays the one set at the arm, as on main.
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.serve.governor as gov

    box = request.getfixturevalue("rig")
    streamed = {"bytes": 20e9}
    monkeypatch.setattr(mem_ceiling, "streamed_tracked_bytes",
                        lambda: streamed["bytes"])
    gen = FakeGen(rows=2, rate=8e9)
    gov._state(gen).obs_delta_ema = 1e9
    gov._governor_tick(gen)
    assert gov._state(gen).band == gov.YELLOW
    armed = box["mem_limit"]
    streamed["bytes"] = 0.0
    gov._governor_tick(gen)
    assert gov._state(gen).band == gov.YELLOW
    assert box["mem_limit"] == armed


def _dropped_before_the_ask(monkeypatch, hy):
    """The holder's own worker drops its table (its prompt cache or its
    governor asked) after a caller read it as room and before the
    caller's ask."""
    ask = th.reclaim_held_tables

    def racing(need, wait=True, **k):
        th.released(hy.model)
        return ask(need, wait, **k)

    monkeypatch.setattr(th, "reclaim_held_tables", racing)


def test_a_load_whose_table_dropped_before_its_ask_is_not_deferred(
        monkeypatch):
    # 50 GB free and the 63 GB table dropped between the gate's read and
    # its ask: 113 GB are free, and an 80 GB load books.
    _gate(monkeypatch, 50)
    hy = _Worker(monkeypatch, TABLE)
    _dropped_before_the_ask(monkeypatch, hy)
    try:
        cap.preload_gate(80 * GB, "large")
    finally:
        hy.stop()


def test_a_pool_load_whose_table_dropped_before_its_ask_loads(monkeypatch):
    pool, torn, _ = _pool(monkeypatch, 256, {HY: 163, OTHER: 100})
    pool.release(pool.acquire(HY, None, "auto"))
    hy = _Worker(monkeypatch, TABLE)
    _dropped_before_the_ask(monkeypatch, hy)
    try:
        pool.release(pool.acquire(OTHER, None, "auto"))
        assert _resident(pool) == {HY, OTHER} and torn == []
    finally:
        hy.stop()


def test_a_lora_turn_whose_table_dropped_before_its_ask_books(monkeypatch):
    # The 3 GB table left before the turn's ask: a 4 GB LoRA books, as in
    # the room the table freed, and nothing is shed or evicted.
    from test_lora_turn import image, turn
    from test_lora_turn import make_pool as lora_pool

    pool = lora_pool(monkeypatch, 10)
    x = image(pool, "x", 4, busy=True)
    hy = _Worker(monkeypatch, 3 * GB)
    _dropped_before_the_ask(monkeypatch, hy)
    try:
        turn(pool, x, 4 * GB)
        assert pool.released == [] and x.lora.pending == 4 * GB
    finally:
        hy.stop()


def test_a_join_whose_table_drop_did_not_run_is_not_admitted(monkeypatch):
    # 10 GB free beside a 63 GB table: the shortfall's cover asks for the
    # table and its worker does not reach a boundary. The headroom read
    # before the ask counts the table still in memory, and a 40 GB join
    # waits.
    import gmlx.serve.admit_gate as ag
    from test_admit_gate import FakeGen as AdmitGen

    monkeypatch.setattr(th, "_WAIT_S", 0.3)
    monkeypatch.setattr(_mem_policy, "project_admission", lambda gen, cands: (
        40 * GB, 10 * GB + th.reclaimable_bytes(), "kv"))
    monkeypatch.setattr(ag, "_evict_shortfall", lambda *a: (
        th.reclaim_held_tables(th.reclaimable_bytes(), wait=False),
        False)[1])
    model, t, stop = _holding_thread(TABLE)
    try:
        assert ag._should_decline(AdmitGen(rows=1)) is True
    finally:
        stop.set()
        t.join(5)


def test_a_reclaim_asks_past_a_table_another_reclaim_asked_for(monkeypatch):
    # Two workers hold a table each and neither reaches a boundary. One
    # reclaim asked for the older table; the next one asks for the newer,
    # since the older is room no more and drops for the first.
    monkeypatch.setattr(th, "_WAIT_S", 0.3)
    older, t1, stop1 = _holding_thread(TABLE)
    newer, t2, stop2 = _holding_thread(TABLE)
    a, b = th._HOLDERS[id(older)], th._HOLDERS[id(newer)]
    try:
        r, done = _reclaim_in_thread(TABLE)
        assert a.asked and not b.asked
        assert th.reclaim_held_tables(TABLE) == 0
        assert b.asked
        r.join()
    finally:
        stop1.set()
        stop2.set()
        t1.join()
        t2.join()


def test_a_reclaim_asks_for_qwen4_s_table_before_an_older_one():
    # Hy4-flash's table is the older hold and Qwen4's the newer. A reclaim
    # either covers, as the governor's or the prompt cache's, asks for
    # Qwen4's, which a load that cannot hold it reads from the file.
    hy, t1, stop1 = _holding_thread(TABLE)
    q4, t2, stop2 = _holding_thread(20 * GB, early=True)
    try:
        assert th.reclaim_held_tables(10 * GB, wait=False) == 0
        assert th._HOLDERS[id(q4)].asked and not th._HOLDERS[id(hy)].asked
    finally:
        stop1.set()
        stop2.set()
        t1.join(5)
        t2.join(5)


def test_a_join_counts_a_table_whose_first_step_falls_in_its_projection(
        monkeypatch):
    # The holder's worker takes its first step while the gate projects the
    # join: the headroom counts its 63 GB table as room beside 10 GB free.
    # The drop does not run, and a 40 GB join waits.
    import gmlx.serve.admit_gate as ag
    from test_admit_gate import FakeGen as AdmitGen

    monkeypatch.setattr(th, "_WAIT_S", 0.3)
    model = type("Model", (), {})()
    go, stepped, stop = (threading.Event(), threading.Event(),
                         threading.Event())

    def run():
        th.hold(model, TABLE)
        go.wait()
        th.at_step_boundary()
        stepped.set()
        stop.wait()

    t = threading.Thread(target=run, daemon=True)
    t.start()

    def project(gen, cands):
        # The hook: the worker's first step lands between the gate's
        # table read and this one.
        go.set()
        assert stepped.wait(5)
        return 40 * GB, 10 * GB + th.reclaimable_bytes(), "kv"

    monkeypatch.setattr(_mem_policy, "project_admission", project)
    monkeypatch.setattr(ag, "_evict_shortfall", lambda *a: False)
    try:
        assert ag._should_decline(AdmitGen(rows=1)) is True
    finally:
        go.set()
        stop.set()
        t.join()


def test_a_join_does_not_wait_on_a_drop_another_reclaim_asked_for(
        monkeypatch):
    # The gate reads the 63 GB table as room; another reclaim asks for it
    # before the gate's own ask. The gate does not wait on that drop: a
    # 40 GB join beside 10 GB free waits for a later tick, the holder's
    # worker not reaching its boundary meanwhile. Once it drops the
    # table, the read credits it, and the join fits.
    import gmlx.serve.admit_gate as ag

    model = type("Model", (), {})()
    ready, kick, stop = (threading.Event(), threading.Event(),
                         threading.Event())
    monkeypatch.setattr(tpr, "drop_held_tables",
                        lambda m: (th.released(m), TABLE)[1])

    def run():
        th.hold(model, TABLE)
        th.at_step_boundary()
        ready.set()
        kick.wait()
        th.at_step_boundary()
        stop.wait()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert ready.wait(5)
    h = th._HOLDERS[id(model)]
    try:
        tables = th.Held()
        other, _ = _reclaim_in_thread(TABLE)
        assert h.asked and not h.done.is_set()
        fits, took = _quick(ag._fits_with_tables, 40 * GB, 10 * GB + TABLE,
                            tables)
        assert fits is False and took < 1.0 and not h.done.is_set()
        kick.set()
        other.join()
        assert ag._fits_with_tables(40 * GB, 10 * GB + TABLE, tables)
    finally:
        kick.set()
        stop.set()
        t.join()


def test_a_join_counts_the_tables_of_both_reads_around_its_projection(
        monkeypatch):
    # The gate reads table A. In its projection B takes its first step,
    # the headroom counts A and B as room beside 10 GB free, and another
    # reclaim drops A. The room is 73 GB, and an 80 GB join waits: B's
    # table was never dropped.
    import gmlx.serve.admit_gate as ag
    from test_admit_gate import FakeGen as AdmitGen

    monkeypatch.setattr(th, "_WAIT_S", 0.3)
    a = _Worker(monkeypatch, TABLE)
    b_model = type("Model", (), {})()
    go, stepped, stop_b = (threading.Event(), threading.Event(),
                           threading.Event())

    def run_b():
        th.hold(b_model, TABLE)
        go.wait()
        th.at_step_boundary()
        stepped.set()
        stop_b.wait()

    tb = threading.Thread(target=run_b, daemon=True)
    tb.start()

    def project(gen, cands):
        go.set()
        assert stepped.wait(5)
        head = 10 * GB + th.reclaimable_bytes()
        assert th.reclaim_held_tables(TABLE) == TABLE
        return 80 * GB, head, "kv"

    monkeypatch.setattr(_mem_policy, "project_admission", project)
    monkeypatch.setattr(ag, "_evict_shortfall", lambda *a: False)
    try:
        assert ag._should_decline(AdmitGen(rows=1)) is True
        assert len(a.drops) == 1
    finally:
        go.set()
        stop_b.set()
        tb.join()
        a.stop()


def test_the_prompt_cache_reads_free_ram_after_a_drop_another_reclaim_asked(
        monkeypatch):
    # The prompt cache reads the 63 GB table as room beside 10 GB free,
    # and another reclaim asks for the table and has it dropped before
    # this one's ask. The drop freed the memory: the free-RAM reading is
    # taken again, and 20 GB of room evicts no block, as on main.
    import gmlx.cache.apc_manager as am
    from gmlx._vendor.mlx_vlm import apc
    from gmlx.cache.apc_manager import GmlxAPCManager

    ram = {"free": 10 * GB}
    monkeypatch.setattr(am, "_invalidate_free_ram",
                        lambda: ram.__setitem__("free", 10 * GB + TABLE))
    evicted: list = []

    def stock_make_room(self, n, retain_bytes=0):
        short = n - self._memory_headroom()
        if short > 0:
            evicted.append(short)
        return True

    monkeypatch.setattr(apc.APCManager, "_make_room", stock_make_room)
    mgr = object.__new__(GmlxAPCManager)
    mgr.memory_reserve_bytes = 0
    hy = _Worker(monkeypatch, TABLE)
    other: list = []

    def headroom():
        # The hook: the other reclaim asks, and the drop runs, between
        # this call's table read and its own reclaim.
        if not other:
            other.append(_reclaim_in_thread(TABLE)[0])
            other[0].join()
        return int(ram["free"] + th.reclaimable_bytes())

    monkeypatch.setattr(mgr, "_memory_headroom", headroom)
    try:
        assert mgr._make_room(20 * GB)
        other[0].join()
        assert len(hy.drops) == 1 and evicted == []
    finally:
        hy.stop()


@pytest.mark.parametrize("after_a_beat", [False, True])
def test_a_load_s_table_drop_adds_no_keepalive_lapse(monkeypatch,
                                                     after_a_beat):
    """Qwen4 replies, and a second model's load comes at once, before the
    residency keep-alive's first beat: on main, where Qwen4's table is
    read from the file, its gate waits out no lapse. Here the load has the
    held table dropped first, on the holder's worker, and the drop runs
    past a beat's interval; the worker's next
    idle pass, as in the serve loop, comes before the gate. The gate waits
    out no lapse all the same. A load that comes after a beat waits out
    that beat's lapse, as on main, and no later."""
    import types

    import gmlx.serve.residency_keepalive as rk

    clock = {"now": 100.0}
    monkeypatch.setattr(rk, "time", types.SimpleNamespace(
        monotonic=lambda: clock["now"]))
    beats: list = []
    monkeypatch.setattr(rk, "_beat", lambda: beats.append(clock["now"]))
    monkeypatch.setattr(rk, "_pressure", lambda: False)
    monkeypatch.setattr(rk, "_squeeze", lambda: "")
    monkeypatch.setattr(rk, "_last_beat", None)
    monkeypatch.setattr(rk, "_yielded", False)
    monkeypatch.delenv("GMLX_RESIDENCY_KEEPALIVE_S", raising=False)
    _gate(monkeypatch, 150)
    pool, torn, _ = _pool(monkeypatch, 256, {HY: 163, OTHER: 100})
    pool.release(pool.acquire(HY, None, "auto"))
    model = type("Model", (), {})()
    dropped, ticked, stop = (threading.Event(), threading.Event(),
                             threading.Event())

    def drop(m):
        clock["now"] += 1.5
        dropped.set()
        th.released(m)
        return TABLE

    monkeypatch.setattr(tpr, "drop_held_tables", drop)

    def worker():
        th.hold(model, TABLE, early=True)
        while not stop.is_set():
            # The serve loop: the request wait's idle pass, then the
            # step boundary.
            rk.idle_tick()
            if dropped.is_set():
                ticked.set()
            th.at_step_boundary()
            time.sleep(0.002)

    waits: list = []
    real = rk.yield_for_load

    def yield_for_load():
        assert ticked.wait(5)
        at = clock["now"]
        waits.append((at, real(sleep=lambda s: None)))

    monkeypatch.setattr(rk, "yield_for_load", yield_for_load)
    # The reply's last step.
    rk.note_active()
    t = threading.Thread(target=worker, daemon=True)
    t.start()
    try:
        until = time.monotonic() + 5
        while not th.reclaimable_bytes():
            assert time.monotonic() < until
            time.sleep(0.002)
        if after_a_beat:
            clock["now"] = 101.0
            while not beats:
                assert time.monotonic() < until
                time.sleep(0.002)
            clock["now"] = 101.2
        pool.release(pool.acquire(OTHER, None, "auto"))
    finally:
        stop.set()
        t.join(5)
    assert _resident(pool) == {HY, OTHER} and torn == []
    assert dropped.is_set() and len(waits) == 1
    at, waited = waits[0]
    if after_a_beat:
        assert beats == [101.0]
        assert at + waited == pytest.approx(101.0 + rk._LAPSE_S)
    else:
        assert beats == [] and waited == 0


def test_a_load_reads_the_hold_rule_s_header_once(monkeypatch, tmp_path):
    """A load prices its tables several times: the pool, the build and
    its checks. The hold rule reads Qwen4's header once a version of the
    file, and that of a model whose arch holds nothing once too, so a
    load beside a held table reads no more headers than on main. A file
    written again is read again."""
    import numpy as np

    import gmlx.device as device
    import gmlx.load.headerscan as hs
    from gmlx.load.discovery import text_tensor_bytes

    path, table = _qwen4_gguf(tmp_path)
    other = str(tmp_path / "other.gguf")
    gguf = pytest.importorskip("gguf")
    w = gguf.GGUFWriter(other, "gemma4")
    w.add_tensor("token_embd.weight", np.zeros((64, 64), np.float32),
                 raw_dtype=gguf.GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    whole = text_tensor_bytes(path)
    monkeypatch.setattr(device, "stream_budget_bytes", lambda: whole)
    monkeypatch.setattr(cap, "_HOLD_HEADERS", {}, raising=False)
    reads: list = []
    real = hs.scan_gguf

    def scan(p, *a, **k):
        reads.append(p)
        return real(p, *a, **k)

    monkeypatch.setattr(hs, "scan_gguf", scan)
    assert cap.gathered_hold_bytes(path) == table
    assert cap.gathered_hold_bytes(other) == 0
    first = len(reads)
    assert first
    for _ in range(3):
        assert cap.gathered_hold_bytes(path) == table
        assert cap.gathered_hold_bytes(other) == 0
    assert len(reads) == first
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1000))
    assert cap.gathered_hold_bytes(path) == table
    assert len(reads) > first


def test_a_header_read_that_finds_no_figure_is_read_again(monkeypatch,
                                                           tmp_path):
    # A read of the header that finds no table bytes, here a scan that
    # failed, is not kept for that version of the file: the next load
    # reads it again and holds the table.
    import gmlx.device as device
    from gmlx.load.discovery import text_tensor_bytes

    path, table = _qwen4_gguf(tmp_path)
    whole = text_tensor_bytes(path)
    monkeypatch.setattr(device, "stream_budget_bytes", lambda: whole)
    monkeypatch.setattr(cap, "_HOLD_HEADERS", {}, raising=False)
    real = cap.streamed_table_bytes
    reads: list = []

    def scan(p):
        reads.append(p)
        return real(p) if len(reads) > 1 else 0

    monkeypatch.setattr(cap, "streamed_table_bytes", scan)
    assert cap.gathered_hold_bytes(path) == 0
    assert cap.gathered_hold_bytes(path) == table


def _parses(monkeypatch):
    """The header parses of each file from now on, by path. A read that
    stops at its first key (``scan_gguf(kv_until=...)``) is none."""
    import gmlx.load.headerscan as hs

    parses: list = []
    real = hs._scan

    def scan(buf, path, size, tensors, limit, until=None, **kw):
        if until is None:
            parses.append(path)
        return real(buf, path, size, tensors, limit, until, **kw)

    monkeypatch.setattr(hs, "_scan", scan)
    return parses


def test_the_hold_rule_parses_each_header_once(monkeypatch, tmp_path):
    # The arch, the table bytes, the text bytes and the table ranges of
    # the hold rule come from one parse of the header: the first load of
    # Qwen4 in a serve reads it once where main reads it not at all.
    path, table = _qwen4_gguf(tmp_path)
    monkeypatch.setattr(cap, "_HOLD_HEADERS", {}, raising=False)
    parses = _parses(monkeypatch)
    arch, tables, text, ranges = cap._hold_header(path)
    assert (arch, tables) == ("qwen4exp", table) and text and ranges
    assert parses == [path]
    assert cap._hold_header(path)[:2] == (arch, tables) and parses == [path]


def test_the_hold_rule_parses_no_header_of_an_arch_that_holds_none(
        monkeypatch, tmp_path):
    # Each model's first load asks the hold rule. One whose arch holds no
    # per-layer table reads its arch alone, and parses no header for it.
    import numpy as np

    gguf = pytest.importorskip("gguf")
    path = str(tmp_path / "gemma.gguf")
    w = gguf.GGUFWriter(path, "gemma4")
    w.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(5000)])
    w.add_tensor("token_embd.weight", np.zeros((64, 64), np.float32),
                 raw_dtype=gguf.GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    monkeypatch.setattr(cap, "_HOLD_HEADERS", {}, raising=False)
    parses = _parses(monkeypatch)
    assert cap._hold_header(path) == (None, 0, 0, ())
    assert parses == []


def test_a_declined_hold_says_so_without_a_header_read(monkeypatch,
                                                       tmp_path, caplog):
    # A build past the pool's budget with the table reads it from the
    # file and says so. The line reads the arch alone: no header is
    # parsed for it.
    from types import SimpleNamespace

    from gmlx.serve.residency_build import _ChatBuild

    path, table = _qwen4_gguf(tmp_path)
    monkeypatch.setattr(cap, "_HOLD_HEADERS", {}, raising=False)
    monkeypatch.setattr(cap, "gathered_hold_bytes",
                        lambda p, *a, **k: table)
    cap._hold_header(path)
    parses = _parses(monkeypatch)
    build = SimpleNamespace(_budget=table, _building=0,
                            _resident_bytes=lambda: 0)
    with caplog.at_level("INFO", logger="gmlx.serve.residency"):
        assert not _ChatBuild._holds_tables(build, path, 1, None)
    assert "per-layer embedding table" in caplog.text
    assert "pass the" in caplog.text and parses == []


def test_a_serve_reads_the_hold_rule_s_headers_at_its_start(monkeypatch,
                                                           tmp_path):
    # The configured models' hold figures are read in the background at
    # the start, so the first load of Qwen4 reads no header for them.
    from types import SimpleNamespace

    import gmlx.serve.server as server

    path, table = _qwen4_gguf(tmp_path)
    monkeypatch.setattr(cap, "_HOLD_HEADERS", {}, raising=False)
    cfg = SimpleNamespace(models={"q4": SimpleNamespace(path=path)},
                          model_dirs=[])
    server._read_hold_headers(cfg)
    until = time.monotonic() + 10
    while not cap._HOLD_HEADERS and time.monotonic() < until:
        time.sleep(0.01)
    parses = _parses(monkeypatch)
    assert cap._hold_header(path)[1] == table and parses == []
