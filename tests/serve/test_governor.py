"""Memory tick policy: kernel floor, cache reclaim, ceiling, and client bridge."""

from __future__ import annotations

import queue
import types

import mlx.core as mx
import pytest

import gmlx.memory.ceiling as mem_ceiling
import gmlx.memory.policy as gov
import gmlx.memory.reclaim as _mem_reclaim
import gmlx.serve.tick_guard as tg
from gmlx.serve.patches.row_failed import RowShedError

# The kernel reader the rig scripts, kept to run against memory.kernel.
_READERS = (gov._kernel_unwired,)


class FakeGB:
    def __init__(self, uids, num_tokens):
        self.uids = list(uids)
        self._all_uids = list(uids)
        self._num_tokens = list(num_tokens)

    def __len__(self):
        return len(self.uids)


class FakeGen:
    def __init__(self, rows=2, rate=1e6, live=8e9):
        uids = list(range(rows))
        self._generation_batch = FakeGB(uids, [4] * rows)
        self._unprocessed_sequences = []
        self._prompt_batch = None
        self._kq_admit_kv_rates = {"layers.0.k": {"rate": rate,
                                                  "window": None}}
        self._kq_admit_live_bytes = live
        self._kq_admit_n_caches = 2
        self.prefill_step_size = 2048
        self.completion_batch_size = 8
        self.prefill_batch_size = 1
        self._prompt_time_counter = 0.0
        self.removed = []

    def remove(self, uid):
        self.removed.append(uid)
        if uid in self._generation_batch.uids:
            self._generation_batch.uids.remove(uid)
            return True
        return False


@pytest.fixture
def rig(monkeypatch):
    """Deterministic counters: headroom/ws/active/peak/kernel all scripted."""
    monkeypatch.delenv("GMLX_GOVERNOR", raising=False)
    box = {"head": 100e9, "ws": 120e9, "active": 20e9, "peak": 20e9,
           "mem_limits": [], "cache_limits": []}
    monkeypatch.setattr(mem_ceiling, "macos_headroom_bytes",
                        lambda: box["head"])
    monkeypatch.setattr(mem_ceiling, "macos_gpu_limit_bytes",
                        lambda: box["ws"])
    monkeypatch.setattr(mem_ceiling, "working_set_bytes",
                        lambda: box["ws"])
    monkeypatch.setattr(mem_ceiling, "wired_limit_mb",
                        lambda: int(box["ws"] / (1 << 20)))
    monkeypatch.setattr(mx, "device_info", lambda *a, **k: {
        "max_recommended_working_set_size": box["ws"],
        "memory_size": box["ws"] / 0.875})
    monkeypatch.setattr(mx, "get_active_memory", lambda: box["active"])
    monkeypatch.setattr(mx, "get_peak_memory", lambda: box["peak"])
    monkeypatch.setattr(mx, "reset_peak_memory", lambda: None)
    monkeypatch.setattr(mx, "clear_cache", lambda: None)
    box["mem_limit"], box["cache_limit"] = 0, 7_000_000_000

    def _setter(name):
        def set_limit(v):
            box[f"{name}s"].append(v)
            prev, box[name] = box[name], v
            return prev
        return set_limit

    monkeypatch.setattr(mx, "set_memory_limit", _setter("mem_limit"))
    monkeypatch.setattr(mx, "set_cache_limit", _setter("cache_limit"))
    monkeypatch.setattr(mx, "get_memory_limit", lambda: box["mem_limit"])
    monkeypatch.setattr(_mem_reclaim, "_maybe_register_apc", lambda gen: None)
    monkeypatch.setattr(_mem_reclaim, "_maybe_register_snaps", lambda: None)
    monkeypatch.setattr(_mem_reclaim, "_REG", {})
    monkeypatch.setattr(_mem_reclaim, "_PARTICIPANTS", {})
    box["kernel"] = 40e9
    monkeypatch.setattr(gov, "_kernel_unwired", lambda: box["kernel"])
    monkeypatch.setenv("GMLX_GOV_KERNEL_FLOOR_GB", "8")
    for name in ("_UNTRACKED_WEIGHTS", "_UNTRACKED_OWNERS",
                 "_STREAMED_TRACKED", "_STREAMED_CAP", "_BUILD_CREDIT"):
        monkeypatch.setattr(mem_ceiling, name, {})
    monkeypatch.setattr(mem_ceiling, "untracked_weight_bytes", lambda: 50e9)
    tg._INJECT_FIRED.clear()
    gov.reset_pressure_state()
    _mem_reclaim.reset_reclaim_stats()
    orig_stats = dict(gov._STATS)
    for k in gov._STATS:
        if isinstance(gov._STATS[k], int):
            gov._STATS[k] = 0
    gov._STATS["band"] = "green"
    gov._STATS["last_action"] = None
    try:
        yield box
    finally:
        gov._STATS.clear()
        gov._STATS.update(orig_stats)
        gov._STATS["band"] = "green"
        gov.reset_pressure_state()


def test_green_when_headroom_flat(rig):
    gen = FakeGen(rows=2, rate=1e6)
    st = gov._state(gen)
    for _ in range(4):
        gov._governor_tick(gen)
    assert st.band == gov.GREEN
    assert rig["mem_limits"] == []


def test_kernel_floor_default_is_4gb(rig, monkeypatch):
    # Default floor is min(4 GB, 10% of RAM): 24 GB laptops must not
    # inherit a floor a sixth of their RAM. The rig pins the env to 8;
    # drop it to see the shipped default at two box sizes.
    monkeypatch.delenv("GMLX_GOV_KERNEL_FLOOR_GB", raising=False)
    monkeypatch.setattr(mx, "device_info", lambda: {"memory_size": 128e9})
    assert gov._kernel_floor_bytes() == 4e9
    monkeypatch.setattr(mx, "device_info", lambda: {"memory_size": 24e9})
    assert gov._kernel_floor_bytes() == 2.4e9


class _Closing:
    """A criteria with a forced close in flight while ``on`` is True."""

    def __init__(self, on=True):
        self.on = on

    def closing(self):
        return self.on


def test_red_and_the_tick_guard_take_a_row_in_a_close(rig, monkeypatch):
    monkeypatch.setattr(tg, "_row_failed_callbacks", [])
    gen = FakeGen(rows=2, rate=2e9, live=30e9)
    st = gov._state(gen)
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, _Closing())
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, _Closing())
    assert gov._fail_largest(gen, st, "test")
    assert gen.removed == [0]

    gen = FakeGen(rows=2, rate=2e9, live=30e9)
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, _Closing())
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, _Closing())
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    monkeypatch.setattr("gmlx.eval_guard.drain_for", lambda site: None)
    tg_st.fail_streak = 1
    tg._contain(gen, tg_st, RuntimeError("[metal::malloc] test"))
    assert gen.removed == [0]


def test_kill_switch(monkeypatch):
    monkeypatch.setenv("GMLX_GOVERNOR", "0")
    assert gov.install_governor() is False
    gen = FakeGen()
    res = gov.check_step(gen, next_step_need=0.0)
    assert res["ok"] is True


def test_row_failed_bridge_delivers_and_closes(monkeypatch):
    from gmlx._vendor.mlx_vlm.server import generation as gen_mod
    from gmlx.serve.patches.row_failed import install_row_failed_bridge

    install_row_failed_bridge()
    stepped = []
    orig = gen_mod.ResponseGenerator._step

    def fake_inner(self, batch_gen, active, gen_kwargs=None):
        stepped.append(True)
        for fn in tg._row_failed_callbacks:
            fn(5, {"prompt_len": 8, "delivered": 3, "error": "pressure"})

    monkeypatch.setattr(gen_mod.ResponseGenerator, "_step", fake_inner)
    delattr_installed = getattr(orig, "_kq_gguf_row_failed_bridge", False)
    assert delattr_installed
    install_row_failed_bridge()

    rq = queue.Queue()
    active = {5: {"rqueue": rq}, 6: {"rqueue": queue.Queue()}}
    gen_mod.ResponseGenerator._step(object(), None, active)
    assert stepped == [True]
    err = rq.get_nowait()
    assert isinstance(err, RowShedError) and err.uid == 5
    assert "3 tokens" in str(err) and "retryable" in str(err)
    assert rq.get_nowait() is None
    assert 5 not in active and 6 in active


def test_keepalive_sse_translates_shed_error():
    import asyncio
    import json

    from gmlx.serve.patches.request_flow import _keepalive_sse

    async def body():
        yield "data: x\n\n"
        raise RowShedError(7, {"prompt_len": 4, "delivered": 2,
                               "error": "pressure"})

    async def run():
        return [c async for c in _keepalive_sse(body(), None)]

    chunks = asyncio.run(run())
    assert chunks[0] == "data: x\n\n"
    payload = json.loads(chunks[1][len("data: "):])
    assert payload["finish_reason"] == "shed"
    assert payload["error"]["type"] == "server_overloaded_shed"
    assert payload["error"]["delivered"] == 2
    assert chunks[2] == "data: [DONE]\n\n"


def test_keepalive_sse_upgrades_swallowed_shed_chunk():
    import asyncio
    import json

    from gmlx.serve.patches.request_flow import _keepalive_sse

    err = RowShedError(7, {"prompt_len": 4, "delivered": 2,
                           "error": "pressure"})

    async def body():
        yield "data: x\n\n"
        yield f"data: {json.dumps({'error': str(err)})}\n\n"
        yield "data: [DONE]\n\n"

    async def run():
        return [c async for c in _keepalive_sse(body(), None)]

    chunks = asyncio.run(run())
    payload = json.loads(chunks[1][len("data: "):])
    assert payload["finish_reason"] == "shed"
    assert payload["error"]["type"] == "server_overloaded_shed"
    assert chunks[2] == "data: [DONE]\n\n" and len(chunks) == 3


def test_keepalive_sse_other_errors_still_raise():
    import asyncio

    from gmlx.serve.patches.request_flow import _keepalive_sse

    async def body():
        yield "a"
        raise RuntimeError("boom")

    async def run():
        out = []
        async for c in _keepalive_sse(body(), None):
            out.append(c)

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(run())


def test_apc_governor_bytes_and_evict():
    from gmlx._vendor.mlx_vlm import apc as _apc
    from gmlx.cache.apc_manager import GmlxAPCManager

    mgr = GmlxAPCManager(num_blocks=4, block_size=4)
    for i, ref in ((0, 1), (1, 0)):
        b = mgr.pool[i]
        b.set_kv([mx.zeros((1, 1, 4, 8))], [mx.zeros((1, 1, 4, 8))])
        b.block_hash = 1000 + i
        mgr.hash_table[1000 + i] = b
        b.ref_cnt = ref
        if ref:
            mgr._free_remove(b)
    per_block = 2 * 4 * 8 * 4
    entry_cache = types.SimpleNamespace(nbytes=64)
    mgr._exact_cache[1] = _apc.APCExactCacheEntry(
        token_ids=(1,), extra_hash=0, prompt_cache=[entry_cache])
    assert mgr.governor_bytes() == 2 * per_block + 64

    freed = mgr.governor_evict(1.0)
    assert freed == per_block + 64
    assert mgr.pool[1].kv_handle() is None
    assert 1001 not in mgr.hash_table
    assert mgr.pool[0].kv_handle() is not None
    assert len(mgr._exact_cache) == 0


# ---------------------------------------------------------------- kernel floor

def test_kernel_floor_collapsing_reclaims_and_pauses_newest(rig, monkeypatch):
    # MLX-side headroom is ample and kernel unwired collapses below 25% of
    # floor: must reclaim everything and pause the newest row (never failing
    # while >1 row is running).
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append((uid, info))])
    evicted = []
    _mem_reclaim.register_cache("apc", lambda: 30e9,
                                lambda f: (evicted.append(f), 30e9)[1])
    gen = FakeGen(rows=2, rate=1e6, live=8e9)
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, None)
    rig["kernel"] = 0.5e9          # below 25% of the rig's 8 GB floor
    gov._governor_tick(gen)
    st = gov._state(gen)
    assert st.band == gov.RED
    assert evicted == [1.0]
    assert failed == []
    assert tg.is_paused(1)
    assert gov._STATS["kernel_floor_actions_total"] == 1
    assert gov._STATS["kernel_unwired_bytes"] == int(0.5e9)


def test_kernel_floor_stable_breach_holds_no_shed(rig, monkeypatch):
    # Stable sub-floor observes only after the first reclaim: no shed, no
    # red band, admissions keep flowing.
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append((uid, info))])
    gen = FakeGen(rows=1, rate=1e6, live=8e9)
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    evicted = []
    _mem_reclaim.register_cache("apc", lambda: 0,
                                lambda f: (evicted.append(f), 0)[1])
    for kernel in (7.9e9, 7.5e9, 7.2e9, 7.4e9):
        rig["kernel"] = kernel
        gov._governor_tick(gen)
    st = gov._state(gen)
    assert failed == []
    assert st.band != gov.RED
    assert gov._STATS["last_action"] == "kernel floor stable; no shed"
    assert gov._STATS["kernel_floor_actions_total"] == 1
    assert evicted == [1.0]


def test_kernel_floor_collapse_trend_sheds(rig, monkeypatch):
    # Sub-floor dropping >1 GB/tick on a solo row escalates to red + fail.
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append((uid, info))])
    gen = FakeGen(rows=1, rate=1e6, live=8e9)
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    rig["kernel"] = 7.5e9
    gov._governor_tick(gen)
    assert failed == []
    rig["kernel"] = 6.0e9
    gov._governor_tick(gen)
    st = gov._state(gen)
    assert st.band == gov.RED
    assert failed and "collapsing" in failed[0][1]["error"]


def test_kernel_floor_trend_resets_above_floor(rig, monkeypatch):
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append((uid, info))])
    gen = FakeGen(rows=1, rate=1e6, live=8e9)
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    rig["kernel"] = 7.9e9
    gov._governor_tick(gen)
    rig["kernel"] = 30e9
    gov._governor_tick(gen)
    st = gov._state(gen)
    st.kernel_sampled_tick = st.tick_no - 16
    rig["kernel"] = 6.5e9
    gov._governor_tick(gen)
    assert failed == []


def test_kernel_floor_first_sample_transient_holds(rig, monkeypatch):
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append((uid, info))])
    gen = FakeGen(rows=1, rate=1e6, live=8e9)
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    rig["kernel"] = 3.64e9
    gov._governor_tick(gen)
    assert failed == []
    rig["kernel"] = 4.13e9
    gov._governor_tick(gen)
    st = gov._state(gen)
    assert failed == []
    assert st.band != gov.RED


def test_kernel_floor_sustained_half_floor_sheds(rig, monkeypatch):
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append((uid, info))])
    gen = FakeGen(rows=1, rate=1e6, live=8e9)
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    rig["kernel"] = 3.6e9
    gov._governor_tick(gen)
    assert failed == []
    rig["kernel"] = 3.5e9
    gov._governor_tick(gen)
    st = gov._state(gen)
    assert st.band == gov.RED
    assert failed and "collapsing" in failed[0][1]["error"]


def test_kernel_floor_reclaim_alone_can_clear(rig, monkeypatch):
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append((uid, info))])
    samples = iter([2e9, 20e9])
    monkeypatch.setattr(gov, "_kernel_unwired", lambda: next(samples))
    gen = FakeGen(rows=2)
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    gov._governor_tick(gen)
    assert gov._state(gen).band == gov.ORANGE
    assert failed == []
    assert "kernel floor reclaim" in gov._STATS["last_action"]
    # Non-collapsing recovered kernel-floor reclaim reports ready (not orange)
    # in governor_stats so readiness() and capacity_plan() agree.
    assert gov.readiness_pressure() == (False, "kernel_floor")
    assert gov.governor_stats()["band"] == "yellow"


def test_kernel_floor_first_dip_reclaims_the_deficit(rig, monkeypatch):
    # 50 MB under the floor must not walk a registered arena to its floor:
    # the first sub-floor sample reclaims deficit + half a floor.
    evicted = []
    _mem_reclaim.register_cache("arena", lambda: 60e9,
                                lambda f: (evicted.append(f), f * 60e9)[1])
    samples = iter([7.95e9, 20e9])
    monkeypatch.setattr(gov, "_kernel_unwired", lambda: next(samples))
    gen = FakeGen(rows=2)
    gov._governor_tick(gen)
    assert len(evicted) == 1
    assert abs(evicted[0] - (0.05e9 + 4e9) / 60e9) < 1e-9
    assert "kernel floor reclaim" in gov._STATS["last_action"]


def test_kernel_floor_quarter_floor_reclaims_everything(rig, monkeypatch):
    evicted = []
    _mem_reclaim.register_cache("arena", lambda: 60e9,
                                lambda f: (evicted.append(f), f * 60e9)[1])
    samples = iter([1.5e9, 20e9])
    monkeypatch.setattr(gov, "_kernel_unwired", lambda: next(samples))
    gov._governor_tick(FakeGen(rows=2))
    assert evicted == [1.0]


@pytest.mark.parametrize("landed", [True, False], ids=["landed", "no landing"])
def test_the_kernel_floor_clears_a_landed_drop_before_it_reads(rig, monkeypatch,
                                                               landed):
    """A drop of peer bytes landed and its buffers sit in MLX's cache.
    The tick clears the cache before it reads, reads 11 GB, and the floor
    neither acts nor evicts. With no landing the read comes first."""
    monkeypatch.setattr(mem_ceiling, "cap_applies", lambda: False)
    monkeypatch.setattr(_mem_reclaim, "_dirty", False)
    clears: list = []

    def clear():
        clears.append(rig["kernel"])
        rig["kernel"] = 11e9
    monkeypatch.setattr(mx, "clear_cache", clear)
    evicted: list = []
    _mem_reclaim.register_cache("apc", lambda: 30e9,
                                lambda f: (evicted.append(f), 30e9)[1])
    rig["kernel"] = 5e9
    if landed:
        _mem_reclaim.note_landed()
    gov._governor_tick(FakeGen(rows=2))
    assert clears and clears[0] == 5e9
    assert gov._STATS["kernel_floor_actions_total"] == (0 if landed else 1)
    assert (evicted == []) == landed
    assert gov._STATS["kernel_unwired_bytes"] == int(11e9 if landed else 5e9)


def test_governor_stats_samples_the_kernel_live(monkeypatch):
    # /v1/metrics at idle must not show the last decode tick's sample.
    monkeypatch.setitem(gov._STATS, "kernel_unwired_bytes", int(2e9))
    monkeypatch.setattr(gov, "_ARMED_FLOOR", 4e9)
    monkeypatch.setattr(gov, "_kernel_unwired", lambda: 31e9)
    assert gov.governor_stats()["kernel_unwired_bytes"] == int(31e9)
    assert gov._STATS["kernel_unwired_bytes"] == int(2e9)
    monkeypatch.setattr(gov, "_ARMED_FLOOR", 0.0)
    assert gov.governor_stats()["kernel_unwired_bytes"] == int(2e9)


def test_kernel_floor_off_never_samples(rig, monkeypatch):
    monkeypatch.setenv("GMLX_GOV_KERNEL_FLOOR_GB", "0")
    calls = []
    monkeypatch.setattr(gov, "_kernel_unwired",
                        lambda: (calls.append(1), 0)[1])
    gen = FakeGen(rows=2)
    gov._governor_tick(gen)
    assert calls == []
    assert gov._state(gen).band == gov.GREEN
    assert gov._STATS["kernel_unwired_bytes"] is None


def test_kernel_floor_healthy_is_inert(rig):
    gen = FakeGen(rows=2)
    rig["kernel"] = 30e9
    gov._governor_tick(gen)
    assert gov._state(gen).band == gov.GREEN
    assert gov._STATS["kernel_floor_actions_total"] == 0


def test_kernel_floor_wins_over_no_rows(rig, monkeypatch):
    evicted = []
    _mem_reclaim.register_cache("apc", lambda: 30e9,
                                lambda f: (evicted.append(f), 1e9)[1])
    gen = FakeGen(rows=0)
    rig["kernel"] = 1e9
    gov._governor_tick(gen)
    assert gov._state(gen).band == gov.ORANGE
    assert evicted == [1.0]
    assert gov.readiness_pressure()[0] is True


def test_other_apps_memory_beside_a_model_leaves_its_caches_alone(
        rig, monkeypatch):
    from gmlx.memory import kernel as mem_kernel

    monkeypatch.setattr(gov, "_kernel_unwired", _READERS[0])
    monkeypatch.setattr(mem_kernel, "unwired_bytes", lambda: 48e9)
    monkeypatch.setattr(mem_kernel, "reclaimable_bytes", lambda: 1.2e9)
    evicted = []
    _mem_reclaim.register_cache("apc", lambda: 20e9,
                                lambda f: (evicted.append(f), 0)[1])
    gen = FakeGen(rows=2, rate=1e6)
    for _ in range(3):
        gov._governor_tick(gen)
    assert evicted == []
    assert gov._state(gen).band == gov.GREEN
    assert gov._STATS["kernel_floor_actions_total"] == 0


# ---------------------------------------------------------------- ceiling

def test_ceiling_reserve_binds_when_ws_is_close_to_ram(monkeypatch):
    monkeypatch.setattr(mx, "device_info", lambda: {
        "max_recommended_working_set_size": 130e9, "memory_size": 137e9})
    # Default reserve is 0 -> full macOS GPU limit binds (no 5% margin).
    mem_ceiling.set_server_reserve_gb(0.0)
    assert mem_ceiling.ceiling_bytes(130e9) == pytest.approx(130e9)
    # Explicit server.reserve_gb binds when RAM - reserve < GPU limit.
    mem_ceiling.set_server_reserve_gb(13.7)
    assert mem_ceiling.ceiling_bytes(130e9) == pytest.approx(123.3e9)
    mem_ceiling.set_server_reserve_gb(0.0)
    # Metal's own recommendation binds when it is lower than RAM - reserve.
    monkeypatch.setattr(mx, "device_info", lambda: {
        "max_recommended_working_set_size": 120e9, "memory_size": 137e9})
    assert mem_ceiling.ceiling_bytes(120e9) == pytest.approx(120e9)


def test_ceiling_under_wired_cap_subtracts_boot_outside_wired(monkeypatch):
    """Under the wired cap, outside_wired_bytes is subtracted from the RAM
    term; with no wired cap, outside_wired_bytes is not subtracted."""
    monkeypatch.setattr(mx, "device_info", lambda: {
        "max_recommended_working_set_size": 120e9, "memory_size": 137e9})
    monkeypatch.setattr(mem_ceiling, "_OUTSIDE_WIRED", 6e9)
    mem_ceiling.set_server_reserve_gb(40.0)
    try:
        monkeypatch.setattr(mem_ceiling, "_CAP", False)
        assert mem_ceiling.ceiling_bytes(120e9) == pytest.approx(97e9)
        monkeypatch.setattr(mem_ceiling, "_CAP", True)
        assert mem_ceiling.wired_cap_bytes(120e9) == pytest.approx(91e9)
    finally:
        mem_ceiling.set_server_reserve_gb(0.0)


class _FakeArena:
    """A decode feeder as reclaim sees it."""

    def __init__(self, box, nbytes):
        self.box = box
        self.nbytes = nbytes
        self.evicts = []

    def governor_bytes(self):
        return self.nbytes

    def governor_evict(self, fraction):
        freed = int(self.nbytes * fraction)
        self.evicts.append(fraction)
        self.nbytes -= freed
        self.box["head"] += freed
        return freed


def test_dead_arena_entry_is_replaced(rig, monkeypatch):
    gen = FakeGen(rows=2)
    arena = _FakeArena(rig, 50e9)
    gen.model = types.SimpleNamespace(_kq_decode_feeder=arena)
    monkeypatch.setattr(_mem_reclaim, "_arena_name", lambda f: "arena:fixed")
    _mem_reclaim.register_cache("arena:fixed", lambda: 0, lambda f: 0)
    _mem_reclaim._ARENA_REFS.pop("arena:fixed", None)
    _mem_reclaim._maybe_register_arena(gen)
    assert _mem_reclaim._REG["arena:fixed"][0]() == arena.governor_bytes()
    assert _mem_reclaim._ARENA_REFS["arena:fixed"]() is arena
    _mem_reclaim.unregister_arena(arena)
    assert "arena:fixed" not in _mem_reclaim._REG
    assert "arena:fixed" not in _mem_reclaim._ARENA_REFS


@pytest.fixture
def spec_engine(monkeypatch):
    import gmlx.spec.engine as eng

    monkeypatch.setattr(_mem_reclaim, "_REG", {})
    monkeypatch.setattr(_mem_reclaim, "_PARTICIPANTS", {})
    monkeypatch.setattr(_mem_reclaim, "_SPEC_PREFIX_REFS", {})
    monkeypatch.setattr(eng, "_SPEC_APC_DISABLED", False)
    monkeypatch.delenv("GMLX_SPEC_APC_ENTRIES", raising=False)
    monkeypatch.delenv("GMLX_SPEC_APC_BUDGET_MB", raising=False)
    return eng


def _store(cache, start, nbytes):
    cache.store(mx.arange(start, start + 64)[None], [],
                mx.zeros((1, nbytes // 4), mx.float32))


def _held(cache, start) -> bool:
    return cache.lookup(mx.arange(start, start + 65)[None]) is not None


def test_the_drafters_prefix_layer_counts_with_reclaim_after_a_store(
        spec_engine):
    cache = spec_engine._get_spec_prefix_cache(types.SimpleNamespace())
    assert sum(b() for _, _, b, _ in _mem_reclaim.reclaimables("spec_prefix")) == 0
    _store(cache, 0, 4096)
    assert sum(b() for _, _, b, _ in _mem_reclaim.reclaimables("spec_prefix")) == 4096


def test_reclaim_step_d_evicts_the_prefix_layer_least_recently_used_first(
        spec_engine):
    cache = spec_engine._get_spec_prefix_cache(types.SimpleNamespace())
    for start in (0, 100, 200):
        _store(cache, start, 4096)
    assert _held(cache, 0)
    freed, _ = _mem_reclaim.run_step_d(3072)
    assert freed == 4096
    assert not _held(cache, 100)
    assert _held(cache, 0) and _held(cache, 200)
    freed, _ = _mem_reclaim.run_step_d(1 << 30)
    assert freed == 8192
    assert len(cache) == 0


def test_a_teardown_inside_step_d_leaves_the_other_caches(monkeypatch):
    """Another model's teardown can unregister its caches while Step d runs.
    Step d skips the removed entry and still evicts the rest."""
    monkeypatch.setattr(_mem_reclaim, "_REG", {})
    monkeypatch.setattr(_mem_reclaim, "_PARTICIPANTS", {})

    def teardown_lands(result):
        _mem_reclaim.unregister_cache("apc:b")
        return result

    _mem_reclaim.register_cache("apc:a", lambda: teardown_lands(1000),
                                lambda f: teardown_lands(500))
    _mem_reclaim.register_cache("apc:b", lambda: 2000, lambda f: 2000)
    _mem_reclaim.register_cache("apc:c", lambda: 4000, lambda f: 4000)
    freed, _ = _mem_reclaim.run_step_d(5000)
    assert freed == 4500
    assert list(_mem_reclaim._REG) == ["apc:a", "apc:c"]


def test_kernel_floor_reads_every_16_ticks_above_the_floor(rig, monkeypatch):
    reads = []
    monkeypatch.setattr(gov, "_kernel_unwired",
                        lambda: (reads.append(1), rig["kernel"])[1])
    gen = FakeGen(rows=2)
    for _ in range(33):
        gov._governor_tick(gen)
    assert len(reads) == 3
    assert gov._STATS["kernel_unwired_bytes"] == int(rig["kernel"])


def test_kernel_floor_reads_every_tick_under_the_floor(rig, monkeypatch):
    reads = []
    monkeypatch.setattr(gov, "_kernel_unwired",
                        lambda: (reads.append(1), rig["kernel"])[1])
    gen = FakeGen(rows=2)
    gov._governor_tick(gen)
    assert len(reads) == 1
    st = gov._state(gen)
    st.kernel_sampled_tick = st.tick_no - 16
    rig["kernel"] = 7e9
    gov._governor_tick(gen)
    n = len(reads)
    assert n >= 2
    gov._governor_tick(gen)
    assert len(reads) > n
    n = len(reads)
    rig["kernel"] = 40e9
    gov._governor_tick(gen)
    assert len(reads) > n
    n = len(reads)
    for _ in range(15):
        gov._governor_tick(gen)
    assert len(reads) == n
    gov._governor_tick(gen)
    assert len(reads) == n + 1


def test_kernel_floor_reads_live_near_the_floor_and_under_a_prompt(
        rig, monkeypatch):
    reads = []
    monkeypatch.setattr(gov, "_kernel_unwired",
                        lambda: (reads.append(1), rig["kernel"])[1])
    gen = FakeGen(rows=2)
    rig["kernel"] = 15e9
    for _ in range(5):
        gov._governor_tick(gen)
    assert len(reads) == 5
    rig["kernel"] = 40e9
    gov._governor_tick(gen)
    n = len(reads)
    for _ in range(5):
        gov._governor_tick(gen)
    assert len(reads) == n
    gen._prompt_batch = object()
    for _ in range(3):
        gov._governor_tick(gen)
    assert len(reads) == n + 3
    gen._prompt_batch = None
    gen._unprocessed_sequences = [object()]
    gov._governor_tick(gen)
    assert len(reads) == n + 4
    gen._unprocessed_sequences = []
    gov._governor_tick(gen)
    assert len(reads) == n + 5
    gov._governor_tick(gen)
    assert len(reads) == n + 5
    gen._unprocessed_sequences = [object()]
    gen.completion_batch_size = len(gen._generation_batch)
    for _ in range(3):
        gov._governor_tick(gen)
    assert len(reads) == n + 5


def test_kernel_floor_retries_a_failed_read_next_tick(rig, monkeypatch):
    samples = iter([None, 40e9])
    monkeypatch.setattr(gov, "_kernel_unwired", lambda: next(samples))
    gen = FakeGen(rows=2)
    gov._governor_tick(gen)
    assert gen._kq_governor.kernel_last is None
    gov._governor_tick(gen)
    assert gen._kq_governor.kernel_last == 40e9
    gov._governor_tick(gen)
    assert gen._kq_governor.kernel_last == 40e9


def test_pending_deferred_clear_flushes_before_governor_leaves_green(
    rig, monkeypatch
):
    from gmlx.gen import deferred_clear

    held_cache = [4.5e9]
    evictions = []

    def clear_cache():
        rig["head"] += held_cache[0]
        rig["kernel"] += held_cache[0]
        held_cache[0] = 0.0

    monkeypatch.setattr(mx, "clear_cache", clear_cache)
    monkeypatch.setattr(mem_ceiling, "macos_headroom_bytes", lambda: rig["head"])
    _mem_reclaim.register_cache(
        "apc",
        bytes_fn=lambda: 4e9,
        evict_fn=lambda frac: evictions.append(frac) or 4e9,
    )

    gen = FakeGen(rows=2, rate=500e6, live=2e9)
    gen._kq_step_growth_bytes = 2e9
    # 1. Comfortable tick: pending deferred clear stays waiting.
    rig["head"] = 50e9
    monkeypatch.setattr(deferred_clear, "_pending", True)
    gov._governor_tick(gen)
    assert gen._kq_governor.band == gov.GREEN
    assert deferred_clear.pending() is True
    assert evictions == []

    # 2. Tight tick: flushes deferred_clear before Step a and stays GREEN.
    rig["head"] = 0.5e9
    held_cache[0] = 4.5e9
    gov._state(gen).step_growth_window.append(2e9)
    gen._kq_step_growth_bytes = 2e9
    monkeypatch.setattr(deferred_clear, "_pending", True)
    gov._governor_tick(gen)
    assert not deferred_clear.pending()
    assert gen._kq_governor.band == gov.GREEN
    assert evictions == []

    # 3. Kernel-floor dip caused by held scratch: flushes and stays GREEN.
    rig["head"] = 50e9
    rig["kernel"] = 6e9
    gen._kq_governor.kernel_last = None
    held_cache[0] = 4.5e9
    monkeypatch.setattr(deferred_clear, "_pending", True)
    gov._governor_tick(gen)
    assert not deferred_clear.pending()
    assert gen._kq_governor.band == gov.GREEN
    assert evictions == []
    assert gov._STATS["kernel_floor_actions_total"] == 0


class _Clock:
    """Shift ``time.perf_counter`` forward without sleeping."""

    def __init__(self):
        self.skip = 0.0

    def perf_counter(self):
        import time

        return time.perf_counter() + self.skip

    def __getattr__(self, name):
        import time

        return getattr(time, name)


def _refusing(gen, monkeypatch):
    """Make every try of ``gen``'s removals an allocator refusal."""
    import gmlx.eval_guard as eg

    monkeypatch.setattr(eg, "drain_for", lambda site: None)
    tries = []

    def _refuse(uid):
        tries.append(uid)
        raise RuntimeError("[metal::malloc] Attempting to allocate 1 bytes")

    monkeypatch.setattr(gen, "remove", _refuse)
    return tries


def test_the_kernel_floor_collapse_backs_off_only_its_failure(rig, monkeypatch):
    """When kernel-floor collapse tries to fail a solo row and removal is
    refused, subsequent collapses inside the 5 s back-off still reclaim
    caches and clear MLX's cache without retrying removal; after 5 s,
    removal is tried again."""
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    clock = _Clock()
    monkeypatch.setattr(gov, "time", clock)
    cleared = []
    monkeypatch.setattr(mx, "clear_cache", lambda: cleared.append(1))
    evicted = []
    _mem_reclaim.register_cache(
        "apc", lambda: 0, lambda f: (evicted.append(f), 0)[1]
    )
    gen = FakeGen(rows=1, rate=1e6, live=8e9)
    tg._state(gen).ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tries = _refusing(gen, monkeypatch)
    rig["kernel"] = 7.5e9
    gov._governor_tick(gen)
    rig["kernel"] = 6.0e9                   # collapsing: solo fail refused
    gov._governor_tick(gen)
    assert tries == [0] * tg._REMOVE_TRIES
    assert gov._STATS["last_action"] == "kernel floor fail refused"
    n_evict, n_clear = len(evicted), len(cleared)
    rig["kernel"] = 4.5e9                   # still collapsing, inside back-off
    gov._governor_tick(gen)
    assert tries == [0] * tg._REMOVE_TRIES
    assert gov._STATS["last_action"] == "kernel floor refusal backoff"
    assert len(evicted) == n_evict + 1 and len(cleared) > n_clear
    clock.skip = 6.0
    rig["kernel"] = 3.0e9
    gov._governor_tick(gen)
    assert tries == [0] * (2 * tg._REMOVE_TRIES)
    assert failed == []
    assert _mem_reclaim.reclaim_stats()["solo_failures_total"] == 0


def test_the_kernel_floor_collapse_caps_failures_per_minute(rig, monkeypatch):
    """Persistent sub-floor collapse fails at most _SHEDS_PER_MIN (4) solo
    requests per 60 s window, then allows another once the window rolls."""
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    clock = _Clock()
    monkeypatch.setattr(gov, "time", clock)
    gen = FakeGen(rows=1, rate=1e6, live=8e9)
    tg_st = tg._state(gen)
    rig["kernel"] = 0.9e9
    for uid in range(200):
        gen._generation_batch = FakeGB([uid], [4])
        tg_st.ledger = {uid: tg._Row([1] * 8, 64, {}, None, None)}
        gov._governor_tick(gen)
        clock.skip += 0.1
    assert len(failed) == gov._SHEDS_PER_MIN == 4
    assert _mem_reclaim.reclaim_stats()["solo_failures_total"] == 4
    assert gov._STATS["last_action"] == "kernel floor shed rate-limited"
    clock.skip += 61.0
    gen._generation_batch = FakeGB([999], [4])
    tg_st.ledger = {999: tg._Row([1] * 8, 64, {}, None, None)}
    gov._governor_tick(gen)
    assert len(failed) == 5
    assert _mem_reclaim.reclaim_stats()["solo_failures_total"] == 5
