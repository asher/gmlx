"""Governor band ladder: sampling, rungs, shed paths, client bridge."""

from gmlx.memory import policy as _mem_policy
from gmlx.memory import reclaim as _mem_reclaim
import queue
import time
import types

import pytest

import mlx.core as mx

import gmlx.serve.governor as gov
import gmlx.serve.tick_guard as tg
from gmlx.serve.patches.row_failed import RowShedError

# The kernel readers the rig scripts, kept to run against kernel_vm.
_READERS = (_mem_policy._kernel_unwired,)
# The headroom read the rig scripts, kept for the tests that price it.
_HEADROOM_AND_WS = _mem_policy._headroom_and_ws
# The decode snapshot rings' registrant, which the rig turns off.
_REGISTER_SNAPS = _mem_reclaim._maybe_register_snaps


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
    """Deterministic counters: headroom/ws/active/peak all scripted."""
    monkeypatch.delenv("GMLX_GOVERNOR", raising=False)
    box = {"head": 100e9, "ws": 120e9, "active": 20e9, "peak": 20e9,
           "mem_limits": [], "cache_limits": []}
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws",
                        lambda margin: (box["head"] - margin * box["ws"],
                                        box["ws"]))
    # The machine behind the scripted working set (a 128 GiB Mac with a
    # raised 120 GB wired limit, giving the 5% margin), so the ceiling reads
    # it and not the host.
    import gmlx.memory.ceiling as mem_ceiling

    monkeypatch.delenv("GMLX_GOV_MARGIN", raising=False)
    monkeypatch.setattr(mem_ceiling, "wired_limit_mb",
                        lambda: int(box["ws"] / (1 << 20)))
    monkeypatch.setattr(gov.mx, "device_info", lambda *a, **k: {
        "max_recommended_working_set_size": box["ws"],
        "memory_size": box["ws"] / 0.875})
    monkeypatch.setattr(gov.mx, "get_active_memory",
                        lambda: box["active"])
    monkeypatch.setattr(gov.mx, "get_peak_memory", lambda: box["peak"])
    monkeypatch.setattr(gov.mx, "reset_peak_memory", lambda: None)
    monkeypatch.setattr(gov.mx, "clear_cache", lambda: None)
    # The limits in force, 0 and 7 GB to start; each setter returns the one
    # it replaced, as MLX's do.
    box["mem_limit"], box["cache_limit"] = 0, 7_000_000_000

    def _setter(name):
        def set_limit(v):
            box[f"{name}s"].append(v)
            prev, box[name] = box[name], v
            return prev
        return set_limit

    monkeypatch.setattr(gov.mx, "set_memory_limit", _setter("mem_limit"))
    monkeypatch.setattr(gov.mx, "set_cache_limit", _setter("cache_limit"))
    monkeypatch.setattr(gov.mx, "get_memory_limit", lambda: box["mem_limit"])
    monkeypatch.setattr(_mem_policy, "_HOLDERS", [])
    monkeypatch.setattr(_mem_reclaim, "_maybe_register_apc", lambda gen: None)
    monkeypatch.setattr(_mem_reclaim, "_maybe_register_snaps", lambda: None)
    box["kernel"] = 40e9
    monkeypatch.setattr(_mem_policy, "_kernel_unwired", lambda: box["kernel"])
    monkeypatch.setenv("GMLX_GOV_KERNEL_FLOOR_GB", "8")
    monkeypatch.delenv("GMLX_GOV_RESERVE_GB", raising=False)
    monkeypatch.setattr(_mem_policy, "admit_reserve_bytes",
                        lambda ws, gen=None: 2e9)
    # An empty weight registry: a model another test loaded leaves its
    # streamed bytes there, and the throttle limit adds them.
    for name in ("_UNTRACKED_WEIGHTS", "_UNTRACKED_OWNERS",
                 "_STREAMED_TRACKED", "_STREAMED_CAP", "_BUILD_CREDIT"):
        monkeypatch.setattr(mem_ceiling, name, {})
    monkeypatch.setattr(mem_ceiling, "untracked_weight_bytes", lambda: 50e9)
    gov._REG.clear()
    gov._INJECT_FIRED.clear()
    tg._INJECT_FIRED.clear()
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


def test_green_when_headroom_flat(rig):
    gen = FakeGen(rows=2, rate=1e6)  # demand ~2 MB/tick vs ~94 GB head
    st = gov._state(gen)
    for _ in range(4):
        gov._governor_tick(gen)
    assert st.band == gov.GREEN
    assert rig["mem_limits"] == []


def test_oneshot_projection_does_not_collapse_ttc(rig):
    # a pending deep prompt batch projects tens of GB (one-time join
    # cost) against wide headroom and a tiny rate: the band stays
    # green and admissions are not held
    import time as _t
    gen = FakeGen(rows=2, rate=1e6)
    gen._unprocessed_sequences = [("u", None)]   # join pending
    gen._kq_admit_last_projection = (_t.perf_counter(), 25e9)
    st = gov._state(gen)
    for _ in range(6):
        gov._governor_tick(gen)
    assert st.band == gov.GREEN
    assert gov.admission_hold_reason(gen) is None
    assert gov._STATS["red_failures"] == 0
    assert gov._STATS["orange_evictions"] == 0


def test_static_box_never_sheds_sweep(rig):
    # arch-independence invariant: sweep the decision inputs across
    # the realistic space. With a static box (no measured growth), a
    # claimed rate or one-shot of any size may throttle but must
    # never shed; when headroom also covers the level terms, the band
    # never passes yellow.
    import itertools
    import gmlx.serve.memory as sm
    for head, rate, oneshot, live, rows in itertools.product(
            (8e9, 34e9, 94e9), (1e3, 1e9, 60e9), (0.0, 25e9, 60e9),
            (1e9, 30e9), (1, 8)):
        rig["head"] = head + 0.05 * 120e9
        gen = FakeGen(rows=rows, rate=rate, live=live)
        if oneshot:
            gen._unprocessed_sequences = [("u", None)]
            gen._kq_admit_last_projection = (time.perf_counter(), oneshot)
        st = gov._state(gen)
        tg_st = tg._state(gen)
        for u in range(rows):
            tg_st.ledger[u] = tg._Row([1] * 4, 64, {}, None, None)
        for _ in range(6):
            gov._governor_tick(gen)
        combo = f"head={head:g} rate={rate:g} oneshot={oneshot:g} "                 f"live={live:g} rows={rows}"
        assert gen.removed == [], combo
        assert gov._STATS["red_failures"] == 0, combo
        assert gov._STATS["orange_retires"] == 0, combo
        st_bytes = gov._shed_transient_bytes(gen, st)
        if head - oneshot > st_bytes + sm.admit_reserve_bytes(120e9, gen)                 + 4 * 64e6:
            assert st.band <= gov.YELLOW, combo
        gov._STATS["orange_evictions"] = 0


class _KV:
    """One layer's KV of a padded decode batch: ``rows`` rows of
    ``length`` slots, ``offset`` tokens deep."""

    def __init__(self, rows, length, offset):
        self.keys = mx.zeros((rows, 2, length, 8), dtype=mx.float16)
        self.values = mx.zeros((rows, 2, length, 8), dtype=mx.float16)
        self.offset = offset


def _land(gen, uids, depth):
    """Put a decode batch of ``uids`` at ``depth`` tokens, two layers, on
    ``gen``, and return the bytes its caches hold."""
    caches = [_KV(len(uids), depth + 128, depth) for _ in range(2)]
    gen._generation_batch = FakeGB(uids, [4] * len(uids))
    gen._generation_batch.prompt_cache = caches
    return sum(a.nbytes for c in caches for a in (c.keys, c.values))


def _shed(live, rows):
    # The extract of the largest row, at most twice the mean, then one
    # layer's filter gather, over the two layers.
    return 2.0 * live / rows + live / (rows * 2)


def test_a_row_joined_at_an_idle_server_prices_its_shed_at_the_first_tick(
        rig, monkeypatch):
    # The gate projects a join at an idle server before any row decodes,
    # and that walk zeroes the live bytes the last batch left. The first
    # tick after the row lands walks it, once, so orange prices the shed
    # from the row's own caches rather than 0 until another request.
    import gmlx.serve.memory as sm

    gen = FakeGen(rows=0, live=20e9)
    sm.update_kv_rates(gen)
    assert gen._kq_admit_live_bytes == 0.0
    live = _land(gen, [7], 1000)
    walks = []
    walk = _mem_policy.update_kv_rates
    monkeypatch.setattr(_mem_policy, "update_kv_rates",
                        lambda g, **kw: walks.append(1) or walk(g, **kw))
    st = gov._state(gen)
    for _ in range(3):
        gov._governor_tick(gen)
    assert gov._shed_transient_bytes(gen, st) == _shed(live, 1)
    assert walks == [1]


@pytest.mark.parametrize("before, after", [
    (([7], 80000), ([7, 8], 80000)),
    (([7, 8], 80000), ([8], 1000)),
    (([7], 1000), ([8], 80000)),
], ids=["join", "leave", "swap"])
def test_the_shed_follows_the_batch_through_a_join_or_a_leave(
        rig, before, after):
    # The gate walked the batch while a request waited. The first tick
    # after a second 80k row joins, after the 80k row leaves the 1k one,
    # or after a leave and a join in one step walks it again, so orange
    # prices the rows decoding now. The rates still fold only at the
    # gate's walks.
    import gmlx.serve.memory as sm

    gen = FakeGen(rows=0)
    _land(gen, *before)
    sm.update_kv_rates(gen)
    rates = gen._kq_admit_kv_rates
    live = _land(gen, *after)
    st = gov._state(gen)
    gov._governor_tick(gen)
    assert gov._shed_transient_bytes(gen, st) == _shed(live, len(after[0]))
    assert gen._kq_admit_kv_rates is rates


class _SpecGB(FakeGB):
    """A speculative batch: rows counted from ``_finished``. A finish or
    an injection moves its uids at once, and the round sheds or merges
    the cache rows at its end."""

    def __init__(self, uids):
        super().__init__(uids, [4] * len(uids))
        self._finished = [False] * len(uids)

    def refresh(self):
        self.uids = [u for u, done in zip(self._all_uids, self._finished)
                     if not done]


class _RowCaches:
    """A layer that holds one single-row cache per batch row."""

    holds_row_caches = True

    def __init__(self, rows):
        self.rows = rows


def _spec_caches(kind, rows, depth):
    if kind == "padded":
        return [_KV(rows, depth + 128, depth) for _ in range(2)]
    return [_RowCaches([_KV(1, depth + 128, depth) for _ in range(rows)])
            for _ in range(2)]


def _shed_rows(caches, keep):
    for c in caches:
        if isinstance(c, _RowCaches):
            c.rows = [c.rows[i] for i in keep]
        else:
            idx = mx.array(keep)
            c.keys, c.values = c.keys[idx], c.values[idx]


def _merge_row(caches, depth):
    for c in caches:
        if isinstance(c, _RowCaches):
            c.rows.append(_KV(1, depth + 128, depth))
        else:
            row = _KV(1, c.keys.shape[2], depth)
            c.keys = mx.concatenate([c.keys, row.keys])
            c.values = mx.concatenate([c.values, row.values])


@pytest.mark.parametrize("kind", ["padded", "row_caches"])
@pytest.mark.parametrize("change", ["leave", "join"])
def test_a_spec_batch_s_shed_follows_its_cache_through_the_round_end(
        rig, change, kind):
    # On the MTP batch a finish or an injection moves the uids at once,
    # and the round sheds or merges the cache rows at its end. The tick
    # after the uids move walks the cache as it is, and the tick after
    # the round's end walks it again, so orange prices the rows the
    # cache holds rather than the moment before the round caught up.
    import gmlx.serve.memory as sm

    gen = FakeGen(rows=0)
    batch = _SpecGB([7, 8] if change == "leave" else [7])
    batch.prompt_cache = _spec_caches(kind, len(batch.uids), 1000)
    gen._generation_batch = batch
    sm.update_kv_rates(gen)
    rates = gen._kq_admit_kv_rates
    st = gov._state(gen)

    def walked():
        # What a walk of the cache as it is now prices.
        fresh = FakeGen(rows=0)
        fresh._generation_batch = batch
        sm.update_kv_rates(fresh, fold=False)
        return gov._shed_transient_bytes(fresh, st)

    if change == "leave":
        batch._finished[1] = True
    else:
        batch._all_uids.append(9)
        batch._finished.append(False)
    batch.refresh()
    gov._governor_tick(gen)
    before = gov._shed_transient_bytes(gen, st)
    assert before == walked()
    if change == "leave":
        _shed_rows(batch.prompt_cache, [0])
    else:
        _merge_row(batch.prompt_cache, 1000)
    gov._governor_tick(gen)
    after = gov._shed_transient_bytes(gen, st)
    assert after == walked() and after != before
    gov._governor_tick(gen)
    assert gov._shed_transient_bytes(gen, st) == after
    assert gen._kq_admit_kv_rates is rates


def test_yellow_arms_throttle_and_restores(rig, monkeypatch):
    monkeypatch.setenv("GMLX_GOV_MIN_DWELL_S", "0")
    gen = FakeGen(rows=2, rate=1e6)
    st = gov._state(gen)
    # demand so high that ttc <= KY but orange threshold not crossed:
    # head 94e9, KY=16 -> rate*rows*1 >= 5.9e9 per tick
    gen._kq_admit_kv_rates["layers.0.k"]["rate"] = 3.0e9
    st.obs_delta_ema = 1e9      # measured growth corroborates the claim
    gov._governor_tick(gen)
    assert st.band == gov.YELLOW
    # armed: tracked budget + untracked weights, cache pool clamped to
    # the small throttle cap (2 GB default; zeroing it turned prefill
    # transients into fresh Metal allocations and pinned the band red)
    assert rig["mem_limits"] == [int(120e9 * 0.95 + 50e9)]
    assert rig["cache_limits"] == [int(2.0 * 1e9)]
    assert gov._STATS["yellow_entries"] == 1

    gen._kq_admit_kv_rates["layers.0.k"]["rate"] = 1e6
    for _ in range(int(gov._env_f("GMLX_GOV_DY", 8)) + 1):
        gov._governor_tick(gen)
    assert st.band == gov.GREEN
    assert rig["mem_limits"][-1] == 0          # restored to saved value
    assert rig["cache_limits"][-1] == 7_000_000_000


def test_throttle_cache_env_zero_disables_caching(rig, monkeypatch):
    # GMLX_GOV_THROTTLE_CACHE_GB=0 keeps the pre-fix behavior available:
    # the throttle zeroes the cache pool outright.
    monkeypatch.setenv("GMLX_GOV_MIN_DWELL_S", "0")
    monkeypatch.setenv("GMLX_GOV_THROTTLE_CACHE_GB", "0")
    gen = FakeGen(rows=2, rate=1e6)
    st = gov._state(gen)
    gen._kq_admit_kv_rates["layers.0.k"]["rate"] = 3.0e9
    st.obs_delta_ema = 1e9
    gov._governor_tick(gen)
    assert st.band == gov.YELLOW
    assert rig["cache_limits"] == [0]


def test_yellow_at_default_wired_limit_uses_zero_margin(rig, monkeypatch):
    import gmlx.memory.ceiling as mem_ceiling

    monkeypatch.setenv("GMLX_GOV_MIN_DWELL_S", "0")
    monkeypatch.setattr(mem_ceiling, "wired_limit_mb", lambda: 0)
    gen = FakeGen(rows=2, rate=3.0e9)
    st = gov._state(gen)
    st.obs_delta_ema = 1e9
    # Full 100 GB headroom (0% margin): 100 / 6 = 16.7 > KY=16 stays green.
    gov._governor_tick(gen)
    assert st.band == gov.GREEN
    # 100 / 6.4 = 15.6 <= KY=16 enters yellow and throttles at full ws + untracked.
    gen._kq_admit_kv_rates["layers.0.k"]["rate"] = 3.2e9
    gov._governor_tick(gen)
    assert st.band == gov.YELLOW
    assert rig["mem_limits"] == [int(120e9 + 50e9)]


def test_disarm_leaves_the_limits_a_later_owner_set(rig):
    """A model that loads while another's throttle is armed sets its own
    limits (expert streaming's allocator sets the memory and the cache
    limit). The throttle's disarm puts its saved limits back only over
    its own, so the later owner's stand."""
    from gmlx.memory import limits as mem_limits

    gen = FakeGen(rows=2)
    st = gov._state(gen)
    gov._arm_throttle(gen, st, 120e9, 0.05)
    gov.mx.set_memory_limit(300_000_000_000)
    mem_limits.hold("cache", "later", 5_000_000_000, "set", holder="later")
    gov._disarm_throttle(gen, st)
    assert (rig["mem_limit"], rig["cache_limit"]) == (300_000_000_000,
                                                      5_000_000_000)
    assert (st.saved_mem_limit, st.saved_cache_limit) == (None, None)
    assert gov._HOLDERS == []


@pytest.mark.parametrize("first", [0, 1])
def test_two_throttles_put_back_the_limits_the_first_found(rig, first):
    """Two models' throttles armed in turn, the second over the first's
    limits. The first to disarm leaves the limits in force, and the last
    puts back the ones the first throttle found, in either order."""
    gens = [FakeGen(rows=2), FakeGen(rows=2)]
    sts = [gov._state(g) for g in gens]
    for g, st in zip(gens, sts):
        gov._arm_throttle(g, st, 120e9, 0.05)
    armed = (rig["mem_limit"], rig["cache_limit"])
    assert armed != (0, 7_000_000_000)
    gov._disarm_throttle(gens[first], sts[first])
    assert (rig["mem_limit"], rig["cache_limit"]) == armed
    gov._disarm_throttle(gens[1 - first], sts[1 - first])
    assert (rig["mem_limit"], rig["cache_limit"]) == (0, 7_000_000_000)
    assert gov._HOLDERS == []


@pytest.mark.parametrize("how", ["close", "collected"])
@pytest.mark.parametrize("gone", [0, 1])
def test_a_model_unloaded_while_armed_leaves_the_throttles(
        rig, monkeypatch, gone, how):
    """Two models' throttles armed in turn, then one model unloads while
    armed: its generator closes, or is collected unclosed. Its throttle
    leaves the holders through the installed close, or at the next disarm
    for a collection, which takes no lock. The other throttle's disarm
    then puts back the limits the first throttle found, as when both
    disarm, in either order."""
    from gmlx._vendor.mlx_vlm.generate import ar

    # The install wraps the class, once per process; the test puts back
    # what it found.
    for name in ("_next", "close", "__del__"):
        monkeypatch.setattr(ar.BatchGenerator, name,
                            ar.BatchGenerator.__dict__[name])
    monkeypatch.setattr(_mem_policy, "_ARMED_FLOOR", gov._ARMED_FLOOR)
    monkeypatch.setitem(gov._STATS, "kernel_floor",
                        gov._STATS.get("kernel_floor"))
    monkeypatch.setenv("GMLX_GOV_KERNEL_FLOOR_GB", "0")
    assert gov.install_governor()
    gens = [FakeGen(rows=2), FakeGen(rows=2)]
    sts = [gov._state(g) for g in gens]
    armed = []
    for g, st in zip(gens, sts):
        g._wire_stack = None
        gov._arm_throttle(g, st, 120e9, 0.05)
        armed.append((rig["mem_limit"], rig["cache_limit"]))
    assert armed[0] != (0, 7_000_000_000)
    if how == "close":
        ar.BatchGenerator.close(gens[gone])
        assert len(gov._HOLDERS) == 1
        # The newest gone, the oldest's throttle limits are back; the
        # oldest gone, the newest's stand and it holds what it found.
        assert (rig["mem_limit"], rig["cache_limit"]) == armed[1 - gone]
    else:
        ar.BatchGenerator.__del__(gens[gone])
        assert sts[gone].gone and len(gov._HOLDERS) == 2
    gov._disarm_throttle(gens[1 - gone], sts[1 - gone])
    assert (rig["mem_limit"], rig["cache_limit"]) == (0, 7_000_000_000)
    assert gov._HOLDERS == []


@pytest.mark.parametrize("then", ["unload", "tick"])
def test_a_collected_generators_throttle_goes_with_no_other_disarm(
        rig, monkeypatch, then):
    """A single-model server in yellow: the generation loop drops its
    failed generator without closing it, and the collection marks the
    throttle. The limits it found come back at the model's unload, or at
    the first tick of the next generator, which starts green and never
    disarms."""
    from gmlx._vendor.mlx_vlm.generate import ar
    from test_residency_config import _acq, make_pool

    for name in ("_next", "close", "__del__"):
        monkeypatch.setattr(ar.BatchGenerator, name,
                            ar.BatchGenerator.__dict__[name])
    monkeypatch.setattr(_mem_policy, "_ARMED_FLOOR", gov._ARMED_FLOOR)
    monkeypatch.setitem(gov._STATS, "kernel_floor",
                        gov._STATS.get("kernel_floor"))
    monkeypatch.setenv("GMLX_GOV_KERNEL_FLOOR_GB", "0")
    assert gov.install_governor()
    _proxy, pool, _seen, teardowns = make_pool()
    pool.release(_acq(pool, "/m/a.gguf"))
    gen = FakeGen(rows=2)
    gen._wire_stack = None
    st = gov._state(gen)
    gov._arm_throttle(gen, st, 120e9, 0.05)
    assert (rig["mem_limit"], rig["cache_limit"]) != (0, 7_000_000_000)
    ar.BatchGenerator.__del__(gen)
    assert st.gone and gov._HOLDERS == [st]
    if then == "unload":
        assert pool.evict("/m/a.gguf") and teardowns == ["/m/a.gguf"]
    else:
        nxt = FakeGen(rows=1)
        gov._governor_tick(nxt)
        assert gov._state(nxt).band == gov.GREEN
    assert (rig["mem_limit"], rig["cache_limit"]) == (0, 7_000_000_000)
    assert gov._HOLDERS == []


def test_disarm_in_a_process_pinned_since_puts_back_mlx_limit(
        rig, monkeypatch):
    """The throttle armed over the wired cap's memory limit, then a load
    pinned the wired limit. The pin found the throttle's limit, not the
    cap, and left it. Disarmed, the throttle puts the cap back, and the
    pin's restore then puts back MLX's own limit, which a pinned process
    keeps."""
    from gmlx.memory import limits as mem_limits

    cap, mlx_own = 100_000_000_000, 180_000_000_000
    rig["mem_limit"] = mlx_own
    mem_limits.hold("memory", "wired_cap", cap, "set", holder="wired_cap")
    assert rig["mem_limit"] == cap
    gen = FakeGen(rows=2)
    st = gov._state(gen)
    gov._arm_throttle(gen, st, 120e9, 0.05)

    def pin(*_a, **_k):
        return 0

    pin._kq_no_sweep = True
    monkeypatch.setattr(gov.mx, "set_wired_limit", pin)
    mem_limits._restore_mlx_memory_limit()
    assert rig["mem_limit"] == st.throttle_mem_limit
    gov._disarm_throttle(gen, st)
    assert rig["mem_limit"] == mlx_own
    assert not mem_limits.holds("memory", "wired_cap")


def test_kernel_floor_default_is_4gb(rig, monkeypatch):
    # Default floor is min(4 GB, 10% of RAM): 24 GB laptops must not
    # inherit a floor a sixth of their RAM. The rig pins the env to 8;
    # drop it to see the shipped default at two box sizes.
    monkeypatch.delenv("GMLX_GOV_KERNEL_FLOOR_GB", raising=False)
    monkeypatch.setattr(gov.mx, "device_info",
                        lambda: {"memory_size": 128e9})
    assert gov._kernel_floor_bytes() == 4e9
    monkeypatch.setattr(gov.mx, "device_info",
                        lambda: {"memory_size": 24e9})
    assert gov._kernel_floor_bytes() == 2.4e9


def test_yellow_demand_rungs_on_measured_miss(rig, monkeypatch):
    monkeypatch.setenv("GMLX_GOV_RUNG_TICKS", "2")
    clamps = []
    import gmlx.spec.speculative as spec
    monkeypatch.setattr(spec, "set_governor_width_clamp",
                        lambda n: clamps.append(n))
    gen = FakeGen(rows=4, rate=2.0e9)
    gen.draft_model = object()      # rung 2 only clamps armed speculation
    st = gov._state(gen)
    # peak and active keep climbing: every rung window is a miss and
    # measured growth corroborates the claimed rate
    for i in range(16):
        rig["peak"] = 20e9 + i * 1e9
        rig["active"] = 20e9 + i * 1.5e9
        gov._governor_tick(gen)
    assert st.band == gov.YELLOW
    assert gen.prefill_step_size == 1024        # rung 1: halved
    assert st.saved_prefill_step == 2048
    assert clamps == [2]                        # rung 2: width clamp rows/2

    # de-escalation restores both
    monkeypatch.setenv("GMLX_GOV_MIN_DWELL_S", "0")
    gen._kq_admit_kv_rates["layers.0.k"]["rate"] = 1e6
    for _ in range(9):
        gov._governor_tick(gen)
    assert st.band == gov.GREEN
    assert gen.prefill_step_size == 2048
    assert clamps[-1] == 0


def test_orange_evicts_registered_then_retires(rig, monkeypatch):
    monkeypatch.setenv("GMLX_GOV_MIN_DWELL_S", "0")
    evictions = []

    def evict(f):
        evictions.append(f)
        rig["active"] -= 1e9  # measured recovery: active actually drops
        return int(9e9)

    gov.register_cache("t", lambda: 12e9, evict)
    gen = FakeGen(rows=2, rate=1e9, live=21e9)
    st = gov._state(gen)
    st.obs_delta_ema = 0.3e9    # observed growth keeps the clock running
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, None)
    gen.apc_manager = types.SimpleNamespace(disk=object())

    # orange: ttc 28/2 = 14 <= 16 and head_eff 28e9 - ko*rate 8e9
    # < shed(21e9 + 5.25e9) + reserve 2e9
    rig["head"] = 34e9
    gov._governor_tick(gen)
    assert st.band == gov.ORANGE
    assert evictions == [0.5]
    assert gen.removed == []                    # first pass: evict only

    gov._governor_tick(gen)                     # fraction ramped to 1.0
    assert evictions == [0.5, 1.0]
    # full-fraction evict covers the shortfall (8.25e9 < freed 9e9),
    # so the condition is clearable and no retire fires
    assert gen.removed == []


def test_orange_retire_when_caches_dry(rig, monkeypatch):
    monkeypatch.setenv("GMLX_GOV_MIN_DWELL_S", "0")
    gov.register_cache("dry", lambda: 0, lambda f: 0)
    gen = FakeGen(rows=2, rate=2e9, live=30e9)
    st = gov._state(gen)
    st.obs_delta_ema = 1e9
    st.evict_fraction = 1.0                     # already ramped
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, None)
    gen.apc_manager = types.SimpleNamespace(disk=object())

    rig["head"] = 44e9
    gov._governor_tick(gen)
    assert st.band == gov.ORANGE
    assert gen.removed == [0]                   # largest row retired
    # requeued as itself at the queue head
    uid, replay, remaining, kw, lp, tc = gen._unprocessed_sequences[0]
    assert uid == 0 and len(replay) == 8
    assert gov._STATS["orange_retires"] == 1


class _Closing:
    """A criteria with a forced close in flight while ``on`` is True."""

    def __init__(self, on=True):
        self.on = on

    def closing(self):
        return self.on


def _dry_orange(rig, monkeypatch, tc0, tc1):
    """test_orange_retire_when_caches_dry's setup with the rows' criteria
    given: row 0 is the larger."""
    monkeypatch.setenv("GMLX_GOV_MIN_DWELL_S", "0")
    gov.register_cache("dry", lambda: 0, lambda f: 0)
    gen = FakeGen(rows=2, rate=2e9, live=30e9)
    st = gov._state(gen)
    st.obs_delta_ema = 1e9
    st.evict_fraction = 1.0
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, tc0)
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, tc1)
    gen.apc_manager = types.SimpleNamespace(disk=object())
    rig["head"] = 44e9
    return gen, st


def test_orange_retire_passes_over_a_row_in_a_plain_close(rig, monkeypatch):
    gen, st = _dry_orange(rig, monkeypatch, _Closing(), None)
    gov._governor_tick(gen)
    assert st.band == gov.ORANGE
    assert gen.removed == [1]
    assert gov._STATS["orange_retires"] == 1


def test_orange_retire_passes_over_an_mtp_row_in_a_close(rig, monkeypatch):
    hook = types.SimpleNamespace(closing=lambda: True)
    gen, st = _dry_orange(rig, monkeypatch,
                          types.SimpleNamespace(_kq_mtp_hook=hook), None)
    gov._governor_tick(gen)
    assert gen.removed == [1]
    assert gov._STATS["orange_retires"] == 1


def test_orange_defers_its_retire_while_every_row_closes(rig, monkeypatch):
    """No victim: the retire waits, the dry evict is not a shed, and the
    band does not fall to red on its own."""
    a, b = _Closing(), _Closing()
    gen, st = _dry_orange(rig, monkeypatch, a, b)
    for n in range(1, 6):
        gov._governor_tick(gen)
        assert st.band == gov.ORANGE
        assert gen.removed == []
        assert st.shed_times == []
        assert not st.orange_failed
        assert gov._STATS["retires_deferred"] == n
    assert gov._STATS["orange_retires"] == 0
    assert gov._STATS["sheds_suppressed"] == 0
    assert gov._STATS["red_failures"] == 0
    assert gov._STATS["last_action"] == (
        "retire deferred: every row is in a forced close")
    b.on = False
    gov._governor_tick(gen)
    assert gen.removed == [1]
    assert gov._STATS["orange_retires"] == 1
    assert len(st.shed_times) == 2


def _refusing(gen, monkeypatch):
    """Make every try of ``gen``'s removals an allocator refusal."""
    import gmlx.eval_guard as eg

    monkeypatch.setattr(eg, "drain_for", lambda site: None)
    tries = []

    def remove(uid):
        tries.append(uid)
        raise RuntimeError("[metal::malloc] Attempting to allocate 1 bytes")

    gen.remove = remove
    return tries


class _Clock:
    """``time`` for the governor, with the clock moved on by ``skip``."""

    def __init__(self):
        self.skip = 0.0

    def perf_counter(self):
        return time.perf_counter() + self.skip

    def __getattr__(self, n):
        return getattr(time, n)


def test_an_orange_retire_refused_at_every_try_backs_off(rig, monkeypatch):
    """The allocator refuses the retire's removal at every try, so the
    row still decodes. The retire counts nothing, spends no shed, is not
    measured as a failed recovery and is not taken for a forced close.
    Orange then waits out the refusal back-off with no evict and no
    retry, red never fires off it, and after the back-off the retire is
    tried again and runs once the removal goes through."""
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    clock = _Clock()
    monkeypatch.setattr(_mem_policy, "time", clock)
    gen, st = _dry_orange(rig, monkeypatch, None, None)
    remove = gen.remove
    tries = _refusing(gen, monkeypatch)
    for _ in range(4):
        gov._governor_tick(gen)
        assert st.band == gov.ORANGE
        assert tries == [0] * tg._REMOVE_TRIES
        assert gov._STATS["orange_evictions"] == 1
        assert gen._generation_batch.uids == [0, 1]
        assert gen._unprocessed_sequences == []
        assert st.shed_times == [] and st.shed_measure_from is None
        assert not st.orange_failed and st.last_victim_uid is None
        assert gov._STATS["removals_refused"] == 1
        assert gov._STATS["last_action"] == "retire uid=0 refused"
    assert gov._STATS["orange_retires"] == 0
    assert gov._STATS["retires_deferred"] == 0
    assert gov._STATS["red_failures"] == 0 and failed == []
    clock.skip = 6.0
    gov._governor_tick(gen)
    assert tries == [0] * (2 * tg._REMOVE_TRIES)
    assert gov._STATS["orange_evictions"] == 2
    assert gov._STATS["removals_refused"] == 2
    clock.skip = 12.0
    gen.remove = remove
    gov._governor_tick(gen)
    assert gen.removed == [0]
    assert gov._STATS["orange_retires"] == 1
    assert gov._STATS["last_action"] == "retire uid=0"


def test_a_red_failure_refused_at_every_try_backs_off(rig, monkeypatch):
    """Red's removal is refused at every try: the row still decodes, no
    row fails and no shed is booked. Red waits out the refusal back-off
    before it tries again."""
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    clock = _Clock()
    monkeypatch.setattr(_mem_policy, "time", clock)
    gen, st = _dry_orange(rig, monkeypatch, None, None)
    tries = _refusing(gen, monkeypatch)
    assert not gov._fail_largest(gen, st, "test")
    assert tries == [0] * tg._REMOVE_TRIES
    assert gen._generation_batch.uids == [0, 1] and failed == []
    assert 0 in tg._state(gen).ledger
    assert st.shed_times == [] and st.shed_measure_from is None
    assert gov._STATS["red_failures"] == 0
    assert gov._STATS["removals_refused"] == 1
    assert gov._STATS["last_action"] == "red fail uid=0 refused"
    for _ in range(3):
        st.orange_failed = True             # red holds
        gov._governor_tick(gen)
        assert st.band == gov.RED
    assert tries == [0] * tg._REMOVE_TRIES
    clock.skip = 6.0
    st.orange_failed = True
    gov._governor_tick(gen)
    assert tries == [0] * (2 * tg._REMOVE_TRIES)
    assert gov._STATS["removals_refused"] == 2
    assert gov._STATS["red_failures"] == 0 and failed == []


def test_an_orange_refusal_holds_red_back_inside_its_window(rig,
                                                           monkeypatch):
    """An orange retire is refused; red inside the back-off does not try
    its failure, and red after the back-off does."""
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    clock = _Clock()
    monkeypatch.setattr(_mem_policy, "time", clock)
    gen, st = _dry_orange(rig, monkeypatch, None, None)
    tries = _refusing(gen, monkeypatch)
    gov._governor_tick(gen)
    assert st.band == gov.ORANGE
    assert tries == [0] * tg._REMOVE_TRIES
    st.orange_failed = True                 # red next tick
    gov._governor_tick(gen)
    assert st.band == gov.RED
    assert tries == [0] * tg._REMOVE_TRIES
    clock.skip = 6.0
    st.orange_failed = True
    gov._governor_tick(gen)
    assert tries == [0] * (2 * tg._REMOVE_TRIES)
    assert gov._STATS["last_action"] == "red fail uid=0 refused"
    assert gov._STATS["red_failures"] == 0 and failed == []


def test_a_refusal_back_off_ends_when_the_band_goes_green(rig, monkeypatch):
    """A retire is refused, the pressure passes and the band goes green
    inside the back-off. A new orange inside that window takes its first
    evict: the old refusal says nothing of the new pressure."""
    gen, st = _dry_orange(rig, monkeypatch, None, None)
    _refusing(gen, monkeypatch)
    gov._governor_tick(gen)
    assert gov._STATS["removals_refused"] == 1
    assert gov._STATS["orange_evictions"] == 1
    rig["head"] = 100e9
    st.obs_delta_ema = 0.0
    for _ in range(int(gov._env_f("GMLX_GOV_DY", 8)) + 2):
        gov._governor_tick(gen)
    assert st.band == gov.GREEN
    assert st.refused_until == 0.0
    rig["head"] = 44e9
    st.obs_delta_ema = 1e9
    gov._governor_tick(gen)
    assert st.band == gov.ORANGE
    assert gov._STATS["orange_evictions"] == 2
    assert st.evict_fraction == 1.0         # the first evict, at 0.5


def test_the_kernel_floor_collapse_backs_off_only_its_failure(rig,
                                                             monkeypatch):
    """The kernel floor collapses and its failure's removal is refused.
    While the back-off holds, a further collapse still evicts and clears
    the cache but tries no failure; after it, the failure is tried."""
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    clock = _Clock()
    monkeypatch.setattr(_mem_policy, "time", clock)
    cleared = []
    monkeypatch.setattr(gov.mx, "clear_cache", lambda: cleared.append(1))
    evicted = []
    gov.register_cache("apc", lambda: 0, lambda f: (evicted.append(f), 0)[1])
    gen = FakeGen(rows=1, rate=1e6, live=8e9)
    tg._state(gen).ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tries = _refusing(gen, monkeypatch)
    rig["kernel"] = 7.5e9
    gov._governor_tick(gen)
    rig["kernel"] = 6.0e9                   # collapsing: red and a failure
    gov._governor_tick(gen)
    assert tries == [0] * tg._REMOVE_TRIES
    assert gov._STATS["last_action"] == "red fail uid=0 refused"
    n_evict, n_clear = len(evicted), len(cleared)
    rig["kernel"] = 4.5e9                   # still collapsing, inside
    gov._governor_tick(gen)
    assert tries == [0] * tg._REMOVE_TRIES
    assert len(evicted) == n_evict + 1 and len(cleared) > n_clear
    clock.skip = 6.0
    rig["kernel"] = 3.0e9
    gov._governor_tick(gen)
    assert tries == [0] * (2 * tg._REMOVE_TRIES)
    assert failed == [] and gov._STATS["red_failures"] == 0


@pytest.mark.parametrize("raw, want", [
    ("inf", 60.0), ("600", 60.0), ("0.25", 0.25), ("0", 0.0), ("-1", 0.0),
    ("nan", 0.0)])
def test_the_refusal_back_off_is_at_most_a_minute(monkeypatch, raw, want):
    monkeypatch.setenv("GMLX_GOV_REFUSAL_BACKOFF_S", raw)
    assert gov._refusal_backoff_s() == want


def test_red_and_the_tick_guard_take_a_row_in_a_close(rig, monkeypatch):
    monkeypatch.setattr(tg, "_row_failed_callbacks", [])
    gen, st = _dry_orange(rig, monkeypatch, _Closing(), _Closing())
    assert gov._fail_largest(gen, st, "test")
    assert gen.removed == [0]

    gen, st = _dry_orange(rig, monkeypatch, _Closing(), _Closing())
    monkeypatch.setattr(tg.mx, "clear_cache", lambda: None)
    monkeypatch.setattr("gmlx.eval_guard.drain_for", lambda site: None)
    tg_st = tg._state(gen)
    tg_st.fail_streak = 1
    tg._contain(gen, tg_st, RuntimeError("[metal::malloc] test"))
    assert gen.removed == [0]


def test_orange_without_apc_falls_to_red(rig, monkeypatch):
    monkeypatch.setenv("GMLX_GOV_MIN_DWELL_S", "0")
    gov.register_cache("dry", lambda: 0, lambda f: 0)
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    gen = FakeGen(rows=2, rate=2e9, live=30e9)
    st = gov._state(gen)
    st.obs_delta_ema = 1e9
    st.evict_fraction = 1.0
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, None)
    # no apc_manager: retire rung gated off

    rig["head"] = 44e9
    gov._governor_tick(gen)
    assert st.band == gov.ORANGE and st.orange_failed
    gov._governor_tick(gen)                     # orange_failed -> red
    assert st.band == gov.RED
    assert failed == [0]
    assert gov._STATS["red_failures"] == 1


def test_orange_failed_red_retries_reclaim_when_pressure_drained(
        rig, monkeypatch):
    """The orange-failed red entry re-reclaims and re-measures before
    failing a row: rows finish and caches regenerate between ticks, so
    a burst that drained by the red tick sheds nothing (122B run-5: red
    fail while phase-6 streams were completing). Persistent pressure
    still sheds (test_orange_without_apc_falls_to_red)."""
    monkeypatch.setenv("GMLX_GOV_MIN_DWELL_S", "0")
    gov.register_cache("dry", lambda: 0, lambda f: 0)
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    gen = FakeGen(rows=2, rate=2e9, live=30e9)
    st = gov._state(gen)
    st.obs_delta_ema = 1e9
    st.evict_fraction = 1.0
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, None)

    rig["head"] = 44e9
    gov._governor_tick(gen)
    assert st.band == gov.ORANGE and st.orange_failed
    rig["head"] = 200e9                         # burst drained
    gov._governor_tick(gen)
    assert failed == [] and gov._STATS["red_failures"] == 0
    assert not st.orange_failed
    assert gov._STATS["last_action"].startswith("red retry")


def test_red_on_negative_next_tick_headroom(rig, monkeypatch):
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append((uid, info))])
    gen = FakeGen(rows=2, rate=60e9, live=30e9)  # demand > headroom
    st = gov._state(gen)
    st.obs_delta_ema = 20e9     # observed growth backs the claim
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, None)
    gov._governor_tick(gen)
    assert st.band == gov.RED
    assert failed and failed[0][0] == 0
    assert "governor red" in failed[0][1]["error"]


def test_red_does_not_latch_on_healthy_headroom(rig, monkeypatch):
    # One forced red tick on a healthy box: survivors keep growing, so
    # the shed's measured recovery is <= 0. The failed-recovery latch
    # must not re-arm red from red (only orange escalates on it); the
    # band de-escalates and exactly one row is shed.
    monkeypatch.setenv("GMLX_OOM_INJECT", "red@1")
    monkeypatch.setenv("GMLX_GOV_MIN_DWELL_S", "0")
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    gen = FakeGen(rows=2, rate=1e6)
    st = gov._state(gen)
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, None)
    gov._governor_tick(gen)
    assert st.band == gov.RED and failed == [0]
    rig["active"] += 1e9                        # survivors grew
    for _ in range(int(gov._env_f("GMLX_GOV_DY", 8)) + 2):
        gov._governor_tick(gen)
    assert st.band == gov.GREEN
    assert failed == [0]                        # no repeat sheds
    assert not st.orange_failed


def test_shed_rate_cap(rig, monkeypatch):
    monkeypatch.setenv("GMLX_GOV_SHEDS_PER_MIN", "1")
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    gen = FakeGen(rows=3, rate=60e9, live=30e9)
    gov._state(gen).obs_delta_ema = 20e9
    tg_st = tg._state(gen)
    for u in range(3):
        tg_st.ledger[u] = tg._Row([1] * (8 - u), 64, {}, None, None)
    gov._governor_tick(gen)
    gov._governor_tick(gen)
    assert failed == [0]                        # second shed suppressed
    assert gov._STATS["sheds_suppressed"] == 1


def test_admission_hold_and_ceiling_handoff(rig):
    gen = FakeGen(rows=2, rate=3.0e9)
    assert gov.admission_hold_reason(gen) is None
    gov._state(gen).obs_delta_ema = 1e9
    gov._governor_tick(gen)
    assert gov.admission_hold_reason(gen) == "governor yellow"

    evicted = []
    gov.register_cache("t", lambda: 1e9,
                       lambda f: (evicted.append(f), int(1e9))[1])
    gov.make_room_for_admission(gen)
    assert evicted == [1.0]


def test_inject_forces_bands_once(rig, monkeypatch):
    monkeypatch.setenv("GMLX_OOM_INJECT", "yellow@2")
    gen = FakeGen(rows=2, rate=1e6)
    st = gov._state(gen)
    gov._governor_tick(gen)
    assert st.band == gov.GREEN
    gov._governor_tick(gen)                     # forced at tick 2
    assert st.band == gov.YELLOW
    assert ("yellow", 2) in st.injected


def test_kill_switch(monkeypatch):
    monkeypatch.setenv("GMLX_GOVERNOR", "0")
    assert gov.install_governor() is False
    gen = FakeGen()
    gov.make_room_for_admission(gen)            # no-op, no crash
    assert gov.admission_hold_reason(gen) is None


def test_row_failed_bridge_delivers_and_closes(monkeypatch):
    from gmlx._vendor.mlx_vlm.server import generation as gen_mod

    from gmlx.serve.patches.row_failed import install_row_failed_bridge

    install_row_failed_bridge()
    stepped = []
    orig = gen_mod.ResponseGenerator._step

    def fake_inner(self, batch_gen, active, gen_kwargs=None):
        stepped.append(True)
        # the engine tick fails uid 5 permanently during the step
        for fn in tg._row_failed_callbacks:
            fn(5, {"prompt_len": 8, "delivered": 3, "error": "pressure"})

    # rebuild the wrapper over the fake inner
    monkeypatch.setattr(gen_mod.ResponseGenerator, "_step", fake_inner)
    delattr_installed = getattr(orig, "_kq_gguf_row_failed_bridge", False)
    assert delattr_installed  # the real wrapper was installed above
    install_row_failed_bridge()  # re-wrap the fake (flag lives on wrapper)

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
    # The upstream chat/responses stream handlers catch the error and
    # yield a plain {"error": str} event; the wrapper must upgrade it.
    import asyncio
    import json

    from gmlx.serve.patches.request_flow import _keepalive_sse

    err = RowShedError(7, {"prompt_len": 4, "delivered": 2,
                           "error": "pressure"})

    async def body():
        yield "data: x\n\n"
        yield f"data: {json.dumps({'error': str(err)})}\n\n"
        yield "data: [DONE]\n\n"  # never reached by the wrapper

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
    # commit two blocks; block 0 stays referenced by a live row
    for i, ref in ((0, 1), (1, 0)):
        b = mgr.pool[i]
        b.set_kv([mx.zeros((1, 1, 4, 8))], [mx.zeros((1, 1, 4, 8))])
        b.block_hash = 1000 + i
        mgr.hash_table[1000 + i] = b
        b.ref_cnt = ref
        if ref:
            mgr._free_remove(b)
    per_block = 2 * 4 * 8 * 4  # K+V float32
    entry_cache = types.SimpleNamespace(nbytes=64)
    mgr._exact_cache[1] = _apc.APCExactCacheEntry(
        token_ids=(1,), extra_hash=0, prompt_cache=[entry_cache])
    assert mgr.governor_bytes() == 2 * per_block + 64

    freed = mgr.governor_evict(1.0)
    assert freed == per_block + 64              # referenced block kept
    assert mgr.pool[1].kv_handle() is None
    assert 1001 not in mgr.hash_table
    assert mgr.pool[0].kv_handle() is not None  # ref_cnt 1 survives
    assert len(mgr._exact_cache) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_red_reclaims_before_shedding(rig, monkeypatch):
    # Static red with a fat reclaimable cache: evict + pool clear
    # restore headroom, so no row is shed.
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append(uid)])
    gen = FakeGen(rows=2, rate=60e9, live=30e9)
    st = gov._state(gen)
    st.obs_delta_ema = 20e9
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, None)
    gov._REG["pool"] = (lambda: 50e9,
                        lambda fraction: (rig.__setitem__("head", 200e9),
                                          50e9)[1])
    gov._governor_tick(gen)
    assert failed == []
    assert gov._STATS["red_failures"] == 0
    assert "shed skipped" in gov._STATS["last_action"]
    assert st.band == gov.RED  # band holds; next healthy ticks demote


def test_red_reclaim_frees_the_decode_snapshot_rings(rig, monkeypatch):
    # A ckpt row's decode snapshots hold recurrent states twice per
    # row. Red reclaim frees them with the other caches before it sheds,
    # and the ring takes its next snapshot at its next boundary.
    import gmlx.cache.retire_key as retire_key
    from gmlx.cache.snapshot import decode_ckpt_tick, snapshot_ring_bytes
    from test_ckpt_tier import make_hybrid_cache

    monkeypatch.setenv("GMLX_APC_DECODE_CKPT", "96")
    monkeypatch.setattr(retire_key, "next_turn_lcp",
                        lambda ctx, seq, gen, **kw: len(seq))
    stash = {"full_ids": list(range(40)), "extra_hash": 0, "mode": "ckpt",
             "render_ctx": {"stub": True}, "snap_ok": True}

    def tick(p):
        decode_ckpt_tick(stash, make_hybrid_cache(p, seed=p),
                         list(range(9000, 9000 + p - 40)))

    tick(136)
    tick(232)
    assert [s[0] for s in stash["snaps"]] == [136, 232]
    monkeypatch.setattr(_mem_reclaim, "_maybe_register_snaps", _REGISTER_SNAPS)
    gov._REG["pool"] = (lambda: 50e9,
                        lambda fraction: (rig.__setitem__("head", 200e9),
                                          50e9)[1])
    held = snapshot_ring_bytes()
    gen = FakeGen(rows=2, rate=60e9, live=30e9)
    st = gov._state(gen)
    st.obs_delta_ema = 20e9
    gov._governor_tick(gen)
    assert "shed skipped" in gov._STATS["last_action"]
    assert (stash["snaps"], gov._registered_bytes()) == ([], 50e9)
    assert held > 0
    tick(328)
    assert [s[0] for s in stash["snaps"]] == [328]


# ---------------------------------------------------------------- kernel floor

def test_kernel_floor_reds_while_rate_math_is_green(rig, monkeypatch):
    # The 2026-08-24 shape: MLX-side headroom 100 GB, flat demand, and
    # the kernel down to its last pages. The band must go red and shed
    # a row at once; no rate clock, no orange dwell.
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append((uid, info))])
    evicted = []
    gov.register_cache("apc", lambda: 30e9,
                       lambda f: (evicted.append(f), 30e9)[1])
    gen = FakeGen(rows=2, rate=1e6, live=8e9)
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, None)
    rig["kernel"] = 0.5e9          # below the rig's 8 GB floor
    gov._governor_tick(gen)
    st = gov._state(gen)
    assert st.band == gov.RED
    assert evicted == [1.0]
    assert failed and failed[0][0] == 0
    assert "memory not wired" in failed[0][1]["error"]
    assert gov._STATS["kernel_floor_reds"] == 1
    assert gov._STATS["kernel_unwired_bytes"] == int(0.5e9)


def test_kernel_floor_stable_breach_holds_no_shed(rig, monkeypatch):
    # A near-RAM-sized model parks the memory not wired just under the floor for
    # the whole serve (2026-08-26 ladder: 6.8-7.9 GB under an 8 GB
    # floor for minutes, evict freeing 0.00 GB every tick). Stable
    # sub-floor must observe only: no shed, no red band, admissions
    # keep flowing.
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append((uid, info))])
    gen = FakeGen(rows=1, rate=1e6, live=8e9)
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    evicted = []
    gov.register_cache("apc", lambda: 0, lambda f: (evicted.append(f), 0)[1])
    for kernel in (7.9e9, 7.5e9, 7.2e9, 7.4e9):   # oscillating, stable
        rig["kernel"] = kernel
        gov._governor_tick(gen)
    st = gov._state(gen)
    assert failed == []
    assert st.band != gov.RED
    assert gov._STATS["last_action"] == "kernel floor stable; no shed"
    assert gov._STATS["kernel_floor_reds"] == 4
    # Registered caches (the decode arena among them) are evicted on the
    # first sub-floor sample only; a stable breach holds without
    # walking the arena down every tick.
    assert evicted == [1.0]


def test_kernel_floor_collapse_trend_sheds(rig, monkeypatch):
    # Same sub-floor band, but the memory not wired dropping >1 GB/tick: the
    # livelock signature. The trend (not the absolute level) must
    # escalate to red + shed.
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append((uid, info))])
    gen = FakeGen(rows=1, rate=1e6, live=8e9)
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    rig["kernel"] = 7.5e9
    gov._governor_tick(gen)
    assert failed == []                            # first sample: no trend yet
    rig["kernel"] = 6.0e9                          # -1.5 GB in one tick
    gov._governor_tick(gen)
    st = gov._state(gen)
    assert st.band == gov.RED
    assert failed and "collapsing" in failed[0][1]["error"]


def test_kernel_floor_trend_resets_above_floor(rig, monkeypatch):
    # A recovery above the floor clears the trend sample: a later
    # breach must not compare against the stale pre-recovery value and
    # false-trigger the collapse response.
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append((uid, info))])
    gen = FakeGen(rows=1, rate=1e6, live=8e9)
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    rig["kernel"] = 7.9e9
    gov._governor_tick(gen)
    rig["kernel"] = 30e9                           # recovered
    gov._governor_tick(gen)
    st = gov._state(gen)
    st.kernel_sampled_tick = st.tick_no - 16       # the next tick reads live
    rig["kernel"] = 6.5e9                          # new breach, stable level
    gov._governor_tick(gen)
    assert failed == []


def test_kernel_floor_first_sample_transient_holds(rig, monkeypatch):
    # 2026-08-26 false shed: 3.64 GB read 10 s after a neighbor's 84 GB
    # exit, recovering to 4.13 GB one tick later. Below half floor but
    # above quarter floor on a FIRST sample must hold for the trend
    # confirmation; the recovery tick then reads stable. No shed.
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append((uid, info))])
    gen = FakeGen(rows=1, rate=1e6, live=8e9)
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    rig["kernel"] = 3.64e9         # under floor/2, over floor/4
    gov._governor_tick(gen)
    assert failed == []
    rig["kernel"] = 4.13e9         # recovering
    gov._governor_tick(gen)
    st = gov._state(gen)
    assert failed == []
    assert st.band != gov.RED


def test_kernel_floor_sustained_half_floor_sheds(rig, monkeypatch):
    # Two consecutive samples under half floor is confirmed collapse
    # even without a >1 GB/tick drop: red + shed on the second.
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
    # Evict + cache clear brings the kernel back above the floor: no
    # row is failed, the band stays red until the normal ladder
    # de-escalates it.
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append((uid, info))])
    samples = iter([2e9, 20e9])
    monkeypatch.setattr(_mem_policy, "_kernel_unwired", lambda: next(samples))
    gen = FakeGen(rows=2)
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    gov._governor_tick(gen)
    assert gov._state(gen).band == gov.RED
    assert failed == []
    assert "kernel floor reclaim" in gov._STATS["last_action"]


def test_kernel_floor_first_dip_reclaims_the_deficit(rig, monkeypatch):
    # 50 MB under the floor must not walk a registered arena to its
    # floor: the first sub-floor sample reclaims the deficit plus half
    # a floor, as a share of what is registered (rig floor 8 GB).
    evicted = []
    gov.register_cache("arena", lambda: 60e9,
                       lambda f: (evicted.append(f), f * 60e9)[1])
    samples = iter([7.95e9, 20e9])
    monkeypatch.setattr(_mem_policy, "_kernel_unwired", lambda: next(samples))
    gen = FakeGen(rows=2)
    gov._governor_tick(gen)
    assert len(evicted) == 1
    assert abs(evicted[0] - (0.05e9 + 4e9) / 60e9) < 1e-9
    assert "kernel floor reclaim" in gov._STATS["last_action"]


def test_kernel_floor_quarter_floor_reclaims_everything(rig, monkeypatch):
    # Under a quarter of the floor is the freeze signature: every
    # registered byte goes on the first sample.
    evicted = []
    gov.register_cache("arena", lambda: 60e9,
                       lambda f: (evicted.append(f), f * 60e9)[1])
    samples = iter([1.5e9, 20e9])
    monkeypatch.setattr(_mem_policy, "_kernel_unwired", lambda: next(samples))
    gov._governor_tick(FakeGen(rows=2))
    assert evicted == [1.0]


@pytest.mark.parametrize("landed", [True, False], ids=["landed", "no landing"])
def test_the_kernel_floor_clears_a_landed_drop_before_it_reads(rig, monkeypatch,
                                                               landed):
    """No wired cap. A drop of peer bytes landed and its buffers sit in
    MLX's cache, which reads as wired while a generation holds MLX's wired
    limit raised: the kernel reads 5 GB not wired, under the rig's 8 GB
    floor. The tick clears the cache before it reads, reads 11 GB, and the
    floor rung neither reds nor evicts. With no landing the read comes
    first, and the rung evicts and clears as it does today."""
    import gmlx.memory.reclaim as cm
    import gmlx.memory.ceiling as mem_ceiling

    monkeypatch.setattr(mem_ceiling, "cap_applies", lambda: False)
    monkeypatch.setattr(cm, "_dirty", False)
    clears: list = []

    def clear():
        clears.append(rig["kernel"])
        rig["kernel"] = 11e9
    monkeypatch.setattr(gov.mx, "clear_cache", clear)
    evicted: list = []
    gov.register_cache("apc", lambda: 30e9,
                       lambda f: (evicted.append(f), 30e9)[1])
    rig["kernel"] = 5e9
    if landed:
        cm.note_landed()
    gov._governor_tick(FakeGen(rows=2))
    assert clears == [5e9]
    assert gov._STATS["kernel_floor_reds"] == (0 if landed else 1)
    assert (evicted == []) == landed
    assert gov._STATS["kernel_unwired_bytes"] == int(11e9 if landed else 5e9)


def test_governor_stats_samples_the_kernel_live(monkeypatch):
    # /v1/metrics at idle must not show the last decode tick's sample.
    monkeypatch.setitem(gov._STATS, "kernel_unwired_bytes", int(2e9))
    monkeypatch.setattr(_mem_policy, "_ARMED_FLOOR", 4e9)
    monkeypatch.setattr(_mem_policy, "_kernel_unwired", lambda: 31e9)
    assert gov.governor_stats()["kernel_unwired_bytes"] == int(31e9)
    assert gov._STATS["kernel_unwired_bytes"] == int(2e9)
    monkeypatch.setattr(_mem_policy, "_ARMED_FLOOR", 0.0)
    assert gov.governor_stats()["kernel_unwired_bytes"] == int(2e9)


def test_floor_evict_fraction_without_registrants_is_full():
    gov._REG.clear()
    assert gov._bytes_fraction(gov._floor_deficit(3.9e9, 4e9),
                               gov._registered_bytes()) == 1.0


def test_kernel_floor_off_never_samples(rig, monkeypatch):
    monkeypatch.setenv("GMLX_GOV_KERNEL_FLOOR_GB", "0")
    calls = []
    monkeypatch.setattr(_mem_policy, "_kernel_unwired",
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
    assert gov._STATS["kernel_floor_reds"] == 0


def test_kernel_floor_wins_over_no_rows(rig, monkeypatch):
    # Zero decode rows: nothing to shed, but reclaim still runs and the
    # band still reports red (admission holds).
    evicted = []
    gov.register_cache("apc", lambda: 30e9,
                       lambda f: (evicted.append(f), 1e9)[1])
    gen = FakeGen(rows=0)
    rig["kernel"] = 1e9
    gov._governor_tick(gen)
    assert gov._state(gen).band == gov.RED
    assert evicted == [1.0]
    assert gov.admission_hold_reason(gen) == "governor red"


def test_other_apps_memory_beside_a_model_leaves_its_caches_alone(
        rig, monkeypatch):
    # Apps fill the RAM the model leaves: free and the page cache are
    # near empty, but their memory is the kernel's to compress, and
    # little is wired. The prefix cache and the arena stay; no red.
    from gmlx.memory import kernel as mem_kernel

    monkeypatch.setattr(_mem_policy, "_kernel_unwired", _READERS[0])
    monkeypatch.setattr(mem_kernel, "unwired_bytes", lambda: 48e9)
    monkeypatch.setattr(mem_kernel, "reclaimable_bytes", lambda: 1.2e9)
    evicted = []
    gov.register_cache("apc", lambda: 20e9,
                       lambda f: (evicted.append(f), 0)[1])
    gen = FakeGen(rows=2, rate=1e6)
    for _ in range(3):
        gov._governor_tick(gen)
    assert evicted == []
    assert gov._state(gen).band == gov.GREEN
    assert gov._STATS["kernel_floor_reds"] == 0


# ---------------------------------------------------------------- ceiling

def test_ceiling_reserve_binds_when_ws_is_close_to_ram(monkeypatch):
    monkeypatch.delenv("GMLX_GOV_RESERVE_GB", raising=False)
    monkeypatch.setattr(gov.mx, "device_info", lambda: {
        "max_recommended_working_set_size": 130e9, "memory_size": 137e9})
    # WS x 0.95 = 123.5 GB but RAM - 13.7 GB reserve = 123.3 GB wins
    assert gov._ceiling_bytes(130e9, 0.05) == pytest.approx(123.3e9)
    # Metal's own recommendation binds when it is the lower one
    monkeypatch.setattr(gov.mx, "device_info", lambda: {
        "max_recommended_working_set_size": 120e9, "memory_size": 137e9})
    assert gov._ceiling_bytes(120e9, 0.05) == pytest.approx(114e9)
    # Env reserve overrides the RAM-derived default
    monkeypatch.setenv("GMLX_GOV_RESERVE_GB", "40")
    assert gov._ceiling_bytes(120e9, 0.05) == pytest.approx(97e9)


def test_headroom_shifts_by_ceiling_gap(monkeypatch):
    import gmlx.memory.ceiling as mem_ceiling
    monkeypatch.setenv("GMLX_GOV_RESERVE_GB", "40")
    monkeypatch.setattr(gov.mx, "device_info", lambda: {
        "max_recommended_working_set_size": 120e9, "memory_size": 137e9})
    monkeypatch.setattr(mem_ceiling, "headroom_bytes", lambda: 50e9)
    head, ws = gov._headroom_and_ws(0.05)
    assert ws == 120e9
    # ceiling 97 GB: headroom drops by the 23 GB the WS sits above it
    assert head == pytest.approx(50e9 - 23e9)


def test_the_governor_plans_under_the_wired_cap(monkeypatch):
    """In a process under the wired cap, the governed ceiling is
    the wired cap: the working set less the margin, or RAM less the
    reserve and the memory wired outside the server at load, whichever is
    lower. The headroom is free memory under that cap, the buffer cache
    counted as wired beside the active bytes."""
    import gmlx.memory.ceiling as mem_ceiling

    monkeypatch.setattr(mem_ceiling, "_CAP", True)
    monkeypatch.setenv("GMLX_GOV_RESERVE_GB", "40")
    monkeypatch.setattr(gov.mx, "device_info", lambda: {
        "max_recommended_working_set_size": 120e9, "memory_size": 137e9})
    monkeypatch.setattr(mem_ceiling, "_OUTSIDE_WIRED", 6e9)
    for name in ("_UNTRACKED_WEIGHTS", "_STREAMED_TRACKED", "_STREAMED_CAP",
                 "_BUILD_CREDIT"):
        monkeypatch.setattr(mem_ceiling, name, {})
    monkeypatch.setattr(gov.mx, "get_active_memory", lambda: 30e9)
    monkeypatch.setattr(gov.mx, "get_cache_memory", lambda: 2e9)
    # 137 GB of RAM less the 40 GB reserve and 6 GB wired outside the
    # server, under the 114 GB of the working set term.
    assert gov._ceiling_bytes(120e9, 0.05) == pytest.approx(91e9)
    head, ws = gov._headroom_and_ws(0.05)
    assert ws == 120e9
    assert head == pytest.approx(91e9 - 30e9 - 2e9)


def test_the_tick_prices_the_cap_from_memory_wired_outside_the_server_now(
        rig, monkeypatch):
    """Under the wired cap, each tick reads the memory wired outside the
    server live: the kernel's wired count less what the server holds
    wired (active, cache and the mapped weights outside MLX's tracker).
    A rise held for the window lowers the headroom the governor admits
    against by the rise. A fall lifts the cap back no further than its
    startup figure. A count the kernel has not refreshed keeps the last
    reading, so the server's own frees never read as memory wired
    outside it."""
    from collections import deque

    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.memory.kernel as mem_kernel

    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", _HEADROOM_AND_WS)
    monkeypatch.setattr(mem_ceiling, "_CAP", True)
    monkeypatch.setattr(mem_ceiling, "_OUTSIDE_WIRED", 6e9)
    monkeypatch.setattr(mem_ceiling, "_OUTSIDE_LIVE", None, raising=False)
    monkeypatch.setattr(mem_ceiling, "_WIRED_SEEN", None, raising=False)
    monkeypatch.setattr(mem_ceiling, "_OWN_PEAK", None, raising=False)
    monkeypatch.setattr(mem_ceiling, "_LIVE_READS", deque())
    clock = {"t": 0.0}
    monkeypatch.setattr(mem_ceiling, "_now", lambda: clock["t"])
    monkeypatch.setitem(gov._STATS, "outside_wired_bytes", None)
    monkeypatch.setenv("GMLX_GOV_RESERVE_GB", "40")
    monkeypatch.setattr(gov.mx, "device_info", lambda *a, **k: {
        "max_recommended_working_set_size": 120e9, "memory_size": 137e9})
    box = {"wired": 0.0, "cache": 2e9}
    monkeypatch.setattr(mem_kernel, "wired_bytes", lambda: box["wired"])
    monkeypatch.setattr(gov.mx, "get_cache_memory", lambda: box["cache"])
    rig["active"] = 30e9
    gen = FakeGen(rows=2, rate=1e6)
    st = gov._state(gen)

    def tick(outside, t=0.0):
        # The server holds 30 GB active, its cache and the rig's 50 GB of
        # mapped weights wired.
        box["wired"] = 30e9 + box["cache"] + 50e9 + outside
        clock["t"] = t
        gov._governor_tick(gen)
        return (gov._ceiling_bytes(120e9, 0.05),
                gov._headroom_and_ws(0.05)[0],
                gov._admission_shortfall(gen, st, 1e9))

    # 137 GB of RAM less the 40 GB reserve and the 6 GB read at startup.
    ceiling, head, short = tick(6e9)
    assert ceiling == pytest.approx(91e9)
    assert head == pytest.approx(91e9 - 50e9 - 30e9 - 2e9)
    # 2 GB more wired outside, held for the window: the join is 2 GB
    # further over.
    tick(8e9, 0.25)
    assert gov._ceiling_bytes(120e9, 0.05) == pytest.approx(91e9)
    ceiling2, head2, short2 = tick(8e9, 1.25)
    assert ceiling2 == pytest.approx(89e9)
    assert head2 == pytest.approx(head - 2e9)
    assert short2 == pytest.approx(short + 2e9)
    assert gov._STATS["outside_wired_bytes"] == int(8e9)
    # The server frees its 2 GB of cache before the kernel's count
    # refreshes: the reading stands.
    box["cache"] = 0.0
    gov._governor_tick(gen)
    assert gov._ceiling_bytes(120e9, 0.05) == pytest.approx(89e9)
    box["cache"] = 2e9
    # Less wired outside than at startup prices at once: the cap stops at
    # 91 GB.
    ceiling3, head3, _ = tick(3e9, 1.5)
    assert ceiling3 == pytest.approx(91e9)
    assert head3 == pytest.approx(head)


@pytest.fixture
def read_outside(monkeypatch):
    """``read(wired, own, t)``: the tick's reading of memory wired outside
    the server for the kernel's wired count and what the server holds
    wired at ``t`` seconds (where the last read left the clock when
    omitted), as the cap prices it, from no reading yet and 6 GB at
    startup."""
    from collections import deque

    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.memory.kernel as mem_kernel

    monkeypatch.setattr(mem_ceiling, "_CAP", True)
    monkeypatch.setattr(mem_ceiling, "_OUTSIDE_WIRED", 6e9)
    monkeypatch.setattr(mem_ceiling, "_OUTSIDE_LIVE", None)
    monkeypatch.setattr(mem_ceiling, "_WIRED_SEEN", None)
    monkeypatch.setattr(mem_ceiling, "_OWN_PEAK", None, raising=False)
    monkeypatch.setattr(mem_ceiling, "_LIVE_READS", deque())
    monkeypatch.setitem(gov._STATS, "outside_wired_bytes", None)
    box = {"t": 0.0}
    monkeypatch.setattr(mem_kernel, "wired_bytes", lambda: box["wired"])
    monkeypatch.setattr(mem_ceiling, "own_wired_bytes", lambda: box["own"])
    monkeypatch.setattr(mem_ceiling, "_now", lambda: box["t"])

    def read(wired, own, t=None):
        box["wired"], box["own"] = wired, own
        if t is not None:
            box["t"] = t
        gov._read_outside_wired()
        return mem_ceiling.priced_outside_wired_bytes()
    return read


@pytest.mark.parametrize("own2, wired2, wired3, want2, want3", [
    # A yellow trim frees 6.5 GB of cache: the server stops counting it
    # before the kernel's count does, and the next count read refreshed
    # only partway.
    (87.09e9, 103.03e9, 96.5e9, 9.43e9, 9.41e9),
    # The server holds the same and 6 GB more is wired outside it.
    (93.6e9, 109.0e9, 109.0e9, 15.4e9, 15.4e9),
], ids=["own-trim", "outside-rise"])
def test_the_live_outside_reading_is_not_moved_by_the_servers_own_trim(
        read_outside, own2, wired2, wired3, want2, want3):
    """The tick reads memory wired outside the server as the kernel's
    wired count less what the server holds wired. A trim the governor
    makes leaves the server's count before the kernel's: a count read in
    between is priced against the most the server held since the last
    count, so the trim is not booked as memory wired outside. A real rise
    outside shows once it has held for the window, as each count read
    here prices once the next read finds it held."""
    assert read_outside(103.0e9, 93.6e9, 0.0) == pytest.approx(9.4e9)
    read_outside(wired2, own2, 0.25)
    assert read_outside(wired2, own2, 1.25) == pytest.approx(want2)
    read_outside(wired3, own2, 1.5)
    assert read_outside(wired3, own2, 2.5) == pytest.approx(want3)


def test_a_read_of_the_same_count_keeps_what_the_server_held(read_outside):
    """Decode ticks far more often than the kernel refreshes its wired
    count, so most reads see the count the last one saw, and the server
    can hold more by the time it moves. Such a read leaves the reading as
    it is and keeps the most the server held, which the next count is
    read against."""
    assert read_outside(103.0e9, 87.0e9) == pytest.approx(16.0e9)
    assert read_outside(103.0e9, 93.6e9) == pytest.approx(16.0e9)
    assert read_outside(103.03e9, 87.09e9) == pytest.approx(9.43e9)


def test_a_free_no_tick_saw_is_not_priced_while_the_driver_holds_it(
        read_outside):
    """A prefill chunk allocates and frees its transients inside one step,
    so no tick sees the server hold them, and the driver releases them a
    few hundred ms after the server stops counting them. A count read in
    between holds them as if wired outside. The reading priced is the
    least over the last second, so the spike is never priced."""
    assert read_outside(103.0e9, 93.6e9, 0.0) == pytest.approx(9.4e9)
    assert read_outside(109.5e9, 93.6e9, 0.05) == pytest.approx(9.4e9)
    assert read_outside(103.1e9, 93.6e9, 0.4) == pytest.approx(9.4e9)
    assert read_outside(103.1e9, 93.6e9, 1.4) == pytest.approx(9.5e9)


def test_a_rise_outside_prices_once_it_has_held_for_the_window(read_outside):
    """More wired outside the server, read at each count from 0.1 s on,
    prices once it has held for the window, and a fall prices at once."""
    assert read_outside(103.0e9, 93.6e9, 0.0) == pytest.approx(9.4e9)
    assert read_outside(109.0e9, 93.6e9, 0.1) == pytest.approx(9.4e9)
    assert read_outside(109.1e9, 93.7e9, 0.6) == pytest.approx(9.4e9)
    assert read_outside(109.2e9, 93.8e9, 1.2) == pytest.approx(15.4e9)
    assert read_outside(103.3e9, 93.8e9, 1.3) == pytest.approx(9.5e9)


def test_a_count_read_after_a_clear_is_priced_against_what_the_chunk_held(
        read_outside):
    """A prefill chunk's transients sit in MLX's cache until the clear
    that ends it, and the tick after reads a count from the driver's
    release lag or one cached from mid-chunk. Booked just before each
    clear, what the chunk held is what that count is read against, at
    every chunk of a deep prefill, however far apart the ticks."""
    import gmlx.serve.capacity as cap

    assert read_outside(103.0e9, 93.6e9, 0.0) == pytest.approx(9.4e9)
    cap.note_own_held(99.6e9)
    assert read_outside(109.0e9, 93.6e9, 1.7) == pytest.approx(9.4e9)
    cap.note_own_held(99.6e9)
    assert read_outside(109.01e9, 93.6e9, 3.4) == pytest.approx(9.4e9)


@pytest.mark.parametrize("capped", [True, False], ids=["capped", "uncapped"])
def test_a_prefill_chunk_books_what_it_held_before_its_clear(monkeypatch,
                                                             capped):
    """prompt_step ends each chunk with a clear of MLX's cache (or defers it
    to the next submit). Under the wired cap it books what the process holds
    just before the clear, the most the chunk held. A process outside the cap
    books nothing."""
    from gmlx._vendor.mlx_vlm.generate import ar
    from gmlx._vendor.mlx_vlm.models.cache import BatchKVCache
    from gmlx.gen import deferred_clear
    import gmlx.memory.ceiling as mem_ceiling

    order = []
    real_note = mem_ceiling.note_own_held
    monkeypatch.setattr(mem_ceiling, "_CAP", capped)
    monkeypatch.setattr(mem_ceiling, "_OWN_PEAK", None)
    monkeypatch.setattr(mem_ceiling, "own_wired_bytes", lambda: 99.6e9)
    monkeypatch.setattr(
        mem_ceiling, "note_own_held",
        lambda b: order.append("book") or real_note(b),
    )
    monkeypatch.setattr(ar.mx, "clear_cache", lambda: order.append("clear"))
    monkeypatch.setenv("GMLX_PREFILL_DECAY", "0")
    monkeypatch.setenv("GMLX_CB_PHASE", "0")

    class _Model:
        def __call__(self, input_ids, cache=None, inputs_embeds=None, **kw):
            b, n = input_ids.shape
            kv = mx.zeros((b, 1, n, 4))
            for c in cache:
                c.update_and_fetch(kv, kv)
            return mx.zeros((b, n, 8))

    ids = list(range(1, 9))
    batch = ar.PromptProcessingBatch(
        _Model(), [0], [ids], [4], mx.zeros((1, len(ids), 4)), {},
        warm_cache=[BatchKVCache(left_padding=[0])], prefill_step_size=4)
    assert batch.prompt_step() == 4
    deferred_clear.run()
    if capped:
        assert order[:2] == ["book", "clear"] and mem_ceiling._OWN_PEAK == 99.6e9
    else:
        assert order == ["clear"] and mem_ceiling._OWN_PEAK is None


def test_arm_throttle_limit_uses_ceiling(rig, monkeypatch):
    monkeypatch.setenv("GMLX_GOV_RESERVE_GB", "40")
    monkeypatch.setattr(gov.mx, "device_info", lambda: {
        "max_recommended_working_set_size": 120e9, "memory_size": 137e9})
    import gmlx.memory.ceiling as mem_ceiling
    monkeypatch.setattr(mem_ceiling, "streamed_tracked_bytes", lambda: 0.0)
    gen = FakeGen(rows=2)
    st = gov._state(gen)
    gov._arm_throttle(gen, st, 120e9, 0.05)
    # 97 GB ceiling + 50 GB untracked weights
    assert rig["mem_limits"] == [int(97e9 + 50e9)]


class _FakeArena:
    """A decode feeder as the governor sees it: bytes above the ladder
    floor, and an evict that hands the box its headroom back."""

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


def test_static_red_shrinks_the_arena_before_a_shed(rig, monkeypatch):
    failed = []
    monkeypatch.setattr(tg, "_row_failed_callbacks",
                        [lambda uid, info: failed.append((uid, info))])
    gen = FakeGen(rows=2, rate=60e9, live=30e9)  # demand > headroom
    arena = _FakeArena(rig, 50e9)
    gen.model = types.SimpleNamespace(_kq_decode_feeder=arena)
    st = gov._state(gen)
    st.obs_delta_ema = 20e9
    tg_st = tg._state(gen)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, None)
    gov._governor_tick(gen)
    name = f"arena:{id(arena)}"
    assert name in gov._REG
    assert arena.evicts == [1.0]
    assert failed == [] and gen.removed == []
    assert gov._STATS["last_action"].startswith("red reclaim")
    gov._governor_tick(gen)
    assert sum(k.startswith("arena:") for k in gov._REG) == 1
    gov.unregister_arena(arena)
    assert name not in gov._REG


def test_demand_rate_seeds_from_boot_table(rig, monkeypatch):
    import gmlx.serve.capacity as cap

    gen = FakeGen(rows=2)
    gen._kq_admit_kv_rates = {}
    st = gov._state(gen)
    gen.model = types.SimpleNamespace(
        _kq_boot_kv_costs=[(None, 1000.0), (4096, 500.0)])
    rate, _ = gov._demand_bytes(gen, st)
    assert rate == 1500.0 * 2 * max(st.tok_ema, 1.0)
    # The costs are per model, not the last table installed.
    monkeypatch.setattr(cap, "_TABLE", {"weight_bytes": 1})
    gen.model = types.SimpleNamespace()
    assert gov._demand_bytes(gen, st)[0] == 0.0


def _joined_caches():
    """A prompt batch's caches holding 2.56 GB, never materialized."""
    from gmlx.cache.kv_cache import KVCache

    caches = []
    for _ in range(2):
        c = KVCache()
        c.state = (mx.zeros((1, 8, 312500, 128), dtype=mx.float16),
                   mx.zeros((1, 8, 312500, 128), dtype=mx.float16))
        caches.append(c)
    return caches


def test_a_join_in_flight_is_charged_the_room_its_caches_do_not_hold(rig):
    """The admission projection is the newest join's room. Queued, the
    join holds none of it and is charged all of it. Once its prompt batch
    runs, what the batch's caches hold is already out of the headroom, so
    the tick charges only the rest, read from the caches' array sizes
    with nothing evaluated. The gate projects no join while a batch runs,
    so a request waiting beside the batch leaves the charge as it is."""
    gen = FakeGen(rows=2)
    st = gov._state(gen)
    gen._kq_admit_last_projection = (time.perf_counter(), 10.4e9)
    gen._unprocessed_sequences = [("u", None)]
    assert gov._demand_bytes(gen, st)[1] == pytest.approx(10.4e9)
    gen._unprocessed_sequences = []
    gen._prompt_batch = types.SimpleNamespace(prompt_cache=_joined_caches())
    assert gov._demand_bytes(gen, st)[1] == pytest.approx(10.4e9 - 2.56e9)
    # A join that already holds more than it was priced for adds nothing.
    gen._kq_admit_last_projection = (time.perf_counter(), 2e9)
    assert gov._demand_bytes(gen, st)[1] == 0.0
    gen._kq_admit_last_projection = (time.perf_counter(), 10.4e9)
    gen._unprocessed_sequences = [("v", None)]
    assert gov._demand_bytes(gen, st)[1] == pytest.approx(10.4e9 - 2.56e9)


def test_the_projection_charges_only_the_join_it_priced(rig):
    """The projection names its join's candidates. That join is charged
    all of it while it waits and the rest once its batch runs. A batch
    the gate formed without a projection is another join, and so is a
    request after the priced one has gone: the stamp charges neither."""
    gen = FakeGen(rows=2)
    st = gov._state(gen)
    gen._kq_admit_last_projection = (time.perf_counter(), 10.4e9, ("u",))
    gen._unprocessed_sequences = [("u", None)]
    assert gov._demand_bytes(gen, st)[1] == pytest.approx(10.4e9)
    gen._unprocessed_sequences = [("v", None)]
    assert gov._demand_bytes(gen, st)[1] == 0.0
    gen._prompt_batch = types.SimpleNamespace(
        uids=["w"], prompt_cache=_joined_caches())
    assert gov._demand_bytes(gen, st)[1] == 0.0
    gen._prompt_batch.uids = ["u"]
    assert gov._demand_bytes(gen, st)[1] == pytest.approx(10.4e9 - 2.56e9)


def test_a_join_prefilling_past_the_wait_window_keeps_its_charge(rig):
    """A paced deep join can prefill for longer than a waiting join is
    priced for: its batch is charged the rest of its projection however
    old the stamp is. The window still ends the charge of a join that
    waits, and of a stamp that names no join."""
    gen = FakeGen(rows=2)
    st = gov._state(gen)
    old = time.perf_counter() - 31.0
    gen._kq_admit_last_projection = (old, 10.4e9, ("u",))
    gen._prompt_batch = types.SimpleNamespace(
        uids=["u"], prompt_cache=_joined_caches())
    assert gov._demand_bytes(gen, st)[1] == pytest.approx(10.4e9 - 2.56e9)
    gen._prompt_batch = None
    gen._unprocessed_sequences = [("u", None)]
    assert gov._demand_bytes(gen, st)[1] == 0.0
    gen._unprocessed_sequences = []
    gen._kq_admit_last_projection = (old, 10.4e9)
    gen._prompt_batch = types.SimpleNamespace(
        uids=["u"], prompt_cache=_joined_caches())
    assert gov._demand_bytes(gen, st)[1] == 0.0


def test_dead_arena_entry_is_replaced(rig, monkeypatch):
    # A feeder freed without unregister_arena leaves a dead entry; a new
    # feeder at the same address must still register.
    gen = FakeGen(rows=2)
    arena = _FakeArena(rig, 50e9)
    gen.model = types.SimpleNamespace(_kq_decode_feeder=arena)
    monkeypatch.setattr(_mem_reclaim, "_arena_name", lambda f: "arena:fixed")
    gov.register_cache("arena:fixed", lambda: 0, lambda f: 0)
    gov._ARENA_REFS.pop("arena:fixed", None)     # no live ref: dead entry
    gov._maybe_register_arena(gen)
    assert gov._REG["arena:fixed"][0]() == arena.governor_bytes()
    assert gov._ARENA_REFS["arena:fixed"]() is arena
    gov.unregister_arena(arena)
    assert "arena:fixed" not in gov._REG and "arena:fixed" not in gov._ARENA_REFS


@pytest.fixture
def spec_engine(monkeypatch):
    """The engine that brings a drafter's prefix layer up, with an empty
    governor registry and the layer's default switches."""
    import gmlx.spec.engine as eng

    monkeypatch.setattr(_mem_reclaim, "_REG", {})
    monkeypatch.setattr(_mem_reclaim, "_SPEC_PREFIX_REFS", {})
    monkeypatch.setattr(eng, "_SPEC_APC_DISABLED", False)
    monkeypatch.delenv("GMLX_SPEC_APC_ENTRIES", raising=False)
    monkeypatch.delenv("GMLX_SPEC_APC_BUDGET_MB", raising=False)
    return eng


def _store(cache, start, nbytes):
    """Store a 64-token prompt from ``start`` whose entry pins ``nbytes``:
    its hidden alone, with no KV layers."""
    cache.store(mx.arange(start, start + 64)[None], [],
                mx.zeros((1, nbytes // 4), mx.float32))


def _held(cache, start) -> bool:
    return cache.lookup(mx.arange(start, start + 65)[None]) is not None


def test_the_drafters_prefix_layer_counts_with_the_governor_after_a_store(
        spec_engine):
    """The drafter's second cache holds a whole-prompt snapshot and hidden
    a turn. Its bytes reach the governor from the store on, so the
    kernel floor's share and the evictions see it."""
    cache = spec_engine._get_spec_prefix_cache(types.SimpleNamespace())
    assert gov._registered_bytes() == 0
    _store(cache, 0, 4096)
    assert gov._registered_bytes() == 4096


def test_the_governor_evicts_the_prefix_layer_least_recently_used_first(
        spec_engine):
    """An eviction for a quarter of the bytes takes the entry used longest
    ago, whole, and the governor's count falls by it. A full eviction
    empties the layer."""
    cache = spec_engine._get_spec_prefix_cache(types.SimpleNamespace())
    for start in (0, 100, 200):
        _store(cache, start, 4096)
    assert _held(cache, 0)                  # the first turn is used again
    assert gov._evict_registered(0.25) == 4096
    assert gov._registered_bytes() == 8192
    assert not _held(cache, 100)
    assert _held(cache, 0) and _held(cache, 200)
    assert gov._evict_registered(1.0) == 8192
    assert gov._registered_bytes() == 0 and len(cache) == 0


@pytest.mark.parametrize("read, want", [
    (lambda: gov._registered_bytes(), 5000),
    (lambda: gov._sample_registered(gov._GovState()), 5000),
    (lambda: gov._evict_registered(0.5), 4500),
], ids=["bytes", "sample", "evict"])
def test_a_teardown_inside_a_governor_tick_leaves_the_tick_the_other_caches(
        monkeypatch, read, want):
    """Another model's teardown can unregister its caches while this
    model's tick is inside a registrant. The tick skips the name that is
    gone and still counts or evicts the rest, so its decision stands."""
    monkeypatch.setattr(_mem_reclaim, "_REG", {})

    def teardown_lands(result):
        gov.unregister_cache("b")
        return result

    gov.register_cache("a", lambda: teardown_lands(1000),
                       lambda f: teardown_lands(500))
    gov.register_cache("b", lambda: 2000, lambda f: 2000)
    gov.register_cache("c", lambda: 4000, lambda f: 4000)
    assert read() == want
    assert list(gov._REG) == ["a", "c"]


def test_kernel_floor_reads_every_16_ticks_above_the_floor(rig, monkeypatch):
    # The read is three sysctl calls on the decode step. Above the floor
    # it runs on the first tick and every 16th after; a tick in between
    # reuses the last read.
    reads = []
    monkeypatch.setattr(_mem_policy, "_kernel_unwired",
                        lambda: (reads.append(1), rig["kernel"])[1])
    gen = FakeGen(rows=2)
    for _ in range(33):
        gov._governor_tick(gen)
    assert len(reads) == 3
    assert gov._STATS["kernel_unwired_bytes"] == int(rig["kernel"])


def test_kernel_floor_reads_every_tick_under_the_floor(rig, monkeypatch):
    # A breach is watched tick by tick until a read comes back above the
    # floor; then the slow cadence resumes.
    reads = []
    monkeypatch.setattr(_mem_policy, "_kernel_unwired",
                        lambda: (reads.append(1), rig["kernel"])[1])
    gen = FakeGen(rows=2)
    gov._governor_tick(gen)
    assert len(reads) == 1
    st = gov._state(gen)
    st.kernel_sampled_tick = st.tick_no - 16     # the next tick is due
    rig["kernel"] = 7e9
    gov._governor_tick(gen)                      # breach: sample, reclaim re-read
    n = len(reads)
    assert n >= 2
    gov._governor_tick(gen)                      # still under: read again
    assert len(reads) > n
    n = len(reads)
    rig["kernel"] = 40e9
    gov._governor_tick(gen)                      # the read that clears it
    assert len(reads) > n
    n = len(reads)
    for _ in range(15):
        gov._governor_tick(gen)
    assert len(reads) == n
    gov._governor_tick(gen)
    assert len(reads) == n + 1


def test_kernel_floor_reads_live_near_the_floor_and_under_a_prompt(rig, monkeypatch):
    # Within twice the floor every tick reads; so does a tick with a
    # prompt in flight, since a prompt chunk can wire GBs at once.
    reads = []
    monkeypatch.setattr(_mem_policy, "_kernel_unwired",
                        lambda: (reads.append(1), rig["kernel"])[1])
    gen = FakeGen(rows=2)
    rig["kernel"] = 15e9                         # under 2 x the 8 GB floor
    for _ in range(5):
        gov._governor_tick(gen)
    assert len(reads) == 5
    rig["kernel"] = 40e9
    gov._governor_tick(gen)                      # the read that lifts it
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
    # The tick runs before the step: a one-chunk prompt admitted on the
    # last tick has wired its KV by now, so this tick reads too.
    gen._unprocessed_sequences = []
    gov._governor_tick(gen)
    assert len(reads) == n + 5
    gov._governor_tick(gen)
    assert len(reads) == n + 5
    # A queued prompt the full batch cannot admit runs no chunk: no read.
    gen._unprocessed_sequences = [object()]
    gen.completion_batch_size = len(gen._generation_batch)
    for _ in range(3):
        gov._governor_tick(gen)
    assert len(reads) == n + 5
    gen._unprocessed_sequences = []
    # A request inserted during the step is admitted and, when it fits
    # one chunk, fully prefilled before the step returns: the harvest
    # sees the prompt-time counter move and the next tick reads.
    gov._governor_tick(gen)
    gen._prompt_time_counter += 0.05
    gov._harvest_tick(gen, gen._kq_governor, ([], []))
    gov._governor_tick(gen)
    assert len(reads) == n + 6
    gov._governor_tick(gen)
    assert len(reads) == n + 6


def test_kernel_floor_retries_a_failed_read_next_tick(rig, monkeypatch):
    samples = iter([None, 40e9])          # a third read would raise
    monkeypatch.setattr(_mem_policy, "_kernel_unwired", lambda: next(samples))
    gen = FakeGen(rows=2)
    gov._governor_tick(gen)                      # sysctl failed: None
    assert gen._kq_governor.kernel_last is None
    gov._governor_tick(gen)                      # retried, not reused
    assert gen._kq_governor.kernel_last == 40e9
    gov._governor_tick(gen)                      # above 2 x floor: reused
    assert gen._kq_governor.kernel_last == 40e9


def test_pending_deferred_clear_flushes_before_governor_leaves_green(
    rig, monkeypatch
):
    """A held deferred prompt clear counts against headroom under the wired cap;
    the governor must flush it and re-read headroom before triggering yellow,
    orange, red, or kernel-floor reclaim, while leaving comfortable green ticks
    free to overlap the clear with GPU work."""
    from gmlx.gen import deferred_clear

    held_cache = [4.5e9]
    evictions = []

    def clear_cache():
        rig["head"] += held_cache[0]
        rig["kernel"] += held_cache[0]
        held_cache[0] = 0.0

    monkeypatch.setattr(mx, "clear_cache", clear_cache)
    monkeypatch.setattr(gov.mx, "clear_cache", clear_cache)
    gov.register_cache(
        "apc",
        bytes_fn=lambda: 4e9,
        evict_fn=lambda frac: evictions.append(frac) or 4e9,
    )

    gen = FakeGen(rows=2, rate=500e6, live=2e9)
    # 1. Comfortable green tick: pending deferred clear stays waiting.
    rig["head"] = 50e9 + 0.05 * rig["ws"]
    monkeypatch.setattr(deferred_clear, "_pending", True)
    gov._governor_tick(gen)
    assert gen._kq_governor.band == gov.GREEN
    assert deferred_clear.pending() is True
    assert evictions == []

    # 2. Tight wired-cap tick (0.5 GB free + 4.5 GB held scratch = 5.0 GB free
    #    after clear): without flushing deferred_clear, headroom reads 0.5 GB
    #    and trips ORANGE + APC eviction + throttle. With the fix, it flushes
    #    deferred_clear, re-reads 5.0 GB headroom, and stays GREEN.
    rig["head"] = 0.5e9 + 0.05 * rig["ws"]
    held_cache[0] = 4.5e9
    monkeypatch.setattr(deferred_clear, "_pending", True)
    gov._governor_tick(gen)
    assert not deferred_clear.pending()
    assert gen._kq_governor.band == gov.GREEN
    assert evictions == []
    assert rig["mem_limits"] == []

    # 3. Kernel-floor dip caused by held scratch: flushes and stays GREEN.
    rig["head"] = 50e9 + 0.05 * rig["ws"]
    rig["kernel"] = 6e9  # below 8 GB floor until 4.5 GB scratch is freed
    gen._kq_governor.kernel_last = None
    held_cache[0] = 4.5e9
    monkeypatch.setattr(deferred_clear, "_pending", True)
    gov._governor_tick(gen)
    assert not deferred_clear.pending()
    assert gen._kq_governor.band == gov.GREEN
    assert evictions == []
    assert gov._STATS["kernel_floor_reds"] == 0
