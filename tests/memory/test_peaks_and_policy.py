"""Tests for measured chunk peaks, reclaim ordering, and memory policy."""

from __future__ import annotations

import gc
import time
from types import SimpleNamespace

import mlx.core as mx
import pytest

from gmlx.config import ConfigError, build_config
from gmlx.gen import prefill_decay as pd
from gmlx.memory import ceiling, limits, metrics, peaks, policy, reclaim
from gmlx.serve import tick_guard as tg
from gmlx.stream import table_hold

GiB = 1 << 30
GB = 10**9


class _FakeModel:
    def __init__(self, heads: int = 8):
        self.config = SimpleNamespace(num_attention_heads=heads)


class _FakeBatch:
    def __init__(self, uids: list[int], removed: list[int]):
        self.uids = uids
        self.prompt_cache: list = []
        self._removed = removed

    def __len__(self) -> int:
        return len(self.uids)

    def remove(self, idx: int) -> None:
        if 0 <= idx < len(self.uids):
            self._removed.append(self.uids.pop(idx))


def _fake_gen(rows: int = 2):
    uids = list(range(rows))
    removed: list[int] = []
    batch = _FakeBatch(list(uids), removed)
    def _gen_remove(uid: int) -> bool:
        if uid in batch.uids:
            batch.uids.remove(uid)
            removed.append(uid)
            return True
        return False

    gen = SimpleNamespace(
        _generation_batch=batch if rows > 0 else None,
        _prompt_batch=None,
        _unprocessed_sequences=[],
        completion_batch_size=8,
        model=_FakeModel(),
        removed=removed,
        remove=_gen_remove,
    )
    tg_st = tg._state(gen)
    for u in uids:
        tg_st.ledger[u] = tg._Row([1, 2, 3, 4], 32, {}, None, None)
    return gen


def test_running_request_with_3gb_free_never_fails(monkeypatch):
    """A running request with 3.1 GB free never fails or pauses."""
    failed: list = []
    monkeypatch.setattr(tg, "_row_failed_callbacks", [lambda u, info: failed.append(u)])
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda: 3.1 * GB)
    monkeypatch.setattr(ceiling, "macos_gpu_limit_bytes", lambda: 120.3 * GB)
    monkeypatch.setattr(policy, "_kernel_sample", lambda *a, **k: None)
    monkeypatch.setattr(reclaim, "_maybe_register_apc", lambda g: None)
    monkeypatch.setattr(reclaim, "_maybe_register_arena", lambda g: None)
    monkeypatch.setattr(reclaim, "_maybe_register_snaps", lambda: None)

    gen = _fake_gen(rows=1)
    policy._governor_tick(gen)
    assert failed == []
    assert tg.paused_count() == 0
    assert metrics.readiness_pressure() is False


def test_prompt_with_20gb_free_and_24gb_projected_never_stops(monkeypatch):
    """An estimate of 24 GB against 20 GB free never refuses or stops a prompt."""
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda: 20.0 * GB)
    monkeypatch.setattr(ceiling, "macos_gpu_limit_bytes", lambda: 120.3 * GB)
    monkeypatch.setattr(policy, "_kernel_sample", lambda *a, **k: None)
    monkeypatch.setattr(reclaim, "_maybe_register_apc", lambda g: None)
    monkeypatch.setattr(reclaim, "_maybe_register_arena", lambda g: None)
    monkeypatch.setattr(reclaim, "_maybe_register_snaps", lambda: None)
    monkeypatch.setattr(pd, "_transient_price", lambda *a, **k: 24.0 * GB)

    rg = SimpleNamespace(
        model=_FakeModel(),
        _preprocess_request=lambda p: {"input_ids": [1] * 100_000},
    )
    policy.preflight_prompt_memory(rg, "x" * 200_000)

    pb = SimpleNamespace(uids=[7], model=_FakeModel(), prompt_cache=[], prefill_step_size=1024)
    gen = _fake_gen(rows=0)
    gen._prompt_batch = pb
    gen._kq_admit_last_projection = (time.perf_counter(), 24.0 * GB, (7,))
    failed: list = []
    monkeypatch.setattr(policy, "_fail_prefill_batch", lambda *a: failed.append(a) or True)

    policy._governor_tick(gen)
    assert failed == []
    step = policy._prefill_chunk_guard(pb, 1024)
    assert step == 256


def test_growth_reserve_stays_zero_after_40gb_other_model_load(monkeypatch):
    """Loading another 40 GB model never inflates any admission growth reserve."""
    monkeypatch.delenv("GMLX_ADMIT_RESERVE_GB", raising=False)
    gen = _fake_gen(rows=1)
    gen._kq_step_growth_bytes = 40.0 * GB
    assert policy.admit_reserve_bytes(120.0 * GB, gen, tight=False) == 0.0
    assert policy.admit_reserve_bytes(120.0 * GB, gen, tight=True) == 0.0
    monkeypatch.setenv("GMLX_ADMIT_RESERVE_GB", "10")
    assert policy.admit_reserve_bytes(120.0 * GB, gen) == 0.0


def test_tight_first_chunk_256_doubles_one_tier_to_512_not_1024(monkeypatch):
    """With 0.6 GB free, first chunk cuts to 256 and next doubles one tier to 512."""
    monkeypatch.setenv("GMLX_PREFILL_MIN_STEP", "256")
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda: 0.6 * GB)
    monkeypatch.setattr(ceiling, "macos_gpu_limit_bytes", lambda: 120.3 * GB)
    monkeypatch.setattr(
        pd, "_transient_price", lambda prof, depth, heads, s, *a, **k: 1.0 * GB * (s / 256.0)
    )
    model = _FakeModel()
    batch = SimpleNamespace(uids=[1], model=model, prompt_cache=[], prefill_step_size=1024)

    first = policy._prefill_chunk_guard(batch, 1024)
    assert first == 256

    attn = policy._batch_attn_path(batch)
    peaks.record_peak(model, attn, 256, 256, 0.25 * GB)
    second = policy._prefill_chunk_guard(batch, 1024)
    assert second == 512


def test_planner_fit_ctx_positive_for_456k_layout():
    """Cluster planner reports positive fit_ctx (~456k), never 0, when weights fit."""
    from gmlx.cluster import contract
    from gmlx.cluster.placement import KIND_SPLIT, LayerCosts, Offer, plan_split

    spec = contract.ClusterSpec(n_layers=60, cuts=tuple(range(1, 60)))
    # Per-token KV across 60 layers sized so ~20 GB slack holds ~456,594 tokens.
    bpt_total = 20.0 * GB / 456_594
    per_layer = bpt_total / 60.0
    costs = LayerCosts(
        weights=(2.0 * GB,) * 60,
        kv=(((None, per_layer),),) * 60,
        head_bytes=1.0 * GB,
        overhead_bytes=0,
        overhead_for=lambda o, *, ctx=None, hold_at_cap=False: (
            int((ctx or 0) * 1024) if ctx else 0
        ),
    )
    offers = [
        Offer("studio", int(90.0 * GB), local=True),
        Offer("macbook", int(52.0 * GB)),
    ]
    plan = plan_split(costs, spec, offers, ctx=524_288, width=1, policy="always")
    assert plan.kind == KIND_SPLIT and plan.fits
    assert plan.fit_ctx is not None and plan.fit_ctx > 400_000


def test_concurrent_40gb_spike_discarded_and_chunk_recovers_at_30gb_free(monkeypatch):
    """A 40 GB spike from concurrent work inside gpu_work_scope is discarded,
    so once 30 GB is free the next chunk runs full size rather than staying halved."""
    monkeypatch.setenv("GMLX_PREFILL_MIN_STEP", "256")
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda: 1.5 * GB)
    monkeypatch.setattr(ceiling, "macos_gpu_limit_bytes", lambda: 120.3 * GB)
    monkeypatch.setattr(pd, "_transient_price", lambda *a, **k: 2.0 * GB)

    model = _FakeModel()
    batch = SimpleNamespace(uids=[1], model=model, prompt_cache=[], prefill_step_size=1024)
    resets: list[int] = []
    monkeypatch.setattr(mx, "reset_peak_memory", lambda: resets.append(1))
    monkeypatch.setattr(mx, "get_active_memory", lambda: 10.0 * GB)
    monkeypatch.setattr(mx, "get_peak_memory", lambda: 50.0 * GB)

    # Concurrent image job enters gpu_work_scope overlapping the chunk.
    with peaks.gpu_work_scope("image_job", "image"):
        step1 = policy._prefill_chunk_guard(batch, 1024)
        assert step1 == 256
        bc, ba, op = policy._chunk_mem_before(batch)
        assert resets == []  # skipped reset_peak_memory under concurrency
        policy._record_chunk_growth(batch, 256, bc, ba, op, step_ran=256)

    st = peaks.stats()
    assert st["discarded_concurrent_total"] == 1
    assert st["measured_total"] == 0

    # Once 30 GB is free, fast path runs full 1024 immediately (no latched cap).
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda: 30.0 * GB)
    step2 = policy._prefill_chunk_guard(batch, 1024)
    assert step2 == 1024


def test_fast_path_chunk_relative_not_percentage_on_512gb_studio(monkeypatch):
    """On a 512 GiB Studio with 50 GiB free and a 2 GiB chunk, stays on the
    fast path with zero reset_peak_memory calls."""
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda: 50.0 * GiB)
    monkeypatch.setattr(ceiling, "macos_gpu_limit_bytes", lambda: 384.0 * GiB)
    monkeypatch.setattr(pd, "_transient_price", lambda *a, **k: 2.0 * GiB)
    resets: list[int] = []
    monkeypatch.setattr(mx, "reset_peak_memory", lambda: resets.append(1))

    batch = SimpleNamespace(uids=[1], model=_FakeModel(), prompt_cache=[], prefill_step_size=2048)
    assert policy._prefill_chunk_guard(batch, 2048) == 2048
    assert batch._kq_fast_path is True
    bc, ba, op = policy._chunk_mem_before(batch)
    policy._record_chunk_growth(batch, 2048, bc, ba, op, step_ran=2048)
    assert resets == []
    assert peaks.stats()["fast_path_total"] >= 1


def test_depth_buckets_no_shallower_to_deeper_reuse_and_weakref_cleanup():
    """Depth buckets never exceed 2x width, never reuse shallower into deeper,
    scale unfused peaks conservatively within a bucket, and clean up on GC."""
    assert peaks.depth_bucket(512) == 0
    assert peaks.depth_bucket(1024) == 1
    assert peaks.depth_bucket(2048) == 2
    assert peaks.depth_bucket(4096) == 3
    assert peaks.depth_bucket(1_048_576) == 11

    model = _FakeModel()
    unfused = peaks.attn_path_key(fused=False, rows=1, kv_quant_key=("fp16", 16, 16))
    fused = peaks.attn_path_key(fused=True, rows=1, kv_quant_key=("fp16", 16, 16))
    peaks.record_peak(model, unfused, 1024, 512, 1.0 * GB)
    # Shallower bucket [1k..2k) never applies to deeper [2k..4k).
    assert peaks.lookup_peak(model, unfused, 2048, 512) is None
    # Unfused peak within same bucket [1k..2k) scales linearly (<=2x).
    scaled = peaks.lookup_peak(model, unfused, 1536, 512)
    assert scaled == pytest.approx(1.5 * GB)
    # Different attention path never collides.
    assert peaks.lookup_peak(model, fused, 1536, 512) is None
    assert peaks.stats()["buckets_count"] == 1

    # WeakKeyDictionary drops entries when model is GC'd.
    del model
    gc.collect()
    assert peaks.stats()["buckets_count"] == 0


def test_reclaim_order_shortfall_only_and_step_a_cache_cap_release(monkeypatch):
    """check_step executes Steps a -> b -> c -> d -> e -> solo_fail in order,
    stopping early as soon as room covers need, and releases Step a cache cap
    after 8 clean steps."""
    order: list[str] = []
    room = [0.5 * GB]
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda: room[0])
    monkeypatch.setattr(ceiling, "macos_gpu_limit_bytes", lambda: 100.0 * GB)
    monkeypatch.setattr(policy, "_kernel_sample", lambda *a, **k: None)
    monkeypatch.setattr(reclaim, "_maybe_register_apc", lambda g: None)
    monkeypatch.setattr(reclaim, "_maybe_register_arena", lambda g: None)
    monkeypatch.setattr(reclaim, "_maybe_register_snaps", lambda: None)

    def fake_a(want, **kw):
        order.append("a")
        reclaim.arm_step_a_cache_cap()
        return 0, 0

    def fake_c(want, **kw):
        order.append("c")
        return 0, 0

    def fake_d(want):
        order.append("d")
        return 0, 0

    monkeypatch.setattr(reclaim, "run_step_a", fake_a)
    monkeypatch.setattr(reclaim, "run_step_c", fake_c)
    monkeypatch.setattr(reclaim, "run_step_d", fake_d)
    monkeypatch.setattr(limits, "hold_cache_limit", lambda *a, **k: 0)
    released_caps: list[str] = []
    monkeypatch.setattr(limits, "release_cache_limit", lambda k: released_caps.append(k) or 0)

    gen = _fake_gen(rows=2)
    gen.draft_model = SimpleNamespace()
    # Shortfall persists through a -> b -> c -> d -> e (pauses row 1).
    res = policy.check_step(gen, next_step_need=2.0 * GB)
    assert order == ["a", "c", "d"]
    assert res["stage"] == "e"
    assert res["paused"] == 1
    assert tg.is_paused(1)

    # Now room recovers: 8 consecutive clean steps release the Step a 2 GiB cache cap.
    room[0] = 20.0 * GB
    for _ in range(reclaim.STEP_A_CLEAN_RELEASE_STEPS):
        policy.check_step(gen, next_step_need=0.5 * GB)
    assert reclaim._STEP_A_CAP_KEY in released_caps


def test_step_a_stops_before_c_and_d_when_sufficient(monkeypatch):
    """Shortfall covered by Step a never touches Step c or Step d."""
    order: list[str] = []
    room = [0.2 * GB]
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda: room[0])
    monkeypatch.setattr(policy, "_kernel_sample", lambda *a, **k: None)
    monkeypatch.setattr(reclaim, "_maybe_register_apc", lambda g: None)
    monkeypatch.setattr(reclaim, "_maybe_register_arena", lambda g: None)
    monkeypatch.setattr(reclaim, "_maybe_register_snaps", lambda: None)

    def fake_a(want, **kw):
        order.append("a")
        room[0] = 3.0 * GB
        return int(2.8 * GB), 0

    monkeypatch.setattr(reclaim, "run_step_a", fake_a)
    monkeypatch.setattr(reclaim, "run_step_c", lambda *a, **k: order.append("c") or (0, 0))
    monkeypatch.setattr(reclaim, "run_step_d", lambda *a, **k: order.append("d") or (0, 0))

    gen = _fake_gen(rows=2)
    res = policy.check_step(gen, next_step_need=1.0 * GB)
    assert order == ["a"]
    assert res["ok"] is True and res["stage"] == "a"


def test_check_stage_runs_a_and_c_only_never_d_or_refusal(monkeypatch):
    """Media/RL stage check runs Steps a and c only, never drops prompt caches,
    and never refuses on an estimate."""
    ran: list[str] = []
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda: 1.0 * GB)
    monkeypatch.setattr(reclaim, "run_step_a", lambda w, **kw: ran.append("a") or (0, 0))
    monkeypatch.setattr(reclaim, "run_step_c", lambda w, **kw: ran.append("c") or (0, 0))
    monkeypatch.setattr(reclaim, "run_step_d", lambda w: ran.append("d") or (0, 0))

    assert policy.check_stage(5.0 * GB, "image.vae_decode") is True
    assert ran == ["a", "c"]


def test_check_cache_copy_same_cache_eviction_never_touches_held_tables(monkeypatch):
    """Prompt-cache copy evicts coldest entries from itself and never drops held tables."""
    room = [100.0]
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda: room[0])
    monkeypatch.setattr(reclaim, "_clear_mlx_cache_measured", lambda: 0)
    evicted: list[int] = []
    held_drop_called = []

    class _FakeCache:
        def evict_bytes(self, want: int) -> int:
            evicted.append(want)
            room[0] += want
            return want

    monkeypatch.setattr(
        table_hold,
        "reclaim_held_tables",
        lambda *a, **k: held_drop_called.append(1) or 0,
    )
    assert policy.check_cache_copy(500, cache=_FakeCache()) is True
    assert evicted == [400]
    assert held_drop_called == []


def test_server_reserve_gb_config_and_decimal_bytes():
    """server.reserve_gb defaults to 0.0, converts as decimal GB (1e9), and rejects < 0."""
    cfg = build_config({"server": {"reserve_gb": 12.5}})
    assert cfg.reserve_gb == 12.5
    ceiling.set_server_reserve_gb(cfg.reserve_gb)
    assert ceiling.server_reserve_bytes() == pytest.approx(12.5 * GB)
    assert ceiling.reserve_bytes(128 * GiB) == pytest.approx(12.5 * GB)
    with pytest.raises(ConfigError, match="reserve_gb"):
        build_config({"server": {"reserve_gb": -1.0}})


def test_readiness_pressure_stable_floor_ready_collapsing_not_ready(monkeypatch):
    """Stable sub-floor hold stays ready; collapsing floor or active pause marks not ready."""
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda: 20.0 * GB)
    monkeypatch.setattr(policy, "_kernel_floor_bytes", lambda: 8.0 * GB)
    monkeypatch.setattr(reclaim, "_maybe_register_apc", lambda g: None)
    monkeypatch.setattr(reclaim, "_maybe_register_arena", lambda g: None)
    monkeypatch.setattr(reclaim, "_maybe_register_snaps", lambda: None)
    monkeypatch.setattr(reclaim, "run_step_a", lambda *a, **k: (0, 0))
    monkeypatch.setattr(reclaim, "run_step_c", lambda *a, **k: (0, 0))
    monkeypatch.setattr(reclaim, "run_step_d", lambda *a, **k: (0, 0))

    unw = [7.5 * GB]
    monkeypatch.setattr(policy, "_kernel_unwired", lambda: unw[0])
    gen = _fake_gen(rows=2)

    # First sub-floor dip that stays stable holds without pausing and stays ready.
    policy.check_step(gen, next_step_need=0.0)
    active, stage = policy.readiness_pressure()
    assert active is False and stage == "none"
    assert metrics.readiness_pressure() is False

    # Collapse drops below 25% of floor -> pauses newest row and marks not ready.
    unw[0] = 1.0 * GB
    policy.check_step(gen, next_step_need=0.0)
    active2, stage2 = policy.readiness_pressure()
    assert active2 is True and stage2 == "e"
    assert metrics.readiness_pressure() is True


def test_check_run_chunk_sizes_for_cli(monkeypatch):
    """CLI one-shot chunk guard respects fast path and shrinks on low room."""
    monkeypatch.setenv("GMLX_PREFILL_MIN_STEP", "256")
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda: 0.5 * GB)
    monkeypatch.setattr(
        pd, "_transient_price", lambda prof, depth, heads, s, *a, **k: 2.0 * GB * (s / 2048.0)
    )
    model = _FakeModel()
    assert policy.check_run_chunk(model, [], 2048, 1) == 512

    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda: 50.0 * GB)
    assert policy.check_run_chunk(model, [], 2048, 1) == 2048


def test_decode_feeder_evict_bytes_takes_fewest_steps():
    """DecodeFeeder.evict_bytes walks the ladder down only far enough to cover want."""
    from gmlx.stream.decode_feeder import DecodeFeeder, _PRESSURE_MAX_STEPS

    feeder = object.__new__(DecodeFeeder)
    feeder._layers = [object()]
    feeder._pressure_steps = 0
    feeder._pressure_polls = 5
    feeder._last_step_poll = 0
    feeder._normal_polls = 3
    feeder.arena_bytes = 10 * GB
    steps_bytes = {0: 10 * GB, 1: 8 * GB, 2: 5 * GB, 3: 2 * GB}
    feeder._arena_bytes_at = lambda s: steps_bytes.get(s, 2 * GB)
    shrunk: list[int] = []

    def fake_shrink_now() -> int:
        old = feeder.arena_bytes
        feeder.arena_bytes = feeder._arena_bytes_at(feeder._pressure_steps)
        shrunk.append(feeder._pressure_steps)
        return max(0, old - feeder.arena_bytes)

    feeder._shrink_now = fake_shrink_now

    # Want 1.5 GB -> 1 step (frees 2 GB) is enough.
    assert feeder.evict_bytes(int(1.5 * GB)) == 2 * GB
    assert feeder._pressure_steps == 1 and shrunk == [1]

    # At floor (_PRESSURE_MAX_STEPS), evict_bytes returns 0 without shrinking.
    feeder._pressure_steps = _PRESSURE_MAX_STEPS
    assert feeder.evict_bytes(1 * GB) == 0
    assert shrunk == [1]


def test_macos_headroom_honors_margin(monkeypatch):
    """macos_headroom_bytes respects margin() (tight raised limit / GMLX_GOV_MARGIN)."""
    monkeypatch.setattr(ceiling, "cap_applies", lambda: False)
    monkeypatch.setattr(ceiling, "macos_gpu_limit_bytes", lambda: 100.0 * GB)
    monkeypatch.setattr(ceiling._kernel, "ram_bytes", lambda: 128.0 * GB)
    monkeypatch.setattr(ceiling, "margin", lambda *a, **k: 0.05)
    monkeypatch.setattr(ceiling, "untracked_weight_bytes", lambda: 0.0)
    monkeypatch.setattr(ceiling, "streamed_tracked_bytes", lambda: 0.0)
    monkeypatch.setattr(ceiling, "reserve_bytes", lambda ws: 0.0)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 10 * GB)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 0)
    assert ceiling.macos_headroom_bytes() == pytest.approx(85.0 * GB)


def test_step_c_counts_cross_worker_dropping_without_double_counting(monkeypatch):
    """Step c accounts for cross-worker table drops via dropping() and does not
    double-count post-eviction MLX cache clears."""
    dropped_called: list[int] = []
    held_val = [2 * GB]
    drop_val = [0]

    monkeypatch.setattr(table_hold, "reclaimable_bytes", lambda: held_val[0])
    monkeypatch.setattr(table_hold, "dropping", lambda: drop_val[0])

    def fake_reclaim_held(need, wait=True):
        # Cross-worker drop: returns 0 inline, puts bytes into dropping().
        held_val[0] = 0
        drop_val[0] = 2 * GB
        return 0

    def fake_await():
        dropped_called.append(1)
        got = drop_val[0]
        drop_val[0] = 0
        return got

    monkeypatch.setattr(table_hold, "reclaim_held_tables", fake_reclaim_held)
    monkeypatch.setattr(table_hold, "await_dropping", fake_await)
    monkeypatch.setattr(reclaim, "_clear_mlx_cache_measured", lambda: 2 * GB)
    monkeypatch.setattr(reclaim, "_pool", lambda: None)

    freed, pending = reclaim.run_step_c(2 * GB, wait_tables=True)
    assert dropped_called == [1]
    assert freed == 2 * GB
    assert pending == 0


def test_step_d_evicts_apc_tiers_in_coldest_first_order(monkeypatch):
    """Step d runs APC idle -> decode_snaps -> APC exact -> sidecars ->
    spec_prefix -> anchors -> APC ckpt in strict order."""
    order: list[str] = []

    class _FakeAPC:
        def governor_bytes(self):
            return 10 * GB

        def governor_evict(self, f):
            return 0

        def evict_idle_blocks_bytes(self, want):
            order.append("apc_idle")
            return 100

        def evict_exact_bytes(self, want):
            order.append("apc_exact")
            return 100

        def evict_ckpt_bytes(self, want):
            order.append("apc_ckpt")
            return 100

    apc = _FakeAPC()
    gen = SimpleNamespace(apc_manager=apc)
    reclaim._maybe_register_apc(gen)
    reclaim.register_reclaimable(
        "decode_snaps", "test_snaps", lambda: 100, lambda w: (order.append("decode_snaps") or 100, 0)
    )
    reclaim.register_reclaimable(
        "sidecars", "test_side", lambda: 100, lambda w: (order.append("sidecars") or 100, 0)
    )
    reclaim.register_reclaimable(
        "spec_prefix", "test_spec", lambda: 100, lambda w: (order.append("spec_prefix") or 100, 0)
    )
    reclaim.register_reclaimable(
        "anchors", "test_anc", lambda: 100, lambda w: (order.append("anchors") or 100, 0)
    )
    monkeypatch.setattr(reclaim, "_clear_mlx_cache_measured", lambda: 500)

    freed, pending = reclaim.run_step_d(10_000)
    assert pending == 0
    assert freed == 700
    assert order == [
        "apc_idle",
        "decode_snaps",
        "apc_exact",
        "sidecars",
        "spec_prefix",
        "anchors",
        "apc_ckpt",
    ]


def test_check_cache_copy_clears_mlx_cache_first_and_skips_impossible_eviction(monkeypatch):
    """check_cache_copy clears MLX cache before evicting prompt cache entries
    and never evicts saved prompts when the copy still cannot fit."""
    order: list[str] = []
    room = [100.0]
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda: room[0])

    def fake_clear():
        order.append("clear")
        room[0] += 50.0
        return 50

    monkeypatch.setattr(reclaim, "_clear_mlx_cache_measured", fake_clear)
    evicted: list[int] = []

    class _FakeCache:
        def __init__(self, held: int):
            self.held = held

        def governor_bytes(self) -> int:
            return self.held

        def evict_bytes(self, want: int) -> int:
            order.append(f"evict:{want}")
            f = min(want, self.held)
            self.held -= f
            evicted.append(f)
            room[0] += f
            return f

    # alloc=200, reserve=1000 => need=1200, room after clear=150 => deficit=1050.
    # Cache holds only 500 (< deficit=1050), so must return False with zero evictions.
    c1 = _FakeCache(500)
    assert policy.check_cache_copy(200, cache=c1, reserve_bytes=1000) is False
    assert order == ["clear"]
    assert evicted == []
    assert c1.held == 500

    # When deficit <= alloc and cache holds enough, clears MLX cache first then evicts deficit.
    order.clear()
    room[0] = 100.0
    c2 = _FakeCache(5000)
    assert policy.check_cache_copy(500, cache=c2, reserve_bytes=0) is True
    assert order == ["clear", "evict:350", "clear"]
    assert evicted == [350]


def test_idle_check_step_never_solo_fails_and_prefill_pauses_decode_rows(monkeypatch):
    """Idle check_step with room <= 0 never triggers solo_fail, and
    _prefill_chunk_guard pauses active decode rows before failing a prompt solo."""
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda: -0.5 * GB)
    monkeypatch.setattr(ceiling, "macos_gpu_limit_bytes", lambda: 100.0 * GB)
    monkeypatch.setattr(policy, "_kernel_sample", lambda *a, **k: None)
    monkeypatch.setattr(reclaim, "_maybe_register_apc", lambda g: None)
    monkeypatch.setattr(reclaim, "_maybe_register_arena", lambda g: None)
    monkeypatch.setattr(reclaim, "_maybe_register_snaps", lambda: None)
    monkeypatch.setattr(reclaim, "run_step_a", lambda *a, **k: (0, 0))
    monkeypatch.setattr(reclaim, "run_step_c", lambda *a, **k: (0, 0))
    monkeypatch.setattr(reclaim, "run_step_d", lambda *a, **k: (0, 0))

    idle_gen = _fake_gen(rows=0)
    res = policy.check_step(idle_gen, next_step_need=0.0)
    assert res["ok"] is True and res["stage"] != "solo_fail"

    # Active decode row gets paused during prefill shortfall, freeing room so prompt succeeds.
    room = [-0.5 * GB]
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda: room[0])
    gen = _fake_gen(rows=1)
    orig_pause = tg.pause_newest

    def pause_frees(g, *a, **k):
        uid = orig_pause(g, *a, **k)
        if uid is not None:
            room[0] = 4.0 * GB
        return uid

    monkeypatch.setattr(tg, "pause_newest", pause_frees)
    monkeypatch.setattr(reclaim, "_clear_mlx_cache_measured", lambda: 0)
    pb = SimpleNamespace(uids=[99], model=_FakeModel(), prompt_cache=[], prefill_step_size=256)
    gen._prompt_batch = pb
    policy._CURRENT_GEN.gen = gen
    try:
        step = policy._prefill_chunk_guard(pb, 256)
    finally:
        policy._CURRENT_GEN.gen = None
    assert step == 256
    assert tg.is_paused(0)


def test_readiness_pressure_and_band_clear_after_window_on_idle(monkeypatch):
    """After pressure ages past _PRESSURE_WINDOW_S on an idle server, both
    readiness_pressure() and governor_stats()['band'] return to ready/green."""
    now = [100.0]
    monkeypatch.setattr(policy.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda: 0.5 * GB)

    policy._record_pressure("c", 2.0 * GB)
    assert metrics.readiness_pressure() is True
    assert policy.governor_stats()["band"] == "orange"

    now[0] += policy._PRESSURE_WINDOW_S + 1.0
    assert policy.readiness_pressure() == (False, "none")
    assert policy.governor_stats()["band"] == "green"
    assert metrics.readiness_pressure() is False


def test_choose_chunk_size_does_not_step_up_when_reclaim_active():
    """Unmeasured fallback does not step up above last_succeeded_step under reclaim."""
    model = _FakeModel()
    attn = peaks.attn_path_key(fused=False, rows=1)
    est = lambda t: 2.0 * GB * (t / 256.0)
    # Without reclaim, steps up one tier from 256 -> 512.
    s_clean, _, _, _ = peaks.choose_chunk_size(
        model, attn, 0, 2048, 256, 0.5 * GB, est,
        last_succeeded_step=256, reclaim_active=False,
    )
    assert s_clean == 512
    # Under reclaim, stays at min_step (256).
    s_reclaim, _, _, _ = peaks.choose_chunk_size(
        model, attn, 0, 2048, 256, 0.5 * GB, est,
        last_succeeded_step=256, reclaim_active=True,
    )
    assert s_reclaim == 256


def test_serve_step_uses_batch_gen_model_as_scope_owner(monkeypatch):
    """ResponseGenerator._step scopes gpu_work_scope on batch_gen.model so a
    wrapped VLM model does not discard its own prefill chunk peaks."""
    from gmlx._vendor.mlx_vlm.server.generation import ResponseGenerator

    lm = _FakeModel()
    wrapper = SimpleNamespace(language_model=lm)
    batch_gen = SimpleNamespace(model=lm)
    seen_owners: list = []

    orig_scope = peaks.gpu_work_scope

    def spy_scope(owner, kind="work"):
        seen_owners.append(owner)
        return orig_scope(owner, kind)

    monkeypatch.setattr(peaks, "gpu_work_scope", spy_scope)
    monkeypatch.setattr(ResponseGenerator, "_step_body", lambda self, bg, a, kw: None)

    rg = SimpleNamespace(model=wrapper, _kq_step_no=0)
    ResponseGenerator._step(rg, batch_gen, {})
    assert seen_owners == [lm]


def test_unhashable_nn_module_releases_memory_after_unload():
    """Real mlx.nn.Module subclasses are unhashable; peaks table must not hold
    a strong reference after forget_model(outer) + GC."""
    import weakref
    import mlx.nn as nn

    class _LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = mx.zeros((4, 1024, 1024))  # 16 MB

    class _Outer(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = _LM()

    outer = _Outer()
    mx.eval(outer.parameters())
    ref = weakref.ref(outer.language_model)
    k = peaks.attn_path_key(True, 1)
    peaks.record_peak(outer.language_model, k, 3000, 2048, 1e9)
    assert peaks.stats()["buckets_count"] == 1

    # Unload forgets outer wrapper (matching residency_teardown).
    peaks.forget_model(outer)
    del outer
    gc.collect()
    mx.clear_cache()
    assert ref() is None
    assert peaks.stats()["buckets_count"] == 0


def test_chunk_guard_shrinks_at_governed_stops_at_macos_limit(monkeypatch):
    """On a raised GPU limit with 5% margin, chunk guard shrinks chunks under
    the governed ceiling but stops prompts only at margin 0 (real macOS limit)."""
    monkeypatch.setenv("GMLX_PREFILL_WAIT_S", "0")
    monkeypatch.setenv("GMLX_PREFILL_MIN_STEP", "256")
    state = {"active": int(116 * GB), "cache": 0}
    monkeypatch.setattr(mx, "get_active_memory", lambda: state["active"])
    monkeypatch.setattr(mx, "get_cache_memory", lambda: state["cache"])
    monkeypatch.setattr(mx, "clear_cache", lambda: state.__setitem__("cache", 0))
    monkeypatch.setattr(ceiling, "cap_applies", lambda: False)
    monkeypatch.setattr(ceiling, "macos_gpu_limit_bytes", lambda: 120.26 * GB)
    monkeypatch.setattr(ceiling._kernel, "ram_bytes", lambda: 128.0 * GB)
    monkeypatch.setattr(ceiling, "margin", lambda *a, **k: 0.05)
    monkeypatch.setattr(ceiling, "untracked_weight_bytes", lambda: 0.0)
    monkeypatch.setattr(ceiling, "streamed_tracked_bytes", lambda: 0.0)
    monkeypatch.setattr(policy, "_chunk_est_bytes", lambda b, s: 6 * GB * s / 2048.0)

    batch = SimpleNamespace(
        model=None, prompt_cache=[], uids=[1], prefill_step_size=2048, _inputs_embeds=None
    )
    # 116 GB active on 120.26 GB limit -> governed room is -1.75 GB, real room is +4.26 GB:
    # shrinks to 256 and runs cleanly instead of failing.
    assert policy._prefill_chunk_guard(batch, 2048) == 256

    # Past real 120.26 GB limit -> real room <= 0 -> fails solo prompt.
    state["active"] = int(121 * GB)
    with pytest.raises(policy.PrefillMemoryError):
        policy._prefill_chunk_guard(batch, 2048)


def test_chunk_guard_clears_mlx_cache_before_shrinking(monkeypatch):
    """Step a before Step b: clears MLX reusable buffer cache before shrinking chunks."""
    monkeypatch.setenv("GMLX_PREFILL_WAIT_S", "0")
    state = {"active": int(80 * GB), "cache": int(18 * GB)}
    clears = [0]

    def fake_clear():
        clears[0] += 1
        state["cache"] = 0

    monkeypatch.setattr(mx, "get_active_memory", lambda: state["active"])
    monkeypatch.setattr(mx, "get_cache_memory", lambda: state["cache"])
    monkeypatch.setattr(mx, "clear_cache", fake_clear)
    monkeypatch.setattr(ceiling, "cap_applies", lambda: False)
    monkeypatch.setattr(ceiling, "macos_gpu_limit_bytes", lambda: 100.0 * GB)
    monkeypatch.setattr(ceiling._kernel, "ram_bytes", lambda: 128.0 * GB)
    monkeypatch.setattr(ceiling, "margin", lambda *a, **k: 0.0)
    monkeypatch.setattr(ceiling, "untracked_weight_bytes", lambda: 0.0)
    monkeypatch.setattr(ceiling, "streamed_tracked_bytes", lambda: 0.0)
    monkeypatch.setattr(policy, "_chunk_est_bytes", lambda b, s: 6 * GB * s / 2048.0)

    batch = SimpleNamespace(
        model=None, prompt_cache=[], uids=[1], prefill_step_size=2048, _inputs_embeds=None
    )
    assert policy._prefill_chunk_guard(batch, 2048) == 2048
    assert clears[0] == 1


def test_other_job_allocation_does_not_pause_idle_growth_replies(monkeypatch):
    """Another job allocating 44 GB leaving 5 GB free must not pause replies
    whose own KV cache is not growing."""
    active = [60 * GB]
    monkeypatch.setattr(mx, "get_active_memory", lambda: int(active[0]))
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 0)
    monkeypatch.setattr(mx, "clear_cache", lambda: None)
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda m=None: 109 * GB - active[0])
    monkeypatch.setattr(policy, "_kernel_floor_bytes", lambda: 0.0)
    monkeypatch.setattr(policy, "live_cache_bytes", lambda g: 1 * GB)
    monkeypatch.setattr(policy, "walk_changed_batch", lambda g: None)
    monkeypatch.setattr(policy, "_sample_registered", lambda s: 0.0)
    ran: list[str] = []
    monkeypatch.setattr(reclaim, "run_step_a", lambda *a, **k: ran.append("a") or (0, 0))
    monkeypatch.setattr(reclaim, "run_step_c", lambda *a, **k: ran.append("c") or (0, 0))
    monkeypatch.setattr(reclaim, "run_step_d", lambda *a, **k: ran.append("d") or (0, 0))

    gen = _fake_gen(rows=3)
    for _ in range(3):
        policy._governor_tick(gen)
    active[0] += 44 * GB  # 5 GB still free
    for _ in range(3):
        policy._governor_tick(gen)
    assert ran == []
    assert len(gen._generation_batch) == 3
    assert tg.paused_count() == 0


def test_apc_disk_restore_uses_retain_bytes_for_cache_cap(monkeypatch):
    """Temporary 2x disk-restore peak over memory_max_bytes is allowed when
    retain_bytes == 0 and real headroom is ample, and an over-cap retained
    store returns False without evicting existing entries."""
    from gmlx.cache.apc_manager import GmlxAPCManager

    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda m=None: 60 * GB)
    m = GmlxAPCManager(num_blocks=16, block_size=16)
    m.memory_max_bytes = 5 * GB
    m.memory_reserve_bytes = 0
    m._prefill_reserve_bytes = 0
    m._memory_headroom = lambda: 60 * GB
    assert m._make_room(2 * 3 * GB, retain_bytes=0) is True

    # Over-cap retained store must refuse immediately without evicting.
    evicted = []
    monkeypatch.setattr(m, "governor_bytes", lambda: 4 * GB)
    monkeypatch.setattr(m, "evict_bytes", lambda w: evicted.append(w) or w)
    assert m._make_room(6 * GB, retain_bytes=6 * GB) is False
    assert evicted == []


def test_run_step_a_default_and_check_run_chunk_never_strand_cache_cap(monkeypatch):
    """Default run_step_a and CLI check_run_chunk never arm the 2 GiB cap."""
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda m=None: -0.5 * GB)
    monkeypatch.setattr(pd, "_transient_price", lambda *a, **k: 2.0 * GB)
    reclaim.run_step_a(64_000_000, include_arena=False, include_peer_snapshots=False)
    assert reclaim._STEP_A_CAP_HELD is False
    policy.check_run_chunk(_FakeModel(), [], 2048, 1)
    assert reclaim._STEP_A_CAP_HELD is False


def test_step_c_held_isolation_with_concurrent_drop_before(monkeypatch):
    """When wait_tables=True with real Held() tracking, run_step_c counts only
    its own Held snapshot and never double-counts pre-existing drop_before."""
    class _FakeHeld:
        def __init__(self):
            self.nbytes = 2 * GB
            self._freed = 0
            self._dropping = 0

        def freed(self):
            return self._freed

        def dropping(self):
            return self._dropping

    snap = _FakeHeld()
    monkeypatch.setattr(table_hold, "Held", lambda: snap)
    monkeypatch.setattr(table_hold, "reclaimable_bytes", lambda: 2 * GB)
    monkeypatch.setattr(table_hold, "dropping", lambda: 5 * GB)

    def fake_reclaim_held(need, wait=True):
        snap._dropping = 2 * GB
        return 0

    def fake_await():
        # Global await_dropping includes 3 GB of pre-existing drop_before + our 2 GB = 5 GB.
        snap._freed = 2 * GB
        snap._dropping = 0
        return 5 * GB

    monkeypatch.setattr(table_hold, "reclaim_held_tables", fake_reclaim_held)
    monkeypatch.setattr(table_hold, "await_dropping", fake_await)
    monkeypatch.setattr(reclaim, "_clear_mlx_cache_measured", lambda: 0)
    monkeypatch.setattr(reclaim, "_pool", lambda: None)

    freed, pending = reclaim.run_step_c(2 * GB, wait_tables=True)
    assert freed == 2 * GB
    assert pending == 0


def test_gc_of_model_while_iterating_peaks_lock_never_mutates_dict():
    """GC of a tracked nn.Module while _MODEL_PEAKS is iterated under _LOCK
    must not mutate _MODEL_PEAKS re-entrantly."""
    import mlx.nn as nn

    class _M(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = mx.zeros((2, 2))

    m1 = _M()
    m2 = _M()
    k = peaks.attn_path_key(True, 1)
    peaks.record_peak(m1, k, 2048, 2048, 1e9)
    peaks.record_peak(m2, k, 2048, 2048, 1e9)
    del m1

    with peaks._LOCK:
        seen = 0
        for _mid, (_ref, _tbl) in peaks._MODEL_PEAKS.items():
            gc.collect()
            seen += 1
        assert seen == 2
    assert peaks.stats()["buckets_count"] == 1


def test_chunk_guard_does_not_clear_mlx_cache_when_full_chunk_already_fits(monkeypatch):
    """When room is below 2x chunk estimate (off fast path) but the full chunk
    still fits, _prefill_chunk_guard must not clear MLX's reusable cache."""
    monkeypatch.setenv("GMLX_PREFILL_WAIT_S", "0")
    lim = 120.26 * GB
    # 12 GB free above active, 3 GB in MLX cache -> 9 GB room >= 6 GB chunk (< 12 GB fast path).
    state = {"active": int(lim * 0.95 - 12 * GB), "cache": 0, "clears": 0}

    def fake_clear():
        state["cache"] = 0
        state["clears"] += 1

    monkeypatch.setattr(mx, "get_active_memory", lambda: state["active"])
    monkeypatch.setattr(mx, "get_cache_memory", lambda: state["cache"])
    monkeypatch.setattr(mx, "clear_cache", fake_clear)
    monkeypatch.setattr(ceiling, "cap_applies", lambda: False)
    monkeypatch.setattr(ceiling, "macos_gpu_limit_bytes", lambda: lim)
    monkeypatch.setattr(ceiling._kernel, "ram_bytes", lambda: 128.0 * GB)
    monkeypatch.setattr(ceiling, "margin", lambda *a, **k: 0.05)
    monkeypatch.setattr(ceiling, "untracked_weight_bytes", lambda: 0.0)
    monkeypatch.setattr(ceiling, "streamed_tracked_bytes", lambda: 0.0)
    monkeypatch.setattr(policy, "_chunk_est_bytes", lambda b, t: 6 * GB * t / 2048.0)
    monkeypatch.setattr(policy, "_remaining_cols", lambda b, t: t)

    batch = SimpleNamespace(
        uids=[1], prompt_cache=[], model=SimpleNamespace(), prefill_step_size=2048
    )
    sizes = []
    for _ in range(40):
        sizes.append(policy._prefill_chunk_guard(batch, 2048))
        state["cache"] = int(3.0 * GB)
    assert sizes == [2048] * 40
    assert state["clears"] == 0
