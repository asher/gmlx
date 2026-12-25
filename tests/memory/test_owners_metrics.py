"""Tests for gmlx.memory.owners, gmlx.memory.metrics, Prometheus rendering, and table_cache_bytes."""

from __future__ import annotations

from gmlx.memory import policy as _mem_policy
from gmlx.memory import reclaim as _mem_reclaim
import threading
import types

import mlx.core as mx

import gmlx._vendor.mlx_vlm.server as vlm_server
import gmlx.memory.policy as gov
import gmlx.serve.image_service as image_service
import gmlx.serve.image_steps as image_steps
import gmlx.serve.patches.native_audio as native_audio
import gmlx.serve.video_service as video_service
import gmlx.stream.installs as installs
from gmlx.memory import ceiling, kernel, limits, metrics, owners
from gmlx.serve.patches.capacity_routes import flatten_prometheus

GiB = 1 << 30
MiB = 1 << 20


def _setup_owners(monkeypatch, live_kv: int | None = 6 * GiB):
    pool = types.SimpleNamespace(
        governor_bytes=lambda: 10 * GiB,
        memory_max_bytes=24 * GiB,
        lock=threading.RLock(),
    )
    layer = types.SimpleNamespace(
        governor_bytes=lambda: 2 * GiB,
        _max_bytes=8 * GiB,
        _lock=threading.RLock(),
    )
    arena = types.SimpleNamespace(arena_bytes=5 * GiB, nominal_bytes=9 * GiB)
    ring = types.SimpleNamespace(held_bytes=lambda: (1 * GiB, 2 * GiB))
    monkeypatch.setattr(_mem_policy, "governor_enabled", lambda: True)
    monkeypatch.setattr(
        _mem_reclaim,
        "registered_holders",
        lambda kind: {"apc": [pool], "spec_prefix": [layer]}.get(kind, []),
    )
    monkeypatch.setattr(installs, "live_arenas", lambda: [arena])
    monkeypatch.setattr(installs, "live_rings", lambda: [ring])
    monkeypatch.setattr(vlm_server, "_kq_residency_pool", None, raising=False)
    monkeypatch.setattr(image_steps.STATE, "runs", {})
    monkeypatch.setattr(native_audio, "_CACHES", {})
    monkeypatch.setattr(ceiling, "tracked_weight_bytes", lambda: 40.0 * GiB)
    monkeypatch.setattr(_mem_policy, "live_kv_bytes", lambda: live_kv)
    monkeypatch.setattr(
        _mem_reclaim,
        "evicted_by_kind",
        lambda: {"apc": (3, 7 * GiB), "arena": (1, GiB)},
    )
    import gmlx.cache.snapshot as snapshot

    monkeypatch.setattr(snapshot, "snapshot_ring_bytes", lambda: 0)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 67 * GiB)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 4 * GiB)
    monkeypatch.setitem(limits._GIVEN, "cache", 6 * GiB)
    monkeypatch.setitem(limits._HOLDER_NOW, "cache", "startup")
    return pool


def test_owners_view_accounts_for_active_memory_and_nonblocking_lock(monkeypatch):
    pool = _setup_owners(monkeypatch)
    rows, unowned = owners.owners_view()
    by = {r["owner"]: r for r in rows}
    assert by["weights"]["bytes"] == 40 * GiB
    assert by["prompt_cache"] == {
        "owner": "prompt_cache",
        "bytes": 10 * GiB,
        "room_bytes": 24 * GiB,
        "evictable": True,
        "evictions_total": 3,
        "evicted_bytes_total": 7 * GiB,
    }
    assert by["prefill_ring"]["bytes"] == 1 * GiB
    assert by["prefill_ring"]["room_bytes"] == 2 * GiB
    assert by["buffer_cache"]["bytes"] == 4 * GiB
    assert by["buffer_cache"]["room_bytes"] == 6 * GiB
    # 67 - (40 + 6 + 10 + 2 + 5 + 1) = 3 GiB
    assert unowned == 3 * GiB

    # While pool.lock is held by an active store, owners_view does not block
    # and returns the last read value (10 GiB).
    pool.governor_bytes = lambda: 14 * GiB
    holding, release = threading.Event(), threading.Event()

    def hold_lock():
        with pool.lock:
            holding.set()
            release.wait(10)

    t = threading.Thread(target=hold_lock, daemon=True)
    t.start()
    try:
        assert holding.wait(10)
        rows2, _ = owners.owners_view()
        assert {r["owner"]: r["bytes"] for r in rows2}["prompt_cache"] == 10 * GiB
    finally:
        release.set()
        t.join(10)
    rows3, unowned3 = owners.owners_view()
    assert {r["owner"]: r["bytes"] for r in rows3}["prompt_cache"] == 14 * GiB
    assert unowned3 == -1 * GiB


def test_machine_view_and_memory_view_schema(monkeypatch):
    _setup_owners(monkeypatch)
    monkeypatch.setattr(
        kernel,
        "snapshot",
        lambda: {"wired": 70 * GiB, "compressor": 3 * GiB, "filebacked": 20 * GiB},
    )
    monkeypatch.setattr(kernel, "unwired_bytes", lambda: 50 * GiB)
    monkeypatch.setattr(kernel, "ram_bytes", lambda: float(128 * GiB))
    monkeypatch.setattr(kernel, "wired_limit_mb", lambda: 0)
    monkeypatch.setattr(ceiling, "working_set_bytes", lambda: float(96 * GiB))
    monkeypatch.setattr(ceiling, "own_wired_bytes", lambda: float(61 * GiB))
    monkeypatch.setattr(ceiling, "_CAP", False)

    view = metrics.memory_view()
    assert view["ceiling_bytes"] == 96 * GiB
    assert view["ceiling_term"] == "macos_gpu_limit"
    assert view["macos_gpu_limit_bytes"] == 96 * GiB
    assert view["reserve_bytes"] == 0
    assert view["own_wired_planned_bytes"] == 61 * GiB
    assert view["pressure_active"] is False
    assert view["pressure_stage"] == "none"
    assert set(view["peaks"]) == {
        "measured_total",
        "discarded_concurrent_total",
        "discarded_short_total",
        "fast_path_total",
        "buckets_count",
    }
    assert set(view["reclaim"]) == {
        "step_a_runs_total",
        "step_a_freed_bytes_total",
        "step_b_runs_total",
        "step_c_runs_total",
        "step_c_freed_bytes_total",
        "step_d_runs_total",
        "step_d_freed_bytes_total",
        "step_e_runs_total",
        "solo_failures_total",
    }
    assert set(view["paused"]) == {
        "current",
        "paused_total",
        "resumed_total",
        "skipped_speech_total",
        "wait_seconds_total",
        "wait_seconds_max",
    }
    assert set(view["peer_reclaim"]) == {
        "requests_total",
        "freed_bytes_total",
        "failures_total",
        "served_total",
        "served_freed_bytes_total",
    }
    assert view["machine"] == {
        "wired_bytes": 70 * GiB,
        "unwired_bytes": 50 * GiB,
        "compressor_bytes": 3 * GiB,
        "file_backed_bytes": 20 * GiB,
        "outside_wired_bytes": 9 * GiB,
    }
    assert set(view["limits"]) == {
        "wired_bytes",
        "wired_holder",
        "memory_bytes",
        "memory_holder",
        "cache_bytes",
        "cache_holder",
    }

    # Prometheus rendering preserves owner labels and emits all numeric gauges.
    payload = {
        "server": {
            "memory": view,
            "governor": gov.governor_stats(),
            "metrics": {"section_errors_total": 0},
        }
    }
    prom = flatten_prometheus(payload)
    assert 'gmlx_memory_owners_bytes{owner="prompt_cache"}' in prom
    assert 'gmlx_memory_owners_bytes{owner="weights"}' in prom
    assert "gmlx_memory_ceiling_bytes " in prom
    assert "gmlx_memory_macos_gpu_limit_bytes " in prom
    assert "gmlx_memory_machine_file_backed_bytes " in prom
    assert "gmlx_memory_machine_outside_wired_bytes " in prom
    assert "gmlx_memory_limits_wired_bytes " in prom
    assert "gmlx_governor_kernel_floor_bytes " in prom
    assert "gmlx_governor_kernel_floor_actions_total " in prom
    assert "gmlx_metrics_section_errors_total 0" in prom


def test_memory_view_isolates_failing_section_and_counts_error(monkeypatch):
    _setup_owners(monkeypatch)
    monkeypatch.setattr(owners, "machine_view", lambda: (_ for _ in ()).throw(OSError("no mach")))
    failed: list[str] = []
    view = metrics.memory_view(failed.append)
    assert "machine" not in view
    assert "owners" in view
    assert failed == ["memory.machine"]


def test_media_cache_figures_and_audio_row(monkeypatch):
    from gmlx.image import api

    _setup_owners(monkeypatch)
    image = image_service.ServedImage(
        api.ImagePipeline(dit=None, family=None, variant="v"), None, None, None
    )
    image.pipe.adapters.put("pair", object(), 300 * MiB)
    image.pipe.conditionings.put("prompt", object(), 40 * MiB)
    video = video_service.ServedVideo(
        api.ImagePipeline(dit=None, family=None, variant="v"),
        None,
        video_service.VideoEntryPlan(
            footprint=0,
            family="h3",
            variant="fl2va",
            size=(64, 64),
            frames=5,
            steps=8,
            shifts={"video": 6.0, "audio": 3.0},
            dit_bytes=0,
            encoder_bytes=0,
            vae_bytes=0,
            audio_vae_bytes=0,
            captions=16 * MiB,
        ),
    )
    video.captions[("p", "t")] = types.SimpleNamespace(nbytes=4 * MiB)
    entries = (
        types.SimpleNamespace(pipeline=image),
        types.SimpleNamespace(pipeline=video),
    )
    monkeypatch.setattr(
        vlm_server,
        "_kq_residency_pool",
        types.SimpleNamespace(figures=types.SimpleNamespace(entries=entries)),
    )
    clips = native_audio._RowCache(cap=512 * MiB)
    clips.put("clip", 16000, types.SimpleNamespace(nbytes=32 * MiB), None)
    monkeypatch.setattr(native_audio, "_CACHES", {1: clips})

    rows, _ = owners.owners_view()
    by = {r["owner"]: r for r in rows}
    assert by["media_adapters"]["bytes"] == 300 * MiB
    assert by["media_caches"]["bytes"] == 44 * MiB
    assert by["audio_rows"]["bytes"] == 32 * MiB
    assert by["audio_rows"]["room_bytes"] == 512 * MiB


def test_table_cache_bytes_samples_in_background_and_clears_on_close(tmp_path):
    from gmlx.stream import table_readahead as tra

    assert tra.table_cache_bytes() is None
    f = tmp_path / "table.bin"
    page = 16384
    f.write_bytes(b"\x01" * (4 * page))
    ra = tra.TableReadAhead(str(f), 0, 4, page, lambda ids: None, workers=1)
    try:
        res = ra.resident_bytes()
        assert res is not None and 0 <= res <= 4 * page
        # Trigger background sample and wait for it to land cleanly.
        tra._sample_resident()
        got = tra.table_cache_bytes()
        assert got is not None and 0 <= got <= 4 * page
    finally:
        ra.close()
    assert ra.resident_bytes() is None
    assert tra.table_cache_bytes() is None


def test_table_cache_bytes_discards_stale_sample_across_close_reopen(
    tmp_path, monkeypatch
):
    """If ra1 closes and ra2 opens while _sample_resident() is running, ra1's
    stale byte total is discarded instead of reported for ra2."""
    import threading

    from gmlx.stream import table_readahead as tra

    page = 16384
    f1 = tmp_path / "t1.bin"
    f2 = tmp_path / "t2.bin"
    f1.write_bytes(b"\x01" * (4 * page))
    f2.write_bytes(b"\x02" * (2 * page))
    ra1 = tra.TableReadAhead(str(f1), 0, 4, page, lambda ids: None, workers=1)
    entered = threading.Event()
    proceed = threading.Event()

    def slow_resident():
        entered.set()
        proceed.wait(10)
        return 4 * page

    monkeypatch.setattr(ra1, "resident_bytes", slow_resident)
    t = threading.Thread(target=tra._sample_resident)
    t.start()
    ra2 = None
    try:
        assert entered.wait(10)
        ra1.close()
        ra2 = tra.TableReadAhead(str(f2), 0, 2, page, lambda ids: None, workers=1)
        proceed.set()
        t.join(10)
        with tra._SAMPLE_LOCK:
            assert tra._SAMPLE["bytes"] is None
            assert tra._SAMPLE["at"] is None
            assert tra._SAMPLE["busy"] is False
    finally:
        proceed.set()
        t.join(10)
        ra1.close()
        if ra2 is not None:
            ra2.close()


def test_direct_arm_kernel_floor_syncs_governor_mirror(monkeypatch):
    from gmlx.memory import kernel
    from gmlx.memory import policy as governor

    monkeypatch.setattr(kernel, "_ARMED_FLOOR", kernel._ARMED_FLOOR)
    monkeypatch.setattr(
        kernel, "_FLOOR_DISABLED_REASON", kernel._FLOOR_DISABLED_REASON
    )
    monkeypatch.setattr(_mem_policy, "_ARMED_FLOOR", governor._ARMED_FLOOR)
    monkeypatch.setattr(kernel, "kernel_floor_bytes", lambda: 3e9)
    monkeypatch.setattr(kernel, "selfcheck", lambda: None)
    armed, _ = kernel.arm_kernel_floor()
    assert armed == 3e9
    assert governor.armed_kernel_floor_bytes() == 3e9

    monkeypatch.setattr(kernel, "kernel_floor_bytes", lambda: 0.0)
    armed, _ = kernel.arm_kernel_floor()
    assert armed == 0.0
    assert governor.armed_kernel_floor_bytes() == 0.0


def test_governor_stats_drops_dead_counters_and_keeps_live_fields():
    stats = gov.governor_stats()
    dropped = {
        "yellow_entries",
        "orange_evictions",
        "orange_retires",
        "retires_deferred",
        "removals_refused",
        "red_failures",
        "victim_repeats",
        "sheds_suppressed",
        "shortfall_evictions",
        "kernel_floor_reds",
    }
    assert dropped.isdisjoint(stats.keys())
    kept = {
        "band",
        "band_changed_at",
        "last_action",
        "last_recovered_bytes",
        "kernel_floor",
        "kernel_floor_bytes",
        "kernel_floor_actions_total",
        "kernel_floor_released_bytes_total",
        "kernel_floor_last",
        "kernel_unwired_bytes",
        "kernel_free_page_waiters",
        "outside_wired_bytes",
    }
    assert kept.issubset(stats.keys())


def test_governor_stats_band_projects_readiness_pressure(monkeypatch):
    import gmlx.serve.tick_guard as tg

    gov.reset_pressure_state()
    monkeypatch.setattr(tg, "paused_count", lambda: 1)
    assert gov.readiness_pressure() == (True, "e")
    assert gov.governor_stats()["band"] == "red"

    monkeypatch.setattr(tg, "paused_count", lambda: 0)
    gov._record_pressure("kernel_floor", 1e9, collapsing=False)
    assert gov.readiness_pressure() == (False, "kernel_floor")
    assert gov.governor_stats()["band"] == "yellow"

    gov._record_pressure("kernel_floor", 1e9, collapsing=True)
    assert gov.readiness_pressure() == (True, "kernel_floor")
    assert gov.governor_stats()["band"] == "orange"

    gov.reset_pressure_state()
    assert gov.governor_stats()["band"] == "green"


def test_check_rl_fit_counts_lora_opt_and_uses_warning_wording():
    import pytest

    from gmlx.tune.rl_preflight import RLMemoryRefused

    plan_warn = types.SimpleNamespace(
        working_budget=20 * GiB, base_bytes=12 * GiB, lora_opt_bytes=4 * GiB
    )
    seen: list[str] = []
    gov.check_rl_fit(
        plan_warn,
        "RL memory preflight refused: estimated peak 24.00 GiB",
        log_fn=seen.append,
    )
    assert seen and "RL memory preflight warning:" in seen[0]
    assert "refused:" not in seen[0]

    plan_refuse = types.SimpleNamespace(
        working_budget=20 * GiB, base_bytes=16 * GiB, lora_opt_bytes=5 * GiB
    )
    with pytest.raises(RLMemoryRefused):
        gov.check_rl_fit(plan_refuse, "RL memory preflight refused: over budget")


def test_video_plan_known_weight_peak_includes_tower_and_encoder_bytes():
    from gmlx.video.memfit import VideoPlan

    vp = VideoPlan(
        phases={"encode": 10 * GiB, "denoise": 8 * GiB},
        terms={
            "encode": {"encoder": 4 * GiB, "tower": 5 * GiB, "prompt": 1 * GiB},
            "denoise": {"dit": 7 * GiB, "lora": 1 * GiB, "step": 1 * GiB},
        },
        budget=12 * GiB,
        rows=100,
        encoder_bytes=11 * GiB,
    )
    assert vp.known_weight_peak == 11 * GiB

    vp_tower = VideoPlan(
        phases={"encode": 12 * GiB, "denoise": 8 * GiB},
        terms={
            "encode": {"encoder": 5 * GiB, "tower": 6 * GiB, "prompt": 1 * GiB},
            "denoise": {"dit": 7 * GiB, "lora": 1 * GiB, "step": 1 * GiB},
        },
        budget=12 * GiB,
        rows=100,
        encoder_bytes=7 * GiB,
    )
    assert vp_tower.known_weight_peak == 11 * GiB
