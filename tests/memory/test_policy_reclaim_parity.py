"""Policy parity, reclaim-registry, lazy-import, and table_readahead RLock tests."""

from __future__ import annotations

import collections
import subprocess
import sys
import threading
import types

import pytest

from gmlx.memory import ceiling, kernel, metrics, policy, reclaim

GiB = 1 << 30
GB = 10**9


def test_memory_reclaim_and_policy_do_not_import_mlx():
    """Importing gmlx.memory, reclaim, or policy stays MLX-free."""
    code = (
        "import sys, gmlx.memory, gmlx.memory.reclaim, gmlx.memory.policy; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr


def test_table_readahead_rlock_allows_reentrant_close_and_clears_busy(
    tmp_path, monkeypatch
):
    """_SAMPLE_LOCK is an RLock so a GC finalizer calling close() on the same
    thread inside table_cache_bytes() does not deadlock, and an error inside
    _sample_resident() never leaves busy=True."""
    from gmlx.stream import table_readahead as tra

    assert isinstance(tra._SAMPLE_LOCK, type(threading.RLock()))
    f = tmp_path / "t.bin"
    page = 16384
    f.write_bytes(b"\x01" * (2 * page))
    ra = tra.TableReadAhead(str(f), 0, 2, page, lambda ids: None, workers=1)
    try:
        # Re-entering _SAMPLE_LOCK on the same thread via close() must not block.
        with tra._SAMPLE_LOCK:
            ra.close()
        assert tra.table_cache_bytes() is None

        # An error raised inside _sample_resident() always resets busy=False.
        ra2 = tra.TableReadAhead(str(f), 0, 2, page, lambda ids: None, workers=1)
        try:
            monkeypatch.setattr(
                ra2, "resident_bytes", lambda: (_ for _ in ()).throw(OSError("boom"))
            )
            with tra._SAMPLE_LOCK:
                tra._SAMPLE["busy"] = True
            tra._sample_resident()
            with tra._SAMPLE_LOCK:
                assert tra._SAMPLE["busy"] is False
        finally:
            ra2.close()
    finally:
        ra.close()


def test_unified_reclaim_registry_covers_all_cache_families(monkeypatch):
    """Anchors, sidecars, audio_rows, table_hold, peer_snapshots, and
    peer_segments register in reclaim._PARTICIPANTS without altering legacy
    governor _REG eviction."""
    from gmlx.cache import snapshot
    from gmlx.serve.patches import native_audio
    from gmlx.stream import table_hold

    monkeypatch.setattr(reclaim, "_REG", {})
    monkeypatch.setattr(reclaim, "_PARTICIPANTS", {})
    monkeypatch.setattr(reclaim, "_APC_REFS", {})
    monkeypatch.setattr(reclaim, "_snapshots", None)
    monkeypatch.setattr(native_audio, "_CACHES", {})

    class _FakeMgr:
        def __init__(self):
            self.lock = threading.RLock()
            self._kq_anchor_cache = collections.OrderedDict(
                [("a1", (object(), 200)), ("a2", (object(), 300))]
            )
            self._kq_sidecar_cache = collections.OrderedDict(
                [("s1", [types.SimpleNamespace(state=[types.SimpleNamespace(nbytes=150)])])]
            )

        def governor_bytes(self):
            return 1000

        def governor_evict(self, frac):
            return int(1000 * frac)

    mgr = _FakeMgr()
    gen = types.SimpleNamespace(apc_manager=mgr)
    reclaim._maybe_register_apc(gen)
    kinds = {k for _n, k, _b, _e in reclaim.reclaimables()}
    assert {"apc", "anchors", "sidecars"} <= kinds
    assert list(reclaim._REG.keys()) == [reclaim._apc_name(mgr)]

    # Verify evict_side_index_bytes frees coldest entries and validates `what`.
    assert snapshot.evict_side_index_bytes(mgr, "anchors", 150) == 200
    assert list(mgr._kq_anchor_cache.keys()) == ["a2"]
    assert snapshot.evict_side_index_bytes(mgr, "anchor", 100) == 300
    assert list(mgr._kq_anchor_cache.keys()) == []
    with pytest.raises(ValueError, match="unknown side index"):
        snapshot.evict_side_index_bytes(mgr, "bogus", 100)

    # _maybe_register_apc is idempotent: repeat ticks do not reallocate closures.
    anc_before = reclaim._PARTICIPANTS[f"anchors:{id(mgr)}"]
    reclaim._maybe_register_apc(gen)
    assert reclaim._PARTICIPANTS[f"anchors:{id(mgr)}"] == anc_before

    # Byte-targeted adapter on legacy register_cache participants returns (freed, pending).
    apc_entry = [e for e in reclaim.reclaimables("apc") if e[0] == reclaim._apc_name(mgr)][0]
    assert apc_entry[3](500) == (500, 0)

    # Audio rows registration and eviction.
    class _Model:
        pass

    m = _Model()
    rc = native_audio.row_cache(m)
    rc.put("d1", 16000, types.SimpleNamespace(nbytes=128), None)
    rc.put("d2", 16000, types.SimpleNamespace(nbytes=256), None)
    assert any(k == "audio_rows" for _n, k, _b, _e in reclaim.reclaimables())
    assert native_audio.evict_bytes(100) == 128
    assert rc.bytes == 256

    # Held table registration.
    table_hold.hold(m, 4096)
    try:
        assert any(k == "table_hold" for _n, k, _b, _e in reclaim.reclaimables())
    finally:
        table_hold.released(m)

    # Peer snapshots + peer segments registration (normalized (freed, pending) tuple).
    store = types.SimpleNamespace(
        nbytes=lambda: 512,
        pending=lambda owner=reclaim.ANY: 0,
        evict=lambda want, owner=None: (min(want, 512), 0),
    )
    reclaim.set_snapshot_store(store)
    try:
        p_entries = {k: efn for _n, k, _b, efn in reclaim.reclaimables()}
        assert {"peer_snapshots", "peer_segments"} <= set(p_entries)
        assert p_entries["peer_snapshots"](200) == (200, 0)
    finally:
        reclaim.set_snapshot_store(None)

    reclaim.unregister_apc(mgr)
    assert not any(k in ("apc", "anchors", "sidecars") for _n, k, _b, _e in reclaim.reclaimables())


def test_wait_for_macos_room_and_credit_pending_respect_governor_arg(monkeypatch):
    """Passing a custom governor stub to _credit_pending / _wait_for_macos_room
    uses the stub's hooks rather than silently calling policy globals."""
    clears = []
    reads = [(-40.0, 100.0), (50.0, 100.0)]

    class _StubGov:
        def _clear_cache(self):
            clears.append(1)

        def _headroom_and_ws(self, margin):
            assert margin == 0.0
            return reads.pop(0) if reads else (50.0, 100.0)

        def _shed_pending(self):
            return 25

    stub = _StubGov()
    assert policy._credit_pending(100.0, stub) == 125.0
    monkeypatch.setattr(policy, "_poll_sleep", lambda _s: None)
    monkeypatch.setenv("GMLX_PREFILL_WAIT_S", "1.0")
    head, ws = policy._wait_for_macos_room(stub, -5.0, 100.0)
    assert head == 75.0 and ws == 100.0 and len(clears) == 2


def test_policy_and_metrics_readiness_and_shim_parity(monkeypatch):
    """Core memory policy gates, readiness_pressure, and compat shims return
    identical answers to the moved modules."""
    from gmlx.serve import capacity, governor, idle_release, mem_preflight, memory

    # readiness_pressure matches governor band.
    monkeypatch.setattr(policy, "governor_stats", lambda: {"band": "green"})
    assert metrics.readiness_pressure() is False
    monkeypatch.setattr(policy, "governor_stats", lambda: {"band": "yellow"})
    assert metrics.readiness_pressure() is False
    monkeypatch.setattr(policy, "governor_stats", lambda: {"band": "orange"})
    assert metrics.readiness_pressure() is True
    monkeypatch.setattr(policy, "governor_stats", lambda: {"band": "red"})
    assert metrics.readiness_pressure() is True

    # over_budget & check_boot_table_fit parity through capacity shim.
    monkeypatch.setattr(ceiling, "overcommit", lambda: False)
    monkeypatch.setattr(ceiling, "working_budget_bytes", lambda: 50.0 * GB)
    assert capacity.over_budget(40 * GB) is None
    assert capacity.over_budget(60 * GB) == 50.0 * GB
    with pytest.raises(RuntimeError, match="model weights do not fit"):
        policy.check_boot_table_fit(
            {
                "overcommit": False,
                "max_ctx": {1: 0},
                "weight_bytes": 60 * GB,
                "reserve_bytes": 2 * GB,
                "budget_bytes": 50 * GB,
                "working_set_bytes": 64 * GB,
                "margin": 0.05,
            },
            "test-model",
        )

    # check_tool_fit exits 2 on unfit estimate and passes on fit estimate.
    policy.check_tool_fit({"fits": True}, lambda e: "nope")
    with pytest.raises(SystemExit) as exc:
        policy.check_tool_fit({"fits": False}, lambda e: "does not fit")
    assert exc.value.code == 2

    # Compat shim symbols delegate to gmlx.memory.
    assert governor.governor_stats() == metrics.governor_stats()
    assert idle_release.keep_buffers() == policy.keep_buffers()
    assert memory.Projection is policy.Projection
    assert mem_preflight.available_drained_bytes() == policy.available_drained_bytes()
    assert kernel.armed_kernel_floor_bytes() == 0.0 or isinstance(
        kernel.armed_kernel_floor_bytes(), float
    )
