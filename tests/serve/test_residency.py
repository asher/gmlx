#!/usr/bin/env python3
"""Residency pool: weight-byte budget eviction (+ pinning, count cap, per-context
resolution). CPU-only - fake stock load/teardown and injected footprints, so no
GPU, no model files, no mlx_vlm.server mutation."""
from __future__ import annotations

from gmlx.memory import policy as _mem_policy
from gmlx.memory import reclaim as _mem_reclaim
from contextvars import copy_context
from types import SimpleNamespace

import os
import threading

import pytest

from gmlx.serve.residency import (  # noqa: E402
    _BusyHold,
    _GenerationGuard,
    _ResidencyPool,
    _RuntimeProxy,
    _active_entry,
    _active_hold,
    _build_scratch,
    _Scratch,
)

# A Mac of 64 GB: the pool juggles models of 10 to 22 GB.
pytestmark = pytest.mark.host_gb(64)

GB = 1024**3


class _FakeOriginal:
    def __init__(self):
        self.metrics = "METRICS"


def make_pool(budget_gb, footprints_gb, pinned=(), max_models=None):
    """A pool wired to fake stock loaders; ``footprints_gb`` maps model_path ->
    size in GB (the injected on-disk footprint)."""
    proxy = _RuntimeProxy(_FakeOriginal())
    teardowns = []

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        proxy.apc_manager = f"APC:{model_path}"
        proxy.response_generator = f"RG:{model_path}"
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": f"M:{model_path}",
        }

    def fake_stock_unload():
        teardowns.append(proxy.model_cache.get("model_path"))
        return True

    pool = _ResidencyPool(
        proxy,
        fake_stock_get,
        fake_stock_unload,
        int(budget_gb * GB),
        pinned,
        max_models=max_models,
        footprint_fn=lambda p: int(footprints_gb[p] * GB),
    )
    return proxy, pool, teardowns


def acquire(pool, path):
    """Acquire + immediately release the in-flight hold - models a request that
    has already finished, so LRU tests see idle (evictable) entries. The busy
    tests call ``pool.acquire`` directly to keep the hold."""
    entry = pool.acquire(path, None, "auto")
    pool.release(entry)
    _active_entry.set(entry)
    return entry


def resident(pool):
    return {e["model_path"] for e in pool.stats()["resident"]}


def busy_count(pool, path):
    return next(e["busy"] for e in pool.stats()["resident"]
                if e["model_path"] == path)


def split_resolver(pool, drain_at=None):
    """A pooled resolver over ``pool`` for the route tests, as the
    server's seam is: its hold rides ``_active_hold`` and a deferred load
    is the typed 503. Call ``drain_at`` finds the first entry it handed
    out draining, as a follower's drain marks a split model between the
    warm and the handler's own resolve. Returns the resolver and the
    entries it handed out."""
    from gmlx.serve.capacity import LoadDeferred
    from gmlx.serve.residency import _http_from_load_deferred

    got: list = []
    calls: list = []

    def resolve(model_id, *_a, **_k):
        calls.append(model_id)
        if len(calls) == drain_at:
            pool.mark_draining(got[0])
        try:
            entry = pool.acquire(model_id, None, "auto")
        except LoadDeferred as e:
            raise _http_from_load_deferred(model_id, e) from e
        got.append(entry)
        prev = _active_hold.get()
        if prev is not None:
            prev.release()
        _active_hold.set(_BusyHold(pool, entry))
        return entry.model_cache["model"], None, None
    return resolve, got


def retire_held(pool, entry):
    """End the drain of ``entry`` while a warm still holds it."""
    pool.release(entry)
    pool.retire_draining(entry)


def post_within(client, path, body, unstick=None, bound_s=30):
    """``client.post`` on a thread, joined with a bound: a route whose
    resolve waited out a drain while its warm held the entry would never
    answer. A post still waiting fails the test after ``unstick`` ends
    the drain, so no executor thread is left waiting at exit."""
    box: dict = {}

    def run():
        try:
            box["reply"] = client.post(path, json=body)
        except BaseException as e:  # noqa: BLE001 - to the test
            box["error"] = e
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(bound_s)
    if t.is_alive():
        if unstick is not None:
            unstick()
            t.join(bound_s)
        pytest.fail(f"{path} waited out the drain")
    if "error" in box:
        raise box["error"]
    return box["reply"]


def test_byte_budget_evicts_lru_unpinned():
    # budget 25 GB holds two 10 GB models; a third forces an eviction.
    proxy, pool, teardowns = make_pool(25, {"A": 10, "B": 10, "C": 10}, pinned={"A"})
    acquire(pool, "A")
    acquire(pool, "B")
    assert resident(pool) == {"A", "B"}
    assert pool.stats()["resident_bytes"] == 20 * GB
    acquire(pool, "C")  # 20 + 10 = 30 > 25 -> evict LRU unpinned (B), keep pinned A
    assert teardowns == ["B"]
    assert resident(pool) == {"A", "C"}
    assert pool.stats()["resident_bytes"] == 20 * GB


def test_failed_build_after_eviction_drops_proxy_last_ref():
    # A build that fails after evicting for room (a preload-gate deferral)
    # must not leave the proxy's _last_entry pinning the evicted model: with
    # the model's internal reference cycles that kept the evicted weights
    # measurable as live, so the gate deferred every later load.
    import gc
    import weakref

    proxy = _RuntimeProxy(_FakeOriginal())
    teardowns = []

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        if model_path == "B":
            raise RuntimeError("build failed")
        proxy.apc_manager = f"APC:{model_path}"
        proxy.response_generator = f"RG:{model_path}"
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": f"M:{model_path}",
        }

    def fake_stock_unload():
        teardowns.append(proxy.model_cache.get("model_path"))
        return True

    pool = _ResidencyPool(
        proxy, fake_stock_get, fake_stock_unload, int(15 * GB), (),
        max_models=None, footprint_fn=lambda p: int(10 * GB))
    a = acquire(pool, "A")
    assert proxy._last_entry is a
    ref = weakref.ref(a)
    try:
        pool.acquire("B", None, "auto")  # evicts A, then the build raises
    except RuntimeError:
        pass
    else:
        raise AssertionError("B build should have raised")
    assert teardowns == ["A"]
    assert proxy._last_entry is not a
    _active_entry.set(None)
    del a
    gc.collect()
    assert ref() is None


def test_unload_leaves_no_drafter_prefix_layer_with_the_governor(monkeypatch):
    """A drafter's prefix layer registers with the governor when its model
    serves a turn. The model's unload takes the registration with it; the
    model that replaces it keeps its own."""
    import gmlx.serve.governor as gov
    import gmlx.spec.engine as eng

    monkeypatch.setattr(_mem_reclaim, "_REG", {})
    monkeypatch.setattr(_mem_reclaim, "_SPEC_PREFIX_REFS", {})
    monkeypatch.setattr(eng, "_SPEC_APC_DISABLED", False)
    proxy = _RuntimeProxy(_FakeOriginal())
    layers = {}

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        # The generator's model is the language model; a turn brings its
        # prefix layer up.
        lm = SimpleNamespace()
        layers[model_path] = eng._get_spec_prefix_cache(lm)
        proxy.apc_manager = f"APC:{model_path}"
        proxy.response_generator = f"RG:{model_path}"
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": SimpleNamespace(language_model=lm),
        }

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(15 * GB), (),
        max_models=None, footprint_fn=lambda p: int(10 * GB))
    acquire(pool, "A")
    assert list(gov._REG) == [gov._spec_prefix_name(layers["A"])]
    acquire(pool, "B")                      # A goes for B
    assert list(gov._REG) == [gov._spec_prefix_name(layers["B"])]
    assert list(gov._SPEC_PREFIX_REFS) == list(gov._REG)
    _active_entry.set(None)


class _FakeCachePool:
    """A prompt cache pool as the governor sees it."""

    def __init__(self, nbytes):
        self.nbytes = nbytes
        self.evicts = []

    def governor_bytes(self):
        return self.nbytes

    def governor_evict(self, fraction):
        self.evicts.append(fraction)
        return int(self.nbytes * fraction)


def test_a_swap_hands_the_governor_the_next_models_prompt_cache_pool(
        monkeypatch):
    """Each model's prompt cache pool registers with the governor at its
    first governed tick. The unload takes the registration with it and the
    model that replaces it registers its own, so orange and red evict the
    pool the server holds, not the one it unloaded."""
    import gmlx.serve.governor as gov

    monkeypatch.setattr(_mem_reclaim, "_REG", {})
    monkeypatch.setattr(_mem_reclaim, "_APC_REFS", {})
    proxy = _RuntimeProxy(_FakeOriginal())
    pools = {}

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        pools[model_path] = proxy.apc_manager = _FakeCachePool(
            {"A": 1e9, "B": 2e9}[model_path])
        proxy.response_generator = f"RG:{model_path}"
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": f"M:{model_path}",
        }

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(15 * GB), (),
        max_models=None, footprint_fn=lambda p: int(10 * GB))
    for path in ("A", "B"):                 # B's load unloads A
        acquire(pool, path)
        gov._maybe_register_apc(SimpleNamespace(apc_manager=pools[path]))
    assert gov._registered_bytes() == 2e9
    assert gov._evict_registered(0.5) == 1e9
    assert pools["B"].evicts == [0.5] and pools["A"].evicts == []
    _active_entry.set(None)


def test_a_build_that_fails_in_its_set_up_leaves_nothing_behind(monkeypatch):
    """The untracked table check can raise (a native-fp table whose header
    scan fails). The model's env window, the APC env, the build spec, the
    owner window, the table declaration and the scratch the set-up had
    opened by then are all undone, as for a load that fails."""
    import gmlx.gen.prefill_decay as pd
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.serve.bridge_vlm as bridge
    import gmlx.stream.table_stream as ts

    monkeypatch.setenv("APC_ENABLED", "1")
    monkeypatch.delenv("GMLX_APC_ENABLED", raising=False)
    monkeypatch.delenv("GMLX_TEST_BUILD_WINDOW", raising=False)
    monkeypatch.setattr(mem_ceiling, "_WEIGHTS_OWNER", None)
    monkeypatch.setattr(bridge, "_current_build_spec", None)
    monkeypatch.setattr(ts, "_INSTALL_FOLLOWS", set())
    opened = {}

    def header_scan_fails(path, env=None):
        opened.update(
            window=os.environ.get("GMLX_TEST_BUILD_WINDOW"),
            apc=os.environ.get("APC_ENABLED"),
            spec=bridge.get_build_spec(),
            owner=pd.untracked_weights_owner() is not None,
            declared=ts.install_follows(path),
            scratch=_build_scratch.get(None) is not None)
        raise RuntimeError("header scan failed")

    monkeypatch.setattr(ts, "tables_load_untracked", header_scan_fails)
    spec = SimpleNamespace(stream=None)
    _, pool, teardowns = make_pool(25, {"A": 10})
    with pytest.raises(RuntimeError, match="header scan failed"):
        pool.acquire("A", None, "auto", env={"GMLX_TEST_BUILD_WINDOW": "1"},
                     build_spec=spec)
    assert opened == {"window": "1", "apc": "0", "spec": spec, "owner": True,
                      "declared": True, "scratch": True}
    assert "GMLX_TEST_BUILD_WINDOW" not in os.environ
    assert os.environ.get("APC_ENABLED") == "1"
    assert "GMLX_APC_ENABLED" not in os.environ
    assert bridge.get_build_spec() is None
    assert pd.untracked_weights_owner() is None
    assert not ts.install_follows("A")
    assert _build_scratch.get(None) is None
    assert resident(pool) == set() and teardowns == []


def test_a_plain_entry_is_priced_without_the_tables_read_from_the_file(
        tmp_path, monkeypatch):
    """A model loaded without a stream placement maps its file less the
    lookup tables the load reads from it: a table no GPU buffer holds, or
    one the rest of the model fits the budget without. GMLX_STREAM_PLE=0
    keeps a table a buffer can hold."""
    import os

    import numpy as np
    from gguf import GGMLQuantizationType, GGUFWriter

    import gmlx.serve.residency as residency

    path = str(tmp_path / "DS-IQ2_XXS.gguf")
    w = GGUFWriter(path, "deepseek41")
    w.add_tensor("blk.1.engram_embd.weight", np.ones((4096, 33), np.int8),
                 raw_dtype=GGMLQuantizationType.I8)
    w.add_tensor("token_embd.weight", np.zeros((4, 8), np.float32),
                 raw_dtype=GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    size = os.path.getsize(path)
    monkeypatch.setenv("GMLX_STREAM_PLE", "0")
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", "1000")
    assert residency._plain_footprint(path, size) == size - 4096 * 33
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(1 << 40))
    assert residency._plain_footprint(path, size) == size
    monkeypatch.delenv("GMLX_STREAM_PLE")
    assert residency._plain_footprint(path, size) == size - 4096 * 33


def test_pin_protected_even_when_over_budget():
    # Two 10 GB models can't both fit a 15 GB budget, but A is pinned: it is
    # never evicted, so B is admitted over budget rather than refused.
    proxy, pool, teardowns = make_pool(15, {"A": 10, "B": 10}, pinned={"A"})
    acquire(pool, "A")
    acquire(pool, "B")
    assert teardowns == []
    assert resident(pool) == {"A", "B"}
    assert pool.stats()["resident_bytes"] == 20 * GB  # exceeds the 15 GB budget


def test_kept_model_is_still_lru_evicted_under_pressure():
    # The keep tier exempts a model from the idle-TTL reaper, NOT from LRU: under
    # byte pressure a kept-but-unpinned model is still a valid eviction victim
    # (the difference from a full pin).
    proxy, pool, teardowns = make_pool(25, {"A": 10, "B": 10, "C": 10})
    acquire(pool, "A")
    pool.set_keep("A", True)        # keep A (TTL-exempt) but do NOT pin it
    acquire(pool, "B")
    acquire(pool, "C")              # 30 > 25 -> LRU victim is A; kept != pinned
    assert teardowns == ["A"]
    assert resident(pool) == {"B", "C"}


def test_oversized_single_model_is_admitted():
    # A model larger than the whole budget still loads (never refuse a request).
    proxy, pool, teardowns = make_pool(5, {"A": 10})
    acquire(pool, "A")
    assert resident(pool) == {"A"}
    assert teardowns == []


def test_count_cap_is_secondary_bound():
    # Huge byte budget, but max_models=2 caps the count.
    proxy, pool, teardowns = make_pool(
        1000, {"A": 1, "B": 1, "C": 1}, pinned={"A"}, max_models=2
    )
    acquire(pool, "A")
    acquire(pool, "B")
    acquire(pool, "C")  # count would hit 3 > 2 -> evict LRU unpinned (B)
    assert teardowns == ["B"]
    assert resident(pool) == {"A", "C"}


def test_resident_hit_does_not_rebuild_or_evict():
    proxy, pool, teardowns = make_pool(25, {"A": 10, "B": 10}, pinned={"A"})
    ea = acquire(pool, "A")
    acquire(pool, "B")
    ea2 = pool.acquire("A", None, "auto")  # already resident
    assert ea2 is ea
    assert teardowns == []


def test_per_context_resolution_and_passthrough():
    proxy, pool, _ = make_pool(25, {"A": 10, "B": 10}, pinned={"A"})
    ea = acquire(pool, "A")
    eb = acquire(pool, "B")

    def in_ctx(entry, expected):
        _active_entry.set(entry)
        assert proxy.response_generator == expected

    copy_context().run(in_ctx, ea, "RG:A")
    copy_context().run(in_ctx, eb, "RG:B")
    # build scratch isolates an in-flight load from resident state
    def scratch_isolation():
        tok = _build_scratch.set(_Scratch())
        try:
            assert proxy.model_cache == {}
            assert proxy.response_generator is None
        finally:
            _build_scratch.reset(tok)

    copy_context().run(scratch_isolation)
    assert proxy.metrics == "METRICS"  # unknown attrs pass through


def test_stats_reports_budget_and_footprints():
    proxy, pool, _ = make_pool(25, {"A": 10}, pinned={"A"})
    acquire(pool, "A")
    s = pool.stats()
    assert s["budget_bytes"] == 25 * GB
    assert s["resident_bytes"] == 10 * GB
    assert s["resident"][0]["footprint_bytes"] == 10 * GB
    assert s["resident"][0]["pinned"] is True


def test_busy_entry_skipped_idle_entry_evicted():
    # A is LRU but mid-generation (in-flight hold kept); eviction must pass it
    # over and take the idle B instead - never tear down a live generation.
    proxy, pool, teardowns = make_pool(25, {"A": 10, "B": 10, "C": 10})
    pool.acquire("A", None, "auto")        # hold kept: in-flight
    acquire(pool, "B")                     # released: idle
    acquire(pool, "C")
    assert teardowns == ["B"]
    assert resident(pool) == {"A", "C"}


def test_all_busy_exceeds_budget_with_warning(caplog):
    # Both residents can't fit, but A is busy: admit B over budget (same policy
    # as all-pinned) and say so, rather than killing A's generation.
    proxy, pool, teardowns = make_pool(15, {"A": 10, "B": 10})
    pool.acquire("A", None, "auto")        # hold kept: in-flight
    with caplog.at_level("WARNING", logger="gmlx.serve.residency"):
        acquire(pool, "B")
    assert teardowns == []
    assert resident(pool) == {"A", "B"}
    assert pool.stats()["resident_bytes"] == 20 * GB
    assert "pinned or busy" in caplog.text and "exceed" in caplog.text


# A pool of 100 to 200 GB beside a 96 GB model: a server of 256 GB.
@pytest.mark.host_gb(256)
def test_streaming_incoming_defers_over_budget_beside_a_busy_resident():
    # Over the budget with only pinned or busy residents, a streaming load
    # is refused with the typed 503, not admitted. Its arena fills the
    # ceiling, so the overcommit takes the room the other model's KV needs
    # and the governor sheds it. A dense incoming keeps warn-and-admit.
    import pytest

    from gmlx.serve.capacity import LoadDeferred

    proxy, pool, teardowns = make_pool(100, {"A": 16, "B": 96, "C": 10})
    pool.acquire("A", None, "auto")        # hold kept: in-flight
    spec = SimpleNamespace(stream="experts")
    with pytest.raises(LoadDeferred) as info:
        pool.acquire("B", None, "auto", build_spec=spec)
    msg = str(info.value)
    assert "model load deferred: B" in msg
    assert "GB resident" in msg and "GB budget beside" in msg
    assert "GB of pinned or busy" in msg and "GMLX_DECODE_ARENA_GB" in msg
    assert teardowns == [] and resident(pool) == {"A"}
    # Room again once A's hold is released.
    pool.release(next(iter(pool._entries.values())))
    entry = pool.acquire("B", None, "auto", build_spec=spec)
    pool.release(entry)
    assert teardowns == ["A"] and resident(pool) == {"B"}


# A pool of 100 to 200 GB beside a 96 GB model: a server of 256 GB.
@pytest.mark.host_gb(256)
def test_streaming_incoming_under_budget_loads_beside_a_busy_resident():
    proxy, pool, teardowns = make_pool(200, {"A": 16, "B": 60})
    pool.acquire("A", None, "auto")        # hold kept: in-flight
    entry = pool.acquire("B", None, "auto",
                         build_spec=SimpleNamespace(stream="experts"))
    pool.release(entry)
    assert teardowns == [] and resident(pool) == {"A", "B"}


def test_streaming_incoming_defers_over_budget_beside_a_pinned_resident():
    import pytest

    from gmlx.serve.capacity import LoadDeferred

    proxy, pool, teardowns = make_pool(100, {"A": 16, "B": 96}, pinned=("A",))
    acquire(pool, "A")
    with pytest.raises(LoadDeferred):
        pool.acquire("B", None, "auto", build_spec=SimpleNamespace(stream="experts"))
    assert teardowns == [] and resident(pool) == {"A"}


# A pool of 100 to 200 GB beside a 96 GB model: a server of 256 GB.
@pytest.mark.host_gb(256)
def test_streaming_incoming_over_the_count_cap_keeps_the_admit_policy(caplog):
    # Only the byte budget defers a streaming load. Over the count cap with
    # room in bytes, the warn-and-admit policy stands.
    proxy, pool, teardowns = make_pool(200, {"A": 16, "B": 96}, pinned=("A",),
                                       max_models=1)
    acquire(pool, "A")
    with caplog.at_level("WARNING", logger="gmlx.serve.residency"):
        entry = pool.acquire("B", None, "auto",
                             build_spec=SimpleNamespace(stream="experts"))
    pool.release(entry)
    assert resident(pool) == {"A", "B"}
    assert "pinned or busy" in caplog.text


def test_streaming_build_lowers_the_wired_limit_and_credits_the_walk(monkeypatch):
    # The walk wraps the routed experts as tracked views long before the
    # install credits them at the first request. The build credit covers
    # what the load adds to active memory, up to the streamed bytes, from
    # the build until the install's credit, and a failed build drops it.
    # The wired-limit neutralization runs before the walk.
    import pytest

    import gmlx.gen.prefill_decay as pd
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.stream.wired_limit as wired_limit
    import gmlx.serve.capacity as cap

    monkeypatch.setattr(mem_ceiling, "_STREAMED_TRACKED", {})
    monkeypatch.setattr(mem_ceiling, "_STREAMED_CAP", {})
    monkeypatch.setattr(mem_ceiling, "_UNTRACKED_OWNERS", {})
    monkeypatch.setattr(mem_ceiling, "_UNTRACKED_WEIGHTS", {})
    monkeypatch.setattr(mem_ceiling, "_BUILD_CREDIT", {})
    box = {"active": 10 * GB}
    monkeypatch.setattr(pd.mx, "get_active_memory", lambda: box["active"])
    monkeypatch.setattr(cap, "streamed_expert_bytes", lambda p: 330 * GB)
    monkeypatch.setattr(cap, "install_boot_table",
                        lambda path, b, label, env=None: None)
    monkeypatch.setattr(_mem_policy, "preload_gate", lambda *a, **k: None)
    monkeypatch.setenv("GMLX_DECODE_ARENA_GB", "60")
    seen = []
    monkeypatch.setattr(wired_limit, "_neutralize_wired_limit_sweep",
                        lambda: seen.append("neutralized"))
    proxy = _RuntimeProxy(_FakeOriginal())

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        box["active"] = 349 * GB
        pd.note_untracked_weights(0.0, key=("/w",))   # the warm pass registers
        seen.append(pd.build_credit_bytes())
        proxy.response_generator = SimpleNamespace(model=None)
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": "M",
        }

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(100 * GB), (),
        footprint_fn=lambda p: int(340 * GB))
    spec = SimpleNamespace(stream="experts")
    entry = pool.acquire("a", None, "auto", build_spec=spec)
    pool.release(entry)
    assert seen == ["neutralized", 330 * GB]
    assert pd.build_credit_bytes() == 330 * GB      # still there after the build
    pd.note_streamed_tracked_bytes(300 * GB, key=("/w",), source="experts")
    assert pd.build_credit_bytes() == 0            # the install took over
    # A dense build neither neutralizes nor credits.
    seen.clear()
    dense = pool.acquire("b", None, "auto")
    pool.release(dense)
    assert seen == [0]

    def failing_get(model_path, adapter_path, *, model_kind="auto"):
        raise RuntimeError("boom")

    pool2 = _ResidencyPool(
        proxy, failing_get, lambda: True, int(100 * GB), (),
        footprint_fn=lambda p: int(340 * GB))
    with pytest.raises(RuntimeError):
        pool2.acquire("c", None, "auto", build_spec=spec)
    assert not mem_ceiling._BUILD_CREDIT


# DeepSeek-V4.1-Flash 1017 under stream: experts. On a 256 GB Studio an
# MXFP8 engram table (202.8 GB) is past the 173.2 GB buffer ceiling; on
# a 128 GB M5 Max a Q5_K table (135.2 GB) is past 86.6 GB. On both,
# the experts stream beside the table.
@pytest.mark.parametrize("table, max_buffer, budget, credit", [
    (202.8e9, 173.2e9, 185.6e9, 156.9e9),
    (135.2e9, 86.6e9, 108.0e9, 156.9e9),
])
def test_a_build_credits_no_table_it_reads_from_the_file(
        monkeypatch, table, max_buffer, budget, credit):
    """The build credit covers what the walk adds, up to the bytes the
    build streams. A table no array can hold is read from the file and
    never lands, so the credit leaves it out: otherwise the resident
    experts and every-token weights the walk maps count as reclaimable."""
    import gmlx.device as dev
    import gmlx.gen.prefill_decay as pd
    import gmlx.load.discovery as disc
    import gmlx.load.headerscan as hs
    import gmlx.load.preflight as pre
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.serve.capacity as cap
    import gmlx.stream.table_pread as tpr
    import gmlx.stream.wired_limit as wired_limit

    name, path = "blk.1.engram_embd.weight", "/m/DS-00001-of-00006.gguf"
    rest, experts = 165.3e9, 156.9e9
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    for attr in ("_STREAMED_TRACKED", "_STREAMED_CAP", "_UNTRACKED_OWNERS",
                 "_UNTRACKED_WEIGHTS", "_BUILD_CREDIT"):
        monkeypatch.setattr(mem_ceiling, attr, {})
    box = {"active": 10e9}
    monkeypatch.setattr(pd.mx, "get_active_memory", lambda: box["active"])
    monkeypatch.setattr(pre, "find_split_shards", lambda p: [path])
    monkeypatch.setattr(hs, "scan_gguf", lambda *a, **k: SimpleNamespace(
        kv={"general.architecture": "deepseek41"}))
    monkeypatch.setattr(tpr, "_table_sources", lambda shards, arch, cap: (
        {name: SimpleNamespace(nbytes=int(table))},
        {name} if table > max_buffer else set()))
    monkeypatch.setattr(disc, "text_tensor_bytes", lambda p: int(rest + table))
    monkeypatch.setattr(dev, "stream_budget_bytes", lambda: int(budget))
    monkeypatch.setattr(cap, "streamed_table_bytes", lambda p: int(table))
    monkeypatch.setattr(cap, "streamed_expert_bytes", lambda p: int(experts))
    monkeypatch.setattr(cap, "install_boot_table",
                        lambda path, b, label, env=None: None)
    monkeypatch.setattr(_mem_policy, "preload_gate", lambda *a, **k: None)
    monkeypatch.setattr(wired_limit, "_neutralize_wired_limit_sweep",
                        lambda: None)
    seen = []
    proxy = _RuntimeProxy(_FakeOriginal())

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        box["active"] += rest           # experts and every-token weights map
        seen.append(pd.build_credit_bytes())
        proxy.response_generator = SimpleNamespace(model=None)
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": "M",
        }

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(400e9), (),
        footprint_fn=lambda p: int(rest + table))
    entry = pool.acquire(path, None, "auto",
                         build_spec=SimpleNamespace(stream="experts"))
    pool.release(entry)
    assert seen == [pytest.approx(credit, abs=1)]


# Flash-Next built plain on a 128 GB M5 Max: its 28.8 GB PLE table brings
# it under the budget, so the load maps the table, the install streams it
# on the CPU stream and the experts stay in memory.
@pytest.mark.parametrize("supported, decided", [
    (True, True), (False, False), (True, False)])
def test_a_table_only_build_with_an_untracked_table_leaves_the_limit_free(
        monkeypatch, supported, decided):
    """In a server that decided the wired cap at start, with an mlx-kquant
    that maps the table outside MLX's tracker, the build puts nothing it
    streams in a residency set: no pin before the walk, and no build
    credit, as the table adds to no MLX count. The walk runs under the
    hold, so a load that falls back to a tracked table wires nothing
    before its install pins. Without that mlx-kquant, the start decides
    no cap; nor does it for a model added after the start. Either way the
    build pins before the walk and credits the table. Every build
    declares the table stream's install for its load only, and gates and
    walks in the regime the start decided, which stands after it."""
    import contextlib

    import gmlx.gen.prefill_decay as pd
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.serve.capacity as cap
    import gmlx.serve.residency_build as rb
    import gmlx.stream.table_stream as ts
    import gmlx.stream.wired_limit as wired_limit

    path, table, rest = "/m/Flash-Next-Q4.gguf", 28.8e9, 52.0e9
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.delenv("GMLX_STREAM_PLE_COMPOSE", raising=False)
    for attr in ("_STREAMED_TRACKED", "_STREAMED_CAP", "_UNTRACKED_OWNERS",
                 "_UNTRACKED_WEIGHTS", "_BUILD_CREDIT"):
        monkeypatch.setattr(mem_ceiling, attr, {})
    box = {"active": 10e9}
    monkeypatch.setattr(pd.mx, "get_active_memory", lambda: box["active"])
    monkeypatch.setattr(ts, "untracked_tables_supported", lambda: supported)
    # The header the load maps: the iq4_nl table, which no cast copies.
    monkeypatch.setattr(ts, "_mapped_tables", lambda p, env=None, forced=False: [
        SimpleNamespace(name="per_layer_token_embd.weight",
                        type_name="IQ4_NL", nbytes=int(table))])
    monkeypatch.setattr(mem_ceiling, "_CAP", decided)
    untracked = supported and decided
    monkeypatch.setattr(cap, "gathered_table_bytes",
                        lambda p, budget=None, env=None, hold=None: int(table))
    monkeypatch.setattr(cap, "held_table_bytes", lambda p: 0)
    monkeypatch.setattr(rb, "_plain_parts",
                        lambda p, footprint, env=None: (int(rest), 0))
    monkeypatch.setattr(rb, "_latch_guarded_wire", lambda *a, **k: False)
    monkeypatch.setattr(rb, "_say_tables_offloaded", lambda *a: None)
    monkeypatch.setattr(cap, "install_boot_table",
                        lambda path, b, label, env=None: None)
    seen = []
    monkeypatch.setattr(_mem_policy, "preload_gate", lambda *a, **k: seen.append(
        ("gate", cap.cap_applies())))
    monkeypatch.setattr(wired_limit, "_neutralize_wired_limit_sweep",
                        lambda: seen.append("pinned"))

    @contextlib.contextmanager
    def held():
        seen.append("held")
        yield
        seen.append("released")

    monkeypatch.setattr(wired_limit, "wired_limit_held", held)
    proxy = _RuntimeProxy(_FakeOriginal())

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        # The walk maps the experts and every-token weights tracked, and
        # the table too unless it is untracked.
        box["active"] += rest + (0 if untracked else table)
        # The bridge installs the stream on what this build loads.
        seen.append(ts.install_follows(model_path))
        seen.append(cap.cap_applies())
        seen.append(pd.build_credit_bytes())
        proxy.response_generator = SimpleNamespace(model=None)
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": "M",
        }

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(400e9), (),
        footprint_fn=lambda p: int(rest + table))
    monkeypatch.setattr(pool, "_keep_check", lambda *a, **k: None)
    monkeypatch.setattr(pool, "_tables_for_memory", lambda *a, **k: False)
    entry = pool.acquire(path, None, "auto")
    pool.release(entry)
    if untracked:
        assert seen == [("gate", True), "held", True, True, 0, "released"]
    else:
        assert seen == [("gate", decided), "pinned", True, decided,
                        pytest.approx(table, abs=1)]
    assert not ts.install_follows(path)
    assert cap.cap_applies() == decided


def test_release_returns_refcount_to_zero_and_entry_evictable():
    proxy, pool, teardowns = make_pool(15, {"A": 10, "B": 10})
    ea = pool.acquire("A", None, "auto")
    e2 = pool.acquire("A", None, "auto")   # concurrent request, same entry
    assert e2 is ea
    assert busy_count(pool, "A") == 2
    pool.release(ea)
    assert busy_count(pool, "A") == 1      # still one generation in flight
    pool.release(ea)
    assert busy_count(pool, "A") == 0
    acquire(pool, "B")                     # now A is evictable again
    assert teardowns == ["A"]
    assert resident(pool) == {"B"}


class _FakeRG:
    """Stand-in ResponseGenerator: generate yields two tokens; other attrs prove
    the guard delegates."""

    requests = "QUEUE"

    def generate(self, prompt, **kwargs):
        return "CTX", iter(["t1", "t2"])


def test_generation_guard_holds_busy_until_stream_ends():
    proxy, pool, _ = make_pool(25, {"A": 10})
    entry = pool.acquire("A", None, "auto")          # the request's hold
    guard = _GenerationGuard(_FakeRG(), _BusyHold(pool, entry))
    assert guard.requests == "QUEUE"                 # delegation
    ctx, it = guard.generate("hi")
    assert ctx == "CTX"
    assert busy_count(pool, "A") == 1                # hold rides the iterator
    assert list(it) == ["t1", "t2"]                  # exhaustion releases
    assert busy_count(pool, "A") == 0


def test_generation_guard_releases_on_close():
    proxy, pool, _ = make_pool(25, {"A": 10})
    entry = pool.acquire("A", None, "auto")
    _ctx, it = _GenerationGuard(_FakeRG(), _BusyHold(pool, entry)).generate("hi")
    assert next(it) == "t1"
    it.close()                                       # client disconnect mid-stream
    assert busy_count(pool, "A") == 0
    it.close()                                       # hold is one-shot
    assert busy_count(pool, "A") == 0


def test_proxy_wraps_entry_generator_with_request_hold():
    # The proxy hands back a guard carrying the context's hold for a real (has
    # .generate) generator; exhausting the stream drops the acquire's refcount.
    proxy, pool, _ = make_pool(25, {"A": 10})
    entry = pool.acquire("A", None, "auto")
    entry.response_generator = _FakeRG()             # fake build left a string

    def request():
        _active_entry.set(entry)
        _active_hold.set(_BusyHold(pool, entry))
        rg = proxy.response_generator
        assert isinstance(rg, _GenerationGuard)
        _ctx, it = rg.generate("hi")
        list(it)

    copy_context().run(request)
    assert busy_count(pool, "A") == 0


def test_teardown_drops_mtp_stash():
    import gmlx.serve.bridge_vlm as serving

    proxy, pool, teardowns = make_pool(15, {"/m/a.gguf": 10, "/m/b.gguf": 10})
    serving._MTP_DRAFTER_STASH["/m/a.gguf"] = (object(), "mtp")
    try:
        acquire(pool, "/m/a.gguf")
        acquire(pool, "/m/b.gguf")                   # evicts /m/a.gguf
        assert teardowns == ["/m/a.gguf"]
        assert "/m/a.gguf" not in serving._MTP_DRAFTER_STASH
    finally:
        serving._MTP_DRAFTER_STASH.clear()


def test_teardown_closes_apc_disk_writer():
    """On reap/evict the pool calls ``apc_manager.close()`` so the SSD-KV disk
    writer thread is stopped - the stock unload only ``clear()``s the in-memory
    tier, which would leak a daemon writer per reaped model. (close() never
    deletes the on-disk shards; they persist for a later warm reload.)"""
    closed = []

    class _APC:
        def __init__(self, path):
            self.path = path

        def close(self):
            closed.append(self.path)

    proxy = _RuntimeProxy(_FakeOriginal())

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        proxy.apc_manager = _APC(model_path)
        proxy.response_generator = f"RG:{model_path}"
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": f"M:{model_path}",
        }

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(15 * GB), (),
        footprint_fn=lambda p: int(10 * GB),
    )
    acquire(pool, "/m/a.gguf")
    acquire(pool, "/m/b.gguf")           # budget 15 < 20 => evicts /m/a.gguf
    assert closed == ["/m/a.gguf"]       # its APC disk writer was closed on teardown


def test_teardown_closes_prefetcher_and_feeders():
    """Eviction must close the expert prefetcher, prefill feeder, AND decode
    feeder: each holds shard fds and (for the decode feeder) a mlocked wired
    arena that a reference cycle keeps alive past the stock unload."""
    closed = []

    class _Closeable:
        def __init__(self, name):
            self.name = name

        def close(self):
            closed.append(self.name)

    class _Model:
        pass

    proxy = _RuntimeProxy(_FakeOriginal())

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        m = _Model()
        m._kq_prefetcher = _Closeable(f"prefetch:{model_path}")
        m._kq_feeder = _Closeable(f"prefill:{model_path}")
        m._kq_decode_feeder = _Closeable(f"decode:{model_path}")
        proxy.apc_manager = None
        proxy.response_generator = f"RG:{model_path}"
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": m,
        }

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(15 * GB), (),
        footprint_fn=lambda p: int(10 * GB),
    )
    acquire(pool, "/m/a.gguf")
    acquire(pool, "/m/b.gguf")           # budget 15 < 20 => evicts /m/a.gguf
    assert sorted(closed) == [
        "decode:/m/a.gguf", "prefetch:/m/a.gguf", "prefill:/m/a.gguf"]


def test_flush_all_closes_resident_apc():
    """Graceful-shutdown flush closes every *still-resident* model's APC disk
    writer (eviction only covers the ones it tears down). A None apc_manager is
    skipped, not crashed."""
    closed = []

    class _APC:
        def __init__(self, path):
            self.path = path

        def close(self):
            closed.append(self.path)

    proxy = _RuntimeProxy(_FakeOriginal())

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        proxy.apc_manager = None if model_path.endswith("none.gguf") else _APC(model_path)
        proxy.response_generator = f"RG:{model_path}"
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": f"M:{model_path}",
        }

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(100 * GB), (),
        footprint_fn=lambda p: int(10 * GB),     # 3 models fit; nothing evicts
    )
    acquire(pool, "/m/a.gguf")
    acquire(pool, "/m/none.gguf")        # apc_manager is None -> skipped
    acquire(pool, "/m/b.gguf")
    n = pool.flush_all()
    assert n == 2
    assert sorted(closed) == ["/m/a.gguf", "/m/b.gguf"]


def test_flush_all_drains_queued_disk_writes_for_running_worker(tmp_path):
    """When a worker outlasts its shutdown join and is still running,
    flush_all still closes its APC manager so queued disk writes reach
    disk instead of being dropped."""
    import mlx.core as mx
    from gmlx._vendor.mlx_vlm.apc import APCManager, DiskBlockStore
    from gmlx.cache.kv_cache import KVCache

    disk_dir = tmp_path / "apc"
    gate = threading.Event()
    started = threading.Event()
    mgr = APCManager(
        num_blocks=16, block_size=16,
        disk=DiskBlockStore(disk_dir, namespace="busy"),
    )
    orig_write = mgr.disk._write_exact_cache_snapshot

    def gated_write(*args, **kwargs):
        started.set()
        gate.wait(10)
        return orig_write(*args, **kwargs)

    mgr.disk._write_exact_cache_snapshot = gated_write

    class _AliveThread:
        def is_alive(self) -> bool:
            return True

    proxy = _RuntimeProxy(_FakeOriginal())

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        proxy.apc_manager = mgr
        proxy.response_generator = SimpleNamespace(_thread=_AliveThread())
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": f"M:{model_path}",
        }

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(100 * GB), (),
        footprint_fn=lambda p: int(10 * GB),
    )
    try:
        acquire(pool, "/m/busy.gguf")
        for i in range(4):
            c = KVCache()
            k = mx.ones((1, 2, 4, 8), dtype=mx.float32) * (i + 1)
            c.update_and_fetch(k, k + 1.0)
            mx.eval(c.keys, c.values)
            assert mgr.disk.save_exact_cache(
                1000 + i, [100 + i, 200 + i, 300 + i, 400 + i], 0, [c])
        assert started.wait(10)
        assert len(list(disk_dir.rglob("*.safetensors"))) == 0
        # All 4 writes are queued behind the gated writer; flush_all must
        # wait until the disk writer has drained every queued write to disk.
        closing = threading.Event()
        orig_close = mgr.close

        def close_and_signal():
            closing.set()
            return orig_close()

        mgr.close = close_and_signal
        flushed = []

        def do_flush():
            flushed.append(pool.flush_all())

        t = threading.Thread(target=do_flush)
        t.start()
        assert closing.wait(10)
        assert len(list(disk_dir.rglob("*.safetensors"))) == 0
        gate.set()
        t.join(10)
        assert not t.is_alive()
        assert flushed == [1]
        assert not any(w.is_alive() for w in mgr.disk._workers)
        assert len(list(disk_dir.rglob("*.safetensors"))) == 4
    finally:
        gate.set()
        mgr.close()


def test_reap_idle_skips_once_serving_ended():
    """The background TTL reaper takes nothing once the server has stopped
    serving so it never submits release work to shut-down workers."""
    from gmlx.serve.subservice import end_serving

    now = [1000.0]
    proxy = _RuntimeProxy(_FakeOriginal())

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        proxy.apc_manager = None
        proxy.response_generator = f"RG:{model_path}"
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": f"M:{model_path}",
        }

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(100 * GB), (),
        footprint_fn=lambda p: int(10 * GB),
        time_fn=lambda: now[0],
        in_flight_fn=lambda: 0,
    )
    entry = acquire(pool, "/m/a.gguf")
    entry.ttl = 10.0
    now[0] += 100.0
    end_serving()
    assert pool.reap_idle() == []
    assert resident(pool) == {"/m/a.gguf"}


def test_a_gemma2_load_logs_no_line_against_batching(monkeypatch, caplog, capsys):
    """Gemma 2 batches requests of different lengths as any model does, so
    its load says nothing about serving it one request at a time."""

    class _Field:
        parts = [b"gemma2"]
        data = [0]

    class _Reader:
        def __init__(self, path, mode="r"):
            self.fields = {"general.architecture": _Field()}

    monkeypatch.setattr("gguf.GGUFReader", _Reader)
    _proxy, pool, _ = make_pool(100, {"/x/gemma2.gguf": 10})
    with caplog.at_level("INFO"):
        acquire(pool, "/x/gemma2.gguf")
    assert resident(pool) == {"/x/gemma2.gguf"}
    out = capsys.readouterr()
    for text in (caplog.text, out.err, out.out):
        assert "batched decode" not in text and "one request at a time" not in text


@pytest.mark.parametrize("name", ["residency", "residency_types", "residency_build", "residency_workers", "residency_teardown", "residency_lora", "residency_pool"])
def test_module_annotations_resolve(name):
    """Module-level forward-ref unions must quote the whole union
    (ContextVar["_Entry | None"], not ContextVar["_Entry" | None]) or any
    annotation introspection raises TypeError. Each residency module that
    defines a class: its own annotations, its classes' and their methods',
    and its functions', each against the names the module imports."""
    import importlib
    import inspect
    import typing

    mod = importlib.import_module(f"gmlx.serve.{name}")
    typing.get_type_hints(mod)
    for obj in vars(mod).values():
        if getattr(obj, "__module__", None) != mod.__name__:
            continue
        if inspect.isclass(obj):
            typing.get_type_hints(obj)
            for member in vars(obj).values():
                fn = getattr(member, "__func__", member)
                if inspect.isfunction(fn):
                    typing.get_type_hints(fn)
        elif inspect.isfunction(obj):
            typing.get_type_hints(obj)


def test_teardown_closes_streaming_helpers_under_the_serving_wrapper():
    # The served object is a wrapper (the text-only vlm adapter) around the
    # stock model the loader hung the streaming helpers on. Teardown must
    # find and close them through the wrapper: unclosed feeders keep their
    # worker threads, whose frames pin every expert weight past unload.
    closed = []

    class _Helper:
        def __init__(self, name):
            self.name = name

        def close(self):
            closed.append(self.name)

    class _Inner:
        pass

    class _LanguageModel:
        def __init__(self, model):
            self._model = model

    class _Wrapper:
        def __init__(self, model):
            self.language_model = _LanguageModel(model)

    proxy = _RuntimeProxy(_FakeOriginal())

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        inner = _Inner()
        for attr in ("_kq_prefetcher", "_kq_feeder", "_kq_decode_feeder"):
            setattr(inner, attr, _Helper(f"{model_path}:{attr}"))
        proxy.apc_manager = None
        proxy.response_generator = None
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": _Wrapper(inner),
        }

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(15 * GB), (),
        max_models=None, footprint_fn=lambda p: int(10 * GB))
    acquire(pool, "A")
    acquire(pool, "B")  # evicts A
    assert sorted(closed) == [
        "A:_kq_decode_feeder", "A:_kq_feeder", "A:_kq_prefetcher"]


def test_teardown_collects_the_model_cycle_before_returning():
    # The evicted model's modules sit in reference cycles; teardown must
    # collect them itself, after dropping its own references, so the next
    # load's headroom gate measures the freed bytes instead of deferring
    # against a model that is only dead once a later gen-2 pass runs.
    import weakref

    class _Feeder:
        def __init__(self, model):
            self.model = model  # feeder<->module cycle, as the loader builds

        def close(self):
            pass

    class _Model:
        def __init__(self):
            self._kq_decode_feeder = _Feeder(self)

    proxy = _RuntimeProxy(_FakeOriginal())
    models = {}

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        models[model_path] = weakref.ref(m := _Model())
        proxy.apc_manager = None
        proxy.response_generator = None
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": m,
        }

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(15 * GB), (),
        max_models=None, footprint_fn=lambda p: int(10 * GB))
    acquire(pool, "A")
    acquire(pool, "B")  # evicts A; no gc.collect() here on purpose
    assert models["A"]() is None
    assert models["B"]() is not None


def test_a_model_built_after_the_startup_freeze_is_freed_by_teardown(
        frozen_startup_heap):
    # The startup freeze leaves every model to the collector: a stand-in
    # with the loader's feeder cycle is tracked, and its eviction frees it.
    import gc
    import weakref

    class _Feeder:
        def __init__(self, model):
            self.model = model

        def close(self):
            pass

    class _Model:
        def __init__(self):
            self._kq_decode_feeder = _Feeder(self)

    proxy = _RuntimeProxy(_FakeOriginal())
    models = {}

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        models[model_path] = weakref.ref(m := _Model())
        proxy.apc_manager = None
        proxy.response_generator = None
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": m,
        }

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(15 * GB), (),
        max_models=None, footprint_fn=lambda p: int(10 * GB))
    acquire(pool, "A")
    a = models["A"]()
    assert any(o is a for o in gc.get_objects())
    del a
    acquire(pool, "B")
    assert models["A"]() is None
    assert models["B"]() is not None


def test_stats_in_flight_excludes_retained_holds():
    # The primary preload keeps a busy hold for the process lifetime; it
    # must not read as a generating stream.
    from types import SimpleNamespace
    proxy, pool, _ = make_pool(25, {"A": 10})
    entry = pool.acquire("A", None, "auto")  # hold kept: busy 1 (the lifetime hold)
    pool.mark_retained(SimpleNamespace(_entry=entry))
    row = pool.stats()["resident"][0]
    assert (row["busy"], row["retained"], row["in_flight"]) == (1, 1, 0)
    pool.acquire("A", None, "auto")          # a real request, hold kept
    row = pool.stats()["resident"][0]
    assert (row["busy"], row["in_flight"]) == (2, 1)
    pool.mark_retained(SimpleNamespace(_entry=None))   # tolerated


def test_build_prices_the_decode_arena_into_the_table(monkeypatch):
    from types import SimpleNamespace

    import gmlx.serve.capacity as cap

    calls = []
    monkeypatch.setattr(
        cap, "install_boot_table",
        lambda path, b, label, env=None: calls.append(int(b)))
    proxy = _RuntimeProxy(_FakeOriginal())
    feeder = SimpleNamespace(nominal_bytes=int(5 * GB))

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        proxy.response_generator = SimpleNamespace(
            model=SimpleNamespace(_kq_decode_feeder=feeder))
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": "M",
        }

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(100 * GB), (),
        footprint_fn=lambda p: int(20 * GB))
    acquire(pool, "a")
    assert calls == [int(20 * GB), int(25 * GB)]


def test_build_stamps_boot_kv_costs_where_the_generator_reads(monkeypatch):
    # The batch generator is built on rg.model.language_model (mlx-vlm
    # batch_generate), and a streaming model's helpers hang deeper still.
    # boot_kv_rates must find the stamp from any of those objects.
    from types import SimpleNamespace

    import gmlx.serve.capacity as cap

    monkeypatch.setattr(cap, "install_boot_table",
                        lambda path, b, label, env=None: None)
    monkeypatch.setitem(cap._BOOT_KV_COSTS, "a", [(None, 1000.0), (4096, 500.0)])
    proxy = _RuntimeProxy(_FakeOriginal())
    stock = SimpleNamespace(_kq_decode_feeder=None)
    lm = SimpleNamespace(_model=stock)
    wrapper = SimpleNamespace(language_model=lm)

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        proxy.response_generator = SimpleNamespace(model=wrapper)
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": "M",
        }

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(100 * GB), (),
        footprint_fn=lambda p: int(20 * GB))
    acquire(pool, "a")
    want = {"_boot:None": {"rate": 1000.0, "window": None},
            "_boot:4096": {"rate": 500.0, "window": 4096}}
    assert cap.boot_kv_rates(lm) == want            # what the generator holds
    assert cap.boot_kv_rates(wrapper) == want
    assert cap.boot_kv_rates(stock) == want
    # A dense chain (no streaming helper anywhere) resolves the same way.
    dense_lm = SimpleNamespace()
    dense = SimpleNamespace(language_model=dense_lm)
    import gmlx.serve.residency as residency
    residency._stamp_boot_kv_costs(SimpleNamespace(model=dense), "a")
    assert cap.boot_kv_rates(dense_lm) == want


def test_load_gate_keeps_the_resident_streams_ring_and_kv_room(monkeypatch):
    # With a streamed model resident, the second load's headroom check
    # takes off the ring room (when the ring is released) and the KV room
    # the stream keeps. A dense model loaded into those rooms before
    # this, under the weight budget.
    from types import SimpleNamespace

    import gmlx.serve.capacity as cap

    seen = []
    monkeypatch.setattr(
        _mem_policy, "preload_gate",
        lambda w, m, streaming=False, reserved_bytes=0.0, **k:
            seen.append(int(reserved_bytes)))
    monkeypatch.setattr(cap, "install_boot_table",
                        lambda path, b, label, env=None: None)
    proxy = _RuntimeProxy(_FakeOriginal())
    ring = SimpleNamespace(slot_bytes=2 * GB, _slots=[])
    stock = SimpleNamespace(_kq_decode_feeder=SimpleNamespace(
                                nominal_bytes=50 * GB, _room_bytes=10 * GB),
                            _kq_feeder=ring)
    wrapper = SimpleNamespace(language_model=SimpleNamespace(_model=stock))
    dense = SimpleNamespace(language_model=SimpleNamespace(
        _model=SimpleNamespace()))

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        proxy.response_generator = SimpleNamespace(
            model=wrapper if model_path == "stream" else dense)
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": "M",
        }

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(200 * GB), (),
        footprint_fn=lambda p: int(20 * GB))
    held = acquire(pool, "stream")
    assert seen == [0]                       # nothing resident yet
    acquire(pool, "dense")
    assert seen[-1] == 14 * GB               # 10 room + 2 x 2 ring
    ring._slots = [object()]                 # ring filled: its room is live
    acquire(pool, "dense2")
    assert seen[-1] == 10 * GB
    # A time-shared arena holds 3 GB of the released ring's room.
    ring._slots = []
    stock._kq_decode_feeder._ring_share = 3 * GB
    acquire(pool, "dense3")
    assert seen[-1] == 11 * GB
    assert held.busy == 0


def _ds41_beside(monkeypatch, *, ws, budget, headroom, unwired,
                 feeder, ring=None):
    """A pool with DeepSeek V4.1 Flash streamed and idle, and the two gates
    reading the given measures: ``headroom`` against the full working set
    and ``unwired`` RAM after the arena was wired. The governor's kernel
    floor is armed at 4 GB."""
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.memory.kernel as mem_kernel
    import gmlx.serve.capacity as cap

    monkeypatch.delenv("GMLX_OVERCOMMIT", raising=False)
    monkeypatch.setattr(mem_ceiling, "headroom_bytes", lambda: headroom)
    monkeypatch.setattr(mem_ceiling, "working_set_bytes", lambda: ws)
    monkeypatch.setattr(mem_ceiling, "working_budget_bytes", lambda: budget)
    monkeypatch.setattr(_mem_policy, "armed_kernel_floor_bytes", lambda: 4e9)
    monkeypatch.setattr(mem_kernel, "unwired_bytes", lambda: unwired)
    monkeypatch.setattr(_mem_policy, "_settle_unwired", lambda f, free, n: free)
    monkeypatch.setattr(cap, "install_boot_table",
                        lambda path, b, label, env=None: None)
    proxy = _RuntimeProxy(_FakeOriginal())

    def streamed():
        inner = SimpleNamespace(_kq_decode_feeder=SimpleNamespace(**feeder),
                                _kq_feeder=ring)
        return SimpleNamespace(language_model=SimpleNamespace(_model=inner))

    models = {"ds41": streamed(), "ds41b": streamed()}

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        proxy.response_generator = SimpleNamespace(
            model=models.get(model_path, SimpleNamespace()))
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": "M",
        }

    sizes = {"ds41": 8.4e9, "ds41b": 1e9, "dense": 20e9, "dense25": 25e9,
             "small": 3.5e9}
    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(400 * GB), (),
        footprint_fn=lambda p: int(sizes[p]))
    acquire(pool, "ds41")
    return pool


def test_load_gate_holds_the_host_margins_in_ram_not_under_the_ceiling(
        monkeypatch):
    """DeepSeek V4.1 Flash on a stock 128 GB Mac with a 30 GiB arena, the
    documented way to keep a second model loaded. Loaded at 102 GB
    unwired: 8.4 GB every-token, 32.2 GB arena, a 16.3 GB KV room
    and a 9.3 GB ring held apart and released between prefills. The RAM
    outside the 97.9 GB ceiling holds the 9.6 GB floor and the 10.7 GB
    host overhead, so under the ceiling the stream keeps only its room
    and ring: 31.7 GB is free there, and 23.9 GB in RAM. A 20 GB model
    fits both. Charged under the ceiling, the margins left 11.4 GB and
    refused it. A 25 GB model fits under the ceiling but not in RAM."""
    import gmlx.serve.capacity as cap

    ws = 0.75 * (128 << 30)
    ring = SimpleNamespace(_slots=None, n_slots=2, slot_bytes=4.635e9)
    pool = _ds41_beside(
        monkeypatch, ws=ws, budget=0.95 * ws,
        headroom=ws - 8.4e9 - 32.21e9, unwired=102e9 - 32.21e9,
        feeder=dict(nominal_bytes=32.21e9, _room_bytes=16.33e9,
                    _floor_bytes=9.56e9, _host_bytes=10.74e9,
                    _outside_bytes=0, _ring_share=0),
        ring=ring)
    assert pool._reserved_room_bytes() == pytest.approx(25.6e9)
    with pytest.raises(cap.LoadDeferred, match="host overhead"):
        acquire(pool, "dense25")
    acquire(pool, "dense")
    # A second stream adds its room and ring; the margins count once.
    acquire(pool, "ds41b")
    assert pool._stream_reservations() == pytest.approx(
        (51.2e9, 0, 10.74e9, 9.56e9))


def test_load_gate_defers_a_model_the_ram_beside_a_default_stream_lacks(
        monkeypatch):
    """DeepSeek V4.1 Flash served by default on a 128 GB M5 Max, loaded at
    102 GB unwired: the arena took the RAM less the 9.6 GB floor, the
    17.2 GB room and the 10.7 GB host overhead (64.5 GB), and lends the
    ring's room at prefill. Under the 114.2 GB ceiling 24.1 GB look
    free, and the old ceiling-side margins left 3.8 GB, so a 3.5 GB model
    loaded. In RAM nothing is left past what the next prefill needs."""
    import gmlx.serve.capacity as cap

    ws = 120.2e9
    ring = SimpleNamespace(_slots=None, n_slots=2, slot_bytes=4.635e9)
    pool = _ds41_beside(
        monkeypatch, ws=ws, budget=114.19e9,
        headroom=ws - 8.4e9 - 64.51e9, unwired=102e9 - 64.51e9,
        feeder=dict(nominal_bytes=64.51e9, _room_bytes=17.19e9,
                    _floor_bytes=9.56e9, _host_bytes=10.74e9,
                    _outside_bytes=0, _ring_share=9.27e9),
        ring=ring)
    assert pool._reserved_room_bytes() == pytest.approx(17.19e9)
    with pytest.raises(cap.LoadDeferred, match="memory not wired"):
        acquire(pool, "small")


def test_streaming_entry_is_priced_at_every_token_plus_arena(monkeypatch):
    # A stream: experts entry holds its every-token weights, its decode
    # arena and its prefill ring's room, not the file. Admission prices the
    # arena from the planner (or GMLX_DECODE_ARENA_GB) and the ring from
    # the planner; the built entry carries the feeder's nominal arena and
    # the ring it allocated. Pricing the file evicted every other model
    # for 330 GB of experts that never leave the disk; pricing without the
    # ring loaded a dense model into the ring's room beside a busy stream.
    from types import SimpleNamespace

    import gmlx.serve.capacity as cap
    import gmlx.serve.residency as residency
    import gmlx.stream.plan as plan

    monkeypatch.delenv("GMLX_DECODE_ARENA_GB", raising=False)
    monkeypatch.setattr(cap, "streamed_expert_bytes", lambda p: 330 * GB)
    monkeypatch.setattr(plan, "plan_path",
                        lambda p: (SimpleNamespace(ring_bytes=6 * GB),
                                   SimpleNamespace(arena_bytes=80 * GB,
                                                   ring_fits=True)))
    monkeypatch.setattr(cap, "install_boot_table",
                        lambda path, b, label, env=None: None)
    monkeypatch.setattr(_mem_policy, "preload_gate", lambda *a, **k: None)
    proxy = _RuntimeProxy(_FakeOriginal())
    feeder = SimpleNamespace(nominal_bytes=70 * GB)
    stock = SimpleNamespace(_kq_decode_feeder=feeder,
                            _kq_feeder=SimpleNamespace(slot_bytes=2 * GB))
    wrapper = SimpleNamespace(language_model=SimpleNamespace(_model=stock))

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        proxy.response_generator = SimpleNamespace(model=wrapper)
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": "M",
        }

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(100 * GB), (),
        footprint_fn=lambda p: int(340 * GB))
    asked = []
    monkeypatch.setattr(pool, "_evict_for_room",
                        lambda incoming, **k: asked.append(incoming))
    entry = pool.acquire("a", None, "auto", build_spec=SimpleNamespace(stream="experts"))
    pool.release(entry)
    assert asked == [10 * GB + 80 * GB + 6 * GB]
    assert entry.footprint == 10 * GB + 70 * GB + 4 * GB
    assert pool.stats()["resident_bytes"] == 84 * GB
    # The env cap is the arena the loader will size; the ring stays priced.
    monkeypatch.setenv("GMLX_DECODE_ARENA_GB", "60")
    assert residency._streaming_footprint("a", 340 * GB) == 10 * GB + 66 * GB
    assert residency._streaming_footprint("a", 340 * GB, {"GMLX_DECODE_ARENA_GB": "50"}) \
        == 10 * GB + 56 * GB
    # A ring the box cannot hold is not priced.
    monkeypatch.setattr(plan, "plan_path",
                        lambda p: (SimpleNamespace(ring_bytes=6 * GB),
                                   SimpleNamespace(arena_bytes=0,
                                                   ring_fits=False)))
    assert residency._streaming_footprint("a", 340 * GB) == 10 * GB + 60 * GB
    # An arena that holds the ring's room prices it once, inside the arena.
    monkeypatch.setattr(plan, "plan_path",
                        lambda p: (SimpleNamespace(ring_bytes=6 * GB),
                                   SimpleNamespace(arena_bytes=86 * GB,
                                                   ring_fits=True,
                                                   ring_shared_bytes=6 * GB)))
    assert residency._streaming_footprint("a", 340 * GB) == 10 * GB + 66 * GB
    monkeypatch.delenv("GMLX_DECODE_ARENA_GB")
    assert residency._streaming_footprint("a", 340 * GB) == 10 * GB + 86 * GB
    feeder._ring_share = 4 * GB
    assert residency._prefill_ring_of(proxy.response_generator) == 0
    # A dense entry (no feeder) is still its file.
    stock._kq_decode_feeder = None
    dense = pool.acquire("b", None, "auto")
    pool.release(dense)
    assert dense.footprint == 340 * GB


def _table_only_header(monkeypatch, budget=130 * GB, unwired=1000 * GB,
                       room=0):
    """A qwen4exp header whose plain build the install's ladder sends
    table-only: 150 GB of text tensors over a 130 GB budget, a 30 GB
    table that alone brings it under, 100 GB of routed experts. Under a
    110 GB budget it composes, as a stream build always does. No decode
    arena or prefill ring is priced. The check before a plain build reads
    ``unwired`` bytes of memory not wired and a KV room of ``room``, with
    no kernel floor, or from ``unwired()`` when it is callable. The
    load maps the table MLX-tracked, as an mlx-kquant without untracked
    views does, so the build credits it."""
    import gmlx.device as dev
    import gmlx.load.discovery as disc
    import gmlx.serve.capacity as cap
    import gmlx.stream.budget as bmod
    import gmlx.stream.plan as plan
    import gmlx.stream.table_stream as ts

    monkeypatch.setattr(bmod, "unwired_ram_bytes",
                        unwired if callable(unwired) else lambda: unwired)
    monkeypatch.setattr(bmod, "kernel_floor_bytes", lambda: 0.0)
    monkeypatch.setattr(_mem_policy, "_SETTLE_STEP_S", 0)
    # A streamed chunk's room would be 50 GB larger.
    monkeypatch.setattr(
        bmod, "kv_room_bytes", lambda *a, resident=False, **k: SimpleNamespace(
            bytes=room if resident else room + 50 * GB, priced=False, depth=0))
    monkeypatch.setattr(ts, "_EXPERTS_FOR_MEMORY", {})
    monkeypatch.setattr(ts, "_HOLD_ALLOWED", set())
    monkeypatch.setattr(ts, "untracked_tables_supported", lambda: False)

    monkeypatch.setattr(cap, "streamed_expert_bytes", lambda p: 100 * GB)
    monkeypatch.setattr(cap, "streamed_table_bytes", lambda p: 30 * GB)
    monkeypatch.setattr(cap, "_table_shards", lambda p: ([p], "qwen4exp"))
    # The page cache holds the table.
    monkeypatch.setattr(cap, "table_pages_cached", lambda p: True)
    monkeypatch.setattr(disc, "text_tensor_bytes", lambda p: 150 * GB)
    monkeypatch.setattr(dev, "stream_budget_bytes", lambda: budget)
    monkeypatch.setattr(ts, "table_streaming_active",
                        lambda m: getattr(m, "tables", False))
    monkeypatch.setattr(plan, "plan_path", lambda p: None)
    for name in ("GMLX_STREAM_PLE", "GMLX_STREAM_PLE_COMPOSE",
                 "GMLX_DECODE_ARENA_GB"):
        monkeypatch.delenv(name, raising=False)


def _table_only_pool(monkeypatch, streamed_model, evict=False):
    import gmlx.gen.prefill_decay as pd
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.serve.capacity as cap

    for name in ("_STREAMED_TRACKED", "_STREAMED_CAP", "_UNTRACKED_OWNERS",
                 "_UNTRACKED_WEIGHTS", "_BUILD_CREDIT"):
        monkeypatch.setattr(mem_ceiling, name, {})
    monkeypatch.setattr(pd.mx, "get_active_memory", lambda: 0)
    tables = []
    monkeypatch.setattr(cap, "install_boot_table",
                        lambda path, b, label, env=None: tables.append(b))
    monkeypatch.setattr(_mem_policy, "preload_gate", lambda *a, **k: None)
    proxy = _RuntimeProxy(_FakeOriginal())
    credits = []

    def fake_stock_get(model_path, adapter_path, *, model_kind="auto"):
        credits.append(dict(mem_ceiling._BUILD_CREDIT))
        proxy.response_generator = SimpleNamespace(model=streamed_model)
        proxy.model_cache = {
            "cache_key": (model_path, adapter_path, model_kind),
            "model_path": model_path,
            "model": "M",
        }

    pool = _ResidencyPool(
        proxy, fake_stock_get, lambda: True, int(200 * GB), (),
        footprint_fn=lambda p: int(150 * GB))
    asked = []
    if not evict:
        monkeypatch.setattr(pool, "_evict_for_room",
                            lambda incoming, **k: asked.append(incoming))
    return pool, tables, credits, asked


@pytest.mark.parametrize("whole", [False, True])
def test_a_plain_build_whose_table_brings_it_under_prices_the_resident_experts(
        monkeypatch, caplog, whole):
    """Over the budget, a table that alone brings the model under it
    streams and the experts stay resident: admission, the entry, the boot
    table and the build credit discount the table alone. ``whole``: the
    150 GB file under a 160 GB budget, whose check clears the whole set:
    the load holds the table, which a reclaim can drop, so admission, the
    entry and the boot table price it as room, as for the table read from
    the file, the gate never judges the file with its table, nothing is
    credited and no line says the table is offloaded. No step is latched
    for the memory free now."""
    import gmlx.serve.capacity as cap
    import gmlx.stream.table_stream as ts

    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    _table_only_header(monkeypatch, budget=(160 if whole else 130) * GB)
    model = SimpleNamespace(_kq_streaming=False, tables=not whole)
    pool, tables, credits, asked = _table_only_pool(monkeypatch, model)

    def gate(gate_bytes, *a, quiet=False, **k):
        if gate_bytes > 130 * GB:
            raise cap.LoadDeferred("short of the memory free now")

    monkeypatch.setattr(_mem_policy, "preload_gate", gate)
    with caplog.at_level("WARNING", logger="gmlx.serve.residency"):
        entry = pool.acquire("a.gguf", None, "auto",
                             build_spec=SimpleNamespace(stream=None))
    pool.release(entry)
    assert asked == [120 * GB]   # no arena or ring
    assert entry.footprint == 120 * GB
    assert tables == [120 * GB]
    assert [c[1] for c in credits[0].values()] == ([] if whole
                                                    else [30 * GB])
    assert not ts.tables_for_memory("a.gguf")
    line = ("[stream] a.gguf: per-layer embedding table of "
            f"{30 * GB / 1e9:.1f} GB offloaded to disk")
    lines = 0 if whole else 1
    assert caplog.text.count(line) == lines
    # Unloaded, then deferred: a build the gate defers logs no line.
    assert pool.evict("a.gguf")
    assert not ts.tables_for_memory("a.gguf")

    def defer(*a, **k):
        raise cap.LoadDeferred("short of the memory free now")

    monkeypatch.setattr(_mem_policy, "preload_gate", defer)
    with caplog.at_level("WARNING", logger="gmlx.serve.residency"), \
            pytest.raises(cap.LoadDeferred):
        pool.acquire("a.gguf", None, "auto",
                     build_spec=SimpleNamespace(stream=None))
    assert caplog.text.count(line) == lines
    if whole:
        # Then built with the memory to hold it whole: the table is held
        # again, and the build is priced the same.
        monkeypatch.setattr(_mem_policy, "preload_gate", lambda *a, **k: None)
        with caplog.at_level("WARNING", logger="gmlx.serve.residency"):
            entry = pool.acquire("a.gguf", None, "auto",
                                 build_spec=SimpleNamespace(stream=None))
        pool.release(entry)
        assert asked[1:] == [120 * GB] * 2
        assert entry.footprint == 120 * GB
        assert ts.table_hold_allowed("a.gguf")
        assert caplog.text.count(line) == 0
        assert "re-pricing" not in caplog.text


@pytest.mark.parametrize("budget_gb,cached,holds", [
    (200, True, True), (200, False, True), (140, True, False),
    (140, False, False)])
def test_a_build_holds_the_per_layer_table_inside_the_budget(
        monkeypatch, caplog, budget_gb, cached, holds):
    """The 150 GB file under a 160 GB stream budget, whose check clears the
    whole set: a serve build holds its 30 GB per-layer table whenever the
    loaded models stay inside the pool's budget with it (the 120 GB
    footprint and the table: 150 GB), whether or not the OS page cache
    already holds the file, so a long-lived server does not stay on
    disk-backed table gathers after a cold start. Over the pool's budget
    the load reads the table from the file, with the same price, credit,
    and log line."""
    import gmlx.serve.capacity as cap
    import gmlx.stream.table_stream as ts

    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    _table_only_header(monkeypatch, budget=160 * GB)
    monkeypatch.setattr(cap, "table_pages_cached", lambda p: cached)
    model = SimpleNamespace(_kq_streaming=False, tables=not holds)
    pool, tables, credits, asked = _table_only_pool(monkeypatch, model)
    pool._budget = int(budget_gb * GB)
    with caplog.at_level("INFO", logger="gmlx.serve.residency"):
        entry = pool.acquire("a.gguf", None, "auto",
                             build_spec=SimpleNamespace(stream=None))
    pool.release(entry)
    assert ts.table_hold_allowed("a.gguf") == holds
    assert entry.footprint == 120 * GB and tables == [120 * GB]
    assert [c[1] for c in credits[0].values()] == ([] if holds
                                                    else [30 * GB])
    line = ("[stream] a.gguf: per-layer embedding table of "
            f"{30 * GB / 1e9:.1f} GB offloaded to disk")
    assert caplog.text.count(line) == (0 if holds else 1)
    why = (f"with it, the loaded models pass the "
           f"{budget_gb * GB / 1e9:.1f} GB budget")
    assert caplog.text.count(why) == (0 if holds else 1)


@pytest.mark.parametrize("tables,experts", [
    (None, True), ("disk", True), (None, False)])
def test_a_hy4_flash_build_says_where_its_engram_table_is(
        monkeypatch, caplog, tmp_path, tables, experts):
    """A plain build of Hy4-flash whose check clears the whole model holds
    its engram table in memory as its bytes: the build never logs it as
    offloaded to disk, which it did before (its worker says it is held:
    ``test_table_hold``). ``tables: disk`` reads it from the file, and so
    does a load no check cleared (here a header without experts, which
    none judges), and the log says so."""
    from helpers import mint_type43_gguf

    import gmlx.device as dev
    import gmlx.serve.capacity as cap
    import gmlx.stream.budget as bmod
    import gmlx.stream.plan as plan
    import gmlx.stream.table_stream as ts

    path = str(tmp_path / "hy.gguf")
    ffn = "ffn_up_exps" if experts else "ffn_up"
    mint_type43_gguf(path, [
        (f"blk.1.{ffn}.weight", (1 << 16,), "STQ1_0", None),
        ("per_layer_token_embd.weight", (96, 1 << 20), "F8_E4M3", None)],
        arch="hy_v4_flash")
    table = 96 << 20
    monkeypatch.setattr(bmod, "unwired_ram_bytes", lambda: 1000 * GB)
    monkeypatch.setattr(bmod, "kernel_floor_bytes", lambda: 0.0)
    monkeypatch.setattr(_mem_policy, "_SETTLE_STEP_S", 0)
    monkeypatch.setattr(
        bmod, "kv_room_bytes", lambda *a, **k: SimpleNamespace(
            bytes=0, priced=False, depth=0))
    monkeypatch.setattr(dev, "stream_budget_bytes", lambda: 100 * GB)
    monkeypatch.setattr(plan, "plan_path", lambda p: None)
    for name in ("_FOR_MEMORY", "_HOLD_ALLOWED"):
        monkeypatch.setattr(ts, name, set())
    monkeypatch.setattr(ts, "_EXPERTS_FOR_MEMORY", {})
    monkeypatch.setattr(ts, "_FORCED", False)
    for name in ("GMLX_STREAM_PLE", "GMLX_STREAM_PLE_COMPOSE",
                 "GMLX_DECODE_ARENA_GB"):
        monkeypatch.delenv(name, raising=False)
    if tables:
        monkeypatch.setenv("GMLX_STREAM_PLE", tables)
    assert bool(cap.streamed_expert_bytes(path)) == experts
    pool, *_ = _table_only_pool(
        monkeypatch, SimpleNamespace(_kq_streaming=False, tables=False))
    with caplog.at_level("WARNING", logger="gmlx.serve.residency"):
        entry = pool.acquire(path, None, "auto",
                             build_spec=SimpleNamespace(stream=None))
    pool.release(entry)
    holds = experts and not tables
    assert ts.table_hold_allowed(path) == experts
    assert caplog.text.count("offloaded to disk") == (0 if holds else 1)
    assert caplog.text.count(
        f"engram table of {table / 1e9:.1f} GB offloaded to disk") == (
            0 if holds else 1)


@pytest.mark.parametrize("experts,stream,arch", [
    (100 * GB, None, "qwen4exp"), (0, None, "qwen4exp"),
    (100 * GB, "experts", "qwen4exp"), (100 * GB, None, "diffusion-gemma")])
def test_a_plain_moe_build_wires_in_chunks_at_its_install(
        monkeypatch, experts, stream, arch):
    """The gate admits a plain build of a MoE on memory not wired, so its
    load starts with the chunked wire latched: the warm touch leaves the
    weights to the install's guard. A dense build, a stream build and a
    diffusion model, which has no install, clear a latch an earlier build
    left."""
    import gmlx.serve.capacity as cap
    import gmlx.stream.table_stream as ts

    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    monkeypatch.setattr(ts, "_GUARDED", {})
    _table_only_header(monkeypatch, budget=200 * GB)
    monkeypatch.setattr(cap, "streamed_expert_bytes", lambda p: experts)
    monkeypatch.setattr(cap, "_table_shards", lambda p: ([p], arch))
    model = SimpleNamespace(_kq_streaming=stream is not None, tables=False)
    pool, _tables, _credits, _asked = _table_only_pool(monkeypatch, model)
    stock = pool._stock_get
    seen = []

    def get(*a, **k):
        seen.append(ts.resident_wire_guarded("a.gguf"))
        return stock(*a, **k)

    pool._stock_get = get
    plain = bool(experts) and stream is None and arch == "qwen4exp"
    ts.guard_resident_wire("a.gguf", not plain)
    entry = pool.acquire("a.gguf", None, "auto",
                         build_spec=SimpleNamespace(stream=stream))
    pool.release(entry)
    assert seen == [plain]


@pytest.mark.parametrize("unwired,stream,held", [
    (1000 * GB, None, True), (100 * GB, None, False),
    (1000 * GB, "experts", False)])
def test_a_build_holds_its_tables_only_after_a_check_that_passed(
        monkeypatch, unwired, stream, held):
    """A build's load holds a table as its bytes only when the check
    before it judged the live memory and passed
    (``table_stream.allow_table_hold``): a plain build that fits. One
    short of memory streams its experts and a stream build runs no such
    check; neither holds a table, whatever an earlier build of the path
    latched."""
    import gmlx.stream.table_stream as ts

    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    monkeypatch.setattr(ts, "_GUARDED", {})
    monkeypatch.setattr(ts, "_HOLD_ALLOWED", set())
    _table_only_header(monkeypatch, budget=200 * GB, unwired=unwired)
    model = SimpleNamespace(_kq_streaming=not held, tables=False)
    pool, _tables, _credits, _asked = _table_only_pool(monkeypatch, model)
    stock = pool._stock_get
    seen = []

    def get(*a, **k):
        seen.append(ts.table_hold_allowed("a.gguf"))
        return stock(*a, **k)

    pool._stock_get = get
    ts.allow_table_hold("a.gguf", not held)
    entry = pool.acquire("a.gguf", None, "auto",
                         build_spec=SimpleNamespace(stream=stream))
    pool.release(entry)
    assert seen == [held]


def test_a_plain_build_reprices_experts_that_stream_for_want_of_memory(
        monkeypatch, caplog):
    _table_only_header(monkeypatch)
    model = SimpleNamespace(_kq_streaming=True, tables=True)   # it composed
    pool, tables, credits, asked = _table_only_pool(monkeypatch, model)
    with caplog.at_level("WARNING", logger="gmlx.serve.residency"):
        entry = pool.acquire("a.gguf", None, "auto",
                             build_spec=SimpleNamespace(stream=None))
    pool.release(entry)
    assert entry.footprint == 20 * GB
    assert tables == [120 * GB, 20 * GB]
    assert "re-pricing" in caplog.text


@pytest.mark.parametrize("unwired,kept", [
    (200 * GB, "all"), (160 * GB, "experts"), (130 * GB, "nothing")])
def test_a_plain_moe_build_is_judged_with_its_kv_room_before_the_load(
        monkeypatch, caplog, unwired, kept):
    """As a run judges it: the 150 GB set reads its 30 GB table from the
    file, and with a 20 GB KV room keeps its experts in memory or streams
    them, decided before the load so its install never starts a wire the
    chunk guard stops for want of that room. ``all``: GMLX_STREAM_PLE=0
    keeps the table in memory too. A build kept in memory loads with
    another model's raised wired limit held at 0, so its walk wires
    nothing ahead of the guard, and gets the limit back after, unless
    something of it streams."""
    import mlx.core as mx

    import gmlx.stream.table_stream as ts
    from gmlx.stream.budget import STREAM_FREE_NOW

    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    monkeypatch.setattr(ts, "_GUARDED", {})
    _table_only_header(monkeypatch, budget=200 * GB, unwired=unwired,
                       room=20 * GB)
    if kept == "all":
        monkeypatch.setenv("GMLX_STREAM_PLE", "0")
    model = (SimpleNamespace() if kept == "all" else SimpleNamespace(
        _kq_streaming=kept == "nothing", tables=True))
    pool, tables, _credits, asked = _table_only_pool(monkeypatch, model)
    stock = pool._stock_get
    seen = []

    def get(*a, **k):
        assert limit == [0]
        room, extra = ts.guarded_wire_keep("a.gguf")
        kept_rooms.append((room and room.bytes, extra))
        seen.append((ts.resident_wire_guarded("a.gguf"),
                     ts.tables_for_memory("a.gguf"),
                     ts.experts_stream_for_memory("a.gguf")))
        return stock(*a, **k)

    pool._stock_get = get
    kept_rooms = []
    limit = [90 * GB]

    def set_limit(n):
        prev, limit[0] = limit[0], n
        return prev

    monkeypatch.setattr(mx, "set_wired_limit", set_limit)
    with caplog.at_level("WARNING", logger="gmlx.serve.residency"):
        entry = pool.acquire("a.gguf", None, "auto",
                             build_spec=SimpleNamespace(stream=None))
    pool.release(entry)
    # The budget step reads the table from the file, so no build latches
    # the table step for the memory free now.
    assert seen == [{"all": (True, False, ""),
                     "experts": (True, False, ""),
                     "nothing": (False, False, "unwired")}[kept]]
    # The install's guard keeps the room the check kept.
    assert kept_rooms == [(None if kept == "nothing" else 20 * GB, 0)]
    # A streamed table or experts keep the sweep off for the process.
    assert limit == [90 * GB if kept == "all" else 0]
    want = {"all": 150, "experts": 120, "nothing": 20}[kept] * GB
    assert entry.footprint == want and tables == [want]
    assert "re-pricing" not in caplog.text
    assert (STREAM_FREE_NOW in caplog.text) is (kept == "nothing")


def test_a_build_right_after_an_unload_keeps_its_experts_in_memory(
        monkeypatch):
    """The check reads 130 GB not wired while the model unloaded for the
    build unwires its pages, and 200 GB once they land: the 150 GB set
    beside its 20 GB room is judged on the memory that landed, and its
    experts stay in memory, its table held as the room a reclaim frees."""
    import gmlx.stream.table_stream as ts

    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    monkeypatch.setattr(ts, "_GUARDED", {})
    landed = []
    _table_only_header(monkeypatch, budget=200 * GB, room=20 * GB,
                       unwired=lambda: (200 if landed else 130) * GB)

    def settle(sample, free, need):
        landed.append(True)
        return sample()

    monkeypatch.setattr(_mem_policy, "_settle_unwired", settle)
    model = SimpleNamespace(_kq_streaming=False, tables=False)
    pool, tables, _credits, _asked = _table_only_pool(monkeypatch, model)
    entry = pool.acquire("a.gguf", None, "auto",
                         build_spec=SimpleNamespace(stream=None))
    pool.release(entry)
    assert landed and ts.table_hold_allowed("a.gguf")
    assert entry.footprint == 120 * GB and tables == [120 * GB]


@pytest.mark.parametrize("auto,unwired,kept", [
    (True, 175 * GB, True), (False, 175 * GB, False), (True, 160 * GB, False)])
def test_a_build_whose_auto_drafter_does_not_fit_leaves_it_out(
        monkeypatch, caplog, auto, unwired, kept):
    """The 150 GB set with a 10 GB MTP head and a 20 GB KV room, beside
    175 GB not wired: the experts fit alone. An auto drafter is left out
    of the load, as a run leaves it, and the experts stay in memory. A
    drafter the config asks for keeps them streaming. At 160 GB the
    experts stream, and the auto drafter stays out, as in a run."""
    import gmlx.load.discovery as disc
    import gmlx.stream.table_stream as ts

    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    monkeypatch.setattr(ts, "_GUARDED", {})
    _table_only_header(monkeypatch, budget=200 * GB, unwired=unwired,
                       room=20 * GB)
    import gmlx.serve.capacity as cap

    monkeypatch.setattr(cap, "streamed_table_bytes", lambda p: 0)
    monkeypatch.setattr(disc, "mtp_block_bytes", lambda p: 10 * GB)
    model = (SimpleNamespace() if kept
             else SimpleNamespace(_kq_streaming=True))
    pool, _tables, _credits, _asked = _table_only_pool(monkeypatch, model)
    stock = pool._stock_get
    speculative = []

    def get(*a, **k):
        speculative.append(os.environ.get("MLX_VLM_GGUF_SPECULATIVE"))
        return stock(*a, **k)

    pool._stock_get = get
    spec = SimpleNamespace(stream=None, speculative=True, draft_gguf=None,
                           mmproj=None, speculative_auto=auto)
    before = os.environ.get("MLX_VLM_GGUF_SPECULATIVE")
    with caplog.at_level("WARNING", logger="gmlx.serve.residency"):
        entry = pool.acquire("a.gguf", None, "auto", build_spec=spec)
    pool.release(entry)
    assert speculative == ["0" if auto else None]
    assert os.environ.get("MLX_VLM_GGUF_SPECULATIVE") == before
    assert ("auto MTP is off" in caplog.text) is kept
    assert ts.experts_stream_for_memory("a.gguf") == ("" if kept
                                                     else "unwired")
    assert (entry.footprint == 150 * GB) is kept


def _headed_gguf(path, arch, kv, shape=(64, 4)):
    """A GGUF of ``arch`` with the uint32 keys ``kv`` and one float32
    tensor of ``shape``."""
    import numpy as np
    from gguf import GGUFWriter

    path.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(path), arch)
    for k, v in kv.items():
        w.add_uint32(k, v)
    w.add_tensor("token_embd.weight", np.zeros(shape, np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


def _dsv4_beside_its_mtp_folder(tmp_path):
    """A DeepSeek-V4 GGUF whose header declares a head, and its DSpark
    drafter in MTP/ beside it: ``(target, drafter)``."""
    folder = tmp_path / "DeepSeek-V4-Flash-GGUF"
    target = _headed_gguf(folder / "DeepSeek-V4-Flash-Q4_K_M.gguf", "deepseek4",
                          {"deepseek4.embedding_length": 4096,
                           "deepseek4.nextn_predict_layers": 1})
    drafter = _headed_gguf(folder / "MTP" / "DeepSeek-V4-Flash-DSpark-Q8_0.gguf",
                           "deepseek4-dspark",
                           {"deepseek4-dspark.embedding_length": 4096})
    return target, drafter


def test_a_build_prices_the_drafter_its_load_finds_in_an_mtp_folder(
        monkeypatch, tmp_path, capsys):
    """The default scan pairs a DeepSeek-V4 with the drafter in its MTP/
    folder, the one its load finds there with no drafter named. The build
    prices that file either way, not the NextN blocks the model does not
    carry."""
    from gmlx.config import DiscoverSpec, ServerCfg
    from gmlx.load import discovery
    from gmlx.serve.residency_footprint import _drafter_bytes

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    target, drafter = _dsv4_beside_its_mtp_folder(tmp_path)
    cfg = ServerCfg(model_dirs=[os.path.dirname(target)],
                    discover=[DiscoverSpec()])
    discovery.merge_discovered(cfg)
    capsys.readouterr()
    (m,) = cfg.models.values()
    assert m.speculative and m.draft_gguf == drafter
    for named in (None, m.draft_gguf):
        spec = SimpleNamespace(speculative=True, draft_gguf=named)
        assert _drafter_bytes(target, spec) == discovery.drafter_resident_bytes(drafter)
    assert discovery.drafter_resident_bytes(drafter) > 0


def test_a_build_prices_the_drafter_its_entry_names_over_the_one_in_mtp(
        monkeypatch, tmp_path):
    """An entry's draft_gguf, as discovery pairs one, beside a model whose
    MTP/ folder holds another drafter: the load takes the named file, so
    the build prices it."""
    from gmlx.load import discovery
    from gmlx.serve.residency_footprint import _drafter_bytes

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    target, found = _dsv4_beside_its_mtp_folder(tmp_path)
    named = _headed_gguf(tmp_path / "other" / "DeepSeek-V4-Flash-DSpark-BF16.gguf",
                         "deepseek4-dspark",
                         {"deepseek4-dspark.embedding_length": 4096},
                         shape=(512, 64))
    want = discovery.drafter_resident_bytes(named)
    assert want != discovery.drafter_resident_bytes(found)
    spec = SimpleNamespace(speculative=True, draft_gguf=named)
    assert _drafter_bytes(target, spec) == want


def _serve_entry(monkeypatch, tmp_path, *, vlm, auto, family="dsv4",
                 draft=None):
    """A pool whose builds of one entry go through the load bridge, over a
    serveable load whose speculative build with no drafter named resolves
    the companion as the real one does. ``family``: a DeepSeek-V4 whose
    header declares a head, with no companion, or a Qwen3.5 that drafts
    with its own head. ``draft``: the entry's draft_gguf. Returns
    ``(build, builds, folder)``: ``build()`` loads the entry once and
    releases it, and checks that the env it handed the pool came back as
    it went; ``builds`` records ``(vlm, speculative, drafter name)`` per
    serveable load."""
    import dataclasses
    import importlib

    import gmlx.serve.bridge_vlm as serving
    from gmlx.config import ResolvedModel, env_for
    from gmlx.load.discovery import header_model_type
    from gmlx.spec.mtp_load import _resolve_companion_drafter

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    if family == "dsv4":
        folder = tmp_path / "DeepSeek-V4-Flash-GGUF"
        target = _headed_gguf(folder / "DeepSeek-V4-Flash-Q4_K_M.gguf",
                              "deepseek4",
                              {"deepseek4.embedding_length": 4096,
                               "deepseek4.nextn_predict_layers": 1})
    else:
        folder = tmp_path / "Qwen3.5-9B-GGUF"
        target = _headed_gguf(folder / "Qwen3.5-9B-Q4_K_M.gguf", "qwen35",
                              {"qwen35.embedding_length": 4096,
                               "qwen35.nextn_predict_layers": 1})
    mmproj = None
    if vlm:
        mmproj = str(folder / "mmproj-F16.gguf")
        with open(mmproj, "wb") as f:
            f.write(b"GGUF")
    builds = []

    def serveable(model_path, *, mmproj_path=None, speculative=False,
                  draft_gguf_path=None, **k):
        builds.append((mmproj_path is not None, speculative,
                       os.path.basename(draft_gguf_path) if draft_gguf_path
                       else None))
        if speculative and not draft_gguf_path:
            _resolve_companion_drafter(header_model_type(model_path),
                                       model_path, log=print)
        return ("SERVEABLE", model_path)

    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    monkeypatch.setattr(gen, serving._BRIDGE_FLAG, False, raising=False)
    monkeypatch.setattr(gen, "load_model_resources",
                        lambda p, a=None: ("ORIG", p), raising=False)
    monkeypatch.setattr(serving, "load_serveable_model", serveable)
    for name in ("_GGUF_VLM_REGISTRY", "_GGUF_MTP_REGISTRY",
                 "_MTP_DRAFTER_STASH"):
        monkeypatch.setattr(serving, name, {})
    for key in ("MLX_VLM_DRAFT_MODEL", "MLX_VLM_DRAFT_KIND",
                "MLX_VLM_GGUF_SPECULATIVE", "MLX_VLM_GGUF_DRAFT"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    serving.install_gguf_server_bridge()
    if vlm:
        serving.register_gguf_vlm(target, mmproj)
    pool, _tables, _credits, _asked = _table_only_pool(monkeypatch,
                                                       SimpleNamespace())
    stock = pool._stock_get

    def get(model_path, adapter_path, *, model_kind="auto"):
        gen.load_model_resources(model_path)
        return stock(model_path, adapter_path, model_kind=model_kind)

    pool._stock_get = get
    spec = dataclasses.replace(
        ResolvedModel(id="m", path=target, sampling={}, load={}, cache={},
                      system=None, speculative=True, mmproj=mmproj,
                      draft_gguf=draft, pin=False, ttl_s=None),
        speculative_auto=auto)

    def build():
        env = env_for(spec)
        sent = dict(env)
        pool.clear()
        entry = pool.acquire(target, None, "auto", env=env, build_spec=spec)
        pool.release(entry)
        assert env == sent
        assert "MLX_VLM_GGUF_SPECULATIVE" not in os.environ

    return build, builds, folder


def _errors(caplog):
    return [r for r in caplog.records if r.levelname == "ERROR"]


@pytest.mark.parametrize("vlm", [False, True])
def test_an_auto_dsv4_entry_with_no_companion_builds_plain_once(
        monkeypatch, tmp_path, caplog, vlm):
    """Discovery turns auto MTP on for a DeepSeek-V4 whose header declares
    a head, and its load drafts only with a companion. With none beside
    it, the build loads plain from the start and says so in one line,
    where the speculative build refused, logged an ERROR and the model
    built again plain (on the VLM path, the whole VLM twice). Once a
    companion lands beside it, the next load drafts with it."""
    build, builds, folder = _serve_entry(monkeypatch, tmp_path, vlm=vlm,
                                         auto=True)
    with caplog.at_level("INFO"):
        build()
    assert builds == [(vlm, False, None)]
    assert _errors(caplog) == []
    assert caplog.text.count("serving it without speculative decoding") == 1
    # The entry keeps auto: a companion added later drafts from the next
    # load.
    _headed_gguf(folder / "MTP" / "DeepSeek-V4-Flash-DSpark-Q8_0.gguf",
                 "deepseek4-dspark", {"deepseek4-dspark.embedding_length": 4096})
    caplog.clear()
    with caplog.at_level("INFO"):
        build()
    assert builds == [(vlm, False, None), (vlm, True, None)]
    assert "without speculative decoding" not in caplog.text


@pytest.mark.parametrize("vlm", [False, True])
@pytest.mark.parametrize("case", ["qwen35-head", "dsv4-named-drafter"])
def test_an_auto_entry_with_a_drafter_to_load_drafts(
        monkeypatch, tmp_path, caplog, case, vlm):
    """Auto entries the build keeps speculative: a Qwen3.5 that drafts
    with the head in its file, and a DeepSeek-V4 with no companion beside
    it whose entry names a drafter elsewhere, as discovery pairs one from
    another folder. Each builds once, with its drafter."""
    named = None
    if case == "dsv4-named-drafter":
        named = _headed_gguf(
            tmp_path / "drafters" / "DeepSeek-V4-Flash-DSpark-BF16.gguf",
            "deepseek4-dspark", {"deepseek4-dspark.embedding_length": 4096})
    build, builds, _folder = _serve_entry(
        monkeypatch, tmp_path, vlm=vlm, auto=True,
        family="qwen35" if case == "qwen35-head" else "dsv4", draft=named)
    with caplog.at_level("INFO"):
        build()
    assert builds == [(vlm, True, os.path.basename(named) if named else None)]
    assert _errors(caplog) == []
    assert "without speculative decoding" not in caplog.text


def test_an_entry_that_asks_for_speculative_keeps_the_refusal(
        monkeypatch, tmp_path, caplog):
    """``speculative: true`` on DeepSeek-V4 with no companion: the build
    tries the drafter it was asked for, and the refusal is logged before
    the model serves plain."""
    build, builds, _folder = _serve_entry(monkeypatch, tmp_path, vlm=False,
                                          auto=False)
    with caplog.at_level("INFO"):
        build()
    assert builds == [(False, True, None), (False, False, None)]
    assert len(_errors(caplog)) == 1
    assert "needs its companion drafter" in caplog.text


def test_the_boot_table_tags_mtp_as_the_build_decides(
        monkeypatch, tmp_path, capsys):
    """The model table serve prints at start tags an entry [mtp] when its
    build loads a drafter. An auto DeepSeek-V4 entry with no companion
    builds plain, so it carries no tag until a companion lands in its
    MTP/ folder; one set to `speculative: true` builds speculative, and
    its load names the missing companion. A Qwen3.5 with its own head
    keeps the tag, as does an entry that sets only `draft_gguf` or only
    `native_mtp`."""
    from gmlx.config import ModelCfg
    from gmlx.serve.server import _print_models

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    folder = tmp_path / "DeepSeek-V4-Flash-GGUF"
    _headed_gguf(folder / "DeepSeek-V4-Flash-Q4_K_M.gguf", "deepseek4",
                 {"deepseek4.embedding_length": 4096,
                  "deepseek4.nextn_predict_layers": 1})
    qwen = _headed_gguf(tmp_path / "Qwen3.5-9B-GGUF" / "Qwen3.5-9B-Q4_K_M.gguf",
                        "qwen35", {"qwen35.embedding_length": 4096,
                                   "qwen35.nextn_predict_layers": 1})
    dflash = _headed_gguf(tmp_path / "Qwen3.5-9B-GGUF" / "Qwen3.5-9B-DFlash-Q8_0.gguf",
                          "dflash", {"dflash.embedding_length": 4096})
    # A config entry's path is relative to model_dirs.
    dsv4 = "DeepSeek-V4-Flash-GGUF/DeepSeek-V4-Flash-Q4_K_M.gguf"
    models = {
        "dsv4": ModelCfg(id="dsv4", path=dsv4, speculative=True,
                         speculative_auto=True),
        "dsv4-on": ModelCfg(id="dsv4-on", path=dsv4, speculative=True),
        "qwen": ModelCfg(id="qwen", path=qwen, speculative=True,
                         speculative_auto=True),
        "draft": ModelCfg(id="draft", path=qwen, draft_gguf=dflash),
        "native": ModelCfg(id="native", path=qwen, native_mtp=True),
    }

    def tagged():
        _print_models(models, [str(tmp_path)])
        return {line.split()[0]: "[mtp]" in line
                for line in capsys.readouterr().out.splitlines()}

    assert tagged() == {"dsv4": False, "dsv4-on": True, "qwen": True,
                        "draft": True, "native": True}
    _headed_gguf(folder / "MTP" / "DeepSeek-V4-Flash-DSpark-Q8_0.gguf",
                 "deepseek4-dspark", {"deepseek4-dspark.embedding_length": 4096})
    assert tagged() == dict.fromkeys(models, True)


@pytest.mark.parametrize("streamed", [True, False])
def test_a_plain_moe_build_is_repriced_on_what_its_install_did(
        monkeypatch, caplog, streamed):
    """A kept build whose chunked wire stopped streams its experts: the
    entry is priced as streaming. A build latched to stream whose load has
    no streaming install keeps them: the entry is priced up to the set a
    plain build holds, the file less its table."""
    import gmlx.stream.table_stream as ts

    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    monkeypatch.setattr(ts, "_GUARDED", {})
    _table_only_header(monkeypatch, budget=200 * GB,
                       unwired=(200 if streamed else 130) * GB, room=20 * GB)
    model = (SimpleNamespace(_kq_streaming=True, tables=True) if streamed
             else SimpleNamespace())
    pool, tables, _credits, _asked = _table_only_pool(monkeypatch, model)
    with caplog.at_level("WARNING", logger="gmlx.serve.residency"):
        entry = pool.acquire("a.gguf", None, "auto",
                             build_spec=SimpleNamespace(stream=None))
    pool.release(entry)
    assert "re-pricing" in caplog.text
    if streamed:
        assert entry.footprint == 20 * GB and tables == [120 * GB, 20 * GB]
        assert not entry.priced_up
    else:
        assert entry.footprint == 120 * GB and tables == [20 * GB, 120 * GB]
        assert entry.priced_up
        assert ts.experts_stream_for_memory("a.gguf") == ""


def test_a_stream_build_streams_the_experts_beside_the_table(monkeypatch):
    _table_only_header(monkeypatch)
    model = SimpleNamespace(_kq_streaming=True, tables=True)
    pool, tables, credits, asked = _table_only_pool(monkeypatch, model)
    entry = pool.acquire("a.gguf", None, "auto",
                         build_spec=SimpleNamespace(stream="experts"))
    pool.release(entry)
    assert asked == [20 * GB]
    assert entry.footprint == 20 * GB
    assert tables == [20 * GB]
    assert [c[1] for c in credits[0].values()] == [130 * GB]


def test_a_model_env_window_steers_the_predicted_stream(monkeypatch):
    """A per-model GMLX_STREAM_PLE or GMLX_STREAM_PLE_COMPOSE reaches the
    install through the build's env window, so the prediction reads it
    too: the entry is priced on the plan the install runs."""
    import gmlx.serve.capacity as cap

    _table_only_header(monkeypatch)
    assert cap.predicted_stream_bytes("a") == (30 * GB, 100 * GB)
    off = {"GMLX_STREAM_PLE": "0"}
    assert cap.predicted_stream_bytes("a", off) == (0, 100 * GB)
    assert cap.gathered_table_bytes("a.gguf") == 30 * GB
    assert cap.gathered_table_bytes("a.gguf", env=off) == 0
    model = SimpleNamespace(_kq_streaming=True, tables=False)
    pool, tables, credits, asked = _table_only_pool(monkeypatch, model)
    entry = pool.acquire("a", None, "auto", env=off,
                         build_spec=SimpleNamespace(stream="experts"))
    pool.release(entry)
    assert asked == [50 * GB]
    assert entry.footprint == 50 * GB
    assert tables == [50 * GB]
    assert not entry.priced_up

    _table_only_header(monkeypatch, budget=110 * GB)
    assert cap.predicted_stream_bytes("a") == (30 * GB, 100 * GB)
    kept = {"GMLX_STREAM_PLE_COMPOSE": "0"}
    assert cap.predicted_stream_bytes("a", kept) == (0, 100 * GB)


def _repriced_up(monkeypatch, busy):
    """Predicted compose at 20 GB resident, installed with the experts
    streamed and the table in memory at 50 GB, in a 200 GB pool beside a
    160 GB resident that fit the prediction."""
    from gmlx.serve.residency import _Entry

    _table_only_header(monkeypatch, budget=110 * GB)
    model = SimpleNamespace(_kq_streaming=True, tables=False)
    pool, tables, _, _ = _table_only_pool(monkeypatch, model, evict=True)
    key = ("b", None, "auto")
    pool._entries[key] = _Entry(cache_key=key, model_path="b",
                                footprint=160 * GB, busy=busy)
    torn = []
    monkeypatch.setattr(pool, "_teardown",
                        lambda e, released=None: torn.append(e.model_path))
    return pool, tables, torn


def test_a_build_repriced_up_evicts_an_idle_model_for_room(monkeypatch):
    pool, tables, torn = _repriced_up(monkeypatch, busy=0)
    entry = pool.acquire("a", None, "auto",
                         build_spec=SimpleNamespace(stream="experts"))
    pool.release(entry)
    assert tables == [20 * GB, 50 * GB]
    assert entry.footprint == 50 * GB
    assert torn == ["b"]
    assert list(pool._entries) == [("a", None, "auto")]


def test_a_build_repriced_up_beside_a_busy_model_defers(monkeypatch):
    import pytest

    from gmlx.serve.capacity import LoadDeferred

    pool, tables, torn = _repriced_up(monkeypatch, busy=1)
    with pytest.raises(LoadDeferred, match="does not fit the"):
        pool.acquire("a", None, "auto",
                     build_spec=SimpleNamespace(stream="experts"))
    assert torn == ["a"]
    assert list(pool._entries) == [("b", None, "auto")]
    assert not pool._entries[("b", None, "auto")].draining


def test_a_build_repriced_up_beside_a_busy_segment_drains_it_and_defers(
        monkeypatch):
    """The refit defers for bytes only a busy segment another Mac placed
    here holds: that segment is marked draining, so a retry finds the
    room, as a load that drains finds it."""
    import pytest

    from gmlx.serve.capacity import LoadDeferred
    from gmlx.serve.residency import SEGMENT_KIND, _Entry

    pool, _tables, torn = _repriced_up(monkeypatch, busy=1)
    del pool._entries[("b", None, "auto")]
    key = ("b", None, SEGMENT_KIND, 2, 4)
    seg = _Entry(cache_key=key, model_path="b", footprint=160 * GB, busy=1,
                 kind=SEGMENT_KIND)
    pool._entries[key] = seg
    with pytest.raises(LoadDeferred, match="does not fit the"):
        pool.acquire("a", None, "auto",
                     build_spec=SimpleNamespace(stream="experts"))
    assert torn == ["a"] and seg.draining
    assert list(pool._entries) == [key]


def test_an_interrupt_in_one_teardown_wakes_the_waiters_of_the_rest(
        monkeypatch):
    """An exception that is no Exception, such as an interrupt, ends the
    teardown of the first of two victims and leaves the second untried:
    the waiters on both wake all the same."""
    import pytest

    _, pool, _ = make_pool(64, {"A": 4, "B": 4})
    a, b = acquire(pool, "A"), acquire(pool, "B")

    class Stop(BaseException):
        pass

    def teardown_chat(entry):
        raise Stop
    monkeypatch.setattr(pool, "_teardown_chat", teardown_chat)
    torn: list = []
    with pool._lock:
        pool._detach(a, torn)
        pool._detach(b, torn)
    with pytest.raises(Stop):
        pool._teardown_all(torn, [])
    assert a.gone.is_set() and b.gone.is_set()


def test_a_build_repriced_up_releases_an_evicted_image_off_the_lock(
        monkeypatch):
    """The image entry was busy when acquire decided the worker
    reservation and is idle at the refit. Its release runs on the image
    worker, where a reservation taken since waits on the build lock, so
    it runs after the build lock drops."""
    from gmlx.serve.residency import IMAGE_KIND, _Entry

    _table_only_header(monkeypatch, budget=110 * GB)
    model = SimpleNamespace(_kq_streaming=True, tables=False)
    pool, _, _, _ = _table_only_pool(monkeypatch, model, evict=True)
    key = ("img", None, IMAGE_KIND)
    image = _Entry(cache_key=key, model_path="img", footprint=160 * GB,
                   busy=1, kind=IMAGE_KIND, pipeline="P")
    pool._entries[key] = image
    stock_get = pool._stock_get

    def stock_get_then_image_done(*a, **k):
        stock_get(*a, **k)
        image.busy = 0

    pool._stock_get = stock_get_then_image_done
    released = []

    def release_on_worker(box):
        # The worker runs it only once the build lock is free.
        free = pool._build_lock.acquire(blocking=False)
        if free:
            pool._build_lock.release()
        released.append((list(box), free))

    pool._image_fns = (None, None, release_on_worker)
    entry = pool.acquire("a", None, "auto",
                         build_spec=SimpleNamespace(stream="experts"))
    pool.release(entry)
    assert released == [(["P"], True)]
    assert list(pool._entries) == [("a", None, "auto")]


def test_a_build_takes_the_image_worker_to_evict_an_image_gone_idle(
        monkeypatch):
    """The image entry is busy when acquire decides the worker
    reservation and idle at the eviction before the build. Its release
    never runs under the build lock without the reservation: the first
    attempt evicts nothing, the second holds the worker, and the build
    completes."""
    import contextlib

    from gmlx.serve import image_service
    from gmlx.serve.residency import IMAGE_KIND, _Entry

    _table_only_header(monkeypatch)
    model = SimpleNamespace(_kq_streaming=False, tables=True)
    pool, _, _, _ = _table_only_pool(monkeypatch, model, evict=True)
    key = ("img", None, IMAGE_KIND)
    image = _Entry(cache_key=key, model_path="img", footprint=100 * GB,
                   busy=1, kind=IMAGE_KIND, pipeline="P")
    pool._entries[key] = image

    @contextlib.contextmanager
    def reserved_worker():
        image_service.WORKER._held.run = lambda fn, *a: fn(*a)
        try:
            yield
        finally:
            image_service.WORKER._held.run = None

    monkeypatch.setattr(image_service, "reserved_worker", reserved_worker)
    worker_for = pool._worker_for
    forced = []

    def worker_for_then_image_done(*a, **k):
        forced.append(k.get("force", False))
        ctx = worker_for(*a, **k)
        image.busy = 0                  # the image job ends meanwhile
        return ctx

    monkeypatch.setattr(pool, "_worker_for", worker_for_then_image_done)
    released = []

    def release_on_worker(box):
        free = pool._build_lock.acquire(blocking=False)
        if free:
            pool._build_lock.release()
        held = getattr(image_service.WORKER._held, "run", None) is not None
        released.append((list(box), free or held))

    pool._image_fns = (None, None, release_on_worker)
    entry = pool.acquire("a.gguf", None, "auto",
                         build_spec=SimpleNamespace(stream=None))
    pool.release(entry)
    assert released == [(["P"], True)]
    assert forced == [frozenset(), frozenset({IMAGE_KIND})]
    assert list(pool._entries) == [("a.gguf", None, "auto")]


def _image_gone_idle(monkeypatch, pool):
    """An image entry busy when the worker reservation is decided and
    idle right after; a fake reservation, and a fake worker release that
    records whether it could run: the build lock free, or the worker
    held."""
    import contextlib

    from gmlx.serve import image_service
    from gmlx.serve.residency import IMAGE_KIND, _Entry

    key = ("img", None, IMAGE_KIND)
    image = _Entry(cache_key=key, model_path="img", footprint=10 * GB,
                   busy=1, ttl=1, last_access=0.0, kind=IMAGE_KIND,
                   pipeline="P")
    pool._entries[key] = image

    @contextlib.contextmanager
    def reserved_worker():
        image_service.WORKER._held.run = lambda fn, *a: fn(*a)
        try:
            yield
        finally:
            image_service.WORKER._held.run = None

    monkeypatch.setattr(image_service, "reserved_worker", reserved_worker)
    worker_for = pool._worker_for

    def worker_for_then_image_done(*a, **k):
        ctx = worker_for(*a, **k)
        image.busy = 0                  # the image job ends meanwhile
        return ctx

    monkeypatch.setattr(pool, "_worker_for", worker_for_then_image_done)
    released = []

    def release_on_worker(box):
        free = pool._build_lock.acquire(blocking=False)
        if free:
            pool._build_lock.release()
        held = getattr(image_service.WORKER._held, "run", None) is not None
        released.append((list(box), free or held))

    pool._image_fns = (None, None, release_on_worker)
    return released


@pytest.mark.parametrize("path", ["evict", "clear", "reap_idle"])
def test_a_teardown_releases_an_image_gone_idle_off_the_lock(
        monkeypatch, path):
    """unload, clear and the TTL reaper decide the worker reservation
    before the build lock. An image entry idle by the teardown is released
    once the lock drops, where its release cannot queue behind a
    reservation that waits on the lock."""
    proxy, pool, teardowns = make_pool(100, {})
    released = _image_gone_idle(monkeypatch, pool)
    pool._in_flight_fn = lambda: 0
    pool._time_fn = lambda: 100.0
    {"evict": lambda: pool.evict("img"), "clear": pool.clear,
     "reap_idle": pool.reap_idle}[path]()
    assert released == [(["P"], True)]
    assert not pool._entries


def test_streaming_footprint_prices_the_clamped_explicit_arena(monkeypatch):
    """The loader clamps an explicit GMLX_DECODE_ARENA_GB to the
    memory not wired less the floor, the ring, the KV room and the host
    overhead, so the entry is priced at the clamped arena: priced at the
    raw value, the pre-load eviction freed more than the load took.
    GMLX_DECODE_ARENA_FORCE=1 keeps the raw value, as the loader does."""
    from types import SimpleNamespace

    import gmlx.serve.capacity as cap
    import gmlx.serve.residency as residency
    import gmlx.stream.budget as budget
    import gmlx.stream.plan as plan

    for k in ("GMLX_DECODE_ARENA_FORCE", "GMLX_DECODE_RAM_FLOOR_GB",
              "GMLX_DECODE_PAGECACHE_GB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(cap, "predicted_stream_bytes",
                        lambda p, env=None: (0, 330 * GB))
    model = SimpleNamespace(ring_bytes=8 * GB, every_token_bytes=10 * GB)
    box = SimpleNamespace(arena_bytes=60 * GB, ring_fits=True,
                          ring_shared_bytes=8 * GB, ram_bytes=128 * GB,
                          room=SimpleNamespace(bytes=20 * GB),
                          host_bytes=10 * GB)
    monkeypatch.setattr(plan, "plan_path", lambda p: (model, box))
    monkeypatch.setattr(budget, "unwired_ram_bytes",
                        lambda *a, **k: 110 * GB)
    floor = budget.host_floor_bytes(128 * GB)
    env = {"GMLX_DECODE_ARENA_GB": "70"}
    clamped = 110 * GB - 10 * GB - floor - 8 * GB - 20 * GB - 10 * GB
    assert clamped < 70 * GB
    want = 10 * GB + clamped + 8 * GB
    assert residency._streaming_footprint("a", 340 * GB, env) == want
    # A resident model the load may evict counts as free RAM.
    assert residency._streaming_footprint(
        "a", 340 * GB, env, held_bytes=30 * GB) == 10 * GB + 70 * GB + 8 * GB
    env["GMLX_DECODE_ARENA_FORCE"] = "1"
    assert residency._streaming_footprint("a", 340 * GB, env) == \
        10 * GB + 70 * GB + 8 * GB


def test_streaming_footprint_credits_streamable_tables(monkeypatch):
    """deepseek41's engram tables serve from disk like the experts; pricing
    them resident would evict every other model for room they never take."""
    from types import SimpleNamespace

    import gmlx.serve.capacity as cap
    import gmlx.serve.residency as residency
    import gmlx.stream.plan as plan

    monkeypatch.setattr(cap, "streamed_expert_bytes", lambda p: 190 * GB)
    monkeypatch.setattr(cap, "streamed_table_bytes", lambda p: 64 * GB)
    monkeypatch.setattr(plan, "plan_path",
                        lambda p: (SimpleNamespace(ring_bytes=10 * GB),
                                   SimpleNamespace(arena_bytes=75 * GB,
                                                   ring_fits=True)))
    monkeypatch.setenv("GMLX_DECODE_ARENA_GB", "0")
    every = 260 * GB - 190 * GB - 64 * GB
    assert residency._streaming_footprint("a", 260 * GB) == every + 10 * GB


def test_failed_build_is_torn_down_before_the_lock_drops(monkeypatch):
    """A build that fails after the stock load (a kv policy refusal)
    tears its model down and collects it before the next acquire gates on
    live memory, and the exception keeps its type and message."""
    import pytest

    from gmlx.serve import residency_pool as R

    proxy, pool, teardowns = make_pool(100, {"/m.gguf": 10})
    stock_get = pool._stock_get

    def failing_stock_get(model_path, adapter_path, *, model_kind="auto"):
        stock_get(model_path, adapter_path, model_kind=model_kind)
        raise RuntimeError("kv refused")

    pool._stock_get = failing_stock_get
    collected = []
    monkeypatch.setattr(R, "_collect_failed_build", lambda: collected.append(1))
    with pytest.raises(RuntimeError, match="kv refused") as info:
        acquire(pool, "/m.gguf")
    assert teardowns == ["/m.gguf"]
    assert collected == [1]
    assert not pool._entries
    # The frames of the failed build are detached from the exception.
    tb = info.value.__traceback__
    names = []
    while tb is not None:
        names.append(tb.tb_frame.f_code.co_name)
        tb = tb.tb_next
    assert "failing_stock_get" not in names


def test_failed_build_of_a_registry_cache_is_torn_down(monkeypatch):
    """Stock load turns the model cache into mlx-vlm's ModelCacheRegistry.
    A build that fails after it still tears the model down."""
    import pytest
    from gmlx._vendor.mlx_vlm.server.runtime import ModelCacheRegistry

    from gmlx.serve import residency_pool as R

    proxy, pool, teardowns = make_pool(100, {"/m.gguf": 10})
    stock_get = pool._stock_get

    def failing_stock_get(model_path, adapter_path, *, model_kind="auto"):
        stock_get(model_path, adapter_path, model_kind=model_kind)
        registry = ModelCacheRegistry()
        registry.set("text_generation", proxy.model_cache)
        proxy.model_cache = registry
        raise RuntimeError("kv refused")

    pool._stock_get = failing_stock_get
    monkeypatch.setattr(R, "_collect_failed_build", lambda: None)
    with pytest.raises(RuntimeError, match="kv refused"):
        acquire(pool, "/m.gguf")
    assert teardowns == ["/m.gguf"]
    assert not pool._entries


# Image models share the pool with chat models: their own build and
# teardown, the same budget and LRU.
def make_mixed_pool(budget_gb, footprints_gb, image_gb, monkeypatch=None):
    """A pool whose chat builds take the fake stock loaders and whose image
    builds take injected (footprint, load, release) functions sized from
    ``image_gb``: image path -> GB."""

    if monkeypatch is not None:
        monkeypatch.setattr(_mem_policy, "preload_gate", lambda *a, **k: None)
    proxy, pool, teardowns = make_pool(budget_gb, footprints_gb)
    loads, releases = [], []

    def footprint(spec):
        return int(image_gb[spec.path] * GB)

    def load(spec):
        loads.append(spec.path)
        return SimpleNamespace(pipe=f"PIPE:{spec.path}", spec=spec)

    def release(box):
        releases.append(box[0].spec.path)
        box.clear()

    pool._image_fns = (footprint, load, release)
    return proxy, pool, teardowns, loads, releases


def acquire_image(pool, path):
    from gmlx.serve.residency import IMAGE_KIND

    spec = SimpleNamespace(path=path, id=f"img:{path}")
    entry = pool.acquire(path, None, IMAGE_KIND, build_spec=spec,
                         cache_key_extra=(path,), loaded_as=spec.id)
    pool.release(entry)
    return entry


def test_image_build_takes_its_own_load_never_the_stock_get(monkeypatch):
    proxy, pool, teardowns, loads, _ = make_mixed_pool(
        100, {}, {"/dit.safetensors": 9}, monkeypatch)

    def no_stock_get(*a, **k):
        raise AssertionError("an image build reached the stock loader")

    pool._stock_get = no_stock_get
    entry = acquire_image(pool, "/dit.safetensors")
    assert loads == ["/dit.safetensors"]
    assert entry.is_image and entry.pipeline.pipe == "PIPE:/dit.safetensors"
    assert entry.footprint == 9 * GB
    assert entry.response_generator is None and entry.apc_manager is None
    assert proxy._last_entry is None          # never the chat fallback
    row = pool.stats()["resident"][0]
    assert row["kind"] == "image" and row["loaded_as"] == "img:/dit.safetensors"


def test_image_teardown_releases_on_its_own_path(monkeypatch):
    _, pool, teardowns, _, releases = make_mixed_pool(
        100, {}, {"/dit.safetensors": 9}, monkeypatch)
    entry = acquire_image(pool, "/dit.safetensors")
    assert pool.evict("/dit.safetensors")
    assert releases == ["/dit.safetensors"]
    assert teardowns == []                    # the stock unload never ran
    assert entry.pipeline is None and not pool._entries


def test_image_load_evicts_a_chat_model(monkeypatch):
    _, pool, teardowns, _, releases = make_mixed_pool(
        25, {"A.gguf": 10, "B.gguf": 10}, {"/dit.safetensors": 9},
        monkeypatch)
    acquire(pool, "A.gguf")
    acquire(pool, "B.gguf")
    acquire_image(pool, "/dit.safetensors")   # 20 + 9 > 25: evict LRU A
    assert teardowns == ["A.gguf"] and releases == []
    assert resident(pool) == {"B.gguf", "/dit.safetensors"}
    assert pool.stats()["resident_bytes"] == 19 * GB


def test_chat_load_evicts_an_image_model(monkeypatch):
    proxy, pool, teardowns, _, releases = make_mixed_pool(
        25, {"A.gguf": 10, "B.gguf": 10}, {"/dit.safetensors": 9},
        monkeypatch)
    acquire_image(pool, "/dit.safetensors")
    acquire(pool, "A.gguf")
    acquire(pool, "B.gguf")                   # 19 + 10 > 25: evict LRU image
    assert releases == ["/dit.safetensors"] and teardowns == []
    assert resident(pool) == {"A.gguf", "B.gguf"}
    kinds = {e["model_path"]: e["kind"] for e in pool.stats()["resident"]}
    assert kinds == {"A.gguf": "chat", "B.gguf": "chat"}


def test_busy_image_entry_is_not_evicted_for_a_chat_load(monkeypatch):
    from gmlx.serve.residency import IMAGE_KIND

    _, pool, _, _, releases = make_mixed_pool(
        15, {"A.gguf": 10}, {"/dit.safetensors": 9}, monkeypatch)
    spec = SimpleNamespace(path="/dit.safetensors", id="img")
    pool.acquire("/dit.safetensors", None, IMAGE_KIND, build_spec=spec)
    acquire(pool, "A.gguf")                   # over budget beside a live job
    assert releases == []
    assert resident(pool) == {"A.gguf", "/dit.safetensors"}


def test_an_image_footprint_failure_evicts_nothing(monkeypatch):
    import pytest

    _, pool, teardowns, loads, _ = make_mixed_pool(
        25, {"A.gguf": 10, "B.gguf": 10}, {}, monkeypatch)
    acquire(pool, "A.gguf")
    acquire(pool, "B.gguf")

    def not_an_image_model(spec):
        raise ValueError("no image model")

    pool._image_fns = (not_an_image_model,) + pool._image_fns[1:]
    with pytest.raises(ValueError, match="no image model"):
        acquire_image(pool, "/x.safetensors")
    assert teardowns == [] and loads == []


def test_the_stock_image_kinds_are_refused():
    import pytest

    _, pool, _ = make_pool(100, {"/m": 1})
    for kind in ("image_generation", "image_edit"):
        with pytest.raises(ValueError, match="gmlx_image"):
            pool.acquire("/m", None, kind)
    assert not pool._entries


def test_the_image_worker_is_one_named_thread():
    from gmlx.serve import image_service

    names = {image_service.WORKER.submit(
        lambda: __import__("threading").current_thread().name).result()
        for _ in range(3)}
    assert len(names) == 1 and names.pop().startswith("image-worker")


def test_no_gmlx_route_passes_a_stock_image_kind():
    """mlx-vlm's ``image_generation`` and ``image_edit`` kinds load its own
    pipelines from a request; only the copied mlx-vlm code names them."""
    import pathlib
    import re

    import gmlx

    root = pathlib.Path(gmlx.__file__).parent
    pat = re.compile(r"model_kind\s*=\s*[\"'](image_generation|image_edit)")
    hits = [str(p.relative_to(root)) for p in root.rglob("*.py")
            if "_vendor" not in p.parts and pat.search(p.read_text())]
    assert hits == []


def _release_on_another_thread(releases):
    """An image release that runs on another thread and collects there, as
    the image worker does, and waits for it."""
    import gc
    import threading

    def release(box):
        done = threading.Event()

        def run():
            try:
                releases.append(box[0].spec.path)
                box.clear()
                gc.collect()
            finally:
                done.set()

        threading.Thread(target=run, name="image-worker-stub",
                         daemon=True).start()
        done.wait()
    return release


def test_image_eviction_with_a_cyclic_busy_hold_does_not_deadlock(monkeypatch):
    """The image release waits on the worker, whose collection can finalize
    a hold that takes the pool lock: the pool must not hold it then."""
    import gc
    import threading

    _, pool, _, _, releases = make_mixed_pool(
        100, {"A.gguf": 10}, {"/dit.safetensors": 9}, monkeypatch)
    acquire_image(pool, "/dit.safetensors")
    entry = pool.acquire("A.gguf", None, "auto")
    pool._image_fns = pool._image_fns[:2] + (_release_on_another_thread(releases),)
    gc.disable()
    try:
        cycle = [_BusyHold(pool, entry)]
        cycle.append(cycle)
        del cycle
        t = threading.Thread(target=pool.evict, args=("/dit.safetensors",),
                             daemon=True)
        t.start()
        # Two full collections run on the test process's heap. A deadlock
        # never ends, so the bound only keeps one from holding the run.
        t.join(60)
        assert not t.is_alive(), "evict deadlocked against the image worker"
    finally:
        gc.enable()
    assert releases == ["/dit.safetensors"] and entry.busy == 0


def test_an_image_release_runs_without_the_pool_lock(monkeypatch):
    """Every path that tears an image entry down releases it with the pool
    lock free, so a chat acquire on another thread never waits on it."""
    import threading

    for how in ("evict", "clear", "reap", "room"):
        _, pool, _, _, releases = make_mixed_pool(
            10, {"A.gguf": 5}, {"/dit.safetensors": 9}, monkeypatch)
        acquire_image(pool, "/dit.safetensors")
        locked = []

        def release(box, _pool=pool):
            got = []

            def probe():
                ok = _pool._lock.acquire(timeout=1.0)
                got.append(ok)
                if ok:
                    _pool._lock.release()

            t = threading.Thread(target=probe)
            t.start()
            t.join()
            locked.append(not got[0])
            box.clear()

        pool._image_fns = pool._image_fns[:2] + (release,)
        if how == "evict":
            pool.evict("/dit.safetensors")
        elif how == "clear":
            pool.clear()
        elif how == "reap":
            pool._in_flight_fn = lambda: 0
            entry = next(iter(pool._entries.values()))
            entry.ttl = 1
            entry.last_access -= 10
            pool.reap_idle()
        else:
            acquire(pool, "A.gguf")
        assert locked == [False], how


def test_reaper_skips_an_image_entry_with_a_job_running(monkeypatch):
    """The server's in-flight count does not see an image job; its hold
    does."""
    from gmlx.serve.residency import IMAGE_KIND

    clock = [1000.0]
    _, pool, _, _, releases = make_mixed_pool(
        100, {}, {"/dit.safetensors": 9}, monkeypatch)
    pool._time_fn = lambda: clock[0]
    pool._in_flight_fn = lambda: 0
    spec = SimpleNamespace(path="/dit.safetensors", id="img")
    entry = pool.acquire("/dit.safetensors", None, IMAGE_KIND,
                         build_spec=spec, ttl=30)
    assert entry.busy == 1
    clock[0] += 60
    assert pool.reap_idle() == [] and releases == []
    pool.release(entry)
    assert pool.reap_idle() == ["/dit.safetensors"]


def test_an_image_gguf_takes_no_chat_preflight(monkeypatch, tmp_path):
    """The chat header preflight refuses a DiT GGUF; an image entry is
    checked by its own footprint function."""
    from gmlx.load import preflight as pf

    dit = str(tmp_path / "dit.gguf")
    open(dit, "wb").write(b"GGUF")

    def chat_preflight(path):
        raise AssertionError("the chat preflight ran for an image entry")

    monkeypatch.setattr(pf, "preflight", chat_preflight)
    _, pool, _, loads, _ = make_mixed_pool(100, {}, {dit: 9}, monkeypatch)
    acquire_image(pool, dit)
    assert loads == [dit]


def test_an_image_build_takes_the_load_gate_as_an_image(monkeypatch):

    _, pool, _, loads, _ = make_mixed_pool(
        100, {}, {"/dit.safetensors": 9}, monkeypatch)
    gated = []
    monkeypatch.setattr(_mem_policy, "preload_gate",
                        lambda b, m, **k: gated.append((b, m, k.get("image"))))
    acquire_image(pool, "/dit.safetensors")
    assert gated == [(9 * GB, "/dit.safetensors", True)]
    assert loads == ["/dit.safetensors"]


def test_the_load_gate_names_an_image_entry_by_what_it_books(monkeypatch):
    import pytest

    from gmlx.memory import ceiling as mem_ceiling
    from gmlx.serve import capacity as cap

    monkeypatch.setattr(mem_ceiling, "overcommit", lambda: False)
    monkeypatch.setattr(mem_ceiling, "working_budget_bytes", lambda: 10 * GB)
    monkeypatch.setattr(mem_ceiling, "working_set_bytes", lambda: 12 * GB)
    monkeypatch.setattr(mem_ceiling, "headroom_bytes", lambda: 50 * GB)
    with pytest.raises(RuntimeError) as e:
        cap.preload_gate(20 * GB, "zit", image=True)
    msg = str(e.value)
    assert "one image at its default size" in msg
    assert "stream-experts" not in msg and " weights 21" not in msg


def test_a_refused_chat_load_installs_no_boot_table(monkeypatch):
    """The load gate runs before the capacity table of the incoming model
    replaces the resident one's."""
    import pytest

    from gmlx.serve import capacity as cap

    _, pool, _ = make_pool(100, {"A.gguf": 10})
    order = []

    def gate(*a, **k):
        order.append("gate")
        raise RuntimeError("model does not fit")

    monkeypatch.setattr(_mem_policy, "preload_gate", gate)
    monkeypatch.setattr(cap, "install_boot_table",
                        lambda *a, **k: order.append("table"))
    with pytest.raises(RuntimeError, match="does not fit"):
        pool.acquire("A.gguf", None, "auto")
    assert order == ["gate"]


def test_a_chat_cold_load_completes_while_an_image_job_runs(monkeypatch):
    """An image build waits for the image worker before it takes the build
    lock, so a chat load never queues behind a running image job."""
    import threading

    from gmlx.serve import image_service

    _, pool, _, loads, _ = make_mixed_pool(
        100, {"A.gguf": 10}, {"/dit.safetensors": 9}, monkeypatch)
    footprint, _load, release = pool._image_fns

    def load(spec):
        # As load_on_worker: the pipeline is built on the image worker.
        return image_service._on_worker(_load, spec)

    pool._image_fns = (footprint, load, release)
    gate, running = threading.Event(), threading.Event()

    def job():
        running.set()
        gate.wait(10)

    busy = image_service.WORKER.submit(job)
    assert running.wait(5)
    try:
        img = threading.Thread(target=acquire_image,
                               args=(pool, "/dit.safetensors"), daemon=True)
        img.start()
        chat = threading.Thread(target=acquire, args=(pool, "A.gguf"),
                                daemon=True)
        chat.start()
        chat.join(3.0)
        assert not chat.is_alive(), "the chat load waited on the image job"
        assert loads == []
    finally:
        gate.set()
    busy.result(5)
    img.join(5.0)
    assert not img.is_alive() and loads == ["/dit.safetensors"]
    assert resident(pool) == {"A.gguf", "/dit.safetensors"}


def _adapter_spec(tmp_path, sizes):
    paths = []
    for i, n in enumerate(sizes):
        p = tmp_path / f"a{i}.gguf"
        p.write_bytes(b"x" * n)
        paths.append(str(p))
    return SimpleNamespace(effective_adapters=lambda: tuple(paths), stream=None,
                           mmproj=None)


def test_text_adapters_price_twice_their_files_in_every_figure(monkeypatch,
                                                                tmp_path):
    import gmlx.serve.capacity as cap
    import gmlx.serve.residency as residency
    from gmlx.stream import budget as bmod

    add = 2 * (1000 + 3000)
    spec = _adapter_spec(tmp_path, (1000, 3000))
    bare = SimpleNamespace(effective_adapters=lambda: (), stream=None, mmproj=None)
    assert residency.text_adapter_bytes(spec) == add
    assert residency.text_adapter_bytes(bare) == 0
    gates, tables = [], []
    monkeypatch.setattr(_mem_policy, "preload_gate",
                        lambda w, m, **k: gates.append(int(w)))
    monkeypatch.setattr(cap, "install_boot_table",
                        lambda path, b, label, env=None: tables.append(int(b)))
    for mod in ("residency_pool", "residency_build"):
        monkeypatch.setattr(f"gmlx.serve.{mod}._plain_footprint",
                            lambda p, f, env=None: f)
    monkeypatch.setattr("gmlx.serve.residency_build._plain_parts",
                        lambda p, f, env=None: (f, 0))
    _proxy, pool, _ = make_pool(64, {"m": 10, "n": 10})
    base = 10 * GB
    assert pool._price("m", "auto", spec, None, 0) == (base, base + add)
    assert pool._price("m", "auto", bare, None, 0) == (base, base)
    assert pool.load_entry("m", spec).footprint == base + add
    entry = pool.acquire("m", None, "auto", build_spec=spec)
    pool.release(entry)
    assert gates == [base + add] and tables[0] == base + add
    assert entry.footprint == base + add
    entry = pool.acquire("n", None, "auto", build_spec=bare)
    pool.release(entry)
    assert gates[-1] == base and entry.footprint == base

    seen = {}
    monkeypatch.setattr(cap, "streamed_expert_bytes", lambda p: 1)
    monkeypatch.setattr("gmlx.load.discovery.text_tensor_bytes", lambda p: 5 * GB)
    monkeypatch.setattr(cap, "deferred_table_bytes", lambda p, env=None: 0)
    monkeypatch.setattr(cap, "streamed_table_bytes", lambda p: 0)
    monkeypatch.setattr(bmod, "kv_room_bytes",
                        lambda p, env=None, resident=True: SimpleNamespace(bytes=0))

    def check(text, tables, drafter, **k):
        seen["text"] = text
        return SimpleNamespace(fits=True)

    monkeypatch.setattr(bmod, "check_wire_with_tables", check)
    monkeypatch.setattr(bmod, "settled_wire_check", lambda f, **k: f())
    pool._keep_check("m", build_spec=spec)
    assert seen["text"] == 5 * GB + add
    pool._keep_check("m", build_spec=bare)
    assert seen["text"] == 5 * GB


def _hy4_dfly2_drafter(tmp_path):
    import gguf
    import numpy as np

    path = tmp_path / "Hy4-DFly2.gguf"
    w = gguf.GGUFWriter(str(path), "hy_v4_dfly2")
    w.add_tensor("model.dfly_layers.0.input_layernorm.weight",
                 np.zeros(64, np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


@pytest.mark.parametrize("named", [False, True])
def test_a_found_dfly2_companion_holds_the_experts_as_a_named_one(
        monkeypatch, tmp_path, named):
    """Hy4 served with speculation and no draft_gguf loads the DFly2
    companion beside it, and the keep check holds the experts for that
    drafter as it does for one the entry names."""
    pytest.importorskip("gguf")
    import gmlx.load.discovery as discovery
    import gmlx.serve.capacity as cap
    from gmlx.stream import budget as bmod

    drafter = _hy4_dfly2_drafter(tmp_path)
    monkeypatch.setattr(discovery, "header_model_type", lambda p: "hy_v4")
    monkeypatch.setattr(discovery, "companion_drafter",
                        lambda model_type, p: drafter)
    monkeypatch.setattr(cap, "streamed_expert_bytes", lambda p: 1)
    monkeypatch.setattr(discovery, "text_tensor_bytes", lambda p: 5 * GB)
    monkeypatch.setattr(cap, "deferred_table_bytes", lambda p, env=None: 0)
    monkeypatch.setattr(cap, "streamed_table_bytes", lambda p: 0)
    monkeypatch.setattr(bmod, "kv_room_bytes",
                        lambda p, env=None, resident=True: SimpleNamespace(bytes=0))
    seen = {}

    def check(text, tables, drafter_bytes, **k):
        seen.update(k, drafter=drafter_bytes)
        return SimpleNamespace(fits=True)

    monkeypatch.setattr(bmod, "check_wire_with_tables", check)
    monkeypatch.setattr(bmod, "settled_wire_check", lambda f, **k: f())
    _proxy, pool, _ = make_pool(64, {"hy4.gguf": 10})
    spec = SimpleNamespace(effective_adapters=lambda: (), stream=None,
                           mmproj=None, speculative=True,
                           draft_gguf=drafter if named else None)
    pool._keep_check("hy4.gguf", build_spec=spec)
    assert seen["drafter"] > 0
    assert seen["hold"] is True


def test_an_adapter_the_base_cannot_take_evicts_nothing(monkeypatch, tmp_path):
    """The cold path refuses a tied base's embedding adapter from the
    headers, beside the preflight, before any eviction or build."""
    import dataclasses

    pytest.importorskip("gguf")
    from gmlx.config import ResolvedModel
    from gmlx.load import adapter as adapter_mod
    from lora_gguf import mint_adapter, mint_base

    base = mint_base(tmp_path / "tied.gguf", tied=True)
    ad = mint_adapter(tmp_path / "embd.gguf")
    spec = dataclasses.replace(
        ResolvedModel(id="t", path=base, sampling={}, load={}, cache={}, system=None,
                      speculative=True, mmproj=None, draft_gguf=None, pin=False,
                      ttl_s=None),
        adapters=(ad,))
    _proxy, pool, teardowns = make_pool(15, {"A": 10, base: 10})
    acquire(pool, "A")
    calls = []
    real = adapter_mod.adapter_load_refusal
    monkeypatch.setattr(adapter_mod, "adapter_load_refusal",
                        lambda *a, **k: (calls.append((a, k)), real(*a, **k)))
    monkeypatch.setattr(pool, "_evict_for_room",
                        lambda *a, **k: pytest.fail("evicted for a refused adapter"))
    with pytest.raises(ValueError, match="output head"):
        pool.acquire(base, None, "auto", build_spec=spec)
    assert resident(pool) == {"A"} and teardowns == []
    ((args, kw),) = calls
    assert args == (base, (ad,)) and kw == {}
