"""Residency fence and HTTP POST /v1/adapters/reload tests.

Covers:
- Resident fast-path gate blocking new warm-ups off the asyncio threadpool
  (32 concurrent waiting callers vs an active held request, zero starvation).
- Nested _active_hold bypass preventing warm-up + handler double-acquire
  deadlock.
- Unheld callers without warm-up (both on-loop word_timestamps-style and
  off-loop tokenize-style) receiving retryable 503 with Retry-After.
- wait=False busy refusal (409), drain timeout with finally gate cleanup,
  reload pin protecting against LRU eviction and /unload, partial-swap
  eviction before gate release, and cluster-split refusal (409).
- End-to-end HTTP POST /v1/adapters/reload for LoRA and control vectors,
  footprint update on rank change, /v1/models sha256 refresh, unchanged
  detection, corrupt file 400, target-mismatch 409, non-resident 200,
  and API-key auth enforcement.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import importlib
import threading
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

pytest.importorskip("gmlx._vendor.mlx_vlm")
gguf = pytest.importorskip("gguf")

from fastapi.testclient import TestClient  # noqa: E402

from f32_exact import f32_exact  # noqa: E402
from gmlx import lora_rows  # noqa: E402
from gmlx.config import build_config  # noqa: E402
import gmlx.load.adapter as adapter  # noqa: E402
from gmlx.load.cvec import load_control_vector, save_control_vector  # noqa: E402
from gmlx.load.cvec_runtime import install_control_vectors  # noqa: E402
import gmlx.serve.bridge_vlm as serving  # noqa: E402
from gmlx.serve import residency  # noqa: E402
from gmlx.serve.capacity import DrainDeferred  # noqa: E402
from gmlx.serve.patches import request_flow, routes  # noqa: E402
from gmlx.serve.residency_types import (  # noqa: E402
    ClusterSplitReloadError,
    ModelBusyError,
    ReloadTimeoutError,
    _Reloading,
    drained_raises,
)
from test_residency import GB, make_pool  # noqa: E402

_APP = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
_PKG = importlib.import_module("gmlx._vendor.mlx_vlm.server")

WAIT_S = 15.0


@pytest.fixture(autouse=True)
def _clean_state():
    lora_rows.configure("static", 1)
    prev_pool = getattr(_PKG, "_kq_residency_pool", None)
    prev_hold = residency._active_hold.get()
    residency._active_hold.set(None)
    serving.clear_resolved_models()
    yield
    residency._active_hold.set(prev_hold)
    if prev_pool is None:
        if hasattr(_PKG, "_kq_residency_pool"):
            delattr(_PKG, "_kq_residency_pool")
    else:
        _PKG._kq_residency_pool = prev_pool
    serving.clear_resolved_models()
    lora_rows.configure("static", 1)


def _write_lora_gguf(path, tensors: dict[str, tuple[np.ndarray, np.ndarray]],
                     *, alpha: float = 16.0, arch: str = "qwen3") -> None:
    w = gguf.GGUFWriter(str(path), arch)
    w.add_type(gguf.GGUFType.ADAPTER)
    w.add_string(gguf.Keys.Adapter.TYPE, "lora")
    w.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(alpha))
    for base_tensor, (a, b) in tensors.items():
        w.add_tensor(base_tensor + ".lora_a", np.asarray(a, dtype=np.float32))
        w.add_tensor(base_tensor + ".lora_b", np.asarray(b, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _write_base_gguf(path, *, arch: str = "qwen3") -> None:
    w = gguf.GGUFWriter(str(path), arch)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


class _TinyBlock(nn.Module):
    def __init__(self, d=4):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d, d, bias=False)
        self.self_attn.q_proj.weight = mx.eye(d, dtype=mx.float32)
        self.self_attn.k_proj = nn.Linear(d, d, bias=False)
        self.self_attn.k_proj.weight = mx.eye(d, dtype=mx.float32)

    def __call__(self, x, mask=None, cache=None):
        return self.self_attn.q_proj(x)


class _TinyTrunk(nn.Module):
    def __init__(self, n_layer=4, d=4):
        super().__init__()
        self.layers = [_TinyBlock(d) for _ in range(n_layer)]
        self.args = SimpleNamespace(num_hidden_layers=n_layer, hidden_size=d)

    def __call__(self, x, cache=None):
        h = x
        for layer in self.layers:
            h = layer(h)
        return h


class _TinyModel(nn.Module):
    def __init__(self, n_layer=4, d=4):
        super().__init__()
        self.model = _TinyTrunk(n_layer, d)
        self.args = self.model.args
        self.config = {"num_hidden_layers": n_layer, "hidden_size": d,
                       "num_attention_heads": 2, "num_key_value_heads": 2}


# ---------------------------------------------------------------------------
# Residency fence & concurrency tests
# ---------------------------------------------------------------------------


def test_fence_blocks_32_warmups_off_threadpool_without_starvation():
    """32 concurrent warmed callers arrive while 1 active request holds the
    entry and a reload is draining. Using a tiny 4-thread default executor
    proves the 32 waiters release their executor threads immediately and wait
    on the event loop, so the active request still completes on the executor
    and all 32 waiters resume after the swap."""
    _, pool, _ = make_pool(10, {"/m.gguf": 2})
    active_entry = pool.acquire("/m.gguf", None, "auto")
    fenced = threading.Event()
    swapped = threading.Event()
    pool._seam = lambda name: fenced.set() if name == "reload-fenced" else None
    _PKG._kq_residency_pool = pool

    def _fake_load_resident(model_id, adapter_arg=routes._WARM_DEFAULT, *, images=False):
        e = pool.acquire("/m.gguf", None, "auto")
        return residency._BusyHold(pool, e)

    orig_load = routes._load_resident
    routes._load_resident = _fake_load_resident
    try:
        async def _run():
            loop = asyncio.get_running_loop()
            # Tiny threadpool (4 workers << 32 waiters): if any waiter blocked
            # inside to_thread, the pool would deadlock completely.
            small_exec = concurrent.futures.ThreadPoolExecutor(max_workers=4)
            loop.set_default_executor(small_exec)
            try:
                reload_task = asyncio.create_task(asyncio.to_thread(
                    pool.fenced_reload,
                    active_entry.cache_key,
                    lambda e: (swapped.set() or "swapped", 0),
                    wait=True,
                    timeout_s=WAIT_S,
                ))
                await asyncio.to_thread(fenced.wait, WAIT_S)
                assert fenced.is_set()
                gate = pool._reloading[active_entry.cache_key]

                # Launch 32 concurrent warm-ups against the fenced entry.
                waiters = [
                    asyncio.create_task(request_flow._warm_resident("m", None))
                    for _ in range(32)
                ]
                # Wait until all 32 waiters have exited to_thread and parked
                # on gate._waiters before probing executor availability.
                async def _wait_all_parked():
                    while len(gate._waiters) < 32:
                        await asyncio.sleep(0)

                await asyncio.wait_for(_wait_all_parked(), timeout=WAIT_S)
                assert len(gate._waiters) == 32

                # Prove executor threads are free while all 32 waiters are parked.
                ping = await asyncio.to_thread(lambda: "executor-free")
                assert ping == "executor-free"
                assert not swapped.is_set()
                assert all(not w.done() for w in waiters)

                # Active request finishes on the executor and releases its hold.
                await asyncio.to_thread(pool.release, active_entry)

                status, res = await reload_task
                assert (status, res) == ("ok", "swapped")
                assert swapped.is_set()

                holds = await asyncio.gather(*waiters)
                assert len(holds) == 32
                for h in holds:
                    assert h._entry is active_entry
                    h.release()
            finally:
                small_exec.shutdown(wait=True)

        asyncio.run(_run())
    finally:
        routes._load_resident = orig_load


def test_nested_active_hold_bypasses_fence_without_deadlock():
    """Warm-up acquires before the fence and binds residency._active_hold;
    reload raises the fence and waits for drain; handler performs its nested
    acquire with _active_hold set -> passes straight through, finishes, and
    allows reload to drain and swap."""
    _, pool, _ = make_pool(10, {"/m.gguf": 2})
    entry = pool.acquire("/m.gguf", None, "auto")
    warm_hold = residency._BusyHold(pool, entry)
    residency._active_hold.set(warm_hold)

    fenced = threading.Event()
    pool._seam = lambda name: fenced.set() if name == "reload-fenced" else None
    box: dict = {}

    def _do_reload():
        box["res"] = pool.fenced_reload(
            entry.cache_key, lambda e: ("done", 0), wait=True, timeout_s=WAIT_S)

    t = threading.Thread(target=_do_reload, daemon=True)
    t.start()
    assert fenced.wait(WAIT_S)

    # Nested handler acquire while fence is active must bypass via _active_hold.
    nested_entry = pool.acquire("/m.gguf", None, "auto")
    assert nested_entry is entry
    # Swap warm hold -> handler hold (mirroring pooled_get_cached_model).
    warm_hold.release()
    handler_hold = residency._BusyHold(pool, nested_entry)
    residency._active_hold.set(handler_hold)
    # Reload is still waiting on handler_hold.
    assert t.is_alive()

    # Handler completes and releases hold -> reload drains and finishes.
    handler_hold.release()
    residency._active_hold.set(None)
    t.join(WAIT_S)
    assert not t.is_alive()
    assert box["res"] == ("ok", "done")


def test_unheld_callers_on_loop_and_off_loop_get_retryable_503():
    """Unheld callers without warm-up (both on the event loop like
    word_timestamps and on a worker thread like tokenize) receive retryable
    DrainDeferred -> 503 with Retry-After, never blocking and never 500."""
    _, pool, _ = make_pool(10, {"/m.gguf": 2})
    entry = pool.acquire("/m.gguf", None, "auto")
    fenced = threading.Event()
    pool._seam = lambda name: fenced.set() if name == "reload-fenced" else None

    t = threading.Thread(
        target=lambda: pool.fenced_reload(
            entry.cache_key, lambda e: ("ok", 0), wait=True, timeout_s=WAIT_S),
        daemon=True,
    )
    t.start()
    assert fenced.wait(WAIT_S)

    try:
        # 1. On-loop caller (word_timestamps-style): drained_raises is False,
        # _active_hold is None -> DrainDeferred -> HTTPException 503.
        assert drained_raises.get() is False
        assert residency._active_hold.get() is None
        with pytest.raises(DrainDeferred, match="reloading adapters") as exc_info:
            pool.acquire("/m.gguf", None, "auto")
        http_exc = residency._http_from_load_deferred("m", exc_info.value)
        assert http_exc.status_code == 503
        assert "Retry-After" in (http_exc.headers or {})

        # 2. Off-loop worker-thread caller without warm-up (tokenize-style).
        worker_box: dict = {}

        def _worker():
            try:
                pool.acquire("/m.gguf", None, "auto")
            except BaseException as e:  # noqa: BLE001
                worker_box["err"] = e

        wt = threading.Thread(target=_worker, daemon=True)
        wt.start()
        wt.join(WAIT_S)
        assert isinstance(worker_box.get("err"), DrainDeferred)
        http_exc2 = residency._http_from_load_deferred("m", worker_box["err"])
        assert http_exc2.status_code == 503
        assert "Retry-After" in (http_exc2.headers or {})

        # 3. Warm-up caller (drained_raises=True) gets _Reloading instead.
        tok = drained_raises.set(True)
        try:
            with pytest.raises(_Reloading) as r_info:
                pool.acquire("/m.gguf", None, "auto")
            assert not r_info.value.done.is_set()
        finally:
            drained_raises.reset(tok)
    finally:
        pool.release(entry)
        t.join(WAIT_S)
    assert not t.is_alive()


def test_wait_false_busy_fails_fast_and_leaves_gate_clean():
    _, pool, _ = make_pool(10, {"/m.gguf": 2})
    entry = pool.acquire("/m.gguf", None, "auto")
    with pytest.raises(ModelBusyError) as exc:
        pool.fenced_reload(entry.cache_key, lambda e: ("x", 0), wait=False)
    assert exc.value.in_flight == 1
    assert pool._reloading == {}
    assert entry.reload_pin == 0
    # Subsequent acquire succeeds cleanly.
    e2 = pool.acquire("/m.gguf", None, "auto")
    pool.release(e2)
    pool.release(entry)


def test_drain_timeout_cleans_up_gate_and_pin_in_finally():
    _, pool, _ = make_pool(10, {"/m.gguf": 2})
    entry = pool.acquire("/m.gguf", None, "auto")
    with pytest.raises(ReloadTimeoutError) as exc:
        pool.fenced_reload(
            entry.cache_key, lambda e: ("x", 0), wait=True, timeout_s=0.0)
    assert exc.value.in_flight == 1
    assert pool._reloading == {}
    assert entry.reload_pin == 0
    assert entry.busy == 1
    # Gate is cleared; new callers can acquire immediately.
    e2 = pool.acquire("/m.gguf", None, "auto")
    assert e2 is entry
    pool.release(e2)
    pool.release(entry)


def test_reload_pin_protects_entry_from_lru_eviction_and_unload():
    """While reload holds the pin at reload-drained (live == 0, before
    _build_lock is taken), /unload fails with ModelBusyError, acquiring
    another model over budget does not LRU-evict the entry, and reap_idle
    does not reap it past its TTL."""
    clock = [100.0]
    _, pool, _ = make_pool(4, {"/a.gguf": 3, "/b.gguf": 3})
    pool._time_fn = lambda: clock[0]
    pool._in_flight_fn = lambda: 0
    entry_a = pool.acquire("/a.gguf", None, "auto", ttl=10.0)
    pool.release(entry_a)  # idle now, busy == 0

    at_drained = threading.Event()
    proceed = threading.Event()

    def _seam(name):
        if name == "reload-drained":
            at_drained.set()
            proceed.wait(WAIT_S)

    pool._seam = _seam
    box: dict = {}
    t = threading.Thread(
        target=lambda: box.setdefault(
            "res", pool.fenced_reload(
                entry_a.cache_key, lambda e: ("swapped", 0),
                wait=True, timeout_s=WAIT_S)),
        daemon=True,
    )
    t.start()
    assert at_drained.wait(WAIT_S)

    try:
        st = next(r for r in pool.stats()["resident"] if r["model_path"] == "/a.gguf")
        assert st["busy"] == 1
        assert st["in_flight"] == 0  # reload pin excluded from user in_flight
        assert entry_a.reload_pin == 1

        # 1. /unload (evict with ignore_retained=True) refuses with ModelBusyError.
        with pytest.raises(ModelBusyError):
            pool.evict("/a.gguf", ignore_retained=True)
        assert pool.entry_resident(entry_a)

        # 2. Loading /b.gguf (3 + 3 > 4 GB budget) must not LRU-evict /a.gguf.
        entry_b = pool.acquire("/b.gguf", None, "auto")
        assert pool.entry_resident(entry_a)
        pool.release(entry_b)

        # 3. Advancing clock past /a.gguf's TTL must not reap /a.gguf.
        clock[0] += 60.0
        reaped = pool.reap_idle()
        assert "/a.gguf" not in reaped
        assert pool.entry_resident(entry_a)
    finally:
        proceed.set()
        t.join(WAIT_S)
    assert box["res"] == ("ok", "swapped")
    assert entry_a.reload_pin == 0
    assert entry_a.busy == 0


def test_reload_pin_release_advances_releases_and_wakes_lora_waiter():
    """Releasing reload_pin increments pool._releases and notifies _idle on
    both the normal path and the partial-swap failure path, waking LoRA turns
    waiting on `while self._releases == seen:`."""
    for fail_swap in (False, True):
        _, pool, _ = make_pool(10, {"/m.gguf": 2})
        entry = pool.acquire("/m.gguf", None, "auto")
        pool.release(entry)

        in_swap = threading.Event()
        go = threading.Event()

        def _swap(e):
            in_swap.set()
            go.wait(WAIT_S)
            if fail_swap:
                raise RuntimeError("partial-swap boom")
            return "ok", 0

        err_box: dict = {}

        def _run():
            try:
                pool.fenced_reload(entry.cache_key, _swap, wait=True, timeout_s=WAIT_S)
            except BaseException as exc:  # noqa: BLE001
                err_box["exc"] = exc

        rt = threading.Thread(target=_run, daemon=True)
        rt.start()
        assert in_swap.wait(WAIT_S)

        with pool._lock:
            seen = pool._releases

        woke = threading.Event()
        waiting = threading.Event()

        def _lora_turn_waiter():
            with pool._lock:
                waiting.set()
                while pool._releases == seen:
                    if not pool._idle.wait(WAIT_S):
                        return
            woke.set()

        wt = threading.Thread(target=_lora_turn_waiter, daemon=True)
        wt.start()
        assert waiting.wait(WAIT_S)

        go.set()
        rt.join(WAIT_S)
        wt.join(WAIT_S)
        assert woke.is_set()
        assert pool._releases > seen
        if fail_swap:
            assert isinstance(err_box.get("exc"), RuntimeError)
        else:
            assert "exc" not in err_box


def test_preloaded_retained_entry_reloads_and_stays_retained():
    """A preloaded entry with mark_retained (busy=1, retained=1, in_flight=0)
    drains immediately with wait=False, reloads, and stays retained."""
    _, pool, _ = make_pool(10, {"/m.gguf": 2})
    entry = pool.acquire("/m.gguf", None, "auto")
    hold = residency._BusyHold(pool, entry)
    pool.mark_retained(hold)
    assert entry.busy == 1 and entry.retained == 1

    status, res = pool.fenced_reload(
        entry.cache_key, lambda e: ("swapped", 0), wait=False)
    assert (status, res) == ("ok", "swapped")
    assert entry.busy == 1
    assert entry.retained == 1
    assert entry.reload_pin == 0
    assert pool.entry_resident(entry)

    pool.unmark_retained(hold)
    hold.release()
    assert entry.busy == 0 and entry.retained == 0


def test_concurrent_fenced_reloads_serialize_cleanly():
    """Two concurrent fenced_reload calls on the same cache_key serialize on
    the fence gate without overlapping swap_fn executions."""
    _, pool, _ = make_pool(10, {"/m.gguf": 2})
    entry = pool.acquire("/m.gguf", None, "auto")
    pool.release(entry)

    first_in_swap = threading.Event()
    release_first = threading.Event()
    order: list[str] = []

    def _swap1(e):
        order.append("start-1")
        first_in_swap.set()
        release_first.wait(WAIT_S)
        order.append("end-1")
        return "r1", 0

    def _swap2(e):
        order.append("start-2")
        order.append("end-2")
        return "r2", 0

    out1: dict = {}
    out2: dict = {}
    t1 = threading.Thread(
        target=lambda: out1.setdefault(
            "res", pool.fenced_reload(entry.cache_key, _swap1, wait=True, timeout_s=WAIT_S)),
        daemon=True,
    )
    t1.start()
    assert first_in_swap.wait(WAIT_S)

    t2 = threading.Thread(
        target=lambda: out2.setdefault(
            "res", pool.fenced_reload(entry.cache_key, _swap2, wait=True, timeout_s=WAIT_S)),
        daemon=True,
    )
    t2.start()

    # Wait until t2 is blocked on prev_gate (not yet inside _swap2).
    assert "start-2" not in order
    release_first.set()
    t1.join(WAIT_S)
    t2.join(WAIT_S)

    assert out1["res"] == ("ok", "r1")
    assert out2["res"] == ("ok", "r2")
    assert order == ["start-1", "end-1", "start-2", "end-2"]
    assert pool._reloading == {}
    assert entry.reload_pin == 0
    assert entry.busy == 0


def test_stale_entry_replacement_during_off_fence_prep_does_not_evict_new_entry(
        tmp_path, monkeypatch):
    """If an entry is evicted and cold-reloaded while another reload prepares
    off-fence, fenced_reload returns stale_entry without evicting the new
    healthy entry, and reload_model_adapters retries cleanly against it."""
    from gmlx.serve.adapter_reload import reload_model_adapters

    base = tmp_path / "base.gguf"
    lora_a = tmp_path / "a.gguf"
    _write_base_gguf(base, arch="qwen3")
    rng = np.random.default_rng(29)
    a1 = rng.standard_normal((2, 16)).astype(np.float32)
    b1 = rng.standard_normal((16, 2)).astype(np.float32)
    _write_lora_gguf(lora_a, {"blk.0.attn_q.weight": (a1, b1)}, alpha=8.0)

    cfg = build_config({
        "server": {"model_dirs": [str(tmp_path)]},
        "models": {"m": {"path": "base.gguf", "adapters": ["a.gguf"]}},
    })
    serving.register_resolved_models(cfg)
    path, spec = serving.resolve_request_model("m")

    def _build_tiny_with_a1():
        m = _TinyModel(n_layer=4, d=16)
        p1 = adapter.load_lora_adapter(str(lora_a), base_arch="qwen3")
        adapter.install_gguf_adapter(m, m.config, p1, slot=0)
        serving._stamp_adapter_identities(
            m, (adapter.AdapterIdentity(str(lora_a), p1.sha256, p1.nbytes),))
        return m, p1

    _, pool, _ = make_pool(10, {path: 1})
    m_old, p1 = _build_tiny_with_a1()
    old_entry = _make_resident_entry(pool, path, spec, m_old, 1 * GB)

    # Direct pool.fenced_reload check: passing stale expected_entry never
    # invokes swap_fn and never evicts the new healthy entry.
    pool.evict(path, ignore_retained=True)
    m_mid, _ = _build_tiny_with_a1()
    new_entry = _make_resident_entry(pool, path, spec, m_mid, 1 * GB)
    called = []
    status, res = pool.fenced_reload(
        new_entry.cache_key, lambda e: called.append(e) or ("x", 0),
        expected_entry=old_entry)
    assert (status, res) == ("stale_entry", None)
    assert called == []
    assert pool.entry_resident(new_entry)

    # End-to-end reload_model_adapters: simulate eviction + fresh reload
    # happening during the first off-fence prepare_gguf_adapter_slot call.
    a2 = rng.standard_normal((4, 16)).astype(np.float32)
    b2 = rng.standard_normal((16, 4)).astype(np.float32)
    _write_lora_gguf(lora_a, {"blk.0.attn_q.weight": (a2, b2)}, alpha=16.0)

    import gmlx.serve.adapter_reload as ar_mod

    orig_prep = ar_mod.prepare_gguf_adapter_slot
    swapped_once = [False]
    fresh_holder: list = []

    def _racing_prep(model, config, plan, *, slot=0, strength=1.0):
        out = orig_prep(model, config, plan, slot=slot, strength=strength)
        if not swapped_once[0]:
            swapped_once[0] = True
            pool.evict(path, ignore_retained=True)
            m_fresh = _TinyModel(n_layer=4, d=16)
            adapter.install_gguf_adapter(m_fresh, m_fresh.config, p1, slot=0)
            serving._stamp_adapter_identities(
                m_fresh, (adapter.AdapterIdentity(str(lora_a), p1.sha256, p1.nbytes),))
            fresh_entry = _make_resident_entry(pool, path, spec, m_fresh, 1 * GB)
            fresh_holder.append((fresh_entry, m_fresh))
        return out

    monkeypatch.setattr(ar_mod, "prepare_gguf_adapter_slot", _racing_prep)
    result = reload_model_adapters(pool, "m", adapter_id="a.gguf")
    assert result["status"] == "ok"
    assert len(result["reloaded"]) == 1
    fresh_entry, m_fresh = fresh_holder[0]
    assert pool.entry_resident(fresh_entry)
    assert m_fresh.model.layers[0].self_attn.q_proj.lora_a.shape == (4, 16)


def test_partial_swap_failure_evicts_entry_before_releasing_gate():
    _, pool, teardowns = make_pool(10, {"/m.gguf": 2})
    entry = pool.acquire("/m.gguf", None, "auto")
    pool.release(entry)

    observed_during_error: list[bool] = []

    def _failing_swap(e):
        # Gate must still be active when partial failure happens.
        observed_during_error.append(e.cache_key in pool._reloading)
        raise RuntimeError("boom mid-swap")

    with pytest.raises(RuntimeError, match="boom mid-swap"):
        pool.fenced_reload(entry.cache_key, _failing_swap, wait=True, timeout_s=WAIT_S)

    assert observed_during_error == [True]
    # Entry was evicted before releasing the gate, and gate is now clean.
    assert pool._reloading == {}
    assert not pool.entry_resident(entry)
    assert entry.gone.is_set()
    assert len(teardowns) == 1


def test_cluster_split_entry_refused_with_409_error():
    _, pool, _ = make_pool(10, {"/m.gguf": 2})
    entry = pool.acquire("/m.gguf", None, "auto")
    entry.split = SimpleNamespace(remote_bytes=lambda: 0)
    pool.release(entry)

    with pytest.raises(ClusterSplitReloadError, match="POST /unload"):
        pool.fenced_reload(entry.cache_key, lambda e: ("x", 0), wait=True, timeout_s=WAIT_S)
    assert pool._reloading == {}
    assert entry.reload_pin == 0


def test_build_lock_held_past_timeout_returns_409_and_clears_fence(tmp_path):
    """Holding _build_lock (simulating another model loading) must bound
    fenced_reload by timeout_s, raise ReloadTimeoutError (HTTP 409), and
    release the fence cleanly."""
    base = tmp_path / "base.gguf"
    lora_a = tmp_path / "a.gguf"
    _write_base_gguf(base, arch="qwen3")
    rng = np.random.default_rng(41)
    a1 = rng.standard_normal((2, 16)).astype(np.float32)
    b1 = rng.standard_normal((16, 2)).astype(np.float32)
    _write_lora_gguf(lora_a, {"blk.0.attn_q.weight": (a1, b1)}, alpha=8.0)

    cfg = build_config({
        "server": {"model_dirs": [str(tmp_path)]},
        "models": {"m": {"path": "base.gguf", "adapters": ["a.gguf"]}},
    })
    serving.register_resolved_models(cfg)
    path, spec = serving.resolve_request_model("m")

    model = _TinyModel(n_layer=4, d=16)
    plan1 = adapter.load_lora_adapter(str(lora_a), base_arch="qwen3")
    adapter.install_gguf_adapter(model, model.config, plan1, slot=0)
    serving._stamp_adapter_identities(
        model, (adapter.AdapterIdentity(str(lora_a), plan1.sha256, plan1.nbytes),))

    _, pool, _ = make_pool(10, {path: 1})
    entry = _make_resident_entry(pool, path, spec, model, 1 * GB)
    _PKG._kq_residency_pool = pool
    routes.install_adapters_reload_route()
    client = TestClient(_APP.app)

    a2 = rng.standard_normal((4, 16)).astype(np.float32)
    b2 = rng.standard_normal((16, 4)).astype(np.float32)
    _write_lora_gguf(lora_a, {"blk.0.attn_q.weight": (a2, b2)}, alpha=16.0)

    lock_held = threading.Event()
    release_lock = threading.Event()

    def _hold_build_lock():
        with pool._build_lock:
            lock_held.set()
            release_lock.wait(WAIT_S)

    holder = threading.Thread(target=_hold_build_lock, daemon=True)
    holder.start()
    assert lock_held.wait(WAIT_S)

    try:
        # Direct pool check with bounded wait.
        with pytest.raises(ReloadTimeoutError, match="another model is loading"):
            pool.fenced_reload(
                entry.cache_key, lambda e: ("x", 0), wait=True, timeout_s=0.05)
        assert pool._reloading == {}
        assert entry.reload_pin == 0
        assert entry.busy == 0

        # HTTP wait=False fails fast with 409 reload_timeout.
        r_nowait = client.post("/v1/adapters/reload",
                               json={"model": "m", "wait": False})
        assert r_nowait.status_code == 409
        assert r_nowait.json()["error"]["type"] == "reload_timeout"
        assert "another model is loading" in r_nowait.json()["error"]["message"]

        # HTTP wait=True with short timeout_s returns 409 and leaves fence clean.
        r_to = client.post("/v1/adapters/reload",
                           json={"model": "m", "wait": True, "timeout_s": 0.05})
        assert r_to.status_code == 409
        assert r_to.json()["error"]["type"] == "reload_timeout"
        assert "another model is loading" in r_to.json()["error"]["message"]
        assert pool._reloading == {}
        assert entry.reload_pin == 0
        assert pool.entry_resident(entry)
    finally:
        release_lock.set()
        holder.join(WAIT_S)

    # After _build_lock releases, reload succeeds cleanly.
    r_ok = client.post("/v1/adapters/reload", json={"model": "m"})
    assert r_ok.status_code == 200
    assert len(r_ok.json()["reloaded"]) == 1


def test_swap_waits_for_mid_step_engine_and_times_out_without_mutating():
    """Even when _live_count == 0 (e.g. a stop-string released its hold before
    the engine finished its current step and dropped the cancelled row), the
    swap must wait for the engine to finish the step and reach active=False,
    run on the engine thread, and time out cleanly without mutating weights
    if held past timeout_s."""
    import queue

    from gmlx.serve.engine_jobs import install_engine_jobs

    gen_mod = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    install_engine_jobs()

    def _make_engine():
        rg = object.__new__(gen_mod.ResponseGenerator)
        rg._stop = False
        rg.requests = queue.Queue()
        rg._ready = threading.Event()
        rg._ready.set()
        rg._load_error = None
        rg.model = None
        rg.processor = None
        rg.config = None

        in_step = threading.Event()
        step_go = threading.Event()
        after_active_poll = threading.Event()
        became_idle = threading.Event()

        def _loop():
            # Simulate a mid-step forward whose request hold was already
            # released (_live_count == 0) while active still holds the row.
            in_step.set()
            step_go.wait(WAIT_S)
            # First poll after step finishes still sees active=True before
            # _drop_cancelled removes the cancelled row.
            rg._collect_pending_requests(active=True, idle_timeout=0.01)
            after_active_poll.set()
            # Cancelled row dropped -> active is now False; loop idly.
            while not rg._stop:
                rg._collect_pending_requests(active=False, idle_timeout=0.01)
                became_idle.set()

        t = threading.Thread(target=_loop, daemon=True)
        rg._thread = t
        t.start()
        assert in_step.wait(WAIT_S)
        return rg, t, step_go, after_active_poll, became_idle

    # Subtest A: swap waits until step finishes AND active becomes False,
    # then executes on the engine thread itself.
    _, pool, _ = make_pool(10, {"/m.gguf": 2})
    entry = pool.acquire("/m.gguf", None, "auto")
    rg, t, step_go, after_active_poll, _ = _make_engine()
    entry.response_generator = rg
    pool.release(entry)  # _live_count == 0 while engine is still mid-step

    swap_threads: list[threading.Thread] = []
    swap_ran = threading.Event()
    box: dict = {}

    def _swap(e):
        swap_threads.append(threading.current_thread())
        swap_ran.set()
        return "swapped-on-engine", 0

    rt = threading.Thread(
        target=lambda: box.setdefault(
            "res", pool.fenced_reload(
                entry.cache_key, _swap, wait=True, timeout_s=WAIT_S)),
        daemon=True,
    )
    rt.start()

    # Wait until reload enqueued its idle job onto rg.requests.
    while rg.requests.empty():
        if not rt.is_alive():
            break
    # While engine is mid-step, swap must not have executed.
    assert not swap_ran.is_set()

    # Let the step finish; swap must wait past the active=True poll and run
    # on the engine thread once active=False.
    step_go.set()
    assert after_active_poll.wait(WAIT_S)
    rt.join(WAIT_S)
    try:
        assert not rt.is_alive()
        assert box["res"] == ("ok", "swapped-on-engine")
        assert swap_threads == [rg._thread]
    finally:
        rg._stop = True
        rg.requests.put(None)
        t.join(WAIT_S)

    # Subtest B: engine held mid-step past timeout_s -> ReloadTimeoutError,
    # entry stays resident (not evicted), fence clears, and swap never runs
    # even after the step later finishes.
    _, pool2, _ = make_pool(10, {"/m.gguf": 2})
    entry2 = pool2.acquire("/m.gguf", None, "auto")
    rg2, t2, step_go2, _, became_idle2 = _make_engine()
    entry2.response_generator = rg2
    pool2.release(entry2)

    mutated = []
    try:
        with pytest.raises(ReloadTimeoutError, match="active step"):
            pool2.fenced_reload(
                entry2.cache_key,
                lambda e: mutated.append(True) or ("bad", 0),
                wait=True,
                timeout_s=0.05,
            )
        assert mutated == []
        assert pool2._reloading == {}
        assert entry2.reload_pin == 0
        assert pool2.entry_resident(entry2)

        # Release the engine so it completes the step and polls idle; the
        # cancelled job must be skipped without mutating weights.
        step_go2.set()
        assert became_idle2.wait(WAIT_S)
        assert mutated == []
    finally:
        rg2._stop = True
        rg2.requests.put(None)
        t2.join(WAIT_S)


def test_wait_false_and_zero_timeout_idle_handoff_on_live_engine():
    """wait=False and timeout_s=0.0 succeed against an idle live engine, while
    wait=False with timeout_s=30.0 fails fast against a held mid-step engine
    instead of waiting out 30s."""
    import queue

    from gmlx.serve.engine_jobs import install_engine_jobs

    gen_mod = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    install_engine_jobs()

    # Subtest A: idle live engine succeeds with wait=False, timeout_s=0.0.
    rg_idle = object.__new__(gen_mod.ResponseGenerator)
    rg_idle._stop = False
    rg_idle.requests = queue.Queue()
    rg_idle._ready = threading.Event()
    rg_idle._ready.set()
    rg_idle._load_error = None
    rg_idle.model = rg_idle.processor = rg_idle.config = None

    def _idle_loop():
        while not rg_idle._stop:
            rg_idle._collect_pending_requests(active=False, idle_timeout=0.01)

    t_idle = threading.Thread(target=_idle_loop, daemon=True)
    rg_idle._thread = t_idle
    t_idle.start()
    try:
        _, pool, _ = make_pool(10, {"/m.gguf": 2})
        entry = pool.acquire("/m.gguf", None, "auto")
        entry.response_generator = rg_idle
        pool.release(entry)

        status, res = pool.fenced_reload(
            entry.cache_key, lambda e: ("idle-ok", 0),
            wait=False, timeout_s=0.0)
        assert (status, res) == ("ok", "idle-ok")

        status2, res2 = pool.fenced_reload(
            entry.cache_key, lambda e: ("zero-ok", 0),
            wait=True, timeout_s=0.0)
        assert (status2, res2) == ("ok", "zero-ok")
    finally:
        rg_idle._stop = True
        rg_idle.requests.put(None)
        t_idle.join(WAIT_S)

    # Subtest B: wait=False with timeout_s=30.0 against a held mid-step engine
    # fails promptly via the short idle handoff cap (not waiting 30s).
    rg_busy = object.__new__(gen_mod.ResponseGenerator)
    rg_busy._stop = False
    rg_busy.requests = queue.Queue()
    rg_busy._ready = threading.Event()
    rg_busy._ready.set()
    rg_busy._load_error = None
    rg_busy.model = rg_busy.processor = rg_busy.config = None
    in_step = threading.Event()
    step_go = threading.Event()

    def _busy_loop():
        in_step.set()
        step_go.wait(WAIT_S)
        while not rg_busy._stop:
            rg_busy._collect_pending_requests(active=False, idle_timeout=0.01)

    t_busy = threading.Thread(target=_busy_loop, daemon=True)
    rg_busy._thread = t_busy
    t_busy.start()
    assert in_step.wait(WAIT_S)
    mutated = []
    try:
        _, pool2, _ = make_pool(10, {"/m.gguf": 2})
        entry2 = pool2.acquire("/m.gguf", None, "auto")
        entry2.response_generator = rg_busy
        pool2.release(entry2)

        with pytest.raises(ReloadTimeoutError, match="active step"):
            pool2.fenced_reload(
                entry2.cache_key,
                lambda e: mutated.append(True) or ("bad", 0),
                wait=False,
                timeout_s=30.0,
            )
        assert mutated == []
        assert pool2.entry_resident(entry2)
        assert pool2._reloading == {}
    finally:
        rg_busy._stop = True
        step_go.set()
        rg_busy.requests.put(None)
        t_busy.join(WAIT_S)


def test_run_when_idle_handles_diffusion_context_and_engine_stop():
    """run_when_idle skips GenerationContext on diffusion loops and fails
    promptly (instead of waiting out timeout_s) when the engine stops with the
    job queued behind None."""
    import queue

    from gmlx.serve.engine_jobs import install_engine_jobs, run_when_idle

    gen_mod = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    install_engine_jobs()

    # Subtest A: diffusion loop puts GenerationContext onto rqueue before
    # calling _generate_diffusion; run_when_idle skips it and returns result.
    rg_diff = object.__new__(gen_mod.ResponseGenerator)
    rg_diff._stop = False
    rg_diff.requests = queue.Queue()
    rg_diff._cancel_lock = threading.Lock()
    rg_diff._cancelled = set()
    rg_diff._ready = threading.Event()
    rg_diff._ready.set()
    rg_diff._load_error = None
    rg_diff.model = rg_diff.processor = rg_diff.config = None

    t_diff = threading.Thread(target=rg_diff._run_diffusion, daemon=True)
    rg_diff._thread = t_diff
    t_diff.start()
    try:
        got = run_when_idle(
            rg_diff, lambda: ("diff-swapped", threading.current_thread()),
            timeout_s=WAIT_S)
        assert got == ("diff-swapped", t_diff)
    finally:
        rg_diff._stop = True
        rg_diff.requests.put(None)
        t_diff.join(WAIT_S)

    # Subtest B: engine stops (None sentinel queued ahead of our idle job) ->
    # run_when_idle raises RuntimeError promptly rather than waiting 3600s.
    rg_stop = object.__new__(gen_mod.ResponseGenerator)
    rg_stop._stop = False
    rg_stop.requests = queue.Queue()
    rg_stop._ready = threading.Event()
    rg_stop._ready.set()
    rg_stop._load_error = None
    rg_stop.model = rg_stop.processor = rg_stop.config = None

    gate_exit = threading.Event()

    def _exiting_loop():
        gate_exit.wait(WAIT_S)
        # Drain only until None sentinel, then exit without reading later items.
        while True:
            item = rg_stop.requests.get()
            if item is None:
                return

    t_stop = threading.Thread(target=_exiting_loop, daemon=True)
    rg_stop._thread = t_stop
    t_stop.start()
    # Put shutdown sentinel ahead of our idle job so the worker exits on None.
    rg_stop.requests.put(None)
    gate_exit.set()
    called = []
    with pytest.raises(RuntimeError, match="engine stopped"):
        run_when_idle(
            rg_stop,
            lambda: called.append(True) or "never",
            timeout_s=3600.0,
        )
    t_stop.join(WAIT_S)
    assert called == []


# ---------------------------------------------------------------------------
# End-to-end HTTP POST /v1/adapters/reload tests
# ---------------------------------------------------------------------------


def _make_resident_entry(pool, base_path, spec, model, initial_footprint):
    entry = pool.acquire(base_path, None, "auto",
                         cache_key_extra=spec.load_signature(),
                         loaded_as=spec.id)
    entry.model_cache = {"model": model, "config": model.config}
    entry.response_generator = SimpleNamespace(model=model)
    entry.footprint = initial_footprint
    pool._publish()
    pool.release(entry)
    return entry


@f32_exact
def test_http_reload_lora_and_cvec_updates_weights_footprint_models_and_salt(tmp_path):
    base = tmp_path / "base.gguf"
    lora_a = tmp_path / "a.gguf"
    lora_b = tmp_path / "b.gguf"
    cvec_p = tmp_path / "mood.gguf"
    _write_base_gguf(base, arch="qwen3")

    rng = np.random.default_rng(7)
    d = 16
    a1 = rng.standard_normal((2, d)).astype(np.float32)
    b1 = rng.standard_normal((d, 2)).astype(np.float32)
    a_b = rng.standard_normal((2, d)).astype(np.float32)
    b_b = rng.standard_normal((d, 2)).astype(np.float32)
    _write_lora_gguf(lora_a, {"blk.0.attn_q.weight": (a1, b1)}, alpha=8.0)
    _write_lora_gguf(lora_b, {"blk.0.attn_k.weight": (a_b, b_b)}, alpha=8.0)

    cv1 = {k: np.full((d,), float(k), dtype=np.float32) for k in range(1, 4)}
    save_control_vector(cv1, str(cvec_p), base_arch="qwen3", n_layer=4)

    cfg = build_config({
        "server": {"model_dirs": [str(tmp_path)]},
        "models": {
            "m": {
                "path": "base.gguf",
                "adapters": ["a.gguf", "b.gguf"],
                "control_vectors": [{"path": "mood.gguf", "layer_range": [1, 2]}],
            },
        },
    })
    serving.register_resolved_models(cfg)
    path, spec = serving.resolve_request_model("m")

    # Build tiny model and install initial LoRAs (slots 0, 1) and cvec (slot 2).
    model = _TinyModel(n_layer=4, d=d)
    plan_a = adapter.load_lora_adapter(str(lora_a), base_arch="qwen3")
    plan_b = adapter.load_lora_adapter(str(lora_b), base_arch="qwen3")
    adapter.install_gguf_adapter(model, model.config, plan_a, slot=0)
    adapter.install_gguf_adapter(model, model.config, plan_b, slot=1)
    cv_loaded = load_control_vector(
        str(cvec_p), base_arch="qwen3", n_layer=4, n_embd=d, layer_range=(1, 2))
    cv_state = install_control_vectors(
        model, [(cv_loaded, 1.0)], base_arch="qwen3", config=model.config,
        mode="rows", slot_offset=2)
    ident_a1 = adapter.AdapterIdentity(str(lora_a), plan_a.sha256, plan_a.nbytes)
    ident_b1 = adapter.AdapterIdentity(str(lora_b), plan_b.sha256, plan_b.nbytes)
    serving._stamp_adapter_identities(model, (ident_a1, ident_b1) + cv_state.identities)
    lora_rows.configure("rows", 3)

    _, pool, _ = make_pool(10, {path: 1})
    base_fp = 1 * GB
    entry = _make_resident_entry(pool, path, spec, model, base_fp)
    _PKG._kq_residency_pool = pool

    routes.install_models_endpoint_override()
    routes.install_adapters_reload_route()
    client = TestClient(_APP.app)

    # Initial /v1/models reflects original sha256s.
    m0 = client.get("/v1/models").json()["data"][0]
    assert m0["adapters"][0]["sha256"] == plan_a.sha256
    assert m0["adapters"][1]["sha256"] == plan_b.sha256
    assert m0["control_vectors"][0]["sha256"] == cv_loaded.sha256
    old_salt_a = lora_rows.row_salt(model.gmlx_adapter_identities, (1.0, 0.0, 0.0))
    old_salt_cv = lora_rows.row_salt(model.gmlx_adapter_identities, (0.0, 0.0, 1.0))

    # Rewrite a.gguf with larger rank (2 -> 8) & new alpha, and rewrite mood.gguf;
    # leave b.gguf unchanged.
    a2 = rng.standard_normal((8, d)).astype(np.float32)
    b2 = rng.standard_normal((d, 8)).astype(np.float32)
    _write_lora_gguf(lora_a, {"blk.0.attn_q.weight": (a2, b2)}, alpha=16.0)
    cv2 = {k: np.full((d,), float(k) * 5.0, dtype=np.float32) for k in range(1, 4)}
    save_control_vector(cv2, str(cvec_p), base_arch="qwen3", n_layer=4)

    new_plan_a = adapter.load_lora_adapter(str(lora_a), base_arch="qwen3")
    new_cv = load_control_vector(
        str(cvec_p), base_arch="qwen3", n_layer=4, n_embd=d, layer_range=(1, 2))
    assert new_plan_a.nbytes > plan_a.nbytes

    # Omit both adapter_id and cvec_id -> refreshes only changed files.
    resp = client.post("/v1/adapters/reload", json={"model": "m"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["model"] == "m"
    assert len(body["reloaded"]) == 2
    by_kind = {item["kind"]: item for item in body["reloaded"]}
    assert by_kind["adapter"]["id"] == "a.gguf"
    assert by_kind["adapter"]["slot"] == 0
    assert by_kind["adapter"]["old_sha256"] == plan_a.sha256
    assert by_kind["adapter"]["new_sha256"] == new_plan_a.sha256
    assert by_kind["cvec"]["id"] == "mood.gguf"
    assert by_kind["cvec"]["slot"] == 2
    assert by_kind["cvec"]["old_sha256"] == cv_loaded.sha256
    assert by_kind["cvec"]["new_sha256"] == new_cv.sha256
    assert body["unchanged"] == [{
        "kind": "adapter",
        "id": "b.gguf",
        "slot": 1,
        "sha256": plan_b.sha256,
    }]

    # Footprint updated for rank increase.
    expected_delta = (
        adapter.adapter_resident_bytes(new_plan_a.nbytes)
        - adapter.adapter_resident_bytes(plan_a.nbytes)
    )
    assert expected_delta > 0
    assert entry.footprint == base_fp + expected_delta

    # /v1/models reflects new sha256s.
    m1 = client.get("/v1/models").json()["data"][0]
    assert m1["adapters"][0]["sha256"] == new_plan_a.sha256
    assert m1["adapters"][1]["sha256"] == plan_b.sha256
    assert m1["control_vectors"][0]["sha256"] == new_cv.sha256

    # APC row salts rotated for both reloaded slots.
    new_salt_a = lora_rows.row_salt(model.gmlx_adapter_identities, (1.0, 0.0, 0.0))
    new_salt_cv = lora_rows.row_salt(model.gmlx_adapter_identities, (0.0, 0.0, 1.0))
    assert new_salt_a != old_salt_a
    assert new_salt_cv != old_salt_cv

    # Forward matches new LoRA weights & scoped cvec (layers 1-2 only: 5 + 10 = 15).
    x = mx.ones((1, 1, d), dtype=mx.float32)
    with lora_rows.tuple_scope((1.0, 0.0, 0.0), rows=1):
        q_out = model.model.layers[0].self_attn.q_proj(x)
    ref_q = x + (16.0 / 8.0) * ((x @ mx.array(a2).T) @ mx.array(b2).T)
    assert mx.allclose(q_out, ref_q, atol=1e-4)

    with lora_rows.tuple_scope((0.0, 0.0, 1.0), rows=1):
        trunk_out = model.model(mx.zeros((1, 1, d), dtype=mx.float32))
    assert mx.allclose(trunk_out, mx.full((1, 1, d), 15.0), atol=1e-4)


def test_http_reload_errors_not_resident_corrupt_mismatch_split_and_auth(tmp_path):
    base = tmp_path / "base.gguf"
    lora_a = tmp_path / "a.gguf"
    _write_base_gguf(base, arch="qwen3")
    rng = np.random.default_rng(11)
    a1 = rng.standard_normal((16, 4)).astype(np.float32)
    b1 = rng.standard_normal((4, 16)).astype(np.float32)
    _write_lora_gguf(lora_a, {"blk.0.attn_q.weight": (a1, b1)}, alpha=8.0)

    cfg = build_config({
        "server": {"model_dirs": [str(tmp_path)]},
        "models": {"m": {"path": "base.gguf", "adapters": ["a.gguf"]}},
    })
    serving.register_resolved_models(cfg)
    path, spec = serving.resolve_request_model("m")

    _, pool, _ = make_pool(10, {path: 1})
    _PKG._kq_residency_pool = pool
    routes.install_adapters_reload_route()
    client = TestClient(_APP.app)

    # 1. Configured but not resident -> clean 200 not_resident.
    r = client.post("/v1/adapters/reload", json={"model": "m"})
    assert r.status_code == 200
    assert r.json() == {
        "status": "not_resident",
        "model": "m",
        "reloaded": [],
        "unchanged": [],
    }

    # Load model into pool.
    model = _TinyModel(n_layer=4, d=4)
    plan_a = adapter.load_lora_adapter(str(lora_a), base_arch="qwen3")
    adapter.install_gguf_adapter(model, model.config, plan_a, slot=0)
    ident_a = adapter.AdapterIdentity(str(lora_a), plan_a.sha256, plan_a.nbytes)
    serving._stamp_adapter_identities(model, (ident_a,))
    entry = _make_resident_entry(pool, path, spec, model, 1 * GB)
    orig_a_weights = np.array(model.model.layers[0].self_attn.q_proj.lora_a)

    # 2. Target-set mismatch on disk -> 409 directing to POST /unload.
    _write_lora_gguf(lora_a, {
        "blk.0.attn_q.weight": (a1, b1),
        "blk.0.attn_k.weight": (a1, b1),
    }, alpha=8.0)
    r_mis = client.post("/v1/adapters/reload",
                        json={"model": "m", "adapter_id": "a.gguf"})
    assert r_mis.status_code == 409
    assert "POST /unload" in r_mis.json()["error"]["message"]
    assert np.array_equal(
        np.array(model.model.layers[0].self_attn.q_proj.lora_a), orig_a_weights)

    # 3. Corrupt file on disk -> 400 leaving weights & identity untouched.
    lora_a.write_bytes(b"corrupt-bytes")
    r_bad = client.post("/v1/adapters/reload",
                        json={"model": "m", "adapter_id": "a.gguf"})
    assert r_bad.status_code == 400
    assert np.array_equal(
        np.array(model.model.layers[0].self_attn.q_proj.lora_a), orig_a_weights)
    assert model.gmlx_adapter_identities[0].sha256 == plan_a.sha256

    # 4. Cluster-split entry -> 409 directing to POST /unload.
    entry.split = SimpleNamespace(remote_bytes=lambda: 0)
    r_split = client.post("/v1/adapters/reload", json={"model": "m"})
    assert r_split.status_code == 409
    assert "cluster-split" in r_split.json()["error"]["message"]
    assert "POST /unload" in r_split.json()["error"]["message"]
    entry.split = None

    # 5. Unknown model -> 404; bad body fields -> 400 (including huge timeout_s).
    assert client.post("/v1/adapters/reload", json={"model": "nope"}).status_code == 404
    assert client.post("/v1/adapters/reload", json={"model": "m", "wait": "yes"}).status_code == 400
    assert client.post("/v1/adapters/reload", json={"model": "m", "timeout_s": -1}).status_code == 400
    assert client.post("/v1/adapters/reload", json={"model": "m", "timeout_s": 1e300}).status_code == 400
    assert client.post("/v1/adapters/reload", json={"model": "m", "timeout_s": 3601}).status_code == 400
    assert client.post("/v1/adapters/reload", json={"model": "m", "extra": 1}).status_code == 400

    # 6. Busy entry with wait=False -> 409; timeout_s=0 -> 409; gate stays clean.
    a2 = rng.standard_normal((1, 4)).astype(np.float32)
    b2 = rng.standard_normal((4, 1)).astype(np.float32)
    _write_lora_gguf(lora_a, {"blk.0.attn_q.weight": (a2, b2)}, alpha=4.0)
    held = pool.acquire(path, None, "auto",
                        cache_key_extra=spec.load_signature())
    try:
        r_busy = client.post("/v1/adapters/reload",
                             json={"model": "m", "wait": False})
        assert r_busy.status_code == 409
        assert r_busy.json()["error"]["type"] == "model_busy"
        assert r_busy.json()["error"]["in_flight"] == 1

        r_to = client.post("/v1/adapters/reload",
                           json={"model": "m", "wait": True, "timeout_s": 0.0})
        assert r_to.status_code == 409
        assert r_to.json()["error"]["type"] == "reload_timeout"
        assert pool._reloading == {}
    finally:
        pool.release(held)

    # Now idle: rank decrease (16 -> 1) succeeds and reduces footprint.
    before_fp = entry.footprint
    r_ok = client.post("/v1/adapters/reload", json={"model": "m"})
    assert r_ok.status_code == 200
    assert entry.footprint < before_fp

    # 7. Missing residency pool -> 503 with standard error envelope.
    _PKG._kq_residency_pool = None
    r_np = client.post("/v1/adapters/reload", json={"model": "m"})
    assert r_np.status_code == 503
    assert r_np.json()["error"]["type"] == "server_error"
    assert "no residency pool" in r_np.json()["error"]["message"]
    _PKG._kq_residency_pool = pool

    # 8. OSError reading adapter file -> 400 with sanitized filename (no dir path).
    import errno
    import gmlx.serve.adapter_reload as ar_mod

    orig_sha = ar_mod._file_sha256
    try:
        def _boom_os(p):
            raise OSError(errno.EACCES, "Permission denied", str(lora_a))

        ar_mod._file_sha256 = _boom_os
        r_os = client.post("/v1/adapters/reload",
                           json={"model": "m", "adapter_id": "a.gguf"})
        assert r_os.status_code == 400
        msg = r_os.json()["error"]["message"]
        assert "a.gguf" in msg
        assert str(tmp_path) not in msg
    finally:
        ar_mod._file_sha256 = orig_sha


def test_http_reload_unwraps_text_only_model_and_enforces_api_key_auth(tmp_path):
    """Real serve path wraps raw_model in vlm_text_only.Model; reload unwraps
    it cleanly and inherits the server's API-key auth middleware."""
    from gmlx.models.vlm_text_only import Model as TextOnlyModel
    from gmlx.serve.patches import hardening

    base = tmp_path / "base.gguf"
    lora_a = tmp_path / "a.gguf"
    _write_base_gguf(base, arch="qwen3")
    rng = np.random.default_rng(19)
    a1 = rng.standard_normal((2, 4)).astype(np.float32)
    b1 = rng.standard_normal((4, 2)).astype(np.float32)
    _write_lora_gguf(lora_a, {"blk.0.attn_q.weight": (a1, b1)}, alpha=8.0)

    cfg = build_config({
        "server": {"model_dirs": [str(tmp_path)]},
        "models": {"m": {"path": "base.gguf", "adapters": ["a.gguf"]}},
    })
    serving.register_resolved_models(cfg)
    path, spec = serving.resolve_request_model("m")

    raw = _TinyModel(n_layer=4, d=4)
    plan1 = adapter.load_lora_adapter(str(lora_a), base_arch="qwen3")
    adapter.install_gguf_adapter(raw, raw.config, plan1, slot=0)
    wrapped = TextOnlyModel(raw, config=raw.config)
    serving._stamp_adapter_identities(
        wrapped, (adapter.AdapterIdentity(str(lora_a), plan1.sha256, plan1.nbytes),))

    _, pool, _ = make_pool(10, {path: 1})
    _make_resident_entry(pool, path, spec, wrapped, 1 * GB)
    _PKG._kq_residency_pool = pool
    routes.install_adapters_reload_route()

    # Temporarily install API-key middleware on _APP.app and restore afterwards.
    orig_mw = list(_APP.app.user_middleware)
    orig_flag = getattr(_APP.app.state, hardening._AUTH_FLAG, False)
    try:
        setattr(_APP.app.state, hardening._AUTH_FLAG, False)
        hardening.install_api_key_auth("secret-reload-key")
        client = TestClient(_APP.app)

        a2 = rng.standard_normal((3, 4)).astype(np.float32)
        b2 = rng.standard_normal((4, 3)).astype(np.float32)
        _write_lora_gguf(lora_a, {"blk.0.attn_q.weight": (a2, b2)}, alpha=12.0)

        # Missing or wrong key -> 401.
        assert client.post("/v1/adapters/reload", json={"model": "m"}).status_code == 401
        assert client.post(
            "/v1/adapters/reload", json={"model": "m"},
            headers={"Authorization": "Bearer wrong"}).status_code == 401

        # Valid key -> 200 and updates wrapped raw model.
        r = client.post(
            "/v1/adapters/reload", json={"model": "m"},
            headers={"Authorization": "Bearer secret-reload-key"})
        assert r.status_code == 200, r.text
        assert len(r.json()["reloaded"]) == 1
        assert raw.model.layers[0].self_attn.q_proj.lora_a.shape == (3, 4)
    finally:
        _APP.app.user_middleware = orig_mw
        _APP.app.middleware_stack = None
        setattr(_APP.app.state, hardening._AUTH_FLAG, orig_flag)
