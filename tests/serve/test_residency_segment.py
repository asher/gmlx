"""The residency pool's segments: layers of a split model another Mac
placed here. The pool prices one at its layers' bytes and the KV room its
load names, gates it, never overcommits for it, takes idle segments
before its own idle models, and keeps one whose links hold a live request
cache. CPU only: each segment's host runs on its own thread with real KV
caches from a stand-in model, and the chat models are the fake stock
loads of the pool tests."""
from __future__ import annotations

from gmlx.memory import policy as _mem_policy
import contextlib
import threading
from types import SimpleNamespace

import pytest

import mlx.core as mx

from gmlx.cache.kv_cache import KVCache
from gmlx.cluster.host import SegmentSpec
from gmlx.cluster.protocol import Op
from gmlx.cluster.segment import Segment
from gmlx.gen import prefill_decay as pd
from gmlx.memory import policy as capacity
from gmlx.serve import residency_pool
from gmlx.serve.residency import SEGMENT_KIND, SegmentNoRoom
from test_residency import GB, acquire, make_pool, resident

pytestmark = pytest.mark.host_gb(64)


class _Layers:
    """A stand-in segment model: real KV caches, one per layer."""

    @staticmethod
    def make_cache(owner, start, end):
        return [KVCache() for _ in range(start, end)]

    @staticmethod
    def hidden_dims(owner):
        return 32, None


def _spec(path, weight_gb, kv_gb=0.0, start=2, end=4, load=None):
    loads = []

    def loader(spec):
        loads.append(threading.current_thread().name)
        if load is not None:
            load(spec)
        return SimpleNamespace(), _Layers()
    spec = SegmentSpec(path=path, identity="ab" * 32, segment=Segment(start, end, 4),
                       model_type="llama", weight_bytes=int(weight_gb * GB),
                       kv_bytes=int(kv_gb * GB), loader=loader)
    return spec, loads


def _segment(pool, path, weight_gb, kv_gb=0.0, start=2, end=4):
    """Load a segment as a LOAD does, idle and held by no link."""
    spec, _ = _spec(path, weight_gb, kv_gb, start, end)
    entry = pool.acquire(path, None, SEGMENT_KIND, cache_key_extra=(start, end),
                         build_spec=spec)
    entry.segment.count_rows = lambda d: pool.segment_rows(entry, d)
    pool.release(entry)
    return entry


_ids = iter(range(1, 1 << 20))


def _op(entry, op, handles=(), meta=None):
    """One cache op on the segment's thread, as the host runs a link's;
    returns the reply's meta."""
    host = entry.segment
    new = next(_ids) if op in (Op.CACHE_MAKE, Op.CACHE_CLONE) else None
    return host.call(lambda: host.op(op, list(handles), meta or {}, new))


def _fill(entry, handle, tokens=4):
    """What a forward leaves in a fresh single-row cache."""
    host = entry.segment

    def run():
        for c in host.held[handle].caches:
            k = mx.random.normal((1, 2, tokens, 8))
            c.update_and_fetch(k, k + 1)
            mx.eval(c.state)
    host.call(run)


def _snapshots_only(entry):
    """The prefix cache's store of a finished request: the live cache is
    snapshotted into the stored entry, and the live cache freed."""
    live = _op(entry, Op.CACHE_MAKE)["handle"]
    _fill(entry, live)
    stored = _op(entry, Op.CACHE_CLONE, [live], {"snapshot": True})["handle"]
    _op(entry, Op.CACHE_FREE, [live])
    return stored


def test_a_segment_is_priced_at_its_layers_and_kv_and_loads_on_its_thread():
    _, pool, _ = make_pool(64, {"/m.gguf": 8})
    spec, loads = _spec("/m.gguf", 6, 2)
    entry = pool.acquire("/m.gguf", None, SEGMENT_KIND, cache_key_extra=(2, 4),
                         build_spec=spec)
    pool.release(entry)
    assert entry.kind == SEGMENT_KIND and entry.footprint == 6 * GB
    assert pool.stats()["resident_bytes"] == 6 * GB
    (row,) = pool.stats()["resident"]
    assert row["kind"] == "segment" and row["footprint_bytes"] == 6 * GB
    assert loads == [entry.segment._thread.name]
    assert loads[0].startswith("gmlx-segment-m.gguf-2-4")


def test_a_segment_that_cannot_fit_beside_models_in_use_evicts_nothing():
    """A model of this Mac's own overcommits rather than refuse a request;
    a segment is refused, and the idle model it could not make room with
    stays."""
    _, pool, _ = make_pool(10, {"/busy.gguf": 6, "/idle.gguf": 3})
    held = pool.acquire("/busy.gguf", None, "auto")
    acquire(pool, "/idle.gguf")
    with pytest.raises(SegmentNoRoom, match="nothing was evicted"):
        _segment(pool, "/m.gguf", 5)
    assert resident(pool) == {"/busy.gguf", "/idle.gguf"}
    # With the idle model's room it fits, and that model goes.
    entry = _segment(pool, "/m.gguf", 4)
    assert resident(pool) == {"/busy.gguf", "/m.gguf"} and entry.kind == SEGMENT_KIND
    pool.release(held)


def test_a_segment_the_count_cap_leaves_no_room_for_is_refused():
    _, pool, _ = make_pool(0, {"/busy.gguf": 6}, max_models=1)
    held = pool.acquire("/busy.gguf", None, "auto")
    with pytest.raises(SegmentNoRoom, match="do not fit the model count cap"):
        _segment(pool, "/m.gguf", 1)
    assert resident(pool) == {"/busy.gguf"}
    pool.release(held)


def test_the_load_gate_refuses_a_segment_as_no_room(monkeypatch):
    _, pool, _ = make_pool(64, {})

    def gate(nbytes, model_id, **kw):
        raise capacity.LoadDeferred(f"{model_id}: {nbytes} bytes do not fit")
    monkeypatch.setattr(_mem_policy, "preload_gate", gate)
    with pytest.raises(SegmentNoRoom, match="do not fit"):
        _segment(pool, "/m.gguf", 4)
    assert resident(pool) == set()


def _shed_threads_joined():
    for t in threading.enumerate():
        if t.name == "gmlx-segment-shed":
            t.join(60)
            assert not t.is_alive()


def test_a_shed_segment_tears_down_off_the_build_lock_and_an_unload_under_it():
    """A cold build holds the build lock for as long as it loads: the
    segment the governor takes tears down meanwhile, so the join it frees
    the bytes for waits for no build. A segment its last link unloads
    still tears down under the lock, as an eviction's victim does."""
    _, pool, _ = make_pool(64, {})
    shed = _segment(pool, "/shed.gguf", 4)
    kept = _segment(pool, "/kept.gguf", 4)
    locked = {}
    go = threading.Event()

    def seam(name):
        if name == "teardown":
            locked[threading.current_thread().name] = pool._build_lock.locked()
            if threading.current_thread().name == "gmlx-segment-shed":
                assert go.wait(60)
    pool._seam = seam
    with pool._build_lock:                      # a cold build in flight
        assert pool.shed_segments(1) == 4 * GB
        assert pool.shed_segment_bytes() == 4 * GB
        go.set()
        _shed_threads_joined()
        assert shed.gone.is_set() and pool.shed_segment_bytes() == 0
    assert pool.unload_segment(kept)
    assert locked == {"gmlx-segment-shed": True,
                      threading.current_thread().name: True}
    assert resident(pool) == set()


def test_a_load_that_measures_while_a_shed_segment_frees_waits_for_it(
        monkeypatch):
    """The race the build lock once closed: a build's gate measures while
    the segment the governor took still frees its bytes, off that lock.
    The gate waits for the teardown and measures after it, so the free
    never defers the load."""
    _, pool, _ = make_pool(64, {"/new.gguf": 8})
    shed = _segment(pool, "/shed.gguf", 4)
    go, held, reached = (threading.Event() for _ in range(3))
    measured = []

    def seam(name):
        if (name == "teardown"
                and threading.current_thread().name == "gmlx-segment-shed"):
            held.set()
            assert go.wait(60)
        elif name in ("shed-wait", "measure"):
            reached.set()
    pool._seam = seam

    def gate(nbytes, model_id, **kw):
        measured.append(shed.gone.is_set())
        if not shed.gone.is_set():
            capacity._defer(f"{model_id} does not fit beside the shed "
                            "segment", short=4 * GB)
    monkeypatch.setattr(_mem_policy, "preload_gate", gate)
    assert pool.shed_segments(1) == 4 * GB
    assert held.wait(60)
    box: dict = {}

    def load():
        try:
            box["out"] = pool.acquire("/new.gguf", None, "auto")
        except BaseException as e:  # noqa: BLE001 - to the test
            box["error"] = e
    t = threading.Thread(target=load, daemon=True)
    t.start()
    assert reached.wait(60)
    go.set()
    t.join(60)
    _shed_threads_joined()
    assert not t.is_alive() and "out" in box, box.get("error")
    assert measured == [True] and pool.shed_segment_bytes() == 0
    pool.release(box["out"])


def test_a_gate_woken_before_the_shed_bytes_leave_wakes_again_when_they_do(
        monkeypatch):
    """Another release wakes a gate that waits while the shed segment's
    teardown has not begun: the gate looks, waits again, and the landing
    of the shed segment's bytes wakes it, not the drain wait's limit."""
    _, pool, _ = make_pool(64, {"/new.gguf": 8})
    pool.drain_wait_s = 3600.0
    shed = _segment(pool, "/shed.gguf", 4)
    go, held, reached, first, rewait = (threading.Event() for _ in range(5))
    waits = []

    class _Counted(threading.Condition):
        def wait(self, timeout=None):
            if threading.current_thread().name == "gate":
                waits.append(timeout)
                (first if len(waits) == 1 else rewait).set()
            return super().wait(timeout)
    pool._idle = _Counted(pool._lock)

    def seam(name):
        if (name == "teardown"
                and threading.current_thread().name == "gmlx-segment-shed"):
            held.set()
            assert go.wait(60)
        elif name == "shed-wait":
            reached.set()
    pool._seam = seam
    monkeypatch.setattr(_mem_policy, "preload_gate", lambda *a, **k: None)
    assert pool.shed_segments(1) == 4 * GB
    assert held.wait(60)
    box: dict = {}

    def load():
        try:
            box["out"] = pool.acquire("/new.gguf", None, "auto")
        except BaseException as e:  # noqa: BLE001 - to the test
            box["error"] = e
    t = threading.Thread(target=load, daemon=True, name="gate")
    t.start()
    assert reached.wait(60)
    assert first.wait(60)
    with pool._lock:                            # another release
        pool._idle.notify_all()
    assert rewait.wait(60)
    go.set()
    _shed_threads_joined()
    t.join(60)
    if t.is_alive():
        with pool._lock:
            pool._idle.notify_all()
        t.join(60)
        pytest.fail("the gate slept past the shed thread's end")
    assert "out" in box, box.get("error")
    assert len(waits) == 2 and shed.gone.is_set()
    pool.release(box["out"])


def test_the_keep_check_measures_after_the_shed_settles(monkeypatch):
    """A plain MoE build's keep check measures the memory not wired, which
    a shed segment still tearing reads as wired: a model that fits would
    stream its experts. The build waits for that teardown before the keep
    check, as its gate does."""
    from gmlx.serve import residency_build

    _, pool, _ = make_pool(64, {"/new.gguf": 8})
    _segment(pool, "/shed.gguf", 4)
    go, held = threading.Event(), threading.Event()

    def seam(name):
        if (name == "teardown"
                and threading.current_thread().name == "gmlx-segment-shed"):
            held.set()
            assert go.wait(60)
        elif name == "shed-wait":
            go.set()
    pool._seam = seam
    seen: list = []

    def keep_check(model_path, env=None, build_spec=None, settle=True):
        seen.append(pool.shed_segment_bytes())
        go.set()
    monkeypatch.setattr(pool, "_keep_check", keep_check)
    monkeypatch.setattr(_mem_policy, "preload_gate", lambda *a, **k: None)
    monkeypatch.setattr(residency_build, "_clear_table_step", lambda p: None)
    monkeypatch.setattr(residency_pool, "_clear_table_step", lambda p: None)
    assert pool.shed_segments(1) == 4 * GB
    assert held.wait(60)
    pool.release(pool.acquire("/new.gguf", None, "auto"))
    _shed_threads_joined()
    assert seen == [0]


def test_every_settle_of_a_load_shares_its_one_deadline(monkeypatch):
    """A shed teardown that does not end: the build settles before its keep
    check and waits out drain_wait_s, its deadline, by which the take
    counts as used again; its gate's settle then waits for nothing. The
    two wait one drain_wait_s between them, not one each, before the load
    measures with the bytes in use. The clock is the test's: each wait
    moves it by its whole timeout."""
    from gmlx.serve import residency_segment

    _, pool, _ = make_pool(64, {"/new.gguf": 8})
    pool.drain_wait_s = 30.0
    _segment(pool, "/shed.gguf", 4)
    clock = [1000.0]
    monkeypatch.setattr(residency_segment, "time",
                        SimpleNamespace(monotonic=lambda: clock[0]))
    waited: list = []

    class _Clocked(threading.Condition):
        def wait(self, timeout=None):
            if threading.current_thread().name == "load":
                waited.append(timeout)
                clock[0] += timeout
                return super().wait(0)
            return super().wait(timeout)
    pool._idle = _Clocked(pool._lock)
    go, held = threading.Event(), threading.Event()
    settles: list = []

    def seam(name):
        if (name == "teardown"
                and threading.current_thread().name == "gmlx-segment-shed"):
            held.set()
            assert go.wait(60)
        elif name == "shed-wait":
            settles.append(name)
    pool._seam = seam
    monkeypatch.setattr(_mem_policy, "preload_gate", lambda *a, **k: None)
    assert pool.shed_segments(1) == 4 * GB
    assert held.wait(60)
    box: dict = {}

    def load():
        try:
            box["out"] = pool.acquire("/new.gguf", None, "auto")
        except BaseException as e:  # noqa: BLE001 - to the test
            box["error"] = e
    t = threading.Thread(target=load, daemon=True, name="load")
    t.start()
    t.join(60)
    go.set()
    _shed_threads_joined()
    assert not t.is_alive() and "out" in box, box.get("error")
    assert len(settles) == 1 and sum(waited) == 30.0
    pool.release(box["out"])


def test_a_shed_teardown_that_hangs_holds_no_later_load(monkeypatch, caplog):
    """A segment the governor took never ends its teardown. A load in
    time waits for it up to its deadline; once drain_wait_s has passed
    since the take, its bytes count as used with one log line, and later
    loads measure at once, with no wait and no second line."""
    from gmlx.serve import residency_segment

    _, pool, _ = make_pool(64, {"/a.gguf": 1, "/b.gguf": 1})
    pool.drain_wait_s = 30.0
    _segment(pool, "/shed.gguf", 4)
    clock = [1000.0]
    monkeypatch.setattr(residency_segment, "time",
                        SimpleNamespace(monotonic=lambda: clock[0]))
    go, held = threading.Event(), threading.Event()

    def seam(name):
        if (name == "teardown"
                and threading.current_thread().name == "gmlx-segment-shed"):
            held.set()
            assert go.wait(60)
    pool._seam = seam
    monkeypatch.setattr(_mem_policy, "preload_gate", lambda *a, **k: None)
    try:
        assert pool.shed_segments(1) == 4 * GB
        assert held.wait(60)
        clock[0] += 10.0
        assert pool.shed_segment_bytes() == 4 * GB
        clock[0] += 20.0
        hits: list = []
        pool._seam = lambda name: hits.append(name)
        for path in ("/a.gguf", "/b.gguf"):
            pool.release(pool.acquire(path, None, "auto"))
        assert "shed-wait" not in hits and pool.shed_segment_bytes() == 0
    finally:
        go.set()
        _shed_threads_joined()
    lines = [r for r in caplog.records if "is not back yet" in r.getMessage()]
    assert len(lines) == 1


def test_a_lora_grant_counts_a_segment_tearing_down_as_coming_free():
    """A segment the governor took tears down off the build lock, on a
    thread that waits on no worker: a LoRA grant fits beside its bytes,
    where an idle model would go for them. The bytes of another teardown
    still count as held."""
    _, pool, _ = make_pool(10, {"/m.gguf": 3})
    owner = acquire(pool, "/m.gguf")
    _segment(pool, "/shed.gguf", 4)
    go, held = threading.Event(), threading.Event()

    def seam(name):
        if (name == "teardown"
                and threading.current_thread().name == "gmlx-segment-shed"):
            held.set()
            assert go.wait(60)
    pool._seam = seam
    try:
        assert pool.shed_segments(1) == 4 * GB
        assert held.wait(60)
        with pool._lock:
            assert pool._fits(owner, 7 * GB, None, 0)
            pool._tearing += GB             # another teardown, not yet done
            assert not pool._fits(owner, 7 * GB, None, 0)
            pool._tearing -= GB
    finally:
        go.set()
        _shed_threads_joined()
    assert pool._seg_tearing == 0


@pytest.mark.parametrize("head", [3 * GB, 3.5 * GB, None], ids=["int", "float", "none"])
def test_with_nothing_taken_the_lora_room_is_the_measure_itself(head):
    """No peer bytes taken: a LoRA turn's measured room is the headroom
    measure's own figure, its type included, as without a cluster."""
    _, pool, _ = make_pool(10, {})
    pool._headroom_fn = lambda: head
    got = pool._measured_lora_room()
    assert got == head and type(got) is type(head)


def test_idle_segments_go_by_last_use_not_by_load():
    """The segment loaded first ran a request after the second loaded: a
    load of this Mac's own that needs one segment's room takes the
    second."""
    _, pool, _ = make_pool(10, {"/new.gguf": 3})
    first = _segment(pool, "/a.gguf", 4)
    second = _segment(pool, "/b.gguf", 4)
    assert first.seq < second.seq
    h = _op(first, Op.CACHE_MAKE)["handle"]
    assert first.seq < second.seq           # a use ends when its last live cache goes
    _op(first, Op.CACHE_FREE, [h])
    assert first.seq > second.seq
    acquire(pool, "/new.gguf")
    assert resident(pool) == {"/a.gguf", "/new.gguf"} and second.gone.is_set()


def test_an_idle_segment_goes_before_an_older_idle_model():
    _, pool, _ = make_pool(10, {"/old.gguf": 4, "/new.gguf": 4})
    acquire(pool, "/old.gguf")
    seg = _segment(pool, "/m.gguf", 4)
    assert seg.seq > pool._entries[("/old.gguf", None, "auto")].seq
    acquire(pool, "/new.gguf")
    assert resident(pool) == {"/old.gguf", "/new.gguf"}
    assert seg.gone.is_set() and seg.segment.stopped


@pytest.mark.parametrize("victim", ["load", "lora"])
def test_a_live_request_cache_keeps_a_segment_and_snapshots_do_not(victim):
    """Two segments of the same size: one holds a request's live cache, the
    other only the prefix entries a finished request left. A load of this
    Mac's own, or a LoRA turn's bytes, takes the second."""
    _, pool, _ = make_pool(10, {"/new.gguf": 4})
    live = _segment(pool, "/a.gguf", 4)
    stored = _segment(pool, "/b.gguf", 4)
    h = _op(live, Op.CACHE_MAKE)["handle"]
    _snapshots_only(stored)
    assert (live.busy, stored.busy) == (1, 0)
    assert live.segment.live == 1 and stored.segment.handles == 1
    if victim == "load":
        acquire(pool, "/new.gguf")
        assert resident(pool) == {"/a.gguf", "/new.gguf"}
    else:
        torn: list = []
        with pool._lock:
            assert pool._evict_for_room(3 * GB, torn=torn, strict=True)
        pool._teardown_all(torn, [])
        assert resident(pool) == {"/a.gguf"}
    assert stored.gone.is_set() and not live.gone.is_set()
    # Once the request's cache is freed, that segment is idle too.
    _op(live, Op.CACHE_FREE, [h])
    assert live.busy == 0
    assert pool.clear() and resident(pool) == set() and live.gone.is_set()


def test_a_restored_prefix_entry_counts_from_its_reserved_clone():
    """A lookup clones the stored entry into a copy reserved in the same
    op, which a request then runs on: it is live from its clone. A copy
    not reserved, as a deepcopy of a stored entry makes, is live once it
    is reserved."""
    _, pool, _ = make_pool(64, {})
    seg = _segment(pool, "/m.gguf", 4)
    stored = _snapshots_only(seg)
    row = _op(seg, Op.CACHE_CLONE, [stored], {"snapshot": False, "reserve": 16})["handle"]
    assert seg.busy == 1 and seg.segment.handles == 2
    _op(seg, Op.CACHE_FREE, [row])
    assert seg.busy == 0
    copy = _op(seg, Op.CACHE_CLONE, [stored], {"snapshot": False})["handle"]
    assert seg.busy == 0 and seg.segment.handles == 2
    _op(seg, Op.CACHE_RESERVE, [copy], {"tokens": 16})
    assert seg.busy == 1
    _op(seg, Op.CACHE_FREE, [copy])
    assert seg.busy == 0


def test_a_segment_holds_no_ttl_while_linked_and_its_layers_outlive_the_link():
    _, pool, _ = make_pool(64, {})
    clock = [100.0]
    pool._time_fn = lambda: clock[0]
    pool._in_flight_fn = lambda: 0
    seg = _segment(pool, "/m.gguf", 4)
    pool.segment_link(seg, 1, 300.0)
    clock[0] += 10_000
    assert seg.ttl is None and pool.reap_idle() == []
    pool.segment_link(seg, -1, 300.0)
    assert seg.ttl == 300.0
    clock[0] += 299
    assert pool.reap_idle() == []
    clock[0] += 1
    assert pool.reap_idle() == ["/m.gguf"] and seg.gone.is_set()


def test_the_last_links_unload_tears_a_segment_down_at_once():
    _, pool, _ = make_pool(64, {})
    seg = _segment(pool, "/m.gguf", 4)
    pool.segment_link(seg, 1, 300.0)
    assert not pool.unload_segment(seg)          # a link still holds it
    pool.segment_link(seg, -1, 300.0)
    h = _op(seg, Op.CACHE_MAKE)["handle"]
    assert not pool.unload_segment(seg)          # a live cache holds it
    _op(seg, Op.CACHE_FREE, [h])
    assert pool.unload_segment(seg) and seg.gone.is_set()
    assert resident(pool) == set() and pool.stats()["resident_bytes"] == 0
    assert pool._tearing == 0


def test_the_unload_tears_down_under_the_build_lock():
    """As every teardown: a load's gate never measures while the segment
    frees."""
    _, pool, _ = make_pool(64, {})
    seg = _segment(pool, "/m.gguf", 4)
    held = []
    pool._seam = lambda name: held.append(pool._build_lock.locked()) if name == "teardown" \
        else None
    assert pool.unload_segment(seg) and held == [True] and seg.gone.is_set()


def test_a_segment_owns_what_its_load_registers_and_a_failed_load_keeps_none(monkeypatch):
    """The untracked weight bytes a segment's load registers are the
    entry's: they leave with its teardown, or with a load that fails,
    which leaves the table step of a model of the same file alone."""
    _, pool, _ = make_pool(64, {})
    owners = []

    def note(spec):
        owners.append(pd.untracked_weights_owner())
        pd.note_untracked_weights(GB, key=("seg", spec.path))
    spec, _ = _spec("/m.gguf", 4, load=note)
    seg = pool.acquire("/m.gguf", None, SEGMENT_KIND, cache_key_extra=(2, 4), build_spec=spec)
    pool.release(seg)
    assert owners == [seg.cache_key] and pd.untracked_weights_owner() is None
    assert pd.untracked_weight_bytes_for(("seg", "/m.gguf")) == GB
    assert pool.clear() and ("seg", "/m.gguf") not in pd._UNTRACKED_WEIGHTS

    cleared = []
    monkeypatch.setattr(residency_pool, "_clear_table_step", cleared.append)

    def fail(spec):
        note(spec)
        raise RuntimeError("the layers did not load")
    spec, _ = _spec("/m.gguf", 4, load=fail)
    with pytest.raises(RuntimeError, match="did not load"):
        pool.acquire("/m.gguf", None, SEGMENT_KIND, cache_key_extra=(2, 4), build_spec=spec)
    assert ("seg", "/m.gguf") not in pd._UNTRACKED_WEIGHTS
    assert pd.untracked_weights_owner() is None and cleared == [] and resident(pool) == set()


def test_a_segment_of_the_file_never_stands_for_its_models_adapter():
    _, pool, _ = make_pool(64, {"/m.gguf": 4})
    _segment(pool, "/m.gguf", 4)
    pool.release(pool.acquire("/m.gguf", "/style.lora", "auto"))
    assert pool.resident_adapter("/m.gguf") == "/style.lora"


def test_a_pin_or_a_keep_mark_of_the_file_holds_only_this_macs_model():
    _, pool, _ = make_pool(64, {"/m.gguf": 4}, pinned=("/m.gguf",))
    pool.set_keep("/m.gguf", True)
    model = acquire(pool, "/m.gguf")
    seg = _segment(pool, "/m.gguf", 4)
    assert model.pinned and not seg.pinned
    kept = {r["kind"]: r["kept"] for r in pool.stats()["resident"]}
    assert kept == {"chat": True, "segment": False}
    clock = [100.0]
    pool._time_fn = lambda: clock[0]
    pool._in_flight_fn = lambda: 0
    pool.segment_link(seg, 0, 300.0)
    model.ttl = 300.0
    clock[0] += 10_000
    assert pool.reap_idle() == ["/m.gguf"]
    assert seg.gone.is_set() and resident(pool) == {"/m.gguf"}


def _modeled_memory(monkeypatch, *, cap: bool, wired_cache: bool):
    """5 GB free, a 1 GB kernel floor, and MLX's buffer cache holding a
    landed drop's bytes until a clear. Under the cap the headroom reads
    that cache as used; with ``wired_cache``, a generation holding MLX's
    wired limit raised, the kernel's memory not wired reads it as used
    too. ``on_yield`` runs once, in the keep-alive wait of the load gate."""
    import time

    from gmlx.memory import reclaim as cm
    from gmlx.memory import ceiling as mem_ceiling, kernel as mem_kernel
    from gmlx.serve import residency_keepalive

    m = SimpleNamespace(landed=0, cache=0, clears=0, on_yield=None)

    def clear():
        m.clears += 1
        m.cache = 0
    monkeypatch.setattr(mx, "clear_cache", clear)
    monkeypatch.setattr(mem_ceiling, "cap_applies", lambda: cap)
    monkeypatch.setattr(mem_ceiling, "working_budget_bytes", lambda: 60 * GB)
    monkeypatch.setattr(mem_ceiling, "working_set_bytes", lambda: 60 * GB)
    monkeypatch.setattr(mem_ceiling, "headroom_bytes", lambda m_=None: (
        5 * GB + m.landed - (m.cache if cap else 0)))
    monkeypatch.setattr(mem_kernel, "unwired_bytes", lambda: int(
        6 * GB + m.landed - (m.cache if wired_cache else 0)))
    monkeypatch.setattr(_mem_policy, "armed_kernel_floor_bytes", lambda: 1 * GB)
    monkeypatch.setattr(_mem_policy, "_SETTLE_S", 0.0)
    monkeypatch.setattr(_mem_policy, "before_load_gate", lambda: 0)

    def yield_for_load(now=None, sleep=time.sleep):
        hook, m.on_yield = m.on_yield, None
        if hook is not None:
            hook()
        return 0.0
    monkeypatch.setattr(residency_keepalive, "yield_for_load", yield_for_load)
    monkeypatch.setattr(cm, "_dirty", False)
    return m


@pytest.mark.parametrize("when", ["never", "before", "during"])
@pytest.mark.parametrize("cap,wired", [(True, True), (False, True), (False, False)],
                         ids=["cap", "no cap, wired limit raised", "no cap"])
def test_a_load_reads_the_peer_snapshot_it_took_as_free_wherever_it_lands(
        monkeypatch, cap, wired, when):
    """A load needs 8 GB beside 5 GB free and a 4 GB peer snapshot it
    took. The snapshot's drop lands never, before the measure or inside
    it, in the load gate's keep-alive wait, and its buffers sit in MLX's
    cache until a clear. Its bytes are coming or back either way: the
    load gate and its kernel check pass in every case, with at most one
    clear."""
    import time

    from gmlx.memory.policy import LoadDeferred
    from gmlx.serve.residency_segment import _OWNER, _Take

    _, pool, _ = make_pool(64, {"/m.gguf": 1})
    m = _modeled_memory(monkeypatch, cap=cap, wired_cache=wired)

    def land():
        m.landed += 4 * GB
        m.cache += 4 * GB
        with pool._lock:
            pool._land(lambda t: True)
    with pool._deadline_scope():
        t = _Take(("host", 1), 4 * GB, _OWNER.get(), time.monotonic())
        with pool._lock:
            pool._takes = (*pool._takes, t)
        if when == "before":
            land()
        elif when == "during":
            m.on_yield = land
        try:
            pool._coming_free(lambda coming: capacity.preload_gate(
                8 * GB, "m", freeing_bytes=coming))
        except LoadDeferred as e:
            pytest.fail(f"deferred {e.short_bytes / GB:.1f} GB short")
    assert m.clears <= (0 if when == "never" else 1)


def test_the_keep_check_reads_a_landed_drop_as_unwired(monkeypatch):
    """With MLX's wired limit raised and no cap, a landed drop's buffers in
    MLX's cache read as wired: a MoE's keep check would stream the experts
    of a set that fits. Its read of the memory not wired clears them first,
    once."""
    from gmlx.memory import reclaim as cm
    from gmlx.stream import budget as bmod

    m = _modeled_memory(monkeypatch, cap=False, wired_cache=True)
    monkeypatch.setattr(bmod, "wire_keep_bytes", lambda room: 1 * GB)
    monkeypatch.setattr(bmod, "ram_bytes", lambda: 128 * GB)
    m.landed, m.cache = 4 * GB, 4 * GB
    cm.note_landed()
    check = bmod.settled_wire_check(
        lambda: bmod.check_resident_wire(8 * GB, room_bytes=0))
    assert check.fits and check.unwired_bytes == 10 * GB and m.clears == 1


@contextlib.contextmanager
def _held_table(nbytes):
    """A worker that holds a ``nbytes`` table in memory, as a resident
    model of this Mac's does, and has stepped once."""
    from gmlx.stream import table_hold as th

    model = type("Model", (), {})()
    ready, stop = threading.Event(), threading.Event()

    def run():
        th.hold(model, nbytes)
        th.at_step_boundary()
        ready.set()
        stop.wait(30)
        th.worker_exited()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert ready.wait(10)
    try:
        yield model
    finally:
        stop.set()
        t.join(10)


def test_a_segment_refused_for_room_drops_no_held_table(monkeypatch):
    """A peer's LOAD that no idle entry makes room for is refused before
    any table a model of this Mac's holds in memory is asked to drop: the
    drop is one way, and the LOAD takes nothing."""
    from gmlx.stream import table_hold as th

    monkeypatch.setattr(th, "_WAIT_S", 2.0)
    _, pool, _ = make_pool(10, {"/busy.gguf": 4})
    held = pool.acquire("/busy.gguf", None, "auto")
    with _held_table(6 * GB):
        with pytest.raises(SegmentNoRoom, match="nothing was evicted"):
            _segment(pool, "/m.gguf", 8)
        assert not any(h.asked for h in th._HOLDERS.values())
    assert resident(pool) == {"/busy.gguf"}
    pool.release(held)


def test_an_idle_segment_marked_draining_tears_down_at_once():
    """No live use holds it, so nothing would end its drain: it goes now,
    as the drains of the pool take an idle one."""
    _, pool, _ = make_pool(10, {})
    seg = _segment(pool, "/s.gguf", 4)
    pool.mark_draining(seg)
    assert seg.gone.wait(10) and not pool.entry_resident(seg)


@pytest.mark.parametrize("snapshots", [False, True])
def test_a_failed_table_drop_takes_peer_bytes_before_a_model_of_this_mac(
        monkeypatch, snapshots):
    """A held table's drop failed, and the pool is 1 GB over its budget.
    The landed peer snapshots that cover it go first; without them the
    idle segment goes, before an idle model of this Mac's that was used
    less recently, as every other room check takes them."""
    _, pool, _ = make_pool(10, {"/busy.gguf": 4, "/old.gguf": 2})
    held = pool.acquire("/busy.gguf", None, "auto")
    acquire(pool, "/old.gguf")
    seg = _segment(pool, "/s.gguf", 2)
    if snapshots:
        pool.book_snapshot(seg, 7, GB)
        pool.snapshots_changed(seg, {7: GB})
    failed = (2 if snapshots else 3) * GB
    monkeypatch.setattr(residency_pool, "_failed_table_bytes",
                        lambda e: failed if e is held else 0)
    pool._refit_tables()
    if snapshots:
        assert resident(pool) == {"/busy.gguf", "/old.gguf", "/s.gguf"}
        assert seg.snapshot_bytes == 0
    else:
        assert resident(pool) == {"/busy.gguf", "/old.gguf"}
        assert seg.gone.is_set()
    pool.release(held)


# H8 & H9: Stale forced table-stream globals do not leak into segment pricing
# or builds, and concurrent _build_segment isolates GMLX_STREAM_PLE, table hold,
# and untracked weights ownership to the segment's thread.

def test_stale_forced_table_stream_does_not_leak_into_segment_pricing_or_build(
        monkeypatch):
    from gmlx.cluster import segment as _seg
    from gmlx.load import headerscan
    from gmlx.stream import table_pread as tp
    from gmlx.stream import table_stream as ts

    seen_latched: list = []

    def fake_deferred(shards, arch, *a, **kw):
        seen_latched.append(kw.get("latched"))
        return {}

    monkeypatch.setattr(tp, "deferred_tables", fake_deferred)
    monkeypatch.setattr(
        headerscan, "scan_gguf",
        lambda path, array_limit=0: SimpleNamespace(
            kv={"general.architecture": "llama"},
            tensors=[SimpleNamespace(name="blk.2.attn_q.weight", nbytes=1000)],
        ),
    )
    ts.force_table_stream(True)
    ts.stream_tables_for_memory("/stale.gguf", True)
    try:
        # segment.held_bytes ignores stale process-global _FORCED (latched=False).
        assert _seg.held_bytes(["/stale.gguf"], _seg.Segment(2, 4, 4)) == 1000
        assert seen_latched == [False]

        # Inside _build_segment's loader, latched() and tables_for_memory() are False
        # while the process-global _FORCED outside remains True.
        inside: dict = {}

        def loader(spec):
            inside["latched"] = ts.latched()
            inside["for_memory"] = ts.tables_for_memory(spec.path)
            return SimpleNamespace(), _Layers()

        _, pool, _ = make_pool(64, {})
        spec = SegmentSpec(
            path="/stale.gguf", identity="ab" * 32, segment=Segment(2, 4, 4),
            model_type="llama", weight_bytes=GB, kv_bytes=0, loader=loader,
        )
        entry = pool.acquire("/stale.gguf", None, SEGMENT_KIND,
                             cache_key_extra=(2, 4), build_spec=spec)
        pool.release(entry)
        assert inside == {"latched": False, "for_memory": False}
        assert ts.latched() is True
    finally:
        ts.force_table_stream(False)
        ts.stream_tables_for_memory("/stale.gguf", False)


def test_build_segment_isolates_env_table_hold_and_weights_owner_per_thread(
        monkeypatch):
    import os

    from gmlx.memory import ceiling as mem_ceiling
    from gmlx.stream import table_stream as ts

    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    for name in ("_UNTRACKED_WEIGHTS", "_UNTRACKED_OWNERS"):
        monkeypatch.setattr(mem_ceiling, name, {})
    monkeypatch.setattr(mem_ceiling, "_WEIGHTS_OWNER", None)

    entered = threading.Event()
    release = threading.Event()
    inside: dict = {}

    def loader(spec):
        inside["ple"] = ts.stream_ple_env()
        inside["hold"] = ts.table_hold_allowed(spec.path)
        pd.note_untracked_weights(1234, key=("seg", spec.path))
        entered.set()
        assert release.wait(30)
        return SimpleNamespace(), _Layers()

    _, pool, _ = make_pool(64, {})
    spec = SegmentSpec(
        path="/iso.gguf", identity="cd" * 32, segment=Segment(2, 4, 4),
        model_type="llama", weight_bytes=GB, kv_bytes=0, tables="memory",
        loader=loader,
    )
    box: dict = {}

    def run():
        box["entry"] = pool.acquire("/iso.gguf", None, SEGMENT_KIND,
                                    cache_key_extra=(2, 4), build_spec=spec)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    try:
        assert entered.wait(30)
        # Concurrent threads must not observe segment env, hold, or weights owner.
        assert "GMLX_STREAM_PLE" not in os.environ
        assert ts.stream_ple_env() == ""
        assert ts.table_hold_allowed("/iso.gguf") is False
        pd.note_untracked_weights(5678, key=("other", "/enc.gguf"))
        assert ("/iso.gguf", None, SEGMENT_KIND, 2, 4) not in mem_ceiling._UNTRACKED_OWNERS.get(
            ("other", "/enc.gguf"), set())
    finally:
        release.set()
        t.join(30)
    entry = box["entry"]
    assert inside == {"ple": "memory", "hold": True}
    assert entry.cache_key in mem_ceiling._UNTRACKED_OWNERS.get(("seg", "/iso.gguf"), set())
    pool.release(entry)
    pool.evict(entry.cache_key)
    # Segment eviction forgets only segment weights, not concurrent encoder weights.
    assert ("other", "/enc.gguf") in mem_ceiling._UNTRACKED_WEIGHTS


def test_shared_segment_source_key_entries_are_counted_and_shed_together(monkeypatch):
    from gmlx.memory import reclaim as cm
    from gmlx.memory import ceiling as mem_ceiling

    for name in ("_UNTRACKED_WEIGHTS", "_UNTRACKED_OWNERS"):
        monkeypatch.setattr(mem_ceiling, name, {})
    monkeypatch.setattr(mem_ceiling, "_WEIGHTS_OWNER", None)
    _, pool, _ = make_pool(64, {})
    shared_key = ("/shared.gguf", 2, 4)

    class _FakeHost:
        def __init__(self, w):
            self.spec = SimpleNamespace(weight_bytes=w)
            self.cache_bytes = 0
            self.dropped = False
            self.stopped = False

        def stop(self):
            self.stopped = True
            self.dropped = True

    h1, h2 = _FakeHost(5 * GB), _FakeHost(5 * GB)
    s1 = pool._new_entry(("/shared.gguf", None, SEGMENT_KIND, 2, 4, "fp16"), "/shared.gguf",
                         5 * GB, None, kind=SEGMENT_KIND, segment=h1)
    s2 = pool._new_entry(("/shared.gguf", None, SEGMENT_KIND, 2, 4, "bf16"), "/shared.gguf",
                         5 * GB, None, kind=SEGMENT_KIND, segment=h2)
    pd.set_thread_untracked_weights_owner(s1.cache_key)
    try:
        pd.note_untracked_weights(5 * GB, key=shared_key)
        pd.set_thread_untracked_weights_owner(s2.cache_key)
        pd.note_untracked_weights(5 * GB, key=shared_key)
    finally:
        pd.set_thread_untracked_weights_owner(None)
    with pool._lock:
        pool._entries[s1.cache_key] = s1
        pool._entries[s2.cache_key] = s2
        pool._publish()
    try:
        # Both entries share shared_key; individually sole=0, together they free 5 GB.
        assert pool.idle_segment_bytes() == 5 * GB
        shed = cm.Shed()
        got = pool.shed_segments(5 * GB, owner=shed)
        assert got == 5 * GB
        assert shed.weights == 5 * GB
        assert s1.gone.wait(10) and s2.gone.wait(10)
        assert h1.stopped and h2.stopped
        assert pd.untracked_weight_bytes_for(shared_key) == 0
    finally:
        pd.forget_untracked_weights(s1.cache_key)
        pd.forget_untracked_weights(s2.cache_key)


def test_building_key_cleared_when_building_resets_and_during_segment_kv_bytes(
        monkeypatch):
    """Clearing _building or growing segment_kv_bytes must clear _building_key
    so an earlier cold-load key is never treated as the active build."""
    _, pool, _ = make_pool(64, {"/cold.gguf": 4})
    entry = pool.acquire("/cold.gguf", None, "auto")
    pool.release(entry)
    assert pool.evict("/cold.gguf") is True
    with pool._lock:
        assert pool._building == 0
        assert pool._building_key is None
        pool._building_key = entry.cache_key
        pool._drain_keys = {entry.cache_key: 10 * GB}
        pool._drain_held = 10 * GB

    seg_h = SimpleNamespace(spec=SimpleNamespace(weight_bytes=2 * GB, kv_bytes=1 * GB),
                            cache_bytes=0, live=0, stopped=False, stop=lambda: None)
    seg = pool._new_entry(
        ("/s.gguf", None, SEGMENT_KIND, 0, 2, "fp16"), "/s.gguf", 3 * GB, None,
        kind=SEGMENT_KIND, segment=seg_h,
    )
    with pool._lock:
        pool._entries[seg.cache_key] = seg
        pool._publish()

    seen: list[tuple[int, object, bool, int]] = []
    real_gate = pool._gate

    def spy_gate(nbytes, path):
        with pool._lock:
            seen.append((
                pool._building,
                pool._building_key,
                pool._builds(entry.cache_key),
                pool._drains_hold(),
            ))
        return real_gate(nbytes, path)

    monkeypatch.setattr(pool, "_gate", spy_gate)
    pool.segment_kv_bytes(seg, 5 * GB)
    # A2: segment_kv_bytes updates spec.kv_bytes without calling _gate.
    assert seen == []
    assert seg.segment.spec.kv_bytes == 5 * GB
    with pool._lock:
        assert pool._building == 0
        pool._building_key = None
        pool._drain_keys.pop(entry.cache_key, None)
        pool._drain_held = 0


def test_idle_segment_bytes_reads_atomic_figures_and_offers_count_bodies_tearing_cap(
        monkeypatch):
    """idle_segment_bytes reads (entries, entry_snapshots, takes) atomically
    from figures; peer_offer_bytes caps budget by local_room_bytes; and
    peer_offer_bytes, _segment_room, and local_offer_bytes all account for
    _body_bytes, _tearing, and _incoming."""
    from gmlx.cluster import placement
    from gmlx.serve.residency_types import SegmentNoRoom

    monkeypatch.setattr(
        placement, "local_room_bytes",
        lambda budget=None: 30 * GB if budget is None else min(30 * GB, budget),
    )
    _, pool, _ = make_pool(50, {})
    seg_h = SimpleNamespace(spec=SimpleNamespace(weight_bytes=2 * GB, kv_bytes=0),
                            cache_bytes=5 * GB, live=0, stopped=False, stop=lambda: None)
    seg = pool._new_entry(
        ("/s.gguf", None, SEGMENT_KIND, 0, 2, "fp16"), "/s.gguf", 2 * GB, None,
        kind=SEGMENT_KIND, segment=seg_h,
    )
    seg.snapshot_bytes = 3 * GB
    with pool._lock:
        pool._entries[seg.cache_key] = seg
        pool._publish()
    # Mutate live entry.snapshot_bytes without publishing (simulating a
    # concurrent eviction between reading takes and reading e.snapshot_bytes).
    seg.snapshot_bytes = 0
    # Published figures still holds entry_snapshots=(3 GB,) aligned with takes=().
    # Tracked weights (2 GB) + (cache 5 GB - published snapshot 3 GB) = 4 GB (not 7 GB).
    assert pool.idle_segment_bytes() == 4 * GB
    with pool._lock:
        seg.snapshot_bytes = 0
        pool._publish()

    # peer_offer_bytes caps budget (50 GB) by local_room_bytes (30 GB).
    assert pool.peer_offer_bytes() == 30 * GB
    assert pool.local_offer_bytes() == 30 * GB

    # _body_bytes, _tearing, and _incoming reduce peer_offer_bytes, local_offer_bytes,
    # and _segment_room.
    with pool._lock:
        pool._body_bytes = 4 * GB
        pool._tearing = 3 * GB
        pool._incoming = 3 * GB
    assert pool.peer_offer_bytes() == 20 * GB
    assert pool.local_offer_bytes() == 20 * GB
    with pool._lock:
        pool._budget = 30 * GB
        pool._segment_room(20 * GB, "/ok.gguf")
        with pytest.raises(SegmentNoRoom):
            pool._segment_room(21 * GB, "/too_big.gguf")


def test_segment_eviction_counts_body_tearing_and_incoming_bytes():
    """_victim_kinds and _evict_for_room for segments must include _body_bytes,
    _tearing, and _incoming in extra, matching _segment_room so an idle entry is
    actually evicted when body bytes push resident + incoming over budget."""
    _, pool, _ = make_pool(30, {"/idle.gguf": 10})
    idle = pool.acquire("/idle.gguf", None, "auto")
    pool.release(idle)
    with pool._lock:
        pool._body_bytes = 5 * GB
        extra = pool._segment_extra()
        assert extra == 5 * GB
        # 10 GB idle + 5 GB body + 20 GB incoming = 35 GB > 30 GB budget.
        # _segment_room passes by simulating eviction of /idle.gguf (5+20=25 <= 30),
        # and _evict_for_room with extra=pool._segment_extra() must actually evict it.
        pool._segment_room(20 * GB, "/seg.gguf")
        torn: list = []
        assert pool._evict_for_room(20 * GB, torn=torn, extra=extra) is True
    assert [e.model_path for e in torn] == ["/idle.gguf"]
    assert pool._in_pool(idle) is False


def test_unbudgeted_segment_room_enforces_body_bytes_and_resets_building_on_publish_error(
        monkeypatch):
    """When budget=0 and reserve=0 and drains=0, _segment_room and
    _evict_for_room still enforce local_room_bytes() when _body_bytes > 0;
    segment_kv_bytes sets _loading while growing; and _cold_load clears
    _building/_building_key/_loading if _hit('roomed') raises."""
    from gmlx.serve.residency_types import SEGMENT_KIND, SegmentNoRoom

    _, pool, _ = make_pool(0, {"/idle.gguf": 10, "/fail.gguf": 5})
    monkeypatch.setattr(
        "gmlx.cluster.placement.local_room_bytes",
        lambda budget=None: 20 * GB if budget is None else min(20 * GB, budget),
    )
    idle = pool.acquire("/idle.gguf", None, "auto")
    pool.release(idle)
    with pool._lock:
        pool._body_bytes = 6 * GB
        extra = pool._segment_extra()
        # 10 GB idle + 6 GB body + 15 GB incoming > 20 GB local_room_bytes,
        # but 6 GB body + 15 GB incoming = 21 GB > 20 GB even after evicting idle.
        with pytest.raises(SegmentNoRoom):
            pool._segment_room(15 * GB, "/seg.gguf")
        # 14 GB incoming fits after evicting 10 GB idle (6 + 14 = 20 GB).
        pool._segment_room(14 * GB, "/seg.gguf")
        torn: list = []
        assert pool._evict_for_room(14 * GB, torn=torn, extra=extra) is True
    assert [e.model_path for e in torn] == ["/idle.gguf"]
    with pool._lock:
        pool._body_bytes = 0

    # segment_kv_bytes populates _loading while growing and clears it after.
    spec, _ = _spec("/seg.gguf", 4.0, 2.0)
    e_seg = pool.acquire("/seg.gguf", None, SEGMENT_KIND,
                         cache_key_extra=(2, 4), build_spec=spec,
                         attaching=True)
    assert e_seg.attaching == 1
    with pool.segment_attaching(e_seg, acquired=True):
        assert e_seg.attaching == 1
    assert e_seg.attaching == 0
    seen_loading: list = []
    orig_gate = pool._gate

    def spy_gate(delta, path):
        seen_loading.append(pool._loading)
        return orig_gate(delta, path)

    monkeypatch.setattr(pool, "_gate", spy_gate)
    pool.segment_kv_bytes(e_seg, 5 * GB)
    # A2: segment_kv_bytes updates spec.kv_bytes without calling _gate.
    assert seen_loading == []
    assert e_seg.segment.spec.kv_bytes == 5 * GB
    assert pool._loading is None
    assert pool.figures.building == 0
    pool.release(e_seg)
    pool.unload_segment(e_seg)

    # _cold_load clears _building/_building_key/_loading if _hit('roomed') raises.
    def boom_hit(name):
        if name == "roomed":
            raise RuntimeError("roomed boom")

    monkeypatch.setattr(pool, "_hit", boom_hit)
    with pytest.raises(RuntimeError, match="roomed boom"):
        pool.acquire("/fail.gguf", None, "auto")
    assert pool._building == 0
    assert pool._building_key is None
    assert pool._loading is None


