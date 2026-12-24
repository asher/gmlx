"""A load of this Mac's own that needs the room of segments other Macs
placed here while their links hold live request caches: it drains them,
least recently used first, and waits for their teardowns with no lock
held, each the moment its last live cache goes. An acquire for a draining
entry's key waits for its teardown and builds fresh; the split entry a
coordinator drains stands in here as a chat entry. CPU only: the segments
run real KV caches from a stand-in model on their own threads, and the
chat models are the fake stock loads of the pool tests."""
from __future__ import annotations

from gmlx.memory import policy as _mem_policy
import threading
from types import SimpleNamespace

import pytest

from gmlx.cluster.protocol import Op
from gmlx.serve import residency_pool
from gmlx.serve.capacity import LoadDeferred
from gmlx.serve.residency import SEGMENT_KIND, SegmentNoRoom
from test_residency import GB, acquire, make_pool, resident
from test_residency_segment import _op, _segment, _spec

pytestmark = pytest.mark.host_gb(64)

# A guard on every wait: a drain ends when the live caches do.
WAIT_S = 60


def _busy(pool, path, gb):
    """A segment whose link holds one live request cache."""
    seg = _segment(pool, path, gb)
    live = _op(seg, Op.CACHE_MAKE)["handle"]
    assert seg.busy == 1
    return seg, live


def _in_thread(fn, threads=None):
    """Run ``fn`` on a thread, which it adds to ``threads`` first; its
    result or its error lands in the box."""
    box: dict = {}

    def run():
        if threads is not None:
            threads.append(threading.current_thread())
        try:
            box["out"] = fn()
        except BaseException as e:  # noqa: BLE001 - to the test
            box["error"] = e
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, box


def _on(pool, name):
    """An event the pool's seam sets at ``name``."""
    ev = threading.Event()
    pool._seam = lambda n: ev.set() if n == name else None
    return ev


def _same_price(monkeypatch):
    """A streamed load priced at its file, as a resident one is here."""
    monkeypatch.setattr(residency_pool, "_streaming_footprint",
                        lambda path, file_bytes, env=None, held_bytes=0: file_bytes)


def test_a_load_drains_the_least_recently_used_busy_segments_it_needs():
    """Each segment goes the moment its last live cache does, whether or
    not the load still waits, under the build lock as every teardown does;
    the load lands once the last one has gone."""
    _, pool, _ = make_pool(10, {"/new.gguf": 5})
    pool.drain_wait_s = WAIT_S
    a, live_a = _busy(pool, "/a.gguf", 3)
    b, live_b = _busy(pool, "/b.gguf", 3)
    c, live_c = _busy(pool, "/c.gguf", 3)
    _op(a, Op.CACHE_FREE, [live_a])          # a's last use is now the latest
    live_a = _op(a, Op.CACHE_MAKE)["handle"]
    marked = threading.Event()
    locked = []

    def seam(name):
        if name == "draining":
            marked.set()
        elif name == "teardown":
            locked.append(pool._build_lock.locked())
    pool._seam = seam
    t, box = _in_thread(lambda: pool.acquire("/new.gguf", None, "auto"))
    assert marked.wait(WAIT_S)
    assert (a.draining, b.draining, c.draining) == (False, True, True)
    _op(b, Op.CACHE_FREE, [live_b])
    assert b.gone.wait(WAIT_S) and t.is_alive() and not c.gone.is_set()
    _op(c, Op.CACHE_FREE, [live_c])
    t.join(WAIT_S)
    assert not t.is_alive() and "out" in box
    assert resident(pool) == {"/a.gguf", "/new.gguf"} and not a.draining
    assert pool.stats()["resident_bytes"] == 8 * GB and locked == [True, True]
    pool.release(box["out"])


def test_busy_segments_that_cannot_make_the_room_are_not_drained(caplog):
    """A busy model of this Mac's holds the rest: the load goes over the
    budget at once, as it does today, and the segment keeps its rows."""
    _, pool, _ = make_pool(10, {"/busy.gguf": 6, "/new.gguf": 5})
    pool.drain_wait_s = 0
    held = pool.acquire("/busy.gguf", None, "auto")
    seg, _live = _busy(pool, "/s.gguf", 3)
    entry = pool.acquire("/new.gguf", None, "auto")
    assert not seg.draining and not seg.gone.is_set()
    assert resident(pool) == {"/busy.gguf", "/s.gguf", "/new.gguf"}
    assert "will exceed" in caplog.text
    pool.release(entry)
    pool.release(held)


@pytest.mark.parametrize("bound", ["budget", "count", "streamed"])
def test_drain_and_eviction_agree_on_fit(bound, monkeypatch, caplog):
    """The drain counts room as the eviction takes it: a load an idle
    model makes room for drains nothing, and one only the busy segment
    can make room for fits once it goes, with no overcommit and no retry
    503."""
    _same_price(monkeypatch)
    sizes = {"/busy.gguf": 4, "/idle.gguf": 2, "/n1.gguf": 3, "/n2.gguf": 3}
    if bound == "count":
        _, pool, _ = make_pool(0, sizes, max_models=3)
    else:
        _, pool, _ = make_pool(10, sizes)
    pool.drain_wait_s = WAIT_S
    spec = SimpleNamespace(stream="experts") if bound == "streamed" else None
    busy = pool.acquire("/busy.gguf", None, "auto")
    seg, live = _busy(pool, "/s.gguf", 3)
    acquire(pool, "/idle.gguf")
    n1 = pool.acquire("/n1.gguf", None, "auto", build_spec=spec)
    assert not seg.draining
    assert resident(pool) == {"/busy.gguf", "/s.gguf", "/n1.gguf"}
    marked = _on(pool, "draining")
    t, box = _in_thread(lambda: pool.acquire("/n2.gguf", None, "auto", build_spec=spec))
    assert marked.wait(WAIT_S) and seg.draining
    _op(seg, Op.CACHE_FREE, [live])
    t.join(WAIT_S)
    assert not t.is_alive() and "error" not in box
    assert resident(pool) == {"/busy.gguf", "/n1.gguf", "/n2.gguf"}
    assert "will exceed" not in caplog.text
    for e in (busy, n1, box["out"]):
        pool.release(e)


@pytest.mark.parametrize("streamed", [False, True])
def test_a_load_over_the_budget_on_its_own_drains_and_then_loads_alone(
        streamed, monkeypatch, caplog):
    """A load over the budget on its own loads alone in an empty pool
    today. Beside a busy segment it drains it, as the eviction then
    empties the pool for it, and loads alone once it goes: no overcommit
    and no retry 503."""
    _same_price(monkeypatch)
    _, pool, _ = make_pool(10, {"/big.gguf": 12})
    pool.drain_wait_s = WAIT_S
    seg, live = _busy(pool, "/s.gguf", 3)
    spec = SimpleNamespace(stream="experts") if streamed else None
    marked = _on(pool, "draining")
    t, box = _in_thread(lambda: pool.acquire("/big.gguf", None, "auto", build_spec=spec))
    assert marked.wait(WAIT_S) and seg.draining
    _op(seg, Op.CACHE_FREE, [live])
    t.join(WAIT_S)
    assert not t.is_alive() and "error" not in box
    assert resident(pool) == {"/big.gguf"} and "will exceed" not in caplog.text
    pool.release(box["out"])


@pytest.mark.parametrize("streamed", [False, True])
def test_past_the_drain_wait_a_load_gets_todays_answer_and_a_retry_finds_the_room(
        streamed, monkeypatch, caplog):
    """A streamed load gets the retry 503 and a resident one goes over the
    budget. The segment keeps draining: a load of its range is refused,
    and it goes with its last live cache."""
    _same_price(monkeypatch)
    _, pool, teardowns = make_pool(10, {"/new.gguf": 6})
    pool.drain_wait_s = 0
    seg, live = _busy(pool, "/s.gguf", 6)
    spec = SimpleNamespace(stream="experts") if streamed else None
    if streamed:
        with pytest.raises(LoadDeferred, match="Retry when a slot frees"):
            pool.acquire("/new.gguf", None, "auto", build_spec=spec)
        assert resident(pool) == {"/s.gguf"}
    else:
        pool.release(pool.acquire("/new.gguf", None, "auto"))
        assert resident(pool) == {"/s.gguf", "/new.gguf"} and "will exceed" in caplog.text
    assert "still draining" in caplog.text
    assert seg.draining and not seg.gone.is_set()
    assert pool._drain_held == 0          # the load let its room go
    load, _ = _spec("/s.gguf", 6)
    with pytest.raises(SegmentNoRoom, match="draining for a load of its own"):
        pool.acquire("/s.gguf", None, SEGMENT_KIND, cache_key_extra=(2, 4), build_spec=load)
    _op(seg, Op.CACHE_FREE, [live])
    assert seg.gone.wait(WAIT_S)
    pool.release(pool.acquire("/new.gguf", None, "auto", build_spec=spec))
    assert resident(pool) == {"/new.gguf"} and teardowns == []
    assert pool.stats()["resident_bytes"] == 6 * GB


def test_the_room_a_drain_frees_stays_its_loads_against_a_peers_load(caplog):
    """A load drains two busy segments. Between the two teardowns a peer's
    LOAD asks for the room the first one freed: the drain holds it for the
    waiting load, so the peer's load is refused and re-plans, and the load
    lands within the budget. Once it is in, the room it held is anyone's."""
    _, pool, _ = make_pool(10, {"/new.gguf": 7})
    pool.drain_wait_s = WAIT_S
    a, live_a = _busy(pool, "/a.gguf", 4)
    b, live_b = _busy(pool, "/b.gguf", 4)
    marked = _on(pool, "draining")
    t, box = _in_thread(lambda: pool.acquire("/new.gguf", None, "auto"))
    assert marked.wait(WAIT_S) and a.draining and b.draining
    _op(a, Op.CACHE_FREE, [live_a])
    assert a.gone.wait(WAIT_S) and t.is_alive()
    with pytest.raises(SegmentNoRoom, match="nothing was evicted"):
        _segment(pool, "/c.gguf", 4)
    _op(b, Op.CACHE_FREE, [live_b])
    t.join(WAIT_S)
    assert not t.is_alive() and "error" not in box
    assert resident(pool) == {"/new.gguf"} and "will exceed" not in caplog.text
    pool.release(box["out"])
    _segment(pool, "/d.gguf", 3)
    assert resident(pool) == {"/new.gguf", "/d.gguf"}


def test_a_load_that_fails_after_its_drain_lets_the_room_go(monkeypatch):
    """The load drains a segment, then fails before its eviction, here at
    the worker reservation: the room its drain held is anyone's again,
    and a peer's load takes it."""
    _, pool, _ = make_pool(10, {"/new.gguf": 6})
    pool.drain_wait_s = WAIT_S
    seg, live = _busy(pool, "/s.gguf", 6)
    real = pool._worker_for

    def worker_for(*a, **k):
        if "teardown" in k:
            return real(*a, **k)
        raise RuntimeError("no worker")
    monkeypatch.setattr(pool, "_worker_for", worker_for)
    marked = _on(pool, "draining")
    t, box = _in_thread(lambda: pool.acquire("/new.gguf", None, "auto"))
    assert marked.wait(WAIT_S) and seg.draining
    _op(seg, Op.CACHE_FREE, [live])
    t.join(WAIT_S)
    assert not t.is_alive() and isinstance(box.get("error"), RuntimeError)
    assert seg.gone.is_set() and pool._drain_held == 0
    monkeypatch.setattr(pool, "_worker_for", real)
    _segment(pool, "/peer.gguf", 6)
    assert resident(pool) == {"/peer.gguf"}


def test_past_its_deadline_a_load_the_measure_defers_answers_and_they_keep_draining(
        monkeypatch):
    """The budget has room for the load, but the measured room is 3 GB
    short, which busy segments other Macs placed here hold. Measured room
    is room: the least recently used ones that cover the shortfall drain.
    Past the load's deadline, here at once, it answers the retryable
    deferral with no room held, and its retry loads once they are gone.
    The segment it does not need keeps serving."""
    from gmlx.serve import capacity

    _, pool, _ = make_pool(64, {"/new.gguf": 8})
    pool.drain_wait_s = 0
    segs = [_busy(pool, f"/{n}.gguf", 2) for n in "abc"]

    def gate(nbytes, model_id, **kw):
        free = nbytes - 3 * GB + sum(2 * GB for s, _ in segs if s.gone.is_set())
        if nbytes > free:
            capacity._defer(f"{model_id} does not fit the measured room",
                            short=nbytes - free)
    monkeypatch.setattr(_mem_policy, "preload_gate", gate)
    with pytest.raises(LoadDeferred, match="the measured room"):
        pool.acquire("/new.gguf", None, "auto")
    assert [s.draining for s, _ in segs] == [True, True, False]
    assert pool._drain_held == 0
    for seg, live in segs[:2]:
        _op(seg, Op.CACHE_FREE, [live])
    for h in threading.enumerate():
        if h.name == "gmlx-segment-drained":
            h.join(WAIT_S)
    assert resident(pool) == {"/c.gguf"}
    pool.release(pool.acquire("/new.gguf", None, "auto"))
    assert resident(pool) == {"/c.gguf", "/new.gguf"}
    seg, live = segs[2]
    _op(seg, Op.CACHE_FREE, [live])


def test_a_load_the_measure_defers_counts_the_segments_draining_already_first(
        monkeypatch):
    """The segment used last drains already, for a split whose follower
    gives it up, and its bytes cover the load's shortfall: the load marks
    no other, though the other is the least recently used."""
    from gmlx.serve import capacity

    _, pool, _ = make_pool(64, {"/new.gguf": 8})
    pool.drain_wait_s = 0
    segs = [_busy(pool, f"/{n}.gguf", 2) for n in "ab"]
    pool.mark_draining(segs[1][0])

    def gate(nbytes, model_id, **kw):
        capacity._defer(f"{model_id} does not fit the measured room",
                        short=2 * GB)
    monkeypatch.setattr(_mem_policy, "preload_gate", gate)
    with pytest.raises(LoadDeferred, match="the measured room"):
        pool.acquire("/new.gguf", None, "auto")
    assert [s.draining for s, _ in segs] == [False, True]
    for seg, live in segs:
        _op(seg, Op.CACHE_FREE, [live])


def test_a_load_the_measure_defers_waits_for_its_drain_and_holds_the_room(
        monkeypatch):
    """The measured room is 4 GB short, which a busy segment holds. The
    load drains it and waits with no lock held, its room held for it as a
    budget drain holds it, and loads once the segment's last live cache
    goes: no retry answer."""
    from gmlx.serve import capacity

    _, pool, _ = make_pool(64, {"/new.gguf": 8})
    pool.drain_wait_s = WAIT_S
    seg, live = _busy(pool, "/s.gguf", 4)

    def gate(nbytes, model_id, **kw):
        if not seg.gone.is_set():
            capacity._defer(f"{model_id} does not fit the measured room",
                            short=4 * GB)
    monkeypatch.setattr(_mem_policy, "preload_gate", gate)
    waiting = _on(pool, "drain-wait")
    t, box = _in_thread(lambda: pool.acquire("/new.gguf", None, "auto"))
    assert waiting.wait(WAIT_S) and seg.draining
    assert pool._drain_held == 8 * GB
    assert not pool._build_lock.locked()
    _op(seg, Op.CACHE_FREE, [live])
    t.join(WAIT_S)
    assert not t.is_alive() and "out" in box, box.get("error")
    assert resident(pool) == {"/new.gguf"} and pool._drain_held == 0
    pool.release(box["out"])


@pytest.mark.parametrize("busy", [True, False])
def test_a_load_short_of_the_measured_room_takes_an_idle_segment_before_a_busy_one(
        monkeypatch, busy):
    """The measured room is 3 GB short, after the budget passed. An idle
    segment other Macs placed here covers it: it is torn down at once and
    the load lands, while a busy one used less recently keeps serving.
    With only the idle one the load takes it too, rather than defer on
    every retry while the peer keeps its split linked."""
    from gmlx.serve import capacity

    _, pool, _ = make_pool(64, {"/new.gguf": 8})
    pool.drain_wait_s = 10
    used = _busy(pool, "/busy.gguf", 4) if busy else None
    idle = _segment(pool, "/idle.gguf", 4)

    def gate(nbytes, model_id, **kw):
        if not idle.gone.is_set():
            capacity._defer(f"{model_id} does not fit the measured room",
                            short=3 * GB)
    monkeypatch.setattr(_mem_policy, "preload_gate", gate)
    entry = pool.acquire("/new.gguf", None, "auto")
    assert idle.gone.is_set() and not pool.entry_resident(idle)
    assert resident(pool) == {"/new.gguf"} | ({"/busy.gguf"} if busy else set())
    assert pool._drain_held == 0
    pool.release(entry)
    if used is not None:
        seg, live = used
        assert not seg.draining and not seg.gone.is_set()
        _op(seg, Op.CACHE_FREE, [live])


def test_two_requests_for_one_cold_model_hold_its_room_once():
    """Two requests for one unloaded model drain the same busy segment and
    both wait for it. A peer's LOAD and snapshot read the room the drains
    hold: it counts the model once, and not at all once its build counts
    it. One load serves both."""
    _, pool, _ = make_pool(10, {"/new.gguf": 6})
    pool.drain_wait_s = WAIT_S
    seg, live = _busy(pool, "/s.gguf", 6)
    seen: list = []
    built: list = []
    both = threading.Event()
    guard = threading.Lock()

    def seam(name):
        if name == "draining":
            with guard:
                seen.append(pool._drain_held)
                if len(seen) == 2:
                    both.set()
        elif name == "roomed":
            # The request whose drain wait has not ended yet may still
            # hold: the room read leaves it out.
            with pool._lock:
                built.append(pool._drains_hold())
    pool._seam = seam
    t1, b1 = _in_thread(lambda: pool.acquire("/new.gguf", None, "auto"))
    t2, b2 = _in_thread(lambda: pool.acquire("/new.gguf", None, "auto"))
    assert both.wait(WAIT_S), (b1, b2)
    assert seen == [6 * GB, 6 * GB] and seg.draining
    _op(seg, Op.CACHE_FREE, [live])
    for t in (t1, t2):
        t.join(WAIT_S)
        assert not t.is_alive()
    assert "out" in b1 and "out" in b2, (b1.get("error"), b2.get("error"))
    assert b1["out"] is b2["out"] and built == [0]
    assert resident(pool) == {"/new.gguf"} and pool._drain_held == 0
    pool.release(b1["out"])
    pool.release(b2["out"])


def test_a_drain_hold_of_a_model_resident_now_counts_no_room():
    """A request holds a cold model's room while it waits for a drain;
    another request's load of that model lands first. Until the first
    request's wait ends, the room its hold names is the entry's footprint,
    counted once; another model's hold still counts."""
    _, pool, _ = make_pool(10, {"/new.gguf": 6})
    entry = pool.acquire("/new.gguf", None, "auto")
    with pool._lock:
        pool._drain_keys = {entry.cache_key: 6 * GB, "other": 1 * GB}
        pool._drain_held += 7 * GB
        try:
            assert pool._drains_hold() == 1 * GB
        finally:
            pool._drain_done(6 * GB, entry.cache_key)
            pool._drain_done(1 * GB, "other")
    assert pool._drain_held == 0
    pool.release(entry)


@pytest.mark.parametrize("step", ["experts", "tables"])
@pytest.mark.parametrize("case", ["drained", "past the deadline", "no cluster"])
def test_a_mode_check_short_by_busy_segments_drains_them_and_keeps_all_in_memory(
        step, case, monkeypatch):
    """A plain MoE build whose memory check would stream its experts, or
    read its tables from the file, because a busy segment holds the room:
    it drains the segment, waits and loads with all of it in memory. Past
    the load's deadline it takes today's mode, which never comes back for
    the room, so it marks no segment; with no segment there it takes
    today's mode."""
    from gmlx.serve import capacity
    from gmlx.stream import budget, table_stream

    class _Mode(Exception):
        pass

    def experts(path, reason=""):
        """The experts' latch: set with a reason raises, a clear passes."""
        if reason:
            raise _Mode(step)

    def tables(path, on=True):
        """The tables' latch: set raises, a clear passes."""
        if on:
            raise _Mode(step)
    _, pool, _ = make_pool(64, {"/new.gguf": 8})
    pool.drain_wait_s = 0 if case == "past the deadline" else WAIT_S
    seg, live = (None, None) if case == "no cluster" else _busy(pool, "/s.gguf", 4)

    def short() -> bool:
        return seg is None or not seg.gone.is_set()
    if step == "experts":
        def keep_check(model_path, env=None, build_spec=None, settle=True):
            if not short():
                return budget.WireCheck(8 * GB, 20 * GB, 0, None), None, 0
            return (budget.WireCheck(8 * GB, 20 * GB, 0, None, reason="unwired",
                                     settle_bytes=23 * GB), None, 0)
        monkeypatch.setattr(pool, "_keep_check", keep_check)
        monkeypatch.setattr(table_stream, "stream_experts_for_memory", experts)
        monkeypatch.setattr(_mem_policy, "preload_gate", lambda *a, **k: None)
    else:
        monkeypatch.setattr(pool, "_keep_check", lambda *a, **k: None)
        monkeypatch.setattr(capacity, "streamed_table_bytes", lambda p: 3 * GB)
        monkeypatch.setattr(capacity, "deferred_table_bytes",
                            lambda p, budget=None, env=None: 0)
        monkeypatch.setattr(table_stream, "stream_tables_for_memory", tables)

        def gate(nbytes, model_id, **kw):
            room = 6 * GB if short() else 10 * GB
            if nbytes > room:
                capacity._defer(f"{model_id} does not fit the measured room",
                                short=nbytes - room)
        monkeypatch.setattr(_mem_policy, "preload_gate", gate)
    waiting = _on(pool, "drain-wait")
    t, box = _in_thread(lambda: pool.acquire("/new.gguf", None, "auto"))
    if case == "drained":
        assert waiting.wait(WAIT_S) and seg.draining
        _op(seg, Op.CACHE_FREE, [live])
    t.join(WAIT_S)
    assert not t.is_alive() and pool._drain_held == 0
    if case == "drained":
        assert "out" in box, box.get("error")
        assert resident(pool) == {"/new.gguf"}
        pool.release(box["out"])
        return
    assert isinstance(box.get("error"), _Mode) and not waiting.is_set()
    if seg is not None:
        assert not seg.draining
        _op(seg, Op.CACHE_FREE, [live])


@pytest.mark.parametrize("path", ["unload", "eviction"])
def test_every_teardown_of_a_draining_segment_wakes_the_waiters(path):
    """A turn that waits for a draining segment's room wakes on the pool's
    releases. Its teardown counts as one whichever path takes it: the last
    link's UNLOAD, or a load's eviction, as well as its last live cache."""
    _, pool, _ = make_pool(10, {"/new.gguf": 8})
    seg = _segment(pool, "/s.gguf", 4)
    with pool._lock:
        # Idle and draining: its own teardown waits behind a build.
        seg.draining = True
    seen = pool._releases
    if path == "unload":
        assert pool.unload_segment(seg)
    else:
        entry = pool.acquire("/new.gguf", None, "auto")
    assert seg.gone.is_set() and pool._releases > seen
    if path == "eviction":
        pool.release(entry)


def test_a_segment_load_or_a_gate_question_the_measure_defers_drains_nothing(
        monkeypatch):
    """The same shortfall for a segment's own load, which never drains
    another, and for the plain build's gate question, which loads nothing:
    each is refused and every busy segment keeps serving."""
    from gmlx.serve import capacity

    _, pool, _ = make_pool(64, {"/new.gguf": 8})
    segs = [_busy(pool, f"/{n}.gguf", 2) for n in "ab"]

    def gate(nbytes, model_id, **kw):
        capacity._defer(f"{model_id} does not fit the measured room",
                        short=3 * GB)
    monkeypatch.setattr(_mem_policy, "preload_gate", gate)
    with pytest.raises(SegmentNoRoom, match="the measured room"):
        _segment(pool, "/d.gguf", 2)
    assert not pool._gate_fits(8 * GB, "/new.gguf")
    assert [s.draining for s, _ in segs] == [False, False]
    for seg, live in segs:
        _op(seg, Op.CACHE_FREE, [live])


def test_a_drain_wait_that_raises_lets_the_room_go():
    """The load's wait for the segment it drains raises, here at its seam,
    before the load holds the room: the drain lets it go itself, and a
    peer's load takes it once the segment is gone."""
    _, pool, _ = make_pool(10, {"/new.gguf": 6})
    pool.drain_wait_s = WAIT_S
    seg, live = _busy(pool, "/s.gguf", 6)

    def seam(name):
        if name == "draining":
            raise RuntimeError("interrupted")
    pool._seam = seam
    with pytest.raises(RuntimeError, match="interrupted"):
        pool.acquire("/new.gguf", None, "auto")
    assert seg.draining and pool._drain_held == 0
    pool._seam = None
    _op(seg, Op.CACHE_FREE, [live])
    for h in threading.enumerate():
        if h.name == "gmlx-segment-drained":
            h.join(WAIT_S)
    assert seg.gone.is_set()
    _segment(pool, "/peer.gguf", 6)
    assert resident(pool) == {"/peer.gguf"}


def test_a_segment_drained_while_its_load_holds_it_goes_at_the_release():
    """A LOAD's acquire holds the segment until the link has it; a drain
    meanwhile takes it at that release."""
    _, pool, _ = make_pool(10, {"/new.gguf": 6})
    pool.drain_wait_s = WAIT_S
    spec, _ = _spec("/s.gguf", 6)
    seg = pool.acquire("/s.gguf", None, SEGMENT_KIND, cache_key_extra=(2, 4), build_spec=spec)
    marked = _on(pool, "draining")
    t, box = _in_thread(lambda: pool.acquire("/new.gguf", None, "auto"))
    assert marked.wait(WAIT_S) and seg.draining
    pool.release(seg)
    t.join(WAIT_S)
    assert not t.is_alive() and seg.gone.is_set() and resident(pool) == {"/new.gguf"}
    pool.release(box["out"])


def test_a_drained_segment_whose_teardown_raises_logs_its_traceback_once(monkeypatch,
                                                                         caplog):
    from gmlx.cluster.host import SegmentHost

    _, pool, _ = make_pool(10, {"/new.gguf": 6})
    pool.drain_wait_s = WAIT_S
    seg, live = _busy(pool, "/s.gguf", 6)
    hooked: list = []
    monkeypatch.setattr(threading, "excepthook", hooked.append)
    real = SegmentHost.stop

    def stop(self):
        real(self)
        raise RuntimeError("stop failed")
    monkeypatch.setattr(SegmentHost, "stop", stop)
    marked = _on(pool, "draining")
    t, box = _in_thread(lambda: pool.acquire("/new.gguf", None, "auto"))
    assert marked.wait(WAIT_S)
    _op(seg, Op.CACHE_FREE, [live])
    t.join(WAIT_S)
    for h in threading.enumerate():
        if h.name == "gmlx-segment-drained":
            h.join(WAIT_S)
    assert not t.is_alive() and seg.gone.is_set() and hooked == []
    assert len([r for r in caplog.records if r.exc_info]) == 1
    assert "the drained segment of s.gguf did not tear down: stop failed" in caplog.text
    pool.release(box["out"])


def _locks(pool):
    """What the calling thread holds: the build lock (anyone's), and the
    pool lock."""
    return pool._build_lock.locked(), pool._lock._is_owned()


def _warm_acquire(pool, path):
    """An acquire made the way the warm makes it: it holds nothing, so it
    waits out a drain itself and builds fresh."""
    from gmlx.serve.residency_types import _Drained, drained_raises

    token = drained_raises.set(True)
    try:
        while True:
            try:
                return pool.acquire(path, None, "auto")
            except _Drained as d:
                d.gone.wait()
    finally:
        drained_raises.reset(token)


def test_the_warm_meets_a_draining_entry_with_no_lock_and_builds_fresh():
    """The split entry a coordinator drains: the warm for its model meets
    it at the fast lookup with no lock held, loads no second copy while it
    waits, and builds fresh once the teardown ends. Another model loads
    during the drain."""
    _, pool, teardowns = make_pool(64, {"/split.gguf": 8, "/other.gguf": 4})
    old = pool.acquire("/split.gguf", None, "auto")       # a live request
    pool.mark_draining(old)
    seen = []
    drained = threading.Event()

    def seam(name):
        if name == "drained":
            seen.append(_locks(pool))
            drained.set()
    pool._seam = seam
    t, box = _in_thread(lambda: _warm_acquire(pool, "/split.gguf"))
    assert drained.wait(WAIT_S) and seen == [(False, False)]
    acquire(pool, "/other.gguf")
    assert t.is_alive() and pool._building == 0
    assert [e for e in pool._entries.values() if e.model_path == "/split.gguf"] == [old]
    assert not pool.retire_draining(old)         # its request is live
    pool.release(old)
    assert pool.retire_draining(old)
    t.join(WAIT_S)
    assert not t.is_alive() and box["out"] is not old and old.gone.is_set()
    assert teardowns == ["/split.gguf"] and resident(pool) == {"/split.gguf", "/other.gguf"}
    pool.release(box["out"])


class _Watched:
    """The build lock, with a hook at each enter and exit."""

    def __init__(self, lock, on_enter, on_exit):
        self._l, self._enter, self._exit = lock, on_enter, on_exit

    def __enter__(self):
        self._enter()
        self._l.acquire()
        return self

    def __exit__(self, *exc):
        try:
            self._exit()
        finally:
            self._l.release()

    def locked(self):
        return self._l.locked()

    def acquire(self, *a, **kw):
        return self._l.acquire(*a, **kw)

    def release(self):
        self._l.release()


@pytest.mark.parametrize("caller", ["warm", "resolve"])
def test_a_draining_entry_met_under_the_build_lock_leaves_it_first(caller):
    """A caller that missed the fast lookup queues on the build lock
    behind the build of its model, which drains as it lands. It meets the
    drain with no lock held: the warm waits for the teardown and builds
    fresh, and any other resolve is the retryable refusal at once."""
    from gmlx.serve.capacity import DrainDeferred

    _, pool, teardowns = make_pool(64, {"/split.gguf": 8})
    key = ("/split.gguf", None, "auto")
    roomed, go, at_lock, drained = (threading.Event() for _ in range(4))
    first: list = []
    second: list = []
    seen = []

    def on_enter():
        if threading.current_thread() in second:
            at_lock.set()

    def on_exit():
        if threading.current_thread() in first and not pool._entries[key].draining:
            pool.mark_draining(pool._entries[key])
    pool._build_lock = _Watched(pool._build_lock, on_enter, on_exit)

    def seam(name):
        if name == "roomed" and threading.current_thread() in first and not roomed.is_set():
            roomed.set()
            go.wait(WAIT_S)
        elif name == "drained":
            seen.append(_locks(pool))
            drained.set()
    pool._seam = seam
    t1, box1 = _in_thread(lambda: pool.acquire("/split.gguf", None, "auto"), first)
    assert roomed.wait(WAIT_S)
    second_acquire = ((lambda: _warm_acquire(pool, "/split.gguf")) if caller == "warm"
                      else (lambda: pool.acquire("/split.gguf", None, "auto")))
    t2, box2 = _in_thread(second_acquire, second)
    assert at_lock.wait(WAIT_S)
    go.set()
    t1.join(WAIT_S)
    assert drained.wait(WAIT_S) and seen == [(False, False)]
    old = box1["out"]
    if caller == "resolve":
        t2.join(WAIT_S)
        assert not t2.is_alive() and isinstance(box2.get("error"), DrainDeferred)
        assert old.busy == 1
        pool.release(old)
        assert pool.retire_draining(old) and teardowns == ["/split.gguf"]
        return
    assert old.draining and t2.is_alive()
    pool.release(old)
    assert pool.retire_draining(old)
    t2.join(WAIT_S)
    assert not t2.is_alive() and box2["out"] is not old and teardowns == ["/split.gguf"]
    pool.release(box2["out"])


@pytest.mark.parametrize("where", ["event loop", "worker thread"])
def test_a_resolve_that_meets_a_draining_entry_is_refused_and_never_waits(where):
    """A resolve that waited for the teardown would freeze the server on
    the event loop, and on a worker thread a warmed route's resolve holds
    the warm's hold, which the teardown waits for: either way it gets the
    retryable refusal at once. A caller that waits itself gets the
    teardown to wait on. None takes a hold."""
    import asyncio

    from gmlx.serve.capacity import DrainDeferred
    from gmlx.serve.residency_types import _Drained, drained_raises

    _, pool, _ = make_pool(64, {"/split.gguf": 8})
    old = pool.acquire("/split.gguf", None, "auto")
    pool.mark_draining(old)

    async def on_loop():
        return pool.acquire("/split.gguf", None, "auto")
    t, box = _in_thread(
        (lambda: asyncio.run(on_loop())) if where == "event loop"
        else (lambda: pool.acquire("/split.gguf", None, "auto")))
    t.join(WAIT_S)
    alive = t.is_alive()
    token = drained_raises.set(True)
    try:
        with pytest.raises(_Drained) as ei:
            pool.acquire("/split.gguf", None, "auto")
    finally:
        drained_raises.reset(token)
    busy = old.busy
    pool.release(old)
    assert pool.retire_draining(old)
    assert not alive and isinstance(box.get("error"), DrainDeferred)
    assert ei.value.gone is old.gone and busy == 1


def test_a_teardown_that_raises_still_restarts_the_waiting_warm(monkeypatch):
    _, pool, _ = make_pool(64, {"/split.gguf": 8})
    old = pool.acquire("/split.gguf", None, "auto")
    pool.mark_draining(old)
    drained = _on(pool, "drained")
    t, box = _in_thread(lambda: _warm_acquire(pool, "/split.gguf"))
    assert drained.wait(WAIT_S)
    pool.release(old)

    def boom(entry):
        raise RuntimeError("teardown failed")
    monkeypatch.setattr(pool, "_teardown_chat", boom)
    with pytest.raises(RuntimeError, match="teardown failed"):
        pool.retire_draining(old)
    t.join(WAIT_S)
    assert not t.is_alive() and box["out"] is not old and old.gone.is_set()
    pool.release(box["out"])


def test_a_load_that_starts_again_drains_for_the_budget_again(monkeypatch):
    """A streamed load fits the budget beside two busy segments, but its
    measure is short by the older one, which it drains and waits for.
    Meanwhile a model of this Mac's own loads and stays busy, so once the
    segment is gone the load's budget needs the other one's room too. Its
    next attempt drains that one as well and waits again, under the same
    deadline and the same held room, and then loads: no deferral."""
    from gmlx.serve import capacity

    _, pool, _ = make_pool(10, {"/new.gguf": 6, "/m.gguf": 4})
    pool.drain_wait_s = WAIT_S
    a, a_live = _busy(pool, "/a.gguf", 2)
    c, c_live = _busy(pool, "/c.gguf", 2)

    def gate(nbytes, model_id, **kw):
        if model_id.endswith("new.gguf") and not a.gone.is_set():
            capacity._defer(f"{model_id} does not fit the measured room",
                            short=2 * GB)
    monkeypatch.setattr(_mem_policy, "preload_gate", gate)
    reached = {"drain-wait": threading.Event(), "draining": threading.Event()}
    held: list = []

    def seam(name):
        if name in reached:
            held.append((name, pool._drain_held))
            reached[name].set()
    pool._seam = seam

    def load():
        try:
            return pool.acquire("/new.gguf", None, "auto",
                                build_spec=SimpleNamespace(stream="experts"))
        finally:
            for ev in reached.values():
                ev.set()
    t, box = _in_thread(load)
    assert reached["drain-wait"].wait(WAIT_S) and a.draining, box
    m = pool.acquire("/m.gguf", None, "auto")
    _op(a, Op.CACHE_FREE, [a_live])
    assert reached["draining"].wait(WAIT_S)
    assert c.draining, box.get("error")
    _op(c, Op.CACHE_FREE, [c_live])
    t.join(WAIT_S)
    assert not t.is_alive() and "out" in box, box.get("error")
    assert held == [("drain-wait", 6 * GB), ("draining", 6 * GB)]
    assert resident(pool) == {"/m.gguf", "/new.gguf"} and pool._drain_held == 0
    pool.release(box["out"])
    pool.release(m)
