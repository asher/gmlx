"""The memory governor frees the bytes this Mac holds for other Macs of a
cluster before its own caches: the prefix-cache snapshots held for them,
oldest first, then their idle segments, least recently used first. A join's
admission counts them toward the room and waits for a segment's teardown;
a shed takes them up to its need, and the registered caches shed only the
rest. With no cluster every figure is what it was.

CPU only: each segment is a real pool entry with its own thread, the
snapshot store and the prompt cache pool are stand-ins, and the headroom
is scripted from what each holder gave back."""
from __future__ import annotations

from gmlx.memory import policy as _mem_policy
from gmlx.memory import reclaim as _mem_reclaim
import contextlib
import importlib
import threading
import time
from types import SimpleNamespace

import pytest

import gmlx.memory.reclaim as cm
import gmlx.gen.prefill_decay as pd
import gmlx.memory.ceiling as mem_ceiling
import gmlx.serve.admit_gate as ag
import gmlx.serve.governor as gov
from gmlx._vendor.mlx_vlm.generate import ar
from gmlx.serve.residency import SEGMENT_KIND
from test_admit_gate import FakeBatch, FakeGen, FakeKV, _Clock, _fake_next, _pending
from test_residency import GB, acquire, make_pool
from test_residency_segment import _segment, _spec

pytestmark = pytest.mark.host_gb(64)


class _Snapshots:
    """Snapshots held for peers, oldest first, each freed whole."""

    def __init__(self, *sizes_gb):
        self.held = [int(g * GB) for g in sizes_gb]
        self.evicted: list = []

    def nbytes(self):
        return sum(self.held)

    def pending(self, owner=cm.ANY):
        return 0

    def evict(self, want, owner=None):
        freed = 0
        while self.held and freed < want:
            n = self.held.pop(0)
            self.evicted.append(n)
            freed += n
        return freed, 0


class _PromptPool:
    """A prompt cache pool: what it holds, and each eviction asked of it."""

    def __init__(self, gb):
        self.held = int(gb * GB)
        self.asked: list = []

    walks = 0

    def reclaimable_bytes(self):
        self.walks += 1
        return self.held

    def evict_bytes(self, want):
        self.asked.append(int(want))
        n = min(self.held, max(0, int(want)))
        self.held -= n
        return n


class _Registered:
    """A registered cache: its bytes, and each fraction asked of it."""

    def __init__(self, gb):
        self.held = float(gb * GB)
        self.asked: list = []

    def nbytes(self):
        return self.held

    def evict(self, fraction):
        self.asked.append(fraction)
        n = fraction * self.held
        self.held -= n
        return n


@pytest.fixture
def rig(monkeypatch):
    """The gate over a stock tick that admits, a pool to host segments in,
    and no snapshot store."""
    monkeypatch.delenv("GMLX_GOVERNOR", raising=False)
    monkeypatch.delenv("GMLX_ADMIT_DEFER_MAX_S", raising=False)
    monkeypatch.setattr(ar.BatchGenerator, "_next", _fake_next)
    clock = _Clock()
    monkeypatch.setattr(ag, "time", SimpleNamespace(perf_counter=clock))
    ag.install_admit_headroom_gate()
    monkeypatch.setattr(_mem_policy, "admission_slack_bytes", lambda gen, n: 0.0)
    monkeypatch.setitem(gov._STATS, "shortfall_evictions", 0)
    monkeypatch.setattr(_mem_reclaim, "_REG", {})
    monkeypatch.setattr(_mem_policy, "_PEER_BOOK", [])
    monkeypatch.setattr(cm, "_dirty", False)
    monkeypatch.setattr(_mem_policy, "_SHEDS", [])
    # An empty weight estimate: the segments' zero-copy layers count in it.
    for name in ("_UNTRACKED_WEIGHTS", "_UNTRACKED_OWNERS",
                 "_STREAMED_TRACKED", "_STREAMED_CAP", "_BUILD_CREDIT"):
        monkeypatch.setattr(mem_ceiling, name, {})
    monkeypatch.setattr(mem_ceiling, "_WEIGHTS_OWNER", None)
    _, pool, _ = make_pool(64, {"/own.gguf": 1})
    monkeypatch.setattr(cm, "_pool", lambda: pool)
    monkeypatch.setattr(cm, "_snapshots", None)
    yield SimpleNamespace(tick=ar.BatchGenerator._next, clock=clock, pool=pool,
                          mp=monkeypatch)
    _landed()


def _landed():
    """Wait for the teardowns of the segments the governor took."""
    for t in threading.enumerate():
        if t.name == "gmlx-segment-shed":
            t.join(30)
            assert not t.is_alive()


@contextlib.contextmanager
def _teardowns_held(pool):
    """Hold the teardowns of the segments the governor takes at their
    start, as a slow stop would."""
    go = threading.Event()

    def seam(name):
        if (name == "teardown"
                and threading.current_thread().name == "gmlx-segment-shed"):
            assert go.wait(30)
    pool._seam = seam
    try:
        yield
    finally:
        go.set()
        _landed()
        pool._seam = None


def _peers(rig, snaps=(), segs=()):
    """Snapshots held for peers and their idle segments, the first segment
    used least recently."""
    store = _Snapshots(*snaps) if snaps else None
    rig.mp.setattr(cm, "_snapshots", store)
    entries = [_segment(rig.pool, f"/peer{i}.gguf", gb)
               for i, gb in enumerate(segs)]
    return store, entries


def _join(rig, projected_gb, free_gb, store=None, segs=(), prompt=None,
          gate_head_gb=0.5):
    """A decoding row and a waiting request of ``projected_gb``, which the
    gate's own test defers. The governor measures ``free_gb`` plus what the
    snapshots, the prompt cache pool and each torn down segment gave back."""
    snaps0 = store.nbytes() if store is not None else 0
    prompt0 = prompt.held if prompt is not None else 0
    box = SimpleNamespace(projected=projected_gb * GB,
                          gate_head=gate_head_gb * GB,
                          free=free_gb * GB)

    def head():
        back = sum(e.footprint for e in segs if e.gone.is_set())
        return (box.free + back
                + snaps0 - (store.nbytes() if store is not None else 0)
                + prompt0 - (prompt.held if prompt is not None else 0))

    rig.mp.setattr(_mem_policy, "_headroom_and_ws", lambda margin: (head(), 100e9))

    def project(gen, cands):
        gen._kq_admit_last_projection = (time.perf_counter(), box.projected)
        return box.projected, box.gate_head, "kv"

    rig.mp.setattr(_mem_policy, "project_admission", project)
    g = FakeGen(rows=1, pending=(1,))
    g._kq_admit_kv_rates = {"k": {"rate": 1.0, "window": None}}
    if prompt is not None:
        g.apc_manager = prompt
    gov._state(g)
    return g, box


def _pass(rig, g):
    rig.clock.advance(0.05)
    rig.tick(g)


def _under_the_wired_cap(rig):
    """A measure reads MLX's buffer cache as used, as under the wired cap,
    so one clears it first once a take landed."""
    real = cm.clear_if_dirty
    rig.mp.setattr(cm, "clear_if_dirty", lambda applies=None: real(None))


def _wired(rig, segs):
    """Under the wired cap: a measure reads a torn-down segment's buffers
    as used until MLX's cache is cleared once they dropped. The segment's
    teardown makes that clear on its own thread, after its caches and
    layers go and before the segment is gone and its bytes land. Returns
    each clear, in order, as ``(where, the segment gone)``: ``"segment"``
    on a segment's thread, else the thread's name."""
    threads = {e.segment._thread: e for e in segs}
    back: list = []
    clears: list = []

    def clear():
        e = threads.get(threading.current_thread())
        where = "segment" if e is not None else threading.current_thread().name
        clears.append((where, e is not None and e.gone.is_set()))
        if e is not None and e.segment.model is None:
            back.append(e)
    _under_the_wired_cap(rig)
    rig.mp.setattr(gov.mx, "clear_cache", clear)
    rig.mp.setattr(_mem_policy, "_headroom_and_ws",
                   lambda margin: ((1 + 4 * len(back)) * GB, 100e9))
    return clears


def test_a_join_waits_for_the_segment_it_evicts_and_is_admitted_when_it_lands(rig):
    """A join 3 GB short, with 1 GB in the prompt cache pool: today it would
    defer and evict nothing. With 2 GB of snapshots and two 4 GB idle
    segments the room is there. The snapshots go first, oldest first; the
    least recently used segment goes for what they cannot cover. The join
    defers on every pass of the teardown, with no retry stamp, and nothing
    more is evicted for the bytes coming back. The first pass after the
    teardown lands admits it on the governor's measure, though the gate's
    own test still has it over."""
    store, segs = _peers(rig, snaps=(1, 1), segs=(4, 4))
    prompt = _PromptPool(1)
    g, _ = _join(rig, 4, 1, store, segs, prompt)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        for _ in range(3):
            _pass(rig, g)
            assert g.admitted == []
            assert st.shortfall_pending == {1}
            assert st.shortfall_missed_at is None
            assert store.held == [] and len(store.evicted) == 2
            assert not rig.pool._in_pool(segs[0]) and rig.pool._in_pool(segs[1])
            assert cm.peer_pending_bytes() == 4 * GB
            assert cm.peer_reclaimable_bytes() == 4 * GB
            assert prompt.asked == []
        assert gov._STATS["shortfall_evictions"] == 1
    assert cm.peer_pending_bytes() == 0 and segs[0].gone.is_set()
    _pass(rig, g)
    assert g.admitted == [1]
    assert st.shortfall_pending is None
    assert rig.pool._in_pool(segs[1]) and prompt.asked == []


@pytest.mark.parametrize("projected_gb, admitted, snaps_left, segs_left", [
    (2.5, [1], 0, 2), (13, [], 2, 2)], ids=["snapshots-cover", "all-short"])
def test_snapshots_go_before_a_segment_and_nothing_goes_when_all_are_short(
        rig, projected_gb, admitted, snaps_left, segs_left):
    """A join 1.5 GB short takes the 2 GB of snapshots and no segment, and
    is admitted on the same pass. A join 12 GB short, with 11 GB in
    snapshots, segments and the prompt cache pool together, takes nothing
    and stamps its retry, as today."""
    store, segs = _peers(rig, snaps=(1, 1), segs=(4, 4))
    prompt = _PromptPool(1)
    g, _ = _join(rig, projected_gb, 1, store, segs, prompt)
    st = gov._state(g)
    _pass(rig, g)
    assert g.admitted == admitted
    assert len(store.held) == snaps_left
    assert sum(rig.pool._in_pool(e) for e in segs) == segs_left
    assert prompt.asked == [] and st.shortfall_pending is None
    assert (st.shortfall_missed_at is None) == bool(admitted)


def test_the_landing_pass_runs_with_nothing_left_to_evict(rig):
    """No prompt cache pool, no drafter, and one segment that the join
    takes whole: once it is torn down there are no peer bytes either, and
    the pass after still measures the join and admits it."""
    _, segs = _peers(rig, segs=(4,))
    g, _ = _join(rig, 3, 1, segs=segs)
    with _teardowns_held(rig.pool):
        _pass(rig, g)
        assert g.admitted == []
    assert cm.peer_reclaimable_bytes() == cm.peer_pending_bytes() == 0
    assert gov._shortfall_pool(g) is None and gov._shortfall_spec(g) is None
    _pass(rig, g)
    assert g.admitted == [1]


def test_a_waiting_join_covered_by_its_bytes_coming_back_walks_no_pool(rig):
    """While the segment a join took tears down, and its bytes cover the
    join's shortfall, the passes that wait read neither the prompt cache
    pool nor the peer bytes left: only the pass that evicts walks them."""
    _, segs = _peers(rig, segs=(4, 4))
    prompt = _PromptPool(1)
    g, _ = _join(rig, 4, 1, segs=segs, prompt=prompt)
    with _teardowns_held(rig.pool):
        _pass(rig, g)
        assert prompt.walks == 1 and not rig.pool._in_pool(segs[0])
        walked = cm.peer_reclaimable_bytes
        rig.mp.setattr(cm, "peer_reclaimable_bytes",
                       lambda: pytest.fail("a waiting pass walked the peer bytes"))
        for _ in range(3):
            _pass(rig, g)
            assert g.admitted == []
        rig.mp.setattr(cm, "peer_reclaimable_bytes", walked)
        assert prompt.walks == 1 and prompt.asked == []
    _pass(rig, g)
    assert g.admitted == [1]


def test_a_join_that_lands_into_a_held_tables_room_asks_for_it_first(rig):
    """A table another model holds in memory took its first step while the
    segment a join took tore down. The governor's headroom counts the
    table as room, so the join fits its test once the segment lands; the
    gate still asks for the table's drop first and the join waits for it,
    as a join with no peer bytes does."""
    import gmlx.stream.table_hold as th

    _, segs = _peers(rig, segs=(4,))
    g, box = _join(rig, 3, 1, segs=segs)
    with _teardowns_held(rig.pool):
        _pass(rig, g)
        assert g.admitted == []
    box.gate_head = 5 * GB             # the landed segment, and the table

    class _Held:
        nbytes = 3 * GB

        def __init__(self, early=None):
            pass

        def __or__(self, other):
            return self

        def freed(self):
            return 0

    asks: list = []
    rig.mp.setattr(th, "Held", _Held)
    rig.mp.setattr(th, "reclaimable_bytes", lambda early=None: 3 * GB)
    rig.mp.setattr(th, "reclaim_held_tables",
                   lambda need, wait=True, early=None: asks.append(need) or 0)
    _pass(rig, g)
    assert g.admitted == [] and asks


@pytest.mark.parametrize("route", ["ceiling", "lone", "fits"])
def test_the_wait_ends_with_its_join_and_the_next_join_starts_fresh(rig, route):
    """A join that waits for a teardown is admitted another way: through
    the defer ceiling, alone on an idle batch, or on the gate's own test.
    The ceiling skips the admitting line, so the wait and the join's
    booking end when the gate finds the join gone from the queue; the
    other two end them as they admit. The next join's first pass is a
    normal one: it fits the governor's measure, is over the gate's, and
    defers."""
    _, segs = _peers(rig, segs=(4,))
    g, box = _join(rig, 3, 1, segs=segs)
    st = gov._state(g)
    if route == "ceiling":
        rig.mp.setenv("GMLX_ADMIT_DEFER_MAX_S", "0.5")
    with _teardowns_held(rig.pool):
        _pass(rig, g)
        assert st.shortfall_pending == {1}
        if route == "ceiling":
            rig.clock.advance(1.0)
            _pass(rig, g)
            rig.clock.advance(1.0)
        elif route == "lone":
            g._generation_batch = FakeBatch([], [])
        else:
            box.free = 8 * GB
            box.gate_head = 8 * GB
        _pass(rig, g)
        assert g.admitted == [1]
        assert st.shortfall_pending == (None if route != "ceiling" else {1})
        assert gov._booked(st) == (route == "ceiling")
    g._generation_batch = FakeBatch([100], [FakeKV()])
    g._unprocessed_sequences.append(_pending(2))
    box.projected, box.gate_head = 2 * GB, 0.5 * GB
    _pass(rig, g)
    assert st.shortfall_pending is None
    assert g.admitted == [1]


@pytest.mark.parametrize("band", ["green", "yellow"])
def test_a_row_requeued_ahead_of_the_waiting_join_does_not_land(rig, band):
    """Join 1 waits for the segment it took. Meanwhile the tick guard
    requeues a row at the head of the queue, as ``_requeue`` does. The
    teardown lands, and the next pass is that row's: it measures, but
    nothing was evicted for it, so it does not land, and too large for the
    room that came back, it defers. The join's own pass
    lands once the row has left."""
    _, segs = _peers(rig, segs=(4,))
    g, box = _join(rig, 3, 1, segs=segs)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        _pass(rig, g)
        assert st.shortfall_pending == {1}
        g._unprocessed_sequences[:0] = [_pending(7)]
    if band == "yellow":
        st.band = gov.YELLOW
    box.projected = 8 * GB
    _pass(rig, g)
    assert g.admitted == [] and st.shortfall_pending == {1}
    g._unprocessed_sequences.pop(0)           # its client went
    box.projected = 3 * GB
    _pass(rig, g)
    assert g.admitted == [1] and st.shortfall_pending is None


@pytest.mark.parametrize("cap", [False, True], ids=["measured", "wired cap"])
def test_a_row_that_stays_queued_takes_the_room_that_landed_and_the_join_lands_next(
        rig, cap):
    """Join 1 waits for the segment it took, and a row the tick guard
    requeues ahead of it stays queued; its pass during the teardown
    counts none of the join's bytes and stamps its retry. Under the wired
    cap the measure reads MLX's buffer cache as used until the segment's
    teardown clears it, before its bytes land. Once they land, the row's
    next pass measures, with no back-off: it fits and is admitted. The
    wait stayed the join's, whose own pass lands next and admits it, long
    before the defer ceiling."""
    _, segs = _peers(rig, segs=(4,))
    g, _ = _join(rig, 3, 1, segs=segs)
    clears = _wired(rig, segs) if cap else []
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        _pass(rig, g)
        assert st.shortfall_pending == {1}
        g._unprocessed_sequences[:0] = [_pending(7)]
        _pass(rig, g)
        assert g.admitted == [] and st.shortfall_missed_at is not None
        assert clears == []
    _pass(rig, g)
    assert g.admitted == [7] and st.shortfall_pending == {1}
    assert clears == ([("segment", False)] if cap else [])
    _pass(rig, g)
    assert g.admitted == [7, 1] and st.shortfall_pending is None


def test_a_row_requeued_during_the_wait_evicts_once_for_its_own_need(rig):
    """Three idle 4 GB segments. Join 1 takes one and waits for it. A row
    requeued ahead of it, 2 GB short, counts none of the join's bytes and
    takes a second segment; its passes after the back-off count that one's
    bytes as coming back, and take no third. Once both land, the row is
    admitted, then the join."""
    _, segs = _peers(rig, segs=(4, 4, 4))
    g, _ = _join(rig, 3, 1, segs=segs)
    rig.mp.setattr(_mem_policy, "time", SimpleNamespace(perf_counter=rig.clock))
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        _pass(rig, g)
        assert st.shortfall_pending == {1}
        g._unprocessed_sequences[:0] = [_pending(7)]
        for _ in range(4):
            _pass(rig, g)
            rig.clock.advance(1.1)
        assert sum(1 for e in segs if e.tearing) == 2
        assert gov._STATS["shortfall_evictions"] == 2
        assert g.admitted == [] and st.shortfall_pending == {1}
    assert sum(1 for e in segs if rig.pool._in_pool(e)) == 1
    _pass(rig, g)
    assert g.admitted == [7]
    _pass(rig, g)
    assert g.admitted == [7, 1] and st.shortfall_pending is None
    assert cm.peer_pending_bytes() == 0 and gov._PEER_BOOK == []


def test_a_row_requeued_during_the_wait_counts_none_of_the_joins_bytes(rig):
    """Join 1 waits for the segment it took, and a row requeued ahead of it
    has its pass while the teardown still runs. The bytes coming back are
    the join's: the row's pass counts none of them, defers with its retry
    stamp and leaves the wait {1}. Once the row leaves and the teardown
    lands, the join's pass admits it."""
    _, segs = _peers(rig, segs=(4,))
    g, _ = _join(rig, 3, 1, segs=segs)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        _pass(rig, g)
        assert st.shortfall_pending == {1}
        g._unprocessed_sequences[:0] = [_pending(7)]
        _pass(rig, g)
        assert g.admitted == [] and st.shortfall_pending == {1}
        assert st.shortfall_missed_at is not None
        assert gov._STATS["shortfall_evictions"] == 1
    g._unprocessed_sequences.pop(0)           # its client went
    _pass(rig, g)
    assert g.admitted == [1] and st.shortfall_pending is None


def test_the_rest_of_a_waiting_join_lands_after_the_ceiling_took_its_head(rig):
    """A join of two rows waits for the segment it took. The defer
    ceiling admits its head alone, and the wait stays the join's while its
    second row is queued. The first pass after the teardown lands takes
    that row with a later one: the room came back for its join, so the
    pass lands and admits both."""
    _, segs = _peers(rig, segs=(4,))
    g, _ = _join(rig, 3, 1, segs=segs)
    g.prefill_batch_size = 2
    g._unprocessed_sequences.append(_pending(2))
    st = gov._state(g)
    rig.mp.setenv("GMLX_ADMIT_DEFER_MAX_S", "0.5")
    with _teardowns_held(rig.pool):
        _pass(rig, g)
        assert g.admitted == [] and st.shortfall_pending == {1, 2}
        rig.clock.advance(1.0)
        _pass(rig, g)
        rig.clock.advance(1.0)
        _pass(rig, g)
        assert g.admitted == [1] and st.shortfall_pending == {1, 2}
        g._unprocessed_sequences.append(_pending(3))
    _pass(rig, g)
    assert g.admitted == [1, 2, 3] and st.shortfall_pending is None


def test_the_teardown_clears_the_mlx_cache_before_the_segments_bytes_land(rig):
    """Under the wired cap the measure reads MLX's buffer cache as used,
    and a torn-down segment's buffers sit there until it is cleared. The
    segment's teardown clears it on its own thread once its caches and
    layers dropped, before the segment is gone and its bytes land: the
    landing marks nothing for a clear, and the landing pass reads the
    bytes back with no clear of its own and admits the join."""
    _, segs = _peers(rig, segs=(4,))
    g, _ = _join(rig, 3, 1, segs=segs)
    clears = _wired(rig, segs)
    with _teardowns_held(rig.pool):
        _pass(rig, g)
        assert g.admitted == [] and clears == []
    assert clears == [("segment", False)] and not cm._dirty
    _pass(rig, g)
    assert g.admitted == [1] and clears == [("segment", False)]


def test_in_orange_the_waiting_join_does_not_land(rig):
    """Orange owns the caches with its own rungs: the join's wait gives it
    no pass of the governor's there, even once the teardown landed. The
    wait stays for the pass back in yellow."""
    _, segs = _peers(rig, segs=(4,))
    g, _ = _join(rig, 3, 1, segs=segs)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        _pass(rig, g)
        assert st.shortfall_pending == {1}
    st.band = gov.ORANGE
    _pass(rig, g)
    assert g.admitted == [] and st.shortfall_pending == {1}
    st.band = gov.YELLOW
    _pass(rig, g)
    assert g.admitted == [1]


def test_a_landing_that_fits_clears_the_retry_stamp_of_the_wait(rig):
    """While join 1 waits, its projection grows past every byte there is
    to free, which stamps the retry. Back at its size, it fits once the
    teardown lands, and the landing clears the stamp: the next join, over
    by less than the prompt cache pool holds, takes it from there at once."""
    rig.mp.setattr(_mem_policy, "_SHORTFALL_RETRY_S", 3600.0)
    rig.mp.setattr(_mem_policy, "admission_slack_bytes", lambda gen, n: 0.25 * GB)
    _, segs = _peers(rig, segs=(4,))
    prompt = _PromptPool(4)
    g, box = _join(rig, 3, 1, segs=segs, prompt=prompt)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        _pass(rig, g)
        assert st.shortfall_pending == {1} and prompt.asked == []
        box.projected = 20 * GB
        _pass(rig, g)
        assert st.shortfall_missed_at is not None
        box.projected = 3 * GB
    _pass(rig, g)
    assert g.admitted == [1] and st.shortfall_missed_at is None
    g._generation_batch = FakeBatch([100], [FakeKV()])
    g._unprocessed_sequences.append(_pending(2))
    box.projected = 6 * GB
    _pass(rig, g)
    assert g.admitted == [1, 2] and len(prompt.asked) == 1


def test_a_shed_takes_peer_bytes_first_and_the_caches_only_the_rest(rig):
    """Half of 8 GB of registered caches and 3 GB of peer bytes is a need
    of 5.5 GB. The 1 GB snapshot and a 2 GB segment give 3 GB, the segment
    counted as freed while it tears down, and the caches shed the last
    2.5 GB of it."""
    store, segs = _peers(rig, snaps=(1,), segs=(2,))
    reg = _Registered(8)
    rig.mp.setattr(_mem_reclaim, "_REG", {"local": (reg.nbytes, reg.evict)})
    with _teardowns_held(rig.pool):
        assert gov._evict_registered(0.5) == 5.5 * GB
        assert cm.peer_pending_bytes() == 2 * GB
    assert reg.asked == [2.5 / 8]
    assert store.held == [] and not rig.pool._in_pool(segs[0])


def test_peer_bytes_that_cover_the_need_spare_the_caches(rig):
    """A quarter of 8 GB of caches and 4 GB of peer bytes is 3 GB: the
    snapshot and the least recently used segment cover it, and the caches
    and the other segment stay."""
    store, segs = _peers(rig, snaps=(1,), segs=(2, 1))
    reg = _Registered(8)
    rig.mp.setattr(_mem_reclaim, "_REG", {"local": (reg.nbytes, reg.evict)})
    assert gov._evict_registered(0.25) == 3 * GB
    assert reg.asked == [] and store.held == []
    assert [rig.pool._in_pool(e) for e in segs] == [False, True]


def test_a_shed_with_no_local_caches_frees_peer_bytes(rig):
    """With no registered cache, an orange shed of half still frees half of
    the peer bytes: the least recently used of two idle 4 GB segments."""
    _, segs = _peers(rig, segs=(4, 4))
    with _teardowns_held(rig.pool):
        assert gov._evict_registered(0.5) == 4 * GB
    assert [rig.pool._in_pool(e) for e in segs] == [False, True]


def test_a_byte_deficit_that_peer_bytes_cover_spares_the_caches(rig):
    """A first dip under the kernel floor needs its deficit and half a
    floor. Its bytes are more than the 1 GB of registered caches, so as a
    share of them alone it would take every cache and every peer byte.
    By bytes, the 3 GB snapshot covers it and the rest stays."""
    store, segs = _peers(rig, snaps=(3,), segs=(4,))
    reg = _Registered(1)
    rig.mp.setattr(_mem_reclaim, "_REG", {"local": (reg.nbytes, reg.evict)})
    want = gov._floor_deficit(3.5 * GB, 4 * GB)
    assert 1 * GB < want <= 3 * GB
    assert gov._evict_registered(want=want) == 3 * GB
    assert reg.asked == [] and store.held == []
    assert rig.pool._in_pool(segs[0])


def test_a_byte_deficit_past_the_peer_bytes_sheds_the_rest_of_the_caches(rig):
    store, segs = _peers(rig, snaps=(1,))
    reg = _Registered(8)
    rig.mp.setattr(_mem_reclaim, "_REG", {"local": (reg.nbytes, reg.evict)})
    assert gov._evict_registered(want=3 * GB) == 3 * GB
    assert reg.asked == [2 / 8] and store.held == []


@pytest.mark.parametrize("raised", [True, False], ids=["raised", "limit-0"])
def test_a_first_floor_dip_frees_its_deficit_from_peer_bytes(rig, raised):
    """The tick's first sample under the kernel floor sheds its deficit by
    bytes: the snapshot covers it and the registered caches stay whole.
    At wired limit 0, as a streamed model pins it, the order is the same:
    peer snapshots first, then the local caches. The kernel's second read
    gains only the bytes the shed freed."""
    rig.mp.setattr(_mem_policy, "_wired_limit_raised", lambda: raised)
    rig.mp.setattr(_mem_policy, "_ARMED_FLOOR", gov._ARMED_FLOOR)
    rig.mp.setitem(gov._STATS, "kernel_floor", gov._STATS.get("kernel_floor"))
    rig.mp.setenv("GMLX_GOV_KERNEL_FLOOR_GB", "4")
    store, _ = _peers(rig, snaps=(3, 1))
    reg = _Registered(1)
    rig.mp.setattr(_mem_reclaim, "_REG", {"local": (reg.nbytes, reg.evict)})
    held0 = store.nbytes() + reg.held

    def kernel_unwired():
        return 3.5e9 + held0 - store.nbytes() - reg.held
    rig.mp.setattr(_mem_policy, "_kernel_unwired", kernel_unwired)
    rig.mp.setattr(_mem_policy, "_headroom_and_ws", lambda margin: (50 * GB, 100e9))
    g = FakeGen(rows=1)
    st = gov._state(g)
    gov._governor_tick(g)
    assert reg.asked == [] and store.held == [1 * GB]
    assert st.kernel_last == 3.5e9 + 3 * GB
    assert gov._STATS["last_action"] == (
        f"kernel floor reclaim freed {3 * GB / 1e9:.2f} GB")
    assert st.band == gov.RED


def test_a_full_shed_takes_every_peer_byte_and_every_cache(rig):
    store, segs = _peers(rig, snaps=(1, 1), segs=(2, 2))
    reg = _Registered(8)
    rig.mp.setattr(_mem_reclaim, "_REG", {"local": (reg.nbytes, reg.evict)})
    assert gov._evict_registered(1.0) == 14 * GB
    assert reg.asked == [1.0] and store.held == []
    assert not any(rig.pool._in_pool(e) for e in segs)
    assert cm.peer_reclaimable_bytes() == 0


def test_a_segment_with_a_live_request_cache_is_no_peer_byte(rig):
    """A segment whose link holds a live request cache is in use between
    two tokens: the governor neither counts it nor takes it."""
    _, segs = _peers(rig, segs=(2, 2))
    assert rig.pool.segment_rows(segs[0], 1)
    assert cm.peer_reclaimable_bytes() == 2 * GB
    assert cm.evict_peer_bytes(4 * GB) == (0, 2 * GB)
    assert rig.pool._in_pool(segs[0]) and not rig.pool._in_pool(segs[1])
    rig.pool.segment_rows(segs[0], -1)


@pytest.mark.parametrize("server", ["none", "own-models-only"])
def test_no_cluster_means_todays_numbers(monkeypatch, server):
    """With no segment hosted and no snapshot store, the peer figures are 0
    and every figure of both paths is what it is without a cluster: the
    shed hands each cache its fraction as given, and a join's eviction asks
    the prompt cache pool for exactly its shortfall and slack, or for
    nothing and stamps its retry."""
    monkeypatch.delenv("GMLX_GOVERNOR", raising=False)
    monkeypatch.setattr(cm, "_snapshots", None)
    monkeypatch.setitem(gov._STATS, "shortfall_evictions", 0)
    pkg = importlib.import_module("gmlx._vendor.mlx_vlm.server")
    if server == "none":
        monkeypatch.delattr(pkg, "_kq_residency_pool", raising=False)
    else:
        _, pool, _ = make_pool(64, {"/own.gguf": 4})
        acquire(pool, "/own.gguf")
        monkeypatch.setattr(pkg, "_kq_residency_pool", pool, raising=False)
    assert cm.peer_reclaimable_bytes() == cm.peer_pending_bytes() == 0
    assert cm.evict_peer_bytes(4 * GB) == (0, 0)

    reg = _Registered(8)
    monkeypatch.setattr(_mem_reclaim, "_REG", {"local": (reg.nbytes, reg.evict)})
    for f in (0.3, 0.0, 1.0):
        reg.held = 8.0 * GB
        assert gov._evict_registered(f) == f * 8.0 * GB
        assert reg.asked[-1] is f
    for want, f in ((2 * GB, 0.25), (12 * GB, 1.0)):
        reg.held = 8.0 * GB
        assert gov._evict_registered(want=want) == f * 8.0 * GB
        assert reg.asked[-1] == min(1.0, max(0.0, want / (8.0 * GB)))

    prompt = _PromptPool(4)
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda margin: (
        1 * GB + 4 * GB - prompt.held, 100e9))
    g = FakeGen(rows=1, pending=(1,))
    g._kq_admit_kv_rates = {"k": {"rate": 1.0, "window": None}}
    st = gov._state(g)
    assert not gov.shortfall_eviction_due(g)
    g.apc_manager = prompt
    assert gov.shortfall_eviction_due(g)
    want = int(gov._admission_shortfall(g, st, 3 * GB) + 0.25 * GB)
    assert gov.cover_admission_shortfall(g, 3 * GB, 0.25 * GB, [1])
    assert prompt.asked == [want]
    assert gov._STATS["shortfall_evictions"] == 1
    assert gov._STATS["last_action"] == (
        f"admission shortfall evict freed {want / 1e9:.2f} GB")
    assert st.shortfall_pending is None and st.shortfall_missed_at is None
    assert not gov.cover_admission_shortfall(g, 40 * GB, 0.0, [1])
    assert prompt.asked == [want]
    assert st.shortfall_missed_at is not None
    assert not gov.shortfall_eviction_due(g)


# Bytes coming back count for the join they were taken for, item by item,
# and a segment's teardown clears MLX's cache before its bytes land, so the
# next measure under the wired cap reads them back.

def _held_per_segment(rig, segs):
    """Hold each shed teardown at its start until its own gate is set."""
    gates = {id(e): threading.Event() for e in segs}

    def seam(name):
        th = threading.current_thread()
        if name == "teardown" and th.name == "gmlx-segment-shed":
            assert gates[id(getattr(th, "_args")[0])].wait(30)
    rig.pool._seam = seam
    return gates


def _let_land(gates, *entries):
    """Let the teardowns of ``entries`` run, and wait until their bytes
    are back."""
    for e in entries:
        gates[id(e)].set()
    for t in threading.enumerate():
        args = getattr(t, "_args", ())
        if t.name == "gmlx-segment-shed" and args and any(args[0] is e for e in entries):
            t.join(30)
            assert not t.is_alive()


@pytest.mark.parametrize("n_segs", [2, 3])
def test_a_row_whose_own_bytes_land_after_the_waiting_join_left_fits(rig, n_segs):
    """Idle 4 GB segments, under the wired cap. Join 1 takes one and waits;
    a row requeued ahead of it takes another for its own need. Join 1's
    client leaves, which ends its wait, and then both teardowns clear
    MLX's cache and land. The row's next pass, with no back-off, measures
    the room they gave back and fits: it takes no third segment."""
    _, segs = _peers(rig, segs=(4,) * n_segs)
    g, _ = _join(rig, 3, 1, segs=segs)
    rig.mp.setattr(_mem_policy, "time", SimpleNamespace(perf_counter=rig.clock))
    clears = _wired(rig, segs)
    gates = _held_per_segment(rig, segs)
    st = gov._state(g)
    try:
        _pass(rig, g)                                  # join 1 takes one
        assert st.shortfall_pending == {1}
        g._unprocessed_sequences[:0] = [_pending(7)]
        _pass(rig, g)                                  # the row takes one
        assert [bool(e.tearing) for e in segs[:2]] == [True, True]
        g._unprocessed_sequences[:] = [
            s for s in g._unprocessed_sequences if s[0] != 1]
        _pass(rig, g)                                  # join 1 left
        assert st.shortfall_pending is None and g.admitted == []
        _let_land(gates, *segs[:2])
        _pass(rig, g)
        assert g.admitted == [7] and clears == [("segment", False)] * 2
        assert all(rig.pool._in_pool(e) for e in segs[2:])
        assert gov._STATS["shortfall_evictions"] == 2
    finally:
        for ev in gates.values():
            ev.set()
        _landed()
        rig.pool._seam = None


def test_two_generators_each_count_only_their_own_bytes_coming_back(rig):
    """Two models' joins each take an idle 4 GB peer segment and wait for
    it. The second one's lands first, and the room it gives back goes to
    other work, so the headroom stays. The first join still counts its own
    segment as coming back: it takes no third, and its own landing admits
    it."""
    from test_admit_gate import FakeGen

    _, segs = _peers(rig, segs=(4, 4, 4))
    g1, _ = _join(rig, 3, 1, segs=segs)
    rig.mp.setattr(_mem_policy, "_headroom_and_ws", lambda margin: (
        (1 + 4 * segs[0].gone.is_set()) * GB, 100e9))
    g2 = FakeGen(rows=1, pending=(11,))
    g2._kq_admit_kv_rates = {"k": {"rate": 1.0, "window": None}}
    st1, st2 = gov._state(g1), gov._state(g2)
    gates = _held_per_segment(rig, segs)
    try:
        _pass(rig, g1)                                 # A takes the first
        _pass(rig, g2)                                 # B takes the second
        assert st1.shortfall_pending == {1} and st2.shortfall_pending == {11}
        assert gov._own_pending(st1, {1}) == gov._own_pending(st2, {11}) == 4 * GB
        _let_land(gates, segs[1])
        assert gov._own_pending(st1, {1}) == 4 * GB
        assert gov._own_pending(st2, {11}) == 0
        _pass(rig, g1)
        assert g1.admitted == [] and st1.shortfall_pending == {1}
        assert rig.pool._in_pool(segs[2])
        _let_land(gates, segs[0])
        _pass(rig, g1)
        assert g1.admitted == [1] and rig.pool._in_pool(segs[2])
    finally:
        for ev in gates.values():
            ev.set()
        _landed()
        rig.pool._seam = None


def test_the_bytes_a_shed_took_count_for_no_join(rig):
    """A shed of the governor's takes an idle 4 GB segment for the
    registered caches' need, and its teardown is slow. A join 2 GB short
    then counts none of those bytes as its own: it takes the next segment
    for its own need, waits for that one alone, and its landing admits it
    while the shed's teardown still runs."""
    _, segs = _peers(rig, segs=(4, 4))
    reg = _Registered(8)
    rig.mp.setattr(_mem_reclaim, "_REG", {"local": (reg.nbytes, reg.evict)})
    g, _ = _join(rig, 3, 1, segs=segs)
    st = gov._state(g)
    gates = _held_per_segment(rig, segs)
    try:
        assert gov._evict_registered(0.25) == 4 * GB   # the shed takes one
        assert cm.peer_pending_bytes() == gov._shed_pending() == 4 * GB
        assert cm.peer_pending_bytes(owner=None) == 0
        _pass(rig, g)
        assert [rig.pool._in_pool(e) for e in segs] == [False, False]
        assert st.shortfall_pending == {1} and gov._own_pending(st, {1}) == 4 * GB
        _let_land(gates, segs[1])
        _pass(rig, g)
        assert g.admitted == [1] and cm.peer_pending_bytes() == 4 * GB
    finally:
        for ev in gates.values():
            ev.set()
        _landed()
        rig.pool._seam = None


@pytest.mark.parametrize("how", ["close", "collected"])
def test_a_generator_that_goes_takes_its_joins_booking_with_it(rig, how):
    """A join waits for the segment it took, booked to it, and its
    generator goes before any pass admits it: it closes, or it is
    collected unclosed. The booking leaves the book at the close, or, for
    a collection, which takes no lock, at the next drop of gone
    throttles that every tick makes."""
    for name in ("_next", "close", "__del__"):
        rig.mp.setattr(ar.BatchGenerator, name, ar.BatchGenerator.__dict__[name])
    rig.mp.setattr(_mem_policy, "_ARMED_FLOOR", gov._ARMED_FLOOR)
    rig.mp.setitem(gov._STATS, "kernel_floor", gov._STATS.get("kernel_floor"))
    rig.mp.setenv("GMLX_GOV_KERNEL_FLOOR_GB", "0")
    _, segs = _peers(rig, segs=(4,))
    g, _ = _join(rig, 3, 1, segs=segs)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        _pass(rig, g)
        assert st.shortfall_pending == {1} and gov._booked(st)
        assert gov.install_governor()
        g._wire_stack = None
        if how == "close":
            ar.BatchGenerator.close(g)
        else:
            ar.BatchGenerator.__del__(g)
            assert st.gone and gov._booked(st)
            gov.drop_gone_throttles()
        assert not gov._booked(st) and gov._PEER_BOOK == []


# A shed's peer bytes come back after the tick that took them: a segment
# tears down on its own thread. What it frees is what it holds, not the
# room its load was priced at: its zero-copy weights leave the weight
# estimate, its copies and caches leave MLX's active bytes. The ticks after
# it count them as freed.

def _peer_segment(rig, path, weight_gb, kv_gb=0.0, zero_copy=True):
    """An idle peer segment priced at ``weight_gb`` of layers and
    ``kv_gb`` of KV room, which holds no cache until a request makes one.
    Its layers are zero-copy, in the weight estimate under the segment, or
    held as copies in MLX's active bytes."""
    def load(spec):
        if zero_copy:
            pd.note_untracked_weights(spec.weight_bytes, key=("layers", path))
    spec, _ = _spec(path, weight_gb, kv_gb, load=load)
    entry = rig.pool.acquire(path, None, SEGMENT_KIND, cache_key_extra=(2, 4),
                             build_spec=spec)
    entry.segment.count_rows = lambda d: rig.pool.segment_rows(entry, d)
    rig.pool.release(entry)
    return entry


def _governed(rig, segs=(), head_gb=28.0, kernel_gb=40.0, floor_gb=0.0,
              raised=True):
    """Script the tick's counters for a decode of two rows from what each
    segment of ``segs`` holds, MLX's wired limit raised unless ``raised``
    is False. MLX's active bytes are ``box.active`` plus
    the copies and caches of each segment whose host has not dropped them;
    the weight estimate is the real one. The headroom reads ``head_gb``,
    and the memory not wired ``kernel_gb``, moved by what leaves either
    since. Returns the generator, the counters and the uids each red
    failure took."""
    import gmlx.serve.tick_guard as tg
    from test_governor import FakeGen as DecodeGen

    box = SimpleNamespace(head=head_gb * GB, active=20e9, kernel=kernel_gb * GB,
                          mem=0, cache=7)
    copies = {}
    for e in segs:
        _, held = pd.untracked_weight_bytes_of(e.cache_key)
        copies[id(e)] = e.segment.spec.weight_bytes - held

    def active():
        return box.active + sum(copies[id(e)] + e.segment.cache_bytes
                                for e in segs if e.segment.model is not None)
    a0, u0 = active(), pd.untracked_weight_bytes()

    def left():
        return (u0 - pd.untracked_weight_bytes()) + (a0 - active())
    rig.mp.setattr(_mem_policy, "_headroom_and_ws",
                   lambda margin: (box.head + left(), 120e9))
    rig.mp.setattr(gov.mx, "get_active_memory", active)
    rig.mp.setattr(gov.mx, "get_peak_memory", active)
    rig.mp.setattr(gov.mx, "reset_peak_memory", lambda: None)
    rig.mp.setattr(gov.mx, "clear_cache", lambda: None)
    rig.mp.setattr(gov.mx, "device_info", lambda *a, **k: {
        "max_recommended_working_set_size": 120e9, "memory_size": 120e9 / 0.875})
    rig.mp.setattr(gov.mx, "set_memory_limit",
                   lambda v: (box.mem, setattr(box, "mem", v))[0])
    rig.mp.setattr(gov.mx, "set_cache_limit",
                   lambda v: (box.cache, setattr(box, "cache", v))[0])
    rig.mp.setattr(gov.mx, "get_memory_limit", lambda: box.mem)
    rig.mp.setattr(_mem_policy, "_HOLDERS", [])
    rig.mp.setattr(_mem_policy, "_wired_limit_raised", lambda: raised)
    rig.mp.setattr(_mem_reclaim, "_maybe_register_apc", lambda g: None)
    rig.mp.setattr(_mem_reclaim, "_maybe_register_arena", lambda g: None)
    rig.mp.setattr(_mem_reclaim, "_maybe_register_snaps", lambda: None)
    rig.mp.setattr(_mem_policy, "_kernel_unwired", lambda: box.kernel + left())
    rig.mp.setenv("GMLX_GOV_KERNEL_FLOOR_GB", str(floor_gb))
    rig.mp.setenv("GMLX_GOV_MIN_DWELL_S", "0")
    rig.mp.delenv("GMLX_OOM_INJECT", raising=False)
    rig.mp.setattr(_mem_policy, "admit_reserve_bytes", lambda ws, gen=None: 2e9)
    rig.mp.setattr(_mem_policy, "_STATS", {k: (0 if isinstance(v, int) else v)
                                   for k, v in gov._STATS.items()})
    failed: list = []
    rig.mp.setattr(tg, "_row_failed_callbacks",
                   [lambda uid, info: failed.append(uid)])
    g = DecodeGen(rows=2, rate=1e9, live=21e9)
    st = gov._state(g)
    st.obs_delta_ema = 0.3e9
    tg_st = tg._state(g)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, None)
    return g, box, failed


def _retires(rig):
    """The APC disk tier armed and every retire done: a dry full shed
    retires a row instead of falling to red, and is measured."""
    rig.mp.setattr(_mem_policy, "_apc_disk_armed", lambda gen: True)
    rig.mp.setattr(_mem_policy, "_retire_largest",
                   lambda gen, st: gov.RetireOutcome.RETIRED)


def _local_cache(rig, box, gb):
    """A registered cache of ``gb`` whose evictions free MLX's active
    bytes."""
    held = {"n": gb * GB}

    def evict(f):
        n = held["n"] * f
        held["n"] -= n
        box.active -= n
        return n
    rig.mp.setitem(gov._REG, "local", (lambda: held["n"], evict))


@pytest.mark.parametrize("zero_copy", [True, False], ids=["zero-copy", "copies"])
def test_an_orange_shed_met_by_a_teardown_coming_back_goes_no_further(
        rig, zero_copy):
    """Orange sheds half: the least recently used of two idle 4 GB peer
    segments, whose teardown is slow. The next tick counts its bytes as
    freed: the band leaves orange's test, nothing more is shed, no row
    fails and the other segment stays."""
    segs = [_peer_segment(rig, f"/peer{i}.gguf", 4, zero_copy=zero_copy)
            for i in range(2)]
    g, _, failed = _governed(rig, segs)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        gov._governor_tick(g)
        assert st.band == gov.ORANGE and gov._STATS["orange_evictions"] == 1
        assert cm.peer_pending_bytes() == 4 * GB
        gov._governor_tick(g)
        assert failed == [] and gov._STATS["red_failures"] == 0
        assert st.band != gov.RED and not st.orange_failed
        assert gov._STATS["orange_evictions"] == 1
        assert rig.pool._in_pool(segs[1])


def test_a_segment_counts_at_what_it_holds_not_its_kv_room(rig):
    """Two idle peer segments of 1 GB of zero-copy layers, each priced
    with 7 GB of KV room it holds none of. They count 1 GB each, as room
    and as bytes coming back: orange's shed of half takes one, the next
    tick reads 1 GB coming back, which leaves orange's test standing, and
    orange sheds again."""
    segs = [_peer_segment(rig, f"/peer{i}.gguf", 1, kv_gb=7) for i in range(2)]
    assert segs[0].footprint == 1 * GB
    assert cm.peer_reclaimable_bytes() == 2 * GB
    g, _, failed = _governed(rig, segs, head_gb=26)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        gov._governor_tick(g)
        assert cm.peer_pending_bytes() == gov._shed_pending() == 1 * GB
        gov._governor_tick(g)
        assert gov._STATS["last_recovered_bytes"] == 1 * GB
        assert st.band == gov.ORANGE and failed == []
        assert gov._STATS["orange_evictions"] == 2


def test_an_earlier_take_landing_in_a_later_sheds_window_is_no_loss(rig):
    """Orange takes an idle segment of 0.5 GB of zero-copy layers priced
    with 7.5 GB of KV room, whose teardown is slow, and 3.25 GB of a 7 GB
    local cache. The next tick sheds the cache's other 3.75 GB, and the
    segment lands before the tick after. That shed is measured by the
    3.75 GB it freed: the segment's landing takes nothing off it, and no
    row fails."""
    seg = _peer_segment(rig, "/peer0.gguf", 0.5, kv_gb=7.5)
    g, box, failed = _governed(rig, [seg], head_gb=19)
    _local_cache(rig, box, 7)
    _retires(rig)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        gov._governor_tick(g)
        assert not rig.pool._in_pool(seg) and gov._STATS["orange_evictions"] == 1
        gov._governor_tick(g)
        assert gov._STATS["orange_evictions"] == 2
    assert seg.gone.is_set() and cm.peer_pending_bytes() == 0
    box.head -= 12 * GB
    gov._governor_tick(g)
    assert gov._STATS["last_recovered_bytes"] == int(3.75 * GB)
    assert st.band == gov.ORANGE and failed == []


def test_a_teardown_coming_back_is_the_sheds_recovery_while_orange_holds(rig):
    """Orange sheds half of two idle 1 GB peer segments, too little to
    leave its test. The next tick measures the 1 GB still tearing down as
    the shed's recovery: orange sheds again, the other segment, and no row
    fails."""
    segs = [_peer_segment(rig, f"/peer{i}.gguf", 1) for i in range(2)]
    g, _, failed = _governed(rig, segs, head_gb=26)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        gov._governor_tick(g)
        assert st.band == gov.ORANGE and not rig.pool._in_pool(segs[0])
        gov._governor_tick(g)
        assert gov._STATS["last_recovered_bytes"] == 1 * GB
        assert st.band == gov.ORANGE and failed == []
        assert gov._STATS["orange_evictions"] == 2
        assert not rig.pool._in_pool(segs[1])


@pytest.mark.parametrize("zero_copy", [True, False], ids=["zero-copy", "copies"])
def test_a_landed_segments_bytes_are_the_sheds_recovery(rig, zero_copy):
    """The segment orange took tears down before the next tick: its
    zero-copy weights leave the weight estimate, which MLX's active bytes
    never held, or its copies leave MLX's active bytes. Either is the
    shed's recovery: orange, which still holds, sheds again, and no row
    fails."""
    segs = [_peer_segment(rig, f"/peer{i}.gguf", 1, zero_copy=zero_copy)
            for i in range(2)]
    g, _, failed = _governed(rig, segs, head_gb=26)
    st = gov._state(g)
    gov._governor_tick(g)
    _landed()
    assert segs[0].gone.is_set() and cm.peer_pending_bytes() == 0
    gov._governor_tick(g)
    assert gov._STATS["last_recovered_bytes"] == 1 * GB
    assert st.band == gov.ORANGE and failed == []
    assert gov._STATS["orange_evictions"] == 2


@pytest.mark.parametrize("load_gb", [0, 3])
def test_a_model_loading_in_a_sheds_window_is_no_loss_of_the_sheds(
        rig, load_gb):
    """Orange takes an idle 1 GB peer segment, whose teardown is slow, and
    a model of ``load_gb`` of zero-copy weights loads before the next
    tick. The shed is measured by the 1 GB it took: the load is no loss of
    the shed's, and no row fails."""
    segs = [_peer_segment(rig, f"/peer{i}.gguf", 1) for i in range(2)]
    g, _, failed = _governed(rig, segs, head_gb=26)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        gov._governor_tick(g)
        assert st.band == gov.ORANGE
        pd.note_untracked_weights(load_gb * GB, key=("layers", "/local.gguf"))
        gov._governor_tick(g)
        assert gov._STATS["last_recovered_bytes"] == 1 * GB
        assert st.band == gov.ORANGE and failed == []


def test_a_model_unloading_is_no_recovery_of_a_shed_that_freed_nothing(rig):
    """Orange takes the only idle peer segment, whose teardown is slow.
    The next shed frees nothing, the registered cache dry, and retires a
    row; a model's 4 GB of zero-copy weights unload meanwhile, and other
    memory grows by as much. The unload is not that shed's: it measures
    no recovery, goes red and fails the largest row."""
    pd.set_untracked_weights_owner("local")
    pd.note_untracked_weights(4 * GB, key=("layers", "/local.gguf"))
    pd.set_untracked_weights_owner(None)
    seg = _peer_segment(rig, "/peer0.gguf", 1)
    gov._REG["dry"] = (lambda: 0, lambda f: 0)
    g, box, failed = _governed(rig, [seg], head_gb=20)
    _retires(rig)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        gov._governor_tick(g)
        assert st.band == gov.ORANGE and not rig.pool._in_pool(seg)
        gov._governor_tick(g)
        assert st.band == gov.ORANGE and failed == []
        assert st.shed_peer_from is None and cm.peer_pending_bytes() == 1 * GB
        pd.forget_untracked_weights("local")
        box.head -= 4 * GB
        gov._governor_tick(g)
        assert gov._STATS["last_recovered_bytes"] == 0
        assert st.band == gov.RED and failed == [0]


def test_a_take_that_counts_as_used_again_is_no_loss_of_a_later_shed(rig):
    """Orange takes one idle 1 GB peer segment and then the other, neither
    teardown ending. The first take outlasts the drain limit before the
    second shed's measure and counts as used again: that is no loss of
    the second shed's, which reads its own 1 GB, and no row fails."""
    segs = [_peer_segment(rig, f"/peer{i}.gguf", 1) for i in range(2)]
    g, box, failed = _governed(rig, segs, head_gb=26)
    _retires(rig)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        gov._governor_tick(g)
        gov._governor_tick(g)
        assert gov._STATS["orange_evictions"] == 2
        for t in rig.pool._takes:
            if t.key is segs[0]:
                t.at -= 1e6
        assert cm.peer_pending_bytes() == 1 * GB
        box.head += 1 * GB
        gov._governor_tick(g)
        assert gov._STATS["last_recovered_bytes"] == 1 * GB
        assert st.band != gov.RED and failed == []


def test_a_take_that_hangs_past_the_drain_limit_is_no_recovery(rig):
    """Orange takes the only idle peer segment, 1 GB of zero-copy layers,
    and its teardown hangs past the drain limit before the next tick: its
    bytes count as used again, in the headroom and in the shed's measure.
    The shed recovered nothing, goes red and fails the largest row."""
    seg = _peer_segment(rig, "/peer0.gguf", 1)
    gov._REG["dry"] = (lambda: 0, lambda f: 0)
    g, _, failed = _governed(rig, [seg], head_gb=26)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        gov._governor_tick(g)
        assert st.band == gov.ORANGE and not rig.pool._in_pool(seg)
        for t in rig.pool._takes:
            t.at -= 1e6
        assert cm.peer_pending_bytes() == 0
        gov._governor_tick(g)
        assert gov._STATS["last_recovered_bytes"] == 0
        assert st.band == gov.RED and failed == [0]


@pytest.mark.parametrize("zero_copy", [True, False], ids=["zero-copy", "copies"])
def test_a_teardown_never_counts_a_segments_bytes_twice(rig, zero_copy):
    """A shed segment's take counts its copies and caches only until its
    host drops them, and has landed before its zero-copy weights leave
    the weight estimate: no read sees bytes gone from memory and still
    coming back."""
    _peer_segment(rig, "/peer0.gguf", 1, zero_copy=zero_copy)
    seen = []
    forget, snaps = pd.forget_untracked_weights, rig.pool._forget_snapshots

    def at_forget(owner):
        seen.append(("weights", pd.untracked_weight_bytes(), cm.peer_pending_bytes()))
        forget(owner)

    def at_snaps(entry):
        seen.append(("dropped", pd.untracked_weight_bytes(), cm.peer_pending_bytes()))
        snaps(entry)
    rig.mp.setattr(pd, "forget_untracked_weights", at_forget)
    rig.mp.setattr(rig.pool, "_forget_snapshots", at_snaps)
    assert cm.evict_peer_bytes(4 * GB, owner=cm.Shed()) == (0, 1 * GB)
    _landed()
    w = 1 * GB if zero_copy else 0
    assert seen == [("dropped", w, w), ("weights", w, 0)]


@pytest.mark.parametrize("held", ["nothing", "a load's teardown"])
def test_a_shed_that_frees_nothing_still_goes_red(rig, held):
    """Orange's shed frees nothing: the registered cache gives no byte back.
    Bytes a load took from the peer segments and still tears down are not
    the shed's, in the headroom or in its measure: the next tick measures
    no recovery, goes red and fails the largest row."""
    segs = [_peer_segment(rig, "/peer0.gguf", 4)] if held != "nothing" else []
    gov._REG["dry"] = (lambda: 0, lambda f: 0)
    g, _, failed = _governed(rig, segs)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        if segs:
            assert cm.evict_peer_bytes(4 * GB, owner=object()) == (0, 4 * GB)
        gov._governor_tick(g)
        assert st.band == gov.ORANGE
        gov._governor_tick(g)
        assert gov._STATS["last_recovered_bytes"] == 0
        assert st.band == gov.RED and failed == [0]


def _lands_at_read(rig, at):
    """Hold the teardowns of the segments the governor takes, and let the
    ones taken so far run to their end right after the ``at``-th read of
    memory this thread makes: the headroom, MLX's active bytes, the memory
    not wired, or the peer bytes coming back. Ones taken later are held
    again. Call after ``_governed``. Returns the function that lets every
    one go."""
    gate = {"now": threading.Event()}
    me = threading.current_thread()
    reads = {"n": 0}

    def seam(name):
        if (name == "teardown"
                and threading.current_thread().name == "gmlx-segment-shed"):
            assert gate["now"].wait(30)

    def wrap(fn):
        def read(*a, **k):
            v = fn(*a, **k)
            if threading.current_thread() is me:
                reads["n"] += 1
                if reads["n"] == at:
                    gate["now"].set()
                    _landed()
                    gate["now"] = threading.Event()
            return v
        return read
    for mod, name in ((_mem_policy, "_headroom_and_ws"),
                      (_mem_policy, "_kernel_unwired"),
                      (gov.mx, "get_active_memory"),
                      (cm, "peer_pending_bytes"), (cm, "peer_shed_figures"),
                      (cm, "peer_unlanded_weights")):
        fn = getattr(mod, name, None)
        if fn is not None:
            rig.mp.setattr(mod, name, wrap(fn))
    rig.pool._seam = seam

    def release():
        gate["now"].set()
        _landed()
        rig.pool._seam = None
    return release


@pytest.mark.parametrize("at", range(1, 14))
@pytest.mark.parametrize("zero_copy", [True, False], ids=["zero-copy", "copies"])
@pytest.mark.parametrize("read", ["measure", "headroom", "floor", "red"])
def test_a_teardown_ending_between_two_reads_of_memory_is_no_loss(
        rig, read, zero_copy, at):
    """A shed segment's teardown ends between two reads of memory, wherever
    it falls: its bytes count as freed in at least one of them, never in
    neither. ``measure``: orange holds after taking one of two idle 1 GB
    segments, and the next tick's measure reads the shed's 1 GB at least.
    ``headroom``: orange took one of two 4 GB segments, enough to leave
    its test, and sheds no more. ``floor``: the kernel floor's reclaim
    takes one of two 5 GB segments, clears the floor, and the next sample
    takes no more. ``red``: red's reclaim takes a 4 GB segment and the
    headroom it reads again counts it. No row fails in any."""
    if read == "red":
        segs = [_peer_segment(rig, "/peer0.gguf", 4, zero_copy=zero_copy)]
        g, _, failed = _governed(rig, segs, head_gb=8)
        g._kq_admit_kv_rates = {"k": {"rate": 5e9, "window": None}}
        gov._state(g).obs_delta_ema = 2e9
    else:
        gb, head, kernel, floor = {"measure": (1, 26, 40, 0),
                                   "headroom": (4, 28, 40, 0),
                                   "floor": (5, 100, 1.9, 4)}[read]
        segs = [_peer_segment(rig, f"/peer{i}.gguf", gb, zero_copy=zero_copy)
                for i in range(2)]
        g, _, failed = _governed(rig, segs, head_gb=head, kernel_gb=kernel,
                                 floor_gb=floor)
    st = gov._state(g)
    release = _lands_at_read(rig, at)
    try:
        gov._governor_tick(g)
        if read == "floor":
            assert "kernel floor reclaim" in gov._STATS["last_action"]
        if read != "red":
            assert not rig.pool._in_pool(segs[0])
            assert rig.pool._in_pool(segs[1])
            gov._governor_tick(g)
    finally:
        release()
    assert failed == []
    if read == "measure":
        assert gov._STATS["last_recovered_bytes"] >= 1 * GB
        assert st.band == gov.ORANGE
    elif read == "red":
        assert "shed skipped" in gov._STATS["last_action"]
    else:
        assert rig.pool._in_pool(segs[1])
    if read == "headroom":
        assert st.band != gov.RED and gov._STATS["orange_evictions"] == 1
    if read == "floor":
        assert st.floor_prev is None


def test_a_segment_whose_teardown_would_free_nothing_is_not_taken(rig):
    """An idle peer segment whose zero-copy layers a model of this Mac's
    own maps too, and which holds no cache: its teardown would free
    nothing, so no shed takes it."""
    seg = _peer_segment(rig, "/peer0.gguf", 1)
    pd.set_untracked_weights_owner("local")
    pd.note_untracked_weights(1 * GB, key=("layers", "/peer0.gguf"))
    pd.set_untracked_weights_owner(None)
    assert cm.peer_reclaimable_bytes() == 0
    assert cm.evict_peer_bytes(4 * GB, owner=cm.Shed()) == (0, 0)
    assert rig.pool._in_pool(seg)


def test_a_shed_segments_copies_count_until_its_host_cleared_mlxs_cache(rig):
    """A shed segment's layers held as copies count as coming back until
    its host has let go of them and cleared MLX's cache: a gate that waits
    for the shed's bytes measures after both."""
    import gmlx.cluster.host as host_mod

    _peer_segment(rig, "/peer0.gguf", 1, zero_copy=False)
    seen = []
    clear = host_mod._clear_cache

    def at_clear():
        seen.append(rig.pool.shed_segment_bytes())
        clear()
    rig.mp.setattr(host_mod, "_clear_cache", at_clear)
    assert cm.evict_peer_bytes(4 * GB, owner=cm.Shed()) == (0, 1 * GB)
    _landed()
    assert seen == [1 * GB] and cm.peer_pending_bytes() == 0


def test_a_red_reclaim_met_by_a_teardown_coming_back_fails_no_row(rig):
    """Next-tick demand passes the headroom: red takes every peer byte
    first, an idle 4 GB segment whose teardown is slow. The headroom it
    reads again counts those bytes as freed, so no row fails."""
    seg = _peer_segment(rig, "/peer0.gguf", 4)
    g, _, failed = _governed(rig, [seg], head_gb=8)
    g._kq_admit_kv_rates = {"k": {"rate": 5e9, "window": None}}
    gov._state(g).obs_delta_ema = 2e9
    with _teardowns_held(rig.pool):
        gov._governor_tick(g)
        assert gov._state(g).band == gov.RED and not rig.pool._in_pool(seg)
        assert failed == [] and "shed skipped" in gov._STATS["last_action"]


def test_the_kernel_floor_counts_a_teardown_coming_back_as_freed(rig):
    """The memory not wired dips under the 4 GB floor. The reclaim takes
    its deficit, the least recently used idle 5 GB peer segment, whose
    teardown is slow, and counts it as freed: the reclaim clears the floor.
    The next tick reads the same, the segment still tearing down, and
    neither sheds again nor fails a row."""
    segs = [_peer_segment(rig, f"/peer{i}.gguf", 5) for i in range(2)]
    g, _, failed = _governed(rig, segs, head_gb=100, kernel_gb=1.9,
                             floor_gb=4.0)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        gov._governor_tick(g)
        assert "kernel floor reclaim" in gov._STATS["last_action"]
        assert st.floor_prev is None and not rig.pool._in_pool(segs[0])
        gov._governor_tick(g)
        assert failed == [] and rig.pool._in_pool(segs[1])
        assert st.floor_prev is None


def test_at_wired_limit_0_a_teardown_coming_back_is_no_floor_reclaim(rig):
    """At wired limit 0 a peer segment's bytes read as unwired already, so
    its teardown coming back moves the memory not wired by nothing. A dip
    under the floor still takes peer bytes first: the least recently used
    segment covers its deficit and the other stays. The take does not
    read as reclaimed: the stable breach holds, and no row fails."""
    segs = [_peer_segment(rig, f"/peer{i}.gguf", 5) for i in range(2)]
    g, _, failed = _governed(rig, segs, head_gb=100, kernel_gb=1.9,
                             floor_gb=4.0, raised=False)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        gov._governor_tick(g)
        assert "kernel floor reclaim" not in gov._STATS["last_action"]
        assert cm.peer_pending_bytes() == 5 * GB
        assert not rig.pool._in_pool(segs[0]) and rig.pool._in_pool(segs[1])
        assert st.floor_prev is not None and failed == []


@pytest.mark.parametrize("server", ["none", "own-models-only"])
def test_no_cluster_means_todays_tick(rig, server):
    """With no segment hosted and no snapshot store, a shed is measured by
    MLX's active bytes alone, as without a cluster: another model's
    weights leaving the zero-copy weight bytes between the ticks are no
    recovery of the shed's. Orange's shed of a cache that gives nothing
    back reads the active bytes' growth, goes red and fails the largest
    row; the kernel floor reads the sample as it is."""
    if server == "none":
        rig.mp.setattr(cm, "_pool", lambda: None)
    else:
        acquire(rig.pool, "/own.gguf")
    pd.set_untracked_weights_owner("local")
    pd.note_untracked_weights(4 * GB, key=("layers", "/local.gguf"))
    pd.set_untracked_weights_owner(None)
    gov._REG["dry"] = (lambda: 0, lambda f: 0)
    g, box, failed = _governed(rig, floor_gb=4.0)
    st = gov._state(g)
    assert gov._shed_pending() == 0
    gov._governor_tick(g)
    assert st.band == gov.ORANGE and st.shed_peer_from is None
    pd.forget_untracked_weights("local")
    box.head -= 4 * GB
    box.active += 0.1e9
    gov._governor_tick(g)
    assert gov._STATS["last_recovered_bytes"] == int(-0.1e9)
    assert gov._STATS["kernel_unwired_bytes"] == int(40 * GB)
    assert st.band == gov.RED and failed == [0]


def test_a_segment_taken_after_its_snapshot_counts_the_snapshot_once(rig):
    """An idle peer segment of 1 GB of zero-copy layers holds a prefix
    snapshot a finished request left. A shed takes the snapshot, whose
    drop waits behind the segment's thread, then the segment: the bytes
    coming back are the snapshot's once and the segment's weights, and
    the segment counts no KV room it never held."""
    from gmlx.cluster.host import PeerSnapshots
    from test_residency_segment import _snapshots_only

    seg = _peer_segment(rig, "/peer0.gguf", 1, kv_gb=7)
    _snapshots_only(seg)
    snap = seg.segment.cache_bytes
    assert snap > 0 and seg.snapshot_bytes == snap
    rig.mp.setattr(cm, "_snapshots", PeerSnapshots(rig.pool))
    assert cm.peer_reclaimable_bytes() == snap + 1 * GB
    go = threading.Event()
    assert seg.segment.post(lambda: go.wait(30))
    try:
        assert cm.evict_peer_bytes(1, owner=cm.Shed()) == (0, snap)
        assert cm.evict_peer_bytes(4 * GB, owner=cm.Shed()) == (0, 1 * GB)
        assert cm.peer_pending_bytes() == snap + 1 * GB
    finally:
        go.set()
        _landed()
    assert cm.peer_pending_bytes() == 0


# H6: When a join fits raw headroom (projected <= gate_head) yet exceeds the
# governed ceiling and starts an async peer segment teardown, admit_gate must
# defer until the teardown lands instead of admitting immediately.

def test_a_join_over_governed_budget_fitting_raw_headroom_waits_for_peer_teardown(rig):
    _, segs = _peers(rig, segs=(4,))
    # projected 3 GB <= gate_head 5 GB, while governor free is 1 GB (2 GB short).
    g, _ = _join(rig, 3, 1, segs=segs, gate_head_gb=5.0)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        _pass(rig, g)
        assert g.admitted == []
        assert st.shortfall_pending == {1}
        assert gov.shortfall_waiting(g, [1])
        assert not rig.pool._in_pool(segs[0])
        _pass(rig, g)
        assert g.admitted == []
    assert segs[0].gone.is_set()
    _pass(rig, g)
    assert g.admitted == [1]
    assert st.shortfall_pending is None
    assert not gov.shortfall_waiting(g, [1])


# M23: _retire_largest clears st.shed_peer_from so a prior orange evict's peer
# recovery cannot mask a zero-recovery retire and delay RED escalation.

def test_retire_largest_clears_shed_peer_from(rig, monkeypatch):
    from gmlx.serve import tick_guard as tg

    g = FakeGen(rows=1)
    st = gov._state(g)
    st.shed_peer_from = cm.Shed()
    tg_st = tg._state(g)
    monkeypatch.setattr(tg, "_pick_victim", lambda gen, s, **kw: 1)
    monkeypatch.setattr(tg, "_rebuild_row", lambda gen, s, v: True)
    monkeypatch.setattr(gov.mx, "get_active_memory", lambda: 10 * GB)
    out = gov._retire_largest(g, st)
    assert out is gov.RetireOutcome.RETIRED
    assert st.shed_measure_from == float(10 * GB)
    assert st.shed_peer_from is None
    assert tg_st.last_victim == 1


# shortfall_deferred_uids persists across probes from other joins and across
# want growth (room < want) while the first join's peer teardown is in flight.

def test_shortfall_waiting_survives_want_growth_and_other_join_probe(rig):
    _, segs = _peers(rig, segs=(4,))
    # Join [1] needs 3 GB (<= 5 GB gate_head), governor free is 1 GB -> 2 GB short.
    g, box = _join(rig, 3, 1, segs=segs, gate_head_gb=5.0)
    with _teardowns_held(rig.pool):
        _pass(rig, g)
        assert g.admitted == []
        assert gov.shortfall_waiting(g, [1])
        import gmlx.serve.admit_gate as ag

        assert "waiting for peer teardown" in ag._LAST_DEFER
        # Another requeued join [2] probes cover_admission_shortfall -> must not clear [1].
        assert not gov.cover_admission_shortfall(g, 3 * GB, 0.0, uids=[2])
        assert gov.shortfall_waiting(g, [1])
        # Free memory drops and want grows so room < want (4 GB pending < 6 GB needed).
        box.free = 0.0
        box.projected = 6 * GB
        box.gate_head = 8 * GB
        _pass(rig, g)
        assert g.admitted == []
        assert gov.shortfall_waiting(g, [1])


def test_governor_records_kernel_unwired_bytes_including_pending_shed(rig):
    """_STATS['kernel_unwired_bytes'] records the effective unwired memory
    after adding _shed_pending_wired()."""
    g, box, _failed = _governed(rig, floor_gb=4.0)
    box.kernel = 3 * GB
    rig.mp.setattr(_mem_policy, "_shed_pending_wired", lambda: 2 * GB)
    gov._governor_tick(g)
    assert gov._STATS["kernel_unwired_bytes"] == int(5 * GB)
