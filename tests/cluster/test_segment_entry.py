"""A segment another Mac placed here: an entry of this Mac's pool that is
none of its models, loaded over a real link from a tiny GGUF, its cache
ops run on real per-layer caches on its own thread, and torn down there.
CPU only: the link is loopback, the chat models are the pool tests' fake
stock loads, and every GGUF is minted for the test."""
from __future__ import annotations

import importlib
import os
import threading
import time
from types import SimpleNamespace

import pytest

import mlx.core as mx

from gmlx.cache.kv_cache import KVCache
from gmlx.cluster import host as host_mod
from gmlx.cluster import protocol as P
from gmlx.cluster.errors import ClusterLinkError, ClusterRemoteError, Status
from gmlx.cluster.host import Hosting, SegmentHost, SegmentSpec, resolve_in
from gmlx.cluster.identity import gguf_identity
from gmlx.cluster.link import Timeouts
from gmlx.cluster.protocol import Op
from gmlx.cluster.segment import Segment, held_bytes
from gmlx.gen import prefill_decay as pd
from gmlx.load import loader as loader_mod
from gmlx.load import populate
from gmlx.load.loader import segment_source_key, weights_source_key
from gmlx.serve.residency import SEGMENT_KIND
from test_loader_api import _HD, _HID, _KV, _mint_tiny_llama
from test_residency import GB, acquire, make_pool, resident

pytestmark = pytest.mark.host_gb(64)


@pytest.fixture(scope="module")
def gguf(tmp_path_factory):
    path = tmp_path_factory.mktemp("segment") / "tiny.gguf"
    _mint_tiny_llama(str(path), q8_0=True, untied=True, layers=4)
    return str(path), gguf_identity(str(path))


# The entry in the pool.

class _Layers:
    @staticmethod
    def make_cache(owner, start, end):
        return [KVCache() for _ in range(start, end)]

    @staticmethod
    def hidden_dims(owner):
        return 32, None


def _stub_segment(pool, path, gb=4.0, teardown=None):
    seen: list = []

    def loader(spec):
        seen.append(threading.current_thread().name)
        return SimpleNamespace(), _Layers()
    spec = SegmentSpec(path=path, identity="ab" * 32, segment=Segment(2, 4, 4),
                       model_type="llama", weight_bytes=int(gb * GB), kv_bytes=0,
                       loader=loader)
    entry = pool.acquire(path, None, SEGMENT_KIND, cache_key_extra=(2, 4), build_spec=spec)
    pool.release(entry)
    return entry, seen


def test_a_segment_is_none_of_this_macs_models(monkeypatch):
    """A model and a segment of the same file: every lookup of a model of
    this Mac finds the model, and the views of the server's models and
    its requests in flight leave the segment out."""
    proxy, pool, _ = make_pool(64, {"/m.gguf": 4})
    model = acquire(pool, "/m.gguf")
    seg, _ = _stub_segment(pool, "/m.gguf")
    seg.busy = 1                                 # a live request cache of another Mac
    assert proxy._last_entry is model
    assert pool.resident_adapter("/m.gguf") is None      # the model's, which has none
    assert pool.resident_chat_entry("/m.gguf", ()) is model
    assert pool.load_entry("/m.gguf", None) is model
    assert pool.resident_entry("/m.gguf") is model
    assert pool.busy_paths() == []
    assert pool.evict("/m.gguf") and pool.resident_entry("/m.gguf") is None
    assert pool.resident_chat_entry("/m.gguf", ()) is None
    assert pool.load_entry("/m.gguf", None) is not seg
    assert pool.resident_adapter("/m.gguf") is None
    assert [r["kind"] for r in pool.stats()["resident"]] == ["segment"]

    from fastapi.testclient import TestClient

    import gmlx.serve.patches as sp
    from gmlx.serve import queue_cap
    from gmlx.serve.patches import capacity_routes, routes

    pkg = importlib.import_module("gmlx._vendor.mlx_vlm.server")
    monkeypatch.setattr(pkg, "_kq_residency_pool", pool, raising=False)
    assert queue_cap.concurrency_stats()["in_flight"] == 0
    assert routes._resident_models_view() == []
    assert not capacity_routes._any_model_has_headroom(4)
    # An unload of every model says the segment in use stays.
    from gmlx.serve.patches import _common

    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    saved = _common._snapshot_routes(app)
    try:
        sp.install_pool_aware_unload()
        r = TestClient(app).post("/unload")
        assert r.json() == {"status": "busy", "skipped_busy": [],
                            "skipped_segments": [{"file": "m.gguf", "start": 2, "end": 4}]}
        assert not seg.gone.is_set()
        seg.busy = 0
        assert TestClient(app).post("/unload").json() == {"status": "success"}
    finally:
        _common._restore_routes(app, saved)
    assert seg.gone.is_set()


def test_a_segment_loads_and_tears_down_on_its_own_thread(monkeypatch):
    _, pool, _ = make_pool(64, {})
    drops = []
    real = SegmentHost._drop

    def drop(self):
        drops.append(threading.current_thread().name)
        real(self)
    monkeypatch.setattr(SegmentHost, "_drop", drop)
    seg, loads = _stub_segment(pool, "/m.gguf")
    name = seg.segment._thread.name
    assert loads == [name] and threading.current_thread().name != name
    assert not seg.gone.is_set()
    assert pool.clear()
    assert drops == [name] and seg.gone.is_set() and not seg.segment._thread.is_alive()


def test_a_segments_thread_is_stopped_at_exit_and_one_still_running_is_named(
        monkeypatch, caplog):
    """The thread runs the model's layers, so the exit stops it before the
    interpreter finalizes, as it stops a generation worker: a forward that
    outlasts the join leaves it named, and the exit ends the process
    before finalizing rather than with that thread alive. An idle one
    ends at once."""
    from gmlx.serve import exit_join

    monkeypatch.setattr(exit_join, "_stops", [])
    monkeypatch.setattr(exit_join, "_left", False)
    monkeypatch.setattr(exit_join, "_exiting", False)
    monkeypatch.setattr(exit_join, "_JOIN_S", 1.0)
    _, pool, _ = make_pool(64, {})
    busy, _ = _stub_segment(pool, "/m.gguf")
    idle, _ = _stub_segment(pool, "/n.gguf")
    assert [r[0]() for r in exit_join._stops] == [host_mod._AT_EXIT.stop]
    assert not host_mod._AT_EXIT.loading()
    running, release = threading.Event(), threading.Event()
    busy.segment.post(lambda: (running.set(), release.wait(60)))
    assert running.wait(60)
    exit_join._stop_all()
    assert exit_join._left and busy.segment._thread.is_alive()
    assert not idle.segment._thread.is_alive() and idle.segment.stopped
    assert "the thread of layers 2-4 of m.gguf still runs at exit" in caplog.text
    assert "of n.gguf still runs" not in caplog.text
    release.set()
    busy.segment._thread.join(60)
    assert not busy.segment._thread.is_alive() and busy.segment.stopped
    pool.clear()


@pytest.fixture
def exiting(monkeypatch):
    from gmlx.serve import exit_join

    monkeypatch.setattr(exit_join, "_stops", [])
    monkeypatch.setattr(exit_join, "_left", False)
    monkeypatch.setattr(exit_join, "_exiting", False)
    monkeypatch.setattr(exit_join, "_JOIN_S", 1.0)
    return exit_join


def test_with_one_segment_loading_at_exit_the_others_are_joined_and_it_alone_is_named(
        exiting, caplog):
    """A load does not stop, so the exit does not wait for it; the idle
    segments still end and none of them is named as still running."""
    _, pool, _ = make_pool(64, {})
    loading, _ = _stub_segment(pool, "/m.gguf")
    idle, _ = _stub_segment(pool, "/n.gguf")
    running, release = threading.Event(), threading.Event()
    loading.segment.post(lambda: (running.set(), release.wait(60)))
    assert running.wait(60)
    loading.segment._loading = True
    assert host_mod._AT_EXIT.loading()
    exiting._stop_all()
    assert exiting._left and not idle.segment._thread.is_alive()
    assert "still runs at exit" not in caplog.text
    assert "layers 2-4 of m.gguf still load at exit" in caplog.text
    loading.segment._loading = False
    release.set()
    loading.segment._thread.join(60)
    assert not loading.segment._thread.is_alive()
    pool.clear()


def test_segment_threads_are_told_to_end_before_an_earlier_worker_is_joined(exiting):
    """A worker registered first that takes the joins' time leaves the
    segments none of their own; told to end at the exit's start, they
    have ended by then."""
    _, pool, _ = make_pool(64, {})
    seen: list = []

    class Worker:
        def stop(self, timeout):
            seg.segment._thread.join(5)
            seen.append(seg.segment._thread.is_alive())
            return True
    worker = Worker()
    exiting.stop_at_exit(worker.stop)
    seg, _ = _stub_segment(pool, "/m.gguf")
    exiting._stop_all()
    assert seen == [False] and not exiting._left
    pool.clear()


def test_a_segment_thread_that_ends_on_an_error_fails_the_ops_queued_on_it(monkeypatch,
                                                                         caplog):
    """The phase reset after an op raises, which ends the thread: its
    caller has the op's answer, the op queued behind it and every later
    one fail SegmentGone, the host is stopped, and one line says so."""
    from gmlx.serve import cb_phase

    host = SegmentHost(SegmentSpec(path="/m.gguf", identity="ab" * 32,
                                   segment=Segment(2, 4, 4), model_type="llama",
                                   weight_bytes=0, kv_bytes=0))
    queued = host_mod._Job(lambda: "never runs", None)

    def first():
        # On the segment's thread: an op of another link arrives meanwhile.
        host._jobs.put(queued)
        return "ran"

    def idle():
        raise RuntimeError("the phase reset failed")

    monkeypatch.setattr(cb_phase, "idle", idle)
    with caplog.at_level("ERROR", logger=host_mod.__name__):
        assert host.call(first) == "ran"
        assert queued.done.wait(60)
        host._thread.join(60)
    assert isinstance(queued.error, host_mod.SegmentGone) and queued.result is None
    assert host.stopped and not host._thread.is_alive()
    with pytest.raises(host_mod.SegmentGone):
        host.call(lambda: None)
    host.stop()
    (line,) = [r.getMessage() for r in caplog.records if r.name == host_mod.__name__]
    assert line == ("cluster: the thread of layers 2-4 of m.gguf ended on an error, so this "
                    "Mac drops them")


@pytest.mark.parametrize("kind", ["segment", "chat"])
def test_gone_is_set_when_a_teardown_raises(monkeypatch, kind):
    _, pool, _ = make_pool(64, {"/m.gguf": 4})
    if kind == "segment":
        entry, _ = _stub_segment(pool, "/s.gguf")
        monkeypatch.setattr(SegmentHost, "stop", lambda self: 1 / 0)
    else:
        entry = acquire(pool, "/m.gguf")
        monkeypatch.setattr(type(pool), "_teardown_chat", lambda self, e: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        pool.clear()
    assert entry.gone.is_set() and resident(pool) == set() and pool._tearing == 0
    if kind == "segment":
        monkeypatch.undo()
        entry.segment.stop()


# Over a link.

@pytest.fixture
def follower(nodes, gguf, tmp_path):
    """``(link, pool, hosting)``: beta hosts segments of the tiny GGUF for
    alpha, in a pool of 64 GB with one 4 GB model of its own."""
    a, b = nodes
    path, _ident = gguf
    _, pool, _ = make_pool(64, {"/own.gguf": 4})
    hosting = Hosting(b.listener, pool, resolve_in([str(tmp_path), path.rsplit("/", 1)[0]]))
    f = SimpleNamespace(a=a, b=b, link=a.link_to(b), pool=pool, hosting=hosting, path=path,
                        ident=_ident)
    yield f
    f.link.bye()
    b.settle()
    pool.clear()
    hosting.close()


def _load(f, start=2, end=4, kv=1 << 20, link=None, **kw):
    meta = {"identity": f.ident, "file": "tiny.gguf", "start": start, "end": end,
            "kv_bytes": kv}
    return (link or f.link).request(Op.LOAD, meta=meta, **kw)


def _segments(pool):
    return [e for e in pool._entries.values() if e.kind == SEGMENT_KIND]


def _fill(entry, handle, rows=1, tokens=4):
    """What a forward leaves in a cache: K and V for ``tokens`` more."""
    host = entry.segment

    def run():
        for c in host.held[handle].caches:
            k = mx.random.normal((rows, _KV, tokens, _HD))
            c.update_and_fetch(k, k + 1)
            mx.eval(c.state)
    host.call(run)


def test_a_load_over_a_link_holds_real_caches_and_counts_the_live_ones(follower):
    f = follower
    reply = _load(f)
    mid = reply.model
    (seg,) = _segments(f.pool)
    want = held_bytes([f.path], Segment(2, 4, 4))
    assert mid == reply.meta["model"] == 1 and reply.meta["weight_bytes"] == want
    assert seg.footprint == want and seg.segment.links == 1 and seg.ttl is None
    assert _load(f).model == mid and _segments(f.pool) == [seg]     # LOAD is idempotent

    batch = f.link.request(Op.CACHE_MAKE, model=mid, meta={"batch": True,
                                                            "left_padding": [1, 0]})
    hb = batch.meta["handle"]
    assert batch.handle == hb and P.handle_epoch(hb) == f.link.epoch
    assert [type(c).__name__ for c in seg.segment.held[hb].caches] == ["BatchKVCache"] * 2
    row = f.link.request(Op.CACHE_MAKE, model=mid, meta={"batch": False}).meta["handle"]
    _fill(seg, hb, rows=2, tokens=5)
    _fill(seg, row, tokens=3)
    assert seg.busy == 2
    out = f.link.request(Op.CACHE_EXTEND, meta={"handles": [hb, row]}).meta
    assert out["size"] == 5 and out["bytes"] > 0
    out = f.link.request(Op.CACHE_FILTER, handle=hb, meta={"rows": [0, 2]}).meta
    assert out["size"] == 4
    # The prefix cache's store of a finished row: the snapshot it stores
    # does not count.
    one = f.link.request(Op.CACHE_EXTRACT, handle=hb, meta={"row": 1}).meta["handle"]
    stored = f.link.request(Op.CACHE_CLONE, handle=one, meta={"snapshot": True}).meta["handle"]
    assert seg.busy == 3            # the batch, the row extended into it, the row extracted
    for h in (one, row):
        f.link.queue_free(h)
    assert f.link.stat().meta["segments"][0]["handles"] == 2     # after the frees
    assert seg.busy == 1 and seg.segment.live == 1
    with pytest.raises(ClusterRemoteError) as e:
        f.link.request(Op.CACHE_CLONE, handle=hb, meta={"snapshot": True})
    assert e.value.status == Status.E_REFUSED and "clone refuses" in e.value.message
    f.link.queue_free(hb)
    st = f.link.stat()
    (fields,) = st.meta["segments"]
    assert fields == {"identity": f.ident, "file": "tiny.gguf", "start": 2, "end": 4,
                      "weight_bytes": want, "kv_bytes": 1 << 20,
                      "cache_bytes": seg.segment.cache_bytes, "handles": 1, "live": 0,
                      "links": 1, "draining": False}
    assert st.stats.cache_bytes == fields["cache_bytes"] > 0 and seg.busy == 0
    assert stored in seg.segment.held


def test_a_segment_is_in_its_decode_phase_only_while_a_row_is_in_flight(follower):
    """A decode step on a segment puts its thread in its decode phase,
    which sets the caps of a prefill beside it (``gmlx.serve.cb_phase``),
    and the thread stays in it while a row's cache lives. Once the
    request frees its rows, the thread leaves it."""
    from gmlx.serve import cb_phase

    f = follower
    mid = _load(f).model
    (seg,) = _segments(f.pool)
    thread = seg.segment._thread
    h = f.link.request(Op.CACHE_MAKE, model=mid, meta={"batch": False}).meta["handle"]
    assert thread not in cb_phase._state["decoders"]
    seg.segment.call(lambda: None, phase="decode")
    assert thread in cb_phase._state["decoders"]
    # Another op on the live row keeps it there.
    f.link.request(Op.CACHE_RESERVE, handle=h, meta={"tokens": 8})
    assert thread in cb_phase._state["decoders"]
    f.link.queue_free(h)
    assert f.link.stat().meta["segments"][0]["live"] == 0       # after the free
    assert thread not in cb_phase._state["decoders"]


def test_a_cache_op_that_names_the_load_phase_leaves_the_decode_phase_alone(follower):
    """Only a segment's own load drops its thread's caps: a peer's cache op
    that names the load phase runs under the phase the thread is in."""
    from gmlx.serve import cb_phase

    f = follower
    mid = _load(f).model
    (seg,) = _segments(f.pool)
    thread = seg.segment._thread
    h = f.link.request(Op.CACHE_MAKE, model=mid, meta={"batch": False}).meta["handle"]
    seg.segment.call(lambda: None, phase="decode")
    f.link.request(Op.CACHE_RESERVE, handle=h, meta={"tokens": 8, "phase": "load"})
    assert thread in cb_phase._state["decoders"]
    f.link.queue_free(h)
    f.link.ping()


def test_handles_of_another_link_are_stale_and_unknown_ones_not_found(follower):
    f = follower
    mid = _load(f).model
    h = f.link.request(Op.CACHE_MAKE, model=mid, meta={}).meta["handle"]
    for bad, status in ((P.make_handle(f.link.epoch + 1, h & 0xFFFF), Status.E_STALE),
                        (P.make_handle(f.link.epoch, (h & 0xFFFF) + 99), Status.E_NOT_FOUND)):
        with pytest.raises(ClusterRemoteError) as e:
            f.link.request(Op.CACHE_FINALIZE, handle=bad)
        assert e.value.status == status and not f.link.closed
    with pytest.raises(ClusterRemoteError) as e:
        f.link.request(Op.CACHE_MAKE, model=mid + 1, meta={})
    assert e.value.status == Status.E_NOT_FOUND
    # A FORWARD with no hidden state breaks the frame contract: the link closes.
    with pytest.raises(ClusterRemoteError) as e:
        f.link.request(Op.FORWARD, model=mid)
    assert e.value.status == Status.E_PROTO and f.link.closed


@pytest.mark.parametrize("taken", ["at once", "by the next load"])
def test_a_segment_whose_thread_died_is_built_afresh_by_the_next_load(follower, monkeypatch,
                                                                      taken):
    """A segment whose thread ends on an error leaves the pool, so the LOAD
    a coordinator retries with gets a fresh segment that serves, never the
    dead one. It goes at once; a LOAD that comes first takes it out."""
    from gmlx.serve import cb_phase

    f = follower
    mid = _load(f).model
    (dead,) = _segments(f.pool)
    host = dead.segment
    if taken == "by the next load":
        host.on_died = None
    real = cb_phase.idle

    def idle():
        if threading.current_thread() is host._thread:
            raise RuntimeError("the phase reset failed")
        real()
    monkeypatch.setattr(cb_phase, "idle", idle)
    h = f.link.request(Op.CACHE_MAKE, model=mid, meta={"batch": False}).meta["handle"]
    f.link.queue_free(h)            # its last live cache: the phase resets and raises
    f.link.flush_frees()
    host._thread.join(60)
    assert host.stopped and not host._thread.is_alive()
    if taken == "at once":
        assert dead.gone.wait(60) and _segments(f.pool) == []
    else:
        assert _segments(f.pool) == [dead]
    # The dead segment hung its link up, which the coordinator sees with
    # no op sent.
    assert f.link.ended() and f.link.closed
    retry = f.a.link_to(f.b)
    try:
        again = _load(f, link=retry).model
        (fresh,) = _segments(f.pool)
        assert fresh is not dead and dead.gone.is_set() and not fresh.segment.stopped
        h = retry.request(Op.CACHE_MAKE, model=again, meta={"batch": False}).meta["handle"]
        assert h in fresh.segment.held
        retry.queue_free(h)
    finally:
        retry.bye()


def test_a_dropped_link_frees_its_caches_and_the_layers_stay_for_the_next(follower):
    f = follower
    mid = _load(f).model
    f.link.request(Op.CACHE_MAKE, model=mid, meta={"batch": True, "left_padding": [0]})
    (seg,) = _segments(f.pool)
    host = seg.segment
    assert seg.busy == 1
    f.link.bye()
    f.b.settle()
    assert seg.busy == 0 and host.handles == 0 and host.links == 0
    assert seg.ttl == host_mod.SEGMENT_KEEP_S and not seg.gone.is_set()
    f.link = f.a.link_to(f.b)
    assert _load(f).model == 1 and _segments(f.pool) == [seg] and seg.segment is host
    assert seg.ttl is None and host.links == 1
    f.link.request(Op.UNLOAD, model=1)
    assert seg.gone.wait(timeout=60) and host.stopped and _segments(f.pool) == []
    assert f.pool.stats()["resident_bytes"] == 0


def test_layers_kept_from_a_file_since_replaced_are_never_handed_to_a_load_of_the_new(
        follower, tmp_path):
    """The layers of a dropped link stay for the keep time. The GGUF is then
    replaced under the same name: a LOAD of the new file's identity gets
    layers built from the new file, never the kept ones of the old."""
    f = follower
    path = str(tmp_path / "tiny.gguf")
    _mint_tiny_llama(path, q8_0=True, untied=True, layers=4)
    f.ident = gguf_identity(path)
    _load(f)
    (old,) = _segments(f.pool)
    assert old.segment.spec.path == path
    f.link.bye()
    f.b.settle()
    assert not old.gone.is_set() and old.segment.links == 0
    os.remove(path)
    _mint_tiny_llama(path, untied=True, layers=4)
    f.ident = gguf_identity(path)
    assert f.ident != old.segment.spec.identity
    f.link = f.a.link_to(f.b)
    _load(f)
    new = next(e for e in _segments(f.pool) if e is not old)
    assert new.segment.spec.identity == f.ident and new.segment.links == 1
    assert old.segment.links == 0
    assert {s["identity"] for s in f.link.stat().meta["segments"]} == {
        f.ident, old.segment.spec.identity}


def test_the_last_links_unload_answers_before_a_build_of_this_mac_ends(follower):
    """The teardown waits for the build lock that a load of this Mac's
    holds; the UNLOAD's reply does not. A link that loads the range again
    before then keeps the layers, and its own UNLOAD takes them later."""
    f = follower
    _load(f)
    (seg,) = _segments(f.pool)
    f.pool._build_lock.acquire()
    try:
        f.link.request(Op.UNLOAD, model=1)
        assert not seg.gone.is_set() and _segments(f.pool) == [seg]
        again = f.a.link_to(f.b)
        assert _load(f, link=again).model == 1 and seg.segment.links == 1
    finally:
        f.pool._build_lock.release()
    again.ping()
    with f.pool._build_lock:            # the unload's teardown, if any, has run
        assert not seg.gone.is_set() and _segments(f.pool) == [seg]
    again.request(Op.UNLOAD, model=1)
    assert seg.gone.wait(timeout=60) and _segments(f.pool) == []
    again.bye()


def _join_helpers(prefix):
    for t in threading.enumerate():
        if t.name.startswith(prefix):
            t.join(60)


def test_an_unload_whose_teardown_raises_logs_its_traceback_once(follower, monkeypatch,
                                                                 caplog):
    f = follower
    _load(f)
    (seg,) = _segments(f.pool)
    hooked: list = []
    monkeypatch.setattr(threading, "excepthook", hooked.append)
    real = SegmentHost.stop

    def stop(self):
        real(self)
        raise RuntimeError("stop failed")
    monkeypatch.setattr(SegmentHost, "stop", stop)
    f.link.request(Op.UNLOAD, model=1)
    assert seg.gone.wait(60)
    _join_helpers("gmlx-segment-unload-")
    assert hooked == [] and _segments(f.pool) == []
    assert len([r for r in caplog.records if r.exc_info]) == 1
    assert "the unload of layers 2-4 of tiny.gguf failed: stop failed" in caplog.text


def test_a_segments_untracked_weights_are_its_own_and_leave_with_it(follower, monkeypatch):
    """A segment registers its weight bytes under its own key, owned by
    its entry. A whole load of the file registers the whole file's, and
    the segment's leave the estimate when its UNLOAD tears it down."""
    f = follower
    monkeypatch.setattr(loader_mod, "_active_now", lambda: None)   # every byte mapped
    _load(f)
    (seg,) = _segments(f.pool)
    key, whole = segment_source_key([f.path], Segment(2, 4, 4)), weights_source_key(f.path)
    part = pd.untracked_weight_bytes_for(key)
    assert part > 0 and pd._UNTRACKED_OWNERS[key] == {seg.cache_key}
    pd.set_untracked_weights_owner("whole")
    try:
        loader_mod.load_model(f.path)
    finally:
        pd.set_untracked_weights_owner(None)
    assert pd.untracked_weight_bytes_for(whole) > part
    f.link.request(Op.UNLOAD, model=1)
    assert seg.gone.wait(timeout=60)
    assert key not in pd._UNTRACKED_WEIGHTS and key not in pd._UNTRACKED_OWNERS
    pd.forget_untracked_weights("whole")
    assert whole not in pd._UNTRACKED_WEIGHTS


def test_an_evicted_segment_hangs_up_its_link_before_the_next_op(follower):
    """The segment holds only a prefix entry, so this Mac's own load takes
    it and hangs up the link that holds it: the coordinator sees the link
    end with no op sent, and an op on it fails."""
    f = follower
    f.pool._budget = 5 * GB
    mid = _load(f, kv=4 * GB).model
    live = f.link.request(Op.CACHE_MAKE, model=mid, meta={}).meta["handle"]
    (seg,) = _segments(f.pool)
    with f.pool._lock:
        seg.footprint = 4 * GB
        f.pool._publish()
    _fill(seg, live)
    f.link.request(Op.CACHE_CLONE, handle=live, meta={"snapshot": True})
    f.link.queue_free(live)
    f.link.ping()                   # after the frees, which the follower runs in order
    assert seg.busy == 0
    acquire(f.pool, "/own.gguf")
    assert seg.gone.is_set() and resident(f.pool) == {"/own.gguf"}
    assert f.link.ended() and f.link.closed
    assert "the peer closed the connection" in f.link.close_reason
    with pytest.raises(ClusterLinkError):
        f.link.request(Op.CACHE_MAKE, model=mid, meta={})
    f.b.settle()


def test_a_draining_segment_says_so_on_its_links_replies_and_goes_with_its_last_live_cache(
        follower):
    """This Mac's own load needs the room of a segment with a live request
    cache, so the segment drains. Every reply on its link carries
    DRAINING, a refusal's, a forward's and STAT's too; a link without it
    hears none.
    A LOAD of its range is refused no room on either link. It goes once
    the live cache is freed, the load lands, and the segment hangs up
    its link."""
    f = follower
    f.pool._budget = 5 * GB
    f.pool.drain_wait_s = 60             # a guard: the drain ends when the cache does
    mid = _load(f, kv=4 * GB).model
    live = f.link.request(Op.CACHE_MAKE, model=mid, meta={}).meta["handle"]
    (seg,) = _segments(f.pool)
    with f.pool._lock:
        seg.footprint = 4 * GB
        f.pool._publish()
    _fill(seg, live)
    f.link.ping()
    assert not f.link.draining
    marked = threading.Event()
    f.pool._seam = lambda name: marked.set() if name == "draining" else None
    box: dict = {}
    t = threading.Thread(target=lambda: box.update(out=f.pool.acquire("/own.gguf", None, "auto")),
                         daemon=True)
    t.start()
    assert marked.wait(60) and seg.draining
    for ask in (f.link.ping, f.link.stat,
                lambda: f.link.request(Op.CACHE_RESERVE, handle=live, meta={"tokens": 8})):
        f.link.draining = False
        ask()
        assert f.link.draining
    assert f.link.stat().meta["segments"][0]["draining"] is True
    # The room the drain frees is the load's: a snapshot has none.
    for ask, status in ((lambda: f.link.request(Op.CACHE_CLONE, handle=live,
                                                meta={"snapshot": True}), Status.E_NO_ROOM),
                        (lambda: _load(f), Status.E_NO_ROOM),
                        (lambda: f.link.request(Op.LEDGER), Status.E_REFUSED)):
        f.link.draining = False
        with pytest.raises(ClusterRemoteError) as e:
            ask()
        assert e.value.status == status and f.link.draining and not f.link.closed
    # The live rows run on while it drains.
    f.link.draining = False
    hidden = P.Tensor.from_mx(mx.zeros((1, 1, _HID), mx.float16), P.ROLE_HIDDEN)
    reply = f.link.request(Op.FORWARD, model=mid, handle=live, tensors=[hidden])
    assert reply.meta["size"] == 5 and f.link.draining
    other = f.a.link_to(f.b)
    with pytest.raises(ClusterRemoteError) as e:
        _load(f, link=other)
    assert e.value.status == Status.E_NO_ROOM and "draining" in e.value.message
    assert not other.draining
    other.bye()
    assert t.is_alive() and not seg.gone.is_set()
    f.link.queue_free(live)
    f.link.flush_frees()
    assert seg.gone.wait(60)
    t.join(60)
    assert not t.is_alive() and resident(f.pool) == {"/own.gguf"}
    f.pool.release(box["out"])
    assert f.link.ended() and f.link.closed
    f.b.settle()


def test_an_op_queued_on_the_segments_thread_holds_it(follower, monkeypatch):
    """A MAKE waiting behind another op on the segment's thread has made
    no cache yet; it holds the segment from its arrival, so no evictor
    takes the layers it is about to run on."""
    f = follower
    f.pool._budget = 5 * GB
    mid = _load(f, kv=4 * GB).model
    (seg,) = _segments(f.pool)
    with f.pool._lock:
        seg.footprint = 4 * GB
        f.pool._publish()
    host = seg.segment
    running, gate, queued = threading.Event(), threading.Event(), threading.Event()
    call = host.call

    def block():
        running.set()
        gate.wait(timeout=60)
    blocker = threading.Thread(target=call, args=(block,))
    blocker.start()
    assert running.wait(timeout=60)

    def calling(fn, **kw):
        queued.set()
        return call(fn, **kw)
    monkeypatch.setattr(host, "call", calling)
    out: list = []
    maker = threading.Thread(target=lambda: out.append(
        f.link.request(Op.CACHE_MAKE, model=mid, meta={})))
    maker.start()
    try:
        assert queued.wait(timeout=60)
        torn: list = []
        with f.pool._lock:
            fits = f.pool._evict_for_room(2 * GB, torn=torn, strict=True)
        assert not fits and torn == []
    finally:
        gate.set()
        maker.join(timeout=60)
        blocker.join(timeout=60)
    assert seg.busy == 1 and out[0].meta["handle"] in host.held


def _refused(link, op, **kw):
    with pytest.raises(ClusterRemoteError) as e:
        link.request(op, **kw)
    return e.value


@pytest.mark.parametrize("bad", ["filter", "extract", "merge", "free"])
def test_an_op_that_names_no_row_of_its_cache_is_a_protocol_error(follower, bad):
    """A filter or extract past the batch's rows, a merge with a length
    per cache short, and a free that asks for a reply: each is E_PROTO,
    which closes the link, and the caches are as they were."""
    f = follower
    mid = _load(f).model
    hb = f.link.request(Op.CACHE_MAKE, model=mid, meta={"batch": True,
                                                        "left_padding": [0, 0]}).meta["handle"]
    (seg,) = _segments(f.pool)
    _fill(seg, hb, rows=2)
    held = seg.segment.held[hb]
    if bad == "filter":
        e = _refused(f.link, Op.CACHE_FILTER, handle=hb, meta={"rows": [0, 2]})
    elif bad == "extract":
        e = _refused(f.link, Op.CACHE_EXTRACT, handle=hb, meta={"row": 2})
    elif bad == "merge":
        e = _refused(f.link, Op.CACHE_MERGE, meta={"handles": [hb], "prefix_lens": [4, 4]})
    else:
        e = _refused(f.link, Op.CACHE_FREE, handle=hb)
    words = {"filter": "rows names 2, not a row of the cache's 2",
             "extract": "row names 2, not a row of the cache's 2",
             "merge": "prefix_lens names 2 lengths for 1 caches",
             "free": "CACHE_FREE is sent NO_REPLY"}[bad]
    assert e.status == Status.E_PROTO and words in e.message and f.link.closed
    assert held.rows == 2 and _size_of(held) == 4
    f.b.settle()


def _size_of(held):
    return max(c.size() for c in held.caches)


def test_a_filter_and_an_extract_index_the_rows_they_leave(follower):
    f = follower
    mid = _load(f).model
    hb = f.link.request(Op.CACHE_MAKE, model=mid, meta={"batch": True,
                                                        "left_padding": [0, 0, 0]}).meta["handle"]
    (seg,) = _segments(f.pool)
    _fill(seg, hb, rows=3)
    f.link.request(Op.CACHE_FILTER, handle=hb, meta={"rows": [0, 2]})
    assert seg.segment.held[hb].rows == 2
    one = f.link.request(Op.CACHE_EXTRACT, handle=hb, meta={"row": 1}).meta["handle"]
    assert seg.segment.held[one].rows == 1
    e = _refused(f.link, Op.CACHE_EXTRACT, handle=one, meta={"row": 1})
    assert e.status == Status.E_PROTO
    f.b.settle()


def test_a_row_snapshot_clone_is_the_extract_and_clone_of_that_row(follower):
    """A finished row's prefix store in one op: a snapshot clone of one
    row holds what an extract then a clone of it holds, is booked as a
    snapshot and counts as no live cache. A row clone that is not a
    snapshot, or names no row, is a protocol error."""
    f = follower
    mid = _load(f).model
    hb = f.link.request(Op.CACHE_MAKE, model=mid, meta={"batch": True,
                                                        "left_padding": [1, 0]}).meta["handle"]
    (seg,) = _segments(f.pool)
    _fill(seg, hb, rows=2, tokens=5)
    busy = seg.busy
    one = f.link.request(Op.CACHE_CLONE, handle=hb,
                         meta={"snapshot": True, "row": 0}).meta["handle"]
    assert seg.busy == busy
    got = seg.segment.held[one]
    assert got.snapshot and not got.live and got.rows == 1 and got.nbytes > 0
    ex = f.link.request(Op.CACHE_EXTRACT, handle=hb, meta={"row": 0}).meta["handle"]
    want = f.link.request(Op.CACHE_CLONE, handle=ex, meta={"snapshot": True}).meta["handle"]
    want = seg.segment.held[want]
    for a, b in zip(got.caches, want.caches, strict=True):
        assert type(a) is type(b) and a.offset == b.offset == 4
        for x, y in zip(a.state, b.state, strict=True):
            assert mx.array_equal(x, y)
    e = _refused(f.link, Op.CACHE_CLONE, handle=hb, meta={"snapshot": True, "row": 2})
    assert e.status == Status.E_PROTO and "row names 2" in e.message
    f.b.settle()
    f.link = f.a.link_to(f.b)
    hb = f.link.request(Op.CACHE_MAKE, model=_load(f).model,
                        meta={"batch": True, "left_padding": [0, 0]}).meta["handle"]
    e = _refused(f.link, Op.CACHE_CLONE, handle=hb, meta={"snapshot": False, "row": 0})
    assert e.status == Status.E_PROTO and "only as a snapshot" in e.message
    f.b.settle()


def test_a_link_carries_one_range(follower):
    """A second LOAD on a link for another range is E_PROTO: the link's end
    frees every segment it loaded."""
    f = follower
    _load(f, start=2, end=4)
    e = _refused(f.link, Op.LOAD, meta={"identity": f.ident, "file": "tiny.gguf",
                                         "start": 1, "end": 2, "kv_bytes": 0})
    assert e.status == Status.E_PROTO and "a link carries one range" in e.message
    f.b.settle()
    (seg,) = _segments(f.pool)
    assert (seg.segment.spec.start, seg.segment.links) == (2, 0)


def test_a_load_whose_link_fails_meanwhile_is_left_to_its_keep_time(follower, monkeypatch):
    """The LOAD waits behind a build of this Mac's and its CONTINUE cannot
    be sent. Once the build lands the segment is idle, held by no link,
    and its layers stay for SEGMENT_KEEP_S."""
    f = follower
    monkeypatch.setattr(host_mod, "CONTINUE_EVERY_S", 0.05)
    failed = threading.Event()

    def continue_frame(*a, **kw):
        failed.set()
        raise ClusterLinkError("the link is gone")
    monkeypatch.setattr(P, "continue_frame", continue_frame)
    errors: list = []

    def load():
        try:
            _load(f)
        except ClusterLinkError as e:
            errors.append(e)
    f.pool._build_lock.acquire()
    t = threading.Thread(target=load)
    t.start()
    try:
        assert failed.wait(timeout=60)
    finally:
        f.pool._build_lock.release()
    t.join(timeout=60)
    f.b.settle()
    assert errors and f.link.closed
    (seg,) = _segments(f.pool)
    assert seg.busy == 0 and seg.segment.links == 0 and seg.ttl == host_mod.SEGMENT_KEEP_S


def test_a_load_this_mac_has_no_room_for_is_answered_no_room(follower, monkeypatch):
    from gmlx.cluster import segment

    f = follower
    f.pool._budget = 2 * GB
    # Weights alone exceeding the budget refuse E_NO_ROOM.
    orig_held = segment.held_bytes
    monkeypatch.setattr(segment, "held_bytes", lambda *a, **k: 3 * GB)
    with pytest.raises(ClusterRemoteError) as e:
        _load(f, kv=1 << 20)
    assert e.value.status == Status.E_NO_ROOM and "nothing was evicted" in e.value.message
    assert not f.link.closed and _segments(f.pool) == []
    # Estimated kv_bytes alone does not refuse LOAD when weights fit (A2).
    monkeypatch.setattr(segment, "held_bytes", orig_held)
    ok = _load(f, kv=4 * GB)
    assert ok.model == 1


def test_a_load_queued_behind_a_build_of_this_mac_says_so(follower, monkeypatch):
    f = follower
    monkeypatch.setattr(host_mod, "CONTINUE_EVERY_S", 0.05)
    seen = []
    f.pool._build_lock.acquire()
    held = [True]

    def on_continue(state, nbytes):
        # Only the test's own hold: a later CONTINUE can come while the
        # load's build holds the lock.
        seen.append(state)
        if held[0]:
            held[0] = False
            f.pool._build_lock.release()
    try:
        reply = _load(f, on_continue=on_continue)
    finally:
        if held[0]:
            f.pool._build_lock.release()
    assert seen[0] == P.STATE_QUEUED and reply.model == 1


class _Reads:
    """The page-cache populate's reads, each run let through by ``allow``
    or all of them once ``open``; and the byte range of each."""

    def __init__(self):
        self.cv = threading.Condition()
        self.allowed = 0
        self.free = False
        self.ranges: list = []

    def allow(self, n: int = 1) -> None:
        with self.cv:
            self.allowed += n
            self.cv.notify_all()

    def open(self) -> None:
        with self.cv:
            self.free = True
            self.cv.notify_all()

    def take(self) -> None:
        with self.cv:
            self.cv.wait_for(lambda: self.free or self.allowed > 0)
            if not self.free:
                self.allowed -= 1


# A run of the populate in the tests that gate its reads.
_RUN = 1024


@pytest.fixture
def reads(monkeypatch):
    """A segment load whose populate reads a 1 KiB run at a time on one
    reader, the whole of its tensors before the load returns, a run only
    when ``reads`` lets one through. The follower sends a CONTINUE every
    0.05 s."""
    monkeypatch.setattr(populate, "_streams", {})
    monkeypatch.setattr(populate, "_POPULATE_CHUNK", _RUN)
    monkeypatch.setattr(populate, "_POPULATE_WORKERS", 1)

    def resident(path, **kw):
        """Cold, until a stream has read all it wants of the file. The
        kick asks under the populate lock."""
        return 1.0 if any(st.done >= st.want for st in populate._streams_of(path)) else 0.0
    monkeypatch.setattr(populate, "resident_fraction", resident)
    monkeypatch.setenv("GMLX_POPULATE_WAIT_TAIL", "0")
    monkeypatch.setattr(host_mod, "CONTINUE_EVERY_S", 0.05)
    r = _Reads()
    real = os.preadv

    def preadv(fd, bufs, off):
        if threading.current_thread().name != "gmlx-populate":
            return real(fd, bufs, off)
        r.take()
        n = real(fd, bufs, off)
        with r.cv:
            r.ranges.append((off, off + n))
        return n
    monkeypatch.setattr(os, "preadv", preadv)
    yield r
    r.open()


def _kept(f):
    (runs,) = populate.kept_ranges([f.path], Segment(2, 4, 4).holds).values()
    return runs


@pytest.mark.parametrize("early", [True, False])
def test_a_load_slower_than_timeout_s_lives_while_its_count_rises(follower, reads,
                                                                  monkeypatch, early):
    """Each CONTINUE lets one more run of the segment's tensors be read, so
    the load outlives the link's 3 s stall limit, which leaves seconds
    between two counts, and every frame but the first few shows more
    bytes than the last. The populate reads the segment's tensors and
    nothing else of the file, from the early kick or, with that off,
    from the residency warm's."""
    f = follower
    monkeypatch.setenv("GMLX_POPULATE_EARLY", "1" if early else "0")
    link = f.a.link_to(f.b, timeouts=Timeouts(timeout_s=3.0))
    seen: list = []

    def on_continue(state, nbytes):
        seen.append((state, nbytes))
        reads.allow()
    t0 = time.monotonic()
    try:
        reply = _load(f, link=link, on_continue=on_continue)
        elapsed = time.monotonic() - t0
    finally:
        link.bye()
    runs = _kept(f)
    want = sum(b - a for a, b in runs)
    (seg,) = _segments(f.pool)
    assert reply.model == 1 and elapsed > link.timeouts.timeout_s
    assert seg.segment.spec.progress.nbytes == want >= held_bytes([f.path], Segment(2, 4, 4))
    counts = [n for state, n in seen if state == P.STATE_LOADING]
    assert counts == sorted(counts) and len(set(counts)) > want // _RUN // 2
    assert all(any(a <= lo and hi <= b for a, b in runs) for lo, hi in reads.ranges)
    assert sum(hi - lo for lo, hi in reads.ranges) == want


def test_a_load_that_hangs_once_its_bytes_are_read_fails_at_timeout_s(follower, reads,
                                                                     monkeypatch):
    """The reads run free and the load then hangs: the count stops at the
    segment's bytes, and the link fails the LOAD 1 s later and closes."""
    f = follower
    reads.open()
    hung, release = threading.Event(), threading.Event()

    def hang():
        hung.set()
        release.wait()
    monkeypatch.setattr(loader_mod, "collect_after_load", hang)
    link = f.a.link_to(f.b, timeouts=Timeouts(timeout_s=1.0))
    seen: list = []
    try:
        with pytest.raises(ClusterLinkError, match="no progress in 1 s"):
            _load(f, link=link, on_continue=lambda st, n: seen.append((st, n)))
        assert hung.is_set() and link.closed
    finally:
        release.set()
    want = sum(b - a for a, b in _kept(f))
    assert seen[-1] == (P.STATE_LOADING, want)
    f.link.bye()
    f.b.settle()                    # the failed LOAD's end on the follower too
    (seg,) = _segments(f.pool)
    assert seg.segment.links == 0 and seg.ttl == host_mod.SEGMENT_KEEP_S


@pytest.mark.parametrize("ask, status, words", [
    ({"file": "other.gguf"}, Status.E_NOT_FOUND, "no copy of other.gguf"),
    ({"start": 0}, Status.E_REFUSED, "layer 0 stays on the coordinator"),
    ({"end": 9}, Status.E_REFUSED, "is not a range"),
    ({"identity": "ab" * 32}, Status.E_NOT_FOUND, "no copy of tiny.gguf"),
    ({"kv_bytes": -1}, Status.E_PROTO, "kv_bytes"),
])
def test_a_load_this_mac_cannot_serve_is_refused(follower, ask, status, words):
    f = follower
    meta = {"identity": f.ident, "file": "tiny.gguf", "start": 2, "end": 4, "kv_bytes": 0,
            **ask}
    with pytest.raises(ClusterRemoteError) as e:
        f.link.request(Op.LOAD, meta=meta)
    assert e.value.status == status and words in e.value.message
    assert f.link.closed == (status == Status.E_PROTO) and _segments(f.pool) == []


def _msa_gguf(path, tensors: dict, seed: int = 0) -> str:
    """A GGUF of minimax-m3, the architecture whose MSA indexer may come
    from a sidecar, holding ``tensors`` ({name: rows})."""
    import numpy as np
    from gguf import GGUFWriter

    path.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(path), "minimax-m3")
    rng = np.random.default_rng(seed)
    for name, rows in tensors.items():
        w.add_tensor(name, rng.standard_normal((rows, 4)).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


def _msa_mac(folder, sidecar: int | None) -> str:
    """``folder`` with a copy of the indexless model, and the indexer
    sidecar of seed ``sidecar`` beside it, or none."""
    model = _msa_gguf(folder / "m.gguf", {"blk.0.attn_q.weight": 8})
    if sidecar is not None:
        _msa_gguf(folder / "m-indexer.gguf", {"blk.0.indexer.k.weight": 4}, seed=sidecar)
    return model


_MSA_CASES = {"another sidecar": ((1, False), (2, False)),
              "a sidecar on the coordinator alone": ((1, False), (None, False)),
              "a sidecar on this Mac alone": ((None, False), (1, False)),
              "dense on the coordinator alone": ((1, True), (1, False)),
              "dense on the coordinator alone, no sidecar": ((None, True), (None, False)),
              "the same sidecar": ((1, False), (1, False)),
              "dense on both": ((1, True), (2, True))}


def _msa_load(nodes, monkeypatch, here: str, theirs) -> str:
    """The refusal of a LOAD of layers 2 to 4 of beta's copy ``here``
    whose coordinator sends ``theirs`` as its msa: "beta: built" when it
    passes to the segment's build."""
    from gmlx.cluster import hop
    from gmlx.cluster.host import SegmentOpError

    a, b = nodes

    def built(*a, **kw):
        raise SegmentOpError(Status.E_REFUSED, "built")
    monkeypatch.setattr(host_mod, "_spec", built)
    _, pool, _ = make_pool(64, {})
    hosting = Hosting(b.listener, pool, lambda ident, name: here)
    link = a.link_to(b)
    try:
        with pytest.raises(ClusterRemoteError) as e:
            hop.load(link, identity=gguf_identity(here), file="m.gguf", start=2, end=4,
                     kv_bytes=0, msa=theirs)
    finally:
        link.bye()
        b.settle()
        pool.clear()
        hosting.close()
    assert e.value.status == Status.E_REFUSED
    return e.value.message


def _msa_refusal(theirs: str, mine: str) -> str:
    return (f"beta: the coordinator runs m.gguf with {theirs}, and this Mac would run it with "
            f"{mine}: give both the same indexer sidecar beside the model and the same "
            "GMLX_INDEXER_SIDECAR and GMLX_MSA_DISABLE")


@pytest.mark.parametrize("case", list(_MSA_CASES))
def test_a_load_whose_sparse_attention_differs_from_this_macs_is_refused(
        nodes, tmp_path, monkeypatch, case):
    """Each Mac merges the indexer sidecar beside its own copy of the
    model, under its own GMLX_MSA_DISABLE, and the identity of a split
    covers the model alone. The coordinator's LOAD says how its load runs
    the sparse attention, and a follower whose load would run it with
    another sidecar, with none, or dense where the coordinator's is not,
    refuses the layers naming both; the same sidecar, or dense on both,
    passes to the segment's build."""
    from gmlx.cluster import hop

    (theirs_side, theirs_dense), (mine_side, mine_dense) = _MSA_CASES[case]
    coordinator = _msa_mac(tmp_path / "alpha", theirs_side)
    here = _msa_mac(tmp_path / "beta", mine_side)
    monkeypatch.setenv("GMLX_MSA_DISABLE", "1" if theirs_dense else "0")
    theirs = hop.msa_block(coordinator)
    monkeypatch.setenv("GMLX_MSA_DISABLE", "1" if mine_dense else "0")
    message = _msa_load(nodes, monkeypatch, here, theirs)

    def words(side, dense):
        if dense:
            return "dense attention (GMLX_MSA_DISABLE=1)"
        if side is None:
            return "no indexer sidecar"
        sidecar = tmp_path / ("alpha" if side == theirs_side else "beta") / "m-indexer.gguf"
        return f"the indexer sidecar m-indexer.gguf ({gguf_identity(str(sidecar))[:12]})"
    if case in ("the same sidecar", "dense on both"):
        assert message == "beta: built"
    else:
        assert message == _msa_refusal(words(theirs_side, theirs_dense),
                                       words(mine_side, mine_dense))


# The coordinator's sidecar, this Mac's (None: at GMLX_INDEXER_SIDECAR, in
# another folder, as minimax-indexer-v1.gguf) and the seed of this Mac's.
_RENAMED = {"this Mac's copy named otherwise": ("m-indexer.gguf", "m-indexer-copy.gguf", 1),
            "the coordinator's copy named otherwise": ("m-indexer-copy.gguf", "m-indexer.gguf", 1),
            "GMLX_INDEXER_SIDECAR naming a copy elsewhere": ("m-indexer.gguf", None, 1),
            "another sidecar named otherwise": ("m-indexer.gguf", "m-indexer-copy.gguf", 2)}


@pytest.mark.parametrize("case", list(_RENAMED))
def test_a_sidecar_goes_by_its_identity_not_its_file_name(nodes, tmp_path, monkeypatch, case):
    """Each Mac names its copy of the indexer sidecar as it likes, beside
    the model or at GMLX_INDEXER_SIDECAR. The same sidecar under another
    name, either way round, passes to the segment's build; another one
    under another name is refused naming both files."""
    from gmlx.cluster import hop

    theirs_name, mine_name, seed = _RENAMED[case]
    monkeypatch.delenv("GMLX_INDEXER_SIDECAR", raising=False)
    monkeypatch.setenv("GMLX_MSA_DISABLE", "0")
    coordinator = _msa_gguf(tmp_path / "alpha" / "m.gguf", {"blk.0.attn_q.weight": 8})
    _msa_gguf(tmp_path / "alpha" / theirs_name, {"blk.0.indexer.k.weight": 4}, seed=1)
    theirs = hop.msa_block(coordinator)
    here = _msa_gguf(tmp_path / "beta" / "m.gguf", {"blk.0.attn_q.weight": 8})
    side = _msa_gguf(tmp_path / ("elsewhere" if mine_name is None else "beta")
                     / (mine_name or "minimax-indexer-v1.gguf"),
                     {"blk.0.indexer.k.weight": 4}, seed=seed)
    if mine_name is None:
        monkeypatch.setenv("GMLX_INDEXER_SIDECAR", side)
    message = _msa_load(nodes, monkeypatch, here, theirs)
    if seed == 1:
        assert message == "beta: built"
    else:
        assert message == _msa_refusal(
            f"the indexer sidecar {theirs_name} ({theirs['sidecar'][:12]})",
            f"the indexer sidecar {mine_name} ({gguf_identity(side)[:12]})")


@pytest.mark.parametrize("dense", [False, True], ids=["sparse", "dense"])
def test_each_load_of_a_split_says_how_the_coordinators_load_runs_the_attention(
        tmp_path, monkeypatch, dense):
    """The coordinator's own segment merges the sidecar beside its copy:
    each remote LOAD it sends carries that sidecar, or dense under its
    GMLX_MSA_DISABLE."""
    from gmlx.cluster import hop, prepare

    model = _msa_mac(tmp_path / "alpha", 1)
    monkeypatch.setenv("GMLX_MSA_DISABLE", "1" if dense else "0")
    seen: list = []
    monkeypatch.setattr(hop, "load", lambda link, **kw: seen.append(kw) or SimpleNamespace())
    prep = SimpleNamespace(model_path=model, vision=None, rope=None, env=None,
                           identity="ab" * 32,
                           priced=SimpleNamespace(facts={"model_type": "minimax_m3"}))
    plan = SimpleNamespace(placements=[None, *[SimpleNamespace(node=n, start=s, end=e,
                                                               kv_bytes=0)
                                               for n, s, e in (("beta", 2, 4), ("gamma", 4, 6))]])
    assert prepare.Splits._load(None, prep, plan, {"beta": None, "gamma": None}) is None
    side = gguf_identity(str(tmp_path / "alpha" / "m-indexer.gguf"))
    assert [kw["msa"] for kw in seen] == [
        {"dense": True, "sidecar": None, "file": None} if dense else
        {"dense": False, "sidecar": side, "file": "m-indexer.gguf"}] * 2


@pytest.mark.parametrize("case", ["dense", "sidecar elsewhere", "sidecar off"])
def test_each_load_of_a_split_runs_the_attention_under_the_models_env_window(
        tmp_path, monkeypatch, case):
    """GMLX_MSA_DISABLE or GMLX_INDEXER_SIDECAR set in the model's own env
    and not in the shell: the coordinator's load runs the attention under
    that window, and each remote LOAD carries what it runs."""
    from gmlx.cluster import hop, prepare

    model = _msa_mac(tmp_path / "alpha", 1)
    other = _msa_gguf(tmp_path / "elsewhere" / "other-indexer.gguf",
                      {"blk.0.indexer.k.weight": 4}, seed=2)
    for key in ("GMLX_MSA_DISABLE", "GMLX_INDEXER_SIDECAR"):
        monkeypatch.delenv(key, raising=False)
    env, want = {
        "dense": ({"GMLX_MSA_DISABLE": "1"}, {"dense": True, "sidecar": None, "file": None}),
        "sidecar elsewhere": ({"GMLX_INDEXER_SIDECAR": other},
                              {"dense": False, "sidecar": gguf_identity(other),
                               "file": "other-indexer.gguf"}),
        "sidecar off": ({"GMLX_INDEXER_SIDECAR": "off"},
                        {"dense": False, "sidecar": None, "file": None}),
    }[case]
    seen: list = []
    monkeypatch.setattr(hop, "load", lambda link, **kw: seen.append(kw) or SimpleNamespace())
    prep = SimpleNamespace(model_path=model, vision=None, rope=None, env=env,
                           identity="ab" * 32,
                           priced=SimpleNamespace(facts={"model_type": "minimax_m3"}))
    plan = SimpleNamespace(placements=[None, SimpleNamespace(node="beta", start=2, end=4,
                                                             kv_bytes=0)])
    assert prepare.Splits._load(None, prep, plan, {"beta": None}) is None
    assert [kw["msa"] for kw in seen] == [want]
    assert "GMLX_MSA_DISABLE" not in os.environ and "GMLX_INDEXER_SIDECAR" not in os.environ


@pytest.mark.parametrize("route", ["build", "plan", "pin"])
def test_a_split_builds_its_vision_config_under_the_models_env_window(monkeypatch, route):
    """The build's price, gmlx cluster plan and a pin each build the vision
    container's config under the model's env window, so all three see the
    indexer sidecar the load merges."""
    import gmlx.config as config
    from gmlx.cluster import cli, prepare, routes, vision
    from gmlx.cluster.errors import ClusterRefusal

    seen: list = []

    def spy(model, mmproj, env=None):
        seen.append(env)
        raise RuntimeError("stop")
    monkeypatch.setattr(vision, "vision_split", spy)
    monkeypatch.setattr(vision, "splits_with", lambda path, mmproj: True)
    rm = config.ResolvedModel(id="m", path="/m.gguf", sampling={}, load={}, cache={},
                              system=None, speculative=False, mmproj="/v.gguf",
                              draft_gguf=None, pin=False, ttl_s=None)
    window = {"GMLX_INDEXER_SIDECAR": "off"}
    monkeypatch.setattr(config, "env_for", lambda spec: dict(window))
    env = prepare.split_env(window, rm)
    with pytest.raises((ClusterRefusal, routes.Refused)):
        if route == "build":
            prep = SimpleNamespace(setting=None, mmproj="/v.gguf", vision=None, rope=None,
                                   model_path="/m.gguf", env=env)
            prepare.Splits._price(None, prep)
        elif route == "plan":
            ccfg = SimpleNamespace(name="alpha", split="auto", coordinate="auto")
            home = SimpleNamespace(peers=lambda: [], node_id=lambda: "n" * 16)
            cli.plan_doc("m", "/m.gguf", rm, ccfg, home)
        else:
            routes._check_pin("m", "/m.gguf", rm, SimpleNamespace(nodes=None, cuts=None))
    assert seen == [env]


@pytest.mark.parametrize("env,want", [
    ({"GMLX_STREAM_PLE": "memory"}, "memory"), ({"GMLX_STREAM_PLE": "disk"}, "1"),
    ({"GMLX_STREAM_PLE": "0"}, "0"), ({"GMLX_STREAM_PLE": ""}, ""), ({}, "")])
def test_each_load_of_a_split_carries_the_models_table_setting(monkeypatch, env, want):
    """The plan prices the tables under the model's env window, its
    ``tables`` key or the shell's GMLX_STREAM_PLE: each remote LOAD
    carries that setting."""
    from gmlx.cluster import hop, prepare

    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    seen: list = []
    monkeypatch.setattr(hop, "load", lambda link, **kw: seen.append(kw) or SimpleNamespace())
    monkeypatch.setattr(hop, "msa_block", lambda path, env=None: None)
    prep = SimpleNamespace(model_path="/m.gguf", vision=None, rope=None, env=env,
                           identity="ab" * 32,
                           priced=SimpleNamespace(facts={"model_type": "llama"}))
    plan = SimpleNamespace(placements=[None, SimpleNamespace(node="beta", start=2, end=4,
                                                             kv_bytes=0)])
    assert prepare.Splits._load(None, prep, plan, {"beta": None}) is None
    assert [kw["tables"] for kw in seen] == [want]


@pytest.mark.parametrize("tables", ["memory", None])
def test_a_follower_prices_and_loads_the_layers_under_the_loads_table_setting(
        follower, monkeypatch, tables):
    """The LOAD's table setting, not this Mac's own, is the one its gate
    prices the layers under and its load follows: the load runs in its
    window, latched to hold the tables the gate priced in memory, and both
    go back after it. Without one the layers follow this Mac's own."""
    import gmlx.stream.table_pread as tp
    from gmlx.stream.table_stream import stream_ple_env, table_hold_allowed

    f = follower
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    priced, loaded = [], []
    real_deferred, real_sources = tp.deferred_tables, tp.load_table_sources

    def deferred(shards, arch, *a, **kw):
        if kw.get("holds") is not None and "hold" not in kw:
            priced.append(stream_ple_env(kw.get("env")))
        return real_deferred(shards, arch, *a, **kw)

    def sources(shards, arch, *a, **kw):
        loaded.append((stream_ple_env(kw.get("env")), table_hold_allowed(shards[0])))
        return real_sources(shards, arch, *a, **kw)
    monkeypatch.setattr(tp, "deferred_tables", deferred)
    monkeypatch.setattr(tp, "load_table_sources", sources)
    meta = {"identity": f.ident, "file": "tiny.gguf", "start": 2, "end": 4,
            "kv_bytes": 1 << 20}
    if tables is not None:
        meta["tables"] = tables
    f.link.request(Op.LOAD, meta=meta)
    own = tables or ""
    assert priced == [own] and loaded and set(loaded) == {(own, tables == "memory")}
    assert "GMLX_STREAM_PLE" not in os.environ and not table_hold_allowed(f.path)


def test_a_load_with_a_table_setting_of_another_form_is_refused(follower):
    f = follower
    meta = {"identity": f.ident, "file": "tiny.gguf", "start": 2, "end": 4,
            "kv_bytes": 1 << 20, "tables": "ram"}
    with pytest.raises(ClusterRemoteError) as e:
        f.link.request(Op.LOAD, meta=meta)
    assert e.value.status == Status.E_PROTO and "'ram'" in e.value.message
    assert _segments(f.pool) == []


def test_a_split_whose_own_sidecar_cannot_be_read_closes_its_links_and_is_declined(
        tmp_path, monkeypatch):
    """GMLX_INDEXER_SIDECAR naming a file that is not there fails this
    Mac's own load too: the split sends no LOAD, closes the links it
    opened, and is declined naming the sidecar."""
    from gmlx.cluster import hop, prepare
    from gmlx.cluster.errors import ClusterRefusal

    model = _msa_mac(tmp_path / "alpha", None)
    monkeypatch.setenv("GMLX_INDEXER_SIDECAR", str(tmp_path / "gone-indexer.gguf"))
    seen: list = []
    monkeypatch.setattr(hop, "load", lambda link, **kw: seen.append(kw))
    closed: list = []
    links = {n: SimpleNamespace(bye=lambda n=n: closed.append(n)) for n in ("beta", "gamma")}
    prep = SimpleNamespace(model_path=model, vision=None, rope=None, env=None,
                           identity="ab" * 32,
                           priced=SimpleNamespace(facts={"model_type": "minimax_m3"}))
    plan = SimpleNamespace(placements=[None, *[SimpleNamespace(node=n, start=s, end=e,
                                                               kv_bytes=0)
                                               for n, s, e in (("beta", 2, 4), ("gamma", 4, 6))]])
    with pytest.raises(ClusterRefusal) as e:
        prepare.Splits._load(None, prep, plan, links)
    assert str(e.value) == (f"the indexer sidecar of m.gguf: GMLX_INDEXER_SIDECAR not found: "
                            f"{tmp_path / 'gone-indexer.gguf'}")
    assert seen == [] and closed == ["beta", "gamma"]


def test_a_split_models_followers_bytes_show_in_its_view_and_count_nowhere_here(
        monkeypatch):
    from gmlx.serve.patches import routes

    _, pool, _ = make_pool(64, {"/m.gguf": 4})
    model = acquire(pool, "/m.gguf")
    model.split = SimpleNamespace(remote_bytes=lambda: 3 * GB)
    pkg = importlib.import_module("gmlx._vendor.mlx_vlm.server")
    monkeypatch.setattr(pkg, "_kq_residency_pool", pool, raising=False)
    (row,) = pool.stats()["resident"]
    assert row["remote_bytes"] == 3 * GB and row["footprint_bytes"] == 4 * GB
    assert pool.stats()["resident_bytes"] == 4 * GB
    (view,) = routes._resident_models_view()
    assert view["remote_bytes"] == 3 * GB
    model.split = None
    assert "remote_bytes" not in pool.stats()["resident"][0]


def test_closing_the_hosting_unloads_its_segments_and_counts_no_peer_bytes(follower):
    from gmlx.cluster import memory as cm

    f = follower
    _load(f)
    (seg,) = _segments(f.pool)
    f.link.bye()
    f.b.settle()                         # the link's end lets go of the segment
    assert seg.segment.links == 0 and f.pool.idle_segment_bytes() > 0
    assert cm.snapshot_store() is f.hosting.snapshots
    f.hosting.close()
    assert _segments(f.pool) == [] and seg.gone.is_set()
    assert f.pool.idle_segment_bytes() == 0 and cm.peer_reclaimable_bytes() == 0
    assert cm.snapshot_store() is None


# H9: KV_BITS / KV_QUANT_SCHEME in os.environ must not skew split_env or
# follower host._kv_rates away from fp16 KV pricing, and the blank overrides
# split_env writes must parse as unset in generation.py instead of raising.

def test_kv_bits_in_os_environ_does_not_skew_split_env_or_follower_kv_rates(
        gguf, monkeypatch):
    from gmlx._vendor.mlx_vlm.server import generation as srv_gen
    from gmlx.cluster import host as cluster_host
    from gmlx.cluster import prepare
    from gmlx.cluster.segment import Segment
    from gmlx.serve.residency_build import _ChatBuild

    path, _ident = gguf
    monkeypatch.delenv("KV_BITS", raising=False)
    monkeypatch.delenv("KV_QUANT_SCHEME", raising=False)
    monkeypatch.delenv("MAX_KV_SIZE", raising=False)
    seg = Segment(2, 4, 4)
    base_rates = cluster_host._kv_rates(path, seg)

    monkeypatch.setenv("KV_BITS", "4")
    monkeypatch.setenv("KV_QUANT_SCHEME", "turboquant")
    monkeypatch.setenv("MAX_KV_SIZE", "32")
    monkeypatch.setattr(srv_gen.runtime.config, "max_kv_size", None)

    senv = prepare.split_env(None, None)
    assert senv["MLX_VLM_GGUF_SPECULATIVE"] == "0"
    assert prepare.split_env({"MAX_KV_SIZE": "64"}, None)["MAX_KV_SIZE"] == "64"

    # Applying split_env masks the ambient shell overrides while generation.py
    # parses every masked key as unset instead of crashing on "".
    saved = _ChatBuild._apply_env(senv)
    try:
        assert srv_gen.get_quantized_kv_bits() is None
        assert srv_gen.get_kv_quant_scheme() == srv_gen.DEFAULT_KV_QUANT_SCHEME
        assert srv_gen.get_max_kv_size("m") is None
        assert srv_gen.get_configured_context_limit() is None
    finally:
        _ChatBuild._restore_env(saved)

    under_env_rates = cluster_host._kv_rates(path, seg)
    assert under_env_rates == base_rates



# L7: _cold_load tears down entry if _watch_split raises after prep.taken = True.

def test_cold_load_tears_down_entry_when_watch_split_raises(monkeypatch):
    from types import SimpleNamespace

    from test_residency import make_pool

    _, pool, _ = make_pool(10, {})
    torn: list = []
    entry = SimpleNamespace(
        model_path="/m.gguf", priced_up=False, loaded_as=None, gave_way_to=None,
        split=SimpleNamespace(), lora=None, rebuild=None,
    )
    monkeypatch.setattr(pool, "_build", lambda *a, **kw: entry)
    monkeypatch.setattr(pool, "_new_ledger", lambda e: None)
    monkeypatch.setattr(pool, "_watch_split", lambda e: (_ for _ in ()).throw(RuntimeError("watch failed")))
    monkeypatch.setattr(pool, "_teardown", lambda e, late=None: torn.append(e))

    with pytest.raises(RuntimeError, match="watch failed"):
        pool._cold_load(("k", "/m.gguf", None), "/m.gguf", None, "chat", 1024, 1024,
                        ttl=None, env=None, build_spec=None, loaded_as="m",
                        drained=[0], late=[])
    assert torn == [entry]


# L12: populate.start_populate forwards keep to _streamed_tables and calls
# resident_fraction on wants (after subtracting excluded tables).

def test_populate_forwards_keep_to_streamed_tables_and_checks_wants_residency(
        tmp_path, monkeypatch):
    from gmlx.load import populate

    f = tmp_path / "model.gguf"
    f.write_bytes(b"\x00" * 4096)
    key = os.path.realpath(str(f))
    seen_keep = []
    seen_ranges = []

    monkeypatch.setattr(populate, "_streamed_tables",
                        lambda paths, keep=None: (seen_keep.append(keep) or {key: [(1024, 2048)]}))
    monkeypatch.setattr(populate, "_stored_stacks", lambda paths: {})
    monkeypatch.setattr(populate, "kept_ranges", lambda paths, keep: {key: [(0, 4096)]})
    monkeypatch.setattr(populate, "resident_fraction",
                        lambda p, ranges=None: (seen_ranges.append(ranges) or 1.0))

    pred = lambda name: True  # noqa: E731
    populate.start_populate([str(f)], keep=pred)
    assert seen_keep == [pred]
    # wants excludes the streamed table range (1024, 2048) from kept (0, 4096).
    assert seen_ranges == [[(0, 1024), (2048, 4096)]]


# L14: merge_indexer_sidecar passes extra_skip and filters s_kmeta when keep is set.

def test_merge_indexer_sidecar_skips_and_filters_non_segment_tensors(tmp_path, monkeypatch):
    from gmlx.load import loader

    sidecar = tmp_path / "m-indexer.gguf"
    sidecar.write_bytes(b"")
    monkeypatch.setattr(loader, "_resolve_indexer_sidecar",
                        lambda *a, **kw: str(sidecar))
    monkeypatch.setattr("gmlx.load.preflight.find_split_shards", lambda p: [p])
    hdr = SimpleNamespace(tensors=[
        SimpleNamespace(name="blk.0.indexer.weight"),
        SimpleNamespace(name="blk.3.indexer.weight"),
    ])
    monkeypatch.setattr("gmlx.load.headerscan.scan_gguf", lambda p, array_limit=0: hdr)

    seen_skip = []

    def fake_wire(path, *, zero_copy=True, expect_quant=False, extra_skip=()):
        seen_skip.append(tuple(extra_skip))
        return (
            {"blk.0.indexer.weight": "a0", "blk.3.indexer.weight": "a3"},
            {"blk.0.indexer.weight": "q8_0", "blk.3.indexer.weight": "q8_0"},
            "minimax_m3",
            {"minimax_m3.attention.indexer.top_k": 64},
            {"blk.0.indexer.weight": [4, 4], "blk.3.indexer.weight": [4, 4]},
        )

    monkeypatch.setattr(loader, "load_gguf_wire_bytes", fake_wire)
    arrays, kmeta, meta, shapes = {}, {}, {}, {}
    loader.merge_indexer_sidecar(
        str(tmp_path / "m.gguf"), "minimax_m3", arrays, kmeta, meta, shapes,
        keep=lambda n: n.startswith("blk.0."),
    )
    assert seen_skip == [("blk.3.indexer.weight",)]
    assert list(arrays) == ["blk.0.indexer.weight"]
    assert list(kmeta) == ["blk.0.indexer.weight"]
    assert set(shapes) == {"blk.0.indexer.weight", "blk.3.indexer.weight"}


# segment_table_context isolates process-global forced, for-memory and
# hold-allowed latches across all shards (including tables=None and mixed case),
# and segment.held_bytes enters it around deferred_tables.

def test_segment_held_bytes_and_table_context_isolate_all_shards_from_global_latches(
        tmp_path, monkeypatch):
    from gmlx.cluster import segment as seg_mod
    from gmlx.stream import table_stream as ts

    s0 = str(tmp_path / "m-00001-of-00002.gguf")
    s1 = str(tmp_path / "m-00002-of-00002.gguf")
    ts.stream_tables_for_memory(s0, True)
    ts.stream_tables_for_memory(s1, True)
    ts.allow_table_hold(s0, True)
    ts.allow_table_hold(s1, True)
    ts.force_table_stream(True)
    try:
        # With tables=None and SHELL_STREAM_PLE=None, both shards see False/False/False.
        monkeypatch.setattr("gmlx.config.SHELL_STREAM_PLE", None)
        with ts.segment_table_context(s0, None):
            assert not ts._is_forced()
            assert not ts.tables_for_memory(s0) and not ts.tables_for_memory(s1)
            assert not ts.table_hold_allowed(s0) and not ts.table_hold_allowed(s1)

        # With tables=None and padded uppercase SHELL_STREAM_PLE, hold_allowed is True on all shards.
        monkeypatch.setattr("gmlx.config.SHELL_STREAM_PLE", " MEMORY ")
        with ts.segment_table_context(s0, None):
            assert not ts.tables_for_memory(s0) and not ts.tables_for_memory(s1)
            assert ts.table_hold_allowed(s0) and ts.table_hold_allowed(s1)

        # segment.held_bytes enters segment_table_context so deferred_tables sees
        # forced=False, tables_for_memory=False and hold_allowed from env.
        seen_mem = []

        def spy_deferred(shards, arch, *a, **kw):
            seen_mem.append((
                ts._is_forced(),
                ts.tables_for_memory(shards[0]),
                ts.tables_for_memory(shards[1]),
                ts.table_hold_allowed(shards[0]),
            ))
            return {}

        monkeypatch.setattr("gmlx.stream.table_pread.deferred_tables", spy_deferred)
        monkeypatch.setattr("gmlx.load.headerscan.scan_gguf", lambda p, array_limit=0: SimpleNamespace(
            kv={"general.architecture": "llama"},
            tensors=[SimpleNamespace(name="blk.2.attn_q.weight", nbytes=4096, shape=(64, 32))],
        ))
        seg = seg_mod.Segment(2, 4, 4)
        assert seg_mod.held_bytes([s0, s1], seg, env={"GMLX_STREAM_PLE": ""}) == 8192
        assert seg_mod.held_bytes([s0, s1], seg, env={"GMLX_STREAM_PLE": " MEMORY "}) == 8192
        assert seen_mem == [(False, False, False, False), (False, False, False, True)]

        # placement.layer_costs_of also wraps deferred_tables in segment_table_context.
        from gmlx.cluster import placement as pl

        seen_mem.clear()
        monkeypatch.setattr("gmlx.commands.tool_preflight._shards", lambda p: [s0, s1])
        fake_spec = SimpleNamespace(
            n_layers=4, embed_tensors=(), head_tensors=(), segment_extra_tensors=(), hop=None,
        )
        pl.layer_costs_of(s0, fake_spec, ctx=128, env={"GMLX_STREAM_PLE": "memory"},
                          priced=({}, [], 4, True))
        assert seen_mem == [(False, False, False, True)]
    finally:
        ts.force_table_stream(False)
        ts.stream_tables_for_memory(s0, False)
        ts.stream_tables_for_memory(s1, False)
        ts.allow_table_hold(s0, False)
        ts.allow_table_hold(s1, False)


def test_streamed_table_ranges_passes_holds_keep_to_load_table_sources(tmp_path, monkeypatch):
    from gmlx.stream import table_pread as tp
    from gmlx.stream import table_stream as ts

    shard = str(tmp_path / "m.gguf")
    monkeypatch.setattr("gmlx.load.headerscan.scan_gguf", lambda p, array_limit=0: SimpleNamespace(
        path=p,
        data_offset=0,
        kv={"general.architecture": "hy_v4_flash"},
        tensors=[
            SimpleNamespace(name="per_layer_token_embd.weight", offset=0, nbytes=1024),
            SimpleNamespace(name="blk.0.attn_q.weight", offset=1024, nbytes=4096),
        ],
    ))
    monkeypatch.setattr(ts, "_selected", lambda *a, **k: False)
    seen_holds: list = []

    def spy_load(shards, arch, *, env=None, holds=None, **kw):
        seen_holds.append(holds)
        return {"per_layer_token_embd.weight": object()}

    monkeypatch.setattr(tp, "load_table_sources", spy_load)
    keep_fn = lambda name: name == "per_layer_token_embd.weight"  # noqa: E731
    got = ts.streamed_table_ranges([shard], budget=1 << 30, keep=keep_fn)
    assert seen_holds == [keep_fn]
    assert got == {shard: [(0, 1024)]}


def test_populate_clears_listener_closures_and_streamed_ranges_disables_hold_rule(
        tmp_path, monkeypatch):
    """Completed populate streams drop listener closures so caller state is
    reclaimable, and streamed_table_ranges passes rule=None for segment loads."""
    import gc
    import weakref

    from gmlx.stream import table_pread as tp
    from gmlx.stream import table_stream as ts

    # 1. populate clears listeners once reader threads exit.
    f = tmp_path / "pop.bin"
    f.write_bytes(b"a" * 4096)
    monkeypatch.setattr(populate, "_streams", {})
    monkeypatch.setattr(populate, "_POPULATE_WORKERS", 2)
    monkeypatch.setattr(populate, "resident_fraction", lambda *a, **k: 0.0)
    monkeypatch.setattr(populate, "_streamed_tables", lambda *a, **k: {})
    monkeypatch.setattr(populate, "_stored_stacks", lambda *a, **k: {})

    class _Holder:
        def __init__(self):
            self.seen = 0

        def on_read(self, n: int) -> None:
            self.seen += n

    holder = _Holder()
    ref = weakref.ref(holder)
    populate.start_populate([str(f)], log=lambda _m: None, on_read=holder.on_read)
    populate.finish_all(log=lambda _m: None)
    assert holder.seen == 4096
    streams = populate._streams_of(str(f))
    assert streams and streams[0].listeners == []
    del holder
    gc.collect()
    assert ref() is None

    # 1b. populate marks _eof when claim() hits EOF (live() becomes False),
    # cleans up _active/_streams if t.start() raises, and strip_ggml_4d_padding
    # preserves untrimmed 4-D tuple shapes.
    st_eof = populate._Stream(str(f), 16, [])
    st_eof._active = 1
    assert st_eof.claim() == (0, 16)
    assert st_eof.claim() is None
    st_eof._eof = True
    assert st_eof.live() is False

    import threading as _thr

    from gmlx.load.gguf_layout import strip_ggml_4d_padding

    class _FailThread:
        def __init__(self, *a, **k):
            pass

        def start(self):
            raise RuntimeError("thread limit")

        def is_alive(self):
            return False

    monkeypatch.setattr(_thr, "Thread", _FailThread)
    monkeypatch.setattr(populate, "_streams", {})
    with pytest.raises(RuntimeError, match="thread limit"):
        populate.start_populate([str(f)], log=lambda _m: None)
    assert populate._streams == {}

    arrs = {"a": mx.zeros((1, 1, 2, 3), dtype=mx.float16)}
    shapes = {"a": (3, 2, 1, 1), "untrimmed": (2, 3, 4, 5)}
    assert strip_ggml_4d_padding(arrs, shapes) == 1
    assert shapes["a"] == (3, 2)
    assert shapes["untrimmed"] == (2, 3, 4, 5)
    assert isinstance(shapes["untrimmed"], tuple)

    # 2. streamed_table_ranges disables arch hold rule when keep is given.
    shard = str(tmp_path / "m.gguf")
    monkeypatch.setattr("gmlx.load.headerscan.scan_gguf", lambda p, array_limit=0: SimpleNamespace(
        path=p,
        data_offset=0,
        kv={"general.architecture": "qwen4exp"},
        tensors=[
            SimpleNamespace(name="per_layer_token_embd.weight", offset=0, nbytes=1024),
            SimpleNamespace(name="blk.0.attn_q.weight", offset=1024, nbytes=4096),
        ],
    ))
    seen_rules: list = []

    def spy_selected(tbytes, total, budget, latch, env, rule):
        seen_rules.append(rule)
        return False

    monkeypatch.setattr(ts, "_selected", spy_selected)
    monkeypatch.setattr(tp, "load_table_sources", lambda *a, **k: {})
    ts.allow_table_hold(shard)
    try:
        ts.streamed_table_ranges([shard], budget=1 << 30, keep=None)
        ts.streamed_table_ranges([shard], budget=1 << 30, keep=lambda _n: True)
    finally:
        ts.allow_table_hold(shard, False)
    assert seen_rules == ["qwen4exp", None]


def test_load_sets_idle_ttl_when_kv_resize_fails_and_vision_scans_held_together(
        follower, monkeypatch):
    """If segment_kv_bytes fails before segment_link during LOAD, the segment
    must receive its idle keep_s TTL instead of staying ttl=None; vision._config
    must scan sidecar and mmproj inside held_together()."""
    from gmlx.cluster import vision
    from gmlx.load import headerscan
    from gmlx.serve.residency_types import SegmentNoRoom

    f = follower
    f.hosting.keep_s = 123.0
    orig_acquire = f.hosting._acquire
    captured: list = []

    def acquire_and_record(s, req, spec):
        e = orig_acquire(s, req, spec)
        # Simulate a freshly built entry (ttl=None) whose cached spec has a
        # smaller kv_bytes than the incoming LOAD so segment_kv_bytes runs.
        e.segment.spec.kv_bytes = 1024
        e.ttl = None
        captured.append(e)
        return e

    monkeypatch.setattr(f.hosting, "_acquire", acquire_and_record)
    monkeypatch.setattr(
        f.hosting.pool, "segment_kv_bytes",
        lambda entry, kv_bytes, **kw: (_ for _ in ()).throw(SegmentNoRoom("no kv room")),
    )
    with pytest.raises(ClusterRemoteError) as exc:
        _load(f, 2, 4, kv=2048)
    assert exc.value.status == Status.E_NO_ROOM
    assert captured and captured[0].ttl == 123.0

    # vision._config keeps sidecar and mmproj scans under one held_together().
    held_states: list = []
    fake_scan = SimpleNamespace(kv={"general.architecture": "qwen3vl"}, tensors=[])
    monkeypatch.setattr("gmlx.commands.tool_preflight._shards", lambda p: [p])
    monkeypatch.setattr(headerscan, "scan_shards", lambda paths, array_limit=0: (
        held_states.append(("shards", headerscan._TOGETHER.get())) or [fake_scan]
    ))
    monkeypatch.setattr("gmlx.load.loader._resolve_indexer_sidecar",
                        lambda *a, **k: "/fake/side.gguf")
    monkeypatch.setattr(headerscan, "scan_gguf", lambda path, **k: (
        held_states.append((path, headerscan._TOGETHER.get())) or fake_scan
    ))
    monkeypatch.setattr("gmlx.load.vlm.synthesize_vlm_config",
                        lambda *a, **k: {"model_type": "qwen3_vl"})
    vision._config("/fake/m.gguf", "/fake/mm.gguf", "qwen3_vl")
    assert len(held_states) == 3
    assert held_states[0][1] is not None
    assert held_states[0][1] is held_states[1][1] is held_states[2][1]
