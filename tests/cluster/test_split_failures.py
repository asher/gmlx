"""A split model that fails: a hop that breaks takes the entry out, a
pinned one a preload still holds too, and the next request plans the
split again; a follower that drains its segment takes the entry out from
the reply that says so; a follower out of memory running its layers fails
the tick as a command buffer that ran out of memory, so the engine's
memory ladder takes it and the split stands; a build that fails after the
install unloads its hops; and a split's teardown sends its UNLOADs off the
build lock, which the server's stop and the process's exit wait for, so
each follower frees its layers at once. CPU only: the link is loopback
and the GGUF is minted for the test."""
from __future__ import annotations

import logging
import os
import re
import threading
from types import SimpleNamespace

import pytest

import mlx.core as mx

from gmlx.cluster.errors import (ClusterLinkError, ClusterMemoryError, ClusterRemoteError,
                                 Status, remote_error)
from gmlx.cluster.identity import gguf_identity
from gmlx.cluster.protocol import Op
from gmlx.config import ModelClusterCfg
from gmlx.serve import tick_guard as tg
from gmlx.serve.capacity import DrainDeferred
from split_macs import PROMPT, Mac, Spec, drive, pair_both, segments, whole_logits, wont_fit
from test_loader_api import _mint_tiny_llama
from test_residency import GB

pytestmark = pytest.mark.host_gb(64)

PINNED = ModelClusterCfg(cuts=(2,))


@pytest.fixture(scope="module")
def gguf(tmp_path_factory):
    path = tmp_path_factory.mktemp("failures") / "tiny.gguf"
    _mint_tiny_llama(str(path), q8_0=True, untied=True, layers=4)
    return str(path), gguf_identity(str(path))


@pytest.fixture
def split(make_node, gguf, monkeypatch):
    """alpha's split of the tiny model over beta, which does not fit alpha."""
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    folder = os.path.dirname(gguf[0])
    alpha, beta = Mac(a, [folder]), Mac(b, [folder])
    wont_fit(monkeypatch, alpha)
    entry = alpha.acquire(gguf[0], Spec(cluster=PINNED))
    assert entry.split is not None
    yield SimpleNamespace(alpha=alpha, beta=beta, path=gguf[0], entry=entry)
    alpha.close()
    beta.close()


def test_a_broken_split_is_torn_down_and_planned_again_at_the_next_request(split, caplog):
    s = split
    caplog.set_level(logging.INFO)
    old = s.entry.split
    lst = s.beta.node.listener
    with lst._conns_lock:
        conns = list(lst._conns)
    for conn in conns:
        conn.close()
    with pytest.raises((ClusterLinkError, ClusterRemoteError)):
        drive(old.owner, old.owner.make_cache())
    assert old.broken.startswith("beta: ")
    with pytest.raises(DrainDeferred, match=re.escape(
            f"model load deferred: tiny.gguf is torn down: a hop of its split broke "
            f"({old.broken}). Retry: the next load plans the split again.")):
        s.alpha.pool.acquire(s.path, None, "auto", build_spec=Spec(cluster=PINNED))
    assert s.entry.gone.wait(60)
    assert (f"cluster: tiny.gguf is torn down and planned again at the next request: "
            f"{old.broken}") in caplog.text
    again = s.alpha.acquire(s.path, Spec(cluster=PINNED))
    assert again is not s.entry and again.split is not None and again.split is not old
    got = drive(again.split.owner, again.split.owner.make_cache())
    for g, w in zip(got, whole_logits(s.path)):
        assert mx.array_equal(g, w)


@pytest.mark.parametrize("how", ["evicted", "restarted"])
def test_a_split_whose_follower_ends_its_link_between_requests_fails_no_request(
        split, how):
    """beta evicts the idle segment for a load of its own, or its server
    restarts: the link ends while the split is idle. The next acquire on
    alpha sees the closed link before any op, so the request is deferred
    with the retry the pool gives a broken split, never failed, and the
    one after it plans the split again."""
    s = split
    old = s.entry.split
    (seg,) = segments(s.beta)
    if how == "evicted":
        s.beta.pool._budget = 1 * GB
        s.beta.acquire("/own.gguf")
        assert seg.gone.wait(60)
    else:
        lst = s.beta.node.listener
        with lst._conns_lock:
            conns = list(lst._conns)
        for conn in conns:
            conn.close()
    with pytest.raises(DrainDeferred, match="a hop of its split broke"):
        s.alpha.pool.acquire(s.path, None, "auto", build_spec=Spec(cluster=PINNED))
    assert old.broken.startswith("beta: the link is closed: ")
    assert s.entry.gone.wait(60)
    again = s.alpha.acquire(s.path, Spec(cluster=PINNED))
    assert again.split is not None and again.split is not old
    got = drive(again.split.owner, again.split.owner.make_cache())
    for g, w in zip(got, whole_logits(s.path)):
        assert mx.array_equal(g, w)


def test_an_evicted_segment_hangs_up_before_it_drops_its_layers(split, monkeypatch):
    """beta evicts the idle segment: its links hang up before the drop's
    collection, so alpha's next acquire is deferred while beta still
    frees the layers, not admitted to fail at its first op."""
    import time

    s = split
    old = s.entry.split
    (seg,) = segments(s.beta)
    host = seg.segment
    dropping, release = threading.Event(), threading.Event()
    real = host._drop

    def slow_drop():
        dropping.set()
        assert release.wait(60)
        real()
    monkeypatch.setattr(host, "_drop", slow_drop)
    s.beta.pool._budget = 1 * GB
    evict = threading.Thread(target=s.beta.acquire, args=("/own.gguf",), daemon=True)
    evict.start()
    try:
        assert dropping.wait(60)
        end = time.monotonic() + 30
        while old.check_links() is None and time.monotonic() < end:
            time.sleep(0.01)
        assert old.broken is not None and not release.is_set()
        with pytest.raises(DrainDeferred, match="a hop of its split broke"):
            s.alpha.pool.acquire(s.path, None, "auto", build_spec=Spec(cluster=PINNED))
    finally:
        release.set()
    evict.join(60)
    assert not evict.is_alive() and seg.gone.wait(60) and s.entry.gone.wait(60)


def test_an_idle_broken_split_is_reaped_pinned_or_not(split, caplog):
    s = split
    caplog.set_level(logging.INFO)
    s.alpha.pool._in_flight_fn = lambda: 0
    s.entry.pinned = True
    s.entry.split.hops[0].broken = "beta: the connection closed"
    assert s.alpha.pool.reap_idle() == [s.path] and s.entry.gone.wait(60)
    assert s.path not in {e.model_path for e in s.alpha.pool._entries.values()}
    assert ("cluster: tiny.gguf is torn down idle and planned again at the next request: "
            "beta: the connection closed") in caplog.text


def test_a_follower_out_of_memory_fails_the_tick_as_a_spoiled_command_buffer(
        split, monkeypatch):
    """The follower's FORWARD runs out of memory: the coordinator's forward
    raises ClusterMemoryError, which the tick guard reads as a command
    buffer that ran out of memory (the local layers ran, so the tick's
    caches are spoiled), and the hop stays whole."""
    s = split
    (seg,) = segments(s.beta)
    host = seg.segment

    def out_of_memory(handle, tensors, keep):
        raise RuntimeError("[metal::malloc] Attempting to allocate 103918075904 bytes")
    monkeypatch.setattr(host, "_forward", out_of_memory)
    model = s.entry.split.owner
    with pytest.raises(ClusterMemoryError) as got:
        drive(model, model.make_cache())
    e = got.value
    assert e.status == Status.E_MEMORY and e.message.startswith("beta: FORWARD: ")
    assert isinstance(e, RuntimeError)
    assert tg.is_memory_error(e) and tg.is_command_buffer_failure(e)
    assert not tg.is_gpu_fault(e) and not tg.is_allocator_refusal(e)
    assert s.entry.split.broken is None


def test_a_follower_gpu_fault_fails_the_tick_as_a_gpu_fault_here(split, monkeypatch):
    """The follower's FORWARD meets a command buffer failure that is not
    out of memory: it answers E_INTERNAL saying so, and the coordinator's
    forward raises an error the tick guard takes as a GPU fault on this
    Mac, so it drops the engine and takes back the window's stores. The
    hop stays whole."""
    s = split
    (seg,) = segments(s.beta)

    def fault(handle, tensors, keep):
        raise RuntimeError("[METAL] Command buffer execution failed: Caused GPU Page "
                           "Fault Error (00000006:kIOGPUCommandBufferCallbackErrorPageFault)")
    monkeypatch.setattr(seg.segment, "_forward", fault)
    model = s.entry.split.owner
    with pytest.raises(ClusterRemoteError) as got:
        drive(model, model.make_cache())
    e = got.value
    assert e.status == Status.E_INTERNAL and e.meta.get("command_buffer") is True
    assert isinstance(e, RuntimeError)
    assert tg.is_gpu_fault(e) and tg.is_command_buffer_failure(e)
    assert not tg.is_memory_error(e)
    assert s.entry.split.broken is None


@pytest.mark.parametrize("status", [Status.E_INTERNAL, Status.E_EVICTED])
def test_a_follower_answer_other_than_out_of_memory_is_no_memory_error(status):
    e = remote_error(status, "beta: no", peer="beta")
    assert type(e) is ClusterRemoteError
    assert not tg.is_memory_error(e) and not tg.is_command_buffer_failure(e)
    assert not tg.is_gpu_fault(e)


def test_a_follower_no_room_is_contained_as_no_room_memory_error():
    from gmlx.cluster.errors import ClusterNoRoomError

    e = remote_error(Status.E_NO_ROOM, "beta: no", peer="beta")
    assert type(e) is ClusterNoRoomError
    assert tg.is_memory_error(e) and tg.is_command_buffer_failure(e)
    assert not tg.is_gpu_fault(e)
    e._kq_prefill_broken = [1]
    assert not tg.is_command_buffer_failure(e) and tg.is_allocator_refusal(e)


def test_a_split_teardown_sends_its_unloads_off_the_build_lock(split):
    """beta holds its UNLOAD's reply: alpha's eviction of the split model,
    which runs under its build lock, ends before that reply comes."""
    s = split
    arrived, release, done = threading.Event(), threading.Event(), threading.Event()
    serve = s.beta.hosting._serve

    def held(sess, req):
        arrived.set()
        assert release.wait(60)
        return serve(sess, req)
    s.beta.node.listener.handle(Op.UNLOAD, held)
    old = s.entry.split
    evict = threading.Thread(target=lambda: s.alpha.pool.evict(s.path) and done.set())
    evict.start()
    try:
        assert arrived.wait(30)
        assert done.wait(30) and s.entry.gone.is_set()
        assert old.closed and not old.hops[0].link.closed
    finally:
        release.set()
        evict.join(30)
    closer = [t for t in threading.enumerate() if t.name == "gmlx-split-close"]
    for t in closer:
        t.join(30)
    assert old.hops[0].link.closed


def test_a_pinned_split_a_preload_still_holds_drains_once_its_hop_breaks(split):
    """A pinned model's preload keeps its hold past its request
    (``retained``). That hold keeps no broken split: the lookup that finds
    the hop broken tears it down, with no request of its own in flight."""
    s = split
    pool = s.alpha.pool
    held = pool.acquire(s.path, None, "auto", build_spec=Spec(cluster=PINNED))
    assert held is s.entry
    pool.mark_retained(SimpleNamespace(_entry=held))
    s.entry.pinned = True
    s.entry.split.hops[0].broken = "beta: the connection closed"
    with pytest.raises(DrainDeferred, match=re.escape(
            "a hop of its split broke (beta: the connection closed)")):
        pool.acquire(s.path, None, "auto", build_spec=Spec(cluster=PINNED))
    assert s.entry.gone.wait(60)
    assert s.path not in {e.model_path for e in pool._entries.values()}


def test_a_split_drains_from_the_reply_that_says_its_follower_drains(split, caplog):
    """beta drains its segment for a load of its own: the next reply of
    the hop says so, and the split takes no new request from then on, not
    from the next lookup. Its request in flight runs on; it goes once
    that ends."""
    import mlx.core as mx

    s = split
    caplog.set_level(logging.INFO)
    pool = s.alpha.pool
    (seg,) = segments(s.beta)
    held = pool.acquire(s.path, None, "auto", build_spec=Spec(cluster=PINNED))
    model = s.entry.split.owner
    # beta's teardown of the drained segment waits for its build lock, so
    # the reply of the forward finds the segment still draining.
    with s.beta.pool._build_lock:
        s.beta.pool.mark_draining(seg)
        mx.eval(model(mx.array(PROMPT), cache=model.make_cache()))
    assert s.entry.draining and not s.entry.gone.is_set()
    assert ("cluster: tiny.gguf is torn down and planned again at the next request: "
            "a follower drains its segment for a load of its own") in caplog.text
    pool.release(held)
    assert s.entry.gone.wait(60)


@pytest.fixture
def macs(make_node, gguf, monkeypatch):
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    folder = os.path.dirname(gguf[0])
    alpha, beta = Mac(a, [folder]), Mac(b, [folder])
    wont_fit(monkeypatch, alpha)
    yield SimpleNamespace(alpha=alpha, beta=beta, path=gguf[0])
    alpha.close()
    beta.close()


def test_a_build_that_fails_after_the_install_unloads_its_hops(macs, monkeypatch):
    """The split is installed on the model and a later step of the build
    fails: no entry takes the hops, so the load's end unloads them, and
    beta frees its layers at once, as an UNLOAD asks."""
    m = macs
    real = m.alpha.pool._stock_get

    def fails(*a, **k):
        real(*a, **k)
        raise RuntimeError("a step after the install failed")

    monkeypatch.setattr(m.alpha.pool, "_stock_get", fails)
    with pytest.raises(RuntimeError, match="after the install"):
        m.alpha.acquire(m.path, Spec(cluster=PINNED))
    held = segments(m.beta)
    assert [(e.segment.spec.start, e.segment.links) for e in held] in ([], [(2, 0)])
    for e in held:
        assert e.gone.wait(60)
    assert m.alpha.splits._claims == {}


def test_the_servers_stop_unloads_each_split_so_its_follower_frees_the_layers(split):
    """The server stops with a split resident: its stop sends the split's
    UNLOADs and waits for them, so beta frees the layers at once, where a
    link that only drops leaves them for beta's keep time."""
    from gmlx.config import ClusterCfg
    from gmlx.serve.patches import cluster as sc

    s = split
    a = s.alpha.node
    node = sc.ServeNode(a.listener, s.alpha.hosting, pool=s.alpha.pool,
                        splits=s.alpha.splits, home=a.home,
                        ccfg=ClusterCfg(name="alpha", port=a.listener.port, discover=False),
                        name="alpha")
    (seg,) = segments(s.beta)
    old = s.entry.split
    node.stop()
    assert s.alpha.pool.splits is None and old.closed and s.entry.draining
    assert all(h.link.closed for h in old.hops)
    assert seg.segment.links == 0 and seg.gone.wait(60)
    assert s.entry.gone.wait(60)


def _serve_node(mac, name):
    from gmlx.config import ClusterCfg
    from gmlx.serve.patches import cluster as sc

    n = mac.node
    return sc.ServeNode(n.listener, mac.hosting, pool=mac.pool, splits=mac.splits,
                        home=n.home, ccfg=ClusterCfg(name=name, port=n.listener.port,
                                                     discover=False), name=name)


def test_a_stop_whose_follower_never_answers_its_unload_hangs_the_link_up(
        split, monkeypatch):
    """beta takes the UNLOAD and never answers, as a Mac asleep does. The
    stop waits CLOSE_WAIT_S, then hangs the link up, which ends the close
    with beta still silent; the exit then has no close left to wait for."""
    from gmlx.serve import residency_teardown as rt

    s = split
    held = threading.Event()
    monkeypatch.setattr(s.beta.hosting, "_unload", lambda sess, req: held.wait(60))
    old = s.entry.split
    try:
        _serve_node(s.alpha, "alpha").stop()
        assert rt.wait_split_closes(30) and not held.is_set()
        assert old.closed and all(h.link.closed for h in old.hops)
        assert rt.end_split_closes()          # the exit hook
    finally:
        held.set()


def test_a_stop_during_a_build_on_the_follower_does_not_wait_for_the_build(split):
    """A build holds beta's build lock when beta's server stops: the stop
    returns with the lock still held, and the segment it could not unload
    goes once the build lets the lock go."""
    s = split
    (seg,) = segments(s.beta)
    s.beta.pool._build_lock.acquire()
    try:
        stopper = threading.Thread(target=_serve_node(s.beta, "beta").stop, daemon=True)
        stopper.start()
        stopper.join(30)
        assert not stopper.is_alive() and not seg.gone.is_set()
    finally:
        s.beta.pool._build_lock.release()
    assert seg.gone.wait(60)


def test_a_teardowns_close_is_waited_for_at_the_stop_and_the_exit(split, monkeypatch):
    """A split an unload tore down sends its UNLOADs on a thread of its
    own: the server's stop and the process's exit wait for that thread."""
    from gmlx.serve import residency_teardown as rt

    s = split
    hold, done = threading.Event(), threading.Event()
    real = rt._close_split

    def slow(split):
        assert hold.wait(60)
        real(split)
        done.set()

    monkeypatch.setattr(rt, "_close_split", slow)
    old = s.entry.split
    assert s.alpha.pool.evict(s.path) and s.entry.gone.is_set()
    assert not rt.wait_split_closes(0.0)
    assert rt._AT_EXIT                        # the exit waits as well
    hold.set()
    assert rt.wait_split_closes(60) and done.is_set() and old.closed


class _HeldSplit:
    """A split whose close sends until ``release`` is set or its link is
    hung up, as a close to a follower that is slow to answer."""

    def __init__(self):
        self.release, self.hung_up = threading.Event(), threading.Event()
        self.hops = [SimpleNamespace(link=SimpleNamespace(
            close=lambda reason: (self.hung_up.set(), self.release.set())))]

    def close(self):
        assert self.release.wait(60)


def test_a_close_begun_after_a_stop_hung_up_gets_a_deadline_of_its_own():
    """A stop hangs up a close that did not end in time. A close begun
    later (another server's stop in the process, or the exit hook) waits
    its own deadline: it is not hung up at once by the old one."""
    from gmlx.serve import residency_teardown as rt

    first = _HeldSplit()
    rt.close_split_soon(first)
    assert not rt.end_split_closes(0.0) and first.hung_up.is_set()
    assert rt.wait_split_closes(30)
    second = _HeldSplit()
    rt.close_split_soon(second)
    got = []
    ender = threading.Thread(target=lambda: got.append(rt.end_split_closes(30)),
                             daemon=True)
    ender.start()
    ender.join(0.5)                       # the ender is waiting on the close
    second.release.set()
    ender.join(30)
    assert got == [True] and not second.hung_up.is_set()
