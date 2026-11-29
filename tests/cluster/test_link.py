"""The link between two paired nodes over loopback: the handshake, its
refusals, the request lock, CONTINUE frames and the deadlines. The
deadline arithmetic runs on synthetic times. CPU only."""
from __future__ import annotations

import threading

import pytest

from gmlx.cluster import protocol as P
from gmlx.cluster.errors import ClusterLinkError, ClusterProtocolError, ClusterRemoteError, \
    Status
from gmlx.cluster.link import Deadline, Link, Timeouts, _Clock, deadline_for
from gmlx.cluster.protocol import Flag, Op
from gmlx.cluster.transport import Conn


def test_a_paired_link_answers_ping_and_stat(nodes):
    a, b = nodes
    link = a.link_to(b)
    try:
        assert link.ping() >= 0
        stat = link.stat().meta
        assert stat["name"] == "beta" and stat["node_id"] == b.home.node_id()
        assert stat["models"] == [] and stat["segments"] == []
        assert link.remote["node_id"] == b.home.node_id()
        assert link.epoch >= 1
    finally:
        link.bye()
    assert link.closed


def test_requests_from_two_threads_each_get_their_own_reply(nodes):
    a, b = nodes
    b.listener.handle(Op.LEDGER, lambda s, req: req.reply(meta={"i": req.meta["i"]}))
    link = a.link_to(b)
    bad = []

    def run(base):
        for i in range(base, base + 40):
            if link.request(Op.LEDGER, meta={"i": i}).meta["i"] != i:
                bad.append(i)
    threads = [threading.Thread(target=run, args=(k * 1000,)) for k in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    link.bye()
    assert bad == []


def test_continue_frames_reach_the_caller_and_keep_the_request(nodes):
    a, b = nodes

    def slow_load(s, req):
        for n in (10, 20, 30):
            s.conn.send(P.continue_frame(req, P.STATE_LOADING, n), deadline=None)
        return req.reply(meta={"done": True})
    b.listener.handle(Op.LOAD, slow_load)
    seen = []
    link = a.link_to(b)
    reply = link.request(Op.LOAD, on_continue=lambda st, n: seen.append((st, n)))
    link.bye()
    assert reply.meta == {"done": True}
    assert seen == [("loading", 10), ("loading", 20), ("loading", 30)]


def test_a_missed_deadline_raises_and_closes_the_link(nodes):
    a, b = nodes
    release = threading.Event()
    b.listener.handle(Op.FORWARD, lambda s, req: (release.wait(30), req.reply())[1])
    link = a.link_to(b)
    try:
        with pytest.raises(ClusterLinkError, match="FORWARD"):
            link.request(Op.FORWARD, deadline=Deadline.fixed(0.2))
        assert link.closed
        with pytest.raises(ClusterLinkError, match="closed"):
            link.ping()
    finally:
        release.set()


def test_a_remote_status_raises_and_only_closing_ones_close(nodes):
    a, b = nodes
    b.listener.handle(Op.UNLOAD, lambda s, req: req.reply(
        status=Status(req.meta["status"]), meta={"error": "no"}))
    link = a.link_to(b)
    with pytest.raises(ClusterRemoteError) as e:
        link.request(Op.UNLOAD, meta={"status": int(Status.E_BUSY)})
    assert e.value.status == Status.E_BUSY and not link.closed
    with pytest.raises(ClusterRemoteError) as e:
        link.request(Op.UNLOAD, meta={"status": int(Status.E_EVICTED)})
    assert e.value.status == Status.E_EVICTED and link.closed


def test_draining_on_a_reply_marks_the_link(nodes):
    a, b = nodes
    b.listener.handle(Op.LEDGER, lambda s, req: req.reply(flags=Flag.DRAINING))
    link = a.link_to(b)
    link.request(Op.LEDGER)
    assert link.draining
    link.ping()
    assert not link.draining
    link.bye()


def test_queued_frees_go_out_ahead_of_the_next_request(nodes):
    a, b = nodes
    freed = []
    b.listener.handle(Op.CACHE_FREE, lambda s, req: freed.append(req.handle))
    b.listener.handle(Op.LEDGER, lambda s, req: req.reply(meta={"freed": list(freed)}))
    link = a.link_to(b)
    link.queue_free(P.make_handle(1, 5))
    link.queue_free(P.make_handle(1, 6))
    assert link.pending_frees() == 2
    reply = link.request(Op.LEDGER)
    link.bye()
    assert reply.meta["freed"] == [P.make_handle(1, 5), P.make_handle(1, 6)]


def test_an_op_nobody_serves_is_refused_and_the_link_stays(nodes):
    a, b = nodes
    link = a.link_to(b)
    with pytest.raises(ClusterRemoteError, match="not served"):
        link.request(Op.CACHE_TRIM)
    assert link.ping() >= 0
    link.bye()


def test_a_wrong_key_is_refused_at_auth(nodes):
    a, b = nodes
    rec = a.home.find("beta")
    rec.key = "11" * 32
    a.home.add_peer(rec)
    with pytest.raises(ClusterRemoteError, match="key does not match") as e:
        a.link_to(b)
    assert e.value.status == Status.E_AUTH


def test_an_unpaired_node_is_refused(nodes, make_node):
    a, b = nodes
    c = make_node("gamma")
    c.home.add_peer(a.home.find("beta"))       # a stolen record, not a pairing
    with pytest.raises(ClusterRemoteError, match="not paired") as e:
        c.link_to(b)
    assert e.value.status == Status.E_AUTH


def test_another_node_at_the_address_is_refused(nodes):
    a, b = nodes
    rec = a.home.remove_peer(b.home.node_id())
    rec.node_id = "f" * 32
    a.home.add_peer(rec)
    with pytest.raises(ClusterRemoteError, match="not the paired"):
        a.link_to(b)


@pytest.mark.parametrize("field, status", [("gmlx", Status.E_VERSION),
                                           ("kq", Status.E_VERSION),
                                           ("source", Status.E_SKEW)])
def test_unequal_versions_and_source_are_refused(nodes, monkeypatch, field, status):
    a, b = nodes
    real = a.mine

    monkeypatch.setattr(a, "mine", lambda port=0: {**real(port), field: "other"})
    with pytest.raises(ClusterRemoteError) as e:
        a.link_to(b)
    assert e.value.status == status
    assert "alpha" in e.value.message and "beta" in e.value.message


def test_skew_links_when_allowed(nodes, monkeypatch):
    a, b = nodes
    real = a.mine
    monkeypatch.setattr(a, "mine", lambda port=0: {**real(port), "source": "other"})
    monkeypatch.setenv("GMLX_CLUSTER_ALLOW_SKEW", "1")
    link = a.link_to(b)
    assert link.ping() >= 0
    link.bye()


class _ScriptConn(Conn):
    """A connection that answers each send with the next scripted frame."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []
        self._closed = False

    def send(self, frame, *, deadline):
        self.sent.append(frame)

    def recv(self, *, deadline, preauth=False):
        make = self.replies.pop(0)
        return make(self.sent[-1])

    def close(self):
        self._closed = True

    @property
    def closed(self):
        return self._closed


def test_a_reply_out_of_order_closes_the_link():
    conn = _ScriptConn([lambda req: P.Frame(op=req.op | P.REPLY, seq=req.seq + 1)])
    link = Link(conn, peer="beta")
    with pytest.raises(ClusterProtocolError, match="seq"):
        link.request(Op.PING)
    assert link.closed


def test_a_reply_to_another_op_closes_the_link():
    conn = _ScriptConn([lambda req: P.Frame(op=Op.STAT | P.REPLY, seq=req.seq)])
    link = Link(conn, peer="beta")
    with pytest.raises(ClusterProtocolError, match="STAT reply"):
        link.request(Op.PING)
    assert link.closed


# The deadline table, on synthetic times.

def _clock(op, **t) -> _Clock:
    return _Clock(deadline_for(op, Timeouts(**t)), 0.0)


def test_control_ops_get_five_seconds():
    for op in (Op.HELLO, Op.AUTH, Op.PING, Op.STAT, Op.BYE):
        assert _clock(op).due() == 5.0


def test_cache_ops_get_timeout_s():
    assert _clock(Op.CACHE_EXTEND, timeout_s=60).due() == 60.0


def test_a_load_lives_while_its_count_advances():
    c = _clock(Op.LOAD, timeout_s=60, load_queue_timeout_s=600)
    for i, t in enumerate(range(50, 1000, 50)):
        c.on_continue(P.STATE_LOADING, (i + 1) * 100, float(t))
        assert c.due() == t + 60


def test_a_load_whose_count_stalls_fails_at_timeout_s():
    c = _clock(Op.LOAD, timeout_s=60)
    c.on_continue(P.STATE_LOADING, 100, 30.0)
    c.on_continue(P.STATE_LOADING, 100, 60.0)
    c.on_continue(P.STATE_LOADING, 100, 85.0)
    assert c.due() == 90.0
    assert "no progress in 60 s" in c.why(90.0)


def test_a_queued_load_outlives_timeout_s_and_fails_at_the_queue_limit():
    c = _clock(Op.LOAD, timeout_s=60, load_queue_timeout_s=600)
    t = 10.0
    c.on_continue(P.STATE_QUEUED, 0, t)
    while t < 590:
        t += 50
        c.on_continue(P.STATE_QUEUED, 0, t)
        assert c.due() == min(t + 60, 610.0)
    assert "queued" in c.why(610.0)
    c.on_continue(P.STATE_LOADING, 0, 615.0)     # leaving the queue is progress
    assert c.due() == 675.0


def test_a_forward_fails_at_its_total_cap():
    c = _clock(Op.FORWARD, timeout_s=60, forward_timeout_s=300)
    for t in range(40, 300, 40):
        c.on_continue(P.STATE_RUNNING, t, float(t))
    assert c.due() == 300.0
    assert "no reply in 300 s" in c.why(300.0)
